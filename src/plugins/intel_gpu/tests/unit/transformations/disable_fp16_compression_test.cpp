// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <string>
#include <utility>

#include "common_test_utils/ov_test_utils.hpp"
#include <openvino/core/model.hpp>
#include <openvino/pass/manager.hpp>
#include <transformations/convert_precision.hpp>
#include <transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp>
#include <transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp>
#include <transformations/rt_info/disable_precision_conversion.hpp>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "plugin/transformations/disable_fp16_comp_direct_multiply_sin_cos.hpp"
#include "plugin/transformations/disable_fp16_comp_gated_residual.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace {

struct QwenImageGate {
    std::shared_ptr<ov::op::v0::Parameter> input;
    std::shared_ptr<ov::op::v0::Unsqueeze> output;
};

QwenImageGate make_qwen_image_gate(const ov::element::Type& type = ov::element::f32) {
    auto input = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{1, 1024});
    auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {1});
    auto outer_lengths = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {384, 640});
    auto outer_split = std::make_shared<ov::op::v1::VariadicSplit>(input, axis, outer_lengths);
    auto inner_lengths = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {128, 128, 128});
    auto inner_split = std::make_shared<ov::op::v1::VariadicSplit>(outer_split->output(0), axis, inner_lengths);
    auto unsqueeze_axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {1});
    auto output = std::make_shared<ov::op::v0::Unsqueeze>(inner_split->output(2), unsqueeze_axis);
    return {input, output};
}

struct QwenImageBranch {
    std::shared_ptr<ov::op::v0::Parameter> input;
    std::shared_ptr<ov::op::v0::Parameter> weights;
    std::shared_ptr<ov::op::v0::MatMul> matmul;
    std::shared_ptr<ov::op::v1::Add> output;
};

QwenImageBranch make_qwen_image_branch(const ov::element::Type& type = ov::element::f32) {
    auto input = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{1, 32, 64});
    auto weights = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{64, 128});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(input, weights);
    auto bias = ov::op::v0::Constant::create(type, ov::Shape{128}, {0});
    auto output = std::make_shared<ov::op::v1::Add>(matmul, bias);
    return {input, weights, matmul, output};
}

std::shared_ptr<ov::Model> make_qwen_image_model(bool is_reference = false,
                                                 const ov::element::Type& type = ov::element::f32,
                                                 bool multiply_first = false,
                                                 bool scale_residual = false) {
    auto residual = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{1, 32, 128});
    std::shared_ptr<ov::Node> residual_input = residual;
    if (scale_residual) {
        auto residual_scale = ov::op::v0::Constant::create(type, ov::Shape{}, {0.5f});
        residual_input = std::make_shared<ov::op::v1::Multiply>(residual, residual_scale);
    }

    auto gate = make_qwen_image_gate(type);
    auto branch = make_qwen_image_branch(type);
    auto gated_branch = std::make_shared<ov::op::v1::Multiply>(gate.output, branch.output);
    auto add = multiply_first ? std::make_shared<ov::op::v1::Add>(gated_branch, residual_input)
                              : std::make_shared<ov::op::v1::Add>(residual_input, gated_branch);
    auto axes = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1});
    auto mvn = std::make_shared<ov::op::v6::MVN>(add, axes, true, 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);

    if (is_reference) {
        for (const auto& node : ov::NodeVector{branch.output, gate.output, gated_branch, add, mvn})
            ov::disable_conversion(node, ov::element::f16);
    }

    return std::make_shared<ov::Model>(ov::OutputVector{mvn},
                                       ov::ParameterVector{residual, gate.input, branch.input, branch.weights});
}

std::shared_ptr<ov::Model> make_flux_gate_model() {
    auto residual = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, 128});
    auto gate_lhs = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 384});
    auto gate_rhs = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 384});
    auto gate_source = std::make_shared<ov::op::v1::Add>(gate_lhs, gate_rhs);
    auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {1});
    auto lengths = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, {128, 128, 128});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(gate_source, axis, lengths);
    auto unsqueeze_axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {1});
    auto gate = std::make_shared<ov::op::v0::Unsqueeze>(split->output(0), unsqueeze_axis);
    auto branch = make_qwen_image_branch();
    auto gated_branch = std::make_shared<ov::op::v1::Multiply>(gate, branch.output);
    auto add = std::make_shared<ov::op::v1::Add>(residual, gated_branch);
    auto axes = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1});
    auto mvn = std::make_shared<ov::op::v6::MVN>(add, axes, true, 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);

    return std::make_shared<ov::Model>(
        ov::OutputVector{mvn},
        ov::ParameterVector{residual, gate_lhs, gate_rhs, branch.input, branch.weights});
}

std::shared_ptr<ov::Model> make_mvn_model(bool with_add) {
    auto lhs = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, 128});
    std::shared_ptr<ov::Node> mvn_input = lhs;
    ov::ParameterVector parameters{lhs};
    if (with_add) {
        auto rhs = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, 128});
        mvn_input = std::make_shared<ov::op::v1::Add>(lhs, rhs);
        parameters.push_back(rhs);
    }
    auto axes = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {-1});
    auto mvn = std::make_shared<ov::op::v6::MVN>(mvn_input, axes, true, 1e-6, ov::op::MVNEpsMode::INSIDE_SQRT);
    return std::make_shared<ov::Model>(ov::OutputVector{mvn}, parameters);
}

std::shared_ptr<ov::Model> make_direct_sin_cos_model(bool is_reference = false,
                                                     const ov::element::Type& type = ov::element::f32,
                                                     size_t cos_count = 1) {
    auto lhs = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{1, 32});
    auto rhs = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{1, 32});
    auto multiply = std::make_shared<ov::op::v1::Multiply>(lhs, rhs);
    auto sin = std::make_shared<ov::op::v0::Sin>(multiply);

    ov::OutputVector outputs{sin};
    ov::NodeVector protected_nodes{lhs, rhs, multiply, sin};
    for (size_t i = 0; i < cos_count; ++i) {
        auto cos = std::make_shared<ov::op::v0::Cos>(multiply);
        outputs.push_back(cos);
        protected_nodes.push_back(cos);
    }

    if (is_reference) {
        for (const auto& node : protected_nodes)
            ov::disable_conversion(node, ov::element::f16);
    }

    return std::make_shared<ov::Model>(outputs, ov::ParameterVector{lhs, rhs});
}

// Rotary tables built at run time, feeding a rotation whose result a MatMul consumes.
std::shared_ptr<ov::Model> make_rope_model(bool keep_x_cos_in_fp32 = false) {
    auto positions = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, 1});
    auto inv_freq = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 16}, {0.01f});
    auto phase = std::make_shared<ov::op::v1::Multiply>(positions, inv_freq);
    auto sin = std::make_shared<ov::op::v0::Sin>(phase);
    auto cos = std::make_shared<ov::op::v0::Cos>(phase);
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, 16});
    auto x_rot = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, 16});
    auto x_cos = std::make_shared<ov::op::v1::Multiply>(x, cos);
    auto x_rot_sin = std::make_shared<ov::op::v1::Multiply>(x_rot, sin);
    auto rotated = std::make_shared<ov::op::v1::Add>(x_cos, x_rot_sin);
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16, 16}, {0.1f});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(rotated, weights);

    phase->set_friendly_name("phase");
    sin->set_friendly_name("sin");
    cos->set_friendly_name("cos");
    x_cos->set_friendly_name("x_cos");
    x_rot_sin->set_friendly_name("x_rot_sin");
    rotated->set_friendly_name("rotated");
    matmul->set_friendly_name("matmul");
    if (keep_x_cos_in_fp32)
        ov::disable_conversion(x_cos, ov::element::f16);

    return std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{positions, x, x_rot});
}

// The f32 -> f16 conversion as the GPU pipeline runs it, with the pass before it and the restore pass after it.
void convert_to_f16(const std::shared_ptr<ov::Model>& model) {
    ov::pass::Manager manager;
    manager.register_pass<DisableFP16CompForDirectMultiplySinCos>();
    manager.register_pass<ov::pass::MarkSugraphsToKeepInMixedPrecision>();
    manager.register_pass<ov::pass::AlignMixedFP32FP16Types>();
    manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}}, type_to_fuse_map{}, true, false, true);
    manager.register_pass<RestoreFP32SinCosForFP32Consumers>();
    manager.run_passes(model);
}

// Tables for phase = positions * 0.01, with Sin kept as an output so the pass matches.
std::pair<std::shared_ptr<ov::op::v0::Parameter>, std::shared_ptr<ov::op::v0::Sin>> make_sin_cos_phase() {
    auto positions = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, 1});
    auto inv_freq = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.01f});
    auto phase = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v0::Convert>(positions, ov::element::f32), inv_freq);
    return {positions, std::make_shared<ov::op::v0::Sin>(phase)};
}

std::map<std::string, ov::element::Type> named_output_types(const std::shared_ptr<ov::Model>& model) {
    std::map<std::string, ov::element::Type> types;
    for (const auto& op : model->get_ops()) {
        if (!ov::is_type_any_of<ov::op::v0::Parameter, ov::op::v0::Constant, ov::op::v0::Result, ov::op::v0::Convert>(op))
            types[op->get_friendly_name()] = op->get_output_element_type(0);
    }
    return types;
}

// 1 / Maximum(1 - Cos(phase), 1e-12), which MarkDivWithEps keeps in FP32, next to a MatMul that is compressed to FP16.
std::shared_ptr<ov::Model> make_reciprocal_model() {
    auto [positions, sin] = make_sin_cos_phase();
    auto cos = std::make_shared<ov::op::v0::Cos>(sin->input_value(0));
    auto matmul = std::make_shared<ov::op::v0::MatMul>(cos, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {1.0f}));
    auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-12f});
    auto denominator = std::make_shared<ov::op::v1::Maximum>(std::make_shared<ov::op::v1::Subtract>(one, cos), eps);
    auto reciprocal = std::make_shared<ov::op::v1::Divide>(one, denominator);
    matmul->set_friendly_name("matmul");
    return std::make_shared<ov::Model>(ov::OutputVector{reciprocal, matmul, sin}, ov::ParameterVector{positions});
}

// The reciprocal for position 1, and the precision of the MatMul.
std::pair<float, ov::element::Type> evaluate_reciprocal(const std::shared_ptr<ov::Model>& model) {
    ov::Tensor input(ov::element::i32, ov::Shape{1, 1});
    input.data<int32_t>()[0] = 1;
    ov::TensorVector outputs;
    for (const auto& output : model->outputs())
        outputs.emplace_back(output.get_element_type(), output.get_shape());
    OPENVINO_ASSERT(model->evaluate(outputs, ov::TensorVector{input}));
    const auto reciprocal = outputs[0].get_element_type() == ov::element::f16 ? static_cast<float>(outputs[0].data<ov::float16>()[0]) : outputs[0].data<float>()[0];
    return {reciprocal, named_output_types(model).at("matmul")};
}

class DisableFP16CompForQwenImageGatedResidualTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<DisableFP16CompForQwenImageGatedResidualPattern>();
    }
};

class DisableFP16CompForDirectMultiplySinCosTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<DisableFP16CompForDirectMultiplySinCos>();
    }
};

}  // namespace

TEST_F(DisableFP16CompForQwenImageGatedResidualTest, Positive) {
    model = make_qwen_image_model();
    model_ref = make_qwen_image_model(true);
}

TEST_F(DisableFP16CompForQwenImageGatedResidualTest, FluxGate_NoOp) {
    model = make_flux_gate_model();
}

TEST_F(DisableFP16CompForQwenImageGatedResidualTest, Negative) {
    model = make_mvn_model(false);
}

TEST_F(DisableFP16CompForQwenImageGatedResidualTest, AddWithoutMultiply_NoOp) {
    model = make_mvn_model(true);
}

TEST_F(DisableFP16CompForQwenImageGatedResidualTest, MultiplyFirst_Positive) {
    model = make_qwen_image_model(false, ov::element::f32, true);
    model_ref = make_qwen_image_model(true, ov::element::f32, true);
}

TEST_F(DisableFP16CompForQwenImageGatedResidualTest, TwoMultiplyInputs) {
    model = make_qwen_image_model(false, ov::element::f32, false, true);
    model_ref = make_qwen_image_model(true, ov::element::f32, false, true);
}

TEST_F(DisableFP16CompForQwenImageGatedResidualTest, FP16_NoOp) {
    model = make_qwen_image_model(false, ov::element::f16);
}

TEST_F(DisableFP16CompForDirectMultiplySinCosTest, Positive) {
    model = make_direct_sin_cos_model();
    model_ref = make_direct_sin_cos_model(true);
}

TEST_F(DisableFP16CompForDirectMultiplySinCosTest, WithoutCos_NoOp) {
    model = make_direct_sin_cos_model(false, ov::element::f32, 0);
}

TEST_F(DisableFP16CompForDirectMultiplySinCosTest, FP16_NoOp) {
    model = make_direct_sin_cos_model(false, ov::element::f16);
}

TEST_F(DisableFP16CompForDirectMultiplySinCosTest, MultipleCos) {
    model = make_direct_sin_cos_model(false, ov::element::f32, 2);
    model_ref = make_direct_sin_cos_model(true, ov::element::f32, 2);
}

TEST(DisableFP16CompForDirectMultiplySinCosPipelineTest, KeepsPhaseInFP32AndRotationInFP16) {
    auto model = make_rope_model();
    convert_to_f16(model);

    const std::map<std::string, ov::element::Type> expected{{"phase", ov::element::f32},
                                                            {"sin", ov::element::f32},
                                                            {"cos", ov::element::f32},
                                                            {"x_cos", ov::element::f16},
                                                            {"x_rot_sin", ov::element::f16},
                                                            {"rotated", ov::element::f16},
                                                            {"matmul", ov::element::f16}};
    ASSERT_EQ(named_output_types(model), expected);
}

TEST(DisableFP16CompForDirectMultiplySinCosPipelineTest, ConsumerAlreadyKeptInFP32ReadsTableDirectly) {
    auto model = make_rope_model(true);
    ov::pass::Manager manager;
    manager.register_pass<DisableFP16CompForDirectMultiplySinCos>();
    manager.run_passes(model);

    std::map<std::string, std::string> table_readers;
    for (const auto& op : model->get_ops()) {
        if (op->get_friendly_name() == "x_cos" || op->get_friendly_name() == "x_rot_sin")
            table_readers[op->get_friendly_name()] = op->get_input_node_ptr(1)->get_type_name();
    }
    const std::map<std::string, std::string> expected{{"x_cos", "Cos"}, {"x_rot_sin", "Convert"}};
    ASSERT_EQ(table_readers, expected);
}

TEST(DisableFP16CompForDirectMultiplySinCosPipelineTest, ConsumerMarkedAfterThePassReadsTableUnrounded) {
    auto model = make_reciprocal_model();
    // The division stays in FP32; only the model output is compressed, so expect the FP32 result rounded to FP16.
    const float expected = static_cast<float>(ov::float16(evaluate_reciprocal(model).first));
    convert_to_f16(model);
    ASSERT_EQ(evaluate_reciprocal(model), std::make_pair(expected, ov::element::Type(ov::element::f16)));
}

TEST(DisableFP16CompForDirectMultiplySinCosPipelineTest, ConsumerMarkedAfterThePassInIfBodyReadsTableUnrounded) {
    auto then_body = make_reciprocal_model();
    auto else_body = make_reciprocal_model();
    auto positions = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, 1});
    auto condition = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::PartialShape{});
    auto if_op = std::make_shared<ov::op::v8::If>(condition);
    if_op->set_then_body(then_body);
    if_op->set_else_body(else_body);
    if_op->set_input(positions, then_body->get_parameters()[0], else_body->get_parameters()[0]);
    auto output = if_op->set_output(then_body->get_results()[0], else_body->get_results()[0]);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{condition, positions});

    const float expected = static_cast<float>(ov::float16(evaluate_reciprocal(make_reciprocal_model()).first));
    convert_to_f16(model);
    const auto body = if_op->get_then_body();
    ASSERT_EQ(evaluate_reciprocal(body), std::make_pair(expected, ov::element::Type(ov::element::f16)));
}

TEST(DisableFP16CompForDirectMultiplySinCosPipelineTest, ConsumerKeptOnlyForF32ToF16ReadsTableDirectly) {
    auto [positions, sin] = make_sin_cos_phase();
    auto cos = std::make_shared<ov::op::v0::Cos>(sin->input_value(0));
    auto product = std::make_shared<ov::op::v1::Multiply>(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.0f}), cos);
    ov::disable_conversion(product, ov::element::f32, ov::element::f16);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{product, sin}, ov::ParameterVector{positions});

    convert_to_f16(model);
    model->validate_nodes_and_infer_types();
    const auto observed = std::make_pair(model->output(0).get_element_type(), std::string(product->get_input_node_ptr(1)->get_type_name()));
    ASSERT_EQ(observed, std::make_pair(ov::element::Type(ov::element::f32), std::string("Cos")));
}
