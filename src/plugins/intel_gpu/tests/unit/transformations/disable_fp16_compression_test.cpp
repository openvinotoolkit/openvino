// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include <openvino/core/model.hpp>
#include <transformations/convert_precision.hpp>
#include <transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp>
#include <transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp>
#include <transformations/rt_info/disable_constant_folding.hpp>
#include <transformations/rt_info/disable_precision_conversion.hpp>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/loop.hpp"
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

std::shared_ptr<ov::Node> keep_f32(const std::shared_ptr<ov::Node>& node) {
    ov::disable_conversion(node, ov::element::f16);
    return node;
}

// The Convert that AlignMixedFP32FP16Types puts between a node kept in FP32 and a consumer that runs in FP16.
ov::Output<ov::Node> to_f16(const ov::Output<ov::Node>& value) {
    auto convert = std::make_shared<ov::op::v0::Convert>(value, ov::element::f16);
    ov::disable_constant_folding(convert);
    return convert;
}

// ConvertPrecision puts a Convert back to FP32 before each floating-point model output, which loses the output tensor
// name the test fixture checks, so each model output is a comparison.
ov::Output<ov::Node> as_mask(const ov::Output<ov::Node>& value) {
    auto zero = ov::op::v0::Constant::create(value.get_element_type(), ov::Shape{}, {0.0f});
    return std::make_shared<ov::op::v1::Greater>(value, zero);
}

// Tables for phase = positions * inv_freq, built at run time. With keep_in_fp32, the phase, its inputs and the tables
// carry the FP16 conversion mark.
struct SinCosTables {
    std::shared_ptr<ov::op::v0::Parameter> positions;
    std::shared_ptr<ov::op::v0::Sin> sin;
    std::shared_ptr<ov::op::v0::Cos> cos;
};

SinCosTables make_sin_cos_tables(const ov::Shape& positions_shape, const ov::Shape& inv_freq_shape, bool keep_in_fp32) {
    auto positions = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, positions_shape);
    auto positions_f32 = std::make_shared<ov::op::v0::Convert>(positions, ov::element::f32);
    auto inv_freq = ov::op::v0::Constant::create(ov::element::f32, inv_freq_shape, {0.01f});
    auto phase = std::make_shared<ov::op::v1::Multiply>(positions_f32, inv_freq);
    auto sin = std::make_shared<ov::op::v0::Sin>(phase);
    auto cos = std::make_shared<ov::op::v0::Cos>(phase);
    if (keep_in_fp32) {
        for (const auto& node : ov::NodeVector{positions_f32, inv_freq, phase, sin, cos}) {
            keep_f32(node);
        }
    }
    return {positions, sin, cos};
}

// A rotation by the tables followed by a MatMul.
std::shared_ptr<ov::Model> getRopeModel() {
    auto tables = make_sin_cos_tables(ov::Shape{1, 32, 1}, ov::Shape{1, 1, 16}, false);
    auto x = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 32, 16}, {0.5f});
    auto x_rot = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 32, 16}, {-0.5f});
    auto rotated =
        std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(x, tables.cos), std::make_shared<ov::op::v1::Multiply>(x_rot, tables.sin));
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16, 16}, {0.1f});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(rotated, weights);
    return std::make_shared<ov::Model>(ov::OutputVector{as_mask(matmul)}, ov::ParameterVector{tables.positions});
}

// The phase and the tables stay in FP32; the rotation and the MatMul run in FP16 and read the tables through Converts.
std::shared_ptr<ov::Model> getRopeModelRef() {
    auto tables = make_sin_cos_tables(ov::Shape{1, 32, 1}, ov::Shape{1, 1, 16}, true);
    auto x = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 32, 16}, {0.5f});
    auto x_rot = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 32, 16}, {-0.5f});
    auto rotated = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(x, to_f16(tables.cos)),
                                                     std::make_shared<ov::op::v1::Multiply>(x_rot, to_f16(tables.sin)));
    auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{16, 16}, {0.1f});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(rotated, weights);
    return std::make_shared<ov::Model>(ov::OutputVector{as_mask(matmul)}, ov::ParameterVector{tables.positions});
}

// 1 / Maximum(1 - Cos, 1e-12), which MarkSugraphsToKeepInMixedPrecision keeps in FP32, next to a MatMul on Cos.
std::shared_ptr<ov::Model> getReciprocalModel() {
    auto tables = make_sin_cos_tables(ov::Shape{1, 1}, ov::Shape{}, false);
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {1.0f});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(tables.cos, weights);
    auto one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-12f});
    auto denominator = std::make_shared<ov::op::v1::Maximum>(std::make_shared<ov::op::v1::Subtract>(one, tables.cos), eps);
    auto reciprocal = std::make_shared<ov::op::v1::Divide>(one, denominator);
    return std::make_shared<ov::Model>(ov::OutputVector{as_mask(reciprocal), as_mask(matmul), as_mask(tables.sin)}, ov::ParameterVector{tables.positions});
}

// The division reads Cos directly in FP32; the MatMul and the comparisons run in FP16 behind Converts.
std::shared_ptr<ov::Model> getReciprocalModelRef() {
    auto tables = make_sin_cos_tables(ov::Shape{1, 1}, ov::Shape{}, true);
    auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1}, {1.0f});
    auto matmul = std::make_shared<ov::op::v0::MatMul>(to_f16(tables.cos), weights);
    auto one = keep_f32(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f}));
    auto eps = keep_f32(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-12f}));
    auto one_minus_cos = keep_f32(std::make_shared<ov::op::v1::Subtract>(one, tables.cos));
    auto denominator = keep_f32(std::make_shared<ov::op::v1::Maximum>(one_minus_cos, eps));
    auto reciprocal = keep_f32(std::make_shared<ov::op::v1::Divide>(one, denominator));
    return std::make_shared<ov::Model>(ov::OutputVector{as_mask(to_f16(reciprocal)), as_mask(matmul), as_mask(to_f16(tables.sin))},
                                       ov::ParameterVector{tables.positions});
}

// The body run once by a Loop, with its first output as the model output. The test fixture compares Loop bodies, not
// If bodies.
std::shared_ptr<ov::Model> make_loop_model(const std::shared_ptr<ov::Model>& body) {
    auto keep_going = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true});
    body->add_results({std::make_shared<ov::op::v0::Result>(keep_going)});
    auto positions = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, body->get_parameters()[0]->get_shape());
    auto trip_count = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto execute = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true});
    auto loop = std::make_shared<ov::op::v5::Loop>(trip_count, execute);
    loop->set_function(body);
    loop->set_special_body_ports({-1, static_cast<int64_t>(body->get_results().size() - 1)});
    loop->set_invariant_input(body->get_parameters()[0], positions);
    auto output = loop->get_iter_value(body->get_results()[0], -1);
    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{positions});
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

// The FP16 conversion as the GPU plugin runs it, with the pass between the marking and the alignment.
class DisableFP16CompForDirectMultiplySinCosPipelineTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::MarkSugraphsToKeepInMixedPrecision>();
        manager.register_pass<DisableFP16CompForDirectMultiplySinCos>();
        manager.register_pass<ov::pass::AlignMixedFP32FP16Types>();
        manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                          type_to_fuse_map{},
                                                          true,   // keep_precision_sensitive_in_fp32
                                                          false,  // convert_input_output_precision
                                                          true);  // store_original_precision_as_rt_attribute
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

TEST_F(DisableFP16CompForDirectMultiplySinCosPipelineTest, RotationRunsInFP16) {
    model = getRopeModel();
    model_ref = getRopeModelRef();
}

TEST_F(DisableFP16CompForDirectMultiplySinCosPipelineTest, ConsumerKeptInFP32ReadsTableDirectly) {
    model = getReciprocalModel();
    model_ref = getReciprocalModelRef();
}

TEST_F(DisableFP16CompForDirectMultiplySinCosPipelineTest, ConsumerKeptInFP32ReadsTableDirectlyInLoopBody) {
    model = make_loop_model(getReciprocalModel());
    model_ref = make_loop_model(getReciprocalModelRef());
}
