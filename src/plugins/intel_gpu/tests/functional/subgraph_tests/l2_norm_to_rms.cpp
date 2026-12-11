// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_tensor_utils.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

#include "openvino/op/parameter.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/runtime/properties.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <ostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {
using ov::test::InputShape;

/*
 * The L2-normalization form of RMS norm produced by ONNX LpNormalization(p=2) exports:
 *
 *      Input(F32)      Const(F32)
 *           \            /
 *            Power(F32)  (x^2)
 *                |    Const(I64 axes=[-1])
 *                |       /
 *           ReduceSum(F32, keep_dims=true)
 *                |    Const(F32 eps)
 *                |      /
 *               Add(F32)
 *                |
 *              Sqrt(F32)
 *                |   \
 *   Input(F32) ->  Divide(F32)
 *                   |       \
 *                   |   Parameter gamma (F32)
 *                   |       /
 *                 Multiply(F32)
 *
 * ov::intel_gpu::L2NormToRMS rewrites it into a single RMS op
 * (RMS(x, gamma/sqrt(n), eps/n)). These tests exercise that rewrite end-to-end
 * on GPU against the CPU reference.
 */

enum class L2NormCase {
    // gamma is a proper last-axis scale: {N}
    Plain,
    // gamma product equals N but broadcasts along a non-last axis: {N,1}
    GammaColumn,
    // rank-6 activations, the rms primitive has no bfwzyx implementation
    RankSix,
};

using L2NormToRMSParams = std::tuple<L2NormCase,  // pattern variant
                                     std::vector<InputShape>,  // input shapes for {x, gamma}
                                     ov::element::Type>;       // input precision

class L2NormToRMS : public testing::WithParamInterface<L2NormToRMSParams>,
                    virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<L2NormToRMSParams>& obj) {
        const auto& [l2_case, input_shapes, input_precision] = obj.param;

        std::ostringstream result;
        switch (l2_case) {
        case L2NormCase::Plain: result << "Plain_"; break;
        case L2NormCase::GammaColumn: result << "GammaColumn_"; break;
        case L2NormCase::RankSix: result << "RankSix_"; break;
        }
        result << "IS=(";
        for (const auto& shape : input_shapes) {
            result << ov::test::utils::partialShape2str({shape.first}) << "_";
        }
        result << ")_TS=";
        for (const auto& shape : input_shapes) {
            result << "(";
            if (!shape.second.empty()) {
                auto itr = shape.second.begin();
                do {
                    result << ov::test::utils::vec2str(*itr);
                } while (++itr != shape.second.end() && result << "_");
            }
            result << ")_";
        }
        result << "input_precision=" << input_precision;
        return result.str();
    }

protected:
    L2NormCase l2_case = L2NormCase::Plain;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;

        const auto& [l2case, input_shapes, input_precision] = GetParam();
        l2_case = l2case;

        init_input_shapes(input_shapes);

        inType = outType = input_precision;

        // tolerances are chosen so that the f16-output rounding of the fused RMS
        // (<= ~2e-4 here) stays green, while a broadcast-semantics mismatch (observed ~0.35) fails
        abs_threshold = 5e-3;
        rel_threshold = 1e-2;

        function = init_subgraph(inputDynamicShapes, input_precision);
    }

    std::shared_ptr<ov::Model> init_subgraph(const std::vector<ov::PartialShape>& input_shapes,
                                             const ov::element::Type& precision) {
        auto x = std::make_shared<ov::op::v0::Parameter>(precision, input_shapes[0]);
        auto gamma = std::make_shared<ov::op::v0::Parameter>(precision, input_shapes[1]);

        // x^2
        auto power_const = ov::op::v0::Constant::create(precision, {}, {2.f});
        auto power = std::make_shared<ov::op::v1::Power>(x, power_const);

        // ReduceSum(x^2, axes=[-1], keep_dims=true)
        auto axes_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto sum = std::make_shared<ov::op::v1::ReduceSum>(power, axes_const, true);

        // Sqrt(ReduceSum + eps)
        auto eps = ov::op::v0::Constant::create(precision, {}, {1e-6f});
        auto add_eps = std::make_shared<ov::op::v1::Add>(sum, eps);
        auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add_eps);

        // x / Sqrt(ReduceSum + eps) * gamma
        auto div = std::make_shared<ov::op::v1::Divide>(x, sqrt);
        auto mul = std::make_shared<ov::op::v1::Multiply>(div, gamma);

        auto model = std::make_shared<ov::Model>(ov::OutputVector{mul}, ov::ParameterVector{x, gamma}, "L2NormToRMS");
        model->get_parameters()[0]->set_friendly_name("x");
        model->get_parameters()[1]->set_friendly_name("gamma");
        return model;
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& funcInputs = function->inputs();

        auto x_tensor = ov::test::utils::create_and_fill_tensor(funcInputs[0].get_element_type(), targetInputStaticShapes[0]);
        inputs.insert({funcInputs[0].get_node_shared_ptr(), x_tensor});

        // Distinct per-index gamma values: for GammaColumn the row- and column-wise
        // broadcast interpretations cannot coincide (a uniform gamma would mask the bug).
        auto gamma_tensor = ov::Tensor(funcInputs[1].get_element_type(), targetInputStaticShapes[1]);
        const size_t count = gamma_tensor.get_size();
        const auto fill = [&](auto* data_ptr) {
            using T = std::decay_t<std::remove_pointer_t<decltype(data_ptr)>>;
            for (size_t i = 0; i < count; ++i) {
                data_ptr[i] = static_cast<T>(0.5f + 2.0f * static_cast<float>(i) / static_cast<float>(count));
            }
        };
        if (gamma_tensor.get_element_type() == ov::element::f16) {
            fill(gamma_tensor.data<ov::float16>());
        } else {
            fill(gamma_tensor.data<float>());
        }
        inputs.insert({funcInputs[1].get_node_shared_ptr(), gamma_tensor});
    }
};

TEST_P(L2NormToRMS, Inference) {
    run();
}

// Plain gamma {N} over {1,3,48}: the fused RMS must reproduce the decomposed form.
// x: 48 last dim -> n/8 = 6 <= max work group size, gamma size 48 == n -> the pass is expected to fire.
const std::vector<InputShape> input_shapes_plain = {
    {{1, 3, 48}, {{1, 3, 48}}},
    {{48}, {{48}}},
};

// gamma {48,1} over x {1,48,48}: same element count as the last dim, so the pass fires,
// but the original Multiply broadcasts gamma along axis 1 (per-row scale), while RMS
// consumes gamma as a flat vector along the normalized axis (per-column scale).
const std::vector<InputShape> input_shapes_gamma_column = {
    {{1, 48, 48}, {{1, 48, 48}}},
    {{48, 1}, {{48, 1}}},
};

// Rank-6 activations: rms has no bfwzyx implementation; the fused graph must still
// compile (either the pass declines the pattern or the plugin falls back), and must match CPU.
const std::vector<InputShape> input_shapes_rank_six = {
    {{1, 1, 1, 1, 4, 16}, {{1, 1, 1, 1, 4, 16}}},
    {{16}, {{16}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_L2NormToRMS_plain,
                         L2NormToRMS,
                         ::testing::Combine(::testing::Values(L2NormCase::Plain),
                                            ::testing::Values(input_shapes_plain),
                                            ::testing::Values(ov::element::f32)),
                         L2NormToRMS::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_L2NormToRMS_gamma_column,
                         L2NormToRMS,
                         ::testing::Combine(::testing::Values(L2NormCase::GammaColumn),
                                            ::testing::Values(input_shapes_gamma_column),
                                            ::testing::Values(ov::element::f32)),
                         L2NormToRMS::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_L2NormToRMS_rank_six,
                         L2NormToRMS,
                         ::testing::Combine(::testing::Values(L2NormCase::RankSix),
                                            ::testing::Values(input_shapes_rank_six),
                                            ::testing::Values(ov::element::f32)),
                         L2NormToRMS::getTestCaseName);

// The ONNX LpNormalization(p=2) lowering with FLT_EPSILON, as the ONNX frontend produces it, followed by a gamma.
std::shared_ptr<ov::Node> onnx_l2_norm(const ov::Output<ov::Node>& x) {
    const auto width = x.get_shape().back();
    auto power = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
    auto sum = std::make_shared<ov::op::v1::ReduceSum>(power, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}), true);
    auto add_eps = std::make_shared<ov::op::v1::Add>(sum, ov::op::v0::Constant::create(ov::element::f32, {}, {1.1920928955078125e-07f}));
    auto div = std::make_shared<ov::op::v1::Divide>(x, std::make_shared<ov::op::v0::Sqrt>(add_eps));
    std::vector<float> gamma_values(width);
    for (size_t i = 0; i < width; ++i) {
        gamma_values[i] = 0.5f + 2.0f * static_cast<float>(i) / static_cast<float>(width);
    }
    return std::make_shared<ov::op::v1::Multiply>(div, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{width}, gamma_values));
}

// Residual stream x0 + x1 + x2 + x3 (~100000, above f16) feeding an L2 norm, f16 inference: the RMS is marked, and
// ConvertPrecision keeps the residual stream in FP32 too.
class L2NormToRMSResidualOverflow : public ov::test::SubgraphBaseStaticTest {
protected:
    static constexpr size_t num_inputs = 4;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f16});
        // Without activations scaling, as in L2NormToRMSNonResidualF16: with it, the norm is fused only after
        // ConvertPrecision and the test would not check the early FP32 mark.
        configuration.insert({ov::hint::activations_scale_factor.name(), -1.f});
        // A cache_dir left on the shared core by an earlier test can hold a blob of this model, whose inputs are other
        // Parameter nodes, so set_tensor fails. Restore the default (no model cache).
        core->set_property(ov::cache_dir(""));
        inType = outType = ov::element::f32;
        abs_threshold = 5e-3;
        rel_threshold = 1e-2;

        // Each branch is a MatMul (identity weight, so the values stay those of the inputs and fit in f16): only the
        // residual Adds, not a model input, make the norm residual-fed.
        const ov::Shape shape{1, 16, 64};
        std::vector<float> identity(shape.back() * shape.back(), 0.f);
        for (size_t i = 0; i < shape.back(); ++i) {
            identity[i * shape.back() + i] = 1.f;
        }
        auto weight = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{shape.back(), shape.back()}, identity);
        ov::ParameterVector params;
        ov::Output<ov::Node> residual;
        for (size_t i = 0; i < num_inputs; ++i) {
            params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape));
            auto branch = std::make_shared<ov::op::v0::MatMul>(params.back(), weight);
            residual = i == 0 ? branch->output(0) : std::make_shared<ov::op::v1::Add>(residual, branch)->output(0);
        }
        // A MatMul after the norm, as in a model: a norm that is a model output stays in FP32 for that reason alone.
        auto next = std::make_shared<ov::op::v0::MatMul>(onnx_l2_norm(residual), weight);
        function = std::make_shared<ov::Model>(ov::OutputVector{next}, params, "L2NormToRMSResidualOverflow");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& func_inputs = function->inputs();
        for (size_t i = 0; i < func_inputs.size(); ++i) {
            const ov::test::utils::InputGenerateData gen(20000, 10000, 1, static_cast<int32_t>(i + 1));
            inputs.insert({func_inputs[i].get_node_shared_ptr(),
                           ov::test::utils::create_and_fill_tensor(func_inputs[i].get_element_type(), target_input_static_shapes[i], gen)});
        }
    }

    // The norm is fused, and the RMS reads the residual stream in FP32.
    void validate() override {
        ov::test::SubgraphBaseStaticTest::validate();
        // Comparing outputs alone also passes when the norm is not fused, so the fusion is checked too.
        const auto rms = ov::test::GetNodesWithTypes(compiledModel.get_runtime_model(), {"rms"});
        ASSERT_EQ(rms.size(), 1);
        EXPECT_EQ(rms[0]->get_input_element_type(0), ov::element::f32);
    }
};

TEST_F(L2NormToRMSResidualOverflow, smoke_Inference) {
    run();
}

// q/k-norm-like L2 norm between two MatMuls, f16 inference: the RMS runs in f16 (in FP32 the latency gain is lost).
class L2NormToRMSNonResidualF16 : public ov::test::SubgraphBaseStaticTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f16});
        // Without activations scaling (the default), which an earlier test can leave enabled on the shared core: the
        // early fusion is not registered with it.
        configuration.insert({ov::hint::activations_scale_factor.name(), -1.f});
        inType = outType = ov::element::f32;
        abs_threshold = 5e-3;
        rel_threshold = 1e-2;

        const ov::Shape shape{1, 16, 64};
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        std::vector<float> weight_values(shape.back() * shape.back());
        for (size_t i = 0; i < weight_values.size(); ++i) {
            weight_values[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 64.f;
        }
        auto weight = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{shape.back(), shape.back()}, weight_values);
        auto q = std::make_shared<ov::op::v0::MatMul>(x, weight);
        auto next = std::make_shared<ov::op::v0::MatMul>(onnx_l2_norm(q), weight);
        function = std::make_shared<ov::Model>(ov::OutputVector{next}, ov::ParameterVector{x}, "L2NormToRMSNonResidualF16");
    }

    void validate() override {
        ov::test::SubgraphBaseStaticTest::validate();
        const auto rms = ov::test::GetNodesWithTypes(compiledModel.get_runtime_model(), {"rms"});
        ASSERT_EQ(rms.size(), 1);
        EXPECT_EQ(rms[0]->get_input_element_type(0), ov::element::f16);
        EXPECT_EQ(rms[0]->get_output_element_type(0), ov::element::f16);
    }
};

TEST_F(L2NormToRMSNonResidualF16, smoke_Inference) {
    run();
}

// A q/k-norm-like L2 norm scaled to 2^-28 as a model output, f16 inference: 0 in f16, so a projection norm that
// reaches a model output stays in FP32, as the decomposed norm did.
class L2NormToRMSProjectionScaleProduct : public ov::test::SubgraphBaseStaticTest {
protected:
    static constexpr size_t width = 64;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f16});
        configuration.insert({ov::hint::activations_scale_factor.name(), -1.f});
        inType = outType = ov::element::f32;

        std::vector<float> identity(width * width, 0.f);
        for (size_t i = 0; i < width; ++i) {
            identity[i * width + i] = 1.f;
        }
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, width});
        auto q = std::make_shared<ov::op::v0::MatMul>(x, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{width, width}, identity));
        auto power = std::make_shared<ov::op::v1::Power>(q, ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
        auto sum = std::make_shared<ov::op::v1::ReduceSum>(power, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}), true);
        auto add_eps = std::make_shared<ov::op::v1::Add>(sum, ov::op::v0::Constant::create(ov::element::f32, {}, {1e-6f}));
        auto div = std::make_shared<ov::op::v1::Divide>(q, std::make_shared<ov::op::v0::Sqrt>(add_eps));
        auto norm = std::make_shared<ov::op::v1::Multiply>(div, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{width}, {std::ldexp(1.f, -11)}));
        auto scaled = std::make_shared<ov::op::v1::Multiply>(norm, ov::op::v0::Constant::create(ov::element::f32, {}, {std::ldexp(1.f, -14)}));
        function = std::make_shared<ov::Model>(ov::OutputVector{scaled}, ov::ParameterVector{x}, "L2NormToRMSProjectionScaleProduct");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto param = function->get_parameters()[0];
        ov::Tensor ones(param->get_element_type(), target_input_static_shapes[0]);
        std::fill_n(ones.data<float>(), ones.get_size(), 1.f);
        inputs.insert({param, ones});
    }

    // Relative check only: an absolute tolerance would accept 0. The norm left decomposed would also give 2^-28
    // (MarkDivWithEps keeps it in FP32), so the fusion is checked too.
    void validate() override {
        const auto outputs = get_plugin_outputs();
        ASSERT_EQ(outputs.size(), 1);
        const auto& output = outputs[0];
        ASSERT_EQ(output.get_element_type(), ov::element::f32);
        const auto rms = ov::test::GetNodesWithTypes(compiledModel.get_runtime_model(), {"rms"});
        ASSERT_EQ(rms.size(), 1);
        EXPECT_EQ(rms[0]->get_input_element_type(0), ov::element::f32);
        const float expected = std::ldexp(1.f, -28);
        const auto* values = output.data<const float>();
        for (size_t i = 0; i < output.get_size(); ++i) {
            ASSERT_NEAR(values[i], expected, expected * 1e-2f) << "element " << i;
        }
    }
};

TEST_F(L2NormToRMSProjectionScaleProduct, smoke_Inference) {
    run();
}

// An input feeding an L2 norm and a Multiply by a negative scalar, with activations scaling: MulShareTransformation may
// move an RMS input to that sibling without checking the sign of the scale, so the norm must not be an RMS then.
class L2NormToRMSActivationsScaling : public ov::test::SubgraphBaseStaticTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        configuration.insert({ov::hint::inference_precision.name(), ov::element::f16});
        configuration.insert({ov::hint::activations_scale_factor.name(), 8.f});
        inType = outType = ov::element::f16;
        abs_threshold = 5e-3;
        rel_threshold = 1e-2;

        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 16, 64});
        auto norm = onnx_l2_norm(std::make_shared<ov::op::v0::Convert>(x, ov::element::f32));
        auto scaled = std::make_shared<ov::op::v1::Multiply>(x, ov::op::v0::Constant::create(ov::element::f16, {}, {-2.f}));
        function = std::make_shared<ov::Model>(ov::OutputVector{norm, scaled}, ov::ParameterVector{x}, "L2NormToRMSActivationsScaling");
    }
};

TEST_F(L2NormToRMSActivationsScaling, smoke_Inference) {
    run();
}
}  // namespace
