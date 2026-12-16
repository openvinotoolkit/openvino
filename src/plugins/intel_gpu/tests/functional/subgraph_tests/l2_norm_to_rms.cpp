// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_tensor_utils.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

#include "openvino/op/parameter.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_l2.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/runtime/properties.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <ostream>
#include <set>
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

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;

constexpr size_t hidden = 64;

// x / sqrt(ReduceSum(x^2, -1) + eps) * gamma, as the ONNX frontend lowers LpNormalization(p=2) followed by a scale
// (eps = FLT_EPSILON by default).
std::shared_ptr<ov::Node> l2_norm(const ov::Output<ov::Node>& x, const ov::Output<ov::Node>& gamma, float eps = 1.1920928955078125e-07f) {
    auto power = std::make_shared<v1::Power>(x, v0::Constant::create(ov::element::f32, {}, {2.f}));
    auto sum = std::make_shared<v1::ReduceSum>(power, v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}), true);
    auto add_eps = std::make_shared<v1::Add>(sum, v0::Constant::create(ov::element::f32, {}, {eps}));
    auto div = std::make_shared<v1::Divide>(x, std::make_shared<v0::Sqrt>(add_eps));
    return std::make_shared<v1::Multiply>(div, gamma);
}

// Non-uniform gamma 0.5 + 2 * i / width.
std::shared_ptr<ov::Node> constant_gamma(size_t width) {
    std::vector<float> gamma_values(width);
    for (size_t i = 0; i < width; ++i) {
        gamma_values[i] = 0.5f + 2.0f * static_cast<float>(i) / static_cast<float>(width);
    }
    return v0::Constant::create(ov::element::f32, ov::Shape{width}, gamma_values);
}

// The ONNX lowering of LpNormalization(p=2) with a constant gamma.
std::shared_ptr<ov::Node> onnx_l2_norm(const ov::Output<ov::Node>& x) {
    return l2_norm(x, constant_gamma(x.get_shape().back()));
}

// gamma = (Convert(u16 weight) - zp) * scale, as ONNX DequantizeLinear exports it.
std::shared_ptr<ov::Node> u16_dequantized_gamma(const std::vector<uint16_t>& q, uint16_t zero_point, float scale) {
    auto weight = std::make_shared<v0::Convert>(v0::Constant::create(ov::element::u16, {q.size()}, q), ov::element::f32);
    auto zp = std::make_shared<v0::Convert>(v0::Constant::create(ov::element::u16, {}, {zero_point}), ov::element::f32);
    return std::make_shared<v1::Multiply>(std::make_shared<v1::Subtract>(weight, zp), v0::Constant::create(ov::element::f32, {}, {scale}));
}

// "rms=<count> in=<input types> out=<type>" of the RMS layers of the compiled model ("rms=0" when not fused). A constant
// gamma is not an input of the runtime layer, so only a gamma computed at run time is shown.
std::string describe_rms(const ov::CompiledModel& compiled_model) {
    const auto rms = ov::test::GetNodesWithTypes(compiled_model.get_runtime_model(), {"rms"});
    std::ostringstream out;
    out << "rms=" << rms.size();
    if (rms.size() == 1) {
        out << " in=";
        for (size_t i = 0; i < rms[0]->get_input_size(); ++i) {
            out << (i == 0 ? "" : ",") << rms[0]->get_input_element_type(i);
        }
        out << " out=" << rms[0]->get_output_element_type(0);
    }
    return out.str();
}

// A static-shape model compiled for GPU with f16 inference precision (the plugin default; the test harness would select
// f32 for an f32 model) and without activations scaling (the default).
class L2NormToRMSStatic : public ov::test::SubgraphBaseStaticTest {
protected:
    void init(const std::shared_ptr<ov::Model>& model) {
        targetDevice = ov::test::utils::DEVICE_GPU;
        // A cache_dir left on the shared core by an earlier test can hold a blob of the model, whose inputs are other
        // Parameter nodes, so set_tensor fails. Restore the default (no model cache).
        core->set_property(ov::cache_dir(""));
        configuration[ov::hint::inference_precision.name()] = ov::element::f16;
        inType = outType = model->get_parameters()[0]->get_element_type();
        abs_threshold = 5e-3;
        rel_threshold = 1e-2;
        function = model;
    }
};

// Residual stream x0 + x1 + x2 + x3 (~100000, above f16) feeding an L2 norm, f16 inference: the RMS is marked, and
// ConvertPrecision keeps the residual stream in FP32 too.
class L2NormToRMSResidualOverflow : public L2NormToRMSStatic {
protected:
    static constexpr size_t num_inputs = 4;

    void SetUp() override {
        // Each branch is a MatMul (identity weight, so the values stay those of the inputs and fit in f16): only the
        // residual Adds, not a model input, make the norm residual-fed.
        const ov::Shape shape{1, 16, hidden};
        std::vector<float> identity(hidden * hidden, 0.f);
        for (size_t i = 0; i < hidden; ++i) {
            identity[i * hidden + i] = 1.f;
        }
        auto weight = v0::Constant::create(ov::element::f32, ov::Shape{hidden, hidden}, identity);
        ov::ParameterVector params;
        ov::Output<ov::Node> residual;
        for (size_t i = 0; i < num_inputs; ++i) {
            params.push_back(std::make_shared<v0::Parameter>(ov::element::f32, shape));
            auto branch = std::make_shared<v0::MatMul>(params.back(), weight);
            residual = i == 0 ? branch->output(0) : std::make_shared<v1::Add>(residual, branch)->output(0);
        }
        auto next = std::make_shared<v0::MatMul>(onnx_l2_norm(residual), weight);
        init(std::make_shared<ov::Model>(ov::OutputVector{next}, params, "L2NormToRMSResidualOverflow"));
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
// With a gamma dequantized from u16 weights up to 65535 (above the f16 range), gamma / sqrt(N) is folded from the
// dequantized values before the conversion to f16, so it stays finite.
class L2NormToRMSNonResidualF16 : public L2NormToRMSStatic, public testing::WithParamInterface<bool> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& obj) {
        return obj.param ? "U16DequantizedGamma" : "ConstantGamma";
    }

protected:
    void SetUp() override {
        const ov::Shape shape{1, 16, hidden};
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, shape);
        std::vector<float> weight_values(hidden * hidden);
        for (size_t i = 0; i < weight_values.size(); ++i) {
            weight_values[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 64.f;
        }
        auto weight = v0::Constant::create(ov::element::f32, ov::Shape{hidden, hidden}, weight_values);
        auto q = std::make_shared<v0::MatMul>(x, weight);
        std::shared_ptr<ov::Node> norm;
        if (GetParam()) {
            std::vector<uint16_t> weights(hidden, 40000);
            weights[0] = 65535;
            norm = l2_norm(q, u16_dequantized_gamma(weights, 127, 0.000855f));
        } else {
            norm = onnx_l2_norm(q);
        }
        auto next = std::make_shared<v0::MatMul>(norm, weight);
        init(std::make_shared<ov::Model>(ov::OutputVector{next}, ov::ParameterVector{x}, "L2NormToRMSNonResidualF16"));
    }

    void validate() override {
        ov::test::SubgraphBaseStaticTest::validate();
        EXPECT_EQ(describe_rms(compiledModel), "rms=1 in=f16 out=f16");
    }
};

TEST_P(L2NormToRMSNonResidualF16, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_L2NormToRMSNonResidualF16, L2NormToRMSNonResidualF16, ::testing::Bool(), L2NormToRMSNonResidualF16::getTestCaseName);

// Transpose -> last-axis L2 norm (eps 1e-3) -> inverse Transpose. The fusion runs after FoldRMSTransposes, which
// rebuilds an RMS without its FP32 mark: the norm stays an RMS in FP32.
class L2NormToRMSTransposed : public L2NormToRMSStatic {
protected:
    void SetUp() override {
        auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, hidden, 2, 2});
        auto to_last = std::make_shared<v1::Transpose>(x, v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 2, 3, 1}));
        auto norm = l2_norm(to_last, constant_gamma(hidden), 1e-3f);
        auto back = std::make_shared<v1::Transpose>(norm, v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 3, 1, 2}));
        init(std::make_shared<ov::Model>(ov::OutputVector{back}, ov::ParameterVector{x}, "L2NormToRMSTransposed"));
    }

    void validate() override {
        ov::test::SubgraphBaseStaticTest::validate();
        EXPECT_EQ(describe_rms(compiledModel), "rms=1 in=f32 out=f32");
    }
};

TEST_F(L2NormToRMSTransposed, smoke_Inference) {
    run();
}

// L2 norm (eps 1e-3) of a + b + r, where r is a ReduceMean RMS norm of c, which RMSFusion fuses. The L2 norm is fused
// after DisableFP16CompForGemma3RMSPattern (RMS(a + b + RMS(c))): otherwise the fused L2 norm would complete that
// pattern and keep the RMSFusion RMS of c in FP32. It stays f16; the L2 norm RMS is FP32.
class L2NormToRMSMixedOrigins : public L2NormToRMSStatic {
protected:
    void SetUp() override {
        ov::ParameterVector params;
        for (size_t i = 0; i < 3; ++i) {
            params.push_back(std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, hidden}));
        }
        const auto& c = params[2];
        auto square = std::make_shared<v1::Power>(c, v0::Constant::create(ov::element::f32, {}, {2.f}));
        auto mean = std::make_shared<v1::ReduceMean>(square, v0::Constant::create(ov::element::i64, {1}, {-1}), true);
        auto root = std::make_shared<v0::Sqrt>(std::make_shared<v1::Add>(mean, v0::Constant::create(ov::element::f32, {}, {1e-3f})));
        auto r = std::make_shared<v1::Multiply>(std::make_shared<v1::Divide>(c, root), v0::Constant::create(ov::element::f32, {hidden}, {0.5f}));
        auto residual = std::make_shared<v1::Add>(std::make_shared<v1::Add>(params[0], params[1]), r);
        init(std::make_shared<ov::Model>(ov::OutputVector{l2_norm(residual, constant_gamma(hidden), 1e-3f)}, params, "L2NormToRMSMixedOrigins"));
    }

    void validate() override {
        ov::test::SubgraphBaseStaticTest::validate();
        const auto rms = ov::test::GetNodesWithTypes(compiledModel.get_runtime_model(), {"rms"});
        ASSERT_EQ(rms.size(), 2);
        // The L2 norm RMS reads FP32, the RMSFusion RMS of c reads f16 (its output can be f32, with the Convert to the
        // FP32 residual Add fused in).
        std::multiset<std::string> input_types;
        for (const auto& node : rms) {
            input_types.insert(node->get_input_element_type(0).to_string());
        }
        EXPECT_EQ(input_types, (std::multiset<std::string>{"f16", "f32"}));
    }
};

TEST_F(L2NormToRMSMixedOrigins, smoke_Inference) {
    run();
}

// L2 norm of a residual stream a + b, with gamma = Convert(u16 model input) * scale (a weight shared as a model input):
// fused, and the RMS stays FP32 with both inference precisions. (With f16 the Convert of the u16 input becomes f16, as
// without the fusion: the FP32 mark does not propagate through a Convert of a non-constant input.)
class L2NormToRMSRuntimeU16Gamma : public L2NormToRMSStatic, public testing::WithParamInterface<ov::element::Type> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ov::element::Type>& obj) {
        return "inference_precision=" + obj.param.to_string();
    }

protected:
    void SetUp() override {
        auto a = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, hidden});
        auto b = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, hidden});
        auto q = std::make_shared<v0::Parameter>(ov::element::u16, ov::Shape{hidden});
        auto weight = std::make_shared<v0::Convert>(q, ov::element::f32);
        auto gamma = std::make_shared<v1::Multiply>(weight, v0::Constant::create(ov::element::f32, {}, {0.000855f}));
        auto norm = l2_norm(std::make_shared<v1::Add>(a, b), gamma);
        init(std::make_shared<ov::Model>(ov::OutputVector{norm}, ov::ParameterVector{a, b, q}, "L2NormToRMSRuntimeU16Gamma"));
        // Keep the u16 input: no conversion by the preprocessing.
        inType = ov::element::dynamic;
        configuration[ov::hint::inference_precision.name()] = GetParam();
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& func_inputs = function->inputs();
        for (size_t i = 0; i < func_inputs.size(); ++i) {
            // The u16 weights stay below the f16 max, which the Convert of the model input becomes with f16 inference.
            const auto gen = func_inputs[i].get_element_type() == ov::element::u16 ? ov::test::utils::InputGenerateData(1000, 40000, 1, 1)
                                                                                   : ov::test::utils::InputGenerateData(0, 10, 1, static_cast<int32_t>(i + 1));
            inputs.insert({func_inputs[i].get_node_shared_ptr(),
                           ov::test::utils::create_and_fill_tensor(func_inputs[i].get_element_type(), target_input_static_shapes[i], gen)});
        }
    }

    void validate() override {
        ov::test::SubgraphBaseStaticTest::validate();
        EXPECT_EQ(describe_rms(compiledModel), "rms=1 in=f32,f32 out=f32");
    }
};

TEST_P(L2NormToRMSRuntimeU16Gamma, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_L2NormToRMSRuntimeU16Gamma,
                         L2NormToRMSRuntimeU16Gamma,
                         ::testing::Values(ov::element::f16, ov::element::f32),
                         L2NormToRMSRuntimeU16Gamma::getTestCaseName);

// A residual-fed norm (FP32) with gamma dequantized from a u16 Constant with a zero point, as an ONNX DequantizeLinear
// exports it: gamma / sqrt(N) is folded from the dequantized values in f32, so the RMS gets their full precision.
// Folded after ConvertPrecision, the dequantized gamma would be stored in f16 first (11 of the 16 bits of the weight,
// a relative error up to 2^-12), which the tight thresholds catch.
class L2NormToRMSDequantizedGamma : public L2NormToRMSStatic {
protected:
    void SetUp() override {
        constexpr size_t n = 384;  // 1 / sqrt(384) is not an f16 value
        std::vector<uint16_t> q(n);
        for (size_t i = 0; i < n; ++i) {
            q[i] = static_cast<uint16_t>(39000 + 7 * i);
        }
        auto a = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, n});
        auto b = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, n});
        auto norm = l2_norm(std::make_shared<v1::Add>(a, b), u16_dequantized_gamma(q, 32768, 0.002838f));
        init(std::make_shared<ov::Model>(ov::OutputVector{norm}, ov::ParameterVector{a, b}, "L2NormToRMSDequantizedGamma"));
        abs_threshold = 1e-5;
        rel_threshold = 1e-5;
    }

    void validate() override {
        ov::test::SubgraphBaseStaticTest::validate();
        EXPECT_EQ(describe_rms(compiledModel), "rms=1 in=f32 out=f32");
    }
};

TEST_F(L2NormToRMSDequantizedGamma, smoke_Inference) {
    run();
}

enum class Floor { Clamp, MaxMin, Max };

// A channel-axis L2 norm x / Broadcast(floor(ReduceL2(x, axis 1)), ShapeOf(x)), as torch's F.normalize(x, dim=1)
// exports it, compiled for GPU: fused or not, and in which precision.
struct ChannelCase {
    std::string name;
    Floor floor;
    ov::element::Type inference_precision;
    std::string expected;  // see describe_rms
    double clip = static_cast<double>(std::numeric_limits<float>::max());
    ov::element::Type model_type = ov::element::f32;
};

void PrintTo(const ChannelCase& c, std::ostream* os) {
    *os << c.name;
}

class L2NormToRMSChannel : public L2NormToRMSStatic, public testing::WithParamInterface<ChannelCase> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ChannelCase>& obj) {
        return obj.param.name;
    }

protected:
    void SetUp() override {
        const auto& c = GetParam();
        constexpr float eps = 1e-12f;  // torch's F.normalize default
        auto x = std::make_shared<v0::Parameter>(c.model_type, ov::Shape{2, 32, 6, 10});
        ov::Output<ov::Node> norm = std::make_shared<v4::ReduceL2>(x, v0::Constant::create(ov::element::i64, {1}, {1}), true);
        if (c.floor == Floor::Clamp) {
            norm = std::make_shared<v0::Clamp>(norm, eps, c.clip);
        } else {
            norm = std::make_shared<v1::Maximum>(norm, v0::Constant::create(c.model_type, {}, {eps}));
            if (c.floor == Floor::MaxMin) {
                norm = std::make_shared<v1::Minimum>(norm, v0::Constant::create(c.model_type, {}, {c.clip}));
            }
        }
        norm = std::make_shared<v3::Broadcast>(norm, std::make_shared<v3::ShapeOf>(x));
        init(std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<v1::Divide>(x, norm)}, ov::ParameterVector{x}, "L2NormToRMSChannel"));
        configuration[ov::hint::inference_precision.name()] = c.inference_precision;
    }

    void validate() override {
        ov::test::SubgraphBaseStaticTest::validate();
        EXPECT_EQ(describe_rms(compiledModel), GetParam().expected);
    }
};

TEST_P(L2NormToRMSChannel, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_L2NormToRMSChannel,
                         L2NormToRMSChannel,
                         ::testing::Values(
                             // ONNX Clip(min = eps) exports Minimum(max, Maximum(eps, x))
                             ChannelCase{"MaxMin", Floor::MaxMin, ov::element::f16, "rms=1 in=f16 out=f16"},
                             // a bare Maximum floor, which MarkDivWithEps would keep in FP32: fused before it, the RMS runs in f16
                             ChannelCase{"Max", Floor::Max, ov::element::f16, "rms=1 in=f16 out=f16"},
                             ChannelCase{"Clamp", Floor::Clamp, ov::element::f16, "rms=1 in=f16 out=f16"},
                             ChannelCase{"MaxMinF32", Floor::MaxMin, ov::element::f32, "rms=1 in=f32 out=f32"},
                             // the clip is checked against the type of the model (f32), not the inference precision
                             ChannelCase{"MaxMinClip65500", Floor::MaxMin, ov::element::f16, "rms=0", 65500.0},
                             // an f16 model: nothing is converted, so an FP32 mark does not keep the norm in f32
                             ChannelCase{"NativeF16MaxMin", Floor::MaxMin, ov::element::f16, "rms=1 in=f16 out=f16", 65504.0, ov::element::f16}),
                         L2NormToRMSChannel::getTestCaseName);

}  // namespace
