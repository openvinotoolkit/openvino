// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_test_classes/subgraph/activations_scaling.hpp"

#include <algorithm>
#include <limits>
#include <sstream>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "functional_test_utils/skip_tests_config.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::test {
namespace {

ov::Output<ov::Node> make_rms_norm(const ov::Output<ov::Node>& x, size_t hidden_size, bool with_gamma = true) {
    auto square =
        std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.F}));
    auto mean =
        std::make_shared<ov::op::v1::ReduceMean>(square,
                                                 ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}),
                                                 true);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6F});
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(std::make_shared<ov::op::v1::Add>(mean, eps));
    auto div = std::make_shared<ov::op::v1::Divide>(x, sqrt);
    if (!with_gamma) {
        return div;
    }
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{hidden_size}, {1.F});
    return std::make_shared<ov::op::v1::Multiply>(div, gamma);
}

}  // namespace

void ActivationsScalingTestBase::init_config(const std::string& device, float scale_factor) {
    targetDevice = device;
    m_scale_factor = scale_factor;
    configuration.insert(ov::hint::inference_precision(ov::element::f16));
    configuration.insert(ov::hint::activations_scale_factor(scale_factor));
}

void ActivationsScalingTestBase::run_cached() {
    SKIP_IF_CURRENT_TEST_IS_DISABLED();
    const std::string cache_dir = ov::test::utils::generateTestFilePrefix() + "_activations_scaling_cache";
    auto remove_cache = [&cache_dir]() {
        ov::test::utils::removeFilesWithExt(cache_dir, "blob");
        ov::test::utils::removeFilesWithExt(cache_dir, "cl_cache");
        ov::test::utils::removeDir(cache_dir);
    };
    remove_cache();
    configuration.insert(ov::cache_dir(cache_dir));
    compile_model();  // exports the blob
    run();            // imports it
    EXPECT_TRUE(compiledModel.get_property(ov::loaded_from_cache));
    EXPECT_EQ(compiledModel.get_property(ov::hint::activations_scale_factor), m_scale_factor);
    remove_cache();
}

// T5-like block, the second MatMul output exceeds the f16 range. Like T5's attention mask, a Broadcast
// takes its target shape from ShapeOf(RMSNorm), so ActivationsScaling also processes the shape subgraph.
//
//       input
//         │
//   ┌─────┴─────┐
//   │        RMSNorm ──────► ShapeOf
//   │           │               │
//   │        MatMul      Gather(batch, seq)
//   │           │               │
//   │         Gelu           Concat
//   │           │               │
//   │        MatMul        Broadcast(mask)
//   │           │               │
//   └────Add────┘            Result
//         │
//      RMSNorm
//         │
//       Result
std::string ActivationsScalingResidualRMS::getTestCaseName(
    const testing::TestParamInfo<ActivationsScalingResidualRMSParams>& obj) {
    const auto& [scale_factor, with_gamma, device] = obj.param;
    std::ostringstream result;
    result << "scale_factor=" << scale_factor << "_gamma=" << with_gamma << "_device=" << device;
    return result.str();
}

void ActivationsScalingResidualRMS::SetUp() {
    const auto& [scale_factor, with_gamma, device] = GetParam();
    init_config(device, scale_factor);
    abs_threshold = 0.05;
    rel_threshold = 0.05;

    constexpr size_t hidden_size = 64;
    constexpr size_t inter_size = 256;
    init_input_shapes({{{-1, -1, hidden_size}, {{1, 8, hidden_size}, {2, 5, hidden_size}}}});

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
    auto norm0 = make_rms_norm(input, hidden_size, with_gamma);
    // positive weights in [0.5, 1.5] and [4, 12]: each matmul1 output is ~1e5, above the f16 range
    auto weights0 = ov::test::utils::make_constant(ov::element::f32,
                                                   ov::Shape{hidden_size, inter_size},
                                                   ov::test::utils::InputGenerateData(0.5, 1, 1000, 1));
    auto matmul0 = std::make_shared<ov::op::v0::MatMul>(norm0, weights0);
    auto gelu = std::make_shared<ov::op::v7::Gelu>(matmul0);
    auto shape = std::make_shared<ov::op::v3::ShapeOf>(norm0);
    auto batch = std::make_shared<ov::op::v8::Gather>(shape,
                                                      ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
                                                      ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
    auto seq = std::make_shared<ov::op::v1::Reshape>(
        std::make_shared<ov::op::v8::Gather>(shape,
                                             ov::op::v0::Constant::create(ov::element::i64, {}, {1}),
                                             ov::op::v0::Constant::create(ov::element::i64, {}, {0})),
        ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
        false);
    auto mask_shape = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{batch, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}), seq, seq},
        0);
    auto mask = std::make_shared<ov::op::v3::Broadcast>(ov::op::v0::Constant::create(ov::element::f32, {1}, {1.F}),
                                                        mask_shape,
                                                        ov::op::BroadcastType::BIDIRECTIONAL);
    auto weights1 = ov::test::utils::make_constant(ov::element::f32,
                                                   ov::Shape{inter_size, hidden_size},
                                                   ov::test::utils::InputGenerateData(4, 8, 1000, 2));
    auto matmul1 = std::make_shared<ov::op::v0::MatMul>(gelu, weights1);
    auto residual = std::make_shared<ov::op::v1::Add>(input, matmul1);
    auto norm1 = make_rms_norm(residual, hidden_size, with_gamma);
    function = std::make_shared<ov::Model>(ov::OutputVector{norm1, mask},
                                           ov::ParameterVector{input},
                                           "ActivationsScalingResidualRMS");
}

void ActivationsScalingResidualRMS::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    inputs.clear();
    const auto param = function->inputs()[0];
    // positive values, so the MatMul outputs do not cancel out
    auto tensor = ov::test::utils::create_and_fill_tensor(param.get_element_type(),
                                                          targetInputStaticShapes[0],
                                                          ov::test::utils::InputGenerateData(1, 10, 1, 1));
    inputs.insert({param.get_node_shared_ptr(), tensor});
}

//                input
//               /     \_
//         MatMul      MatMul
//            |           |
//           Add         Add
//            |           |
//         Variadic    Reshape
//          Split         |
//         /     \    Transpose
//       Add      \       |
//       /         \      |
//   Reshape    Reshape   |
//      |          |      |
// Transpose   Transpose /
//    |    \   /        /
//    |     Add        /
//    |    /   \      /
//   Concat     Concat
//         \   /
//          Add
//           |
//        Output
std::string ActivationsScalingQKV::getTestCaseName(const testing::TestParamInfo<ActivationsScalingQKVParams>& obj) {
    const auto& [input_shape, weights_shapes, device] = obj.param;
    std::ostringstream result;
    result << "IS=" << ov::test::utils::partialShape2str({input_shape.first}) << "_TS=";
    for (const auto& shape : input_shape.second) {
        result << ov::test::utils::vec2str(shape) << "_";
    }
    result << "WS=";
    for (const auto& shape : weights_shapes) {
        result << ov::test::utils::vec2str(shape) << "_";
    }
    result << "device=" << device;
    return result.str();
}

void ActivationsScalingQKV::SetUp() {
    const auto& [input_shape, weights_shapes, device] = GetParam();
    init_config(device, 4.3F);
    init_input_shapes({input_shape});
    const auto precision = ov::element::f16;
    inType = outType = precision;
    abs_threshold = 1.0F;

    auto make_const = [&](const ov::Shape& shape) {
        return std::make_shared<ov::op::v0::Constant>(
            ov::test::utils::create_and_fill_tensor(precision,
                                                    shape,
                                                    ov::test::utils::InputGenerateData(-1, 2, 1357, 1)));
    };

    ov::ParameterVector params{std::make_shared<ov::op::v0::Parameter>(precision, inputDynamicShapes[0])};
    auto matmul0 = std::make_shared<ov::op::v0::MatMul>(params[0], make_const(weights_shapes[0]), false, false);
    auto matmul1 = std::make_shared<ov::op::v0::MatMul>(params[0], make_const(weights_shapes[1]), false, false);
    auto add0 = std::make_shared<ov::op::v1::Add>(matmul0, make_const({weights_shapes[0][1]}));
    auto add1 = std::make_shared<ov::op::v1::Add>(matmul1, make_const({weights_shapes[1][1]}));

    const auto last_size0 = static_cast<int32_t>(weights_shapes[0][1]);
    auto variadic_split0 = std::make_shared<ov::op::v1::VariadicSplit>(
        add0,
        ov::op::v0::Constant::create(ov::element::i32, {1}, {2}),
        ov::op::v0::Constant::create(ov::element::i32, {2}, {last_size0 / 2, last_size0 / 2}));
    auto add00 = std::make_shared<ov::op::v1::Add>(variadic_split0->output(0), make_const({weights_shapes[0][1] / 2}));

    const std::vector<int32_t> reshape_target_shape = {0, -1, 16, last_size0 / 32};
    auto reshape_const =
        ov::op::v0::Constant::create(ov::element::i32, {reshape_target_shape.size()}, reshape_target_shape);
    auto reshape0 = std::make_shared<ov::op::v1::Reshape>(add00, reshape_const, true);
    auto reshape1 = std::make_shared<ov::op::v1::Reshape>(variadic_split0->output(1), reshape_const, true);
    auto reshape2 = std::make_shared<ov::op::v1::Reshape>(add1, reshape_const, true);

    auto transpose_const = ov::op::v0::Constant::create(ov::element::i32, {4}, {0, 2, 1, 3});
    auto transpose0 = std::make_shared<ov::op::v1::Transpose>(reshape0, transpose_const);
    auto transpose1 = std::make_shared<ov::op::v1::Transpose>(reshape1, transpose_const);
    auto transpose2 = std::make_shared<ov::op::v1::Transpose>(reshape2, transpose_const);

    auto add12 = std::make_shared<ov::op::v1::Add>(transpose1, transpose2);
    auto concat0 = std::make_shared<ov::op::v0::Concat>(ov::NodeVector{transpose0, add12}, 0);
    auto concat1 = std::make_shared<ov::op::v0::Concat>(ov::NodeVector{add12, transpose2}, 0);
    auto add = std::make_shared<ov::op::v1::Add>(concat0, concat1);

    function = std::make_shared<ov::Model>(ov::OutputVector{add}, params, "ActivationsScalingQKV");
}

void ActivationsScalingQKV::validate() {
    SubgraphBaseTest::validate();
    // no floating point layer may fall back from the f16 model precision
    for (const auto& op : compiledModel.get_runtime_model()->get_ordered_ops()) {
        const auto type = op->get_output_element_type(0);
        if (type.is_real()) {
            ASSERT_EQ(type, ov::element::f16) << op->get_friendly_name() << " runs in " << type;
        }
    }
}

// Convolution followed by an RMS norm over the feature axis, as in the Gemma 3n vision embedding:
// the convolution output exceeds the f16 range
std::string ActivationsScalingFeatureAxisRMS::getTestCaseName(const testing::TestParamInfo<std::string>& obj) {
    return "device=" + obj.param;
}

void ActivationsScalingFeatureAxisRMS::SetUp() {
    init_config(GetParam(), 8.F);
    init_input_shapes({{{-1, 3, -1, -1}, {{1, 3, 16, 16}}}});

    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
    auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{8, 3, 3, 3}, {1.F});
    auto convolution = std::make_shared<ov::op::v1::Convolution>(input,
                                                                 weights,
                                                                 ov::Strides{1, 1},
                                                                 ov::CoordinateDiff{1, 1},
                                                                 ov::CoordinateDiff{1, 1},
                                                                 ov::Strides{1, 1});
    auto power =
        std::make_shared<ov::op::v1::Power>(convolution,
                                            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.F}));
    auto mean =
        std::make_shared<ov::op::v1::ReduceMean>(power,
                                                 ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                 true);
    auto add =
        std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6F}));
    auto sqrt = std::make_shared<ov::op::v0::Sqrt>(add);
    auto reciprocal =
        std::make_shared<ov::op::v1::Divide>(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.F}), sqrt);
    auto normalized = std::make_shared<ov::op::v1::Multiply>(convolution, reciprocal);

    function = std::make_shared<ov::Model>(ov::OutputVector{normalized},
                                           ov::ParameterVector{input},
                                           "ActivationsScalingFeatureAxisRMS");
}

void ActivationsScalingFeatureAxisRMS::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    inputs.clear();
    const auto param = function->inputs()[0];
    ov::Tensor tensor(param.get_element_type(), targetInputStaticShapes[0]);
    std::fill_n(tensor.data<float>(), tensor.get_size(), 10000.F);
    inputs.insert({param.get_node_shared_ptr(), tensor});
}

// Gemma3-like layer: with the post norms kept in f32 (e.g. by DisableFP16CompForGemma3RMSPattern on GPU), the
// embedding normalizer and the residual Adds stay in f32 while the following input norms run in f16, so the graph
// has Multiply(f32) -> Convert(f16) -> RMS. EliminateScalarMul must drop that Multiply: the embedding times the
// normalizer exceeds the f16 range, the embedding itself doesn't.
//
//   ids -> Gather -> Multiply ─┬─> RMS -> MatMul -> RMS -> Add ─┬─> RMS -> MatMul -> RMS -> Add -> RMS
//                              └──────────────────────────────┘ └──────────────────────────────┘
namespace {
constexpr size_t f32_norm_hidden_size = 64;
constexpr size_t f32_norm_vocab_size = 512;
}  // namespace

std::string ActivationsScalingF32Norm::getTestCaseName(const testing::TestParamInfo<std::string>& obj) {
    return "device=" + obj.param;
}

void ActivationsScalingF32Norm::SetUp() {
    init_config(GetParam(), 8.F);
    abs_threshold = 0.05;
    rel_threshold = 0.05;
    init_input_shapes({{{-1, -1}, {{1, 12}, {2, 7}}}});

    auto rms_norm = [](const ov::Output<ov::Node>& x) {
        return make_rms_norm(x, f32_norm_hidden_size);
    };
    auto linear = [](const ov::Output<ov::Node>& x, int seed) {
        const auto weights =
            ov::test::utils::create_and_fill_tensor(ov::element::f32,
                                                    {f32_norm_hidden_size, f32_norm_hidden_size},
                                                    ov::test::utils::InputGenerateData(-1, 2, 1000, seed));
        return std::make_shared<ov::op::v0::MatMul>(x, std::make_shared<ov::op::v0::Constant>(weights));
    };

    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, inputDynamicShapes[0]);
    // embedding values up to 3000 fit f16, times the normalizer they don't
    const auto table = ov::test::utils::create_and_fill_tensor(ov::element::f16,
                                                               {f32_norm_vocab_size, f32_norm_hidden_size},
                                                               ov::test::utils::InputGenerateData(1000, 2000, 1, 1));
    auto table_f32 =
        std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v0::Constant>(table), ov::element::f32);
    auto gather =
        std::make_shared<ov::op::v8::Gather>(table_f32, ids, ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
    auto embedding =
        std::make_shared<ov::op::v1::Multiply>(gather, ov::op::v0::Constant::create(ov::element::f32, {}, {40.F}));

    auto residual0 = std::make_shared<ov::op::v1::Add>(embedding, rms_norm(linear(rms_norm(embedding), 1)));
    auto residual1 = std::make_shared<ov::op::v1::Add>(residual0, rms_norm(linear(rms_norm(residual0), 2)));
    function = std::make_shared<ov::Model>(ov::OutputVector{rms_norm(residual1)},
                                           ov::ParameterVector{ids},
                                           "ActivationsScalingF32Norm");
}

void ActivationsScalingF32Norm::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    inputs.clear();
    const auto ids = function->get_parameters()[0];
    auto tensor =
        ov::test::utils::create_and_fill_tensor(ov::element::i64,
                                                targetInputStaticShapes[0],
                                                ov::test::utils::InputGenerateData(0, f32_norm_vocab_size - 1, 1, 1));
    inputs.insert({ids, tensor});
}

// FakeQuantize layers kept by the INT8 LPT run (Q/K quantization in front of SDPA, as in INT8 hybrid quantized
// diffusion transformers) must keep their intervals when activations scaling runs LPT again. Decomposing them with
// the f16 DataPrecision interval overflows f16 and SDPA returns NaN.
//
//                      input
//                        |
//         +--------------+--------------+
//         |              |              |
//      MatMul         MatMul         MatMul
//         |              |              |
//      Reshape        Reshape        Reshape
//         |              |              |
//       RoPE           RoPE             |
//         |              |              |
//   FakeQuantize   FakeQuantize         |
//         |              |              |
//     Transpose      Transpose      Transpose
//         | Q            | K            | V
//         +--------------+--------------+
//                        |
//                      SDPA
//                        |
//                    Transpose
//                        |
//                     Reshape
//                        |
//                     MatMul
namespace {
constexpr int64_t sdpa_num_heads = 2;
constexpr int64_t sdpa_head_size = 64;
constexpr int64_t sdpa_hidden_size = sdpa_num_heads * sdpa_head_size;
}  // namespace

std::string ActivationsScalingFakeQuantizeSDPA::getTestCaseName(const testing::TestParamInfo<std::string>& obj) {
    return "device=" + obj.param;
}

void ActivationsScalingFakeQuantizeSDPA::SetUp() {
    init_config(GetParam(), 8.F);
    init_input_shapes({{{-1, -1, sdpa_hidden_size}, {{1, 32, sdpa_hidden_size}}},
                       {{1, -1, 1, sdpa_head_size}, {{1, 32, 1, sdpa_head_size}}},
                       {{1, -1, 1, sdpa_head_size}, {{1, 32, 1, sdpa_head_size}}}});
    abs_threshold = 0.01F;

    ov::ParameterVector params;
    for (const auto& shape : inputDynamicShapes) {
        params.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape));
    }
    const auto& input = params[0];
    const auto& cos = params[1];
    const auto& sin = params[2];

    int seed = 1;
    auto linear = [&](const ov::Output<ov::Node>& data) {
        const auto weights =
            ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32,
                                                                      ov::Shape{sdpa_hidden_size, sdpa_hidden_size},
                                                                      -0.1F,
                                                                      0.1F,
                                                                      seed++);
        return std::make_shared<ov::op::v0::MatMul>(data, std::make_shared<ov::op::v0::Constant>(weights), false, true);
    };
    auto split_heads = [](const ov::Output<ov::Node>& data) {
        const auto shape = ov::op::v0::Constant::create(ov::element::i64,
                                                        {4},
                                                        std::vector<int64_t>{0, 0, sdpa_num_heads, sdpa_head_size});
        return std::make_shared<ov::op::v1::Reshape>(data, shape, true);
    };
    auto slice_last_axis = [](const ov::Output<ov::Node>& data, int64_t start, int64_t stop) {
        return std::make_shared<ov::op::v8::Slice>(data,
                                                   ov::op::v0::Constant::create(ov::element::i64, {1}, {start}),
                                                   ov::op::v0::Constant::create(ov::element::i64, {1}, {stop}),
                                                   ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                                                   ov::op::v0::Constant::create(ov::element::i64, {1}, {3}));
    };
    auto rope = [&](const ov::Output<ov::Node>& data) {
        const auto second_half = slice_last_axis(data, sdpa_head_size / 2, std::numeric_limits<int64_t>::max());
        const auto negated =
            std::make_shared<ov::op::v1::Multiply>(second_half,
                                                   ov::op::v0::Constant::create(ov::element::f32, {}, {-1.F}));
        const auto rotated =
            std::make_shared<ov::op::v0::Concat>(ov::NodeVector{negated, slice_last_axis(data, 0, sdpa_head_size / 2)},
                                                 -1);
        return std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(data, cos),
                                                 std::make_shared<ov::op::v1::Multiply>(rotated, sin));
    };
    auto fake_quantize = [](const ov::Output<ov::Node>& data) {
        const auto low = ov::op::v0::Constant::create(ov::element::f32, {}, {-4.F});
        const auto high = ov::op::v0::Constant::create(ov::element::f32, {}, {4.F});
        return std::make_shared<ov::op::v0::FakeQuantize>(data, low, high, low, high, 256);
    };
    const auto order = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});

    const auto q = std::make_shared<ov::op::v1::Transpose>(fake_quantize(rope(split_heads(linear(input)))), order);
    const auto k = std::make_shared<ov::op::v1::Transpose>(fake_quantize(rope(split_heads(linear(input)))), order);
    const auto v = std::make_shared<ov::op::v1::Transpose>(split_heads(linear(input)), order);
    const auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, false);

    const auto merged = std::make_shared<ov::op::v1::Reshape>(
        std::make_shared<ov::op::v1::Transpose>(sdpa, order),
        ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 0, sdpa_hidden_size}),
        true);
    function =
        std::make_shared<ov::Model>(ov::OutputVector{linear(merged)}, params, "ActivationsScalingFakeQuantizeSDPA");
}

void ActivationsScalingFakeQuantizeSDPA::generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) {
    inputs.clear();
    const auto& model_inputs = function->inputs();
    for (size_t i = 0; i < model_inputs.size(); ++i) {
        const auto tensor = ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32,
                                                                                      targetInputStaticShapes[i],
                                                                                      -1.F,
                                                                                      1.F,
                                                                                      static_cast<int>(i) + 1);
        inputs.insert({model_inputs[i].get_node_shared_ptr(), tensor});
    }
}

}  // namespace ov::test
