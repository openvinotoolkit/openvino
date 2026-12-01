// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace {
// Normalization of the floating-point attention mask after a MatMul
enum class MaskNormalization { none, rms, softmax };

// (floating-point attention mask input, value of the masked keys, normalization of the mask after a MatMul)
using MaskWithPositionBiasParams = std::tuple<bool, float, MaskNormalization>;

// T5 adds an integer attention mask, turned into (1 - Convert(mask)) * lowest, to the relative position bias and feeds
// the sum to SDPA as the attention mask. The activations scaling LPT run sees the mask arithmetic as a dequantization
// with a zero point. If it moves that dequantization through the Add, the position bias is computed as
// (bias - 65504) / 65504 in f16 and is lost, so every attention layer runs without it. The test parameters select a
// floating-point attention mask input instead (no Convert), whose arithmetic LPT takes for the same dequantization, and
// -4096 instead of lowest for the masked keys: the scale of the mask is then 8^4, a power of the activations scale
// factor like a composed scale-up, but no scaled layer feeds the mask. The floating-point mask can also pass a MatMul
// that repeats each mask value in a row and an RMS normalization of the rows, which gives the mask back: a scaled layer
// then feeds the mask, but the RMS consumes its scale-up. Or it passes a MatMul to the logits [20 * mask, 0] and a
// Softmax over them, whose first probability is the mask for the attended keys (exactly 1) and 0.5 for the masked keys:
// LPT moves no scale-up through a Softmax, so the scale-up of the MatMul stays in front of it and the probabilities carry
// none. As the attended keys get exactly 1, the masked value can be lowest here.
//
//          input                       bucket        attention_mask
//            |                           |                 |
//     +------+------+          Gather(bias table)  [Convert or MatMul + RMS
//     |      |      |                    |         or MatMul + Softmax]
//     |      |      |                    |                 |
//  MatMul  MatMul  MatMul            Transpose       Subtract(1, x)
//     |      |      |                    |                 |
//  Reshape Reshape Reshape           Unsqueeze      Multiply(lowest)
//     |      |      |                    |                 |
// Transpose Transpose Transpose          +------ Add ------+
//     | Q    | K    | V                           |
//     +------+------+------------- SDPA ----------+
//                                   |
//                               Transpose
//                                   |
//                                Reshape
//                                   |
//                                MatMul
class ActivationsScalingSDPAMaskWithPositionBias : public testing::WithParamInterface<MaskWithPositionBiasParams>,
                                                   virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MaskWithPositionBiasParams>& obj) {
        const auto& [float_mask, masked_value, normalization] = obj.param;
        std::string name = float_mask ? "float_mask" : "integer_mask";
        if (normalization == MaskNormalization::rms) {
            name += "_after_rms";
        } else if (normalization == MaskNormalization::softmax) {
            name += "_after_softmax";
        }
        return masked_value == std::numeric_limits<float>::lowest() ? name : name + "_" + std::to_string(static_cast<int>(-masked_value));
    }

protected:
    static constexpr int64_t num_heads = 2;
    static constexpr int64_t head_size = 64;
    static constexpr int64_t hidden_size = num_heads * head_size;
    static constexpr int64_t num_buckets = 32;
    static constexpr size_t seq_len = 16;
    static constexpr size_t valid_len = 5;
    static constexpr size_t mask_row_size = 16;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        init_input_shapes({{{-1, -1, hidden_size}, {{1, seq_len, hidden_size}}}, {{-1, -1}, {{seq_len, seq_len}}}, {{-1, -1}, {{1, seq_len}}}});
        outType = ov::element::f32;
        abs_threshold = 0.02f;
        // Activations scaling applies to f16 inference only, while core_configuration() selects f32 for f32 parameters.
        configuration.insert(ov::hint::inference_precision(ov::element::f16));
        configuration.insert(ov::hint::activations_scale_factor(8.f));

        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        const auto bucket = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, inputDynamicShapes[1]);
        const auto& [float_mask, masked_value, normalization] = GetParam();
        const auto attention_mask = std::make_shared<ov::op::v0::Parameter>(float_mask ? ov::element::f32 : ov::element::i64, inputDynamicShapes[2]);

        int seed = 1;
        auto linear = [&](const ov::Output<ov::Node>& data) {
            const auto weights =
                ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, ov::Shape{hidden_size, hidden_size}, -0.1f, 0.1f, seed++);
            return std::make_shared<ov::op::v0::MatMul>(data, std::make_shared<ov::op::v0::Constant>(weights), false, true);
        };
        const auto order = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
        auto split_heads = [&](const ov::Output<ov::Node>& data) {
            const auto shape = ov::op::v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 0, num_heads, head_size});
            return std::make_shared<ov::op::v1::Transpose>(std::make_shared<ov::op::v1::Reshape>(data, shape, true), order);
        };

        // Relative position bias [1, num_heads, seq_len, seq_len]
        const auto bias_table =
            ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, ov::Shape{num_buckets, num_heads}, -4.f, 4.f, seed++);
        const auto bias = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v0::Constant>(bias_table),
                                                               bucket,
                                                               ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        const auto bias_heads = std::make_shared<ov::op::v1::Transpose>(bias, ov::op::v0::Constant::create(ov::element::i64, {3}, {2, 0, 1}));
        const auto position_bias = std::make_shared<ov::op::v0::Unsqueeze>(bias_heads, ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));

        // Extended attention mask [batch, 1, 1, seq_len]: 0 for tokens to attend to, masked_value for padding
        std::shared_ptr<ov::Node> mask_values = attention_mask;
        if (normalization != MaskNormalization::none) {
            const auto column = std::make_shared<ov::op::v0::Unsqueeze>(attention_mask, ov::op::v0::Constant::create(ov::element::i64, {1}, {2}));
            const auto pair = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{column, column}, 2);
            std::shared_ptr<ov::Node> normalized;
            if (normalization == MaskNormalization::rms) {
                // [batch, seq_len, 2] (the mask twice) x halves [2, mask_row_size], then x / sqrt(mean(x^2) + eps) over the
                // rows, which the GPU plugin fuses into RMS: a row of ones becomes 1 up to eps, a row of zeros stays 0. The
                // masked value is -4096 here: with lowest, the eps left in the reference mask would mask the attended keys.
                const auto halves = ov::op::v0::Constant::create(ov::element::f32, {2, mask_row_size}, std::vector<float>(2 * mask_row_size, 0.5f));
                const auto rows = std::make_shared<ov::op::v0::MatMul>(pair, halves, false, false);
                const auto square = std::make_shared<ov::op::v1::Power>(rows, ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
                const auto mean = std::make_shared<ov::op::v1::ReduceMean>(square, ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}), true);
                const auto mean_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, {}, {1e-6f}));
                normalized = std::make_shared<ov::op::v1::Divide>(rows, std::make_shared<ov::op::v0::Sqrt>(mean_eps));
            } else {
                // [batch, seq_len, 2] (the mask twice) x {{10, 0}, {10, 0}} gives the logits [20 * mask, 0], and their Softmax
                // the probabilities [1, e^-20] (1 / (1 + e^-20) rounds to 1 in f32 and f16) for a one, [0.5, 0.5] for a zero.
                const auto weights = ov::op::v0::Constant::create(ov::element::f32, {2, 2}, {10.f, 0.f, 10.f, 0.f});
                const auto logits = std::make_shared<ov::op::v0::MatMul>(pair, weights, false, false);
                normalized = std::make_shared<ov::op::v8::Softmax>(logits, 2);
            }
            mask_values = std::make_shared<ov::op::v8::Gather>(normalized,
                                                               ov::op::v0::Constant::create(ov::element::i64, {}, {0}),
                                                               ov::op::v0::Constant::create(ov::element::i64, {}, {2}));
        }
        const auto unsqueezed_mask = std::make_shared<ov::op::v0::Unsqueeze>(mask_values, ov::op::v0::Constant::create(ov::element::i64, {2}, {1, 2}));
        const std::shared_ptr<ov::Node> mask =
            float_mask ? unsqueezed_mask : std::static_pointer_cast<ov::Node>(std::make_shared<ov::op::v0::Convert>(unsqueezed_mask, ov::element::f32));
        const auto inverted = std::make_shared<ov::op::v1::Subtract>(ov::op::v0::Constant::create(ov::element::f32, {}, {1.f}), mask);
        const auto extended_mask =
            std::make_shared<ov::op::v1::Multiply>(inverted, ov::op::v0::Constant::create(ov::element::f32, {}, {masked_value}));
        const auto attn_mask = std::make_shared<ov::op::v1::Add>(position_bias, extended_mask);

        const auto q = split_heads(linear(input));
        const auto k = split_heads(linear(input));
        const auto v = split_heads(linear(input));
        const auto scale = ov::op::v0::Constant::create(ov::element::f32, {}, {1.f});
        const auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, attn_mask, scale, false);

        const auto merged = std::make_shared<ov::op::v1::Reshape>(std::make_shared<ov::op::v1::Transpose>(sdpa, order),
                                                                  ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, 0, hidden_size}),
                                                                  true);
        function = std::make_shared<ov::Model>(ov::OutputVector{linear(merged)},
                                               ov::ParameterVector{input, bucket, attention_mask},
                                               "ActivationsScalingSDPAMaskWithPositionBias");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        inputs.insert({model_inputs[0].get_node_shared_ptr(),
                       ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, target_input_static_shapes[0], -1.f, 1.f, 1)});

        ov::Tensor bucket(ov::element::i64, target_input_static_shapes[1]);
        auto* bucket_data = bucket.data<int64_t>();
        for (size_t i = 0; i < bucket.get_size(); ++i) {
            bucket_data[i] = static_cast<int64_t>((i * 7 + i / seq_len * 3) % num_buckets);
        }
        inputs.insert({model_inputs[1].get_node_shared_ptr(), bucket});

        ov::Tensor attention_mask(model_inputs[2].get_element_type(), target_input_static_shapes[2]);
        for (size_t i = 0; i < attention_mask.get_size(); ++i) {
            const bool attend = (i % seq_len) < valid_len;
            if (attention_mask.get_element_type() == ov::element::f32) {
                attention_mask.data<float>()[i] = attend ? 1.f : 0.f;
            } else {
                attention_mask.data<int64_t>()[i] = attend ? 1 : 0;
            }
        }
        inputs.insert({model_inputs[2].get_node_shared_ptr(), attention_mask});
    }
};

TEST_P(ActivationsScalingSDPAMaskWithPositionBias, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScalingSDPAMaskWithPositionBias,
                         ActivationsScalingSDPAMaskWithPositionBias,
                         ::testing::Values(MaskWithPositionBiasParams{false, std::numeric_limits<float>::lowest(), MaskNormalization::none},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskNormalization::none},
                                           MaskWithPositionBiasParams{true, -4096.f, MaskNormalization::none},
                                           MaskWithPositionBiasParams{true, -4096.f, MaskNormalization::rms},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskNormalization::softmax}),
                         ActivationsScalingSDPAMaskWithPositionBias::getTestCaseName);

// gamma * data / sqrt(mean(data^2) + eps) over the last axis, which the GPU plugin fuses into RMS
std::shared_ptr<ov::Node> make_rms(const ov::Output<ov::Node>& data, int64_t hidden_size, int seed) {
    const auto power = std::make_shared<ov::op::v1::Power>(data, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {2.f}));
    const auto mean = std::make_shared<ov::op::v1::ReduceMean>(power, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}), true);
    const auto eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1e-6f}));
    const auto reciprocal =
        std::make_shared<ov::op::v1::Divide>(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.f}), std::make_shared<ov::op::v0::Sqrt>(eps));
    const auto gamma =
        ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, ov::Shape{static_cast<size_t>(hidden_size)}, 0.5f, 1.5f, seed);
    return std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v0::Constant>(gamma), std::make_shared<ov::op::v1::Multiply>(data, reciprocal));
}

// (coefficient of the product, bias added to it)
using ComposedScaleUpParams = std::tuple<float, float>;

// The product of two scaled MatMul outputs carries the scale-up ASF^2 after the activations scaling LPT run
// (MultiplyPartialTransformation). It has to move through the residual Add down to the RMS, which absorbs it: the
// product exceeds the f16 range at full magnitude. With ASF 16 the composed scale-up is 256, so a bound on the scale of
// the branches moved through an Add would apply it in front of the Add. The test parameters add a bias to the product,
// which LPT turns into the zero point of that scale-up, (product / 256 + bias / 256) * 256. AddTransformation folds it
// into the residual in the residual's own scale ASF, as bias / 16: 8 for a bias of 128, which a bound on the zero point
// scaled to the output (128) would block, and 128 for a bias of 2048, which the bound on the folded zero point of data
// that no scaled layer feeds (64) would block. LPT also folds a coefficient of the product into the scale-up: 0.5 makes
// it 128, which is not a power of ASF.
//
//               input
//          /      |      \_
//      MatMul  MatMul  MatMul
//         |       \      /
//         |       Multiply
//         |          |
//         |  [Multiply(coefficient)]
//         |          |
//         |    [Add(bias)]
//          \        /
//             Add
//              |
//             RMS
class ActivationsScalingComposedScaleUp : public testing::WithParamInterface<ComposedScaleUpParams>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ComposedScaleUpParams>& obj) {
        const auto& [coefficient, bias] = obj.param;
        std::string name = "product";
        if (coefficient != 1.f) {
            name += "_over_" + std::to_string(static_cast<int>(1.f / coefficient));
        }
        if (bias != 0.f) {
            name += "_bias_" + std::to_string(static_cast<int>(bias));
        }
        return name;
    }

protected:
    static constexpr int64_t hidden_size = 64;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        init_input_shapes({{{-1, -1, hidden_size}, {{1, 8, hidden_size}}}});
        inType = outType = ov::element::f32;
        abs_threshold = 0.02f;
        configuration.insert(ov::hint::inference_precision(ov::element::f16));
        configuration.insert(ov::hint::activations_scale_factor(16.f));

        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        int seed = 1;
        auto linear = [&](const ov::Output<ov::Node>& data) {
            const auto weights =
                ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, ov::Shape{hidden_size, hidden_size}, -100.f, 100.f, seed++);
            return std::make_shared<ov::op::v0::MatMul>(data, std::make_shared<ov::op::v0::Constant>(weights), false, true);
        };
        const auto& [coefficient, bias] = GetParam();
        const auto residual = linear(input);
        std::shared_ptr<ov::Node> product = std::make_shared<ov::op::v1::Multiply>(linear(input), linear(input));
        if (coefficient != 1.f) {
            product = std::make_shared<ov::op::v1::Multiply>(product, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {coefficient}));
        }
        if (bias != 0.f) {
            product = std::make_shared<ov::op::v1::Add>(product, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {bias}));
        }
        const auto sum = std::make_shared<ov::op::v1::Add>(residual, product);

        function =
            std::make_shared<ov::Model>(ov::OutputVector{make_rms(sum, hidden_size, seed)}, ov::ParameterVector{input}, "ActivationsScalingComposedScaleUp");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        inputs.insert({model_inputs[0].get_node_shared_ptr(),
                       ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, target_input_static_shapes[0], -1.f, 1.f, 1)});
    }
};

TEST_P(ActivationsScalingComposedScaleUp, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScalingComposedScaleUp,
                         ActivationsScalingComposedScaleUp,
                         ::testing::Values(ComposedScaleUpParams{1.f, 0.f},
                                           ComposedScaleUpParams{1.f, 128.f},
                                           ComposedScaleUpParams{1.f, 2048.f},
                                           ComposedScaleUpParams{0.5f, 2048.f}),
                         ActivationsScalingComposedScaleUp::getTestCaseName);

// An integer tensor times 16 is added to a MatMul output that exceeds the f16 range at full magnitude, so the scale-up
// of the MatMul has to move through the Add down to the RMS. When both Add inputs carry a scale, AddTransformation moves
// the scale of port 1 below the Add: with the integer branch there, it rescales the MatMul output by ASF / 16. The
// integer scale is not ASF itself, with which the integer branch on port 0 fails to run on GPU (a separate issue).
//
//      input      index
//        |          |
//     MatMul     Convert
//        |          |
//        |     Multiply(16)
//         \        /
//            Add       (the integer branch on port 0 or 1)
//             |
//            RMS
class ActivationsScalingIntegerAddInput : public testing::WithParamInterface<size_t>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<size_t>& obj) {
        return "integer_on_port_" + std::to_string(obj.param);
    }

protected:
    static constexpr int64_t hidden_size = 64;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        init_input_shapes({{{-1, -1, hidden_size}, {{1, 8, hidden_size}}}, {{-1, -1, hidden_size}, {{1, 8, hidden_size}}}});
        outType = ov::element::f32;
        abs_threshold = 0.02f;
        configuration.insert(ov::hint::inference_precision(ov::element::f16));
        configuration.insert(ov::hint::activations_scale_factor(8.f));

        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        const auto index = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, inputDynamicShapes[1]);
        const auto weights =
            ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, ov::Shape{hidden_size, hidden_size}, -10000.f, 10000.f, 1);
        const auto matmul = std::make_shared<ov::op::v0::MatMul>(input, std::make_shared<ov::op::v0::Constant>(weights), false, true);
        const auto integer = std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v0::Convert>(index, ov::element::f32),
                                                                    ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {16.f}));
        const auto sum = GetParam() == 0 ? std::make_shared<ov::op::v1::Add>(integer, matmul) : std::make_shared<ov::op::v1::Add>(matmul, integer);

        function = std::make_shared<ov::Model>(ov::OutputVector{make_rms(sum, hidden_size, 2)},
                                               ov::ParameterVector{input, index},
                                               "ActivationsScalingIntegerAddInput");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        inputs.insert({model_inputs[0].get_node_shared_ptr(),
                       ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, target_input_static_shapes[0], -1.f, 1.f, 1)});
        inputs.insert({model_inputs[1].get_node_shared_ptr(),
                       ov::test::utils::create_and_fill_tensor(ov::element::i64, target_input_static_shapes[1], ov::test::utils::InputGenerateData(0, 16))});
    }
};

TEST_P(ActivationsScalingIntegerAddInput, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScalingIntegerAddInput,
                         ActivationsScalingIntegerAddInput,
                         ::testing::Values(size_t{0}, size_t{1}),
                         ActivationsScalingIntegerAddInput::getTestCaseName);

// (integer data, port of the shifted branch)
using ShiftedAddInputParams = std::tuple<bool, size_t>;

// A shifted integer (Convert(index) - 1) * 16 or float (y - 1) * 4096 is added to a MatMul output that exceeds the f16
// range at full magnitude, so the scale-up of the MatMul has to move through the Add down to the RMS. Before
// activations scaling, the plugin turns the shifted branch into a product plus a constant, y * 4096 - 4096. If the
// activations scaling LPT run folded that constant into a zero point, the float branch, (y - 1) * 4096 with |Z| = 512 at
// ASF 8, would stay in front of the Add with the MatMul, and the scale-up of the MatMul with it.
//
//      input    index / y
//        |          |
//     MatMul    [Convert]
//        |          |
//        |     Subtract(1)
//        |          |
//        |     Multiply(16 / 4096)
//         \        /
//            Add       (the shifted branch on port 0 or 1)
//             |
//            RMS
class ActivationsScalingShiftedAddInput : public testing::WithParamInterface<ShiftedAddInputParams>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ShiftedAddInputParams>& obj) {
        const auto& [integer, port] = obj.param;
        return std::string(integer ? "shifted_integer" : "shifted_float") + "_on_port_" + std::to_string(port);
    }

protected:
    static constexpr int64_t hidden_size = 64;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        init_input_shapes({{{-1, -1, hidden_size}, {{1, 8, hidden_size}}}, {{-1, -1, hidden_size}, {{1, 8, hidden_size}}}});
        outType = ov::element::f32;
        abs_threshold = 0.02f;
        configuration.insert(ov::hint::inference_precision(ov::element::f16));
        configuration.insert(ov::hint::activations_scale_factor(8.f));

        const auto& [integer, port] = GetParam();
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        const auto data = std::make_shared<ov::op::v0::Parameter>(integer ? ov::element::i64 : ov::element::f32, inputDynamicShapes[1]);
        const auto weights =
            ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, ov::Shape{hidden_size, hidden_size}, -10000.f, 10000.f, 1);
        const auto matmul = std::make_shared<ov::op::v0::MatMul>(input, std::make_shared<ov::op::v0::Constant>(weights), false, true);
        const std::shared_ptr<ov::Node> values =
            integer ? std::static_pointer_cast<ov::Node>(std::make_shared<ov::op::v0::Convert>(data, ov::element::f32)) : data;
        const auto shifted = std::make_shared<ov::op::v1::Multiply>(
            std::make_shared<ov::op::v1::Subtract>(values, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.f})),
            ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {integer ? 16.f : 4096.f}));
        const auto sum = port == 0 ? std::make_shared<ov::op::v1::Add>(shifted, matmul) : std::make_shared<ov::op::v1::Add>(matmul, shifted);

        function = std::make_shared<ov::Model>(ov::OutputVector{make_rms(sum, hidden_size, 2)},
                                               ov::ParameterVector{input, data},
                                               "ActivationsScalingShiftedAddInput");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        inputs.insert({model_inputs[0].get_node_shared_ptr(),
                       ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, target_input_static_shapes[0], -1.f, 1.f, 1)});
        if (model_inputs[1].get_element_type() == ov::element::i64) {
            inputs.insert(
                {model_inputs[1].get_node_shared_ptr(),
                 ov::test::utils::create_and_fill_tensor(ov::element::i64, target_input_static_shapes[1], ov::test::utils::InputGenerateData(0, 16))});
        } else {
            inputs.insert({model_inputs[1].get_node_shared_ptr(),
                           ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, target_input_static_shapes[1], 0.f, 2.f, 2)});
        }
    }
};

TEST_P(ActivationsScalingShiftedAddInput, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScalingShiftedAddInput,
                         ActivationsScalingShiftedAddInput,
                         ::testing::Combine(::testing::Values(true, false), ::testing::Values(size_t{0}, size_t{1})),
                         ActivationsScalingShiftedAddInput::getTestCaseName);

// Layout op between the constant Add and the RMS
enum class LayoutOp { none, reshape, transpose, squeeze, unsqueeze };

// (Multiply and Add kept in f32, layout op between the Add and the RMS)
using ConstantAddIntoRMSParams = std::tuple<bool, LayoutOp>;

// An activation that no scaled layer feeds is scaled and shifted by constants and normalized, RMS(x * 40 + 128). The
// product exceeds the f16 range for |x| > 65504 / 40 (about 1638), x itself doesn't. The activations scaling LPT run moves
// the scale through the Add, (x + 3.2) * 40, and EliminateScalarMul removes it in front of the RMS, rescaling eps. Kept,
// the Add takes x * 40 in f16 and the RMS returns NaN. The test parameters keep the Multiply and the Add in f32, so that
// a Convert to f16 is between the Add and the RMS: kept, the Add gives a sum that the Convert overflows. They can also put
// a Reshape, Transpose, Squeeze or Unsqueeze between the Add and the RMS, which LPT moves the scale through. Behind an f32
// Add, the plugin converts to f16 after the Reshape, so the Convert is then between the Reshape and the RMS. The Squeeze
// takes a rank-4 input because NopElimination turns a Squeeze of {?, ?, 64} into a Reshape.
//
//         x
//         |
//    Multiply(40)
//         |
//      Add(128)
//         |
//    [layout op]    (Reshape to {1, 4, 128}, Transpose {1, 0, 2}, Squeeze or Unsqueeze of axis 0)
//         |
//     [Convert]     (the Multiply and the Add kept in f32)
//         |
//        RMS
class ActivationsScalingConstantAddIntoRMS : public testing::WithParamInterface<ConstantAddIntoRMSParams>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConstantAddIntoRMSParams>& obj) {
        const auto& [f32_add, layout_op] = obj.param;
        std::string name = f32_add ? "f32_add" : "f16_add";
        if (layout_op == LayoutOp::reshape) {
            name += "_reshape";
        } else if (layout_op == LayoutOp::transpose) {
            name += "_transpose";
        } else if (layout_op == LayoutOp::squeeze) {
            name += "_squeeze";
        } else if (layout_op == LayoutOp::unsqueeze) {
            name += "_unsqueeze";
        }
        return name;
    }

protected:
    static constexpr int64_t hidden_size = 64;

    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        const auto& [f32_add, layout_op] = GetParam();
        if (layout_op == LayoutOp::squeeze) {
            init_input_shapes({{{-1, -1, -1, hidden_size}, {{1, 1, 8, hidden_size}}}});
        } else {
            init_input_shapes({{{-1, -1, hidden_size}, {{1, 8, hidden_size}}}});
        }
        inType = outType = ov::element::f32;
        abs_threshold = 0.02f;
        configuration.insert(ov::hint::inference_precision(ov::element::f16));
        configuration.insert(ov::hint::activations_scale_factor(8.f));

        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        const auto product = std::make_shared<ov::op::v1::Multiply>(input, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {40.f}));
        const auto sum = std::make_shared<ov::op::v1::Add>(product, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {128.f}));
        if (f32_add) {
            ov::disable_conversion(product, ov::element::f16);
            ov::disable_conversion(sum, ov::element::f16);
        }

        std::shared_ptr<ov::Node> normalized = sum;
        int64_t normalized_size = hidden_size;
        const auto axis_0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        if (layout_op == LayoutOp::reshape) {
            normalized_size = 2 * hidden_size;
            const auto shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, 4, normalized_size});
            normalized = std::make_shared<ov::op::v1::Reshape>(sum, shape, false);
        } else if (layout_op == LayoutOp::transpose) {
            normalized = std::make_shared<ov::op::v1::Transpose>(sum, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {1, 0, 2}));
        } else if (layout_op == LayoutOp::squeeze) {
            normalized = std::make_shared<ov::op::v0::Squeeze>(sum, axis_0);
        } else if (layout_op == LayoutOp::unsqueeze) {
            normalized = std::make_shared<ov::op::v0::Unsqueeze>(sum, axis_0);
        }

        function = std::make_shared<ov::Model>(ov::OutputVector{make_rms(normalized, normalized_size, 2)},
                                               ov::ParameterVector{input},
                                               "ActivationsScalingConstantAddIntoRMS");
    }

    void generate_inputs(const std::vector<ov::Shape>& target_input_static_shapes) override {
        inputs.clear();
        const auto& model_inputs = function->inputs();
        // values in [-2000, -1800] and [1800, 3000], all of them beyond 65504 / 40 in magnitude
        ov::Tensor tensor(ov::element::f32, target_input_static_shapes[0]);
        auto* data = tensor.data<float>();
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            data[i] = i % 4 == 0 ? -2000.f + static_cast<float>(i % 5) * 50.f : 3000.f - static_cast<float>(i % 13) * 100.f;
        }
        inputs.insert({model_inputs[0].get_node_shared_ptr(), tensor});
    }
};

TEST_P(ActivationsScalingConstantAddIntoRMS, Inference) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScalingConstantAddIntoRMS,
                         ActivationsScalingConstantAddIntoRMS,
                         ::testing::Values(ConstantAddIntoRMSParams{false, LayoutOp::none},
                                           ConstantAddIntoRMSParams{true, LayoutOp::none},
                                           ConstantAddIntoRMSParams{false, LayoutOp::reshape},
                                           ConstantAddIntoRMSParams{true, LayoutOp::reshape},
                                           ConstantAddIntoRMSParams{false, LayoutOp::transpose},
                                           ConstantAddIntoRMSParams{false, LayoutOp::squeeze},
                                           ConstantAddIntoRMSParams{false, LayoutOp::unsqueeze}),
                         ActivationsScalingConstantAddIntoRMS::getTestCaseName);
} // namespace
