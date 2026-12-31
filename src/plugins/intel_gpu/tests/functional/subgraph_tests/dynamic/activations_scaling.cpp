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
#include "openvino/op/convolution.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/interpolate.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace {
// Subgraph that computes the floating-point attention mask from the mask input
enum class MaskComputation { none, rms, softmax, sigmoid, f32_matmul, gather_by_index, interpolate, concat, prelu };

// (floating-point attention mask input, value of the masked keys, computation of the mask)
using MaskWithPositionBiasParams = std::tuple<bool, float, MaskComputation>;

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
// none. A Sigmoid of the logits gives the same first values, 1 and 0.5, and LPT moves no scale-up through a Sigmoid
// either. As the attended keys get exactly 1, the masked value can be lowest here. A MatMul that gives the mask back
// can also be kept in f32: ActivationsScaling scales only layers whose data input is f16, so the mask carries no
// scale-up. Or a scaled MatMul gives the mask back as indices into a constant table {0, 1}: LPT moves no scale-up through
// a Convert to an integer type, so the indices are exact and the values gathered from the table carry none. Or a scaled
// MatMul gives the mask back through an op of a type that LPT can move a scale-up through, but rejects here, so the
// scale-up of the MatMul stays in front of the op and its output carries none: a nearest Interpolate with align_corners
// (LPT moves a scale-up only through a nearest Interpolate without align_corners), a Concat with the mask column, which
// has no dequantization (LPT moves the scale-ups through a Concat only when every input has one), or a PRelu of the mask
// with the MatMul output as the slope, which gives the nonnegative mask back whatever the slope (LPT moves a scale-up
// only from the data input of a PRelu with a constant slope).
//
//          input                       bucket        attention_mask
//            |                           |                 |
//     +------+------+          Gather(bias table)  [Convert or MatMul +
//     |      |      |                    |         RMS / Softmax / Sigmoid,
//     |      |      |                    |         MatMul in f32, MatMul +
//     |      |      |                    |         Convert + Gather({0, 1}),
//     |      |      |                    |         or MatMul + Interpolate /
//     |      |      |                    |         Concat / PRelu]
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
        const auto& [float_mask, masked_value, computation] = obj.param;
        std::string name = float_mask ? "float_mask" : "integer_mask";
        if (computation == MaskComputation::rms) {
            name += "_after_rms";
        } else if (computation == MaskComputation::softmax) {
            name += "_after_softmax";
        } else if (computation == MaskComputation::sigmoid) {
            name += "_after_sigmoid";
        } else if (computation == MaskComputation::f32_matmul) {
            name += "_after_f32_matmul";
        } else if (computation == MaskComputation::gather_by_index) {
            name += "_gathered_by_index";
        } else if (computation == MaskComputation::interpolate) {
            name += "_after_interpolate";
        } else if (computation == MaskComputation::concat) {
            name += "_after_concat";
        } else if (computation == MaskComputation::prelu) {
            name += "_after_prelu";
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
        const auto& [float_mask, masked_value, computation] = GetParam();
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
        if (computation != MaskComputation::none) {
            const auto column = std::make_shared<ov::op::v0::Unsqueeze>(attention_mask, ov::op::v0::Constant::create(ov::element::i64, {1}, {2}));
            const auto pair = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{column, column}, 2);
            std::shared_ptr<ov::Node> computed;
            if (computation == MaskComputation::rms) {
                // [batch, seq_len, 2] (the mask twice) x halves [2, mask_row_size], then x / sqrt(mean(x^2) + eps) over the
                // rows, which the GPU plugin fuses into RMS: a row of ones becomes 1 up to eps, a row of zeros stays 0. The
                // masked value is -4096 here: with lowest, the eps left in the reference mask would mask the attended keys.
                const auto halves = ov::op::v0::Constant::create(ov::element::f32, {2, mask_row_size}, std::vector<float>(2 * mask_row_size, 0.5f));
                const auto rows = std::make_shared<ov::op::v0::MatMul>(pair, halves, false, false);
                const auto square = std::make_shared<ov::op::v1::Power>(rows, ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
                const auto mean = std::make_shared<ov::op::v1::ReduceMean>(square, ov::op::v0::Constant::create(ov::element::i64, {1}, {-1}), true);
                const auto mean_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, {}, {1e-6f}));
                computed = std::make_shared<ov::op::v1::Divide>(rows, std::make_shared<ov::op::v0::Sqrt>(mean_eps));
            } else if (computation == MaskComputation::softmax || computation == MaskComputation::sigmoid) {
                // [batch, seq_len, 2] (the mask twice) x {{10, 0}, {10, 0}} gives the logits [20 * mask, 0], and their Softmax
                // the probabilities [1, e^-20] (1 / (1 + e^-20) rounds to 1 in f32 and f16) for a one, [0.5, 0.5] for a zero.
                // Their Sigmoid gives the same first value: Sigmoid(20) rounds to 1 as well, and Sigmoid(0) is 0.5.
                const auto weights = ov::op::v0::Constant::create(ov::element::f32, {2, 2}, {10.f, 0.f, 10.f, 0.f});
                const auto logits = std::make_shared<ov::op::v0::MatMul>(pair, weights, false, false);
                if (computation == MaskComputation::softmax) {
                    computed = std::make_shared<ov::op::v8::Softmax>(logits, 2);
                } else {
                    computed = std::make_shared<ov::op::v0::Sigmoid>(logits);
                }
            } else {
                // [batch, seq_len, 2] (the mask twice) x the identity gives the mask twice back, exactly also in f16.
                const auto identity = ov::op::v0::Constant::create(ov::element::f32, {2, 2}, {1.f, 0.f, 0.f, 1.f});
                computed = std::make_shared<ov::op::v0::MatMul>(pair, identity, false, false);
                if (computation == MaskComputation::f32_matmul) {
                    ov::disable_conversion(computed, ov::element::f16);
                } else if (computation == MaskComputation::interpolate) {
                    // Nearest upsampling of the last axis from 2 to 4 with align_corners maps output 0 to input 0.
                    const ov::op::v4::Interpolate::InterpolateAttrs attrs(ov::op::v4::Interpolate::InterpolateMode::NEAREST,
                                                                          ov::op::v4::Interpolate::ShapeCalcMode::SIZES,
                                                                          {0, 0, 0},
                                                                          {0, 0, 0},
                                                                          ov::op::v4::Interpolate::CoordinateTransformMode::ALIGN_CORNERS);
                    computed = std::make_shared<ov::op::v4::Interpolate>(computed,
                                                                         ov::op::v0::Constant::create(ov::element::i64, {1}, {4}),
                                                                         ov::op::v0::Constant::create(ov::element::f32, {1}, {2.f}),
                                                                         ov::op::v0::Constant::create(ov::element::i64, {1}, {2}),
                                                                         attrs);
                } else if (computation == MaskComputation::concat) {
                    // [batch, seq_len, 3]: the mask twice and the mask column
                    computed = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{computed, column}, 2);
                } else if (computation == MaskComputation::prelu) {
                    // The mask is never negative, so PRelu gives it back whatever the slope.
                    computed = std::make_shared<ov::op::v0::PRelu>(pair, computed);
                }
            }
            mask_values = std::make_shared<ov::op::v8::Gather>(computed,
                                                               ov::op::v0::Constant::create(ov::element::i64, {}, {0}),
                                                               ov::op::v0::Constant::create(ov::element::i64, {}, {2}));
            if (computation == MaskComputation::gather_by_index) {
                const auto indices = std::make_shared<ov::op::v0::Convert>(mask_values, ov::element::i64);
                mask_values = std::make_shared<ov::op::v8::Gather>(ov::op::v0::Constant::create(ov::element::f32, {2}, {0.f, 1.f}),
                                                                   indices,
                                                                   ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
            }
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
                         ::testing::Values(MaskWithPositionBiasParams{false, std::numeric_limits<float>::lowest(), MaskComputation::none},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskComputation::none},
                                           MaskWithPositionBiasParams{true, -4096.f, MaskComputation::none},
                                           MaskWithPositionBiasParams{true, -4096.f, MaskComputation::rms},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskComputation::softmax},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskComputation::sigmoid},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskComputation::f32_matmul},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskComputation::gather_by_index},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskComputation::interpolate},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskComputation::concat},
                                           MaskWithPositionBiasParams{true, std::numeric_limits<float>::lowest(), MaskComputation::prelu}),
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

// Layer that ScaleDownSingleLayer scales
enum class ScaledLayer { matmul, group_convolution, convolution_backprop_data };

// (type of the three layers, coefficient of the product, bias added to it)
using ComposedScaleUpParams = std::tuple<ScaledLayer, float, float>;

// The product of two scaled MatMul outputs carries the scale-up ASF^2 after the activations scaling LPT run
// (MultiplyPartialTransformation). It has to move through the residual Add down to the RMS, which absorbs it: the
// product exceeds the f16 range at full magnitude. With ASF 16 the composed scale-up is 256, so a bound on the scale of
// the branches moved through an Add would apply it in front of the Add. The test parameters add a bias to the product,
// which LPT turns into the zero point of that scale-up, (product / 256 + bias / 256) * 256. AddTransformation folds it
// into the residual in the residual's own scale ASF, as bias / 16: 8 for a bias of 128, which a bound on the zero point
// scaled to the output (128) would block, and 128 for a bias of 2048, which the bound on the folded zero point of data
// that no scaled layer feeds (64) would block. LPT also folds a coefficient of the product into the scale-up: 0.5 makes
// it 128, which is not a power of ASF. GroupConvolution and ConvolutionBackpropData are scaled layers too: the test
// parameters can replace the three MatMuls with such 1x1 layers over the channels.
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
        const auto& [layer_type, coefficient, bias] = obj.param;
        std::string name;
        if (layer_type == ScaledLayer::group_convolution) {
            name = "group_convolution_";
        } else if (layer_type == ScaledLayer::convolution_backprop_data) {
            name = "convolution_backprop_data_";
        }
        name += "product";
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
        const auto& [layer_type, coefficient, bias] = GetParam();
        int seed = 1;
        // [batch, seq, hidden_size] to [batch, seq, hidden_size], mixing the channels (the last axis)
        auto layer = [&](const ov::Output<ov::Node>& data) -> std::shared_ptr<ov::Node> {
            auto weights = [&](const ov::Shape& shape) {
                return std::make_shared<ov::op::v0::Constant>(
                    ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, shape, -100.f, 100.f, seed++));
            };
            if (layer_type == ScaledLayer::matmul) {
                return std::make_shared<ov::op::v0::MatMul>(data, weights({hidden_size, hidden_size}), false, true);
            }
            // A 1x1 layer over [batch, hidden_size, seq, 1] (NCHW)
            const auto last_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {3});
            const auto swap_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
            const auto nchw = std::make_shared<ov::op::v1::Transpose>(std::make_shared<ov::op::v0::Unsqueeze>(data, last_axis), swap_axes);
            const ov::Strides strides{1, 1};
            const ov::CoordinateDiff pads{0, 0};
            const ov::Strides dilations{1, 1};
            std::shared_ptr<ov::Node> conv;
            if (layer_type == ScaledLayer::group_convolution) {
                // 2 groups, as an earlier pass could turn a single group into a Convolution
                conv =
                    std::make_shared<ov::op::v1::GroupConvolution>(nchw, weights({2, hidden_size / 2, hidden_size / 2, 1, 1}), strides, pads, pads, dilations);
            } else {
                conv = std::make_shared<ov::op::v1::ConvolutionBackpropData>(nchw, weights({hidden_size, hidden_size, 1, 1}), strides, pads, pads, dilations);
            }
            return std::make_shared<ov::op::v0::Squeeze>(std::make_shared<ov::op::v1::Transpose>(conv, swap_axes), last_axis);
        };
        const auto residual = layer(input);
        std::shared_ptr<ov::Node> product = std::make_shared<ov::op::v1::Multiply>(layer(input), layer(input));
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
                         ::testing::Values(ComposedScaleUpParams{ScaledLayer::matmul, 1.f, 0.f},
                                           ComposedScaleUpParams{ScaledLayer::matmul, 1.f, 128.f},
                                           ComposedScaleUpParams{ScaledLayer::matmul, 1.f, 2048.f},
                                           ComposedScaleUpParams{ScaledLayer::matmul, 0.5f, 2048.f},
                                           ComposedScaleUpParams{ScaledLayer::group_convolution, 1.f, 2048.f},
                                           ComposedScaleUpParams{ScaledLayer::convolution_backprop_data, 1.f, 2048.f}),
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

// An Add with PDPD broadcasting adds y [2] along axis 1 of x [batch, 2, 3]. The activations scaling LPT run takes x * s
// and (y - z) * t for the dequantizations of its inputs, and the Add callback folds the zero point of port 1, z * t / s,
// with NUMPY broadcasting as AddTransformation does: z * t [2] and s [1, 1, 3] do not broadcast that way, so the callback
// has to keep the Add as it is (as LPT does without the callback) instead of failing compile_model. CommonOptimizations
// turns (y - z) * t into y * t - z * t, and AddTransformation turns it back before it visits the PDPD Add. The test
// parameter feeds x from a MatMul that ActivationsScaling scales, whose scale-up LPT folds into s. The test only compiles
// the model: the GPU eltwise aligns a lower-rank input to the last axes whatever the broadcast type, so it does not
// compute this Add correctly, with or without activations scaling (a separate issue).
//
//   input or x      y
//       |           |
//   [MatMul]   Subtract(z)
//       |           |
//  Multiply(s) Multiply(t)
//        \        /
//    Add (PDPD, axis 1)
class ActivationsScalingPDPDAdd : public testing::WithParamInterface<bool>, virtual public ov::test::SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<bool>& obj) {
        return obj.param ? "matmul_input" : "parameter_input";
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_GPU;
        init_input_shapes({{{-1, -1, 3}, {{1, 2, 3}}}, {{-1}, {{2}}}});
        configuration.insert(ov::hint::inference_precision(ov::element::f16));
        configuration.insert(ov::hint::activations_scale_factor(8.f));

        const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[0]);
        const auto y = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, inputDynamicShapes[1]);
        std::shared_ptr<ov::Node> data = x;
        if (GetParam()) {
            const auto weights = ov::test::utils::create_and_fill_tensor_real_distribution(ov::element::f32, ov::Shape{3, 3}, -1.f, 1.f, 1);
            data = std::make_shared<ov::op::v0::MatMul>(x, std::make_shared<ov::op::v0::Constant>(weights), false, true);
        }
        const auto scaled_x =
            std::make_shared<ov::op::v1::Multiply>(data, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 3}, {0.5f, 1.5f, 2.f}));
        const auto shifted_y = std::make_shared<ov::op::v1::Subtract>(y, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2}, {0.25f, -0.75f}));
        const auto scaled_y = std::make_shared<ov::op::v1::Multiply>(shifted_y, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2}, {3.f, 0.5f}));
        const auto sum = std::make_shared<ov::op::v1::Add>(scaled_x, scaled_y, ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::PDPD, 1));

        function = std::make_shared<ov::Model>(ov::OutputVector{sum}, ov::ParameterVector{x, y}, "ActivationsScalingPDPDAdd");
    }
};

TEST_P(ActivationsScalingPDPDAdd, CompileModel) {
    compile_model();
}

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScalingPDPDAdd, ActivationsScalingPDPDAdd, ::testing::Bool(), ActivationsScalingPDPDAdd::getTestCaseName);
} // namespace
