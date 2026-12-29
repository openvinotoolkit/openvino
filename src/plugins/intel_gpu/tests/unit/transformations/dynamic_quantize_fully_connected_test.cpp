// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/dynamic_quantize_fully_connected.hpp"

#include <gtest/gtest.h>

#include <limits>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "ov_ops/dynamic_quantize.hpp"
#include "ov_ops/rms.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

using DynamicQuantize = ov::op::internal::DynamicQuantize;

struct DynamicQuantizeFCParams {
    ov::element::Type weights_type;
    ov::element::Type zp_type;  // ov::element::dynamic means no zero point
    bool expect_precomputed_reduction;
    ov::element::Type scale_type = ov::element::f16;
    bool use_fp4_activations = false;  // true corresponds to the dynamic_quantization_fp4_activations option
    ov::element::Type expected_act_type = ov::element::i8;
};

class DynamicQuantizeFullyConnectedTests : public TransformationTestsF, public WithParamInterface<DynamicQuantizeFCParams> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<DynamicQuantizeFCParams>& obj) {
        const auto& p = obj.param;
        std::ostringstream result;
        result << "weights=" << p.weights_type << "_zp=" << p.zp_type << "_precomputed_reduction=" << p.expect_precomputed_reduction;
        result << "_scale=" << p.scale_type << "_fp4_act=" << p.use_fp4_activations << "_expected_act=" << p.expected_act_type;
        return result.str();
    }

protected:
    // Dynamic quantization group size (128) is larger than the weights group size (64):
    // with precomputed reduction it is adjusted to the weights group size, without it it is kept as is.
    static constexpr size_t K = 1024;
    static constexpr size_t N = 256;
    static constexpr size_t wei_group_size = 64;
    static constexpr uint64_t dyn_quan_group_size = 128;
    static constexpr uint64_t mx_group_size = 32;

    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& p = GetParam();
        const ov::Shape decompression_shape{N, K / wei_group_size};
        auto make_weights = [&]() {
            return ov::OutputVector{std::make_shared<ov::op::v0::Constant>(p.weights_type, ov::Shape{N, K}),
                                    std::make_shared<ov::intel_gpu::op::Placeholder>(),
                                    std::make_shared<ov::op::v0::Constant>(p.scale_type, decompression_shape),
                                    p.zp_type == ov::element::dynamic
                                        ? std::make_shared<ov::intel_gpu::op::Placeholder>()->output(0)
                                        : std::make_shared<ov::op::v0::Constant>(p.zp_type, decompression_shape)->output(0)};
        };
        {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, K});
            const auto w = make_weights();
            std::shared_ptr<ov::Node> fc =
                p.zp_type == ov::element::dynamic
                    ? std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w[0], w[1], w[2])
                    : std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, w[0], w[1], w[2], w[3]);
            model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
            manager.register_pass<DynamicQuantizeFullyConnected>(dyn_quan_group_size, false, true, false, false, p.use_fp4_activations);
        }
        {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, K});
            const auto w = make_weights();
            DynamicQuantize::Attributes attrs;
            attrs.quantization_type = DynamicQuantize::QuantizationType::Symmetric;
            attrs.quantization_dt = p.expected_act_type;
            attrs.scale_dt = p.scale_type;  // the pass takes the activation scale type from the FC scale
            // MX formats (f8e8m0 scales) always use group size 32
            const uint64_t expected_gs = p.scale_type == ov::element::f8e8m0 ? mx_group_size : dyn_quan_group_size;
            attrs.group_sizes = {1, 1, p.expect_precomputed_reduction ? wei_group_size : expected_gs};
            if (p.expect_precomputed_reduction) {
                attrs.precomputed_reduction = true;
                attrs.precomputed_reduction_dt = ov::element::i32;
            }
            auto dq = std::make_shared<DynamicQuantize>(input, attrs);
            auto a_zp = std::make_shared<ov::intel_gpu::op::Placeholder>();
            auto precomputed_reduction = p.expect_precomputed_reduction ? dq->output(2) : std::make_shared<ov::intel_gpu::op::Placeholder>()->output(0);
            auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq->output(0),
                                                                                    w[0],
                                                                                    w[1],
                                                                                    w[2],
                                                                                    w[3],
                                                                                    dq->output(1),
                                                                                    a_zp,
                                                                                    precomputed_reduction,
                                                                                    ov::element::f16);
            model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
        }
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
};

TEST_P(DynamicQuantizeFullyConnectedTests, CompareFunctions) {}

// Precomputed reduction is attached only to 8-bit weights with static zero point
const std::vector<DynamicQuantizeFCParams> dynamic_quantize_fc_params = {
    {ov::element::u8, ov::element::u8, true},
    {ov::element::i8, ov::element::u8, true},
    {ov::element::u4, ov::element::u4, false},
    {ov::element::i4, ov::element::u4, false},
    {ov::element::u3, ov::element::u8, false},
    {ov::element::u2, ov::element::u8, false},
};

INSTANTIATE_TEST_SUITE_P(smoke_TransformationTests_PrecomputedReduction,
                         DynamicQuantizeFullyConnectedTests,
                         ::testing::ValuesIn(dynamic_quantize_fc_params),
                         DynamicQuantizeFullyConnectedTests::get_test_case_name);

// (mx)fp8 and (mx)fp4 weights: no precomputed reduction, activation type depends on weights and use_fp4_activations
const std::vector<DynamicQuantizeFCParams> dynamic_quantize_fc_fp_params = {
    {ov::element::f8e4m3, ov::element::dynamic, false, ov::element::f16, false, ov::element::f8e4m3},
    {ov::element::f8e4m3, ov::element::dynamic, false, ov::element::f16, true, ov::element::f8e4m3},
    {ov::element::f8e5m2, ov::element::dynamic, false, ov::element::f16, false, ov::element::f8e5m2},
    {ov::element::f8e5m2, ov::element::dynamic, false, ov::element::f16, true, ov::element::f8e5m2},
    {ov::element::f8e4m3, ov::element::dynamic, false, ov::element::f8e8m0, false, ov::element::f8e4m3},
    {ov::element::f8e4m3, ov::element::dynamic, false, ov::element::f8e8m0, true, ov::element::f8e4m3},
    {ov::element::f8e5m2, ov::element::dynamic, false, ov::element::f8e8m0, false, ov::element::f8e5m2},
    {ov::element::f8e5m2, ov::element::dynamic, false, ov::element::f8e8m0, true, ov::element::f8e5m2},
    {ov::element::f4e2m1, ov::element::dynamic, false, ov::element::f16, false, ov::element::f8e4m3},
    {ov::element::f4e2m1, ov::element::dynamic, false, ov::element::f16, true, ov::element::f4e2m1},
    {ov::element::f4e2m1, ov::element::dynamic, false, ov::element::f8e8m0, false, ov::element::f8e4m3},
    {ov::element::f4e2m1, ov::element::dynamic, false, ov::element::f8e8m0, true, ov::element::f4e2m1},
};

INSTANTIATE_TEST_SUITE_P(smoke_TransformationTests_FP4FP8Weights,
                         DynamicQuantizeFullyConnectedTests,
                         ::testing::ValuesIn(dynamic_quantize_fc_fp_params),
                         DynamicQuantizeFullyConnectedTests::get_test_case_name);

constexpr uint64_t per_token_group_size = std::numeric_limits<uint64_t>::max();

struct DynamicQuantizeFCLayoutParams {
    size_t input_features;
    size_t output_features;
    size_t weight_groups;
    size_t input_rank;
    uint64_t requested_group_size;
    bool transpose_weights;
    bool transpose_scale;
    bool transpose_zero_point;
    bool has_zero_point;
    ov::element::Type weights_type;
    bool precompute_reduction;
    bool asymmetric;
    bool use_gs128_for_int8_per_token;
    bool expect_dynamic_quantize;
};

class DynamicQuantizeFullyConnectedLayoutTests : public TransformationTestsF,
                                                 public WithParamInterface<DynamicQuantizeFCLayoutParams> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<DynamicQuantizeFCLayoutParams>& obj) {
        const auto& p = obj.param;
        std::ostringstream result;
        result << "K" << p.input_features << "_N" << p.output_features << "_G" << p.weight_groups << "_GS";
        if (p.requested_group_size == per_token_group_size) {
            result << "PerToken";
        } else {
            result << p.requested_group_size;
        }
        result << "_Rank" << p.input_rank << "_TB" << p.transpose_weights << "_TS" << p.transpose_scale << "_TZ"
               << p.transpose_zero_point << "_ZP" << p.has_zero_point << "_weights=" << p.weights_type << "_PR"
               << p.precompute_reduction << "_Asym" << p.asymmetric << "_UseGS128" << p.use_gs128_for_int8_per_token;
        return result.str();
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        const auto& p = GetParam();
        auto make_input = [&]() {
            ov::Shape input_shape(p.input_rank, 1);
            input_shape.back() = p.input_features;
            return std::make_shared<ov::op::v0::Parameter>(ov::element::f16, input_shape);
        };
        auto make_decompression_shape = [&](bool transpose) {
            return transpose ? ov::Shape{p.output_features, p.weight_groups} : ov::Shape{p.weight_groups, p.output_features};
        };
        auto make_weights = [&]() {
            const ov::Shape weights_shape = p.transpose_weights ? ov::Shape{p.output_features, p.input_features}
                                                                : ov::Shape{p.input_features, p.output_features};
            ov::OutputVector w{ov::op::v0::Constant::create(p.weights_type, weights_shape, {1}),
                               std::make_shared<ov::intel_gpu::op::Placeholder>(),
                               ov::op::v0::Constant::create(ov::element::f16, make_decompression_shape(p.transpose_scale), {1})};
            if (p.has_zero_point) {
                w.push_back(ov::op::v0::Constant::create(ov::element::u8, make_decompression_shape(p.transpose_zero_point), {0}));
            }
            return w;
        };
        {
            auto input = make_input();
            const auto w = make_weights();
            auto fc = p.has_zero_point
                          ? std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                          w[0],
                                                                                          w[1],
                                                                                          w[2],
                                                                                          w[3],
                                                                                          ov::element::dynamic,
                                                                                          p.transpose_weights,
                                                                                          p.transpose_scale,
                                                                                          p.transpose_zero_point)
                          : std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                                          w[0],
                                                                                          w[1],
                                                                                          w[2],
                                                                                          ov::element::dynamic,
                                                                                          p.transpose_weights,
                                                                                          p.transpose_scale,
                                                                                          p.transpose_zero_point);
            model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
            manager.register_pass<DynamicQuantizeFullyConnected>(p.requested_group_size,
                                                                 p.asymmetric,
                                                                 p.precompute_reduction,
                                                                 p.use_gs128_for_int8_per_token);
        }
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        if (!p.expect_dynamic_quantize) {
            // model_ref defaults to a clone of model, so the transformation must leave the model unchanged
            return;
        }
        {
            auto input = make_input();
            auto w = make_weights();
            if (!p.has_zero_point) {
                w.push_back(std::make_shared<ov::intel_gpu::op::Placeholder>());
            }
            const uint64_t group_size = get_expected_group_size(p);
            const bool is_asymmetric = p.asymmetric && group_size == per_token_group_size;
            const bool expect_precomputed_reduction =
                p.precompute_reduction && p.has_zero_point && group_size != per_token_group_size;

            DynamicQuantize::Attributes attrs;
            attrs.quantization_type =
                is_asymmetric ? DynamicQuantize::QuantizationType::Asymmetric : DynamicQuantize::QuantizationType::Symmetric;
            attrs.quantization_dt = is_asymmetric ? ov::element::u8 : ov::element::i8;
            if (is_asymmetric) {
                attrs.zp_dt = ov::element::u8;
            }
            attrs.scale_dt = ov::element::f16;
            attrs.group_sizes = std::vector<uint64_t>(p.input_rank, 1);
            attrs.group_sizes.back() = group_size;
            if (expect_precomputed_reduction) {
                attrs.precomputed_reduction = true;
                attrs.precomputed_reduction_dt = ov::element::i32;
            }
            auto dq = std::make_shared<DynamicQuantize>(input, attrs);
            auto a_zp = is_asymmetric ? dq->output(2) : std::make_shared<ov::intel_gpu::op::Placeholder>()->output(0);
            auto precomputed_reduction = expect_precomputed_reduction
                                             ? dq->output(is_asymmetric ? 3 : 2)
                                             : std::make_shared<ov::intel_gpu::op::Placeholder>()->output(0);
            auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(dq->output(0),
                                                                                    w[0],
                                                                                    w[1],
                                                                                    w[2],
                                                                                    w[3],
                                                                                    dq->output(1),
                                                                                    a_zp,
                                                                                    precomputed_reduction,
                                                                                    ov::element::f16,
                                                                                    p.transpose_weights,
                                                                                    p.transpose_scale,
                                                                                    p.transpose_zero_point);
            model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
        }
    }

    static uint64_t get_expected_group_size(const DynamicQuantizeFCLayoutParams& p) {
        if (p.requested_group_size == per_token_group_size) {
            return p.use_gs128_for_int8_per_token ? 128 : per_token_group_size;
        }
        if (p.precompute_reduction && p.has_zero_point) {
            return std::min<uint64_t>(p.requested_group_size, p.input_features / p.weight_groups);
        }
        return p.requested_group_size;
    }
};

TEST_P(DynamicQuantizeFullyConnectedLayoutTests, CompareFunctions) {}

// Weights, scale and zero point transpose flags are independent, so the weights group size
// must be derived from the scale/zero point K axis rather than from the weights layout.
const std::vector<DynamicQuantizeFCLayoutParams> dynamic_quantize_fc_layout_params = {
    // K, N, G, rank, group size, TB, TS, TZ, has ZP, weights, precompute, asym, gs128, expect DQ
    {128, 256, 2, 3, 32, true, false, false, true, ov::element::i8, true, false, false, true},
    {128, 256, 2, 3, 32, true, true, true, true, ov::element::i8, true, false, false, true},
    {128, 256, 2, 3, 32, false, true, true, true, ov::element::i8, true, false, false, true},
    {128, 256, 2, 3, 32, false, false, false, true, ov::element::i8, true, false, false, true},
    {128, 256, 2, 2, 32, true, false, false, false, ov::element::i8, true, false, false, true},
    {128, 64, 2, 3, per_token_group_size, true, false, false, true, ov::element::u8, true, true, false, true},
    {256, 128, 2, 3, per_token_group_size, true, false, false, true, ov::element::i8, true, false, true, true},
    // Unsupported cases: group size below 32 and input features not aligned with group size
    {128, 64, 2, 3, 16, true, false, false, true, ov::element::i8, true, false, false, false},
    {120, 64, 2, 3, 32, true, false, false, true, ov::element::i8, true, false, false, false},
};

INSTANTIATE_TEST_SUITE_P(smoke_TransformationTests_WeightLayouts,
                         DynamicQuantizeFullyConnectedLayoutTests,
                         ::testing::ValuesIn(dynamic_quantize_fc_layout_params),
                         DynamicQuantizeFullyConnectedLayoutTests::get_test_case_name);

// Host-only truth table of the u2 int8-activation predicate: it runs on any machine, without Xe2 or Xe3 hardware.
namespace {
constexpr uint64_t per_token = std::numeric_limits<uint64_t>::max();

std::shared_ptr<ov::intel_gpu::op::FullyConnectedCompressed> make_u2_fc(const ov::PartialShape& input_shape = {-1, -1, 1024},
                                                                        size_t wei_group_size = 64,
                                                                        size_t zp_group_size = 64,  // 0: no zero point
                                                                        bool transpose_b_scale = true,
                                                                        bool transpose_b = true) {
    const auto K = static_cast<size_t>(input_shape[input_shape.size() - 1].get_length());
    constexpr size_t N = 256;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, input_shape);
    auto weights = std::make_shared<ov::op::v0::Constant>(ov::element::u2, transpose_b ? ov::Shape{N, K} : ov::Shape{K, N});
    auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    const auto param_shape = [&](size_t group_size) {
        return transpose_b_scale ? ov::Shape{N, K / group_size} : ov::Shape{K / group_size, N};
    };
    auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, param_shape(wei_group_size));
    if (zp_group_size == 0) {
        return std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weights, bias, scale, ov::element::dynamic, transpose_b, transpose_b_scale);
    }
    auto zp = std::make_shared<ov::op::v0::Constant>(ov::element::u8, param_shape(zp_group_size));
    return std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input,
                                                                         weights,
                                                                         bias,
                                                                         scale,
                                                                         zp,
                                                                         ov::element::dynamic,
                                                                         transpose_b,
                                                                         transpose_b_scale,
                                                                         transpose_b_scale);
}

bool takes_int8(const std::shared_ptr<ov::intel_gpu::op::FullyConnectedCompressed>& fc,
                cldnn::gpu_arch arch = cldnn::gpu_arch::xe2,
                uint64_t group_size = per_token,
                bool asymmetric = false,
                uint64_t threshold = 0) {
    return DynamicQuantizeFullyConnected::u2_fc_takes_int8_activations(*fc, arch, group_size, asymmetric, threshold);
}

// The FC with input idx replaced by a u8 Constant of the given shape
std::shared_ptr<ov::intel_gpu::op::FullyConnectedCompressed> with_input(const std::shared_ptr<ov::intel_gpu::op::FullyConnectedCompressed>& fc,
                                                                        size_t idx,
                                                                        const ov::Shape& shape) {
    auto inputs = fc->input_values();
    inputs[idx] = std::make_shared<ov::op::v0::Constant>(ov::element::u8, shape);
    return ov::as_type_ptr<ov::intel_gpu::op::FullyConnectedCompressed>(fc->clone_with_new_inputs(inputs));
}
}  // namespace

TEST(DynamicQuantizeFullyConnectedU2, Int8ActivationsOnXe2AndXe3Only) {
    using cldnn::gpu_arch;
    const auto fc = make_u2_fc();
    for (const auto arch : {gpu_arch::unknown,
                            gpu_arch::gen9,
                            gpu_arch::gen11,
                            gpu_arch::xe_lp,
                            gpu_arch::xe_hp,
                            gpu_arch::xe_hpg,
                            gpu_arch::xe_hpc,
                            gpu_arch::xe2,
                            gpu_arch::xe3,
                            gpu_arch::xe3p}) {
        EXPECT_EQ(takes_int8(fc, arch), arch == gpu_arch::xe2 || arch == gpu_arch::xe3) << static_cast<int>(arch);
    }
}

TEST(DynamicQuantizeFullyConnectedU2, Int8ActivationsRules) {
    // Quantization: symmetric per-token only
    EXPECT_TRUE(takes_int8(make_u2_fc()));
    EXPECT_FALSE(takes_int8(make_u2_fc(), cldnn::gpu_arch::xe2, 128));
    EXPECT_FALSE(takes_int8(make_u2_fc(), cldnn::gpu_arch::xe2, per_token, true));
    // Weights: NK, scales per channel or grouped, zero points absent or grouped, groups along K of a multiple of 32
    EXPECT_TRUE(takes_int8(make_u2_fc({-1, -1, 1024}, 32, 32)));
    EXPECT_FALSE(takes_int8(make_u2_fc({-1, -1, 1024}, 16, 16)));
    EXPECT_FALSE(takes_int8(make_u2_fc({-1, -1, 1024}, 16, 64)));
    EXPECT_FALSE(takes_int8(make_u2_fc({-1, -1, 1024}, 64, 16)));
    EXPECT_TRUE(takes_int8(make_u2_fc({-1, -1, 1024}, 64, 0)));
    EXPECT_TRUE(takes_int8(make_u2_fc({-1, -1, 1024}, 1024, 0)));
    EXPECT_TRUE(takes_int8(make_u2_fc({-1, -1, 1024}, 1024, 64)));
    EXPECT_FALSE(takes_int8(make_u2_fc({-1, -1, 1024}, 64, 1024)));
    EXPECT_FALSE(takes_int8(with_input(make_u2_fc(), 4, {1, 1})));
    EXPECT_FALSE(takes_int8(with_input(make_u2_fc({-1, -1, 1024}, 64, 0), 3, {1, 1})));
    EXPECT_TRUE(takes_int8(make_u2_fc({-1, -1, 1024}, 64, 64, false)));
    EXPECT_TRUE(takes_int8(make_u2_fc({-1, -1, 1024}, 1024, 64, false)));
    EXPECT_FALSE(takes_int8(make_u2_fc({-1, -1, 1024}, 64, 64, true, false)));
    // Weight rows of K = 1088 are 16-byte aligned, of K = 1056 only 8-byte aligned
    EXPECT_TRUE(takes_int8(make_u2_fc({-1, -1, 1088}, 64, 0)));
    EXPECT_FALSE(takes_int8(make_u2_fc({-1, -1, 1056}, 32, 0)));
    EXPECT_FALSE(takes_int8(make_u2_fc({-1, -1, 1056}, 1056, 0)));
    // Static small batches keep f16: at most max(threshold, 192) rows
    EXPECT_FALSE(takes_int8(make_u2_fc({1, 192, 1024})));
    EXPECT_TRUE(takes_int8(make_u2_fc({1, 193, 1024})));
    EXPECT_FALSE(takes_int8(make_u2_fc({1, 193, 1024}), cldnn::gpu_arch::xe2, per_token, false, 256));
}

TEST_F(TransformationTestsF, DynamicQuantizeFullyConnected_RMSDynamicInnermostDim) {
    constexpr size_t K = 4096;
    constexpr size_t N = 256;
    constexpr size_t group_size = 128;
    {
        auto embeddings = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1});
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(embeddings, axis);
        auto gamma = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, K}, {1.0f});
        auto rms = std::make_shared<ov::op::internal::RMS>(unsqueeze, gamma, 1e-6, ov::element::f16);
        auto weights = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{N, K}, {1});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{N, K / group_size}, {1.0f});
        auto zero_points = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{N, K / group_size}, {8});
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(rms, weights, bias, scales, zero_points);
        model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{embeddings});
        manager.register_pass<DynamicQuantizeFullyConnected>(group_size, false, false);
    }
    {
        auto embeddings = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1});
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(embeddings, axis);
        auto shape_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 0, static_cast<int64_t>(K)});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(unsqueeze, shape_pattern, true);
        auto gamma = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, K}, {1.0f});
        auto rms = std::make_shared<ov::op::internal::RMS>(reshape, gamma, 1e-6, ov::element::f16);
        DynamicQuantize::Attributes attributes;
        attributes.quantization_type = DynamicQuantize::QuantizationType::Symmetric;
        attributes.quantization_dt = ov::element::i8;
        attributes.scale_dt = ov::element::f16;
        attributes.group_sizes = {1, 1, group_size};
        auto quantize = std::make_shared<DynamicQuantize>(rms, attributes);
        auto weights = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{N, K}, {1});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{N, K / group_size}, {1.0f});
        auto zero_points = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{N, K / group_size}, {8});
        auto activation_zero_points = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto precomputed = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(quantize->output(0),
                                                                                weights,
                                                                                bias,
                                                                                scales,
                                                                                zero_points,
                                                                                quantize->output(1),
                                                                                activation_zero_points,
                                                                                precomputed,
                                                                                ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{embeddings});
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST(DynamicQuantizeFullyConnectedTransformation, HoistsDQBeforeRMS2DTo3DReshape) {
    constexpr size_t K = 4096;
    constexpr size_t group_size = 128;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, group_size});
    auto gamma = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{group_size}, {1.0f});
    auto rms = std::make_shared<ov::op::internal::RMS>(input, gamma, 1e-6, ov::element::f16);
    auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{-1, 1, static_cast<int64_t>(K)});
    auto reshape = std::make_shared<ov::op::v1::Reshape>(rms, pattern, false);
    auto weights = ov::op::v0::Constant::create(ov::element::i8, ov::Shape{64, K}, {1});
    auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
    auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{64, K / group_size}, {1.0f});
    auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(reshape, weights, bias, scales);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});

    ov::pass::Manager manager;
    manager.register_pass<DynamicQuantizeFullyConnected>(group_size, false, false);
    manager.run_passes(model);

    std::shared_ptr<DynamicQuantize> quantize;
    for (const auto& operation : model->get_ordered_ops()) {
        if (auto current = ov::as_type_ptr<DynamicQuantize>(operation)) {
            quantize = current;
        }
    }
    ASSERT_NE(quantize, nullptr);
    EXPECT_EQ(quantize->get_input_partial_shape(0), (ov::PartialShape{-1, group_size}));
    EXPECT_EQ(quantize->get_group_sizes(), (std::vector<uint64_t>{1, group_size}));
}

// A u2 FC must not adopt the group size of an i8 sibling: oneDNN runs u2 weights with int8 activations per token only.
TEST(DynamicQuantizeFullyConnectedTransformation, U2FcKeepsPerTokenNextToGroupedSibling) {
    constexpr size_t K = 1024;
    constexpr size_t N = 256;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, -1, K});
    const auto make_fc = [&](ov::element::Type weights_type, const std::string& name) {
        auto weights = std::make_shared<ov::op::v0::Constant>(weights_type, ov::Shape{N, K});
        auto bias = std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto scales = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{N, 1}, {1.0f});
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnectedCompressed>(input, weights, bias, scales);
        fc->set_friendly_name(name);
        return fc;
    };
    auto i8_fc = make_fc(ov::element::i8, "i8_fc");
    auto u2_fc = make_fc(ov::element::u2, "u2_fc");
    auto model = std::make_shared<ov::Model>(ov::OutputVector{i8_fc, u2_fc}, ov::ParameterVector{input});

    ov::pass::Manager manager;
    manager.register_pass<DynamicQuantizeFullyConnected>(per_token, false, false, true);
    manager.run_passes(model);

    std::map<std::string, uint64_t> group_sizes;
    for (const auto& operation : model->get_ordered_ops()) {
        if (auto fc = ov::as_type_ptr<ov::intel_gpu::op::FullyConnectedCompressed>(operation)) {
            if (auto quantize = ov::as_type_ptr<DynamicQuantize>(fc->get_input_node_shared_ptr(0))) {
                group_sizes[fc->get_friendly_name()] = quantize->get_group_sizes().back();
            }
        }
    }
    ASSERT_EQ(group_sizes.count("i8_fc"), 1);
    ASSERT_EQ(group_sizes.count("u2_fc"), 1);
    EXPECT_EQ(group_sizes["i8_fc"], 128);
    EXPECT_EQ(group_sizes["u2_fc"], per_token);
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
