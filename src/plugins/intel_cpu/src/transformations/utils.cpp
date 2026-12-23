// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "low_precision/network_helper.hpp"
#include "low_precision/resolve_precision_attribute.hpp"
#include "openvino/core/descriptor/output.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/op/util/avg_pool_base.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_ARM64)
#    include <algorithm>
#    include <limits>

#    include "low_precision/weightable_layer_transformation.hpp"
#    include "nodes/executors/aarch64/int8_convolution_executor.hpp"
#    include "nodes/executors/aarch64/sparse_i8mm_convolution_executor.hpp"
#    include "nodes/executors/common/common_utils.hpp"
#    include "openvino/op/relu.hpp"
#    include "transformations/cpu_opset/arm/pass/conv_mul_add_fq_block.hpp"
#endif

using namespace ov::pass::pattern;

namespace ov::intel_cpu {

namespace {

std::shared_ptr<ov::Node> get_consumer(const ov::Output<const ov::Node>& output) {
    const auto& consumers = output.get_target_inputs();
    if (consumers.size() != 1) {
        return nullptr;
    }

    return consumers.begin()->get_node()->shared_from_this();
}

bool is_per_tensor_input(const ov::Output<ov::Node>& input) {
    const auto constant = ov::as_type_ptr<const ov::op::v0::Constant>(input.get_node_shared_ptr());
    return constant != nullptr && shape_size(constant->get_shape()) == 1;
}

// Verify that Add applies a scalar or per-output-channel constant bias with NUMPY broadcasting.
// Required for Conv->Add->{FakeQuantize,PRelu} admission because LPT treats Add as convolution bias (mis-pairing
// per-channel dequantization scales with a spatially broadcast constant), and ConvertConvolutionBias moves bias
// before the scale using NUMPY broadcasting.
bool is_channel_bias_add(const std::shared_ptr<const ov::op::v1::Convolution>& conv,
                         const std::shared_ptr<const ov::op::v1::Add>& add) {
    const auto& out_pshape = conv->get_output_partial_shape(0);
    if (!out_pshape.rank().is_static() || add->get_autob().m_type != ov::op::AutoBroadcastType::NUMPY) {
        return false;
    }
    const size_t conv_input = add->get_input_node_ptr(0) == conv.get() ? 0 : 1;
    const size_t bias_input = 1 - conv_input;
    const auto& bias_pshape = add->get_input_partial_shape(bias_input);
    if (!bias_pshape.is_static() ||
        !ov::pass::low_precision::NetworkHelper::isConstantPath(add->get_input_node_shared_ptr(bias_input))) {
        return false;
    }
    const auto shape = bias_pshape.to_shape();
    const size_t out_rank = static_cast<size_t>(out_pshape.rank().get_length());
    if (shape.size() > out_rank) {
        return false;
    }
    const size_t offset = out_rank - shape.size();
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        if (shape[axis] != 1 &&
            (offset + axis != 1 ||
             (out_pshape[1].is_static() && shape[axis] != static_cast<size_t>(out_pshape[1].get_length())))) {
            return false;
        }
    }
    return true;
}

#if defined(OPENVINO_ARCH_ARM64)
bool has_acl_compatible_fq_input_shift(const std::shared_ptr<const ov::op::v0::FakeQuantize>& fq) {
    const auto low = ov::as_type_ptr<ov::op::v0::Constant>(fq->get_input_node_shared_ptr(1));
    const auto high = ov::as_type_ptr<ov::op::v0::Constant>(fq->get_input_node_shared_ptr(2));
    if (!low || !high) {
        return false;
    }
    const auto lows = low->cast_vector<float>();
    const auto highs = high->cast_vector<float>();
    if (lows.empty() || highs.empty() || fq->get_levels() < 2) {
        return false;
    }
    if (lows.size() != 1 && highs.size() != 1 && low->get_shape() != high->get_shape()) {
        return false;
    }
    std::vector<float> shifts(std::max(lows.size(), highs.size()));
    for (size_t channel = 0; channel < shifts.size(); ++channel) {
        const auto min = lows[lows.size() == 1 ? 0 : channel];
        const auto max = highs[highs.size() == 1 ? 0 : channel];
        const auto range = max - min;
        if (!(range > 0.F) || !std::isfinite(range)) {
            return false;
        }
        shifts[channel] = -min * static_cast<float>(fq->get_levels() - 1) / range;
        const auto offset = std::round(shifts[channel]);
        if (!std::isfinite(offset) || static_cast<double>(offset) < std::numeric_limits<int32_t>::min() ||
            static_cast<double>(offset) > std::numeric_limits<int32_t>::max() ||
            std::fabs(shifts[channel] - offset) > 0.00005F) {
            return false;
        }
    }
    return isPerTensorDataWithTolerance(shifts, 0.00005F);
}

bool has_symmetric_i8_const_weights(const std::shared_ptr<const ov::op::v1::Convolution>& conv) {
    using ov::pass::low_precision::NetworkHelper;
    const auto wei_dq = NetworkHelper::getDequantization(conv, {ov::element::i8}, 1);
    const auto wei_data_node = wei_dq.data.get_node_shared_ptr();
    if (wei_data_node != nullptr && !wei_dq.subtract && wei_dq.data.get_element_type() == ov::element::i8 &&
        (ov::is_type<ov::op::v0::Constant>(wei_data_node) ||
         (ov::is_type<ov::op::v0::FakeQuantize>(wei_data_node) && NetworkHelper::isConstantPath(wei_data_node)))) {
        return true;
    }
    if (!wei_dq.empty()) {
        return false;
    }
    const auto wei_fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(conv->get_input_node_shared_ptr(1));
    if (!wei_fq || !NetworkHelper::isQuantizeSupported(wei_fq) || !NetworkHelper::isConstantPath(wei_fq)) {
        return false;
    }
    const auto mutable_conv = std::const_pointer_cast<ov::op::v1::Convolution>(conv);
    const auto wei_precision =
        ov::pass::low_precision::WeightableLayerTransformation::getDataPrecisionOnWeights(mutable_conv,
                                                                                          {ov::element::i8});
    return !wei_precision.empty() && wei_precision.precision == ov::element::i8 && !wei_precision.hasZeroPoint;
}

// Admits U8Oc16-backed Conv->Add->PRelu chains and temporarily exempts them from match_conv_stride_oc_ic_limit.
// TODO: Remove the match_conv_stride_oc_ic_limit exemption when match_conv_stride_oc_ic_limit is removed in #40778.
bool is_arm64_u8_oc16_conv(const std::shared_ptr<const ov::op::v1::Convolution>& conv) {
    if (conv->is_dynamic() || conv->get_strides() != ov::Strides{1, 1} || conv->get_dilations() != ov::Strides{1, 1} ||
        conv->get_pads_begin() != ov::CoordinateDiff{1, 1} || conv->get_pads_end() != ov::CoordinateDiff{1, 1}) {
        return false;
    }
    const auto act_dq = ov::pass::low_precision::NetworkHelper::getDequantization(conv);
    const bool is_u8_act_no_zp =
        act_dq.data.get_node() != nullptr && !act_dq.subtract && act_dq.data.get_element_type() == ov::element::u8;
    return is_u8_act_no_zp && has_symmetric_i8_const_weights(conv) &&
           aarch64::Int8ConvolutionExecutor::supportsU8Oc16Geometry(conv->get_input_shape(0),
                                                                    conv->get_input_shape(1),
                                                                    conv->get_output_shape(0));
}

// Temporarily exempts Oc1-backed INT8 3x3 convolutions from match_conv_stride_oc_ic_limit.
// TODO: Remove when match_conv_stride_oc_ic_limit is removed in #40778.
bool is_arm64_oc1_conv(const std::shared_ptr<const ov::op::v1::Convolution>& conv) {
    if (conv->is_dynamic() || conv->get_dilations() != ov::Strides{1, 1}) {
        return false;
    }
    const auto act_dq = ov::pass::low_precision::NetworkHelper::getDequantization(conv);
    const bool is_i8_act =
        act_dq.data.get_node() != nullptr && !act_dq.subtract && act_dq.data.get_element_type() == ov::element::i8;
    const bool is_u8_act =
        act_dq.data.get_node() != nullptr && act_dq.data.get_element_type() == ov::element::u8 &&
        (!act_dq.subtract || (act_dq.subtractConstant != nullptr && is_uniform_zero_point(act_dq.subtractConstant)));
    return (is_i8_act || is_u8_act) && has_symmetric_i8_const_weights(conv) &&
           aarch64::Int8ConvolutionExecutor::supportsOc1Geometry(conv->get_input_shape(0),
                                                                 conv->get_input_shape(1),
                                                                 conv->get_output_shape(0),
                                                                 conv->get_strides(),
                                                                 {0, 0},
                                                                 conv->get_pads_begin(),
                                                                 conv->get_pads_end());
}

// Shared input/attribute check for ARM64 SparseI8mm 3x3 convolutions (u8 activation with optional uniform zp,
// symmetric i8 constant weights).
bool has_arm64_sparse_i8mm_inputs(const std::shared_ptr<const ov::op::v1::Convolution>& conv) {
    if (conv->is_dynamic() || conv->get_strides() != ov::Strides{1, 1} || conv->get_dilations() != ov::Strides{1, 1} ||
        conv->get_pads_begin() != ov::CoordinateDiff{1, 1} || conv->get_pads_end() != ov::CoordinateDiff{1, 1}) {
        return false;
    }
    const auto act_dq = ov::pass::low_precision::NetworkHelper::getDequantization(conv);
    const bool is_u8_act = act_dq.data.get_node() != nullptr && act_dq.data.get_element_type() == ov::element::u8;
    if (!is_u8_act || !has_symmetric_i8_const_weights(conv)) {
        return false;
    }
    if (act_dq.subtract) {
        const auto zp_const = act_dq.subtractConstant;
        if (!zp_const || !is_uniform_zero_point(zp_const)) {
            return false;
        }
    }
    return true;
}

// Admits SparseI8mm F32-backed Conv->Add->PRelu chains and exempts them from match_conv_stride_oc_ic_limit.
bool is_arm64_sparse_i8mm_f32_conv(const std::shared_ptr<const ov::op::v1::Convolution>& conv) {
    if (!has_arm64_sparse_i8mm_inputs(conv) ||
        !aarch64::SparseI8mmConvolutionExecutor::supportsF32Geometry(conv->get_input_shape(0),
                                                                     conv->get_input_shape(1),
                                                                     conv->get_output_shape(0))) {
        return false;
    }
    const auto add = ov::as_type_ptr<const ov::op::v1::Add>(get_consumer(conv->output(0)));
    if (!add || !is_channel_bias_add(conv, add)) {
        return false;
    }
    const auto prelu = ov::as_type_ptr<const ov::op::v0::PRelu>(get_consumer(add->output(0)));
    return prelu != nullptr && prelu->get_input_node_ptr(0) == add.get();
}

std::vector<float> get_sparse_i8mm_dq_scales(const std::shared_ptr<const ov::op::v1::Convolution>& conv) {
    using ov::pass::low_precision::NetworkHelper;
    const auto act_dq = NetworkHelper::getDequantization(conv);
    if (!act_dq.multiplyConstant || shape_size(act_dq.multiplyConstant->get_shape()) == 0) {
        return {};
    }
    const auto act_scale = act_dq.multiplyConstant->cast_vector<float>().front();
    const auto wei_dq = NetworkHelper::getDequantization(conv, {ov::element::i8}, 1);
    if (wei_dq.multiplyConstant) {
        auto scales = wei_dq.multiplyConstant->cast_vector<float>();
        for (auto& scale : scales) {
            scale *= act_scale;
        }
        return scales;
    }

    const auto wei_fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(conv->get_input_node_shared_ptr(1));
    if (!wei_fq) {
        return {act_scale};
    }
    const auto low = ov::as_type_ptr<ov::op::v0::Constant>(wei_fq->get_input_node_shared_ptr(3));
    const auto high = ov::as_type_ptr<ov::op::v0::Constant>(wei_fq->get_input_node_shared_ptr(4));
    if (!low || !high || wei_fq->get_levels() < 2) {
        return {};
    }
    const auto lows = low->cast_vector<float>();
    const auto highs = high->cast_vector<float>();
    if (lows.empty() || highs.empty() || (lows.size() != highs.size() && lows.size() != 1 && highs.size() != 1)) {
        return {};
    }
    std::vector<float> scales(std::max(lows.size(), highs.size()));
    for (size_t channel = 0; channel < scales.size(); ++channel) {
        const auto range = highs[highs.size() == 1 ? 0 : channel] - lows[lows.size() == 1 ? 0 : channel];
        scales[channel] = act_scale * (range / static_cast<float>(wei_fq->get_levels() - 1));
    }
    return scales;
}

// Exempts SparseI8mm U8-backed 3x3 convolutions with u8 FakeQuantize tails from match_conv_stride_oc_ic_limit.
bool is_arm64_sparse_i8mm_u8_conv(const std::shared_ptr<const ov::op::v1::Convolution>& conv) {
    if (!has_arm64_sparse_i8mm_inputs(conv) ||
        !aarch64::SparseI8mmConvolutionExecutor::supportsU8Geometry(conv->get_input_shape(0),
                                                                    conv->get_input_shape(1),
                                                                    conv->get_output_shape(0))) {
        return false;
    }
    auto consumer = get_consumer(conv->output(0));
    if (const auto add = ov::as_type_ptr<const ov::op::v1::Add>(consumer)) {
        if (!is_channel_bias_add(conv, add)) {
            return false;
        }
        consumer = get_consumer(add->output(0));
    }
    if (consumer && ov::is_type<ov::op::v0::Relu>(consumer)) {
        consumer = get_consumer(consumer->output(0));
    }
    const auto fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(consumer);
    if (!fq || fq->get_levels() != 256) {
        return false;
    }
    // SparseI8mm U8 requantization requires per-tensor FakeQuantize bounds; per-channel shifts cannot be
    // represented by SparseI8mm or ACL destination quantization.
    for (size_t i = 1; i < fq->get_input_size(); ++i) {
        if (!is_per_tensor_input(fq->input_value(i))) {
            return false;
        }
    }
    const auto low = ov::as_type_ptr<ov::op::v0::Constant>(fq->get_input_node_shared_ptr(1));
    const auto high = ov::as_type_ptr<ov::op::v0::Constant>(fq->get_input_node_shared_ptr(2));
    const auto dq_scales = get_sparse_i8mm_dq_scales(conv);
    if ((dq_scales.size() != 1 && dq_scales.size() != conv->get_output_shape(0)[1]) ||
        !aarch64::SparseI8mmConvolutionExecutor::supportsU8Requantization(low->cast_vector<float>().front(),
                                                                          high->cast_vector<float>().front(),
                                                                          dq_scales)) {
        return false;
    }
    const auto resolved_precision = ov::pass::low_precision::ResolvePrecisionAttribute::getDataPrecision(fq);
    return resolved_precision.empty() ? fq->get_output_element_type(0) == ov::element::u8
                                      : resolved_precision.precision == ov::element::Type_t::u8;
}
#endif

}  // namespace

bool match_fq_mul_conv_bias_same_types(const std::shared_ptr<const ov::Node>& node, FQMulAddPattern pattern) {
    return match_gemm_bias_fq_same_types<ov::op::v1::Convolution>(node,
                                                                  pattern,
                                                                  /* optional_activation_allowed = */ true,
                                                                  /* optional_subtract_allowed = */ true);
}

bool match_conv_fq_same_types(const std::shared_ptr<const ov::Node>& node) {
    return match_gemm_fq_same_types<ov::op::v1::Convolution>(node,
                                                             /* optional_relu_allowed = */ true,
                                                             /* optional_subtract_allowed = */ true);
}

bool match_acl_int8_pooling_fq_chain(const std::shared_ptr<const ov::Node>& node) {
    if (!node || !ov::is_type<const ov::op::v0::FakeQuantize>(node) || node->get_input_size() == 0) {
        return false;
    }

    const auto pool = node->get_input_node_shared_ptr(0);
    if (pool->output(0).get_target_inputs().size() != 1) {
        return false;
    }

    const auto avg_pool = ov::as_type_ptr<const ov::op::util::AvgPoolBase>(pool);
    if (avg_pool && avg_pool->get_rounding_type() == ov::op::RoundingType::CEIL) {
        return false;
    }

    // ACL int8 pooling takes a single destination scale and zero point, so a FakeQuantize with per-channel ranges
    // is not fused (see Pooling::canFuse) and has to be decomposed.
    for (size_t i = 1; i < node->get_input_size(); i++) {
        if (!is_per_tensor_input(node->input_value(i))) {
            return false;
        }
    }

    // returns true if Pooling-FQ chain will be fused into int8 pooling and handled by ACL executor
    return any_of(node->get_output_element_type(0), ov::element::Type_t::u8, ov::element::Type_t::i8) &&
           (ov::is_type_any_of<ov::op::v1::AvgPool, ov::op::v14::AvgPool, ov::op::v16::AvgPool>(pool) ||
            ov::is_type_any_of<ov::op::v1::MaxPool, ov::op::v8::MaxPool, ov::op::v14::MaxPool>(pool));
}

bool match_acl_int8_conv_fq_chain(const std::shared_ptr<const ov::Node>& node) {
    if (!node) {
        return false;
    }
    // returns true if Conv-Add-Mul-FQ chain will be fused into int8 convolution and handled by ACL executor
    // int8 ACL Convolution executor supports only same activation and FQ output types
    return ov::is_type<const ov::op::v0::FakeQuantize>(node) &&
           any_of(node->get_output_element_type(0), ov::element::Type_t::u8, ov::element::Type_t::i8) &&
           (match_conv_fq_same_types(node) || match_fq_mul_conv_bias_same_types(node, FQMulAddPattern::ConvAddMul));
}

bool match_acl_int8_matmul_fq_chain(const std::shared_ptr<const ov::Node>& node) {
    if (!ov::is_type<const ov::op::v0::FakeQuantize>(node)) {
        return false;
    }

    const auto is_per_tensor_scale = [](const std::shared_ptr<const ov::Node>& fq) {
        return is_per_tensor_input(fq->input_value(1)) && is_per_tensor_input(fq->input_value(2));
    };
    return match_gemm_bias_fq_same_types<ov::op::v0::MatMul>(node,
                                                             FQMulAddPattern::ConvAddMul,
                                                             /* optional_activation_allowed = */ false,
                                                             /* optional_subtract_allowed = */ false,
                                                             type_matches_any({ov::element::i8, ov::element::u8}),
                                                             is_per_tensor_scale);
}

bool is_acl_int8_avg_pool_lpt_skipped(const std::shared_ptr<const ov::Node>& node,
                                      const std::vector<ov::element::Type>& defaultPrecisions) {
    const auto avg_pool = ov::as_type_ptr<const ov::op::util::AvgPoolBase>(node);
    if (!avg_pool) {
        return true;
    }

    const auto& input_pshape = avg_pool->get_input_partial_shape(0);
    const auto input_rank = input_pshape.rank();
    if (input_rank.is_dynamic() || input_rank.get_length() == 5) {
        return true;
    }

    const auto dequantization = ov::pass::low_precision::NetworkHelper::getDequantization(avg_pool, defaultPrecisions);
    if (dequantization.empty() ||
        !any_of(dequantization.data.get_element_type(), ov::element::Type_t::u8, ov::element::Type_t::i8)) {
        return true;
    }

    // ACL rejects NCHW AvgPool with CEIL rounding in the executor wrapper.
    if (avg_pool->get_rounding_type() == op::RoundingType::CEIL) {
        return true;
    }

    const auto fq_consumer = get_consumer(avg_pool->output(0));
    if (!fq_consumer) {
        return true;
    }

    const auto fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(fq_consumer);
    if (!fq) {
        return true;
    }

    const auto resolved_precision = ov::pass::low_precision::ResolvePrecisionAttribute::getDataPrecision(fq);
    return resolved_precision.empty() ||
           !any_of(resolved_precision.precision, ov::element::Type_t::u8, ov::element::Type_t::i8) ||
           dequantization.data.get_element_type() != resolved_precision.precision;
}

bool match_acl_int8_conv_add_multiply_chain(const std::shared_ptr<const ov::Node>& node) {
    const auto conv = ov::as_type_ptr<const ov::op::v1::Convolution>(node);
    if (!conv) {
        return false;
    }

    const auto first_consumer = get_consumer(conv->output(0));
    if (!first_consumer) {
        return false;
    }

    if (const auto fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(first_consumer)) {
#if defined(OPENVINO_ARCH_ARM64)
        return has_acl_compatible_fq_input_shift(fq);
#else
        return true;
#endif
    }

#if defined(OPENVINO_ARCH_ARM64)
    if (ov::is_type<ov::op::v0::Relu>(first_consumer)) {
        return is_arm64_sparse_i8mm_u8_conv(conv);
    }
#endif

    const auto add = ov::as_type_ptr<const ov::op::v1::Add>(first_consumer);
    if (!add) {
        return false;
    }

    // Accept Conv->FQ, Conv->Relu->FQ (ARM64 SparseI8mm), Conv->Add->FQ, Conv->Add->Relu->FQ (ARM64 SparseI8mm),
    // Conv->Add->Swish->FQ and Conv->Add->PRelu (no FQ required).
    const auto second_consumer = get_consumer(add->output(0));
    if (!second_consumer) {
        return false;
    }

    if (const auto fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(second_consumer)) {
#if defined(OPENVINO_ARCH_ARM64)
        if (!has_acl_compatible_fq_input_shift(fq)) {
            return false;
        }
#endif
        return is_channel_bias_add(conv, add);
    }

#if defined(OPENVINO_ARCH_ARM64)
    if (ov::is_type<ov::op::v0::Relu>(second_consumer)) {
        return is_arm64_sparse_i8mm_u8_conv(conv);
    }
#endif

    if (ov::is_type<ov::op::v0::PRelu>(second_consumer)) {
#if defined(OPENVINO_ARCH_ARM64)
        return is_channel_bias_add(conv, add) && second_consumer->get_input_node_ptr(0) == add.get() &&
               (is_arm64_u8_oc16_conv(conv) || is_arm64_sparse_i8mm_f32_conv(conv));
#else
        return false;
#endif
    }

    if (ov::is_type<ov::op::v4::Swish>(second_consumer)) {
        const auto third_consumer = get_consumer(second_consumer->output(0));
        return third_consumer && ov::is_type<ov::op::v0::FakeQuantize>(third_consumer);
    }

    return false;
}

bool match_conv_stride_oc_ic_limit(const std::shared_ptr<const ov::Node>& node,
                                   const std::vector<int64_t>& strides,
                                   const ov::Shape& kernel_shape,
                                   size_t oc_ic_limit) {
#if defined(OPENVINO_ARCH_ARM64)
    // Temporary per-PR exemption for ARM64 Int8ConvolutionExecutor / SparseI8mmConvolutionExecutor;
    // match_conv_stride_oc_ic_limit is removed in #40778.
    if (const auto conv = ov::as_type_ptr<const ov::op::v1::Convolution>(node);
        conv && (is_arm64_u8_oc16_conv(conv) || is_arm64_oc1_conv(conv) || is_arm64_sparse_i8mm_u8_conv(conv) ||
                 is_arm64_sparse_i8mm_f32_conv(conv))) {
        return false;
    }
#endif
    const auto weights_shape = "OC, IC, " + std::to_string(kernel_shape[0]) + ", " + std::to_string(kernel_shape[1]);
    const auto weights_m = any_input(has_static_shape() && shape_matches(weights_shape));
    const auto conv_m = wrap_type<ov::op::v1::Convolution>({any_input(), weights_m}, {{"strides", strides}});
    Matcher matcher(conv_m);
    if (!matcher.match(std::const_pointer_cast<ov::Node>(node))) {
        return false;
    }

    const auto& symbols = matcher.get_symbols();
    const auto oc = symbols.at("OC").i();
    const auto ic = symbols.at("IC").i();
    return (oc >= 0 && static_cast<size_t>(oc) < oc_ic_limit) || (ic >= 0 && static_cast<size_t>(ic) < oc_ic_limit);
}

}  // namespace ov::intel_cpu
