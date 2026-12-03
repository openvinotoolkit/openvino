// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils.hpp"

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
#include "openvino/op/swish.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/op/util/avg_pool_base.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_ARM64)
#    include "nodes/executors/jit/u8_oc16_dot_convolution.hpp"
#    include "openvino/op/prelu.hpp"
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

}  // namespace

bool match_fq_mul_conv_bias_same_types(const std::shared_ptr<const ov::Node>& node, FQMulAddPattern pattern) {
    return match_gemm_bias_fq_same_types<ov::op::v1::Convolution>(node,
                                                                  pattern,
                                                                  /* optional_swish_allowed = */ true,
                                                                  /* optional_subtract_allowed = */ true);
}

bool match_conv_fq_same_types(const std::shared_ptr<const ov::Node>& node) {
    return match_gemm_fq_same_types<ov::op::v1::Convolution>(node);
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
                                                             /* optional_swish_allowed = */ false,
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

#if defined(OPENVINO_ARCH_ARM64)
bool matches_sdot_u8_oc16_convolution(const std::shared_ptr<const ov::Node>& node) {
    const auto conv = ov::as_type_ptr<const ov::op::v1::Convolution>(node);
    if (!conv || conv->is_dynamic() || conv->get_strides() != ov::Strides{1, 1} ||
        conv->get_dilations() != ov::Strides{1, 1} || conv->get_pads_begin() != ov::CoordinateDiff{1, 1} ||
        conv->get_pads_end() != ov::CoordinateDiff{1, 1} ||
        !aarch64::U8Oc16DotConvolution::supportsGeometry(conv->get_input_shape(0),
                                                         conv->get_input_shape(1),
                                                         conv->get_output_shape(0))) {
        return false;
    }

    using ov::pass::low_precision::NetworkHelper;
    const auto activation = NetworkHelper::getDequantization(conv);
    const auto weights = NetworkHelper::getDequantization(conv, {ov::element::i8}, 1);
    if (!activation.multiply || activation.subtract || !activation.isPerTensor() ||
        activation.data.get_element_type() != ov::element::u8 || !weights.multiply || weights.subtract ||
        weights.data.get_element_type() != ov::element::i8 ||
        !ov::is_type<ov::op::v0::Constant>(weights.data.get_node_shared_ptr())) {
        return false;
    }

    // Keep the floating bias and PReLU outside the SDOT executor.
    const auto bias = ov::as_type_ptr<ov::op::v1::Add>(get_consumer(conv->output(0)));
    if (!bias) {
        return false;
    }
    const size_t conv_input = bias->get_input_node_ptr(0) == conv.get() ? 0 : 1;
    const size_t bias_input = 1 - conv_input;
    const auto& bias_shape = bias->get_input_partial_shape(bias_input);
    if (!bias_shape.is_static() || !NetworkHelper::isConstantPath(bias->get_input_node_shared_ptr(bias_input))) {
        return false;
    }
    const auto shape = bias_shape.to_shape();
    const auto& output_shape = conv->get_output_shape(0);
    if (shape.size() > output_shape.size()) {
        return false;
    }
    const auto max_offset = output_shape.size() - shape.size();
    size_t offset = max_offset;
    const auto& broadcast = bias->get_autob();
    if (broadcast.m_type == ov::op::AutoBroadcastType::PDPD) {
        if (conv_input != 0 || broadcast.m_axis < -1 || broadcast.m_axis > static_cast<int64_t>(max_offset)) {
            return false;
        }
        if (broadcast.m_axis != -1) {
            offset = static_cast<size_t>(broadcast.m_axis);
        }
    } else if (broadcast.m_type != ov::op::AutoBroadcastType::NUMPY) {
        return false;
    }
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        if (shape[axis] != 1 && (offset + axis != 1 || shape[axis] != output_shape[1])) {
            return false;
        }
    }
    const auto prelu = ov::as_type_ptr<ov::op::v0::PRelu>(get_consumer(bias->output(0)));
    return prelu && prelu->input_value(0) == bias->output(0) &&
           NetworkHelper::isConstantPath(prelu->get_input_node_shared_ptr(1));
}
#endif

bool match_acl_int8_conv_add_multiply_chain(const std::shared_ptr<const ov::Node>& node) {
    const auto conv = ov::as_type_ptr<const ov::op::v1::Convolution>(node);
    if (!conv) {
        return false;
    }

    const auto first_consumer = get_consumer(conv->output(0));
    if (!first_consumer) {
        return false;
    }

    if (ov::is_type<ov::op::v0::FakeQuantize>(first_consumer)) {
        return true;
    }

    const auto add = ov::as_type_ptr<const ov::op::v1::Add>(first_consumer);
    if (!add) {
        return false;
    }

    // Accept Conv->FQ, Conv->Add->FQ, and Conv->Add->Swish->FQ (ACL i8/u8->f32 path).
    const auto second_consumer = get_consumer(add->output(0));
    if (!second_consumer) {
        return false;
    }

    if (ov::is_type<ov::op::v0::FakeQuantize>(second_consumer)) {
        return true;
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
