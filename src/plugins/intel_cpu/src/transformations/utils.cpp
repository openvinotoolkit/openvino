// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "low_precision/layer_transformation.hpp"
#include "low_precision/network_helper.hpp"
#include "low_precision/quantization_details.hpp"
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
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/group_conv.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/prelu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/op/util/avg_pool_base.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/type_relaxed.hpp"
#include "utils/general_utils.h"
#include "utils/ngraph_utils.hpp"

#if defined(OPENVINO_ARCH_ARM64)
#    include "low_precision/weightable_layer_transformation.hpp"
#    include "nodes/executors/aarch64/int8_convolution_executor.hpp"
#    include "transformations/cpu_opset/arm/pass/conv_mul_add_fq_block.hpp"
#endif

#if defined(OPENVINO_ARCH_X86_64)
#    include "cpu/x64/cpu_isa_traits.hpp"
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
#endif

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

    // Accept Conv->FQ, Conv->Add->FQ, Conv->Add->Swish->FQ and Conv->Add->PRelu (no FQ required).
    const auto second_consumer = get_consumer(add->output(0));
    if (!second_consumer) {
        return false;
    }

    if (ov::is_type<ov::op::v0::FakeQuantize>(second_consumer)) {
        return is_channel_bias_add(conv, add);
    }

    if (ov::is_type<ov::op::v0::PRelu>(second_consumer)) {
#if defined(OPENVINO_ARCH_ARM64)
        return is_channel_bias_add(conv, add) && second_consumer->get_input_node_ptr(0) == add.get() &&
               is_arm64_u8_oc16_conv(conv);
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
    // Temporary per-PR exemption for ARM64 Int8ConvolutionExecutor; match_conv_stride_oc_ic_limit is removed in #40778.
    if (const auto conv = ov::as_type_ptr<const ov::op::v1::Convolution>(node);
        conv && (is_arm64_u8_oc16_conv(conv) || is_arm64_oc1_conv(conv))) {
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

namespace {
#if defined(OPENVINO_ARCH_X86_64)
bool is_safe_depthwise_group_conv(const std::shared_ptr<const ov::Node>& node) {
    const auto gconv = ov::as_type_ptr<const ov::op::v1::GroupConvolution>(node);
    if (!gconv) {
        return false;
    }
    const auto data_pshape = gconv->get_input_partial_shape(0);
    const auto weights_pshape = gconv->get_input_partial_shape(1);
    if (data_pshape.rank().is_dynamic() || weights_pshape.rank().is_dynamic()) {
        return false;
    }
    const auto w_rank = weights_pshape.rank().get_length();
    if ((w_rank != 4 && w_rank != 5 && w_rank != 6) || w_rank != data_pshape.rank().get_length() + 1) {
        return false;
    }
    if (data_pshape[1].is_dynamic() || weights_pshape[0].is_dynamic() || weights_pshape[1].is_dynamic() ||
        weights_pshape[2].is_dynamic()) {
        return false;
    }
    const auto groups = weights_pshape[0].get_length();
    const auto c_out_per_group = weights_pshape[1].get_length();
    const auto c_in_per_group = weights_pshape[2].get_length();
    return c_in_per_group == 1 && c_out_per_group == 1 && data_pshape[1].get_length() == groups;
}

bool is_avx2_or_lower_in_priority(const std::shared_ptr<const ov::Node>& node) {
    std::string priority = getImplPriorityValue(std::const_pointer_cast<ov::Node>(node));
    if (priority.empty()) {
        return false;
    }
    std::transform(priority.begin(), priority.end(), priority.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    size_t start = 0;
    while (start <= priority.size()) {
        const size_t comma = priority.find(',', start);
        std::string token = priority.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        const auto first = token.find_first_not_of(" \t");
        if (first != std::string::npos) {
            token.erase(0, first);
            token.erase(token.find_last_not_of(" \t") + 1);
        } else {
            token.clear();
        }
        if (token.rfind("cpu:", 0) == 0) {
            token.erase(0, 4);
        }
        // Any AVX2/SSE/AVX candidate means a non-VNNI AVX2/SSE kernel may be selected
        // even on a host supporting AVX-512 VNNI or AMX.
        if (token.find("avx2") != std::string::npos || token.find("sse") != std::string::npos || token == "jit_avx" ||
            token == "avx" || token.rfind("jit_avx_", 0) == 0) {
            return true;
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return false;
}
#endif
}  // namespace

bool is_unsafe_avx2_conv(const std::shared_ptr<const ov::Node>& node) {
#if defined(OPENVINO_ARCH_X86_64)
    if (!node || node->get_input_size() < 2) {
        return false;
    }

    // Verified in pinned oneDNN (7b58b19438): compute_ker_dw uses vpmaddwd with 32-bit
    // accumulation for 1D/2D/3D depthwise convolutions (no vpmaddubsw saturation hazard).
    if (is_safe_depthwise_group_conv(node)) {
        return false;
    }

    // Only exempt AVX-512 VNNI / AMX when the node's primitive priority does not allow AVX2/SSE.
    if (is_avx2_or_lower_in_priority(node)) {
        if (dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2_vnni)) {
            return false;
        }
    } else if (dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_amx) ||
               dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_vnni) ||
               dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2_vnni)) {
        return false;
    }

    auto weights_input = node->input_value(1);
    auto current = weights_input.get_node_shared_ptr();

    while (current) {
        if (auto reshape = ov::as_type_ptr<const ov::op::v1::Reshape>(current)) {
            current = reshape->get_input_node_shared_ptr(0);
        } else if (auto transpose = ov::as_type_ptr<const ov::op::v1::Transpose>(current)) {
            current = transpose->get_input_node_shared_ptr(0);
        } else if (auto multiply = ov::as_type_ptr<const ov::op::v1::Multiply>(current)) {
            const auto dqConstBranch = ov::pass::low_precision::NetworkHelper::getDQConstBranchIndex(
                std::static_pointer_cast<ov::Node>(std::const_pointer_cast<ov::op::v1::Multiply>(multiply)));
            if (dqConstBranch.has_value()) {
                current = multiply->get_input_node_shared_ptr(1 - dqConstBranch.value());
            } else {
                return true;
            }
        } else if (ov::is_type<ov::op::v1::Subtract>(current)) {
            // Shifted zero-point weights (e.g. u8 - zp) can map [0, 63] to negative i8 values < -64.
            return true;
        } else if (auto convert = ov::as_type_ptr<const ov::op::v0::Convert>(current)) {
            current = convert->get_input_node_shared_ptr(0);
        } else if (auto constant = ov::as_type_ptr<const ov::op::v0::Constant>(current)) {
            const auto& element_type = constant->get_element_type();
            if (element_type == ov::element::i8) {
                const auto* data = constant->get_data_ptr<int8_t>();
                const size_t count = ov::shape_size(constant->get_shape());
                for (size_t i = 0; i < count; ++i) {
                    if (data[i] < -64 || data[i] > 63) {
                        return true;
                    }
                }
                return false;
            } else if (element_type == ov::element::u8) {
                const auto* data = constant->get_data_ptr<uint8_t>();
                const size_t count = ov::shape_size(constant->get_shape());
                for (size_t i = 0; i < count; ++i) {
                    if (data[i] > 63) {
                        return true;
                    }
                }
                return false;
            }
            return false;
        } else if (auto fq = ov::as_type_ptr<const ov::op::v0::FakeQuantize>(current)) {
            const auto olPShape = fq->get_input_partial_shape(3);
            const auto ohPShape = fq->get_input_partial_shape(4);
            if (olPShape.is_dynamic() || ohPShape.is_dynamic() || olPShape != ohPShape) {
                return true;
            }
            auto non_const_fq = std::const_pointer_cast<ov::op::v0::FakeQuantize>(fq);
            const auto quantizationDetails = ov::pass::low_precision::QuantizationDetails::getDetails(non_const_fq);
            if (quantizationDetails.empty()) {
                return true;
            }

            const auto precisions = ov::pass::low_precision::getOutputPrecisionAttribute(non_const_fq->output(0))
                                        .value_or(std::vector<ov::element::Type>{ov::element::i8});
            const auto dataPrecision =
                ov::pass::low_precision::LayerTransformation::getDataPrecision(non_const_fq,
                                                                               quantizationDetails,
                                                                               precisions);
            if (dataPrecision.empty()) {
                return true;
            }

            const auto& outputLow = fq->input_value(3);
            const std::vector<float> minValues(quantizationDetails.outputLowValues.size(), dataPrecision.min);
            const std::vector<float> maxValues(quantizationDetails.outputHighValues.size(), dataPrecision.max);

            auto newMin =
                std::make_shared<ov::opset1::Constant>(outputLow.get_element_type(), outputLow.get_shape(), minValues);
            auto newMax =
                std::make_shared<ov::opset1::Constant>(outputLow.get_element_type(), outputLow.get_shape(), maxValues);

            auto newFQ = ov::pass::low_precision::NetworkHelper::fold_fake_quantize(
                std::make_shared<ov::op::TypeRelaxed<ov::opset1::FakeQuantize>>(
                    fq->input_value(0),
                    ov::pass::low_precision::NetworkHelper::getSingleConsumerConstant(fq->input_value(1)),
                    ov::pass::low_precision::NetworkHelper::getSingleConsumerConstant(fq->input_value(2)),
                    newMin->output(0),
                    newMax->output(0),
                    fq->get_levels(),
                    fq->get_auto_broadcast()),
                true);

            auto foldedConst = ov::as_type_ptr<ov::op::v0::Constant>(newFQ);
            if (!foldedConst || foldedConst->get_element_type() != dataPrecision.precision) {
                foldedConst = ov::as_type_ptr<ov::op::v0::Constant>(
                    ov::pass::low_precision::fold<ov::op::v0::Convert>(newFQ->output(0), dataPrecision.precision));
            }

            if (!foldedConst) {
                return true;
            }

            if (foldedConst->get_element_type() == ov::element::i8) {
                const auto* data = foldedConst->get_data_ptr<int8_t>();
                const size_t count = ov::shape_size(foldedConst->get_shape());
                for (size_t i = 0; i < count; ++i) {
                    if (data[i] < -64 || data[i] > 63) {
                        return true;
                    }
                }
                return false;
            } else if (foldedConst->get_element_type() == ov::element::u8) {
                const auto* data = foldedConst->get_data_ptr<uint8_t>();
                const size_t count = ov::shape_size(foldedConst->get_shape());
                for (size_t i = 0; i < count; ++i) {
                    if (data[i] > 63) {
                        return true;
                    }
                }
                return false;
            }

            return true;
        } else {
            return true;
        }
    }
#endif
    return false;
}

}  // namespace ov::intel_cpu
