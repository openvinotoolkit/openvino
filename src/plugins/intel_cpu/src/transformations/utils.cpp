// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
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
#include "openvino/pass/pattern/op/pattern.hpp"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_ARM64)
#    include "low_precision/weightable_layer_transformation.hpp"
#    include "nodes/executors/aarch64/int8_convolution_executor.hpp"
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

// Verify that Add applies a scalar or per-output-channel constant bias (NUMPY or directional PDPD broadcast).
// Required for Conv->Add->{FakeQuantize,PRelu} admission because LPT treats Add as convolution bias and would
// mis-pair per-channel dequantization scales with a spatially broadcast constant.
bool is_channel_bias_add(const std::shared_ptr<const ov::op::v1::Convolution>& conv,
                         const std::shared_ptr<const ov::op::v1::Add>& add) {
    const auto& out_pshape = conv->get_output_partial_shape(0);
    if (!out_pshape.rank().is_static()) {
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
    const size_t max_offset = out_rank - shape.size();
    size_t offset = max_offset;
    const auto& broadcast = add->get_autob();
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
        if (shape[axis] != 1 &&
            (offset + axis != 1 ||
             (out_pshape[1].is_static() && shape[axis] != static_cast<size_t>(out_pshape[1].get_length())))) {
            return false;
        }
    }
    return true;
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

bool match_acl_int8_conv_add_multiply_chain(const std::shared_ptr<const ov::Node>& node) {
    const auto conv = ov::as_type_ptr<const ov::op::v1::Convolution>(node);
    if (!conv) {
        return false;
    }

    const auto first_consumer = get_consumer(conv->output(0));
    if (!first_consumer) {
        return false;
    }

    std::shared_ptr<const ov::op::v1::Add> add;
    std::shared_ptr<const ov::op::v0::FakeQuantize> fq;
    bool has_swish = false;

    if (const auto direct_fq = ov::as_type_ptr<const ov::op::v0::FakeQuantize>(first_consumer)) {
        fq = direct_fq;
    } else {
        add = ov::as_type_ptr<const ov::op::v1::Add>(first_consumer);
        if (!add) {
            return false;
        }

        // Accept Conv->FQ, Conv->Add->FQ, Conv->Add->Swish->FQ and Conv->Add->PRelu (no FQ required).
        const auto second_consumer = get_consumer(add->output(0));
        if (!second_consumer) {
            return false;
        }

        if (const auto bias_fq = ov::as_type_ptr<const ov::op::v0::FakeQuantize>(second_consumer)) {
            if (!is_channel_bias_add(conv, add)) {
                return false;
            }
            fq = bias_fq;
#if defined(OPENVINO_ARCH_ARM64)
        } else if (ov::is_type<ov::op::v0::PRelu>(second_consumer)) {
            if (!is_channel_bias_add(conv, add) || second_consumer->get_input_node_ptr(0) != add.get() ||
                conv->is_dynamic() || conv->get_strides() != ov::Strides{1, 1} ||
                conv->get_dilations() != ov::Strides{1, 1} || conv->get_pads_begin() != ov::CoordinateDiff{1, 1} ||
                conv->get_pads_end() != ov::CoordinateDiff{1, 1}) {
                return false;
            }
            const auto& in_shape = conv->get_input_shape(0);
            const auto& wei_shape = conv->get_input_shape(1);
            const auto& out_shape = conv->get_output_shape(0);
            // Only admit PRelu tails when a native ARM64 f32-output INT8 3x3 executor supports the shape and
            // quantization contract; otherwise skip LPT upfront so upstream FakeQuantize nodes stay cleanly in FP16
            // without extra dequantize/convert subgraphs.
            using ov::pass::low_precision::NetworkHelper;
            const auto act_dq = NetworkHelper::getDequantization(conv);
            const auto wei_dq = NetworkHelper::getDequantization(conv, {ov::element::i8}, 1);
            const bool is_u8_act =
                act_dq.data.get_node() != nullptr && act_dq.data.get_element_type() == ov::element::u8;
            const auto wei_data_node = wei_dq.data.get_node_shared_ptr();
            bool is_i8_const_wei = wei_data_node != nullptr && !wei_dq.subtract &&
                                   wei_dq.data.get_element_type() == ov::element::i8 &&
                                   (ov::is_type<ov::op::v0::Constant>(wei_data_node) ||
                                    (ov::is_type<ov::op::v0::FakeQuantize>(wei_data_node) &&
                                     NetworkHelper::isConstantPath(wei_data_node)));
            if (!is_i8_const_wei && wei_dq.empty()) {
                const auto wei_fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(conv->get_input_node_shared_ptr(1));
                if (wei_fq && NetworkHelper::isQuantizeSupported(wei_fq) && NetworkHelper::isConstantPath(wei_fq)) {
                    const auto mutable_conv = std::const_pointer_cast<ov::op::v1::Convolution>(conv);
                    const auto wei_precision =
                        ov::pass::low_precision::WeightableLayerTransformation::getDataPrecisionOnWeights(
                            mutable_conv,
                            {ov::element::i8});
                    is_i8_const_wei = !wei_precision.empty() && wei_precision.precision == ov::element::i8 &&
                                      !wei_precision.hasZeroPoint;
                }
            }
            if (!is_u8_act || !is_i8_const_wei) {
                return false;
            }
            if (!act_dq.subtract &&
                aarch64::Int8ConvolutionExecutor::supportsU8Oc16Geometry(in_shape, wei_shape, out_shape)) {
                return true;
            }
            if (act_dq.subtract) {
                const auto zp_const = act_dq.subtractConstant;
                if (!zp_const || !is_uniform_zero_point(zp_const)) {
                    return false;
                }
            }
            return aarch64::Int8ConvolutionExecutor::supportsSparseI8mmF32Geometry(in_shape, wei_shape, out_shape);
#endif
        } else if (ov::is_type<ov::op::v4::Swish>(second_consumer)) {
            const auto third_consumer = get_consumer(second_consumer->output(0));
            fq = ov::as_type_ptr<const ov::op::v0::FakeQuantize>(third_consumer);
            if (!fq) {
                return false;
            }
            has_swish = true;
        } else {
            return false;
        }
    }

#if defined(OPENVINO_ARCH_ARM64)
    using ov::pass::low_precision::NetworkHelper;
    const auto act_dq = NetworkHelper::getDequantization(conv);
    if (!act_dq.empty() && act_dq.data.get_node() != nullptr) {
        const auto act_type = act_dq.data.get_element_type();
        const bool has_subtract = act_dq.subtract != nullptr && !NetworkHelper::isZeroConst(act_dq.subtractConstant);
        const bool has_uniform_u8_subtract = has_subtract && act_type == ov::element::u8 &&
                                             act_dq.subtractConstant != nullptr &&
                                             is_uniform_zero_point(act_dq.subtractConstant);

        const bool is_f16_chain =
            (add ? add->get_output_element_type(0) : fq->get_input_element_type(1)) == ov::element::f16;
        if (is_f16_chain) {
            // Skip biased convolutions whose activation zero-point Subtract cannot be fused on ARM64 before LPT
            // splits the upstream FakeQuantize, so LPT cleanup folds dequantization back into pure FP16 FakeQuantize.
            if (add && has_subtract) {
                const auto rank = conv->get_input_partial_shape(0).rank();
                const bool is_4d = rank.is_static() && rank.get_length() == 4;
                if (!has_uniform_u8_subtract || has_swish || !is_4d) {
                    return false;
                }
            }

            // In FP16 inference mode, skip Winograd-favorable 3x3 s1 d1 p1 convolutions unless SparseI8mm U8 handles
            // them on this host, avoiding post-LPT FallbackUnsupportedLPConvToFP16 overhead on upstream/downstream FQs.
            if (!conv->is_dynamic() && conv->get_input_partial_shape(0).rank() == 4 &&
                conv->get_strides() == ov::Strides{1, 1} && conv->get_dilations() == ov::Strides{1, 1} &&
                conv->get_pads_begin() == ov::CoordinateDiff{1, 1} &&
                conv->get_pads_end() == ov::CoordinateDiff{1, 1}) {
                const auto& w_shape = conv->get_input_shape(1);
                const bool is_fp16_winograd_favorable_3x3 = w_shape.size() == 4 && w_shape[2] == 3 && w_shape[3] == 3 &&
                                                            w_shape[0] >= 64 && w_shape[1] >= 64 &&
                                                            (w_shape[0] < 512 || w_shape[1] < 512);
                if (is_fp16_winograd_favorable_3x3) {
                    const bool valid_sparse_src =
                        (!has_subtract && act_type == ov::element::u8) || has_uniform_u8_subtract;
                    const bool supports_sparse_u8 =
                        valid_sparse_src && !has_swish &&
                        aarch64::Int8ConvolutionExecutor::supportsSparseI8mmU8Geometry(conv->get_input_shape(0),
                                                                                       w_shape,
                                                                                       conv->get_output_shape(0));
                    if (!supports_sparse_u8) {
                        return false;
                    }
                }
            }
        }
    }
#endif

    return true;
}

}  // namespace ov::intel_cpu
