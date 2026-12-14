// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dynamic_quantize_fully_connected.hpp"

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "ov_ops/dynamic_quantize.hpp"

#include "openvino/core/rt_info.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "openvino/core/graph_util.hpp"

#include <numeric>

namespace ov::intel_gpu {

namespace {

std::vector<uint64_t> normalize_scales_zp_output_order(const std::vector<uint64_t>& order, size_t rank) {
    if (!order.empty()) {
        return order;
    }
    std::vector<uint64_t> default_order(rank);
    std::iota(default_order.begin(), default_order.end(), 0);
    return default_order;
}

bool are_dq_quantization_attrs_compatible(const ov::op::internal::DynamicQuantize::Attributes& lhs,
                                          const ov::op::internal::DynamicQuantize::Attributes& rhs,
                                          size_t rank) {
    return lhs.quantization_type == rhs.quantization_type &&
           lhs.quantization_dt == rhs.quantization_dt &&
           lhs.scale_dt == rhs.scale_dt &&
           lhs.zp_dt == rhs.zp_dt &&
           lhs.group_sizes == rhs.group_sizes &&
           lhs.output_storage_type == rhs.output_storage_type &&
           normalize_scales_zp_output_order(lhs.scales_zp_output_order, rank) ==
               normalize_scales_zp_output_order(rhs.scales_zp_output_order, rank) &&
           (!lhs.precomputed_reduction || !rhs.precomputed_reduction ||
            lhs.precomputed_reduction_dt == rhs.precomputed_reduction_dt);
}

size_t get_fc_required_group_size(const op::FullyConnectedCompressed* fc, size_t innermost_size) {
    const auto& weight_zp_shape = fc->get_input_partial_shape(4);
    const auto& weight_scale_shape = fc->get_input_partial_shape(3);
    if (weight_zp_shape.is_dynamic() || weight_scale_shape.is_dynamic()) {
        return 0;
    }
    const bool is_zp_scalar = ov::shape_size(weight_zp_shape.to_shape()) == 1;
    const bool is_scale_scalar = ov::shape_size(weight_scale_shape.to_shape()) == 1;
    if (!is_zp_scalar && weight_zp_shape.size() < 2) {
        return 0;
    }
    if (!is_scale_scalar && weight_scale_shape.size() < 2) {
        return 0;
    }
    const size_t zp_group_count =
        is_zp_scalar ? 1 : static_cast<size_t>(weight_zp_shape[weight_zp_shape.size() - (fc->get_transpose_b_zp() ? 1 : 2)].get_length());
    const size_t scale_group_count =
        is_scale_scalar ? 1 : static_cast<size_t>(weight_scale_shape[weight_scale_shape.size() - (fc->get_transpose_b_scale() ? 1 : 2)].get_length());
    const size_t wei_zp_group_size = zp_group_count == 0 ? 0 : innermost_size / zp_group_count;
    const size_t wei_scale_group_size = scale_group_count == 0 ? 0 : innermost_size / scale_group_count;
    return std::min(wei_zp_group_size, wei_scale_group_size);
}

}  // namespace

// precomputed_reduction is providing partial reduction of activation from dynamic quantization into onednn for faster computation
// It is used for asymmetric 8-bit weights only: for sub-byte weights onednn applies weight zp during up-conversion to s8,
// so the reduction is not used by the kernel and gives no performance gain.
DynamicQuantizeFullyConnected::DynamicQuantizeFullyConnected(uint64_t group_size,
                                                            bool asymmetric,
                                                            bool precomputed_reduction,
                                                            bool use_gs128_for_int8_per_token,
                                                            bool use_gs128_for_linear_attention)
 {
    using namespace ov::pass::pattern;
    using QuantizationType = ov::op::internal::DynamicQuantize::QuantizationType;

    auto data = any_input();
    auto fully_connected_compressed3 = wrap_type<op::FullyConnectedCompressed>({data, any_input(), any_input(), any_input()});
    auto fully_connected_compressed4 = wrap_type<op::FullyConnectedCompressed>({data, any_input(), any_input(), any_input(), any_input()});
    auto fully_connected_compressed = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{fully_connected_compressed3, fully_connected_compressed4});


    ov::matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        uint64_t adj_group_size = group_size; // If group_size is not supported, it can be adjusted to proper group size

        auto m_fc = ov::as_type_ptr<op::FullyConnectedCompressed>(m.get_match_root());
        ov::NodeVector new_ops;
        auto make_placeholder = [&new_ops]() {
            auto placeholder = std::make_shared<ov::intel_gpu::op::Placeholder>();
            new_ops.push_back(placeholder);
            return placeholder;
        };

        auto weight_shape = m_fc->get_input_partial_shape(1);
        const size_t innermost_size = op::fc_weight_dims(weight_shape, m_fc->get_weights_layout()).K.get_length();

        const bool has_wzp = m_fc->get_input_size() > 4;
        auto optional_w_zp = has_wzp ? m_fc->get_input_node_shared_ptr(4) : make_placeholder();
        ov::op::internal::DynamicQuantize::Attributes config;
        const bool has_static_wzp = m_fc->get_input_size() > 4 && optional_w_zp->get_output_partial_shape(0).rank().is_static();
        const bool is_wei_i8_u8 = cldnn::one_of(m_fc->get_input_element_type(1), {ov::element::i8, ov::element::u8});
        const bool is_wei_sub_byte = m_fc->get_input_element_type(1).bitwidth() < 8;

        if (DynamicQuantizeFullyConnected::ShouldUseGs128(is_wei_i8_u8, use_gs128_for_int8_per_token, adj_group_size, use_gs128_for_linear_attention)) {
            adj_group_size = 128;
        }

        // Add precomputed_reduction connection, if possible
        if (precomputed_reduction && !is_wei_sub_byte && adj_group_size != UINT64_MAX && adj_group_size > 0 && has_static_wzp) {
            const size_t required_group_size = get_fc_required_group_size(m_fc.get(), innermost_size);
            if (adj_group_size > required_group_size) {
                GPU_DEBUG_TAGGED(LOG, "dynquan") << m_fc->get_friendly_name() << " adjusting group_size " << adj_group_size << " to required_group_size "
                                                 << required_group_size << std::endl;
                adj_group_size = required_group_size;
            }
            const bool is_per_token = adj_group_size == innermost_size;
            if (adj_group_size > 0 && required_group_size % adj_group_size == 0 && !is_per_token) {
                config.precomputed_reduction_dt = element::i32; // it supports i32 only now
                config.precomputed_reduction = true;
            } else {
                GPU_DEBUG_TAGGED(LOG, "dynquan") << m_fc->get_friendly_name() << " precomputed_reduction is turned off: group_size " << adj_group_size
                                                 << " is not aligned with required_group_size " << required_group_size << std::endl;
            }
        }

        const auto act_input = m_fc->input_value(0);
        const auto rank = m_fc->get_input_partial_shape(0).size();
        auto weight_dtype = m_fc->get_input_element_type(1);
        auto scale_dtype = m_fc->get_input_element_type(3);
        const bool is_mxfp = scale_dtype == element::f8e8m0;

        // Unify mixed sub-byte (u4/i4) + 8-bit (u8/i8) sibling FCs sharing the same activation input:
        // when a sibling 8-bit FC uses gs=128 via ShouldUseGs128 (e.g. NNCF 4BIT_DEFAULT v_proj / up_proj),
        // adopting gs=128 on the 2D sub-byte sibling eliminates a duplicate per-token DynamicQuantize dispatch
        // while keeping all DynamicQuantize consumers as FullyConnected so M<=64 runtime skip still triggers.
        if (adj_group_size == UINT64_MAX && !asymmetric && !is_mxfp && is_wei_sub_byte &&
            weight_dtype.is_integral() && weight_dtype != element::u2 &&
            weight_shape.rank().is_static() && weight_shape.size() == 2 &&
            innermost_size >= 128 && innermost_size % 128 == 0) {
            std::vector<uint64_t> gs128_shape(rank, 1);
            gs128_shape.back() = 128;
            for (const auto& target_input : act_input.get_target_inputs()) {
                if (target_input.get_index() != 0) {
                    continue;
                }
                auto* target_node = target_input.get_node();
                if (const auto* dq = ov::as_type<const ov::op::internal::DynamicQuantize>(target_node)) {
                    if (dq->output(0).get_target_inputs().empty()) {
                        continue;
                    }
                    const auto& dq_attrs = dq->get_attrs();
                    if (dq_attrs.quantization_type == QuantizationType::Symmetric &&
                        dq_attrs.quantization_dt == element::i8 &&
                        dq_attrs.scale_dt == element::f16 &&
                        dq_attrs.output_storage_type == ov::op::internal::DynamicQuantize::OutputStorageType::Planar &&
                        dq_attrs.group_sizes == gs128_shape) {
                        adj_group_size = 128;
                        break;
                    }
                } else if (const auto* sib_fc = ov::as_type<const op::FullyConnectedCompressed>(target_node)) {
                    if (sib_fc == m_fc.get() || sib_fc->get_input_size() > 5) {
                        continue;
                    }
                    const bool sib_is_wei_i8_u8 = cldnn::one_of(sib_fc->get_input_element_type(1), {ov::element::i8, ov::element::u8});
                    if (!DynamicQuantizeFullyConnected::ShouldUseGs128(sib_is_wei_i8_u8,
                                                                       use_gs128_for_int8_per_token,
                                                                       group_size,
                                                                       use_gs128_for_linear_attention)) {
                        continue;
                    }
                    if (sib_fc->get_input_element_type(3) == element::f8e8m0) {
                        continue;
                    }
                    const auto sib_w_dims = op::fc_weight_dims(sib_fc->get_input_partial_shape(1), sib_fc->get_weights_layout());
                    if (!sib_w_dims.K.is_static() || static_cast<size_t>(sib_w_dims.K.get_length()) != innermost_size) {
                        continue;
                    }
                    if (sib_w_dims.N.is_static() && sib_w_dims.N.get_length() == 1) {
                        continue;
                    }
                    const bool sib_has_wzp = sib_fc->get_input_size() > 4;
                    if (sib_has_wzp &&
                        !cldnn::one_of(sib_fc->get_input_element_type(4), {ov::element::i8, ov::element::u8, ov::element::i4, ov::element::u4})) {
                        continue;
                    }
                    uint64_t sib_gs = 128;
                    if (precomputed_reduction && sib_has_wzp && sib_fc->get_input_partial_shape(4).rank().is_static()) {
                        const size_t sib_req_gs = get_fc_required_group_size(sib_fc, innermost_size);
                        if (sib_req_gs == 0) {
                            continue;
                        }
                        sib_gs = std::min<uint64_t>(sib_gs, sib_req_gs);
                    }
                    if (sib_gs == 128) {
                        adj_group_size = 128;
                        break;
                    }
                }
            }
        }

        if (adj_group_size != UINT64_MAX &&
            (adj_group_size == 0 || (innermost_size % adj_group_size != 0 && innermost_size > adj_group_size))) {
            GPU_DEBUG_TAGGED(TRACE, "dynquan") << m_fc->get_friendly_name() << " turned off: K " << innermost_size << " is not aligned with group_size "
                                               << adj_group_size << std::endl;
            return false;
        }

        if (adj_group_size < 32) {
            GPU_DEBUG_TAGGED(LOG, "dynquan") << m_fc->get_friendly_name() << " turned off: group_size " << adj_group_size
                                             << " < 32 is not supported by oneDNN matmul" << std::endl;
            return false;
        }

        std::vector<uint64_t> shape_group_size(rank, 1);
        shape_group_size.back() = adj_group_size;

        if (weight_dtype.is_integral()) {
            config.quantization_dt = element::i8;
        } else if (cldnn::one_of(weight_dtype, {element::f8e4m3, element::f8e5m2, element::f4e2m1})) {
            config.quantization_dt = weight_dtype;
        } else {
            OPENVINO_THROW("Unexpected weight data type: ", weight_dtype);
        }

        config.quantization_type = QuantizationType::Symmetric;
        config.scale_dt = is_mxfp ? element::f8e8m0 : element::f16;
        config.group_sizes = shape_group_size;

        if (asymmetric && adj_group_size == UINT64_MAX) {
            config.quantization_type = QuantizationType::Asymmetric;
            config.quantization_dt = element::u8;
            config.zp_dt = element::u8; // it supports u8 only now
        }

        std::shared_ptr<ov::op::internal::DynamicQuantize> existing_dq;
        for (const auto& target_input : act_input.get_target_inputs()) {
            if (target_input.get_index() != 0) {
                continue;
            }
            auto dq_cand = ov::as_type_ptr<ov::op::internal::DynamicQuantize>(target_input.get_node()->shared_from_this());
            if (!dq_cand || dq_cand->output(0).get_target_inputs().empty()) {
                continue;
            }
            if (are_dq_quantization_attrs_compatible(dq_cand->get_attrs(), config, rank)) {
                existing_dq = dq_cand;
                if (dq_cand->get_attrs().precomputed_reduction || !config.precomputed_reduction) {
                    break;
                }
            }
        }

        std::shared_ptr<ov::op::internal::DynamicQuantize> dyn_quan;
        if (existing_dq && (!config.precomputed_reduction || existing_dq->get_attrs().precomputed_reduction)) {
            dyn_quan = existing_dq;
            ov::copy_runtime_info({existing_dq, m_fc}, dyn_quan);
        } else {
            dyn_quan = std::make_shared<ov::op::internal::DynamicQuantize>(act_input, config);
            new_ops.push_back(dyn_quan);
            if (existing_dq) {
                for (size_t out_idx = 0; out_idx < existing_dq->get_output_size(); ++out_idx) {
                    existing_dq->output(out_idx).replace(dyn_quan->output(out_idx));
                }
                ov::copy_runtime_info({existing_dq, m_fc}, dyn_quan);
            }
        }

        int dyn_quan_output_idx = 2;
        auto optional_a_zp = config.quantization_type == QuantizationType::Symmetric ?
                                make_placeholder() : dyn_quan->output(dyn_quan_output_idx++);
        auto optional_precomputed_reduction = config.precomputed_reduction ?
                                 dyn_quan->output(dyn_quan_output_idx++) : make_placeholder();

        auto output_type = m_fc->get_output_type();
        if (output_type.is_dynamic()) {
            output_type = m_fc->get_input_element_type(0);
        }

        auto new_fc = std::make_shared<op::FullyConnectedCompressed>(dyn_quan->output(0),
                                                                     m_fc->input_value(1),
                                                                     m_fc->input_value(2),
                                                                     m_fc->input_value(3),
                                                                     optional_w_zp->output(0),
                                                                     dyn_quan->output(1),
                                                                     optional_a_zp,
                                                                     optional_precomputed_reduction,
                                                                     output_type,
                                                                     m_fc->get_transpose_b(),
                                                                     m_fc->get_transpose_b_scale(),
                                                                     m_fc->get_transpose_b_zp(),
                                                                     m_fc->get_weights_layout());

        GPU_DEBUG_TAGGED(TRACE, "dynquan") << m_fc->get_friendly_name() << " applied: group_size "
                                           << (adj_group_size == UINT64_MAX ? std::string("per-token") : std::to_string(adj_group_size)) << ", dt "
                                           << config.quantization_dt << (config.quantization_type == QuantizationType::Asymmetric ? ", asym" : ", sym")
                                           << (config.precomputed_reduction ? ", precomputed_reduction" : "")
                                           << (existing_dq ? ", shared_dq" : "") << std::endl;

        ov::replace_node(m_fc, new_fc);

        new_fc->set_friendly_name(m_fc->get_friendly_name());
        new_ops.push_back(new_fc);
        ov::copy_runtime_info(m_fc, new_ops);
        return true;
    };
    auto m = std::make_shared<ov::pass::pattern::Matcher>(fully_connected_compressed, "DynamicQuantizeFullyConnected");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
