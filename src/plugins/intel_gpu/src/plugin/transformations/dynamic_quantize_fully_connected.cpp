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

namespace ov::intel_gpu {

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
        const bool is_wei_i8_u8 = cldnn::one_of(m_fc->get_input_element_type(1), {ov::element::i8, ov::element::u8});
        const bool is_wei_sub_byte = m_fc->get_input_element_type(1).bitwidth() < 8;

        auto resolve_gs_and_precomp = [&](const std::shared_ptr<op::FullyConnectedCompressed>& fc_node,
                                          size_t fc_innermost_size,
                                          bool fc_is_wei_i8_u8,
                                          bool fc_is_wei_sub_byte,
                                          bool log_adjustments) -> std::pair<uint64_t, bool> {
            uint64_t resolved_gs = group_size;
            bool resolved_precomp = false;
            if (DynamicQuantizeFullyConnected::ShouldUseGs128(fc_is_wei_i8_u8,
                                                              use_gs128_for_int8_per_token,
                                                              resolved_gs,
                                                              use_gs128_for_linear_attention)) {
                resolved_gs = 128;
            }

            const bool fc_has_static_wzp = fc_node->get_input_size() > 4 &&
                                           !ov::is_type<op::Placeholder>(fc_node->get_input_node_ptr(4)) &&
                                           fc_node->get_input_partial_shape(4).is_static() &&
                                           fc_node->get_input_partial_shape(3).is_static();
            if (precomputed_reduction && !fc_is_wei_sub_byte && resolved_gs != UINT64_MAX && resolved_gs > 0 && fc_has_static_wzp) {
                auto weight_zp_shape = fc_node->get_input_partial_shape(4);
                auto weight_scale_shape = fc_node->get_input_partial_shape(3);
                const bool is_zp_scalar = ov::shape_size(fc_node->get_input_shape(4)) == 1;
                const size_t zp_group_count =
                    is_zp_scalar ? 1 : weight_zp_shape[weight_zp_shape.size() - (fc_node->get_transpose_b_zp() ? 1 : 2)].get_length();
                const size_t scale_k_axis = weight_scale_shape.size() - (fc_node->get_transpose_b_scale() ? 1 : 2);
                const size_t scale_group_count = weight_scale_shape[scale_k_axis].get_length();
                const size_t wei_zp_group_size = zp_group_count == 0 ? 0 : fc_innermost_size / zp_group_count;
                const size_t wei_scale_group_size = scale_group_count == 0 ? 0 : fc_innermost_size / scale_group_count;
                const size_t required_group_size = std::min(wei_zp_group_size, wei_scale_group_size);
                if (resolved_gs > required_group_size) {
                    if (log_adjustments) {
                        GPU_DEBUG_TAGGED(LOG, "dynquan") << fc_node->get_friendly_name() << " adjusting group_size " << resolved_gs
                                                         << " to wei_zp_group_size " << wei_zp_group_size
                                                         << " and wei_scale_group_size " << wei_scale_group_size << std::endl;
                    }
                    resolved_gs = required_group_size;
                }
                const bool is_per_token = resolved_gs == fc_innermost_size;
                if (resolved_gs > 0 && required_group_size % resolved_gs == 0 && !is_per_token) {
                    resolved_precomp = true;
                } else if (log_adjustments) {
                    GPU_DEBUG_TAGGED(LOG, "dynquan") << fc_node->get_friendly_name() << " precomputed_reduction is turned off: group_size "
                                                     << resolved_gs << " is not aligned with required_group_size " << required_group_size << std::endl;
                }
            }
            return {resolved_gs, resolved_precomp};
        };

        auto [resolved_gs, resolved_precomp] = resolve_gs_and_precomp(m_fc, innermost_size, is_wei_i8_u8, is_wei_sub_byte, true);
        adj_group_size = resolved_gs;
        if (resolved_precomp) {
            config.precomputed_reduction_dt = element::i32; // it supports i32 only now
            config.precomputed_reduction = true;
        }

        // Align sub-byte integer sibling FCs with any i8/u8 sibling sharing the same activation input
        // so SharedOpOptimization merges their DynamicQuantize nodes into a single execution.
        if (is_wei_sub_byte && m_fc->get_input_element_type(1).is_integral() &&
            m_fc->get_input_element_type(3) != element::f8e8m0 &&
            adj_group_size == UINT64_MAX && group_size == UINT64_MAX && !asymmetric && use_gs128_for_int8_per_token) {
            const auto target_inputs = m_fc->input_value(0).get_target_inputs();
            bool adopted_from_sibling = false;
            for (const auto& target_in : target_inputs) {
                if (auto* dq_sib = ov::as_type<ov::op::internal::DynamicQuantize>(target_in.get_node())) {
                    const auto& sib_attrs = dq_sib->get_attrs();
                    if (sib_attrs.quantization_dt == element::i8 &&
                        sib_attrs.quantization_type == QuantizationType::Symmetric &&
                        sib_attrs.scale_dt == element::f16 &&
                        !sib_attrs.group_sizes.empty()) {
                        const uint64_t dq_sib_gs = sib_attrs.group_sizes.back();
                        if (dq_sib_gs >= 32 && dq_sib_gs != UINT64_MAX && innermost_size % dq_sib_gs == 0) {
                            adj_group_size = dq_sib_gs;
                            config.precomputed_reduction = sib_attrs.precomputed_reduction;
                            config.precomputed_reduction_dt = sib_attrs.precomputed_reduction_dt;
                            adopted_from_sibling = true;
                            break;
                        }
                    }
                }
            }
            if (!adopted_from_sibling) {
                for (const auto& target_in : target_inputs) {
                    if (target_in.get_node() == m_fc.get() || target_in.get_index() != 0) {
                        continue;
                    }
                    auto fc_sib = ov::as_type_ptr<op::FullyConnectedCompressed>(target_in.get_node()->shared_from_this());
                    if (!fc_sib || !cldnn::one_of(fc_sib->get_input_element_type(1), {ov::element::i8, ov::element::u8}) ||
                        fc_sib->get_input_element_type(3) == element::f8e8m0) {
                        continue;
                    }
                    if (transformation_callback(fc_sib)) {
                        continue;
                    }
                    const auto sib_k_dim = op::fc_weight_dims(fc_sib->get_input_partial_shape(1), fc_sib->get_weights_layout()).K;
                    if (sib_k_dim.is_dynamic()) {
                        continue;
                    }
                    const size_t sib_innermost = sib_k_dim.get_length();
                    auto [sib_gs, sib_precomp] = resolve_gs_and_precomp(fc_sib, sib_innermost, true, false, false);
                    if (sib_gs >= 32 && sib_gs != UINT64_MAX &&
                        sib_innermost % sib_gs == 0 && innermost_size % sib_gs == 0) {
                        adj_group_size = sib_gs;
                        config.precomputed_reduction = sib_precomp;
                        if (sib_precomp) {
                            config.precomputed_reduction_dt = element::i32;
                        }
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

        const auto rank = m_fc->get_input_partial_shape(0).size();
        if (adj_group_size < 32) {
            GPU_DEBUG_TAGGED(LOG, "dynquan") << m_fc->get_friendly_name() << " turned off: group_size " << adj_group_size
                                             << " < 32 is not supported by oneDNN matmul" << std::endl;
            return false;
        }

        std::vector<uint64_t> shape_group_size(rank, 1);
        shape_group_size.back() = adj_group_size;

        auto weight_dtype = m_fc->get_input_element_type(1);
        auto scale_dtype = m_fc->get_input_element_type(3);
        if (weight_dtype.is_integral()) {
            config.quantization_dt = element::i8;
        } else if (cldnn::one_of(weight_dtype, {element::f8e4m3, element::f8e5m2, element::f4e2m1})) {
            config.quantization_dt = weight_dtype;
        } else {
            OPENVINO_THROW("Unexpected weight data type: ", weight_dtype);
        }
        const bool is_mxfp = scale_dtype == element::f8e8m0;

        config.quantization_type = QuantizationType::Symmetric;
        config.scale_dt = is_mxfp ? element::f8e8m0 : element::f16;
        config.group_sizes = shape_group_size;

        if (asymmetric && adj_group_size == UINT64_MAX) {
            config.quantization_type = QuantizationType::Asymmetric;
            config.quantization_dt = element::u8;
            config.zp_dt = element::u8; // it supports u8 only now
        }

        std::shared_ptr<ov::op::internal::DynamicQuantize> dyn_quan = std::make_shared<ov::op::internal::DynamicQuantize>(m_fc->input_value(0), config);

        int dyn_quan_output_idx = 2;
        auto optional_a_zp = config.quantization_type == QuantizationType::Symmetric ?
                                make_placeholder() : dyn_quan->output(dyn_quan_output_idx++);
        auto optional_precomputed_reduction = (config.precomputed_reduction && !is_wei_sub_byte) ?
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
                                           << (config.precomputed_reduction ? ", precomputed_reduction" : "") << std::endl;

        ov::replace_node(m_fc, new_fc);

        new_fc->set_friendly_name(m_fc->get_friendly_name());
        new_ops.push_back(dyn_quan);
        new_ops.push_back(new_fc);
        ov::copy_runtime_info(m_fc, new_ops);
        return true;
    };
    auto m = std::make_shared<ov::pass::pattern::Matcher>(fully_connected_compressed, "DynamicQuantizeFullyConnected");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
