// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dynamic_quantize_fully_connected.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <numeric>

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/primitives/dynamic_quantize.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "ov_ops/dynamic_quantize.hpp"
#include "ov_ops/rms.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {

// precomputed_reduction is providing partial reduction of activation from dynamic quantization into onednn for faster computation
// It is used for asymmetric 8-bit weights only: for sub-byte weights onednn applies weight zp during up-conversion to s8,
// so the reduction is not used by the kernel and gives no performance gain.
DynamicQuantizeFullyConnected::DynamicQuantizeFullyConnected(uint64_t group_size,
                                                            bool asymmetric,
                                                            bool precomputed_reduction,
                                                            bool use_gs128_for_int8_per_token,
                                                            bool use_gs128_for_linear_attention,
                                                            bool use_fp4_activations)
 {
    using namespace ov::pass::pattern;
    using QuantizationType = ov::op::internal::DynamicQuantize::QuantizationType;

    auto data = any_input();
    auto fully_connected_compressed3 = wrap_type<op::FullyConnectedCompressed>({data, any_input(), any_input(), any_input()});
    auto fully_connected_compressed4 = wrap_type<op::FullyConnectedCompressed>({data, any_input(), any_input(), any_input(), any_input()});
    auto fully_connected_compressed = std::make_shared<ov::pass::pattern::op::Or>(OutputVector{fully_connected_compressed3, fully_connected_compressed4});


    ov::matcher_pass_callback callback = [=, this](Matcher& m) {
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
            if (DynamicQuantizeFullyConnected::ShouldUseGs128(fc_is_wei_i8_u8, use_gs128_for_int8_per_token, resolved_gs, use_gs128_for_linear_attention)) {
                resolved_gs = 128;
            }

            // MX formats define one e8m0 scale per 32 elements
            if (fc_node->get_input_element_type(3) == element::f8e8m0 && resolved_gs >= 32) {
                resolved_gs = 32;
            }

            const bool fc_has_static_wzp = fc_node->get_input_size() > 4 && !ov::is_type<op::Placeholder>(fc_node->get_input_node_ptr(4)) &&
                                           fc_node->get_input_partial_shape(4).is_static() && fc_node->get_input_partial_shape(3).is_static();
            if (precomputed_reduction && !fc_is_wei_sub_byte && resolved_gs != UINT64_MAX && resolved_gs > 0 && fc_has_static_wzp) {
                auto weight_zp_shape = fc_node->get_input_partial_shape(4);
                auto weight_scale_shape = fc_node->get_input_partial_shape(3);
                const bool is_zp_scalar = ov::shape_size(fc_node->get_input_shape(4)) == 1;
                const size_t zp_group_count = is_zp_scalar ? 1 : weight_zp_shape[weight_zp_shape.size() - (fc_node->get_transpose_b_zp() ? 1 : 2)].get_length();
                const size_t scale_k_axis = weight_scale_shape.size() - (fc_node->get_transpose_b_scale() ? 1 : 2);
                const size_t scale_group_count = weight_scale_shape[scale_k_axis].get_length();
                const size_t wei_zp_group_size = zp_group_count == 0 ? 0 : fc_innermost_size / zp_group_count;
                const size_t wei_scale_group_size = scale_group_count == 0 ? 0 : fc_innermost_size / scale_group_count;
                const size_t required_group_size = std::min(wei_zp_group_size, wei_scale_group_size);
                if (resolved_gs > required_group_size) {
                    if (log_adjustments) {
                        GPU_DEBUG_TAGGED(LOG, "dynquan") << fc_node->get_friendly_name() << " adjusting group_size " << resolved_gs << " to wei_zp_group_size "
                                                         << wei_zp_group_size << " and wei_scale_group_size " << wei_scale_group_size << std::endl;
                    }
                    resolved_gs = required_group_size;
                }
                const bool is_per_token = resolved_gs == fc_innermost_size;
                if (resolved_gs > 0 && required_group_size % resolved_gs == 0 && !is_per_token) {
                    resolved_precomp = true;
                } else if (log_adjustments) {
                    GPU_DEBUG_TAGGED(LOG, "dynquan") << fc_node->get_friendly_name() << " precomputed_reduction is turned off: group_size " << resolved_gs
                                                     << " is not aligned with required_group_size " << required_group_size << std::endl;
                }
            }
            return {resolved_gs, resolved_precomp};
        };

        auto [resolved_gs, resolved_precomp] = resolve_gs_and_precomp(m_fc, innermost_size, is_wei_i8_u8, is_wei_sub_byte, true);
        adj_group_size = resolved_gs;
        if (resolved_precomp) {
            config.precomputed_reduction_dt = element::i32;  // it supports i32 only now
            config.precomputed_reduction = true;
        }

        const bool is_mxfp = m_fc->get_input_element_type(3) == element::f8e8m0;

        // Align sub-byte integer sibling FCs with any i8/u8 sibling sharing the same activation input
        // so SharedOpOptimization merges their DynamicQuantize nodes into a single execution.
        // u2 FCs stay per-token: oneDNN runs them with int8 activations only in that mode (see u2_fc_takes_int8_activations).
        if (is_wei_sub_byte && m_fc->get_input_element_type(1).is_integral() && m_fc->get_input_element_type(1) != element::u2 && !is_mxfp &&
            adj_group_size == UINT64_MAX && group_size == UINT64_MAX && !asymmetric && use_gs128_for_int8_per_token) {
            const auto target_inputs = m_fc->input_value(0).get_target_inputs();
            bool adopted_from_sibling = false;
            for (const auto& target_in : target_inputs) {
                if (auto* dq_sib = ov::as_type<ov::op::internal::DynamicQuantize>(target_in.get_node())) {
                    const auto& sib_attrs = dq_sib->get_attrs();
                    if (sib_attrs.quantization_dt == element::i8 && sib_attrs.quantization_type == QuantizationType::Symmetric &&
                        sib_attrs.scale_dt == element::f16 && !sib_attrs.group_sizes.empty()) {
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
                    if (sib_gs >= 32 && sib_gs != UINT64_MAX && sib_innermost % sib_gs == 0 && innermost_size % sib_gs == 0) {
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
        if (weight_dtype.is_integral()) {
            config.quantization_dt = element::i8;
        } else if (cldnn::one_of(weight_dtype, {element::f8e4m3, element::f8e5m2})) {
            config.quantization_dt = weight_dtype;
        } else if (weight_dtype == element::f4e2m1) {
            config.quantization_dt = use_fp4_activations ? element::f4e2m1 : element::f8e4m3;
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

        std::shared_ptr<ov::op::internal::DynamicQuantize> dyn_quan;
        ov::Output<ov::Node> fc_activation_input;
        ov::Output<ov::Node> fc_scale_input;
        ov::Output<ov::Node> optional_a_zp;
        ov::Output<ov::Node> optional_precomputed_reduction;

        if (auto rms = ov::as_type_ptr<ov::op::internal::RMS>(m_fc->input_value(0).get_node_shared_ptr())) {
            const auto& rms_input_shape = rms->get_input_partial_shape(0);
            if (innermost_size >= 32 && rms->get_input_size() >= 1 && rms->get_output_size() == 1 && rms_input_shape.rank().is_static() &&
                rms_input_shape.size() >= 2 && rms_input_shape.rbegin()->is_dynamic() &&
                rms_input_shape.rbegin()->compatible(ov::Dimension(static_cast<ov::Dimension::value_type>(innermost_size)))) {
                const int64_t rms_rank = static_cast<int64_t>(rms_input_shape.size());
                const int64_t rms_axis = rms->get_axis() < 0 ? rms->get_axis() + rms_rank : rms->get_axis();
                bool valid_static_gamma = !rms->get_elementwise_affine();
                if (rms->get_elementwise_affine() && rms->get_input_size() >= 2 && rms->get_input_partial_shape(1).is_static()) {
                    const auto gamma_shape = rms->get_input_partial_shape(1).to_shape();
                    const size_t gamma_elements = ov::shape_size(gamma_shape);
                    valid_static_gamma =
                        gamma_elements == 1 || (gamma_elements == innermost_size && !gamma_shape.empty() && gamma_shape.back() == innermost_size);
                }
                if (rms_axis == rms_rank - 1 && valid_static_gamma) {
                    std::vector<int64_t> static_shape(static_cast<size_t>(rms_rank), 0);
                    static_shape.back() = static_cast<int64_t>(innermost_size);
                    auto shape_constant = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{static_shape.size()}, static_shape);
                    auto input_reshape = std::make_shared<ov::op::v1::Reshape>(rms->input_value(0), shape_constant, true);
                    ov::copy_runtime_info(rms, {shape_constant, input_reshape});
                    rms->input(0).replace_source_output(input_reshape->output(0));
                    rms->validate_and_infer_types();
                    register_new_node(input_reshape);
                }
            }
        }

        bool matched_2d_rms_reshape = false;
        if (!asymmetric && !is_mxfp && config.quantization_type == QuantizationType::Symmetric && config.quantization_dt == element::i8 &&
            config.scale_dt == element::f16 && adj_group_size == 128 && innermost_size >= 128 && (innermost_size % 128) == 0) {
            if (auto* reshape = ov::as_type<ov::op::v1::Reshape>(m_fc->input_value(0).get_node())) {
                const auto source = reshape->input_value(0);
                const auto& source_shape = source.get_partial_shape();
                const auto& reshape_output_shape = reshape->get_output_partial_shape(0);
                if (reshape->output(0).get_target_inputs().size() == 1 && source.get_target_inputs().size() == 1 && source_shape.rank().is_static() &&
                    source_shape.size() == 2 && source_shape[0].is_dynamic() && source_shape[1].is_static() && source_shape[1].get_length() == 128 &&
                    reshape_output_shape.rank().is_static() && reshape_output_shape.size() == 3 && reshape_output_shape[0].is_dynamic() &&
                    reshape_output_shape[1].is_static() && reshape_output_shape[1].get_length() == 1 &&
                    (reshape_output_shape[2].is_dynamic() || reshape_output_shape[2].get_length() == static_cast<int64_t>(innermost_size))) {
                    const auto pattern = reshape->input_value(1);
                    bool valid_pattern = false;
                    if (const auto* concat = ov::as_type<const ov::op::v0::Concat>(pattern.get_node())) {
                        const auto concatenated_shape = concat->get_output_partial_shape(0);
                        const bool axis_zero =
                            concat->get_axis() == 0 || (concatenated_shape.rank().is_static() && concatenated_shape.size() == 1 && concat->get_axis() == -1);
                        if (axis_zero && concat->get_input_size() >= 2) {
                            const auto* last_constant = ov::as_type<const ov::op::v0::Constant>(concat->get_input_node_ptr(concat->get_input_size() - 1));
                            if (last_constant != nullptr && ov::shape_size(last_constant->get_shape()) == 1 && last_constant->cast_vector<int64_t>()[0] == -1) {
                                valid_pattern = true;
                            }
                        }
                    } else if (const auto* pattern_constant = ov::as_type<const ov::op::v0::Constant>(pattern.get_node())) {
                        if (ov::shape_size(pattern_constant->get_shape()) == 3) {
                            const auto values = pattern_constant->cast_vector<int64_t>();
                            valid_pattern = values[0] == -1 && values[1] == 1 && values[2] == static_cast<int64_t>(innermost_size);
                        }
                    }

                    const auto* source_node = source.get_node();
                    const bool has_rms_producer =
                        ov::is_type<ov::op::internal::RMS>(source_node) ||
                        (ov::is_type<ov::op::v1::Multiply>(source_node) && (ov::is_type<ov::op::internal::RMS>(source_node->get_input_node_ptr(0)) ||
                                                                            ov::is_type<ov::op::internal::RMS>(source_node->get_input_node_ptr(1))));
                    if (valid_pattern && has_rms_producer) {
                        auto config_2d = config;
                        config_2d.group_sizes = {1, 128};
                        dyn_quan = std::make_shared<ov::op::internal::DynamicQuantize>(source, config_2d);

                        auto quantized_pattern =
                            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{-1, 1, static_cast<int64_t>(innermost_size)});
                        auto scale_pattern = ov::op::v0::Constant::create(ov::element::i64,
                                                                          ov::Shape{3},
                                                                          std::vector<int64_t>{-1, 1, static_cast<int64_t>(innermost_size / 128)});
                        auto quantized_output = std::make_shared<ov::op::v1::Reshape>(dyn_quan->output(0), quantized_pattern, false);
                        auto scale_output = std::make_shared<ov::op::v1::Reshape>(dyn_quan->output(1), scale_pattern, false);
                        new_ops.push_back(quantized_pattern);
                        new_ops.push_back(scale_pattern);
                        new_ops.push_back(quantized_output);
                        new_ops.push_back(scale_output);

                        fc_activation_input = quantized_output->output(0);
                        fc_scale_input = scale_output->output(0);
                        optional_a_zp = make_placeholder();
                        if (config_2d.precomputed_reduction && !is_wei_sub_byte) {
                            auto reduction_output = std::make_shared<ov::op::v1::Reshape>(dyn_quan->output(2), scale_pattern, false);
                            new_ops.push_back(reduction_output);
                            optional_precomputed_reduction = reduction_output->output(0);
                        } else {
                            optional_precomputed_reduction = make_placeholder();
                        }
                        matched_2d_rms_reshape = true;
                    }
                }
            }
        }

        if (!matched_2d_rms_reshape) {
            dyn_quan = std::make_shared<ov::op::internal::DynamicQuantize>(m_fc->input_value(0), config);
            int dynamic_quantize_output_index = 2;
            fc_activation_input = dyn_quan->output(0);
            fc_scale_input = dyn_quan->output(1);
            optional_a_zp = config.quantization_type == QuantizationType::Symmetric ? make_placeholder() : dyn_quan->output(dynamic_quantize_output_index++);
            optional_precomputed_reduction =
                config.precomputed_reduction && !is_wei_sub_byte ? dyn_quan->output(dynamic_quantize_output_index++) : make_placeholder();
        }

        auto output_type = m_fc->get_output_type();
        if (output_type.is_dynamic()) {
            output_type = m_fc->get_input_element_type(0);
        }

        auto new_fc = std::make_shared<op::FullyConnectedCompressed>(fc_activation_input,
                                                                     m_fc->input_value(1),
                                                                     m_fc->input_value(2),
                                                                     m_fc->input_value(3),
                                                                     optional_w_zp->output(0),
                                                                     fc_scale_input,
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

// oneDNN has int8-activation kernels for u2 weights on Xe2 and Xe3, measured faster than f16 on both.
// A u2 FC takes int8 activations only where oneDNN runs it (fully_connected_onednn.hpp): symmetric per-token quantization,
// NK weights with 16-byte aligned rows (K a multiple of 64), scales per channel or grouped and zero points absent or grouped,
// in groups along K whose size is a multiple of 32 (the K of one s8 DPAS). The other
// u2 FC impls (TernOCL, CM, the reference OCL kernel) need f16 activations. Statically shaped small batches (a separate decode
// model) keep f16 too, as the runtime threshold (dynamic_quantize.cpp) applies to dynamic shapes only.
bool DynamicQuantizeFullyConnected::u2_fc_takes_int8_activations(const op::FullyConnectedCompressed& fc,
                                                                 cldnn::gpu_arch arch,
                                                                 uint64_t group_size,
                                                                 bool asymmetric,
                                                                 uint64_t threshold) {
    if (!cldnn::one_of(arch, {cldnn::gpu_arch::xe2, cldnn::gpu_arch::xe3}) || asymmetric || group_size != std::numeric_limits<uint64_t>::max() ||
        fc.get_weights_layout() != op::FcWeightsLayout::NK) {
        return false;
    }
    const auto& weights = fc.get_input_partial_shape(1);
    if (!weights.is_static() || weights.size() != 2) {
        return false;
    }
    const auto n = weights[0].get_length();
    const auto k = weights[1].get_length();
    // The u2 x s8 kernels need 16-byte aligned weight rows
    if (k % 64 != 0) {
        return false;
    }
    // Groups along K of a [N, G] (transposed) or [G, N] scale or zero point, 0 for any other shape
    const auto groups_of = [&](size_t idx, bool transposed) -> int64_t {
        const auto& param = fc.get_input_partial_shape(idx);
        if (!param.is_static() || param.size() != 2 || param[transposed ? 0 : 1].get_length() != n) {
            return 0;
        }
        return param[transposed ? 1 : 0].get_length();
    };
    const auto grouped = [&](int64_t groups) {
        return groups >= 2 && k % groups == 0 && (k / groups) % 32 == 0;
    };
    // Scales per channel or grouped, zero points absent or grouped
    const auto scale_groups = groups_of(3, fc.get_transpose_b_scale());
    if ((scale_groups != 1 && !grouped(scale_groups)) || (fc.get_input_size() > 4 && !grouped(groups_of(4, fc.get_transpose_b_zp())))) {
        return false;
    }
    const auto& activations = fc.get_input_partial_shape(0);
    if (activations.is_static()) {
        const auto shape = activations.to_shape();
        const auto rows = std::accumulate(shape.begin(), shape.end() - 1, uint64_t{1}, std::multiplies<>());
        if (rows <= std::max<uint64_t>(threshold, cldnn::u2_dynamic_quantization_threshold)) {
            return false;
        }
    }
    return true;
}

}  // namespace ov::intel_gpu
