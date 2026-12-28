// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dynamic_quantize_fully_connected.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <numeric>

#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/primitives/dynamic_quantize.hpp"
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
        const bool has_static_wzp = m_fc->get_input_size() > 4 && optional_w_zp->get_output_partial_shape(0).rank().is_static();
        const bool is_wei_i8_u8 = cldnn::one_of(m_fc->get_input_element_type(1), {ov::element::i8, ov::element::u8});
        const bool is_wei_sub_byte = m_fc->get_input_element_type(1).bitwidth() < 8;

        if (DynamicQuantizeFullyConnected::ShouldUseGs128(is_wei_i8_u8, use_gs128_for_int8_per_token, adj_group_size, use_gs128_for_linear_attention)) {
            adj_group_size = 128;
        }

        // MX formats define one e8m0 scale per 32 elements
        const bool is_mxfp = m_fc->get_input_element_type(3) == element::f8e8m0;
        if (is_mxfp && adj_group_size >= 32) {
            adj_group_size = 32;
        }

        // Add precomputed_reduction connection, if possible
        if (precomputed_reduction && !is_wei_sub_byte && adj_group_size != UINT64_MAX && adj_group_size > 0 && has_static_wzp) {
            auto weight_zp_shape = m_fc->get_input_partial_shape(4);
            const bool is_zp_scalar = has_static_wzp && ov::shape_size(m_fc->get_input_shape(4)) == 1;
            const size_t zp_k_axis = weight_zp_shape.size() - (m_fc->get_transpose_b_zp() ? 1 : 2);
            const size_t zp_group_count = is_zp_scalar ? 1 : weight_zp_shape[zp_k_axis].get_length();
            const size_t wei_zp_group_size = zp_group_count == 0 ? 0 : innermost_size / zp_group_count;
            const size_t wei_scale_group_size = DynamicQuantizeFullyConnected::WeightScaleGroupSize(*m_fc, innermost_size);
            const size_t required_group_size = std::min(wei_zp_group_size, wei_scale_group_size);
            if (adj_group_size > required_group_size) {
                GPU_DEBUG_TAGGED(LOG, "dynquan") << m_fc->get_friendly_name() << " adjusting group_size " << adj_group_size << " to wei_zp_group_size "
                                                 << wei_zp_group_size << " and wei_scale_group_size " << wei_scale_group_size << std::endl;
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

        std::shared_ptr<ov::op::internal::DynamicQuantize> dyn_quan = std::make_shared<ov::op::internal::DynamicQuantize>(m_fc->input_value(0), config);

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

size_t DynamicQuantizeFullyConnected::WeightScaleGroupSize(const op::FullyConnectedCompressed& fc, size_t k) {
    const auto& scale_shape = fc.get_input_partial_shape(3);
    if (scale_shape.rank().is_dynamic() || scale_shape.size() < 2) {
        return 0;
    }
    const auto& groups = scale_shape[scale_shape.size() - (fc.get_transpose_b_scale() ? 1 : 2)];
    if (groups.is_dynamic() || groups.get_length() == 0) {
        return 0;
    }
    return k / static_cast<size_t>(groups.get_length());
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
