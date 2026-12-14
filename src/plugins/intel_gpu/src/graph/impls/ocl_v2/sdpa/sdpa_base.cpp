// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "sdpa_base.hpp"

#include "../utils/kernel_generator.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
#include "ocl_v2/utils/jitter.hpp"
#include "sdpa_utils.hpp"

namespace ov::intel_gpu::ocl {
namespace {

std::string get_broadcast_input_str(const size_t input_rank, const int64_t axes, const int64_t val) {
    std::vector<std::string> dims;
    if (input_rank == 1) {
        dims = {"x"};
    } else if (input_rank == 2) {
        dims = {"y", "x"};
    } else if (input_rank == 3) {
        dims = {"f", "y", "x"};
    } else if (input_rank == 4) {
        dims = {"b", "f", "y", "x"};
    } else if (input_rank == 5) {
        dims = {"b", "f", "z", "y", "x"};
    } else if (input_rank == 6) {
        dims = {"b", "f", "w", "z", "y", "x"};
    }
    return dims[axes] + " /= " + std::to_string(val) + ";";
}

std::string get_dims_order(const std::vector<int64_t>& order_idx) {
    auto get_order_idx = [](const std::vector<int64_t>& order_idx, int64_t dim_idx) {
        int loc = 0;
        for (auto idx : order_idx) {
            if (idx == dim_idx) {
                break;
            }
            loc += 1;
        }
        return loc;
    };

    std::string dims_order;
    if (order_idx.size() == 2) {
        const std::vector<std::string> dims2 = {"y", "x"};
        dims_order = "b,f,w,z," + dims2[get_order_idx(order_idx, 0)] + "," + dims2[get_order_idx(order_idx, 1)];
    } else if (order_idx.size() == 3) {
        const std::vector<std::string> dims3 = {"f", "y", "x"};
        dims_order = "b," + dims3[get_order_idx(order_idx, 0)] + ",w,z," + dims3[get_order_idx(order_idx, 1)] + "," + dims3[get_order_idx(order_idx, 2)];
    } else if (order_idx.size() == 4) {
        const std::vector<std::string> dims4 = {"b", "f", "y", "x"};
        dims_order = dims4[get_order_idx(order_idx, 0)] + "," + dims4[get_order_idx(order_idx, 1)] + ",w,z," + dims4[get_order_idx(order_idx, 2)] + "," +
                     dims4[get_order_idx(order_idx, 3)];
    } else if (order_idx.size() == 5) {
        const std::vector<std::string> dims5 = {"b", "f", "z", "y", "x"};
        dims_order = dims5[get_order_idx(order_idx, 0)] + "," + dims5[get_order_idx(order_idx, 1)] + ",w," + dims5[get_order_idx(order_idx, 2)] + "," +
                     dims5[get_order_idx(order_idx, 3)] + "," + dims5[get_order_idx(order_idx, 4)];
    } else if (order_idx.size() == 6) {
        const std::vector<std::string> dims6 = {"b", "f", "w", "z", "y", "x"};
        dims_order = dims6[get_order_idx(order_idx, 0)] + "," + dims6[get_order_idx(order_idx, 1)] + "," + dims6[get_order_idx(order_idx, 2)] + "," +
                     dims6[get_order_idx(order_idx, 3)] + "," + dims6[get_order_idx(order_idx, 4)] + "," + dims6[get_order_idx(order_idx, 5)];
    } else {
        dims_order = "b,f,w,z,y,x";
    }
    return dims_order;
}

size_t get_beam_table_id(const std::shared_ptr<const scaled_dot_product_attention>& primitive) {
    return primitive->input_size() - 1;
}

}  // namespace

// 4-bit KV-cache packs two u4 values into one i8 byte, halving the physical
// innermost dimension (head_size) of K/V layouts.  Any code that reads head_size
// from K/V layouts must use the logical (un-halved) size from the query layout.
bool SDPABase::is_int4_kv_cache(const kernel_impl_params& params) {
    if (params.is_type<scaled_dot_product_attention>()) {
        const auto& desc = params.typed_desc<scaled_dot_product_attention>();
        return desc->is_kv_compressed && data_type_traits::is_i4_u4(desc->quantization_attributes.quantization_dt);
    }

    const auto kv_cache_dt = params.get_program().get_config().get_kv_cache_precision();
    return data_type_traits::is_i4_u4(kv_cache_dt);
}

bool SDPABase::has_transposed_v(const kernel_impl_params& params) {
    if (!params.is_type<scaled_dot_product_attention>()) {
        return false;
    }
    const auto& order = params.typed_desc<scaled_dot_product_attention>()->input_v_transpose_order;
    if (order.empty()) {
        return false;
    }
    const auto ext = extend_order_in_num_heads_dim(order);
    return ext.size() == 4 && ext[2] == 3 && ext[3] == 2;
}

bool SDPABase::transposed_v_reader_ok(const kernel_impl_params& params) {
    if (!has_transposed_v(params)) {
        return false;
    }
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    const auto& v = params.get_input_layout(2);
    // f16 (v_tile_t), or the per-channel i8 cache (v_t_i8_read; on xe_hpg also the xe_hpg PREFILL kernel's and the opt
    // single-token stage's reads), or the packed 4-bit one (two channels per byte, the same rows and readers).
    const bool f16_v = !desc->is_kv_compressed && v.data_type == ov::element::f16;
    const bool per_channel_v = desc->is_kv_compressed && has_per_channel_compressed_kv(params);
    const bool i8_per_channel_v = per_channel_v && !is_int4_kv_cache(params) && v.data_type == ov::element::i8;
    const bool u4_per_channel_v = per_channel_v && is_int4_kv_cache(params) && data_type_traits::is_i8_u8(v.data_type);
    return cldnn::paged_attention::sdpa_ocl_selected(params.get_device_info()) && (f16_v || i8_per_channel_v || u4_per_channel_v) &&
           v.get_partial_shape().size() == 4 && format::is_simple_data_format(v.format);
}

bool SDPABase::opt_single_token_reads_transposed_v(const kernel_impl_params& params) {
    const bool f16_v = !params.typed_desc<scaled_dot_product_attention>()->is_kv_compressed && params.get_input_layout(2).data_type == ov::element::f16;
    return params.get_device_info().arch == cldnn::gpu_arch::xe_hpg && transposed_v_reader_ok(params) && (f16_v || opt_single_token_reads_per_channel(params));
}

bool SDPABase::opt_single_token_reads_per_channel(const kernel_impl_params& params) {
    if (params.get_device_info().arch != cldnn::gpu_arch::xe_hpg || !has_per_channel_compressed_kv(params)) {
        return false;
    }
    const auto& qa = params.typed_desc<scaled_dot_product_attention>()->quantization_attributes;
    const auto k_dt = params.get_input_layout(1).data_type;
    const auto v_dt = params.get_input_layout(2).data_type;
    // An i8 cache, or a 4-bit one (two channels per i8 / u8 byte, IS_INT4_COMPRESSED).
    const bool i8 = qa.quantization_dt == ov::element::i8 && k_dt == ov::element::i8 && v_dt == ov::element::i8;
    const bool int4 = (qa.quantization_dt == ov::element::u4 || qa.quantization_dt == ov::element::i4) && data_type_traits::is_i8_u8(k_dt) &&
                      data_type_traits::is_i8_u8(v_dt);
    return qa.output_storage_type == ov::op::internal::DynamicQuantize::OutputStorageType::Planar && params.get_input_layout(0).data_type == ov::element::f16 &&
           (i8 || int4);
}

bool SDPABase::has_per_channel_compressed_kv(const kernel_impl_params& params) {
    if (!params.is_type<scaled_dot_product_attention>()) {
        return false;
    }
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    if (!desc->is_kv_compressed) {
        return false;
    }
    // Scales combined with zero points ([.., 2] pairs) are per token: DynamicQuantize combines them over a grouped dim
    // only. At a KV length of 1 their [B, H, 1, 2] tensor would pass the shape check below.
    if (desc->quantization_attributes.output_storage_type != ov::op::internal::DynamicQuantize::OutputStorageType::Planar) {
        return false;
    }
    // The attribute decides when it says so (the scale shapes may be dynamic at build time): a head dim that is not
    // grouped means a scale per channel. Per-token compression always groups it.
    const auto& group_sizes = desc->quantization_attributes.group_sizes;
    if (!group_sizes.empty() && group_sizes.back() == 1) {
        return true;
    }
    const auto data_inputs_num = get_data_inputs_num(*desc);
    const auto is_per_channel_scale = [&params](size_t scale_idx) {
        const auto& shape = params.input_layouts[scale_idx].get_partial_shape();
        return shape.rank().is_static() && shape.rank().get_length() == 4 && shape[2].is_static() && shape[2].get_length() == 1 && shape[3].is_static() &&
               shape[3].get_length() > 1;
    };
    return is_per_channel_scale(data_inputs_num) || is_per_channel_scale(data_inputs_num + 1);
}

// Returns the effective K head size as actually used by SDPA-family OCL kernels (SDPAOpt/SDPAOcl
// and PagedAttentionOpt share this via SDPABase). For PagedAttention this is simply the descriptor
// field; for SDPA it is derived from the K input layout (honoring the transpose order), with the
// int4 KV-cache override (physical K layout is packed to half size; use the logical, un-halved
// head size taken from the query layout instead).
int64_t SDPABase::get_effective_k_head_size(const kernel_impl_params& params) {
    if (params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<paged_attention>();
        return static_cast<int64_t>(desc->k_head_size);
    }

    const auto desc = params.typed_desc<scaled_dot_product_attention>();

    // 4-bit KV-cache: K layout has head_size/2 due to u4→i8 packing.
    // Use logical head size from query (which is not packed) instead.
    if (desc->is_kv_compressed && SDPABase::is_int4_kv_cache(params)) {
        auto extended_input_q_transpose_order = extend_order_in_num_heads_dim(desc->input_q_transpose_order);
        return get_head_size(params.get_input_layout(0), extended_input_q_transpose_order);
    }

    auto extended_input_k_transpose_order = extend_order_in_num_heads_dim(desc->input_k_transpose_order);
    return get_head_size(params.get_input_layout(1), extended_input_k_transpose_order);
}

// Returns the effective V head size. See get_effective_k_head_size() for details; the only
// difference is that this is derived from the V input layout / v_head_size descriptor field.
int64_t SDPABase::get_effective_v_head_size(const kernel_impl_params& params) {
    if (params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<paged_attention>();
        return static_cast<int64_t>(desc->v_head_size);
    }

    const auto desc = params.typed_desc<scaled_dot_product_attention>();

    // 4-bit KV-cache: V layout has head_size/2 due to u4→i8 packing.
    // Use logical head size from query (which is not packed) instead.
    if (desc->is_kv_compressed && SDPABase::is_int4_kv_cache(params)) {
        auto extended_input_q_transpose_order = extend_order_in_num_heads_dim(desc->input_q_transpose_order);
        return get_head_size(params.get_input_layout(0), extended_input_q_transpose_order);
    }

    auto extended_input_v_transpose_order = extend_order_in_num_heads_dim(desc->input_v_transpose_order);
    return get_head_size(params.get_input_layout(2), extended_input_v_transpose_order);
}

std::pair<int64_t, int64_t> SDPABase::get_gqa_params(const kernel_impl_params& params) {
    if (params.is_type<scaled_dot_product_attention>()) {
        auto desc = params.typed_desc<scaled_dot_product_attention>();
        auto transpose_pshape = [](const ov::PartialShape& pshape, const std::vector<int64_t>& order) {
            if (order.empty()) {
                return pshape;
            }

            auto transposed_pshape = ov::PartialShape::dynamic(pshape.rank());
            for (size_t i = 0; i < order.size(); i++) {
                transposed_pshape[i] = pshape[order[i]];
            }
            return transposed_pshape;
        };

        const auto query_shape = transpose_pshape(params.get_input_layout(0).get_partial_shape(), desc->input_q_transpose_order);
        const auto key_shape = transpose_pshape(params.get_input_layout(1).get_partial_shape(), desc->input_k_transpose_order);
        const auto value_shape = transpose_pshape(params.get_input_layout(2).get_partial_shape(), desc->input_v_transpose_order);

        const auto num_heads_dim = 1;
        int64_t broadcast_axis = -1;
        int64_t group_size = -1;
        if (query_shape.rank().is_static() && key_shape.rank().is_static() && value_shape.rank().is_static() && query_shape.size() >= 4 &&
            key_shape.size() >= 4 && value_shape.size() >= 4 && query_shape[num_heads_dim].is_static() && key_shape[num_heads_dim].is_static() &&
            value_shape[num_heads_dim].is_static()) {
            if (query_shape[num_heads_dim].get_length() > key_shape[num_heads_dim].get_length()) {
                broadcast_axis = desc->input_k_transpose_order.empty() ? num_heads_dim : desc->input_k_transpose_order[num_heads_dim];
                group_size = query_shape[num_heads_dim].get_length() / key_shape[num_heads_dim].get_length();
            }
        }

        return {broadcast_axis, group_size};
    }
    if (params.is_type<paged_attention>()) {
        // For micro kernel shared between SDPAs and Paged Attention
        auto desc = params.typed_desc<paged_attention>();
        int64_t broadcast_axis = -1;
        int64_t group_size = -1;

        if (desc->heads_num != desc->kv_heads_num) {
            broadcast_axis = 1;
            group_size = desc->heads_num / desc->kv_heads_num;
        }

        return {broadcast_axis, group_size};
    }

    OPENVINO_THROW("[GPU] Wrong primitive type for get_gqa_params()");
}

sdpa_configuration SDPABase::get_sdpa_configuration(const kernel_impl_params& impl_param,
                                                    const std::vector<int64_t>& input_q_transpose_order,
                                                    const std::vector<int64_t>& input_k_transpose_order,
                                                    const std::vector<int64_t>& input_v_transpose_order) {
    sdpa_configuration config;

    auto transpose_pshape = [](const ov::PartialShape& pshape, const std::vector<int64_t>& order) {
        if (order.empty()) {
            return pshape;
        }

        auto transposed_pshape = ov::PartialShape::dynamic(pshape.rank());
        for (size_t i = 0; i < order.size(); i++) {
            transposed_pshape[i] = pshape[order[i]];
        }
        return transposed_pshape;
    };

    const auto& desc = impl_param.typed_desc<scaled_dot_product_attention>();
    const auto query_shape = transpose_pshape(impl_param.get_input_layout(0).get_partial_shape(), input_q_transpose_order);
    const auto key_shape = transpose_pshape(impl_param.get_input_layout(1).get_partial_shape(), input_k_transpose_order);
    const auto value_shape = transpose_pshape(impl_param.get_input_layout(2).get_partial_shape(), input_v_transpose_order);

    const auto num_heads_dim = 1;
    if (query_shape.rank().is_static() && key_shape.rank().is_static() && value_shape.rank().is_static() && query_shape.size() >= 4 && key_shape.size() >= 4 &&
        value_shape.size() >= 4 && query_shape[num_heads_dim].is_static() && key_shape[num_heads_dim].is_static() && value_shape[num_heads_dim].is_static()) {
        if (query_shape[num_heads_dim].get_length() > key_shape[num_heads_dim].get_length()) {
            config.broadcast_axis = desc->input_k_transpose_order.empty() ? num_heads_dim : desc->input_k_transpose_order[num_heads_dim];
            config.kv_group_size = query_shape[num_heads_dim].get_length() / key_shape[num_heads_dim].get_length();
        }
    }

    if (query_shape[query_shape.size() - 1].is_static()) {
        config.k_head_size = query_shape[query_shape.size() - 1].get_length();
    }

    if (value_shape[value_shape.size() - 1].is_static()) {
        config.v_head_size = value_shape[value_shape.size() - 1].get_length();
    }

    // 4-bit KV-cache: physical V layout has head_size/2 due to u4 packing.
    // Use logical head size from query to get the correct un-halved value.
    if (desc->is_kv_compressed && SDPABase::is_int4_kv_cache(impl_param)) {
        if (query_shape[query_shape.size() - 1].is_static()) {
            config.v_head_size = query_shape[query_shape.size() - 1].get_length();
        }
    }

    config.is_causal = desc->is_causal;
    config.causal_lower_right = desc->causal_lower_right;

    if (desc->scale_val.has_value()) {
        config.has_const_scale_val = true;
        config.scale_val = desc->scale_val.value();
    } else {
        config.has_const_scale_val = false;
    }

    if (desc->attn_mask_val.has_value()) {
        config.has_const_attn_mask_val = true;
        config.attn_mask_val = desc->attn_mask_val.value();
    } else {
        config.has_const_attn_mask_val = false;
    }

    if (desc->is_kv_compressed) {
        const auto& group_sizes = desc->quantization_attributes.group_sizes;
        const auto non_compressed_dims = std::count(group_sizes.begin(), group_sizes.end(), 1);

        config.per_head_quantization = (group_sizes.size() - non_compressed_dims) == 1;
        config.is_kv_compressed = desc->is_kv_compressed;
        config.use_asymmetric_quantization = desc->quantization_attributes.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
        config.combine_scales_and_zp = desc->quantization_attributes.output_storage_type != ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    }

    // figure out sdpa input number: QKV + attention_mask + scale, exclude: beam table, key compression scale/zp, value compression scale/zp
    config.input_num = get_data_inputs_num(*desc);

    config.sliding_window = desc->sliding_window;

    return config;
}

JitConstants SDPABase::get_jit_constants(const kernel_impl_params& params) const {
    assert(params.is_type<scaled_dot_product_attention>() || params.is_type<paged_attention>());

    auto jit = make_base_jit_constants(params);
    auto [broadcast_axis, group_size] = get_gqa_params(params);
    GPU_DEBUG_TRACE_DETAIL << "broadcast_axis = " << broadcast_axis << ", group_size = " << group_size << std::endl;
    if (broadcast_axis != -1) {
        jit.make("BROADCAST_GROUP_SIZE", group_size);
        const size_t q_rank = params.input_layouts[0].get_rank();
        jit.make("DO_BROADCAST_KEY_VALUE", get_broadcast_input_str(q_rank, broadcast_axis, group_size));
        if (params.is_type<scaled_dot_product_attention>()) {
            const auto& desc = params.typed_desc<scaled_dot_product_attention>();
            const int64_t k_axis = desc->input_k_transpose_order.empty() ? 1 : desc->input_k_transpose_order[1];
            const int64_t v_axis = desc->input_v_transpose_order.empty() ? 1 : desc->input_v_transpose_order[1];
            jit.make("DO_BROADCAST_KEY", get_broadcast_input_str(q_rank, k_axis, group_size));
            jit.make("DO_BROADCAST_VALUE", get_broadcast_input_str(q_rank, v_axis, group_size));
        } else {
            jit.make("DO_BROADCAST_KEY", get_broadcast_input_str(q_rank, broadcast_axis, group_size));
            jit.make("DO_BROADCAST_VALUE", get_broadcast_input_str(q_rank, broadcast_axis, group_size));
        }
    } else {
        jit.make("BROADCAST_GROUP_SIZE", 1);
    }

    if (params.is_type<scaled_dot_product_attention>()) {
        const auto& desc = params.typed_desc<scaled_dot_product_attention>();
        auto data_inputs_num = get_data_inputs_num(*desc);

        jit.make("IS_CAUSAL", desc->is_causal);
        jit.make("CAUSAL_MASK_LOWER_RIGHT", desc->causal_lower_right);
        jit.make("SLIDING_WINDOW_SIZE", desc->sliding_window);
        if (desc->has_sink_input) {
            jit.make("SINK_DATA_T", to_ocl_type(params.input_layouts[5].data_type));
            jit.make("HAS_SINK_INPUT", 1);
        }
        jit.make("IS_KV_COMPRESSED", desc->is_kv_compressed);
        jit.make("IS_INT4_COMPRESSED", desc->is_kv_compressed && SDPABase::is_int4_kv_cache(params));
        jit.make("IS_INT4_SIGNED", desc->is_kv_compressed && desc->quantization_attributes.quantization_dt == ov::element::i4);
        GPU_DEBUG_TRACE_DETAIL << "desc->is_kv_compressed = " << desc->is_kv_compressed << std::endl;

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;
        if (desc->is_kv_compressed) {
            const auto& group_sizes = desc->quantization_attributes.group_sizes;
            const auto non_compressed_dims = std::count(group_sizes.begin(), group_sizes.end(), 1);

            const bool is_asym_quantization =
                desc->quantization_attributes.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
            const bool combined_scale_and_zp =
                desc->quantization_attributes.output_storage_type != ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

            const bool per_head_quantization = (group_sizes.size() - non_compressed_dims) == 1;
            jit.make("USE_ASYMMETRIC_QUANTIZATION", is_asym_quantization);
            jit.make("COMBINE_SCALES_AND_ZP", combined_scale_and_zp);
            jit.make("COMPRESSED_PER_HEAD", per_head_quantization);

            jit.add(make_layout_jit_constants("KEY_COMPRESSION_SCALE", params.input_layouts[data_inputs_num], in_offsets_map.at(data_inputs_num)));
            jit.add(make_layout_jit_constants("VALUE_COMPRESSION_SCALE", params.input_layouts[data_inputs_num + 1], in_offsets_map.at(data_inputs_num + 1)));

            if (is_asym_quantization && !combined_scale_and_zp) {
                jit.add(make_layout_jit_constants("KEY_COMPRESSION_ZP", params.input_layouts[data_inputs_num + 2], in_offsets_map.at(data_inputs_num + 2)));
                jit.add(make_layout_jit_constants("VALUE_COMPRESSION_ZP", params.input_layouts[data_inputs_num + 3], in_offsets_map.at(data_inputs_num + 3)));
            }
        }

        auto is_default_order = [](const std::vector<int64_t>& order) {
            for (size_t i = 0; i < order.size(); i++) {
                if (order[i] != static_cast<int64_t>(i)) {
                    return false;
                }
            }
            return true;
        };

        // copy broadcast_axis as we can't capture structure binding in cpp17
        auto use_index_calc_func = [&, gqa_axis = broadcast_axis](const std::vector<int64_t> order, bool is_query = false) {
            if (!order.empty() && !is_default_order(order)) {
                return true;
            }

            if (gqa_axis != -1) {
                return true;
            }

            return m_indirect && !is_query;
        };

        if (m_indirect) {
            const auto beam_table_id = get_beam_table_id(desc);
            jit.add(make_layout_jit_constants("BEAM_TABLE", params.input_layouts[beam_table_id], in_offsets_map.at(beam_table_id)));
        }

        auto extended_input_q_transpose_order = extend_order_in_num_heads_dim(desc->input_q_transpose_order);
        auto extended_input_k_transpose_order = extend_order_in_num_heads_dim(desc->input_k_transpose_order);
        auto extended_input_v_transpose_order = extend_order_in_num_heads_dim(desc->input_v_transpose_order);
        auto extended_output_transpose_order = extend_order_in_num_heads_dim(desc->output_transpose_order);

        if (use_index_calc_func(extended_input_q_transpose_order, true)) {
            jit.make("INPUT0_DIMS_ORDER", get_dims_order(extended_input_q_transpose_order));
        }

        if (use_index_calc_func(extended_input_k_transpose_order)) {
            jit.make("INPUT1_DIMS_ORDER", get_dims_order(extended_input_k_transpose_order));
        }

        if (use_index_calc_func(extended_input_v_transpose_order)) {
            jit.make("INPUT2_DIMS_ORDER", get_dims_order(extended_input_v_transpose_order));
        }

        // LayoutJitter preserves dynamic dimensions as runtime shape_info expressions.
        auto updated_params = static_canonicalize_shapes(params);
        LayoutJitter q_jitter(updated_params.input_layouts[0], in_offsets_map.at(0));
        LayoutJitter k_jitter(updated_params.input_layouts[1], in_offsets_map.at(1));
        LayoutJitter v_jitter(updated_params.input_layouts[2], in_offsets_map.at(2));

        jit.make("TARGET_SEQ_LEN", q_jitter.dim(get_transposed_channel(ChannelName::Y, extended_input_q_transpose_order)));
        jit.make("SOURCE_SEQ_LEN", k_jitter.dim(get_transposed_channel(ChannelName::Y, extended_input_k_transpose_order)));
        jit.make("Q_BATCH_NUM", q_jitter.dim(get_transposed_channel(ChannelName::BATCH, extended_input_q_transpose_order)));
        jit.make("K_BATCH_NUM", k_jitter.dim(get_transposed_channel(ChannelName::BATCH, extended_input_k_transpose_order)));
        jit.make("V_BATCH_NUM", v_jitter.dim(get_transposed_channel(ChannelName::BATCH, extended_input_v_transpose_order)));

        auto get_static_or_runtime_dim = [](int64_t dim, std::string runtime_dim, const char* dim_name) {
            if (dim < 0) {
                return runtime_dim;
            }

            return std::to_string(ensure_positive_dim(dim, dim_name, "SDPA: invalid non-positive ", " for JIT constants generation"));
        };

        const auto q_head_size = get_static_or_runtime_dim(get_head_size(params.get_input_layout(0), extended_input_q_transpose_order),
                                                           q_jitter.dim(get_transposed_channel(ChannelName::X, extended_input_q_transpose_order)),
                                                           "q_head_size");
        const auto q_num_head = get_static_or_runtime_dim(get_num_heads(params.get_input_layout(0), extended_input_q_transpose_order),
                                                          q_jitter.dim(get_transposed_channel(ChannelName::FEATURE, extended_input_q_transpose_order)),
                                                          "q_num_head");
        auto k_head_size = get_static_or_runtime_dim(get_head_size(params.get_input_layout(1), extended_input_k_transpose_order),
                                                     k_jitter.dim(get_transposed_channel(ChannelName::X, extended_input_k_transpose_order)),
                                                     "k_head_size");
        const auto k_num_head = get_static_or_runtime_dim(get_num_heads(params.get_input_layout(1), extended_input_k_transpose_order),
                                                          k_jitter.dim(get_transposed_channel(ChannelName::FEATURE, extended_input_k_transpose_order)),
                                                          "k_num_head");
        auto v_head_size = get_static_or_runtime_dim(get_head_size(params.get_input_layout(2), extended_input_v_transpose_order),
                                                     v_jitter.dim(get_transposed_channel(ChannelName::X, extended_input_v_transpose_order)),
                                                     "v_head_size");

        // 4-bit KV-cache: K/V layouts have head_size/2 due to u4→i8 packing.
        // Override with logical head size from query (which is not packed).
        {
            if (desc->is_kv_compressed && SDPABase::is_int4_kv_cache(params)) {
                k_head_size = q_head_size;
                v_head_size = q_head_size;
            }
        }

        jit.make("HEAD_SIZE", q_head_size);
        jit.make("NUM_HEADS", q_num_head);
        jit.make("K_HEAD_SIZE", k_head_size);
        jit.make("NUM_KV_HEADS", k_num_head);
        jit.make("V_HEAD_SIZE", v_head_size);
    } else if (params.is_type<paged_attention>()) {
        // For micro/sdpa kernel shared between SDPAs and Paged Attention
        auto desc = params.typed_desc<paged_attention>();
        jit.make("IS_CAUSAL", true);
        jit.make("K_HEAD_SIZE", desc->k_head_size);
        jit.make("V_HEAD_SIZE", desc->v_head_size);
        jit.make("NUM_HEADS", desc->heads_num);
        jit.make("KV_NUM_HEADS", desc->kv_heads_num);

        if (desc->scale_val.has_value()) {
            jit.make("STATIC_SCALE_VALUE_INV", 1.0F / desc->scale_val.value());
            jit.make("STATIC_SCALE_VALUE", desc->scale_val.value());
        } else {
            jit.make("HAS_SCALE_INPUT", 1);
        }
    }

    return jit;
}

bool SDPABase::requires_shape_canonicalization(const kernel_impl_params& impl_params) {
    auto extend_output = impl_params.output_layouts[0].get_partial_shape().size() < 4;
    auto extend_attn_mask = false;
    // According to SDPA specification, attention mask should have 2-dimensions or more or empty
    size_t attn_mask_idx = 3;
    if (impl_params.input_layouts.size() > attn_mask_idx) {
        const auto& attn_mask_shape = impl_params.get_input_layout(attn_mask_idx).get_partial_shape();
        extend_attn_mask = attn_mask_shape.size() != 0 && attn_mask_shape.size() < 4;
    }

    return extend_output || extend_attn_mask;
}

kernel_impl_params SDPABase::static_canonicalize_shapes(const kernel_impl_params& impl_params) {
    auto updated_impl_params = impl_params;

    auto extend_pshape_to_rank_in_num_heads_dim = [](ov::PartialShape pshape, size_t rank = 4) {
        if (pshape.size() == rank) {
            return pshape;
        }
        const size_t num_heads_dim = 1;
        pshape.insert(pshape.begin() + num_heads_dim, ov::Dimension(1));
        return pshape;
    };

    auto extend_padding_to_rank_in_num_heads_dim = [](const padding& input_padding, size_t input_rank, size_t target_rank = 4) {
        if (input_rank == target_rank) {
            return input_padding;
        }

        std::vector<ov::Dimension::value_type> pad_low(input_padding._lower_size.begin(), input_padding._lower_size.begin() + input_rank);
        std::vector<ov::Dimension::value_type> pad_up(input_padding._upper_size.begin(), input_padding._upper_size.begin() + input_rank);

        const size_t num_heads_dim = 1;
        pad_low.insert(pad_low.begin() + num_heads_dim, 0);
        pad_up.insert(pad_up.begin() + num_heads_dim, 0);

        return padding(pad_low, pad_up, input_padding._dynamic_dims_mask);
    };

    // The padding (values and dynamic-pad bits) of a mask follows its axes when `count` unit axes are inserted at `at`.
    auto insert_padding_axes = [](const padding& input_padding, size_t input_rank, size_t at, size_t count) {
        std::vector<ov::Dimension::value_type> pad_low(input_padding._lower_size.begin(), input_padding._lower_size.begin() + input_rank);
        std::vector<ov::Dimension::value_type> pad_up(input_padding._upper_size.begin(), input_padding._upper_size.begin() + input_rank);
        pad_low.insert(pad_low.begin() + at, count, 0);
        pad_up.insert(pad_up.begin() + at, count, 0);
        padding::DynamicDimsMask dynamic_dims;
        for (size_t i = 0; i < input_rank; ++i) {
            dynamic_dims[i < at ? i : i + count] = input_padding._dynamic_dims_mask[i];
        }
        return padding(pad_low, pad_up, dynamic_dims);
    };

    const auto attn_mask_idx = 3;
    // An attention_mask input with an empty (rank 0) shape is just a placeholder (e.g. used when only a
    // scalar attn_mask_val is provided, or no mask is used at all) and must remain scalar - do not extend
    // it to a false higher-rank shape, otherwise it becomes indistinguishable from a real static mask.
    if (updated_impl_params.input_layouts.size() > attn_mask_idx) {
        auto& attn_mask_layout = updated_impl_params.input_layouts[attn_mask_idx];
        const auto attn_mask_shape = attn_mask_layout.get_partial_shape();
        const size_t attn_mask_rank = attn_mask_shape.size();
        // A rank-3 mask [B, Lq, Lk] of a rank-3 SDPA is aligned with Q/K/V [B, L, E] and gets their num_heads dim. Prepending a
        // 1 ([1, B, Lq, Lk]) would read B as num_heads and make every batch use mask[0]. Other masks are extended from the begin.
        const bool mask_aligned_with_3d_qkv = attn_mask_rank == 3 && updated_impl_params.input_layouts[0].get_partial_shape().size() == 3;
        if (attn_mask_rank != 0 && attn_mask_rank < 4) {
            attn_mask_layout.set_partial_shape(mask_aligned_with_3d_qkv ? extend_pshape_to_rank_in_num_heads_dim(attn_mask_shape)
                                                                        : extend_shape_to_rank_from_begin(attn_mask_shape));
            // A cropped (in-place) mask is padded: keep the padding on its axes, the offset and pitches follow it. A dynamic
            // padding has zero sizes at compile time, which `operator bool` does not count.
            if (attn_mask_layout.data_padding || attn_mask_layout.data_padding.is_dynamic()) {
                attn_mask_layout.data_padding =
                    insert_padding_axes(attn_mask_layout.data_padding, attn_mask_rank, mask_aligned_with_3d_qkv ? 1 : 0, 4 - attn_mask_rank);
            }
        }
    }

    // For scale of 1D tensor or attention_mask of empty shape, use extend_shape_to_rank_from_end as before
    for (size_t idx = 0; idx < updated_impl_params.input_layouts.size(); ++idx) {
        if (idx == attn_mask_idx && updated_impl_params.input_layouts[idx].get_partial_shape().size() == 0) {
            // Keep the placeholder attention_mask scalar.
            continue;
        }
        auto& input_layout = updated_impl_params.input_layouts[idx];
        size_t input_rank = input_layout.get_partial_shape().size();
        input_layout.set_partial_shape(input_rank <= 1 ? extend_shape_to_rank_from_end(input_layout.get_partial_shape())
                                                       : extend_pshape_to_rank_in_num_heads_dim(input_layout.get_partial_shape()));
        if (input_layout.data_padding) {
            input_layout.data_padding = extend_padding_to_rank_in_num_heads_dim(input_layout.data_padding, input_rank);
        }
    }

    auto& output_layout = updated_impl_params.output_layouts[0];
    output_layout.set_partial_shape(extend_pshape_to_rank_in_num_heads_dim(output_layout.get_partial_shape()));

    return updated_impl_params;
}

void SDPAImplBase::update(cldnn::primitive_inst& inst, const RuntimeParams& impl_params) {
    if (impl_params.is_type<scaled_dot_product_attention>()) {
        const auto desc = impl_params.typed_desc<scaled_dot_product_attention>();
        ensure_positive_dim(get_head_size(impl_params.get_input_layout(0), desc->input_q_transpose_order),
                            "q_head_size",
                            "SDPA: invalid non-positive ",
                            " for runtime dispatch");
        ensure_positive_dim(get_num_heads(impl_params.get_input_layout(0), desc->input_q_transpose_order),
                            "q_num_head",
                            "SDPA: invalid non-positive ",
                            " for runtime dispatch");
        ensure_positive_dim(get_head_size(impl_params.get_input_layout(1), desc->input_k_transpose_order),
                            "k_head_size",
                            "SDPA: invalid non-positive ",
                            " for runtime dispatch");
        ensure_positive_dim(get_num_heads(impl_params.get_input_layout(1), desc->input_k_transpose_order),
                            "k_num_head",
                            "SDPA: invalid non-positive ",
                            " for runtime dispatch");
        ensure_positive_dim(get_head_size(impl_params.get_input_layout(2), desc->input_v_transpose_order),
                            "v_head_size",
                            "SDPA: invalid non-positive ",
                            " for runtime dispatch");

        // SDPA maybe 3D or 4D, need shape_canonicalization to 4D
        auto new_impl_params = SDPABase::requires_shape_canonicalization(impl_params) ? SDPABase::static_canonicalize_shapes(impl_params) : impl_params;
        // fill_shape_info_data() takes a dynamic pad's position from the node's mask layout and its value from this layout at
        // the same index, so it gets the mask's own padding; the kernel reads those slots on the canonical axes.
        const size_t attn_mask_idx = 3;
        if (new_impl_params.input_layouts.size() > attn_mask_idx) {
            new_impl_params.input_layouts[attn_mask_idx].data_padding = impl_params.input_layouts[attn_mask_idx].data_padding;
        }
        inst.update_shape_info_tensor(new_impl_params);
    } else {
        // PA needn't do shape_canonicalization
        inst.update_shape_info_tensor(impl_params);
    }
}

}  // namespace ov::intel_gpu::ocl
