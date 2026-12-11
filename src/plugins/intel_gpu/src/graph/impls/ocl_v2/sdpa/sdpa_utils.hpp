// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "common_utils/dispatch_utils.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "scaled_dot_product_attention_inst.h"

namespace ov::intel_gpu::ocl {

// Data inputs are QKV, mask and scale. Beam table and quantization params are not considered.
inline size_t get_data_inputs_num(const cldnn::scaled_dot_product_attention& desc) {
    size_t data_inputs_num = desc.input_size();
    if (desc.indirect_axis != -1) {
        data_inputs_num--;
    }

    if (desc.is_kv_compressed) {
        data_inputs_num -= 2;
        if (desc.get_compression_zp_inputs_num() > 0) {
            data_inputs_num -= 2;
        }
    }
    return data_inputs_num;
}

inline bool sdpa_has_runtime_attn_mask_input(const cldnn::kernel_impl_params& params) {
    if (!params.is_type<cldnn::scaled_dot_product_attention>()) {
        return false;
    }

    const auto& desc = *params.typed_desc<cldnn::scaled_dot_product_attention>();

    if (desc.attn_mask_val.has_value()) {
        return false;
    }

    if (get_data_inputs_num(desc) <= cldnn::scaled_dot_product_attention::ScaledDotProductAttentionInputIdx::ATTN_MASK) {
        return false;
    }

    const auto& attn_mask_layout = params.get_input_layout(cldnn::scaled_dot_product_attention::ScaledDotProductAttentionInputIdx::ATTN_MASK);
    const auto& attn_mask_pshape = attn_mask_layout.get_partial_shape();

    if (!attn_mask_pshape.rank().is_static()) {
        return true;
    }

    // Per SDPA specification, the attention mask is either empty (a placeholder, e.g. when only a scalar
    // attn_mask_val is provided or no mask is used at all) or has rank 2 or more. Shape canonicalization
    // (SDPABase::static_canonicalize_shapes) keeps such a placeholder's shape at rank 0 instead of padding
    // it up to rank 4, so a plain rank check is sufficient here.
    return attn_mask_pshape.rank().get_length() > 1;
}

// A runtime (non-const) attention mask that is a single-element placeholder -- a rank-0 scalar or a
// 1-element 1D tensor. Semantically it broadcasts: the one value is added to every logit, exactly
// like a const scalar mask (STATIC_SCALAR_ATTN_MASK_VALUE). sdpa_has_runtime_attn_mask_input()
// deliberately excludes such layouts from the tensor-mask path, so generators that want to consume
// the placeholder (e.g. bind it as an input and read the single element) must detect it separately.
inline bool has_scalar_runtime_attn_mask_input(const cldnn::kernel_impl_params& params) {
    if (!params.is_type<cldnn::scaled_dot_product_attention>()) {
        return false;
    }

    const auto& desc = *params.typed_desc<cldnn::scaled_dot_product_attention>();

    if (desc.attn_mask_val.has_value()) {
        return false;
    }

    if (get_data_inputs_num(desc) <= cldnn::scaled_dot_product_attention::ScaledDotProductAttentionInputIdx::ATTN_MASK) {
        return false;
    }

    const auto& attn_mask_layout = params.get_input_layout(cldnn::scaled_dot_product_attention::ScaledDotProductAttentionInputIdx::ATTN_MASK);
    return !attn_mask_layout.is_dynamic() && attn_mask_layout.count() == 1;
}

inline size_t ensure_positive_dim(int64_t value,
                                  const char* dim_name,
                                  const char* error_prefix = "SDPA: invalid non-positive ",
                                  const char* error_suffix = "") {
    OPENVINO_ASSERT(value > 0, error_prefix, dim_name, error_suffix);
    return static_cast<size_t>(value);
}

inline bool is_per_head_sink_layout(const cldnn::layout& sink_layout, int64_t q_heads_num) {
    if (!sink_layout.is_static() || q_heads_num <= 0 || static_cast<bool>(sink_layout.data_padding)) {
        return false;
    }
    return sink_layout.get_shape() == ov::Shape{1, static_cast<size_t>(q_heads_num), 1, 1};
}

inline size_t get_key_cache_id(const cldnn::scaled_dot_product_attention& desc) {
    size_t key_cache_id = desc.input_size();

    if (!desc.is_kv_compressed) {
        return -1;
    }

    if (desc.indirect_axis != -1) {
        key_cache_id -= 1;  // beam_table
    }
    if (desc.get_compression_zp_inputs_num() > 0) {
        key_cache_id -= 4;
    } else {
        key_cache_id -= 2;  // Scales
    }

    return key_cache_id;
}

inline size_t get_value_cache_id(const cldnn::scaled_dot_product_attention& desc) {
    size_t value_cache_id = desc.input_size();

    if (!desc.is_kv_compressed) {
        return -1;
    }

    if (desc.indirect_axis != -1) {
        value_cache_id -= 1;  // beam_table
    }
    if (desc.get_compression_zp_inputs_num() > 0) {
        value_cache_id -= 3;  // Scales and zp
    } else {
        value_cache_id -= 1;  // Scales
    }

    return value_cache_id;
}

inline std::vector<int64_t> extend_order_in_num_heads_dim(const std::vector<int64_t>& order, size_t rank = 4) {
    if (order.size() == rank) {
        return order;
    }

    std::vector<int64_t> extended_order(rank, 0);
    const size_t num_heads_dim = 1;
    // For 3D dimension, extend it to 4D by adding 1 for num_heads_dim
    for (size_t i = 0, j = 0; i < rank; ++i) {
        if (i == num_heads_dim) {
            extended_order[num_heads_dim] = 1;
        } else {
            extended_order[i] = (static_cast<size_t>(order[j]) < num_heads_dim) ? order[j] : order[j] + 1;
            j++;
        }
    }
    return extended_order;
}

inline int64_t get_batch_size(const cldnn::layout& qkv, const std::vector<int64_t>& order) {
    const auto& dim = qkv.get_partial_shape()[order[0]];
    if (dim.is_dynamic()) {
        return -1;
    }
    return dim.get_length();
}

// Output batch of Q/K/V (numpy broadcast). Static batches are always checked. Returns -1 if any batch is dynamic.
inline int64_t get_broadcast_batch(int64_t q_batch, int64_t k_batch, int64_t v_batch) {
    bool has_dynamic = false;
    int64_t out_batch = 1;
    for (const auto batch : {q_batch, k_batch, v_batch}) {
        if (batch == -1) {
            has_dynamic = true;
            continue;
        }
        OPENVINO_ASSERT(batch == 1 || out_batch == 1 || batch == out_batch,
                        "SDPA: Q/K/V batch sizes cannot be broadcast: ",
                        q_batch,
                        ", ",
                        k_batch,
                        ", ",
                        v_batch);
        out_batch = std::max(out_batch, batch);
    }
    return has_dynamic ? -1 : out_batch;
}

inline int64_t get_num_heads(const cldnn::layout& qkv, const std::vector<int64_t>& order) {
    // 4D - BHLS
    // 3D - BLS and H=1
    const auto order_rank = order.size();
    if (order_rank == 3) {
        return 1;
    }
    const auto& dim = qkv.get_partial_shape()[order[order_rank - 3]];
    if (dim.is_dynamic()) {
        return -1;
    }
    return dim.get_length();
}

inline int64_t get_head_size(const cldnn::layout& qkv, const std::vector<int64_t>& order) {
    const auto order_rank = order.size();
    const auto& dim = qkv.get_partial_shape()[order[order_rank - 1]];
    if (dim.is_dynamic()) {
        return -1;
    }
    return dim.get_length();
}

inline int64_t get_seq_length(const cldnn::layout& qkv, const std::vector<int64_t>& order) {
    const auto order_rank = order.size();
    const auto& dim = qkv.get_partial_shape()[order[order_rank - 2]];
    if (dim.is_dynamic()) {
        return -1;
    }
    return dim.get_length();
}

inline ChannelName get_transposed_channel(ChannelName c, const std::vector<int64_t>& order) {
    if (order.size() == 4) {
        constexpr std::array channels_order = {ChannelName::BATCH, ChannelName::FEATURE, ChannelName::Y, ChannelName::X};
        for (size_t i = 0; i < channels_order.size(); i++) {
            if (channels_order.at(i) == c) {
                size_t target_channel = i;
                auto transposed_channel = static_cast<size_t>(order[target_channel]);
                return channels_order.at(transposed_channel);
            }
        }
    } else if (order.size() == 3) {
        constexpr std::array channels_order = {ChannelName::BATCH, ChannelName::FEATURE, ChannelName::Y};
        for (size_t i = 0; i < channels_order.size(); i++) {
            if (channels_order.at(i) == c) {
                size_t target_channel = i;
                auto transposed_channel = static_cast<size_t>(order[target_channel]);
                return channels_order.at(transposed_channel);
            }
        }
    }
    return ChannelName::UNKNOWN;
}

// Number of query rows, -1 if dynamic
inline int64_t get_target_seq_len(const RuntimeParams& params) {
    auto desc = params.typed_desc<cldnn::scaled_dot_product_attention>();
    const auto target_seq_len = extract_dim(get_transposed_channel(ChannelName::Y, desc->input_q_transpose_order), params.input_layouts[0]);
    return target_seq_len.is_static() ? target_seq_len.get_length() : -1;
}

inline bool unaligned_head_size(const RuntimeParams& params) {
    auto desc = params.typed_desc<cldnn::scaled_dot_product_attention>();
    constexpr size_t subgroup_size = 16;
    const auto k_head_size = get_head_size(params.get_input_layout(1), desc->input_k_transpose_order);
    const auto v_head_size = get_head_size(params.get_input_layout(2), desc->input_v_transpose_order);
    return (k_head_size % subgroup_size != 0) || (v_head_size % subgroup_size != 0);
}

}  // namespace ov::intel_gpu::ocl
