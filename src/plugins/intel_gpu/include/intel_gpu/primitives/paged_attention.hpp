// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "primitive.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/device_info.hpp"

#include <vector>

namespace cldnn {

struct paged_attention : public primitive_base<paged_attention> {
    CLDNN_DECLARE_PRIMITIVE(paged_attention)

    enum PagedAttentionInputIdx {
        QUERY = 0,
        KEY = 1,
        VALUE = 2,
        KEY_CACHE = 3,
        VALUE_CACHE = 4,
        PAST_LENS = 5,
        SUBSEQUENCE_BEGINS = 6,
        BLOCK_INDICES = 7,
        BLOCK_INDICES_BEGINS = 8,
        SCALE = 9,
        SLIDING_WINDOW = 10,
        ALIBI = 11,
        MAX_CONTEXT_LEN = 12,
        SCORE_AGGREGATION = 13,
        ROTATED_BLOCK_INDICES = 14,
        ROTATION_DELTAS = 15,
        ROTATION_TRIG_LUT = 16,
        XATTENTION_THRESHOLD = 17,
        XATTENTION_BLOCK_SIZE = 18,
        XATTENTION_STRIDE = 19,
        SINKS = 20,
        ADAPTIVE_RKV_START_SIZE = 21,
        ADAPTIVE_RKV_EVICTABLE_SIZES = 22,
        ADAPTIVE_RKV_DIVERSITY_BLOCK_SET_INDICES = 23,
        ADAPTIVE_RKV_DIVERSITY_BLOCK_SET_INDICES_BEGINS = 24,
        TOKEN_TYPE_IDS = 25,
        QQ_BIAS = 26,
        QQ_BIAS_BEGINS = 27,
        // Optional, only present when the op was constructed with 29 inputs (split_kv_cache_design-3.md):
        // the global i32 chunk table shared by all layers; absent (28 inputs) means key_cache/value_cache are
        // a single contiguous allocation.
        KV_CHUNK_TABLE = 28
    };

    static constexpr size_t block_size = 16;
    static constexpr size_t block_size_xattn = 256;

    static size_t get_block_size(bool has_xattention) {
        return has_xattention ? block_size_xattn : block_size;
    }

    size_t get_block_size() const {
        return get_block_size(has_xattention);
    }

    // Device predicates of the sdpa_ocl kernels; the stage x device table is in docs/sdpa_ocl.md, "Where it runs".

    // The sdpa_ocl lane (plain SDPA, PA PREFILL/MIXED). immad is needed: the xe_hpg arch also covers MTL (no XMX).
    static bool sdpa_ocl_selected(const device_info& info) {
#ifdef ENABLE_ONEDNN_FOR_GPU
        return info.supports_immad && info.arch >= gpu_arch::xe_hpg;
#else
        (void)info;
        return false;
#endif
    }

    // Rank-3 plain SDPA (Q/K/V [B, L, E]) on the sdpa_ocl lane for xe_hpc and Xe2+ (docs/sdpa_ocl.md, "Rank-3 plain SDPA"). On xe_hpg
    // a rank-3 op stays on sdpa_opt and a static one is still decomposed on XMX devices (should_decompose_sdpa_for_memory_size()).
    static bool sdpa_ocl_plain_3d_ok(const device_info& info) {
        return sdpa_ocl_selected(info) && info.arch >= gpu_arch::xe_hpc;
    }

    // Rank-3 head sizes: a multiple of 8 in 64..256 (verified at 64, 72, 80, 88, 96, 104, 112, 120, 128 and 256).
    static bool sdpa_ocl_plain_3d_head_ok(int64_t head_size) {
        return head_size >= 64 && head_size <= 256 && head_size % 8 == 0;
    }

    // ARL-H (gfx 12.74) keeps sdpa_opt for a static one-query plain SDPA (upstream's rule, "Where it runs" in the docs).
    static bool sdpa_ocl_plain_single_token_ok(const device_info& info) {
        return info.gfx_ver.major != 12 || info.gfx_ver.minor != 74;
    }

    // sdpa_ocl_decode serves PA GENERATE: the lane without xe_hpg.
    static bool sdpa_ocl_decode_reader_available(const device_info& info) {
        return sdpa_ocl_selected(info) && info.arch != gpu_arch::xe_hpg;
    }

    paged_attention() : primitive_base("", {}) {}

    paged_attention(const primitive_id& id,
                    const std::vector<input_info>& inputs)
        : primitive_base(id, inputs) {
        OPENVINO_ASSERT((inputs.size() == 28 || inputs.size() == 29),
                        "[GPU] Unexpected inputs number for PagedAttention primitive: ",
                        inputs.size());
        has_chunk_table = inputs.size() == 29;
    }

    bool has_scores_output() const {
        return num_outputs >= 2;
    }

    size_t hash() const override {
        size_t seed = primitive::hash();
        seed = hash_combine(seed, k_head_size);
        seed = hash_combine(seed, v_head_size);
        seed = hash_combine(seed, heads_num);
        seed = hash_combine(seed, kv_heads_num);
        seed = hash_combine(seed, has_alibi);
        seed = hash_combine(seed, has_rotated_blocks);
        seed = hash_combine(seed, sliding_window);
        seed = hash_combine(seed, has_score_aggregation);
        seed = hash_combine(seed, has_xattention);
        seed = hash_combine(seed, has_sink_input);
        seed = hash_combine(seed, has_adaptive_rkv);
        seed = hash_combine(seed, has_token_type_ids);
        seed = hash_combine(seed, has_qq_bias);
        seed = hash_combine(seed, write_kv_cache);
        seed = hash_combine(seed, has_chunk_table);
        seed = hash_combine(seed, kv_cache_layer_index);
        if (scale_val.has_value()) {
            seed = hash_combine(seed, scale_val.value());
        }
        seed = hash_combine(seed, is_key_by_channel);

        return seed;
    }

    bool operator==(const primitive& rhs) const override {
        if (!compare_common_params(rhs)) {
            return false;
        }

        auto rhs_casted = downcast<const paged_attention>(rhs);

        return k_head_size == rhs_casted.k_head_size && v_head_size == rhs_casted.v_head_size && heads_num == rhs_casted.heads_num &&
               kv_heads_num == rhs_casted.kv_heads_num && has_alibi == rhs_casted.has_alibi && has_rotated_blocks == rhs_casted.has_rotated_blocks &&
               sliding_window == rhs_casted.sliding_window && has_score_aggregation == rhs_casted.has_score_aggregation &&
               has_xattention == rhs_casted.has_xattention && has_sink_input == rhs_casted.has_sink_input && has_adaptive_rkv == rhs_casted.has_adaptive_rkv &&
               has_token_type_ids == rhs_casted.has_token_type_ids && has_qq_bias == rhs_casted.has_qq_bias && write_kv_cache == rhs_casted.write_kv_cache &&
               has_chunk_table == rhs_casted.has_chunk_table && kv_cache_layer_index == rhs_casted.kv_cache_layer_index &&
               scale_val.value_or(1.0F) == rhs_casted.scale_val.value_or(1.0F) && is_key_by_channel == rhs_casted.is_key_by_channel;
    }

    void save(BinaryOutputBuffer& ob) const override {
        primitive_base<paged_attention>::save(ob);
        ob << k_head_size;
        ob << v_head_size;
        ob << heads_num;
        ob << kv_heads_num;
        ob << has_alibi;
        ob << has_rotated_blocks;
        ob << sliding_window;
        ob << has_score_aggregation;
        ob << has_xattention;
        ob << has_sink_input;
        ob << has_adaptive_rkv;
        ob << has_token_type_ids;
        ob << has_qq_bias;
        ob << write_kv_cache;
        ob << has_chunk_table;
        ob << kv_cache_layer_index;

        if (scale_val.has_value()) {
            ob << true;
            ob << scale_val.value();
        } else {
            ob << false;
        }
        ob << is_key_by_channel;
    }

    void load(BinaryInputBuffer& ib) override {
        primitive_base<paged_attention>::load(ib);
        ib >> k_head_size;
        ib >> v_head_size;
        ib >> heads_num;
        ib >> kv_heads_num;
        ib >> has_alibi;
        ib >> has_rotated_blocks;
        ib >> sliding_window;
        ib >> has_score_aggregation;
        ib >> has_xattention;
        ib >> has_sink_input;
        ib >> has_adaptive_rkv;
        ib >> has_token_type_ids;
        ib >> has_qq_bias;
        ib >> write_kv_cache;
        ib >> has_chunk_table;
        ib >> kv_cache_layer_index;

        bool has_scale;
        ib >> has_scale;
        if (has_scale) {
            float scale = 1.0F;
            ib >> scale;
            scale_val = scale;
        } else {
            scale_val = std::optional<float>();
        }
        ib >> is_key_by_channel;
    }

    std::optional<float> scale_val;
    size_t k_head_size = 0;
    size_t v_head_size = 0;
    size_t heads_num = 0;
    size_t kv_heads_num = 0;
    size_t sliding_window = 0;
    bool has_alibi = false;
    bool has_rotated_blocks = false;
    bool has_score_aggregation = false;
    bool has_xattention = false;
    bool has_sink_input = false;
    bool has_adaptive_rkv = false;
    bool has_token_type_ids = false;
    bool is_key_by_channel = false;
    bool has_qq_bias = false;
    bool write_kv_cache = true;
    // Whether KV_CHUNK_TABLE is present: the KV cache is a set of independently allocated chunks addressed through
    // the global chunk table (see kv_chunk_table.hpp). KEY_CACHE/VALUE_CACHE then only carry dtype/block shape.
    bool has_chunk_table = false;
    // N of the `key_cache.N` parameter of this layer: selects the layer's K/V pointer region in the chunk table.
    int64_t kv_cache_layer_index = -1;
    bool is_chunked() const {
        return has_chunk_table;
    }
};
}  // namespace cldnn
