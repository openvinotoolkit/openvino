// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// PagedAttention for the MIXED stage with a few query tokens per subsequence (speculative decoding).
// A work-group processes one subsequence x one KV head x one partition. Each subgroup owns
// TOKENS_PER_SG query tokens x KV_HEADS_GROUP_SIZE heads = 8 rows (the DPAS M tile), so QK^T and P@V
// both run on DPAS with online softmax in registers. The dequantized K/V tile is shared through SLM.
// Partial results per partition are merged by paged_attention_opt.cl (SDPA_STAGE_1, MULTI_TOKENS_PROCESSING).

#include "include/batch_headers/common.cl"

#if HAS_SINK_INPUT || PAGED_ATTENTION_SCORES_OUTPUT
    #error "pa_small_q_opt.cl: sink input and scores output are not supported"
#endif

#if K_HEAD_SIZE != V_HEAD_SIZE || K_HEAD_SIZE % 32 != 0
    #error "pa_small_q_opt.cl: K and V head sizes must be equal and a multiple of 32"
#endif

#if SUBGROUP_SIZE != 16 || PAGED_ATTENTION_BLOCK_SIZE != 16
    #error "pa_small_q_opt.cl: SUBGROUP_SIZE and PAGED_ATTENTION_BLOCK_SIZE must be 16"
#endif

#ifndef SINGLE_TOKEN_DPAS
#if TOKENS_PER_SG * KV_HEADS_GROUP_SIZE != 8
    #error "pa_small_q_opt.cl: each subgroup must own exactly 8 query rows"
#endif
#endif

#if SEQ_LEN_PARTITION_SIZE % PAGED_ATTENTION_BLOCK_SIZE != 0
    #error "pa_small_q_opt.cl: SEQ_LEN_PARTITION_SIZE must be a multiple of PAGED_ATTENTION_BLOCK_SIZE"
#endif

#ifndef PA_DPAS_U4_HELPERS_DEFINED
#define PA_DPAS_U4_HELPERS_DEFINED
inline float pa_dpas_u4_to_float(uint x) {
    return as_float(0x4B000000u | (x & 0xFu)) - 8388608.0f;
}
#endif

#define HEAD_SIZE K_HEAD_SIZE
#define BLOCK PAGED_ATTENTION_BLOCK_SIZE
#define CHUNKS (HEAD_SIZE / SUBGROUP_SIZE)
#define ROWS 8

#if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
    #define K_BLOCK_ELEMS (PACKED_ADJUSTED_K_HEAD_SIZE * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE)
    #define V_BLOCK_ELEMS (PACKED_ADJUSTED_V_HEAD_SIZE * BLOCK)
#else
    #define K_BLOCK_ELEMS (ADJUSTED_K_HEAD_SIZE * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE)
    #define V_BLOCK_ELEMS (ADJUSTED_V_HEAD_SIZE * BLOCK)
#endif

#ifdef SINGLE_TOKEN_DPAS

#undef ROWS
#define ROWS DPAS_ROWS

#if DPAS_ROWS == 4
    #define DPAS_SHORT_VEC short4
    #define DPAS_HALF_VEC half4
    #define DPAS_FLOAT_VEC float4
    #define DPAS_INT_VEC int4
    #define DPAS_CONVERT_HALF convert_half4
    #define DPAS_AS_SHORT as_short4
    #define DPAS_VSTORE vstore4
#elif DPAS_ROWS == 8
    #define DPAS_SHORT_VEC short8
    #define DPAS_HALF_VEC half8
    #define DPAS_FLOAT_VEC float8
    #define DPAS_INT_VEC int8
    #define DPAS_CONVERT_HALF convert_half8
    #define DPAS_AS_SHORT as_short8
    #define DPAS_VSTORE vstore8
#else
    #error "pa_small_q_opt.cl: DPAS_ROWS must be 4 or 8"
#endif

#if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
inline void FUNC(unpack_u4x8_to_slm_strided)(uint w, half2 s_h2, half2 zp_h2, __local half* dst_base, uint stride) {
    const half2 u04 = (as_half2((w & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h) - zp_h2) * s_h2;
    const half2 u15 = (as_half2(((w >> 4u) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h) - zp_h2) * s_h2;
    const half2 u26 = (as_half2(((w >> 8u) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h) - zp_h2) * s_h2;
    const half2 u37 = (as_half2(((w >> 12u) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h) - zp_h2) * s_h2;
    dst_base[0u * stride] = u04.s0;
    dst_base[1u * stride] = u15.s0;
    dst_base[2u * stride] = u26.s0;
    dst_base[3u * stride] = u37.s0;
    dst_base[4u * stride] = u04.s1;
    dst_base[5u * stride] = u15.s1;
    dst_base[6u * stride] = u26.s1;
    dst_base[7u * stride] = u37.s1;
}

inline void FUNC(unpack_k_u4_col_to_slm)(uint3 col_u32, __local half* my_slm, uint c, uint sglid) {
    const half2 k_sz = as_half2(col_u32.s2);
    const half2 s_h2 = (half2)(k_sz.s0);
    const half2 zp_h2 = (half2)(k_sz.s1);
    FUNC_CALL(unpack_u4x8_to_slm_strided)(col_u32.s0, s_h2, zp_h2, my_slm + (c * BLOCK + 0u) * SUBGROUP_SIZE + sglid, SUBGROUP_SIZE);
    FUNC_CALL(unpack_u4x8_to_slm_strided)(col_u32.s1, s_h2, zp_h2, my_slm + (c * BLOCK + 8u) * SUBGROUP_SIZE + sglid, SUBGROUP_SIZE);
}

inline void FUNC(unpack_v_u4_vec_to_slm)(uint4 vp, half2 v_s_h2, half2 v_zp_h2, __local half* my_slm, uint vc, uint sglid) {
    const uint c0 = 2u * vc;
    const uint c1 = 2u * vc + 1u;
    FUNC_CALL(unpack_u4x8_to_slm_strided)(vp.s0, v_s_h2, v_zp_h2, my_slm + (c0 * SUBGROUP_SIZE + 0u) * BLOCK + sglid, BLOCK);
    FUNC_CALL(unpack_u4x8_to_slm_strided)(vp.s1, v_s_h2, v_zp_h2, my_slm + (c0 * SUBGROUP_SIZE + 8u) * BLOCK + sglid, BLOCK);
    FUNC_CALL(unpack_u4x8_to_slm_strided)(vp.s2, v_s_h2, v_zp_h2, my_slm + (c1 * SUBGROUP_SIZE + 0u) * BLOCK + sglid, BLOCK);
    FUNC_CALL(unpack_u4x8_to_slm_strided)(vp.s3, v_s_h2, v_zp_h2, my_slm + (c1 * SUBGROUP_SIZE + 8u) * BLOCK + sglid, BLOCK);
}
#endif

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
__attribute__((reqd_work_group_size(1, 1, DPAS_SGS_PER_WG * SUBGROUP_SIZE)))
KERNEL(pa_small_q_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* query,
    const __global INPUT1_TYPE* key_cache,
    const __global INPUT2_TYPE* value_cache,
    const __global INPUT3_TYPE* past_lens,
    const __global INPUT4_TYPE* block_indices,
    const __global INPUT5_TYPE* block_indices_begins,
#if HAS_SCALE_INPUT
    const __global SCALE_INPUT_TYPE* scale,
#endif
#if HAS_ALIBI
    const __global ALIBI_INPUT_TYPE* alibi_slopes,
#endif
    __global OUTPUT_TYPE* output,
    __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
    __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
    __global OUTPUT_TYPE* tmp_out,
    const int scalar_past_len,
    const uint scalar_query_offset,
    const uint scalar_query_stride
) {
    const uint sgid = get_sub_group_id();
    const uint sglid = get_sub_group_local_id();
    const uint seq_idx = get_group_id(0);
    const uint kv_group_tile = get_group_id(1);
    const uint partition_idx = get_group_id(2);
    const uint total_partitions_num = get_num_groups(2);

    const uint kv_head_idx = kv_group_tile / HEAD_TILES_PER_KV;
    const uint tile_in_group = kv_group_tile % HEAD_TILES_PER_KV;
    const uint head_begin = kv_head_idx * KV_HEADS_GROUP_SIZE + tile_in_group * ROWS;
    const uint valid_heads = min((uint)ROWS, (uint)KV_HEADS_GROUP_SIZE - tile_in_group * (uint)ROWS);

    const uint past_len = (scalar_past_len >= 0) ? (uint)scalar_past_len : (uint)past_lens[seq_idx];
    const uint seq_len = past_len + 1u;
    const uint block_table_begin = (uint)block_indices_begins[seq_idx];

#if SWA_BLOCK_SKIP_ENABLED
    const uint swa_start_block = (seq_len > SLIDING_WINDOW_SIZE) ? ((seq_len - SLIDING_WINDOW_SIZE) / BLOCK) : 0u;
    const uint swa_start_token = swa_start_block * BLOCK;
    const uint effective_seq_len = seq_len - swa_start_token;
#else
    const uint swa_start_token = 0u;
    const uint effective_seq_len = seq_len;
#endif

    if (partition_idx * SEQ_LEN_PARTITION_SIZE >= effective_seq_len)
        return;

    const uint tile_start = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE;
    const uint partition_tokens = min(effective_seq_len - partition_idx * SEQ_LEN_PARTITION_SIZE, (uint)SEQ_LEN_PARTITION_SIZE);
    const uint tile_count = CEIL_DIV(partition_tokens, BLOCK);
#if SLIDING_WINDOW_SIZE != 0
    const uint key_begin = (seq_len > SLIDING_WINDOW_SIZE) ? (seq_len - SLIDING_WINDOW_SIZE) : 0u;
#endif

#ifdef SCALE_VAL
    const float scale_val = SCALE_VAL;
#else
    const float scale_val = convert_float(scale[0]);
#endif

#if HAS_ALIBI
    float alibi_m[ROWS];
    unroll_for (uint m = 0; m < ROWS; m++) {
        alibi_m[m] = (m < valid_heads) ? convert_float(alibi_slopes[head_begin + m]) : 0.0f;
    }
#endif

    __local half kv_slm[DPAS_SGS_PER_WG * BLOCK * HEAD_SIZE] __attribute__((aligned(64)));
#if (DPAS_ROWS * DPAS_SGS_PER_WG * HEAD_SIZE + 2 * DPAS_SGS_PER_WG * DPAS_ROWS) * 2 <= DPAS_SGS_PER_WG * BLOCK * HEAD_SIZE
    __local float* merge_max = (__local float*)kv_slm + DPAS_ROWS * DPAS_SGS_PER_WG * HEAD_SIZE;
    __local float* merge_sum = merge_max + DPAS_SGS_PER_WG * DPAS_ROWS;
#else
    __local float merge_max_buf[DPAS_SGS_PER_WG * ROWS];
    __local float merge_sum_buf[DPAS_SGS_PER_WG * ROWS];
    __local float* merge_max = merge_max_buf;
    __local float* merge_sum = merge_sum_buf;
#endif
    __local half* my_slm = kv_slm + sgid * (BLOCK * HEAD_SIZE);

    const uint q_seq_base = scalar_query_offset + seq_idx * scalar_query_stride;
    DPAS_SHORT_VEC q_cache[CHUNKS];
    unroll_for (uint c = 0; c < CHUNKS; c++) {
        DPAS_HALF_VEC q;
        unroll_for (uint m = 0; m < ROWS; m++) {
            q[m] = (m < valid_heads)
                       ? query[q_seq_base + (head_begin + m) * HEAD_SIZE + c * SUBGROUP_SIZE + sglid]
                       : 0.0h;
        }
        q_cache[c] = DPAS_AS_SHORT(q);
    }

    DPAS_FLOAT_VEC acc[CHUNKS];
    unroll_for (uint c = 0; c < CHUNKS; c++) {
        acc[c] = (DPAS_FLOAT_VEC)(0.0f);
    }
    DPAS_FLOAT_VEC row_max = (DPAS_FLOAT_VEC)(-INFINITY);
    DPAS_FLOAT_VEC row_sum = (DPAS_FLOAT_VEC)(0.0f);

    uint physical_block = (sgid < tile_count)
                              ? (uint)block_indices[block_table_begin + (tile_start + sgid * BLOCK) / BLOCK]
                              : 0u;

    for (uint tile = sgid; tile < tile_count; tile += DPAS_SGS_PER_WG) {
        if (tile > sgid) {
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        }

        const uint key_start = tile_start + tile * BLOCK;
        const uint valid_tokens = min((uint)BLOCK, seq_len - key_start);
        const bool v_tok_valid = (sglid < valid_tokens);
        const uint v_tok_clamped = min(sglid, valid_tokens > 0u ? valid_tokens - 1u : 0u);
        const ulong kv_blk_idx = (ulong)physical_block * KV_HEADS_NUM + kv_head_idx;
        const __global INPUT1_TYPE* key_block = key_cache + kv_blk_idx * K_BLOCK_ELEMS;
        const __global INPUT2_TYPE* value_block = value_cache + kv_blk_idx * V_BLOCK_ELEMS;
        if (tile + DPAS_SGS_PER_WG < tile_count) {
            physical_block = (uint)block_indices[block_table_begin + (key_start + DPAS_SGS_PER_WG * BLOCK) / BLOCK];
        }

#if IS_KV_COMPRESSED && IS_INT4_COMPRESSED && defined(IS_KEY_BY_CHANNEL)
        {
            const __global uint* k_u32_base = (const __global uint*)key_block;
            uint3 k_raw[CHUNKS];
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                k_raw[c] = vload3(c * SUBGROUP_SIZE + sglid, k_u32_base);
            }
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                FUNC_CALL(unpack_k_u4_col_to_slm)(k_raw[c], my_slm, c, sglid);
            }
        }
        const __global uchar* v_row = (const __global uchar*)value_block + v_tok_clamped * PACKED_ADJUSTED_V_HEAD_SIZE;
        uint4 v_raw[CHUNKS / 2];
        unroll_for (uint vc = 0; vc < CHUNKS / 2; vc++) {
            v_raw[vc] = vload4(vc, (const __global uint*)v_row);
        }
        const uint v_sz_raw = *(const __global uint*)(v_row + PACKED_V_HEAD_SIZE);
#elif !IS_KV_COMPRESSED
        const bool k_tok_valid = sglid < valid_tokens;
        const uint k_tok_clamped = min(sglid, valid_tokens > 0u ? valid_tokens - 1u : 0u);
        unroll_for (uint c = 0; c < CHUNKS; c++) {
            unroll_for (uint d_local = 0; d_local < SUBGROUP_SIZE; d_local++) {
                const half kv = k_tok_valid ? key_block[(c * SUBGROUP_SIZE + d_local) * BLOCK + k_tok_clamped] : 0.0h;
                my_slm[(c * BLOCK + sglid) * SUBGROUP_SIZE + d_local] = kv;
            }
        }
#elif IS_INT4_COMPRESSED
        const uint k_tok_clamped = min(sglid, valid_tokens > 0u ? valid_tokens - 1u : 0u);
        const __global uchar* key_bytes = (const __global uchar*)key_block;
        const __global INPUT0_TYPE* k_comp = (const __global INPUT0_TYPE*)(key_bytes + PACKED_K_HEAD_SIZE * BLOCK);
        const float k_tok_s = (sglid < valid_tokens) ? convert_float(k_comp[k_tok_clamped]) : 0.0f;
        const float k_tok_zp = (sglid < valid_tokens) ? convert_float(k_comp[BLOCK + k_tok_clamped]) : 0.0f;
        const float k_tok_bias = -k_tok_zp * k_tok_s;
        unroll_for (uint kc = 0; kc < CHUNKS / 2; kc++) {
            const uint4 kw = vload4(kc * SUBGROUP_SIZE + sglid, (const __global uint*)key_bytes);
            const uint kw_arr[4] = {kw.s0, kw.s1, kw.s2, kw.s3};
            const uint c_out = 2u * kc + (sglid >> 3);
            const uint d_pair = (sglid & 7u) * 2u;
            unroll_for (uint w_idx = 0; w_idx < 4; w_idx++) {
                unroll_for (uint b = 0; b < 4; b++) {
                    const uint t = w_idx * 4u + b;
                    const float lo_f = pa_dpas_u4_to_float(kw_arr[w_idx] >> (b * 8u));
                    const float hi_f = pa_dpas_u4_to_float(kw_arr[w_idx] >> (b * 8u + 4u));
                    const float s_t = sub_group_broadcast(k_tok_s, t);
                    const float bias_t = sub_group_broadcast(k_tok_bias, t);
                    const half2 pair_val = (half2)(convert_half(mad(lo_f, s_t, bias_t)),
                                                   convert_half(mad(hi_f, s_t, bias_t)));
                    vstore2(pair_val, 0, my_slm + (c_out * BLOCK + t) * SUBGROUP_SIZE + d_pair);
                }
            }
        }
#elif defined(IS_KEY_BY_CHANNEL)
        const __global char* key_bytes = (const __global char*)key_block;
        unroll_for (uint c = 0; c < CHUNKS; c++) {
            const uint d = c * SUBGROUP_SIZE + sglid;
            const __global char* row = key_bytes + d * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
            const half2 k_sz = as_half2(*(const __global uint*)(row + BLOCK));
            const float s_f = convert_float(k_sz.s0);
            const float bias_f = -convert_float(k_sz.s1) * s_f;
            char k_arr[BLOCK];
            vstore16(as_char16(vload4(0, (const __global int*)row)), 0, k_arr);
            unroll_for (uint t = 0; t < BLOCK; t++) {
                my_slm[(c * BLOCK + t) * SUBGROUP_SIZE + sglid] = convert_half(mad((float)k_arr[t], s_f, bias_f));
            }
        }
#else
        const uint k_tok_clamped = min(sglid, valid_tokens > 0u ? valid_tokens - 1u : 0u);
        const __global char* key_bytes = (const __global char*)key_block;
        const __global INPUT0_TYPE* k_comp = (const __global INPUT0_TYPE*)(key_bytes + HEAD_SIZE * BLOCK);
        const float k_tok_s = (sglid < valid_tokens) ? convert_float(k_comp[k_tok_clamped]) : 0.0f;
        const float k_tok_zp = (sglid < valid_tokens) ? convert_float(k_comp[BLOCK + k_tok_clamped]) : 0.0f;
        const float k_tok_bias = -k_tok_zp * k_tok_s;
        unroll_for (uint c = 0; c < CHUNKS; c++) {
            unroll_for (uint d_local = 0; d_local < SUBGROUP_SIZE; d_local++) {
                const char kv = key_bytes[(c * SUBGROUP_SIZE + d_local) * BLOCK + k_tok_clamped];
                my_slm[(c * BLOCK + sglid) * SUBGROUP_SIZE + d_local] = convert_half(mad((float)kv, k_tok_s, k_tok_bias));
            }
        }
#endif

        sub_group_barrier(CLK_LOCAL_MEM_FENCE);

        DPAS_FLOAT_VEC s = (DPAS_FLOAT_VEC)(0.0f);
        unroll_for (uint c = 0; c < CHUNKS; c += 2) {
            const int8 k0 = vload8(c * BLOCK + sglid, (const __local int*)my_slm);
            s = intel_sub_group_f16_f16_matrix_mad_k16(q_cache[c], k0, s);
            const int8 k1 = vload8((c + 1u) * BLOCK + sglid, (const __local int*)my_slm);
            s = intel_sub_group_f16_f16_matrix_mad_k16(q_cache[c + 1u], k1, s);
        }
        s *= (DPAS_FLOAT_VEC)(scale_val);

        const uint key_pos = key_start + sglid;
        bool key_valid = key_pos < seq_len;
#if SLIDING_WINDOW_SIZE != 0
        key_valid = key_valid && (key_pos >= key_begin);
#endif
#if HAS_ALIBI
        const float rel_pos = (float)((int)key_pos - (int)past_len);
    #if DPAS_ROWS == 4
        const float4 alibi_vec = (float4)(alibi_m[0], alibi_m[1], alibi_m[2], alibi_m[3]);
    #else
        const float8 alibi_vec = (float8)(alibi_m[0], alibi_m[1], alibi_m[2], alibi_m[3],
                                          alibi_m[4], alibi_m[5], alibi_m[6], alibi_m[7]);
    #endif
        s = mad(alibi_vec, (DPAS_FLOAT_VEC)(rel_pos), s);
#endif
        const int key_mask = key_valid ? -1 : 0;
#if DPAS_ROWS == 4
        const int4 head_mask = (int4)(
            (0u < valid_heads) ? -1 : 0,
            (1u < valid_heads) ? -1 : 0,
            (2u < valid_heads) ? -1 : 0,
            (3u < valid_heads) ? -1 : 0);
#else
        const int8 head_mask = (int8)(
            (0u < valid_heads) ? -1 : 0,
            (1u < valid_heads) ? -1 : 0,
            (2u < valid_heads) ? -1 : 0,
            (3u < valid_heads) ? -1 : 0,
            (4u < valid_heads) ? -1 : 0,
            (5u < valid_heads) ? -1 : 0,
            (6u < valid_heads) ? -1 : 0,
            (7u < valid_heads) ? -1 : 0);
#endif
        s = select((DPAS_FLOAT_VEC)(-INFINITY), s, head_mask & (DPAS_INT_VEC)(key_mask));

#if DPAS_ROWS == 4
        const float4 tile_max = (float4)(
            sub_group_reduce_max(s.s0),
            sub_group_reduce_max(s.s1),
            sub_group_reduce_max(s.s2),
            sub_group_reduce_max(s.s3));
#else
        const float8 tile_max = (float8)(
            sub_group_reduce_max(s.s0),
            sub_group_reduce_max(s.s1),
            sub_group_reduce_max(s.s2),
            sub_group_reduce_max(s.s3),
            sub_group_reduce_max(s.s4),
            sub_group_reduce_max(s.s5),
            sub_group_reduce_max(s.s6),
            sub_group_reduce_max(s.s7));
#endif
        const DPAS_FLOAT_VEC new_max = fmax(row_max, tile_max);
        const bool rescale_needed = any(new_max != row_max);
        const DPAS_FLOAT_VEC old_scale = select(native_exp(row_max - new_max), (DPAS_FLOAT_VEC)(0.0f), isinf(row_max));
        const DPAS_FLOAT_VEC p = select(native_exp(s - new_max), (DPAS_FLOAT_VEC)(0.0f), isinf(new_max));
#if DPAS_ROWS == 4
        const float4 tile_sum = (float4)(
            sub_group_reduce_add(p.s0),
            sub_group_reduce_add(p.s1),
            sub_group_reduce_add(p.s2),
            sub_group_reduce_add(p.s3));
#else
        const float8 tile_sum = (float8)(
            sub_group_reduce_add(p.s0),
            sub_group_reduce_add(p.s1),
            sub_group_reduce_add(p.s2),
            sub_group_reduce_add(p.s3),
            sub_group_reduce_add(p.s4),
            sub_group_reduce_add(p.s5),
            sub_group_reduce_add(p.s6),
            sub_group_reduce_add(p.s7));
#endif
        row_sum = row_sum * old_scale + tile_sum;
        row_max = new_max;

        if (rescale_needed) {
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                acc[c] *= old_scale;
            }
        }
        const DPAS_SHORT_VEC p_half = DPAS_AS_SHORT(DPAS_CONVERT_HALF(p));

        sub_group_barrier(CLK_LOCAL_MEM_FENCE);

#if !IS_KV_COMPRESSED
        const __global INPUT2_TYPE* v_row = value_block + v_tok_clamped * HEAD_SIZE;
        unroll_for (uint c = 0; c < CHUNKS; c++) {
            half v_arr[SUBGROUP_SIZE];
            vstore16(vload16(c, v_row), 0, v_arr);
            unroll_for (uint d_local = 0; d_local < SUBGROUP_SIZE; d_local++) {
                my_slm[(c * SUBGROUP_SIZE + d_local) * BLOCK + sglid] = v_tok_valid ? v_arr[d_local] : 0.0h;
            }
        }
#elif IS_INT4_COMPRESSED && defined(IS_KEY_BY_CHANNEL)
        const uint v_sz_masked = v_tok_valid ? v_sz_raw : 0u;
        const half2 v_sz = as_half2(v_sz_masked);
        const half2 v_s_h2 = (half2)(v_sz.s0);
        const half2 v_zp_h2 = (half2)(v_sz.s1);
        unroll_for (uint vc = 0; vc < CHUNKS / 2; vc++) {
            FUNC_CALL(unpack_v_u4_vec_to_slm)(v_raw[vc], v_s_h2, v_zp_h2, my_slm, vc, sglid);
        }
#elif IS_INT4_COMPRESSED
        const __global uchar* v_row = (const __global uchar*)value_block + v_tok_clamped * PACKED_ADJUSTED_V_HEAD_SIZE;
        const uint v_sz_raw = *(const __global uint*)(v_row + PACKED_V_HEAD_SIZE);
        const uint v_sz_masked = v_tok_valid ? v_sz_raw : 0u;
        const half2 v_sz = as_half2(v_sz_masked);
        const half2 v_s_h2 = (half2)(v_sz.s0);
        const half2 v_zp_h2 = (half2)(v_sz.s1);
        unroll_for (uint vc = 0; vc < CHUNKS / 2; vc++) {
            const uint4 vp = vload4(vc, (const __global uint*)v_row);
            FUNC_CALL(unpack_v_u4_vec_to_slm)(vp, v_s_h2, v_zp_h2, my_slm, vc, sglid);
        }
#else
        const __global char* value_bytes = (const __global char*)value_block;
        const __global char* v_row = value_bytes + v_tok_clamped * HEAD_SIZE;
        const __global INPUT0_TYPE* v_comp = (const __global INPUT0_TYPE*)(value_bytes + HEAD_SIZE * BLOCK);
        const float v_s_f = v_tok_valid ? convert_float(v_comp[v_tok_clamped]) : 0.0f;
        const float v_zp_f = v_tok_valid ? convert_float(v_comp[BLOCK + v_tok_clamped]) : 0.0f;
        const float v_bias_f = -v_zp_f * v_s_f;
        unroll_for (uint c = 0; c < CHUNKS; c++) {
            char v_arr[SUBGROUP_SIZE];
            vstore16(as_char16(vload4(c, (const __global int*)v_row)), 0, v_arr);
            unroll_for (uint d_local = 0; d_local < SUBGROUP_SIZE; d_local++) {
                my_slm[(c * SUBGROUP_SIZE + d_local) * BLOCK + sglid] = convert_half(mad((float)v_arr[d_local], v_s_f, v_bias_f));
            }
        }
#endif

        sub_group_barrier(CLK_LOCAL_MEM_FENCE);

        unroll_for (uint c = 0; c < CHUNKS; c += 2) {
            const int8 v0 = vload8(c * SUBGROUP_SIZE + sglid, (const __local int*)my_slm);
            acc[c] = intel_sub_group_f16_f16_matrix_mad_k16(p_half, v0, acc[c]);
            const int8 v1 = vload8((c + 1u) * SUBGROUP_SIZE + sglid, (const __local int*)my_slm);
            acc[c + 1u] = intel_sub_group_f16_f16_matrix_mad_k16(p_half, v1, acc[c + 1u]);
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    if (sglid == 0) {
        DPAS_VSTORE(row_max, sgid, merge_max);
        DPAS_VSTORE(row_sum, sgid, merge_sum);
    }

    __local float* acc_slm = (__local float*)kv_slm;
    unroll_for (uint m = 0; m < ROWS; m++) {
        if (m < valid_heads) {
            const uint base = (m * DPAS_SGS_PER_WG + sgid) * HEAD_SIZE + sglid;
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                acc_slm[base + c * SUBGROUP_SIZE] = acc[c][m];
            }
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint m = sgid; m < valid_heads; m += DPAS_SGS_PER_WG) {
        float g_max = -INFINITY;
        unroll_for (uint s = 0; s < DPAS_SGS_PER_WG; s++) {
            g_max = fmax(g_max, merge_max[s * ROWS + m]);
        }

        float g_sum = 0.0f;
        float merged_acc[CHUNKS];
        unroll_for (uint c = 0; c < CHUNKS; c++) {
            merged_acc[c] = 0.0f;
        }

        unroll_for (uint s = 0; s < DPAS_SGS_PER_WG; s++) {
            const float s_max = merge_max[s * ROWS + m];
            const float s_sum = merge_sum[s * ROWS + m];
            const float scale_s = isinf(s_max) ? 0.0f : native_exp(s_max - g_max);
            g_sum += s_sum * scale_s;
            const uint base = (m * DPAS_SGS_PER_WG + s) * HEAD_SIZE + sglid;
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                merged_acc[c] = mad(acc_slm[base + c * SUBGROUP_SIZE], scale_s, merged_acc[c]);
            }
        }

        const float inv_denom = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        const uint head = head_begin + m;

        if (effective_seq_len > SEQ_LEN_PARTITION_SIZE && total_partitions_num > 1) {
            if (sglid == 0) {
                const uint exp_sums_offset = seq_idx * HEADS_NUM * total_partitions_num + head * total_partitions_num + partition_idx;
                exp_sums[exp_sums_offset] = g_sum;
                max_logits[exp_sums_offset] = isinf(g_max) ? SOFTMAX_ACCUMULATOR_VAL_MIN : g_max;
            }
            const uint tmp_out_offset = seq_idx * (HEADS_NUM * V_HEAD_SIZE * total_partitions_num) +
                                        head * (V_HEAD_SIZE * total_partitions_num) +
                                        partition_idx * V_HEAD_SIZE;
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                tmp_out[tmp_out_offset + c * SUBGROUP_SIZE + sglid] = TO_OUTPUT_TYPE(merged_acc[c] * inv_denom);
            }
        } else if (partition_idx == 0) {
            const uint output_offset = seq_idx * (HEADS_NUM * V_HEAD_SIZE) + head * V_HEAD_SIZE;
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                output[output_offset + c * SUBGROUP_SIZE + sglid] = TO_OUTPUT_TYPE(merged_acc[c] * inv_denom);
            }
        }
    }
}

#undef DPAS_SHORT_VEC
#undef DPAS_HALF_VEC
#undef DPAS_FLOAT_VEC
#undef DPAS_INT_VEC
#undef DPAS_CONVERT_HALF
#undef DPAS_AS_SHORT
#undef DPAS_VSTORE
#undef ROWS
#define ROWS 8

#else  // !defined(SINGLE_TOKEN_DPAS)

#define QUERY_ROW_STRIDE (K_HEAD_SIZE * HEADS_NUM + INPUT0_PAD_BEFORE_FEATURE_NUM + INPUT0_PAD_AFTER_FEATURE_NUM)

#if HAS_TOKEN_TYPE_IDS
// An empty token_type_ids input (runtime size 0) disables the bidirectional masking.
#define TT_PRESENT (TOKEN_TYPE_IDS_BATCH_NUM > 0)

// Run of type-1 tokens containing query token `token_off` of the subsequence, as [begin, end) offsets in the subsequence.
// Subsequences have at most a few tokens on this path, so a serial scan is enough.
inline uint FUNC(type1_run_begin)(const __global TOKEN_TYPE_IDS_TYPE* token_type_ids, uint query_begin, uint token_off) {
    uint begin = token_off;
    while (begin > 0 && token_type_ids[query_begin + begin - 1] == 1)
        begin--;
    return begin;
}

inline uint FUNC(type1_run_end)(const __global TOKEN_TYPE_IDS_TYPE* token_type_ids, uint query_begin, uint query_count, uint token_off) {
    uint end = token_off + 1;
    while (end < query_count && token_type_ids[query_begin + end] == 1)
        end++;
    return end;
}
#endif

// Writes the K tile transposed to [token][head_dim] so each lane (key token) reads a contiguous DPAS B operand
inline void FUNC(dequant_key)(const __global INPUT1_TYPE* key_block, __local half* dst, uint lid, uint local_size) {
#if !IS_KV_COMPRESSED
    for (uint d = lid; d < HEAD_SIZE; d += local_size) {
        unroll_for (uint t = 0; t < BLOCK; t++) {
            dst[t * HEAD_SIZE + d] = key_block[d * BLOCK + t];
        }
    }
#elif IS_INT4_COMPRESSED && defined(IS_KEY_BY_CHANNEL)
    const __global uchar* key_bytes = (const __global uchar*)key_block;
    for (uint d = lid; d < HEAD_SIZE; d += local_size) {
        const __global uchar* row = key_bytes + d * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
        const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(row + PACKED_K_BLOCK_SIZE);
        const float comp_scale = convert_float(comp[0]);
        const float comp_zp = convert_float(comp[1]);
        const ulong packed = as_ulong(vload8(0, row));
        unroll_for (uint i = 0; i < PACKED_K_BLOCK_SIZE; i++) {
            const uint codes = (uint)((packed >> (i * 8)) & 0xfful);
            dst[(2 * i) * HEAD_SIZE + d] = convert_half(((float)(codes & 15u) - comp_zp) * comp_scale);
            dst[(2 * i + 1) * HEAD_SIZE + d] = convert_half(((float)(codes >> 4) - comp_zp) * comp_scale);
        }
    }
#elif IS_INT4_COMPRESSED
    const __global uchar* key_bytes = (const __global uchar*)key_block;
    const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(key_bytes + PACKED_K_HEAD_SIZE * BLOCK);
    for (uint packed_dim = lid; packed_dim < HEAD_SIZE / 2; packed_dim += local_size) {
        unroll_for (uint t = 0; t < BLOCK; t++) {
            const uint codes = key_bytes[packed_dim * BLOCK + t];
            const float comp_scale = convert_float(comp[t]);
            const float comp_zp = convert_float(comp[BLOCK + t]);
            dst[t * HEAD_SIZE + 2 * packed_dim] = convert_half(((float)(codes & 15u) - comp_zp) * comp_scale);
            dst[t * HEAD_SIZE + 2 * packed_dim + 1] = convert_half(((float)(codes >> 4) - comp_zp) * comp_scale);
        }
    }
#elif defined(IS_KEY_BY_CHANNEL)
    const __global char* key_bytes = (const __global char*)key_block;
    for (uint d = lid; d < HEAD_SIZE; d += local_size) {
        const __global char* row = key_bytes + d * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
        const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(row + BLOCK);
        const float comp_scale = convert_float(comp[0]);
        const float comp_zp = convert_float(comp[1]);
        unroll_for (uint t = 0; t < BLOCK; t++) {
            dst[t * HEAD_SIZE + d] = convert_half(((float)row[t] - comp_zp) * comp_scale);
        }
    }
#else
    const __global char* key_bytes = (const __global char*)key_block;
    const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(key_bytes + HEAD_SIZE * BLOCK);
    for (uint d = lid; d < HEAD_SIZE; d += local_size) {
        unroll_for (uint t = 0; t < BLOCK; t++) {
            const float comp_scale = convert_float(comp[t]);
            const float comp_zp = convert_float(comp[BLOCK + t]);
            dst[t * HEAD_SIZE + d] = convert_half(((float)key_bytes[d * BLOCK + t] - comp_zp) * comp_scale);
        }
    }
#endif
}

// Writes the V tile transposed to [head_dim][token] so each lane (head dim) reads a contiguous DPAS B operand.
// Rows at or beyond valid_tokens are zeroed: they may hold uninitialized data (NaN/Inf) and P.V would compute 0 * NaN.
inline void FUNC(dequant_value)(const __global INPUT2_TYPE* value_block, __local half* dst, uint lid, uint local_size, uint valid_tokens) {
    for (uint slot = lid; slot < BLOCK * CHUNKS; slot += local_size) {
        const uint token = slot / CHUNKS;
        const uint dim_base = (slot % CHUNKS) * SUBGROUP_SIZE;
        if (token >= valid_tokens) {
            unroll_for (uint j = 0; j < SUBGROUP_SIZE; j++) {
                dst[(dim_base + j) * BLOCK + token] = 0;
            }
            continue;
        }
#if !IS_KV_COMPRESSED
        const __global INPUT2_TYPE* row = value_block + token * HEAD_SIZE;
        unroll_for (uint j = 0; j < SUBGROUP_SIZE; j++) {
            dst[(dim_base + j) * BLOCK + token] = row[dim_base + j];
        }
#elif IS_INT4_COMPRESSED
        const __global uchar* row = (const __global uchar*)value_block + token * PACKED_ADJUSTED_V_HEAD_SIZE;
        const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(row + PACKED_V_HEAD_SIZE);
        const float comp_scale = convert_float(comp[0]);
        const float comp_zp = convert_float(comp[1]);
        const ulong packed = as_ulong(vload8(0, row + dim_base / 2));
        unroll_for (uint i = 0; i < SUBGROUP_SIZE / 2; i++) {
            const uint codes = (uint)((packed >> (i * 8)) & 0xfful);
            const uint dim = dim_base + 2 * i;
            dst[dim * BLOCK + token] = convert_half(((float)(codes & 15u) - comp_zp) * comp_scale);
            dst[(dim + 1) * BLOCK + token] = convert_half(((float)(codes >> 4) - comp_zp) * comp_scale);
        }
#else
        const __global char* value_bytes = (const __global char*)value_block;
        const __global char* row = value_bytes + token * HEAD_SIZE;
        const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(value_bytes + HEAD_SIZE * BLOCK);
        const float comp_scale = convert_float(comp[token]);
        const float comp_zp = convert_float(comp[BLOCK + token]);
        unroll_for (uint j = 0; j < SUBGROUP_SIZE; j++) {
            dst[(dim_base + j) * BLOCK + token] = convert_half(((float)row[dim_base + j] - comp_zp) * comp_scale);
        }
#endif
    }
}

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(pa_small_q_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* query,
    const __global INPUT1_TYPE* key_cache,
    const __global INPUT2_TYPE* value_cache,
    const __global INPUT3_TYPE* past_lens,
    const __global INPUT4_TYPE* block_indices,
    const __global INPUT5_TYPE* block_indices_begins,
    const __global INPUT6_TYPE* subsequence_begins,
#if HAS_SCALE_INPUT
    const __global SCALE_INPUT_TYPE* scale,
#endif
#if HAS_ALIBI
    const __global ALIBI_INPUT_TYPE* alibi_slopes,
#endif
#if HAS_QQ_BIAS
    const __global QQ_BIAS_DATA_T* qq_bias,
    const __global QQ_BIAS_BEGINS_DATA_T* qq_bias_begins,
#endif
#if HAS_TOKEN_TYPE_IDS
    const __global TOKEN_TYPE_IDS_TYPE* token_type_ids,
#endif
    __global OUTPUT_TYPE* output,
    __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
    __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
    __global OUTPUT_TYPE* tmp_out,
    __global const int* gws_subseq_mapping
) {
    // query: [total_tokens, HEADS_NUM * K_HEAD_SIZE]
    // output: [total_tokens, HEADS_NUM * V_HEAD_SIZE]
    // exp_sums / max_logits: [total_tokens, HEADS_NUM, total_partitions_num]
    // tmp_out: [total_tokens, HEADS_NUM, total_partitions_num, V_HEAD_SIZE]
    const uint lid = get_local_id(2);
    const uint local_size = get_local_size(2);
    const uint sgid = get_sub_group_id();
    const uint sglid = get_sub_group_local_id();
    const uint subsequence_idx = get_group_id(0);
    const uint kv_head_idx = get_group_id(1);
    const uint partition_idx = get_group_id(2);
    const uint total_partitions_num = get_num_groups(2);

    const uint query_begin = subsequence_begins[subsequence_idx];
    const uint query_count = subsequence_begins[subsequence_idx + 1] - query_begin;
    if (query_count == 0)
        return;

    const uint past_len = past_lens[subsequence_idx];
    const uint context_len = past_len + query_count;
    const uint block_table_begin = block_indices_begins[subsequence_idx];
    const uint head_begin = kv_head_idx * KV_HEADS_GROUP_SIZE;
#if SWA_BLOCK_SKIP_ENABLED
    // Partitions start at the first block of the first query token's window, as in paged_attention_opt.cl, whose
    // finalization stage merges them. Later rows' windows and type-1 runs (at or after past_len) never start earlier.
    const uint first_query_len = past_len + 1;
    const uint swa_start_token = first_query_len > SLIDING_WINDOW_SIZE ? (first_query_len - SLIDING_WINDOW_SIZE) / BLOCK * BLOCK : 0;
#else
    const uint swa_start_token = 0;
#endif
    const uint partition_start = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE;

#ifdef SCALE_VAL
    const float scale_val = SCALE_VAL;
#else
    const float scale_val = convert_float(scale[0]);
#endif

#if HAS_QQ_BIAS
    const uint qq_bias_num = qq_bias_begins[subsequence_idx + 1] - qq_bias_begins[subsequence_idx];
    const uint qq_bias_spec_num = (uint)native_sqrt((float)qq_bias_num);
    const uint cumulated_qq_bias_num = qq_bias_begins[subsequence_idx];
#endif

#ifdef SINGLE_KV_SLM
    // K and V of a tile share one buffer: halves SLM per work-group at the cost of two extra barriers per tile
    __local half kv_slm[BLOCK * HEAD_SIZE] __attribute__((aligned(64)));
#else
    // Double-buffered so that dequantization of the next tile does not wait for readers of the current one
    __local half k_slm[2 * BLOCK * HEAD_SIZE] __attribute__((aligned(64)));
    __local half v_slm[2 * HEAD_SIZE * BLOCK] __attribute__((aligned(64)));
#endif

    // DPAS A operand: lane holds head dim (c * SUBGROUP_SIZE + sglid) of each row.
    // Rows beyond query_count clamp to the first token and are masked out below.
    short8 q_cache[CHUNKS];
    unroll_for (uint c = 0; c < CHUNKS; c++) {
        half8 q;
        unroll_for (uint m = 0; m < ROWS; m++) {
            const uint token_off = sgid * TOKENS_PER_SG + m / KV_HEADS_GROUP_SIZE;
            const uint token = query_begin + (token_off < query_count ? token_off : 0);
            const uint head = head_begin + m % KV_HEADS_GROUP_SIZE;
            q[m] = query[INPUT0_OFFSET + token * QUERY_ROW_STRIDE + head * HEAD_SIZE + c * SUBGROUP_SIZE + sglid];
        }
        q_cache[c] = as_short8(q);
    }

    float8 acc[CHUNKS];
    unroll_for (uint c = 0; c < CHUNKS; c++) {
        acc[c] = (float8)(0.0f);
    }
    float8 row_max = (float8)(-INFINITY);
    float8 row_sum = (float8)(0.0f);

    // Keys of each row: [key_begin, key_end). key_end is the causal length, or for a type-1 token the end of its run of
    // type-1 tokens (the same length the finalization stage uses). A sliding window moves key_begin up; for a type-1
    // token it stops at the run start, so the whole run stays visible.
    uint key_end[ROWS];
#if SLIDING_WINDOW_SIZE != 0
    uint key_begin[ROWS];
#endif
    unroll_for (uint m = 0; m < ROWS; m++) {
        const uint token_off = sgid * TOKENS_PER_SG + m / KV_HEADS_GROUP_SIZE;
        const uint causal_len = past_len + token_off + 1;
        key_end[m] = causal_len;
#if SLIDING_WINDOW_SIZE != 0
        key_begin[m] = causal_len > SLIDING_WINDOW_SIZE ? causal_len - SLIDING_WINDOW_SIZE : 0;
#endif
#if HAS_TOKEN_TYPE_IDS
        if (TT_PRESENT && token_off < query_count && token_type_ids[query_begin + token_off] == 1) {
            key_end[m] = past_len + FUNC_CALL(type1_run_end)(token_type_ids, query_begin, query_count, token_off);
    #if SLIDING_WINDOW_SIZE != 0
            key_begin[m] = min(key_begin[m], past_len + FUNC_CALL(type1_run_begin)(token_type_ids, query_begin, token_off));
    #endif
        }
#endif
    }

    const uint tile_start = partition_start;
    uint tile_count = 0;
    const uint partition_end = partition_start + SEQ_LEN_PARTITION_SIZE;
    if (tile_start < context_len && tile_start < partition_end) {
        const uint partition_remaining = partition_end - tile_start;
        tile_count = min((uint)(partition_remaining / BLOCK), (uint)CEIL_DIV(context_len - tile_start, BLOCK));
    }

    // Prefetch the next tile's block-table entry so its dependent global load overlaps this tile's
    // compute instead of stalling each iteration's dequant (matters most for long context / many tiles).
    uint physical_block = tile_count ? (uint)block_indices[block_table_begin + tile_start / BLOCK] : 0;

    for (uint tile = 0; tile < tile_count; tile++) {
        const uint key_start = tile_start + tile * BLOCK;
        const uint valid_tokens = min((uint)BLOCK, context_len - key_start);
        const __global INPUT1_TYPE* key_block = key_cache + physical_block * KV_HEADS_NUM * K_BLOCK_ELEMS + kv_head_idx * K_BLOCK_ELEMS;
        const __global INPUT2_TYPE* value_block = value_cache + physical_block * KV_HEADS_NUM * V_BLOCK_ELEMS + kv_head_idx * V_BLOCK_ELEMS;
        if (tile + 1 < tile_count)
            physical_block = (uint)block_indices[block_table_begin + (key_start + BLOCK) / BLOCK];
#ifdef SINGLE_KV_SLM
        __local half* k_cur = kv_slm;
        __local half* v_cur = kv_slm;
        // Previous tile's P.V reads must finish before K overwrites the buffer
        if (tile > 0)
            barrier(CLK_LOCAL_MEM_FENCE);
        FUNC_CALL(dequant_key)(key_block, k_cur, lid, local_size);
#else
        __local half* k_cur = k_slm + (tile & 1) * (BLOCK * HEAD_SIZE);
        __local half* v_cur = v_slm + (tile & 1) * (HEAD_SIZE * BLOCK);
        FUNC_CALL(dequant_key)(key_block, k_cur, lid, local_size);
        FUNC_CALL(dequant_value)(value_block, v_cur, lid, local_size, valid_tokens);
#endif
        barrier(CLK_LOCAL_MEM_FENCE);

        // S[8 rows, 16 key tokens] = Q . K^T. Interleave the SLM load with the MAD to overlap load latency.
        float8 s = (float8)(0.0f);
        for (uint c = 0; c < CHUNKS; c += 2) {
            const int8 k0 = vload8(sglid * CHUNKS + c, (const __local int*)k_cur);
            s = intel_sub_group_f16_f16_matrix_mad_k16(q_cache[c], k0, s);
            const int8 k1 = vload8(sglid * CHUNKS + c + 1, (const __local int*)k_cur);
            s = intel_sub_group_f16_f16_matrix_mad_k16(q_cache[c + 1], k1, s);
        }
        s *= (float8)(scale_val);

        // Lane owns key token key_pos; the key range differs per row
        const uint key_pos = key_start + sglid;
        int valid_mask_arr[ROWS];
#if HAS_ALIBI
        float alibi_add_arr[ROWS];
#endif
        unroll_for (uint m = 0; m < ROWS; m++) {
            const uint token_off = sgid * TOKENS_PER_SG + m / KV_HEADS_GROUP_SIZE;
            bool valid = token_off < query_count && key_pos < key_end[m];
#if SLIDING_WINDOW_SIZE != 0
            valid = valid && key_pos >= key_begin[m];
#endif
#if HAS_QQ_BIAS
            // Speculative tree mask between draft tokens of the same subsequence
            if (valid && qq_bias_num > 0 && key_pos >= past_len) {
                const uint spec_offset = key_pos - past_len;
                if (spec_offset < qq_bias_spec_num && qq_bias[cumulated_qq_bias_num + token_off * qq_bias_spec_num + spec_offset] == 0)
                    valid = false;
            }
#endif
            valid_mask_arr[m] = valid ? -1 : 0;
#if HAS_ALIBI
            // ALiBi uses the causal distance, also for type-1 tokens
            alibi_add_arr[m] = convert_float(alibi_slopes[head_begin + m % KV_HEADS_GROUP_SIZE]) * ((int)key_pos - (int)(past_len + token_off));
#endif
        }
#if HAS_ALIBI
        s += vload8(0, alibi_add_arr);
#endif
        s = select((float8)(-INFINITY), s, vload8(0, valid_mask_arr));

        // Online softmax; reductions are uniform across the subgroup
        const float8 tile_max = (float8)(
            sub_group_reduce_max(s.s0),
            sub_group_reduce_max(s.s1),
            sub_group_reduce_max(s.s2),
            sub_group_reduce_max(s.s3),
            sub_group_reduce_max(s.s4),
            sub_group_reduce_max(s.s5),
            sub_group_reduce_max(s.s6),
            sub_group_reduce_max(s.s7));
        const float8 new_max = fmax(row_max, tile_max);
        const bool rescale_needed = any(new_max != row_max);
        const float8 old_scale = select(native_exp(row_max - new_max), (float8)(0.0f), isinf(row_max));
        const float8 p = select(native_exp(s - new_max), (float8)(0.0f), isinf(new_max));

        const float8 tile_sum = (float8)(
            sub_group_reduce_add(p.s0),
            sub_group_reduce_add(p.s1),
            sub_group_reduce_add(p.s2),
            sub_group_reduce_add(p.s3),
            sub_group_reduce_add(p.s4),
            sub_group_reduce_add(p.s5),
            sub_group_reduce_add(p.s6),
            sub_group_reduce_add(p.s7));
        row_sum = row_sum * old_scale + tile_sum;
        row_max = new_max;

        if (rescale_needed) {
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                acc[c] *= old_scale;
            }
        }

#ifdef SINGLE_KV_SLM
        barrier(CLK_LOCAL_MEM_FENCE);
        FUNC_CALL(dequant_value)(value_block, v_cur, lid, local_size, valid_tokens);
        barrier(CLK_LOCAL_MEM_FENCE);
#endif

        // O[8 rows, head dims] += P . V; A operand lane == key token
        const short8 p_half = as_short8(convert_half8(p));
        for (uint c = 0; c < CHUNKS; c += 2) {
            const int8 v0 = vload8(c * SUBGROUP_SIZE + sglid, (const __local int*)v_cur);
            acc[c] = intel_sub_group_f16_f16_matrix_mad_k16(p_half, v0, acc[c]);
            const int8 v1 = vload8((c + 1) * SUBGROUP_SIZE + sglid, (const __local int*)v_cur);
            acc[c + 1] = intel_sub_group_f16_f16_matrix_mad_k16(p_half, v1, acc[c + 1]);
        }
        // Double buffer needs no trailing barrier: the next write to this buffer happens after the next tile's barrier,
        // which every subgroup reaches only after finishing this tile.
    }

    float max_arr[ROWS];
    float sum_arr[ROWS];
    vstore8(row_max, 0, max_arr);
    vstore8(row_sum, 0, sum_arr);

    unroll_for (uint m = 0; m < ROWS; m++) {
        const uint token_off = sgid * TOKENS_PER_SG + m / KV_HEADS_GROUP_SIZE;
        if (token_off >= query_count)
            continue;

        const uint token = query_begin + token_off;
        const uint head = head_begin + m % KV_HEADS_GROUP_SIZE;
        const float denom = sum_arr[m];
        const float inv_denom = denom > 0.0f ? 1.0f / denom : 0.0f;

        // The finalization stage skips tokens fitting into a single partition, so those are written to output directly
        if (key_end[m] - swa_start_token > SEQ_LEN_PARTITION_SIZE) {
            if (sglid == 0) {
                const uint exp_sums_offset = token * HEADS_NUM * total_partitions_num + head * total_partitions_num + partition_idx;
                exp_sums[exp_sums_offset] = denom;
                // Finite for fully masked partitions so finalization's exp(max - global_max) never sees -inf
                max_logits[exp_sums_offset] = isinf(max_arr[m]) ? SOFTMAX_ACCUMULATOR_VAL_MIN : max_arr[m];
            }
            const uint tmp_out_offset = token * (HEADS_NUM * V_HEAD_SIZE * total_partitions_num) +
                                        head * (V_HEAD_SIZE * total_partitions_num) +
                                        partition_idx * V_HEAD_SIZE;
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                tmp_out[tmp_out_offset + c * SUBGROUP_SIZE + sglid] = TO_OUTPUT_TYPE(acc[c][m] * inv_denom);
            }
        } else if (partition_idx == 0) {
            const uint output_offset = token * (HEADS_NUM * V_HEAD_SIZE) + head * V_HEAD_SIZE;
            unroll_for (uint c = 0; c < CHUNKS; c++) {
                output[output_offset + c * SUBGROUP_SIZE + sglid] = TO_OUTPUT_TYPE(acc[c][m] * inv_denom);
            }
        }
    }
}

#endif  // SINGLE_TOKEN_DPAS

#undef HEAD_SIZE
#undef BLOCK
#undef CHUNKS
#undef ROWS
#ifdef QUERY_ROW_STRIDE
#undef QUERY_ROW_STRIDE
#endif
#ifdef TT_PRESENT
#undef TT_PRESENT
#endif
#undef K_BLOCK_ELEMS
#undef V_BLOCK_ELEMS
