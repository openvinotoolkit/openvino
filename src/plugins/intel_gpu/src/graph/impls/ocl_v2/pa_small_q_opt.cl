// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// PagedAttention for the MIXED stage with a few query tokens per subsequence (speculative decoding).
// A work-group processes one subsequence x one KV head x one partition. Each subgroup owns
// TOKENS_PER_SG query tokens x KV_HEADS_GROUP_SIZE heads of the 8 rows of the DPAS M tile (all 8 when the group size
// divides 8, the rest are masked), so QK^T and P@V both run on DPAS with online softmax in registers.
// The dequantized K/V tile is shared through SLM.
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

#if TOKENS_PER_SG < 1 || TOKENS_PER_SG * KV_HEADS_GROUP_SIZE > 8
    #error "pa_small_q_opt.cl: each subgroup must own the rows of 1 to 8 / KV_HEADS_GROUP_SIZE whole query tokens"
#endif

#if SEQ_LEN_PARTITION_SIZE % PAGED_ATTENTION_BLOCK_SIZE != 0
    #error "pa_small_q_opt.cl: SEQ_LEN_PARTITION_SIZE must be a multiple of PAGED_ATTENTION_BLOCK_SIZE"
#endif

// The K pages (token-major, paged_attention.hpp; layouts in pa_kv_cache_update_ref.cl), by the quant mode:
//   BY_TOKEN    uncompressed and i8 BY_TOKEN: [BLOCK][HEAD_SIZE], the i8 per-token comp follows the data.
//   BY_CHANNEL  i8 and u4 BY_CHANNEL: [BLOCK][HEAD_SIZE] bytes (u4: [BLOCK][HEAD_SIZE / 2], channels 2b and 2b + 1 in
//               byte b), then one (scale, zp) pair per channel. The u4 cache's V page has split nibbles and trailing
//               per-token comp arrays.
#if IS_INT4_COMPRESSED && !defined(IS_KEY_BY_CHANNEL)
    #error "pa_small_q_opt.cl: an INT4 K cache is BY_CHANNEL only"
#endif

#define HEAD_SIZE K_HEAD_SIZE
#define BLOCK PAGED_ATTENTION_BLOCK_SIZE
#define CHUNKS (HEAD_SIZE / SUBGROUP_SIZE)
#define ROWS 8
// Rows from USED_ROWS on hold no query and are masked; the masking only compiles in when the group size does not divide 8
#define USED_ROWS (TOKENS_PER_SG * KV_HEADS_GROUP_SIZE)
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

#if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
    #define K_BLOCK_ELEMS (PACKED_ADJUSTED_K_HEAD_SIZE * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE)
    #define V_BLOCK_ELEMS (PACKED_ADJUSTED_V_HEAD_SIZE * BLOCK)
#else
    #define K_BLOCK_ELEMS (ADJUSTED_K_HEAD_SIZE * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE)
    #define V_BLOCK_ELEMS (ADJUSTED_V_HEAD_SIZE * BLOCK)
#endif

// Writes the K tile transposed to [token][head_dim] so each lane (key token) reads a contiguous DPAS B operand
inline void FUNC(dequant_key)(const __global INPUT1_TYPE* key_block, __local half* dst, uint lid, uint local_size) {
#ifndef IS_KEY_BY_CHANNEL
    // A page row already is a row of the tile, so a work-item converts 8 adjacent head dims of one token.
    for (uint i = lid; i < BLOCK * HEAD_SIZE / 8; i += local_size) {
        const uint t = i / (HEAD_SIZE / 8);
        const uint d0 = i % (HEAD_SIZE / 8) * 8;
    #if !IS_KV_COMPRESSED
        vstore8(convert_half8(vload8(0, key_block + t * HEAD_SIZE + d0)), 0, dst + t * HEAD_SIZE + d0);
    #else
        const __global char* key_bytes = (const __global char*)key_block;
        const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(key_bytes + HEAD_SIZE * BLOCK);
        const float comp_scale = convert_float(comp[t]);
        const float comp_zp = convert_float(comp[BLOCK + t]);
        const char8 codes = vload8(0, key_bytes + t * HEAD_SIZE + d0);
        half8 out;
        unroll_for (uint j = 0; j < 8; j++) {
            out[j] = convert_half(((float)codes[j] - comp_zp) * comp_scale);
        }
        vstore8(out, 0, dst + t * HEAD_SIZE + d0);
    #endif
    }
#else
    #if IS_INT4_COMPRESSED
    const __global uchar* key_bytes = (const __global uchar*)key_block;
    const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(key_bytes + HEAD_SIZE / 2 * BLOCK);
    #else
    const __global char* key_bytes = (const __global char*)key_block;
    const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(key_bytes + HEAD_SIZE * BLOCK);
    #endif
    #if HEAD_SIZE <= 128
    // With at most 4 items per work-item, an item is 8 adjacent channels of one token: one load for the codes and one for
    // the 8 (scale, zp) pairs, which are 16-byte aligned (8 / 16 x HEAD_SIZE bytes into a page of 12 / 20 x HEAD_SIZE).
    if (local_size >= HEAD_SIZE / 2) {
        const __global uint* comp_pairs = (const __global uint*)comp;
        for (uint i = lid; i < BLOCK * HEAD_SIZE / 8; i += local_size) {
            const uint t = i / (HEAD_SIZE / 8);
            const uint d0 = i % (HEAD_SIZE / 8) * 8;
            const half16 scale_zp = as_half16(vload8(0, comp_pairs + d0));
        #if IS_INT4_COMPRESSED
            const uint codes = *(const __global uint*)(key_bytes + t * (HEAD_SIZE / 2) + d0 / 2);
            float8 k;
            unroll_for (uint j = 0; j < 8; j++) {
                k[j] = (float)((codes >> (4 * j)) & 15u);
            }
        #else
            const float8 k = convert_float8(as_char8(vload2(0, (const __global uint*)(key_bytes + t * HEAD_SIZE + d0))));
        #endif
            half8 out;
            unroll_for (uint j = 0; j < 8; j++) {
                out[j] = convert_half((k[j] - convert_float(scale_zp[2 * j + 1])) * convert_float(scale_zp[2 * j]));
            }
            vstore8(out, 0, dst + t * HEAD_SIZE + d0);
        }
        return;
    }
    #endif
    // A work-item owns 4 adjacent channels for all tokens, so their (scale, zp) pairs are read once.
    for (uint d0 = lid * 4; d0 < HEAD_SIZE; d0 += local_size * 4) {
        float comp_scale[4];
        float comp_zp[4];
        unroll_for (uint j = 0; j < 4; j++) {
            comp_scale[j] = convert_float(comp[2 * (d0 + j)]);
            comp_zp[j] = convert_float(comp[2 * (d0 + j) + 1]);
        }
        unroll_for (uint t = 0; t < BLOCK; t++) {
    #if IS_INT4_COMPRESSED
            // channels 2b and 2b + 1 in byte b
            const uint codes = as_ushort(vload2(0, key_bytes + t * (HEAD_SIZE / 2) + d0 / 2));
            float4 k;
            unroll_for (uint j = 0; j < 4; j++) {
                k[j] = (float)((codes >> (4 * j)) & 15u);
            }
    #else
            const float4 k = convert_float4(vload4(0, key_bytes + t * HEAD_SIZE + d0));
    #endif
            half4 out;
            unroll_for (uint j = 0; j < 4; j++) {
                out[j] = convert_half((k[j] - comp_zp[j]) * comp_scale[j]);
            }
            vstore4(out, 0, dst + t * HEAD_SIZE + d0);
        }
    }
#endif
}

// Writes the V tile transposed to [head_dim][token] so each lane (head dim) reads a contiguous DPAS B operand.
// Rows at or beyond valid_tokens are zeroed: they may hold uninitialized data (NaN/Inf) and P.V would compute 0 * NaN.
inline void FUNC(dequant_value)(const __global INPUT2_TYPE* value_block, __local half* dst, uint lid, uint local_size, uint valid_tokens) {
#if IS_INT4_COMPRESSED && HEAD_SIZE <= 128
    // Rows of PACKED_V_HEAD_SIZE bytes, byte b holding head dims b (low nibble) and b + PACKED_V_HEAD_SIZE, then the
    // per-token scale and zp arrays: one 16-byte load feeds a chunk of each half.
    const __global uchar* value_bytes = (const __global uchar*)value_block;
    const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(value_bytes + PACKED_V_HEAD_SIZE * BLOCK);
    for (uint slot = lid; slot < BLOCK * (CHUNKS / 2); slot += local_size) {
        const uint token = slot / (CHUNKS / 2);
        const uint dim_base = (slot % (CHUNKS / 2)) * SUBGROUP_SIZE;
        if (token >= valid_tokens) {
            unroll_for (uint j = 0; j < SUBGROUP_SIZE; j++) {
                dst[(dim_base + j) * BLOCK + token] = 0;
                dst[(dim_base + PACKED_V_HEAD_SIZE + j) * BLOCK + token] = 0;
            }
            continue;
        }
        const float comp_scale = convert_float(comp[token]);
        const float comp_zp = convert_float(comp[BLOCK + token]);
        const uchar16 packed = vload16(0, value_bytes + token * PACKED_V_HEAD_SIZE + dim_base);
        unroll_for (uint j = 0; j < SUBGROUP_SIZE; j++) {
            dst[(dim_base + j) * BLOCK + token] = convert_half(((float)(packed[j] & 15u) - comp_zp) * comp_scale);
            dst[(dim_base + PACKED_V_HEAD_SIZE + j) * BLOCK + token] = convert_half(((float)(packed[j] >> 4) - comp_zp) * comp_scale);
        }
    }
#else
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
        // Rows of PACKED_V_HEAD_SIZE bytes, byte b holding head dims b (low nibble) and b + PACKED_V_HEAD_SIZE, then the
        // per-token scale and zp arrays. PACKED_V_HEAD_SIZE is a multiple of 16, so a chunk lies within one nibble half.
        const __global uchar* value_bytes = (const __global uchar*)value_block;
        const __global INPUT0_TYPE* comp = (const __global INPUT0_TYPE*)(value_bytes + PACKED_V_HEAD_SIZE * BLOCK);
        const float comp_scale = convert_float(comp[token]);
        const float comp_zp = convert_float(comp[BLOCK + token]);
        const bool high_nibble = dim_base >= PACKED_V_HEAD_SIZE;
        const uchar16 packed = vload16(0, value_bytes + token * PACKED_V_HEAD_SIZE + (high_nibble ? dim_base - PACKED_V_HEAD_SIZE : dim_base));
        unroll_for (uint j = 0; j < SUBGROUP_SIZE; j++) {
            const uint code = high_nibble ? (packed[j] >> 4) : (packed[j] & 15u);
            dst[(dim_base + j) * BLOCK + token] = convert_half(((float)code - comp_zp) * comp_scale);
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
#endif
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

    // A subgroup without query rows (padded work-group, or a shorter subsequence) only helps dequantize
    const bool sg_has_rows = sgid * TOKENS_PER_SG < query_count;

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

        float8 p = (float8)(0.0f);
        if (sg_has_rows) {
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
            float scores[ROWS];
            vstore8(s, 0, scores);
            unroll_for (uint m = 0; m < ROWS; m++) {
                const uint token_off = sgid * TOKENS_PER_SG + m / KV_HEADS_GROUP_SIZE;
#if USED_ROWS < ROWS
                bool valid = m < USED_ROWS && token_off < query_count && key_pos < key_end[m];
#else
                bool valid = token_off < query_count && key_pos < key_end[m];
#endif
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
#if HAS_ALIBI
                // ALiBi uses the causal distance, also for type-1 tokens
                scores[m] += convert_float(alibi_slopes[head_begin + m % KV_HEADS_GROUP_SIZE]) * ((int)key_pos - (int)(past_len + token_off));
#endif
                if (!valid)
                    scores[m] = -INFINITY;
            }

            // Online softmax; reductions are uniform across the subgroup
            float tile_max[ROWS];
            unroll_for (uint m = 0; m < ROWS; m++) {
                tile_max[m] = sub_group_reduce_max(scores[m]);
            }
            const float8 new_max = fmax(row_max, vload8(0, tile_max));
            const bool rescale_needed = any(new_max != row_max);
            const float8 old_scale = select(native_exp(row_max - new_max), (float8)(0.0f), isinf(row_max));
            p = select(native_exp(vload8(0, scores) - new_max), (float8)(0.0f), isinf(new_max));

            float p_arr[ROWS];
            vstore8(p, 0, p_arr);
            float tile_sum[ROWS];
            unroll_for (uint m = 0; m < ROWS; m++) {
                tile_sum[m] = sub_group_reduce_add(p_arr[m]);
            }
            row_sum = row_sum * old_scale + vload8(0, tile_sum);
            row_max = new_max;

            if (rescale_needed) {
                unroll_for (uint c = 0; c < CHUNKS; c++) {
                    acc[c] *= old_scale;
                }
            }
        }

#ifdef SINGLE_KV_SLM
        barrier(CLK_LOCAL_MEM_FENCE);
        FUNC_CALL(dequant_value)(value_block, v_cur, lid, local_size, valid_tokens);
        barrier(CLK_LOCAL_MEM_FENCE);
#endif

        // O[8 rows, head dims] += P . V; A operand lane == key token
        if (sg_has_rows) {
            const short8 p_half = as_short8(convert_half8(p));
            for (uint c = 0; c < CHUNKS; c += 2) {
                const int8 v0 = vload8(c * SUBGROUP_SIZE + sglid, (const __local int*)v_cur);
                acc[c] = intel_sub_group_f16_f16_matrix_mad_k16(p_half, v0, acc[c]);
                const int8 v1 = vload8((c + 1) * SUBGROUP_SIZE + sglid, (const __local int*)v_cur);
                acc[c + 1] = intel_sub_group_f16_f16_matrix_mad_k16(p_half, v1, acc[c + 1]);
            }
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
#if USED_ROWS < ROWS
        if (m >= USED_ROWS || token_off >= query_count)
#else
        if (token_off >= query_count)
#endif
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

#undef HEAD_SIZE
#undef BLOCK
#undef CHUNKS
#undef ROWS
#undef USED_ROWS
#undef QUERY_ROW_STRIDE
#undef K_BLOCK_ELEMS
#undef V_BLOCK_ELEMS
