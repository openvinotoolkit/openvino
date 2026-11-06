// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"
#include "include/batch_headers/int4_utils.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"
#include "include/batch_headers/sub_group_shuffle.cl"

#ifdef USE_DUAL_NIBBLE_V_OPT
#define SUBGROUPS_PER_WG ((PACKED_V_HEAD_SIZE / SUBGROUP_SIZE) * SG_SCALE_FACTOR)
#else
#define SUBGROUPS_PER_WG ((V_HEAD_SIZE / SUBGROUP_SIZE) * SG_SCALE_FACTOR)
#endif
#define PAGED_ATTENTION_BLOCKS_PER_PARTITION (SEQ_LEN_PARTITION_SIZE / PAGED_ATTENTION_BLOCK_SIZE)

#if K_HEAD_SIZE > 128 || V_HEAD_SIZE > 128 || HEADS_PER_WI > 1
    #define STORE_QUERY_TO_SLM 1
#endif

// Disable outer QK loop unrolling to prevent register spill in the non-SLM path.
// Full unroll with K_HEAD_SIZE=128, SUBGROUP_SIZE=16 produces 8 live k_vals copies
// (16 GRF each = 128 GRF total), exceeding the hardware limit (measured SPILL=1088 bytes).
#if !defined(STORE_QUERY_TO_SLM) && K_HEAD_SIZE >= 128
    #define DISABLE_QK_LOOP_UNROLL
#endif

#if HAS_TOKEN_TYPE_IDS && MULTI_TOKENS_PROCESSING
// An empty token_type_ids input (runtime size 0) disables the bidirectional masking.
#define TT_PRESENT (TOKEN_TYPE_IDS_BATCH_NUM > 0)
// token_type_ids has one value per scheduled token (all subsequences joined). Indexes below are global token indexes.
// A group is a run of 1s (type-1 tokens). All lanes of the sub-group get the same result.

// End (exclusive) of the group that contains `token`.
inline uint FUNC(pa_bidir_group_end)(const __global int* token_type_ids, const uint token, const uint subsequence_end) {
    const uint sglid = get_sub_group_local_id();
    uint e = token + 1;
    while (true) {
        const uint idx = e + sglid;
        const bool is_boundary = (idx >= subsequence_end) || (token_type_ids[idx] != 1);
        const uint first = sub_group_reduce_min(is_boundary ? idx : UINT_MAX);
        if (first != UINT_MAX) {
            return first;
        }
        e += SUBGROUP_SIZE;
    }
}

// Start (inclusive) of the group that contains `token`.
inline uint FUNC(pa_bidir_group_begin)(const __global int* token_type_ids, const uint token, const uint subsequence_begin) {
    const int sglid = (int)get_sub_group_local_id();
    const int lowest = (int)subsequence_begin - 1;  // boundary just before the subsequence
    int e = (int)token;                              // lane l checks e - 1 - l
    while (true) {
        const int idx = e - 1 - sglid;
        // a token that is not type 1, or the subsequence start, ends the group
        const bool is_boundary = (idx <= lowest) || (token_type_ids[idx] != 1);
        // the nearest boundary has the largest index
        const int nearest = sub_group_reduce_max(is_boundary ? max(idx, lowest) : INT_MIN);
        if (nearest != INT_MIN) {
            return (uint)(nearest + 1);
        }
        e -= SUBGROUP_SIZE;
    }
}
#endif

#if SWA_BLOCK_SKIP_ENABLED
// Partitions start at the first KV block of the sliding window of the first query token of a subsequence (query_len
// keys up to and including that token). Later tokens' windows, and a type-1 token's group (it starts at or after
// past_len), never start earlier, so one start serves the whole subsequence. pa_small_q_opt.cl uses the same start.
#define SWA_START_BLOCK(query_len) ((query_len) > SLIDING_WINDOW_SIZE ? ((query_len) - SLIDING_WINDOW_SIZE) / PAGED_ATTENTION_BLOCK_SIZE : 0)
#endif

#ifdef SDPA_STAGE_0

#if SEQ_LEN_PARTITION_SIZE % PAGED_ATTENTION_BLOCK_SIZE != 0
    #error pa_sdpa_opt.cl
#endif

#if SUBGROUP_SIZE != PAGED_ATTENTION_BLOCK_SIZE
    #error pa_sdpa_opt.cl
#endif

// The host sends one flag, IS_KEY_TOKEN_MAJOR, for every token-major K page (paged_attention.hpp). This kernel reads
// every kind of it and, like the writer (pa_kv_cache_update_ref.cl), tells them apart by the quant mode: the
// uncompressed / BY_TOKEN page keeps its comp where the d-major one does, the BY_CHANNEL page moves it to a trailing
// per-channel array and, for INT4, packs two CHANNELS per byte instead of two tokens.
#ifdef IS_KEY_BY_CHANNEL
    #define KEY_BY_TOKEN_TM   0
    #define KEY_BY_CHANNEL_TM IS_KEY_TOKEN_MAJOR
#else
    #define KEY_BY_TOKEN_TM   IS_KEY_TOKEN_MAJOR
    #define KEY_BY_CHANNEL_TM 0
#endif
// The token-major INT4 (always BY_CHANNEL) K page relays the V page too: split nibbles (byte b holds head dim b and
// b + PACKED_V_HEAD_SIZE) and trailing per-token (scale, zp) arrays instead of the pair inline at the end of every row.
#define IS_VALUE_U4_TOKEN_MAJOR (IS_INT4_COMPRESSED && KEY_BY_CHANNEL_TM)

// The token-major K loads are fixed-width per-lane row loads (vload16 of 16 head dims, vload8 of 16 u4 head dims),
// so a subgroup size other than 16 would silently read the wrong number of head dims per step.
#if IS_KEY_TOKEN_MAJOR && SUBGROUP_SIZE != 16
    #error pa_sdpa_opt.cl: token-major K load assumes SUBGROUP_SIZE == 16
#endif
// USE_2D_BLOCK_IO_K_TM: the uncompressed 16-bit token-major page read with a 2D block transpose (Xe2+, set by the host).
#if USE_2D_BLOCK_IO_K_TM
    #if !KEY_BY_TOKEN_TM || IS_KV_COMPRESSED || SUBGROUP_SIZE != 16 || PAGED_ATTENTION_BLOCK_SIZE != 16
        #error pa_sdpa_opt.cl: USE_2D_BLOCK_IO_K_TM reads an uncompressed token-major page of 16 tokens with SG16
    #endif
    #pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#endif

#if HEADS_PER_WI > 1
    #define GET_MULTIPLE_HEAD_IDX_OR_FIXED_VAL(multiple_heads_idx, fixed_val) multiple_heads_idx
#else
    #define GET_MULTIPLE_HEAD_IDX_OR_FIXED_VAL(multiple_heads_idx, fixed_val) fixed_val
#endif

#define QUERIES_PER_WI HEADS_PER_WI
#define SOFTMAX_ACCUMULATOR_VEC_TYPE MAKE_VECTOR_TYPE(SOFTMAX_ACCUMULATOR_TYPE, QUERIES_PER_WI)
#define TO_SOFTMAX_ACCUMULATOR_VEC_TYPE(x) CAT(convert_, SOFTMAX_ACCUMULATOR_VEC_TYPE)(x)

#define _VEC_1_ELEMENT_ACCESSOR(vec, idx) vec
#define _VEC_2_ELEMENT_ACCESSOR(vec, idx) vec[idx]
#define _VEC_3_ELEMENT_ACCESSOR(vec, idx) vec[idx]
#define _VEC_4_ELEMENT_ACCESSOR(vec, idx) vec[idx]
#define _VEC_8_ELEMENT_ACCESSOR(vec, idx) vec[idx]
#define _VEC_16_ELEMENT_ACCESSOR(vec, idx) vec[idx]
#define _VEC_ELEMENT_ACCESSOR(VECTOR_SIZE, vec, idx) CAT(_VEC_,CAT(VECTOR_SIZE,_ELEMENT_ACCESSOR))(vec, idx)
#define GET_VECTOR_ELEMENT(vec, idx) _VEC_ELEMENT_ACCESSOR(QUERIES_PER_WI, vec, idx)

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
#ifdef USE_DUAL_NIBBLE_V_OPT
__attribute__((reqd_work_group_size(1, 1, PACKED_V_HEAD_SIZE * SG_SCALE_FACTOR)))
#else
__attribute__((reqd_work_group_size(1, 1, V_HEAD_SIZE * SG_SCALE_FACTOR)))
#endif
KERNEL(pa_sdpa_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* query,
    const __global INPUT1_TYPE* key_cache,
    const __global INPUT2_TYPE* value_cache,
    const __global INPUT3_TYPE* past_lens,
    const __global INPUT4_TYPE* block_indices,
    const __global INPUT5_TYPE* block_indices_begins,
#if MULTI_TOKENS_PROCESSING
    const __global INPUT6_TYPE* subsequence_begins,
#endif
#if HAS_SCALE_INPUT
    const __global SCALE_INPUT_TYPE* scale,
#endif
#if HAS_ALIBI
    const __global ALIBI_INPUT_TYPE* alibi_slopes,
#endif
#if HAS_SINK_INPUT
    const __global SINK_DATA_T* sink_ptr,
#endif
#if HAS_QQ_BIAS
    const __global QQ_BIAS_DATA_T* qq_bias,
    const __global QQ_BIAS_BEGINS_DATA_T* qq_bias_begins,
#endif
#if HAS_TOKEN_TYPE_IDS && MULTI_TOKENS_PROCESSING
    const __global int* token_type_ids,
#endif
    __global OUTPUT_TYPE* output,
#if PAGED_ATTENTION_SCORES_OUTPUT
    __global SOFTMAX_ACCUMULATOR_TYPE* softmax_results,
    const __global int* subsequence_offsets,
#if HAS_SCORE_AGGREGATION
    const __global int* cumulative_score_aggregation_sum,
#endif
#endif
    __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
    __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
    __global OUTPUT_TYPE* tmp_out
#if MULTI_TOKENS_PROCESSING
    , __global const int* gws_subseq_mapping
#endif
) {
    // Input shapes:
    // query: [sequences_num, HEADS_NUM * K_HEAD_SIZE]
    // key_cache: [num_blocks, HEADS_NUM, K_HEAD_SIZE, PAGED_ATTENTION_BLOCK_SIZE]
    // value_cache: [num_blocks, HEADS_NUM, PAGED_ATTENTION_BLOCK_SIZE, V_HEAD_SIZE]
    // past_lens: [sequences_num]
    // subsequence_begins: [sequences_num + 1]
    // block_indices: [used_blocks_num]
    // block_indices_begins: [sequences_num + 1]
    // rotated_block_indices: [num_rotated_blocks ]
    // rotation_deltas [num_rotated_blocks, 1 || PAGED_ATTENTION_BLOCK_SIZE ]
    // rotation_trig_lut [MAX_CONTEXT_LEN, K_HEAD_SIZE]
    //
    // Output shapes:
    // output: [sequences_num, HEADS_NUM * V_HEAD_SIZE]
    // exp_sums: [sequences_num, HEADS_NUM, total_partitions_num]
    // max_logits: [sequences_num, HEADS_NUM, total_partitions_num]
    // tmp_out: [sequences_num, HEADS_NUM, total_partitions_num, V_HEAD_SIZE]

    const uint seq_idx = get_global_id(0);
#if HEADS_PER_WI > 1
    const uint heads_group_idx = get_global_id(1);
    const uint head_num_idx =
        (heads_group_idx * HEADS_PER_WI) -
        ((heads_group_idx / ITERATIONS_PER_KV_HEADS_GROUP) * (HEADS_PER_WI - HEADS_LEFTOVERS_NUM) * (HEADS_LEFTOVERS_NUM > 0));
    const uint iter_heads_num =
        min(KV_HEADS_GROUP_SIZE - ((heads_group_idx % ITERATIONS_PER_KV_HEADS_GROUP) * HEADS_PER_WI), (uint)HEADS_PER_WI);
#else
    const uint head_num_idx = get_global_id(1);
#endif
    const uint sglid = get_sub_group_local_id();
    const uint sgid = get_sub_group_id();
    const uint total_partitions_num = get_num_groups(2);
    const uint lid = get_local_id(2);

#if SG_SCALE_FACTOR == 2
    const uint head_size_idx = lid % V_HEAD_SIZE;
#elif SG_SCALE_FACTOR == 1
    const uint head_size_idx = lid;
#else
    #error "pa_sdpa_opt.cl: Unsupported scale factor"
#endif

#ifdef USE_DUAL_NIBBLE_V_OPT
    // In dual-nibble mode, each lane handles 1 packed byte (2 adjacent head dims)
    const uint packed_byte_idx = lid % PACKED_V_HEAD_SIZE;
#endif

#if IS_INT4_COMPRESSED
    const uint phys_adjusted_k_head_size = PACKED_ADJUSTED_K_HEAD_SIZE;
    const uint phys_adjusted_v_head_size = PACKED_ADJUSTED_V_HEAD_SIZE;
    const uint phys_k_head_size = PACKED_K_HEAD_SIZE;
    const uint phys_v_head_size = PACKED_V_HEAD_SIZE;
#else
    const uint phys_adjusted_k_head_size = ADJUSTED_K_HEAD_SIZE;
    const uint phys_adjusted_v_head_size = ADJUSTED_V_HEAD_SIZE;
    const uint phys_k_head_size = K_HEAD_SIZE;
    const uint phys_v_head_size = V_HEAD_SIZE;
#endif

    const uint batch_idx = seq_idx;

#if MULTI_TOKENS_PROCESSING
    const int subsequence_idx = gws_subseq_mapping[seq_idx];
    const int subsequence_begin = subsequence_begins[subsequence_idx];
    const int subsequence_end = subsequence_begins[subsequence_idx + 1];
#if !HAS_TOKEN_TYPE_IDS
    const uint seq_len = past_lens[subsequence_idx] + 1 + (seq_idx - subsequence_begin);
#endif
    const uint past_len = past_lens[subsequence_idx];
#if HAS_TOKEN_TYPE_IDS
    // causal_len: keys up to the query itself (used by ALiBi and the sliding window).
    // seq_len: keys really read. A type-1 token also reads the rest of its group.
    const uint causal_len = past_len + 1 + (seq_idx - subsequence_begin);
    uint seq_len = causal_len;
    uint sliding_window_begin_ext = 0xFFFFFFFFu;  // window start of a type-1 token: its group start
    if (TT_PRESENT && token_type_ids[seq_idx] == 1) {
        seq_len = past_len + (FUNC_CALL(pa_bidir_group_end)(token_type_ids, seq_idx, subsequence_end) - subsequence_begin);
    #if SLIDING_WINDOW_SIZE != 0
        sliding_window_begin_ext = past_len + (FUNC_CALL(pa_bidir_group_begin)(token_type_ids, seq_idx, subsequence_begin) - subsequence_begin);
    #endif
    }
#endif
    #if HAS_QQ_BIAS
        const uint qq_bias_num = qq_bias_begins[subsequence_idx + 1] - qq_bias_begins[subsequence_idx];
        const uint qq_bias_spec_num = (uint)native_sqrt((float)qq_bias_num);
        const uint cumulated_qq_bias_num = qq_bias_begins[subsequence_idx];
    #endif
#else
    const uint subsequence_idx = seq_idx;
    const uint seq_len = past_lens[seq_idx] + 1;
#endif

    const uint partition_idx = get_group_id(2);

    const uint total_blocks_num = CEIL_DIV(seq_len, PAGED_ATTENTION_BLOCK_SIZE);

#if SWA_BLOCK_SKIP_ENABLED
#if MULTI_TOKENS_PROCESSING
    const uint swa_start_block = SWA_START_BLOCK(past_len + 1);
#else
    const uint swa_start_block = SWA_START_BLOCK(seq_len);
#endif
    const uint swa_start_token = swa_start_block * PAGED_ATTENTION_BLOCK_SIZE;
    const uint effective_blocks_num = total_blocks_num - swa_start_block;
#else
    const uint swa_start_block = 0;
    const uint swa_start_token = 0;
    const uint effective_blocks_num = total_blocks_num;
#endif

    if (partition_idx * SEQ_LEN_PARTITION_SIZE >= effective_blocks_num * PAGED_ATTENTION_BLOCK_SIZE) {
        return;
    }

#ifdef STORE_QUERY_TO_SLM
    // SLM buffer for query inputs
    __local INPUT0_TYPE slm_query[K_HEAD_SIZE * QUERIES_PER_WI];
#endif

    // SLM for intermediate QK results
    __local SOFTMAX_ACCUMULATOR_TYPE slm_qk_vals[SEQ_LEN_PARTITION_SIZE * QUERIES_PER_WI];

    // SLM buffers for SoftMax calculation and qk_max/qk_sums results aggregation across all WGs
    __local SOFTMAX_ACCUMULATOR_TYPE slm_qk_max_vals[SUBGROUPS_PER_WG * QUERIES_PER_WI];
    __local SOFTMAX_ACCUMULATOR_TYPE slm_exp_sum_vals[SUBGROUPS_PER_WG * QUERIES_PER_WI];

    SOFTMAX_ACCUMULATOR_VEC_TYPE qk_max = SOFTMAX_ACCUMULATOR_VAL_MIN;

    {
#if STORE_QUERY_TO_SLM
        for (uint i = sgid * SUBGROUP_SIZE; i < HEADS_PER_WI * K_HEAD_SIZE; i += SUBGROUPS_PER_WG*SUBGROUP_SIZE) {
            const uint query_idx_local = i % K_HEAD_SIZE + sglid;
            const uint head_idx = i / K_HEAD_SIZE;

#if HEADS_LEFTOVERS_NUM > 0
            if (head_idx >= iter_heads_num)
                break;
#endif

            const uint query_idx = INPUT0_OFFSET +
                                   seq_idx * (K_HEAD_SIZE * HEADS_NUM + INPUT0_PAD_BEFORE_FEATURE_NUM + INPUT0_PAD_AFTER_FEATURE_NUM) +
                                   (head_num_idx + head_idx) * K_HEAD_SIZE +
                                   query_idx_local;

            INPUT0_TYPE q_val = BLOCK_READN(INPUT0_TYPE, 1, query, query_idx);

            // Apply scale value directly to the query input to improve accuracy in case of a high range of input data
#ifdef SCALE_VAL
            q_val = TO_INPUT0_TYPE(SCALE_VAL) * q_val;
#else
            q_val = *scale * q_val;
#endif

            slm_query[head_idx * K_HEAD_SIZE + query_idx_local] = q_val;
        }

        barrier(CLK_LOCAL_MEM_FENCE);
#else // !STORE_QUERY_TO_SLM

        INPUT0_TYPE q_val[K_HEAD_SIZE / SUBGROUP_SIZE];
        unroll_for (uint i = 0; i < K_HEAD_SIZE / SUBGROUP_SIZE; i++) {
            const uint query_idx = INPUT0_OFFSET +
                                   seq_idx * (K_HEAD_SIZE * HEADS_NUM + INPUT0_PAD_BEFORE_FEATURE_NUM + INPUT0_PAD_AFTER_FEATURE_NUM) +
                                   head_num_idx * K_HEAD_SIZE +
                                   i * SUBGROUP_SIZE;
            q_val[i] = BLOCK_READN(INPUT0_TYPE, 1, query, query_idx);

            // Apply scale value directly to the query input to improve accuracy in case of a high range of input data
#ifdef SCALE_VAL
            q_val[i] = TO_INPUT0_TYPE(SCALE_VAL) * q_val[i];
#else
            q_val[i] = *scale * q_val[i];
#endif
        }
#endif // STORE_QUERY_TO_SLM

        const uint blocks_num_per_partition = min(effective_blocks_num - partition_idx * PAGED_ATTENTION_BLOCKS_PER_PARTITION, (uint)PAGED_ATTENTION_BLOCKS_PER_PARTITION);

        uint blocks_num = blocks_num_per_partition / SUBGROUPS_PER_WG;
        if (sgid < blocks_num_per_partition % SUBGROUPS_PER_WG)
            blocks_num++;

        const uint start_block_idx = block_indices_begins[subsequence_idx] + swa_start_block + partition_idx * PAGED_ATTENTION_BLOCKS_PER_PARTITION + sgid;
        for (uint block_num = 0; block_num < blocks_num; block_num++) {
            const uint head_idx = head_num_idx / KV_HEADS_GROUP_SIZE;
            const uint block_indice = block_indices[start_block_idx + block_num * SUBGROUPS_PER_WG];


            SOFTMAX_ACCUMULATOR_VEC_TYPE qk_acc = SOFTMAX_ACCUMULATOR_VAL_ZERO;

            #define KEY_VEC_SIZE SUBGROUP_SIZE
            #define KEY_BLOCK MAKE_VECTOR_TYPE(INPUT1_TYPE, KEY_VEC_SIZE)
#if IS_KV_COMPRESSED
    #ifdef IS_KEY_BY_CHANNEL
            const uint head_stride = phys_adjusted_k_head_size * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
            const uint block_stride = KV_HEADS_NUM * head_stride;
            const uint key_block_offset = block_indice * block_stride + head_idx * head_stride;
            const uint hidden_stride = ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
    #else
            const uint block_offset = block_indice * phys_adjusted_k_head_size * KV_HEADS_NUM * SUBGROUP_SIZE + head_idx * phys_adjusted_k_head_size * SUBGROUP_SIZE;
            const uint key_block_offset = block_offset;
            const uint hidden_stride = SUBGROUP_SIZE;
            const uint key_comp_offset = key_block_offset + phys_k_head_size * PAGED_ATTENTION_BLOCK_SIZE;
            INPUT0_TYPE* key_comp_ptr = (INPUT0_TYPE*)(key_cache + key_comp_offset);
            INPUT0_TYPE comp_scale = key_comp_ptr[0 + sglid];
            INPUT0_TYPE comp_zp = key_comp_ptr[PAGED_ATTENTION_BLOCK_SIZE + sglid];
    #endif
#else
            const uint block_offset = block_indice * ADJUSTED_K_HEAD_SIZE * KV_HEADS_NUM * SUBGROUP_SIZE + head_idx * ADJUSTED_K_HEAD_SIZE * SUBGROUP_SIZE;
#endif

            // Loop for qk_index
#if IS_KV_COMPRESSED && IS_INT4_COMPRESSED && defined(IS_KEY_BY_CHANNEL)
            // INT4 BY_CHANNEL: dim order {0,1,3,2}: [blocks, heads, head_size, packed_block+scales]
            // Each column (head dim) = COMP_K_OFFSET packed bytes + 4 bytes scale/zp.
            // Token sglid's u4 value is at packed byte sglid/2, nibble sglid%2.
            // Lane sglid represents token sglid, reads its nibble from each column.
            MAKE_VECTOR_TYPE(INPUT0_TYPE, KEY_VEC_SIZE) k_vals[K_HEAD_SIZE / KEY_VEC_SIZE];
#if KEY_BY_CHANNEL_TM
            // Token-major INT4 BY_CHANNEL page: [PAGED_ATTENTION_BLOCK_SIZE tokens][K_HEAD_SIZE / 2] bytes, byte b of a
            // row holding channel 2b in the low nibble and 2b + 1 in the high one, then one (scale, zp) pair per
            // channel. Lane sglid is still token sglid: it loads the 8 bytes of its own row that hold the 16 channels
            // of this step, and the per-channel comp is loaded at lane == channel and broadcast as in the d-major read.
            {
                const __global uchar* k_page = (const __global uchar*)key_cache + key_block_offset;
                const __global INPUT0_TYPE* k_comp = (const __global INPUT0_TYPE*)(k_page + (K_HEAD_SIZE / U4_ELEMS_PER_BYTE) * PAGED_ATTENTION_BLOCK_SIZE);
                unroll_for (uint qk_idx = 0; qk_idx < K_HEAD_SIZE / KEY_VEC_SIZE; qk_idx++) {
                    const uint comp_head_dim = qk_idx * KEY_VEC_SIZE + sglid;
                    const INPUT0_TYPE comp_scale = k_comp[2 * comp_head_dim];
                    const INPUT0_TYPE comp_zp = k_comp[2 * comp_head_dim + 1];
                    const uchar8 packed = vload8(0, k_page + sglid * (K_HEAD_SIZE / U4_ELEMS_PER_BYTE) + qk_idx * (KEY_VEC_SIZE / U4_ELEMS_PER_BYTE));
                    unroll_for (uint j = 0; j < KEY_VEC_SIZE / U4_ELEMS_PER_BYTE; j++) {
                        k_vals[qk_idx][2 * j]     = ((INPUT0_TYPE)(packed[j] & 0x0F) - _sub_group_shuffle(comp_zp, 2 * j))     * _sub_group_shuffle(comp_scale, 2 * j);
                        k_vals[qk_idx][2 * j + 1] = ((INPUT0_TYPE)(packed[j] >> 4)   - _sub_group_shuffle(comp_zp, 2 * j + 1)) * _sub_group_shuffle(comp_scale, 2 * j + 1);
                    }
                }
            }
#else
            {
                unroll_for (uint qk_idx = 0; qk_idx < K_HEAD_SIZE / KEY_VEC_SIZE; qk_idx++) {
                    // Pre-read scale/zp: lane sglid reads scale for head dim (qk_idx*16 + sglid)
                    const uint comp_head_dim = qk_idx * KEY_VEC_SIZE + sglid;
                    const uint comp_col_base = key_block_offset + comp_head_dim * hidden_stride;
                    INPUT0_TYPE* comp_ptr = (INPUT0_TYPE*)(key_cache + comp_col_base + PACKED_K_BLOCK_SIZE);
                    INPUT0_TYPE comp_scale = comp_ptr[0];
                    INPUT0_TYPE comp_zp = comp_ptr[1];

                    // Optimized: process 2 adjacent head dims per iteration to halve memory reads
                    // and eliminate redundant unpack + branch operations.
                    const uint sglid_byte_offset = sglid / U4_ELEMS_PER_BYTE;
                    const uint is_odd_lane = sglid % U4_ELEMS_PER_BYTE;
                    unroll_for (uint i = 0; i < KEY_VEC_SIZE; i += 2) {
                        const uint head_dim0 = qk_idx * KEY_VEC_SIZE + i;
                        const uint head_dim1 = head_dim0 + 1;

                        const uint col_base0 = key_block_offset + head_dim0 * hidden_stride;
                        const uint col_base1 = key_block_offset + head_dim1 * hidden_stride;
                        char packed0 = key_cache[col_base0 + sglid_byte_offset];
                        char packed1 = key_cache[col_base1 + sglid_byte_offset];
                        char u4_val0 = is_odd_lane ? ((uchar)packed0 >> 4) : (packed0 & 0x0F);
                        char u4_val1 = is_odd_lane ? ((uchar)packed1 >> 4) : (packed1 & 0x0F);

                        k_vals[qk_idx][i]     = ((INPUT0_TYPE)u4_val0 - _sub_group_shuffle(comp_zp, i))     * _sub_group_shuffle(comp_scale, i);
                        k_vals[qk_idx][i + 1] = ((INPUT0_TYPE)u4_val1 - _sub_group_shuffle(comp_zp, i + 1)) * _sub_group_shuffle(comp_scale, i + 1);
                    }
                }
            }
#endif  // !KEY_BY_CHANNEL_TM

            #if STORE_QUERY_TO_SLM
                unroll_for (uint qk_idx = 0; qk_idx < K_HEAD_SIZE / KEY_VEC_SIZE; qk_idx++) {
                    unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                        SOFTMAX_ACCUMULATOR_TYPE q_val = slm_query[q_idx * K_HEAD_SIZE + qk_idx * KEY_VEC_SIZE + sglid];
                        unroll_for (uint i = 0; i < KEY_VEC_SIZE; i++) {
                            GET_VECTOR_ELEMENT(qk_acc, q_idx) = mad(sub_group_broadcast(q_val, i), TO_SOFTMAX_ACCUMULATOR_TYPE(k_vals[qk_idx][i]), GET_VECTOR_ELEMENT(qk_acc, q_idx));
                        }
                    }
                }
            #else
                unroll_for (uint qk_idx = 0; qk_idx < K_HEAD_SIZE / KEY_VEC_SIZE; qk_idx++) {
                    unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                        unroll_for (uint i = 0; i < KEY_VEC_SIZE; i++) {
                            qk_acc = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(sub_group_broadcast(q_val[qk_idx], i)), TO_SOFTMAX_ACCUMULATOR_TYPE(k_vals[qk_idx][i]), qk_acc);
                        }
                    }
                }
            #endif

#else  // !(IS_KV_COMPRESSED && IS_INT4_COMPRESSED && defined(IS_KEY_BY_CHANNEL))
            #define KEY_BLOCK_UNCOMPRESSED MAKE_VECTOR_TYPE(INPUT0_TYPE, KEY_VEC_SIZE)
#ifdef DISABLE_QK_LOOP_UNROLL
            for (uint qk_idx = 0; qk_idx < K_HEAD_SIZE / KEY_VEC_SIZE; qk_idx++) {
#else
            unroll_for (uint qk_idx = 0; qk_idx < K_HEAD_SIZE / KEY_VEC_SIZE; qk_idx++) {
#endif

#if IS_KV_COMPRESSED
    #if IS_INT4_COMPRESSED
                // INT4 BY_TOKEN head-major: [blocks, heads, packed_head_size * block_size, scales, zps]
                // Each byte packs 2 adjacent head dims (lo nibble, hi nibble)
                // Use scalar reads (not BLOCK_READN) to avoid subgroup block read issues with byte types
                KEY_BLOCK_UNCOMPRESSED k_vals;
                unroll_for (uint i = 0; i < KEY_VEC_SIZE / 2; i++) {
                    uint packed_h = qk_idx * (KEY_VEC_SIZE / 2) + i;
                    INPUT1_TYPE packed_byte = key_cache[key_block_offset + packed_h * hidden_stride + sglid];
                    MAKE_VECTOR_TYPE(char, U4_ELEMS_PER_BYTE) buff = unpack_to_char(*(uint4x2_t *)&packed_byte);
                    k_vals[2 * i]     = ((INPUT0_TYPE)(char)buff.s0 - comp_zp) * comp_scale;
                    k_vals[2 * i + 1] = ((INPUT0_TYPE)(char)buff.s1 - comp_zp) * comp_scale;
                }
    #else
                KEY_BLOCK_UNCOMPRESSED k_vals;
                uint init_index = key_block_offset + 0 * hidden_stride * KEY_VEC_SIZE;
        #if KEY_BY_CHANNEL_TM
                // Token-major i8 BY_CHANNEL page: [PAGED_ATTENTION_BLOCK_SIZE tokens][K_HEAD_SIZE] bytes, then one
                // (scale, zp) pair per channel. Each lane loads its OWN token's 16 head dims (lane == token, as the mad
                // below wants); the per-channel comp is loaded at lane == channel and broadcast, as in the d-major read.
                const uint comp_head_dim = qk_idx * KEY_VEC_SIZE + sglid;
                const __global INPUT0_TYPE* comp_ptr =
                    (const __global INPUT0_TYPE*)(key_cache + key_block_offset + K_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE) + 2 * comp_head_dim;
                INPUT0_TYPE comp_scale = comp_ptr[0];
                INPUT0_TYPE comp_zp = comp_ptr[1];
                const MAKE_VECTOR_TYPE(INPUT1_TYPE, KEY_VEC_SIZE) k_quant =
                    vload16(0, key_cache + key_block_offset + sglid * K_HEAD_SIZE + qk_idx * KEY_VEC_SIZE);
                unroll_for (uint i = 0; i < KEY_VEC_SIZE; i++) {
                    k_vals[i] = ((INPUT0_TYPE)k_quant[i] - _sub_group_shuffle(comp_zp, i)) * _sub_group_shuffle(comp_scale, i);
                }
        #elif KEY_BY_TOKEN_TM
                // Token-major i8 BY_TOKEN page: [PAGED_ATTENTION_BLOCK_SIZE tokens][K_HEAD_SIZE] bytes, so one token's
                // KEY_VEC_SIZE head dims are contiguous and each lane can load its OWN token's row -- exactly the operand
                // layout the mad below wants (k_vals[i] on lane L must be K[token = L][head dim = qk_idx*KEY_VEC_SIZE + i]).
                // A BLOCK_READN would walk head dims across lanes, which is the wrong axis. comp_scale/comp_zp were
                // already loaded at lane == token (the per-token arrays trail the data in both layouts), so the
                // dequant is unchanged; only the data addressing moves.
                const MAKE_VECTOR_TYPE(INPUT1_TYPE, KEY_VEC_SIZE) k_quant =
                    vload16(0, key_cache + key_block_offset + sglid * K_HEAD_SIZE + qk_idx * KEY_VEC_SIZE);
                unroll_for (uint i = 0; i < KEY_VEC_SIZE; i++) {
                    k_vals[i] = ((INPUT0_TYPE)k_quant[i] - comp_zp) * comp_scale;
                }
        #else
            #ifdef IS_KEY_BY_CHANNEL
                // Per-channel scale/zp for i8 BY_CHANNEL: each column has PAGED_ATTENTION_BLOCK_SIZE data bytes + scale(fp16) + zp(fp16)
                const uint comp_head_dim = qk_idx * KEY_VEC_SIZE + sglid;
                const uint comp_col_base = key_block_offset + comp_head_dim * hidden_stride;
                INPUT0_TYPE* comp_ptr = (INPUT0_TYPE*)(key_cache + comp_col_base + PAGED_ATTENTION_BLOCK_SIZE);
                INPUT0_TYPE comp_scale = comp_ptr[0];
                INPUT0_TYPE comp_zp = comp_ptr[1];
            #endif
                unroll_for (uint i = 0; i < KEY_VEC_SIZE; i++) {
                    k_vals[i] = BLOCK_READN(INPUT1_TYPE, 1, key_cache, key_block_offset + qk_idx * hidden_stride * KEY_VEC_SIZE + i * hidden_stride);
                #ifdef IS_KEY_BY_CHANNEL
                    k_vals[i] = ((INPUT0_TYPE)k_vals[i] - _sub_group_shuffle(comp_zp, i)) * _sub_group_shuffle(comp_scale, i);
                #else
                    k_vals[i] = (k_vals[i] - comp_zp) * comp_scale;
                #endif
                }
        #endif  // !KEY_BY_CHANNEL_TM && !KEY_BY_TOKEN_TM
    #endif  // IS_INT4_COMPRESSED
#else  //  !IS_KV_COMPRESSED
                KEY_BLOCK k_vals = 0;
    #if KEY_BY_TOKEN_TM
                // Token-major page: [PAGED_ATTENTION_BLOCK_SIZE tokens, K_HEAD_SIZE]. The consumer below needs k_vals[i]
                // on lane L to be K[token = L][head dim = qk_idx*KEY_VEC_SIZE + i] (q_val is broadcast over head dims, and
                // the score lands in lane == token). A block read would walk head dims across lanes -- the wrong axis --
                // so instead each lane loads its OWN token's row: the KEY_VEC_SIZE head dims a lane needs are contiguous
                // there, so one per-lane vector load lands the operand already in the layout the mad below wants, with
                // no transpose and no SLM staging. Reading the whole page unconditionally is safe for the same reason
                // the d-major path relied on: rows past seq_len are inside the allocated page, and their scores are
                // overwritten with SOFTMAX_ACCUMULATOR_VAL_MIN by the token_idx guard below.
        #if USE_2D_BLOCK_IO_K_TM
                // The same operand from one block message: a 32-bit transpose of the page (16 token rows, pitch
                // K_HEAD_SIZE halves) gives lane L row L with dword i = head dims qk_idx*KEY_VEC_SIZE + 2i, 2i + 1.
                // The per-lane vload16 is a 16-address gather, re-issued for every query a GQA multi-token
                // work-item handles.
                uint8 k_dw;
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
                    (__global void*)(key_cache + block_offset), K_HEAD_SIZE * (int)sizeof(INPUT1_TYPE), PAGED_ATTENTION_BLOCK_SIZE,
                    K_HEAD_SIZE * (int)sizeof(INPUT1_TYPE), (int2)(qk_idx * KEY_VEC_SIZE / 2, 0), (__private uint*)&k_dw);
                k_vals = AS_TYPE(KEY_BLOCK, k_dw);
        #else
                k_vals = vload16(0, key_cache + block_offset + sglid * K_HEAD_SIZE + qk_idx * KEY_VEC_SIZE);
        #endif
    #else
                unroll_for (uint i = 0; i < KEY_VEC_SIZE; i++) {
                    k_vals[i] = BLOCK_READN(INPUT1_TYPE, 1, key_cache, block_offset + qk_idx * SUBGROUP_SIZE * KEY_VEC_SIZE + i * SUBGROUP_SIZE);
                }
    #endif
#endif  // !IS_KV_COMPRESSED

#if XE2_QK_MULTIPLICATION
#if STORE_QUERY_TO_SLM
                MAKE_VECTOR_TYPE(INPUT0_TYPE, QUERIES_PER_WI) q_val;
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    GET_VECTOR_ELEMENT(q_val, q_idx) = slm_query[q_idx * K_HEAD_SIZE + qk_idx * KEY_VEC_SIZE + sglid];
                }
#endif

                unroll_for (uint i = 0; i < KEY_VEC_SIZE; i++) {
#if STORE_QUERY_TO_SLM
                    qk_acc = mad(TO_SOFTMAX_ACCUMULATOR_VEC_TYPE(sub_group_broadcast(q_val, i)), TO_SOFTMAX_ACCUMULATOR_TYPE(k_vals[i]), qk_acc);
#else
                    qk_acc = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(sub_group_broadcast(q_val[qk_idx], i)), TO_SOFTMAX_ACCUMULATOR_TYPE(k_vals[i]), qk_acc);
#endif
                }
#else // !XE2_QK_MULTIPLICATION
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
#if STORE_QUERY_TO_SLM
                    SOFTMAX_ACCUMULATOR_TYPE q_val = slm_query[q_idx * K_HEAD_SIZE + qk_idx * KEY_VEC_SIZE + sglid];
#else
                    // Cache to a scalar to avoid GRF indirect addressing when qk_idx is a runtime variable.
                    const INPUT0_TYPE q_val_cur = q_val[qk_idx];
#endif
                    unroll_for (uint i = 0; i < KEY_VEC_SIZE; i++) {
#if STORE_QUERY_TO_SLM
                        GET_VECTOR_ELEMENT(qk_acc, q_idx) = mad(sub_group_broadcast(q_val, i), TO_SOFTMAX_ACCUMULATOR_TYPE(k_vals[i]), GET_VECTOR_ELEMENT(qk_acc, q_idx));
#else
                        qk_acc = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(sub_group_broadcast(q_val_cur, i)), TO_SOFTMAX_ACCUMULATOR_TYPE(k_vals[i]), qk_acc);
#endif
                    }
                }
#endif // XE2_QK_MULTIPLICATION
            }
#endif  // !(IS_KV_COMPRESSED && IS_INT4_COMPRESSED)

            const uint token_idx = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE + block_num * SUBGROUPS_PER_WG * SUBGROUP_SIZE + sgid * SUBGROUP_SIZE + sglid;

#ifdef HAS_ALIBI
#if HAS_TOKEN_TYPE_IDS && MULTI_TOKENS_PROCESSING
            const int alibi_val = (1 - (int)causal_len) + token_idx;
#else
            const int alibi_val = (1 - seq_len) + token_idx;
#endif
            unroll_for (uint q_idx = 0; q_idx < HEADS_PER_WI; q_idx++) {
                GET_VECTOR_ELEMENT(qk_acc, q_idx) += alibi_slopes[head_num_idx + q_idx] * alibi_val;
            }
#endif

#if SLIDING_WINDOW_SIZE != 0
    #if HAS_TOKEN_TYPE_IDS && MULTI_TOKENS_PROCESSING
            // a type-1 token keeps its whole group inside the window
            if (token_idx >= seq_len ||
                (causal_len > SLIDING_WINDOW_SIZE && token_idx < min(causal_len - SLIDING_WINDOW_SIZE, sliding_window_begin_ext)))
    #else
            if (token_idx >= seq_len || (seq_len > SLIDING_WINDOW_SIZE && token_idx < (seq_len - SLIDING_WINDOW_SIZE)))
    #endif
#else
            if (token_idx >= seq_len)
#endif
                qk_acc = SOFTMAX_ACCUMULATOR_VAL_MIN;

#if HAS_QQ_BIAS && MULTI_TOKENS_PROCESSING
            // token_idx < seq_len, speculative tree mask
            // (seq_len includes the group, so a key hidden by qq_bias stays hidden)
            if (qq_bias_num > 0 && token_idx >= past_len && token_idx < seq_len) {
                const uint spec_offset = token_idx - past_len;
                if (spec_offset < qq_bias_spec_num) {
                    const uint qq_bias_base = cumulated_qq_bias_num + (seq_idx - subsequence_begin) * qq_bias_spec_num;
                    const uint qq_bias_offset = qq_bias_base + spec_offset;
                    if (qq_bias[qq_bias_offset] == 0) {
                        qk_acc = SOFTMAX_ACCUMULATOR_VAL_MIN;
                    }
                }
            }
#endif

            qk_max = SOFTMAX_ACCUMULATOR_MAX_FUNC(qk_max, TO_SOFTMAX_ACCUMULATOR_VEC_TYPE(qk_acc));

            unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                slm_qk_vals[q_idx * SEQ_LEN_PARTITION_SIZE + block_num * SUBGROUPS_PER_WG * SUBGROUP_SIZE + sgid * SUBGROUP_SIZE + sglid] = GET_VECTOR_ELEMENT(qk_acc, q_idx);
            }
        }

        unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
            GET_VECTOR_ELEMENT(qk_max, q_idx) = sub_group_reduce_max(GET_VECTOR_ELEMENT(qk_max, q_idx));
        }
    }

    {
        // SoftMax calculation
        if (sglid < QUERIES_PER_WI) {
            const uint head_idx = GET_MULTIPLE_HEAD_IDX_OR_FIXED_VAL(sglid, 0);
            slm_qk_max_vals[head_idx * SUBGROUPS_PER_WG + sgid] = GET_VECTOR_ELEMENT(qk_max, head_idx);
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        qk_max = SOFTMAX_ACCUMULATOR_VAL_MIN;
        if (sglid < SUBGROUPS_PER_WG) {
            unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                GET_VECTOR_ELEMENT(qk_max, q_idx) = slm_qk_max_vals[q_idx * SUBGROUPS_PER_WG + sglid];
            }
        }

        // Final max value after reduction across of all SG and WI
        unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
            #ifdef HAS_SINK_INPUT
            const SOFTMAX_ACCUMULATOR_TYPE qk_max_tmp = sub_group_reduce_max(GET_VECTOR_ELEMENT(qk_max, q_idx));
            // Include sink in softmax only for partition 0, because each partition independently
            // computes its own local softmax (max + exp_sum). The finalization kernel later merges
            // all partitions by rescaling each partition's exp_sum with exp(local_max - global_max).
            // If sink were included in every partition, the finalization would count the sink
            // contribution P times (once per partition) instead of once.
            if (partition_idx == 0) {
                const uint head_idx = get_global_id(1);
                GET_VECTOR_ELEMENT(qk_max, q_idx) = qk_max_tmp > sink_ptr[head_idx] ? qk_max_tmp : sink_ptr[head_idx];
            } else {
                GET_VECTOR_ELEMENT(qk_max, q_idx) = qk_max_tmp;
            }
            #else
            GET_VECTOR_ELEMENT(qk_max, q_idx) = sub_group_reduce_max(GET_VECTOR_ELEMENT(qk_max, q_idx));
            #endif
        }

        SOFTMAX_ACCUMULATOR_VEC_TYPE exp_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;

        const uint qk_iters_num = CEIL_DIV(SEQ_LEN_PARTITION_SIZE, SUBGROUPS_PER_WG * SUBGROUP_SIZE);
        for (uint qk_idx = 0; qk_idx < qk_iters_num; qk_idx++) {
            const uint local_data_idx = qk_idx * (SUBGROUPS_PER_WG * SUBGROUP_SIZE) + sgid * SUBGROUP_SIZE + sglid;
            // TODO: const uint global_data_idx = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE + local_data_idx
            const uint global_data_idx = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE + qk_idx * (SUBGROUPS_PER_WG * SUBGROUP_SIZE) + sgid * SUBGROUP_SIZE + sglid;

#if (SEQ_LEN_PARTITION_SIZE % (SUBGROUPS_PER_WG * SUBGROUP_SIZE)) == 0
            if (global_data_idx < seq_len) {
#else
            if (global_data_idx < seq_len && local_data_idx < SEQ_LEN_PARTITION_SIZE) {
#endif
                unroll_for(uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    const uint slm_idx = q_idx * SEQ_LEN_PARTITION_SIZE + local_data_idx;
                    SOFTMAX_ACCUMULATOR_TYPE qk_new = native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(slm_qk_vals[slm_idx]) - GET_VECTOR_ELEMENT(qk_max, q_idx));
                    slm_qk_vals[slm_idx] = qk_new;
                    GET_VECTOR_ELEMENT(exp_sum, q_idx) += qk_new;
                }
            }
        }

        unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
            GET_VECTOR_ELEMENT(exp_sum, q_idx) = sub_group_reduce_add(GET_VECTOR_ELEMENT(exp_sum, q_idx));
        }

        if (sglid < QUERIES_PER_WI) {
            const uint head_idx = GET_MULTIPLE_HEAD_IDX_OR_FIXED_VAL(sglid, 0);
            slm_exp_sum_vals[head_idx * SUBGROUPS_PER_WG + sgid] = GET_VECTOR_ELEMENT(exp_sum, head_idx);
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        exp_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;

        if (sglid < SUBGROUPS_PER_WG) {
            unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
               GET_VECTOR_ELEMENT(exp_sum, q_idx) = slm_exp_sum_vals[q_idx * SUBGROUPS_PER_WG + sglid];
            }
        }

        // Final sum of all exp_sum values
        unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
            GET_VECTOR_ELEMENT(exp_sum, q_idx) = sub_group_reduce_add(GET_VECTOR_ELEMENT(exp_sum, q_idx));
            #ifdef HAS_SINK_INPUT
            if (partition_idx == 0) {
                const uint head_idx = get_global_id(1);
                GET_VECTOR_ELEMENT(exp_sum, q_idx) += (native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(sink_ptr[head_idx]) - GET_VECTOR_ELEMENT(qk_max, q_idx)));
            }
            #endif
        }

        for (uint qk_idx = 0; qk_idx < qk_iters_num; qk_idx++) {
            const uint local_data_idx = qk_idx * (SUBGROUPS_PER_WG * SUBGROUP_SIZE) + sgid * SUBGROUP_SIZE + sglid;
            const uint global_data_idx = swa_start_token + partition_idx * SEQ_LEN_PARTITION_SIZE + qk_idx * (SUBGROUPS_PER_WG * SUBGROUP_SIZE) + sgid * SUBGROUP_SIZE + sglid;

#if (SEQ_LEN_PARTITION_SIZE % (SUBGROUPS_PER_WG * SUBGROUP_SIZE)) == 0
            if (global_data_idx < seq_len) {
#else
            if (global_data_idx < seq_len && local_data_idx < SEQ_LEN_PARTITION_SIZE) {
#endif
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    const uint slm_idx = q_idx * SEQ_LEN_PARTITION_SIZE + local_data_idx;
                    SOFTMAX_ACCUMULATOR_TYPE qk_new = TO_SOFTMAX_ACCUMULATOR_TYPE(slm_qk_vals[slm_idx]) / GET_VECTOR_ELEMENT(exp_sum, q_idx);
                    slm_qk_vals[slm_idx] = qk_new;
                }
            } else if (local_data_idx < SEQ_LEN_PARTITION_SIZE) {
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    slm_qk_vals[q_idx * SEQ_LEN_PARTITION_SIZE + local_data_idx] = 0;
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        {
            // Save temporary exm_sums and max_logits values for each partition_num.
            // Subgroups stride over heads: with small head sizes SUBGROUPS_PER_WG may be smaller than HEADS_PER_WI.
#if HEADS_PER_WI > 1 && HEADS_LEFTOVERS_NUM > 0
            const uint stats_heads_num = iter_heads_num;
#else
            const uint stats_heads_num = HEADS_PER_WI;
#endif
            if (seq_len > SEQ_LEN_PARTITION_SIZE) {
                for (uint q_idx = sgid; q_idx < stats_heads_num; q_idx += SUBGROUPS_PER_WG) {
                    const uint head_idx = GET_MULTIPLE_HEAD_IDX_OR_FIXED_VAL(q_idx, 0);
                    const uint exp_sums_offset = seq_idx * HEADS_NUM * total_partitions_num +
                                                 (head_num_idx + head_idx) * total_partitions_num +
                                                 partition_idx;
                    exp_sums[exp_sums_offset] = GET_VECTOR_ELEMENT(exp_sum, head_idx);

                    const uint max_logits_offset = exp_sums_offset;
                    max_logits[max_logits_offset] = GET_VECTOR_ELEMENT(qk_max, head_idx);
                }
            }

#if PAGED_ATTENTION_SCORES_OUTPUT
#if MULTI_TOKENS_PROCESSING
            // NOTE: scores output with token_type_ids is not tested. A type-1 token saves its whole group range.
            const uint subsequence_idx = gws_subseq_mapping[seq_idx];
            const uint subsequence_start_pos = subsequence_begins[subsequence_idx];
            const uint subsequence_end_pos = subsequence_begins[subsequence_idx + 1];

#if HAS_SCORE_AGGREGATION
            const int scores_offset = cumulative_score_aggregation_sum[subsequence_idx];
            const int window_size = cumulative_score_aggregation_sum[subsequence_idx + 1] - scores_offset;
            const int global_first_row_idx = max((int)subsequence_end_pos - window_size, 0);
            const int local_row_idx = seq_idx - global_first_row_idx;
            const bool save_softmax_results = local_row_idx >= 0;
#else
            const int scores_offset = subsequence_idx;
            const int local_row_idx = 0;
            const bool save_softmax_results = seq_idx == subsequence_end_pos - 1;
#endif
#else
            const uint scores_offset = seq_idx;
            const int local_row_idx = 0;
            const bool save_softmax_results = true;
#endif // MULTI_TOKENS_PROCESSING
            // PagedAttention is supposed to save only last "row" of the QK matrix multiplication,
            // so save SEQ_LEN_PARTITION_SIZE elements for each partition
            if (save_softmax_results) {
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
#if HEADS_LEFTOVERS_NUM > 0
                    if (q_idx >= iter_heads_num)
                        break;
#endif
                    const uint output_offset = (scores_offset + local_row_idx) * HEADS_NUM * total_partitions_num * SEQ_LEN_PARTITION_SIZE +
                                               (head_num_idx + q_idx) * total_partitions_num * SEQ_LEN_PARTITION_SIZE +
                                               partition_idx * SEQ_LEN_PARTITION_SIZE;
                    for (uint i = sgid * SUBGROUP_SIZE + sglid; i < SEQ_LEN_PARTITION_SIZE; i += SUBGROUPS_PER_WG * SUBGROUP_SIZE) {
#if HAS_SCORE_AGGREGATION && MULTI_TOKENS_PROCESSING
                        // In case of multi tokens processing we have to fill the buffer with zeros to guarantee correct result
                        // for reduction operation
                        softmax_results[output_offset + i] = partition_idx * SEQ_LEN_PARTITION_SIZE + i >= seq_len ? SOFTMAX_ACCUMULATOR_VAL_ZERO : slm_qk_vals[q_idx * SEQ_LEN_PARTITION_SIZE + i];
#else
                        softmax_results[output_offset + i] = slm_qk_vals[q_idx * SEQ_LEN_PARTITION_SIZE + i];
#endif
                    }
                }
            }
#endif // PAGED_ATTENTION_SCORES_OUTPUT
        }
    }

    {
        // QK*V calculation
#ifdef USE_DUAL_NIBBLE_V_OPT
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, QUERIES_PER_WI) acc_lo = OUTPUT_VAL_ZERO;
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, QUERIES_PER_WI) acc_hi = OUTPUT_VAL_ZERO;
#else
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, QUERIES_PER_WI) acc = OUTPUT_VAL_ZERO;
#endif

#if SWA_BLOCK_SKIP_ENABLED
        const uint effective_seq_len = seq_len - swa_start_token;
#else
        const uint effective_seq_len = seq_len;
#endif
        const uint partition_seq_len = min(effective_seq_len - partition_idx * SEQ_LEN_PARTITION_SIZE, (uint)SEQ_LEN_PARTITION_SIZE);

#if SG_SCALE_FACTOR > 1
        const uint block_start_idx = (sgid / (SUBGROUPS_PER_WG / SG_SCALE_FACTOR)) * (SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR / SUBGROUP_SIZE);
        const uint block_end_idx = min(block_start_idx + (SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR / SUBGROUP_SIZE), partition_seq_len / SUBGROUP_SIZE);
#else
        const uint block_start_idx = 0;
        const uint block_end_idx = partition_seq_len / SUBGROUP_SIZE;
#endif

        uint blocks_num_per_partition = min(effective_blocks_num - partition_idx * PAGED_ATTENTION_BLOCKS_PER_PARTITION, (uint)PAGED_ATTENTION_BLOCKS_PER_PARTITION);

        uint leftovers = blocks_num_per_partition * PAGED_ATTENTION_BLOCK_SIZE - partition_seq_len;
        if (leftovers != 0) {
            leftovers = PAGED_ATTENTION_BLOCK_SIZE - leftovers;
            blocks_num_per_partition = blocks_num_per_partition - 1;
        }

        const uint start_block_idx = block_indices_begins[subsequence_idx] + swa_start_block + partition_idx * PAGED_ATTENTION_BLOCKS_PER_PARTITION;

        for (uint block_num = block_start_idx; block_num < block_end_idx; block_num++) {
            const uint head_idx = head_num_idx / KV_HEADS_GROUP_SIZE;
            const uint block_offset = block_indices[start_block_idx + block_num] * KV_HEADS_NUM * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE + head_idx * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE;

            const uint value_offset = block_offset + head_size_idx;


#if IS_KV_COMPRESSED
            const uint packed_block_offset = block_indices[start_block_idx + block_num] * KV_HEADS_NUM * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE
                                                + head_idx * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE;
#if IS_INT4_COMPRESSED && !IS_VALUE_U4_TOKEN_MAJOR
            // INT4: per-token embedded scales at end of each token's row
            INPUT0_TYPE* my_token_comp_ptr = (INPUT0_TYPE*)(value_cache + packed_block_offset + sglid * phys_adjusted_v_head_size + phys_v_head_size);
            INPUT0_TYPE comp_scale = my_token_comp_ptr[0];
            INPUT0_TYPE comp_zp = my_token_comp_ptr[1];
#else
            // i8, and the token-major INT4 V page: rows of phys_v_head_size bytes, then the per-token scale and zp arrays.
            const uint value_comp_offset = packed_block_offset + phys_v_head_size * PAGED_ATTENTION_BLOCK_SIZE;
            INPUT0_TYPE* value_comp_ptr = (INPUT0_TYPE*)(value_cache + value_comp_offset);
            INPUT0_TYPE comp_scale = value_comp_ptr[0 + sglid];
            INPUT0_TYPE comp_zp = value_comp_ptr[PAGED_ATTENTION_BLOCK_SIZE + sglid];
#endif

#endif

            #define VALUE_VEC_SIZE SUBGROUP_SIZE
            #define VALUE_UNCOMPRESSED INPUT0_TYPE
            #define VALUE_BLOCK MAKE_VECTOR_TYPE(INPUT2_TYPE, VALUE_VEC_SIZE)
            #define VALUE_BLOCK_UNCOMPRESSED MAKE_VECTOR_TYPE(INPUT0_TYPE, VALUE_VEC_SIZE)
            #define TO_VALUE_UNCOMPRESSED_TYPE(val) CAT(convert_, VALUE_UNCOMPRESSED)(val)
            #define TO_VALUE_BLOCK_UNCOMPRESSED_TYPE(v) CAT(convert_, VALUE_BLOCK_UNCOMPRESSED)(v)


#ifdef USE_DUAL_NIBBLE_V_OPT
            // Dual-nibble: BLOCK_READN reads 1 packed byte per lane (16 contiguous bytes per subgroup)
            // Then unpack both nibbles → 2 dequantized values per lane
            VALUE_BLOCK_UNCOMPRESSED value_vals_lo;
            VALUE_BLOCK_UNCOMPRESSED value_vals_hi;
#if IS_VALUE_U4_TOKEN_MAJOR
            // Split packing: byte c of a row holds head dim c (low nibble) and c + PACKED_V_HEAD_SIZE (high). This lane
            // owns head dims 2 * packed_byte_idx and + 1 (acc_lo / acc_hi), i.e. bytes v_tm_byte and + 1, both low
            // nibbles or both high (PACKED_V_HEAD_SIZE == V_HEAD_SIZE / 2 is even under USE_DUAL_NIBBLE_V_OPT).
            const uint v_tm_byte = (2 * packed_byte_idx) % PACKED_V_HEAD_SIZE;
            const uint v_tm_shift = (2 * packed_byte_idx) < PACKED_V_HEAD_SIZE ? 0 : 4;
            unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                const uchar2 packed_pair = vload2(0, (const __global uchar*)value_cache + packed_block_offset + i * phys_v_head_size + v_tm_byte);
                value_vals_lo[i] = (TO_VALUE_UNCOMPRESSED_TYPE((packed_pair.s0 >> v_tm_shift) & 0x0F) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
                value_vals_hi[i] = (TO_VALUE_UNCOMPRESSED_TYPE((packed_pair.s1 >> v_tm_shift) & 0x0F) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
            }
#else
            unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                INPUT2_TYPE packed_byte = BLOCK_READN(INPUT2_TYPE, 1, value_cache, packed_block_offset + i * phys_adjusted_v_head_size + packed_byte_idx);
                MAKE_VECTOR_TYPE(char, U4_ELEMS_PER_BYTE) buff = unpack_to_char(*(uint4x2_t *)&packed_byte);
                value_vals_lo[i] = (TO_VALUE_UNCOMPRESSED_TYPE(buff.s0) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
                value_vals_hi[i] = (TO_VALUE_UNCOMPRESSED_TYPE(buff.s1) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
            }
#endif

            unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                OUTPUT_TYPE qk_val = slm_qk_vals[q_idx * SEQ_LEN_PARTITION_SIZE + block_num * PAGED_ATTENTION_BLOCK_SIZE + sglid];

                unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                    GET_VECTOR_ELEMENT(acc_lo, q_idx) = mad(sub_group_broadcast(qk_val, i), value_vals_lo[i], GET_VECTOR_ELEMENT(acc_lo, q_idx));
                    GET_VECTOR_ELEMENT(acc_hi, q_idx) = mad(sub_group_broadcast(qk_val, i), value_vals_hi[i], GET_VECTOR_ELEMENT(acc_hi, q_idx));
                }
            }

#elif IS_KV_COMPRESSED && IS_INT4_COMPRESSED
            // INT4 adjacent packing: V layout [blocks, heads, block_size, packed_head+scales]
            // packed_byte = head_size_idx/2, nibble = head_size_idx%2
            // Token stride = phys_adjusted_v_head_size
            VALUE_BLOCK v_vals_packed;
#if IS_VALUE_U4_TOKEN_MAJOR
            // Split packing (token-major V page): head dim d is the low nibble of byte d, or the high nibble of byte
            // d - PACKED_V_HEAD_SIZE; rows are phys_v_head_size bytes.
            const uint v_tm_byte = head_size_idx < PACKED_V_HEAD_SIZE ? head_size_idx : head_size_idx - PACKED_V_HEAD_SIZE;
            const uint v_tm_shift = head_size_idx < PACKED_V_HEAD_SIZE ? 0 : 4;
            unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                const uchar packed_val = ((const __global uchar*)value_cache)[packed_block_offset + i * phys_v_head_size + v_tm_byte];
                v_vals_packed[i] = (packed_val >> v_tm_shift) & 0x0F;
            }
#else
            const uint packed_byte_idx = head_size_idx / 2;
            const uint nibble_sel = head_size_idx & 1;

            unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                uint token_offset = packed_block_offset + i * phys_adjusted_v_head_size + packed_byte_idx;
                char packed_val = value_cache[token_offset];
                MAKE_VECTOR_TYPE(char, U4_ELEMS_PER_BYTE) buff = unpack_to_char(*(uint4x2_t *)&packed_val);
                v_vals_packed[i] = (nibble_sel == 0) ? buff.s0 : buff.s1;
            }
#endif

            VALUE_BLOCK_UNCOMPRESSED value_vals;
            unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                value_vals[i] = (TO_VALUE_UNCOMPRESSED_TYPE(v_vals_packed[i]) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
            }

            unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                OUTPUT_TYPE qk_val = slm_qk_vals[q_idx * SEQ_LEN_PARTITION_SIZE + block_num * PAGED_ATTENTION_BLOCK_SIZE + sglid];

                unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                    GET_VECTOR_ELEMENT(acc, q_idx) = mad(sub_group_broadcast(qk_val, i), value_vals[i], GET_VECTOR_ELEMENT(acc, q_idx));
                }
            }

#else  // !(IS_KV_COMPRESSED && IS_INT4_COMPRESSED) and !USE_DUAL_NIBBLE_V_OPT
            VALUE_BLOCK v_vals_packed;
            unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                v_vals_packed[i] = BLOCK_READN(INPUT2_TYPE, 1, value_cache, value_offset + i * V_HEAD_SIZE);
            }

#if IS_KV_COMPRESSED
            VALUE_BLOCK_UNCOMPRESSED value_vals;
            unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                value_vals[i] = (TO_VALUE_UNCOMPRESSED_TYPE(v_vals_packed[i]) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
            }
#else
            VALUE_BLOCK_UNCOMPRESSED value_vals = TO_VALUE_BLOCK_UNCOMPRESSED_TYPE(v_vals_packed);
#endif

            unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                OUTPUT_TYPE qk_val = slm_qk_vals[q_idx * SEQ_LEN_PARTITION_SIZE + block_num * PAGED_ATTENTION_BLOCK_SIZE + sglid];

                unroll_for (uint i = 0; i < VALUE_VEC_SIZE; i++) {
                    GET_VECTOR_ELEMENT(acc, q_idx) = mad(sub_group_broadcast(qk_val, i), value_vals[i], GET_VECTOR_ELEMENT(acc, q_idx));
                }
            }
#endif
        }

#if SG_SCALE_FACTOR > 1
        if (sgid >= SUBGROUPS_PER_WG / SG_SCALE_FACTOR) {
#endif
        if (leftovers != 0) {
            const uint head_idx = head_num_idx / KV_HEADS_GROUP_SIZE;
            const uint last_block_idx = start_block_idx + blocks_num_per_partition;
            const uint block_offset = block_indices[last_block_idx] * KV_HEADS_NUM * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE + head_idx * ADJUSTED_V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE;
            const uint value_offset = block_offset + head_size_idx;

#ifdef USE_DUAL_NIBBLE_V_OPT
            const uint packed_block_offset = block_indices[last_block_idx] * KV_HEADS_NUM * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE
                                                + head_idx * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE;

#if IS_VALUE_U4_TOKEN_MAJOR
            // Token-major V page: per-token scale and zp arrays after the data (see the main loop above).
            const __global INPUT0_TYPE* v_comp_ptr = (const __global INPUT0_TYPE*)(value_cache + packed_block_offset + phys_v_head_size * PAGED_ATTENTION_BLOCK_SIZE);
            INPUT0_TYPE comp_scale = v_comp_ptr[sglid];
            INPUT0_TYPE comp_zp = v_comp_ptr[PAGED_ATTENTION_BLOCK_SIZE + sglid];
            const uint v_tm_byte = (2 * packed_byte_idx) % PACKED_V_HEAD_SIZE;
            const uint v_tm_shift = (2 * packed_byte_idx) < PACKED_V_HEAD_SIZE ? 0 : 4;
#else
            // INT4: per-token embedded scales
            INPUT0_TYPE* my_token_comp_ptr = (INPUT0_TYPE*)(value_cache + packed_block_offset + sglid * phys_adjusted_v_head_size + phys_v_head_size);
            INPUT0_TYPE comp_scale = my_token_comp_ptr[0];
            INPUT0_TYPE comp_zp = my_token_comp_ptr[1];
#endif

            MAKE_VECTOR_TYPE(OUTPUT_TYPE, QUERIES_PER_WI) qk_val;
            unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                GET_VECTOR_ELEMENT(qk_val, q_idx) = slm_qk_vals[q_idx * SEQ_LEN_PARTITION_SIZE + blocks_num_per_partition * PAGED_ATTENTION_BLOCK_SIZE + sglid];
            }
            for (uint i = 0; i < leftovers; i++) {
#if IS_VALUE_U4_TOKEN_MAJOR
                const uchar2 packed_pair = vload2(0, (const __global uchar*)value_cache + packed_block_offset + i * phys_v_head_size + v_tm_byte);
                INPUT0_TYPE val_lo = (CAT(convert_, INPUT0_TYPE)((packed_pair.s0 >> v_tm_shift) & 0x0F) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
                INPUT0_TYPE val_hi = (CAT(convert_, INPUT0_TYPE)((packed_pair.s1 >> v_tm_shift) & 0x0F) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
#else
                // Dual-nibble: BLOCK_READN reads 1 packed byte per lane
                INPUT2_TYPE packed_val = BLOCK_READN(INPUT2_TYPE, 1, value_cache, packed_block_offset + i * phys_adjusted_v_head_size + packed_byte_idx);
                MAKE_VECTOR_TYPE(char, U4_ELEMS_PER_BYTE) buff = unpack_to_char(*(uint4x2_t *)&packed_val);
                INPUT0_TYPE val_lo = (CAT(convert_, INPUT0_TYPE)(buff.s0) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
                INPUT0_TYPE val_hi = (CAT(convert_, INPUT0_TYPE)(buff.s1) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
#endif

                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    GET_VECTOR_ELEMENT(acc_lo, q_idx) = mad(sub_group_broadcast(GET_VECTOR_ELEMENT(qk_val, q_idx), i), val_lo, GET_VECTOR_ELEMENT(acc_lo, q_idx));
                    GET_VECTOR_ELEMENT(acc_hi, q_idx) = mad(sub_group_broadcast(GET_VECTOR_ELEMENT(qk_val, q_idx), i), val_hi, GET_VECTOR_ELEMENT(acc_hi, q_idx));
                }
            }

#else  // !USE_DUAL_NIBBLE_V_OPT

#if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
            const uint packed_block_offset = block_indices[last_block_idx] * KV_HEADS_NUM * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE
                                                + head_idx * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE;

    #if IS_VALUE_U4_TOKEN_MAJOR
            // Token-major V page: per-token scale and zp arrays after the data (see the main loop above).
            const __global INPUT0_TYPE* v_comp_ptr = (const __global INPUT0_TYPE*)(value_cache + packed_block_offset + phys_v_head_size * PAGED_ATTENTION_BLOCK_SIZE);
            INPUT0_TYPE comp_scale = v_comp_ptr[sglid];
            INPUT0_TYPE comp_zp = v_comp_ptr[PAGED_ATTENTION_BLOCK_SIZE + sglid];
    #else
            // INT4: per-token embedded scales
            INPUT0_TYPE* my_token_comp_ptr = (INPUT0_TYPE*)(value_cache + packed_block_offset + sglid * phys_adjusted_v_head_size + phys_v_head_size);
            INPUT0_TYPE comp_scale = my_token_comp_ptr[0];
            INPUT0_TYPE comp_zp = my_token_comp_ptr[1];
    #endif
#elif IS_KV_COMPRESSED && !IS_INT4_COMPRESSED
            const uint value_comp_offset = block_offset + V_HEAD_SIZE * PAGED_ATTENTION_BLOCK_SIZE;
            INPUT0_TYPE* value_comp_ptr = (INPUT0_TYPE*)(value_cache + value_comp_offset);
            INPUT0_TYPE comp_scale = value_comp_ptr[0 + sglid];
            INPUT0_TYPE comp_zp = value_comp_ptr[PAGED_ATTENTION_BLOCK_SIZE + sglid];
#endif

            MAKE_VECTOR_TYPE(OUTPUT_TYPE, QUERIES_PER_WI) qk_val;
            unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                GET_VECTOR_ELEMENT(qk_val, q_idx) = slm_qk_vals[q_idx * SEQ_LEN_PARTITION_SIZE + blocks_num_per_partition * PAGED_ATTENTION_BLOCK_SIZE + sglid];
            }
            for (uint i = 0; i < leftovers; i++) {
#if IS_VALUE_U4_TOKEN_MAJOR
                // Split packing (token-major V page), as in the main loop above.
                const uint v_tm_byte = head_size_idx < PACKED_V_HEAD_SIZE ? head_size_idx : head_size_idx - PACKED_V_HEAD_SIZE;
                const uint v_tm_shift = head_size_idx < PACKED_V_HEAD_SIZE ? 0 : 4;
                const uchar packed_value = ((const __global uchar*)value_cache)[packed_block_offset + i * phys_v_head_size + v_tm_byte];
                INPUT2_TYPE value_packed = (packed_value >> v_tm_shift) & 0x0F;
#elif IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                // INT4 adjacent packing: scalar read of packed byte + nibble selection
                const uint packed_byte_idx = head_size_idx / 2;
                const uint nibble_sel = head_size_idx & 1;
                uint token_offset = packed_block_offset + i * phys_adjusted_v_head_size + packed_byte_idx;
                char packed_value = value_cache[token_offset];
                MAKE_VECTOR_TYPE(char, U4_ELEMS_PER_BYTE) buff = unpack_to_char(*(uint4x2_t *)&packed_value);
                INPUT2_TYPE value_packed = (nibble_sel == 0) ? buff.s0 : buff.s1;

#else  // !(IS_KV_COMPRESSED && IS_INT4_COMPRESSED)
                INPUT2_TYPE value_packed = BLOCK_READN(INPUT2_TYPE, 1, value_cache, value_offset + i * V_HEAD_SIZE);

#endif  // !(IS_KV_COMPRESSED && IS_INT4_COMPRESSED)

#if IS_KV_COMPRESSED
                #define VALUE_UNCOMPRESSED INPUT0_TYPE
                #define TO_VALUE_UNCOMPRESSED_TYPE(val) CAT(convert_, VALUE_UNCOMPRESSED)(val)
                VALUE_UNCOMPRESSED value_val = (TO_VALUE_UNCOMPRESSED_TYPE(value_packed) - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
#else
                VALUE_UNCOMPRESSED value_val = value_packed;
#endif
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    GET_VECTOR_ELEMENT(acc, q_idx) = mad(sub_group_broadcast(GET_VECTOR_ELEMENT(qk_val, q_idx), i), value_val, GET_VECTOR_ELEMENT(acc, q_idx));
                }
            }
#endif  // !USE_DUAL_NIBBLE_V_OPT
        }


#if SG_SCALE_FACTOR > 1
        }
#endif

#if SG_SCALE_FACTOR > 1
        // Reuse slm_qk_vals SLM to sum-up results between two sets of subgroups
        __local OUTPUT_TYPE* tmp_reduction_slm_mem = (__local OUTPUT_TYPE*)&slm_qk_vals[0];
        if ((partition_seq_len > (SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR)) || (leftovers != 0)) {
            barrier(CLK_LOCAL_MEM_FENCE);

            if (sgid >= SUBGROUPS_PER_WG / SG_SCALE_FACTOR) {
#ifdef USE_DUAL_NIBBLE_V_OPT
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    tmp_reduction_slm_mem[q_idx * V_HEAD_SIZE + packed_byte_idx * 2] = GET_VECTOR_ELEMENT(acc_lo, q_idx);
                    tmp_reduction_slm_mem[q_idx * V_HEAD_SIZE + packed_byte_idx * 2 + 1] = GET_VECTOR_ELEMENT(acc_hi, q_idx);
                }
#else
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    tmp_reduction_slm_mem[q_idx * V_HEAD_SIZE + head_size_idx] = GET_VECTOR_ELEMENT(acc, q_idx);
                }
#endif
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            if (sgid < SUBGROUPS_PER_WG / SG_SCALE_FACTOR) {
#ifdef USE_DUAL_NIBBLE_V_OPT
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    GET_VECTOR_ELEMENT(acc_lo, q_idx) += tmp_reduction_slm_mem[q_idx * V_HEAD_SIZE + packed_byte_idx * 2];
                    GET_VECTOR_ELEMENT(acc_hi, q_idx) += tmp_reduction_slm_mem[q_idx * V_HEAD_SIZE + packed_byte_idx * 2 + 1];
                }
#else
                unroll_for (uint q_idx = 0; q_idx < QUERIES_PER_WI; q_idx++) {
                    GET_VECTOR_ELEMENT(acc, q_idx) += tmp_reduction_slm_mem[q_idx * V_HEAD_SIZE + head_size_idx];
                }
#endif
            }
        }
#endif

#if SG_SCALE_FACTOR > 1
        if (sgid < SUBGROUPS_PER_WG / SG_SCALE_FACTOR) {
#endif

#ifdef USE_DUAL_NIBBLE_V_OPT
        if (effective_seq_len > SEQ_LEN_PARTITION_SIZE && total_partitions_num > 1) {
            unroll_for (uint q_idx = 0; q_idx < HEADS_PER_WI; q_idx++) {
#if HEADS_LEFTOVERS_NUM > 0
                if (q_idx >= iter_heads_num)
                    break;
#endif
                const uint base_offset = seq_idx * (HEADS_NUM * V_HEAD_SIZE * total_partitions_num) +
                                         (head_num_idx + q_idx) * (V_HEAD_SIZE * total_partitions_num) +
                                         partition_idx * V_HEAD_SIZE;

                tmp_out[base_offset + packed_byte_idx * 2] = GET_VECTOR_ELEMENT(acc_lo, q_idx);
                tmp_out[base_offset + packed_byte_idx * 2 + 1] = GET_VECTOR_ELEMENT(acc_hi, q_idx);
            }
        } else {
            unroll_for (uint q_idx = 0; q_idx < HEADS_PER_WI; q_idx++) {
#if HEADS_LEFTOVERS_NUM > 0
                if (q_idx >= iter_heads_num)
                    break;
#endif
                const uint base_offset = seq_idx * (HEADS_NUM * V_HEAD_SIZE) +
                                         (head_num_idx + q_idx) * V_HEAD_SIZE;

                output[base_offset + packed_byte_idx * 2] = GET_VECTOR_ELEMENT(acc_lo, q_idx);
                output[base_offset + packed_byte_idx * 2 + 1] = GET_VECTOR_ELEMENT(acc_hi, q_idx);
            }
        }
#else  // !USE_DUAL_NIBBLE_V_OPT
        if (effective_seq_len > SEQ_LEN_PARTITION_SIZE && total_partitions_num > 1) {
            unroll_for (uint q_idx = 0; q_idx < HEADS_PER_WI; q_idx++) {
#if HEADS_LEFTOVERS_NUM > 0
                if (q_idx >= iter_heads_num)
                    break;
#endif
                const uint tmp_out_offset = seq_idx * (HEADS_NUM * V_HEAD_SIZE * total_partitions_num) +
                                            (head_num_idx + q_idx) * (V_HEAD_SIZE * total_partitions_num) +
                                            partition_idx * V_HEAD_SIZE +
                                            sgid * SUBGROUP_SIZE +
                                            sglid;

                tmp_out[tmp_out_offset] = GET_VECTOR_ELEMENT(acc, q_idx);
            }
        } else {
            unroll_for (uint q_idx = 0; q_idx < HEADS_PER_WI; q_idx++) {
#if HEADS_LEFTOVERS_NUM > 0
                if (q_idx >= iter_heads_num)
                    break;
#endif
                const uint output_offset = seq_idx * (HEADS_NUM * V_HEAD_SIZE) +
                                           (head_num_idx + q_idx) * V_HEAD_SIZE +
                                           sgid * SUBGROUP_SIZE +
                                           sglid;

                output[output_offset] = GET_VECTOR_ELEMENT(acc, q_idx);
            }
        }
#endif  // !USE_DUAL_NIBBLE_V_OPT

#if SG_SCALE_FACTOR > 1
        }
#endif
    }
}

#endif

#ifdef SDPA_STAGE_1

#if SOFTMAX_ACCUMULATOR_TYPE_SIZE == 4
#define REG_VERSION_MAX_VALUES_PER_WI 24
#elif SOFTMAX_ACCUMULATOR_TYPE_SIZE == 2
#define REG_VERSION_MAX_VALUES_PER_WI 48
#else
#error Unexpected SOFTMAX_ACCUMULATOR data type size
#endif

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(pa_sdpa_finalization_stage)(
#if HAS_TOKEN_TYPE_IDS && MULTI_TOKENS_PROCESSING
    OPTIONAL_SHAPE_INFO_ARG
#endif
    const __global INPUT3_TYPE* past_lens,
#if MULTI_TOKENS_PROCESSING
    const __global INPUT6_TYPE* subsequence_begins,
#endif
#if HAS_TOKEN_TYPE_IDS && MULTI_TOKENS_PROCESSING
    const __global int* token_type_ids,
#endif
    __global OUTPUT_TYPE* output,
#if PAGED_ATTENTION_SCORES_OUTPUT
    __global SOFTMAX_ACCUMULATOR_TYPE* softmax_results,
    const __global int* subsequence_offsets,
#if HAS_SCORE_AGGREGATION
    const __global int* cumulative_score_aggregation_sum,
#endif
#endif
    const __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
    const __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
    const __global OUTPUT_TYPE* tmp_out,
#if MULTI_TOKENS_PROCESSING
    const __global int* gws_subseq_mapping,
#endif
    const uint total_partitions_num) {
    const uint seq_idx = get_global_id(0);
    const uint head_num_idx = get_global_id(1);
    const uint head_size_idx = get_global_id(2);
    const uint sglid = get_sub_group_local_id();

#if MULTI_TOKENS_PROCESSING
    const int subsequence_idx = gws_subseq_mapping[seq_idx];
    const int subsequence_begin = subsequence_begins[subsequence_idx];
#if HAS_TOKEN_TYPE_IDS
    // same as the main kernel
    uint seq_len = past_lens[subsequence_idx] + 1 + (seq_idx - subsequence_begin);
    if (TT_PRESENT && token_type_ids[seq_idx] == 1) {
        const int subsequence_end = subsequence_begins[subsequence_idx + 1];
        seq_len = past_lens[subsequence_idx] + (FUNC_CALL(pa_bidir_group_end)(token_type_ids, seq_idx, subsequence_end) - subsequence_begin);
    }
#else
    const uint seq_len = past_lens[subsequence_idx] + 1 + (seq_idx - subsequence_begin);
#endif
#else
    const uint seq_len = past_lens[seq_idx] + 1;
#endif

#if SWA_BLOCK_SKIP_ENABLED
#if MULTI_TOKENS_PROCESSING
    const uint swa_start_block = SWA_START_BLOCK(past_lens[subsequence_idx] + 1);
#else
    const uint swa_start_block = SWA_START_BLOCK(seq_len);
#endif
    const uint effective_seq_len = seq_len - swa_start_block * PAGED_ATTENTION_BLOCK_SIZE;
#else
    const uint effective_seq_len = seq_len;
#endif
    const uint num_of_partitions = min((uint)CEIL_DIV(effective_seq_len, SEQ_LEN_PARTITION_SIZE), total_partitions_num);

    if (num_of_partitions <= 1) {
        /* Short path, no need any actions for currently processing sequence */
        return;
    } else if (num_of_partitions <= SUBGROUP_SIZE * REG_VERSION_MAX_VALUES_PER_WI) {
        /* Registers kernel version, can handle up to SEQ_LEN_PARTITION_SIZE(256) * SUBGROUP_SIZE(16) * REG_VERSION_MAX_VALUES_PER_WI(24) = 98304 tokens */
        SOFTMAX_ACCUMULATOR_TYPE exp_sum[REG_VERSION_MAX_VALUES_PER_WI] = {SOFTMAX_ACCUMULATOR_VAL_ZERO};
        SOFTMAX_ACCUMULATOR_TYPE max_logit[REG_VERSION_MAX_VALUES_PER_WI] = {SOFTMAX_ACCUMULATOR_VAL_MIN};
        SOFTMAX_ACCUMULATOR_TYPE local_exp_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;
        SOFTMAX_ACCUMULATOR_TYPE local_max_logit = SOFTMAX_ACCUMULATOR_VAL_MIN;

        const uint iters_num = CEIL_DIV(num_of_partitions, SUBGROUP_SIZE);
        for (uint i = 0; i < iters_num; i++) {
            const uint partition_idx = i * SUBGROUP_SIZE + sglid;
            const uint exp_sums_offset = seq_idx * HEADS_NUM * total_partitions_num +
                                         head_num_idx * total_partitions_num + partition_idx;
            const uint max_logit_offset = exp_sums_offset;

            if (partition_idx < num_of_partitions) {
                exp_sum[i] = exp_sums[exp_sums_offset];
                max_logit[i] = max_logits[max_logit_offset];
                local_max_logit = SOFTMAX_ACCUMULATOR_MAX_FUNC(local_max_logit, max_logit[i]);
            }
        }

        SOFTMAX_ACCUMULATOR_TYPE global_max = sub_group_reduce_max(local_max_logit);

        // Update exp_sum with respect to the global maximum
        for (uint i = 0; i < iters_num; i++) {
            const uint partition_idx = i * SUBGROUP_SIZE + sglid;
            if (partition_idx < num_of_partitions) {
                exp_sum[i] = exp_sum[i] * native_exp(max_logit[i] - global_max);
                local_exp_sum += exp_sum[i];
            }
        }

        SOFTMAX_ACCUMULATOR_TYPE global_sum = sub_group_reduce_add(local_exp_sum);

        SOFTMAX_ACCUMULATOR_TYPE acc = 0.0f;
        for (uint partition_num = 0; partition_num < num_of_partitions; partition_num++) {
            const uint tmp_out_offset = seq_idx * (HEADS_NUM * total_partitions_num * V_HEAD_SIZE) +
                                        head_num_idx * (total_partitions_num * V_HEAD_SIZE) +
                                        partition_num * V_HEAD_SIZE +
                                        head_size_idx;
            OUTPUT_TYPE out_val = tmp_out[tmp_out_offset];
            acc += TO_SOFTMAX_ACCUMULATOR_TYPE(out_val) * TO_SOFTMAX_ACCUMULATOR_TYPE(sub_group_broadcast(exp_sum[partition_num / SUBGROUP_SIZE], partition_num % SUBGROUP_SIZE)) / TO_SOFTMAX_ACCUMULATOR_TYPE(global_sum);
        }
        const uint out_offset = seq_idx * (HEADS_NUM * V_HEAD_SIZE) +
                                head_num_idx * V_HEAD_SIZE +
                                head_size_idx;

        output[out_offset] = TO_OUTPUT_TYPE(acc);
    } else {
        /* Global memory kernel version, can handle any number of tokens */
        SOFTMAX_ACCUMULATOR_TYPE local_exp_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;
        SOFTMAX_ACCUMULATOR_TYPE local_max_logit = SOFTMAX_ACCUMULATOR_VAL_MIN;

        const uint iters_num = CEIL_DIV(num_of_partitions, SUBGROUP_SIZE);
        for (uint i = 0; i < iters_num; i++) {
            const uint partition_idx = i * SUBGROUP_SIZE + sglid;
            const uint max_logit_offset = seq_idx * HEADS_NUM * total_partitions_num +
                                          head_num_idx * total_partitions_num + partition_idx;

            if (partition_idx < num_of_partitions) {
                local_max_logit = SOFTMAX_ACCUMULATOR_MAX_FUNC(local_max_logit, max_logits[max_logit_offset]);
            }
        }

        SOFTMAX_ACCUMULATOR_TYPE global_max = sub_group_reduce_max(local_max_logit);

        // Calculate global sum
        for (uint i = 0; i < iters_num; i++) {
            const uint partition_idx = i * SUBGROUP_SIZE + sglid;
            const uint exp_sums_offset = seq_idx * HEADS_NUM * total_partitions_num +
                                         head_num_idx * total_partitions_num + partition_idx;
            const uint max_logit_offset = exp_sums_offset;

            if (partition_idx < num_of_partitions) {
                local_exp_sum += exp_sums[exp_sums_offset] * native_exp(max_logits[max_logit_offset] - global_max);
            }
        }

        SOFTMAX_ACCUMULATOR_TYPE global_sum = sub_group_reduce_add(local_exp_sum);

        SOFTMAX_ACCUMULATOR_TYPE acc = 0.0f;
        for (uint partition_num = 0; partition_num < num_of_partitions; partition_num++) {
            const uint tmp_out_offset = seq_idx * (HEADS_NUM * total_partitions_num * V_HEAD_SIZE) +
                                        head_num_idx * (total_partitions_num * V_HEAD_SIZE) +
                                        partition_num * V_HEAD_SIZE +
                                        head_size_idx;

            const uint exp_sums_offset = seq_idx * HEADS_NUM * total_partitions_num +
                                         head_num_idx * total_partitions_num + partition_num;
            const uint max_logit_offset = exp_sums_offset;

            SOFTMAX_ACCUMULATOR_TYPE new_exp_sum = exp_sums[exp_sums_offset] * native_exp(max_logits[max_logit_offset] - global_max);

            OUTPUT_TYPE out_val = tmp_out[tmp_out_offset];
            acc += TO_SOFTMAX_ACCUMULATOR_TYPE(out_val) * new_exp_sum / TO_SOFTMAX_ACCUMULATOR_TYPE(global_sum);
        }
        const uint out_offset = seq_idx * (HEADS_NUM * V_HEAD_SIZE) +
                                head_num_idx * V_HEAD_SIZE +
                                head_size_idx;

        output[out_offset] = TO_OUTPUT_TYPE(acc);
    }
}

#endif

#ifdef SDPA_STAGE_2
#define MAX_PARTITIONS_NUM 128

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(pa_sdpa_scores_calculation)(
    const __global INPUT3_TYPE* past_lens,
    const __global INPUT6_TYPE* subsequence_begins,
    __global OUTPUT1_TYPE* scores_output,
    const __global SOFTMAX_ACCUMULATOR_TYPE* softmax_output,
    const __global int* subsequence_offsets,
#if HAS_SCORE_AGGREGATION
    const __global int* cumulative_score_aggregation_sum,
#endif
    const __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
    const __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
    const __global OUTPUT_TYPE* tmp_out,
    const uint is_mixed_mode) {
    const uint subsequence_idx = get_global_id(2);
    const uint partition_global_idx = get_global_id(0);
    const uint local_id = get_local_id(0);
    const uint partition_idx = get_group_id(0);
    const uint partition_size = get_local_size(0);
    const uint max_seq_len = get_global_size(0);
    const uint max_partitions_num = get_num_groups(0);
    const uint sgid = get_sub_group_id();
    const uint sgid_num = get_num_sub_groups();
    const uint sglid = get_sub_group_local_id();

    const int subsequence_begin = subsequence_begins[subsequence_idx];
    const int subsequence_end = subsequence_begins[subsequence_idx + 1];
    const uint seq_len = (subsequence_end - subsequence_begin) + past_lens[subsequence_idx];

    const uint num_of_partitions = min((uint)CEIL_DIV(seq_len, partition_size), max_partitions_num);

    if (partition_idx >= num_of_partitions)
        return;

    __local SOFTMAX_ACCUMULATOR_TYPE slm_exp_sums[HEADS_NUM];
    __local SOFTMAX_ACCUMULATOR_TYPE slm_global_exp_sum[HEADS_NUM];

    SOFTMAX_ACCUMULATOR_TYPE total_score = SOFTMAX_ACCUMULATOR_VAL_ZERO;
    if (seq_len <= partition_size) {
#if HAS_SCORE_AGGREGATION
        const int scores_offset = cumulative_score_aggregation_sum[subsequence_idx];
        const int window_size = cumulative_score_aggregation_sum[subsequence_idx + 1] - scores_offset;
#else
        const int scores_offset = subsequence_idx;
        const int window_size = 1;
#endif
        // If seq_len is less than the partition size, just reduce the results over the heads and window size
        for (uint score_row_idx = 0; score_row_idx < window_size; score_row_idx++) {
            for (uint head_idx = 0; head_idx < HEADS_NUM; head_idx++) {
                const uint input_offset = (scores_offset + score_row_idx) * HEADS_NUM * max_seq_len +
                                          head_idx * max_seq_len + partition_global_idx;
                SOFTMAX_ACCUMULATOR_TYPE softmax_value = softmax_output[input_offset];
                total_score += softmax_value;
            }
        }
    } else if (seq_len <= partition_size * MAX_PARTITIONS_NUM) {
        // Optimized version for longer prompts (up to partition_size * MAX_PARTITIONS_NUM, ~64K tokens)

#if HAS_SCORE_AGGREGATION
        const int scores_offset = cumulative_score_aggregation_sum[subsequence_idx];
        const int window_size = cumulative_score_aggregation_sum[subsequence_idx + 1] - scores_offset;
#else
        const int scores_offset = subsequence_idx;
        const int window_size = 1;
#endif
        for (uint score_row_idx = 0; score_row_idx < window_size; score_row_idx++) {
            // Depending on the previous kernel exp_sums and max_logits might have different structure:
            // For ordinary 1st and 2nd token kernels, there is only a single entry per subsequence.
            // However, for mixed mode execution, exp_sums and max_logits include information for all
            // tokens of each subsequence, but only the last one is needed for score calculation.
            const uint subsequence_pos = is_mixed_mode ? subsequence_end - window_size + score_row_idx : scores_offset + score_row_idx;

            for (uint head_idx = sgid; head_idx < HEADS_NUM; head_idx += sgid_num) {
                SOFTMAX_ACCUMULATOR_TYPE max_logit[MAX_PARTITIONS_NUM / SUBGROUP_SIZE];
                SOFTMAX_ACCUMULATOR_TYPE exp_sum[MAX_PARTITIONS_NUM / SUBGROUP_SIZE];

                const uint exp_sums_offset = subsequence_pos * HEADS_NUM * max_partitions_num + head_idx * max_partitions_num;
                for (int i = 0; i < num_of_partitions / SUBGROUP_SIZE; i++) {
                    max_logit[i] = max_logits[exp_sums_offset + i * SUBGROUP_SIZE + sglid];
                    exp_sum[i] = exp_sums[exp_sums_offset + i * SUBGROUP_SIZE + sglid];
                }

                const uint partitions_leftovers = num_of_partitions % SUBGROUP_SIZE;
                if (partitions_leftovers != 0) {
                    const uint idx = num_of_partitions / SUBGROUP_SIZE;
                    max_logit[idx] = sglid >= partitions_leftovers ? SOFTMAX_ACCUMULATOR_VAL_MIN : max_logits[exp_sums_offset + idx * SUBGROUP_SIZE + sglid];
                    exp_sum[idx] = sglid >= partitions_leftovers ? SOFTMAX_ACCUMULATOR_VAL_ZERO : exp_sums[exp_sums_offset + idx * SUBGROUP_SIZE + sglid];
                }

                SOFTMAX_ACCUMULATOR_TYPE global_max_logit = max_logit[0];
                for (uint i = 1; i < CEIL_DIV(num_of_partitions, SUBGROUP_SIZE); i++) {
                    global_max_logit = SOFTMAX_ACCUMULATOR_MAX_FUNC(global_max_logit, max_logit[i]);
                }

                global_max_logit = sub_group_reduce_max(global_max_logit);

                SOFTMAX_ACCUMULATOR_TYPE global_exp_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;
                for (uint i = 0; i < CEIL_DIV(num_of_partitions, SUBGROUP_SIZE); i++) {
                    SOFTMAX_ACCUMULATOR_TYPE adjusted_exp_sum = exp_sum[i] * native_exp(max_logit[i] - global_max_logit);
                    if (i * SUBGROUP_SIZE + sglid == partition_idx)
                        slm_exp_sums[head_idx] = adjusted_exp_sum;
                    global_exp_sum += adjusted_exp_sum;
                }

                global_exp_sum = sub_group_reduce_add(global_exp_sum);

                slm_global_exp_sum[head_idx] = global_exp_sum;
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            for (uint head_idx = 0; head_idx < HEADS_NUM; head_idx++) {
                SOFTMAX_ACCUMULATOR_TYPE adjusted_exp_sum = slm_exp_sums[head_idx];
                SOFTMAX_ACCUMULATOR_TYPE global_exp_sum = slm_global_exp_sum[head_idx];

                const uint input_offset = (scores_offset + score_row_idx) * HEADS_NUM * max_seq_len +
                                          head_idx * max_seq_len +
                                          partition_global_idx;
                SOFTMAX_ACCUMULATOR_TYPE softmax_value = softmax_output[input_offset];

                softmax_value = softmax_value * adjusted_exp_sum / global_exp_sum;
                total_score += softmax_value;
            }
        }
    } else {
        // Non optimized fallback version
#if HAS_SCORE_AGGREGATION
        const int scores_offset = cumulative_score_aggregation_sum[subsequence_idx];
        const int window_size = cumulative_score_aggregation_sum[subsequence_idx + 1] - scores_offset;
#else
        const int scores_offset = subsequence_idx;
        const int window_size = 1;
#endif
        for (uint score_row_idx = 0; score_row_idx < window_size; score_row_idx++) {
            const uint subsequence_pos = is_mixed_mode ? subsequence_end - window_size + score_row_idx : subsequence_idx;
            for (uint head_idx = 0; head_idx < HEADS_NUM; head_idx++) {
                SOFTMAX_ACCUMULATOR_TYPE global_max_logit = SOFTMAX_ACCUMULATOR_VAL_MIN;
                const uint max_logits_base_offset = subsequence_pos * HEADS_NUM * max_partitions_num + head_idx * max_partitions_num;
                for (uint i = 0; i < CEIL_DIV(num_of_partitions, SUBGROUP_SIZE); i++) {
                    const uint partition_offset = i * SUBGROUP_SIZE + sglid;
                    SOFTMAX_ACCUMULATOR_TYPE max_logit = partition_offset >= num_of_partitions ? SOFTMAX_ACCUMULATOR_VAL_MIN : max_logits[max_logits_base_offset + partition_offset];
                    global_max_logit = SOFTMAX_ACCUMULATOR_MAX_FUNC(global_max_logit, max_logit);
                }

                global_max_logit = sub_group_reduce_max(global_max_logit);

                SOFTMAX_ACCUMULATOR_TYPE global_exp_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;
                SOFTMAX_ACCUMULATOR_TYPE partition_adjusted_exp_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;
                const uint exp_sums_base_offset = subsequence_pos * HEADS_NUM * max_partitions_num + head_idx * max_partitions_num;
                for (uint i = 0; i < CEIL_DIV(num_of_partitions, SUBGROUP_SIZE); i++) {
                    const uint partition_offset = i * SUBGROUP_SIZE + sglid;
                    SOFTMAX_ACCUMULATOR_TYPE exp_sum = partition_offset >= num_of_partitions ? SOFTMAX_ACCUMULATOR_VAL_ZERO : exp_sums[exp_sums_base_offset + partition_offset];
                    SOFTMAX_ACCUMULATOR_TYPE max_logit = partition_offset >= num_of_partitions ? SOFTMAX_ACCUMULATOR_VAL_MIN : max_logits[max_logits_base_offset + partition_offset];
                    SOFTMAX_ACCUMULATOR_TYPE adjusted_exp_sum = exp_sum * native_exp(max_logit - global_max_logit);
                    global_exp_sum += adjusted_exp_sum;

                    // Save and broadcast the adjusted exp_sum for the currently being processed partition
                    if (i == partition_idx / SUBGROUP_SIZE) {
                        partition_adjusted_exp_sum = sub_group_broadcast(adjusted_exp_sum, partition_idx % SUBGROUP_SIZE);
                    }
                }

                global_exp_sum = sub_group_reduce_add(global_exp_sum);

                const uint input_offset = (scores_offset + score_row_idx) * HEADS_NUM * max_seq_len +
                                          head_idx * max_seq_len +
                                          partition_global_idx;
                SOFTMAX_ACCUMULATOR_TYPE softmax_value = softmax_output[input_offset];

                softmax_value = softmax_value * partition_adjusted_exp_sum / global_exp_sum;
                total_score += softmax_value;
            }
        }
    }

    const uint output_offset = subsequence_offsets[subsequence_idx];
    if (partition_global_idx < seq_len) {
        scores_output[output_offset + partition_global_idx] = total_score;
    }
}

#undef MAX_PARTITIONS_NUM
#endif

#ifdef TT_BOUNDS_STAGE
/* Per-token bidirectional group bounds from token_type_ids, consumed by sdpa_micro (USE_TT_BOUNDS).
   One work-group of TT_BOUNDS_WG work-items per subsequence. For token u (index among the subsequence's new tokens):
   bounds[2 * (subsequence_begin + u)]     = first index of its type-1 run,
   bounds[2 * (subsequence_begin + u) + 1] = last index of its type-1 run (inclusive).
   Text tokens, and every token when token_type_ids is empty, get the empty range (1, 0). */
#define TT_BOUNDS_WG 256
__attribute__((reqd_work_group_size(TT_BOUNDS_WG, 1, 1)))
KERNEL(pa_tt_bounds)(
    const __global int* subsequence_begins,
    const __global int* token_type_ids,
    __global int* bounds,
    int num_seqs,
    int tt_count) {
    const int s = get_group_id(0);
    if (s >= num_seqs) {
        return;
    }
    const int lid = get_local_id(0);
    const int b = subsequence_begins[s];
    const int n = subsequence_begins[s + 1] - b;

    /* run begin = running max of run-start indices */
    int carry = -1;
    for (int c0 = 0; c0 < n; c0 += TT_BOUNDS_WG) {
        const int u = c0 + lid;
        int tt = 0;
        int start = -1;
        if (u < n && tt_count > 0) {
            tt = token_type_ids[b + u];
            if (tt == 1 && (u == 0 || token_type_ids[b + u - 1] != 1)) {
                start = u;
            }
        }
        const int pm = max(work_group_scan_inclusive_max(start), carry);
        carry = max(carry, work_group_reduce_max(start));
        if (u < n) {
            bounds[2 * (b + u)] = (tt == 1) ? pm : 1;
        }
    }

    /* run end = running min of run-end indices, scanning the chunks from the back (lane order reversed) */
    const int big = 0x7fffffff;
    int carry_end = big;
    const int last_chunk = ((n + TT_BOUNDS_WG - 1) / TT_BOUNDS_WG - 1) * TT_BOUNDS_WG;
    for (int c0 = last_chunk; c0 >= 0; c0 -= TT_BOUNDS_WG) {
        const int u = c0 + (TT_BOUNDS_WG - 1 - lid);
        int tt = 0;
        int end = big;
        if (u < n && tt_count > 0) {
            tt = token_type_ids[b + u];
            if (tt == 1 && (u == n - 1 || token_type_ids[b + u + 1] != 1)) {
                end = u;
            }
        }
        const int sm = min(work_group_scan_inclusive_min(end), carry_end);
        carry_end = min(carry_end, work_group_reduce_min(end));
        if (u < n) {
            bounds[2 * (b + u) + 1] = (tt == 1) ? sm : 0;
        }
    }
}
#undef TT_BOUNDS_WG
#endif
