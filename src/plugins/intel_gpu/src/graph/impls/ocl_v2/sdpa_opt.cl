// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/bf16_utils.cl"
#include "include/batch_headers/common.cl"
#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/int4_utils.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"
#include "include/batch_headers/sub_group_shuffle.cl"

// SINK_DATA_T of a bf16 sink is ushort (its bits); widen it to float instead of converting the integer.
#if SINK_IS_BF16
#    define SINK_VAL(x) as_float(((uint)(x)) << 16)
#else
#    define SINK_VAL(x) (x)
#endif

#if IS_KV_COMPRESSED
#    define KV_DEQUANT_TYPE         INPUT0_COMPUTE_TYPE
#    define TO_KV_DEQUANT_TYPE(val) CAT(convert_, KV_DEQUANT_TYPE)(val)
#    define V_DEQUANT_TYPE          KV_DEQUANT_TYPE
#    define TO_V_DEQUANT_TYPE(val)  TO_KV_DEQUANT_TYPE(val)
#else
#    define KV_DEQUANT_TYPE         INPUT1_COMPUTE_TYPE
#    define TO_KV_DEQUANT_TYPE(val) DECODE_INPUT1_COMPUTE_TYPE(val)
#    define V_DEQUANT_TYPE          INPUT2_COMPUTE_TYPE
#    define TO_V_DEQUANT_TYPE(val)  DECODE_INPUT2_COMPUTE_TYPE(val)
#endif

// query_input   [batch, heads_num, q_len, head_size]
// key_input     [batch, kv_heads_num, kv_len, head_size]
// value_input   [batch, kv_heads_num, kv_len, head_size]
// attn_mask     [1, 1, q_len, kv_len]
// output        [batch, heads_num, q_len, head_size]
// exp_sums      [batch, heads_num, q_len, partition_idx]
// max_logits    [batch, heads_num, q_len, partition_idx]
// tmp_out       [batch, heads_num, q_len, partition_idx, head_size]

// When output_transpose_order is non-identity (e.g. {0,2,1,3} heads<->seq swap),
// the physical output buffer is transposed.  SDPA_OUTPUT_GET_INDEX remaps logical
// (batch, heads, seq, head_size) indices through the transpose order to physical pitches.
#ifdef OUTPUT_TRANSPOSE_ORDER_PRESENT
#    define SDPA_OUTPUT_GET_INDEX(b, h, s, d) OUTPUT_GET_INDEX(b, s, h, d)
#else
#    define SDPA_OUTPUT_GET_INDEX(b, h, s, d) OUTPUT_GET_INDEX(b, h, s, d)
#endif

inline uint FUNC(get_input0_index_nt)(OPTIONAL_SHAPE_INFO_ARG uint b, uint f, uint w, uint z, uint y, uint x) {
#if INPUT0_SIMPLE
    return GET_DATA_INDEX_6D(INPUT0, b, f, w, z, y, x);
#else
#    if INPUT0_DIMS == 4
    return INPUT0_GET_INDEX(b, f, y, x);
#    elif INPUT0_DIMS == 5
    return INPUT0_GET_INDEX(b, f, z, y, x);
#    elif INPUT0_DIMS == 6
    return INPUT0_GET_INDEX(b, f, w, z, y, x);
#    else
#        error sdpa_opt.cl : Unsupported input 0 format
#    endif
#endif
}

inline uint FUNC(get_input0_index)(OPTIONAL_SHAPE_INFO_ARG uint b, uint f, uint w, uint z, uint y, uint x) {
#ifdef INPUT0_DIMS_ORDER
    return FUNC_CALL(get_input0_index_nt)(OPTIONAL_SHAPE_INFO_TENSOR INPUT0_DIMS_ORDER);
#else
    return FUNC_CALL(get_input0_index_nt)(OPTIONAL_SHAPE_INFO_TENSOR b, f, w, z, y, x);
#endif
}

inline uint FUNC(get_input1_index_nt)(OPTIONAL_SHAPE_INFO_ARG uint b, uint f, uint w, uint z, uint y, uint x) {
#ifdef DO_BROADCAST_KEY_VALUE
    DO_BROADCAST_KEY_VALUE;
#endif
#if INPUT1_SIMPLE
    return GET_DATA_INDEX_6D(INPUT1, b, f, w, z, y, x);
#else
#    if INPUT1_DIMS == 4
    return INPUT1_GET_INDEX(b, f, y, x);
#    elif INPUT1_DIMS == 5
    return INPUT1_GET_INDEX(b, f, z, y, x);
#    elif INPUT1_DIMS == 6
    return INPUT1_GET_INDEX(b, f, w, z, y, x);
#    else
#        error sdpa_opt.cl : Unsupported input 1 format
#    endif
#endif
}

inline uint FUNC(get_input1_index)(OPTIONAL_SHAPE_INFO_ARG uint b, uint f, uint w, uint z, uint y, uint x) {
#ifdef INPUT1_DIMS_ORDER
    return FUNC_CALL(get_input1_index_nt)(OPTIONAL_SHAPE_INFO_TENSOR INPUT1_DIMS_ORDER);
#else
    return FUNC_CALL(get_input1_index_nt)(OPTIONAL_SHAPE_INFO_TENSOR b, f, w, z, y, x);
#endif
}

inline uint FUNC(get_input2_index_nt)(OPTIONAL_SHAPE_INFO_ARG uint b, uint f, uint w, uint z, uint y, uint x) {
#ifdef DO_BROADCAST_KEY_VALUE
    DO_BROADCAST_KEY_VALUE;
#endif
#if INPUT2_SIMPLE
    return GET_DATA_INDEX_6D_SAFE(INPUT2, b, f, w, z, y, x);
#else
#    if INPUT2_DIMS == 4
    return INPUT2_GET_INDEX(b, f, y, x);
#    elif INPUT2_DIMS == 5
    return INPUT2_GET_INDEX(b, f, z, y, x);
#    elif INPUT2_DIMS == 6
    return INPUT2_GET_INDEX(b, f, w, z, y, x);
#    else
#        error sdpa_opt.cl : Unsupported input 1 format
#    endif
#endif
}

inline uint FUNC(get_input2_index)(OPTIONAL_SHAPE_INFO_ARG uint b, uint f, uint w, uint z, uint y, uint x) {
#ifdef INPUT2_DIMS_ORDER
    return FUNC_CALL(get_input2_index_nt)(OPTIONAL_SHAPE_INFO_TENSOR INPUT2_DIMS_ORDER);
#else
    return FUNC_CALL(get_input2_index_nt)(OPTIONAL_SHAPE_INFO_TENSOR b, f, w, z, y, x);
#endif
}

#ifdef BEAM_TABLE_TYPE
inline uint FUNC(get_bt_index_nt)(OPTIONAL_SHAPE_INFO_ARG uint b, uint f, uint w, uint z, uint y, uint x) {
#    if BEAM_TABLE_SIMPLE
    return GET_DATA_INDEX_6D_SAFE(BEAM_TABLE, b, f, w, z, y, x);
#    else
#        error sdpa_opt.cl : Unsupported beam table format
#    endif
}

inline uint FUNC(get_bt_index_key)(OPTIONAL_SHAPE_INFO_ARG uint b, uint f, uint w, uint z, uint y, uint x) {
    return FUNC_CALL(get_bt_index_nt)(OPTIONAL_SHAPE_INFO_TENSOR INPUT1_DIMS_ORDER);
}

inline uint FUNC(get_bt_index_value)(OPTIONAL_SHAPE_INFO_ARG uint b, uint f, uint w, uint z, uint y, uint x) {
    return FUNC_CALL(get_bt_index_nt)(OPTIONAL_SHAPE_INFO_TENSOR INPUT2_DIMS_ORDER);
}
#endif

#if defined(V_HEAD_STRIDED) && (IS_INT4_COMPRESSED || defined(BEAM_TABLE_TYPE))
inline uint FUNC(get_value_lane_offset)(OPTIONAL_SHAPE_INFO_ARG uint lane) {
    return FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR 0, 0, 0, 0, 0, lane) -
           FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR 0, 0, 0, 0, 0, 0);
}
#endif

#define OUTPUT_BLOCK_READ(ptr, offset)       BLOCK_READN(OUTPUT_TYPE, 1, ptr, offset)
#define OUTPUT_BLOCK_WRITE(ptr, offset, val) BLOCK_WRITEN(OUTPUT_TYPE, 1, ptr, offset, val)

#if IS_INT4_COMPRESSED
#    ifdef V_HEAD_STRIDED
#        if V_HEAD_SIZE % (2 * SUBGROUP_SIZE) == 0
#            define VALUE_READ(ptr, offset) ((ptr)[(offset) + value_lane_offset])
#        else
#            define VALUE_READ(ptr, offset) ((val_packed_x + sglid < V_HEAD_SIZE / 2) ? (ptr)[(offset) + value_lane_offset] : (INPUT2_TYPE)0)
#        endif
#    else
#        define VALUE_READ(ptr, offset) ((ptr)[(offset) + sglid])
#    endif
#elif defined(V_HEAD_STRIDED)
#    define VALUE_READ(ptr, offset) ((ptr)[(offset)])
#else
#    define VALUE_READ(ptr, offset) BLOCK_READN(INPUT2_TYPE, 1, ptr, offset)
#endif

#if defined(V_HEAD_STRIDED) && !IS_INT4_COMPRESSED
#    define VALUE_BROADCAST_OFFSET(offset, lane) (sub_group_broadcast(offset, lane) + value_lane_offset)
#else
#    define VALUE_BROADCAST_OFFSET(offset, lane) sub_group_broadcast(offset, lane)
#endif
#define SUBGROUPS_PER_WG CEIL_DIV(V_HEAD_SIZE* SG_SCALE_FACTOR, SUBGROUP_SIZE)

#if IS_INT4_SIGNED
#    define DECODE_INT4_NIBBLE(value) (((value) >= 8) ? ((value) - 16) : (value))
#else
#    define DECODE_INT4_NIBBLE(value) (value)
#endif
#if IS_KV_COMPRESSED
#    if COMPRESSED_PER_HEAD
#        define GET_COMPRESSION_INDEX(INPUT, b, f, y, x) GET_DATA_INDEX(INPUT, (b), (f), (y), (0));
#    else
#        define GET_COMPRESSION_INDEX(INPUT, b, f, y, x) GET_DATA_INDEX(INPUT, (b), (0), (y), (0));
#    endif
#    define HAS_KV_CACHE_ZP_INPUT             (USE_ASYMMETRIC_QUANTIZATION && !COMBINE_SCALES_AND_ZP)
#    define GET_SCALE(zp, scale, comp_offset) ((scale)[(comp_offset)])
// Scale and zero-point tensors use storage types; decode them before arithmetic.
#    define DECODE_KEY_SCALE(val)   DECODE_KEY_COMPRESSION_SCALE_COMPUTE_TYPE(val)
#    define DECODE_VALUE_SCALE(val) DECODE_VALUE_COMPRESSION_SCALE_COMPUTE_TYPE(val)
#    if HAS_KV_CACHE_ZP_INPUT
#        define GET_ZP(zp, scale, comp_offset) ((zp)[(comp_offset)])
#        define DECODE_KEY_ZP(val)             TO_KEY_COMPRESSION_SCALE_COMPUTE_TYPE(DECODE_KEY_COMPRESSION_ZP_COMPUTE_TYPE(val))
#        define DECODE_VALUE_ZP(val)           TO_VALUE_COMPRESSION_SCALE_COMPUTE_TYPE(DECODE_VALUE_COMPRESSION_ZP_COMPUTE_TYPE(val))
#    else
#        define GET_ZP(zp, scale, comp_offset) ((scale)[(comp_offset) + 1])
#        define DECODE_KEY_ZP(val)             DECODE_KEY_SCALE(val)
#        define DECODE_VALUE_ZP(val)           DECODE_VALUE_SCALE(val)
#    endif
#    if USE_ASYMMETRIC_QUANTIZATION
#        define DEQUANTIZE_KV(value, zp, scale) (((value) - (zp)) * (scale))
#    else
#        define DEQUANTIZE_KV(value, zp, scale) ((value) * (scale))
#    endif
#endif

// KV_COMP_PER_CHANNEL (xe_hpg single-token stage, SDPAOptGeneratorSingleToken): one scale (and zp) per head-dim channel,
// planar [B or 1, KV heads or 1, 1, head size]. K: the scale is folded into Q in SLM and the zp into one offset per query
// (pc_k_off), so the K reads take the raw code; V: (code - zp) * scale per element with the lane's own column.
#if KV_COMP_PER_CHANNEL
#    if !IS_KV_COMPRESSED || defined(BEAM_TABLE_TYPE) || COMBINE_SCALES_AND_ZP || TARGET_SEQ_LEN_BLOCK_SIZE != 1
#        error "sdpa_opt.cl: KV_COMP_PER_CHANNEL is a planar single-token read without a beam table"
#    endif
// Element of channel ch at batch b / KV head h, 0 where the tensor's dim is 1.
#    define PC_INDEX(T, b, h, ch) GET_DATA_INDEX(T, ((CAT(T, _BATCH_NUM) == 1) ? 0 : (b)), ((CAT(T, _FEATURE_NUM) == 1) ? 0 : (h)), 0, (ch))
// Negative controls (host: SDPA_OCL_NEG_X5): 1 = the K scale of the neighbouring channel, 2 = the V scale / zp of the
// neighbouring column.
#    if defined(NEG_X5) && NEG_X5 == 1
#        define PC_K_CH(ch) ((ch) ^ 1)
#    else
#        define PC_K_CH(ch) (ch)
#    endif
#    if defined(NEG_X5) && NEG_X5 == 2
#        define PC_V_CH(ch) ((ch) ^ 1)
#    else
#        define PC_V_CH(ch) (ch)
#    endif
#endif

#ifdef SDPA_STAGE_0

#    if HAS_SCALE_INPUT
// Scale always occupies the fixed SCALE input slot (index 4) of the SDPA primitive,
// regardless of whether the attention-mask input is actually used at runtime
// (a placeholder attn_mask input is still present whenever scale is provided).
// bf16 scales are stored as ushort: read them with DECODE_INPUT4_COMPUTE_TYPE.
#        define SCALE_TYPE INPUT4_TYPE
#    endif

#    if TARGET_SEQ_LEN_BLOCK_SIZE == 1
/* This version is used for 2nd token */

// V_TRANSPOSED_READ: V order {..,3,2} (a [B, KV heads, head size, S] cache; xe_hpg, SDPAOptGeneratorSingleToken): lane
// head_size_idx reads the keys of its own V row instead of a block read across the head dim. f16 or the per-channel i8
// cache, or the 4-bit one (a byte row per channel pair: lane head_size_idx reads row head_size_idx / 2 and takes nibble
// head_size_idx % 2; SDPA_OCL_NEG_X5=4: the other one, negative control); no beam table.
#        if V_TRANSPOSED_READ && (defined(BEAM_TABLE_TYPE) || (IS_KV_COMPRESSED && !KV_COMP_PER_CHANNEL) || SUBGROUP_SIZE != 16)
#            error "sdpa_opt.cl: V_TRANSPOSED_READ is an f16 or per-channel i8 / 4-bit V without a beam table"
#        endif
#        if V_TRANSPOSED_READ && IS_INT4_COMPRESSED
#            define V_T_ROW_X(hs) ((hs) / 2)
#            if defined(NEG_X5) && NEG_X5 == 4
#                define V_T_NIBBLE(hs) (((hs) & 1) ^ 1)
#            else
#                define V_T_NIBBLE(hs) ((hs) & 1)
#            endif
#        else
#            define V_T_ROW_X(hs) (hs)
#        endif

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
__attribute__((reqd_work_group_size(1, 1, V_HEAD_SIZE* SG_SCALE_FACTOR))) KERNEL(sdpa_opt)(OPTIONAL_SHAPE_INFO_ARG const __global INPUT0_TYPE* query_input,
                                                                                           const __global INPUT1_TYPE* key_input,
                                                                                           const __global INPUT2_TYPE* value_input,
#        if HAS_ATTN_MASK_INPUT
                                                                                           const __global INPUT3_TYPE* attn_mask,
#        endif
#        if HAS_SCALE_INPUT
                                                                                           const __global SCALE_TYPE* scale,
#        endif
#        if HAS_SINK_INPUT
                                                                                           const __global SINK_DATA_T* sink_ptr,
#        endif
                                                                                           __global OUTPUT_TYPE* output,
#        if IS_KV_COMPRESSED
                                                                                           const __global KEY_COMPRESSION_SCALE_TYPE* key_scale,
                                                                                           const __global VALUE_COMPRESSION_SCALE_TYPE* val_scale,
#            if HAS_KV_CACHE_ZP_INPUT
                                                                                           const __global KEY_COMPRESSION_ZP_TYPE* key_zp,
                                                                                           const __global VALUE_COMPRESSION_ZP_TYPE* val_zp,
#            endif
#        endif
#        ifdef BEAM_TABLE_TYPE
                                                                                           const __global BEAM_TABLE_TYPE* beam_table,
#        endif
                                                                                           __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
                                                                                           __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
                                                                                           __global OUTPUT_TYPE* tmp_out) {
#        if V_TRANSPOSED_READ
    // Workgroups in dispatch order (dimension 0 fastest) taken head-major: the partitions of one head run together, so
    // those in flight read the V rows of a few KV heads rather than a slice of every row of all of them.
    const uint vt_wg = get_group_id(0) + get_num_groups(0) * (get_group_id(1) + get_num_groups(1) * get_group_id(2));
    const uint vt_head_seq = vt_wg / get_num_groups(2);
    const uint batch_idx = vt_head_seq % get_num_groups(0);
#        else
    const uint batch_idx = get_global_id(0);
#        endif
    const uint b0_idx = batch_idx / NUM_HEADS; /* BATCH dim */
    const uint b1_idx = batch_idx % NUM_HEADS; /* HEADS_NUM dim */
    // Q/K/V batch may be broadcast (the output batch is their numpy broadcast): wrap the batch index by their own batch size.
    // The flags are compile-time, so the modulo is dropped when no broadcast is needed.
#        if BROADCAST_Q_BATCH
    const uint b_q_idx = b0_idx % Q_BATCH_NUM;
#        else
    const uint b_q_idx = b0_idx;
#        endif
#        if BROADCAST_K_BATCH
    const uint b_k_idx = b0_idx % K_BATCH_NUM;
#        else
    const uint b_k_idx = b0_idx;
#        endif
#        if BROADCAST_V_BATCH
    const uint b_v_idx = b0_idx % V_BATCH_NUM;
#        else
    const uint b_v_idx = b0_idx;
#        endif
#        if V_TRANSPOSED_READ
    const uint target_seq_idx = vt_head_seq / get_num_groups(0);
#        else
    const uint target_seq_idx = get_global_id(1);
#        endif
    const uint lid = get_local_id(2);

#        if SG_SCALE_FACTOR == 2
    const uint head_size_idx = lid % V_HEAD_SIZE;
#        elif SG_SCALE_FACTOR == 1
    const uint head_size_idx = lid;
#        else
#            error "sdpa_opt.cl: Unsupported scale factor"
#        endif

    const uint sgid = get_sub_group_id();
    const uint sglid = get_sub_group_local_id();

#        if V_TRANSPOSED_READ
    const uint partition_idx = vt_wg % get_num_groups(2);
#        else
    const uint partition_idx = get_group_id(2);
#        endif
    const uint num_of_partitions = get_num_groups(2);
    const uint wi_num_per_partition = get_local_size(2);

    const uint start_partition_idx = partition_idx * SEQ_LEN_PARTITION_SIZE;
    const uint partition_seq_len =
        ((partition_idx + 1) < num_of_partitions) ? (SEQ_LEN_PARTITION_SIZE) : (SOURCE_SEQ_LEN - partition_idx * SEQ_LEN_PARTITION_SIZE);

    // SLM for query inputs
    __local INPUT0_COMPUTE_TYPE query_local[K_HEAD_SIZE * TARGET_SEQ_LEN_BLOCK_SIZE];
    // SLM for intermediate QK results
    __local SOFTMAX_ACCUMULATOR_TYPE qk_local[SEQ_LEN_PARTITION_SIZE * TARGET_SEQ_LEN_BLOCK_SIZE];
    // SLM buffers for SoftMax calculation and qk_max/qk_sums results aggregation across all WG
    __local SOFTMAX_ACCUMULATOR_TYPE qk_max_vals[SUBGROUPS_PER_WG * TARGET_SEQ_LEN_BLOCK_SIZE];
    __local SOFTMAX_ACCUMULATOR_TYPE qk_sum_vals[SUBGROUPS_PER_WG * TARGET_SEQ_LEN_BLOCK_SIZE];

    {
        // Gemm1 and SoftMax calculation
        SOFTMAX_ACCUMULATOR_TYPE qk_max[TARGET_SEQ_LEN_BLOCK_SIZE] = {SOFTMAX_ACCUMULATOR_VAL_MIN};
        for (uint i = 0; i < TARGET_SEQ_LEN_BLOCK_SIZE; i++) {
            qk_max[i] = SOFTMAX_ACCUMULATOR_VAL_MIN;
        }

        {
            // Gemm1 calculation
            // The scale applies to the f32 score: Q * scale stored as half overflows for large valid scales
#        if HAS_SCALE_INPUT
            const SOFTMAX_ACCUMULATOR_TYPE scale_val = TO_SOFTMAX_ACCUMULATOR_TYPE(DECODE_INPUT4_COMPUTE_TYPE(*scale));
#        elif defined(STATIC_SCALE_VALUE)
            const SOFTMAX_ACCUMULATOR_TYPE scale_val = TO_SOFTMAX_ACCUMULATOR_TYPE(STATIC_SCALE_VALUE);
#        else
            const SOFTMAX_ACCUMULATOR_TYPE scale_val = SOFTMAX_ACCUMULATOR_VAL_ONE / sqrt(TO_SOFTMAX_ACCUMULATOR_TYPE(V_HEAD_SIZE));
#        endif
#        if K_HEAD_SIZE > V_HEAD_SIZE
            for (uint block_idx = sgid; block_idx < K_HEAD_SIZE / SUBGROUP_SIZE; block_idx++)
#        else
            const uint block_idx = sgid;
#        endif
            {
// Query input loading to SLM
#        define QUERY_STEP_LOCAL SUBGROUP_SIZE* SUBGROUPS_PER_WG
                uint query_local_offset = block_idx * SUBGROUP_SIZE + sglid;
                const uint seq_idx_end = 1;
#        ifdef INPUT0_DIMS_ORDER
                uint query_offset = FUNC_CALL(get_input0_index)(OPTIONAL_SHAPE_INFO_TENSOR b_q_idx, b1_idx, 0, 0, target_seq_idx, (block_idx * SUBGROUP_SIZE));
                uint query_offset_next_seq =
                    FUNC_CALL(get_input0_index)(OPTIONAL_SHAPE_INFO_TENSOR b_q_idx, b1_idx, 0, 0, target_seq_idx + 1, (block_idx * SUBGROUP_SIZE));
                const uint query_pitch = query_offset_next_seq - query_offset;
#        else
                uint query_offset = INPUT0_GET_INDEX(b_q_idx, b1_idx, target_seq_idx, (block_idx * SUBGROUP_SIZE));
                const uint query_pitch = QUERY_STEP_LOCAL;
#        endif
#        if SG_SCALE_FACTOR == 2
                if (block_idx < K_HEAD_SIZE / SUBGROUP_SIZE) {
#        else
                {
#        endif
                    for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
#        define QUERY_BLOCK_SIZE 1

                        INPUT0_TYPE val = BLOCK_READN(INPUT0_TYPE, QUERY_BLOCK_SIZE, query_input, query_offset);
#        if KV_COMP_PER_CHANNEL
                        // Times the K scale of this lane's channel (the K reads take the raw code); the softmax scale is
                        // applied to the f32 score.
                        const uint pc_k_ch =
                            PC_INDEX(KEY_COMPRESSION_SCALE, b_k_idx, b1_idx / BROADCAST_GROUP_SIZE, PC_K_CH(block_idx * SUBGROUP_SIZE + sglid));
                        query_local[query_local_offset] =
                            DECODE_INPUT0_COMPUTE_TYPE(val) * CAT(convert_, INPUT0_COMPUTE_TYPE)(DECODE_KEY_SCALE(key_scale[pc_k_ch]));
#        else
                        query_local[query_local_offset] = DECODE_INPUT0_COMPUTE_TYPE(val);
#        endif
                        query_local_offset += QUERY_STEP_LOCAL;
                        query_offset += query_pitch;
                    }
                }
#        undef QUERY_BLOCK_SIZE
#        undef QUERY_STEP
            }

            barrier(CLK_LOCAL_MEM_FENCE);

#        if KV_COMP_PER_CHANNEL && USE_ASYMMETRIC_QUANTIZATION
            // sum over the channels of q'_d * zp_d (q' the scaled Q above), subtracted from every score of the query.
            SOFTMAX_ACCUMULATOR_TYPE pc_k_off = SOFTMAX_ACCUMULATOR_VAL_ZERO;
            for (uint d = sglid; d < K_HEAD_SIZE; d += SUBGROUP_SIZE) {
                const uint pc_zp_ch = PC_INDEX(KEY_COMPRESSION_ZP, b_k_idx, b1_idx / BROADCAST_GROUP_SIZE, d);
                pc_k_off = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(query_local[d]), TO_SOFTMAX_ACCUMULATOR_TYPE(DECODE_KEY_ZP(key_zp[pc_zp_ch])), pc_k_off);
            }
            pc_k_off = sub_group_reduce_add(pc_k_off);
#        endif

            // Main Gemm1 calculation loop
            // Each SG performs element-wise multiplications of Q[HEAD_SIZE]xK[HEAD_SIZE] values
            // HEAD_SIZE / SUBGROUPS_PER_WG times in the loop and saves the result to the qk_local SLM buffer
#        if IS_INT4_COMPRESSED && !defined(BEAM_TABLE_TYPE)
#            ifdef INPUT1_DIMS_ORDER
            const uint key_base_p0 = FUNC_CALL(get_input1_index)(OPTIONAL_SHAPE_INFO_TENSOR b_k_idx, b1_idx, 0, 0, 0, 0);
            const uint key_packed_pitch_p0 = FUNC_CALL(get_input1_index)(OPTIONAL_SHAPE_INFO_TENSOR b_k_idx, b1_idx, 0, 0, 1, 0) - key_base_p0;
#            else
            const uint key_base_p0 = INPUT1_GET_INDEX(b_k_idx, b1_idx, 0, 0);
            const uint key_packed_pitch_p0 = INPUT1_SIZE_X;
#            endif
#        endif
            for (uint seq_len = sgid; seq_len < partition_seq_len; seq_len += SUBGROUPS_PER_WG) {
#        ifdef BEAM_TABLE_TYPE
                const uint b_idx = beam_table[FUNC_CALL(get_bt_index_key)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx, b1_idx, 0, 0, start_partition_idx + seq_len, 0)];
#        else
                const uint b_idx = b_k_idx;
#        endif

#        if IS_INT4_COMPRESSED && !defined(BEAM_TABLE_TYPE)
                uint key_offset = key_base_p0 + (start_partition_idx + seq_len) * key_packed_pitch_p0;
#        elif defined(INPUT1_DIMS_ORDER)
                uint key_offset = FUNC_CALL(get_input1_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + seq_len, 0);
#        else
                uint key_offset = INPUT1_GET_INDEX(b_idx, b1_idx, start_partition_idx + seq_len, 0);
#        endif

                SOFTMAX_ACCUMULATOR_TYPE acc[TARGET_SEQ_LEN_BLOCK_SIZE] = {SOFTMAX_ACCUMULATOR_VAL_ZERO};

#        if KV_COMP_PER_CHANNEL
                // The raw code: the scale is in Q, the zp in pc_k_off.
                const KEY_COMPRESSION_SCALE_COMPUTE_TYPE comp_scale = (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)1;
#            if USE_ASYMMETRIC_QUANTIZATION
                const KEY_COMPRESSION_SCALE_COMPUTE_TYPE comp_zp = (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)0;
#            endif
#        elif IS_KV_COMPRESSED
                const uint comp_offset = GET_COMPRESSION_INDEX(KEY_COMPRESSION_SCALE, b_idx, b1_idx / BROADCAST_GROUP_SIZE, start_partition_idx + seq_len, 0);
                KEY_COMPRESSION_SCALE_COMPUTE_TYPE comp_scale = DECODE_KEY_SCALE(GET_SCALE(key_zp, key_scale, comp_offset));
#            if USE_ASYMMETRIC_QUANTIZATION
                KEY_COMPRESSION_SCALE_COMPUTE_TYPE comp_zp = DECODE_KEY_ZP(GET_ZP(key_zp, key_scale, comp_offset));
#            endif
#        endif

#        if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                // INT4 adjacent packing: each byte holds 2 head dims (lo/hi nibble).
                for (uint head_idx_index = 0; head_idx_index + 2 * SUBGROUP_SIZE <= K_HEAD_SIZE; head_idx_index += 2 * SUBGROUP_SIZE) {
#            define KEY_BLOCK_READ_1(ptr, offset) ((ptr)[(offset) + sglid])
                    INPUT1_TYPE packed_byte = KEY_BLOCK_READ_1(key_input, key_offset + head_idx_index / 2);
                    char2 unpacked = unpack_to_char(*(uint4x2_t*)&packed_byte);

                    KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_val0 =
                        DEQUANTIZE_KV(CAT(convert_, KEY_COMPRESSION_SCALE_COMPUTE_TYPE)(DECODE_INT4_NIBBLE(unpacked.s0)), comp_zp, comp_scale);
                    KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_val1 =
                        DEQUANTIZE_KV(CAT(convert_, KEY_COMPRESSION_SCALE_COMPUTE_TYPE)(DECODE_INT4_NIBBLE(unpacked.s1)), comp_zp, comp_scale);

                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        uint query_offset = seq_idx * K_HEAD_SIZE + head_idx_index;
                        INPUT0_COMPUTE_TYPE q_val0 = query_local[query_offset + 2 * sglid];
                        INPUT0_COMPUTE_TYPE q_val1 = query_local[query_offset + 2 * sglid + 1];
                        acc[seq_idx] = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(q_val0), TO_SOFTMAX_ACCUMULATOR_TYPE(key_val0), acc[seq_idx]);
                        acc[seq_idx] = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(q_val1), TO_SOFTMAX_ACCUMULATOR_TYPE(key_val1), acc[seq_idx]);
                    }
#            undef KEY_BLOCK_READ_1
                }
                // Handle leftover chunk when K_HEAD_SIZE is not a multiple of 2*SUBGROUP_SIZE
#            if (K_HEAD_SIZE % (2 * SUBGROUP_SIZE)) != 0
                {
                    const uint head_idx_index = (K_HEAD_SIZE / (2 * SUBGROUP_SIZE)) * (2 * SUBGROUP_SIZE);
#                define KEY_BLOCK_READ_1(ptr, offset) ((ptr)[(offset) + sglid])
                    INPUT1_TYPE packed_byte =
                        (head_idx_index / 2 + sglid < K_HEAD_SIZE / 2) ? KEY_BLOCK_READ_1(key_input, key_offset + head_idx_index / 2) : (INPUT1_TYPE)0;
                    char2 unpacked = unpack_to_char(*(uint4x2_t*)&packed_byte);

                    KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_val0 =
                        DEQUANTIZE_KV(CAT(convert_, KEY_COMPRESSION_SCALE_COMPUTE_TYPE)(DECODE_INT4_NIBBLE(unpacked.s0)), comp_zp, comp_scale);
                    KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_val1 =
                        DEQUANTIZE_KV(CAT(convert_, KEY_COMPRESSION_SCALE_COMPUTE_TYPE)(DECODE_INT4_NIBBLE(unpacked.s1)), comp_zp, comp_scale);
                    KEY_COMPRESSION_SCALE_COMPUTE_TYPE lane_mask =
                        (head_idx_index + 2 * sglid < K_HEAD_SIZE) ? (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)1 : (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)0;
                    key_val0 *= lane_mask;
                    key_val1 *= lane_mask;

                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        uint query_offset = seq_idx * K_HEAD_SIZE + head_idx_index;
                        INPUT0_COMPUTE_TYPE q_val0 = query_local[query_offset + 2 * sglid];
                        INPUT0_COMPUTE_TYPE q_val1 = query_local[query_offset + 2 * sglid + 1];
                        acc[seq_idx] = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(q_val0), TO_SOFTMAX_ACCUMULATOR_TYPE(key_val0), acc[seq_idx]);
                        acc[seq_idx] = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(q_val1), TO_SOFTMAX_ACCUMULATOR_TYPE(key_val1), acc[seq_idx]);
                    }
#                undef KEY_BLOCK_READ_1
                }
#            endif

                // Sum up all accumulators accross SG and save result to SLM
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    acc[seq_idx] = sub_group_reduce_add(acc[seq_idx]);
#            if KV_COMP_PER_CHANNEL && USE_ASYMMETRIC_QUANTIZATION
                    acc[seq_idx] -= pc_k_off;
#            endif
                    qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + seq_len] = acc[seq_idx];
                }
#        else  // !(IS_KV_COMPRESSED && IS_INT4_COMPRESSED) — original INT8 path
                uint head_idx_index = 0;
#            define KEY_BLOCK_SIZE                      8
                for (; head_idx_index + (KEY_BLOCK_SIZE * SUBGROUP_SIZE) <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * KEY_BLOCK_SIZE) {
#            define KEY_BLOCK_READ(ptr, offset)         BLOCK_READN(INPUT1_TYPE, KEY_BLOCK_SIZE, ptr, offset);
#            define KEY_BLOCK                           MAKE_VECTOR_TYPE(INPUT1_TYPE, KEY_BLOCK_SIZE)
#            define KEY_BLOCK_UNCOMPRESSED              MAKE_VECTOR_TYPE(KV_DEQUANT_TYPE, KEY_BLOCK_SIZE)
#            define TO_KEY_BLOCK_UNCOMPRESSED_TYPE(val) CAT(convert_, KEY_BLOCK_UNCOMPRESSED)(val)
#            define QUERY_BLOCK                         MAKE_VECTOR_TYPE(KV_DEQUANT_TYPE, KEY_BLOCK_SIZE)

                    KEY_BLOCK key_vec_packed = KEY_BLOCK_READ(key_input, key_offset + head_idx_index);
#            if IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                    KEY_BLOCK_UNCOMPRESSED key_vals = (TO_KEY_BLOCK_UNCOMPRESSED_TYPE(key_vec_packed) - comp_zp) * comp_scale;
#            elif IS_KV_COMPRESSED
                    KEY_BLOCK_UNCOMPRESSED key_vals = (TO_KEY_BLOCK_UNCOMPRESSED_TYPE(key_vec_packed)) * comp_scale;
#            else
                    MAKE_VECTOR_TYPE(INPUT1_COMPUTE_TYPE, KEY_BLOCK_SIZE) key_vals;
                    unroll_for(uint _kb = 0; _kb < KEY_BLOCK_SIZE; _kb++) {
                        key_vals[_kb] = DECODE_INPUT1_COMPUTE_TYPE(key_vec_packed[_kb]);
                    }
#            endif

                    uint query_offset = head_idx_index + sglid;
                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        QUERY_BLOCK query_vals_reg;
                        unroll_for(uint i = 0; i < KEY_BLOCK_SIZE; i++) {
                            query_vals_reg[i] = query_local[query_offset + i * SUBGROUP_SIZE];
                        }

                        unroll_for(uint i = 0; i < KEY_BLOCK_SIZE; i++) {
                            acc[seq_idx] = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(query_vals_reg[i]), TO_SOFTMAX_ACCUMULATOR_TYPE(key_vals[i]), acc[seq_idx]);
                        }

                        query_offset += K_HEAD_SIZE;
                    }
                }

#            define KEY_BLOCK_SIZE                      4
                for (; head_idx_index + (KEY_BLOCK_SIZE * SUBGROUP_SIZE) <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * KEY_BLOCK_SIZE) {
#            define KEY_BLOCK_READ(ptr, offset)         BLOCK_READN(INPUT1_TYPE, KEY_BLOCK_SIZE, ptr, offset);
#            define KEY_BLOCK                           MAKE_VECTOR_TYPE(INPUT1_TYPE, KEY_BLOCK_SIZE)
#            define KEY_BLOCK_UNCOMPRESSED              MAKE_VECTOR_TYPE(KV_DEQUANT_TYPE, KEY_BLOCK_SIZE)
#            define TO_KEY_BLOCK_UNCOMPRESSED_TYPE(val) CAT(convert_, KEY_BLOCK_UNCOMPRESSED)(val)
#            define QUERY_BLOCK                         MAKE_VECTOR_TYPE(KV_DEQUANT_TYPE, KEY_BLOCK_SIZE)

                    KEY_BLOCK key_vec_packed = KEY_BLOCK_READ(key_input, key_offset + head_idx_index);
#            if IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                    KEY_BLOCK_UNCOMPRESSED key_vals = (TO_KEY_BLOCK_UNCOMPRESSED_TYPE(key_vec_packed) - comp_zp) * comp_scale;
#            elif IS_KV_COMPRESSED
                    KEY_BLOCK_UNCOMPRESSED key_vals = (TO_KEY_BLOCK_UNCOMPRESSED_TYPE(key_vec_packed)) * comp_scale;
#            else
                    MAKE_VECTOR_TYPE(INPUT1_COMPUTE_TYPE, KEY_BLOCK_SIZE) key_vals;
                    unroll_for(uint _kb = 0; _kb < KEY_BLOCK_SIZE; _kb++) {
                        key_vals[_kb] = DECODE_INPUT1_COMPUTE_TYPE(key_vec_packed[_kb]);
                    }
#            endif

                    uint query_offset = head_idx_index + sglid;
                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        QUERY_BLOCK query_vals_reg;
                        unroll_for(uint i = 0; i < KEY_BLOCK_SIZE; i++) {
                            query_vals_reg[i] = query_local[query_offset + i * SUBGROUP_SIZE];
                        }

                        unroll_for(uint i = 0; i < KEY_BLOCK_SIZE; i++) {
                            acc[seq_idx] = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(query_vals_reg[i]), TO_SOFTMAX_ACCUMULATOR_TYPE(key_vals[i]), acc[seq_idx]);
                        }

                        query_offset += K_HEAD_SIZE;
                    }
                }

#            define KEY_BLOCK_SIZE                      2
                for (; head_idx_index + (KEY_BLOCK_SIZE * SUBGROUP_SIZE) <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * KEY_BLOCK_SIZE) {
#            define KEY_BLOCK_READ(ptr, offset)         BLOCK_READN(INPUT1_TYPE, KEY_BLOCK_SIZE, ptr, offset);
#            define KEY_BLOCK                           MAKE_VECTOR_TYPE(INPUT1_TYPE, KEY_BLOCK_SIZE)
#            define KEY_BLOCK_UNCOMPRESSED              MAKE_VECTOR_TYPE(KV_DEQUANT_TYPE, KEY_BLOCK_SIZE)
#            define TO_KEY_BLOCK_UNCOMPRESSED_TYPE(val) CAT(convert_, KEY_BLOCK_UNCOMPRESSED)(val)
#            define QUERY_BLOCK                         MAKE_VECTOR_TYPE(KV_DEQUANT_TYPE, KEY_BLOCK_SIZE)

                    KEY_BLOCK key_vec_packed = KEY_BLOCK_READ(key_input, key_offset + head_idx_index);
#            if IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                    KEY_BLOCK_UNCOMPRESSED key_vals = (TO_KEY_BLOCK_UNCOMPRESSED_TYPE(key_vec_packed) - comp_zp) * comp_scale;
#            elif IS_KV_COMPRESSED
                    KEY_BLOCK_UNCOMPRESSED key_vals = (TO_KEY_BLOCK_UNCOMPRESSED_TYPE(key_vec_packed)) * comp_scale;
#            else
                    MAKE_VECTOR_TYPE(INPUT1_COMPUTE_TYPE, KEY_BLOCK_SIZE) key_vals;
                    unroll_for(uint _kb = 0; _kb < KEY_BLOCK_SIZE; _kb++) {
                        key_vals[_kb] = DECODE_INPUT1_COMPUTE_TYPE(key_vec_packed[_kb]);
                    }
#            endif

                    uint query_offset = head_idx_index + sglid;
                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        QUERY_BLOCK query_vals_reg;
                        unroll_for(uint i = 0; i < KEY_BLOCK_SIZE; i++) {
                            query_vals_reg[i] = query_local[query_offset + i * SUBGROUP_SIZE];
                        }

                        unroll_for(uint i = 0; i < KEY_BLOCK_SIZE; i++) {
                            acc[seq_idx] = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(query_vals_reg[i]), TO_SOFTMAX_ACCUMULATOR_TYPE(key_vals[i]), acc[seq_idx]);
                        }

                        query_offset += K_HEAD_SIZE;
                    }
                }

#            define KEY_BLOCK_SIZE                      1
                for (; head_idx_index + (KEY_BLOCK_SIZE * SUBGROUP_SIZE) <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * KEY_BLOCK_SIZE) {
#            define KEY_BLOCK_READ(ptr, offset)         BLOCK_READN(INPUT1_TYPE, KEY_BLOCK_SIZE, ptr, offset);
#            define KEY_BLOCK                           MAKE_VECTOR_TYPE(INPUT1_TYPE, KEY_BLOCK_SIZE)
#            define KEY_BLOCK_UNCOMPRESSED              MAKE_VECTOR_TYPE(KV_DEQUANT_TYPE, KEY_BLOCK_SIZE)
#            define TO_KEY_BLOCK_UNCOMPRESSED_TYPE(val) CAT(convert_, KEY_BLOCK_UNCOMPRESSED)(val)
#            define QUERY_BLOCK                         MAKE_VECTOR_TYPE(KV_DEQUANT_TYPE, KEY_BLOCK_SIZE)

                    KEY_BLOCK key_vec_packed = KEY_BLOCK_READ(key_input, key_offset + head_idx_index);
#            if IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                    KEY_BLOCK_UNCOMPRESSED key_vals = (TO_KEY_BLOCK_UNCOMPRESSED_TYPE(key_vec_packed) - comp_zp) * comp_scale;
#            elif IS_KV_COMPRESSED
                    KEY_BLOCK_UNCOMPRESSED key_vals = (TO_KEY_BLOCK_UNCOMPRESSED_TYPE(key_vec_packed)) * comp_scale;
#            else
                    INPUT1_COMPUTE_TYPE key_vals = DECODE_INPUT1_COMPUTE_TYPE(key_vec_packed);
#            endif

                    uint query_offset = head_idx_index + sglid;
                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        QUERY_BLOCK query_vals_reg;
                        unroll_for(uint i = 0; i < KEY_BLOCK_SIZE; i++) {
                            query_vals_reg = query_local[query_offset + i * SUBGROUP_SIZE];
                        }

                        acc[seq_idx] = mad(TO_SOFTMAX_ACCUMULATOR_TYPE(query_vals_reg), TO_SOFTMAX_ACCUMULATOR_TYPE(key_vals), acc[seq_idx]);
                        query_offset += K_HEAD_SIZE;
                    }
                }

                // Sum up all accumulators accross single SG and save result to SLM
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    acc[seq_idx] = sub_group_reduce_add(acc[seq_idx]);
#            if KV_COMP_PER_CHANNEL && USE_ASYMMETRIC_QUANTIZATION
                    acc[seq_idx] -= pc_k_off;
#            endif
                    qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + seq_len] = acc[seq_idx];
                }
#        endif  // IS_KV_COMPRESSED && IS_INT4_COMPRESSED
            }

            {
                // Wait until all SG finishes their calculations and apply scale and attention mask to the results
                barrier(CLK_LOCAL_MEM_FENCE);

                SOFTMAX_ACCUMULATOR_TYPE qk_val[TARGET_SEQ_LEN_BLOCK_SIZE];
                const uint seq_idx_end = 1;
                for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                    // Iterate over all values QK values in SLM and apply scale and attention mask
                    for (uint seq_len = sgid * SUBGROUP_SIZE + sglid; seq_len < partition_seq_len; seq_len += (SUBGROUPS_PER_WG * SUBGROUP_SIZE)) {
                        // Read value from SLM and apply scale
                        qk_val[seq_idx] = qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + seq_len] * scale_val;

                        // Apply attention mask
#        if IS_CAUSAL
#            if !IS_PAGED_ATTENTION && CAUSAL_MASK_LOWER_RIGHT
                        const uint abs_q_pos = max(0, (int)SOURCE_SEQ_LEN - (int)TARGET_SEQ_LEN) + target_seq_idx + seq_idx;
#            else
                        const uint abs_q_pos = target_seq_idx + seq_idx;
#            endif
#            if !IS_PAGED_ATTENTION && SLIDING_WINDOW_SIZE != 0
                        // Mask future keys (causal) and keys older than the window (k < q - W + 1).
                        if ((start_partition_idx + seq_len > abs_q_pos) ||
                            (abs_q_pos >= SLIDING_WINDOW_SIZE && start_partition_idx + seq_len < abs_q_pos - SLIDING_WINDOW_SIZE + 1))
#            else
                        if (start_partition_idx + seq_len > abs_q_pos)
#            endif
                            qk_val[seq_idx] = SOFTMAX_ACCUMULATOR_VAL_MIN;
#        elif !IS_CAUSAL && HAS_ATTN_MASK_INPUT
                        // _SAFE index macro doesn't parenthesize its arguments, so the modulo for a broadcast mask needs the whole sum
                        const uint attn_mask_offset = INPUT3_GET_INDEX_SAFE(b0_idx, b1_idx, (target_seq_idx + seq_idx), (start_partition_idx + seq_len));
                        qk_val[seq_idx] += TO_SOFTMAX_ACCUMULATOR_TYPE(DECODE_INPUT3_COMPUTE_TYPE(attn_mask[attn_mask_offset]));
#        elif defined(STATIC_SCALAR_ATTN_MASK_VALUE)
                        qk_val[seq_idx] += STATIC_SCALAR_ATTN_MASK_VALUE;
#        endif
                        // Exclude masked keys in the f32 score range (an f16 -65504 can stay above unmasked scores); a partition
                        // of masked keys keeps a finite maximum, so its softmax has no NaN and finalization gives it zero weight
                        qk_val[seq_idx] = SOFTMAX_ACCUMULATOR_MAX_FUNC(qk_val[seq_idx], SOFTMAX_ACCUMULATOR_VAL_MIN);

                        // Update qk_max value
                        qk_max[seq_idx] = SOFTMAX_ACCUMULATOR_MAX_FUNC(qk_max[seq_idx], TO_SOFTMAX_ACCUMULATOR_TYPE(qk_val[seq_idx]));

                        // Save modified qk value back to SLM
                        qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + seq_len] = qk_val[seq_idx];
                    }
                }
            }
        }  // Gemm1 calculation end

        {
            // SoftMax calculation
            const uint seq_idx_end = 1;
            // Find the maximum value of qk in the subgroup
            for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                qk_max[seq_idx] = sub_group_reduce_max(qk_max[seq_idx]);
            }

            // Find the maximum value of qk across all subgroups in the workgroup
            if (sglid == 0) {
                for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                    qk_max_vals[seq_idx * SUBGROUPS_PER_WG + sgid] = qk_max[seq_idx];
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);

#        if SUBGROUPS_PER_WG <= SUBGROUP_SIZE
            // Fast path: original single-subgroup reduction (when SUBGROUPS_PER_WG <= SUBGROUP_SIZE)
            for (uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                qk_max[seq_idx] = SOFTMAX_ACCUMULATOR_VAL_MIN;

                if (sglid < SUBGROUPS_PER_WG)
                    qk_max[seq_idx] = qk_max_vals[seq_idx * SUBGROUPS_PER_WG + sglid];

                // Final maximum value of qk after reduction across all subgroups
                qk_max[seq_idx] = sub_group_reduce_max(qk_max[seq_idx]);
#            ifdef HAS_SINK_INPUT
                // The finalization sums the partitions, so only the first one takes the sink into account.
                if (partition_idx == 0)
                    qk_max[seq_idx] = qk_max[seq_idx] > SINK_VAL(sink_ptr[b1_idx]) ? qk_max[seq_idx] : SINK_VAL(sink_ptr[b1_idx]);
#            endif
            }
#        else
            // Slow path: hierarchical reduction for large head sizes (when SUBGROUPS_PER_WG > SUBGROUP_SIZE)
            // Use parallel SIMD reduction within first subgroup to reduce across all subgroups
            if (sgid == 0) {
                for (uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    SOFTMAX_ACCUMULATOR_TYPE wg_max = SOFTMAX_ACCUMULATOR_VAL_MIN;

                    // Parallel reduction: each lane processes SUBGROUPS_PER_WG/SUBGROUP_SIZE elements
                    const uint num_sg_per_lane = CEIL_DIV(SUBGROUPS_PER_WG, SUBGROUP_SIZE);
                    for (uint i = 0; i < num_sg_per_lane; i++) {
                        uint sg_idx = sglid + i * SUBGROUP_SIZE;
                        if (sg_idx < SUBGROUPS_PER_WG) {
                            wg_max = SOFTMAX_ACCUMULATOR_MAX_FUNC(wg_max, qk_max_vals[seq_idx * SUBGROUPS_PER_WG + sg_idx]);
                        }
                    }

                    // Horizontal reduction across subgroup lanes
                    wg_max = sub_group_reduce_max(wg_max);

                    if (sglid == 0) {
                        qk_max_vals[seq_idx * SUBGROUPS_PER_WG] = wg_max;
                    }
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            for (uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                qk_max[seq_idx] = qk_max_vals[seq_idx * SUBGROUPS_PER_WG];
#            ifdef HAS_SINK_INPUT
                if (partition_idx == 0)
                    qk_max[seq_idx] = qk_max[seq_idx] > SINK_VAL(sink_ptr[b1_idx]) ? qk_max[seq_idx] : SINK_VAL(sink_ptr[b1_idx]);
#            endif
            }
#        endif

            SOFTMAX_ACCUMULATOR_TYPE exp_sum[TARGET_SEQ_LEN_BLOCK_SIZE] = {SOFTMAX_ACCUMULATOR_VAL_ZERO};
            const uint qk_num_per_wi = CEIL_DIV(partition_seq_len, SUBGROUPS_PER_WG * SUBGROUP_SIZE);
            for (uint qk_idx = 0; qk_idx < qk_num_per_wi; qk_idx++) {
                const uint local_data_idx = qk_idx * (SUBGROUPS_PER_WG * SUBGROUP_SIZE) + lid;
                if (local_data_idx < partition_seq_len) {
                    for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                        SOFTMAX_ACCUMULATOR_TYPE qk_new =
                            native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + local_data_idx]) - qk_max[seq_idx]);
                        qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + local_data_idx] = qk_new;

                        exp_sum[seq_idx] += qk_new;
                    }
                }
            }

            for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                exp_sum[seq_idx] = sub_group_reduce_add(exp_sum[seq_idx]);

                if (sglid == 0)
                    qk_sum_vals[seq_idx * SUBGROUPS_PER_WG + sgid] = exp_sum[seq_idx];
            }

            barrier(CLK_LOCAL_MEM_FENCE);

#        if SUBGROUPS_PER_WG <= SUBGROUP_SIZE
            // Fast path: original single-subgroup reduction (when SUBGROUPS_PER_WG <= SUBGROUP_SIZE)
            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                exp_sum[seq_idx] = SOFTMAX_ACCUMULATOR_VAL_ZERO;

                if (sglid < SUBGROUPS_PER_WG)
                    exp_sum[seq_idx] = qk_sum_vals[seq_idx * SUBGROUPS_PER_WG + sglid];

                // Find the final sum of all exp_sum[seq_idx] values in workgroup
                exp_sum[seq_idx] = sub_group_reduce_add(exp_sum[seq_idx]);
#            ifdef HAS_SINK_INPUT
                if (partition_idx == 0)
                    exp_sum[seq_idx] += (native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(SINK_VAL(sink_ptr[b1_idx]) - qk_max[seq_idx])));
#            endif
            }
#        else
            // Slow path: hierarchical reduction for large head sizes (when SUBGROUPS_PER_WG > SUBGROUP_SIZE)
            // Use parallel SIMD reduction within first subgroup to reduce across all subgroups
            if (sgid == 0) {
                for (uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    SOFTMAX_ACCUMULATOR_TYPE wg_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;

                    // Parallel reduction: each lane processes SUBGROUPS_PER_WG/SUBGROUP_SIZE elements
                    const uint num_sg_per_lane = CEIL_DIV(SUBGROUPS_PER_WG, SUBGROUP_SIZE);
                    for (uint i = 0; i < num_sg_per_lane; i++) {
                        uint sg_idx = sglid + i * SUBGROUP_SIZE;
                        if (sg_idx < SUBGROUPS_PER_WG) {
                            wg_sum += qk_sum_vals[seq_idx * SUBGROUPS_PER_WG + sg_idx];
                        }
                    }

                    // Horizontal reduction across subgroup lanes
                    wg_sum = sub_group_reduce_add(wg_sum);

                    if (sglid == 0) {
                        qk_sum_vals[seq_idx * SUBGROUPS_PER_WG] = wg_sum;
                    }
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                exp_sum[seq_idx] = qk_sum_vals[seq_idx * SUBGROUPS_PER_WG];
#            ifdef HAS_SINK_INPUT
                if (partition_idx == 0)
                    exp_sum[seq_idx] += (native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(SINK_VAL(sink_ptr[b1_idx]) - qk_max[seq_idx])));
#            endif
            }
#        endif

            // const SOFTMAX_ACCUMULATOR_TYPE inv_exp_sum = SOFTMAX_ACCUMULATOR_VAL_ONE / exp_sum[seq_idx];
            for (uint qk_idx = 0; qk_idx < qk_num_per_wi; qk_idx++) {
                const uint local_data_idx = qk_idx * (SUBGROUPS_PER_WG * SUBGROUP_SIZE) + lid;
                if (local_data_idx < partition_seq_len) {
                    for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                        SOFTMAX_ACCUMULATOR_TYPE qk_new =
                            TO_SOFTMAX_ACCUMULATOR_TYPE(qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + local_data_idx]) / exp_sum[seq_idx];
                        qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + local_data_idx] = qk_new;
                    }
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            {
                // If the number of partitions is greater than 1, save exm_sums and max_logits to the temporary buffers
                // Use single WI in the WG, since all the WIs have the same value
                if (num_of_partitions > 1 && lid == 0) {
                    for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                        const uint exp_sums_offset = b0_idx * (NUM_HEADS * TARGET_SEQ_LEN * num_of_partitions) + b1_idx * (TARGET_SEQ_LEN * num_of_partitions) +
                                                     (seq_idx + target_seq_idx) * (num_of_partitions) + partition_idx;
                        exp_sums[exp_sums_offset] = exp_sum[seq_idx];

                        const uint max_logits_offset = exp_sums_offset;
                        max_logits[max_logits_offset] = qk_max[seq_idx];
                    }
                }
            }
        }  // SoftMax calculation end
    }  // Gemm1 + SoftMax calculations end

    {
        // Gemm2 calculation
        SOFTMAX_ACCUMULATOR_TYPE acc[TARGET_SEQ_LEN_BLOCK_SIZE] = {SOFTMAX_ACCUMULATOR_VAL_ZERO};
#        if defined(V_HEAD_STRIDED) && (IS_INT4_COMPRESSED || defined(BEAM_TABLE_TYPE))
        const uint value_lane_offset = FUNC_CALL(get_value_lane_offset)(OPTIONAL_SHAPE_INFO_TENSOR sglid);
#        endif
#        ifndef BEAM_TABLE_TYPE
#            ifdef INPUT2_DIMS_ORDER
        uint value_offset = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_v_idx, b1_idx, 0, 0, 0, 0);
        uint value_offset_next_seq = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_v_idx, b1_idx, 0, 0, 1, 0);
#                if IS_INT4_COMPRESSED
        const uint value_pitch = value_offset_next_seq - value_offset;
#                else
        const uint value_pitch = value_offset_next_seq - value_offset;
#                endif
#            else
#                if IS_INT4_COMPRESSED
        const uint value_pitch = INPUT2_SIZE_X;
#                else
        const uint value_pitch = V_HEAD_SIZE;
#                endif
#            endif
#        endif

#        if IS_INT4_COMPRESSED && V_TRANSPOSED_READ
        const uint nibble_sel_p0 = V_T_NIBBLE(head_size_idx);
#        elif IS_INT4_COMPRESSED
        // Adjacent head packing: byte = head_size_idx/2, nibble = head_size_idx%2
        // val_packed_x: base byte offset for BLOCK_READ (aligned to SUBGROUP_SIZE)
        const uint val_packed_x = (head_size_idx / (2 * SUBGROUP_SIZE)) * SUBGROUP_SIZE;
        // Shuffle source: which lane holds the byte containing our head element
        const uint shuffle_src_p0 = (head_size_idx & (2 * SUBGROUP_SIZE - 1)) >> 1;
        const uint nibble_sel_p0 = sglid & 1;
#            ifndef BEAM_TABLE_TYPE
#                ifdef INPUT2_DIMS_ORDER
        const uint value_base_p0 = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_v_idx, b1_idx, 0, 0, 0, val_packed_x);
#                else
        const uint value_base_p0 = INPUT2_GET_INDEX(b_v_idx, b1_idx, 0, val_packed_x);
#                endif
#            endif  // !BEAM_TABLE_TYPE
#        endif
#        if KV_COMP_PER_CHANNEL
        // The V scale / zp of this lane's column (head_size_idx), for every key.
        const VALUE_COMPRESSION_SCALE_COMPUTE_TYPE pc_v_scale =
            DECODE_VALUE_SCALE(val_scale[PC_INDEX(VALUE_COMPRESSION_SCALE, b_v_idx, b1_idx / BROADCAST_GROUP_SIZE, PC_V_CH(head_size_idx))]);
#            if USE_ASYMMETRIC_QUANTIZATION
        const VALUE_COMPRESSION_SCALE_COMPUTE_TYPE pc_v_zp =
            DECODE_VALUE_ZP(val_zp[PC_INDEX(VALUE_COMPRESSION_ZP, b_v_idx, b1_idx / BROADCAST_GROUP_SIZE, PC_V_CH(head_size_idx))]);
#            endif
#        endif

#        if SG_SCALE_FACTOR > 1
        const uint seq_len_start = (sgid / (V_HEAD_SIZE / SUBGROUP_SIZE)) * (SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR / SUBGROUP_SIZE);
        const uint seq_len_end = min(seq_len_start + (SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR / SUBGROUP_SIZE), partition_seq_len / SUBGROUP_SIZE);
#        else
        const uint seq_len_start = 0;
        const uint seq_len_end = partition_seq_len / SUBGROUP_SIZE;
#        endif

        for (uint seq_len = seq_len_start; seq_len < seq_len_end; seq_len++) {
#        ifdef BEAM_TABLE_TYPE
#            if IS_INT4_COMPRESSED
            const uint b_idx = beam_table[FUNC_CALL(
                get_bt_index_value)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx, b1_idx, 0, 0, start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid, val_packed_x)];
            uint value_offset = FUNC_CALL(
                get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid, val_packed_x);
#            else
            const uint b_idx = beam_table[FUNC_CALL(get_bt_index_value)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx,
                                                                        b1_idx,
                                                                        0,
                                                                        0,
                                                                        start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid,
                                                                        sgid * SUBGROUP_SIZE)];
            uint value_offset = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx,
                                                            b1_idx,
                                                            0,
                                                            0,
                                                            start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid,
                                                            sgid * SUBGROUP_SIZE);
#            endif
#        else
            const uint b_idx = b_v_idx;
#            if IS_INT4_COMPRESSED && !V_TRANSPOSED_READ
            uint value_offset = value_base_p0 + (start_partition_idx + (seq_len * SUBGROUP_SIZE)) * value_pitch;
#            elif defined(INPUT2_DIMS_ORDER)
            uint value_offset = FUNC_CALL(
                get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + (seq_len * SUBGROUP_SIZE), V_T_ROW_X(head_size_idx));
#            else
            uint value_offset = INPUT2_GET_INDEX(b_idx, b1_idx, start_partition_idx + (seq_len * SUBGROUP_SIZE), V_T_ROW_X(head_size_idx));
#            endif
#        endif

#        if IS_KV_COMPRESSED && !KV_COMP_PER_CHANNEL
            const uint comp_offset = GET_COMPRESSION_INDEX(VALUE_COMPRESSION_SCALE,
                                                           b_idx,
                                                           b1_idx / BROADCAST_GROUP_SIZE,
                                                           start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid,
                                                           0);
            VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_scale = DECODE_VALUE_SCALE(GET_SCALE(val_zp, val_scale, comp_offset));
#            if USE_ASYMMETRIC_QUANTIZATION
            VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_zp = DECODE_VALUE_ZP(GET_ZP(val_zp, val_scale, comp_offset));
#            endif
#        endif

            SOFTMAX_ACCUMULATOR_TYPE qk_val[TARGET_SEQ_LEN_BLOCK_SIZE];
            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                qk_val[seq_idx] = qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + seq_len * SUBGROUP_SIZE + sglid];
            }
#        if V_TRANSPOSED_READ && KV_COMP_PER_CHANNEL
            // value_offset is this lane's row (head_size_idx) at the block's first key: its 16 keys, 1 B each, at any
            // alignment (the row pitch is the cache's).
            const char16 v_row = vload16(0, (const __global char*)(value_input + value_offset));
#        elif V_TRANSPOSED_READ
            // value_offset is this lane's row (head_size_idx) at the block's first key: its 16 keys, read as 8 dwords
            // from the dword at or below the row start. A row starting 2 B off a dword (an odd pitch or start) takes
            // its 16th key alone and shifts by 16 bits; the read stays inside the block's keys.
            const __global ushort* v_row_p = (const __global ushort*)(value_input + value_offset);
            const uint v_mis = (uint)as_long(v_row_p) & 2u;
            uint8 v_w = vload8(0, (const __global uint*)((const __global char*)v_row_p - v_mis));
            if (sub_group_any(v_mis != 0)) {  // uniform
                const uint v_e = v_mis ? (uint)v_row_p[SUBGROUP_SIZE - 1] : 0u;
                const uint v_sh = v_mis ? 16u : 0u;
                const uint v_hm = v_mis ? 0xFFFF0000u : 0u;
                const uint v_an[9] = {v_w.s0, v_w.s1, v_w.s2, v_w.s3, v_w.s4, v_w.s5, v_w.s6, v_w.s7, v_e};
                uint v_t[8];
                unroll_for(uint j = 0; j < 8; j++) v_t[j] = (v_an[j] >> v_sh) | ((v_an[j + 1] << 16) & v_hm);
                v_w = (uint8)(v_t[0], v_t[1], v_t[2], v_t[3], v_t[4], v_t[5], v_t[6], v_t[7]);
            }
            const half16 v_row = as_half16(v_w);
#        endif

            unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
#        ifdef BEAM_TABLE_TYPE
#            if IS_INT4_COMPRESSED && !defined(V_HEAD_STRIDED)
                const INPUT2_TYPE value_packed =
                    (val_packed_x + sglid < K_HEAD_SIZE / 2) ? VALUE_READ(value_input, VALUE_BROADCAST_OFFSET(value_offset, i)) : (INPUT2_TYPE)0;
#            else
                const INPUT2_TYPE value_packed = VALUE_READ(value_input, VALUE_BROADCAST_OFFSET(value_offset, i));
#            endif
#        elif V_TRANSPOSED_READ
                const INPUT2_TYPE value_packed = v_row[i];
#        else
                const INPUT2_TYPE value_packed = VALUE_READ(value_input, value_offset);
#        endif

#        if IS_KV_COMPRESSED && IS_INT4_COMPRESSED && V_TRANSPOSED_READ
                // The lane's own byte row: nibble nibble_sel_p0 of each key's byte.
                INPUT2_TYPE v_byte = value_packed;
                char2 v_unpacked = unpack_to_char(*(uint4x2_t*)&v_byte);
                V_DEQUANT_TYPE value_val = (nibble_sel_p0 == 0 ? CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked.s0))
                                                               : CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked.s1)));
                value_val = DEQUANTIZE_KV(value_val, pc_v_zp, pc_v_scale);
#        elif IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                // INT4 adjacent packing: shuffle to get correct byte, select nibble by lane parity
                INPUT2_TYPE needed_byte = intel_sub_group_shuffle(value_packed, shuffle_src_p0);
                char2 v_unpacked = unpack_to_char(*(uint4x2_t*)&needed_byte);
                V_DEQUANT_TYPE value_val = (nibble_sel_p0 == 0 ? CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked.s0))
                                                               : CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked.s1)));
#            if KV_COMP_PER_CHANNEL
                value_val = DEQUANTIZE_KV(value_val, pc_v_zp, pc_v_scale);
#            else
                value_val = DEQUANTIZE_KV(value_val, sub_group_broadcast(comp_zp, i), sub_group_broadcast(comp_scale, i));
#            endif
#        elif KV_COMP_PER_CHANNEL && USE_ASYMMETRIC_QUANTIZATION
                V_DEQUANT_TYPE value_val = (value_packed - pc_v_zp) * pc_v_scale;
#        elif KV_COMP_PER_CHANNEL
                V_DEQUANT_TYPE value_val = value_packed * pc_v_scale;
#        elif IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                V_DEQUANT_TYPE value_val = (value_packed - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
#        elif IS_KV_COMPRESSED
                V_DEQUANT_TYPE value_val = (value_packed * sub_group_broadcast(comp_scale, i));
#        else
                INPUT2_COMPUTE_TYPE value_val = DECODE_INPUT2_COMPUTE_TYPE(value_packed);
#        endif
                const SOFTMAX_ACCUMULATOR_TYPE value_val_f = TO_SOFTMAX_ACCUMULATOR_TYPE(value_val);
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    acc[seq_idx] = mad(sub_group_broadcast(qk_val[seq_idx], i), value_val_f, acc[seq_idx]);
                }

#        ifndef BEAM_TABLE_TYPE
                value_offset += value_pitch;
#        endif
            }
        }

#        if SG_SCALE_FACTOR > 1
        if (sgid >= V_HEAD_SIZE / SUBGROUP_SIZE) {
#        endif

            for (uint seq_len = (partition_seq_len / SUBGROUP_SIZE) * SUBGROUP_SIZE; seq_len < partition_seq_len; seq_len++) {
#        ifdef BEAM_TABLE_TYPE
                const uint b_idx =
                    beam_table[FUNC_CALL(get_bt_index_value)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx, b1_idx, 0, 0, start_partition_idx + seq_len, head_size_idx)];
#        else
            const uint b_idx = b_v_idx;
#        endif

#        if IS_INT4_COMPRESSED && !V_TRANSPOSED_READ
#            ifdef BEAM_TABLE_TYPE
#                ifdef INPUT2_DIMS_ORDER
                const uint value_offset =
                    FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + seq_len, val_packed_x);
#                else
                const uint value_offset = INPUT2_GET_INDEX(b_idx, b1_idx, start_partition_idx + seq_len, val_packed_x);
#                endif
#            else
                const uint value_offset = value_base_p0 + (start_partition_idx + seq_len) * value_pitch;
#            endif
#        elif defined(INPUT2_DIMS_ORDER)
            const uint value_offset =
                FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + seq_len, V_T_ROW_X(head_size_idx));
#        else
            const uint value_offset = INPUT2_GET_INDEX(b_idx, b1_idx, start_partition_idx + seq_len, V_T_ROW_X(head_size_idx));
#        endif

#        if IS_KV_COMPRESSED && !KV_COMP_PER_CHANNEL
                const uint comp_offset = GET_COMPRESSION_INDEX(VALUE_COMPRESSION_SCALE, b_idx, b1_idx / BROADCAST_GROUP_SIZE, start_partition_idx + seq_len, 0);
                VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_scale = DECODE_VALUE_SCALE(GET_SCALE(val_zp, val_scale, comp_offset));
#            if USE_ASYMMETRIC_QUANTIZATION
                VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_zp = DECODE_VALUE_ZP(GET_ZP(val_zp, val_scale, comp_offset));
#            endif
#        endif

                SOFTMAX_ACCUMULATOR_TYPE qk_val[TARGET_SEQ_LEN_BLOCK_SIZE];
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    qk_val[seq_idx] = qk_local[seq_idx * SEQ_LEN_PARTITION_SIZE + seq_len];
                }

#        if IS_INT4_COMPRESSED && !defined(V_HEAD_STRIDED) && !V_TRANSPOSED_READ
                const INPUT2_TYPE value_packed = (val_packed_x + sglid < K_HEAD_SIZE / 2) ? VALUE_READ(value_input, value_offset) : (INPUT2_TYPE)0;
#        elif V_TRANSPOSED_READ
            const INPUT2_TYPE value_packed = value_input[value_offset];  // this lane's row
#        else
            const INPUT2_TYPE value_packed = VALUE_READ(value_input, value_offset);
#        endif
#        if IS_KV_COMPRESSED && IS_INT4_COMPRESSED && V_TRANSPOSED_READ
                INPUT2_TYPE v_byte = value_packed;
                char2 v_rem_unpacked = unpack_to_char(*(uint4x2_t*)&v_byte);
                V_DEQUANT_TYPE value_val = (nibble_sel_p0 == 0 ? CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_rem_unpacked.s0))
                                                               : CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_rem_unpacked.s1)));
                value_val = DEQUANTIZE_KV(value_val, pc_v_zp, pc_v_scale);
#        elif IS_KV_COMPRESSED && IS_INT4_COMPRESSED
            // INT4 adjacent packing: shuffle to get correct byte, select nibble by lane parity
            INPUT2_TYPE needed_byte = intel_sub_group_shuffle(value_packed, shuffle_src_p0);
            char2 v_rem_unpacked = unpack_to_char(*(uint4x2_t*)&needed_byte);
            V_DEQUANT_TYPE value_val = (nibble_sel_p0 == 0 ? CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_rem_unpacked.s0))
                                                           : CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_rem_unpacked.s1)));
#            if KV_COMP_PER_CHANNEL
            value_val = DEQUANTIZE_KV(value_val, pc_v_zp, pc_v_scale);
#            else
            value_val = DEQUANTIZE_KV(value_val, comp_zp, comp_scale);
#            endif
#        elif KV_COMP_PER_CHANNEL && USE_ASYMMETRIC_QUANTIZATION
            const V_DEQUANT_TYPE value_val = (value_packed - pc_v_zp) * pc_v_scale;
#        elif KV_COMP_PER_CHANNEL
            const V_DEQUANT_TYPE value_val = value_packed * pc_v_scale;
#        elif IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
            const V_DEQUANT_TYPE value_val = (value_packed - comp_zp) * comp_scale;
#        elif IS_KV_COMPRESSED
            const V_DEQUANT_TYPE value_val = (value_packed * comp_scale);
#        else
            const INPUT2_COMPUTE_TYPE value_val = DECODE_INPUT2_COMPUTE_TYPE(value_packed);
#        endif

                const SOFTMAX_ACCUMULATOR_TYPE value_val_f = TO_SOFTMAX_ACCUMULATOR_TYPE(value_val);
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    acc[seq_idx] = mad(qk_val[seq_idx], value_val_f, acc[seq_idx]);
                }
            }

#        if SG_SCALE_FACTOR > 1
        }  // if (sgid >= V_HEAD_SIZE / SUBGROUP_SIZE)
#        endif

#        if SG_SCALE_FACTOR > 1
#            if V_HEAD_SIZE > SEQ_LEN_PARTITION_SIZE
#                error "sdpa_opt.cl: qk_local reuse requires V_HEAD_SIZE <= SEQ_LEN_PARTITION_SIZE"
#            endif
        if ((partition_seq_len > (SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR)) || (partition_seq_len % SUBGROUP_SIZE != 0)) {
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sgid >= V_HEAD_SIZE / SUBGROUP_SIZE) {
                // Reuse qk_local SLM to sum-up results between two groups of subgroups in FP32
                qk_local[head_size_idx] = acc[0];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sgid < V_HEAD_SIZE / SUBGROUP_SIZE) {
                acc[0] += qk_local[head_size_idx];
            }
        }
#        endif

        // If the number of partitions is greater than 1, save results to the temporary buffer;
        // otherwise, save results directly to the main output.
#        if SG_SCALE_FACTOR > 1
        if (sgid < V_HEAD_SIZE / SUBGROUP_SIZE) {
#        endif
            if (num_of_partitions > 1) {
                const uint seq_idx_end = 1;
                for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                    // Data layout of tmp_output buf: [batch, heads_num, q_len, partition_idx, head_size]
                    const uint tmp_out_offset = b0_idx * (NUM_HEADS * TARGET_SEQ_LEN * num_of_partitions * V_HEAD_SIZE) +
                                                b1_idx * (TARGET_SEQ_LEN * num_of_partitions * V_HEAD_SIZE) +
                                                (target_seq_idx + seq_idx) * (num_of_partitions * V_HEAD_SIZE) + partition_idx * (V_HEAD_SIZE) + head_size_idx;
                    tmp_out[tmp_out_offset] = TO_OUTPUT_TYPE(acc[seq_idx]);
                }
            } else {
                const uint seq_idx_end = 1;
                for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                    const uint output_offset = SDPA_OUTPUT_GET_INDEX(b0_idx, b1_idx, target_seq_idx + seq_idx, head_size_idx);
                    output[output_offset] = TO_OUTPUT_TYPE(acc[seq_idx]);
                }
            }
#        if SG_SCALE_FACTOR > 1
        }  // if (sgid < V_HEAD_SIZE / SUBGROUP_SIZE) {
#        endif
    }  // Gemm2 calculation end
}

#    else
/* This version is used for 1st token */

#        if IS_PAGED_ATTENTION
#            define SOURCE_SEQ_LEN                                                                  \
                (subsequence_begins[gws_seq_indexes_correspondence[((uint)get_global_id(1))] + 1] - \
                 subsequence_begins[gws_seq_indexes_correspondence[((uint)get_global_id(1))]])

#            define TARGET_SEQ_LEN                                                                  \
                (subsequence_begins[gws_seq_indexes_correspondence[((uint)get_global_id(1))] + 1] - \
                 subsequence_begins[gws_seq_indexes_correspondence[((uint)get_global_id(1))]])

#            define PA_BUFFERS , subsequence_begins, blocked_indexes_start, blocked_indexes_end, gws_seq_indexes_correspondence

#            define PA_BUFFERS_ARGS                                                                                                                   \
                , const __global INPUT3_TYPE *subsequence_begins, const __global int *blocked_indexes_start, const __global int *blocked_indexes_end, \
                    const __global int *gws_seq_indexes_correspondence
#        else
#            define PA_BUFFERS
#            define PA_BUFFERS_ARGS
#        endif
#        if HAS_ATTN_MASK_INPUT
#            define ATTN_MASK_BUFFER     , attn_mask
#            define ATTN_MASK_BUFFER_ARG , const __global INPUT3_TYPE* attn_mask
#        else
#            define ATTN_MASK_BUFFER
#            define ATTN_MASK_BUFFER_ARG
#        endif

#        if HAS_SCALE_INPUT
#            define ATTN_SCALE_BUFFER     , scale
#            define ATTN_SCALE_BUFFER_ARG , const __global SCALE_TYPE* scale
#        else
#            define ATTN_SCALE_BUFFER
#            define ATTN_SCALE_BUFFER_ARG
#        endif

// Q*K^T score and scale type: f32 until SoftMax on both paths, since f16 loses the differences between large scores
// and the unscaled scores can leave the f16 range. FlashAttention-2 stores them to its OUTPUT_COMPUTE_TYPE SLM buffer
// relative to the maximum of their key block (see softmax_scale).
#        define QK_ACC_TYPE                       SOFTMAX_ACCUMULATOR_TYPE
#        define TO_QK_ACC_TYPE(val)               TO_SOFTMAX_ACCUMULATOR_TYPE(val)
#        define QK_ACC_VAL_ZERO                   SOFTMAX_ACCUMULATOR_VAL_ZERO
#        define QK_ACC_VAL_ONE                    SOFTMAX_ACCUMULATOR_VAL_ONE
#        define QK_ACC_VAL_MIN                    SOFTMAX_ACCUMULATOR_VAL_MIN
#        define QK_ACC_VAL_MAX                    SOFTMAX_ACCUMULATOR_VAL_MAX
#        define QK_ACC_MIN_FUNC                   SOFTMAX_ACCUMULATOR_MIN_FUNC
#        define QK_ACC_MAX_FUNC                   SOFTMAX_ACCUMULATOR_MAX_FUNC
// Convert before the broadcast: once per key row instead of once per multiply-add.
#        define QK_ACC_MAD(key, lane, query, acc) mad(sub_group_broadcast(TO_SOFTMAX_ACCUMULATOR_TYPE(key), lane), TO_SOFTMAX_ACCUMULATOR_TYPE(query), acc)
#        define QK_ACC_VEC_TYPE                   MAKE_VECTOR_TYPE(QK_ACC_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE)
#        define MASK_VECTOR_TYPE                  QK_ACC_VEC_TYPE

inline MASK_VECTOR_TYPE FUNC(load_attn_mask)(OPTIONAL_SHAPE_INFO_ARG uint b0_idx,
                                             uint b1_idx,
                                             uint target_seq_idx,
                                             uint source_seq_idx ATTN_MASK_BUFFER_ARG ATTN_SCALE_BUFFER_ARG PA_BUFFERS_ARGS) {
#        ifdef STATIC_SCALAR_ATTN_MASK_VALUE
    MASK_VECTOR_TYPE mask_vec = STATIC_SCALAR_ATTN_MASK_VALUE;
#        else
    MASK_VECTOR_TYPE mask_vec = QK_ACC_VAL_ZERO;
#        endif
#        if !IS_CAUSAL && HAS_ATTN_MASK_INPUT
    const uint attn_mask_offset = INPUT3_GET_INDEX_SAFE(b0_idx, b1_idx, target_seq_idx, source_seq_idx);
    // A mask broadcast over the keys (e.g. a scalar mask) has a single element along X; the _SAFE index above wraps
    // to it, so the following keys must not step past it.
    const uint mask_key_pitch = INPUT3_SIZE_X == 1 ? 0 : 1;
    if (target_seq_idx >= (uint)TARGET_SEQ_LEN) {
        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
            mask_vec[i] = NAN;
        }
    } else {
        if (source_seq_idx + SUBGROUP_SIZE <= (uint)SOURCE_SEQ_LEN) {
            unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                const INPUT3_TYPE mask_val = attn_mask[attn_mask_offset + i * mask_key_pitch];
                mask_vec[i] = TO_QK_ACC_TYPE(DECODE_INPUT3_COMPUTE_TYPE(mask_val));
            }
        } else {
            // NOTE: do not assign the float literal NAN into an INPUT3_TYPE (e.g. ushort for bf16)
            // intermediate: that would truncate/reinterpret NAN through an integer conversion and
            // corrupt the bit pattern, producing a large finite garbage value instead of NaN after
            // decode. Decode the real value first and only use NaN in float (mask_vec) space.
            const uint max_mask_offset = min(source_seq_idx + SUBGROUP_SIZE, (uint)SOURCE_SEQ_LEN);
            for (uint i = 0; i < SUBGROUP_SIZE; i++) {
                if (source_seq_idx + i < max_mask_offset) {
                    const INPUT3_TYPE mask_val = attn_mask[attn_mask_offset + i * mask_key_pitch];
                    mask_vec[i] = TO_QK_ACC_TYPE(DECODE_INPUT3_COMPUTE_TYPE(mask_val));
                } else {
                    mask_vec[i] = NAN;
                }
            }
        }
    }
#        endif

#        if !IS_CAUSAL && !HAS_ATTN_MASK_INPUT
    if (target_seq_idx >= (uint)TARGET_SEQ_LEN) {
        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
            mask_vec[i] = NAN;
        }
    } else {
        const uint max_mask_offset = min(source_seq_idx + SUBGROUP_SIZE, (uint)SOURCE_SEQ_LEN);
        for (uint i = 0; i < SUBGROUP_SIZE; i++) {
            mask_vec[i] = source_seq_idx + i < max_mask_offset ? 0 : NAN;
        }
    }
#        endif

#        if IS_CAUSAL
#            if !IS_PAGED_ATTENTION && CAUSAL_MASK_LOWER_RIGHT
    const uint causal_offset = max(0, (int)SOURCE_SEQ_LEN - (int)TARGET_SEQ_LEN);
#            else
    const uint causal_offset = 0;
#            endif
    if (target_seq_idx >= (uint)TARGET_SEQ_LEN) {
        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
            mask_vec[i] = NAN;
        }
    } else {
        for (uint i = 0; i < SUBGROUP_SIZE; i++) {
#            if SLIDING_WINDOW_SIZE != 0
            if ((source_seq_idx + i > target_seq_idx + causal_offset) ||
                (target_seq_idx + causal_offset >= SLIDING_WINDOW_SIZE && source_seq_idx + i < target_seq_idx + causal_offset - SLIDING_WINDOW_SIZE + 1))
#            else
            if (source_seq_idx + i > target_seq_idx + causal_offset)
#            endif
                mask_vec[i] = NAN;
        }
    }
#        endif

#        if HAS_SCALE_INPUT
    const QK_ACC_TYPE scale_val = QK_ACC_VAL_ONE / TO_QK_ACC_TYPE(DECODE_INPUT4_COMPUTE_TYPE(*scale));
#        else
    const QK_ACC_TYPE scale_val = TO_QK_ACC_TYPE(STATIC_SCALE_VALUE_INV);
#        endif

    // Apply scale to attn_mask
#        if IS_CAUSAL || HAS_ATTN_MASK_INPUT || defined(STATIC_SCALAR_ATTN_MASK_VALUE)
    mask_vec *= scale_val;
#        endif

    return mask_vec;
}

#        if IS_PAGED_ATTENTION && HAS_ALIBI
#            if HAS_SCALE_INPUT && HAS_ATTN_MASK_INPUT
#                define ALIBI_TYPE INPUT5_TYPE
#            else
#                define ALIBI_TYPE INPUT4_TYPE
#            endif
#        endif

typedef struct __attribute__((__packed__)) {
    int min;
    int max;
    int subgroup_max;
} FUNC(seq_range);

// This is needed, because this file can be included multiple times with different macro definitions
// and error of redefinition of struct can happen.
#        define SEQ_RANGE FUNC(seq_range)

#        if SLIDING_WINDOW_SIZE != 0
inline SEQ_RANGE FUNC(calc_sliding_window_seq_range)(const SEQ_RANGE default_seq_range) {
    SEQ_RANGE range = default_seq_range;
    range.min = default_seq_range.max - SLIDING_WINDOW_SIZE + 1;
    return range;
}
#        endif

#        if HAS_TOKEN_TYPE_IDS
// Cooperative wg search for the first zero idx in token_type_ids.
#            define FIND_FIRST_ZERO_IDX_WG_TEMPLATE(CLEAR_VAL, REDUCTION_OP, ADVANCE_EXPRESSION, EDGE_CASE_CHECK, INIT_IDX) \
                const int sgid = get_sub_group_id();                                                                        \
                const int sglid = get_sub_group_local_id();                                                                 \
                const int lid = get_local_linear_id();                                                                      \
                const int num_of_work_items = get_num_sub_groups() * get_sub_group_size();                                  \
                                                                                                                            \
                const int base = start_idx;                                                                                 \
                int idx_this_thread = INIT_IDX;                                                                             \
                int block_first_idx = CLEAR_VAL;                                                                            \
                bool work_group_should_contine_loop = true;                                                                 \
                while (work_group_should_contine_loop) {                                                                    \
                    const bool is_zero = idx_this_thread EDGE_CASE_CHECK ? token_type_ids[idx_this_thread] == 0 : true;     \
                    int min_idx_this_subgroup = sub_group_reduce_##REDUCTION_OP(is_zero ? idx_this_thread : CLEAR_VAL);     \
                                                                                                                            \
                    if (sglid == 0)                                                                                         \
                        reduction_buffer[sgid] = min_idx_this_subgroup;                                                     \
                                                                                                                            \
                    barrier(CLK_LOCAL_MEM_FENCE);                                                                           \
                                                                                                                            \
                    int reduce_val = CLEAR_VAL;                                                                             \
                    for (int idx = sglid; idx < SUBGROUPS_PER_WG; idx += SUBGROUP_SIZE) {                                   \
                        reduce_val = REDUCTION_OP(reduce_val, reduction_buffer[idx]);                                       \
                    }                                                                                                       \
                                                                                                                            \
                    block_first_idx = sub_group_reduce_##REDUCTION_OP(reduce_val);                                          \
                    idx_this_thread ADVANCE_EXPRESSION num_of_work_items;                                                   \
                    work_group_should_contine_loop = (block_first_idx == CLEAR_VAL);                                        \
                }                                                                                                           \
                return block_first_idx;

inline int FUNC(find_first_zero_to_the_right_wg)(const __global int* token_type_ids, __local int* reduction_buffer, int start_idx, int seq_len) {
    FIND_FIRST_ZERO_IDX_WG_TEMPLATE(INT_MAX, min, +=, < seq_len, base + lid)
}

inline int FUNC(find_first_zero_to_the_left_wg)(const __global int* token_type_ids, __local int* reduction_buffer, int start_idx, int seq_len) {
    FIND_FIRST_ZERO_IDX_WG_TEMPLATE(INT_MIN, max, -=, >= 0, base - num_of_work_items + lid)
}

// Function calculates the range of bidirectional mask for this work item.
inline SEQ_RANGE FUNC(calc_bi_dir_seq_range)(const __global int* token_type_ids,
                                             __local int* reduction_buffer,
                                             const int seq_len,
                                             const SEQ_RANGE default_seq_range,
                                             bool begin_needed) {
    // For this wg, each subgroup's work item min and max seq idx
    // will be in the range of:
    // [default_seq_range.subgroup_max - SUBGROUP_SIZE, default_seq_range.subgroup_max]
    // So we can safetly assume that wg have to check:
    // 1) where ends token group starting from default_seq_range.subgroup_max
    // 2) where begins token group starting from default_seq_range.subgroup_max - SUBGROUP_SIZE
    // becasue it will be the same for all work items.
    // Wg will simply cooperatively calculate the first idx for which the token_type_id
    // is equal to zero to the left and right from the above range.

    // Optimization assumptions:
    // 1) default_block_range_end - default_block_range_begin <= SUBGROUP_SIZE
    // 2) all subgroups work on the same default_block_range

    const int default_block_range_begin = max(0, default_seq_range.subgroup_max - SUBGROUP_SIZE);
    const int default_block_range_end = default_seq_range.subgroup_max;
    int found_block_range_end = default_block_range_end;
    int found_block_range_begin = default_block_range_begin;

    // Full-range fallback for lanes that do not correspond to a real target row.
    // Do not return on lane-local conditions before the cooperative searches below,
    // because the helpers use work-group barriers.
    SEQ_RANGE fallback_range;
    fallback_range.min = 0;
    fallback_range.max = seq_len > 0 ? seq_len - 1 : 0;
    fallback_range.subgroup_max = min(default_block_range_end, seq_len);

    // These conditions are block-uniform and protect the barrier-free reads below.
    if (default_block_range_end <= 0 || default_block_range_end > seq_len || default_block_range_begin >= seq_len) {
        return fallback_range;
    }

    // block cooperative search for token group end
    if (token_type_ids[default_block_range_end - 1] == 1) {
        found_block_range_end = FUNC_CALL(find_first_zero_to_the_right_wg)(token_type_ids, reduction_buffer, default_block_range_end, seq_len);
    }

    // block cooperative search for token group start
    if (token_type_ids[default_block_range_begin] == 1 && begin_needed) {
        found_block_range_begin = FUNC_CALL(find_first_zero_to_the_left_wg)(token_type_ids, reduction_buffer, default_block_range_begin - 1, seq_len) + 1;
    }

    int token_group_end = default_seq_range.max;
    int token_group_begin = default_seq_range.max;

    // Lane-local fallback is only safe after all cooperative searches complete.
    if (token_group_end >= seq_len) {
        return fallback_range;
    }

    // Special case: image group is less than subgroup size.
    if (token_type_ids[token_group_end] == 1) {
        int new_group_end = token_group_end + 1;
        while (new_group_end < default_block_range_end && token_type_ids[new_group_end] == 1) {
            new_group_end++;
        }
        token_group_end = new_group_end - 1;

        if (token_group_end == (default_block_range_end - 1)) {
            token_group_end = found_block_range_end - 1;
        }

        if (begin_needed) {
            int new_group_begin = token_group_begin - 1;
            while (new_group_begin >= default_block_range_begin && token_type_ids[new_group_begin] == 1) {
                new_group_begin--;
            }
            token_group_begin = new_group_begin + 1;

            if (token_group_begin == default_block_range_begin) {
                token_group_begin = found_block_range_begin;
            }
        }
    }

    SEQ_RANGE range;
    range.min = token_group_begin;
    range.max = token_group_end;
    range.subgroup_max = found_block_range_end;
    return range;
}
#        endif

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(sdpa_opt)
(OPTIONAL_SHAPE_INFO_ARG const __global INPUT0_TYPE* query_input,
 const __global INPUT1_TYPE* key_input,
 const __global INPUT2_TYPE* value_input,
#        if IS_PAGED_ATTENTION
 const __global INPUT3_TYPE* subsequence_begins,
#        endif
#        if HAS_ATTN_MASK_INPUT
 const __global INPUT3_TYPE* attn_mask,
#        endif
#        if HAS_SCALE_INPUT
 const __global SCALE_TYPE* scale,
#        endif
#        if IS_PAGED_ATTENTION && HAS_ALIBI
 const __global ALIBI_TYPE* alibi_slopes,
#        endif
#        if IS_PAGED_ATTENTION && HAS_TOKEN_TYPE_IDS
 const __global int* token_type_ids,
#        endif
#        if HAS_SINK_INPUT
 const __global SINK_DATA_T* sink_ptr,
#        endif
 __global OUTPUT_TYPE* output,
#        if IS_KV_COMPRESSED
 const __global KEY_COMPRESSION_SCALE_TYPE* key_scale,
 const __global VALUE_COMPRESSION_SCALE_TYPE* val_scale,
#            if HAS_KV_CACHE_ZP_INPUT
 const __global KEY_COMPRESSION_ZP_TYPE* key_zp,
 const __global VALUE_COMPRESSION_ZP_TYPE* val_zp,
#            endif
#        endif
#        ifdef BEAM_TABLE_TYPE
 const __global BEAM_TABLE_TYPE* beam_table,
#        endif
#        if IS_PAGED_ATTENTION
 const __global int* blocked_indexes_start,
 const __global int* blocked_indexes_end,
 const __global int* gws_seq_indexes_correspondence
#            if PAGED_ATTENTION_SCORES_OUTPUT
 ,
 __global SOFTMAX_ACCUMULATOR_TYPE* softmax_results,
 const __global int* subsequence_offsets
#                if IS_PAGED_ATTENTION && HAS_SCORE_AGGREGATION
 ,
 const __global int* cumulative_score_aggregation_sum
#                endif
 ,
 __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
 __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
 __global OUTPUT_TYPE* tmp_out,
 const uint aligned_max_context_len
#            endif
#        else
 __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
 __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
 __global OUTPUT_TYPE* tmp_out
#        endif
) {
#        if TARGET_SEQ_LEN_BLOCK_SIZE != 16
#            error sdpa_opt.cl: unsupported TARGET_SEQ_LEN_BLOCK_SIZE
#        endif
#        if IS_FLASHATTEN_V2 && TARGET_SEQ_LEN_BLOCK_SIZE != SUBGROUP_SIZE
#            error sdpa_opt.cl: FlashAttention-2 SoftMax expects key blocks of SUBGROUP_SIZE keys
#        endif

// Define indexes variables using macro declarations to avoid register spills
#        define batch_idx     ((uint)get_global_id(0))
#        define num_heads_dim ((uint)get_global_id(0))
#        define b0_idx        (batch_idx / NUM_HEADS)
#        define b1_idx        (batch_idx % NUM_HEADS)
    // Q/K/V batch may be broadcast (the output batch is their numpy broadcast): wrap the batch index by their own batch size.
    // The flags are compile-time, so the modulo is dropped when no broadcast is needed.
#        if BROADCAST_Q_BATCH
#            define b_q_idx (b0_idx % Q_BATCH_NUM)
#        else
#            define b_q_idx (b0_idx)
#        endif
#        if BROADCAST_K_BATCH
#            define b_k_idx (b0_idx % K_BATCH_NUM)
#        else
#            define b_k_idx (b0_idx)
#        endif
#        if BROADCAST_V_BATCH
#            define b_v_idx (b0_idx % V_BATCH_NUM)
#        else
#            define b_v_idx (b0_idx)
#        endif
#        define target_seq_dim ((uint)get_global_id(1))
#        if IS_PAGED_ATTENTION
#            define target_seq_idx ((uint)block_start_pos - subsequence_begins[gws_seq_indexes_correspondence[target_seq_dim]])
#        else
#            define target_seq_idx ((uint)get_global_id(1) * TARGET_SEQ_LEN_BLOCK_SIZE)
#        endif
#        if SG_SCALE_FACTOR > 1
#            define head_size_idx ((uint)get_local_id(2) % V_HEAD_SIZE)
#        elif SG_SCALE_FACTOR == 1
#            define head_size_idx ((uint)get_local_id(2))
#        else
#            error "sdpa_opt.cl: Unsupported scale factor"
#        endif
#        define sglid (uint) get_sub_group_local_id()
#        define sgid  (uint) get_sub_group_id()

#        ifdef PA_COMPACT_QUERY_SLM
    // PA reads uncompressed Q and applies the scale after the dot product, so Q can stay in BF16 in SLM.
    __local INPUT0_TYPE slm_query[K_HEAD_SIZE * TARGET_SEQ_LEN_BLOCK_SIZE];
#            define STORE_SLM_QUERY(v)  (v)
#            define LOAD_SLM_QUERY(idx) DECODE_INPUT0_COMPUTE_TYPE(slm_query[idx])
#        else
    __local INPUT0_COMPUTE_TYPE slm_query[K_HEAD_SIZE * TARGET_SEQ_LEN_BLOCK_SIZE];
#            define STORE_SLM_QUERY(v)  (DECODE_INPUT0_COMPUTE_TYPE(v) * scale_val)
#            define LOAD_SLM_QUERY(idx) slm_query[idx]
#        endif

    // SLM buffer for intermediate QK results (reused for cross-subgroup FP32 reduction when SG_SCALE_FACTOR > 1)
    __local union {
        OUTPUT_COMPUTE_TYPE qk[TARGET_SEQ_LEN_BLOCK_SIZE][SEQ_LEN_PARTITION_SIZE];
#        if SG_SCALE_FACTOR > 1
        SOFTMAX_ACCUMULATOR_TYPE reduce[TARGET_SEQ_LEN_BLOCK_SIZE][(SG_SCALE_FACTOR - 1) * V_HEAD_SIZE];
#        endif
    } slm_qk_buf;
#        define slm_qk_vals (slm_qk_buf.qk)

    // SLM buffers for SoftMax calculation and qk_max/qk_sums results aggregation across all WGs
#        if IS_FLASHATTEN_V2
    __local SOFTMAX_ACCUMULATOR_TYPE slm_qk_max_vals[TARGET_SEQ_LEN_BLOCK_SIZE][SUBGROUPS_PER_WG];
#        else
    __local SOFTMAX_ACCUMULATOR_TYPE slm_qk_max_vals[SUBGROUPS_PER_WG][TARGET_SEQ_LEN_BLOCK_SIZE];
    __local SOFTMAX_ACCUMULATOR_TYPE slm_exp_sum_vals[SUBGROUPS_PER_WG * TARGET_SEQ_LEN_BLOCK_SIZE];
#        endif

    // SLM buffers for SoftMax recalculation for current iteration based on the previous results
    __local SOFTMAX_ACCUMULATOR_TYPE slm_exp_sum_prev[TARGET_SEQ_LEN_BLOCK_SIZE];
    __local SOFTMAX_ACCUMULATOR_TYPE slm_max_val_prev[TARGET_SEQ_LEN_BLOCK_SIZE];
#        if IS_FLASHATTEN_V2
    __local SOFTMAX_ACCUMULATOR_TYPE slm_update_factor[TARGET_SEQ_LEN_BLOCK_SIZE];
#        else
    __local SOFTMAX_ACCUMULATOR_TYPE slm_exp_sum_cur[TARGET_SEQ_LEN_BLOCK_SIZE];
    __local SOFTMAX_ACCUMULATOR_TYPE slm_max_val_cur[TARGET_SEQ_LEN_BLOCK_SIZE];
#        endif

#        ifdef HAS_TOKEN_TYPE_IDS
    // NOTE: if allocation of reduce_buffer causes SLM spill,
    // we can reuse any other big enough allocated buffer.
    // Having separate buffer makes the code easier to understand.
    __local int reduce_buffer[SUBGROUPS_PER_WG];

#            if SUBGROUPS_PER_WG * SUBGROUP_SIZE != SEQ_LEN_PARTITION_SIZE
#                error "sdpa_opt.cl: Unsupported configuration with token type ids. SUBGROUPS_PER_WG * SUBGROUP_SIZE must be equal to SEQ_LEN_PARTITION_SIZE."
#            endif
#        endif

#        if IS_PAGED_ATTENTION
    const uint block_start_pos = blocked_indexes_start[target_seq_dim];
    const uint block_end_pos = blocked_indexes_end[target_seq_dim];
    const uint seq_idx_end = block_end_pos - block_start_pos;
#        else
    const uint seq_idx_end = min(TARGET_SEQ_LEN - target_seq_idx, (uint)TARGET_SEQ_LEN_BLOCK_SIZE);
#        endif

#        if IS_CAUSAL
#            if !IS_PAGED_ATTENTION && CAUSAL_MASK_LOWER_RIGHT
    const uint causal_offset = max(0, (int)SOURCE_SEQ_LEN - (int)TARGET_SEQ_LEN);
#            else
    const uint causal_offset = 0;
#            endif
    const SEQ_RANGE default_this_work_item_seq_range = {0, target_seq_idx + sglid + causal_offset, target_seq_idx + seq_idx_end + causal_offset};
    SEQ_RANGE this_work_item_seq_range_temp = default_this_work_item_seq_range;

#            if IS_PAGED_ATTENTION
#                if HAS_TOKEN_TYPE_IDS
    // token_type_ids covers all subsequences, but the indexes below are per subsequence: move to this subsequence.
    const __global int* subsequence_token_type_ids = token_type_ids + subsequence_begins[gws_seq_indexes_correspondence[target_seq_dim]];
    const SEQ_RANGE bi_dir_range =
        FUNC_CALL(calc_bi_dir_seq_range)(subsequence_token_type_ids, reduce_buffer, SOURCE_SEQ_LEN, default_this_work_item_seq_range, SLIDING_WINDOW_SIZE != 0);
    this_work_item_seq_range_temp = bi_dir_range;
#                endif  //< HAS_TOKEN_TYPE_IDS

#                if SLIDING_WINDOW_SIZE != 0
    const SEQ_RANGE sliding_window_range = FUNC_CALL(calc_sliding_window_seq_range)(default_this_work_item_seq_range);
    this_work_item_seq_range_temp = sliding_window_range;
#                else
    // If sliding window is not present, use the default causal start range.
    this_work_item_seq_range_temp.min = default_this_work_item_seq_range.min;
#                endif  //< SLIDING_WINDOW_SIZE

#                if HAS_TOKEN_TYPE_IDS && SLIDING_WINDOW_SIZE != 0
    // If both token type ids and sliding window are present, take the intersection of the two ranges
    this_work_item_seq_range_temp.min = min(bi_dir_range.min, sliding_window_range.min);
    this_work_item_seq_range_temp.max = max(bi_dir_range.max, sliding_window_range.max);
    this_work_item_seq_range_temp.subgroup_max = max(bi_dir_range.subgroup_max, sliding_window_range.subgroup_max);
#                endif  //< HAS_TOKEN_TYPE_IDS && SLIDING_WINDOW_SIZE
#            else       //< !IS_PAGED_ATTENTION
#                if SLIDING_WINDOW_SIZE != 0
    this_work_item_seq_range_temp.min = max(0, this_work_item_seq_range_temp.max - SLIDING_WINDOW_SIZE + 1);
#                endif
#            endif  //< IS_PAGED_ATTENTION

    const SEQ_RANGE this_work_item_seq_range = this_work_item_seq_range_temp;
#        endif      //< IS_CAUSAL

    const uint num_read_blocks = K_HEAD_SIZE == V_HEAD_SIZE ? 1 : CEIL_DIV(K_HEAD_SIZE, V_HEAD_SIZE);

    for (int read_blk_idx = 0; read_blk_idx < num_read_blocks; read_blk_idx++) {
        uint k_head_size_idx = (read_blk_idx * V_HEAD_SIZE * SG_SCALE_FACTOR + get_local_id(2)) % K_HEAD_SIZE;
        uint k_sgid = read_blk_idx * K_HEAD_SIZE * SG_SCALE_FACTOR / TARGET_SEQ_LEN_BLOCK_SIZE / num_read_blocks + sgid;
        // Load Q input to SLM and transpose it
#        if IS_PAGED_ATTENTION
        uint query_offset = INPUT0_OFFSET + block_start_pos * (K_HEAD_SIZE * NUM_HEADS + INPUT0_PAD_BEFORE_FEATURE_NUM + INPUT0_PAD_AFTER_FEATURE_NUM) +
                            num_heads_dim * K_HEAD_SIZE + k_head_size_idx;
        const uint query_pitch = (K_HEAD_SIZE * NUM_HEADS + INPUT0_PAD_BEFORE_FEATURE_NUM + INPUT0_PAD_AFTER_FEATURE_NUM);
#        else
#            ifdef INPUT0_DIMS_ORDER
        uint query_offset = FUNC_CALL(get_input0_index)(OPTIONAL_SHAPE_INFO_TENSOR b_q_idx, b1_idx, 0, 0, target_seq_idx, (k_head_size_idx));
        uint query_offset_next_seq = FUNC_CALL(get_input0_index)(OPTIONAL_SHAPE_INFO_TENSOR b_q_idx, b1_idx, 0, 0, target_seq_idx + 1, (k_head_size_idx));
        const uint query_pitch = query_offset_next_seq - query_offset;
#            else
        uint query_offset = INPUT0_GET_INDEX(b_q_idx, b1_idx, target_seq_idx, (k_head_size_idx));

        const uint query_pitch = K_HEAD_SIZE;
#            endif
#        endif
        uint query_local_offset = k_head_size_idx * TARGET_SEQ_LEN_BLOCK_SIZE;

#        ifndef PA_COMPACT_QUERY_SLM
        // Scaling before QK improves accuracy for compressed KV but is slower for uncompressed KV.
#            if IS_KV_COMPRESSED
#                if HAS_SCALE_INPUT
        const INPUT0_COMPUTE_TYPE scale_val = TO_INPUT0_COMPUTE_TYPE(DECODE_INPUT4_COMPUTE_TYPE(*scale));
#                else
        const INPUT0_COMPUTE_TYPE scale_val = TO_INPUT0_COMPUTE_TYPE(STATIC_SCALE_VALUE);
#                endif
#            else
        const INPUT0_COMPUTE_TYPE scale_val = INPUT0_VAL_ONE;
#            endif
#        endif

        if (seq_idx_end != TARGET_SEQ_LEN_BLOCK_SIZE) {
#        ifdef K_HEAD_SIZE_LEFTOVER
            if ((k_sgid + 1) * SUBGROUP_SIZE <= K_HEAD_SIZE) {
                for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                    INPUT0_TYPE val = BLOCK_READN(INPUT0_TYPE, 1, query_input, query_offset);

                    slm_query[query_local_offset] = STORE_SLM_QUERY(val);
                    query_offset += query_pitch;
                    query_local_offset++;
                }
            } else {
                // remainder
                int valid_workers = K_HEAD_SIZE - k_sgid * SUBGROUP_SIZE;
                // valid_workers can be negative when extra subgroups (dispatched to cover a larger
                // V_HEAD_SIZE) exceed what's needed for K_HEAD_SIZE. Comparing unsigned sglid against
                // a negative int would implicitly convert it to a huge unsigned value, making the
                // condition true for all lanes and corrupting slm_query. Cast sglid to int instead.
                if ((int)sglid < valid_workers) {
                    unroll_for(uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                        INPUT0_TYPE val = query_input[query_offset];
                        slm_query[query_local_offset] = STORE_SLM_QUERY(val);
                        query_offset += query_pitch;
                        query_local_offset++;
                    }
                }
            }
#        else
            if (k_sgid * SUBGROUP_SIZE < K_HEAD_SIZE) {
                for (uint seq_idx = 0; seq_idx < seq_idx_end; seq_idx++) {
                    INPUT0_TYPE val = BLOCK_READN(INPUT0_TYPE, 1, query_input, query_offset);
                    slm_query[query_local_offset] = STORE_SLM_QUERY(val);
                    query_offset += query_pitch;
                    query_local_offset++;
                }
            }
#        endif
        } else {
#        if SG_SCALE_FACTOR == 2
            if (k_sgid < (K_HEAD_SIZE / SUBGROUP_SIZE)) {
                unroll_for(uint seq_idx = 0; seq_idx < (TARGET_SEQ_LEN_BLOCK_SIZE / SG_SCALE_FACTOR); seq_idx++) {
                    INPUT0_TYPE val = BLOCK_READN(INPUT0_TYPE, 1, query_input, query_offset);
                    slm_query[query_local_offset] = STORE_SLM_QUERY(val);
                    query_offset += query_pitch;
                    query_local_offset++;
                }
            } else {
                query_local_offset += (TARGET_SEQ_LEN_BLOCK_SIZE / SG_SCALE_FACTOR);
                query_offset += query_pitch * (TARGET_SEQ_LEN_BLOCK_SIZE / SG_SCALE_FACTOR);
                unroll_for(uint seq_idx = 0; seq_idx < (TARGET_SEQ_LEN_BLOCK_SIZE / SG_SCALE_FACTOR); seq_idx++) {
                    INPUT0_TYPE val = BLOCK_READN(INPUT0_TYPE, 1, query_input, query_offset);

                    slm_query[query_local_offset] = STORE_SLM_QUERY(val);
                    query_offset += query_pitch;
                    query_local_offset++;
                }
            }
#        elif SG_SCALE_FACTOR == 4
            query_local_offset += (k_sgid / (SUBGROUPS_PER_WG / SG_SCALE_FACTOR)) * (TARGET_SEQ_LEN_BLOCK_SIZE / SG_SCALE_FACTOR);
            query_offset += query_pitch * (k_sgid / (SUBGROUPS_PER_WG / SG_SCALE_FACTOR)) * (TARGET_SEQ_LEN_BLOCK_SIZE / SG_SCALE_FACTOR);
            unroll_for(uint seq_idx = 0; seq_idx < (TARGET_SEQ_LEN_BLOCK_SIZE / SG_SCALE_FACTOR); seq_idx++) {
                INPUT0_TYPE val = BLOCK_READN(INPUT0_TYPE, 1, query_input, query_offset);

                slm_query[query_local_offset] = STORE_SLM_QUERY(val);
                query_offset += query_pitch;
                query_local_offset++;
            }
#        else
            // Load query_input to slm_query. E.g., if TARGET_SEQ_LEN_BLOCK_SIZE = 16 && K_HEAD_SIZE == 72 && # subgroups = 5
            //     16 (TARGET_SEQ_LEN_BLOCK_SIZE)
            // ------------
            // |   sg0     | 16
            // |-----------|
            // |   sg1     | 16
            // |-----------|
            // |   sg2     | 16
            // |-----------|
            // |   sg3     | 16
            // |-----------|
            // |   sg4     | 8 // remainder of head
            // -------------
            //    slm_query
            if ((k_sgid + 1) * TARGET_SEQ_LEN_BLOCK_SIZE <= K_HEAD_SIZE) {
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    INPUT0_TYPE val = BLOCK_READN(INPUT0_TYPE, 1, query_input, query_offset);

                    slm_query[query_local_offset] = STORE_SLM_QUERY(val);
                    query_offset += query_pitch;
                    query_local_offset++;
                }
            } else {
                // remainder
                int valid_workers = K_HEAD_SIZE - k_sgid * SUBGROUP_SIZE;
                // valid_workers can be negative when extra subgroups (dispatched to cover a larger
                // V_HEAD_SIZE) exceed what's needed for K_HEAD_SIZE. Comparing unsigned sglid against
                // a negative int would implicitly convert it to a huge unsigned value, making the
                // condition true for all lanes and corrupting slm_query. Cast sglid to int instead.
                if ((int)sglid < valid_workers) {
                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        INPUT0_TYPE val = query_input[query_offset];
                        slm_query[query_local_offset] = STORE_SLM_QUERY(val);
                        query_offset += query_pitch;
                        query_local_offset++;
                    }
                }
            }
#        endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    {
#        if TARGET_SEQ_LEN_BLOCK_SIZE <= SUBGROUP_SIZE
        // Initialize slm buffers with MIN and ZERO values
        if (sgid == 0 && sglid < TARGET_SEQ_LEN_BLOCK_SIZE) {
            slm_max_val_prev[sglid] = SOFTMAX_ACCUMULATOR_VAL_MIN;
            slm_exp_sum_prev[sglid] = SOFTMAX_ACCUMULATOR_VAL_ZERO;
#            if IS_FLASHATTEN_V2
            slm_update_factor[sglid] = SOFTMAX_ACCUMULATOR_VAL_ONE;
#            endif
        }
#        else
#            error sdpa_opt.cl: unsupported TARGET_SEQ_LEN_BLOCK_SIZE
#        endif
    }

    // Q*K calculation loop
    MAKE_VECTOR_TYPE(SOFTMAX_ACCUMULATOR_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE) output_acc = SOFTMAX_ACCUMULATOR_VAL_ZERO;

#        if defined(V_HEAD_STRIDED) && (IS_INT4_COMPRESSED || defined(BEAM_TABLE_TYPE))
    const uint value_lane_offset = FUNC_CALL(get_value_lane_offset)(OPTIONAL_SHAPE_INFO_TENSOR sglid);
#        endif

#        if IS_INT4_COMPRESSED
    const uint val_packed_x = (head_size_idx / (2 * SUBGROUP_SIZE)) * SUBGROUP_SIZE;
#        endif

#        if IS_INT4_COMPRESSED && !defined(BEAM_TABLE_TYPE)
#            ifdef INPUT1_DIMS_ORDER
    const uint key_base_s1 = FUNC_CALL(get_input1_index)(OPTIONAL_SHAPE_INFO_TENSOR b_k_idx, b1_idx, 0, 0, 0, 0);
    const uint key_packed_pitch_s1 = FUNC_CALL(get_input1_index)(OPTIONAL_SHAPE_INFO_TENSOR b_k_idx, b1_idx, 0, 0, 1, 0) - key_base_s1;
#            else
    const uint key_base_s1 = INPUT1_GET_INDEX(b_k_idx, b1_idx, 0, 0);
    const uint key_packed_pitch_s1 = INPUT1_SIZE_X;
#            endif
#        endif

    __attribute__((opencl_unroll_hint(1))) for (uint start_partition_idx = 0; start_partition_idx < SOURCE_SEQ_LEN;
                                                start_partition_idx += SEQ_LEN_PARTITION_SIZE) {
        const uint seq_len = start_partition_idx + sgid * SUBGROUP_SIZE;
#        if IS_CAUSAL
        const uint partition_seq_len =
            min((uint)SEQ_LEN_PARTITION_SIZE, (uint)max(0, (int)(this_work_item_seq_range_temp.subgroup_max) - (int)start_partition_idx));
#        else
        const uint partition_seq_len = min((uint)SOURCE_SEQ_LEN - start_partition_idx, (uint)SEQ_LEN_PARTITION_SIZE);
#        endif

        QK_ACC_VEC_TYPE qk_acc = QK_ACC_VAL_ZERO;
#        if IS_CAUSAL
        if (seq_len <= this_work_item_seq_range_temp.subgroup_max) {  // keep tril i.e. m >= n
#        endif
#        if IS_PAGED_ATTENTION
#            ifdef BROADCAST_GROUP_SIZE
            const uint heads_dim = num_heads_dim / BROADCAST_GROUP_SIZE;
#            else
            const uint heads_dim = num_heads_dim;
#            endif
#            define KEY_SEQ_OFFSET subsequence_begins[gws_seq_indexes_correspondence[target_seq_dim]]
#            if IS_INT4_COMPRESSED && !defined(BEAM_TABLE_TYPE)
            // INT4 adjacent packing: use physical pitch from tensor layout
            uint key_offset = key_base_s1 + seq_len * key_packed_pitch_s1;
            const uint key_pitch = key_packed_pitch_s1;
#            else
            const uint key_pitch = (K_HEAD_SIZE * NUM_KV_HEADS + INPUT1_PAD_BEFORE_FEATURE_NUM + INPUT1_PAD_AFTER_FEATURE_NUM);
            uint key_offset = INPUT1_OFFSET + KEY_SEQ_OFFSET * key_pitch + heads_dim * K_HEAD_SIZE + seq_len * key_pitch;
#            endif
#        else  // !IS_PAGED_ATTENTION
#            ifdef BEAM_TABLE_TYPE
        const uint b_idx = beam_table[FUNC_CALL(get_bt_index_key)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx, b1_idx, 0, 0, seq_len + sglid, 0)];
        const uint key_offset = FUNC_CALL(get_input1_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, seq_len + sglid, 0);
#            else
        const uint b_idx = b_k_idx;
#                if IS_INT4_COMPRESSED
        uint key_offset = key_base_s1 + seq_len * key_packed_pitch_s1;
        const uint key_pitch = key_packed_pitch_s1;
#                elif defined(INPUT1_DIMS_ORDER)
        uint key_offset = FUNC_CALL(get_input1_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, seq_len, 0);
        uint key_offset_next_seq = FUNC_CALL(get_input1_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, seq_len + 1, 0);
        const uint key_pitch = key_offset_next_seq - key_offset;
#                else
        uint key_offset = INPUT1_GET_INDEX(b_idx, b1_idx, seq_len, 0);
        const uint key_pitch = K_HEAD_SIZE;
#                endif
#            endif  // BEAM_TABLE_TYPE
#        endif      // IS_PAGED_ATTENTION
            int seq_len_calc_size = min((int)(SOURCE_SEQ_LEN) - (int)seq_len, (int)SUBGROUP_SIZE);
#        if !IS_CAUSAL
            qk_acc = FUNC_CALL(load_attn_mask)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx,
                                               b1_idx,
                                               target_seq_idx + sglid,
                                               // TODO: pass seq_len_calc_size here
                                               seq_len ATTN_MASK_BUFFER ATTN_SCALE_BUFFER PA_BUFFERS);
#        endif  // !IS_CAUSAL

            if (seq_len_calc_size >= SUBGROUP_SIZE) {
#        if IS_KV_COMPRESSED
                const uint comp_offset = GET_COMPRESSION_INDEX(KEY_COMPRESSION_SCALE, b_idx, b1_idx / BROADCAST_GROUP_SIZE, seq_len + sglid, 0);
                KEY_COMPRESSION_SCALE_COMPUTE_TYPE comp_scale = DECODE_KEY_SCALE(GET_SCALE(key_zp, key_scale, comp_offset));
#            if USE_ASYMMETRIC_QUANTIZATION
                KEY_COMPRESSION_SCALE_COMPUTE_TYPE comp_zp = DECODE_KEY_ZP(GET_ZP(key_zp, key_scale, comp_offset));
#            endif
#        endif
#        if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                {
// INT4 adjacent packing: scalar read gives 16 head-dim bytes per lane.
// Lane i holds key at head dims (hi + 2*i) and (hi + 2*i + 1).
// Load query values matching adjacent-packed head dims.
#            define KEY_BLOCK_READ(ptr, offset) ((ptr)[(offset) + sglid])
#            define QUERY_VEC                   MAKE_VECTOR_TYPE(INPUT0_COMPUTE_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE)
                    for (uint hi = 0; hi + 2 * SUBGROUP_SIZE <= K_HEAD_SIZE; hi += 2 * SUBGROUP_SIZE) {
                        QUERY_VEC qvec_lo, qvec_hi;
                        // qvec_lo[i] = query at head dim (hi + 2*i) for target token sglid
                        // qvec_hi[i] = query at head dim (hi + 2*i + 1) for target token sglid
                        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                            qvec_lo[i] = LOAD_SLM_QUERY((hi + 2 * i) * TARGET_SEQ_LEN_BLOCK_SIZE + sglid);
                            qvec_hi[i] = LOAD_SLM_QUERY((hi + 2 * i + 1) * TARGET_SEQ_LEN_BLOCK_SIZE + sglid);
                        }
                        unroll_for(uint key_row_idx = 0; key_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; key_row_idx++) {
#            ifdef BEAM_TABLE_TYPE
                            const INPUT1_TYPE packed_byte = KEY_BLOCK_READ(key_input, sub_group_broadcast(key_offset, key_row_idx) + hi / 2);
#            else
                            const INPUT1_TYPE packed_byte = KEY_BLOCK_READ(key_input, key_offset + key_row_idx * key_pitch + hi / 2);
#            endif
                            char2 unpacked = unpack_to_char(*(uint4x2_t*)&packed_byte);
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_lo = DEQUANTIZE_KV(TO_KV_DEQUANT_TYPE(DECODE_INT4_NIBBLE(unpacked.s0)),
                                                                                      sub_group_broadcast(comp_zp, key_row_idx),
                                                                                      sub_group_broadcast(comp_scale, key_row_idx));
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_hi = DEQUANTIZE_KV(TO_KV_DEQUANT_TYPE(DECODE_INT4_NIBBLE(unpacked.s1)),
                                                                                      sub_group_broadcast(comp_zp, key_row_idx),
                                                                                      sub_group_broadcast(comp_scale, key_row_idx));
                            unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                                qk_acc[key_row_idx] = QK_ACC_MAD(key_lo, i, qvec_lo[i], qk_acc[key_row_idx]);
                                qk_acc[key_row_idx] = QK_ACC_MAD(key_hi, i, qvec_hi[i], qk_acc[key_row_idx]);
                            }
                        }
                    }
                    // Handle leftover chunk when K_HEAD_SIZE is not a multiple of 2*SUBGROUP_SIZE
#            if (K_HEAD_SIZE % (2 * SUBGROUP_SIZE)) != 0
                    {
                        const uint hi = (K_HEAD_SIZE / (2 * SUBGROUP_SIZE)) * (2 * SUBGROUP_SIZE);
                        QUERY_VEC qvec_lo, qvec_hi;
                        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                            qvec_lo[i] = (hi + 2 * i < K_HEAD_SIZE) ? LOAD_SLM_QUERY((hi + 2 * i) * TARGET_SEQ_LEN_BLOCK_SIZE + sglid) : (INPUT0_TYPE)0;
                            qvec_hi[i] = (hi + 2 * i + 1 < K_HEAD_SIZE) ? LOAD_SLM_QUERY((hi + 2 * i + 1) * TARGET_SEQ_LEN_BLOCK_SIZE + sglid) : (INPUT0_TYPE)0;
                        }
                        unroll_for(uint key_row_idx = 0; key_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; key_row_idx++) {
#                ifdef BEAM_TABLE_TYPE
                            const INPUT1_TYPE packed_byte = (hi / 2 + sglid < K_HEAD_SIZE / 2)
                                                                ? KEY_BLOCK_READ(key_input, sub_group_broadcast(key_offset, key_row_idx) + hi / 2)
                                                                : (INPUT1_TYPE)0;
#                else
                            const INPUT1_TYPE packed_byte =
                                (hi / 2 + sglid < K_HEAD_SIZE / 2) ? KEY_BLOCK_READ(key_input, key_offset + key_row_idx * key_pitch + hi / 2) : (INPUT1_TYPE)0;
#                endif
                            char2 unpacked = unpack_to_char(*(uint4x2_t*)&packed_byte);
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_lo = DEQUANTIZE_KV(TO_KV_DEQUANT_TYPE(DECODE_INT4_NIBBLE(unpacked.s0)),
                                                                                      sub_group_broadcast(comp_zp, key_row_idx),
                                                                                      sub_group_broadcast(comp_scale, key_row_idx));
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_hi = DEQUANTIZE_KV(TO_KV_DEQUANT_TYPE(DECODE_INT4_NIBBLE(unpacked.s1)),
                                                                                      sub_group_broadcast(comp_zp, key_row_idx),
                                                                                      sub_group_broadcast(comp_scale, key_row_idx));
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE lo_mask =
                                (hi + 2 * sglid < K_HEAD_SIZE) ? (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)1 : (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)0;
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE hi_mask =
                                (hi + 2 * sglid + 1 < K_HEAD_SIZE) ? (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)1 : (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)0;
                            key_lo *= lo_mask;
                            key_hi *= hi_mask;
                            unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                                qk_acc[key_row_idx] = QK_ACC_MAD(key_lo, i, qvec_lo[i], qk_acc[key_row_idx]);
                                qk_acc[key_row_idx] = QK_ACC_MAD(key_hi, i, qvec_hi[i], qk_acc[key_row_idx]);
                            }
                        }
                    }
#            endif
                }
#        else  // !IS_INT4_COMPRESSED
            uint head_idx_index = 0;
            __attribute__((opencl_unroll_hint(1))) for (; head_idx_index + SUBGROUP_SIZE <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE) {
#            define KEY_BLOCK_READ(ptr, offset) BLOCK_READN(INPUT1_TYPE, 1, ptr, offset);
#            define QUERY_VEC                   MAKE_VECTOR_TYPE(INPUT0_COMPUTE_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE)

                QUERY_VEC queries_vec;
                uint query_local_offset = (head_idx_index * TARGET_SEQ_LEN_BLOCK_SIZE) + sglid;
                unroll_for(uint q_row_idx = 0; q_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; q_row_idx++) {
                    queries_vec[q_row_idx] = LOAD_SLM_QUERY(query_local_offset);
                    query_local_offset += TARGET_SEQ_LEN_BLOCK_SIZE;
                }

                unroll_for(uint key_row_idx = 0; key_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; key_row_idx++) {
#            ifdef BEAM_TABLE_TYPE
                    const INPUT1_TYPE key_packed = KEY_BLOCK_READ(key_input, sub_group_broadcast(key_offset, key_row_idx) + head_idx_index);
#            else
                    const INPUT1_TYPE key_packed = KEY_BLOCK_READ(key_input, key_offset + key_row_idx * key_pitch + head_idx_index);
#            endif

#            if IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                    KV_DEQUANT_TYPE key_vals =
                        (TO_KV_DEQUANT_TYPE(key_packed) - sub_group_broadcast(comp_zp, key_row_idx)) * sub_group_broadcast(comp_scale, key_row_idx);
#            elif IS_KV_COMPRESSED
                    KV_DEQUANT_TYPE key_vals = (TO_KV_DEQUANT_TYPE(key_packed) * sub_group_broadcast(comp_scale, key_row_idx));
#            else
                    INPUT1_COMPUTE_TYPE key_vals = DECODE_INPUT1_COMPUTE_TYPE(key_packed);
#            endif

                    unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                        qk_acc[key_row_idx] = QK_ACC_MAD(key_vals, i, queries_vec[i], qk_acc[key_row_idx]);
                    }
                }
            }
#            ifdef K_HEAD_SIZE_LEFTOVER
            QUERY_VEC queries_vec;
            uint query_local_offset = (head_idx_index * TARGET_SEQ_LEN_BLOCK_SIZE) + sglid;
            unroll_for(uint q_row_idx = 0; q_row_idx < K_HEAD_SIZE_LEFTOVER; q_row_idx++) {
                queries_vec[q_row_idx] = LOAD_SLM_QUERY(query_local_offset);
                query_local_offset += TARGET_SEQ_LEN_BLOCK_SIZE;
            }
            unroll_for(uint key_row_idx = 0; key_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; ++key_row_idx) {
#                ifdef BEAM_TABLE_TYPE
                INPUT1_TYPE key_packed =
                    (sglid < K_HEAD_SIZE_LEFTOVER) ? key_input[sub_group_broadcast(key_offset, key_row_idx) + head_idx_index + sglid] : INPUT1_VAL_ZERO;
#                else
                INPUT1_TYPE key_packed =
                    (sglid < K_HEAD_SIZE_LEFTOVER) ? key_input[key_offset + key_row_idx * key_pitch + head_idx_index + sglid] : INPUT1_VAL_ZERO;
#                endif
#                if IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                KV_DEQUANT_TYPE key_vals =
                    (TO_KV_DEQUANT_TYPE(key_packed) - sub_group_broadcast(comp_zp, key_row_idx)) * sub_group_broadcast(comp_scale, key_row_idx);
#                elif IS_KV_COMPRESSED
                KV_DEQUANT_TYPE key_vals = (TO_KV_DEQUANT_TYPE(key_packed) * sub_group_broadcast(comp_scale, key_row_idx));
#                else
                INPUT1_COMPUTE_TYPE key_vals = DECODE_INPUT1_COMPUTE_TYPE(key_packed);
#                endif
                unroll_for(uint i = 0; i < K_HEAD_SIZE_LEFTOVER; i++) {
                    qk_acc[key_row_idx] = QK_ACC_MAD(key_vals, i, queries_vec[i], qk_acc[key_row_idx]);
                }
            }
#            endif
#        endif  // !IS_INT4_COMPRESSED
            } else if (seq_len_calc_size > 0) {
#        if IS_KV_COMPRESSED
                const uint comp_offset =
                    GET_COMPRESSION_INDEX(KEY_COMPRESSION_SCALE, b_idx, b1_idx / BROADCAST_GROUP_SIZE, seq_len + min(sglid, (uint)seq_len_calc_size - 1), 0);
                KEY_COMPRESSION_SCALE_COMPUTE_TYPE comp_scale = DECODE_KEY_SCALE(GET_SCALE(key_zp, key_scale, comp_offset));
#            if USE_ASYMMETRIC_QUANTIZATION
                KEY_COMPRESSION_SCALE_COMPUTE_TYPE comp_zp = DECODE_KEY_ZP(GET_ZP(key_zp, key_scale, comp_offset));
#            endif
#        endif
#        if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                {
// INT4 partial block: process 2*SUBGROUP_SIZE logical head dims per iteration
#            define KEY_BLOCK_READ(ptr, offset) ((ptr)[(offset) + sglid])
#            define QUERY_VEC_TYPE              MAKE_VECTOR_TYPE(INPUT0_COMPUTE_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE)
                    const uint key_pitch_int4 = INPUT1_SIZE_X;
                    for (uint hi = 0; hi + 2 * SUBGROUP_SIZE <= K_HEAD_SIZE; hi += 2 * SUBGROUP_SIZE) {
                        QUERY_VEC_TYPE qvec_lo, qvec_hi;
                        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                            qvec_lo[i] = LOAD_SLM_QUERY((hi + 2 * i) * TARGET_SEQ_LEN_BLOCK_SIZE + sglid);
                            qvec_hi[i] = LOAD_SLM_QUERY((hi + 2 * i + 1) * TARGET_SEQ_LEN_BLOCK_SIZE + sglid);
                        }
                        unroll_for(uint key_row_idx = 0; key_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; key_row_idx++) {
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_lo = 0;
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_hi = 0;
                            if (key_row_idx < seq_len_calc_size) {
#            ifdef BEAM_TABLE_TYPE
                                const INPUT1_TYPE packed_byte = KEY_BLOCK_READ(key_input, sub_group_broadcast(key_offset, key_row_idx) + hi / 2);
#            else
                                const INPUT1_TYPE packed_byte = KEY_BLOCK_READ(key_input, key_offset + key_row_idx * key_pitch_int4 + hi / 2);
#            endif
                                char2 unpacked = unpack_to_char(*(uint4x2_t*)&packed_byte);
                                key_lo = DEQUANTIZE_KV(TO_KV_DEQUANT_TYPE(DECODE_INT4_NIBBLE(unpacked.s0)),
                                                       sub_group_broadcast(comp_zp, key_row_idx),
                                                       sub_group_broadcast(comp_scale, key_row_idx));
                                key_hi = DEQUANTIZE_KV(TO_KV_DEQUANT_TYPE(DECODE_INT4_NIBBLE(unpacked.s1)),
                                                       sub_group_broadcast(comp_zp, key_row_idx),
                                                       sub_group_broadcast(comp_scale, key_row_idx));
                            }
                            unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                                qk_acc[key_row_idx] = QK_ACC_MAD(key_lo, i, qvec_lo[i], qk_acc[key_row_idx]);
                                qk_acc[key_row_idx] = QK_ACC_MAD(key_hi, i, qvec_hi[i], qk_acc[key_row_idx]);
                            }
                        }
                    }
                    // Handle leftover chunk when K_HEAD_SIZE is not a multiple of 2*SUBGROUP_SIZE
#            if (K_HEAD_SIZE % (2 * SUBGROUP_SIZE)) != 0
                    {
                        const uint hi = (K_HEAD_SIZE / (2 * SUBGROUP_SIZE)) * (2 * SUBGROUP_SIZE);
                        QUERY_VEC_TYPE qvec_lo, qvec_hi;
                        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                            qvec_lo[i] = (hi + 2 * i < K_HEAD_SIZE) ? LOAD_SLM_QUERY((hi + 2 * i) * TARGET_SEQ_LEN_BLOCK_SIZE + sglid) : (INPUT0_TYPE)0;
                            qvec_hi[i] = (hi + 2 * i + 1 < K_HEAD_SIZE) ? LOAD_SLM_QUERY((hi + 2 * i + 1) * TARGET_SEQ_LEN_BLOCK_SIZE + sglid) : (INPUT0_TYPE)0;
                        }
                        unroll_for(uint key_row_idx = 0; key_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; key_row_idx++) {
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_lo = 0;
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE key_hi = 0;
                            if (key_row_idx < seq_len_calc_size) {
#                ifdef BEAM_TABLE_TYPE
                                const INPUT1_TYPE packed_byte = (hi / 2 + sglid < K_HEAD_SIZE / 2)
                                                                    ? KEY_BLOCK_READ(key_input, sub_group_broadcast(key_offset, key_row_idx) + hi / 2)
                                                                    : (INPUT1_TYPE)0;
#                else
                                const INPUT1_TYPE packed_byte = (hi / 2 + sglid < K_HEAD_SIZE / 2)
                                                                    ? KEY_BLOCK_READ(key_input, key_offset + key_row_idx * key_pitch_int4 + hi / 2)
                                                                    : (INPUT1_TYPE)0;
#                endif
                                char2 unpacked = unpack_to_char(*(uint4x2_t*)&packed_byte);
                                key_lo = DEQUANTIZE_KV(TO_KV_DEQUANT_TYPE(DECODE_INT4_NIBBLE(unpacked.s0)),
                                                       sub_group_broadcast(comp_zp, key_row_idx),
                                                       sub_group_broadcast(comp_scale, key_row_idx));
                                key_hi = DEQUANTIZE_KV(TO_KV_DEQUANT_TYPE(DECODE_INT4_NIBBLE(unpacked.s1)),
                                                       sub_group_broadcast(comp_zp, key_row_idx),
                                                       sub_group_broadcast(comp_scale, key_row_idx));
                            }
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE lo_mask =
                                (hi + 2 * sglid < K_HEAD_SIZE) ? (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)1 : (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)0;
                            KEY_COMPRESSION_SCALE_COMPUTE_TYPE hi_mask =
                                (hi + 2 * sglid + 1 < K_HEAD_SIZE) ? (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)1 : (KEY_COMPRESSION_SCALE_COMPUTE_TYPE)0;
                            key_lo *= lo_mask;
                            key_hi *= hi_mask;
                            unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                                qk_acc[key_row_idx] = QK_ACC_MAD(key_lo, i, qvec_lo[i], qk_acc[key_row_idx]);
                                qk_acc[key_row_idx] = QK_ACC_MAD(key_hi, i, qvec_hi[i], qk_acc[key_row_idx]);
                            }
                        }
                    }
#            endif
                }
#        else  // !IS_INT4_COMPRESSED
                uint head_idx_index = 0;
                __attribute__((opencl_unroll_hint(1))) for (; head_idx_index + SUBGROUP_SIZE <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE) {
#            define KEY_BLOCK_READ(ptr, offset) BLOCK_READN(INPUT1_TYPE, 1, ptr, offset)
#            define QUERY_VEC_TYPE              MAKE_VECTOR_TYPE(INPUT0_COMPUTE_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE)
#            if IS_KV_COMPRESSED
#                define KEY_UNPACKED_TYPE         KV_DEQUANT_TYPE
#                define KEY_UNPACKED_VEC_TYPE     MAKE_VECTOR_TYPE(KV_DEQUANT_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE)
#                define TO_KEY_UNPACKED_TYPE(val) TO_KV_DEQUANT_TYPE(val)
#            else
#                define KEY_UNPACKED_TYPE         INPUT1_COMPUTE_TYPE
#                define KEY_UNPACKED_VEC_TYPE     MAKE_VECTOR_TYPE(INPUT1_COMPUTE_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE)
#                define TO_KEY_UNPACKED_TYPE(val) DECODE_INPUT1_COMPUTE_TYPE(val)
#            endif

                    QUERY_VEC_TYPE queries_vec;
                    uint query_local_offset = (head_idx_index * TARGET_SEQ_LEN_BLOCK_SIZE) + sglid;
                    unroll_for(uint q_row_idx = 0; q_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; q_row_idx++) {
                        queries_vec[q_row_idx] = LOAD_SLM_QUERY(query_local_offset);
                        query_local_offset += TARGET_SEQ_LEN_BLOCK_SIZE;
                    }

#            ifndef LOAD_KEY_LEFTOVERS_IN_CALC_LOOP
                    KEY_UNPACKED_VEC_TYPE key_vec = 0;
                    unroll_for(uint key_row_idx = 0; key_row_idx < seq_len_calc_size; key_row_idx++) {
#                ifdef BEAM_TABLE_TYPE
                        key_vec[key_row_idx] = TO_KEY_UNPACKED_TYPE(KEY_BLOCK_READ(key_input, sub_group_broadcast(key_offset, key_row_idx) + head_idx_index));
#                else
                        key_vec[key_row_idx] = TO_KEY_UNPACKED_TYPE(KEY_BLOCK_READ(key_input, key_offset + key_row_idx * key_pitch + head_idx_index));
#                endif

#                if IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                        key_vec[key_row_idx] =
                            (key_vec[key_row_idx] - sub_group_broadcast(comp_zp, key_row_idx)) * sub_group_broadcast(comp_scale, key_row_idx);
#                elif IS_KV_COMPRESSED
                        key_vec[key_row_idx] *= sub_group_broadcast(comp_scale, key_row_idx);
#                endif
                    }
#            endif  // LOAD_KEY_LEFTOVERS_IN_CALC_LOOP

                    unroll_for(uint key_row_idx = 0; key_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; key_row_idx++) {
#            ifdef LOAD_KEY_LEFTOVERS_IN_CALC_LOOP
                        KEY_UNPACKED_TYPE key_vals = 0;
                        if (key_row_idx < seq_len_calc_size) {
#                ifdef BEAM_TABLE_TYPE
                            key_vals = TO_KEY_UNPACKED_TYPE(KEY_BLOCK_READ(key_input, sub_group_broadcast(key_offset, key_row_idx) + head_idx_index));
#                else
                            key_vals = TO_KEY_UNPACKED_TYPE(KEY_BLOCK_READ(key_input, key_offset + key_row_idx * key_pitch + head_idx_index));
#                endif  // BEAM_TABLE_TYPE
                        }
#                if IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                        key_vals = (key_vals - sub_group_broadcast(comp_zp, key_row_idx)) * sub_group_broadcast(comp_scale, key_row_idx);
#                elif IS_KV_COMPRESSED
                        key_vals *= sub_group_broadcast(comp_scale, key_row_idx);
#                endif
#            else  // !defined(LOAD_KEY_LEFTOVERS_IN_CALC_LOOP)
#                define key_vals key_vec[key_row_idx]
#            endif  // !defined(LOAD_KEY_LEFTOVERS_IN_CALC_LOOP)
                        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
                            qk_acc[key_row_idx] = QK_ACC_MAD(key_vals, i, queries_vec[i], qk_acc[key_row_idx]);
                        }
                    }
                }
#            ifdef K_HEAD_SIZE_LEFTOVER
                QUERY_VEC queries_vec;
                uint query_local_offset = (head_idx_index * TARGET_SEQ_LEN_BLOCK_SIZE) + sglid;
                unroll_for(uint q_row_idx = 0; q_row_idx < K_HEAD_SIZE_LEFTOVER; q_row_idx++) {
                    queries_vec[q_row_idx] = LOAD_SLM_QUERY(query_local_offset);
                    query_local_offset += TARGET_SEQ_LEN_BLOCK_SIZE;
                }
                unroll_for(uint key_row_idx = 0; key_row_idx < TARGET_SEQ_LEN_BLOCK_SIZE; ++key_row_idx) {
#                ifdef BEAM_TABLE_TYPE
                    const INPUT1_TYPE key_packed = (sglid < K_HEAD_SIZE_LEFTOVER && key_row_idx < seq_len_calc_size)
                                                       ? key_input[sub_group_broadcast(key_offset, key_row_idx) + head_idx_index + sglid]
                                                       : INPUT1_VAL_ZERO;
#                else
                    const INPUT1_TYPE key_packed = (sglid < K_HEAD_SIZE_LEFTOVER && key_row_idx < seq_len_calc_size)
                                                       ? key_input[key_offset + key_row_idx * key_pitch + head_idx_index + sglid]
                                                       : INPUT1_VAL_ZERO;
#                endif
#                if IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                    KV_DEQUANT_TYPE key_val =
                        (TO_KV_DEQUANT_TYPE(key_packed) - sub_group_broadcast(comp_zp, key_row_idx)) * sub_group_broadcast(comp_scale, key_row_idx);
#                elif IS_KV_COMPRESSED
                    KV_DEQUANT_TYPE key_val = (TO_KV_DEQUANT_TYPE(key_packed) * sub_group_broadcast(comp_scale, key_row_idx));
#                else
                    INPUT1_COMPUTE_TYPE key_val = DECODE_INPUT1_COMPUTE_TYPE(key_packed);
#                endif
                    unroll_for(uint i = 0; i < K_HEAD_SIZE_LEFTOVER; i++) {
                        qk_acc[key_row_idx] = QK_ACC_MAD(key_val, i, queries_vec[i], qk_acc[key_row_idx]);
                    }
                }
#            endif  // K_HEAD_SIZE_LEFTOVER
#        endif      // !IS_INT4_COMPRESSED
            }

            // softmax_scale
            {
                SOFTMAX_ACCUMULATOR_TYPE qk_max = SOFTMAX_ACCUMULATOR_VAL_MIN;
                unroll_for(uint i = 0; i < TARGET_SEQ_LEN_BLOCK_SIZE; i++) {
#        if IS_CAUSAL
                    // causal mask: valid only if m >= n
                    const int curr_seq_idx = seq_len + i;
                    if ((curr_seq_idx <= this_work_item_seq_range.max) && (curr_seq_idx >= this_work_item_seq_range.min)) {
#        endif  // IS_CAUSAL

#        if !IS_KV_COMPRESSED
#            if HAS_SCALE_INPUT
                        const QK_ACC_TYPE scale_val = TO_QK_ACC_TYPE(DECODE_INPUT4_COMPUTE_TYPE(*scale));
#            else
                        const QK_ACC_TYPE scale_val = TO_QK_ACC_TYPE(STATIC_SCALE_VALUE);
#            endif
                        qk_acc[i] *= scale_val;
#        endif

#        ifdef HAS_ALIBI
                        const int alibi_val = (1 - SOURCE_SEQ_LEN) + seq_len + i;
                        qk_acc[i] += TO_QK_ACC_TYPE(alibi_slopes[num_heads_dim]) * alibi_val;
#        endif

                        // Also turns the NaN mask of keys past the sequence end into the minimum.
                        qk_acc[i] = QK_ACC_MIN_FUNC(QK_ACC_MAX_FUNC(qk_acc[i], QK_ACC_VAL_MIN), QK_ACC_VAL_MAX);
#        if IS_CAUSAL
                    } else {
                        qk_acc[i] = QK_ACC_VAL_MIN;
                    }
#        endif  // IS_CAUSAL
                    qk_max = SOFTMAX_ACCUMULATOR_MAX_FUNC(qk_max, TO_SOFTMAX_ACCUMULATOR_TYPE(qk_acc[i]));
                }  // unroll_for
                {
#        if IS_FLASHATTEN_V2
                    // slm_qk_vals is OUTPUT_COMPUTE_TYPE, whose ulp (16 at 16384 for f16) can exceed the score differences
                    // SoftMax depends on. Store each score relative to the maximum of this work item's key block instead:
                    // near the maximum, where the weights are not negligible, those differences are small and exact
                    // enough. SoftMax adds the block maximum from slm_qk_max_vals back in SOFTMAX_ACCUMULATOR_TYPE.
                    // A masked score (QK_ACC_VAL_MIN) or any score more than the OUTPUT_COMPUTE_TYPE range below the
                    // maximum is clamped to OUTPUT_VAL_MIN (its weight is 0 either way).
                    unroll_for(uint i = 0; i < TARGET_SEQ_LEN_BLOCK_SIZE; i++) {
                        const SOFTMAX_ACCUMULATOR_TYPE qk_rel = TO_SOFTMAX_ACCUMULATOR_TYPE(qk_acc[i]) - qk_max;
                        slm_qk_vals[sglid][sgid * TARGET_SEQ_LEN_BLOCK_SIZE + i] =
                            TO_OUTPUT_COMPUTE_TYPE(SOFTMAX_ACCUMULATOR_MAX_FUNC(qk_rel, TO_SOFTMAX_ACCUMULATOR_TYPE(OUTPUT_VAL_MIN)));
                    }
                    slm_qk_max_vals[sglid][sgid] = qk_max;
#        else
                    slm_qk_max_vals[sgid][sglid] = qk_max;
                    qk_max = SOFTMAX_ACCUMULATOR_VAL_MIN;  // sounds no need to reset?
#        endif
                }
            }  // end of softmax_scale
#        if IS_CAUSAL
        } else {  // skip triu
#            if IS_FLASHATTEN_V2
            slm_qk_max_vals[sglid][sgid] = SOFTMAX_ACCUMULATOR_VAL_MIN;
#            else
            slm_qk_max_vals[sgid][sglid] = SOFTMAX_ACCUMULATOR_VAL_MIN;
#            endif
        }
#        endif  // IS_CAUSAL

        barrier(CLK_LOCAL_MEM_FENCE);

        // SoftMax calculation
#        if IS_FLASHATTEN_V2
        {
// each sg will compute a whole row of query
#            define KEY_BLOCK_CHUNKS CEIL_DIV(SUBGROUPS_PER_WG, SUBGROUP_SIZE)
            for (uint m = sgid; m < seq_idx_end; m += SUBGROUPS_PER_WG) {
                // Lane l of block_max[c] keeps the maximum of key block c * SUBGROUP_SIZE + l of row m.
                SOFTMAX_ACCUMULATOR_TYPE block_max[KEY_BLOCK_CHUNKS];
                SOFTMAX_ACCUMULATOR_TYPE qk_max_new, qk_max_cur = SOFTMAX_ACCUMULATOR_VAL_MIN;
                unroll_for(uint c = 0; c < KEY_BLOCK_CHUNKS; c++) {
                    const uint k = c * SUBGROUP_SIZE + sglid;
                    block_max[c] = (k < SUBGROUPS_PER_WG) ? slm_qk_max_vals[m][k] : SOFTMAX_ACCUMULATOR_VAL_MIN;
                    qk_max_new = SOFTMAX_ACCUMULATOR_MAX_FUNC(sub_group_reduce_max(block_max[c]), qk_max_cur);
                    qk_max_cur = qk_max_new;
                }

                SOFTMAX_ACCUMULATOR_TYPE max_val_prev = slm_max_val_prev[m];
                qk_max_new = SOFTMAX_ACCUMULATOR_MAX_FUNC(sub_group_reduce_max(qk_max_cur), max_val_prev);

#            if PAGED_ATTENTION_SCORES_OUTPUT
                {
                    const uint subsequence_idx = gws_seq_indexes_correspondence[target_seq_dim];
                    const uint subsequence_end_pos = subsequence_begins[subsequence_idx + 1];

                    // PagedAttention is supposed to save last N "rows" of the QK matrix multiplication,
                    // so save SEQ_LEN_PARTITION_SIZE * N elements for each partition
#                if IS_PAGED_ATTENTION && HAS_SCORE_AGGREGATION
                    const int scores_offset = cumulative_score_aggregation_sum[subsequence_idx];
                    const int window_size = cumulative_score_aggregation_sum[subsequence_idx + 1] - scores_offset;
                    const int global_first_row_idx = max((int)subsequence_end_pos - window_size, 0);
                    if (subsequence_end_pos > global_first_row_idx) {
                        const bool save_row = m >= max(global_first_row_idx - (int)block_start_pos, 0);
                        const int local_row_idx = block_start_pos + m - global_first_row_idx;
#                else
                    const int scores_offset = subsequence_idx;
                    if (subsequence_end_pos == block_end_pos) {
                        const bool save_row = m == (block_end_pos - block_start_pos - 1);
                        const int local_row_idx = 0;
#                endif
                        if (save_row) {
                            const uint partition_idx = start_partition_idx / SEQ_LEN_PARTITION_SIZE;
                            const uint output_offset = (scores_offset + local_row_idx) * NUM_HEADS * aligned_max_context_len +
                                                       num_heads_dim * aligned_max_context_len + partition_idx * SEQ_LEN_PARTITION_SIZE;

                            // The scores keep each partition relative to its own maximum qk_max_cur. The weights SoftMax
                            // computes below are relative to the running maximum qk_max_new, and they all underflow to 0
                            // when an earlier partition scored more than ~87 higher, which made the scores 0 / 0. So compute
                            // the weights here from the block-relative scores, before SoftMax overwrites them.
                            SOFTMAX_ACCUMULATOR_TYPE exp_sum_cur = SOFTMAX_ACCUMULATOR_VAL_ZERO;
                            for (uint i = sglid; i < partition_seq_len; i += SUBGROUP_SIZE) {
                                const SOFTMAX_ACCUMULATOR_TYPE block_offset = slm_qk_max_vals[m][i / SUBGROUP_SIZE] - qk_max_cur;
                                const SOFTMAX_ACCUMULATOR_TYPE a = native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(slm_qk_vals[m][i]) + block_offset);
                                softmax_results[output_offset + i] = a;
                                exp_sum_cur += a;
                            }
                            exp_sum_cur = sub_group_reduce_add(exp_sum_cur);

                            if (sglid == 0) {
                                const uint max_partitions_num = aligned_max_context_len / SEQ_LEN_PARTITION_SIZE;
                                const uint exp_sums_output_offset =
                                    (scores_offset + local_row_idx) * NUM_HEADS * max_partitions_num + num_heads_dim * max_partitions_num + partition_idx;
                                exp_sums[exp_sums_output_offset] = exp_sum_cur;
                                max_logits[exp_sums_output_offset] = qk_max_cur;
                            }

                            // Each work item normalizes the weights it wrote above
                            for (uint i = sglid; i < partition_seq_len; i += SUBGROUP_SIZE) {
                                softmax_results[output_offset + i] /= exp_sum_cur;
                            }
#                if HAS_SCORE_AGGREGATION
                            const uint full_partition_seq_len = min((uint)SOURCE_SEQ_LEN - start_partition_idx, (uint)SEQ_LEN_PARTITION_SIZE);
                            for (uint i = partition_seq_len + sglid; i < full_partition_seq_len; i += SUBGROUP_SIZE) {
                                softmax_results[output_offset + i] = SOFTMAX_ACCUMULATOR_VAL_ZERO;
                            }
#                endif
                        }
                    }
                }
#            endif /*end of PAGED_ATTENTION_SCORES_OUTPUT*/

                // softmax
                SOFTMAX_ACCUMULATOR_TYPE exp_sum_new = SOFTMAX_ACCUMULATOR_VAL_ZERO;
                // slm_qk_vals holds each score minus the maximum of its key block (see softmax_scale). A key block is
                // TARGET_SEQ_LEN_BLOCK_SIZE == SUBGROUP_SIZE keys wide, so iteration j covers exactly key block j.
                unroll_for(uint c = 0; c < KEY_BLOCK_CHUNKS; c++) {
                    for (uint l = 0; l < SUBGROUP_SIZE; l++) {
                        const uint j = c * SUBGROUP_SIZE + l;
                        if (j * SUBGROUP_SIZE >= partition_seq_len)
                            break;
                        const SOFTMAX_ACCUMULATOR_TYPE block_offset = sub_group_broadcast(block_max[c], l) - qk_max_new;
                        const uint k = j * SUBGROUP_SIZE + sglid;
                        if (k < partition_seq_len) {
                            SOFTMAX_ACCUMULATOR_TYPE a = native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(slm_qk_vals[m][k]) + block_offset);
                            slm_qk_vals[m][k] = TO_OUTPUT_COMPUTE_TYPE(a);
                            exp_sum_new += a;
                        }
                    }
                }
                exp_sum_new = sub_group_reduce_add(exp_sum_new);

                // update
                if (sglid == 0) {
                    SOFTMAX_ACCUMULATOR_TYPE pre_exp_sum = slm_exp_sum_prev[m];
                    SOFTMAX_ACCUMULATOR_TYPE correction_factor = native_exp(max_val_prev - qk_max_new);
                    SOFTMAX_ACCUMULATOR_TYPE pre_exp_sum_fixed = pre_exp_sum * correction_factor;
                    exp_sum_new += pre_exp_sum_fixed;

                    slm_update_factor[m] = correction_factor;
                    slm_max_val_prev[m] = qk_max_new;
                    slm_exp_sum_prev[m] = exp_sum_new;
                }
            }
#            undef KEY_BLOCK_CHUNKS
        }
#        else /*!IS_FLASHATTEN_V2*/
            {
                SOFTMAX_ACCUMULATOR_TYPE qk_max_new = SOFTMAX_ACCUMULATOR_VAL_MIN;

                for (uint i = 0; i < SUBGROUPS_PER_WG; i++) {
                    SOFTMAX_ACCUMULATOR_TYPE qk_max_val = slm_qk_max_vals[i][sglid];
                    qk_max_new = SOFTMAX_ACCUMULATOR_MAX_FUNC(qk_max_new, qk_max_val);
                }

                if (sgid == 0) {
                    slm_max_val_cur[sglid] = qk_max_new;
                }

                SOFTMAX_ACCUMULATOR_TYPE exp_sum_new = SOFTMAX_ACCUMULATOR_VAL_ZERO;

                for (int i = 0; i < TARGET_SEQ_LEN_BLOCK_SIZE; i++) {
#            if IS_CAUSAL
                    const int curr_seq_idx = seq_len + i;
                    if ((curr_seq_idx <= this_work_item_seq_range.max) && (curr_seq_idx >= this_work_item_seq_range.min)) {
                        qk_acc[i] = native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(qk_acc[i]) - qk_max_new);
                        exp_sum_new += qk_acc[i];
                    } else {
                        qk_acc[i] = SOFTMAX_ACCUMULATOR_VAL_ZERO;
                    }
#            else
                    qk_acc[i] = native_exp(TO_SOFTMAX_ACCUMULATOR_TYPE(qk_acc[i]) - qk_max_new);
                    exp_sum_new += qk_acc[i];
#            endif
                }

                { slm_exp_sum_vals[sgid * SUBGROUP_SIZE + sglid] = exp_sum_new; }

                exp_sum_new = SOFTMAX_ACCUMULATOR_VAL_ZERO;

                barrier(CLK_LOCAL_MEM_FENCE);

                for (uint i = 0; i < SUBGROUPS_PER_WG; i++) {
                    SOFTMAX_ACCUMULATOR_TYPE exp_sum = slm_exp_sum_vals[i * SUBGROUP_SIZE + sglid];
                    exp_sum_new += exp_sum;
                }

                for (uint i = 0; i < TARGET_SEQ_LEN_BLOCK_SIZE; i++) {
                    qk_acc[i] = (exp_sum_new > SOFTMAX_ACCUMULATOR_VAL_ZERO) ? (qk_acc[i] / exp_sum_new) : SOFTMAX_ACCUMULATOR_VAL_ZERO;
                }

                if (sgid == 0) {
                    slm_exp_sum_cur[sglid] = exp_sum_new;
                }

                for (uint i = 0; i < TARGET_SEQ_LEN_BLOCK_SIZE; i++) {
                    slm_qk_vals[sglid][sgid * TARGET_SEQ_LEN_BLOCK_SIZE + i] = TO_OUTPUT_COMPUTE_TYPE(qk_acc[i]);
                }

#            if PAGED_ATTENTION_SCORES_OUTPUT
                {
                    const uint subsequence_idx = gws_seq_indexes_correspondence[target_seq_dim];
                    const uint subsequence_end_pos = subsequence_begins[subsequence_idx + 1];

                    // PagedAttention is supposed to save only last "row" of the QK matrix multiplication,
                    // so save SEQ_LEN_PARTITION_SIZE elements for each partition
#                if IS_PAGED_ATTENTION && HAS_SCORE_AGGREGATION
                    const int scores_offset = cumulative_score_aggregation_sum[subsequence_idx];
                    const int window_size = cumulative_score_aggregation_sum[subsequence_idx + 1] - scores_offset;
                    const int global_first_row_idx = max((int)subsequence_end_pos - window_size, 0);
                    if (subsequence_end_pos > global_first_row_idx) {
                        const int local_row_idx = block_start_pos + sglid - global_first_row_idx;
                        const bool save_row = sglid >= max(global_first_row_idx - (int)block_start_pos, 0) && local_row_idx < window_size;
#                else
                    const int scores_offset = subsequence_idx;
                    if (subsequence_end_pos == block_end_pos) {
                        const int local_row_idx = 0;
                        const bool save_row = sglid == block_end_pos - block_start_pos - 1;
#                endif
                        const uint last_row_idx = block_end_pos - block_start_pos - 1;
                        if (save_row) {
                            const uint partition_idx = start_partition_idx / SEQ_LEN_PARTITION_SIZE;

                            if (sgid == 0) {
                                const uint max_partitions_num = aligned_max_context_len / SEQ_LEN_PARTITION_SIZE;
                                const uint exp_sums_output_offset =
                                    (scores_offset + local_row_idx) * NUM_HEADS * max_partitions_num + num_heads_dim * max_partitions_num + partition_idx;
                                exp_sums[exp_sums_output_offset] = exp_sum_new;
                                max_logits[exp_sums_output_offset] = qk_max_new;
                            }

                            const uint output_offset = (scores_offset + local_row_idx) * NUM_HEADS * aligned_max_context_len +
                                                       num_heads_dim * aligned_max_context_len + partition_idx * SEQ_LEN_PARTITION_SIZE +
                                                       sgid * TARGET_SEQ_LEN_BLOCK_SIZE;
                            for (uint i = 0; i < TARGET_SEQ_LEN_BLOCK_SIZE; i++) {
#                if HAS_SCORE_AGGREGATION
                                softmax_results[output_offset + i] =
                                    sgid * TARGET_SEQ_LEN_BLOCK_SIZE + i >= partition_seq_len ? SOFTMAX_ACCUMULATOR_VAL_ZERO : qk_acc[i];
#                else
                                softmax_results[output_offset + i] = qk_acc[i];
#                endif
                            }
                        }
                    }
                }
#            endif /*end of PAGED_ATTENTION_SCORES_OUTPUT*/
            }
#        endif     /*end of softmax calc*/

        barrier(CLK_LOCAL_MEM_FENCE);

        // QK*V calculation
        {
            // Partition-local FP32 accumulator: avoids losing small partition contributions to ULP rounding
            // when adding directly into a large running output_acc before later cancellation.
            MAKE_VECTOR_TYPE(SOFTMAX_ACCUMULATOR_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE) acc_output_res = SOFTMAX_ACCUMULATOR_VAL_ZERO;
#        if !IS_FLASHATTEN_V2
            SOFTMAX_ACCUMULATOR_TYPE scale_prev_lane = SOFTMAX_ACCUMULATOR_VAL_ONE;
            SOFTMAX_ACCUMULATOR_TYPE scale_cur_lane = SOFTMAX_ACCUMULATOR_VAL_ONE;
            {
                const SOFTMAX_ACCUMULATOR_TYPE exp_sum_prev = slm_exp_sum_prev[sglid];
                const SOFTMAX_ACCUMULATOR_TYPE exp_sum_cur = slm_exp_sum_cur[sglid];
                const SOFTMAX_ACCUMULATOR_TYPE max_val_prev = slm_max_val_prev[sglid];
                const SOFTMAX_ACCUMULATOR_TYPE max_val_cur = slm_max_val_cur[sglid];

                const SOFTMAX_ACCUMULATOR_TYPE total_max = SOFTMAX_ACCUMULATOR_MAX_FUNC(max_val_prev, max_val_cur);
                const SOFTMAX_ACCUMULATOR_TYPE updated_exp_sum_prev = exp_sum_prev * native_exp(max_val_prev - total_max);
                const SOFTMAX_ACCUMULATOR_TYPE updated_exp_sum_cur = exp_sum_cur * native_exp(max_val_cur - total_max);
                const SOFTMAX_ACCUMULATOR_TYPE updated_total_exp_sum = updated_exp_sum_prev + updated_exp_sum_cur;

                const bool rescale = (start_partition_idx > 0) && (updated_total_exp_sum > SOFTMAX_ACCUMULATOR_VAL_ZERO);
                scale_prev_lane = rescale ? (updated_exp_sum_prev / updated_total_exp_sum) : SOFTMAX_ACCUMULATOR_VAL_ONE;
                scale_cur_lane = rescale ? (updated_exp_sum_cur / updated_total_exp_sum) : SOFTMAX_ACCUMULATOR_VAL_ONE;

                barrier(CLK_LOCAL_MEM_FENCE);
                if (sgid == 0 && sglid < seq_idx_end) {
                    slm_exp_sum_prev[sglid] = updated_total_exp_sum;
                    slm_max_val_prev[sglid] = total_max;
                }
            }
#        endif
#        if IS_PAGED_ATTENTION
            const uint value_pitch = (V_HEAD_SIZE * NUM_KV_HEADS + INPUT2_PAD_BEFORE_FEATURE_NUM + INPUT2_PAD_AFTER_FEATURE_NUM);
#        else
#            ifdef INPUT2_DIMS_ORDER
                uint value_offset_base = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_v_idx, b1_idx, 0, 0, 0, 0);
                uint value_offset_next_seq = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_v_idx, b1_idx, 0, 0, 1, 0);
#                if IS_INT4_COMPRESSED
                const uint value_pitch = value_offset_next_seq - value_offset_base;
#                else
                const uint value_pitch = value_offset_next_seq - value_offset_base;
#                endif
#            else
#                if IS_INT4_COMPRESSED
                const uint value_pitch = INPUT2_SIZE_X;
#                else
                const uint value_pitch = V_HEAD_SIZE;
#                endif
#            endif
#        endif

#        if IS_INT4_COMPRESSED && !defined(IS_PAGED_ATTENTION)
            const uint val_packed_x_s1 = val_packed_x;
            // Adjacent head packing: shuffle to get correct byte, select nibble by lane parity
            const uint shuffle_src_s1 = (head_size_idx & (2 * SUBGROUP_SIZE - 1)) >> 1;
            const uint nibble_sel_s1 = sglid & 1;
#            ifndef BEAM_TABLE_TYPE
#                ifdef INPUT2_DIMS_ORDER
            const uint value_base_s1 = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_v_idx, b1_idx, 0, 0, 0, val_packed_x_s1);
#                else
            const uint value_base_s1 = INPUT2_GET_INDEX(b_v_idx, b1_idx, 0, val_packed_x_s1);
#                endif
#            endif  // !BEAM_TABLE_TYPE
#        endif

            if (partition_seq_len == SEQ_LEN_PARTITION_SIZE) {
                uint seq_len_start = (sgid / (SUBGROUPS_PER_WG / SG_SCALE_FACTOR)) * (SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR);
                for (uint seq_len = seq_len_start; seq_len < seq_len_start + (SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR); seq_len += SUBGROUP_SIZE) {
#        if IS_PAGED_ATTENTION
#            ifdef BROADCAST_GROUP_SIZE
                    const uint heads_dim = num_heads_dim / BROADCAST_GROUP_SIZE;
#            else
                    const uint heads_dim = num_heads_dim;
#            endif
                    const uint value_seq_offset = subsequence_begins[gws_seq_indexes_correspondence[target_seq_dim]];
                    uint value_offset = INPUT2_OFFSET + value_seq_offset * value_pitch + heads_dim * V_HEAD_SIZE +
                                        (start_partition_idx + (seq_len)) * value_pitch + head_size_idx;
#        else
#            ifdef BEAM_TABLE_TYPE
#                if IS_INT4_COMPRESSED
                        const uint b_idx = beam_table[FUNC_CALL(
                            get_bt_index_value)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx, b1_idx, 0, 0, start_partition_idx + (seq_len) + sglid, val_packed_x_s1)];
                        const uint value_offset = FUNC_CALL(
                            get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + (seq_len) + sglid, val_packed_x_s1);
#                else
                        const uint b_idx = beam_table[FUNC_CALL(get_bt_index_value)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx,
                                                                                    b1_idx,
                                                                                    0,
                                                                                    0,
                                                                                    start_partition_idx + (seq_len) + sglid,
                                                                                    sgid * SUBGROUP_SIZE)];
                        const uint value_offset = FUNC_CALL(
                            get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + (seq_len) + sglid, sgid * SUBGROUP_SIZE);
#                endif
#            else
                        const uint b_idx = b_v_idx;
#                if IS_INT4_COMPRESSED
                        uint value_offset = value_base_s1 + (start_partition_idx + (seq_len)) * value_pitch;
#                elif defined(INPUT2_DIMS_ORDER)
                        uint value_offset =
                            FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + (seq_len), head_size_idx);
#                else
                        uint value_offset = INPUT2_GET_INDEX(b_idx, b1_idx, start_partition_idx + (seq_len), head_size_idx);
#                endif
#            endif
#        endif
                    MAKE_VECTOR_TYPE(SOFTMAX_ACCUMULATOR_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE) qk_val;
                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        qk_val[seq_idx] = TO_SOFTMAX_ACCUMULATOR_TYPE(slm_qk_vals[seq_idx][seq_len + sglid]);
                    }
#        if IS_KV_COMPRESSED
                    const uint comp_offset =
                        GET_COMPRESSION_INDEX(VALUE_COMPRESSION_SCALE, b_idx, b1_idx / BROADCAST_GROUP_SIZE, start_partition_idx + seq_len + sglid, 0);
                    VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_scale = DECODE_VALUE_SCALE(GET_SCALE(val_zp, val_scale, comp_offset));
#            if USE_ASYMMETRIC_QUANTIZATION
                    VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_zp = DECODE_VALUE_ZP(GET_ZP(val_zp, val_scale, comp_offset));
#            endif
#        endif
#        if defined(V_HEAD_SIZE_LEFTOVER) && !(IS_INT4_COMPRESSED && defined(V_HEAD_STRIDED))
                    // splitting to two cases for supressing reg spill : block_read & eltwise read
                    if (sgid < SUBGROUPS_PER_WG - 1) {
// block_read values
#        endif
                        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
#        ifdef BEAM_TABLE_TYPE
                            const INPUT2_TYPE value_packed = VALUE_READ(value_input, VALUE_BROADCAST_OFFSET(value_offset, i));
#        else
                            const INPUT2_TYPE value_packed = VALUE_READ(value_input, value_offset);
#        endif

#        if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                            INPUT2_TYPE needed_byte = intel_sub_group_shuffle(value_packed, shuffle_src_s1);
                            char2 v_unpacked = unpack_to_char(*(uint4x2_t*)&needed_byte);
                            V_DEQUANT_TYPE value_val = (nibble_sel_s1 == 0 ? CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked.s0))
                                                                           : CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked.s1)));
                            value_val = DEQUANTIZE_KV(value_val, sub_group_broadcast(comp_zp, i), sub_group_broadcast(comp_scale, i));
#        elif IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                            V_DEQUANT_TYPE value_val = (value_packed - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
#        elif IS_KV_COMPRESSED
                            V_DEQUANT_TYPE value_val = (value_packed * sub_group_broadcast(comp_scale, i));
#        else
                            INPUT2_COMPUTE_TYPE value_val = DECODE_INPUT2_COMPUTE_TYPE(value_packed);
#        endif
                            const SOFTMAX_ACCUMULATOR_TYPE value_val_f = TO_SOFTMAX_ACCUMULATOR_TYPE(value_val);
                            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                                acc_output_res[seq_idx] = mad(sub_group_broadcast(qk_val[seq_idx], i), value_val_f, acc_output_res[seq_idx]);
                            }
#        ifndef BEAM_TABLE_TYPE
                            value_offset += value_pitch;
#        endif
                        }  // unroll_for
#        if defined(V_HEAD_SIZE_LEFTOVER) && !(IS_INT4_COMPRESSED && defined(V_HEAD_STRIDED))
                    } else if (head_size_idx < V_HEAD_SIZE) {
                        // read values element by element
                        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
#            ifdef BEAM_TABLE_TYPE
                            const INPUT2_TYPE value_packed = value_input[VALUE_BROADCAST_OFFSET(value_offset, i)];
#            else
                            const INPUT2_TYPE value_packed = value_input[value_offset];
#            endif
#            if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                            INPUT2_TYPE needed_byte_elt = intel_sub_group_shuffle(value_packed, shuffle_src_s1);
                            char2 v_unpacked_elt = unpack_to_char(*(uint4x2_t*)&needed_byte_elt);
                            V_DEQUANT_TYPE value_val = (nibble_sel_s1 == 0 ? CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked_elt.s0))
                                                                           : CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked_elt.s1)));
                            value_val = DEQUANTIZE_KV(value_val, sub_group_broadcast(comp_zp, i), sub_group_broadcast(comp_scale, i));
#            elif IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                            V_DEQUANT_TYPE value_val = (value_packed - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
#            elif IS_KV_COMPRESSED
                            V_DEQUANT_TYPE value_val = (value_packed * sub_group_broadcast(comp_scale, i));
#            else
                            INPUT2_COMPUTE_TYPE value_val = DECODE_INPUT2_COMPUTE_TYPE(value_packed);
#            endif
                            const SOFTMAX_ACCUMULATOR_TYPE value_val_f = TO_SOFTMAX_ACCUMULATOR_TYPE(value_val);
                            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                                acc_output_res[seq_idx] = mad(sub_group_broadcast(qk_val[seq_idx], i), value_val_f, acc_output_res[seq_idx]);
                            }
#            ifndef BEAM_TABLE_TYPE
                            value_offset += value_pitch;
#            endif
                        }
                    }  // head_size_idx < V_HEAD_SIZE && sgid < SUBGROUPS_PER_WG - 1
#        endif  // V_HEAD_SIZE_LEFTOVER
                }  // for seq_len
            } else {  // partition_seq_len is less than SEQ_LEN_PARTITION_SIZE
                const uint seq_len_start = (sgid / (SUBGROUPS_PER_WG / SG_SCALE_FACTOR)) * (SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR);
                uint seq_len_end = 0;
                if (seq_len_start < partition_seq_len)
                    seq_len_end = seq_len_start + min(partition_seq_len - seq_len_start, (uint)(SEQ_LEN_PARTITION_SIZE / SG_SCALE_FACTOR));
                ;
                for (uint seq_len = seq_len_start / SUBGROUP_SIZE; seq_len < seq_len_end / SUBGROUP_SIZE; seq_len++) {
#        if IS_PAGED_ATTENTION
#            ifdef BROADCAST_GROUP_SIZE
                    const uint heads_dim = num_heads_dim / BROADCAST_GROUP_SIZE;
#            else
                    const uint heads_dim = num_heads_dim;
#            endif
                    const uint value_seq_offset = subsequence_begins[gws_seq_indexes_correspondence[target_seq_dim]];
                    uint value_offset = INPUT2_OFFSET + value_seq_offset * value_pitch + heads_dim * V_HEAD_SIZE +
                                        (start_partition_idx + (seq_len * SUBGROUP_SIZE)) * value_pitch + head_size_idx;
#        else  // !IS_PAGED_ATTENTION
#            ifdef BEAM_TABLE_TYPE
#                if IS_INT4_COMPRESSED
                        const uint b_idx = beam_table[FUNC_CALL(get_bt_index_value)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx,
                                                                                    b1_idx,
                                                                                    0,
                                                                                    0,
                                                                                    start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid,
                                                                                    val_packed_x_s1)];
                        uint value_offset = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx,
                                                                        b1_idx,
                                                                        0,
                                                                        0,
                                                                        start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid,
                                                                        val_packed_x_s1);
#                else
                        const uint b_idx = beam_table[FUNC_CALL(get_bt_index_value)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx,
                                                                                    b1_idx,
                                                                                    0,
                                                                                    0,
                                                                                    start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid,
                                                                                    sgid * SUBGROUP_SIZE)];
                        uint value_offset = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx,
                                                                        b1_idx,
                                                                        0,
                                                                        0,
                                                                        start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid,
                                                                        sgid * SUBGROUP_SIZE);
#                endif
#            else
                        const uint b_idx = b_v_idx;
#                if IS_INT4_COMPRESSED
                        uint value_offset = value_base_s1 + (start_partition_idx + (seq_len * SUBGROUP_SIZE)) * value_pitch;
#                elif defined(INPUT2_DIMS_ORDER)
                        uint value_offset = FUNC_CALL(
                            get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + (seq_len * SUBGROUP_SIZE), head_size_idx);
#                else
                        uint value_offset = INPUT2_GET_INDEX(b_idx, b1_idx, start_partition_idx + (seq_len * SUBGROUP_SIZE), head_size_idx);
#                endif
#            endif
#        endif

#        if IS_KV_COMPRESSED
                    const uint comp_offset = GET_COMPRESSION_INDEX(VALUE_COMPRESSION_SCALE,
                                                                   b_idx,
                                                                   b1_idx / BROADCAST_GROUP_SIZE,
                                                                   start_partition_idx + (seq_len * SUBGROUP_SIZE) + sglid,
                                                                   0);
                    VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_scale = DECODE_VALUE_SCALE(GET_SCALE(val_zp, val_scale, comp_offset));
#            if USE_ASYMMETRIC_QUANTIZATION
                    VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_zp = DECODE_VALUE_ZP(GET_ZP(val_zp, val_scale, comp_offset));
#            endif
#        endif  // IS_KV_COMPRESSED

                    MAKE_VECTOR_TYPE(SOFTMAX_ACCUMULATOR_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE) qk_val;
                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        qk_val[seq_idx] = TO_SOFTMAX_ACCUMULATOR_TYPE(slm_qk_vals[seq_idx][seq_len * SUBGROUP_SIZE + sglid]);
                    }
#        if defined(V_HEAD_SIZE_LEFTOVER) && !(IS_INT4_COMPRESSED && defined(V_HEAD_STRIDED))
                    // splitting to two cases for supressing reg spill : block_read & eltwise read
                    if (sgid < SUBGROUPS_PER_WG - 1) {
                        // block_read values
#        endif
                        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
#        ifdef BEAM_TABLE_TYPE
                            const INPUT2_TYPE value_packed = VALUE_READ(value_input, VALUE_BROADCAST_OFFSET(value_offset, i));
#        else
                            const INPUT2_TYPE value_packed = VALUE_READ(value_input, value_offset);
#        endif

#        if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                            INPUT2_TYPE needed_byte = intel_sub_group_shuffle(value_packed, shuffle_src_s1);
                            char2 v_unpacked = unpack_to_char(*(uint4x2_t*)&needed_byte);
                            V_DEQUANT_TYPE value_val = (nibble_sel_s1 == 0 ? CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked.s0))
                                                                           : CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked.s1)));
                            value_val = DEQUANTIZE_KV(value_val, sub_group_broadcast(comp_zp, i), sub_group_broadcast(comp_scale, i));
#        elif IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                            V_DEQUANT_TYPE value_val = (value_packed - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
#        elif IS_KV_COMPRESSED
                            V_DEQUANT_TYPE value_val = (value_packed * sub_group_broadcast(comp_scale, i));
#        else
                            INPUT2_COMPUTE_TYPE value_val = DECODE_INPUT2_COMPUTE_TYPE(value_packed);
#        endif
                            const SOFTMAX_ACCUMULATOR_TYPE value_val_f = TO_SOFTMAX_ACCUMULATOR_TYPE(value_val);
                            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                                acc_output_res[seq_idx] = mad(sub_group_broadcast(qk_val[seq_idx], i), value_val_f, acc_output_res[seq_idx]);
                            }
#        ifndef BEAM_TABLE_TYPE
                            value_offset += value_pitch;
#        endif
                        }  // unroll_for
#        if defined(V_HEAD_SIZE_LEFTOVER) && !(IS_INT4_COMPRESSED && defined(V_HEAD_STRIDED))
                    } else if (head_size_idx < V_HEAD_SIZE) {
                        // read values element by element
                        unroll_for(uint i = 0; i < SUBGROUP_SIZE; i++) {
#            ifdef BEAM_TABLE_TYPE
                            const INPUT2_TYPE value_packed = value_input[VALUE_BROADCAST_OFFSET(value_offset, i)];
#            else
                            const INPUT2_TYPE value_packed = value_input[value_offset];
#            endif
#            if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                            INPUT2_TYPE needed_byte_elt = intel_sub_group_shuffle(value_packed, shuffle_src_s1);
                            char2 v_unpacked_elt = unpack_to_char(*(uint4x2_t*)&needed_byte_elt);
                            V_DEQUANT_TYPE value_val = (nibble_sel_s1 == 0 ? CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked_elt.s0))
                                                                           : CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_unpacked_elt.s1)));
                            value_val = DEQUANTIZE_KV(value_val, sub_group_broadcast(comp_zp, i), sub_group_broadcast(comp_scale, i));
#            elif IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                            V_DEQUANT_TYPE value_val = (value_packed - sub_group_broadcast(comp_zp, i)) * sub_group_broadcast(comp_scale, i);
#            elif IS_KV_COMPRESSED
                            V_DEQUANT_TYPE value_val = (value_packed * sub_group_broadcast(comp_scale, i));
#            else
                            INPUT2_COMPUTE_TYPE value_val = DECODE_INPUT2_COMPUTE_TYPE(value_packed);
#            endif
                            const SOFTMAX_ACCUMULATOR_TYPE value_val_f = TO_SOFTMAX_ACCUMULATOR_TYPE(value_val);
                            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                                acc_output_res[seq_idx] = mad(sub_group_broadcast(qk_val[seq_idx], i), value_val_f, acc_output_res[seq_idx]);
                            }
#            ifndef BEAM_TABLE_TYPE
                            value_offset += value_pitch;
#            endif
                        }
                    }
#        endif  // V_HEAD_SIZE_LEFTOVER
                }  // for seq_len

                // QK*V leftovers processing
                const uint seq_len_leftovers_start = ((seq_len_end / SUBGROUP_SIZE) * SUBGROUP_SIZE);
                if (seq_len_leftovers_start != seq_len_end) {
                    MAKE_VECTOR_TYPE(SOFTMAX_ACCUMULATOR_TYPE, TARGET_SEQ_LEN_BLOCK_SIZE) qk_val;
                    unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                        qk_val[seq_idx] = TO_SOFTMAX_ACCUMULATOR_TYPE(slm_qk_vals[seq_idx][seq_len_leftovers_start + sglid]);
                    }
#        if IS_PAGED_ATTENTION
#            ifdef BROADCAST_GROUP_SIZE
                    const uint heads_dim = num_heads_dim / BROADCAST_GROUP_SIZE;
#            else
                    const uint heads_dim = num_heads_dim;
#            endif
                    const uint value_seq_offset = subsequence_begins[gws_seq_indexes_correspondence[target_seq_dim]];
                    uint value_offset = INPUT2_OFFSET + value_seq_offset * value_pitch + heads_dim * V_HEAD_SIZE +
                                        (start_partition_idx + seq_len_leftovers_start) * value_pitch + head_size_idx;

#        else  // !IS_PAGED_ATTENTION
#            ifdef BEAM_TABLE_TYPE
#                if IS_INT4_COMPRESSED
                        const uint b_idx = beam_table[FUNC_CALL(get_bt_index_value)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx,
                                                                                    b1_idx,
                                                                                    0,
                                                                                    0,
                                                                                    start_partition_idx + seq_len_leftovers_start + sglid,
                                                                                    val_packed_x_s1)];
                        const uint value_offset = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx,
                                                                              b1_idx,
                                                                              0,
                                                                              0,
                                                                              start_partition_idx + seq_len_leftovers_start + sglid,
                                                                              val_packed_x_s1);
#                else
                        const uint b_idx = beam_table[FUNC_CALL(get_bt_index_value)(OPTIONAL_SHAPE_INFO_TENSOR b0_idx,
                                                                                    b1_idx,
                                                                                    0,
                                                                                    0,
                                                                                    start_partition_idx + seq_len_leftovers_start + sglid,
                                                                                    sgid * SUBGROUP_SIZE)];
                        const uint value_offset = FUNC_CALL(get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx,
                                                                              b1_idx,
                                                                              0,
                                                                              0,
                                                                              start_partition_idx + seq_len_leftovers_start + sglid,
                                                                              sgid * SUBGROUP_SIZE);
#                endif
#            else
                        const uint b_idx = b_v_idx;
#                if IS_INT4_COMPRESSED
                        uint value_offset = value_base_s1 + (start_partition_idx + seq_len_leftovers_start) * value_pitch;
#                elif defined(INPUT2_DIMS_ORDER)
                        uint value_offset = FUNC_CALL(
                            get_input2_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, b1_idx, 0, 0, start_partition_idx + seq_len_leftovers_start, head_size_idx);
#                else
                        uint value_offset = INPUT2_GET_INDEX(b_idx, b1_idx, start_partition_idx + seq_len_leftovers_start, head_size_idx);
#                endif
#            endif
#        endif

#        if IS_KV_COMPRESSED
                    const uint comp_offset = GET_COMPRESSION_INDEX(VALUE_COMPRESSION_SCALE,
                                                                   b_idx,
                                                                   b1_idx / BROADCAST_GROUP_SIZE,
                                                                   start_partition_idx + min(seq_len_leftovers_start + sglid, seq_len_end - 1),
                                                                   0);
                    VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_scale = DECODE_VALUE_SCALE(GET_SCALE(val_zp, val_scale, comp_offset));
#            if USE_ASYMMETRIC_QUANTIZATION
                    VALUE_COMPRESSION_SCALE_COMPUTE_TYPE comp_zp = DECODE_VALUE_ZP(GET_ZP(val_zp, val_scale, comp_offset));
#            endif
#        endif

                    for (uint seq_len_idx = 0; seq_len_idx < partition_seq_len - seq_len_leftovers_start; seq_len_idx++) {
#        if defined(V_HEAD_SIZE_LEFTOVER) && !(IS_INT4_COMPRESSED && defined(V_HEAD_STRIDED))
#            ifdef BEAM_TABLE_TYPE
                        const uint value_offset_seq = VALUE_BROADCAST_OFFSET(value_offset, seq_len_idx);
                        const INPUT2_TYPE value_packed = (head_size_idx < V_HEAD_SIZE) ? value_input[value_offset_seq] : INPUT2_VAL_ZERO;
#            else   // !BEAM_TABLE_TYPE
                        INPUT2_TYPE value_packed;
                        if (sgid < SUBGROUPS_PER_WG - 1)
                            value_packed = VALUE_READ(value_input, value_offset);
                        else  // not sglid < V_HEAD_SIZE_LEFTOVER: that is 0 when only K is unaligned
                            value_packed = (head_size_idx < V_HEAD_SIZE) ? value_input[value_offset] : INPUT2_VAL_ZERO;
#            endif  // BEAM_TABLE_TYPE

#        else  // !V_HEAD_SIZE_LEFTOVER
#            ifdef BEAM_TABLE_TYPE
                            const INPUT2_TYPE value_packed = VALUE_READ(value_input, VALUE_BROADCAST_OFFSET(value_offset, seq_len_idx));
#            else
                            const INPUT2_TYPE value_packed = VALUE_READ(value_input, value_offset);
#            endif
#        endif  // V_HEAD_SIZE_LEFTOVER

#        if IS_KV_COMPRESSED && IS_INT4_COMPRESSED
                        INPUT2_TYPE needed_byte = intel_sub_group_shuffle(value_packed, shuffle_src_s1);
                        char2 v_left_unpacked = unpack_to_char(*(uint4x2_t*)&needed_byte);
                        V_DEQUANT_TYPE value_val = (nibble_sel_s1 == 0 ? CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_left_unpacked.s0))
                                                                       : CAT(convert_, V_DEQUANT_TYPE)(DECODE_INT4_NIBBLE(v_left_unpacked.s1)));
                        value_val = DEQUANTIZE_KV(value_val, sub_group_broadcast(comp_zp, seq_len_idx), sub_group_broadcast(comp_scale, seq_len_idx));
#        elif IS_KV_COMPRESSED && USE_ASYMMETRIC_QUANTIZATION
                            V_DEQUANT_TYPE value_val =
                                (value_packed - sub_group_broadcast(comp_zp, seq_len_idx)) * sub_group_broadcast(comp_scale, seq_len_idx);
#        elif IS_KV_COMPRESSED
                            V_DEQUANT_TYPE value_val = (value_packed * sub_group_broadcast(comp_scale, seq_len_idx));
#        else
                            INPUT2_COMPUTE_TYPE value_val = DECODE_INPUT2_COMPUTE_TYPE(value_packed);
#        endif

                        const SOFTMAX_ACCUMULATOR_TYPE value_val_f = TO_SOFTMAX_ACCUMULATOR_TYPE(value_val);
                        unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                            acc_output_res[seq_idx] = mad(sub_group_broadcast(qk_val[seq_idx], seq_len_idx), value_val_f, acc_output_res[seq_idx]);
                        }

#        ifndef BEAM_TABLE_TYPE
                        value_offset += value_pitch;
#        endif
                    }
                }
            }

            // Rescale and merge this partition's local FP32 sum into output_acc once per partition.
            // Use compile-time unroll_for over TARGET_SEQ_LEN_BLOCK_SIZE so output_acc, acc_output_res,
            // and sub_group_broadcast(scale_*_lane, seq_idx) never use dynamic vector/lane indices
            // (preventing Xe-LP / IGC 24.05 miscompilation and reducing register spills).
            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
#        if IS_FLASHATTEN_V2
                if (start_partition_idx > 0) {
                    output_acc[seq_idx] = output_acc[seq_idx] * slm_update_factor[seq_idx] + acc_output_res[seq_idx];
                } else {
                    output_acc[seq_idx] = acc_output_res[seq_idx];
                }
#        else
                    output_acc[seq_idx] = output_acc[seq_idx] * sub_group_broadcast(scale_prev_lane, seq_idx) +
                                          acc_output_res[seq_idx] * sub_group_broadcast(scale_cur_lane, seq_idx);
#        endif
            }

            // protect slm_qk_vals as it is read in w*v stage and written in next round q*k stage (or final SG reduction).
            barrier(CLK_LOCAL_MEM_FENCE);
        } /* end of QK*V calculation */
    } /* end of iter over source sequence length */

#        if HAS_SINK_INPUT
    // Apply attention sink after all KV partitions are processed.
    // Sink adds a virtual logit to the softmax denominator with zero V contribution.
    {
        // The running max/exp_sum were last written by work item 0 of the final partition; make them visible
        // to every subgroup before they are read below.
        barrier(CLK_LOCAL_MEM_FENCE);
        SOFTMAX_ACCUMULATOR_TYPE sink_val = TO_SOFTMAX_ACCUMULATOR_TYPE(SINK_VAL(sink_ptr[b1_idx]));
        unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
            SOFTMAX_ACCUMULATOR_TYPE max_prev = slm_max_val_prev[seq_idx];
            SOFTMAX_ACCUMULATOR_TYPE max_new = SOFTMAX_ACCUMULATOR_MAX_FUNC(max_prev, sink_val);
            SOFTMAX_ACCUMULATOR_TYPE correction = native_exp(max_prev - max_new);
#            if IS_FLASHATTEN_V2
            // output_acc is unnormalized here (divided by exp_sum on store): rescale it to the new max and
            // add the sink term to the denominator (only one thread per seq_idx).
            output_acc[seq_idx] *= correction;
            if (sgid == 0 && sglid == 0) {
                slm_exp_sum_prev[seq_idx] = slm_exp_sum_prev[seq_idx] * correction + native_exp(sink_val - max_new);
            }
#            else
            // output_acc is already normalized by exp_sum: renormalize it by exp_sum / (exp_sum + sink term).
            SOFTMAX_ACCUMULATOR_TYPE exp_sum = slm_exp_sum_prev[seq_idx] * correction;
            SOFTMAX_ACCUMULATOR_TYPE exp_sum_with_sink = exp_sum + native_exp(sink_val - max_new);
            output_acc[seq_idx] *= (exp_sum / exp_sum_with_sink);
#            endif
        }
    }
#        endif

    // Combine results from multiple SGs and store to output buffer
#        if SG_SCALE_FACTOR > 1
    if (sgid >= (SUBGROUPS_PER_WG / SG_SCALE_FACTOR)) {
        const uint reduce_idx = (sgid / (SUBGROUPS_PER_WG / SG_SCALE_FACTOR) - 1) * V_HEAD_SIZE + head_size_idx;
        unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
            slm_qk_buf.reduce[seq_idx][reduce_idx] = output_acc[seq_idx];
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    if (sgid < (SUBGROUPS_PER_WG / SG_SCALE_FACTOR)) {
        unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
            unroll_for(uint i = 1; i < SG_SCALE_FACTOR; i++) {
                output_acc[seq_idx] += slm_qk_buf.reduce[seq_idx][(i - 1) * V_HEAD_SIZE + head_size_idx];
            }
        }
#        else
#            if HAS_SINK_INPUT && IS_FLASHATTEN_V2
    // Make the updated slm_exp_sum_prev visible to all subgroups before the final normalization.
    barrier(CLK_LOCAL_MEM_FENCE);
#            endif
    if (sgid < (SUBGROUPS_PER_WG / SG_SCALE_FACTOR)) {
#        endif

#        if IS_PAGED_ATTENTION
        uint output_offset = block_start_pos * V_HEAD_SIZE * NUM_HEADS + num_heads_dim * V_HEAD_SIZE + sgid * SUBGROUP_SIZE;
        const uint output_pitch = V_HEAD_SIZE * NUM_HEADS;
#        else
        uint output_offset = SDPA_OUTPUT_GET_INDEX(b0_idx, b1_idx, target_seq_idx, sgid * SUBGROUP_SIZE);
#            ifdef OUTPUT_TRANSPOSE_ORDER_PRESENT
        const uint output_pitch = V_HEAD_SIZE * NUM_HEADS;  // seq stride = FEATURE pitch in [B,S,H,D]
#            else
        const uint output_pitch = V_HEAD_SIZE;  // seq stride = Y pitch in [B,H,S,D]
#            endif
#        endif

#        ifdef V_HEAD_SIZE_LEFTOVER
        if (TARGET_SEQ_LEN_BLOCK_SIZE > seq_idx_end) {
            if (sgid < SUBGROUPS_PER_WG - 1) {
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    if (seq_idx < seq_idx_end) {
#            if IS_FLASHATTEN_V2
                        output_acc[seq_idx] /= slm_exp_sum_prev[seq_idx];
#            endif
                        // Use scalar writes since block writes require alignment, but we process leftovers here
                        output[output_offset + sglid] = TO_OUTPUT_TYPE(output_acc[seq_idx]);
                        output_offset += output_pitch;
                    }
                }
            } else if (head_size_idx < V_HEAD_SIZE) {
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                    if (seq_idx < seq_idx_end) {
#            if IS_FLASHATTEN_V2
                        output_acc[seq_idx] /= slm_exp_sum_prev[seq_idx];
#            endif
                        output[output_offset + sglid] = TO_OUTPUT_TYPE(output_acc[seq_idx]);
                        output_offset += output_pitch;
                    }
                }
            }
        } else {
            if (sgid < SUBGROUPS_PER_WG - 1) {
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
#            if IS_FLASHATTEN_V2
                    output_acc[seq_idx] /= slm_exp_sum_prev[seq_idx];
#            endif
                    // Use scalar writes since block writes require alignment, but we process leftovers here
                    output[output_offset + sglid] = TO_OUTPUT_TYPE(output_acc[seq_idx]);
                    output_offset += output_pitch;
                }
            } else if (head_size_idx < V_HEAD_SIZE) {
                unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
#            if IS_FLASHATTEN_V2
                    output_acc[seq_idx] /= slm_exp_sum_prev[seq_idx];
#            endif
                    output[output_offset + sglid] = TO_OUTPUT_TYPE(output_acc[seq_idx]);
                    output_offset += output_pitch;
                }
            }
        }
#        else  // !defined(V_HEAD_SIZE_LEFTOVER)
        if (TARGET_SEQ_LEN_BLOCK_SIZE > seq_idx_end) {
            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
                if (seq_idx < seq_idx_end) {
#            if IS_FLASHATTEN_V2
                    output_acc[seq_idx] /= slm_exp_sum_prev[seq_idx];
#            endif
                    OUTPUT_BLOCK_WRITE(output, output_offset, TO_OUTPUT_TYPE(output_acc[seq_idx]));
                    output_offset += output_pitch;
                }
            }
        } else {
            unroll_for(uint seq_idx = 0; seq_idx < TARGET_SEQ_LEN_BLOCK_SIZE; seq_idx++) {
#            if IS_FLASHATTEN_V2
                output_acc[seq_idx] /= slm_exp_sum_prev[seq_idx];
#            endif
                OUTPUT_BLOCK_WRITE(output, output_offset, TO_OUTPUT_TYPE(output_acc[seq_idx]));
                output_offset += output_pitch;
            }
        }
#        endif  // V_HEAD_SIZE_LEFTOVER
    }
}

#        undef LOAD_SLM_QUERY
#        undef STORE_SLM_QUERY
#        undef slm_qk_vals
#        undef MASK_VECTOR_TYPE
#        undef QK_ACC_MAD
#        undef QK_ACC_VEC_TYPE
#        undef QK_ACC_MAX_FUNC
#        undef QK_ACC_MIN_FUNC
#        undef QK_ACC_VAL_MAX
#        undef QK_ACC_VAL_MIN
#        undef QK_ACC_VAL_ONE
#        undef QK_ACC_VAL_ZERO
#        undef TO_QK_ACC_TYPE
#        undef QK_ACC_TYPE

#    endif  // TARGET_SEQ_LEN_BLOCK_SIZE != 1

#endif  // SDPA_STAGE_0

#ifdef SDPA_STAGE_1

// MTL iGPU faces high register pressure issue with a higher number of REG_VERSION_MAX_VALUES_PER_WI.
// To mitigate this, add an additional level of SDPA results processing
// with lower register pressure (REG_VERSION_MAX_VALUES_PER_WI_LOWER).

#    if SOFTMAX_ACCUMULATOR_TYPE_SIZE == 4
#        define REG_VERSION_MAX_VALUES_PER_WI       24
#        define REG_VERSION_MAX_VALUES_PER_WI_LOWER 8
#    elif SOFTMAX_ACCUMULATOR_TYPE_SIZE == 2
#        define REG_VERSION_MAX_VALUES_PER_WI       48
#        define REG_VERSION_MAX_VALUES_PER_WI_LOWER 16
#    else
#        error Unexpected SOFTMAX_ACCUMULATOR data type size
#    endif

// query_input   [batch, heads_num, q_len, head_size]
// key_input     [batch, kv_heads_num, kv_len, head_size]
// value_input   [batch, kv_heads_num, kv_len, head_size]
// attn_mask     [1, 1, q_len, kv_len]
// output        [batch, heads_num, q_len, head_size]
// exp_sums      [batch, heads_num, q_len, partition_idx]
// max_logits    [batch, heads_num, q_len, partition_idx]
// tmp_out       [batch, heads_num, q_len, partition_idx, head_size]

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(sdpa_opt_finalization_stage)
(OPTIONAL_SHAPE_INFO_ARG __global OUTPUT_TYPE* output,
 const __global SOFTMAX_ACCUMULATOR_TYPE* exp_sums,
 const __global SOFTMAX_ACCUMULATOR_TYPE* max_logits,
#    if TMP_OUT_F32
 // The f32 partition outputs of the sdpa_ocl GQA decode stage (GQA_DECODE).
 const __global float* tmp_out,
#    else
 const __global OUTPUT_TYPE* tmp_out,
#    endif
 const uint num_of_partitions) {
    const uint batch_idx = get_global_id(0);
    const uint b0_idx = batch_idx / NUM_HEADS;
    const uint b1_idx = batch_idx % NUM_HEADS;
    const uint target_seq_idx = get_global_id(1);
    const uint local_id = get_local_id(2);
    const uint sgid = get_sub_group_id();
    const uint sglid = get_sub_group_local_id();

    const uint offset =
        b0_idx * (NUM_HEADS * TARGET_SEQ_LEN * num_of_partitions) + b1_idx * (TARGET_SEQ_LEN * num_of_partitions) + target_seq_idx * (num_of_partitions);
    __global SOFTMAX_ACCUMULATOR_TYPE* cur_exp_sums = exp_sums + offset;
    __global SOFTMAX_ACCUMULATOR_TYPE* cur_max_logits = max_logits + offset;
    __local SOFTMAX_ACCUMULATOR_TYPE tmp_slm[SUBGROUPS_PER_WG];
    __local SOFTMAX_ACCUMULATOR_TYPE max_logits_u_exp_sum[MAX_PARTITIONS_NUM];

    SOFTMAX_ACCUMULATOR_TYPE local_max_logit = SOFTMAX_ACCUMULATOR_VAL_MIN;
    const uint reduce_offset = V_HEAD_SIZE / SUBGROUP_SIZE > SUBGROUP_SIZE ? SUBGROUP_SIZE * SUBGROUP_SIZE : V_HEAD_SIZE;
    for (uint i = local_id; i < num_of_partitions; i += reduce_offset) {
        max_logits_u_exp_sum[i] = cur_max_logits[i];
        local_max_logit = SOFTMAX_ACCUMULATOR_MAX_FUNC(local_max_logit, max_logits_u_exp_sum[i]);
    }
    local_max_logit = sub_group_reduce_max(local_max_logit);
    if (sglid == 0) {
        tmp_slm[sgid] = local_max_logit;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    {
        SOFTMAX_ACCUMULATOR_TYPE folded_max = SOFTMAX_ACCUMULATOR_VAL_MIN;
        unroll_for(uint i = 0; i < CEIL_DIV(SUBGROUPS_PER_WG, SUBGROUP_SIZE); i++) {
            const uint sg_idx = sglid + i * SUBGROUP_SIZE;
            if (sg_idx < SUBGROUPS_PER_WG) {
                folded_max = SOFTMAX_ACCUMULATOR_MAX_FUNC(folded_max, tmp_slm[sg_idx]);
            }
        }
        local_max_logit = folded_max;
    }
    SOFTMAX_ACCUMULATOR_TYPE global_max = sub_group_reduce_max(local_max_logit);

    // Update exp_sum with respect to the global maximum
    SOFTMAX_ACCUMULATOR_TYPE local_exp_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;
    for (uint i = local_id; i < num_of_partitions; i += reduce_offset) {
        SOFTMAX_ACCUMULATOR_TYPE exp_sum_new = cur_exp_sums[i] * native_exp(max_logits_u_exp_sum[i] - global_max);
        max_logits_u_exp_sum[i] = exp_sum_new;
        local_exp_sum += exp_sum_new;
    }
    local_exp_sum = sub_group_reduce_add(local_exp_sum);
    if (sglid == 0) {
        tmp_slm[sgid] = local_exp_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        SOFTMAX_ACCUMULATOR_TYPE folded_sum = SOFTMAX_ACCUMULATOR_VAL_ZERO;
        unroll_for(uint i = 0; i < CEIL_DIV(SUBGROUPS_PER_WG, SUBGROUP_SIZE); i++) {
            const uint sg_idx = sglid + i * SUBGROUP_SIZE;
            if (sg_idx < SUBGROUPS_PER_WG) {
                folded_sum += tmp_slm[sg_idx];
            }
        }
        local_exp_sum = folded_sum;
    }

    SOFTMAX_ACCUMULATOR_TYPE global_exp_sum = sub_group_reduce_add(local_exp_sum);
    SOFTMAX_ACCUMULATOR_TYPE acc = 0.0f;
    for (uint partition_idx = 0; partition_idx < num_of_partitions; partition_idx++) {
        const uint tmp_out_offset = b0_idx * (NUM_HEADS * TARGET_SEQ_LEN * num_of_partitions * V_HEAD_SIZE) +
                                    b1_idx * (TARGET_SEQ_LEN * num_of_partitions * V_HEAD_SIZE) + target_seq_idx * (num_of_partitions * V_HEAD_SIZE) +
                                    partition_idx * (V_HEAD_SIZE) + local_id;
#    if TMP_OUT_F32
        const SOFTMAX_ACCUMULATOR_TYPE out_val_f = tmp_out[tmp_out_offset];
#    else
        OUTPUT_TYPE out_val = tmp_out[tmp_out_offset];
#        if defined(INPUT0_IS_FP) && INPUT0_IS_FP
        const SOFTMAX_ACCUMULATOR_TYPE out_val_f = TO_SOFTMAX_ACCUMULATOR_TYPE(out_val);
#        else
        // bf16 is stored as ushort; reinterpret bits rather than performing an integer cast.
        const SOFTMAX_ACCUMULATOR_TYPE out_val_f = _convert_as_bfloat16_float(out_val);
#        endif
#    endif
        acc += out_val_f * TO_SOFTMAX_ACCUMULATOR_TYPE(max_logits_u_exp_sum[partition_idx]);
    }
    const uint out_offset = SDPA_OUTPUT_GET_INDEX(b0_idx, b1_idx, target_seq_idx, local_id);

    output[out_offset] = TO_OUTPUT_TYPE(acc / global_exp_sum);
}

#endif

#undef SINK_VAL
