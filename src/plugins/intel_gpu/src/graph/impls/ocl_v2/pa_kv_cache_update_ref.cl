// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/int4_utils.cl"

#define UINT4_RANGE 15

inline void FUNC(quantize_and_save_per_token)(__global const INPUT0_TYPE* in_data,
                                    const uint in_data_offset,
                                    __global OUTPUT_TYPE* out_data,
                                    const uint out_data_offset,
                                    const uint out_data_pitch,
                                    const uint comp_offset,
                                    const uint token_pos_in_block,
                                    const uint sglid,
                                    const uint num_groups,
                                    INPUT0_TYPE* input_data) {
    INPUT0_TYPE grp_max = 0.004;
    INPUT0_TYPE max_value = INPUT0_VAL_MIN;
    INPUT0_TYPE min_value = INPUT0_VAL_MAX;

    unroll_for (uint i = 0; i < num_groups; i++) {
        input_data[i] = BLOCK_READN(INPUT0_TYPE, 1, in_data, in_data_offset + i * SUBGROUP_SIZE);
        max_value = fmax(max_value, input_data[i]);
        min_value = fmin(min_value, input_data[i]);
    }

    min_value = sub_group_reduce_min(min_value);
    max_value = sub_group_reduce_max(max_value);

    // If the range of input data is zero, it is adjusted to the minimum value(0.004).
    #define ACCUMULATOR_TYPE float
    ACCUMULATOR_TYPE diff_value = max_value == min_value ? (grp_max) : (max_value - min_value);

    #if IS_INT4_COMPRESSED
    ACCUMULATOR_TYPE scale_tmp = (ACCUMULATOR_TYPE)((UINT4_RANGE) / diff_value);
    ACCUMULATOR_TYPE zp_tmp = (ACCUMULATOR_TYPE)(-min_value * scale_tmp);
    #else
    ACCUMULATOR_TYPE scale_tmp = (ACCUMULATOR_TYPE)((CHAR_MAX - CHAR_MIN) / diff_value);
    ACCUMULATOR_TYPE zp_tmp = (ACCUMULATOR_TYPE)(-min_value * scale_tmp) + CHAR_MIN;
    #endif
    INPUT0_TYPE scale = (INPUT1_TYPE)(scale_tmp);
    INPUT0_TYPE zp = (INPUT1_TYPE)(zp_tmp);

    #undef ACCUMULATOR_TYPE

    #if IS_INT4_COMPRESSED
        // Quantize all groups first (clamp to [0, UINT4_RANGE] before packing)
        char quant_data[(K_HEAD_SIZE+V_HEAD_SIZE) / SUBGROUP_SIZE];
        unroll_for (uint i = 0; i < num_groups; i++) {
            quant_data[i] = (char)clamp(convert_int_rte((float)(input_data[i] * scale + zp)), 0, UINT4_RANGE);
        }
        // Adjacent packing: packed byte n = pack(head[2n], head[2n+1])
        // Each packed group of 16 bytes covers 2 input groups (32 head elements)
        // Use out_data_pitch: key (pitch=block_size) → head-major, value (pitch=1) → token-major
        unroll_for (uint pp = 0; pp < num_groups / U4_ELEMS_PER_BYTE; pp++) {
            uint src_lane = (sglid % 8) * 2;
            char lo_even = intel_sub_group_shuffle(quant_data[2 * pp], src_lane);
            char hi_even = intel_sub_group_shuffle(quant_data[2 * pp], src_lane + 1);
            char lo_odd  = intel_sub_group_shuffle(quant_data[2 * pp + 1], src_lane);
            char hi_odd  = intel_sub_group_shuffle(quant_data[2 * pp + 1], src_lane + 1);
            char2 res_vec;
            res_vec.s0 = (sglid < 8) ? lo_even : lo_odd;
            res_vec.s1 = (sglid < 8) ? hi_even : hi_odd;
            uchar my_byte = (uchar)cvt_int8x2_to_uint4x2(res_vec);
            if (out_data_pitch == 1 && ((out_data_offset & 3u) == 0u)) {
                uint shuf_base = (sglid & 3u) * 4u;
                uchar b0 = intel_sub_group_shuffle(my_byte, shuf_base + 0u);
                uchar b1 = intel_sub_group_shuffle(my_byte, shuf_base + 1u);
                uchar b2 = intel_sub_group_shuffle(my_byte, shuf_base + 2u);
                uchar b3 = intel_sub_group_shuffle(my_byte, shuf_base + 3u);
                if (sglid < 4u) {
                    __global uint* dst_u32 = (__global uint*)(out_data + out_data_offset + pp * SUBGROUP_SIZE);
                    dst_u32[sglid] = as_uint((uchar4)(b0, b1, b2, b3));
                }
            } else {
                out_data[out_data_offset + (pp * SUBGROUP_SIZE + sglid) * out_data_pitch] = (OUTPUT_TYPE)my_byte;
            }
        }
        // Handle remaining group when num_groups is odd (e.g., head_size=80 → 5 groups)
        if (num_groups % U4_ELEMS_PER_BYTE != 0) {
            uint last_grp = num_groups - 1;
            uint pp = num_groups / U4_ELEMS_PER_BYTE;
            uint src_lane = (sglid % 8) * 2;
            char lo = intel_sub_group_shuffle(quant_data[last_grp], src_lane);
            char hi = intel_sub_group_shuffle(quant_data[last_grp], src_lane + 1);
            char2 res_vec = {lo, hi};
            uchar my_byte = (uchar)cvt_int8x2_to_uint4x2(res_vec);
            if (out_data_pitch == 1 && ((out_data_offset & 3u) == 0u)) {
                uint shuf_base = (sglid & 1u) * 4u;
                uchar b0 = intel_sub_group_shuffle(my_byte, shuf_base + 0u);
                uchar b1 = intel_sub_group_shuffle(my_byte, shuf_base + 1u);
                uchar b2 = intel_sub_group_shuffle(my_byte, shuf_base + 2u);
                uchar b3 = intel_sub_group_shuffle(my_byte, shuf_base + 3u);
                if (sglid < 2u) {
                    __global uint* dst_u32 = (__global uint*)(out_data + out_data_offset + pp * SUBGROUP_SIZE);
                    dst_u32[sglid] = as_uint((uchar4)(b0, b1, b2, b3));
                }
            } else if (sglid < 8) {
                out_data[out_data_offset + (pp * SUBGROUP_SIZE + sglid) * out_data_pitch] = (OUTPUT_TYPE)my_byte;
            }
        }
        // Scale/zp storage depends on layout:
        // head-major (pitch>1, key BY_TOKEN): per-token indexed at block end, like INT8
        // token-major (pitch=1, value): embedded per-token at comp_offset
        __global INPUT0_TYPE* comp_ptr = (__global INPUT0_TYPE*)(out_data + comp_offset);
        if (sglid == 0) {
            if (out_data_pitch > 1) {
                comp_ptr[token_pos_in_block] = 1.0 / scale;
                comp_ptr[PAGED_ATTENTION_BLOCK_SIZE + token_pos_in_block] = zp;
            } else {
                #if INPUT0_TYPE_SIZE == 2
                if ((comp_offset & 3u) == 0u) {
                    *(__global uint*)(out_data + comp_offset) = as_uint((half2)(1.0h / scale, zp));
                } else {
                    comp_ptr[0] = 1.0h / scale;
                    comp_ptr[1] = zp;
                }
                #else
                comp_ptr[0] = 1.0 / scale;
                comp_ptr[1] = zp;
                #endif
            }
        }
    #else  // !IS_INT4_COMPRESSED
        unroll_for (uint i = 0; i < num_groups; i++) {
            OUTPUT_TYPE res = convert_char_rte(input_data[i] * scale + zp);

            uint offset = out_data_offset + (i * SUBGROUP_SIZE + sglid) * out_data_pitch;
            out_data[offset] = res;
        }

        INPUT0_TYPE* comp_ptr = (INPUT0_TYPE*)(out_data + comp_offset);
        if (sglid == 0) {
            comp_ptr[token_pos_in_block] = 1.0 / scale;
            comp_ptr[PAGED_ATTENTION_BLOCK_SIZE + token_pos_in_block] = zp;
        }
    #endif  // !IS_INT4_COMPRESSED
}

#ifdef IS_KEY_BY_CHANNEL
#if IS_INT4_COMPRESSED
// INT4 BY_CHANNEL: packed_block_size = block_size / 2 = 8 bytes of packed u4 data per column
#define COMP_K_OFFSET (PAGED_ATTENTION_BLOCK_SIZE / U4_ELEMS_PER_BYTE)
#else
#define COMP_K_OFFSET PAGED_ATTENTION_BLOCK_SIZE
#endif
#define NUM_HEAD_SIZE_GROUPS (K_HEAD_SIZE / SUBGROUP_SIZE)
inline void FUNC(quantize_and_save_by_channel_block_with_requantize)(__global const INPUT0_TYPE* in_data,
                                    const uint in_data_offset,
                                    const uint in_data_pitch,
                                    __global OUTPUT_TYPE* out_data,
                                    const uint out_data_offset,
                                    const uint out_data_pitch,
                                    const uint token_pos_in_block,
                                    const uint new_tokens_num,
                                    const uint sglid,
                                    const uint part_idx) {
    const uint num_head_size_groups = NUM_HEAD_SIZE_GROUPS / NUM_K_HEAD_SIZE_PARTITIONS;
    const uint head_size_offset = SUBGROUP_SIZE * part_idx * num_head_size_groups;
    for (uint h_sub = 0; h_sub < num_head_size_groups; h_sub++) {
        const uint group_offset = head_size_offset + h_sub * SUBGROUP_SIZE;
        const uint hidden_idx = group_offset + sglid;
        const uint out_offset_per_wi = out_data_offset + hidden_idx * out_data_pitch;
        __global INPUT0_TYPE* comp_ptr = (__global INPUT0_TYPE*)(&out_data[out_offset_per_wi + COMP_K_OFFSET]);
        INPUT0_TYPE max_value = INPUT0_VAL_MIN;
        INPUT0_TYPE min_value = INPUT0_VAL_MAX;
        // Read new input
        #define READ_SIZE 16
        #define OUT_DATA_VEC MAKE_VECTOR_TYPE(OUTPUT_TYPE, READ_SIZE)
        #define IN_DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_SIZE)
        #define VLOAD CAT(vload, READ_SIZE)
        IN_DATA_VEC cache_data_vec_decompressed;
        for (int j = 0; j < (int)new_tokens_num; ++j) {
            INPUT0_TYPE new_token = BLOCK_READN(INPUT0_TYPE, 1, in_data, in_data_offset + j * in_data_pitch + group_offset);
            cache_data_vec_decompressed[token_pos_in_block + j] = new_token;
            max_value = fmax(max_value, new_token);
            min_value = fmin(min_value, new_token);
        }
        // Read a hidden dim of the previously quantized cache => decompress
        if (token_pos_in_block > 0) {
            const INPUT0_TYPE orig_scale = comp_ptr[0];
            const INPUT0_TYPE orig_zp = comp_ptr[1];
            OUT_DATA_VEC prev_cache_data_vec = VLOAD(0, out_data + out_offset_per_wi);
            for (int j = 0; j < (int)token_pos_in_block; ++j) {
                INPUT0_TYPE decompressed_cache_val = ((INPUT0_TYPE)prev_cache_data_vec[j] - orig_zp) * orig_scale;
                cache_data_vec_decompressed[j] = decompressed_cache_val;
                max_value = fmax(max_value, decompressed_cache_val);
                min_value = fmin(min_value, decompressed_cache_val);
            }
        }
        #undef READ_SIZE
        #undef VLOAD
        #undef OUT_DATA_VEC
        #undef IN_DATA_VEC
        // requantize and store
        {
            #define ACCUMULATOR_TYPE float
            ACCUMULATOR_TYPE range = (max_value == min_value) ? (0.004) : (max_value - min_value);
            const ACCUMULATOR_TYPE min_range = fabs(max_value * 0.1f);
            if (range <= min_range) {
                // When the range is very small, expand the range to avoid zp overflow
                range += fmax(1.0f, min_range);
            }
            ACCUMULATOR_TYPE scale_tmp = (ACCUMULATOR_TYPE)((CHAR_MAX - CHAR_MIN) / range);
            ACCUMULATOR_TYPE zp_tmp = (ACCUMULATOR_TYPE)(-min_value * scale_tmp) + CHAR_MIN;
            INPUT0_TYPE scale = (INPUT1_TYPE)(scale_tmp);
            INPUT0_TYPE zp = (INPUT1_TYPE)(zp_tmp);
            #undef ACCUMULATOR_TYPE

            for (uint token = 0; token < token_pos_in_block + new_tokens_num; ++token) {
                OUTPUT_TYPE quantized = convert_char_rte(cache_data_vec_decompressed[token] * scale + zp);
                out_data[out_offset_per_wi + token] = quantized;
            }
            comp_ptr[0] = 1.0/scale;
            comp_ptr[1] = zp;
        }
    }
}

inline void FUNC(quantize_and_save_by_channel_block_with_requantize_int4)(__global const INPUT0_TYPE* in_data,
                                    const uint in_data_offset,
                                    const uint in_data_pitch,
                                    __global OUTPUT_TYPE* out_data,
                                    const uint out_data_offset,
                                    const uint out_data_pitch,
                                    const uint token_pos_in_block,
                                    const uint new_tokens_num,
                                    const uint sglid,
                                    const uint part_idx) {
    // INT4 BY_CHANNEL with token-axis packing:
    // Each column (head dim) stores packed TOKEN pairs within bytes.
    // Column layout: [packed_tokens (8 bytes)] [scale (f16)] [zp (f16)] = 12 bytes
    // Byte t/2 in column h: lo nibble = token t, hi nibble = token t+1
    // Each lane (sglid) processes one head dim per iteration.
    const uint num_head_size_groups = NUM_HEAD_SIZE_GROUPS / NUM_K_HEAD_SIZE_PARTITIONS;
    const uint head_size_offset = SUBGROUP_SIZE * part_idx * num_head_size_groups;

    for (uint h_sub = 0; h_sub < num_head_size_groups; h_sub++) {
        const uint group_offset = head_size_offset + h_sub * SUBGROUP_SIZE;
        const uint hidden_idx = group_offset + sglid;
        const uint col_base = out_data_offset + hidden_idx * out_data_pitch;
        const __global uint* col_u32_in = (const __global uint*)(out_data + col_base);
        __global uint* col_u32 = (__global uint*)(out_data + col_base);
        __global INPUT0_TYPE* comp_ptr = (__global INPUT0_TYPE*)(&out_data[col_base + COMP_K_OFFSET]);

        INPUT0_TYPE max_value;
        INPUT0_TYPE min_value;
        INPUT0_TYPE token_vals[PAGED_ATTENTION_BLOCK_SIZE];
        uint total_tokens;

        if (new_tokens_num == 1) {
            const INPUT0_TYPE new_val = BLOCK_READN(INPUT0_TYPE, 1, in_data, in_data_offset + group_offset);
            max_value = new_val;
            min_value = new_val;
            unroll_for (uint j = 0; j < PAGED_ATTENTION_BLOCK_SIZE; ++j) {
                token_vals[j] = new_val;
            }
            if (token_pos_in_block > 0) {
                const uint p0 = col_u32_in[0];
                const uint p1 = col_u32_in[1];
                #if INPUT0_TYPE_SIZE == 2
                const half2 sz = as_half2(col_u32_in[2]);
                const INPUT0_TYPE orig_scale = sz.s0;
                const INPUT0_TYPE orig_zp = sz.s1;
                #else
                const INPUT0_TYPE orig_scale = comp_ptr[0];
                const INPUT0_TYPE orig_zp = comp_ptr[1];
                #endif
                unroll_for (uint j = 0; j < PAGED_ATTENTION_BLOCK_SIZE - 1; ++j) {
                    if (j < token_pos_in_block) {
                        uint code = (j < 8u) ? ((p0 >> (j * 4u)) & 0xFu) : ((p1 >> ((j - 8u) * 4u)) & 0xFu);
                        INPUT0_TYPE v = ((INPUT0_TYPE)code - orig_zp) * orig_scale;
                        token_vals[j] = v;
                        max_value = fmax(max_value, v);
                        min_value = fmin(min_value, v);
                    }
                }
            }
            total_tokens = token_pos_in_block + 1u;
        } else {
            uint p0 = 0u;
            uint p1 = 0u;
            INPUT0_TYPE orig_scale = INPUT0_VAL_ZERO;
            INPUT0_TYPE orig_zp = INPUT0_VAL_ZERO;
            if (token_pos_in_block > 0) {
                p0 = col_u32_in[0];
                p1 = col_u32_in[1];
                #if INPUT0_TYPE_SIZE == 2
                half2 sz = as_half2(col_u32_in[2]);
                orig_scale = sz.s0;
                orig_zp = sz.s1;
                #else
                orig_scale = comp_ptr[0];
                orig_zp = comp_ptr[1];
                #endif
            }
            max_value = INPUT0_VAL_MIN;
            min_value = INPUT0_VAL_MAX;
            total_tokens = min(token_pos_in_block + new_tokens_num, (uint)PAGED_ATTENTION_BLOCK_SIZE);
            unroll_for (uint j = 0; j < PAGED_ATTENTION_BLOCK_SIZE; ++j) {
                INPUT0_TYPE v = INPUT0_VAL_ZERO;
                if (j < total_tokens) {
                    if (j < token_pos_in_block) {
                        uint code = (j < 8u) ? ((p0 >> (j * 4u)) & 0xFu) : ((p1 >> ((j - 8u) * 4u)) & 0xFu);
                        v = ((INPUT0_TYPE)code - orig_zp) * orig_scale;
                    } else {
                        uint new_idx = j - token_pos_in_block;
                        v = BLOCK_READN(INPUT0_TYPE, 1, in_data, in_data_offset + new_idx * in_data_pitch + group_offset);
                    }
                    max_value = fmax(max_value, v);
                    min_value = fmin(min_value, v);
                }
                token_vals[j] = v;
            }
        }

        // Requantize and store with token-axis packing
        {
            #define ACCUMULATOR_TYPE float
            ACCUMULATOR_TYPE range = (max_value == min_value) ? (0.004) : (max_value - min_value);
            const ACCUMULATOR_TYPE min_range = fabs(max_value * 0.1f);
            if (range <= min_range) {
                range += fmax(1.0f, min_range);
            }
            ACCUMULATOR_TYPE scale_tmp = (ACCUMULATOR_TYPE)((UINT4_RANGE) / range);
            ACCUMULATOR_TYPE zp_tmp = (ACCUMULATOR_TYPE)(-min_value * scale_tmp);
            #undef ACCUMULATOR_TYPE

            uint out_p0 = 0u;
            uint out_p1 = 0u;
            unroll_for (uint t = 0; t < PAGED_ATTENTION_BLOCK_SIZE; ++t) {
                if (t < total_tokens) {
                    uint q = (uint)clamp(convert_int_rte((float)(token_vals[t] * scale_tmp + zp_tmp)), 0, UINT4_RANGE);
                    if (t < 8u) {
                        out_p0 |= (q & 0xFu) << (t * 4u);
                    } else {
                        out_p1 |= (q & 0xFu) << ((t - 8u) * 4u);
                    }
                }
            }
            col_u32[0] = out_p0;
            col_u32[1] = out_p1;

            // Store scale/zp
            #if INPUT0_TYPE_SIZE == 2
            col_u32[2] = as_uint((half2)(1.0h / (half)scale_tmp, (half)zp_tmp));
            #else
            comp_ptr[0] = 1.0 / (INPUT0_TYPE)scale_tmp;
            comp_ptr[1] = (INPUT0_TYPE)zp_tmp;
            #endif
        }
    }
}

inline void FUNC(quantize_and_save_by_channel_prefill)(__global const INPUT0_TYPE* in_data,
                                    const uint in_data_offset,
                                    const uint in_data_pitch,
                                    __global OUTPUT_TYPE* out_data,
                                    const uint out_data_offset,
                                    const uint tokens_num,
                                    const uint sglid,
                                    const uint part_idx) {
    const uint num_groups = NUM_HEAD_SIZE_GROUPS / NUM_K_HEAD_SIZE_PARTITIONS;
    const uint start_group = part_idx * num_groups;
    uint out_offset = out_data_offset + start_group * (ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE * SUBGROUP_SIZE);
    for (uint i = start_group; i < start_group + num_groups; i++) {
        uint key_in_offset_tmp = in_data_offset + i * SUBGROUP_SIZE;
        INPUT0_TYPE input_data[PAGED_ATTENTION_BLOCK_SIZE];
        INPUT0_TYPE max_value = INPUT0_VAL_MIN;
        INPUT0_TYPE min_value = INPUT0_VAL_MAX;
        // Read up to 16 tokens x 16 hidden with compile-time unrolled indices
        unroll_for (uint token_num = 0; token_num < PAGED_ATTENTION_BLOCK_SIZE; token_num++) {
            INPUT0_TYPE val = INPUT0_VAL_ZERO;
            if (token_num < tokens_num) {
                val = BLOCK_READN(INPUT0_TYPE, 1, in_data, key_in_offset_tmp);
                max_value = fmax(max_value, val);
                min_value = fmin(min_value, val);
                key_in_offset_tmp += in_data_pitch;
            }
            input_data[token_num] = val;
        }
        #define ACCUMULATOR_TYPE float
        ACCUMULATOR_TYPE range = max_value == min_value ? 0.004 : max_value - min_value;
        const ACCUMULATOR_TYPE min_range = fabs(max_value * 0.1f);
        // When the range is very small, expand the range to avoid zp overflow
        range += (range <= min_range ? fmax(1.0f, min_range) : 0.0f);

        #if IS_INT4_COMPRESSED
            ACCUMULATOR_TYPE scale_tmp = (ACCUMULATOR_TYPE)((UINT4_RANGE) / range);
            ACCUMULATOR_TYPE zp_tmp = (ACCUMULATOR_TYPE)(-min_value * scale_tmp);
        #else
            ACCUMULATOR_TYPE scale_tmp = (ACCUMULATOR_TYPE)((CHAR_MAX - CHAR_MIN) / range);
            ACCUMULATOR_TYPE zp_tmp = (ACCUMULATOR_TYPE)(-min_value * scale_tmp) + CHAR_MIN;
        #endif
        INPUT0_TYPE scale = (INPUT1_TYPE)(scale_tmp);
        INPUT0_TYPE zp = (INPUT1_TYPE)(zp_tmp);
        #undef ACCUMULATOR_TYPE

        // Quantize and save each hidden dim
        uint out_offset_per_wi = out_offset + sglid * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
        __global INPUT0_TYPE* comp_ptr = (__global INPUT0_TYPE*)(&out_data[out_offset_per_wi + COMP_K_OFFSET]);

        #if IS_INT4_COMPRESSED
            // Token-axis packing: one scale/zp per column (head dim)
            uint out_p0 = 0u;
            uint out_p1 = 0u;
            unroll_for (uint token_num = 0; token_num < PAGED_ATTENTION_BLOCK_SIZE; token_num++) {
                if (token_num < tokens_num) {
                    uint q = (uint)clamp(convert_int_rte((float)(input_data[token_num] * scale + zp)), 0, UINT4_RANGE);
                    if (token_num < 8u) {
                        out_p0 |= (q & 0xFu) << (token_num * 4u);
                    } else {
                        out_p1 |= (q & 0xFu) << ((token_num - 8u) * 4u);
                    }
                }
            }
            __global uint* col_u32 = (__global uint*)(out_data + out_offset_per_wi);
            col_u32[0] = out_p0;
            col_u32[1] = out_p1;
            #if INPUT0_TYPE_SIZE == 2
            col_u32[2] = as_uint((half2)(1.0h / scale, zp));
            #else
            comp_ptr[0] = 1.0 / scale;
            comp_ptr[1] = zp;
            #endif
            out_offset += (ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE * SUBGROUP_SIZE);
        #else
            comp_ptr[0] = 1.0 / scale;
            comp_ptr[1] = zp;

            for (uint token_num = 0; token_num < tokens_num; token_num++) {
                OUTPUT_TYPE res = convert_char_rte(input_data[token_num] * scale + zp);
                out_data[out_offset_per_wi + token_num] = res;
            }
            out_offset += ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE * SUBGROUP_SIZE;
        #endif
    }
}
#endif  // IS_KEY_BY_CHANNEL

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(pa_kv_cache_update)(
    OPTIONAL_SHAPE_INFO_ARG
    __global const INPUT0_TYPE* key_data,
    __global const INPUT1_TYPE* value_data,
    __global const INPUT2_TYPE* past_lens,
    __global const INPUT3_TYPE* block_indices,
    __global const INPUT4_TYPE* block_indices_begins,
    __global const INPUT5_TYPE* subsequence_begins,
    __global OUTPUT_TYPE* key_cache_data,
    __global OUTPUT1_TYPE* value_cache_data,
    const __global int* blocked_indexes_start,
    const __global int* blocked_indexes_end,
    const __global int* gws_seq_indexes_correspondence,
    const int is_prefill_stage,
    const int scalar_past_len,
    const uint scalar_key_in_offset,
    const uint scalar_key_in_stride,
    const uint scalar_val_in_offset,
    const uint scalar_val_in_stride,
    const uint scalar_single_seq_tokens
) {
    // If the the number of new tokens equals to the number of past_lens elements,
    // then it's the 2nd+ iteration
    const uint KEY_IN_STRIDE = scalar_key_in_stride;
    const uint VAL_IN_STRIDE = scalar_val_in_stride;
    #ifdef IS_KEY_BY_CHANNEL
    const int k_hidden_stride = ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
    #endif

#if IS_INT4_COMPRESSED
    // INT4 BY_CHANNEL K: head_size is outer dim (not packed), block is inner (packed)
    const uint phys_adjusted_k_head_size = PACKED_ADJUSTED_K_HEAD_SIZE;  // = K_HEAD_SIZE for BY_CHANNEL
    const uint phys_k_head_size = PACKED_K_HEAD_SIZE;                    // = K_HEAD_SIZE for BY_CHANNEL
    // INT4 V: per-token, head_size is inner dim (packed)
    const uint phys_adjusted_v_head_size = PACKED_ADJUSTED_V_HEAD_SIZE;
    const uint phys_v_head_size = PACKED_V_HEAD_SIZE;
#else
    const uint phys_adjusted_k_head_size = ADJUSTED_K_HEAD_SIZE;
    const uint phys_adjusted_v_head_size = ADJUSTED_V_HEAD_SIZE;
    const uint phys_k_head_size = K_HEAD_SIZE;
    const uint phys_v_head_size = V_HEAD_SIZE;
#endif

    if (!is_prefill_stage) {
        // 2nd+ token
        const uint seq_idx = sub_group_broadcast((uint)get_global_id(0), 0);
        const uint head_idx = sub_group_broadcast((uint)get_global_id(1), 0);
        const uint sglid = (uint)get_sub_group_local_id();
        const uint part_idx = sub_group_broadcast((uint)get_global_id(2) / SUBGROUP_SIZE, 0);

        const uint past_seq_len = (scalar_past_len >= 0) ? (uint)scalar_past_len : (uint)past_lens[seq_idx];
        const uint current_token_pos_in_block = past_seq_len % PAGED_ATTENTION_BLOCK_SIZE;
        const uint seq_block_idx = block_indices_begins[seq_idx] + past_seq_len / PAGED_ATTENTION_BLOCK_SIZE;
        const uint block_idx = block_indices[seq_block_idx];

        uint key_in_offset = scalar_key_in_offset + seq_idx * KEY_IN_STRIDE + head_idx * K_HEAD_SIZE;
        uint value_in_offset = scalar_val_in_offset + seq_idx * VAL_IN_STRIDE + head_idx * V_HEAD_SIZE;

        #ifdef IS_KEY_BY_CHANNEL
        uint block_k_base_offset = block_idx * KV_HEADS_NUM * phys_adjusted_k_head_size * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE + head_idx * phys_adjusted_k_head_size * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
        #else // can it be shared?
        uint block_k_base_offset = block_idx * KV_HEADS_NUM * phys_adjusted_k_head_size * PAGED_ATTENTION_BLOCK_SIZE + head_idx * phys_adjusted_k_head_size * PAGED_ATTENTION_BLOCK_SIZE;
        #endif
        uint block_v_base_offset = block_idx * KV_HEADS_NUM * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE + head_idx * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE;
        // Key: head-major for both INT4 and INT8 BY_TOKEN (token pos = offset within stride)
        uint key_out_offset = block_k_base_offset + current_token_pos_in_block;
#if IS_INT4_COMPRESSED
        uint value_out_offset = block_v_base_offset + current_token_pos_in_block * phys_adjusted_v_head_size;
#else
        uint value_out_offset = block_v_base_offset + current_token_pos_in_block * phys_v_head_size;
#endif

#if !IS_KV_COMPRESSED
        #define READ_K_BLOCK_SIZE GENERATE_STAGE_K_BLOCK_SIZE
        for (uint head_idx_index = 0; head_idx_index < K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * READ_K_BLOCK_SIZE) {
            #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_K_BLOCK_SIZE, ptr, offset);
            #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_K_BLOCK_SIZE)

            DATA_VEC input_data = BLOCK_READ(key_data, key_in_offset + head_idx_index);

            unroll_for (uint i = 0; i < READ_K_BLOCK_SIZE; i++) {
                uint key_offset = key_out_offset + (head_idx_index + sglid + SUBGROUP_SIZE * i) * PAGED_ATTENTION_BLOCK_SIZE;
                #if READ_K_BLOCK_SIZE == 1
                    key_cache_data[key_offset] = input_data;
                #else
                    key_cache_data[key_offset] = input_data[i];
                #endif
            }
        }

        #define READ_V_BLOCK_SIZE GENERATE_STAGE_V_BLOCK_SIZE
        for (uint head_idx_index = 0; head_idx_index < V_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * READ_V_BLOCK_SIZE) {
            #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_V_BLOCK_SIZE, ptr, offset);
            #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_V_BLOCK_SIZE)

            DATA_VEC input_data = BLOCK_READ(value_data, value_in_offset + head_idx_index);

            unroll_for (uint i = 0; i < READ_V_BLOCK_SIZE; i++) {
                uint value_offset = value_out_offset + head_idx_index + sglid + SUBGROUP_SIZE * i;
                #if READ_V_BLOCK_SIZE == 1
                    value_cache_data[value_offset] = input_data;
                #else
                    value_cache_data[value_offset] = input_data[i];
                #endif
            }
        }
#else // IS_KV_COMPRESSED
        #ifdef IS_KEY_BY_CHANNEL
        if (part_idx < NUM_K_HEAD_SIZE_PARTITIONS) {
            // key by channel
            #if IS_INT4_COMPRESSED
                // INT4 BY_CHANNEL K: requantize existing block with new token
                FUNC_CALL(quantize_and_save_by_channel_block_with_requantize_int4)(key_data,
                                                                            key_in_offset,
                                                                            KEY_IN_STRIDE,
                                                                            key_cache_data,
                                                                            block_k_base_offset,
                                                                            k_hidden_stride,
                                                                            current_token_pos_in_block,
                                                                            1,
                                                                            sglid,
                                                                            part_idx);
            #else
                FUNC_CALL(quantize_and_save_by_channel_block_with_requantize)(key_data,
                                                                            key_in_offset,
                                                                            KEY_IN_STRIDE,
                                                                            key_cache_data,
                                                                            block_k_base_offset,
                                                                            k_hidden_stride,
                                                                            current_token_pos_in_block,
                                                                            1,
                                                                            sglid,
                                                                            part_idx);
            #endif
        } else if (part_idx == NUM_K_HEAD_SIZE_PARTITIONS) {
            // value per token
        #if IS_INT4_COMPRESSED
            const uint comp_v_offset = value_out_offset + phys_v_head_size;
        #else
            const uint comp_v_offset = block_v_base_offset + phys_v_head_size * PAGED_ATTENTION_BLOCK_SIZE;
        #endif
            INPUT0_TYPE input_data[V_HEAD_SIZE / SUBGROUP_SIZE];
            FUNC_CALL(quantize_and_save_per_token)(value_data, value_in_offset, value_cache_data, value_out_offset, 1, comp_v_offset,
                current_token_pos_in_block, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_data[0]);
        }
        #else
        // IS_KEY_BY_CHANNEL false
        {
            const uint comp_k_offset = block_k_base_offset + phys_k_head_size * PAGED_ATTENTION_BLOCK_SIZE;
            // key processing
            INPUT0_TYPE input_k_data[K_HEAD_SIZE / SUBGROUP_SIZE];
            FUNC_CALL(quantize_and_save_per_token)(key_data, key_in_offset, key_cache_data, key_out_offset, PAGED_ATTENTION_BLOCK_SIZE, comp_k_offset,
                current_token_pos_in_block, sglid, K_HEAD_SIZE / SUBGROUP_SIZE, &input_k_data[0]);

#if IS_INT4_COMPRESSED
            const uint comp_v_offset = value_out_offset + phys_v_head_size;
#else
            const uint comp_v_offset = block_v_base_offset + phys_v_head_size * PAGED_ATTENTION_BLOCK_SIZE;
#endif
            INPUT0_TYPE input_v_data[V_HEAD_SIZE / SUBGROUP_SIZE];
            FUNC_CALL(quantize_and_save_per_token)(value_data, value_in_offset, value_cache_data, value_out_offset, 1, comp_v_offset,
                current_token_pos_in_block, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_v_data[0]);
        }
        #endif
#endif // IS_KV_COMPRESSED
    } else {
        // 1st token
        const uint block_idx = sub_group_broadcast((uint)get_global_id(0), 0);
        const uint head_idx = sub_group_broadcast((uint)get_global_id(1), 0);
        const uint sglid = (uint)get_sub_group_local_id();
        const uint part_idx = sub_group_broadcast((uint)get_global_id(2) / SUBGROUP_SIZE, 0);

        const uint subsequence_idx = (scalar_single_seq_tokens > 0u || scalar_past_len >= 0)
            ? 0u
            : (uint)gws_seq_indexes_correspondence[block_idx];
        const uint subsequence_begin_idx = (scalar_single_seq_tokens > 0u || scalar_past_len >= 0)
            ? 0u
            : (uint)subsequence_begins[subsequence_idx];
        const uint past_len = (scalar_past_len >= 0) ? (uint)scalar_past_len : (uint)past_lens[subsequence_idx];

        uint block_start_pos;
        uint block_end_pos;
        if (scalar_single_seq_tokens > 0u) {
            const uint first_chunk = (past_len != 0u)
                ? min((uint)(PAGED_ATTENTION_BLOCK_SIZE - (past_len % PAGED_ATTENTION_BLOCK_SIZE)), scalar_single_seq_tokens)
                : min((uint)PAGED_ATTENTION_BLOCK_SIZE, scalar_single_seq_tokens);
            block_start_pos = (block_idx == 0u) ? 0u : (first_chunk + (block_idx - 1u) * PAGED_ATTENTION_BLOCK_SIZE);
            block_end_pos = (block_idx == 0u) ? first_chunk : min(block_start_pos + PAGED_ATTENTION_BLOCK_SIZE, scalar_single_seq_tokens);
        } else {
            block_start_pos = (uint)blocked_indexes_start[block_idx];
            block_end_pos = (uint)blocked_indexes_end[block_idx];
        }
        if (block_start_pos >= block_end_pos) {
            return;
        }
        const uint tokens_num = block_end_pos - block_start_pos;
        const uint token_start_pos_key = (past_len + block_start_pos - subsequence_begin_idx) % PAGED_ATTENTION_BLOCK_SIZE;
        const uint token_start_pos_val = (past_len + block_start_pos - subsequence_begin_idx) % PAGED_ATTENTION_BLOCK_SIZE;

        uint key_in_offset = scalar_key_in_offset + block_start_pos * KEY_IN_STRIDE + head_idx * K_HEAD_SIZE;

        uint value_in_offset = scalar_val_in_offset + block_start_pos * VAL_IN_STRIDE + head_idx * V_HEAD_SIZE;

        const uint current_block_idx = (past_len + block_start_pos - subsequence_begin_idx) / PAGED_ATTENTION_BLOCK_SIZE;

        const uint block_offset = block_indices_begins[subsequence_idx] + current_block_idx;

        #if defined(IS_KV_COMPRESSED) && defined(IS_KEY_BY_CHANNEL)
            uint block_k_base_offset = block_indices[block_offset] * KV_HEADS_NUM * phys_adjusted_k_head_size * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE +
                                    head_idx * phys_adjusted_k_head_size * ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE;
            uint key_out_offset = block_k_base_offset;
        #else
            uint block_k_base_offset = block_indices[block_offset] * KV_HEADS_NUM * phys_adjusted_k_head_size * PAGED_ATTENTION_BLOCK_SIZE +
                                    head_idx * phys_adjusted_k_head_size * PAGED_ATTENTION_BLOCK_SIZE;
            uint key_out_offset = block_k_base_offset;
            const uint comp_k_offset = block_k_base_offset + phys_k_head_size * PAGED_ATTENTION_BLOCK_SIZE;
            key_out_offset += token_start_pos_key;
        #endif

        uint block_v_base_offset = block_indices[block_offset] * KV_HEADS_NUM * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE +
                                 head_idx * phys_adjusted_v_head_size * PAGED_ATTENTION_BLOCK_SIZE;
#if IS_INT4_COMPRESSED
        uint value_out_offset = block_v_base_offset;
        value_out_offset += token_start_pos_val * phys_adjusted_v_head_size;
        const uint comp_v_offset = value_out_offset + phys_v_head_size;
#else
        const uint comp_v_offset = block_v_base_offset + phys_v_head_size * PAGED_ATTENTION_BLOCK_SIZE;
        uint value_out_offset = block_v_base_offset;
        value_out_offset += token_start_pos_val * phys_v_head_size;
#endif

        if (tokens_num == PAGED_ATTENTION_BLOCK_SIZE) {
        // block is full
        #if defined(IS_KV_COMPRESSED) && defined(IS_KEY_BY_CHANNEL)
            #if IS_INT4_COMPRESSED
            // INT4 BY_CHANNEL: use by-channel prefill or requantize (same as INT8 BY_CHANNEL)
            {
                if (token_start_pos_key != 0) {
                    // mixed mode: need requantize with previous tokens
                    FUNC_CALL(quantize_and_save_by_channel_block_with_requantize_int4)(key_data,
                                                                                key_in_offset,
                                                                                KEY_IN_STRIDE,
                                                                                key_cache_data,
                                                                                block_k_base_offset,
                                                                                k_hidden_stride,
                                                                                token_start_pos_key,
                                                                                PAGED_ATTENTION_BLOCK_SIZE,
                                                                                sglid,
                                                                                part_idx);
                } else {
                    FUNC_CALL(quantize_and_save_by_channel_prefill)(key_data,
                                                                    key_in_offset,
                                                                    KEY_IN_STRIDE,
                                                                    key_cache_data,
                                                                    key_out_offset,
                                                                    PAGED_ATTENTION_BLOCK_SIZE,
                                                                    sglid,
                                                                    part_idx);
                }
            }
            // Value per token (disjoint 4-byte-aligned rows per token, partitioned across part_idx)
            for (uint token_num = part_idx; token_num < PAGED_ATTENTION_BLOCK_SIZE; token_num += NUM_K_HEAD_SIZE_PARTITIONS) {
                INPUT0_TYPE input_data[V_HEAD_SIZE / SUBGROUP_SIZE];
                const uint cur_val_in = value_in_offset + token_num * VAL_IN_STRIDE;
                const uint cur_val_out = value_out_offset + token_num * phys_adjusted_v_head_size;
                const uint comp_v = cur_val_out + phys_v_head_size;
                FUNC_CALL(quantize_and_save_per_token)(value_data, cur_val_in, value_cache_data, cur_val_out, 1,
                    comp_v, token_start_pos_val + token_num, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_data[0]);
            }
            #else
            // Key by channel
            if (token_start_pos_key != 0) {
                // mixed mode => need requantize with prev tokens
                FUNC_CALL(quantize_and_save_by_channel_block_with_requantize)(key_data,
                                                                            key_in_offset,
                                                                            KEY_IN_STRIDE,
                                                                            key_cache_data,
                                                                            block_k_base_offset,
                                                                            k_hidden_stride,
                                                                            token_start_pos_key,
                                                                            PAGED_ATTENTION_BLOCK_SIZE,
                                                                            sglid,
                                                                            part_idx);
            } else {
                FUNC_CALL(quantize_and_save_by_channel_prefill)(key_data,
                                                                key_in_offset,
                                                                KEY_IN_STRIDE,
                                                                key_cache_data,
                                                                key_out_offset,
                                                                PAGED_ATTENTION_BLOCK_SIZE,
                                                                sglid,
                                                                part_idx);
            }
            // Value per token
            if (part_idx == 0) {
                unroll_for (uint token_num = 0; token_num < PAGED_ATTENTION_BLOCK_SIZE; token_num++) {
                    INPUT0_TYPE input_data[V_HEAD_SIZE / SUBGROUP_SIZE];
                    FUNC_CALL(quantize_and_save_per_token)(value_data, value_in_offset, value_cache_data, value_out_offset, 1,
                        comp_v_offset, token_start_pos_val + token_num, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_data[0]);
                    value_in_offset += VAL_IN_STRIDE;
                    value_out_offset += phys_v_head_size;
                }
            }
            #endif
        #else // !(defined(IS_KV_COMPRESSED) && defined(IS_KEY_BY_CHANNEL))
            unroll_for (uint token_num = 0; token_num < PAGED_ATTENTION_BLOCK_SIZE; token_num++) {
            #if !IS_KV_COMPRESSED
            {
                uint head_idx_index = 0;

                #define READ_BLOCK_SIZE 8
                for (; head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_BLOCK_SIZE, ptr, offset);
                    #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_BLOCK_SIZE)

                    DATA_VEC input_data = BLOCK_READ(key_data, key_in_offset + head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint key_offset = key_out_offset + (head_idx_index + sglid + SUBGROUP_SIZE * i) * PAGED_ATTENTION_BLOCK_SIZE;
                        key_cache_data[key_offset] = input_data[i];
                    }
                }

                #define READ_BLOCK_SIZE 4
                for (; head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_BLOCK_SIZE, ptr, offset);
                    #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_BLOCK_SIZE)

                    DATA_VEC input_data = BLOCK_READ(key_data, key_in_offset + head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint key_offset = key_out_offset + (head_idx_index + sglid + SUBGROUP_SIZE * i) * PAGED_ATTENTION_BLOCK_SIZE;
                        key_cache_data[key_offset] = input_data[i];
                    }
                }

                #define READ_BLOCK_SIZE 2
                for (; head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_BLOCK_SIZE, ptr, offset);
                    #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_BLOCK_SIZE)

                    DATA_VEC input_data = BLOCK_READ(key_data, key_in_offset + head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint key_offset = key_out_offset + (head_idx_index + sglid + SUBGROUP_SIZE * i) * PAGED_ATTENTION_BLOCK_SIZE;
                        key_cache_data[key_offset] = input_data[i];
                    }
                }

                #define READ_BLOCK_SIZE 1
                for (; head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_BLOCK_SIZE, ptr, offset);
                    #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_BLOCK_SIZE)

                    DATA_VEC input_data = BLOCK_READ(key_data, key_in_offset + head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint key_offset = key_out_offset + (head_idx_index + sglid + SUBGROUP_SIZE * i) * PAGED_ATTENTION_BLOCK_SIZE;
                        key_cache_data[key_offset] = input_data;
                    }
                }
            }
            {

                uint v_head_idx_index = 0;

                #define READ_BLOCK_SIZE 8
                for (; v_head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= V_HEAD_SIZE; v_head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_BLOCK_SIZE, ptr, offset);
                    #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_BLOCK_SIZE)

                    DATA_VEC input_data = BLOCK_READ(value_data, value_in_offset + v_head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint value_offset = value_out_offset + v_head_idx_index + sglid + SUBGROUP_SIZE * i;
                        value_cache_data[value_offset] = input_data[i];
                    }
                }

                #define READ_BLOCK_SIZE 4
                for (; v_head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= V_HEAD_SIZE; v_head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_BLOCK_SIZE, ptr, offset);
                    #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_BLOCK_SIZE)

                    DATA_VEC input_data = BLOCK_READ(value_data, value_in_offset + v_head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint value_offset = value_out_offset + v_head_idx_index + sglid + SUBGROUP_SIZE * i;
                        value_cache_data[value_offset] = input_data[i];
                    }
                }

                #define READ_BLOCK_SIZE 2
                for (; v_head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= V_HEAD_SIZE; v_head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_BLOCK_SIZE, ptr, offset);
                    #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_BLOCK_SIZE)

                    DATA_VEC input_data = BLOCK_READ(value_data, value_in_offset + v_head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint value_offset = value_out_offset + v_head_idx_index + sglid + SUBGROUP_SIZE * i;
                        value_cache_data[value_offset] = input_data[i];
                    }
                }


                #define READ_BLOCK_SIZE 1
                for (; v_head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= V_HEAD_SIZE; v_head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_BLOCK_SIZE, ptr, offset);
                    #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_BLOCK_SIZE)

                    DATA_VEC input_data = BLOCK_READ(value_data, value_in_offset + v_head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint value_offset = value_out_offset + v_head_idx_index + sglid + SUBGROUP_SIZE * i;
                        value_cache_data[value_offset] = input_data;
                    }
                }
            }
            #else // IS_KV_COMPRESSED
            {
                // Key per token
                INPUT0_TYPE input_k_data[K_HEAD_SIZE / SUBGROUP_SIZE];
                FUNC_CALL(quantize_and_save_per_token)(key_data, key_in_offset, key_cache_data, key_out_offset, PAGED_ATTENTION_BLOCK_SIZE,
                    comp_k_offset, token_num, sglid, K_HEAD_SIZE / SUBGROUP_SIZE, &input_k_data[0]);

                // Value per token
                INPUT0_TYPE input_v_data[V_HEAD_SIZE / SUBGROUP_SIZE];
#if IS_INT4_COMPRESSED
                const uint cur_comp_v = value_out_offset + phys_v_head_size;
                FUNC_CALL(quantize_and_save_per_token)(value_data, value_in_offset, value_cache_data, value_out_offset, 1,
                    cur_comp_v, token_num, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_v_data[0]);
#else
                FUNC_CALL(quantize_and_save_per_token)(value_data, value_in_offset, value_cache_data, value_out_offset, 1,
                    comp_v_offset, token_num, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_v_data[0]);
#endif
            }
            #endif // IS_KV_COMPRESSED
                key_in_offset += KEY_IN_STRIDE;
                key_out_offset += 1;
                value_in_offset += VAL_IN_STRIDE;
#if IS_INT4_COMPRESSED
                value_out_offset += phys_adjusted_v_head_size;
#else
                value_out_offset += phys_v_head_size;
#endif
            }
        #endif // !(defined(IS_KV_COMPRESSED) && defined(IS_KEY_BY_CHANNEL))
        } else {
        #if defined(IS_KV_COMPRESSED) && defined(IS_KEY_BY_CHANNEL)
            #if IS_INT4_COMPRESSED
            // INT4 BY_CHANNEL: use by-channel requantize (same as INT8 BY_CHANNEL path)
            {
                if (token_start_pos_key != 0) {
                    FUNC_CALL(quantize_and_save_by_channel_block_with_requantize_int4)(key_data,
                                                                                key_in_offset,
                                                                                KEY_IN_STRIDE,
                                                                                key_cache_data,
                                                                                block_k_base_offset,
                                                                                k_hidden_stride,
                                                                                token_start_pos_key,
                                                                                tokens_num,
                                                                                sglid,
                                                                                part_idx);
                } else {
                    FUNC_CALL(quantize_and_save_by_channel_prefill)(key_data,
                                                                    key_in_offset,
                                                                    KEY_IN_STRIDE,
                                                                    key_cache_data,
                                                                    key_out_offset,
                                                                    tokens_num,
                                                                    sglid,
                                                                    part_idx);
                }
            }

            // value processing per token (disjoint 4-byte-aligned rows per token, partitioned across part_idx)
            for (uint token_num = part_idx; token_num < tokens_num; token_num += NUM_K_HEAD_SIZE_PARTITIONS) {
                INPUT0_TYPE input_data[V_HEAD_SIZE / SUBGROUP_SIZE];
                const uint cur_val_in = value_in_offset + token_num * VAL_IN_STRIDE;
                const uint cur_val_out = value_out_offset + token_num * phys_adjusted_v_head_size;
                const uint comp_v = cur_val_out + phys_v_head_size;
                FUNC_CALL(quantize_and_save_per_token)(value_data, cur_val_in, value_cache_data, cur_val_out, 1,
                    comp_v, token_start_pos_val + token_num, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_data[0]);
            }
            #else
            // key processing by channel
            if (token_start_pos_key != 0) {
                // mixed mode => need requantize with prev tokens
                FUNC_CALL(quantize_and_save_by_channel_block_with_requantize)(key_data,
                                                                            key_in_offset,
                                                                            KEY_IN_STRIDE,
                                                                            key_cache_data,
                                                                            block_k_base_offset,
                                                                            k_hidden_stride,
                                                                            token_start_pos_key,
                                                                            tokens_num,
                                                                            sglid,
                                                                            part_idx);
            } else {
                FUNC_CALL(quantize_and_save_by_channel_prefill)(key_data,
                                                                key_in_offset,
                                                                KEY_IN_STRIDE,
                                                                key_cache_data,
                                                                key_out_offset,
                                                                tokens_num,
                                                                sglid,
                                                                part_idx);
            }

            // value processing per token
            if (part_idx == 0) {
                for (uint token_num = 0; token_num < tokens_num; token_num++) {
                    INPUT0_TYPE input_data[V_HEAD_SIZE / SUBGROUP_SIZE];
                    FUNC_CALL(quantize_and_save_per_token)(value_data, value_in_offset, value_cache_data, value_out_offset, 1,
                        comp_v_offset, token_start_pos_val + token_num, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_data[0]);
                    value_in_offset += VAL_IN_STRIDE;
                    value_out_offset += phys_v_head_size;
                }
            }
            #endif
        #else // defined(IS_KV_COMPRESSED) && defined(IS_KEY_BY_CHANNEL)
            for (uint token_num = 0; token_num < tokens_num; token_num++) {
                uint head_idx_index = 0;

            #if !IS_KV_COMPRESSED
                #define READ_BLOCK_SIZE 1
                #define BLOCK_READ(ptr, offset) BLOCK_READN(INPUT0_TYPE, READ_BLOCK_SIZE, ptr, offset);
                #define DATA_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, READ_BLOCK_SIZE)
                for (uint head_idx_index = 0; head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= K_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    DATA_VEC input_data = BLOCK_READ(key_data, key_in_offset + head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint key_offset = key_out_offset + (head_idx_index + sglid + SUBGROUP_SIZE * i) * PAGED_ATTENTION_BLOCK_SIZE;
                        key_cache_data[key_offset] = input_data;
                    }
                }

                for (uint head_idx_index = 0; head_idx_index + (READ_BLOCK_SIZE * SUBGROUP_SIZE) <= V_HEAD_SIZE; head_idx_index += SUBGROUP_SIZE * READ_BLOCK_SIZE) {
                    DATA_VEC input_data = BLOCK_READ(value_data, value_in_offset + head_idx_index);

                    unroll_for (uint i = 0; i < READ_BLOCK_SIZE; i++) {
                        uint value_offset = value_out_offset + head_idx_index + sglid + SUBGROUP_SIZE * i;
                        value_cache_data[value_offset] = input_data;
                    }
                }

            #else // IS_KV_COMPRESSED
                {
                    // key processing
                    INPUT0_TYPE input_k_data[K_HEAD_SIZE / SUBGROUP_SIZE];
                    FUNC_CALL(quantize_and_save_per_token)(key_data, key_in_offset, key_cache_data, key_out_offset, PAGED_ATTENTION_BLOCK_SIZE,
                        comp_k_offset, token_start_pos_key + token_num, sglid, K_HEAD_SIZE / SUBGROUP_SIZE, &input_k_data[0]);

                    // value processing
                    INPUT0_TYPE input_v_data[V_HEAD_SIZE / SUBGROUP_SIZE];
#if IS_INT4_COMPRESSED
                    const uint cur_comp_v = value_out_offset + phys_v_head_size;
                    FUNC_CALL(quantize_and_save_per_token)(value_data, value_in_offset, value_cache_data, value_out_offset, 1,
                        cur_comp_v, token_start_pos_val + token_num, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_v_data[0]);
#else
                    FUNC_CALL(quantize_and_save_per_token)(value_data, value_in_offset, value_cache_data, value_out_offset, 1,
                        comp_v_offset, token_start_pos_val + token_num, sglid, V_HEAD_SIZE / SUBGROUP_SIZE, &input_v_data[0]);
#endif
                }
            #endif // IS_KV_COMPRESSED
                key_in_offset += KEY_IN_STRIDE;
                key_out_offset += 1;
                value_in_offset += VAL_IN_STRIDE;
#if IS_INT4_COMPRESSED
                value_out_offset += phys_adjusted_v_head_size;
#else
                value_out_offset += phys_v_head_size;
#endif
            }
        #endif // defined(IS_KV_COMPRESSED) && defined(IS_KEY_BY_CHANNEL)
        }
    }
}
