// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

#if HAS_FUSED_ACTIVATION
#    define APPLY_POST_OP(val) ACTIVATION_FUNC_POST_OP((val), NL_M_POST_OP, NL_N_POST_OP)
#else
#    define APPLY_POST_OP(val) (val)
#endif

#define APPLY_POST_OP4(v4) \
    ((float4)(APPLY_POST_OP((v4).x), APPLY_POST_OP((v4).y), APPLY_POST_OP((v4).z), APPLY_POST_OP((v4).w)))
#define TO_OUTPUT_VEC4(v4)                                                               \
    ((MAKE_VECTOR_TYPE(OUTPUT_TYPE, 4))(TO_OUTPUT_TYPE((v4).x),                          \
                                        TO_OUTPUT_TYPE((v4).y),                          \
                                        TO_OUTPUT_TYPE((v4).z),                          \
                                        TO_OUTPUT_TYPE((v4).w)))

inline void FUNC(conv1d_write_state4)(__global INPUT1_TYPE* dst_block,
                                      int h,
                                      int state_hidden_stride,
                                      int state_kernel_stride,
                                      const float4* st4) {
#if KERNEL_SIZE == 4
    if (state_kernel_stride == 1) {
        vstore4((MAKE_VECTOR_TYPE(INPUT1_TYPE, 4))(TO_INPUT1_TYPE(st4[0].x),
                                                   TO_INPUT1_TYPE(st4[1].x),
                                                   TO_INPUT1_TYPE(st4[2].x),
                                                   TO_INPUT1_TYPE(st4[3].x)),
                0,
                dst_block + (h + 0) * state_hidden_stride);
        vstore4((MAKE_VECTOR_TYPE(INPUT1_TYPE, 4))(TO_INPUT1_TYPE(st4[0].y),
                                                   TO_INPUT1_TYPE(st4[1].y),
                                                   TO_INPUT1_TYPE(st4[2].y),
                                                   TO_INPUT1_TYPE(st4[3].y)),
                0,
                dst_block + (h + 1) * state_hidden_stride);
        vstore4((MAKE_VECTOR_TYPE(INPUT1_TYPE, 4))(TO_INPUT1_TYPE(st4[0].z),
                                                   TO_INPUT1_TYPE(st4[1].z),
                                                   TO_INPUT1_TYPE(st4[2].z),
                                                   TO_INPUT1_TYPE(st4[3].z)),
                0,
                dst_block + (h + 2) * state_hidden_stride);
        vstore4((MAKE_VECTOR_TYPE(INPUT1_TYPE, 4))(TO_INPUT1_TYPE(st4[0].w),
                                                   TO_INPUT1_TYPE(st4[1].w),
                                                   TO_INPUT1_TYPE(st4[2].w),
                                                   TO_INPUT1_TYPE(st4[3].w)),
                0,
                dst_block + (h + 3) * state_hidden_stride);
        return;
    }
#endif
#pragma unroll
    for (int k = 0; k < KERNEL_SIZE; k++) {
        dst_block[(h + 0) * state_hidden_stride + k * state_kernel_stride] = TO_INPUT1_TYPE(st4[k].x);
        dst_block[(h + 1) * state_hidden_stride + k * state_kernel_stride] = TO_INPUT1_TYPE(st4[k].y);
        dst_block[(h + 2) * state_hidden_stride + k * state_kernel_stride] = TO_INPUT1_TYPE(st4[k].z);
        dst_block[(h + 3) * state_hidden_stride + k * state_kernel_stride] = TO_INPUT1_TYPE(st4[k].w);
    }
}

// Token-parallel variant of paged_causal_conv1d_ref.
// Each work-item handles one hidden channel (or 4 contiguous channels when vec_channels == 4) over
// a range of tokens_per_item flattened tokens and rebuilds its convolution window from the input,
// so the sequential chain is bounded by the range instead of the whole sequence.
// The work-item that owns the first token of a sequence (head item) also covers its first
// KERNEL_SIZE - 1 tokens and is the only one that reads the cached state (slot 0) or writes state
// slots. Slot 0 may alias a write slot (e.g. block_indices = {row, row}), so all state accesses of
// a sequence stay ordered within one work-item, as in the reference kernel.
KERNEL(paged_causal_conv1d_opt)
(__global INPUT0_TYPE* input_embeds,
 __global INPUT1_TYPE* conv_state_table,
 __global INPUT2_TYPE* conv_weight,
 __global INPUT3_TYPE* conv_bias,
 __global INPUT4_TYPE* subsequence_begins,
 __global INPUT5_TYPE* block_indices,
 __global INPUT6_TYPE* block_indices_begins,
 __global INPUT7_TYPE* past_lens,
 __global INPUT8_TYPE* cache_interval,
 __global OUTPUT_TYPE* output_embeds,
 int seq_count,
 int hidden_size,
 int input_token_stride,
 int input_hidden_stride,
 int state_block_stride,
 int state_hidden_stride,
 int state_kernel_stride,
 int weight_hidden_stride,
 int weight_kernel_stride,
 int bias_hidden_stride,
 int output_token_stride,
 int output_hidden_stride,
 int num_blocks,
 int token_count,
 int tokens_per_item,
 int input_offset,
 int state_offset,
 int weight_offset,
 int bias_offset,
 int subsequence_offset,
 int block_indices_offset,
 int block_begins_offset,
 int past_lens_offset,
 int cache_interval_offset,
 int output_offset,
 int scalar_meta_mask,
 int seq0_token_begin,
 int seq0_token_end,
 int seq0_blk_begin,
 int seq0_blk_span,
 int seq0_past_len,
 int seq0_interval,
 int seq0_read_blk,
 int seq0_write_blk,
 int vec_channels) {
    input_embeds += input_offset;
    conv_state_table += state_offset;
    conv_weight += weight_offset;
    conv_bias += bias_offset;
    subsequence_begins += subsequence_offset;
    block_indices += block_indices_offset;
    block_indices_begins += block_begins_offset;
    past_lens += past_lens_offset;
    cache_interval += cache_interval_offset;
    output_embeds += output_offset;

    const int chunk = (int)get_global_id(0);
    const int chunk_begin = chunk * tokens_per_item;
    if (chunk_begin >= token_count || seq_count <= 0)
        return;

    // 4-channel vectorized prefill path (enabled when input/output/bias hidden strides == 1).
    if (vec_channels == 4) {
        const int h = (int)get_global_id(1) * 4;
        if (h + 3 >= hidden_size)
            return;

        float4 weight4[KERNEL_SIZE];
#if KERNEL_SIZE == 4
        if (weight_kernel_stride == 1) {
            const float4 wc0 = convert_float4(vload4(0, conv_weight + (h + 0) * weight_hidden_stride));
            const float4 wc1 = convert_float4(vload4(0, conv_weight + (h + 1) * weight_hidden_stride));
            const float4 wc2 = convert_float4(vload4(0, conv_weight + (h + 2) * weight_hidden_stride));
            const float4 wc3 = convert_float4(vload4(0, conv_weight + (h + 3) * weight_hidden_stride));
            weight4[0] = (float4)(wc0.x, wc1.x, wc2.x, wc3.x);
            weight4[1] = (float4)(wc0.y, wc1.y, wc2.y, wc3.y);
            weight4[2] = (float4)(wc0.z, wc1.z, wc2.z, wc3.z);
            weight4[3] = (float4)(wc0.w, wc1.w, wc2.w, wc3.w);
        } else
#endif
        {
#pragma unroll
            for (int k = 0; k < KERNEL_SIZE; k++) {
                weight4[k] = (float4)(convert_float(conv_weight[(h + 0) * weight_hidden_stride + k * weight_kernel_stride]),
                                      convert_float(conv_weight[(h + 1) * weight_hidden_stride + k * weight_kernel_stride]),
                                      convert_float(conv_weight[(h + 2) * weight_hidden_stride + k * weight_kernel_stride]),
                                      convert_float(conv_weight[(h + 3) * weight_hidden_stride + k * weight_kernel_stride]));
            }
        }

        float4 bias4 = (float4)(0.0f);
#if HAS_BIAS
        bias4 = convert_float4(vload4(0, conv_bias + h));
#endif

        const int chunk_end = min(chunk_begin + tokens_per_item, token_count);
        int first_seq = 0;
        if (seq_count > 1) {
            int last_seq = seq_count - 1;
            while (first_seq < last_seq) {
                const int mid = (first_seq + last_seq + 1) >> 1;
                if (subsequence_begins[mid] <= chunk_begin)
                    first_seq = mid;
                else
                    last_seq = mid - 1;
            }
        }

        for (int seq = first_seq; seq < seq_count; seq++) {
            const int seq0_mask = (seq == 0) ? scalar_meta_mask : 0;
            const int token_begin = (seq0_mask & 1) ? seq0_token_begin : subsequence_begins[seq];
            if (token_begin >= chunk_end)
                break;

            const int token_end = (seq0_mask & 1) ? seq0_token_end : subsequence_begins[seq + 1];
            if (token_begin < 0 || token_end <= token_begin)
                continue;

            const int seq_tokens = token_end - token_begin;
            const bool is_head = token_begin >= chunk_begin;
            const int range_end = min(chunk_end, token_end) - token_begin;
            const int lt_begin = is_head ? 0 : max(chunk_begin - token_begin, KERNEL_SIZE - 1);
            const int lt_end = is_head ? max(range_end, min(KERNEL_SIZE - 1, seq_tokens)) : range_end;
            if (lt_begin >= lt_end)
                continue;

            const int blk_begin = (seq0_mask & 2) ? seq0_blk_begin : block_indices_begins[seq];
            const int block_span = (seq0_mask & 2) ? seq0_blk_span : (block_indices_begins[seq + 1] - blk_begin);
            const int read_physical_block = (seq0_mask & 4) ? seq0_read_blk : ((block_span > 1) ? block_indices[blk_begin] : -1);
            if (read_physical_block < 0 || read_physical_block >= num_blocks) {
                const MAKE_VECTOR_TYPE(OUTPUT_TYPE, 4) zero_out4 =
                    (MAKE_VECTOR_TYPE(OUTPUT_TYPE, 4))(TO_OUTPUT_TYPE(APPLY_POST_OP(0.0f)));
                for (int lt = lt_begin; lt < lt_end; lt++) {
                    vstore4(zero_out4, 0, output_embeds + (long)(token_begin + lt) * output_token_stride + h);
                }
                continue;
            }

            const int seq_interval = (seq0_mask & 16) ? seq0_interval : cache_interval[seq];
            const int seq_past_len = (seq0_mask & 8) ? seq0_past_len : past_lens[seq];
            const int prev_nums = (seq_interval > 0) ? (seq_past_len % seq_interval) : 0;

            float4 state4[KERNEL_SIZE];
            state4[0] = (float4)(0.0f);
            if (is_head) {
                const __global INPUT1_TYPE* rd_blk_ptr = conv_state_table + (long)read_physical_block * state_block_stride;
#if KERNEL_SIZE == 4
                if (state_kernel_stride == 1) {
                    const float4 sc0 = convert_float4(vload4(0, rd_blk_ptr + (h + 0) * state_hidden_stride));
                    const float4 sc1 = convert_float4(vload4(0, rd_blk_ptr + (h + 1) * state_hidden_stride));
                    const float4 sc2 = convert_float4(vload4(0, rd_blk_ptr + (h + 2) * state_hidden_stride));
                    const float4 sc3 = convert_float4(vload4(0, rd_blk_ptr + (h + 3) * state_hidden_stride));
                    state4[1] = (float4)(sc0.y, sc1.y, sc2.y, sc3.y);
                    state4[2] = (float4)(sc0.z, sc1.z, sc2.z, sc3.z);
                    state4[3] = (float4)(sc0.w, sc1.w, sc2.w, sc3.w);
                } else
#endif
                {
#pragma unroll
                    for (int k = 1; k < KERNEL_SIZE; k++) {
                        state4[k] = (float4)(convert_float(rd_blk_ptr[(h + 0) * state_hidden_stride + k * state_kernel_stride]),
                                             convert_float(rd_blk_ptr[(h + 1) * state_hidden_stride + k * state_kernel_stride]),
                                             convert_float(rd_blk_ptr[(h + 2) * state_hidden_stride + k * state_kernel_stride]),
                                             convert_float(rd_blk_ptr[(h + 3) * state_hidden_stride + k * state_kernel_stride]));
                    }
                }
            } else {
#pragma unroll
                for (int k = 1; k < KERNEL_SIZE; k++) {
                    state4[k] = convert_float4(
                        vload4(0, input_embeds + (long)(token_begin + lt_begin - KERNEL_SIZE + k) * input_token_stride + h));
                }
            }

            for (int lt = lt_begin; lt < lt_end; lt++) {
                const int token_idx = token_begin + lt;

#pragma unroll
                for (int k = 0; k + 1 < KERNEL_SIZE; k++) {
                    state4[k] = state4[k + 1];
                }
                state4[KERNEL_SIZE - 1] = convert_float4(vload4(0, input_embeds + (long)token_idx * input_token_stride + h));

                float4 sum4 = bias4;
#pragma unroll
                for (int k = 0; k < KERNEL_SIZE; k++) {
                    sum4 = fma(state4[k], weight4[k], sum4);
                }
                vstore4(TO_OUTPUT_VEC4(APPLY_POST_OP4(sum4)), 0, output_embeds + (long)token_idx * output_token_stride + h);

                if (is_head) {
                    const int cached_tokens = prev_nums + (lt + 1);
                    const int interval_hit = (seq_interval > 0) && ((cached_tokens % seq_interval) == 0);
                    if (interval_hit || lt == seq_tokens - 1) {
                        const int slot = (seq_interval > 0) ? (1 + (cached_tokens - 1) / seq_interval) : 1;
                        if (slot >= 1 && slot < block_span) {
                            const int physical_block =
                                ((seq0_mask & 4) != 0 && slot == 1) ? seq0_write_blk : block_indices[blk_begin + slot];
                            if (physical_block >= 0 && physical_block < num_blocks) {
                                FUNC_CALL(conv1d_write_state4)(conv_state_table + (long)physical_block * state_block_stride,
                                                               h,
                                                               state_hidden_stride,
                                                               state_kernel_stride,
                                                               state4);
                            }
                        }
                    }
                }
            }

            if (is_head && lt_end < seq_tokens) {
                const int last = seq_tokens - 1;
                int lt_event = last;
                if (seq_interval > 0) {
                    int first_hit = seq_interval - prev_nums - 1;
                    if (first_hit < lt_end) {
                        first_hit += ((lt_end - first_hit + seq_interval - 1) / seq_interval) * seq_interval;
                    }
                    lt_event = min(first_hit, last);
                }

                for (;;) {
                    const int cached_tokens = prev_nums + (lt_event + 1);
                    const int slot = (seq_interval > 0) ? (1 + (cached_tokens - 1) / seq_interval) : 1;
                    if (slot >= 1 && slot < block_span) {
                        const int physical_block =
                            ((seq0_mask & 4) != 0 && slot == 1) ? seq0_write_blk : block_indices[blk_begin + slot];
                        if (physical_block >= 0 && physical_block < num_blocks) {
                            const int window_begin = token_begin + lt_event - KERNEL_SIZE + 1;
                            float4 win4[KERNEL_SIZE];
#pragma unroll
                            for (int k = 0; k < KERNEL_SIZE; k++) {
                                win4[k] =
                                    convert_float4(vload4(0, input_embeds + (long)(window_begin + k) * input_token_stride + h));
                            }
                            FUNC_CALL(conv1d_write_state4)(conv_state_table + (long)physical_block * state_block_stride,
                                                           h,
                                                           state_hidden_stride,
                                                           state_kernel_stride,
                                                           win4);
                        }
                    }
                    if (lt_event >= last)
                        break;
                    lt_event = min(lt_event + seq_interval, last);
                }
            }
        }
        return;
    }

    const int h = (int)get_global_id(1);
    if (h >= hidden_size)
        return;

    const int w_base = h * weight_hidden_stride;
    float weight[KERNEL_SIZE];
#if KERNEL_SIZE == 4
    if (weight_kernel_stride == 1) {
        const float4 w_vec = convert_float4(vload4(0, conv_weight + w_base));
        weight[0] = w_vec.x;
        weight[1] = w_vec.y;
        weight[2] = w_vec.z;
        weight[3] = w_vec.w;
    } else
#endif
    {
#pragma unroll
        for (int k = 0; k < KERNEL_SIZE; k++) {
            weight[k] = convert_float(conv_weight[w_base + k * weight_kernel_stride]);
        }
    }

    float bias_val = 0.0f;
#if HAS_BIAS
    bias_val = convert_float(conv_bias[h * bias_hidden_stride]);
#endif

    const int in_h = h * input_hidden_stride;
    const int out_h = h * output_hidden_stride;

    // Single-sequence T=1 decode fast path: zero binary search, per-buffer scalar bypass or usm_device read.
    if (seq_count == 1 && token_count == 1) {
        const int t_beg = (scalar_meta_mask & 1) ? seq0_token_begin : subsequence_begins[0];
        const int t_end = (scalar_meta_mask & 1) ? seq0_token_end : subsequence_begins[1];
        if (t_beg == 0 && t_end == 1) {
            const int blk_beg = (scalar_meta_mask & 2) ? seq0_blk_begin : block_indices_begins[0];
            const int blk_span = (scalar_meta_mask & 2) ? seq0_blk_span : (block_indices_begins[1] - blk_beg);
            const int rd_blk = (scalar_meta_mask & 4) ? seq0_read_blk : ((blk_span > 1) ? block_indices[blk_beg] : -1);
            if (rd_blk < 0 || rd_blk >= num_blocks) {
                output_embeds[out_h] = TO_OUTPUT_TYPE(APPLY_POST_OP(0.0f));
                return;
            }

            float state[KERNEL_SIZE];
            const int read_state_base = rd_blk * state_block_stride + h * state_hidden_stride;
#if KERNEL_SIZE == 4
            if (state_kernel_stride == 1) {
                const float4 s_in = convert_float4(vload4(0, conv_state_table + read_state_base));
                state[0] = s_in.y;
                state[1] = s_in.z;
                state[2] = s_in.w;
            } else
#endif
            {
#pragma unroll
                for (int k = 0; k + 1 < KERNEL_SIZE; k++) {
                    state[k] = convert_float(conv_state_table[read_state_base + (k + 1) * state_kernel_stride]);
                }
            }
            state[KERNEL_SIZE - 1] = convert_float(input_embeds[in_h]);

            float sum = bias_val;
#pragma unroll
            for (int k = 0; k < KERNEL_SIZE; k++) {
                sum = fma(state[k], weight[k], sum);
            }
            output_embeds[out_h] = TO_OUTPUT_TYPE(APPLY_POST_OP(sum));

            if (blk_span > 1) {
                const int wr_blk = (scalar_meta_mask & 4) ? seq0_write_blk : block_indices[blk_beg + 1];
                if (wr_blk >= 0 && wr_blk < num_blocks) {
                    const int write_state_base = wr_blk * state_block_stride + h * state_hidden_stride;
#if KERNEL_SIZE == 4
                    if (state_kernel_stride == 1) {
                        vstore4((MAKE_VECTOR_TYPE(INPUT1_TYPE, 4))(TO_INPUT1_TYPE(state[0]),
                                                                   TO_INPUT1_TYPE(state[1]),
                                                                   TO_INPUT1_TYPE(state[2]),
                                                                   TO_INPUT1_TYPE(state[3])),
                                0,
                                conv_state_table + write_state_base);
                    } else
#endif
                    {
#pragma unroll
                        for (int k = 0; k < KERNEL_SIZE; k++) {
                            conv_state_table[write_state_base + k * state_kernel_stride] = TO_INPUT1_TYPE(state[k]);
                        }
                    }
                }
            }
            return;
        }
    }

    const int chunk_end = min(chunk_begin + tokens_per_item, token_count);

    // Last sequence that starts at or before chunk_begin (sequence 0 if none does).
    int first_seq = 0;
    if (seq_count > 1) {
        int last_seq = seq_count - 1;
        while (first_seq < last_seq) {
            const int mid = (first_seq + last_seq + 1) >> 1;
            if (subsequence_begins[mid] <= chunk_begin)
                first_seq = mid;
            else
                last_seq = mid - 1;
        }
    }

    for (int seq = first_seq; seq < seq_count; seq++) {
        const int seq0_mask = (seq == 0) ? scalar_meta_mask : 0;
        const int token_begin = (seq0_mask & 1) ? seq0_token_begin : subsequence_begins[seq];
        if (token_begin >= chunk_end)
            break;

        const int token_end = (seq0_mask & 1) ? seq0_token_end : subsequence_begins[seq + 1];
        if (token_begin < 0 || token_end <= token_begin)
            continue;

        const int seq_tokens = token_end - token_begin;
        const bool is_head = token_begin >= chunk_begin;
        const int range_end = min(chunk_end, token_end) - token_begin;
        const int lt_begin = is_head ? 0 : max(chunk_begin - token_begin, KERNEL_SIZE - 1);
        const int lt_end = is_head ? max(range_end, min(KERNEL_SIZE - 1, seq_tokens)) : range_end;
        if (lt_begin >= lt_end)
            continue;

        const int blk_begin = (seq0_mask & 2) ? seq0_blk_begin : block_indices_begins[seq];
        const int block_span = (seq0_mask & 2) ? seq0_blk_span : (block_indices_begins[seq + 1] - blk_begin);
        const int read_physical_block = (seq0_mask & 4) ? seq0_read_blk : ((block_span > 1) ? block_indices[blk_begin] : -1);
        if (read_physical_block < 0 || read_physical_block >= num_blocks) {
            const OUTPUT_TYPE zero_out = TO_OUTPUT_TYPE(APPLY_POST_OP(0.0f));
            for (int lt = lt_begin; lt < lt_end; lt++) {
                output_embeds[(token_begin + lt) * output_token_stride + out_h] = zero_out;
            }
            continue;
        }

        const int seq_interval = (seq0_mask & 16) ? seq0_interval : cache_interval[seq];
        const int seq_past_len = (seq0_mask & 8) ? seq0_past_len : past_lens[seq];
        const int prev_nums = (seq_interval > 0) ? (seq_past_len % seq_interval) : 0;

        // state[0] is shifted out before its first use.
        float state[KERNEL_SIZE];
        state[0] = 0.0f;
        if (is_head) {
            const int read_state_base = read_physical_block * state_block_stride + h * state_hidden_stride;
#if KERNEL_SIZE == 4
            if (state_kernel_stride == 1) {
                const float4 s_in = convert_float4(vload4(0, conv_state_table + read_state_base));
                state[1] = s_in.y;
                state[2] = s_in.z;
                state[3] = s_in.w;
            } else
#endif
            {
#pragma unroll
                for (int k = 1; k < KERNEL_SIZE; k++) {
                    state[k] = convert_float(conv_state_table[read_state_base + k * state_kernel_stride]);
                }
            }
        } else {
#pragma unroll
            for (int k = 1; k < KERNEL_SIZE; k++) {
                state[k] = convert_float(input_embeds[(token_begin + lt_begin - KERNEL_SIZE + k) * input_token_stride + in_h]);
            }
        }

        for (int lt = lt_begin; lt < lt_end; lt++) {
            const int token_idx = token_begin + lt;

#pragma unroll
            for (int k = 0; k + 1 < KERNEL_SIZE; k++) {
                state[k] = state[k + 1];
            }
            state[KERNEL_SIZE - 1] = convert_float(input_embeds[token_idx * input_token_stride + in_h]);

            float sum = bias_val;
#pragma unroll
            for (int k = 0; k < KERNEL_SIZE; k++) {
                sum = fma(state[k], weight[k], sum);
            }
            output_embeds[token_idx * output_token_stride + out_h] = TO_OUTPUT_TYPE(APPLY_POST_OP(sum));

            if (is_head) {
                const int cached_tokens = prev_nums + (lt + 1);
                const int interval_hit = (seq_interval > 0) && ((cached_tokens % seq_interval) == 0);
                if (interval_hit || lt == seq_tokens - 1) {
                    const int slot = (seq_interval > 0) ? (1 + (cached_tokens - 1) / seq_interval) : 1;
                    if (slot >= 1 && slot < block_span) {
                        const int physical_block = ((seq0_mask & 4) != 0 && slot == 1) ? seq0_write_blk : block_indices[blk_begin + slot];
                        if (physical_block >= 0 && physical_block < num_blocks) {
                            const int state_base = physical_block * state_block_stride + h * state_hidden_stride;
#if KERNEL_SIZE == 4
                            if (state_kernel_stride == 1) {
                                vstore4((MAKE_VECTOR_TYPE(INPUT1_TYPE, 4))(TO_INPUT1_TYPE(state[0]),
                                                                           TO_INPUT1_TYPE(state[1]),
                                                                           TO_INPUT1_TYPE(state[2]),
                                                                           TO_INPUT1_TYPE(state[3])),
                                        0,
                                        conv_state_table + state_base);
                            } else
#endif
                            {
#pragma unroll
                                for (int k = 0; k < KERNEL_SIZE; k++) {
                                    conv_state_table[state_base + k * state_kernel_stride] = TO_INPUT1_TYPE(state[k]);
                                }
                            }
                        }
                    }
                }
            }
        }

        // State checkpoints after the head range. Here lt_end >= KERNEL_SIZE - 1, so every
        // checkpoint window lies entirely in the input.
        if (is_head && lt_end < seq_tokens) {
            const int last = seq_tokens - 1;
            int lt_event = last;
            if (seq_interval > 0) {
                int first_hit = seq_interval - prev_nums - 1;
                if (first_hit < lt_end) {
                    first_hit += ((lt_end - first_hit + seq_interval - 1) / seq_interval) * seq_interval;
                }
                lt_event = min(first_hit, last);
            }

            for (;;) {
                const int cached_tokens = prev_nums + (lt_event + 1);
                const int slot = (seq_interval > 0) ? (1 + (cached_tokens - 1) / seq_interval) : 1;
                if (slot >= 1 && slot < block_span) {
                    const int physical_block = ((seq0_mask & 4) != 0 && slot == 1) ? seq0_write_blk : block_indices[blk_begin + slot];
                    if (physical_block >= 0 && physical_block < num_blocks) {
                        const int state_base = physical_block * state_block_stride + h * state_hidden_stride;
                        const int window_begin = token_begin + lt_event - KERNEL_SIZE + 1;
#if KERNEL_SIZE == 4
                        if (state_kernel_stride == 1) {
                            const float v0 = convert_float(input_embeds[(window_begin + 0) * input_token_stride + in_h]);
                            const float v1 = convert_float(input_embeds[(window_begin + 1) * input_token_stride + in_h]);
                            const float v2 = convert_float(input_embeds[(window_begin + 2) * input_token_stride + in_h]);
                            const float v3 = convert_float(input_embeds[(window_begin + 3) * input_token_stride + in_h]);
                            vstore4((MAKE_VECTOR_TYPE(INPUT1_TYPE, 4))(TO_INPUT1_TYPE(v0),
                                                                       TO_INPUT1_TYPE(v1),
                                                                       TO_INPUT1_TYPE(v2),
                                                                       TO_INPUT1_TYPE(v3)),
                                    0,
                                    conv_state_table + state_base);
                        } else
#endif
                        {
#pragma unroll
                            for (int k = 0; k < KERNEL_SIZE; k++) {
                                const float v = convert_float(input_embeds[(window_begin + k) * input_token_stride + in_h]);
                                conv_state_table[state_base + k * state_kernel_stride] = TO_INPUT1_TYPE(v);
                            }
                        }
                    }
                }
                if (lt_event >= last)
                    break;
                lt_event = min(lt_event + seq_interval, last);
            }
        }
    }
}

#undef TO_OUTPUT_VEC4
#undef APPLY_POST_OP4
#undef APPLY_POST_OP
