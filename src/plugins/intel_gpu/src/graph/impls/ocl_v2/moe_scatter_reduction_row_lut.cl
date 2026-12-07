// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

#if defined(MOE_ROUTING_HIST_STAGE)
// Stage 1: Per-tile 4-way banked SLM histogram of topk expert assignments (zero global atomics).
KERNEL(moe_routing_hist)(
    const __global int* topk_idx,
    __global int* tile_counts,
    const int num_tokens
)
{
    __local int local_hist[4 * NUM_TOTAL_EXPERTS];

    const uint lid = (uint)get_local_id(0);
    const uint lws = (uint)get_local_size(0);
    const uint wg_id = (uint)get_group_id(0);
    const uint num_wgs = (uint)get_num_groups(0);

    for (uint i = lid; i < 4u * (uint)NUM_TOTAL_EXPERTS; i += lws) {
        local_hist[i] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint tokens_per_wg = ((uint)num_tokens + num_wgs - 1u) / num_wgs;
    const uint t_start = min((uint)num_tokens, wg_id * tokens_per_wg);
    const uint t_end = min((uint)num_tokens, t_start + tokens_per_wg);
    const ulong pair_start = (ulong)t_start * (ulong)NUM_EXPERTS_PER_TOKEN;
    const ulong pair_end = (ulong)t_end * (ulong)NUM_EXPERTS_PER_TOKEN;
    const uint bank_offset = (lid & 3u) * (uint)NUM_TOTAL_EXPERTS;

    for (ulong p = pair_start + (ulong)lid; p < pair_end; p += (ulong)lws) {
        const int exp_id = topk_idx[p];
        if ((uint)exp_id < (uint)NUM_TOTAL_EXPERTS) {
            atomic_add(&local_hist[bank_offset + (uint)exp_id], 1);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint out_base = wg_id * (uint)NUM_TOTAL_EXPERTS;
    for (uint e = lid; e < (uint)NUM_TOTAL_EXPERTS; e += lws) {
        tile_counts[out_base + e] = local_hist[e] +
                                    local_hist[(uint)NUM_TOTAL_EXPERTS + e] +
                                    local_hist[2u * (uint)NUM_TOTAL_EXPERTS + e] +
                                    local_hist[3u * (uint)NUM_TOTAL_EXPERTS + e];
    }
}

#elif defined(MOE_ROUTING_SCAN_STAGE)
// Stage 2: Cross-tile prefix scan producing OneDNN cumulative end-offsets, global per-tile
// scatter offsets, and the exact max_tokens_per_expert dispatch hint at tile_counts[max_slot].
KERNEL(moe_routing_scan)(
    __global int* tile_counts,
    __global int* grouped_offsets,
    const int num_wgs,
    const int max_slot_idx
)
{
    __local int expert_totals[NUM_TOTAL_EXPERTS];
    __local int chunk_sum;

    const uint lid = (uint)get_local_id(0);
    const uint lws = (uint)get_local_size(0);
    int local_max_len = 0;

    for (uint e = lid; e < (uint)NUM_TOTAL_EXPERTS; e += lws) {
        int running = 0;
        for (int w = 0; w < num_wgs; ++w) {
            const uint idx = (uint)w * (uint)NUM_TOTAL_EXPERTS + e;
            const int c = tile_counts[idx];
            tile_counts[idx] = running;
            running += c;
        }
        expert_totals[e] = running;
        if (running > local_max_len) {
            local_max_len = running;
        }
    }

    const int wg_max_len = work_group_reduce_max(local_max_len);
    if (lid == 0u) {
        tile_counts[max_slot_idx] = wg_max_len;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int carry = 0;
    for (uint base = 0u; base < (uint)NUM_TOTAL_EXPERTS; base += lws) {
        const uint e = base + lid;
        const int count = (e < (uint)NUM_TOTAL_EXPERTS) ? expert_totals[e] : 0;
        const int excl = work_group_scan_exclusive_add(count);
        const int expert_start = carry + excl;
        if (e < (uint)NUM_TOTAL_EXPERTS) {
            grouped_offsets[e] = expert_start + count;
            expert_totals[e] = expert_start;
        }
        if (lid + 1u == lws) {
            chunk_sum = excl + count;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        carry += chunk_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (uint e = lid; e < (uint)NUM_TOTAL_EXPERTS; e += lws) {
        const int expert_start = expert_totals[e];
        for (int w = 0; w < num_wgs; ++w) {
            tile_counts[(uint)w * (uint)NUM_TOTAL_EXPERTS + e] += expert_start;
        }
    }
}

#elif defined(MOE_ROUTING_SCATTER_STAGE)
// Stage 3: Deterministic, atomic-free 16-lane block-rank SLM computation writing coalesced row_lut
// and expert-grouped tokens_per_expert indices.
KERNEL(moe_routing_scatter)(
    const __global int* topk_idx,
    const __global int* tile_counts,
    __global int* row_lut,
    __global int* tokens_per_expert,
    const int num_tokens
)
{
    __local int wg_offsets[NUM_TOTAL_EXPERTS];
    __local int block_counts[MOE_ROUTING_SCATTER_BLOCKS * NUM_TOTAL_EXPERTS];
    __local int slm_exp[MOE_ROUTING_SCATTER_LWS];

    const uint lid = (uint)get_local_id(0);
    const uint wg_id = (uint)get_group_id(0);
    const uint num_wgs = (uint)get_num_groups(0);

    const uint tile_base = wg_id * (uint)NUM_TOTAL_EXPERTS;
    for (uint e = lid; e < (uint)NUM_TOTAL_EXPERTS; e += (uint)MOE_ROUTING_SCATTER_LWS) {
        wg_offsets[e] = tile_counts[tile_base + e];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint tokens_per_wg = ((uint)num_tokens + num_wgs - 1u) / num_wgs;
    const uint t_start = min((uint)num_tokens, wg_id * tokens_per_wg);
    const uint t_end = min((uint)num_tokens, t_start + tokens_per_wg);
    const ulong pair_start = (ulong)t_start * (ulong)NUM_EXPERTS_PER_TOKEN;
    const ulong pair_end = (ulong)t_end * (ulong)NUM_EXPERTS_PER_TOKEN;

    const uint blk = lid >> 4;
    const uint lane_in_blk = lid & 15u;
    const uint blk_base = blk << 4;

    for (ulong chunk_base = pair_start; chunk_base < pair_end; chunk_base += (ulong)MOE_ROUTING_SCATTER_LWS) {
        for (uint i = lid; i < (uint)(MOE_ROUTING_SCATTER_BLOCKS * NUM_TOTAL_EXPERTS); i += (uint)MOE_ROUTING_SCATTER_LWS) {
            block_counts[i] = 0;
        }

        const ulong p = chunk_base + (ulong)lid;
        int exp_id = -1;
        if (p < pair_end) {
            exp_id = topk_idx[p];
        }
        const bool valid = ((uint)exp_id < (uint)NUM_TOTAL_EXPERTS);
        slm_exp[lid] = valid ? exp_id : -1;
        barrier(CLK_LOCAL_MEM_FENCE);

        int rank_in_blk = 0;
        if (valid) {
            int total_in_blk = 0;
            #pragma unroll
            for (uint k = 0u; k < 16u; ++k) {
                const int match = (slm_exp[blk_base + k] == exp_id) ? 1 : 0;
                if (k < lane_in_blk) {
                    rank_in_blk += match;
                }
                total_in_blk += match;
            }
            if (rank_in_blk == 0) {
                block_counts[blk * (uint)NUM_TOTAL_EXPERTS + (uint)exp_id] = total_in_blk;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint e = lid; e < (uint)NUM_TOTAL_EXPERTS; e += (uint)MOE_ROUTING_SCATTER_LWS) {
            int base_off = wg_offsets[e];
            #pragma unroll
            for (uint b = 0u; b < (uint)MOE_ROUTING_SCATTER_BLOCKS; ++b) {
                const uint idx = b * (uint)NUM_TOTAL_EXPERTS + e;
                const int c = block_counts[idx];
                block_counts[idx] = base_off;
                base_off += c;
            }
            wg_offsets[e] = base_off;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (p < pair_end) {
            const int dst_row = valid ? (block_counts[blk * (uint)NUM_TOTAL_EXPERTS + (uint)exp_id] + rank_in_blk) : -1;
            row_lut[p] = dst_row;
            if (dst_row >= 0) {
                tokens_per_expert[dst_row] = (int)(p / (ulong)NUM_EXPERTS_PER_TOKEN);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#else

#define VLOAD  CAT(vload,  VEC_BLK_SIZE)
#define VSTORE CAT(vstore, VEC_BLK_SIZE)
#define INPUT_VEC_TYPE  MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_BLK_SIZE)
#define OUTPUT_VEC_TYPE MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_BLK_SIZE)

// Weighted reduction of the expert-major GEMM output back into token order.
//
// Input rows are grouped by expert, so the row holding the (token, k)-th expert output cannot be
// derived from the token id alone. `row_lut` is the inverse of the gather order:
// row_lut[token * ACTIVE_EXPERTS + k] is that row, or negative when the pair is unused.
KERNEL(moe_scatter_reduction_row_lut)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* expert_weights,
    const __global INPUT2_TYPE* row_lut,
    __global OUTPUT_TYPE* output
)
{
    const ulong token = (ulong)get_group_id(0);
    const uint lid = (uint)get_local_id(0);
    const uint lws = (uint)get_local_size(0);

    __local int local_rows[ACTIVE_EXPERTS];
    __local INPUT1_TYPE local_weights[ACTIVE_EXPERTS];

    for (uint k = lid; k < (uint)ACTIVE_EXPERTS; k += lws) {
        const ulong pair_idx = token * (ulong)ACTIVE_EXPERTS + (ulong)k;
        local_rows[k] = (int)row_lut[pair_idx];
        local_weights[k] = expert_weights[pair_idx];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint vec_limit = ((uint)HIDDEN_SIZE / (uint)VEC_BLK_SIZE) * (uint)VEC_BLK_SIZE;

    OUTPUT_VEC_TYPE acc[BATCHES_PER_THREAD];
    #pragma unroll
    for (uint j = 0u; j < (uint)BATCHES_PER_THREAD; ++j) {
        acc[j] = TO_OUTPUT_TYPE(0);
    }

    for (uint k = 0u; k < (uint)ACTIVE_EXPERTS; ++k) {
        const int row = local_rows[k];
        if (row < 0) {
            continue;
        }

        const INPUT1_TYPE expert_weight = local_weights[k];
        const ulong in_base = (ulong)(uint)row * (ulong)HIDDEN_SIZE;

        #pragma unroll
        for (uint j = 0u; j < (uint)BATCHES_PER_THREAD; ++j) {
            const uint col = (lid + j * lws) * (uint)VEC_BLK_SIZE;
            if (col < vec_limit) {
                INPUT_VEC_TYPE input_data = VLOAD(0, &input[in_base + (ulong)col]);
                input_data *= expert_weight;
                acc[j] += input_data;
            }
        }
    }

    const ulong out_base = token * (ulong)HIDDEN_SIZE;
    #pragma unroll
    for (uint j = 0u; j < (uint)BATCHES_PER_THREAD; ++j) {
        const uint col = (lid + j * lws) * (uint)VEC_BLK_SIZE;
        if (col < vec_limit) {
            VSTORE(acc[j], 0, &output[out_base + (ulong)col]);
        }
    }

#if (HIDDEN_SIZE % VEC_BLK_SIZE) != 0
    const uint tail_col = vec_limit + lid;
    if (tail_col < (uint)HIDDEN_SIZE) {
        OUTPUT_TYPE tail_acc = TO_OUTPUT_TYPE(0);
        for (uint k = 0u; k < (uint)ACTIVE_EXPERTS; ++k) {
            const int row = local_rows[k];
            if (row < 0) {
                continue;
            }
            INPUT0_TYPE v = input[(ulong)(uint)row * (ulong)HIDDEN_SIZE + (ulong)tail_col];
            v *= local_weights[k];
            tail_acc += v;
        }
        output[out_base + (ulong)tail_col] = tail_acc;
    }
#endif
}

#undef VLOAD
#undef VSTORE
#undef INPUT_VEC_TYPE
#undef OUTPUT_VEC_TYPE
#endif
