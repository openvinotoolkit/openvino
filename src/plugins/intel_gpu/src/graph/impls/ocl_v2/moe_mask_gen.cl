// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

// Both modes: tokens_per_expert and the inclusive end offsets of all the experts (experts_info_start_idx).
// MOE_3GEMM (moe_3gemm_fused_compressed, GroupedMatMul) adds row_lut, 2GEMM (moe_gemm) the list of the activated experts and its size.
#ifdef MASK_GEN_PARALLEL
__attribute__((reqd_work_group_size(MASK_GEN_WG_SIZE, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
#endif
KERNEL(moe_mask_gen)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* topk_idx,
    __global OUTPUT_TYPE* tokens_per_expert,
    __global OUTPUT1_TYPE* experts_info_start_idx,
#if MOE_3GEMM
    __global OUTPUT2_TYPE* row_lut
#else
    __global OUTPUT2_TYPE* experts_id,
    __global OUTPUT3_TYPE* tokens_lens_per_expert,
    __global OUTPUT4_TYPE* num_actual_used_experts
#endif
#if INT3_TILES_ENABLE
    , __global int2* tiles
#endif
#if SET_TOKEN_LEN
    , const int token_len
#endif
)
{
#if SET_TOKEN_LEN
    int num_tokens = token_len;
#else
    int num_tokens = INPUT0_BATCH_NUM;
#endif

#ifdef MASK_GEN_PARALLEL
    const uint tid = (uint)get_local_id(0);
    const uint sg = sub_group_broadcast((uint)get_sub_group_id(), 0);
    const uint lid = get_sub_group_local_id();

    const int total_items = num_tokens * NUM_EXPERTS_PER_TOKEN;
    const int chunk_len = (((total_items + MASK_GEN_NUM_SGS - 1) / MASK_GEN_NUM_SGS) + 31) & ~31;
    const int sg_start = min(total_items, (int)sg * chunk_len);
    const int sg_end   = min(total_items, sg_start + chunk_len);

    __local int sg_counts[MASK_GEN_NUM_SGS][MASK_GEN_MAX_EXPERTS];
    __local int slm_step_base[MASK_GEN_NUM_SGS][MASK_GEN_MAX_EXPERTS];

    #pragma unroll
    for (int s = 0; s < MASK_GEN_NUM_SGS; ++s) {
        sg_counts[s][tid] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 1: Coalesced per-subgroup SLM histogram (zero cross-subgroup atomic contention).
    for (int base = sg_start; base < sg_end; base += 32) {
        const int i = base + (int)lid;
        if (i < sg_end) {
            const int e = (int)topk_idx[i];
            if (e >= 0 && e < NUM_TOTAL_EXPERTS) {
                atomic_inc(&sg_counts[sg][e]);
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Exclusive scan across all 256 threads in the workgroup.
    int total_e = 0;
    if (tid < (uint)NUM_TOTAL_EXPERTS) {
        #pragma unroll
        for (int s = 0; s < MASK_GEN_NUM_SGS; ++s) {
            total_e += sg_counts[s][tid];
        }
    }
    const int expert_base = work_group_scan_exclusive_add(total_e);
#if !MOE_3GEMM
    const int is_used = (tid < (uint)NUM_TOTAL_EXPERTS && total_e > 0) ? 1 : 0;
    const int used_offset = work_group_scan_exclusive_add(is_used);
#endif

#if INT3_TILES_ENABLE
    const int expert_tiles = (tid < (uint)NUM_TOTAL_EXPERTS) ? ((total_e + TILE_ROWS - 1) / TILE_ROWS) : 0;
    const int first_tile = work_group_scan_exclusive_add(expert_tiles);
    const int used_tiles = work_group_reduce_add(expert_tiles);
    for (int i = 0; i < expert_tiles; ++i) {
        tiles[first_tile + i] = (int2)((int)tid, i * TILE_ROWS);
    }
    const int num_rows = num_tokens * NUM_EXPERTS_PER_TOKEN;
    const int max_tiles = min((int)NUM_TOTAL_EXPERTS, num_rows) + num_rows / TILE_ROWS;
    for (int i = used_tiles + (int)tid; i < max_tiles; i += (int)MASK_GEN_WG_SIZE) {
        tiles[i] = (int2)(0, INT_MAX);
    }
#endif

    if (tid < (uint)NUM_TOTAL_EXPERTS) {
        // inclusive end row, also for the experts no token was routed to
        experts_info_start_idx[tid] = (OUTPUT1_TYPE)(expert_base + total_e);
#if !MOE_3GEMM
        if (total_e > 0) {
            experts_id[used_offset] = (OUTPUT2_TYPE)tid;
            tokens_lens_per_expert[used_offset] = (OUTPUT3_TYPE)total_e;
        }
#endif
        int run = expert_base;
        #pragma unroll
        for (int s = 0; s < MASK_GEN_NUM_SGS; ++s) {
            const int c = sg_counts[s][tid];
            sg_counts[s][tid] = run;
            run += c;
        }
    }
#if !MOE_3GEMM
    if (tid == (uint)(MASK_GEN_WG_SIZE - 1)) {
        num_actual_used_experts[0] = (OUTPUT4_TYPE)(used_offset + is_used);
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE);

    // Pass 2: Deterministic ascending scatter — preserves exact serial token order 0, 1, 2, ...
    for (int base = sg_start; base < sg_end; base += 32) {
        const int i = base + (int)lid;
        const int e = (i < sg_end) ? (int)topk_idx[i] : -1;

        int rank = 0;
        int total_same = 0;
        #pragma unroll
        for (uint m = 0; m < 32; ++m) {
            const int em = sub_group_broadcast(e, m);
            if (em == e) {
                if (m < lid) {
                    rank++;
                }
                total_same++;
            }
        }
        if (e >= 0 && e < NUM_TOTAL_EXPERTS && rank == 0) {
            const int b = sg_counts[sg][e];
            slm_step_base[sg][e] = b;
            sg_counts[sg][e] = b + total_same;
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);

        if (e >= 0 && e < NUM_TOTAL_EXPERTS) {
            const int out_pos = slm_step_base[sg][e] + rank;
            tokens_per_expert[out_pos] = (OUTPUT_TYPE)(i / NUM_EXPERTS_PER_TOKEN);
#if MOE_3GEMM
            row_lut[i] = (OUTPUT2_TYPE)out_pos;
#endif
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    }
#else
    const size_t expert_id = get_local_id(0);

    int num_tokens_per_curr_expert = 0;
    for (int i = 0; i < num_tokens * NUM_EXPERTS_PER_TOKEN; ++i) {
        if (topk_idx[i] == expert_id) {
            num_tokens_per_curr_expert += 1;
        }
    }

    int tokens_per_expert_iter = work_group_scan_exclusive_add(num_tokens_per_curr_expert);
    experts_info_start_idx[expert_id] = tokens_per_expert_iter + num_tokens_per_curr_expert;

#if INT3_TILES_ENABLE
    // {expert, first row} per TILE_ROWS-row tile, in expert order. Before the early return: the scans are collective.
    // The host launches get_max_tiles() tiles; the rest is padded with (0, INT_MAX), which the GEMM skips.
    const int expert_tiles = (num_tokens_per_curr_expert + TILE_ROWS - 1) / TILE_ROWS;
    const int first_tile = work_group_scan_exclusive_add(expert_tiles);
    const int used_tiles = work_group_reduce_add(expert_tiles);
    for (int i = 0; i < expert_tiles; ++i) {
        tiles[first_tile + i] = (int2)(expert_id, i * TILE_ROWS);
    }
    const int num_rows = num_tokens * NUM_EXPERTS_PER_TOKEN;
    const int max_tiles = min((int)get_local_size(0), num_rows) + num_rows / TILE_ROWS;
    for (int i = used_tiles + expert_id; i < max_tiles; i += get_local_size(0)) {
        tiles[i] = (int2)(0, INT_MAX);
    }
#endif

#if !MOE_3GEMM
    int is_used = (num_tokens_per_curr_expert > 0) ? 1 : 0;
    int experts_id_iter = work_group_scan_exclusive_add(is_used);

    if ((expert_id + 1) == get_local_size(0)) {
        num_actual_used_experts[0] = experts_id_iter + is_used;
    }
#endif

    if (num_tokens_per_curr_expert == 0) {
        return;
    }

#if !MOE_3GEMM
    experts_id[experts_id_iter] = expert_id;
    tokens_lens_per_expert[experts_id_iter] = num_tokens_per_curr_expert;
#endif

    int token_idx = 0;
    for (int t = 0; t < num_tokens; ++t) {
        for (int e = 0; e < NUM_EXPERTS_PER_TOKEN; ++e) {
            if (topk_idx[token_idx] == expert_id) {
#if MOE_3GEMM
                // inverse mapping: (token, topk) pair -> gathered row
                row_lut[token_idx] = tokens_per_expert_iter;
#endif
                tokens_per_expert[tokens_per_expert_iter] = t;
                tokens_per_expert_iter += 1;
            }
            token_idx += 1;
        }
    }
#endif
}
