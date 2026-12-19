// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

#if defined(MOE_MASK_GEN_STAGE_HIST)

// Stage 1 (Multi-WG): Each workgroup counts per-expert occurrences in its contiguous token slice
// [t_start, t_end) using 4-way banked SLM histograms and writes tile_counts[wg_id, expert].
KERNEL(moe_mask_gen)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* topk_idx,
    __global int* tile_counts
)
{
    const int num_tokens = INPUT0_BATCH_NUM;
    const int num_tile_wgs = (int)get_num_groups(0);
    const int tokens_per_wg = CEIL_DIV(MAX(num_tokens, 1), num_tile_wgs);
    const int wg_id = (int)get_group_id(0);
    const int t_start = MIN(wg_id * tokens_per_wg, num_tokens);
    const int t_end = MIN(t_start + tokens_per_wg, num_tokens);
    const int idx_start = t_start * NUM_EXPERTS_PER_TOKEN;
    const int idx_end = t_end * NUM_EXPERTS_PER_TOKEN;

    const uint lid = get_local_id(0);
    const uint lws = get_local_size(0);

    __local int local_counts[4 * NUM_TOTAL_EXPERTS];

    for (int i = (int)lid; i < 4 * NUM_TOTAL_EXPERTS; i += (int)lws) {
        local_counts[i] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int idx = idx_start + (int)lid; idx < idx_end; idx += (int)lws) {
        const INPUT0_TYPE raw_expert = topk_idx[idx];
        if (raw_expert >= (INPUT0_TYPE)0 && raw_expert < (INPUT0_TYPE)NUM_TOTAL_EXPERTS) {
            const uint bin_offset = (lid & 3u) * (uint)NUM_TOTAL_EXPERTS + (uint)((int)raw_expert);
            atomic_add(&local_counts[bin_offset], 1);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int wg_offset = wg_id * NUM_TOTAL_EXPERTS;
    for (int e = (int)lid; e < NUM_TOTAL_EXPERTS; e += (int)lws) {
        tile_counts[wg_offset + e] = local_counts[e] +
                                     local_counts[NUM_TOTAL_EXPERTS + e] +
                                     local_counts[2 * NUM_TOTAL_EXPERTS + e] +
                                     local_counts[3 * NUM_TOTAL_EXPERTS + e];
    }
}

#elif defined(MOE_MASK_GEN_STAGE_SCAN)

// Stage 2 (Multi-WG): Single workgroup scans tile_counts[0..W-1, expert] to emit expert metadata
// and converts tile_counts[w, expert] in-place into global exclusive write offsets for Stage 3.
KERNEL(moe_mask_gen)(
    OPTIONAL_SHAPE_INFO_ARG
    __global int* tile_counts,
    __global OUTPUT1_TYPE* experts_info_start_idx,
    __global OUTPUT2_TYPE* experts_id,
    __global OUTPUT3_TYPE* tokens_lens_per_expert,
    __global OUTPUT4_TYPE* num_actual_used_experts
)
{
    const int num_tokens = INPUT0_BATCH_NUM;
    const int num_tile_wgs = MIN((int)MOE_MASK_GEN_MAX_WGS, CEIL_DIV(MAX(num_tokens, 1), (int)MOE_MASK_GEN_MIN_TOKENS_PER_WG));
    const size_t lid = get_local_id(0);
    const size_t lws = get_local_size(0);

    __local int slm_exp_count[NUM_TOTAL_EXPERTS];
    __local int slm_exp_start[NUM_TOTAL_EXPERTS];

    for (int e = (int)lid; e < NUM_TOTAL_EXPERTS; e += (int)lws) {
        int running = 0;
        for (int w = 0; w < num_tile_wgs; ++w) {
            const int idx = w * NUM_TOTAL_EXPERTS + e;
            const int c = tile_counts[idx];
            tile_counts[idx] = running;
            running += c;
        }
        slm_exp_count[e] = running;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int carry_tokens = 0;
    int carry_experts = 0;
    for (int base = 0; base < NUM_TOTAL_EXPERTS; base += (int)lws) {
        const int e = base + (int)lid;
        const int cnt = (e < NUM_TOTAL_EXPERTS) ? slm_exp_count[e] : 0;
        const int is_used = (cnt > 0) ? 1 : 0;

        const int scan_tok = work_group_scan_exclusive_add(cnt);
        const int scan_exp = work_group_scan_exclusive_add(is_used);
        const int tok_start = carry_tokens + scan_tok;
        const int exp_idx = carry_experts + scan_exp;

        if (e < NUM_TOTAL_EXPERTS) {
            slm_exp_start[e] = tok_start;
#if ONEDNN_GROUPED_GEMM_USED
            experts_info_start_idx[e] = (OUTPUT1_TYPE)(tok_start + cnt);
#endif
            if (cnt > 0) {
#if !ONEDNN_GROUPED_GEMM_USED
                experts_info_start_idx[exp_idx] = (OUTPUT1_TYPE)tok_start;
#endif
                experts_id[exp_idx] = (OUTPUT2_TYPE)e;
                tokens_lens_per_expert[exp_idx] = (OUTPUT3_TYPE)cnt;
            }
        }

        carry_tokens += work_group_broadcast(scan_tok + cnt, lws - 1);
        carry_experts += work_group_broadcast(scan_exp + is_used, lws - 1);
    }

    if (lid == 0) {
        num_actual_used_experts[0] = (OUTPUT4_TYPE)carry_experts;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int e = (int)lid; e < NUM_TOTAL_EXPERTS; e += (int)lws) {
        if (slm_exp_count[e] > 0) {
            const int exp_start = slm_exp_start[e];
            for (int w = 0; w < num_tile_wgs; ++w) {
                tile_counts[w * NUM_TOTAL_EXPERTS + e] += exp_start;
            }
        }
    }
}

#elif defined(MOE_MASK_GEN_STAGE_SCATTER)

// Stage 3 (Multi-WG): Deterministic parallel scatter preserving exact ascending (token, topk) order.
// Threads are grouped into 16-lane blocks; each lane computes its exact intra-block and inter-block
// rank in SLM without atomics so output order is 100% deterministic across all workgroups.
KERNEL(moe_mask_gen)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* topk_idx,
    const __global int* tile_offsets,
    __global OUTPUT_TYPE* tokens_per_expert
#if ROW_LUT_ENABLE
    , __global OUTPUT5_TYPE* row_lut
#endif
)
{
    const int num_tokens = INPUT0_BATCH_NUM;
    const int num_tile_wgs = (int)get_num_groups(0);
    const int tokens_per_wg = CEIL_DIV(MAX(num_tokens, 1), num_tile_wgs);
    const int wg_id = (int)get_group_id(0);
    const int t_start = MIN(wg_id * tokens_per_wg, num_tokens);
    const int t_end = MIN(t_start + tokens_per_wg, num_tokens);
    const int idx_start = t_start * NUM_EXPERTS_PER_TOKEN;
    const int idx_end = t_end * NUM_EXPERTS_PER_TOKEN;

    __local int slm_expert[MOE_MASK_GEN_SCATTER_LWS];
    __local int slm_offsets[NUM_TOTAL_EXPERTS];
    __local int slm_blk_hist[MOE_MASK_GEN_SCATTER_BLOCKS * NUM_TOTAL_EXPERTS];

    if (idx_start >= idx_end) {
        return;
    }

    const uint lid = get_local_id(0);
    const int wg_offset = wg_id * NUM_TOTAL_EXPERTS;

    for (int e = (int)lid; e < NUM_TOTAL_EXPERTS; e += MOE_MASK_GEN_SCATTER_LWS) {
        slm_offsets[e] = tile_offsets[wg_offset + e];
    }
    for (int i = (int)lid; i < MOE_MASK_GEN_SCATTER_BLOCKS * NUM_TOTAL_EXPERTS; i += MOE_MASK_GEN_SCATTER_LWS) {
        slm_blk_hist[i] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int chunk_start = idx_start; chunk_start < idx_end; chunk_start += MOE_MASK_GEN_SCATTER_LWS) {
        const int my_idx = chunk_start + (int)lid;
        int my_expert = -1;
        if (my_idx < idx_end) {
            const INPUT0_TYPE raw_expert = topk_idx[my_idx];
            if (raw_expert >= (INPUT0_TYPE)0 && raw_expert < (INPUT0_TYPE)NUM_TOTAL_EXPERTS) {
                my_expert = (int)raw_expert;
            }
        }

        slm_expert[lid] = my_expert;
        barrier(CLK_LOCAL_MEM_FENCE);

        int intra_rank = 0;
        if (my_expert >= 0) {
            const int blk_base = (int)(lid & ~15u);
            const int lane_in_blk = (int)(lid & 15u);
            int blk_total = 0;
            unroll_for (int j = 0; j < 16; ++j) {
                const int match = (slm_expert[blk_base + j] == my_expert) ? 1 : 0;
                if (j < lane_in_blk) {
                    intra_rank += match;
                }
                blk_total += match;
            }
            // Exactly one lane per (block, expert) has intra_rank == 0, avoiding concurrent SLM writes.
            if (intra_rank == 0) {
                slm_blk_hist[(int)(lid >> 4) * NUM_TOTAL_EXPERTS + my_expert] = blk_total;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (my_expert >= 0) {
            const int my_blk = (int)(lid >> 4);
            int inter_rank = 0;
            unroll_for (int b = 0; b < MOE_MASK_GEN_SCATTER_BLOCKS; ++b) {
                if (b < my_blk) {
                    inter_rank += slm_blk_hist[b * NUM_TOTAL_EXPERTS + my_expert];
                }
            }
            const int out_pos = slm_offsets[my_expert] + inter_rank + intra_rank;
            tokens_per_expert[out_pos] = (OUTPUT_TYPE)(my_idx / NUM_EXPERTS_PER_TOKEN);
#if ROW_LUT_ENABLE
            row_lut[my_idx] = (OUTPUT5_TYPE)out_pos;
#endif
        }

        if (chunk_start + MOE_MASK_GEN_SCATTER_LWS < idx_end) {
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int e = (int)lid; e < NUM_TOTAL_EXPERTS; e += MOE_MASK_GEN_SCATTER_LWS) {
                int sum = 0;
                unroll_for (int b = 0; b < MOE_MASK_GEN_SCATTER_BLOCKS; ++b) {
                    const int hist_idx = b * NUM_TOTAL_EXPERTS + e;
                    sum += slm_blk_hist[hist_idx];
                    slm_blk_hist[hist_idx] = 0;
                }
                slm_offsets[e] += sum;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}

#elif defined(MOE_MASK_GEN_STAGE_SINGLE)

#define MOE_MASK_GEN_SINGLE_SLM_CAP 512

// Single-WG fast path for decode and small micro-batches (num_tokens <= 32):
// stages topk_idx into SLM once to avoid redundant global memory scans and multi-kernel launch overhead.
KERNEL(moe_mask_gen)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* topk_idx,
    __global OUTPUT_TYPE* tokens_per_expert,
    __global OUTPUT1_TYPE* experts_info_start_idx,
    __global OUTPUT2_TYPE* experts_id,
    __global OUTPUT3_TYPE* tokens_lens_per_expert,
    __global OUTPUT4_TYPE* num_actual_used_experts
#if ROW_LUT_ENABLE
    , __global OUTPUT5_TYPE* row_lut
#endif
#if SET_TOKEN_LEN
    , const int token_len
#endif
)
{
#if SET_TOKEN_LEN
    const int num_tokens = token_len;
#else
    const int num_tokens = INPUT0_BATCH_NUM;
#endif
    const size_t lid = get_local_id(0);
    const size_t lws = get_local_size(0);
    const int total_entries = num_tokens * NUM_EXPERTS_PER_TOKEN;

    __local int slm_topk[MOE_MASK_GEN_SINGLE_SLM_CAP];
    __local int slm_exp_cnt[NUM_TOTAL_EXPERTS];
    __local int slm_exp_iter[NUM_TOTAL_EXPERTS];

    for (int e = (int)lid; e < NUM_TOTAL_EXPERTS; e += (int)lws) {
        slm_exp_cnt[e] = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int chunk = 0; chunk < total_entries; chunk += MOE_MASK_GEN_SINGLE_SLM_CAP) {
        const int chunk_len = MIN(MOE_MASK_GEN_SINGLE_SLM_CAP, total_entries - chunk);
        for (int i = (int)lid; i < chunk_len; i += (int)lws) {
            const INPUT0_TYPE raw_expert = topk_idx[chunk + i];
            slm_topk[i] = (raw_expert >= (INPUT0_TYPE)0 && raw_expert < (INPUT0_TYPE)NUM_TOTAL_EXPERTS) ? (int)raw_expert : -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int e = (int)lid; e < NUM_TOTAL_EXPERTS; e += (int)lws) {
            int c = 0;
            for (int i = 0; i < chunk_len; ++i) {
                c += (slm_topk[i] == e) ? 1 : 0;
            }
            slm_exp_cnt[e] += c;
        }
        if (chunk + MOE_MASK_GEN_SINGLE_SLM_CAP < total_entries) {
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    int carry_tokens = 0;
    int carry_experts = 0;
    for (int base = 0; base < NUM_TOTAL_EXPERTS; base += (int)lws) {
        const int e = base + (int)lid;
        const int cnt = (e < NUM_TOTAL_EXPERTS) ? slm_exp_cnt[e] : 0;
        const int is_used = (cnt > 0) ? 1 : 0;

        const int scan_tok = work_group_scan_exclusive_add(cnt);
        const int scan_exp = work_group_scan_exclusive_add(is_used);
        const int tok_start = carry_tokens + scan_tok;
        const int exp_idx = carry_experts + scan_exp;

        if (e < NUM_TOTAL_EXPERTS) {
            slm_exp_iter[e] = tok_start;
#if ONEDNN_GROUPED_GEMM_USED
            experts_info_start_idx[e] = (OUTPUT1_TYPE)(tok_start + cnt);
#endif
            if (cnt > 0) {
#if !ONEDNN_GROUPED_GEMM_USED
                experts_info_start_idx[exp_idx] = (OUTPUT1_TYPE)tok_start;
#endif
                experts_id[exp_idx] = (OUTPUT2_TYPE)e;
                tokens_lens_per_expert[exp_idx] = (OUTPUT3_TYPE)cnt;
            }
        }

        carry_tokens += work_group_broadcast(scan_tok + cnt, lws - 1);
        carry_experts += work_group_broadcast(scan_exp + is_used, lws - 1);
    }

    if (lid == 0) {
        num_actual_used_experts[0] = (OUTPUT4_TYPE)carry_experts;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (total_entries <= MOE_MASK_GEN_SINGLE_SLM_CAP) {
        for (int e = (int)lid; e < NUM_TOTAL_EXPERTS; e += (int)lws) {
            if (slm_exp_cnt[e] > 0) {
                int iter = slm_exp_iter[e];
                for (int i = 0; i < total_entries; ++i) {
                    if (slm_topk[i] == e) {
#if ROW_LUT_ENABLE
                        row_lut[i] = (OUTPUT5_TYPE)iter;
#endif
                        tokens_per_expert[iter] = (OUTPUT_TYPE)(i / NUM_EXPERTS_PER_TOKEN);
                        iter += 1;
                    }
                }
            }
        }
    } else {
        for (int chunk = 0; chunk < total_entries; chunk += MOE_MASK_GEN_SINGLE_SLM_CAP) {
            const int chunk_len = MIN(MOE_MASK_GEN_SINGLE_SLM_CAP, total_entries - chunk);
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int i = (int)lid; i < chunk_len; i += (int)lws) {
                const INPUT0_TYPE raw_expert = topk_idx[chunk + i];
                slm_topk[i] = (raw_expert >= (INPUT0_TYPE)0 && raw_expert < (INPUT0_TYPE)NUM_TOTAL_EXPERTS) ? (int)raw_expert : -1;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            for (int e = (int)lid; e < NUM_TOTAL_EXPERTS; e += (int)lws) {
                if (slm_exp_cnt[e] > 0) {
                    int iter = slm_exp_iter[e];
                    for (int i = 0; i < chunk_len; ++i) {
                        if (slm_topk[i] == e) {
#if ROW_LUT_ENABLE
                            row_lut[chunk + i] = (OUTPUT5_TYPE)iter;
#endif
                            tokens_per_expert[iter] = (OUTPUT_TYPE)((chunk + i) / NUM_EXPERTS_PER_TOKEN);
                            iter += 1;
                        }
                    }
                    slm_exp_iter[e] = iter;
                }
            }
        }
    }
}

#undef MOE_MASK_GEN_SINGLE_SLM_CAP

#else

KERNEL(moe_mask_gen)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* topk_idx,
    __global OUTPUT_TYPE* tokens_per_expert,
    __global OUTPUT1_TYPE* experts_info_start_idx,
    __global OUTPUT2_TYPE* experts_id,
    __global OUTPUT3_TYPE* tokens_lens_per_expert,
    __global OUTPUT4_TYPE* num_actual_used_experts
#if ROW_LUT_ENABLE
    , __global OUTPUT5_TYPE* row_lut
#endif
#if INT3_TILES_ENABLE
    , __global int2* tiles
#endif
#if SET_TOKEN_LEN
    , const int token_len
#endif
)
{
    const size_t expert_id = get_local_id(0);

#if SET_TOKEN_LEN
    int num_tokens = token_len;
#else
    int num_tokens = INPUT0_BATCH_NUM;
#endif

    int num_tokens_per_curr_expert = 0;
    for (int i = 0; i < num_tokens * NUM_EXPERTS_PER_TOKEN; ++i) {
        if (topk_idx[i] == expert_id) {
            num_tokens_per_curr_expert += 1;
        }
    }
    int is_used = (num_tokens_per_curr_expert > 0) ? 1 : 0;

    int tokens_per_expert_iter = work_group_scan_exclusive_add(num_tokens_per_curr_expert);
    int experts_id_iter = work_group_scan_exclusive_add(is_used);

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

    if ((expert_id + 1) == get_local_size(0)) {
        num_actual_used_experts[0] = experts_id_iter + is_used;
    }

    #if ONEDNN_GROUPED_GEMM_USED
        experts_info_start_idx[expert_id] = tokens_per_expert_iter + num_tokens_per_curr_expert;
    #endif

    if (num_tokens_per_curr_expert == 0) {
        return;
    }

    #if !ONEDNN_GROUPED_GEMM_USED
        experts_info_start_idx[experts_id_iter] = tokens_per_expert_iter;
    #endif
    experts_id[experts_id_iter] = expert_id;
    tokens_lens_per_expert[experts_id_iter] = num_tokens_per_curr_expert;

    int token_idx = 0;
    for (int t = 0; t < num_tokens; ++t) {
        for (int e = 0; e < NUM_EXPERTS_PER_TOKEN; ++e) {
            if (topk_idx[token_idx] == expert_id) {
#if ROW_LUT_ENABLE
                // inverse mapping: (token, topk) pair -> gathered row
                row_lut[token_idx] = tokens_per_expert_iter;
#endif
                tokens_per_expert[tokens_per_expert_iter] = t;
                tokens_per_expert_iter += 1;
            }
            token_idx += 1;
        }
    }
}

#endif
