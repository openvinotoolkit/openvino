// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

// COMPACT_EXPERTS: the list of the activated experts (experts_id, tokens_lens_per_expert, num_actual_used_experts) is produced.
// ROW_LUT_ENABLE without it (expert sort): the outputs are tokens_per_expert, experts_info_start_idx and row_lut.
#if COMPACT_EXPERTS
#    define ROW_LUT_TYPE OUTPUT5_TYPE
#else
#    define ROW_LUT_TYPE OUTPUT2_TYPE
#endif

KERNEL(moe_mask_gen)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* topk_idx,
    __global OUTPUT_TYPE* tokens_per_expert,
    __global OUTPUT1_TYPE* experts_info_start_idx
#if COMPACT_EXPERTS
    , __global OUTPUT2_TYPE* experts_id,
    __global OUTPUT3_TYPE* tokens_lens_per_expert,
    __global OUTPUT4_TYPE* num_actual_used_experts
#endif
#if ROW_LUT_ENABLE
    , __global ROW_LUT_TYPE* row_lut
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

    int tokens_per_expert_iter = work_group_scan_exclusive_add(num_tokens_per_curr_expert);
#if COMPACT_EXPERTS
    int is_used = (num_tokens_per_curr_expert > 0) ? 1 : 0;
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
#endif

    #if ONEDNN_GROUPED_GEMM_USED
        experts_info_start_idx[expert_id] = tokens_per_expert_iter + num_tokens_per_curr_expert;
    #endif

    if (num_tokens_per_curr_expert == 0) {
        return;
    }

#if COMPACT_EXPERTS
    #if !ONEDNN_GROUPED_GEMM_USED
        experts_info_start_idx[experts_id_iter] = tokens_per_expert_iter;
    #endif
    experts_id[experts_id_iter] = expert_id;
    tokens_lens_per_expert[experts_id_iter] = num_tokens_per_curr_expert;
#endif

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
