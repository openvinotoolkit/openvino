// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

#define TILE_SIZE 16

KERNEL(fully_connected_gpu_f32_tiled)(
    const __global UNIT_TYPE* input,
    __global UNIT_TYPE* output,
    const __global UNIT_TYPE* weights
) {
    const uint local_row = get_local_id(1);
    const uint local_col = get_local_id(0);
    const uint row = get_global_id(1);
    const uint col = get_global_id(0);

    __local float input_tile[TILE_SIZE][TILE_SIZE];
    __local float weights_tile[TILE_SIZE][TILE_SIZE + 1];
    float acc = 0.0f;

    for (uint k_base = 0; k_base < INPUT0_ELEMENTS_COUNT; k_base += TILE_SIZE) {
        const uint input_k = k_base + local_col;
        const uint weight_col = get_group_id(0) * TILE_SIZE + local_row;

        input_tile[local_row][local_col] = row < INPUT0_BATCH_NUM && input_k < INPUT0_ELEMENTS_COUNT
                                               ? input[row * INPUT0_BATCH_PITCH + input_k * INPUT0_FEATURE_PITCH]
                                               : 0.0f;
        weights_tile[local_row][local_col] = weight_col < FILTER_OFM_NUM && input_k < INPUT0_ELEMENTS_COUNT
                                                 ? weights[weight_col * FILTER_OFM_PITCH + input_k]
                                                 : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint k = 0; k < TILE_SIZE; ++k) {
            acc = fma(input_tile[local_row][k], weights_tile[local_col][k], acc);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (row < INPUT0_BATCH_NUM && col < FILTER_OFM_NUM) {
        output[row * OUTPUT_BATCH_PITCH + col * OUTPUT_FEATURE_PITCH] = acc;
    }
}
