// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/fetch_weights.cl"

#if SWIGLU_WIDE_INDEX
#    define SWIGLU_INDEX_TYPE ulong
#else
#    define SWIGLU_INDEX_TYPE uint
#endif

REQD_SUB_GROUP_SIZE(32)
KERNEL(fully_connected_gpu_swiglu_mixed)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    const __global FILTER_TYPE* weights)
{
    const SWIGLU_INDEX_TYPE row = get_group_id(0);
    const uint lane = get_local_id(0);
    float first = 0.0f;
    float second = 0.0f;
    for (SWIGLU_INDEX_TYPE col = lane; col < FILTER_IFM_NUM; col += 32) {
        const float value = input[INPUT0_GET_INDEX(0, 0, col, 0)];
        const SWIGLU_INDEX_TYPE first_idx = GET_FILTER_INDEX(FILTER, 0, row, col, 0, 0);
        const SWIGLU_INDEX_TYPE second_idx = GET_FILTER_INDEX(FILTER, 0, row + SWIGLU_LENGTH, col, 0, 0);
        first = fma((float)weights[first_idx], value, first);
        second = fma((float)weights[second_idx], value, second);
    }
    first = sub_group_reduce_add(first);
    second = sub_group_reduce_add(second);
    if (lane == 0) {
        const float gate = SWIGLU_GATE_IDX == 0 ? first : second;
        const float up = SWIGLU_GATE_IDX == 0 ? second : first;
        output[OUTPUT_GET_INDEX(0, 0, row, 0)] = (gate / (1.0f + exp(-gate))) * up;
    }
}

#undef SWIGLU_INDEX_TYPE
