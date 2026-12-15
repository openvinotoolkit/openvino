// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

#define VLOAD  CAT(vload,  VEC_BLK_SIZE)
#define VSTORE CAT(vstore, VEC_BLK_SIZE)
#define INPUT_VEC_TYPE  MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_BLK_SIZE)
#define OUTPUT_VEC_TYPE MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_BLK_SIZE)

// Weighted reduction of the expert-major GEMM output back into token order.
//
// Input rows are grouped by expert, so the row holding the (token, k)-th expert output cannot be
// derived from the token id alone. `row_lut` is the host-built inverse of the gather order:
// row_lut[token * ACTIVE_EXPERTS + k] is that row, or negative when the pair is unused. It
// replaces the per-token linear search over the expert token lists.
KERNEL(moe_scatter_reduction_row_lut)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* expert_weights,
    const __global INPUT2_TYPE* row_lut,
#if RESCALE_DOWN_INPUT
    const __global float* routing_scale,
#endif
    __global OUTPUT_TYPE* output
)
{
    const uint token = (uint)get_group_id(0);
    const uint lane_base = (uint)get_local_id(0) * VEC_BLK_SIZE * BATCHES_PER_THREAD;

#if RESCALE_DOWN_INPUT
    float4 acc[BATCHES_PER_THREAD];
#else
    OUTPUT_VEC_TYPE acc[BATCHES_PER_THREAD];
#endif
    for (uint j = 0; j < BATCHES_PER_THREAD; j++) {
        acc[j] = TO_OUTPUT_TYPE(0);
    }

    for (uint k = 0; k < ACTIVE_EXPERTS; k++) {
        const int row = row_lut[token * ACTIVE_EXPERTS + k];
        if (row < 0)
            continue;

#if RESCALE_DOWN_INPUT
        const float expert_weight = convert_float(expert_weights[token * ACTIVE_EXPERTS + k]) * routing_scale[row];
#else
        const INPUT1_TYPE expert_weight = expert_weights[token * ACTIVE_EXPERTS + k];
#endif
        const uint in_base = (uint)row * HIDDEN_SIZE + lane_base;

        for (uint j = 0; j < BATCHES_PER_THREAD; j++) {
            INPUT_VEC_TYPE input_data = VLOAD(0, &input[in_base + j * VEC_BLK_SIZE]);
#if RESCALE_DOWN_INPUT
            acc[j] += convert_float4(input_data) * expert_weight;
#else
            input_data *= expert_weight;
            acc[j] += input_data;
#endif
        }
    }

    const uint out_base = token * HIDDEN_SIZE + lane_base;
    for (uint j = 0; j < BATCHES_PER_THREAD; j++) {
#if RESCALE_DOWN_INPUT
        VSTORE(convert_half4_rte(acc[j]), 0, &output[out_base + j * VEC_BLK_SIZE]);
#else
        VSTORE(acc[j], 0, &output[out_base + j * VEC_BLK_SIZE]);
#endif
    }
}
