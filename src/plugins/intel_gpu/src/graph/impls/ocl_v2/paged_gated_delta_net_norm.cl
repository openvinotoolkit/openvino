// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Gated RMS norm of the paged gated delta net output o, in place, per (token, value head) row of V_HEAD_DIM values:
//   out = o * rsqrt(mean(o^2) + NORM_EPS) * gamma * sigmoid(z)
// z is a view of a wider projection (the z crop of the horizontally fused FC output), read at z_offset + token * z_token_stride.
// One subgroup owns one row, so a row needs no barrier.
//
// JIT: V_HEAD_NUM, V_HEAD_DIM, NORM_EPS, SUBGROUP_SIZE
// Dispatch: gws = [SUBGROUP_SIZE, V_HEAD_NUM, tokens], lws = [SUBGROUP_SIZE, 1, 1]

#include "include/batch_headers/common.cl"
#include "include/batch_headers/sub_group_shuffle.cl"

#if (V_HEAD_DIM % SUBGROUP_SIZE) != 0
#    error "paged_gated_delta_net_norm requires V_HEAD_DIM divisible by SUBGROUP_SIZE"
#endif

#define NORM_ELEMS_PER_LANE (V_HEAD_DIM / SUBGROUP_SIZE)

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(paged_gated_delta_net_norm)
(const __global INPUT13_TYPE* gamma,
 const __global INPUT14_TYPE* z,
 __global OUTPUT_TYPE* output,
 int z_token_stride,
 int z_offset) {
    const int lid = get_sub_group_local_id();
    const int h = get_global_id(1);
    const int token = get_global_id(2);

    const int row = (token * V_HEAD_NUM + h) * V_HEAD_DIM;
    const int z_row = z_offset + token * z_token_stride + h * V_HEAD_DIM;

    float x[NORM_ELEMS_PER_LANE];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < NORM_ELEMS_PER_LANE; j++) {
        x[j] = convert_float(output[row + j * SUBGROUP_SIZE + lid]);
        sum = fma(x[j], x[j], sum);
    }
    sum = sub_group_reduce_add(sum);
    const float scale = rsqrt(sum / V_HEAD_DIM + NORM_EPS);

#pragma unroll
    for (int j = 0; j < NORM_ELEMS_PER_LANE; j++) {
        const int d = j * SUBGROUP_SIZE + lid;
        const float g = convert_float(gamma[d]);
        const float zv = convert_float(z[z_row + d]);
        const float gate = 1.0f / (1.0f + exp(-zv));
        output[row + d] = TO_OUTPUT_TYPE(x[j] * scale * g * gate);
    }
}
