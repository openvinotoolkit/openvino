// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/sub_group_block_read.cl"

// Single-pass statistics for within-channel MVN on b_fs_(z)yx_fsv16 inputs.
// Lane = channel inside the 16-feature block; sums are shifted by the first voxel for f32 stability.
// The results feed mvn_gpu_b_fs_yx_fsv16 mvn_final with PRECALC_MEAN / PRECALC_VARIANCE.

#define FSV 16
#define ROWS 8
#define SG_NUM (LWS / SIMD)

#if INPUT0_DIMS == 5
#   define DATA_SET_OFFSET(b, f) INPUT0_GET_INDEX(b, f, 0, 0, 0)
#else
#   define DATA_SET_OFFSET(b, f) INPUT0_GET_INDEX(b, f, 0, 0)
#endif

#if MVN_KERNEL_STATS

REQD_SUB_GROUP_SIZE(SIMD)
__attribute__((reqd_work_group_size(LWS, 1, 1)))
KERNEL(mvn_fsv16_stats)(const __global INPUT0_TYPE* input, __global float* partial) {
    const uint b = get_global_id(2);
    const uint f_block = get_global_id(1);
    const uint group = get_group_id(0);
    const uint sgid = get_sub_group_id();
    const uint lid = get_sub_group_local_id();
    const uint flat_set = b * CEIL_DIV(INPUT0_FEATURE_NUM, FSV) + f_block;

    const __global INPUT0_TYPE* data = input + DATA_SET_OFFSET(b, f_block * FSV);
    const float shift = (float)data[lid];

    float sum = 0.f;
    float sq = 0.f;

    const uint rows_step = GROUPS * SG_NUM * ROWS;
    for (uint row = (group * SG_NUM + sgid) * ROWS; row < ITEMS_NUM; row += rows_step) {
        if (row + ROWS <= ITEMS_NUM) {
            MAKE_VECTOR_TYPE(INPUT0_TYPE, ROWS) v = BLOCK_READN(INPUT0_TYPE, ROWS, data, row * FSV);
            unroll_for (uint i = 0; i < ROWS; ++i) {
                const float d = (float)v[i] - shift;
                sum += d;
                sq = fma(d, d, sq);
            }
        } else {
            for (uint r = row; r < ITEMS_NUM; ++r) {
                const float d = (float)data[r * FSV + lid] - shift;
                sum += d;
                sq = fma(d, d, sq);
            }
        }
    }

    __local float slm[SG_NUM * FSV * 2];
    slm[(sgid * FSV + lid) * 2] = sum;
    slm[(sgid * FSV + lid) * 2 + 1] = sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint l = get_local_id(0);
    if (l < FSV * 2) {
        float acc = 0.f;
        for (uint i = 0; i < SG_NUM; ++i)
            acc += slm[i * FSV * 2 + l];
        partial[(flat_set * GROUPS + group) * FSV * 2 + l] = acc;
    }
}

#elif MVN_KERNEL_STATS_FINALIZE

KERNEL(mvn_fsv16_stats_finalize)(const __global INPUT0_TYPE* input,
                                 const __global float* partial,
                                 __global float* means,
                                 __global float* inv_variances) {
    const uint lane = get_global_id(0) % FSV;
    const uint f_block = get_global_id(0) / FSV;
    const uint b = get_global_id(1);
    const uint flat_set = b * CEIL_DIV(INPUT0_FEATURE_NUM, FSV) + f_block;

    float sum = 0.f;
    float sq = 0.f;
    for (uint g = 0; g < GROUPS; ++g) {
        sum += partial[((flat_set * GROUPS + g) * FSV + lane) * 2];
        sq += partial[((flat_set * GROUPS + g) * FSV + lane) * 2 + 1];
    }
    const float shifted_mean = sum / ITEMS_NUM;
    const float var = fmax(sq / ITEMS_NUM - shifted_mean * shifted_mean, 0.f);

    means[flat_set * FSV + lane] = shifted_mean + (float)input[DATA_SET_OFFSET(b, f_block * FSV) + lane];
#if defined EPS_OUTSIDE_SQRT
    inv_variances[flat_set * FSV + lane] = 1.f / (sqrt(var) + EPSILON);
#else
    inv_variances[flat_set * FSV + lane] = rsqrt(var + EPSILON);
#endif
}

#endif

#undef FSV
#undef ROWS
#undef SG_NUM
#undef DATA_SET_OFFSET
