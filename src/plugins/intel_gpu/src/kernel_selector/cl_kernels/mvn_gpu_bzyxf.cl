// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

// Within-channel MVN for dense channels-last (bzyxf) tensors, run as three kernels:
//   stats:     per work-group partial sum / sum of squares, shifted by the first voxel for stability
//   finalize:  per (b, f) mean and inverse std
//   normalize: elementwise normalization + fused ops

#define F_NUM      INPUT0_FEATURE_NUM
#define S_SIZE     (INPUT0_SIZE_X * INPUT0_SIZE_Y * INPUT0_SIZE_Z)
#define IN_BATCH   (INPUT0_OFFSET + b * INPUT0_BATCH_PITCH)

#if MVN_KERNEL_STATS

#define SG_NUM (LWS / SIMD)

REQD_SUB_GROUP_SIZE(SIMD)
__attribute__((reqd_work_group_size(LWS, 1, 1)))
KERNEL(mvn_bzyxf_stats)(const __global INPUT0_TYPE* input, __global float* partial) {
    const uint b = get_global_id(1);
    const uint group = get_group_id(0);
    const uint sgid = get_sub_group_id();
    const uint sglid = get_sub_group_local_id();
    const __global INPUT0_TYPE* in_b = input + IN_BATCH;

    float shift[F_NUM];
    float sum[F_NUM];
    float sq[F_NUM];
    unroll_for (uint f = 0; f < F_NUM; ++f) {
        shift[f] = (float)in_b[f];
        sum[f] = 0.f;
        sq[f] = 0.f;
    }

    for (uint s = get_global_id(0); s < S_SIZE; s += GWS) {
        const __global INPUT0_TYPE* p = in_b + s * F_NUM;
        unroll_for (uint f = 0; f < F_NUM; ++f) {
            const float v = (float)p[f] - shift[f];
            sum[f] += v;
            sq[f] = fma(v, v, sq[f]);
        }
    }

    __local float slm[SG_NUM * F_NUM * 2];
    unroll_for (uint f = 0; f < F_NUM; ++f) {
        const float s_sum = sub_group_reduce_add(sum[f]);
        const float s_sq = sub_group_reduce_add(sq[f]);
        if (sglid == 0) {
            slm[(sgid * F_NUM + f) * 2] = s_sum;
            slm[(sgid * F_NUM + f) * 2 + 1] = s_sq;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint lid = get_local_id(0);
    if (lid < F_NUM * 2) {
        float acc = 0.f;
        for (uint i = 0; i < SG_NUM; ++i)
            acc += slm[i * F_NUM * 2 + lid];
        partial[(b * GROUPS + group) * F_NUM * 2 + lid] = acc;
    }
}

#elif MVN_KERNEL_FINALIZE

KERNEL(mvn_bzyxf_finalize)(const __global INPUT0_TYPE* input, const __global float* partial, __global float* stats) {
    const uint f = get_global_id(0);
    const uint b = get_global_id(1);

    float sum = 0.f;
    float sq = 0.f;
    for (uint g = 0; g < GROUPS; ++g) {
        sum += partial[((b * GROUPS + g) * F_NUM + f) * 2];
        sq += partial[((b * GROUPS + g) * F_NUM + f) * 2 + 1];
    }
    const float shifted_mean = sum / S_SIZE;
    const float var = fmax(sq / S_SIZE - shifted_mean * shifted_mean, 0.f);

    stats[(b * F_NUM + f) * 2] = shifted_mean + (float)input[IN_BATCH + f];
#if NORMALIZE_VARIANCE
#   if defined EPS_OUTSIDE_SQRT
    stats[(b * F_NUM + f) * 2 + 1] = 1.f / (sqrt(var) + EPSILON);
#   else
    stats[(b * F_NUM + f) * 2 + 1] = rsqrt(var + EPSILON);
#   endif
#else
    stats[(b * F_NUM + f) * 2 + 1] = 1.f;
#endif
}

#elif MVN_KERNEL_NORMALIZE

KERNEL(mvn_bzyxf_normalize)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* restrict output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
    , const __global float* stats
) {
    const uint s = get_global_id(0);
    const uint b = get_global_id(1);
    const uint x = s % INPUT0_SIZE_X;
    const uint y = (s / INPUT0_SIZE_X) % INPUT0_SIZE_Y;
    const uint z = s / (INPUT0_SIZE_X * INPUT0_SIZE_Y);

    const uint in_idx = IN_BATCH + s * F_NUM;
    const uint out_idx = OUTPUT_OFFSET + b * OUTPUT_BATCH_PITCH + s * F_NUM;

    unroll_for (uint f = 0; f < F_NUM; ++f) {
        const float mean = stats[(b * F_NUM + f) * 2];
        const float inv_std = stats[(b * F_NUM + f) * 2 + 1];
        ACTIVATION_TYPE result = TO_ACTIVATION_TYPE(((float)input[in_idx + f] - mean) * inv_std);
#if HAS_FUSED_OPS
        FUSED_OPS;
        output[out_idx + f] = FUSED_OPS_RESULT;
#else
        output[out_idx + f] = TO_OUTPUT_TYPE(ACTIVATION(result, ACTIVATION_PARAMS));
#endif
    }
}

#endif

#undef F_NUM
#undef S_SIZE
#undef IN_BATCH
#undef SG_NUM
