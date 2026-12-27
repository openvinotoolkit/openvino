// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/sub_group_shuffle.cl"

// Within-channel MVN for dense channels-last (bzyxf) tensors, run as three kernels:
//   stats:     per work-group Welford (count, mean, M2), merged pairwise
//   finalize:  per (b, f) mean and inverse std
//   normalize: elementwise normalization + fused ops

#define F_NUM      INPUT0_FEATURE_NUM
#define S_SIZE     (INPUT0_SIZE_X * INPUT0_SIZE_Y * INPUT0_SIZE_Z)
#define IN_BATCH   (INPUT0_OFFSET + b * INPUT0_BATCH_PITCH)

#if MVN_KERNEL_STATS || MVN_KERNEL_FINALIZE

// f32 M2 can overflow while the channel variance is finite, so f32 accumulates M2 / S_SIZE, scaling each factor
// by rsqrt(S_SIZE) before multiplying; every partial then stays below the final variance.
#define SCALED_M2 (INPUT0_TYPE_SIZE == 4)
#define RSQRT_S   rsqrt((float)S_SIZE)

// mean + (x - mean) * w with one rounding; only when x - mean overflows (opposite extremes) is it formed at half scale.
inline float FUNC(mean_step)(float mean, float x, float w) {
    const float d = x - mean;
    return isinf(d) ? (mean * 0.5f + (x * 0.5f - mean * 0.5f) * w) * 2.f : mean + d * w;
}

// (x - mean) / sqrt(S_SIZE) without overflowing the difference.
inline float FUNC(scaled_diff)(float x, float mean) {
    const float d = x - mean;
    return isinf(d) ? (x * 0.5f - mean * 0.5f) * RSQRT_S * 2.f : d * RSQRT_S;
}

// Chan et al. merge of (count, mean, M2) accumulators; FUNC keeps it per kernel since SCALED_M2 depends on the type.
inline void FUNC(merge_stats)(float* n, float* mean, float* m2, float nb, float mb, float m2b) {
    const float total = *n + nb;
    if (total > 0.f) {
        const float frac = nb / total;
#if SCALED_M2
        const float ds = FUNC_CALL(scaled_diff)(mb, *mean);
        *mean = FUNC_CALL(mean_step)(*mean, mb, frac);
        *m2 += m2b + ds * (ds * ((*n) * frac));
#else
        const float d = mb - *mean;
        *mean += d * frac;
        // n * frac <= min(n, nb): scale before squaring so an outlier cannot overflow d * d * n.
        *m2 += m2b + d * (d * ((*n) * frac));
#endif
        *n = total;
    }
}

#endif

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

    float cnt = 0.f;
    float mean[F_NUM];
    float m2[F_NUM];
    unroll_for (uint f = 0; f < F_NUM; ++f) {
        mean[f] = 0.f;
        m2[f] = 0.f;
    }

    // Per-work-item Welford update.
    for (uint s = get_global_id(0); s < S_SIZE; s += GWS) {
        const __global INPUT0_TYPE* p = in_b + s * F_NUM;
        cnt += 1.f;
        const float rcp = 1.f / cnt;
        unroll_for (uint f = 0; f < F_NUM; ++f) {
            const float v = (float)p[f];
#if SCALED_M2
            const float ds = FUNC_CALL(scaled_diff)(v, mean[f]);
            mean[f] = FUNC_CALL(mean_step)(mean[f], v, rcp);
            m2[f] = fma(ds, FUNC_CALL(scaled_diff)(v, mean[f]), m2[f]);
#else
            const float d = v - mean[f];
            mean[f] += d * rcp;
            m2[f] = fma(d, v - mean[f], m2[f]);
#endif
        }
    }

    __local float slm[SG_NUM * F_NUM * 3];
    unroll_for (uint f = 0; f < F_NUM; ++f) {
        float n = cnt;
        float m = mean[f];
        float q = m2[f];
        for (uint off = SIMD / 2; off > 0; off >>= 1) {
            FUNC_CALL(merge_stats)(&n, &m, &q, _sub_group_shuffle(n, sglid ^ off), _sub_group_shuffle(m, sglid ^ off),
                                   _sub_group_shuffle(q, sglid ^ off));
        }
        if (sglid == 0) {
            slm[(sgid * F_NUM + f) * 3] = n;
            slm[(sgid * F_NUM + f) * 3 + 1] = m;
            slm[(sgid * F_NUM + f) * 3 + 2] = q;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint lid = get_local_id(0);
    if (lid < F_NUM) {
        float n = 0.f, m = 0.f, q = 0.f;
        for (uint i = 0; i < SG_NUM; ++i) {
            const uint idx = (i * F_NUM + lid) * 3;
            FUNC_CALL(merge_stats)(&n, &m, &q, slm[idx], slm[idx + 1], slm[idx + 2]);
        }
        const uint out = ((b * GROUPS + group) * F_NUM + lid) * 3;
        partial[out] = n;
        partial[out + 1] = m;
        partial[out + 2] = q;
    }
}

#elif MVN_KERNEL_FINALIZE

KERNEL(mvn_bzyxf_finalize)(const __global INPUT0_TYPE* input, const __global float* partial, __global float* stats) {
    const uint f = get_global_id(0);
    const uint b = get_global_id(1);

    float n = 0.f, mean = 0.f, m2 = 0.f;
    for (uint g = 0; g < GROUPS; ++g) {
        const uint idx = ((b * GROUPS + g) * F_NUM + f) * 3;
        FUNC_CALL(merge_stats)(&n, &mean, &m2, partial[idx], partial[idx + 1], partial[idx + 2]);
    }
#if SCALED_M2
    const float var = fmax(m2, 0.f);
#else
    const float var = fmax(m2 / S_SIZE, 0.f);
#endif

    stats[(b * F_NUM + f) * 2] = mean;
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
#undef SCALED_M2
#undef RSQRT_S
