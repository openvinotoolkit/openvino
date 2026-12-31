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
#define IN_BATCH   (INPUT0_OFFSET + (size_t)b * INPUT0_BATCH_PITCH)

#if MVN_KERNEL_STATS || MVN_KERNEL_FINALIZE

// Means are kept as unevaluated sums hi + lo: each work-item runs Welford on x minus its first value and merges
// renormalize with an exact two-sum, so rounding follows the spread of the data rather than the ulp of its magnitude.
// f32 works on x / 2, so differences of opposite extremes cannot overflow, and keeps two M2 accumulators: a raw one
// scaled by 2^32, so contributions to a normal variance stay normal, and one scaled by 2^-128 / S_SIZE that cannot
// overflow. The raw one is used unless it overflowed, in which case scaled-away contributions are negligible.
#define SCALED_M2 (INPUT0_TYPE_SIZE == 4)
#if SCALED_M2
#   define TO_STAT(x)    ((x) * 0.5f)
#   define FROM_STAT(m)  ((m) * 2.f)
#   define RAW_UNIT      0x1p34f
#   define M2_PROD(a, b) (((a) * (rsqrt((float)S_SIZE) * 0x1p-63f)) * ((b) * (rsqrt((float)S_SIZE) * 0x1p-63f)))
#else
#   define TO_STAT(x)    (x)
#   define FROM_STAT(m)  (m)
#   define RAW_UNIT      1.f
#endif

// Renormalizes hi + lo so that hi is the rounded sum and lo its exact error.
inline void FUNC(two_sum)(float* hi, float* lo) {
    const float s = *hi + *lo;
    const float bh = s - *hi;
    *lo = (*hi - (s - bh)) + (*lo - bh);
    *hi = s;
}

// Chan et al. merge of (count, mean = hi + lo, raw M2, scaled M2) accumulators; FUNC keeps it per kernel since
// SCALED_M2 depends on the type.
inline void FUNC(merge_stats)(float* n, float* hi, float* lo, float* m2, float* m2s,
                              float nb, float hb, float lb, float m2b, float m2sb) {
    if (nb == 0.f)
        return;
    if (*n == 0.f) {
        *n = nb;
        *hi = hb;
        *lo = lb;
        *m2 = m2b;
        *m2s = m2sb;
        return;
    }
    const float total = *n + nb;
    const float frac = nb / total;
    const float d = (hb - *hi) + (lb - *lo);
    *lo += d * frac;
    FUNC_CALL(two_sum)(hi, lo);
    // n * frac <= min(n, nb): scale before squaring so an outlier cannot overflow d * d * n.
    const float w = (*n) * frac;
    *m2 += m2b + (RAW_UNIT * d) * (d * w);
#if SCALED_M2
    const float ds = d * (sqrt(w / (float)S_SIZE) * 0x1p-63f);
    *m2s += m2sb + ds * ds;
#endif
    *n = total;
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
    float mean_lo[F_NUM];
    float m2[F_NUM];
#if SCALED_M2
    float m2s[F_NUM];
#endif
    unroll_for (uint f = 0; f < F_NUM; ++f) {
        mean[f] = 0.f;
        mean_lo[f] = 0.f;
        m2[f] = 0.f;
#if SCALED_M2
        m2s[f] = 0.f;
#endif
    }

    // Per-work-item Welford update on x minus the work-item's first value. The mean is kept as mean + mean_lo, since
    // with the group cap a work-item can see thousands of values and uncompensated rounding would bias it.
    const __global INPUT0_TYPE* first = in_b + (size_t)min((uint)get_global_id(0), (uint)S_SIZE - 1) * F_NUM;
    for (uint s = get_global_id(0); s < S_SIZE; s += GWS) {
        const __global INPUT0_TYPE* p = in_b + (size_t)s * F_NUM;
        cnt += 1.f;
        const float rcp = 1.f / cnt;
        unroll_for (uint f = 0; f < F_NUM; ++f) {
            const float y = TO_STAT((float)p[f]) - TO_STAT((float)first[f]);
            const float d = (y - mean[f]) - mean_lo[f];
            float err = d * rcp;
            FUNC_CALL(two_sum)(&mean[f], &err);
            mean_lo[f] += err;
            const float e = (y - mean[f]) - mean_lo[f];
            m2[f] = fma(RAW_UNIT * d, e, m2[f]);
#if SCALED_M2
            m2s[f] += M2_PROD(d, e);
#endif
        }
    }

    __local float slm[SG_NUM * F_NUM * 5];
    unroll_for (uint f = 0; f < F_NUM; ++f) {
        float n = cnt;
        float h = TO_STAT((float)first[f]);
        float l = mean[f];
        float q = m2[f];
#if SCALED_M2
        float qs = m2s[f];
#else
        float qs = 0.f;
#endif
        FUNC_CALL(two_sum)(&h, &l);
        l += mean_lo[f];
        for (uint off = SIMD / 2; off > 0; off >>= 1) {
            FUNC_CALL(merge_stats)(&n, &h, &l, &q, &qs, _sub_group_shuffle(n, sglid ^ off),
                                   _sub_group_shuffle(h, sglid ^ off), _sub_group_shuffle(l, sglid ^ off),
                                   _sub_group_shuffle(q, sglid ^ off), _sub_group_shuffle(qs, sglid ^ off));
        }
        if (sglid == 0) {
            slm[(sgid * F_NUM + f) * 5] = n;
            slm[(sgid * F_NUM + f) * 5 + 1] = h;
            slm[(sgid * F_NUM + f) * 5 + 2] = l;
            slm[(sgid * F_NUM + f) * 5 + 3] = q;
            slm[(sgid * F_NUM + f) * 5 + 4] = qs;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint lid = get_local_id(0);
    if (lid < F_NUM) {
        float n = 0.f, h = 0.f, l = 0.f, q = 0.f, qs = 0.f;
        for (uint i = 0; i < SG_NUM; ++i) {
            const uint idx = (i * F_NUM + lid) * 5;
            FUNC_CALL(merge_stats)(&n, &h, &l, &q, &qs, slm[idx], slm[idx + 1], slm[idx + 2], slm[idx + 3], slm[idx + 4]);
        }
        const uint out = ((b * GROUPS + group) * F_NUM + lid) * 5;
        partial[out] = n;
        partial[out + 1] = h;
        partial[out + 2] = l;
        partial[out + 3] = q;
        partial[out + 4] = qs;
    }
}

#elif MVN_KERNEL_FINALIZE

KERNEL(mvn_bzyxf_finalize)(const __global INPUT0_TYPE* input, const __global float* partial, __global float* stats) {
    const uint f = get_global_id(0);
    const uint b = get_global_id(1);

    float n = 0.f, h = 0.f, l = 0.f, m2 = 0.f, m2s = 0.f;
    for (uint g = 0; g < GROUPS; ++g) {
        const uint idx = ((b * GROUPS + g) * F_NUM + f) * 5;
        FUNC_CALL(merge_stats)(&n, &h, &l, &m2, &m2s, partial[idx], partial[idx + 1], partial[idx + 2], partial[idx + 3],
                               partial[idx + 4]);
    }
    // var is the variance times unit^2. The m2s fallback (unit 2^-64) has an inverse std that is only normal while
    // scaled, so its unit is carried into normalization; otherwise unit 2^16 keeps tiny variances normal, unless
    // epsilon is too large to scale, which makes them negligible.
#if SCALED_M2
    const bool scaled = isinf(m2);
    const bool up = !scaled && EPSILON < 0x1p64f;
    const float var = fmax(scaled ? m2s : (up ? m2 / S_SIZE : (m2 / S_SIZE) * 0x1p-32f), 0.f);
    const float unit = scaled ? 0x1p-64f : up ? 0x1p16f : 1.f;
    const float out_unit = scaled ? unit : 1.f;
#else
    const float var = fmax(m2 / S_SIZE, 0.f);
    const float unit = 1.f;
    const float out_unit = 1.f;
#endif

    const uint idx = (b * F_NUM + f) * 3;
    stats[idx] = FROM_STAT(h + l);
#if NORMALIZE_VARIANCE
#   if defined EPS_OUTSIDE_SQRT
    stats[idx + 1] = (1.f / (sqrt(var) + EPSILON * unit)) * (unit / out_unit);
#   else
    stats[idx + 1] = rsqrt(var + (EPSILON * unit) * unit) * (unit / out_unit);
#   endif
    stats[idx + 2] = out_unit;
#else
    stats[idx + 1] = 1.f;
    stats[idx + 2] = 1.f;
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

    const size_t in_idx = IN_BATCH + (size_t)s * F_NUM;
    const size_t out_idx = OUTPUT_OFFSET + (size_t)b * OUTPUT_BATCH_PITCH + (size_t)s * F_NUM;

    unroll_for (uint f = 0; f < F_NUM; ++f) {
        const float mean = stats[(b * F_NUM + f) * 3];
        const float inv_std = stats[(b * F_NUM + f) * 3 + 1];
        const float unit = stats[(b * F_NUM + f) * 3 + 2];
        const float v = (float)input[in_idx + f];
        const float d = v - mean;
        // Opposite extremes overflow v - mean while the normalized value is finite.
        ACTIVATION_TYPE result = TO_ACTIVATION_TYPE(
            isinf(d) ? (((v * 0.5f - mean * 0.5f) * inv_std) * unit) * 2.f : (d * inv_std) * unit);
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
#undef TO_STAT
#undef FROM_STAT
#undef RAW_UNIT
#undef M2_PROD
