// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/sub_group_block_read.cl"

// Single-pass statistics for within-channel MVN on b_fs_(z)yx_fsv16 inputs.
// Lane = channel inside the 16-feature block; (count, mean, M2) accumulators are merged with Chan's formula.
// The results feed mvn_gpu_b_fs_yx_fsv16 mvn_final with PRECALC_MEAN / PRECALC_VARIANCE.

#define FSV 16
#define ROWS 8
#define SG_NUM (LWS / SIMD)

#if INPUT0_DIMS == 5
#   define DATA_SET_OFFSET(b, f) INPUT0_GET_INDEX(b, f, 0, 0, 0)
#else
#   define DATA_SET_OFFSET(b, f) INPUT0_GET_INDEX(b, f, 0, 0)
#endif

// f32 partial means are combined relative to one partial's mean, so equal means stay exact.
// f32 M2 terms are pre-divided by the full spatial size (both factors by rsqrt) so sparse outliers cannot overflow.
#if INPUT0_TYPE_SIZE == 4
#   define REF_MEAN(n, mean) ((n) > 0.f ? (mean) : 0.f)
#   define SCALE_M2(x) ((x) * rsqrt((float)ITEMS_NUM))
#else
#   define REF_MEAN(n, mean) 0.f
#   define SCALE_M2(x) (x)
#endif

inline void FUNC(mvn_fsv16_merge_stats)(float* n, float* mean, float* m2, float nb, float mb, float m2b) {
    const float total = *n + nb;
    if (total > 0.f) {
        const float frac = nb / total;
        const float d = mb - *mean;
        *mean += d * frac;
        // n * frac <= min(n, nb): scale before squaring so an outlier cannot overflow d * d * n.
        const float ds = SCALE_M2(d);
        *m2 += m2b + ds * (ds * ((*n) * frac));
        *n = total;
    }
}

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

    const uint first_row = (group * SG_NUM + sgid) * ROWS;
    const uint rows_step = GROUPS * SG_NUM * ROWS;
    uint cnt = 0;
#if INPUT0_TYPE_SIZE == 4
    // f32 outliers can overflow shifted square sums, so merge per-block centered (mean, M2) instead.
    // Means are tracked relative to this work-item's first value so a constant channel yields its exact value.
    float shift = 0.f;
    float mean = 0.f;
    float m2 = 0.f;
    for (uint row = first_row; row < ITEMS_NUM; row += rows_step) {
        if (row + ROWS <= ITEMS_NUM) {
            MAKE_VECTOR_TYPE(INPUT0_TYPE, ROWS) v = BLOCK_READN(INPUT0_TYPE, ROWS, data, row * FSV);
            if (cnt == 0)
                shift = (float)v[0];
            float bsum = 0.f;
            unroll_for (uint i = 0; i < ROWS; ++i)
                bsum += (float)v[i] - shift;
            const float bmean = bsum * (1.f / ROWS);
            float bm2 = 0.f;
            unroll_for (uint i = 0; i < ROWS; ++i) {
                const float d = SCALE_M2(((float)v[i] - shift) - bmean);
                bm2 = fma(d, d, bm2);
            }
            const float frac = (float)ROWS / (float)(cnt + ROWS);
            const float d = bmean - mean;
            mean = fma(d, frac, mean);
            const float ds = SCALE_M2(d);
            m2 += bm2 + ds * (ds * ((float)cnt * frac));
            cnt += ROWS;
        } else {
            if (cnt == 0)
                shift = (float)data[row * FSV + lid];
            for (uint r = row; r < ITEMS_NUM; ++r) {
                const float x = (float)data[r * FSV + lid] - shift;
                ++cnt;
                const float d = x - mean;
                mean += d / (float)cnt;
                m2 = fma(SCALE_M2(d), SCALE_M2(x - mean), m2);
            }
        }
    }
    const float n = (float)cnt;
    mean += shift;
#else
    // f16 inputs are at most 65504, so these shifted square sums cannot overflow.
    // Shift by this work-item's own first value: its variance is then >= shift_error^2 / n,
    // so the cancellation in sq - sum^2 / n is bounded by the per-work-item row count.
    // The shift is taken from the first loaded block to avoid a dependent scalar load.
    float shift = 0.f;
    float sum = 0.f;
    float sq = 0.f;

    for (uint row = first_row; row < ITEMS_NUM; row += rows_step) {
        if (row + ROWS <= ITEMS_NUM) {
            MAKE_VECTOR_TYPE(INPUT0_TYPE, ROWS) v = BLOCK_READN(INPUT0_TYPE, ROWS, data, row * FSV);
            if (cnt == 0)
                shift = (float)v[0];
            unroll_for (uint i = 0; i < ROWS; ++i) {
                const float d = (float)v[i] - shift;
                sum += d;
                sq = fma(d, d, sq);
            }
            cnt += ROWS;
        } else {
            if (cnt == 0)
                shift = (float)data[row * FSV + lid];
            for (uint r = row; r < ITEMS_NUM; ++r) {
                const float d = (float)data[r * FSV + lid] - shift;
                sum += d;
                sq = fma(d, d, sq);
            }
            cnt += ITEMS_NUM - row;
        }
    }
    const float n = (float)cnt;
    const float shifted_mean = cnt ? sum / n : 0.f;
    const float mean = shift + shifted_mean;
    const float m2 = fmax(sq - sum * shifted_mean, 0.f);
#endif

    __local float slm[SG_NUM * FSV * 3];
    slm[(sgid * FSV + lid) * 3] = n;
    slm[(sgid * FSV + lid) * 3 + 1] = mean;
    slm[(sgid * FSV + lid) * 3 + 2] = m2;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint l = get_local_id(0);
    if (l < FSV) {
        // Two-pass combine: no serial divisions across SG_NUM.
        const float ref = REF_MEAN(slm[l * 3], slm[l * 3 + 1]);
        float gn = 0.f, weighted = 0.f;
        for (uint i = 0; i < SG_NUM; ++i) {
            const uint idx = (i * FSV + l) * 3;
            gn += slm[idx];
            weighted = fma(slm[idx], slm[idx + 1] - ref, weighted);
        }
        const float gmean = gn > 0.f ? ref + weighted / gn : 0.f;
        float gm2 = 0.f;
        for (uint i = 0; i < SG_NUM; ++i) {
            const uint idx = (i * FSV + l) * 3;
            const float d = SCALE_M2(slm[idx + 1] - gmean);
            gm2 += fma(slm[idx] * d, d, slm[idx + 2]);
        }
        const uint out = ((flat_set * GROUPS + group) * FSV + l) * 3;
        partial[out] = gn;
        partial[out + 1] = gmean;
        partial[out + 2] = gm2;
    }
}

#elif MVN_KERNEL_STATS_FINALIZE

KERNEL(mvn_fsv16_stats_finalize)(const __global INPUT0_TYPE* input,
                                 const __global float* partial,
                                 __global float* means,
                                 __global float* inv_variances) {
    const uint lane = get_local_id(0);
    const uint part = get_local_id(1);
    const uint f_block = get_group_id(0);
    const uint b = get_global_id(2);
    const uint flat_set = b * CEIL_DIV(INPUT0_FEATURE_NUM, FSV) + f_block;

    // Each part combines a strided slice of the group partials in two passes (no serial divisions).
    const __global float* p = partial + (flat_set * GROUPS * FSV + lane) * 3;
    const float ref = part < GROUPS ? REF_MEAN(p[part * FSV * 3], p[part * FSV * 3 + 1]) : 0.f;
    float n = 0.f;
    float weighted = 0.f;
    for (uint g = part; g < GROUPS; g += FINALIZE_PARTS) {
        n += p[g * FSV * 3];
        weighted = fma(p[g * FSV * 3], p[g * FSV * 3 + 1] - ref, weighted);
    }
    const float mean = n > 0.f ? ref + weighted / n : 0.f;
    float m2 = 0.f;
    for (uint g = part; g < GROUPS; g += FINALIZE_PARTS) {
        const float d = SCALE_M2(p[g * FSV * 3 + 1] - mean);
        m2 += fma(p[g * FSV * 3] * d, d, p[g * FSV * 3 + 2]);
    }

    __local float slm[FINALIZE_PARTS * FSV * 3];
    slm[(part * FSV + lane) * 3] = n;
    slm[(part * FSV + lane) * 3 + 1] = mean;
    slm[(part * FSV + lane) * 3 + 2] = m2;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (part != 0)
        return;

    float tn = 0.f, tmean = 0.f, tm2 = 0.f;
    for (uint i = 0; i < FINALIZE_PARTS; ++i) {
        const uint idx = (i * FSV + lane) * 3;
        FUNC_CALL(mvn_fsv16_merge_stats)(&tn, &tmean, &tm2, slm[idx], slm[idx + 1], slm[idx + 2]);
    }
#if INPUT0_TYPE_SIZE == 4
    const float var = fmax(tm2, 0.f);
#else
    const float var = fmax(tm2 / ITEMS_NUM, 0.f);
#endif

    means[flat_set * FSV + lane] = tmean;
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
#undef REF_MEAN
#undef SCALE_M2
