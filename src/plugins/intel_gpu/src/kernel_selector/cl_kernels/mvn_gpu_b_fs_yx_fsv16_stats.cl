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

// Means are carried as unevaluated sums hi + lo (a work-item's shift plus its relative mean) and reductions work on
// differences to a reference partial, so relative means are never rounded to the ulp of the shift.
// f32 keeps a raw M2 scaled by 2^32, so contributions to a normal variance stay normal, and one pre-divided by the
// spatial size and 2^128 (both factors by rsqrt(size) * 2^-64) that stays finite even when the variance overflows;
// the raw one is used unless it overflowed.
// f32 means are kept in halved input units so differences of opposite extremes stay finite; M2_UNIT turns their
// squared products into raw M2 units.
#if INPUT0_TYPE_SIZE == 4
#   define TO_STAT(x) ((x) * 0.5f)
#   define FROM_STAT(x) ((x) * 2.f)
#   define M2_UNIT 0x1p34f
#   define RAW_TO_VAR 0x1p-32f
#   define SCALE_M2(x) ((x) * (rsqrt((float)ITEMS_NUM) * 0x1p-63f))
#else
#   define TO_STAT(x) (x)
#   define FROM_STAT(x) (x)
#   define M2_UNIT 1.f
#   define RAW_TO_VAR 1.f
#   define SCALE_M2(x) (x)
#endif
#define NSTATS 5

// Renormalizes hi + lo so that hi is the rounded sum and lo its exact error.
inline void FUNC(mvn_fsv16_two_sum)(float* hi, float* lo) {
    const float s = *hi + *lo;
    const float bh = s - *hi;
    *lo = (*hi - (s - bh)) + (*lo - bh);
    *hi = s;
}

inline void FUNC(mvn_fsv16_merge_stats)(float* n, float* hi, float* lo, float* m2, float* m2s,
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
    FUNC_CALL(mvn_fsv16_two_sum)(hi, lo);
    // n * frac <= min(n, nb): scale before squaring so an outlier cannot overflow d * d * n.
    const float w = (*n) * frac;
    const float ds = SCALE_M2(d);
    *m2 += m2b + (M2_UNIT * d) * (d * w);
    *m2s += m2sb + ds * (ds * w);
    *n = total;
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
    float m2s = 0.f;
    for (uint row = first_row; row < ITEMS_NUM; row += rows_step) {
        if (row + ROWS <= ITEMS_NUM) {
            MAKE_VECTOR_TYPE(INPUT0_TYPE, ROWS) v = BLOCK_READN(INPUT0_TYPE, ROWS, data + (size_t)row * FSV, 0);
            if (cnt == 0)
                shift = TO_STAT((float)v[0]);
            float bsum = 0.f;
            unroll_for (uint i = 0; i < ROWS; ++i)
                bsum += TO_STAT((float)v[i]) - shift;
            float bmean = bsum * (1.f / ROWS);
            if (isinf(bsum)) {
                bmean = 0.f;
                unroll_for (uint i = 0; i < ROWS; ++i)
                    bmean += (TO_STAT((float)v[i]) - shift) * (1.f / ROWS);
            }
            float bm2 = 0.f;
            float bm2s = 0.f;
            unroll_for (uint i = 0; i < ROWS; ++i) {
                const float d = (TO_STAT((float)v[i]) - shift) - bmean;
                bm2 = fma(M2_UNIT * d, d, bm2);
                bm2s = fma(SCALE_M2(d), SCALE_M2(d), bm2s);
            }
            const float frac = (float)ROWS / (float)(cnt + ROWS);
            const float d = bmean - mean;
            mean = fma(d, frac, mean);
            const float w = (float)cnt * frac;
            const float ds = SCALE_M2(d);
            m2 += bm2 + (cnt ? (M2_UNIT * d) * (d * w) : 0.f);
            m2s += bm2s + ds * (ds * w);
            cnt += ROWS;
        } else {
            if (cnt == 0)
                shift = TO_STAT((float)data[(size_t)row * FSV + lid]);
            for (uint r = row; r < ITEMS_NUM; ++r) {
                const float x = TO_STAT((float)data[(size_t)r * FSV + lid]) - shift;
                ++cnt;
                const float d = x - mean;
                mean += d / (float)cnt;
                m2 = fma(M2_UNIT * d, x - mean, m2);
                m2s = fma(SCALE_M2(d), SCALE_M2(x - mean), m2s);
            }
        }
    }
    const float n = (float)cnt;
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
            MAKE_VECTOR_TYPE(INPUT0_TYPE, ROWS) v = BLOCK_READN(INPUT0_TYPE, ROWS, data + (size_t)row * FSV, 0);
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
                shift = (float)data[(size_t)row * FSV + lid];
            for (uint r = row; r < ITEMS_NUM; ++r) {
                const float d = (float)data[(size_t)r * FSV + lid] - shift;
                sum += d;
                sq = fma(d, d, sq);
            }
            cnt += ITEMS_NUM - row;
        }
    }
    const float n = (float)cnt;
    const float mean = cnt ? sum / n : 0.f;
    const float m2 = fmax(sq - sum * mean, 0.f);
    const float m2s = 0.f;
#endif

    __local float slm[SG_NUM * FSV * NSTATS];
    {
        float hi = shift, lo = mean;
        FUNC_CALL(mvn_fsv16_two_sum)(&hi, &lo);
        __local float* s = slm + (sgid * FSV + lid) * NSTATS;
        s[0] = n;
        s[1] = hi;
        s[2] = lo;
        s[3] = m2;
        s[4] = m2s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint l = get_local_id(0);
    if (l < FSV) {
        // Two-pass combine relative to subgroup 0, which holds the group's first rows: no serial divisions.
        const float rh = slm[l * NSTATS + 1];
        const float rl = slm[l * NSTATS + 2];
        float gn = 0.f, weighted = 0.f;
        for (uint i = 0; i < SG_NUM; ++i) {
            const __local float* s = slm + (i * FSV + l) * NSTATS;
            gn += s[0];
            weighted = fma(s[0], (s[1] - rh) + (s[2] - rl), weighted);
        }
        float rel = gn > 0.f ? weighted / gn : 0.f;
#if INPUT0_TYPE_SIZE == 4
        // With f16 inputs |weighted| <= INT32_MAX * 2 * 65504, so it is always finite.
        if (!isfinite(weighted)) {
            const float inv_gn = 1.f / gn;
            rel = 0.f;
            for (uint i = 0; i < SG_NUM; ++i) {
                const __local float* s = slm + (i * FSV + l) * NSTATS;
                rel = fma(s[0] * inv_gn, (s[1] - rh) + (s[2] - rl), rel);
            }
        }
#endif
        float gm2 = 0.f, gm2s = 0.f;
        for (uint i = 0; i < SG_NUM; ++i) {
            const __local float* s = slm + (i * FSV + l) * NSTATS;
            const float d = ((s[1] - rh) + (s[2] - rl)) - rel;
            const float ds = SCALE_M2(d);
            gm2 += s[3] + (s[0] > 0.f ? (M2_UNIT * d) * (s[0] * d) : 0.f);
#if INPUT0_TYPE_SIZE == 4
            // The scaled M2 is only used for f32; it stays 0 for f16.
            gm2s += fma(s[0] * ds, ds, s[4]);
#endif
        }
        float gh = rh, gl = rl + rel;
        FUNC_CALL(mvn_fsv16_two_sum)(&gh, &gl);
        __global float* out = partial + ((flat_set * GROUPS + group) * FSV + l) * NSTATS;
        out[0] = gn;
        out[1] = gh;
        out[2] = gl;
        out[3] = gm2;
        out[4] = gm2s;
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
    const __global float* p = partial + (flat_set * GROUPS * FSV + lane) * NSTATS;
    const float rh = part < GROUPS ? p[part * FSV * NSTATS + 1] : 0.f;
    const float rl = part < GROUPS ? p[part * FSV * NSTATS + 2] : 0.f;
    float n = 0.f;
    float weighted = 0.f;
    for (uint g = part; g < GROUPS; g += FINALIZE_PARTS) {
        const __global float* s = p + g * FSV * NSTATS;
        n += s[0];
        weighted = fma(s[0], (s[1] - rh) + (s[2] - rl), weighted);
    }
    float rel = n > 0.f ? weighted / n : 0.f;
#if INPUT0_TYPE_SIZE == 4
    // With f16 inputs |weighted| <= INT32_MAX * 2 * 65504, so it is always finite.
    if (!isfinite(weighted)) {
        const float inv_n = 1.f / n;
        rel = 0.f;
        for (uint g = part; g < GROUPS; g += FINALIZE_PARTS) {
            const __global float* s = p + g * FSV * NSTATS;
            rel = fma(s[0] * inv_n, (s[1] - rh) + (s[2] - rl), rel);
        }
    }
#endif
    float m2 = 0.f, m2s = 0.f;
    for (uint g = part; g < GROUPS; g += FINALIZE_PARTS) {
        const __global float* s = p + g * FSV * NSTATS;
        const float d = ((s[1] - rh) + (s[2] - rl)) - rel;
        const float ds = SCALE_M2(d);
        m2 += s[3] + (s[0] > 0.f ? (M2_UNIT * d) * (s[0] * d) : 0.f);
#if INPUT0_TYPE_SIZE == 4
        // The scaled M2 is only used for f32; it stays 0 for f16.
        m2s += fma(s[0] * ds, ds, s[4]);
#endif
    }
    float hi = rh, lo = rl + rel;
    FUNC_CALL(mvn_fsv16_two_sum)(&hi, &lo);

    __local float slm[FINALIZE_PARTS * FSV * NSTATS];
    __local float* s = slm + (part * FSV + lane) * NSTATS;
    s[0] = n;
    s[1] = hi;
    s[2] = lo;
    s[3] = m2;
    s[4] = m2s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (part != 0)
        return;

    float tn = 0.f, th = 0.f, tl = 0.f, tm2 = 0.f, tm2s = 0.f;
    for (uint i = 0; i < FINALIZE_PARTS; ++i) {
        const __local float* t = slm + (i * FSV + lane) * NSTATS;
        FUNC_CALL(mvn_fsv16_merge_stats)(&tn, &th, &tl, &tm2, &tm2s, t[0], t[1], t[2], t[3], t[4]);
    }
    means[flat_set * FSV + lane] = FROM_STAT(th + tl);
#if INPUT0_TYPE_SIZE == 4
    // tm2s is the variance scaled by 2^-128; apply epsilon in that domain.
    if (isinf(tm2)) {
        const float vs = fmax(tm2s, 0.f);
#   if defined EPS_OUTSIDE_SQRT
        inv_variances[flat_set * FSV + lane] = (1.f / (sqrt(vs) + EPSILON * 0x1p-64f)) * 0x1p-64f;
#   else
        inv_variances[flat_set * FSV + lane] = rsqrt(vs + (EPSILON * 0x1p-64f) * 0x1p-64f) * 0x1p-64f;
#   endif
        return;
    }
#endif
    const float var = fmax(tm2 / ITEMS_NUM * RAW_TO_VAR, 0.f);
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
#undef NSTATS
#undef SCALE_M2
#undef TO_STAT
#undef FROM_STAT
#undef M2_UNIT
#undef RAW_TO_VAR
