// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Zero-reorder plain-[N, K] M=1 weight-only quantized GEMV kernel for discrete Xe3p (CRI).
// Entry point starts with `gemm_gemv_woq_opt` so device-timing tools classify it under `gemm`.

#include "include/batch_headers/common.cl"

#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifdef cl_intel_subgroup_local_block_io
#pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#endif

#include "include/batch_headers/sub_group_block_read.cl"

#ifndef GEMV_SIMD
#define GEMV_SIMD 16
#endif

#ifndef FAST_SIMD32_U4
#define FAST_SIMD32_U4 0
#endif

#ifndef U4_PREFETCH_U
#define U4_PREFETCH_U 1
#endif

#if (GEMV_SIMD == 16) && (WEI_BITS == 4) && USE_SLM_X && ((K_SIZE % 128) == 0) && ((K_PER_SLICE % 128) == 0)
    #define USE_SLM_TRANSPOSED_U4 1
#else
    #define USE_SLM_TRANSPOSED_U4 0
#endif

#define WGN_ROWS (WGN_SG * ROWS_PER_SG)
#define G_TOTAL  (K_SIZE / SCALE_GROUP_SIZE)

#if INPUT_IS_BF16
    #define act_raw_t  ushort
    #define act_raw4_t ushort4
    #define act_raw8_t ushort8
    inline float FUNC(cvt_act_to_f32)(ushort v) {
        return as_float(((uint)v) << 16);
    }
#else
    #define act_raw_t  half
    #define act_raw4_t half4
    #define act_raw8_t half8
    inline float FUNC(cvt_act_to_f32)(half v) {
        return (float)v;
    }
#endif

#if SCALE_DT_MODE == 0
    #define scale_raw_t half
    inline float FUNC(cvt_scale_to_f32)(half v) { return (float)v; }
#elif SCALE_DT_MODE == 1
    #define scale_raw_t ushort
    inline float FUNC(cvt_scale_to_f32)(ushort v) { return as_float(((uint)v) << 16); }
#else
    #define scale_raw_t float
    inline float FUNC(cvt_scale_to_f32)(float v) { return v; }
#endif

#if BIAS_DT_MODE == 0
    #define bias_raw_t half
    inline float FUNC(cvt_bias_to_f32)(half v) { return (float)v; }
#elif BIAS_DT_MODE == 1
    #define bias_raw_t ushort
    inline float FUNC(cvt_bias_to_f32)(ushort v) { return as_float(((uint)v) << 16); }
#else
    #define bias_raw_t float
    inline float FUNC(cvt_bias_to_f32)(float v) { return v; }
#endif

#if OTHER_DT_MODE == 0
    #define other_raw_t half
    inline float FUNC(cvt_other_to_f32)(half v) { return (float)v; }
#elif OTHER_DT_MODE == 1
    #define other_raw_t ushort
    inline float FUNC(cvt_other_to_f32)(ushort v) { return as_float(((uint)v) << 16); }
#else
    #define other_raw_t float
    inline float FUNC(cvt_other_to_f32)(float v) { return v; }
#endif

#if OUTPUT_DT_MODE == 0
    #define out_raw_t half
    inline half FUNC(cvt_f32_to_out)(float v) { return convert_half_rte(v); }
#elif OUTPUT_DT_MODE == 1
    #define out_raw_t ushort
    inline ushort FUNC(cvt_f32_to_out)(float v) {
        uint bits = as_uint(v);
        if ((bits & 0x7FFFFFFFu) <= 0x7F800000u) {
            bits += 0x7FFFu + ((bits >> 16) & 1u);
        } else {
            bits |= 0x00400000u;
        }
        return (ushort)(bits >> 16);
    }
#else
    #define out_raw_t float
    inline float FUNC(cvt_f32_to_out)(float v) { return v; }
#endif

inline float FUNC(load_scale)(const __global scale_raw_t* scales, uint g, uint n) {
#if SCALE_MODE == 0
    return FUNC_CALL(cvt_scale_to_f32)(scales[0]);
#elif SCALE_MODE == 1
    return FUNC_CALL(cvt_scale_to_f32)(scales[n]);
#else
    return FUNC_CALL(cvt_scale_to_f32)(scales[(size_t)g * (size_t)N_SIZE + (size_t)n]);
#endif
}

inline float FUNC(load_zp_elem)(const __global uchar* zps, size_t idx) {
#if ZP_DT_MODE == 0
    return (float)(zps[idx]);
#elif ZP_DT_MODE == 1
    return (float)(((const __global char*)zps)[idx]);
#elif ZP_DT_MODE == 2
    const uchar b = zps[idx >> 1];
    const uint nib = (idx & 1u) ? ((uint)(b >> 4) & 0xFu) : ((uint)b & 0xFu);
    return (float)nib;
#elif ZP_DT_MODE == 3
    const uchar b = zps[idx >> 1];
    const int nib = (idx & 1u) ? ((int)(b >> 4) & 0xF) : ((int)b & 0xF);
    return (float)((nib ^ 8) - 8);
#elif ZP_DT_MODE == 4
    return (float)(((const __global half*)zps)[idx]);
#elif ZP_DT_MODE == 5
    return ((const __global float*)zps)[idx];
#else
    return as_float(((uint)(((const __global ushort*)zps)[idx])) << 16);
#endif
}

inline float FUNC(load_zp)(const __global uchar* zps, uint g, uint n) {
#if ZP_MODE == 0
    return 0.0f;
#elif ZP_MODE == 1
    return (float)(ZP_SCALAR_VAL);
#elif ZP_MODE == 2
    return FUNC_CALL(load_zp_elem)(zps, 0);
#elif ZP_MODE == 3
    return FUNC_CALL(load_zp_elem)(zps, (size_t)n);
#else
    return FUNC_CALL(load_zp_elem)(zps, (size_t)g * (size_t)N_SIZE + (size_t)n);
#endif
}

#if WEI_BITS == 4
    #if WEI_SIGNED
        #define SIGN_XOR_MASK 0x88888888u
        #define SIGN_OFFSET   8.0f
    #else
        #define SIGN_XOR_MASK 0u
        #define SIGN_OFFSET   0.0f
    #endif

    #if FAST_SIMD32_U4
// Native SIMD32 :hf unpack & dot: 32 lanes * 4 weights/lane = 128 4-bit weights (1 full gs=128 group)
// in one 64-byte GRF with zero strided half2 moves and bit-exact IEEE-754 binary16 bias subtraction:
//   bias_h = (half)((16.0f + SIGN_OFFSET + zp_f) * 0.0625f),
//   q_j    = (1.0h + u_j / 16.0h) - bias_h = (w_j - zp_f) / 16.0h.
// Caller scales accumulated sum by 16.0f once after the K loop.
inline float FUNC(dot4_4bit_simd32_hf)(ushort w16, half4 xh, half bias_h, float s_val, float acc) {
    #if WEI_SIGNED
    const ushort u = w16 ^ (ushort)0x8888u;
    #else
    const ushort u = w16;
    #endif
    const half q0 = as_half((ushort)(((u << 6) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
    const half q1 = as_half((ushort)(((u << 2) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
    const half q2 = as_half((ushort)(((u >> 2) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
    const half q3 = as_half((ushort)(((u >> 6) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
    half hsum = q0 * xh.s0;
    hsum = fma(q1, xh.s1, hsum);
    hsum = fma(q2, xh.s2, hsum);
    hsum = fma(q3, xh.s3, hsum);
    return fma((float)hsum, s_val, acc);
}

inline float FUNC(dot4_4bit_simd32_hf_unit)(ushort w16, half4 xh, half bias_h, float acc) {
    #if WEI_SIGNED
    const ushort u = w16 ^ (ushort)0x8888u;
    #else
    const ushort u = w16;
    #endif
    const half q0 = as_half((ushort)(((u << 6) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
    const half q1 = as_half((ushort)(((u << 2) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
    const half q2 = as_half((ushort)(((u >> 2) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
    const half q3 = as_half((ushort)(((u >> 6) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
    half hsum = q0 * xh.s0;
    hsum = fma(q1, xh.s1, hsum);
    hsum = fma(q2, xh.s2, hsum);
    hsum = fma(q3, xh.s3, hsum);
    return acc + (float)hsum;
}
    #else
// IEEE-754 binary16 0x3C00u = 1.0h with bits 9..6 (0x03C0u) = nib / 16.0h.
// Extracts 8 4-bit weights into scalar half q_i = 1.0h + u_i / 16.0h with zero half2 strided
// de-interleave moves and zero per-weight ZP subtractions:
//   sum_i (w_i - zp) * s * x_i = (16 * s) * dot8_4bit_q1(w32, x) - s * (16 + SIGN_OFFSET + zp) * sum_i x_i.
inline float FUNC(dot8_4bit_q1)(uint w32,
                                float x0, float x1, float x2, float x3,
                                float x4, float x5, float x6, float x7) {
    const uint u32 = w32 ^ SIGN_XOR_MASK;
    const ushort lo = (ushort)(u32 & 0xFFFFu);
    const ushort hi = (ushort)(u32 >> 16);
    const half q0 = as_half((ushort)(((lo << 6) & (ushort)0x03C0u) | (ushort)0x3C00u));
    const half q1 = as_half((ushort)(((lo << 2) & (ushort)0x03C0u) | (ushort)0x3C00u));
    const half q2 = as_half((ushort)(((lo >> 2) & (ushort)0x03C0u) | (ushort)0x3C00u));
    const half q3 = as_half((ushort)(((lo >> 6) & (ushort)0x03C0u) | (ushort)0x3C00u));
    const half q4 = as_half((ushort)(((hi << 6) & (ushort)0x03C0u) | (ushort)0x3C00u));
    const half q5 = as_half((ushort)(((hi << 2) & (ushort)0x03C0u) | (ushort)0x3C00u));
    const half q6 = as_half((ushort)(((hi >> 2) & (ushort)0x03C0u) | (ushort)0x3C00u));
    const half q7 = as_half((ushort)(((hi >> 6) & (ushort)0x03C0u) | (ushort)0x3C00u));
    float s0 = (float)q0 * x0;
    float s1 = (float)q4 * x4;
    s0 = fma((float)q1, x1, s0);
    s1 = fma((float)q5, x5, s1);
    s0 = fma((float)q2, x2, s0);
    s1 = fma((float)q6, x6, s1);
    s0 = fma((float)q3, x3, s0);
    s1 = fma((float)q7, x7, s1);
    return s0 + s1;
}
    #endif
#else
    #if WEI_SIGNED
        #define SIGN_XOR_MASK 0x80808080u
        #define SIGN_OFFSET   128.0f
    #else
        #define SIGN_XOR_MASK 0u
        #define SIGN_OFFSET   0.0f
    #endif

inline float FUNC(dot4_8bit)(uint w32, float x0, float x1, float x2, float x3, float zp_f) {
    const uint u32 = w32 ^ SIGN_XOR_MASK;
#if ZP_IS_EXACT_INT
    const half2 bias_zp = (half2)((half)(1024.0f + SIGN_OFFSET + zp_f));
    const half2 p_even = as_half2((u32 & 0x00FF00FFu) | 0x64006400u) - bias_zp;
    const half2 p_odd  = as_half2(((u32 >> 8) & 0x00FF00FFu) | 0x64006400u) - bias_zp;
    float s = 0.0f;
    s = fma((float)p_even.s0, x0, s);
    s = fma((float)p_odd.s0,  x1, s);
    s = fma((float)p_even.s1, x2, s);
    s = fma((float)p_odd.s1,  x3, s);
    return s;
#else
    const half2 bias0 = (half2)((half)(1024.0f + SIGN_OFFSET));
    const half2 p_even = as_half2((u32 & 0x00FF00FFu) | 0x64006400u) - bias0;
    const half2 p_odd  = as_half2(((u32 >> 8) & 0x00FF00FFu) | 0x64006400u) - bias0;
    float s = 0.0f;
    s = fma((float)p_even.s0 - zp_f, x0, s);
    s = fma((float)p_odd.s0  - zp_f, x1, s);
    s = fma((float)p_even.s1 - zp_f, x2, s);
    s = fma((float)p_odd.s1  - zp_f, x3, s);
    return s;
#endif
}
#endif

inline float FUNC(apply_postop_step)(float val, int kind, float other_val, float beta) {
    if (kind == 1) {
        return val / (1.0f + exp(-beta * val));
    } else if (kind == 2) {
        return fmax(val, 0.0f);
    } else if (kind == 3) {
        return 1.0f / (1.0f + exp(-val));
    } else if (kind == 4) {
        return val + other_val;
    } else if (kind == 5) {
        return val * other_val;
    }
    return val;
}

inline out_raw_t FUNC(apply_epilogue)(float val,
                                      uint n,
                                      const __global bias_raw_t* bias,
                                      const __global other_raw_t* other) {
#if HAS_BIAS
    #if BIAS_SCALAR
    val += FUNC_CALL(cvt_bias_to_f32)(bias[0]);
    #else
    val += FUNC_CALL(cvt_bias_to_f32)(bias[n]);
    #endif
#endif

    float other_val = 0.0f;
#if HAS_OTHER
    #if OTHER_SCALAR
    other_val = FUNC_CALL(cvt_other_to_f32)(other[0]);
    #else
    other_val = FUNC_CALL(cvt_other_to_f32)(other[n]);
    #endif
#endif

#if STEP0_KIND != 0
    val = FUNC_CALL(apply_postop_step)(val, STEP0_KIND, other_val, (float)(ACT_BETA));
#endif
#if STEP1_KIND != 0
    val = FUNC_CALL(apply_postop_step)(val, STEP1_KIND, other_val, (float)(ACT_BETA));
#endif
    return FUNC_CALL(cvt_f32_to_out)(val);
}

__attribute__((intel_reqd_sub_group_size(GEMV_SIMD)))
__attribute__((reqd_work_group_size(LWS_TOTAL, 1, 1)))
KERNEL(gemm_gemv_woq_opt)(
    const __global act_raw_t* restrict src,
    const __global uchar* restrict weights,
    const __global scale_raw_t* restrict scales,
    const __global uchar* restrict zps,
    const __global bias_raw_t* restrict bias,
    const __global other_raw_t* restrict other,
    __global out_raw_t* dst)
{
    const uint local_tid = (uint)get_local_id(0);
    const uint lid = get_sub_group_local_id();
    const uint sg_id = get_sub_group_id();
    const uint sg_n = sg_id / (uint)LS;
    const uint sg_k = sg_id % (uint)LS;
    const uint n_base = ((uint)get_group_id(0) * (uint)WGN_SG + sg_n) * (uint)ROWS_PER_SG;

#if USE_SLM_TRANSPOSED_U4
    // Pre-transpose activations into [K_SIZE / 128][8][16] scalar act_raw_t elements:
    // slm_x_t[(blk * 8 + j) * 16 + lid] = src[blk * 128 + lid * 8 + j] (j = 0..7).
    // Every j read in the K loop is unit-stride across lid = 0..15 with 0 SLM bank conflicts and 0 half2 moves.
    __local act_raw_t slm_x_t[K_SIZE] __attribute__((aligned(16)));
    for (uint blk = sg_id; blk < (uint)(K_SIZE / 128); blk += (uint)(WGN_SG * LS)) {
        const act_raw8_t xv = vload8(0, src + blk * 128u + lid * 8u);
        __local act_raw_t* sx = slm_x_t + blk * 128u + lid;
        sx[0]   = xv.s0;
        sx[16]  = xv.s1;
        sx[32]  = xv.s2;
        sx[48]  = xv.s3;
        sx[64]  = xv.s4;
        sx[80]  = xv.s5;
        sx[96]  = xv.s6;
        sx[112] = xv.s7;
    }
    #define LOAD_ACT8(offset) vload8(0, src + (offset))
    #define LOAD_ACT4(offset) vload4(0, src + (offset))
    #define LOAD_ACT1(offset) (src[(offset)])
#elif USE_SLM_X
    __local act_raw_t slm_x[K_SIZE] __attribute__((aligned(16)));
    for (uint i = local_tid * 8u; i + 8u <= (uint)K_SIZE; i += (uint)LWS_TOTAL * 8u) {
        const ushort8 v = vload8(0, (const __global ushort*)(src + i));
        vstore8(v, 0, (__local ushort*)(slm_x + i));
    }
    for (uint i = ((uint)K_SIZE & ~7u) + local_tid; i < (uint)K_SIZE; i += (uint)LWS_TOTAL) {
        slm_x[i] = src[i];
    }
    #define LOAD_ACT8(offset) vload8(0, slm_x + (offset))
    #define LOAD_ACT4(offset) vload4(0, slm_x + (offset))
    #define LOAD_ACT1(offset) (slm_x[(offset)])
#else
    #define LOAD_ACT8(offset) vload8(0, src + (offset))
    #define LOAD_ACT4(offset) vload4(0, src + (offset))
    #define LOAD_ACT1(offset) (src[(offset)])
#endif

#if USE_SLM_SCALE_ZP
    // Preload coalesced [G_TOTAL, N] scales & ZPs along contiguous N columns before the single SLM barrier,
    // storing row-major [WGN_ROWS][G_TOTAL] (`r_wg * G_TOTAL + g`) so K-loop group reads are contiguous and uniform.
    #if FAST_SIMD32_U4
    __local uint slm_sz[WGN_ROWS * G_TOTAL] __attribute__((aligned(16)));
    #else
    __local float slm_s16[WGN_ROWS * G_TOTAL] __attribute__((aligned(16)));
    __local float slm_sbias[WGN_ROWS * G_TOTAL] __attribute__((aligned(16)));
    #endif
    const uint n_wg_base = (uint)get_group_id(0) * (uint)WGN_ROWS;
    __attribute__((opencl_unroll_hint(4))) for (uint idx = local_tid; idx < (uint)(G_TOTAL * WGN_ROWS); idx += (uint)LWS_TOTAL) {
        const uint g = idx / (uint)WGN_ROWS;
        const uint r_wg = idx % (uint)WGN_ROWS;
        const uint n_col = min(n_wg_base + r_wg, (uint)(N_SIZE - 1));
        const float s_val = FUNC_CALL(load_scale)(scales, g, n_col);
        const float zp_val = FUNC_CALL(load_zp)(zps, g, n_col);
        const uint slm_idx = r_wg * (uint)G_TOTAL + g;
    #if FAST_SIMD32_U4
        const half bias_h = (half)((16.0f + SIGN_OFFSET + zp_val) * 0.0625f);
        slm_sz[slm_idx] = as_uint((half2)((half)s_val, bias_h));
    #elif WEI_BITS == 4
        slm_s16[slm_idx]   = 16.0f * s_val;
        slm_sbias[slm_idx] = -s_val * (16.0f + SIGN_OFFSET + zp_val);
    #else
        slm_s16[slm_idx]   = s_val;
        slm_sbias[slm_idx] = zp_val;
    #endif
    }
#endif

#if USE_SLM_X || USE_SLM_SCALE_ZP
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

#if USE_SLM_TRANSPOSED_U4
    #define LOAD_U4_ACT_F32(k_blk_offset, x0, x1, x2, x3, x4, x5, x6, x7) \
        const __local act_raw_t* _sx = slm_x_t + (k_blk_offset) + lid;    \
        const float x0 = FUNC_CALL(cvt_act_to_f32)(_sx[0]);               \
        const float x1 = FUNC_CALL(cvt_act_to_f32)(_sx[16]);              \
        const float x2 = FUNC_CALL(cvt_act_to_f32)(_sx[32]);              \
        const float x3 = FUNC_CALL(cvt_act_to_f32)(_sx[48]);              \
        const float x4 = FUNC_CALL(cvt_act_to_f32)(_sx[64]);              \
        const float x5 = FUNC_CALL(cvt_act_to_f32)(_sx[80]);              \
        const float x6 = FUNC_CALL(cvt_act_to_f32)(_sx[96]);              \
        const float x7 = FUNC_CALL(cvt_act_to_f32)(_sx[112]);
#else
    #define LOAD_U4_ACT_F32(k_blk_offset, x0, x1, x2, x3, x4, x5, x6, x7) \
        const act_raw8_t _xv = LOAD_ACT8((k_blk_offset) + lid * 8u);      \
        const float x0 = FUNC_CALL(cvt_act_to_f32)(_xv.s0);               \
        const float x1 = FUNC_CALL(cvt_act_to_f32)(_xv.s1);               \
        const float x2 = FUNC_CALL(cvt_act_to_f32)(_xv.s2);               \
        const float x3 = FUNC_CALL(cvt_act_to_f32)(_xv.s3);               \
        const float x4 = FUNC_CALL(cvt_act_to_f32)(_xv.s4);               \
        const float x5 = FUNC_CALL(cvt_act_to_f32)(_xv.s5);               \
        const float x6 = FUNC_CALL(cvt_act_to_f32)(_xv.s6);               \
        const float x7 = FUNC_CALL(cvt_act_to_f32)(_xv.s7);
#endif

    const uint k_start = min((uint)K_SIZE, sg_k * (uint)K_PER_SLICE);
    const uint k_end   = min((uint)K_SIZE, k_start + (uint)K_PER_SLICE);

    uint row_idx[ROWS_PER_SG];
    const __global uchar* wei_row[ROWS_PER_SG];
    float acc[ROWS_PER_SG];

#if WEI_BITS == 4
    const size_t row_bytes = (size_t)(K_SIZE / 2);
#else
    const size_t row_bytes = (size_t)K_SIZE;
#endif

    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        row_idx[r] = min(n_base + r, (uint)(N_SIZE - 1));
        wei_row[r] = weights + (size_t)row_idx[r] * row_bytes;
        acc[r] = 0.0f;
    }

#if (SCALE_MODE <= 1) && (ZP_MODE <= 3)
    // Per-channel / scalar scale & ZP fast path: hoist scale and ZP completely out of the K loop!
    float ch_scale[ROWS_PER_SG];
    float ch_zp[ROWS_PER_SG];
    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        ch_scale[r] = FUNC_CALL(load_scale)(scales, 0u, row_idx[r]);
        ch_zp[r]    = FUNC_CALL(load_zp)(zps, 0u, row_idx[r]);
    }

    uint k = k_start;
    #if FAST_SIMD32_U4
    half ch_bias_h[ROWS_PER_SG];
    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        ch_bias_h[r] = (half)((16.0f + SIGN_OFFSET + ch_zp[r]) * 0.0625f);
    }
    #define FAST_SIMD32_U4_CH_STEP(wv_arr, k_base)                                                   \
        {                                                                                            \
            const uint _kb = (uint)(k_base);                                                         \
            unroll_for (uint c = 0; c < 4u; ++c) {                                                   \
                const half4 xh = LOAD_ACT4(_kb + c * 128u + lid * 4u);                               \
                unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {                                \
                    const ushort w16 = (c == 0u) ? (wv_arr)[r].s0                                    \
                                                 : ((c == 1u) ? (wv_arr)[r].s1                       \
                                                              : ((c == 2u) ? (wv_arr)[r].s2          \
                                                                           : (wv_arr)[r].s3));       \
                    acc[r] = FUNC_CALL(dot4_4bit_simd32_hf_unit)(w16, xh, ch_bias_h[r], acc[r]);     \
                }                                                                                    \
            }                                                                                        \
        }
    #if U4_PREFETCH_U == 2
    for (; k + 1024u <= k_end; k += 1024u) {
        ushort4 wv0[ROWS_PER_SG];
        ushort4 wv1[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv0[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv1[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + ((k + 512u) >> 1)));
        }
        FAST_SIMD32_U4_CH_STEP(wv0, k)
        FAST_SIMD32_U4_CH_STEP(wv1, k + 512u)
    }
    #endif
    for (; k + 512u <= k_end; k += 512u) {
        ushort4 wv[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        FAST_SIMD32_U4_CH_STEP(wv, k)
    }
    #undef FAST_SIMD32_U4_CH_STEP
    for (; k + 128u <= k_end; k += 128u) {
        const half4 xh = LOAD_ACT4(k + lid * 4u);
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const ushort w16 = intel_sub_group_block_read_us((const __global ushort*)(wei_row[r] + (k >> 1)));
            acc[r] = FUNC_CALL(dot4_4bit_simd32_hf_unit)(w16, xh, ch_bias_h[r], acc[r]);
        }
    }
    if (k + 64u <= k_end) {
        if (lid < 16u) {
            const half4 xh = LOAD_ACT4(k + lid * 4u);
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const ushort w16 = ((const __global ushort*)(wei_row[r] + (k >> 1)))[lid];
                acc[r] = FUNC_CALL(dot4_4bit_simd32_hf_unit)(w16, xh, ch_bias_h[r], acc[r]);
            }
        }
        k += 64u;
    }
    if (k + 32u <= k_end) {
        if (lid < 16u) {
            const uint k_lane = k + lid * 2u;
            const half x0 = LOAD_ACT1(k_lane);
            const half x1 = LOAD_ACT1(k_lane + 1u);
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const uchar b = wei_row[r][(k >> 1) + lid];
            #if WEI_SIGNED
                const ushort u = (ushort)b ^ (ushort)0x88u;
            #else
                const ushort u = (ushort)b;
            #endif
                const half q0 = as_half((ushort)(((u << 6) & (ushort)0x03C0u) | (ushort)0x3C00u)) - ch_bias_h[r];
                const half q1 = as_half((ushort)(((u << 2) & (ushort)0x03C0u) | (ushort)0x3C00u)) - ch_bias_h[r];
                acc[r] += (float)fma(q1, x1, q0 * x0);
            }
        }
        k += 32u;
    }
    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        acc[r] *= 16.0f;
    }
    #elif WEI_BITS == 4
    float sum_x_acc = 0.0f;
    for (; k + 512u <= k_end; k += 512u) {
        uint4 wv[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv[r] = intel_sub_group_block_read4((const __global uint*)(wei_row[r] + (k >> 1)));
        }
        unroll_for (uint c = 0; c < 4u; ++c) {
            const uint k_blk = k + c * 128u;
            LOAD_U4_ACT_F32(k_blk, x0, x1, x2, x3, x4, x5, x6, x7)
            sum_x_acc += ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const uint w32 = (c == 0u) ? wv[r].s0 : ((c == 1u) ? wv[r].s1 : ((c == 2u) ? wv[r].s2 : wv[r].s3));
                acc[r] += FUNC_CALL(dot8_4bit_q1)(w32, x0, x1, x2, x3, x4, x5, x6, x7);
            }
        }
    }
    for (; k + 128u <= k_end; k += 128u) {
        LOAD_U4_ACT_F32(k, x0, x1, x2, x3, x4, x5, x6, x7)
        sum_x_acc += ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint w32 = intel_sub_group_block_read((const __global uint*)(wei_row[r] + (k >> 1)));
            acc[r] += FUNC_CALL(dot8_4bit_q1)(w32, x0, x1, x2, x3, x4, x5, x6, x7);
        }
    }
    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        acc[r] = fma(16.0f, acc[r], -(16.0f + SIGN_OFFSET + ch_zp[r]) * sum_x_acc);
    }
    for (; k + 32u <= k_end; k += 32u) {
        const uint k_lane = k + lid * 2u;
        const float x0 = FUNC_CALL(cvt_act_to_f32)(LOAD_ACT1(k_lane));
        const float x1 = FUNC_CALL(cvt_act_to_f32)(LOAD_ACT1(k_lane + 1u));
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uchar b = wei_row[r][(k >> 1) + lid];
            int n0 = (int)(b & 0xFu);
            int n1 = (int)(b >> 4);
        #if WEI_SIGNED
            n0 = (n0 ^ 8) - 8;
            n1 = (n1 ^ 8) - 8;
        #endif
            acc[r] += ((float)n0 - ch_zp[r]) * x0 + ((float)n1 - ch_zp[r]) * x1;
        }
    }
    #else
    for (; k + 256u <= k_end; k += 256u) {
        uint4 wv[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv[r] = intel_sub_group_block_read4((const __global uint*)(wei_row[r] + k));
        }
        unroll_for (uint c = 0; c < 4u; ++c) {
            const uint k_lane = k + c * 64u + lid * 4u;
            const act_raw4_t xv = LOAD_ACT4(k_lane);
            const float x0 = FUNC_CALL(cvt_act_to_f32)(xv.s0);
            const float x1 = FUNC_CALL(cvt_act_to_f32)(xv.s1);
            const float x2 = FUNC_CALL(cvt_act_to_f32)(xv.s2);
            const float x3 = FUNC_CALL(cvt_act_to_f32)(xv.s3);
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const uint w32 = (c == 0u) ? wv[r].s0 : ((c == 1u) ? wv[r].s1 : ((c == 2u) ? wv[r].s2 : wv[r].s3));
                acc[r] += FUNC_CALL(dot4_8bit)(w32, x0, x1, x2, x3, ch_zp[r]);
            }
        }
    }
    for (; k + 64u <= k_end; k += 64u) {
        const uint k_lane = k + lid * 4u;
        const act_raw4_t xv = LOAD_ACT4(k_lane);
        const float x0 = FUNC_CALL(cvt_act_to_f32)(xv.s0);
        const float x1 = FUNC_CALL(cvt_act_to_f32)(xv.s1);
        const float x2 = FUNC_CALL(cvt_act_to_f32)(xv.s2);
        const float x3 = FUNC_CALL(cvt_act_to_f32)(xv.s3);
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint w32 = intel_sub_group_block_read((const __global uint*)(wei_row[r] + k));
            acc[r] += FUNC_CALL(dot4_8bit)(w32, x0, x1, x2, x3, ch_zp[r]);
        }
    }
    for (; k + 16u <= k_end; k += 16u) {
        const uint k_lane = k + lid;
        const float x0 = FUNC_CALL(cvt_act_to_f32)(LOAD_ACT1(k_lane));
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        #if WEI_SIGNED
            const float wf = (float)(((const __global char*)wei_row[r])[k_lane]);
        #else
            const float wf = (float)(wei_row[r][k_lane]);
        #endif
            acc[r] += (wf - ch_zp[r]) * x0;
        }
    }
    #endif

    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        acc[r] *= ch_scale[r];
    }

#else
    // Group-quantized path (gs = 16, 32, 64, 128, 256, ...):
    // When USE_SLM_SCALE_ZP == 1, read preloaded row-major [WGN_ROWS][G_TOTAL] scales/ZPs from SLM
    // with uniform vload4 bursts and 0 in-loop global scale/ZP loads.
    uint k = k_start;
    const uint sg_row_base = sg_n * (uint)ROWS_PER_SG;

    #if FAST_SIMD32_U4
        #if USE_SLM_SCALE_ZP
            #if SCALE_GROUP_SIZE == 64
    const bool lid_hi16 = (lid >= 16u);
            #endif
            #if SCALE_GROUP_SIZE == 128
                #define LOAD_SLM_SZ_STEP(k_base)                                                  \
                    uint4 sz4[ROWS_PER_SG];                                                       \
                    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {                         \
                        const uint slm_off = (sg_row_base + r) * (uint)G_TOTAL + ((k_base) >> 7); \
                        sz4[r] = vload4(0, slm_sz + slm_off);                                     \
                    }
                #define RELOAD_SLM_SZ_MID_STEP(k_base, c)
            #elif SCALE_GROUP_SIZE == 64
                #define LOAD_SLM_SZ_STEP(k_base)                                                  \
                    uint4 sz4[ROWS_PER_SG];                                                       \
                    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {                         \
                        const uint slm_off = (sg_row_base + r) * (uint)G_TOTAL + ((k_base) >> 6); \
                        sz4[r] = vload4(0, slm_sz + slm_off);                                     \
                    }
                #define RELOAD_SLM_SZ_MID_STEP(k_base, c)                                             \
                    if ((c) == 2u) {                                                                  \
                        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {                         \
                            const uint slm_off = (sg_row_base + r) * (uint)G_TOTAL + ((k_base) >> 6); \
                            sz4[r] = vload4(1, slm_sz + slm_off);                                     \
                        }                                                                             \
                    }
            #else
                #define LOAD_SLM_SZ_STEP(k_base)
                #define RELOAD_SLM_SZ_MID_STEP(k_base, c)
            #endif
            #if (SCALE_GROUP_SIZE == 128) || (SCALE_GROUP_SIZE == 64)
                #define COMPUTE_SLM_SZ_GROUP(k_blk, k_lane)
            #elif (SCALE_GROUP_SIZE % 128) == 0
                #define COMPUTE_SLM_SZ_GROUP(k_blk, k_lane) const uint g = (k_blk) / (uint)SCALE_GROUP_SIZE;
            #elif SCALE_GROUP_SIZE == 32
                #define COMPUTE_SLM_SZ_GROUP(k_blk, k_lane) const uint qtr = lid >> 3;
            #else
                #define COMPUTE_SLM_SZ_GROUP(k_blk, k_lane) const uint g = (k_lane) / (uint)SCALE_GROUP_SIZE;
            #endif
            #if SCALE_GROUP_SIZE == 128
                #define DECLARE_SLM_SZ_U32(sz_var, k_base, c, r) \
                    const uint sz_var = ((c) == 0u) ? sz4[r].s0 : (((c) == 1u) ? sz4[r].s1 : (((c) == 2u) ? sz4[r].s2 : sz4[r].s3));
            #elif SCALE_GROUP_SIZE == 64
                #define DECLARE_SLM_SZ_U32(sz_var, k_base, c, r)                                  \
                    const uint sz_var = (((c) & 1u) == 0u) ? (lid_hi16 ? sz4[r].s1 : sz4[r].s0)   \
                                                           : (lid_hi16 ? sz4[r].s3 : sz4[r].s2);
            #elif SCALE_GROUP_SIZE == 32
                #define DECLARE_SLM_SZ_U32(sz_var, k_base, c, r)                                   \
                    const uint _slm_off = (sg_row_base + (r)) * (uint)G_TOTAL + ((k_base) >> 5);   \
                    const uint4 _sz32 = vload4((c), slm_sz + _slm_off);                            \
                    const uint sz_var = (qtr < 2u) ? ((qtr == 0u) ? _sz32.s0 : _sz32.s1)           \
                                                   : ((qtr == 2u) ? _sz32.s2 : _sz32.s3);
            #else
                #define DECLARE_SLM_SZ_U32(sz_var, k_base, c, r)                                   \
                    const uint _slm_idx = (sg_row_base + (r)) * (uint)G_TOTAL + g;                 \
                    const uint sz_var = slm_sz[_slm_idx];
            #endif
            #define FAST_SIMD32_U4_SLM_SZ_STEP(wv_arr, k_base)                                                  \
                {                                                                                               \
                    const uint _kb = (uint)(k_base);                                                            \
                    LOAD_SLM_SZ_STEP(_kb)                                                                       \
                    unroll_for (uint c = 0; c < 4u; ++c) {                                                      \
                        RELOAD_SLM_SZ_MID_STEP(_kb, c)                                                          \
                        const uint k_blk = _kb + c * 128u;                                                      \
                        const uint k_lane = k_blk + lid * 4u;                                                   \
                        const half4 xh = LOAD_ACT4(k_lane);                                                     \
                        COMPUTE_SLM_SZ_GROUP(k_blk, k_lane)                                                     \
                        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {                                   \
                            const ushort w16 = (c == 0u) ? (wv_arr)[r].s0                                       \
                                                         : ((c == 1u) ? (wv_arr)[r].s1                          \
                                                                      : ((c == 2u) ? (wv_arr)[r].s2             \
                                                                                   : (wv_arr)[r].s3));          \
                            DECLARE_SLM_SZ_U32(sz_u32, _kb, c, r)                                               \
                            const half2 sz_h2 = as_half2(sz_u32);                                               \
                            acc[r] = FUNC_CALL(dot4_4bit_simd32_hf)(w16, xh, sz_h2.s1, (float)sz_h2.s0, acc[r]); \
                        }                                                                                       \
                    }                                                                                           \
                }
            #if U4_PREFETCH_U == 2
    for (; k + 1024u <= k_end; k += 1024u) {
        ushort4 wv0[ROWS_PER_SG];
        ushort4 wv1[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv0[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv1[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + ((k + 512u) >> 1)));
        }
        FAST_SIMD32_U4_SLM_SZ_STEP(wv0, k)
        FAST_SIMD32_U4_SLM_SZ_STEP(wv1, k + 512u)
    }
            #endif
    for (; k + 512u <= k_end; k += 512u) {
        ushort4 wv[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        FAST_SIMD32_U4_SLM_SZ_STEP(wv, k)
    }
            #undef FAST_SIMD32_U4_SLM_SZ_STEP
            #undef DECLARE_SLM_SZ_U32
            #undef COMPUTE_SLM_SZ_GROUP
            #undef RELOAD_SLM_SZ_MID_STEP
            #undef LOAD_SLM_SZ_STEP
    for (; k + 128u <= k_end; k += 128u) {
        const uint k_lane = k + lid * 4u;
        const half4 xh = LOAD_ACT4(k_lane);
        #if (SCALE_GROUP_SIZE % 128) == 0
        const uint g = k / (uint)SCALE_GROUP_SIZE;
        #elif SCALE_GROUP_SIZE != 64
        const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
        #endif
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const ushort w16 = intel_sub_group_block_read_us((const __global ushort*)(wei_row[r] + (k >> 1)));
            #if SCALE_GROUP_SIZE == 64
            const uint slm_off = (sg_row_base + r) * (uint)G_TOTAL + (k >> 6);
            const uint2 sz2 = vload2(0, slm_sz + slm_off);
            const uint sz_u32 = lid_hi16 ? sz2.s1 : sz2.s0;
            #else
            const uint slm_idx = (sg_row_base + r) * (uint)G_TOTAL + g;
            const uint sz_u32 = slm_sz[slm_idx];
            #endif
            const half2 sz_h2 = as_half2(sz_u32);
            acc[r] = FUNC_CALL(dot4_4bit_simd32_hf)(w16, xh, sz_h2.s1, (float)sz_h2.s0, acc[r]);
        }
    }
    if (k + 64u <= k_end) {
        if (lid < 16u) {
            const uint k_lane = k + lid * 4u;
            const half4 xh = LOAD_ACT4(k_lane);
            const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const ushort w16 = ((const __global ushort*)(wei_row[r] + (k >> 1)))[lid];
                const uint slm_idx = (sg_row_base + r) * (uint)G_TOTAL + g;
                const half2 sz_h2 = as_half2(slm_sz[slm_idx]);
                acc[r] = FUNC_CALL(dot4_4bit_simd32_hf)(w16, xh, sz_h2.s1, (float)sz_h2.s0, acc[r]);
            }
        }
        k += 64u;
    }
    if (k + 32u <= k_end) {
        if (lid < 16u) {
            const uint k_lane = k + lid * 2u;
            const half x0 = LOAD_ACT1(k_lane);
            const half x1 = LOAD_ACT1(k_lane + 1u);
            const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const uchar b = wei_row[r][(k >> 1) + lid];
            #if WEI_SIGNED
                const ushort u = (ushort)b ^ (ushort)0x88u;
            #else
                const ushort u = (ushort)b;
            #endif
                const uint slm_idx = (sg_row_base + r) * (uint)G_TOTAL + g;
                const half2 sz_h2 = as_half2(slm_sz[slm_idx]);
                const half q0 = as_half((ushort)(((u << 6) & (ushort)0x03C0u) | (ushort)0x3C00u)) - sz_h2.s1;
                const half q1 = as_half((ushort)(((u << 2) & (ushort)0x03C0u) | (ushort)0x3C00u)) - sz_h2.s1;
                const half hsum = fma(q1, x1, q0 * x0);
                acc[r] = fma((float)hsum, (float)sz_h2.s0, acc[r]);
            }
        }
        k += 32u;
    }
        #else
            #if ZP_MODE <= 3
    half fixed_bias_h[ROWS_PER_SG];
    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        fixed_bias_h[r] = (half)((16.0f + SIGN_OFFSET + FUNC_CALL(load_zp)(zps, 0u, row_idx[r])) * 0.0625f);
    }
            #endif
            #if (SCALE_GROUP_SIZE % 128) == 0
                #define COMPUTE_NOSLM_SZ_GROUP(k_blk, k_lane) const uint g = (k_blk) / (uint)SCALE_GROUP_SIZE;
            #else
                #define COMPUTE_NOSLM_SZ_GROUP(k_blk, k_lane) const uint g = (k_lane) / (uint)SCALE_GROUP_SIZE;
            #endif
            #if ZP_MODE <= 3
                #define LOAD_NOSLM_BIAS_H(bias_var, g, r) const half bias_var = fixed_bias_h[r];
            #else
                #define LOAD_NOSLM_BIAS_H(bias_var, g, r) \
                    const half bias_var = (half)((16.0f + SIGN_OFFSET + FUNC_CALL(load_zp)(zps, (g), row_idx[r])) * 0.0625f);
            #endif
            #define FAST_SIMD32_U4_NOSLM_SZ_STEP(wv_arr, k_base)                                             \
                {                                                                                            \
                    const uint _kb = (uint)(k_base);                                                         \
                    unroll_for (uint c = 0; c < 4u; ++c) {                                                   \
                        const uint k_blk = _kb + c * 128u;                                                   \
                        const uint k_lane = k_blk + lid * 4u;                                                \
                        const half4 xh = LOAD_ACT4(k_lane);                                                  \
                        COMPUTE_NOSLM_SZ_GROUP(k_blk, k_lane)                                                \
                        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {                                \
                            const ushort w16 = (c == 0u) ? (wv_arr)[r].s0                                    \
                                                         : ((c == 1u) ? (wv_arr)[r].s1                       \
                                                                      : ((c == 2u) ? (wv_arr)[r].s2          \
                                                                                   : (wv_arr)[r].s3));       \
                            const float s_g = FUNC_CALL(load_scale)(scales, g, row_idx[r]);                  \
                            LOAD_NOSLM_BIAS_H(bias_h, g, r)                                                  \
                            acc[r] = FUNC_CALL(dot4_4bit_simd32_hf)(w16, xh, bias_h, s_g, acc[r]);           \
                        }                                                                                    \
                    }                                                                                        \
                }
            #if U4_PREFETCH_U == 2
    for (; k + 1024u <= k_end; k += 1024u) {
        ushort4 wv0[ROWS_PER_SG];
        ushort4 wv1[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv0[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv1[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + ((k + 512u) >> 1)));
        }
        FAST_SIMD32_U4_NOSLM_SZ_STEP(wv0, k)
        FAST_SIMD32_U4_NOSLM_SZ_STEP(wv1, k + 512u)
    }
            #endif
    for (; k + 512u <= k_end; k += 512u) {
        ushort4 wv[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        FAST_SIMD32_U4_NOSLM_SZ_STEP(wv, k)
    }
            #undef FAST_SIMD32_U4_NOSLM_SZ_STEP
            #undef LOAD_NOSLM_BIAS_H
            #undef COMPUTE_NOSLM_SZ_GROUP
    for (; k + 128u <= k_end; k += 128u) {
        const uint k_lane = k + lid * 4u;
        const half4 xh = LOAD_ACT4(k_lane);
        #if (SCALE_GROUP_SIZE % 128) == 0
        const uint g = k / (uint)SCALE_GROUP_SIZE;
        #else
        const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
        #endif
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const ushort w16 = intel_sub_group_block_read_us((const __global ushort*)(wei_row[r] + (k >> 1)));
            const float s_g = FUNC_CALL(load_scale)(scales, g, row_idx[r]);
            #if ZP_MODE <= 3
            const half bias_h = fixed_bias_h[r];
            #else
            const half bias_h = (half)((16.0f + SIGN_OFFSET + FUNC_CALL(load_zp)(zps, g, row_idx[r])) * 0.0625f);
            #endif
            acc[r] = FUNC_CALL(dot4_4bit_simd32_hf)(w16, xh, bias_h, s_g, acc[r]);
        }
    }
    if (k + 64u <= k_end) {
        if (lid < 16u) {
            const uint k_lane = k + lid * 4u;
            const half4 xh = LOAD_ACT4(k_lane);
            const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const ushort w16 = ((const __global ushort*)(wei_row[r] + (k >> 1)))[lid];
                const float s_g = FUNC_CALL(load_scale)(scales, g, row_idx[r]);
                #if ZP_MODE <= 3
                const half bias_h = fixed_bias_h[r];
                #else
                const half bias_h = (half)((16.0f + SIGN_OFFSET + FUNC_CALL(load_zp)(zps, g, row_idx[r])) * 0.0625f);
                #endif
                acc[r] = FUNC_CALL(dot4_4bit_simd32_hf)(w16, xh, bias_h, s_g, acc[r]);
            }
        }
        k += 64u;
    }
    if (k + 32u <= k_end) {
        if (lid < 16u) {
            const uint k_lane = k + lid * 2u;
            const half x0 = LOAD_ACT1(k_lane);
            const half x1 = LOAD_ACT1(k_lane + 1u);
            const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const uchar b = wei_row[r][(k >> 1) + lid];
            #if WEI_SIGNED
                const ushort u = (ushort)b ^ (ushort)0x88u;
            #else
                const ushort u = (ushort)b;
            #endif
                const float s_g = FUNC_CALL(load_scale)(scales, g, row_idx[r]);
            #if ZP_MODE <= 3
                const half bias_h = fixed_bias_h[r];
            #else
                const half bias_h = (half)((16.0f + SIGN_OFFSET + FUNC_CALL(load_zp)(zps, g, row_idx[r])) * 0.0625f);
            #endif
                const half q0 = as_half((ushort)(((u << 6) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
                const half q1 = as_half((ushort)(((u << 2) & (ushort)0x03C0u) | (ushort)0x3C00u)) - bias_h;
                const half hsum = fma(q1, x1, q0 * x0);
                acc[r] = fma((float)hsum, s_g, acc[r]);
            }
        }
        k += 32u;
    }
        #endif
    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        acc[r] *= 16.0f;
    }
    #elif WEI_BITS == 4
        #if (SCALE_GROUP_SIZE % 128) == 0
            #define U4_GROUP_INDEX(k_blk_expr) ((uint)(k_blk_expr) / (uint)SCALE_GROUP_SIZE)
        #elif SCALE_GROUP_SIZE == 64
            #define U4_GROUP_INDEX(k_blk_expr) (((uint)(k_blk_expr) >> 6) + (lid >> 3))
        #elif SCALE_GROUP_SIZE == 32
            #define U4_GROUP_INDEX(k_blk_expr) (((uint)(k_blk_expr) >> 5) + (lid >> 2))
        #elif SCALE_GROUP_SIZE == 16
            #define U4_GROUP_INDEX(k_blk_expr) (((uint)(k_blk_expr) >> 4) + (lid >> 1))
        #else
            #define U4_GROUP_INDEX(k_blk_expr) (((uint)(k_blk_expr) + lid * 8u) / (uint)SCALE_GROUP_SIZE)
        #endif

        #if USE_SLM_SCALE_ZP
    for (; k + 512u <= k_end; k += 512u) {
        uint4 wv[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv[r] = intel_sub_group_block_read4((const __global uint*)(wei_row[r] + (k >> 1)));
        }
        unroll_for (uint c = 0; c < 4u; ++c) {
            const uint k_blk = k + c * 128u;
            LOAD_U4_ACT_F32(k_blk, x0, x1, x2, x3, x4, x5, x6, x7)
            const float lane_sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            const uint g = U4_GROUP_INDEX(k_blk);
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const uint slm_idx = (sg_row_base + r) * (uint)G_TOTAL + g;
                const uint w32 = (c == 0u) ? wv[r].s0 : ((c == 1u) ? wv[r].s1 : ((c == 2u) ? wv[r].s2 : wv[r].s3));
                const float dot_q = FUNC_CALL(dot8_4bit_q1)(w32, x0, x1, x2, x3, x4, x5, x6, x7);
                acc[r] = fma(dot_q, slm_s16[slm_idx], fma(lane_sum_x, slm_sbias[slm_idx], acc[r]));
            }
        }
    }
    for (; k + 128u <= k_end; k += 128u) {
        LOAD_U4_ACT_F32(k, x0, x1, x2, x3, x4, x5, x6, x7)
        const float lane_sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        const uint g = U4_GROUP_INDEX(k);
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint slm_idx = (sg_row_base + r) * (uint)G_TOTAL + g;
            const uint w32 = intel_sub_group_block_read((const __global uint*)(wei_row[r] + (k >> 1)));
            const float dot_q = FUNC_CALL(dot8_4bit_q1)(w32, x0, x1, x2, x3, x4, x5, x6, x7);
            acc[r] = fma(dot_q, slm_s16[slm_idx], fma(lane_sum_x, slm_sbias[slm_idx], acc[r]));
        }
    }
    for (; k + 32u <= k_end; k += 32u) {
        const uint k_lane = k + lid * 2u;
        const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
        const float x0 = FUNC_CALL(cvt_act_to_f32)(LOAD_ACT1(k_lane));
        const float x1 = FUNC_CALL(cvt_act_to_f32)(LOAD_ACT1(k_lane + 1u));
        const float sum_x2 = x0 + x1;
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint slm_idx = (sg_row_base + r) * (uint)G_TOTAL + g;
            const uchar b = wei_row[r][(k >> 1) + lid];
            const uint u0 = (uint)((b & 0xFu) ^ (SIGN_XOR_MASK & 0xFu));
            const uint u1 = (uint)((b >> 4) ^ (SIGN_XOR_MASK & 0xFu));
            const float q0 = 1.0f + (float)u0 * 0.0625f;
            const float q1 = 1.0f + (float)u1 * 0.0625f;
            const float dot_q2 = fma(q0, x0, q1 * x1);
            acc[r] = fma(dot_q2, slm_s16[slm_idx], fma(sum_x2, slm_sbias[slm_idx], acc[r]));
        }
    }
        #else
            #if ZP_MODE <= 3
    float fixed_zp[ROWS_PER_SG];
    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        fixed_zp[r] = FUNC_CALL(load_zp)(zps, 0u, row_idx[r]);
    }
            #endif
    for (; k + 512u <= k_end; k += 512u) {
        uint4 wv[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv[r] = intel_sub_group_block_read4((const __global uint*)(wei_row[r] + (k >> 1)));
        }
        unroll_for (uint c = 0; c < 4u; ++c) {
            const uint k_blk = k + c * 128u;
            LOAD_U4_ACT_F32(k_blk, x0, x1, x2, x3, x4, x5, x6, x7)
            const float lane_sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            const uint g = U4_GROUP_INDEX(k_blk);
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const float s_g = FUNC_CALL(load_scale)(scales, g, row_idx[r]);
                #if ZP_MODE <= 3
                const float zp_g = fixed_zp[r];
                #else
                const float zp_g = FUNC_CALL(load_zp)(zps, g, row_idx[r]);
                #endif
                const uint w32 = (c == 0u) ? wv[r].s0 : ((c == 1u) ? wv[r].s1 : ((c == 2u) ? wv[r].s2 : wv[r].s3));
                const float dot_q = FUNC_CALL(dot8_4bit_q1)(w32, x0, x1, x2, x3, x4, x5, x6, x7);
                acc[r] = fma(dot_q, 16.0f * s_g, fma(lane_sum_x, -s_g * (16.0f + SIGN_OFFSET + zp_g), acc[r]));
            }
        }
    }
    for (; k + 128u <= k_end; k += 128u) {
        LOAD_U4_ACT_F32(k, x0, x1, x2, x3, x4, x5, x6, x7)
        const float lane_sum_x = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        const uint g = U4_GROUP_INDEX(k);
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint w32 = intel_sub_group_block_read((const __global uint*)(wei_row[r] + (k >> 1)));
            const float s_g = FUNC_CALL(load_scale)(scales, g, row_idx[r]);
            #if ZP_MODE <= 3
            const float zp_g = fixed_zp[r];
            #else
            const float zp_g = FUNC_CALL(load_zp)(zps, g, row_idx[r]);
            #endif
            const float dot_q = FUNC_CALL(dot8_4bit_q1)(w32, x0, x1, x2, x3, x4, x5, x6, x7);
            acc[r] = fma(dot_q, 16.0f * s_g, fma(lane_sum_x, -s_g * (16.0f + SIGN_OFFSET + zp_g), acc[r]));
        }
    }
    for (; k + 32u <= k_end; k += 32u) {
        const uint k_lane = k + lid * 2u;
        const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
        const float x0 = FUNC_CALL(cvt_act_to_f32)(LOAD_ACT1(k_lane));
        const float x1 = FUNC_CALL(cvt_act_to_f32)(LOAD_ACT1(k_lane + 1u));
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uchar b = wei_row[r][(k >> 1) + lid];
            int n0 = (int)(b & 0xFu);
            int n1 = (int)(b >> 4);
            #if WEI_SIGNED
            n0 = (n0 ^ 8) - 8;
            n1 = (n1 ^ 8) - 8;
            #endif
            const float s_g  = FUNC_CALL(load_scale)(scales, g, row_idx[r]);
            #if ZP_MODE <= 3
            const float zp_g = fixed_zp[r];
            #else
            const float zp_g = FUNC_CALL(load_zp)(zps, g, row_idx[r]);
            #endif
            const float sub  = ((float)n0 - zp_g) * x0 + ((float)n1 - zp_g) * x1;
            acc[r] = fma(sub, s_g, acc[r]);
        }
    }
        #endif
        #undef U4_GROUP_INDEX
    #else
        #if (SCALE_GROUP_SIZE % 64) == 0
            #define U8_GROUP_INDEX(k_blk64_expr) ((uint)(k_blk64_expr) / (uint)SCALE_GROUP_SIZE)
        #elif SCALE_GROUP_SIZE == 32
            #define U8_GROUP_INDEX(k_blk64_expr) (((uint)(k_blk64_expr) >> 5) + (lid >> 3))
        #elif SCALE_GROUP_SIZE == 16
            #define U8_GROUP_INDEX(k_blk64_expr) (((uint)(k_blk64_expr) >> 4) + (lid >> 2))
        #else
            #define U8_GROUP_INDEX(k_blk64_expr) (((uint)(k_blk64_expr) + lid * 4u) / (uint)SCALE_GROUP_SIZE)
        #endif

        #if USE_SLM_SCALE_ZP
    for (; k + 256u <= k_end; k += 256u) {
        uint4 wv[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv[r] = intel_sub_group_block_read4((const __global uint*)(wei_row[r] + k));
        }
            #if SCALE_GROUP_SIZE == 128
        float2 s2[ROWS_PER_SG];
        float2 z2[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint slm_off = (sg_row_base + r) * (uint)G_TOTAL + (k >> 7);
            s2[r] = vload2(0, slm_s16 + slm_off);
            z2[r] = vload2(0, slm_sbias + slm_off);
        }
            #endif
        unroll_for (uint c = 0; c < 4u; ++c) {
            const uint k_blk64 = k + c * 64u;
            const uint k_lane = k_blk64 + lid * 4u;
            const act_raw4_t xv = LOAD_ACT4(k_lane);
            const float x0 = FUNC_CALL(cvt_act_to_f32)(xv.s0);
            const float x1 = FUNC_CALL(cvt_act_to_f32)(xv.s1);
            const float x2 = FUNC_CALL(cvt_act_to_f32)(xv.s2);
            const float x3 = FUNC_CALL(cvt_act_to_f32)(xv.s3);
            #if SCALE_GROUP_SIZE != 128
            const uint g = U8_GROUP_INDEX(k_blk64);
            #endif
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const uint w32 = (c == 0u) ? wv[r].s0 : ((c == 1u) ? wv[r].s1 : ((c == 2u) ? wv[r].s2 : wv[r].s3));
                #if SCALE_GROUP_SIZE == 128
                const float s_g = (c < 2u) ? s2[r].s0 : s2[r].s1;
                const float zp_g = (c < 2u) ? z2[r].s0 : z2[r].s1;
                #else
                const uint slm_idx = (sg_row_base + r) * (uint)G_TOTAL + g;
                const float s_g = slm_s16[slm_idx];
                const float zp_g = slm_sbias[slm_idx];
                #endif
                const float sub = FUNC_CALL(dot4_8bit)(w32, x0, x1, x2, x3, zp_g);
                acc[r] = fma(sub, s_g, acc[r]);
            }
        }
    }
    for (; k + 64u <= k_end; k += 64u) {
        const uint k_lane = k + lid * 4u;
        const act_raw4_t xv = LOAD_ACT4(k_lane);
        const float x0 = FUNC_CALL(cvt_act_to_f32)(xv.s0);
        const float x1 = FUNC_CALL(cvt_act_to_f32)(xv.s1);
        const float x2 = FUNC_CALL(cvt_act_to_f32)(xv.s2);
        const float x3 = FUNC_CALL(cvt_act_to_f32)(xv.s3);
        const uint g = U8_GROUP_INDEX(k);
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint slm_idx = (sg_row_base + r) * (uint)G_TOTAL + g;
            const uint w32 = intel_sub_group_block_read((const __global uint*)(wei_row[r] + k));
            const float sub = FUNC_CALL(dot4_8bit)(w32, x0, x1, x2, x3, slm_sbias[slm_idx]);
            acc[r] = fma(sub, slm_s16[slm_idx], acc[r]);
        }
    }
    for (; k + 16u <= k_end; k += 16u) {
        const uint k_lane = k + lid;
        const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
        const float x0 = FUNC_CALL(cvt_act_to_f32)(LOAD_ACT1(k_lane));
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint slm_idx = (sg_row_base + r) * (uint)G_TOTAL + g;
            #if WEI_SIGNED
            const float wf = (float)(((const __global char*)wei_row[r])[k_lane]);
            #else
            const float wf = (float)(wei_row[r][k_lane]);
            #endif
            acc[r] = fma((wf - slm_sbias[slm_idx]) * x0, slm_s16[slm_idx], acc[r]);
        }
    }
        #else
            #if ZP_MODE <= 3
    float fixed_zp[ROWS_PER_SG];
    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        fixed_zp[r] = FUNC_CALL(load_zp)(zps, 0u, row_idx[r]);
    }
            #endif
    for (; k + 256u <= k_end; k += 256u) {
        uint4 wv[ROWS_PER_SG];
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            wv[r] = intel_sub_group_block_read4((const __global uint*)(wei_row[r] + k));
        }
        unroll_for (uint c = 0; c < 4u; ++c) {
            const uint k_blk64 = k + c * 64u;
            const uint k_lane = k_blk64 + lid * 4u;
            const act_raw4_t xv = LOAD_ACT4(k_lane);
            const float x0 = FUNC_CALL(cvt_act_to_f32)(xv.s0);
            const float x1 = FUNC_CALL(cvt_act_to_f32)(xv.s1);
            const float x2 = FUNC_CALL(cvt_act_to_f32)(xv.s2);
            const float x3 = FUNC_CALL(cvt_act_to_f32)(xv.s3);
            const uint g = U8_GROUP_INDEX(k_blk64);
            unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
                const uint w32 = (c == 0u) ? wv[r].s0 : ((c == 1u) ? wv[r].s1 : ((c == 2u) ? wv[r].s2 : wv[r].s3));
                const float s_g = FUNC_CALL(load_scale)(scales, g, row_idx[r]);
            #if ZP_MODE <= 3
                const float zp_g = fixed_zp[r];
            #else
                const float zp_g = FUNC_CALL(load_zp)(zps, g, row_idx[r]);
            #endif
                const float sub = FUNC_CALL(dot4_8bit)(w32, x0, x1, x2, x3, zp_g);
                acc[r] = fma(sub, s_g, acc[r]);
            }
        }
    }
    for (; k + 64u <= k_end; k += 64u) {
        const uint k_lane = k + lid * 4u;
        const act_raw4_t xv = LOAD_ACT4(k_lane);
        const float x0 = FUNC_CALL(cvt_act_to_f32)(xv.s0);
        const float x1 = FUNC_CALL(cvt_act_to_f32)(xv.s1);
        const float x2 = FUNC_CALL(cvt_act_to_f32)(xv.s2);
        const float x3 = FUNC_CALL(cvt_act_to_f32)(xv.s3);
        const uint g = U8_GROUP_INDEX(k);
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint w32 = intel_sub_group_block_read((const __global uint*)(wei_row[r] + k));
            const float s_g = FUNC_CALL(load_scale)(scales, g, row_idx[r]);
            #if ZP_MODE <= 3
            const float zp_g = fixed_zp[r];
            #else
            const float zp_g = FUNC_CALL(load_zp)(zps, g, row_idx[r]);
            #endif
            const float sub = FUNC_CALL(dot4_8bit)(w32, x0, x1, x2, x3, zp_g);
            acc[r] = fma(sub, s_g, acc[r]);
        }
    }
    for (; k + 16u <= k_end; k += 16u) {
        const uint k_lane = k + lid;
        const uint g = k_lane / (uint)SCALE_GROUP_SIZE;
        const float x0 = FUNC_CALL(cvt_act_to_f32)(LOAD_ACT1(k_lane));
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            #if WEI_SIGNED
            const float wf = (float)(((const __global char*)wei_row[r])[k_lane]);
            #else
            const float wf = (float)(wei_row[r][k_lane]);
            #endif
            const float s_g = FUNC_CALL(load_scale)(scales, g, row_idx[r]);
            #if ZP_MODE <= 3
            const float zp_g = fixed_zp[r];
            #else
            const float zp_g = FUNC_CALL(load_zp)(zps, g, row_idx[r]);
            #endif
            acc[r] = fma((wf - zp_g) * x0, s_g, acc[r]);
        }
    }
        #endif
        #undef U8_GROUP_INDEX
    #endif
#endif

    unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
        acc[r] = sub_group_reduce_add(acc[r]);
    }

#if LS == 1
    if (lid == 0u) {
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const uint n = n_base + r;
            if (n < (uint)N_SIZE) {
                dst[n] = FUNC_CALL(apply_epilogue)(acc[r], n, bias, other);
            }
        }
    }
#else
    __local float slm_red[WGN_SG * ROWS_PER_SG][LS];
    if (lid == 0u) {
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            slm_red[sg_n * (uint)ROWS_PER_SG + r][sg_k] = acc[r];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg_k == 0u) {
        unroll_for (uint r = 0; r < (uint)ROWS_PER_SG; ++r) {
            const float part = (lid < (uint)LS) ? slm_red[sg_n * (uint)ROWS_PER_SG + r][lid] : 0.0f;
            const float total = sub_group_reduce_add(part);
            const uint n = n_base + r;
            if (lid == 0u && n < (uint)N_SIZE) {
                dst[n] = FUNC_CALL(apply_epilogue)(total, n, bias, other);
            }
        }
    }
#endif
}

#undef LOAD_U4_ACT_F32
#undef LOAD_ACT8
#undef LOAD_ACT4
#undef LOAD_ACT1
#undef G_TOTAL
#undef WGN_ROWS
#undef USE_SLM_TRANSPOSED_U4
#undef SIGN_XOR_MASK
#undef SIGN_OFFSET
#undef act_raw_t
#undef act_raw4_t
#undef act_raw8_t
#undef scale_raw_t
#undef bias_raw_t
#undef other_raw_t
#undef out_raw_t
#undef FAST_SIMD32_U4
#undef GEMV_SIMD
