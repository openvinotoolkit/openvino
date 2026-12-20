// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// FullyConnected with 8-bit compressed weights for a few rows of activations (M <= 16), with DPAS:
//   y[m, n] = sum_k x[m, k] * scale[g, n] * (w[n, k] - zp[g, n]),  g = k / GROUP_SIZE
// x f16 [M, K]; w u8 / i8 [N, K] row major; scale f16 [G, N] (N innermost, G = K / GROUP_SIZE; [N] for per-channel);
// zp u8 / i8 [G, N], a scalar (or one-element tensor) or none; y f16 / f32 [M, N].
//
// One sub-group owns 16 output columns (lane = column n) and one K segment. Per 32 k a lane reads 32 contiguous bytes of
// its weight row and turns each dword (bytes c0 c1 c2 c3) into two B dwords with the 0x6400 trick: (c0, c2) and (c1, c3)
// as f16 1024 + c (i8 weights are flipped to c = w + 128 first). The lo dwords form the B operand of the first k16 step and
// the hi dwords the second, so DPAS k = 2i, 2i + 1 of the steps hold bytes 4i, 4i + 2 / 4i + 1, 4i + 3. The A operand
// matching both steps is one dword per lane and row: lane l reads x[2l], x[2l + 1], the low half goes to step 0, the high
// to step 1. Every step is followed by a DPAS of the same A against a B of -(1024 + bias + zp) (zb), which takes the
// offset off in the f32 accumulator: the B dwords then need no f16 math (IGC unpacks and repacks half2 math per dword,
// which made the kernel ALU bound). Grouped scales are applied when a group ends; per-channel scales after the K segments
// are summed.
//
// JIT: K_SIZE, N_SIZE, GROUP_SIZE, W_I8, ZP_MODE (0 none, 1 tensor, 2 scalar ZP_SCALAR, 3 one-element tensor), ZP_I8, OUT_F32, HAS_BIAS (BIAS_F32),
//      KS (K segments = sub-groups of the work-group, which owns 16 output columns), MT (A rows per DPAS:
//      1, 2, 4, 8), MTILES (A tiles per sub-group: 1, 2), KU (32-k steps per weight load: 1, 2)
// gws = [ceil(N / 16) * KS * 16, ceil(M / (MT * MTILES)), 1], lws = [KS * 16, 1, 1]

#include "include/batch_headers/common.cl"

#define SEG (K_SIZE / KS)
#define STEP (32 * KU)
#define ROWS (MT * MTILES)
#define PER_CHANNEL (GROUP_SIZE == K_SIZE)

#if SEG % STEP != 0
    #error "fully_connected_gemv.cl: the K segment must be a multiple of the step"
#endif
#if !PER_CHANNEL && (GROUP_SIZE % 32 != 0 || (SEG % GROUP_SIZE != 0))
    #error "fully_connected_gemv.cl: groups must be multiples of 32 and the K segments must hold whole groups"
#endif

#define AT MAKE_VECTOR_TYPE(short, MT)
#define CT MAKE_VECTOR_TYPE(float, MT)
#define UT MAKE_VECTOR_TYPE(uint, MT)
#define MAD intel_sub_group_f16_f16_matrix_mad_k16

#if MT == 1
    #define A_LO(v) as_short2(v).s0
    #define A_HI(v) as_short2(v).s1
#elif MT == 2
    #define A_LO(v) as_short4(v).even
    #define A_HI(v) as_short4(v).odd
#elif MT == 4
    #define A_LO(v) as_short8(v).even
    #define A_HI(v) as_short8(v).odd
#elif MT == 8
    #define A_LO(v) as_short16(v).even
    #define A_HI(v) as_short16(v).odd
#else
    #error "fully_connected_gemv.cl: MT must be 1, 2, 4 or 8"
#endif

// One dword of row m of x at k (lane l: x[m, k + 2l], x[m, k + 2l + 1]). Rows past M repeat the last row.
#define XD(m, k) xr[min((uint)(m), last_row) * (K_SIZE / 2) + ((k) / 2) + lane]
#if MT == 1
    #define LOAD_X(m0, k) XD(m0, k)
#elif MT == 2
    #define LOAD_X(m0, k) (uint2)(XD(m0, k), XD((m0) + 1, k))
#elif MT == 4
    #define LOAD_X(m0, k) (uint4)(XD(m0, k), XD((m0) + 1, k), XD((m0) + 2, k), XD((m0) + 3, k))
#else
    #define LOAD_X(m0, k) \
        (uint8)(XD(m0, k), XD((m0) + 1, k), XD((m0) + 2, k), XD((m0) + 3, k), XD((m0) + 4, k), XD((m0) + 5, k), XD((m0) + 6, k), XD((m0) + 7, k))
#endif

#define MAGIC 0x64006400u
#if W_I8
    #define W_FLIP 0x80808080u
    #define W_BIAS 128
#else
    #define W_FLIP 0u
    #define W_BIAS 0
#endif
#define B_LO(u) as_int((((u) ^ W_FLIP) & 0x00FF00FFu) | MAGIC)
#define B_HI(u) as_int(((((u) ^ W_FLIP) >> 8) & 0x00FF00FFu) | MAGIC)

#if ZP_MODE == 1 || ZP_MODE == 3
    #if ZP_I8
        #define ZP_T char
    #else
        #define ZP_T uchar
    #endif
    #define ZP_ARG , const __global ZP_T* zp
    #if ZP_MODE == 3
        #define ZP_AT(i) ((float)zp[0])
    #else
        #define ZP_AT(i) ((float)zp[i])
    #endif
#elif ZP_MODE == 2
    #define ZP_ARG
    #define ZP_AT(i) ((float)(ZP_SCALAR))
#else
    #define ZP_ARG
    #define ZP_AT(i) 0.0f
#endif
// B operand of -(1024 + bias + zp) f16 pairs (exact for integer zero points)
#define ZB_AT(i) ((int8)(as_int((half2)(convert_half(-1024.0f - (float)W_BIAS - ZP_AT(i))))))

#if HAS_BIAS
    #if BIAS_F32
        #define BIAS_ARG , const __global float* bias
        #define BIAS_AT(i) bias[i]
    #else
        #define BIAS_ARG , const __global half* bias
        #define BIAS_AT(i) convert_float(bias[i])
    #endif
    #define ADD_BIAS(s, i) s += BIAS_AT(i)
#else
    #define BIAS_ARG
    #define ADD_BIAS(s, i)
#endif

#if OUT_F32
    #define OUT_T float
    #define TO_OUT(v) (v)
#else
    #define OUT_T half
    #define TO_OUT(v) convert_half_rte(v)
#endif

REQD_SUB_GROUP_SIZE(16)
__attribute__((reqd_work_group_size(KS * 16, 1, 1)))
KERNEL(fully_connected_gemv)(const __global half* x, const __global uchar* w, const __global half* scale ZP_ARG BIAS_ARG, __global OUT_T* y, uint M) {
    const uint lane = get_sub_group_local_id();
    const uint kid = get_sub_group_id();
    const uint n0 = get_group_id(0) * 16;
    const uint m_base = get_group_id(1) * ROWS;
    const uint last_row = M - 1;
    const uint n = min(n0 + lane, (uint)(N_SIZE - 1));
    const uint k_begin = kid * SEG;

    const __global uint* xr = (const __global uint*)x;
    const __global uint* wr = (const __global uint*)(w + (size_t)n * K_SIZE + k_begin);
#if PER_CHANNEL
    const float sc = convert_float(scale[n]);
#endif

    CT acc[MTILES];
    unroll_for (uint t = 0; t < MTILES; t++) {
        acc[t] = (CT)0.0f;
    }
#if PER_CHANNEL
    const int8 zb = ZB_AT(n);
    #define accg acc
#else
    CT accg[MTILES];
    unroll_for (uint t = 0; t < MTILES; t++) {
        accg[t] = (CT)0.0f;
    }
    uint g = k_begin / GROUP_SIZE;
    int8 zb = ZB_AT(g * N_SIZE + n);
    float sc = convert_float(scale[g * N_SIZE + n]);
#endif

    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < SEG; k += STEP) {
#if KU == 2
        const uint16 wv = vload16(0, wr + k / 4);
#else
        const uint8 wv = vload8(0, wr + k / 4);
#endif
        unroll_for (uint u = 0; u < KU; u++) {
#if KU == 2
            const uint8 wu = u == 0 ? wv.lo : wv.hi;
#else
            const uint8 wu = wv;
#endif
            const int8 b0 = (int8)(B_LO(wu.s0), B_LO(wu.s1), B_LO(wu.s2), B_LO(wu.s3), B_LO(wu.s4), B_LO(wu.s5), B_LO(wu.s6), B_LO(wu.s7));
            const int8 b1 = (int8)(B_HI(wu.s0), B_HI(wu.s1), B_HI(wu.s2), B_HI(wu.s3), B_HI(wu.s4), B_HI(wu.s5), B_HI(wu.s6), B_HI(wu.s7));
            const uint kx = k_begin + k + 32 * u;
            unroll_for (uint t = 0; t < MTILES; t++) {
                const UT xv = LOAD_X(m_base + t * MT, kx);
                accg[t] = MAD(A_LO(xv), b0, accg[t]);
                accg[t] = MAD(A_LO(xv), zb, accg[t]);
                accg[t] = MAD(A_HI(xv), b1, accg[t]);
                accg[t] = MAD(A_HI(xv), zb, accg[t]);
            }
        }
#if !PER_CHANNEL
        if ((k + STEP) % GROUP_SIZE == 0) {
            unroll_for (uint t = 0; t < MTILES; t++) {
                acc[t] = fma((CT)sc, accg[t], acc[t]);
                accg[t] = (CT)0.0f;
            }
            if (k + STEP < SEG) {
                g++;
                zb = ZB_AT(g * N_SIZE + n);
                sc = convert_float(scale[g * N_SIZE + n]);
            }
        }
#endif
    }

#if KS > 1
    __local float slm[KS][ROWS][16];
    unroll_for (uint t = 0; t < MTILES; t++) {
        unroll_for (uint i = 0; i < MT; i++) {
    #if MT == 1
            slm[kid][t][lane] = acc[t];
    #else
            slm[kid][t * MT + i][lane] = acc[t][i];
    #endif
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (n0 + lane >= N_SIZE) {
        return;
    }
    // sub-group kid sums and stores rows kid, kid + KS, ...
    for (uint r = kid; r < ROWS; r += KS) {
        const uint m = m_base + r;
        if (m >= M) {
            break;
        }
        float s = 0.0f;
        unroll_for (uint p = 0; p < KS; p++) {
            s += slm[p][r][lane];
        }
    #if PER_CHANNEL
        s *= sc;
    #endif
        ADD_BIAS(s, n);
        y[(size_t)m * N_SIZE + n] = TO_OUT(s);
    }
#else
    if (n0 + lane >= N_SIZE) {
        return;
    }
    unroll_for (uint t = 0; t < MTILES; t++) {
        unroll_for (uint i = 0; i < MT; i++) {
            const uint m = m_base + t * MT + i;
            if (m < M) {
    #if MT == 1
                float s = acc[t];
    #else
                float s = acc[t][i];
    #endif
    #if PER_CHANNEL
                s *= sc;
    #endif
                ADD_BIAS(s, n);
                y[(size_t)m * N_SIZE + n] = TO_OUT(s);
            }
        }
    }
#endif
}
