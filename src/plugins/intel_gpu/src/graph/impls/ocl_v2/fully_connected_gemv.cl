// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// FullyConnected with 8 / 4-bit compressed weights for a few rows of activations (M <= 16), with DPAS:
//   y[m, n] = post_ops(sum_k x[m, k] * scale[g, n] * (w[n, k] - zp[g, n]) + bias[n]),  g = k / GROUP_SIZE
// x f16 [M, K]; w u8 / i8 / u4 / i4 [N, K] row major (4-bit: two per byte, element 2i in the low nibble);
// scale f16 / f32 [G, N] (N innermost, G = K / GROUP_SIZE; [N] for per-channel); zp [G, N] (u8 / i8 / u4 / i4 / f16), a scalar
// (or one-element tensor) or none; y [M, N] in OUTPUT_TYPE, after the fused primitives if any.
//
// One sub-group owns 16 output columns (lane = column n) and one K segment; per 32 k a lane reads 32 (8-bit) or 16 (4-bit)
// contiguous bytes of its weight row and turns them into the B operands of two k16 DPAS steps with the 0x6400 trick
// (bits OR 0x6400 = f16 1024 + value, exact):
// - 8-bit: each dword (bytes c0 c1 c2 c3) gives (c0, c2) for step 0 and (c1, c3) for step 1 (>> 8), so DPAS k = 2i, 2i + 1
//   of the steps hold bytes 4i, 4i + 2 / 4i + 1, 4i + 3. The A operand of both steps is one dword per lane and row:
//   lane l reads x[2l], x[2l + 1], the low half goes to step 0, the high one to step 1.
// - 4-bit: each dword (nibbles e0..e7) gives (e0, e4) and (e2, e6) (>> 8) for step 0, and, masked at bits 4..7, the
//   values 1024 + 16 e for (e1, e5) and (e3, e7) for step 1, which goes to its own accumulator scaled by 1 / 16. Step 0 then
//   holds k = 8a + 2b + 4c at DPAS k = 4a + 2b + c and step 1 the next k: lane l = 4a + 2b + c reads the x dword
//   4a + b + 2c (lane bits 0 and 1 swapped), low half for step 0, high half for step 1.
// i8 / i4 weights are flipped to w + 128 / w + 8 first (W_BIAS). After every step a DPAS of the same A against a B of
// -(1024 + bias + zp) (zb; 16 times that for the 4-bit step 1) takes the offset off in the f32 accumulator, so the B dwords
// need no f16 math (IGC unpacks and repacks half2 math per dword, which made the kernel ALU bound). Zero points that are
// not integers (f16) are taken off by a further DPAS against -zp. Grouped scales are applied when a group ends,
// per-channel scales after the K segments are summed.
//
// JIT: K_SIZE, N_SIZE, GROUP_SIZE, W_BITS (8, 4), W_SIGNED, SCALE_F32, ZP_MODE (0 none, 1 tensor, 2 scalar ZP_SCALAR, 3 one-element
//      tensor), ZP_KIND (0 u8, 1 i8, 2 u4, 3 i4, 4 f16), HAS_BIAS (BIAS_F32), KS (K segments = sub-groups of the work-group,
//      which owns 16 output columns), MT (A rows per DPAS: 1, 2, 4, 8), MTILES (A tiles per sub-group: 1, 2),
//      KU (32-k steps per weight load: 1, 2, 4 with at most 64 bytes per lane), OUTPUT_TYPE, fused ops (HAS_FUSED_OPS,
//      FC_OUT_RANK 2 / 3 and the output dims of the layout jit)
// gws = [ceil(N / 16) * KS * 16, ceil(M / (MT * MTILES)), 1], lws = [KS * 16, 1, 1]

#include "include/batch_headers/common.cl"
#include "include/batch_headers/fetch_data.cl"

#define SEG (K_SIZE / KS)
#define STEP (32 * KU)
#define ROWS (MT * MTILES)
#define PER_CHANNEL (GROUP_SIZE == K_SIZE)
// weight dwords per lane and 32 k
#define DPS W_BITS
#define ROW_BYTES (K_SIZE / 8 * W_BITS)

#if SEG % STEP != 0
    #error "fully_connected_gemv.cl: the K segment must be a multiple of the step"
#endif
#if !PER_CHANNEL && (GROUP_SIZE % 32 != 0 || SEG % GROUP_SIZE != 0 || (GROUP_SIZE % STEP != 0 && STEP % GROUP_SIZE != 0))
    #error "fully_connected_gemv.cl: groups must be multiples of 32, the K segments must hold whole groups, and a step whole groups or a part"
#endif

#define CT MAKE_VECTOR_TYPE(float, MT)
#define UT MAKE_VECTOR_TYPE(uint, MT)
#if W_BITS * KU == 4
    #define WVT uint4
    #define LOADW(p) vload4(0, p)
#elif W_BITS * KU == 8
    #define WVT uint8
    #define LOADW(p) vload8(0, p)
#elif W_BITS * KU == 16
    #define WVT uint16
    #define LOADW(p) vload16(0, p)
#else
    #error "fully_connected_gemv.cl: 16, 32 or 64 bytes per lane and load"
#endif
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

// The x dword lane l reads per 32 k: its own for 8-bit, lane bits 0 and 1 swapped for 4-bit.
#if W_BITS == 4
    #define X_LANE(l) (((l) & 12) | (((l) & 1) << 1) | (((l) >> 1) & 1))
#else
    #define X_LANE(l) (l)
#endif
// One dword of row m of x at k. Rows past M repeat the last row.
#define XD(m, k) xr[min((uint)(m), last_row) * (K_SIZE / 2) + ((k) / 2) + x_lane]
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
#if W_BITS == 8
    #if W_SIGNED
        #define W_FLIP 0x80808080u
        #define W_BIAS 128
    #else
        #define W_FLIP 0u
        #define W_BIAS 0
    #endif
    #define B_LO(u) as_int((((u) ^ W_FLIP) & 0x00FF00FFu) | MAGIC)
    #define B_HI(u) as_int(((((u) ^ W_FLIP) >> 8) & 0x00FF00FFu) | MAGIC)
#else
    #if W_SIGNED
        #define W_FLIP 0x88888888u
        #define W_BIAS 8
    #else
        #define W_FLIP 0u
        #define W_BIAS 0
    #endif
    // nibbles at bits 0..3 (value e) or 4..7 (value 16 e) of both halves
    #define B4_1(v) as_int(((v) & 0x000F000Fu) | MAGIC)
    #define B4_16(v) as_int(((v) & 0x00F000F0u) | MAGIC)
#endif

#if ZP_MODE == 1 || ZP_MODE == 3
    #define ZP_ARG , const __global uchar* zp
    #if ZP_KIND == 0
        #define ZP_VAL(i) ((float)zp[i])
    #elif ZP_KIND == 1
        #define ZP_VAL(i) ((float)((const __global char*)zp)[i])
    #elif ZP_KIND == 2
        #define ZP_VAL(i) ((float)((zp[(i) / 2] >> (((i) % 2) * 4)) & 0xF))
    #elif ZP_KIND == 3
        #define ZP_VAL(i) ((float)(((int)((uint)zp[(i) / 2] << (28 - ((i) % 2) * 4))) >> 28))
    #else
        #define ZP_VAL(i) convert_float(((const __global half*)zp)[i])
    #endif
    #if ZP_MODE == 3
        #define ZP_AT(i) ZP_VAL(0)
    #else
        #define ZP_AT(i) ZP_VAL(i)
    #endif
    #define ZP_INT (ZP_KIND != 4)
#elif ZP_MODE == 2
    #define ZP_ARG
    #define ZP_AT(i) ((float)(ZP_SCALAR))
    #define ZP_INT 1
#else
    #define ZP_ARG
    #define ZP_AT(i) 0.0f
    #define ZP_INT 1
#endif
// B operands of a constant per lane: f16 pairs of v
#define B_CONST(v) ((int8)(as_int((half2)(convert_half(v)))))
// Integer zero points are part of zb (exact in f16); others are taken off by a DPAS against zz = -zp on their own.
#if ZP_INT
    #define ZB_AT(i) B_CONST(-1024.0f - (float)W_BIAS - ZP_AT(i))
    #define ZB16_AT(i) B_CONST(-1024.0f - 16.0f * ((float)W_BIAS + ZP_AT(i)))
#else
    #define ZB_AT(i) B_CONST(-1024.0f - (float)W_BIAS)
    #define ZB16_AT(i) B_CONST(-1024.0f - 16.0f * (float)W_BIAS)
    #define ZZ_AT(i) B_CONST(-ZP_AT(i))
#endif

#if SCALE_F32
    #define SCALE_T float
#else
    #define SCALE_T half
#endif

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

#if PER_CHANNEL
    #define APPLY_SCALE(s) s *= sc
#else
    #define APPLY_SCALE(s)
#endif

// The output coordinates of row m (all dims but the last, which is n) for the fused primitives: bfyx coordinates of the
// [rows, N] / [B, F, N] output.
#if HAS_FUSED_OPS
    #if FC_OUT_RANK == 2
        #define FC_COORDS(m) const uint ob = (m); const uint of = n; const uint oy = 0; const uint ox = 0
    #elif FC_OUT_RANK == 3
        #define FC_COORDS(m) const uint ob = (m) / OUTPUT_FEATURE_NUM; const uint of = (m) % OUTPUT_FEATURE_NUM; const uint oy = n; const uint ox = 0
    #else
        #error "fully_connected_gemv.cl: fused primitives need a 2D or 3D output"
    #endif
    #define STORE(m, s) do { FC_COORDS(m); FUSED_OPS; y[(size_t)(m) * N_SIZE + n] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT); } while (0)
#else
    #define STORE(m, s) y[(size_t)(m) * N_SIZE + n] = TO_OUTPUT_TYPE(s)
#endif

REQD_SUB_GROUP_SIZE(16)
__attribute__((reqd_work_group_size(KS * 16, 1, 1)))
KERNEL(fully_connected_gemv)(OPTIONAL_SHAPE_INFO_ARG
                             const __global half* x,
                             const __global uchar* w,
                             const __global SCALE_T* scale ZP_ARG BIAS_ARG,
                             __global OUTPUT_TYPE* y,
                             uint M
#if HAS_FUSED_OPS_DECLS
                             , FUSED_OPS_DECLS
#endif
) {
    const uint lane = get_sub_group_local_id();
    const uint x_lane = X_LANE(lane);
    const uint kid = get_sub_group_id();
    const uint n0 = get_group_id(0) * 16;
    const uint m_base = get_group_id(1) * ROWS;
    const uint last_row = M - 1;
    const uint n = min(n0 + lane, (uint)(N_SIZE - 1));
    const uint k_begin = kid * SEG;

    const __global uint* xr = (const __global uint*)x;
    const __global uint* wr = (const __global uint*)(w + (size_t)n * ROW_BYTES + k_begin / 8 * W_BITS);
#if PER_CHANNEL
    const float sc = convert_float(scale[n]);
#endif

    CT acc[MTILES];
    unroll_for (uint t = 0; t < MTILES; t++) {
        acc[t] = (CT)0.0f;
    }
    // accg: the current group (the whole segment for per-channel scales); acch: the 4-bit step 1 values, times 16
#if PER_CHANNEL && W_BITS == 8
    #define accg acc
#else
    CT accg[MTILES];
    unroll_for (uint t = 0; t < MTILES; t++) {
        accg[t] = (CT)0.0f;
    }
#endif
#if W_BITS == 4
    CT acch[MTILES];
    unroll_for (uint t = 0; t < MTILES; t++) {
        acch[t] = (CT)0.0f;
    }
#endif
#if PER_CHANNEL
    #define ZP_IDX n
#else
    uint g = k_begin / GROUP_SIZE;
    float sc = convert_float(scale[g * N_SIZE + n]);
    #define ZP_IDX (g * N_SIZE + n)
#endif
    int8 zb = ZB_AT(ZP_IDX);
#if W_BITS == 4
    int8 zb16 = ZB16_AT(ZP_IDX);
#endif
#if !ZP_INT
    int8 zz = ZZ_AT(ZP_IDX);
#endif

    // Ends the group: scales and adds its sums, loads the next group's scale and zero point (if any in the segment).
#if W_BITS == 4
    #define GROUP_SUM(t) (accg[t] + acch[t] * 0.0625f)
    #define GROUP_RESET(t) accg[t] = (CT)0.0f; acch[t] = (CT)0.0f
#else
    #define GROUP_SUM(t) accg[t]
    #define GROUP_RESET(t) accg[t] = (CT)0.0f
#endif
#if W_BITS == 4 && ZP_INT
    #define NEXT_ZP() zb = ZB_AT(ZP_IDX); zb16 = ZB16_AT(ZP_IDX)
#elif W_BITS == 4
    #define NEXT_ZP() zz = ZZ_AT(ZP_IDX)
#elif ZP_INT
    #define NEXT_ZP() zb = ZB_AT(ZP_IDX)
#else
    #define NEXT_ZP() zz = ZZ_AT(ZP_IDX)
#endif
#define END_GROUP(k_end)                                          \
    unroll_for (uint t = 0; t < MTILES; t++) {                    \
        acc[t] = fma((CT)sc, GROUP_SUM(t), acc[t]);                \
        GROUP_RESET(t);                                           \
    }                                                             \
    if ((k_end) < SEG) {                                          \
        g++;                                                      \
        sc = convert_float(scale[g * N_SIZE + n]);                \
        NEXT_ZP();                                                \
    }

    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0; k < SEG; k += STEP) {
        const WVT wv = LOADW(wr + k / 32 * DPS);
        unroll_for (uint u = 0; u < KU; u++) {
#if W_BITS == 8
            const int8 b0 = (int8)(B_LO(wv[8 * u + 0]), B_LO(wv[8 * u + 1]), B_LO(wv[8 * u + 2]), B_LO(wv[8 * u + 3]),
                                   B_LO(wv[8 * u + 4]), B_LO(wv[8 * u + 5]), B_LO(wv[8 * u + 6]), B_LO(wv[8 * u + 7]));
            const int8 b1 = (int8)(B_HI(wv[8 * u + 0]), B_HI(wv[8 * u + 1]), B_HI(wv[8 * u + 2]), B_HI(wv[8 * u + 3]),
                                   B_HI(wv[8 * u + 4]), B_HI(wv[8 * u + 5]), B_HI(wv[8 * u + 6]), B_HI(wv[8 * u + 7]));
#else
            const uint t0 = wv[4 * u + 0] ^ W_FLIP, t1 = wv[4 * u + 1] ^ W_FLIP, t2 = wv[4 * u + 2] ^ W_FLIP, t3 = wv[4 * u + 3] ^ W_FLIP;
            const uint h0 = t0 >> 8, h1 = t1 >> 8, h2 = t2 >> 8, h3 = t3 >> 8;
            const int8 b0 = (int8)(B4_1(t0), B4_1(h0), B4_1(t1), B4_1(h1), B4_1(t2), B4_1(h2), B4_1(t3), B4_1(h3));
            const int8 b1 = (int8)(B4_16(t0), B4_16(h0), B4_16(t1), B4_16(h1), B4_16(t2), B4_16(h2), B4_16(t3), B4_16(h3));
#endif
            const uint kx = k_begin + k + 32 * u;
            unroll_for (uint t = 0; t < MTILES; t++) {
                const UT xv = LOAD_X(m_base + t * MT, kx);
                accg[t] = MAD(A_LO(xv), b0, accg[t]);
                accg[t] = MAD(A_LO(xv), zb, accg[t]);
#if W_BITS == 4
                acch[t] = MAD(A_HI(xv), b1, acch[t]);
                acch[t] = MAD(A_HI(xv), zb16, acch[t]);
#else
                accg[t] = MAD(A_HI(xv), b1, accg[t]);
                accg[t] = MAD(A_HI(xv), zb, accg[t]);
#endif
#if !ZP_INT
                accg[t] = MAD(A_LO(xv), zz, accg[t]);
                accg[t] = MAD(A_HI(xv), zz, accg[t]);
#endif
            }
#if !PER_CHANNEL && GROUP_SIZE < STEP
            if ((32 * (u + 1)) % GROUP_SIZE == 0) {
                END_GROUP(k + 32 * (u + 1));
            }
#endif
        }
#if !PER_CHANNEL && GROUP_SIZE >= STEP
        if ((k + STEP) % GROUP_SIZE == 0) {
            END_GROUP(k + STEP);
        }
#endif
    }
#if PER_CHANNEL && W_BITS == 4
    unroll_for (uint t = 0; t < MTILES; t++) {
        acc[t] = GROUP_SUM(t);
    }
#endif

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
        APPLY_SCALE(s);
        ADD_BIAS(s, n);
        STORE(m, s);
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
                APPLY_SCALE(s);
                ADD_BIAS(s, n);
                STORE(m, s);
            }
        }
    }
#endif
}
