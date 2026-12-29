
// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/sub_group_block_read.cl"

// FAKE_GROUP_SIZE (set by the host, see get_gemv_iteration_size()): the K-elements of one gk-iteration of the inner
// GEMV loop. An iteration lies inside one quantization group or, when the groups are smaller, is split between groups.

// Number of K-elements each work-item handles per gk-iteration via the
// intel_sub_group_block_read tile. Drives the inner-loop variant selection.
// Supported values: 2 (FAKE_GROUP_SIZE = 1 * SUBGROUP_SIZE * 2, e.g. SG=16 + 32),
// 4 (e.g. SG=32 + FAKE=128 or SG=16 + FAKE=64), and 8 (SG=16 + FAKE=128).
#define ELEMS_PER_LANE (FAKE_GROUP_SIZE / SUBGROUP_SIZE)

// Groups smaller than a gk-iteration (e.g. 32-weight groups with 32-wide subgroups) change inside it, so each lane
// uses the scale and zero point of its own elements. Of the iteration, a 4-bit lane holds K-elements 2 * lane, 2 * lane + 1
// and, with 4 elements per lane, the same 2 * SUBGROUP_SIZE further; an 8-bit lane holds lane + j * SUBGROUP_SIZE.
#define GATE_UP_SPLIT (GATE_UP_GROUP_SIZE < FAKE_GROUP_SIZE)
#define DOWN_SPLIT    (DOWN_GROUP_SIZE < FAKE_GROUP_SIZE)
// Each of gate_up and down is compiled with its own FAKE_GROUP_SIZE. The Xe3p SIMD32 GEMV (FAST_SIMD32_*, set by the
// host) does not use it.
#if (GATE_UP_ENABLE && !FAST_SIMD32_GATE_UP_U4 && GATE_UP_SPLIT && GATE_UP_GROUP_SIZE != SUBGROUP_SIZE) || \
    (DOWN_ENABLE && !FAST_SIMD32_DOWN_U4 && DOWN_SPLIT && DOWN_GROUP_SIZE != SUBGROUP_SIZE)
#    error "Split GEMV iterations require the group size to be SUBGROUP_SIZE"
#endif

#ifndef U4_GROUP_LOAD8
#    define U4_GROUP_LOAD8 0
#endif
// U4_GROUP_LOAD8 decodes unsigned nibbles, 2 per lane, of one 64-element group per iteration
#if U4_GROUP_LOAD8 && (SUBGROUP_SIZE != 32 || FAKE_GROUP_SIZE != 64 || GATE_UP_SPLIT || DOWN_SPLIT || WEIGHT_IS_SIGNED)
#    error "U4_GROUP_LOAD8 requires SUBGROUP_SIZE 32, FAKE_GROUP_SIZE 64 without split iterations, and unsigned weights"
#endif

// Expert slots per token of the batched GEMV buffers: MAX_TOPK, plus one with the shared expert. The work-groups map to
// them through moe_grid_map().
#if SHARED_EXPERT_ENABLE
#define EXPERTS_PER_TOKEN (MAX_TOPK + 1)
#else
#define EXPERTS_PER_TOKEN MAX_TOPK
#endif
// MOE_SHARED_SPLIT (MOE_WIDE + SHARED_MIXED): grid slots of the 8-bit shared expert per token. Part p of the shared expert
// computes rows [p, p + 1) * N / MOE_SHARED_SPLIT with N_BLOCK / MOE_SHARED_SPLIT rows per subgroup: its rows are twice as
// long in bytes as the 4-bit routed ones, so with one part its subgroups would be the slowest of the dispatch. The buffers
// keep EXPERTS_PER_TOKEN slots per token: the parts write disjoint rows of the one shared slot.
#ifndef MOE_SHARED_SPLIT
#    define MOE_SHARED_SPLIT 1
#endif
#if SHARED_EXPERT_ENABLE && SHARED_MIXED && MOE_WIDE
#    define MOE_GRID_SLOTS (MAX_TOPK + MOE_SHARED_SPLIT)
#    define MOE_SHARED_ROWS (N_BLOCK / MOE_SHARED_SPLIT)
#    if N_BLOCK % MOE_SHARED_SPLIT != 0
#        error "MOE_SHARED_SPLIT must divide N_BLOCK"
#    endif
#else
#    define MOE_GRID_SLOTS EXPERTS_PER_TOKEN
#    define MOE_SHARED_ROWS N_BLOCK
#endif
// MOE_SHARED_FIRST (MOE_WIDE + SHARED_MIXED): a token's work-groups are assigned in dispatch order (group id 0 fastest) to
// the shared expert's blocks first, then to the routed ones. The GPU starts the groups in order, so the longest blocks (u8
// rows) now start first instead of last; this shortens the dispatch even when all its groups fit in one wave.
#ifndef MOE_SHARED_FIRST
#    define MOE_SHARED_FIRST 0
#endif
// (token, grid slot, block) of the work-group: block = the group id of dim 2 of the unmapped grid
inline void FUNC(moe_grid_map)(int* token, int* slot, int* block) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    // {N / (SUBGROUP_NUM * N_BLOCK), SUBGROUP_SIZE, token_num * EXPERTS_PER_TOKEN * SUBGROUP_NUM}
    const int g0 = get_group_id(2);
    const int g2 = get_group_id(0);
#else
    const int g0 = get_group_id(0);
    const int g2 = get_group_id(2);
#endif
#if MOE_SHARED_FIRST && MOE_WIDE && MOE_GRID_SLOTS > MAX_TOPK
    const int parts = MOE_GRID_SLOTS - MAX_TOPK;
    const int l = g0 % MOE_GRID_SLOTS + MOE_GRID_SLOTS * g2;  // the group's position among its token's groups
    const int sh = parts * (int)get_num_groups(2);           // the shared expert's groups
    *token = g0 / MOE_GRID_SLOTS;
    if (l < sh) {
        *slot = MAX_TOPK + l % parts;
        *block = l / parts;
    } else {
        *slot = (l - sh) % MAX_TOPK;
        *block = (l - sh) / MAX_TOPK;
    }
#else
    *token = g0 / MOE_GRID_SLOTS;
    *slot = g0 % MOE_GRID_SLOTS;
    *block = g2;
#endif
}

#include "moe_gate_activation.cl"

#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
inline float FUNC(moe_gemm2_swiglu_clamp)(float gate_val, float up_val) {
#    ifdef GEMM2_SCALE_FACTOR
    const float sf = (float)(GEMM2_SCALE_FACTOR);
    gate_val *= sf;
    up_val   *= sf;
#    endif
    gate_val = fmin(gate_val, (float)(GEMM2_CLAMP_MAX));
    up_val   = clamp(up_val, (float)(GEMM2_CLAMP_MIN), (float)(GEMM2_CLAMP_MAX));
    const float g_sw = gate_val / (1.0f + native_exp(-(float)(GEMM2_SWISH_BETA) * gate_val));
    float res = (up_val + (float)(GEMM2_UP_ADD_VAL)) * g_sw;
#    ifdef GEMM2_SCALE_FACTOR
    res /= sf;
#    endif
    return res;
}
#endif

// HAS_ZP: 1 = asymmetric quantization (subtract zero point), 0 = symmetric (no zero point)
#if HAS_ZP
#    define ZP_ADJUST_2(sum0, sum1, xg_sum_gk, z0, z1) ((sum0) - (xg_sum_gk) * (z0)), ((sum1) - (xg_sum_gk) * (z1))
#    define ZP_ADJUST_4(sum0123, xg_sum_gk, z) ((sum0123) - (xg_sum_gk) * (z))
#else
#    define ZP_ADJUST_2(sum0, sum1, xg_sum_gk, z0, z1) (sum0), (sum1)
#    define ZP_ADJUST_4(sum0123, xg_sum_gk, z) (sum0123)
#endif

// WEIGHT_IS_SIGNED: sign extension helpers for i4/i8 weights
#if WEIGHT_IS_SIGNED
// 4-bit sign extension: [0,15] -> [-8,7]. If bit3 is set, OR with 0xF0 to sign-extend to char.
#    define DEQUANT_4BIT_LO(v) convert_half((char)(((v) & 0x08) ? ((v) | 0xF0) : ((v) & 0x0F)))
#    define DEQUANT_4BIT_HI(v) convert_half((char)((((v) >> 4) & 0x08) ? (((v) >> 4) | 0xF0) : (((v) >> 4) & 0x0F)))
// 8-bit sign extension: reinterpret uchar as signed char
#    define DEQUANT_8BIT(v)    convert_half(as_char(v))
#    define MOE_SIGN_OFFSET    8.0f
#    define MOE_SYM_BIAS_H     ((half)0.375h)
#else
#    define DEQUANT_4BIT_LO(v) convert_half((v) & 0x0F)
#    define DEQUANT_4BIT_HI(v) convert_half((v) >> 4)
#    define DEQUANT_8BIT(v)    convert_half(v)
#    define MOE_SIGN_OFFSET    0.0f
#    define MOE_SYM_BIAS_H     ((half)0.25h)
#endif

inline float FUNC(moe_zp4_lo)(uchar zb, bool zp_signed) {
    const uchar v = zb & 0x0F;
    return zp_signed ? (float)(char)((v & 0x08) ? (v | 0xF0) : v) : (float)v;
}

inline float FUNC(moe_zp4_hi)(uchar zb, bool zp_signed) {
    return FUNC_CALL(moe_zp4_lo)(zb >> 4, zp_signed);
}

inline float FUNC(moe_zp8)(uchar v, bool zp_signed) {
    return zp_signed ? (float)as_char(v) : (float)v;
}

// get_global_id(2) is subgroup-uniform (LWS {1, SUBGROUP_SIZE, SUBGROUP_NUM}); under U4_GROUP_LOAD8 the broadcast keeps the
// row addresses scalar. Only U4_GROUP_LOAD8 uses it, which leaves the code generated for the other variants unchanged.
#if U4_GROUP_LOAD8
#define MOE_SG_UNIFORM_GID(dim) sub_group_broadcast((int)get_global_id(dim), 0)
#else
#define MOE_SG_UNIFORM_GID(dim) get_global_id(dim)
#endif

// U4_GROUP_LOAD8 path (unsigned u4 only): unpack a uint of 4 u4 pairs into exact half nibble values.
// (0x6400 | n) is 1024 + n in fp16, so subtracting 1024 is exact and equals convert_half(n).
#define MOE_U4X4_UNPACK(w, lo, hi, o)                                                                    \
    {                                                                                                    \
        const half2 l02 = as_half2(((w) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h);         \
        const half2 l13 = as_half2((((w) >> 8) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h);  \
        const half2 h02 = as_half2((((w) >> 4) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h);  \
        const half2 h13 = as_half2((((w) >> 12) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h); \
        lo[(o) + 0] = l02.s0;                                                                            \
        lo[(o) + 1] = l13.s0;                                                                            \
        lo[(o) + 2] = l02.s1;                                                                            \
        lo[(o) + 3] = l13.s1;                                                                            \
        hi[(o) + 0] = h02.s0;                                                                            \
        hi[(o) + 1] = h13.s0;                                                                            \
        hi[(o) + 2] = h02.s1;                                                                            \
        hi[(o) + 3] = h13.s1;                                                                            \
    }
#define MOE_U4X8_UNPACK(v, lo, hi)        \
    {                                     \
        const uint2 w_ = as_uint2(v);     \
        MOE_U4X4_UNPACK(w_.s0, lo, hi, 0) \
        MOE_U4X4_UNPACK(w_.s1, lo, hi, 4) \
    }

// Split iteration (see GATE_UP_SPLIT): the iteration holds FAKE_GROUP_SIZE / GS whole groups. E.g. SUBGROUP_SIZE 32, GS 32:
//   K-elements:       0..31 | 32..63 | 64..95 | 96..127
//   group:              g0  |   g1   |   g2   |   g3
//   MOE_SPLIT_LOAD:   lane k loads the scales/zero points of rows n, n + 1 for g_k (lanes past the last group repeat it)
//   u4 term OFF = 0:  lane l holds K {2l, 2l + 1}        -> g0 (l < 16), g1 (l >= 16)
//   u4 term OFF = 64: lane l holds K {64 + 2l, 65 + 2l}  -> g2 (l < 16), g3 (l >= 16)
//   u8 element j:     lane l holds K 32j + l             -> g_j
// Each lane then takes the scale/zero point of its own group from the loading lane (MOE_SPLIT_PICK_*).
#if HAS_ZP
#    define MOE_SPLIT_LOAD_ZP8(lg)                                  \
        const float lz0_ = FUNC_CALL(moe_zp8)(Z[lg], zp_signed);    \
        const float lz1_ = FUNC_CALL(moe_zp8)(Z[(lg) + 1], zp_signed);
#    define MOE_SPLIT_LOAD_ZP4(lg)                                      \
        float lz0_, lz1_;                                               \
        if (zp_int4) {                                                  \
            const uchar zb_ = Z[(lg) / 2];                              \
            lz0_ = FUNC_CALL(moe_zp4_lo)(zb_, zp_signed);               \
            lz1_ = FUNC_CALL(moe_zp4_hi)(zb_, zp_signed);               \
        } else {                                                        \
            lz0_ = FUNC_CALL(moe_zp8)(Z[lg], zp_signed);                \
            lz1_ = FUNC_CALL(moe_zp8)(Z[(lg) + 1], zp_signed);          \
        }
#    define MOE_SPLIT_ZP(expr) (expr)
#else
#    define MOE_SPLIT_LOAD_ZP8(lg)
#    define MOE_SPLIT_LOAD_ZP4(lg)
#    define MOE_SPLIT_ZP(expr) 0.0f
#endif
#define MOE_SPLIT_LOAD(GS, LOAD_ZP)                                                                         \
    const int lg_ = (gk * (FAKE_GROUP_SIZE / (GS)) + min(id_local, FAKE_GROUP_SIZE / (GS) - 1)) * scale_row_stride; \
    const float ls0_ = (float)S[lg_];                                                                       \
    const float ls1_ = (float)S[lg_ + 1];                                                                   \
    LOAD_ZP(lg_)
// A 4-bit term's 2 * SUBGROUP_SIZE K-elements span two groups, the first in lanes below GS / 2. Two uniform broadcasts
// and a select are ~3x faster on Xe2 than a shuffle whose source lane differs per lane; both broadcasts are evaluated by
// every lane (as select arguments), since sub-group functions must not run divergently.
#define MOE_SPLIT_PICK_U4(v, OFF, GS) \
    select(sub_group_broadcast(v, (uint)((OFF) / (GS))), sub_group_broadcast(v, (uint)((OFF) / (GS) + 1)), (int)(id_local >= (GS) / 2))
// One weight byte per row: K-elements OFF + 2 * lane (low nibble, activation A_LO) and OFF + 2 * lane + 1 (high, A_HI)
#define MOE_SPLIT_U4_TERM(OFF, A_LO, A_HI, W0, W1, GS)                                                     \
    {                                                                                                      \
        const half p0_ = fma(A_HI, DEQUANT_4BIT_HI(W0), (A_LO) * DEQUANT_4BIT_LO(W0));                     \
        const half p1_ = fma(A_HI, DEQUANT_4BIT_HI(W1), (A_LO) * DEQUANT_4BIT_LO(W1));                     \
        const float x_ = (float)(A_LO) + (float)(A_HI);                                                    \
        sum_all0 += ((float)p0_ - x_ * MOE_SPLIT_ZP(MOE_SPLIT_PICK_U4(lz0_, OFF, GS))) * MOE_SPLIT_PICK_U4(ls0_, OFF, GS); \
        sum_all1 += ((float)p1_ - x_ * MOE_SPLIT_ZP(MOE_SPLIT_PICK_U4(lz1_, OFF, GS))) * MOE_SPLIT_PICK_U4(ls1_, OFF, GS); \
    }
// Block-read element J of a lane: K-element J * SUBGROUP_SIZE + lane, all in group J
#define MOE_SPLIT_PICK_U8(v, J) sub_group_broadcast(v, (uint)(J))
#define MOE_SPLIT_U8_TERM(J, A, W0, W1)                                                                                         \
    {                                                                                                                           \
        sum_all0 += (float)(A) * ((float)DEQUANT_8BIT(W0) - MOE_SPLIT_ZP(MOE_SPLIT_PICK_U8(lz0_, J))) * MOE_SPLIT_PICK_U8(ls0_, J); \
        sum_all1 += (float)(A) * ((float)DEQUANT_8BIT(W1) - MOE_SPLIT_ZP(MOE_SPLIT_PICK_U8(lz1_, J))) * MOE_SPLIT_PICK_U8(ls1_, J); \
    }

// Per-expert byte strides for compression code DT (0=u4/i4, 1=u8/i8, 2=f16) and group size GS.
// N*K is INTERMEDIATE_SIZE*HIDDEN_SIZE for all three GEMMs.
#define MOE_WEI_PROD ((size_t)INTERMEDIATE_SIZE * (size_t)HIDDEN_SIZE)
#define MOE_EXPERT_WEI_BYTES(DT) ((DT) == 0 ? (MOE_WEI_PROD) / 2 : ((DT) == 2 ? (MOE_WEI_PROD) * 2 : (MOE_WEI_PROD)))
#define MOE_EXPERT_WEI_ELEMS(DT) (MOE_EXPERT_WEI_BYTES(DT) / sizeof(MOE_WEI_DT))
// Zero points follow their own dtype (ZP_INT4: packed u4/i4), e.g. GGUF Q4_1/Q4_K pair u4 weights with u8 zero points.
#define MOE_EXPERT_ZP_BYTES(ZP_INT4, GS) ((ZP_INT4) ? (MOE_WEI_PROD) / 2 / (GS) : (MOE_WEI_PROD) / (GS))

// SHARED_MIXED: the shared expert is the extra slot of the routed experts' dispatches although its weights are 8-bit
// (SHARED_WEIGHT_IS_SIGNED) with SHARED_GATE_UP_GROUP_SIZE / SHARED_DOWN_GROUP_SIZE groups, multiples of FAKE_GROUP_SIZE,
// and 8-bit zero points if SHARED_HAS_ZP, while the routed ones are 4-bit. The group sums of x (xg_sum) also serve its zero points.
#define GATE_UP_XG_SUM ((HAS_ZP || (SHARED_MIXED && SHARED_HAS_ZP)) && !GATE_UP_SPLIT)
#define DOWN_XG_SUM    ((HAS_ZP || (SHARED_MIXED && SHARED_HAS_ZP)) && !DOWN_SPLIT)

#if SHARED_EXPERT_ENABLE && SHARED_MIXED
// The 8-bit rows read x2 as interleaved for the 4-bit routed experts: of a gk-iteration, lane l holds the K-elements 2l and
// 2l + 1 (+ 2 * SUBGROUP_SIZE * j) as its activations j and j + SH_NU, which are the bytes of the j-th ushort it block-reads
// from a row.
#    define SH_NU (ELEMS_PER_LANE / 2)
#    if SHARED_WEIGHT_IS_SIGNED
#        define SH_DQ(v) ((float)as_char((uchar)(v)))
#    else
#        define SH_DQ(v) ((float)(uchar)(v))
#    endif
#    define SH_TERM(T, W, A_LO, A_HI) T = fma((float)(A_LO), SH_DQ((W) & 0xff), fma((float)(A_HI), SH_DQ((W) >> 8), T))

// Rows n and n + 1 of an 8-bit weight [N, K] with gs-wide groups (f16 scales, 8-bit zero points [K / gs, N]), reduced
inline float2 FUNC(shared_u8_rows2)(const __global uchar* w,
                                    const __global half* s,
                                    const __global uchar* z,
                                    int n,
                                    int N,
                                    int K,
                                    int gs,
                                    bool zp_signed,
                                    const __local half* x2,
                                    const __local float* xg_sum) {
    const __global uchar* B0 = w + n * K;
    const __global uchar* B1 = B0 + K;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    unroll_for(int g0 = 0; g0 < K; g0 += gs) {
        const int gi = g0 / gs;
        float t0 = 0.0f;
        float t1 = 0.0f;
        float xs = 0.0f;
        unroll_for(int k = g0; k < g0 + gs; k += FAKE_GROUP_SIZE) {
#    if SH_NU == 1
            const half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + k));
            const ushort w0 = intel_sub_group_block_read_us((const __global ushort*)(B0 + k));
            const ushort w1 = intel_sub_group_block_read_us((const __global ushort*)(B1 + k));
            SH_TERM(t0, w0, a.s0, a.s1);
            SH_TERM(t1, w1, a.s0, a.s1);
#    elif SH_NU == 2
            const half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + k));
            const ushort2 w0 = intel_sub_group_block_read_us2((const __global ushort*)(B0 + k));
            const ushort2 w1 = intel_sub_group_block_read_us2((const __global ushort*)(B1 + k));
            SH_TERM(t0, w0.s0, a.s0, a.s2);
            SH_TERM(t0, w0.s1, a.s1, a.s3);
            SH_TERM(t1, w1.s0, a.s0, a.s2);
            SH_TERM(t1, w1.s1, a.s1, a.s3);
#    else
#        error "SHARED_MIXED needs 2 or 4 elements per lane"
#    endif
#    if SHARED_HAS_ZP
            xs += xg_sum[k / FAKE_GROUP_SIZE];
#    endif
        }
#    if SHARED_HAS_ZP
        t0 -= xs * FUNC_CALL(moe_zp8)(z[gi * N + n], zp_signed);
        t1 -= xs * FUNC_CALL(moe_zp8)(z[gi * N + n + 1], zp_signed);
#    endif
        acc0 = fma(t0, (float)s[gi * N + n], acc0);
        acc1 = fma(t1, (float)s[gi * N + n + 1], acc1);
    }
    return (float2)(sub_group_reduce_add(acc0), sub_group_reduce_add(acc1));
}
#endif


#if MOE_WIDE
// MOE_WIDE (4-bit routed experts): a lane of a K step reads one uint of each row, so a subgroup block read moves
// 4 * SUBGROUP_SIZE bytes of a row instead of SUBGROUP_SIZE, and x is read from global memory as it is (no SLM copy, no
// barrier). 4-bit: lane l holds K-elements k0 + 8l .. k0 + 8l + 7 (nibble j = element j); 8-bit (the SHARED_MIXED slot):
// k0 + 4l .. k0 + 4l + 3. A lane's elements lie in one quantization group, so the zero point term uses the lane's own x sum.
// The K loop is unrolled MOE_W_UNR times: fully unrolled (all weight loads hoisted) the gate_up GEMV ran 2.7x slower.
// MOE_W_VEC / MOE_S_VEC: dwords of a 4-bit routed / 8-bit shared row a lane reads per K step. 1: one subgroup block read
// (128 B of the row, the lane's elements as above); 2: a lane-contiguous vload2 (256 B of the row, 16 4-bit or 8 8-bit
// K-elements per lane, still in one group). With MOE_W_VEC 2 the 8-bit per-channel scale and zero point are applied once per
// row after the K loop. MOE_W_UNR: unroll of the K loops. Both GEMVs ran faster with MOE_W_VEC 2 (gate_up with MOE_W_UNR 1, down
// with MOE_S_VEC 2 too); 4 dwords, or 2 with the K loop unrolled 4 times, spilled and ran slower.
#    ifndef MOE_W_VEC
#        define MOE_W_VEC 1
#    endif
#    ifndef MOE_S_VEC
#        define MOE_S_VEC 1
#    endif
#    if MOE_W_VEC != 1 && MOE_W_VEC != 2
#        error "MOE_W_VEC must be 1 or 2"
#    endif
#    if MOE_S_VEC != 1 && (MOE_S_VEC != 2 || MOE_W_VEC == 1)
#        error "MOE_S_VEC must be 1, or 2 with MOE_W_VEC 2"
#    endif

// The 4 low / high nibbles of 4 bytes of a 4-bit row as half4, sign-extended for i4
#    if WEIGHT_IS_SIGNED
#        define MOE_W_LO4(b) convert_half4(as_char4(select((b) & (uchar4)0x0F, (b) | (uchar4)0xF0, as_char4(((b) & (uchar4)0x08) != (uchar4)0))))
#        define MOE_W_HI4(b) MOE_W_LO4((b) >> (uchar4)4)
#    else
#        define MOE_W_LO4(b) convert_half4((b) & (uchar4)0x0F)
#        define MOE_W_HI4(b) convert_half4((b) >> (uchar4)4)
#    endif
#    if SHARED_EXPERT_ENABLE && SHARED_MIXED
// 4 bytes of an 8-bit shared row as float4
#        if SHARED_WEIGHT_IS_SIGNED
#            define MOE_W_Q8(b) convert_float4(as_char4(b))
#        else
#            define MOE_W_Q8(b) convert_float4(b)
#        endif
#    endif

// Zero point i of a 4-bit routed GEMM (packed two per byte if zp_int4, signed if zp_signed), 0 without HAS_ZP
inline float FUNC(moe_w_zp)(const __global uchar* z, int i, bool zp_int4, bool zp_signed) {
#    if HAS_ZP
    if (zp_int4) {
        const uchar zb = z[i / 2];
        return (i & 1) ? FUNC_CALL(moe_zp4_hi)(zb, zp_signed) : FUNC_CALL(moe_zp4_lo)(zb, zp_signed);
    }
    return FUNC_CALL(moe_zp8)(z[i], zp_signed);
#    else
    return 0.0f;
#    endif
}

#    if MOE_W_VEC > 1
#        define MOE_W_CH4 (8 * MOE_W_VEC)
#        define MOE_W_CH8 (4 * MOE_S_VEC)
#        define MOE_W_KS4 (SUBGROUP_SIZE * MOE_W_CH4)
#        define MOE_W_KS8 (SUBGROUP_SIZE * MOE_W_CH8)
#        ifndef MOE_W_UNR
#            define MOE_W_UNR 4
#        endif

// A . q over 8 K-elements of a 4-bit row (nibble j = element j)
inline float FUNC(moe_w_dot4)(uint w, half8 a) {
    const uchar4 b = as_uchar4(w);
    const half4 p = fma(a.odd, MOE_W_HI4(b), a.even * MOE_W_LO4(b));
    return (float)p.s0 + (float)p.s1 + (float)p.s2 + (float)p.s3;
}

#        if SHARED_EXPERT_ENABLE && SHARED_MIXED
// Rows n .. n + MOE_SHARED_ROWS - 1 of an 8-bit [N, K] weight with gs-wide groups (8-bit zero points if SHARED_HAS_ZP), partial per lane
inline void FUNC(moe_w_rows8)(const __global uchar* w, const __global half* s, const __global uchar* z, int n0, int N, int K, int gs,
                              bool zp_signed, const __global half* xv, float* acc) {
    const int lane = get_sub_group_local_id();
    const bool per_channel = gs >= K;
    float dsum[MOE_SHARED_ROWS];
    unroll_for(int r = 0; r < MOE_SHARED_ROWS; r++) {
        dsum[r] = 0.0f;
    }
    float xsum = 0.0f;
    __attribute__((opencl_unroll_hint(MOE_W_UNR))) for (int k0 = 0; k0 < K; k0 += MOE_W_KS8) {
        const int kl = k0 + MOE_W_CH8 * lane;
        float4 a[MOE_S_VEC];
        float xs = 0.0f;
        unroll_for(int j = 0; j < MOE_S_VEC; j++) {
            a[j] = convert_float4(vload4(0, xv + kl + 4 * j));
            xs += a[j].s0 + a[j].s1 + a[j].s2 + a[j].s3;
        }
        const int g = kl / gs;
        unroll_for(int r = 0; r < MOE_SHARED_ROWS; r++) {
            const int n = n0 + r;
#            if MOE_S_VEC == 1
            const uint wv[1] = {intel_sub_group_block_read((const __global uint*)(w + n * K + k0))};
#            else
            const uint2 w2 = vload2(0, (const __global uint*)(w + n * K + kl));
            const uint wv[2] = {w2.s0, w2.s1};
#            endif
            float d = 0.0f;
            unroll_for(int j = 0; j < MOE_S_VEC; j++) {
                const float4 q = MOE_W_Q8(as_uchar4(wv[j]));
                d += a[j].s0 * q.s0 + a[j].s1 * q.s1 + a[j].s2 * q.s2 + a[j].s3 * q.s3;
            }
            if (per_channel) {
                dsum[r] += d;
            } else {
#            if SHARED_HAS_ZP
                d -= xs * FUNC_CALL(moe_zp8)(z[g * N + n], zp_signed);
#            endif
                acc[r] = fma(d, (float)s[g * N + n], acc[r]);
            }
        }
        xsum += xs;
    }
    if (per_channel) {
        unroll_for(int r = 0; r < MOE_SHARED_ROWS; r++) {
            const int n = n0 + r;
#            if SHARED_HAS_ZP
            dsum[r] -= xsum * FUNC_CALL(moe_zp8)(z[n], zp_signed);
#            endif
            acc[r] = fma(dsum[r], (float)s[n], acc[r]);
        }
    }
}
#        endif

// Rows n .. n + N_BLOCK - 1 of a 4-bit [N, K] weight with gs-wide groups, partial per lane
inline void FUNC(moe_w_rows4)(const __global uchar* w, const __global half* s, const __global uchar* z, int n0, int N, int K, int gs,
                              bool zp_int4, bool zp_signed, const __global half* xv, float* acc) {
    const int lane = get_sub_group_local_id();
    __attribute__((opencl_unroll_hint(MOE_W_UNR))) for (int k0 = 0; k0 < K; k0 += MOE_W_KS4) {
        const int kl = k0 + MOE_W_CH4 * lane;
        half8 a[MOE_W_VEC];
        float xs = 0.0f;
        unroll_for(int j = 0; j < MOE_W_VEC; j++) {
            a[j] = vload8(0, xv + kl + 8 * j);
            const float4 af = convert_float4(a[j].even) + convert_float4(a[j].odd);
            xs += af.s0 + af.s1 + af.s2 + af.s3;
        }
        const int g = kl / gs;
        unroll_for(int r = 0; r < N_BLOCK; r++) {
            const int n = n0 + r;
            const uint2 w2 = vload2(0, (const __global uint*)(w + n * (K / 2) + kl / 2));
            const uint wv[2] = {w2.s0, w2.s1};
            float d = 0.0f;
            unroll_for(int j = 0; j < MOE_W_VEC; j++) {
                d += FUNC_CALL(moe_w_dot4)(wv[j], a[j]);
            }
            const float sv = (float)s[g * N + n];
            const float zv = FUNC_CALL(moe_w_zp)(z, g * N + n, zp_int4, zp_signed);
            acc[r] += (d - xs * zv) * sv;
        }
    }
}

#    else  // MOE_W_VEC == 1
#    define MOE_W_KS4 (SUBGROUP_SIZE * 8)
#    define MOE_W_KS8 (SUBGROUP_SIZE * 4)
#    define MOE_W_UNR 4

// (A . (q - zp)) * scale over the lane's 8 K-elements of a 4-bit row
inline float FUNC(moe_w_term4)(uint w, half8 a, float xs, float s, float z) {
    const uchar4 b = as_uchar4(w);
    const half4 p = fma(a.odd, MOE_W_HI4(b), a.even * MOE_W_LO4(b));
    return ((float)p.s0 + (float)p.s1 + (float)p.s2 + (float)p.s3 - xs * z) * s;
}

#    if SHARED_EXPERT_ENABLE && SHARED_MIXED
// Rows n .. n + MOE_SHARED_ROWS - 1 of an 8-bit [N, K] weight with gs-wide groups (8-bit zero points if SHARED_HAS_ZP), partial per lane
inline void FUNC(moe_w_rows8)(const __global uchar* w, const __global half* s, const __global uchar* z, int n0, int N, int K, int gs,
                              bool zp_signed, const __global half* xv, float* acc) {
    const int lane = get_sub_group_local_id();
    __attribute__((opencl_unroll_hint(MOE_W_UNR))) for (int k0 = 0; k0 < K; k0 += MOE_W_KS8) {
        const float4 a = convert_float4(vload4(0, xv + k0 + 4 * lane));
        const float xs = a.s0 + a.s1 + a.s2 + a.s3;
        const int g = (k0 + 4 * lane) / gs;
        unroll_for(int r = 0; r < MOE_SHARED_ROWS; r++) {
            const int n = n0 + r;
            const uint wv = intel_sub_group_block_read((const __global uint*)(w + n * K + k0));
            const float4 q = MOE_W_Q8(as_uchar4(wv));
            float d = a.s0 * q.s0 + a.s1 * q.s1 + a.s2 * q.s2 + a.s3 * q.s3;
#        if SHARED_HAS_ZP
            d -= xs * FUNC_CALL(moe_zp8)(z[g * N + n], zp_signed);
#        endif
            acc[r] = fma(d, (float)s[g * N + n], acc[r]);
        }
    }
}
#    endif

// Rows n .. n + N_BLOCK - 1 of a 4-bit [N, K] weight with gs-wide groups, partial per lane
inline void FUNC(moe_w_rows4)(const __global uchar* w, const __global half* s, const __global uchar* z, int n0, int N, int K, int gs,
                              bool zp_int4, bool zp_signed, const __global half* xv, float* acc) {
    const int lane = get_sub_group_local_id();
    __attribute__((opencl_unroll_hint(MOE_W_UNR))) for (int k0 = 0; k0 < K; k0 += MOE_W_KS4) {
        const half8 a = vload8(0, xv + k0 + 8 * lane);
        const float4 af = convert_float4(a.even) + convert_float4(a.odd);
        const float xs = af.s0 + af.s1 + af.s2 + af.s3;
        const int g = (k0 + 8 * lane) / gs;
        unroll_for(int r = 0; r < N_BLOCK; r++) {
            const int n = n0 + r;
            const uint wv = intel_sub_group_block_read((const __global uint*)(w + n * (K / 2) + k0 / 2));
            acc[r] += FUNC_CALL(moe_w_term4)(wv, a, xs, (float)s[g * N + n], FUNC_CALL(moe_w_zp)(z, g * N + n, zp_int4, zp_signed));
        }
    }
}
#    endif  // MOE_W_VEC
#endif


#if GATE_UP_ENABLE || DOWN_ENABLE
// Native SIMD32 :hf unpack & dot: 32 lanes * 4 weights/lane = 128 4-bit weights
// in one 64-byte GRF with zero strided half2 moves and bit-exact IEEE-754 binary16 bias subtraction:
//   bias_h = (half)((16.0f + MOE_SIGN_OFFSET + zp_f) * 0.015625f),
//   q_j    = (0.25h + u_j / 64.0h) - bias_h = (w_j - zp_f) / 64.0h.
// Caller scales accumulated sum by 64.0f once after the K loop.
// |q_j| <= 15/64, so the four-term half sum stays finite for every finite half input.
inline float FUNC(moe_dot4_4bit_simd32_hf)(ushort w16, half4 xh, half bias_h, float s_val, float acc) {
#    if WEIGHT_IS_SIGNED
    const ushort u = w16 ^ (ushort)0x8888u;
#    else
    const ushort u = w16;
#    endif
    const half q0 = as_half((ushort)(((u << 6) & (ushort)0x03C0u) | (ushort)0x3400u)) - bias_h;
    const half q1 = as_half((ushort)(((u << 2) & (ushort)0x03C0u) | (ushort)0x3400u)) - bias_h;
    const half q2 = as_half((ushort)(((u >> 2) & (ushort)0x03C0u) | (ushort)0x3400u)) - bias_h;
    const half q3 = as_half((ushort)(((u >> 6) & (ushort)0x03C0u) | (ushort)0x3400u)) - bias_h;
    half hsum = q0 * xh.s0;
    hsum = fma(q1, xh.s1, hsum);
    hsum = fma(q2, xh.s2, hsum);
    hsum = fma(q3, xh.s3, hsum);
    return fma((float)hsum, s_val, acc);
}

inline float FUNC(moe_load_zp_elem)(const __global uchar* zps, size_t idx, const bool zp_int4, const bool zp_signed) {
#    if HAS_ZP
    if (zp_int4) {
        const uchar b = zps[idx >> 1];
        const int nib = (idx & 1ul) ? ((int)(b >> 4) & 0xF) : ((int)b & 0xF);
        return zp_signed ? (float)((nib ^ 8) - 8) : (float)nib;
    }
    return zp_signed ? (float)(((const __global char*)zps)[idx]) : (float)(zps[idx]);
#    else
    (void)zps;
    (void)idx;
    (void)zp_int4;
    (void)zp_signed;
    return 0.0f;
#    endif
}
#endif


#if GATE_UP_ENABLE
inline void FUNC(gate_up_gemv_n2x_u4)(const __global uchar* weight,
                                __global half* scales,
                                __global uchar* zps,
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
                                const __global half* bias,
#endif
                                __global half* y,
                                int N,
                                int K,
                                half* x2,
                                float* xg_sum,
                                const bool silu,
                                const bool zp_int4,
                                const bool zp_signed) {
    int num_sg = get_num_sub_groups();
    int id_local = get_sub_group_local_id();

#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    // n counts output rows: weight rows 2 * n and 2 * n + 1 are the gate and up rows of output n
    int n_start = ((int)get_group_id(0) * SUBGROUP_NUM + (int)get_local_id(2)) * N_BLOCK;
    const int n_step = 1;
    const int scale_row_stride = 2 * N;
#else
    int n_start = MOE_SG_UNIFORM_GID(2) * N_BLOCK;
    const int n_step = 2;
    const int scale_row_stride = N;
#endif
    int n_end = n_start + N_BLOCK;
    unroll_for(int n_iter = n_start; n_iter < n_end; n_iter += n_step) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
        const int n = 2 * n_iter;
#else
        const int n = n_iter;
#endif
        const __global uchar* B = weight + (size_t)n * (size_t)(K / 2);
        float sum_all0 = 0;
        float sum_all1 = 0;
        __global half* S = scales + n;
#if HAS_ZP
        __global uchar* Z = zps + (zp_int4 ? n / 2 : n);
#endif
#    if U4_GROUP_LOAD8
        // Lane l loads the scale pair / zp of group gc + l once per row pair; each group then reads it with a
        // constant-lane broadcast instead of issuing its own scale and zp loads. The zero points are decoded to a half2
        // here, once per lane, so that no group decodes them again after its broadcast.
        unroll_for(int gc = 0; gc < K / FAKE_GROUP_SIZE; gc += SUBGROUP_SIZE) {
            const int g_l = min(gc + id_local, K / FAKE_GROUP_SIZE - 1);
            const uint s_l = as_uint(vload2(0, S + g_l * N));
#if HAS_ZP
            const uint z_l = as_uint(zp_int4 ? (half2)((half)FUNC_CALL(moe_zp4_lo)(Z[g_l * N / 2], zp_signed),
                                                       (half)FUNC_CALL(moe_zp4_hi)(Z[g_l * N / 2], zp_signed))
                                             : (half2)((half)FUNC_CALL(moe_zp8)(Z[g_l * N], zp_signed),
                                                       (half)FUNC_CALL(moe_zp8)(Z[g_l * N + 1], zp_signed)));
#endif
        unroll_for(int gb = gc; gb < min(gc + SUBGROUP_SIZE, K / FAKE_GROUP_SIZE); gb += 8) {
            uchar8 batch0 = intel_sub_group_block_read_uc8(B + gb * FAKE_GROUP_SIZE / 2);
            uchar8 batch1 = intel_sub_group_block_read_uc8(B + K / 2 + gb * FAKE_GROUP_SIZE / 2);
            half w_lo0[8], w_hi0[8], w_lo1[8], w_hi1[8];
            MOE_U4X8_UNPACK(batch0, w_lo0, w_hi0)
            MOE_U4X8_UNPACK(batch1, w_lo1, w_hi1)
            unroll_for(int gg = 0; gg < 8; ++gg) {
            const int gk = gb + gg;
            const half2 s01 = as_half2(sub_group_broadcast(s_l, gk - gc));
            half s0 = s01.s0;
            half s1 = s01.s1;
#if HAS_ZP
            const half2 z01 = as_half2(sub_group_broadcast(z_l, gk - gc));
            half z_hf0 = z01.s0;
            half z_hf1 = z01.s1;
#endif
#    else
        unroll_for(int gk = 0; gk < K / FAKE_GROUP_SIZE; gk++) {
#    endif
#    if !GATE_UP_SPLIT && !U4_GROUP_LOAD8
            int scale_offset = (gk * FAKE_GROUP_SIZE / GATE_UP_GROUP_SIZE) * scale_row_stride;
            half s0 = S[scale_offset];
            half s1 = S[scale_offset + 1];
#if HAS_ZP
            int zp_offset = (gk * FAKE_GROUP_SIZE / GATE_UP_GROUP_SIZE) * scale_row_stride;
            half z_hf0, z_hf1;
            if (zp_int4) {
                uchar z = Z[zp_offset / 2];
                z_hf0 = (half)FUNC_CALL(moe_zp4_lo)(z, zp_signed);
                z_hf1 = (half)FUNC_CALL(moe_zp4_hi)(z, zp_signed);
            } else {
                z_hf0 = (half)FUNC_CALL(moe_zp8)(Z[zp_offset], zp_signed);
                z_hf1 = (half)FUNC_CALL(moe_zp8)(Z[zp_offset + 1], zp_signed);
            }
#endif
#    endif

#    if ELEMS_PER_LANE == 4 && GATE_UP_SPLIT
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar2 b = intel_sub_group_block_read_uc2((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar2 b2 = intel_sub_group_block_read_uc2((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));
            MOE_SPLIT_LOAD(GATE_UP_GROUP_SIZE, MOE_SPLIT_LOAD_ZP4)
            MOE_SPLIT_U4_TERM(0, a.s0, a.s2, b.s0, b2.s0, GATE_UP_GROUP_SIZE)
            MOE_SPLIT_U4_TERM(2 * SUBGROUP_SIZE, a.s1, a.s3, b.s1, b2.s1, GATE_UP_GROUP_SIZE)
#    elif ELEMS_PER_LANE == 4
            half2 sum0;
            half2 sum1;
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar2 b = intel_sub_group_block_read_uc2((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar2 b2 = intel_sub_group_block_read_uc2((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));

            sum0.s0 = fma(a.s0, (DEQUANT_4BIT_LO(b.s0)), 0);
            sum0.s1 = fma(a.s1, (DEQUANT_4BIT_LO(b.s1)), 0);
            sum0.s0 = fma(a.s2, (DEQUANT_4BIT_HI(b.s0)), sum0.s0);
            sum0.s1 = fma(a.s3, (DEQUANT_4BIT_HI(b.s1)), sum0.s1);

            sum1.s0 = fma(a.s0, (DEQUANT_4BIT_LO(b2.s0)), 0);
            sum1.s1 = fma(a.s1, (DEQUANT_4BIT_LO(b2.s1)), 0);
            sum1.s0 = fma(a.s2, (DEQUANT_4BIT_HI(b2.s0)), sum1.s0);
            sum1.s1 = fma(a.s3, (DEQUANT_4BIT_HI(b2.s1)), sum1.s1);

#if HAS_ZP
            sum_all0 += (sum0[0] + sum0[1] - xg_sum[gk] * z_hf0) * s0;
            sum_all1 += (sum1[0] + sum1[1] - xg_sum[gk] * z_hf1) * s1;
#else
            sum_all0 += (sum0[0] + sum0[1]) * s0;
            sum_all1 += (sum1[0] + sum1[1]) * s1;
#endif
#    elif ELEMS_PER_LANE == 2 && GATE_UP_SPLIT
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar b = intel_sub_group_block_read_uc((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar b2 = intel_sub_group_block_read_uc((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));
            MOE_SPLIT_LOAD(GATE_UP_GROUP_SIZE, MOE_SPLIT_LOAD_ZP4)
            MOE_SPLIT_U4_TERM(0, a.s0, a.s1, b, b2, GATE_UP_GROUP_SIZE)
#    elif ELEMS_PER_LANE == 2
            // Each lane reads 2 K-elements (1 byte = 2 nibbles).
            half sum0;
            half sum1;
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
#if U4_GROUP_LOAD8
            const half b_lo = w_lo0[gg], b_hi = w_hi0[gg];
            const half b2_lo = w_lo1[gg], b2_hi = w_hi1[gg];
#else
            uchar b = intel_sub_group_block_read_uc((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar b2 = intel_sub_group_block_read_uc((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));
            const half b_lo = DEQUANT_4BIT_LO(b), b_hi = DEQUANT_4BIT_HI(b);
            const half b2_lo = DEQUANT_4BIT_LO(b2), b2_hi = DEQUANT_4BIT_HI(b2);
#endif

            sum0 = fma(a.s0, b_lo, (half)0);
            sum0 = fma(a.s1, b_hi, sum0);

            sum1 = fma(a.s0, b2_lo, (half)0);
            sum1 = fma(a.s1, b2_hi, sum1);

#if HAS_ZP
            sum_all0 += (sum0 - xg_sum[gk] * z_hf0) * s0;
            sum_all1 += (sum1 - xg_sum[gk] * z_hf1) * s1;
#else
            sum_all0 += sum0 * s0;
            sum_all1 += sum1 * s1;
#endif
#    else
            half4 sum0;
            half4 sum1;
            half8 a = as_half8(_sub_group_block_read_slm_us8((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar4 b = intel_sub_group_block_read_uc4((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar4 b2 = intel_sub_group_block_read_uc4((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));

            sum0.s0 = fma(a.s0, (DEQUANT_4BIT_LO(b.s0)), 0);
            sum0.s1 = fma(a.s1, (DEQUANT_4BIT_LO(b.s1)), 0);
            sum0.s2 = fma(a.s2, (DEQUANT_4BIT_LO(b.s2)), 0);
            sum0.s3 = fma(a.s3, (DEQUANT_4BIT_LO(b.s3)), 0);

            sum0.s0 = fma(a.s4, (DEQUANT_4BIT_HI(b.s0)), sum0.s0);
            sum0.s1 = fma(a.s5, (DEQUANT_4BIT_HI(b.s1)), sum0.s1);
            sum0.s2 = fma(a.s6, (DEQUANT_4BIT_HI(b.s2)), sum0.s2);
            sum0.s3 = fma(a.s7, (DEQUANT_4BIT_HI(b.s3)), sum0.s3);

            sum1.s0 = fma(a.s0, (DEQUANT_4BIT_LO(b2.s0)), 0);
            sum1.s1 = fma(a.s1, (DEQUANT_4BIT_LO(b2.s1)), 0);
            sum1.s2 = fma(a.s2, (DEQUANT_4BIT_LO(b2.s2)), 0);
            sum1.s3 = fma(a.s3, (DEQUANT_4BIT_LO(b2.s3)), 0);

            sum1.s0 = fma(a.s4, (DEQUANT_4BIT_HI(b2.s0)), sum1.s0);
            sum1.s1 = fma(a.s5, (DEQUANT_4BIT_HI(b2.s1)), sum1.s1);
            sum1.s2 = fma(a.s6, (DEQUANT_4BIT_HI(b2.s2)), sum1.s2);
            sum1.s3 = fma(a.s7, (DEQUANT_4BIT_HI(b2.s3)), sum1.s3);

#if HAS_ZP
            sum_all0 += (sum0[0] + sum0[1] + sum0[2] + sum0[3] - xg_sum[gk] * z_hf0) * s0;
            sum_all1 += (sum1[0] + sum1[1] + sum1[2] + sum1[3] - xg_sum[gk] * z_hf1) * s1;
#else
            sum_all0 += (sum0[0] + sum0[1] + sum0[2] + sum0[3]) * s0;
            sum_all1 += (sum1[0] + sum1[1] + sum1[2] + sum1[3]) * s1;
#endif
#    endif
        }

#    if U4_GROUP_LOAD8
        }
        }
#    endif
        sum_all0 = sub_group_reduce_add(sum_all0);
        sum_all1 = sub_group_reduce_add(sum_all1);
        if (id_local == 0) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
            const float even_v = sum_all0 + (float)bias[n];
            const float odd_v = sum_all1 + (float)bias[n + 1];
            const float g_val = (GEMM2_GATE_IDX == 0) ? even_v : odd_v;
            const float u_val = (GEMM2_GATE_IDX == 0) ? odd_v : even_v;
            y[n_iter] = (half)FUNC_CALL(moe_gemm2_swiglu_clamp)(g_val, u_val);
#else
            if (silu) {
                y[n] *= MOE_GATE_ACT(sum_all0);
                y[n + 1] *= MOE_GATE_ACT(sum_all1);
            } else {
                y[n] = sum_all0;
                y[n + 1] = sum_all1;
            }
#endif
        }
    }
}

inline void FUNC(gate_up_gemv_n2x_u8)(const __global uchar* weight,
                                __global half* scales,
                                __global uchar* zps,
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
                                const __global half* bias,
#endif
                                __global half* y,
                                int N,
                                int K,
                                half* x2,
                                float* xg_sum,
                                const bool silu,
                                const bool zp_signed) {
    int num_sg = get_num_sub_groups();
    int id_local = get_sub_group_local_id();

#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    // n counts output rows: weight rows 2 * n and 2 * n + 1 are the gate and up rows of output n
    int n_start = ((int)get_group_id(0) * SUBGROUP_NUM + (int)get_local_id(2)) * N_BLOCK;
    const int n_step = 1;
    const int scale_row_stride = 2 * N;
#else
    int n_start = get_global_id(2) * N_BLOCK;
    const int n_step = 2;
    const int scale_row_stride = N;
#endif
    int n_end = n_start + N_BLOCK;
    unroll_for(int n_iter = n_start; n_iter < n_end; n_iter += n_step) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
        const int n = 2 * n_iter;
#else
        const int n = n_iter;
#endif
        const __global uchar* B = weight + (size_t)n * (size_t)K;
        float sum_all0 = 0;
        float sum_all1 = 0;
        __global half* S = scales + n;
#if HAS_ZP
        __global uchar* Z = zps + n;
#endif
        unroll_for(int gk = 0; gk < K / FAKE_GROUP_SIZE; gk++) {
#    if !GATE_UP_SPLIT
            int scale_offset = (gk * FAKE_GROUP_SIZE / GATE_UP_GROUP_SIZE) * scale_row_stride;
            half s0 = S[scale_offset];
            half s1 = S[scale_offset + 1];
#if HAS_ZP
            int zp_offset = (gk * FAKE_GROUP_SIZE / GATE_UP_GROUP_SIZE) * scale_row_stride;
            half z0 = (half)FUNC_CALL(moe_zp8)(Z[zp_offset], zp_signed);
            half z1 = (half)FUNC_CALL(moe_zp8)(Z[zp_offset + 1], zp_signed);
#endif
#    endif

#    if ELEMS_PER_LANE == 4 && GATE_UP_SPLIT
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar4 b = intel_sub_group_block_read_uc4((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar4 b2 = intel_sub_group_block_read_uc4((const __global uchar*)(B + K + gk * FAKE_GROUP_SIZE));
            MOE_SPLIT_LOAD(GATE_UP_GROUP_SIZE, MOE_SPLIT_LOAD_ZP8)
            MOE_SPLIT_U8_TERM(0, a.s0, b.s0, b2.s0)
            MOE_SPLIT_U8_TERM(1, a.s1, b.s1, b2.s1)
            MOE_SPLIT_U8_TERM(2, a.s2, b.s2, b2.s2)
            MOE_SPLIT_U8_TERM(3, a.s3, b.s3, b2.s3)
#    elif ELEMS_PER_LANE == 4
            float2 sum0;
            float2 sum1;
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar4 b = intel_sub_group_block_read_uc4((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar4 b2 = intel_sub_group_block_read_uc4((const __global uchar*)(B + K + gk * FAKE_GROUP_SIZE));

            sum0.s0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b.s0)), 0.0f);
            sum0.s1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b.s1)), 0.0f);
            sum0.s0 = fma((float)a.s2, (float)(DEQUANT_8BIT(b.s2)), sum0.s0);
            sum0.s1 = fma((float)a.s3, (float)(DEQUANT_8BIT(b.s3)), sum0.s1);

            sum1.s0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b2.s0)), 0.0f);
            sum1.s1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b2.s1)), 0.0f);
            sum1.s0 = fma((float)a.s2, (float)(DEQUANT_8BIT(b2.s2)), sum1.s0);
            sum1.s1 = fma((float)a.s3, (float)(DEQUANT_8BIT(b2.s3)), sum1.s1);

#if HAS_ZP
            sum_all0 += (sum0[0] + sum0[1] - xg_sum[gk] * z0) * s0;
            sum_all1 += (sum1[0] + sum1[1] - xg_sum[gk] * z1) * s1;
#else
            sum_all0 += (sum0[0] + sum0[1]) * s0;
            sum_all1 += (sum1[0] + sum1[1]) * s1;
#endif
#    elif ELEMS_PER_LANE == 2 && GATE_UP_SPLIT
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar2 b = intel_sub_group_block_read_uc2((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar2 b2 = intel_sub_group_block_read_uc2((const __global uchar*)(B + K + gk * FAKE_GROUP_SIZE));
            MOE_SPLIT_LOAD(GATE_UP_GROUP_SIZE, MOE_SPLIT_LOAD_ZP8)
            MOE_SPLIT_U8_TERM(0, a.s0, b.s0, b2.s0)
            MOE_SPLIT_U8_TERM(1, a.s1, b.s1, b2.s1)
#    elif ELEMS_PER_LANE == 2
            // Each lane reads 2 K-elements (8-bit weights, 1 byte each).
            float sum0;
            float sum1;
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar2 b = intel_sub_group_block_read_uc2((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar2 b2 = intel_sub_group_block_read_uc2((const __global uchar*)(B + K + gk * FAKE_GROUP_SIZE));

            sum0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b.s0)), 0.0f);
            sum0 = fma((float)a.s1, (float)(DEQUANT_8BIT(b.s1)), sum0);

            sum1 = fma((float)a.s0, (float)(DEQUANT_8BIT(b2.s0)), 0.0f);
            sum1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b2.s1)), sum1);

#if HAS_ZP
            sum_all0 += (sum0 - xg_sum[gk] * z0) * s0;
            sum_all1 += (sum1 - xg_sum[gk] * z1) * s1;
#else
            sum_all0 += sum0 * s0;
            sum_all1 += sum1 * s1;
#endif
#    else
            float4 sum0;
            float4 sum1;
            half8 a = as_half8(_sub_group_block_read_slm_us8((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar8 b = intel_sub_group_block_read_uc8((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar8 b2 = intel_sub_group_block_read_uc8((const __global uchar*)(B + K + gk * FAKE_GROUP_SIZE));

            sum0.s0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b.s0)), 0.0f);
            sum0.s1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b.s1)), 0.0f);
            sum0.s2 = fma((float)a.s2, (float)(DEQUANT_8BIT(b.s2)), 0.0f);
            sum0.s3 = fma((float)a.s3, (float)(DEQUANT_8BIT(b.s3)), 0.0f);

            sum0.s0 = fma((float)a.s4, (float)(DEQUANT_8BIT(b.s4)), sum0.s0);
            sum0.s1 = fma((float)a.s5, (float)(DEQUANT_8BIT(b.s5)), sum0.s1);
            sum0.s2 = fma((float)a.s6, (float)(DEQUANT_8BIT(b.s6)), sum0.s2);
            sum0.s3 = fma((float)a.s7, (float)(DEQUANT_8BIT(b.s7)), sum0.s3);

            sum1.s0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b2.s0)), 0.0f);
            sum1.s1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b2.s1)), 0.0f);
            sum1.s2 = fma((float)a.s2, (float)(DEQUANT_8BIT(b2.s2)), 0.0f);
            sum1.s3 = fma((float)a.s3, (float)(DEQUANT_8BIT(b2.s3)), 0.0f);

            sum1.s0 = fma((float)a.s4, (float)(DEQUANT_8BIT(b2.s4)), sum1.s0);
            sum1.s1 = fma((float)a.s5, (float)(DEQUANT_8BIT(b2.s5)), sum1.s1);
            sum1.s2 = fma((float)a.s6, (float)(DEQUANT_8BIT(b2.s6)), sum1.s2);
            sum1.s3 = fma((float)a.s7, (float)(DEQUANT_8BIT(b2.s7)), sum1.s3);

#if HAS_ZP
            sum_all0 += (sum0[0] + sum0[1] + sum0[2] + sum0[3] - xg_sum[gk] * z0) * s0;
            sum_all1 += (sum1[0] + sum1[1] + sum1[2] + sum1[3] - xg_sum[gk] * z1) * s1;
#else
            sum_all0 += (sum0[0] + sum0[1] + sum0[2] + sum0[3]) * s0;
            sum_all1 += (sum1[0] + sum1[1] + sum1[2] + sum1[3]) * s1;
#endif
#    endif
        }

        sum_all0 = sub_group_reduce_add(sum_all0);
        sum_all1 = sub_group_reduce_add(sum_all1);
        if (id_local == 0) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
            const float even_v = sum_all0 + (float)bias[n];
            const float odd_v = sum_all1 + (float)bias[n + 1];
            const float g_val = (GEMM2_GATE_IDX == 0) ? even_v : odd_v;
            const float u_val = (GEMM2_GATE_IDX == 0) ? odd_v : even_v;
            y[n_iter] = (half)FUNC_CALL(moe_gemm2_swiglu_clamp)(g_val, u_val);
#else
            if (silu) {
                y[n] *= MOE_GATE_ACT(sum_all0);
                y[n + 1] *= MOE_GATE_ACT(sum_all1);
            } else {
                y[n] = sum_all0;
                y[n + 1] = sum_all1;
            }
#endif
        }
    }
}

inline void FUNC(gate_up_gemv_n2x_f16)(const __global half* weight,
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
                                 const __global half* bias,
#endif
                                 __global half* y, int N, int K, half* x2, const bool silu) {
    int num_sg = get_num_sub_groups();
    int id_local = get_sub_group_local_id();

#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    // n counts output rows: weight rows 2 * n and 2 * n + 1 are the gate and up rows of output n
    int n_start = ((int)get_group_id(0) * SUBGROUP_NUM + (int)get_local_id(2)) * N_BLOCK;
    const int n_step = 1;
#else
    int n_start = get_global_id(2) * N_BLOCK;
    const int n_step = 2;
#endif
    int n_end = n_start + N_BLOCK;
    unroll_for(int n_iter = n_start; n_iter < n_end; n_iter += n_step) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
        const int n = 2 * n_iter;
#else
        const int n = n_iter;
#endif
        const __global half* B = weight + (size_t)n * (size_t)K;
        float sum_all0 = 0;
        float sum_all1 = 0;
        unroll_for(int gk = 0; gk < K / FAKE_GROUP_SIZE; gk++) {
#    if ELEMS_PER_LANE == 4
            half2 sum0;
            half2 sum1;
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            half4 b = as_half4(intel_sub_group_block_read_us4((const __global ushort*)B + gk * FAKE_GROUP_SIZE));
            half4 b2 = as_half4(intel_sub_group_block_read_us4((const __global ushort*)B + K + gk * FAKE_GROUP_SIZE));

            sum0.s0 = fma(a.s0, b.s0, 0);
            sum0.s1 = fma(a.s1, b.s1, 0);
            sum0.s0 = fma(a.s2, b.s2, sum0.s0);
            sum0.s1 = fma(a.s3, b.s3, sum0.s1);

            sum1.s0 = fma(a.s0, b2.s0, 0);
            sum1.s1 = fma(a.s1, b2.s1, 0);
            sum1.s0 = fma(a.s2, b2.s2, sum1.s0);
            sum1.s1 = fma(a.s3, b2.s3, sum1.s1);

            sum_all0 += sum0[0] + sum0[1];
            sum_all1 += sum1[0] + sum1[1];
#    elif ELEMS_PER_LANE == 2
            // Each lane reads 2 fp16 elements.
            half sum0;
            half sum1;
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            half2 b = as_half2(intel_sub_group_block_read_us2((const __global ushort*)B + gk * FAKE_GROUP_SIZE));
            half2 b2 = as_half2(intel_sub_group_block_read_us2((const __global ushort*)B + K + gk * FAKE_GROUP_SIZE));

            sum0 = fma(a.s0, b.s0, (half)0);
            sum0 = fma(a.s1, b.s1, sum0);

            sum1 = fma(a.s0, b2.s0, (half)0);
            sum1 = fma(a.s1, b2.s1, sum1);

            sum_all0 += sum0;
            sum_all1 += sum1;
#    else
            half4 sum0;
            half4 sum1;
            half8 a = as_half8(_sub_group_block_read_slm_us8((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            half8 b = as_half8(intel_sub_group_block_read_us8((const __global ushort*)B + gk * FAKE_GROUP_SIZE));
            half8 b2 = as_half8(intel_sub_group_block_read_us8((const __global ushort*)(B + K + gk * FAKE_GROUP_SIZE)));

            sum0.s0 = fma(a.s0, b.s0, 0);
            sum0.s1 = fma(a.s1, b.s1, 0);
            sum0.s2 = fma(a.s2, b.s2, 0);
            sum0.s3 = fma(a.s3, b.s3, 0);

            sum0.s0 = fma(a.s4, b.s4, sum0.s0);
            sum0.s1 = fma(a.s5, b.s5, sum0.s1);
            sum0.s2 = fma(a.s6, b.s6, sum0.s2);
            sum0.s3 = fma(a.s7, b.s7, sum0.s3);

            sum1.s0 = fma(a.s0, b2.s0, 0);
            sum1.s1 = fma(a.s1, b2.s1, 0);
            sum1.s2 = fma(a.s2, b2.s2, 0);
            sum1.s3 = fma(a.s3, b2.s3, 0);

            sum1.s0 = fma(a.s4, b2.s4, sum1.s0);
            sum1.s1 = fma(a.s5, b2.s5, sum1.s1);
            sum1.s2 = fma(a.s6, b2.s6, sum1.s2);
            sum1.s3 = fma(a.s7, b2.s7, sum1.s3);

            sum_all0 += sum0[0] + sum0[1] + sum0[2] + sum0[3];
            sum_all1 += sum1[0] + sum1[1] + sum1[2] + sum1[3];
#    endif
        }

        sum_all0 = sub_group_reduce_add(sum_all0);
        sum_all1 = sub_group_reduce_add(sum_all1);
        if (id_local == 0) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
            const float even_v = sum_all0 + (float)bias[n];
            const float odd_v = sum_all1 + (float)bias[n + 1];
            const float g_val = (GEMM2_GATE_IDX == 0) ? even_v : odd_v;
            const float u_val = (GEMM2_GATE_IDX == 0) ? odd_v : even_v;
            y[n_iter] = (half)FUNC_CALL(moe_gemm2_swiglu_clamp)(g_val, u_val);
#else
            if (silu) {
                y[n] *= MOE_GATE_ACT(sum_all0);
                y[n + 1] *= MOE_GATE_ACT(sum_all1);
            } else {
                y[n] = sum_all0;
                y[n + 1] = sum_all1;
            }
#endif
        }
    }
}

#define MOE_GU_WGN_ROWS (SUBGROUP_NUM * N_BLOCK)
#define MOE_GU_G_TOTAL  (HIDDEN_SIZE / GATE_UP_GROUP_SIZE)

__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE))) KERNEL(mlp_gate_up)(
    const __global int* expert_list,
    const __global MOE_WEI_DT* gate_weight_addr,
    const __global MOE_SCALE_DT* gate_scale_addr,
    const __global MOE_ZP_DT* gate_zp_addr,
#    if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    const __global half* gate_up_bias_addr,  // [EXPERT_NUM, 2 * INTERMEDIATE_SIZE]
#    else
    const __global MOE_WEI_DT* up_weight_addr,
    const __global MOE_SCALE_DT* up_scale_addr,
    const __global MOE_ZP_DT* up_zp_addr,
#    endif
#    if SHARED_EXPERT_ENABLE
    const __global MOE_WEI_DT* shared_gate_weight,
    const __global MOE_SCALE_DT* shared_gate_scale,
    const __global MOE_ZP_DT* shared_gate_zp,
    const __global MOE_WEI_DT* shared_up_weight,
    const __global MOE_SCALE_DT* shared_up_scale,
    const __global MOE_ZP_DT* shared_up_zp,
    const __global half* shared_gate_gate_weight,  // [HIDDEN_SIZE] (assuming no scale/zp for now, or pre-dequantized)
    __global MOE_DTYPE* shared_gate_out,           // [token_num] — output: sigmoid(dot(x, gate_weight)) for shared expert
#    endif
    __global MOE_DTYPE* x,    // [token_num, HIDDEN_SIZE]
    __global MOE_DTYPE* y) {  // [token_num * EXPERTS_PER_TOKEN, INTERMEDIATE_SIZE]
    // global: [token_num * MOE_GRID_SLOTS, SUBGROUP_SIZE, N / N_BLOCK], local: [1, SUBGROUP_SIZE, SUBGROUP_NUM]
    // Batched GEMV: moe_grid_map() gives the work-group's (token, grid slot, row block); the order follows MOE_SHARED_FIRST.
    // The MOE_SHARED_SPLIT grid slots of the shared expert all map to its one expert slot (MAX_TOPK) and write disjoint rows.
    int token_idx, grid_slot, wg_block;
    FUNC_CALL(moe_grid_map)(&token_idx, &grid_slot, &wg_block);
    const int sub_id = wg_block * (int)get_local_size(2) + (int)get_local_id(2);  // get_global_id(2) of the unmapped grid
    int expert_slot = min(grid_slot, EXPERTS_PER_TOKEN - 1);
    int flat_id = token_idx * EXPERTS_PER_TOKEN + expert_slot;
    y += (size_t)flat_id * INTERMEDIATE_SIZE;

    // Check if we are processing the Shared Expert
#    if SHARED_EXPERT_ENABLE
    bool is_shared = (expert_slot == MAX_TOPK);
#    else
    bool is_shared = false;
#    endif
    const int shared_part = grid_slot - expert_slot;  // 0 .. MOE_SHARED_SPLIT - 1 of the shared expert, else 0

#    if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    // Gate and up rows are interleaved in one [2 * INTERMEDIATE_SIZE, HIDDEN_SIZE] weight. There is no shared expert.
    const size_t gate_expert_wei_size = (size_t)2 * MOE_EXPERT_WEI_ELEMS(GATE_WEIGHT_DT);
    const size_t expert_scale_size = (size_t)(2 * INTERMEDIATE_SIZE) * (size_t)(HIDDEN_SIZE / GATE_UP_GROUP_SIZE);
    const size_t gate_zp_stride = expert_scale_size / (GATE_ZP_INT4 ? 2ul : 1ul);
    const int expert_id = expert_list[token_idx * MAX_TOPK + expert_slot];
    __global MOE_WEI_DT* gate_weight = (__global MOE_WEI_DT*)(gate_weight_addr + (size_t)expert_id * gate_expert_wei_size);
    __global MOE_SCALE_DT* gate_scale = (__global MOE_SCALE_DT*)(gate_scale_addr + (size_t)expert_id * expert_scale_size);
    __global MOE_ZP_DT* gate_zp = (__global MOE_ZP_DT*)(gate_zp_addr + (size_t)expert_id * gate_zp_stride);
    const __global half* gate_up_bias = gate_up_bias_addr + (size_t)expert_id * (size_t)(2 * INTERMEDIATE_SIZE);
#    else
    const size_t gate_expert_wei_size = MOE_EXPERT_WEI_ELEMS(GATE_WEIGHT_DT);
    const size_t up_expert_wei_size = MOE_EXPERT_WEI_ELEMS(UP_WEIGHT_DT);
    const size_t expert_scale_size = MOE_WEI_PROD / GATE_UP_GROUP_SIZE;  // f16 scale, dtype-independent
    const size_t gate_zp_stride = MOE_EXPERT_ZP_BYTES(GATE_ZP_INT4, GATE_UP_GROUP_SIZE);
    const size_t up_zp_stride = MOE_EXPERT_ZP_BYTES(UP_ZP_INT4, GATE_UP_GROUP_SIZE);

    int expert_id = 0;
    // gate, [HIDDEN_SIZE, INTERMEDIATE_SIZE]
    __global MOE_WEI_DT* gate_weight;
    __global MOE_SCALE_DT* gate_scale;
    __global MOE_ZP_DT* gate_zp;
    // up, [HIDDEN_SIZE, INTERMEDIATE_SIZE]
    __global MOE_WEI_DT* up_weight;
    __global MOE_SCALE_DT* up_scale;
    __global MOE_ZP_DT* up_zp;

    if (!is_shared) {
        expert_id = expert_list[token_idx * MAX_TOPK + expert_slot];
        // gate, [HIDDEN_SIZE, INTERMEDIATE_SIZE]
        gate_weight = (__global MOE_WEI_DT*)(gate_weight_addr + (size_t)expert_id * gate_expert_wei_size);
        gate_scale = (__global MOE_SCALE_DT*)(gate_scale_addr + (size_t)expert_id * expert_scale_size);
        gate_zp = (__global MOE_ZP_DT*)(gate_zp_addr + (size_t)expert_id * gate_zp_stride);

        // up, [HIDDEN_SIZE, INTERMEDIATE_SIZE]
        up_weight = (__global MOE_WEI_DT*)(up_weight_addr + (size_t)expert_id * up_expert_wei_size);
        up_scale = (__global MOE_SCALE_DT*)(up_scale_addr + (size_t)expert_id * expert_scale_size);
        up_zp = (__global MOE_ZP_DT*)(up_zp_addr + (size_t)expert_id * up_zp_stride);
    }
#    if SHARED_EXPERT_ENABLE
    else {
        // The shared expert's own weights, [HIDDEN_SIZE, INTERMEDIATE_SIZE] as the routed ones (the host checks the size):
        // compressed as the routed slots, or with SHARED_MIXED 8-bit with SHARED_GATE_UP_GROUP_SIZE groups
        gate_weight = (__global MOE_WEI_DT*)shared_gate_weight;
        gate_scale = (__global MOE_SCALE_DT*)shared_gate_scale;
        gate_zp = (__global MOE_ZP_DT*)shared_gate_zp;
        up_weight = (__global MOE_WEI_DT*)shared_up_weight;
        up_scale = (__global MOE_SCALE_DT*)shared_up_scale;
        up_zp = (__global MOE_ZP_DT*)shared_up_zp;
    }
#    endif
#    endif

#    if FAST_SIMD32_GATE_UP_U4
    const uint lid = get_sub_group_local_id();
    const uint sg_n = sub_group_broadcast((uint)get_local_id(2), 0);
    const uint local_tid = sg_n * (uint)SUBGROUP_SIZE + lid;
    const uint lws_total = (uint)(SUBGROUP_NUM * SUBGROUP_SIZE);
    const uint n_wg_base = (uint)wg_block * (uint)MOE_GU_WGN_ROWS;
    const uint sg_row_base = sg_n * (uint)N_BLOCK;
    const uint n_start = n_wg_base + sg_row_base;

#        if HAS_ZP
    // Cooperatively preload (scale, bias_h) for all WG rows into row-major SLM [WGN_ROWS][G_TOTAL]
    // so the K-loop issues zero global scale/ZP loads and zero ByteRMWs.
    __local uint slm_gate_sz[MOE_GU_WGN_ROWS * MOE_GU_G_TOTAL] __attribute__((aligned(16)));
    __local uint slm_up_sz[MOE_GU_WGN_ROWS * MOE_GU_G_TOTAL] __attribute__((aligned(16)));
    __attribute__((opencl_unroll_hint(4)))
    for (uint idx = local_tid; idx < (uint)(MOE_GU_WGN_ROWS * MOE_GU_G_TOTAL); idx += lws_total) {
        const uint g = idx / (uint)MOE_GU_WGN_ROWS;
        const uint r_wg = idx % (uint)MOE_GU_WGN_ROWS;
        const uint n_col = n_wg_base + r_wg;
#            if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
        const size_t even_gs_idx = (size_t)g * (size_t)(2 * INTERMEDIATE_SIZE) + (size_t)(2u * n_col);
        const size_t odd_gs_idx = even_gs_idx + 1ul;
        const half g_s = gate_scale[even_gs_idx];
        const half u_s = gate_scale[odd_gs_idx];
        const float g_z = FUNC_CALL(moe_load_zp_elem)(gate_zp, even_gs_idx, GATE_ZP_INT4 != 0, GATE_ZP_SIGNED != 0);
        const float u_z = FUNC_CALL(moe_load_zp_elem)(gate_zp, odd_gs_idx, GATE_ZP_INT4 != 0, GATE_ZP_SIGNED != 0);
#            else
        const size_t gs_idx = (size_t)g * (size_t)INTERMEDIATE_SIZE + (size_t)n_col;
        const half g_s = gate_scale[gs_idx];
        const half u_s = up_scale[gs_idx];
        const float g_z = FUNC_CALL(moe_load_zp_elem)(gate_zp, gs_idx, GATE_ZP_INT4 != 0, GATE_ZP_SIGNED != 0);
        const float u_z = FUNC_CALL(moe_load_zp_elem)(up_zp, gs_idx, UP_ZP_INT4 != 0, UP_ZP_SIGNED != 0);
#            endif
        const half g_bias_h = (half)((16.0f + MOE_SIGN_OFFSET + g_z) * 0.015625f);
        const half u_bias_h = (half)((16.0f + MOE_SIGN_OFFSET + u_z) * 0.015625f);
        const uint slm_idx = r_wg * (uint)MOE_GU_G_TOTAL + g;
        slm_gate_sz[slm_idx] = as_uint((half2)(g_s, g_bias_h));
        slm_up_sz[slm_idx]   = as_uint((half2)(u_s, u_bias_h));
    }
#        else
    // Symmetric quantization (HAS_ZP == 0): bias_h is compile-time constant MOE_SYM_BIAS_H,
    // so pack (g_s, u_s) into a single SLM array (50% less SLM, 50% fewer load.slm in K-loop).
    __local uint slm_gu_s[MOE_GU_WGN_ROWS * MOE_GU_G_TOTAL] __attribute__((aligned(16)));
    __attribute__((opencl_unroll_hint(4)))
    for (uint idx = local_tid; idx < (uint)(MOE_GU_WGN_ROWS * MOE_GU_G_TOTAL); idx += lws_total) {
        const uint g = idx / (uint)MOE_GU_WGN_ROWS;
        const uint r_wg = idx % (uint)MOE_GU_WGN_ROWS;
        const uint n_col = n_wg_base + r_wg;
#            if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
        const size_t even_gs_idx = (size_t)g * (size_t)(2 * INTERMEDIATE_SIZE) + (size_t)(2u * n_col);
        slm_gu_s[r_wg * (uint)MOE_GU_G_TOTAL + g] = ((const __global uint*)gate_scale)[even_gs_idx >> 1];
#            else
        const size_t gs_idx = (size_t)g * (size_t)INTERMEDIATE_SIZE + (size_t)n_col;
        const half g_s = gate_scale[gs_idx];
        const half u_s = up_scale[gs_idx];
        slm_gu_s[r_wg * (uint)MOE_GU_G_TOTAL + g] = as_uint((half2)(g_s, u_s));
#            endif
    }
#        endif

#        if SHARED_EXPERT_ENABLE
    __local float shared_gate_partial[SUBGROUP_NUM];
    if (is_shared && shared_part == 0 && wg_block == 0) {
        const __global half* x_sg = x + (size_t)token_idx * HIDDEN_SIZE;
        float gate_val = 0.0f;
        for (uint i = local_tid; i < (uint)HIDDEN_SIZE; i += lws_total) {
            gate_val += (float)x_sg[i] * (float)shared_gate_gate_weight[i];
        }
        gate_val = sub_group_reduce_add(gate_val);
        if (lid == 0u) {
            shared_gate_partial[sg_n] = gate_val;
        }
    }
#        endif
    barrier(CLK_LOCAL_MEM_FENCE);
#        if SHARED_EXPERT_ENABLE
    if (is_shared && shared_part == 0 && wg_block == 0 && sg_n == 0u) {
        float final_val = (lid < (uint)SUBGROUP_NUM) ? shared_gate_partial[lid] : 0.0f;
        final_val = sub_group_reduce_add(final_val);
        if (lid == 0u) {
            shared_gate_out[token_idx] = (MOE_DTYPE)(1.0f / (1.0f + exp(-final_val)));
        }
    }
#        endif

    const __global half* x_tok = x + (size_t)token_idx * HIDDEN_SIZE;
    const size_t row_bytes = (size_t)(HIDDEN_SIZE / 2);
    const __global uchar* gate_row[N_BLOCK];
    const __global uchar* up_row[N_BLOCK];
    float gate_acc[N_BLOCK];
    float up_acc[N_BLOCK];
    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
#        if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
        const size_t n_out = (size_t)(n_start + r);
        gate_row[r] = gate_weight + (2ul * n_out) * row_bytes;
        up_row[r]   = gate_weight + (2ul * n_out + 1ul) * row_bytes;
#        else
        const size_t row_off = (size_t)(n_start + r) * row_bytes;
        gate_row[r] = gate_weight + row_off;
        up_row[r]   = up_weight + row_off;
#        endif
        gate_acc[r] = 0.0f;
        up_acc[r]   = 0.0f;
    }

#        if GATE_UP_GROUP_SIZE == 64
    const bool lid_hi16 = (lid >= 16u);
#        elif GATE_UP_GROUP_SIZE == 32
    const uint qtr = lid >> 3;
#        endif

#        if HAS_ZP
#            if GATE_UP_GROUP_SIZE == 128
#                define MOE_GU_LOAD_SLM_SZ(kb)                                                     \
                    uint4 gsz4[N_BLOCK];                                                           \
                    uint4 usz4[N_BLOCK];                                                           \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                              \
                        const uint slm_off = (sg_row_base + r) * (uint)MOE_GU_G_TOTAL + ((kb) >> 7); \
                        gsz4[r] = vload4(0, slm_gate_sz + slm_off);                                \
                        usz4[r] = vload4(0, slm_up_sz + slm_off);                                  \
                    }
#                define MOE_GU_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_GU_COMPUTE_G(k_blk, k_lane)
#                define MOE_GU_GET_SZ_U32(gsz_u32, usz_u32, kb, c, r)                              \
                    const uint gsz_u32 = ((c) == 0u) ? gsz4[r].s0                                  \
                                                     : (((c) == 1u) ? gsz4[r].s1                   \
                                                                    : (((c) == 2u) ? gsz4[r].s2 : gsz4[r].s3)); \
                    const uint usz_u32 = ((c) == 0u) ? usz4[r].s0                                  \
                                                     : (((c) == 1u) ? usz4[r].s1                   \
                                                                    : (((c) == 2u) ? usz4[r].s2 : usz4[r].s3));
#            elif GATE_UP_GROUP_SIZE == 64
#                define MOE_GU_LOAD_SLM_SZ(kb)                                                     \
                    uint4 gsz4[N_BLOCK];                                                           \
                    uint4 usz4[N_BLOCK];                                                           \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                              \
                        const uint slm_off = (sg_row_base + r) * (uint)MOE_GU_G_TOTAL + ((kb) >> 6); \
                        gsz4[r] = vload4(0, slm_gate_sz + slm_off);                                \
                        usz4[r] = vload4(0, slm_up_sz + slm_off);                                  \
                    }
#                define MOE_GU_RELOAD_SLM_SZ_MID(kb, c)                                            \
                    if ((c) == 2u) {                                                               \
                        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                          \
                            const uint slm_off = (sg_row_base + r) * (uint)MOE_GU_G_TOTAL + ((kb) >> 6); \
                            gsz4[r] = vload4(1, slm_gate_sz + slm_off);                            \
                            usz4[r] = vload4(1, slm_up_sz + slm_off);                              \
                        }                                                                          \
                    }
#                define MOE_GU_COMPUTE_G(k_blk, k_lane)
#                define MOE_GU_GET_SZ_U32(gsz_u32, usz_u32, kb, c, r)                              \
                    const uint gsz_u32 = (((c) & 1u) == 0u) ? (lid_hi16 ? gsz4[r].s1 : gsz4[r].s0) \
                                                            : (lid_hi16 ? gsz4[r].s3 : gsz4[r].s2); \
                    const uint usz_u32 = (((c) & 1u) == 0u) ? (lid_hi16 ? usz4[r].s1 : usz4[r].s0) \
                                                            : (lid_hi16 ? usz4[r].s3 : usz4[r].s2);
#            elif GATE_UP_GROUP_SIZE == 32
#                define MOE_GU_LOAD_SLM_SZ(kb)
#                define MOE_GU_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_GU_COMPUTE_G(k_blk, k_lane)
#                define MOE_GU_GET_SZ_U32(gsz_u32, usz_u32, kb, c, r)                              \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + ((kb) >> 5); \
                    const uint4 gsz32 = vload4((c), slm_gate_sz + slm_off);                        \
                    const uint4 usz32 = vload4((c), slm_up_sz + slm_off);                          \
                    const uint gsz_u32 = (qtr < 2u) ? ((qtr == 0u) ? gsz32.s0 : gsz32.s1)          \
                                                    : ((qtr == 2u) ? gsz32.s2 : gsz32.s3);         \
                    const uint usz_u32 = (qtr < 2u) ? ((qtr == 0u) ? usz32.s0 : usz32.s1)          \
                                                    : ((qtr == 2u) ? usz32.s2 : usz32.s3);
#            else
#                define MOE_GU_LOAD_SLM_SZ(kb)
#                define MOE_GU_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_GU_COMPUTE_G(k_blk, k_lane)                                            \
                    const uint g = ((GATE_UP_GROUP_SIZE % 128) == 0) ? ((k_blk) / (uint)GATE_UP_GROUP_SIZE) \
                                                                     : ((k_lane) / (uint)GATE_UP_GROUP_SIZE);
#                define MOE_GU_GET_SZ_U32(gsz_u32, usz_u32, kb, c, r)                              \
                    const uint slm_idx = (sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + g;           \
                    const uint gsz_u32 = slm_gate_sz[slm_idx];                                     \
                    const uint usz_u32 = slm_up_sz[slm_idx];
#            endif

#            if GATE_UP_GROUP_SIZE == 64
#                define MOE_GU_COMPUTE_G_128(k_blk, k_lane)
#                define MOE_GU_GET_SZ_U32_128(gsz_u32, usz_u32, k_blk, r)                          \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + ((k_blk) >> 6); \
                    const uint2 gsz2 = vload2(0, slm_gate_sz + slm_off);                           \
                    const uint2 usz2 = vload2(0, slm_up_sz + slm_off);                             \
                    const uint gsz_u32 = lid_hi16 ? gsz2.s1 : gsz2.s0;                             \
                    const uint usz_u32 = lid_hi16 ? usz2.s1 : usz2.s0;
#            elif GATE_UP_GROUP_SIZE == 32
#                define MOE_GU_COMPUTE_G_128(k_blk, k_lane)
#                define MOE_GU_GET_SZ_U32_128(gsz_u32, usz_u32, k_blk, r)                          \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + ((k_blk) >> 5); \
                    const uint4 gsz32 = vload4(0, slm_gate_sz + slm_off);                          \
                    const uint4 usz32 = vload4(0, slm_up_sz + slm_off);                            \
                    const uint gsz_u32 = (qtr < 2u) ? ((qtr == 0u) ? gsz32.s0 : gsz32.s1)          \
                                                    : ((qtr == 2u) ? gsz32.s2 : gsz32.s3);         \
                    const uint usz_u32 = (qtr < 2u) ? ((qtr == 0u) ? usz32.s0 : usz32.s1)          \
                                                    : ((qtr == 2u) ? usz32.s2 : usz32.s3);
#            else
#                define MOE_GU_COMPUTE_G_128(k_blk, k_lane)                                        \
                    const uint g = ((GATE_UP_GROUP_SIZE % 128) == 0) ? ((k_blk) / (uint)GATE_UP_GROUP_SIZE) \
                                                                     : ((k_lane) / (uint)GATE_UP_GROUP_SIZE);
#                define MOE_GU_GET_SZ_U32_128(gsz_u32, usz_u32, k_blk, r)                          \
                    const uint slm_idx = (sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + g;           \
                    const uint gsz_u32 = slm_gate_sz[slm_idx];                                     \
                    const uint usz_u32 = slm_up_sz[slm_idx];
#            endif

#            define MOE_GU_DOT_512(kb, c, r, gw16_v, uw16_v, xh_v)                                 \
                {                                                                                  \
                    MOE_GU_GET_SZ_U32(gsz_u32, usz_u32, kb, c, r)                                  \
                    const half2 gsz_h2 = as_half2(gsz_u32);                                        \
                    const half2 usz_h2 = as_half2(usz_u32);                                        \
                    gate_acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(gw16_v, xh_v, gsz_h2.s1, (float)gsz_h2.s0, gate_acc[r]); \
                    up_acc[r]   = FUNC_CALL(moe_dot4_4bit_simd32_hf)(uw16_v, xh_v, usz_h2.s1, (float)usz_h2.s0, up_acc[r]);   \
                }
#            define MOE_GU_DOT_128(k128, r, gw16_v, uw16_v, xh_v)                                  \
                {                                                                                  \
                    MOE_GU_GET_SZ_U32_128(gsz_u32, usz_u32, k128, r)                               \
                    const half2 gsz_h2 = as_half2(gsz_u32);                                        \
                    const half2 usz_h2 = as_half2(usz_u32);                                        \
                    gate_acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(gw16_v, xh_v, gsz_h2.s1, (float)gsz_h2.s0, gate_acc[r]); \
                    up_acc[r]   = FUNC_CALL(moe_dot4_4bit_simd32_hf)(uw16_v, xh_v, usz_h2.s1, (float)usz_h2.s0, up_acc[r]);   \
                }
#            define MOE_GU_DOT_TAIL64(slm_idx_v, r, gw16_v, uw16_v, xh_v)                          \
                {                                                                                  \
                    const half2 gsz_h2 = as_half2(slm_gate_sz[slm_idx_v]);                         \
                    const half2 usz_h2 = as_half2(slm_up_sz[slm_idx_v]);                           \
                    gate_acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(gw16_v, xh_v, gsz_h2.s1, (float)gsz_h2.s0, gate_acc[r]); \
                    up_acc[r]   = FUNC_CALL(moe_dot4_4bit_simd32_hf)(uw16_v, xh_v, usz_h2.s1, (float)usz_h2.s0, up_acc[r]);   \
                }
#        else
#            if GATE_UP_GROUP_SIZE == 128
#                define MOE_GU_LOAD_SLM_SZ(kb)                                                     \
                    uint4 gus4[N_BLOCK];                                                           \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                              \
                        const uint slm_off = (sg_row_base + r) * (uint)MOE_GU_G_TOTAL + ((kb) >> 7); \
                        gus4[r] = vload4(0, slm_gu_s + slm_off);                                   \
                    }
#                define MOE_GU_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_GU_COMPUTE_G(k_blk, k_lane)
#                define MOE_GU_GET_S_U32(gus_u32, kb, c, r)                                        \
                    const uint gus_u32 = ((c) == 0u) ? gus4[r].s0                                  \
                                                     : (((c) == 1u) ? gus4[r].s1                   \
                                                                    : (((c) == 2u) ? gus4[r].s2 : gus4[r].s3));
#            elif GATE_UP_GROUP_SIZE == 64
#                define MOE_GU_LOAD_SLM_SZ(kb)                                                     \
                    uint4 gus4[N_BLOCK];                                                           \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                              \
                        const uint slm_off = (sg_row_base + r) * (uint)MOE_GU_G_TOTAL + ((kb) >> 6); \
                        gus4[r] = vload4(0, slm_gu_s + slm_off);                                   \
                    }
#                define MOE_GU_RELOAD_SLM_SZ_MID(kb, c)                                            \
                    if ((c) == 2u) {                                                               \
                        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                          \
                            const uint slm_off = (sg_row_base + r) * (uint)MOE_GU_G_TOTAL + ((kb) >> 6); \
                            gus4[r] = vload4(1, slm_gu_s + slm_off);                               \
                        }                                                                          \
                    }
#                define MOE_GU_COMPUTE_G(k_blk, k_lane)
#                define MOE_GU_GET_S_U32(gus_u32, kb, c, r)                                        \
                    const uint gus_u32 = (((c) & 1u) == 0u) ? (lid_hi16 ? gus4[r].s1 : gus4[r].s0) \
                                                            : (lid_hi16 ? gus4[r].s3 : gus4[r].s2);
#            elif GATE_UP_GROUP_SIZE == 32
#                define MOE_GU_LOAD_SLM_SZ(kb)
#                define MOE_GU_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_GU_COMPUTE_G(k_blk, k_lane)
#                define MOE_GU_GET_S_U32(gus_u32, kb, c, r)                                        \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + ((kb) >> 5); \
                    const uint4 gus32 = vload4((c), slm_gu_s + slm_off);                           \
                    const uint gus_u32 = (qtr < 2u) ? ((qtr == 0u) ? gus32.s0 : gus32.s1)          \
                                                    : ((qtr == 2u) ? gus32.s2 : gus32.s3);
#            else
#                define MOE_GU_LOAD_SLM_SZ(kb)
#                define MOE_GU_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_GU_COMPUTE_G(k_blk, k_lane)                                            \
                    const uint g = ((GATE_UP_GROUP_SIZE % 128) == 0) ? ((k_blk) / (uint)GATE_UP_GROUP_SIZE) \
                                                                     : ((k_lane) / (uint)GATE_UP_GROUP_SIZE);
#                define MOE_GU_GET_S_U32(gus_u32, kb, c, r)                                        \
                    const uint gus_u32 = slm_gu_s[(sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + g];
#            endif

#            if GATE_UP_GROUP_SIZE == 64
#                define MOE_GU_COMPUTE_G_128(k_blk, k_lane)
#                define MOE_GU_GET_S_U32_128(gus_u32, k_blk, r)                                    \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + ((k_blk) >> 6); \
                    const uint2 gus2 = vload2(0, slm_gu_s + slm_off);                              \
                    const uint gus_u32 = lid_hi16 ? gus2.s1 : gus2.s0;
#            elif GATE_UP_GROUP_SIZE == 32
#                define MOE_GU_COMPUTE_G_128(k_blk, k_lane)
#                define MOE_GU_GET_S_U32_128(gus_u32, k_blk, r)                                    \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + ((k_blk) >> 5); \
                    const uint4 gus32 = vload4(0, slm_gu_s + slm_off);                             \
                    const uint gus_u32 = (qtr < 2u) ? ((qtr == 0u) ? gus32.s0 : gus32.s1)          \
                                                    : ((qtr == 2u) ? gus32.s2 : gus32.s3);
#            else
#                define MOE_GU_COMPUTE_G_128(k_blk, k_lane)                                        \
                    const uint g = ((GATE_UP_GROUP_SIZE % 128) == 0) ? ((k_blk) / (uint)GATE_UP_GROUP_SIZE) \
                                                                     : ((k_lane) / (uint)GATE_UP_GROUP_SIZE);
#                define MOE_GU_GET_S_U32_128(gus_u32, k_blk, r)                                    \
                    const uint gus_u32 = slm_gu_s[(sg_row_base + (r)) * (uint)MOE_GU_G_TOTAL + g];
#            endif

#            define MOE_GU_DOT_512(kb, c, r, gw16_v, uw16_v, xh_v)                                 \
                {                                                                                  \
                    MOE_GU_GET_S_U32(gus_u32, kb, c, r)                                            \
                    const half2 gus_h2 = as_half2(gus_u32);                                        \
                    gate_acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(gw16_v, xh_v, MOE_SYM_BIAS_H, (float)gus_h2.s0, gate_acc[r]); \
                    up_acc[r]   = FUNC_CALL(moe_dot4_4bit_simd32_hf)(uw16_v, xh_v, MOE_SYM_BIAS_H, (float)gus_h2.s1, up_acc[r]);   \
                }
#            define MOE_GU_DOT_128(k128, r, gw16_v, uw16_v, xh_v)                                  \
                {                                                                                  \
                    MOE_GU_GET_S_U32_128(gus_u32, k128, r)                                         \
                    const half2 gus_h2 = as_half2(gus_u32);                                        \
                    gate_acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(gw16_v, xh_v, MOE_SYM_BIAS_H, (float)gus_h2.s0, gate_acc[r]); \
                    up_acc[r]   = FUNC_CALL(moe_dot4_4bit_simd32_hf)(uw16_v, xh_v, MOE_SYM_BIAS_H, (float)gus_h2.s1, up_acc[r]);   \
                }
#            define MOE_GU_DOT_TAIL64(slm_idx_v, r, gw16_v, uw16_v, xh_v)                          \
                {                                                                                  \
                    const half2 gus_h2 = as_half2(slm_gu_s[slm_idx_v]);                            \
                    gate_acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(gw16_v, xh_v, MOE_SYM_BIAS_H, (float)gus_h2.s0, gate_acc[r]); \
                    up_acc[r]   = FUNC_CALL(moe_dot4_4bit_simd32_hf)(uw16_v, xh_v, MOE_SYM_BIAS_H, (float)gus_h2.s1, up_acc[r]);   \
                }
#        endif

#        if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
#            define MOE_GU_LOAD_XH(xh_var, k_blk_val, k_lane_val)                                   \
                (void)(k_lane_val);                                                                 \
                const half4 xh_var = as_half4(((const __global ulong*)(x_tok + (k_blk_val)))[lid]);
#        else
#            define MOE_GU_LOAD_XH(xh_var, k_blk_val, k_lane_val)                                   \
                (void)(k_blk_val);                                                                  \
                const half4 xh_var = vload4(0, x_tok + (k_lane_val));
#        endif

#        define MOE_GU_U4_512_STEP(gwv_arr, uwv_arr, k_base)                                                        \
            {                                                                                                       \
                const uint _kb = (uint)(k_base);                                                                    \
                MOE_GU_LOAD_SLM_SZ(_kb)                                                                             \
                unroll_for (uint c = 0; c < 4u; ++c) {                                                              \
                    MOE_GU_RELOAD_SLM_SZ_MID(_kb, c)                                                                \
                    const uint k_blk = _kb + c * 128u;                                                              \
                    const uint k_lane = k_blk + lid * 4u;                                                           \
                    MOE_GU_LOAD_XH(xh, k_blk, k_lane)                                                               \
                    MOE_GU_COMPUTE_G(k_blk, k_lane)                                                                 \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                                               \
                        const ushort gw16 = (c == 0u) ? (gwv_arr)[r].s0                                             \
                                                      : ((c == 1u) ? (gwv_arr)[r].s1                                \
                                                                   : ((c == 2u) ? (gwv_arr)[r].s2 : (gwv_arr)[r].s3)); \
                        const ushort uw16 = (c == 0u) ? (uwv_arr)[r].s0                                             \
                                                      : ((c == 1u) ? (uwv_arr)[r].s1                                \
                                                                   : ((c == 2u) ? (uwv_arr)[r].s2 : (uwv_arr)[r].s3)); \
                        MOE_GU_DOT_512(_kb, c, r, gw16, uw16, xh)                                                   \
                    }                                                                                               \
                }                                                                                                   \
            }

#        define MOE_GU_U4_128_STEP(gw16_arr, uw16_arr, k_blk_expr)                                                  \
            {                                                                                                       \
                const uint _k128 = (uint)(k_blk_expr);                                                              \
                const uint k_lane = _k128 + lid * 4u;                                                               \
                MOE_GU_LOAD_XH(xh, _k128, k_lane)                                                                   \
                MOE_GU_COMPUTE_G_128(_k128, k_lane)                                                                 \
                unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                                                   \
                    MOE_GU_DOT_128(_k128, r, (gw16_arr)[r], (uw16_arr)[r], xh)                                      \
                }                                                                                                   \
            }

    uint k = 0u;
#        if HIDDEN_SIZE >= 1024
    __attribute__((opencl_unroll_hint(1)))
    for (; k + 1024u <= (uint)HIDDEN_SIZE; k += 1024u) {
        ushort4 gw0[N_BLOCK];
        ushort4 uw0[N_BLOCK];
        ushort4 gw1[N_BLOCK];
        ushort4 uw1[N_BLOCK];
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            gw0[r] = intel_sub_group_block_read_us4((const __global ushort*)(gate_row[r] + (k >> 1)));
            uw0[r] = intel_sub_group_block_read_us4((const __global ushort*)(up_row[r] + (k >> 1)));
        }
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            gw1[r] = intel_sub_group_block_read_us4((const __global ushort*)(gate_row[r] + ((k + 512u) >> 1)));
            uw1[r] = intel_sub_group_block_read_us4((const __global ushort*)(up_row[r] + ((k + 512u) >> 1)));
        }
        MOE_GU_U4_512_STEP(gw0, uw0, k)
        MOE_GU_U4_512_STEP(gw1, uw1, k + 512u)
    }
#        endif

#        define MOE_GU_REM1024 (HIDDEN_SIZE % 1024)
#        if MOE_GU_REM1024 >= 768
    {
        ushort4 gw0[N_BLOCK];
        ushort4 uw0[N_BLOCK];
        ushort2 gw2[N_BLOCK];
        ushort2 uw2[N_BLOCK];
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            gw0[r] = intel_sub_group_block_read_us4((const __global ushort*)(gate_row[r] + (k >> 1)));
            uw0[r] = intel_sub_group_block_read_us4((const __global ushort*)(up_row[r] + (k >> 1)));
        }
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            gw2[r] = intel_sub_group_block_read_us2((const __global ushort*)(gate_row[r] + ((k + 512u) >> 1)));
            uw2[r] = intel_sub_group_block_read_us2((const __global ushort*)(up_row[r] + ((k + 512u) >> 1)));
        }
        MOE_GU_U4_512_STEP(gw0, uw0, k)
        {
            ushort gw_lo[N_BLOCK];
            ushort uw_lo[N_BLOCK];
            unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
                gw_lo[r] = gw2[r].s0;
                uw_lo[r] = uw2[r].s0;
            }
            MOE_GU_U4_128_STEP(gw_lo, uw_lo, k + 512u)
        }
        {
            ushort gw_hi[N_BLOCK];
            ushort uw_hi[N_BLOCK];
            unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
                gw_hi[r] = gw2[r].s1;
                uw_hi[r] = uw2[r].s1;
            }
            MOE_GU_U4_128_STEP(gw_hi, uw_hi, k + 640u)
        }
        k += 768u;
    }
#            define MOE_GU_TAIL (MOE_GU_REM1024 - 768)
#        elif MOE_GU_REM1024 >= 512
    {
        ushort4 gwv[N_BLOCK];
        ushort4 uwv[N_BLOCK];
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            gwv[r] = intel_sub_group_block_read_us4((const __global ushort*)(gate_row[r] + (k >> 1)));
            uwv[r] = intel_sub_group_block_read_us4((const __global ushort*)(up_row[r] + (k >> 1)));
        }
        MOE_GU_U4_512_STEP(gwv, uwv, k)
        k += 512u;
    }
#            define MOE_GU_TAIL (MOE_GU_REM1024 - 512)
#        else
#            define MOE_GU_TAIL MOE_GU_REM1024
#        endif

#        if MOE_GU_TAIL >= 128
    __attribute__((opencl_unroll_hint(1)))
    for (; k + 128u <= (uint)HIDDEN_SIZE; k += 128u) {
        ushort gw16[N_BLOCK];
        ushort uw16[N_BLOCK];
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            gw16[r] = intel_sub_group_block_read_us((const __global ushort*)(gate_row[r] + (k >> 1)));
            uw16[r] = intel_sub_group_block_read_us((const __global ushort*)(up_row[r] + (k >> 1)));
        }
        MOE_GU_U4_128_STEP(gw16, uw16, k)
    }
#        endif

#        if (MOE_GU_TAIL % 128) >= 64
    if (lid < 16u) {
        const uint k_lane = k + lid * 4u;
        MOE_GU_LOAD_XH(xh, k, k_lane)
        const uint g = k_lane / (uint)GATE_UP_GROUP_SIZE;
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            const ushort gw16 = ((const __global ushort*)(gate_row[r] + (k >> 1)))[lid];
            const ushort uw16 = ((const __global ushort*)(up_row[r] + (k >> 1)))[lid];
            const uint slm_idx = (sg_row_base + r) * (uint)MOE_GU_G_TOTAL + g;
            MOE_GU_DOT_TAIL64(slm_idx, r, gw16, uw16, xh)
        }
    }
#        endif

#        undef MOE_GU_TAIL
#        undef MOE_GU_REM1024

#        undef MOE_GU_LOAD_XH
#        undef MOE_GU_U4_128_STEP
#        undef MOE_GU_U4_512_STEP
#        undef MOE_GU_DOT_TAIL64
#        undef MOE_GU_DOT_128
#        undef MOE_GU_DOT_512
#        ifdef MOE_GU_GET_SZ_U32_128
#            undef MOE_GU_GET_SZ_U32_128
#        endif
#        ifdef MOE_GU_GET_S_U32_128
#            undef MOE_GU_GET_S_U32_128
#        endif
#        undef MOE_GU_COMPUTE_G_128
#        ifdef MOE_GU_GET_SZ_U32
#            undef MOE_GU_GET_SZ_U32
#        endif
#        ifdef MOE_GU_GET_S_U32
#            undef MOE_GU_GET_S_U32
#        endif
#        undef MOE_GU_COMPUTE_G
#        undef MOE_GU_RELOAD_SLM_SZ_MID
#        undef MOE_GU_LOAD_SLM_SZ

    half out_vals[N_BLOCK];
#        if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
        const uint even_col = 2u * (n_start + r);
        const float even_sum = sub_group_reduce_add(gate_acc[r]) * 64.0f + (float)gate_up_bias[even_col];
        const float odd_sum  = sub_group_reduce_add(up_acc[r])   * 64.0f + (float)gate_up_bias[even_col + 1u];
        const float g_val = (GEMM2_GATE_IDX == 0) ? even_sum : odd_sum;
        const float u_val = (GEMM2_GATE_IDX == 0) ? odd_sum  : even_sum;
        out_vals[r] = (half)FUNC_CALL(moe_gemm2_swiglu_clamp)(g_val, u_val);
    }
#        else
    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
        const float g_val = sub_group_reduce_add(gate_acc[r]) * 64.0f;
        const float u_val = sub_group_reduce_add(up_acc[r])   * 64.0f;
        out_vals[r] = (half)(u_val * MOE_GATE_ACT(g_val));
    }
#        endif
    if (lid == 0u) {
#        if N_BLOCK == 2
        vstore2((half2)(out_vals[0], out_vals[1]), 0, y + n_start);
#        elif N_BLOCK == 4
        vstore4((half4)(out_vals[0], out_vals[1], out_vals[2], out_vals[3]), 0, y + n_start);
#        else
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            y[n_start + r] = out_vals[r];
        }
#        endif
    }
#    else
#    if !GATE_UP_SPLIT && GATE_UP_GROUP_SIZE % FAKE_GROUP_SIZE != 0
    if (get_sub_group_id() == 0 && get_sub_group_local_id() == 0) {
        printf("GATE_UP_GROUP_SIZE(%d) and FAKE_GROUP_SIZE(%d) must divide one another", GATE_UP_GROUP_SIZE, FAKE_GROUP_SIZE);
    }
    return;
#    endif

    __local half x2[HIDDEN_SIZE];
#if GATE_UP_XG_SUM
    __local float xg_sum[HIDDEN_SIZE / FAKE_GROUP_SIZE];
#else
    __local float xg_sum[1];  // unused placeholder for function signature
#endif
#    if SHARED_EXPERT_ENABLE
    __local float shared_gate_partial[SUBGROUP_NUM];  // one slot per subgroup for scalar gate reduction
#    endif

#    if GATE_WEIGHT_DT == 0 && !MOE_WIDE
    //# interleaving x into x2
    int id_sg = get_sub_group_id();
    int num_sg = get_num_sub_groups();
    int id_local = get_sub_group_local_id();
    half* px = x + token_idx * HIDDEN_SIZE + id_sg * FAKE_GROUP_SIZE;
    half* px2 = x2 + id_sg * FAKE_GROUP_SIZE;
    unroll_for(int i = id_sg; i < HIDDEN_SIZE / FAKE_GROUP_SIZE; i += num_sg, px += num_sg * FAKE_GROUP_SIZE, px2 += num_sg * FAKE_GROUP_SIZE) {
#if GATE_UP_XG_SUM
        float x_group_sum = 0;
#endif
        unroll_for(int j = id_local; j < FAKE_GROUP_SIZE / 2; j += SUBGROUP_SIZE) {
            half even = px[2 * j + 0];
            half odd = px[2 * j + 1];
            px2[j] = even;
            px2[j + FAKE_GROUP_SIZE / 2] = odd;
#if GATE_UP_XG_SUM
            x_group_sum += (float)even + (float)odd;
#endif
        }
#if GATE_UP_XG_SUM
        x_group_sum = sub_group_reduce_add(x_group_sum);
        if (id_local == 0) {
            xg_sum[i] = x_group_sum / SUBGROUP_SIZE;
        }
#endif
    }
#    else
    //# load x into slm
    int id_sg = get_sub_group_id();
    int num_sg = get_num_sub_groups();
    int id_local = get_sub_group_local_id();
    half* px = x + token_idx * HIDDEN_SIZE + id_sg * FAKE_GROUP_SIZE;
    half* px2 = x2 + id_sg * FAKE_GROUP_SIZE;
#        if !MOE_WIDE
    unroll_for(int i = id_sg; i < HIDDEN_SIZE / FAKE_GROUP_SIZE; i += num_sg, px += num_sg * FAKE_GROUP_SIZE, px2 += num_sg * FAKE_GROUP_SIZE) {
#if GATE_UP_XG_SUM
        float x_group_sum = 0;
#endif
        unroll_for(int j = id_local; j < FAKE_GROUP_SIZE; j += SUBGROUP_SIZE) {
            half value = px[j];
            px2[j] = value;
#if GATE_UP_XG_SUM
            x_group_sum += value;
#endif
        }
#if GATE_UP_XG_SUM
        x_group_sum = sub_group_reduce_add(x_group_sum);
        if (id_local == 0) {
            xg_sum[i] = x_group_sum / SUBGROUP_SIZE;
        }
#endif
    }
#        endif
#    endif

#    if !MOE_WIDE
    barrier(CLK_LOCAL_MEM_FENCE);
#    endif

#    if SHARED_EXPERT_ENABLE
    // Compute scalar gate for shared expert using all threads in the workgroup.
    // Only the N-block-0 workgroup writes shared_gate_out[token_idx]; other N-block workgroups
    // skip this entirely to avoid redundant work and races.
    if (is_shared && shared_part == 0 && wg_block == 0) {
        // Step 1: every thread accumulates a partial dot product over its slice of HIDDEN_SIZE.
        // With num_sg subgroups * SUBGROUP_SIZE threads, each thread handles ~14 elements
        // (HIDDEN_SIZE=3584 / 256 threads) instead of one thread doing all 3584.
        float gate_val = 0.0f;
        int thread_id = id_sg * SUBGROUP_SIZE + id_local;
        int total_threads = num_sg * SUBGROUP_SIZE;
        for (int i = thread_id; i < HIDDEN_SIZE; i += total_threads) {
            gate_val += (float)x[token_idx * HIDDEN_SIZE + i] * (float)shared_gate_gate_weight[i];
        }

        // Step 2: intra-subgroup reduction.
        gate_val = sub_group_reduce_add(gate_val);

        // Step 3: store per-subgroup partial to SLM.
        if (id_local == 0) {
            shared_gate_partial[id_sg] = gate_val;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Step 4: subgroup 0 does final cross-subgroup reduction and writes sigmoid result.
        if (id_sg == 0) {
            float final_val = (id_local < num_sg) ? shared_gate_partial[id_local] : 0.0f;
            final_val = sub_group_reduce_add(final_val);
            if (id_local == 0) {
                shared_gate_out[token_idx] = (MOE_DTYPE)(1.0f / (1.0f + exp(-final_val)));
            }
        }
    }
    // shared_gate_out[token_idx] is consumed by the next kernel (mlp_down) — no barrier needed here.
#    endif

#    if MOE_WIDE
    {
        const int n0 = sub_id * N_BLOCK;
        float au[N_BLOCK];
        float ag[N_BLOCK];
        unroll_for(int r = 0; r < N_BLOCK; r++) {
            au[r] = 0.0f;
            ag[r] = 0.0f;
        }
#        if SHARED_EXPERT_ENABLE && SHARED_MIXED
        if (is_shared) {
            const int ns = shared_part * (INTERMEDIATE_SIZE / MOE_SHARED_SPLIT) + sub_id * MOE_SHARED_ROWS;
            FUNC_CALL(moe_w_rows8)(up_weight, up_scale, up_zp, ns, INTERMEDIATE_SIZE, HIDDEN_SIZE, SHARED_GATE_UP_GROUP_SIZE, SHARED_UP_ZP_SIGNED, x + token_idx * HIDDEN_SIZE, au);
            FUNC_CALL(moe_w_rows8)(gate_weight, gate_scale, gate_zp, ns, INTERMEDIATE_SIZE, HIDDEN_SIZE, SHARED_GATE_UP_GROUP_SIZE, SHARED_GATE_ZP_SIGNED, x + token_idx * HIDDEN_SIZE, ag);
            unroll_for(int r = 0; r < MOE_SHARED_ROWS; r++) {
                const float u = sub_group_reduce_add(au[r]);
                const float g = sub_group_reduce_add(ag[r]);
                if (id_local == 0) {
                    y[ns + r] = (half)((float)(half)u * MOE_GATE_ACT(g));
                }
            }
            return;
        } else
#        endif
        {
            FUNC_CALL(moe_w_rows4)(up_weight, up_scale, up_zp, n0, INTERMEDIATE_SIZE, HIDDEN_SIZE, GATE_UP_GROUP_SIZE, UP_ZP_INT4, UP_ZP_SIGNED, x + token_idx * HIDDEN_SIZE, au);
            FUNC_CALL(moe_w_rows4)(gate_weight, gate_scale, gate_zp, n0, INTERMEDIATE_SIZE, HIDDEN_SIZE, GATE_UP_GROUP_SIZE, GATE_ZP_INT4, GATE_ZP_SIGNED, x + token_idx * HIDDEN_SIZE, ag);
        }
        unroll_for(int r = 0; r < N_BLOCK; r++) {
            const float u = sub_group_reduce_add(au[r]);
            const float g = sub_group_reduce_add(ag[r]);
            if (id_local == 0) {
                // rounded as y[n] = up, then y[n] *= act(gate)
                y[n0 + r] = (half)((float)(half)u * MOE_GATE_ACT(g));
            }
        }
        return;
    }
#    endif

#    if SHARED_EXPERT_ENABLE && SHARED_MIXED
    if (is_shared) {
        const int n_start = get_global_id(2) * N_BLOCK;
        unroll_for(int n = n_start; n < n_start + N_BLOCK; n += 2) {
            const float2 u = FUNC_CALL(shared_u8_rows2)(up_weight, up_scale, up_zp, n, INTERMEDIATE_SIZE, HIDDEN_SIZE, SHARED_GATE_UP_GROUP_SIZE, SHARED_UP_ZP_SIGNED, x2, xg_sum);
            const float2 g = FUNC_CALL(shared_u8_rows2)(gate_weight, gate_scale, gate_zp, n, INTERMEDIATE_SIZE, HIDDEN_SIZE, SHARED_GATE_UP_GROUP_SIZE, SHARED_GATE_ZP_SIGNED, x2, xg_sum);
            if (id_local == 0) {
                // rounded as y[n] = up, then y[n] *= act(gate)
                y[n] = (half)((float)(half)u.s0 * MOE_GATE_ACT(g.s0));
                y[n + 1] = (half)((float)(half)u.s1 * MOE_GATE_ACT(g.s1));
            }
        }
        return;
    }
#    endif

#    if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
#        if GATE_WEIGHT_DT == 0
    FUNC_CALL(gate_up_gemv_n2x_u4)(gate_weight, gate_scale, gate_zp, gate_up_bias, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, true, GATE_ZP_INT4, GATE_ZP_SIGNED);
#        elif GATE_WEIGHT_DT == 1
    FUNC_CALL(gate_up_gemv_n2x_u8)(gate_weight, gate_scale, gate_zp, gate_up_bias, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, true, GATE_ZP_SIGNED);
#        elif GATE_WEIGHT_DT == 2
    FUNC_CALL(gate_up_gemv_n2x_f16)((const __global half*)gate_weight, gate_up_bias, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, true);
#        endif
#    else
#    if UP_WEIGHT_DT == 0
    FUNC_CALL(gate_up_gemv_n2x_u4)(up_weight, up_scale, up_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, false, UP_ZP_INT4, UP_ZP_SIGNED);
#    elif UP_WEIGHT_DT == 1
    FUNC_CALL(gate_up_gemv_n2x_u8)(up_weight, up_scale, up_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, false, UP_ZP_SIGNED);
#    elif UP_WEIGHT_DT == 2
    FUNC_CALL(gate_up_gemv_n2x_f16)((const __global half*)up_weight, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, false);
#    endif
#    if GATE_WEIGHT_DT == 0
    FUNC_CALL(gate_up_gemv_n2x_u4)(gate_weight, gate_scale, gate_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, true, GATE_ZP_INT4, GATE_ZP_SIGNED);
#    elif GATE_WEIGHT_DT == 1
    FUNC_CALL(gate_up_gemv_n2x_u8)(gate_weight, gate_scale, gate_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, true, GATE_ZP_SIGNED);
#    elif GATE_WEIGHT_DT == 2
    FUNC_CALL(gate_up_gemv_n2x_f16)((const __global half*)gate_weight, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, true);
#    endif
#    endif
#    endif
}

#elif DOWN_ENABLE

inline void FUNC(down_gemv_n2x_u4)(const __global uchar* weight,
                             __global half* scales,
                             __global uchar* zps,
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
                             const __global half* down_bias,
#endif
                             MOE_DTYPE routing_weight_val,
                             __global half* y,
                             int N,
                             int K,
                             half* x2,
                             float* xg_sum,
                             const bool zp_int4,
                             const bool zp_signed) {
    int id_local = get_sub_group_local_id();
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    int n_start = ((int)get_group_id(0) * SUBGROUP_NUM + (int)get_local_id(2)) * N_BLOCK;
#else
    int n_start = MOE_SG_UNIFORM_GID(2) * N_BLOCK;
#endif
    int n_end = n_start + N_BLOCK;

    unroll_for(int n = n_start; n < n_end; n += 2) {
        const __global uchar* B = weight + (size_t)n * (size_t)(K / 2);
        const int scale_row_stride = N;
        __global half* S = scales + n;
#if HAS_ZP
        __global uchar* Z = zps + (zp_int4 ? n / 2 : n);
#endif
        float sum_all0 = 0;
        float sum_all1 = 0;
#    if U4_GROUP_LOAD8
        // Same cooperative scale/zp load as gate_up_gemv_n2x_u4.
        unroll_for(int gc = 0; gc < K / FAKE_GROUP_SIZE; gc += SUBGROUP_SIZE) {
            const int g_l = min(gc + id_local, K / FAKE_GROUP_SIZE - 1);
            const uint s_l = as_uint(vload2(0, S + g_l * N));
#if HAS_ZP
            const uint z_l = as_uint(zp_int4 ? (half2)((half)FUNC_CALL(moe_zp4_lo)(Z[g_l * N / 2], zp_signed),
                                                       (half)FUNC_CALL(moe_zp4_hi)(Z[g_l * N / 2], zp_signed))
                                             : (half2)((half)FUNC_CALL(moe_zp8)(Z[g_l * N], zp_signed),
                                                       (half)FUNC_CALL(moe_zp8)(Z[g_l * N + 1], zp_signed)));
#endif
        unroll_for(int gb = gc; gb < min(gc + SUBGROUP_SIZE, K / FAKE_GROUP_SIZE); gb += 8) {
            uchar8 batch0 = intel_sub_group_block_read_uc8(B + gb * FAKE_GROUP_SIZE / 2);
            uchar8 batch1 = intel_sub_group_block_read_uc8(B + K / 2 + gb * FAKE_GROUP_SIZE / 2);
            half w_lo0[8], w_hi0[8], w_lo1[8], w_hi1[8];
            MOE_U4X8_UNPACK(batch0, w_lo0, w_hi0)
            MOE_U4X8_UNPACK(batch1, w_lo1, w_hi1)
            unroll_for(int gg = 0; gg < 8; ++gg) {
            const int gk = gb + gg;
            const half2 s01 = as_half2(sub_group_broadcast(s_l, gk - gc));
            half s0 = s01.s0;
            half s1 = s01.s1;
#if HAS_ZP
            const half2 z01 = as_half2(sub_group_broadcast(z_l, gk - gc));
            half z_hf0 = z01.s0;
            half z_hf1 = z01.s1;
#endif
#    else
        unroll_for(int gk = 0; gk < K / FAKE_GROUP_SIZE; gk++) {
#    endif
#    if !DOWN_SPLIT && !U4_GROUP_LOAD8
            int scale_offset = (gk * FAKE_GROUP_SIZE / DOWN_GROUP_SIZE) * N;
            half s0 = S[scale_offset];
            half s1 = S[scale_offset + 1];
#if HAS_ZP
            int zp_offset = (gk * FAKE_GROUP_SIZE / DOWN_GROUP_SIZE) * N;
            half z_hf0, z_hf1;
            if (zp_int4) {
                uchar z = Z[zp_offset / 2];
                z_hf0 = (half)FUNC_CALL(moe_zp4_lo)(z, zp_signed);
                z_hf1 = (half)FUNC_CALL(moe_zp4_hi)(z, zp_signed);
            } else {
                z_hf0 = (half)FUNC_CALL(moe_zp8)(Z[zp_offset], zp_signed);
                z_hf1 = (half)FUNC_CALL(moe_zp8)(Z[zp_offset + 1], zp_signed);
            }
#endif
#    endif

#    if ELEMS_PER_LANE == 4 && DOWN_SPLIT
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar2 b = intel_sub_group_block_read_uc2((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar2 b2 = intel_sub_group_block_read_uc2((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));
            MOE_SPLIT_LOAD(DOWN_GROUP_SIZE, MOE_SPLIT_LOAD_ZP4)
            MOE_SPLIT_U4_TERM(0, a.s0, a.s2, b.s0, b2.s0, DOWN_GROUP_SIZE)
            MOE_SPLIT_U4_TERM(2 * SUBGROUP_SIZE, a.s1, a.s3, b.s1, b2.s1, DOWN_GROUP_SIZE)
#    elif ELEMS_PER_LANE == 4
            half2 sum0;
            half2 sum1;
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar2 b = intel_sub_group_block_read_uc2((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar2 b2 = intel_sub_group_block_read_uc2((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));

            sum0.s0 = fma(a.s0, (DEQUANT_4BIT_LO(b.s0)), 0);
            sum0.s1 = fma(a.s1, (DEQUANT_4BIT_LO(b.s1)), 0);
            sum0.s0 = fma(a.s2, (DEQUANT_4BIT_HI(b.s0)), sum0.s0);
            sum0.s1 = fma(a.s3, (DEQUANT_4BIT_HI(b.s1)), sum0.s1);

            sum1.s0 = fma(a.s0, (DEQUANT_4BIT_LO(b2.s0)), 0);
            sum1.s1 = fma(a.s1, (DEQUANT_4BIT_LO(b2.s1)), 0);
            sum1.s0 = fma(a.s2, (DEQUANT_4BIT_HI(b2.s0)), sum1.s0);
            sum1.s1 = fma(a.s3, (DEQUANT_4BIT_HI(b2.s1)), sum1.s1);

#if HAS_ZP
            sum_all0 += (sum0[0] + sum0[1] - xg_sum[gk] * z_hf0) * s0;
            sum_all1 += (sum1[0] + sum1[1] - xg_sum[gk] * z_hf1) * s1;
#else
            sum_all0 += (sum0[0] + sum0[1]) * s0;
            sum_all1 += (sum1[0] + sum1[1]) * s1;
#endif
#    elif ELEMS_PER_LANE == 2 && DOWN_SPLIT
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar b = intel_sub_group_block_read_uc((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar b2 = intel_sub_group_block_read_uc((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));
            MOE_SPLIT_LOAD(DOWN_GROUP_SIZE, MOE_SPLIT_LOAD_ZP4)
            MOE_SPLIT_U4_TERM(0, a.s0, a.s1, b, b2, DOWN_GROUP_SIZE)
#    elif ELEMS_PER_LANE == 2
            // Each lane reads 2 K-elements (1 byte = 2 nibbles).
            half sum0;
            half sum1;
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
#if U4_GROUP_LOAD8
            const half b_lo = w_lo0[gg], b_hi = w_hi0[gg];
            const half b2_lo = w_lo1[gg], b2_hi = w_hi1[gg];
#else
            uchar b = intel_sub_group_block_read_uc((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar b2 = intel_sub_group_block_read_uc((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));
            const half b_lo = DEQUANT_4BIT_LO(b), b_hi = DEQUANT_4BIT_HI(b);
            const half b2_lo = DEQUANT_4BIT_LO(b2), b2_hi = DEQUANT_4BIT_HI(b2);
#endif

            sum0 = fma(a.s0, b_lo, (half)0);
            sum0 = fma(a.s1, b_hi, sum0);

            sum1 = fma(a.s0, b2_lo, (half)0);
            sum1 = fma(a.s1, b2_hi, sum1);

#if HAS_ZP
            sum_all0 += (sum0 - xg_sum[gk] * z_hf0) * s0;
            sum_all1 += (sum1 - xg_sum[gk] * z_hf1) * s1;
#else
            sum_all0 += sum0 * s0;
            sum_all1 += sum1 * s1;
#endif
#    else
            half4 sum0;
            half4 sum1;
            half8 a = as_half8(_sub_group_block_read_slm_us8((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar4 b = intel_sub_group_block_read_uc4((const __global uchar*)B + gk * FAKE_GROUP_SIZE / 2);
            uchar4 b2 = intel_sub_group_block_read_uc4((const __global uchar*)(B + (K / 2) + gk * FAKE_GROUP_SIZE / 2));

            sum0.s0 = fma(a.s0, (DEQUANT_4BIT_LO(b.s0)), 0);
            sum0.s1 = fma(a.s1, (DEQUANT_4BIT_LO(b.s1)), 0);
            sum0.s2 = fma(a.s2, (DEQUANT_4BIT_LO(b.s2)), 0);
            sum0.s3 = fma(a.s3, (DEQUANT_4BIT_LO(b.s3)), 0);

            sum0.s0 = fma(a.s4, (DEQUANT_4BIT_HI(b.s0)), sum0.s0);
            sum0.s1 = fma(a.s5, (DEQUANT_4BIT_HI(b.s1)), sum0.s1);
            sum0.s2 = fma(a.s6, (DEQUANT_4BIT_HI(b.s2)), sum0.s2);
            sum0.s3 = fma(a.s7, (DEQUANT_4BIT_HI(b.s3)), sum0.s3);

            sum1.s0 = fma(a.s0, (DEQUANT_4BIT_LO(b2.s0)), 0);
            sum1.s1 = fma(a.s1, (DEQUANT_4BIT_LO(b2.s1)), 0);
            sum1.s2 = fma(a.s2, (DEQUANT_4BIT_LO(b2.s2)), 0);
            sum1.s3 = fma(a.s3, (DEQUANT_4BIT_LO(b2.s3)), 0);

            sum1.s0 = fma(a.s4, (DEQUANT_4BIT_HI(b2.s0)), sum1.s0);
            sum1.s1 = fma(a.s5, (DEQUANT_4BIT_HI(b2.s1)), sum1.s1);
            sum1.s2 = fma(a.s6, (DEQUANT_4BIT_HI(b2.s2)), sum1.s2);
            sum1.s3 = fma(a.s7, (DEQUANT_4BIT_HI(b2.s3)), sum1.s3);

#if HAS_ZP
            sum_all0 += (sum0[0] + sum0[1] + sum0[2] + sum0[3] - xg_sum[gk] * z_hf0) * s0;
            sum_all1 += (sum1[0] + sum1[1] + sum1[2] + sum1[3] - xg_sum[gk] * z_hf1) * s1;
#else
            sum_all0 += (sum0[0] + sum0[1] + sum0[2] + sum0[3]) * s0;
            sum_all1 += (sum1[0] + sum1[1] + sum1[2] + sum1[3]) * s1;
#endif
#    endif
        }
#    if U4_GROUP_LOAD8
        }
        }
#    endif
        sum_all0 = sub_group_reduce_add(sum_all0);
        sum_all1 = sub_group_reduce_add(sum_all1);
        if (id_local == 0) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
            y[n] = (half)((sum_all0 + (float)down_bias[n]) * (float)routing_weight_val);
            y[n + 1] = (half)((sum_all1 + (float)down_bias[n + 1]) * (float)routing_weight_val);
#else
            y[n] = sum_all0 * routing_weight_val;
            y[n + 1] = sum_all1 * routing_weight_val;
#endif
        }
    }
}

inline void FUNC(down_gemv_n2x_u8)(const __global uchar* weight,
                             __global half* scales,
                             __global uchar* zps,
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
                             const __global half* down_bias,
#endif
                             MOE_DTYPE routing_weight_val,
                             __global half* y,
                             int N,
                             int K,
                             half* x2,
                             float* xg_sum,
                             const bool zp_signed) {
    int id_local = get_sub_group_local_id();
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    int n_start = ((int)get_group_id(0) * SUBGROUP_NUM + (int)get_local_id(2)) * N_BLOCK;
#else
    int n_start = get_global_id(2) * N_BLOCK;
#endif
    int n_end = n_start + N_BLOCK;

    unroll_for(int n = n_start; n < n_end; n += 2) {
        const __global uchar* B = weight + (size_t)n * (size_t)K;
        const int scale_row_stride = N;
        __global half* S = scales + n;
#if HAS_ZP
        __global uchar* Z = zps + n;
#endif
        float sum_all0 = 0;
        float sum_all1 = 0;
        unroll_for(int gk = 0; gk < K / FAKE_GROUP_SIZE; gk++) {
#    if !DOWN_SPLIT
            int scale_offset = (gk * FAKE_GROUP_SIZE / DOWN_GROUP_SIZE) * N;
            half s0 = S[scale_offset];
            half s1 = S[scale_offset + 1];
#if HAS_ZP
            int zp_offset = (gk * FAKE_GROUP_SIZE / DOWN_GROUP_SIZE) * N;
            half z0 = (half)FUNC_CALL(moe_zp8)(Z[zp_offset], zp_signed);
            half z1 = (half)FUNC_CALL(moe_zp8)(Z[zp_offset + 1], zp_signed);
#endif
#    endif

#    if ELEMS_PER_LANE == 4 && DOWN_SPLIT
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar4 b = intel_sub_group_block_read_uc4((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar4 b2 = intel_sub_group_block_read_uc4((const __global uchar*)B + K + gk * FAKE_GROUP_SIZE);
            MOE_SPLIT_LOAD(DOWN_GROUP_SIZE, MOE_SPLIT_LOAD_ZP8)
            MOE_SPLIT_U8_TERM(0, a.s0, b.s0, b2.s0)
            MOE_SPLIT_U8_TERM(1, a.s1, b.s1, b2.s1)
            MOE_SPLIT_U8_TERM(2, a.s2, b.s2, b2.s2)
            MOE_SPLIT_U8_TERM(3, a.s3, b.s3, b2.s3)
#    elif ELEMS_PER_LANE == 4
            float2 sum0;
            float2 sum1;
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar4 b = intel_sub_group_block_read_uc4((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar4 b2 = intel_sub_group_block_read_uc4((const __global uchar*)B + K + gk * FAKE_GROUP_SIZE);

            sum0.s0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b.s0)), 0.0f);
            sum0.s1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b.s1)), 0.0f);
            sum0.s0 = fma((float)a.s2, (float)(DEQUANT_8BIT(b.s2)), sum0.s0);
            sum0.s1 = fma((float)a.s3, (float)(DEQUANT_8BIT(b.s3)), sum0.s1);

            sum1.s0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b2.s0)), 0.0f);
            sum1.s1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b2.s1)), 0.0f);
            sum1.s0 = fma((float)a.s2, (float)(DEQUANT_8BIT(b2.s2)), sum1.s0);
            sum1.s1 = fma((float)a.s3, (float)(DEQUANT_8BIT(b2.s3)), sum1.s1);

#if HAS_ZP
            sum_all0 += (sum0[0] + sum0[1] - xg_sum[gk] * z0) * s0;
            sum_all1 += (sum1[0] + sum1[1] - xg_sum[gk] * z1) * s1;
#else
            sum_all0 += (sum0[0] + sum0[1]) * s0;
            sum_all1 += (sum1[0] + sum1[1]) * s1;
#endif
#    elif ELEMS_PER_LANE == 2 && DOWN_SPLIT
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar2 b = intel_sub_group_block_read_uc2((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar2 b2 = intel_sub_group_block_read_uc2((const __global uchar*)B + K + gk * FAKE_GROUP_SIZE);
            MOE_SPLIT_LOAD(DOWN_GROUP_SIZE, MOE_SPLIT_LOAD_ZP8)
            MOE_SPLIT_U8_TERM(0, a.s0, b.s0, b2.s0)
            MOE_SPLIT_U8_TERM(1, a.s1, b.s1, b2.s1)
#    elif ELEMS_PER_LANE == 2
            // Each lane reads 2 K-elements (8-bit weights, 1 byte each).
            float sum0;
            float sum1;
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar2 b = intel_sub_group_block_read_uc2((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar2 b2 = intel_sub_group_block_read_uc2((const __global uchar*)B + K + gk * FAKE_GROUP_SIZE);

            sum0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b.s0)), 0.0f);
            sum0 = fma((float)a.s1, (float)(DEQUANT_8BIT(b.s1)), sum0);

            sum1 = fma((float)a.s0, (float)(DEQUANT_8BIT(b2.s0)), 0.0f);
            sum1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b2.s1)), sum1);

#if HAS_ZP
            sum_all0 += (sum0 - xg_sum[gk] * z0) * s0;
            sum_all1 += (sum1 - xg_sum[gk] * z1) * s1;
#else
            sum_all0 += sum0 * s0;
            sum_all1 += sum1 * s1;
#endif
#    else
            float4 sum0;
            float4 sum1;
            half8 a = as_half8(_sub_group_block_read_slm_us8((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            uchar8 b = intel_sub_group_block_read_uc8((const __global uchar*)B + gk * FAKE_GROUP_SIZE);
            uchar8 b2 = intel_sub_group_block_read_uc8((const __global uchar*)(B + K + gk * FAKE_GROUP_SIZE));

            sum0.s0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b.s0)), 0.0f);
            sum0.s1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b.s1)), 0.0f);
            sum0.s2 = fma((float)a.s2, (float)(DEQUANT_8BIT(b.s2)), 0.0f);
            sum0.s3 = fma((float)a.s3, (float)(DEQUANT_8BIT(b.s3)), 0.0f);

            sum0.s0 = fma((float)a.s4, (float)(DEQUANT_8BIT(b.s4)), sum0.s0);
            sum0.s1 = fma((float)a.s5, (float)(DEQUANT_8BIT(b.s5)), sum0.s1);
            sum0.s2 = fma((float)a.s6, (float)(DEQUANT_8BIT(b.s6)), sum0.s2);
            sum0.s3 = fma((float)a.s7, (float)(DEQUANT_8BIT(b.s7)), sum0.s3);

            sum1.s0 = fma((float)a.s0, (float)(DEQUANT_8BIT(b2.s0)), 0.0f);
            sum1.s1 = fma((float)a.s1, (float)(DEQUANT_8BIT(b2.s1)), 0.0f);
            sum1.s2 = fma((float)a.s2, (float)(DEQUANT_8BIT(b2.s2)), 0.0f);
            sum1.s3 = fma((float)a.s3, (float)(DEQUANT_8BIT(b2.s3)), 0.0f);

            sum1.s0 = fma((float)a.s4, (float)(DEQUANT_8BIT(b2.s4)), sum1.s0);
            sum1.s1 = fma((float)a.s5, (float)(DEQUANT_8BIT(b2.s5)), sum1.s1);
            sum1.s2 = fma((float)a.s6, (float)(DEQUANT_8BIT(b2.s6)), sum1.s2);
            sum1.s3 = fma((float)a.s7, (float)(DEQUANT_8BIT(b2.s7)), sum1.s3);

#if HAS_ZP
            sum_all0 += (sum0[0] + sum0[1] + sum0[2] + sum0[3] - xg_sum[gk] * z0) * s0;
            sum_all1 += (sum1[0] + sum1[1] + sum1[2] + sum1[3] - xg_sum[gk] * z1) * s1;
#else
            sum_all0 += (sum0[0] + sum0[1] + sum0[2] + sum0[3]) * s0;
            sum_all1 += (sum1[0] + sum1[1] + sum1[2] + sum1[3]) * s1;
#endif
#    endif
        }
        sum_all0 = sub_group_reduce_add(sum_all0);
        sum_all1 = sub_group_reduce_add(sum_all1);
        if (id_local == 0) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
            y[n] = (half)((sum_all0 + (float)down_bias[n]) * (float)routing_weight_val);
            y[n + 1] = (half)((sum_all1 + (float)down_bias[n + 1]) * (float)routing_weight_val);
#else
            y[n] = sum_all0 * routing_weight_val;
            y[n + 1] = sum_all1 * routing_weight_val;
#endif
        }
    }
}

inline void FUNC(down_gemv_n2x_f16)(const __global half* weight,
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
                             const __global half* down_bias,
#endif
                             MOE_DTYPE routing_weight_val, __global half* y, int N, int K, half* x2) {
    int id_local = get_sub_group_local_id();
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    int n_start = ((int)get_group_id(0) * SUBGROUP_NUM + (int)get_local_id(2)) * N_BLOCK;
#else
    int n_start = get_global_id(2) * N_BLOCK;
#endif
    int n_end = n_start + N_BLOCK;

    unroll_for(int n = n_start; n < n_end; n += 2) {
        const __global half* B = weight + (size_t)n * (size_t)K;
        float sum_all0 = 0;
        float sum_all1 = 0;
        unroll_for(int gk = 0; gk < K / FAKE_GROUP_SIZE; gk++) {

#    if ELEMS_PER_LANE == 4
            half2 sum0;
            half2 sum1;
            half4 a = as_half4(_sub_group_block_read_slm_us4((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            half4 b = as_half4(intel_sub_group_block_read_us4((const __global ushort*)B + gk * FAKE_GROUP_SIZE));
            half4 b2 = as_half4(intel_sub_group_block_read_us4((const __global ushort*)B + K + gk * FAKE_GROUP_SIZE));

            sum0.s0 = fma(a.s0, b.s0, 0);
            sum0.s1 = fma(a.s1, b.s1, 0);
            sum0.s0 = fma(a.s2, b.s2, sum0.s0);
            sum0.s1 = fma(a.s3, b.s3, sum0.s1);

            sum1.s0 = fma(a.s0, b2.s0, 0);
            sum1.s1 = fma(a.s1, b2.s1, 0);
            sum1.s0 = fma(a.s2, b2.s2, sum1.s0);
            sum1.s1 = fma(a.s3, b2.s3, sum1.s1);

            sum_all0 += sum0[0] + sum0[1];
            sum_all1 += sum1[0] + sum1[1];
#    elif ELEMS_PER_LANE == 2
            // Each lane reads 2 fp16 elements.
            half sum0;
            half sum1;
            half2 a = as_half2(_sub_group_block_read_slm_us2((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            half2 b = as_half2(intel_sub_group_block_read_us2((const __global ushort*)B + gk * FAKE_GROUP_SIZE));
            half2 b2 = as_half2(intel_sub_group_block_read_us2((const __global ushort*)B + K + gk * FAKE_GROUP_SIZE));

            sum0 = fma(a.s0, b.s0, (half)0);
            sum0 = fma(a.s1, b.s1, sum0);

            sum1 = fma(a.s0, b2.s0, (half)0);
            sum1 = fma(a.s1, b2.s1, sum1);

            sum_all0 += sum0;
            sum_all1 += sum1;
#    else
            half4 sum0;
            half4 sum1;
            half8 a = as_half8(_sub_group_block_read_slm_us8((const __local ushort*)x2 + gk * FAKE_GROUP_SIZE));
            half8 b = as_half8(intel_sub_group_block_read_us8((const __global ushort*)B + gk * FAKE_GROUP_SIZE));
            half8 b2 = as_half8(intel_sub_group_block_read_us8((const __global ushort*)B + K + gk * FAKE_GROUP_SIZE));

            sum0.s0 = fma(a.s0, b.s0, 0);
            sum0.s1 = fma(a.s1, b.s1, 0);
            sum0.s2 = fma(a.s2, b.s2, 0);
            sum0.s3 = fma(a.s3, b.s3, 0);

            sum0.s0 = fma(a.s4, b.s4, sum0.s0);
            sum0.s1 = fma(a.s5, b.s5, sum0.s1);
            sum0.s2 = fma(a.s6, b.s6, sum0.s2);
            sum0.s3 = fma(a.s7, b.s7, sum0.s3);

            sum1.s0 = fma(a.s0, b2.s0, 0);
            sum1.s1 = fma(a.s1, b2.s1, 0);
            sum1.s2 = fma(a.s2, b2.s2, 0);
            sum1.s3 = fma(a.s3, b2.s3, 0);

            sum1.s0 = fma(a.s4, b2.s4, sum1.s0);
            sum1.s1 = fma(a.s5, b2.s5, sum1.s1);
            sum1.s2 = fma(a.s6, b2.s6, sum1.s2);
            sum1.s3 = fma(a.s7, b2.s7, sum1.s3);

            sum_all0 += sum0[0] + sum0[1] + sum0[2] + sum0[3];
            sum_all1 += sum1[0] + sum1[1] + sum1[2] + sum1[3];
#    endif
        }
        sum_all0 = sub_group_reduce_add(sum_all0);
        sum_all1 = sub_group_reduce_add(sum_all1);
        if (id_local == 0) {
#if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
            y[n] = (half)((sum_all0 + (float)down_bias[n]) * (float)routing_weight_val);
            y[n + 1] = (half)((sum_all1 + (float)down_bias[n + 1]) * (float)routing_weight_val);
#else
            y[n] = sum_all0 * routing_weight_val;
            y[n + 1] = sum_all1 * routing_weight_val;
#endif
        }
    }
}

#define MOE_DN_WGN_ROWS (SUBGROUP_NUM * N_BLOCK)
#define MOE_DN_G_TOTAL  (INTERMEDIATE_SIZE / DOWN_GROUP_SIZE)

__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE))) KERNEL(mlp_down)(const __global int* expert_list,
                                                                           const __global MOE_WEI_DT* down_weight_addr,
                                                                           const __global MOE_SCALE_DT* down_scale_addr,
                                                                           const __global MOE_ZP_DT* down_zp_addr,
#    if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
                                                                           const __global half* down_bias_addr,  // [EXPERT_NUM, HIDDEN_SIZE]
#    endif
#    if SHARED_EXPERT_ENABLE
                                                                           const __global MOE_WEI_DT* shared_down_weight,
                                                                           const __global MOE_SCALE_DT* shared_down_scale,
                                                                           const __global MOE_ZP_DT* shared_down_zp,
#    endif
                                                                           const __global MOE_DTYPE* x,          // [token_num * EXPERTS_PER_TOKEN, INTERMEDIATE_SIZE]
                                                                           const __global MOE_DTYPE* routing_weights,  // [token_num * MAX_TOPK] compact buffer from MoERouterFused
#    if SHARED_EXPERT_ENABLE
                                                                           const __global MOE_DTYPE* shared_gate_in,   // [token_num] separate shared expert gate values
#    endif
                                                                           __global MOE_DTYPE* y) {              // [token_num * EXPERTS_PER_TOKEN, HIDDEN_SIZE]
    // global: [token_num * MOE_GRID_SLOTS, SUBGROUP_SIZE, N / N_BLOCK], local: [1, SUBGROUP_SIZE, SUBGROUP_NUM]; the grid
    // slots map to the expert slots as in mlp_gate_up
    int token_idx, grid_slot, wg_block;
    FUNC_CALL(moe_grid_map)(&token_idx, &grid_slot, &wg_block);
    const int sub_id = wg_block * (int)get_local_size(2) + (int)get_local_id(2);  // get_global_id(2) of the unmapped grid
    int expert_slot = min(grid_slot, EXPERTS_PER_TOKEN - 1);
    int flat_id = token_idx * EXPERTS_PER_TOKEN + expert_slot;
    x += (size_t)flat_id * INTERMEDIATE_SIZE;
    y += (size_t)flat_id * HIDDEN_SIZE;

#    if SHARED_EXPERT_ENABLE
    bool is_shared = (expert_slot == MAX_TOPK);
#    else
    bool is_shared = false;
#    endif
    const int shared_part = grid_slot - expert_slot;  // 0 .. MOE_SHARED_SPLIT - 1 of the shared expert, else 0

    const size_t expert_wei_size = MOE_EXPERT_WEI_ELEMS(DOWN_WEIGHT_DT);
    const size_t expert_scale_size = MOE_WEI_PROD / DOWN_GROUP_SIZE;  // f16 scale, dtype-independent
    const size_t down_zp_stride = MOE_EXPERT_ZP_BYTES(DOWN_ZP_INT4, DOWN_GROUP_SIZE);
    int expert_id = 0;

    // down, [INTERMEDIATE_SIZE, HIDDEN_SIZE]
    __global MOE_WEI_DT* weight;
    __global MOE_SCALE_DT* scales;
    __global MOE_ZP_DT* zps;

    if (!is_shared) {
        expert_id = expert_list[token_idx * MAX_TOPK + expert_slot];
        // down, [INTERMEDIATE_SIZE, HIDDEN_SIZE]
        weight = (__global MOE_WEI_DT*)(down_weight_addr + (size_t)expert_id * expert_wei_size);
        scales = (__global MOE_SCALE_DT*)(down_scale_addr + (size_t)expert_id * expert_scale_size);
        zps = (__global MOE_ZP_DT*)(down_zp_addr + (size_t)expert_id * down_zp_stride);
    }
#    if SHARED_EXPERT_ENABLE
    else {
        weight = (__global MOE_WEI_DT*)shared_down_weight;
        scales = (__global MOE_SCALE_DT*)shared_down_scale;
        zps = (__global MOE_ZP_DT*)shared_down_zp;
    }
#    endif

#    if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    const __global half* down_bias = down_bias_addr + (size_t)expert_id * (size_t)HIDDEN_SIZE;
#    endif

    // Compute the routing weight for this (token, expert) work item.
    // routing_weights is compact [token_num * MAX_TOPK]; shared expert gate is separate.
#    if SHARED_EXPERT_ENABLE
    MOE_DTYPE routing_weight_val = is_shared ? shared_gate_in[token_idx] : routing_weights[token_idx * MAX_TOPK + expert_slot];
#    else
    MOE_DTYPE routing_weight_val = routing_weights[token_idx * MAX_TOPK + expert_slot];
#    endif

#    if FAST_SIMD32_DOWN_U4
    const uint lid = get_sub_group_local_id();
    const uint sg_n = sub_group_broadcast((uint)get_local_id(2), 0);
    const uint local_tid = sg_n * (uint)SUBGROUP_SIZE + lid;
    const uint lws_total = (uint)(SUBGROUP_NUM * SUBGROUP_SIZE);
    const uint n_wg_base = (uint)wg_block * (uint)MOE_DN_WGN_ROWS;
    const uint sg_row_base = sg_n * (uint)N_BLOCK;
    const uint n_start = n_wg_base + sg_row_base;

#        if HAS_ZP
    __local uint slm_sz[MOE_DN_WGN_ROWS * MOE_DN_G_TOTAL] __attribute__((aligned(16)));
    __attribute__((opencl_unroll_hint(4)))
    for (uint idx = local_tid; idx < (uint)(MOE_DN_WGN_ROWS * MOE_DN_G_TOTAL); idx += lws_total) {
        const uint g = idx / (uint)MOE_DN_WGN_ROWS;
        const uint r_wg = idx % (uint)MOE_DN_WGN_ROWS;
        const uint n_col = n_wg_base + r_wg;
        const size_t gs_idx = (size_t)g * (size_t)HIDDEN_SIZE + (size_t)n_col;
        const half s_h = scales[gs_idx];
        const float z_f = FUNC_CALL(moe_load_zp_elem)(zps, gs_idx, DOWN_ZP_INT4 != 0, DOWN_ZP_SIGNED != 0);
        const half bias_h = (half)((16.0f + MOE_SIGN_OFFSET + z_f) * 0.015625f);
        slm_sz[r_wg * (uint)MOE_DN_G_TOTAL + g] = as_uint((half2)(s_h, bias_h));
    }
#        else
    // Symmetric quantization (HAS_ZP == 0): store f16 scale only (50% less SLM, 50% smaller vload4).
    __local half slm_s[MOE_DN_WGN_ROWS * MOE_DN_G_TOTAL] __attribute__((aligned(16)));
#            if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP && (MOE_DN_WGN_ROWS % 2 == 0)
    __attribute__((opencl_unroll_hint(4)))
    for (uint idx = local_tid; idx < (uint)((MOE_DN_WGN_ROWS / 2) * MOE_DN_G_TOTAL); idx += lws_total) {
        const uint g = idx / (uint)(MOE_DN_WGN_ROWS / 2);
        const uint r_pair = idx % (uint)(MOE_DN_WGN_ROWS / 2);
        const size_t gs_idx = (size_t)g * (size_t)HIDDEN_SIZE + (size_t)(n_wg_base + 2u * r_pair);
        const half2 s01 = as_half2(((const __global uint*)scales)[gs_idx >> 1]);
        slm_s[(2u * r_pair) * (uint)MOE_DN_G_TOTAL + g] = s01.s0;
        slm_s[(2u * r_pair + 1u) * (uint)MOE_DN_G_TOTAL + g] = s01.s1;
    }
#            else
    __attribute__((opencl_unroll_hint(4)))
    for (uint idx = local_tid; idx < (uint)(MOE_DN_WGN_ROWS * MOE_DN_G_TOTAL); idx += lws_total) {
        const uint g = idx / (uint)MOE_DN_WGN_ROWS;
        const uint r_wg = idx % (uint)MOE_DN_WGN_ROWS;
        const uint n_col = n_wg_base + r_wg;
        const size_t gs_idx = (size_t)g * (size_t)HIDDEN_SIZE + (size_t)n_col;
        slm_s[r_wg * (uint)MOE_DN_G_TOTAL + g] = scales[gs_idx];
    }
#            endif
#        endif
    barrier(CLK_LOCAL_MEM_FENCE);

    const size_t row_bytes = (size_t)(INTERMEDIATE_SIZE / 2);
    const __global uchar* wei_row[N_BLOCK];
    float acc[N_BLOCK];
    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
        wei_row[r] = weight + (size_t)(n_start + r) * row_bytes;
        acc[r] = 0.0f;
    }

#        if DOWN_GROUP_SIZE == 64
    const bool lid_hi16 = (lid >= 16u);
#        elif DOWN_GROUP_SIZE == 32
    const uint qtr = lid >> 3;
#        endif

#        if HAS_ZP
#            if DOWN_GROUP_SIZE == 128
#                define MOE_DN_LOAD_SLM_SZ(kb)                                                     \
                    uint4 sz4[N_BLOCK];                                                            \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                              \
                        const uint slm_off = (sg_row_base + r) * (uint)MOE_DN_G_TOTAL + ((kb) >> 7); \
                        sz4[r] = vload4(0, slm_sz + slm_off);                                      \
                    }
#                define MOE_DN_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_DN_COMPUTE_G(k_blk, k_lane)
#                define MOE_DN_GET_SZ_U32(sz_u32, kb, c, r)                                        \
                    const uint sz_u32 = ((c) == 0u) ? sz4[r].s0                                    \
                                                    : (((c) == 1u) ? sz4[r].s1                     \
                                                                   : (((c) == 2u) ? sz4[r].s2 : sz4[r].s3));
#            elif DOWN_GROUP_SIZE == 64
#                define MOE_DN_LOAD_SLM_SZ(kb)                                                     \
                    uint4 sz4[N_BLOCK];                                                            \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                              \
                        const uint slm_off = (sg_row_base + r) * (uint)MOE_DN_G_TOTAL + ((kb) >> 6); \
                        sz4[r] = vload4(0, slm_sz + slm_off);                                      \
                    }
#                define MOE_DN_RELOAD_SLM_SZ_MID(kb, c)                                            \
                    if ((c) == 2u) {                                                               \
                        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                          \
                            const uint slm_off = (sg_row_base + r) * (uint)MOE_DN_G_TOTAL + ((kb) >> 6); \
                            sz4[r] = vload4(1, slm_sz + slm_off);                                  \
                        }                                                                          \
                    }
#                define MOE_DN_COMPUTE_G(k_blk, k_lane)
#                define MOE_DN_GET_SZ_U32(sz_u32, kb, c, r)                                        \
                    const uint sz_u32 = (((c) & 1u) == 0u) ? (lid_hi16 ? sz4[r].s1 : sz4[r].s0)    \
                                                           : (lid_hi16 ? sz4[r].s3 : sz4[r].s2);
#            elif DOWN_GROUP_SIZE == 32
#                define MOE_DN_LOAD_SLM_SZ(kb)
#                define MOE_DN_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_DN_COMPUTE_G(k_blk, k_lane)
#                define MOE_DN_GET_SZ_U32(sz_u32, kb, c, r)                                        \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + ((kb) >> 5); \
                    const uint4 sz32 = vload4((c), slm_sz + slm_off);                              \
                    const uint sz_u32 = (qtr < 2u) ? ((qtr == 0u) ? sz32.s0 : sz32.s1)             \
                                                   : ((qtr == 2u) ? sz32.s2 : sz32.s3);
#            else
#                define MOE_DN_LOAD_SLM_SZ(kb)
#                define MOE_DN_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_DN_COMPUTE_G(k_blk, k_lane)                                            \
                    const uint g = ((DOWN_GROUP_SIZE % 128) == 0) ? ((k_blk) / (uint)DOWN_GROUP_SIZE) \
                                                                  : ((k_lane) / (uint)DOWN_GROUP_SIZE);
#                define MOE_DN_GET_SZ_U32(sz_u32, kb, c, r)                                        \
                    const uint sz_u32 = slm_sz[(sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + g];
#            endif

#            if DOWN_GROUP_SIZE == 64
#                define MOE_DN_COMPUTE_G_128(k_blk, k_lane)
#                define MOE_DN_GET_SZ_U32_128(sz_u32, k_blk, r)                                    \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + ((k_blk) >> 6); \
                    const uint2 sz2 = vload2(0, slm_sz + slm_off);                                 \
                    const uint sz_u32 = lid_hi16 ? sz2.s1 : sz2.s0;
#            elif DOWN_GROUP_SIZE == 32
#                define MOE_DN_COMPUTE_G_128(k_blk, k_lane)
#                define MOE_DN_GET_SZ_U32_128(sz_u32, k_blk, r)                                    \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + ((k_blk) >> 5); \
                    const uint4 sz32 = vload4(0, slm_sz + slm_off);                                \
                    const uint sz_u32 = (qtr < 2u) ? ((qtr == 0u) ? sz32.s0 : sz32.s1)             \
                                                   : ((qtr == 2u) ? sz32.s2 : sz32.s3);
#            else
#                define MOE_DN_COMPUTE_G_128(k_blk, k_lane)                                        \
                    const uint g = ((DOWN_GROUP_SIZE % 128) == 0) ? ((k_blk) / (uint)DOWN_GROUP_SIZE) \
                                                                  : ((k_lane) / (uint)DOWN_GROUP_SIZE);
#                define MOE_DN_GET_SZ_U32_128(sz_u32, k_blk, r)                                    \
                    const uint sz_u32 = slm_sz[(sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + g];
#            endif

#            define MOE_DN_DOT_512(kb, c, r, w16_v, xh_v)                                          \
                {                                                                                  \
                    MOE_DN_GET_SZ_U32(sz_u32, kb, c, r)                                            \
                    const half2 sz_h2 = as_half2(sz_u32);                                          \
                    acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(w16_v, xh_v, sz_h2.s1, (float)sz_h2.s0, acc[r]); \
                }
#            define MOE_DN_DOT_128(k128, r, w16_v, xh_v)                                           \
                {                                                                                  \
                    MOE_DN_GET_SZ_U32_128(sz_u32, k128, r)                                         \
                    const half2 sz_h2 = as_half2(sz_u32);                                          \
                    acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(w16_v, xh_v, sz_h2.s1, (float)sz_h2.s0, acc[r]); \
                }
#            define MOE_DN_DOT_TAIL64(slm_idx_v, r, w16_v, xh_v)                                   \
                {                                                                                  \
                    const half2 sz_h2 = as_half2(slm_sz[slm_idx_v]);                               \
                    acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(w16_v, xh_v, sz_h2.s1, (float)sz_h2.s0, acc[r]); \
                }
#        else
#            if DOWN_GROUP_SIZE == 128
#                define MOE_DN_LOAD_SLM_SZ(kb)                                                     \
                    half4 s4[N_BLOCK];                                                             \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                              \
                        const uint slm_off = (sg_row_base + r) * (uint)MOE_DN_G_TOTAL + ((kb) >> 7); \
                        s4[r] = vload4(0, slm_s + slm_off);                                        \
                    }
#                define MOE_DN_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_DN_COMPUTE_G(k_blk, k_lane)
#                define MOE_DN_GET_S_H(s_h, kb, c, r)                                              \
                    const half s_h = ((c) == 0u) ? s4[r].s0                                        \
                                                 : (((c) == 1u) ? s4[r].s1                         \
                                                                : (((c) == 2u) ? s4[r].s2 : s4[r].s3));
#            elif DOWN_GROUP_SIZE == 64
#                define MOE_DN_LOAD_SLM_SZ(kb)                                                     \
                    half4 s4[N_BLOCK];                                                             \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                              \
                        const uint slm_off = (sg_row_base + r) * (uint)MOE_DN_G_TOTAL + ((kb) >> 6); \
                        s4[r] = vload4(0, slm_s + slm_off);                                        \
                    }
#                define MOE_DN_RELOAD_SLM_SZ_MID(kb, c)                                            \
                    if ((c) == 2u) {                                                               \
                        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                          \
                            const uint slm_off = (sg_row_base + r) * (uint)MOE_DN_G_TOTAL + ((kb) >> 6); \
                            s4[r] = vload4(1, slm_s + slm_off);                                    \
                        }                                                                          \
                    }
#                define MOE_DN_COMPUTE_G(k_blk, k_lane)
#                define MOE_DN_GET_S_H(s_h, kb, c, r)                                              \
                    const half s_h = (((c) & 1u) == 0u) ? (lid_hi16 ? s4[r].s1 : s4[r].s0)         \
                                                        : (lid_hi16 ? s4[r].s3 : s4[r].s2);
#            elif DOWN_GROUP_SIZE == 32
#                define MOE_DN_LOAD_SLM_SZ(kb)
#                define MOE_DN_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_DN_COMPUTE_G(k_blk, k_lane)
#                define MOE_DN_GET_S_H(s_h, kb, c, r)                                              \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + ((kb) >> 5); \
                    const half4 s32 = vload4((c), slm_s + slm_off);                                \
                    const half s_h = (qtr < 2u) ? ((qtr == 0u) ? s32.s0 : s32.s1)                  \
                                                : ((qtr == 2u) ? s32.s2 : s32.s3);
#            else
#                define MOE_DN_LOAD_SLM_SZ(kb)
#                define MOE_DN_RELOAD_SLM_SZ_MID(kb, c)
#                define MOE_DN_COMPUTE_G(k_blk, k_lane)                                            \
                    const uint g = ((DOWN_GROUP_SIZE % 128) == 0) ? ((k_blk) / (uint)DOWN_GROUP_SIZE) \
                                                                  : ((k_lane) / (uint)DOWN_GROUP_SIZE);
#                define MOE_DN_GET_S_H(s_h, kb, c, r)                                              \
                    const half s_h = slm_s[(sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + g];
#            endif

#            if DOWN_GROUP_SIZE == 64
#                define MOE_DN_COMPUTE_G_128(k_blk, k_lane)
#                define MOE_DN_GET_S_H_128(s_h, k_blk, r)                                          \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + ((k_blk) >> 6); \
                    const half2 s2 = vload2(0, slm_s + slm_off);                                   \
                    const half s_h = lid_hi16 ? s2.s1 : s2.s0;
#            elif DOWN_GROUP_SIZE == 32
#                define MOE_DN_COMPUTE_G_128(k_blk, k_lane)
#                define MOE_DN_GET_S_H_128(s_h, k_blk, r)                                          \
                    const uint slm_off = (sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + ((k_blk) >> 5); \
                    const half4 s32 = vload4(0, slm_s + slm_off);                                  \
                    const half s_h = (qtr < 2u) ? ((qtr == 0u) ? s32.s0 : s32.s1)                  \
                                                : ((qtr == 2u) ? s32.s2 : s32.s3);
#            else
#                define MOE_DN_COMPUTE_G_128(k_blk, k_lane)                                        \
                    const uint g = ((DOWN_GROUP_SIZE % 128) == 0) ? ((k_blk) / (uint)DOWN_GROUP_SIZE) \
                                                                  : ((k_lane) / (uint)DOWN_GROUP_SIZE);
#                define MOE_DN_GET_S_H_128(s_h, k_blk, r)                                          \
                    const half s_h = slm_s[(sg_row_base + (r)) * (uint)MOE_DN_G_TOTAL + g];
#            endif

#            define MOE_DN_DOT_512(kb, c, r, w16_v, xh_v)                                          \
                {                                                                                  \
                    MOE_DN_GET_S_H(s_h, kb, c, r)                                                  \
                    acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(w16_v, xh_v, MOE_SYM_BIAS_H, (float)s_h, acc[r]); \
                }
#            define MOE_DN_DOT_128(k128, r, w16_v, xh_v)                                           \
                {                                                                                  \
                    MOE_DN_GET_S_H_128(s_h, k128, r)                                               \
                    acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(w16_v, xh_v, MOE_SYM_BIAS_H, (float)s_h, acc[r]); \
                }
#            define MOE_DN_DOT_TAIL64(slm_idx_v, r, w16_v, xh_v)                                   \
                {                                                                                  \
                    const half s_h = slm_s[slm_idx_v];                                             \
                    acc[r] = FUNC_CALL(moe_dot4_4bit_simd32_hf)(w16_v, xh_v, MOE_SYM_BIAS_H, (float)s_h, acc[r]); \
                }
#        endif

#        if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
#            define MOE_DN_LOAD_XH(xh_var, k_blk_val, k_lane_val)                                   \
                (void)(k_lane_val);                                                                 \
                const half4 xh_var = as_half4(((const __global ulong*)(x + (k_blk_val)))[lid]);
#        else
#            define MOE_DN_LOAD_XH(xh_var, k_blk_val, k_lane_val)                                   \
                (void)(k_blk_val);                                                                  \
                const half4 xh_var = vload4(0, x + (k_lane_val));
#        endif

#        define MOE_DN_U4_512_STEP(dwv_arr, k_base)                                                                 \
            {                                                                                                       \
                const uint _kb = (uint)(k_base);                                                                    \
                MOE_DN_LOAD_SLM_SZ(_kb)                                                                             \
                unroll_for (uint c = 0; c < 4u; ++c) {                                                              \
                    MOE_DN_RELOAD_SLM_SZ_MID(_kb, c)                                                                \
                    const uint k_blk = _kb + c * 128u;                                                              \
                    const uint k_lane = k_blk + lid * 4u;                                                           \
                    MOE_DN_LOAD_XH(xh, k_blk, k_lane)                                                               \
                    MOE_DN_COMPUTE_G(k_blk, k_lane)                                                                 \
                    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                                               \
                        const ushort w16 = (c == 0u) ? (dwv_arr)[r].s0                                              \
                                                     : ((c == 1u) ? (dwv_arr)[r].s1                                 \
                                                                  : ((c == 2u) ? (dwv_arr)[r].s2 : (dwv_arr)[r].s3)); \
                        MOE_DN_DOT_512(_kb, c, r, w16, xh)                                                          \
                    }                                                                                               \
                }                                                                                                   \
            }

#        define MOE_DN_U4_128_STEP(dw16_arr, k_blk_expr)                                                            \
            {                                                                                                       \
                const uint _k128 = (uint)(k_blk_expr);                                                              \
                const uint k_lane = _k128 + lid * 4u;                                                               \
                MOE_DN_LOAD_XH(xh, _k128, k_lane)                                                                   \
                MOE_DN_COMPUTE_G_128(_k128, k_lane)                                                                 \
                unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {                                                   \
                    MOE_DN_DOT_128(_k128, r, (dw16_arr)[r], xh)                                                     \
                }                                                                                                   \
            }

    uint k = 0u;
#        if INTERMEDIATE_SIZE >= 1024
    __attribute__((opencl_unroll_hint(1)))
    for (; k + 1024u <= (uint)INTERMEDIATE_SIZE; k += 1024u) {
        ushort4 dw0[N_BLOCK];
        ushort4 dw1[N_BLOCK];
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            dw0[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            dw1[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + ((k + 512u) >> 1)));
        }
        MOE_DN_U4_512_STEP(dw0, k)
        MOE_DN_U4_512_STEP(dw1, k + 512u)
    }
#        endif

#        define MOE_DN_REM1024 (INTERMEDIATE_SIZE % 1024)
#        if MOE_DN_REM1024 == 704
    {
        ushort4 dw512[N_BLOCK];
        ushort dw128[N_BLOCK];
        ushort dw64[N_BLOCK];
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            dw512[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            dw128[r] = intel_sub_group_block_read_us((const __global ushort*)(wei_row[r] + ((k + 512u) >> 1)));
        }
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            dw64[r] = (lid < 16u) ? ((const __global ushort*)(wei_row[r] + ((k + 640u) >> 1)))[lid] : (ushort)0u;
        }
        MOE_DN_U4_512_STEP(dw512, k)
        MOE_DN_U4_128_STEP(dw128, k + 512u)
        if (lid < 16u) {
            const uint k_lane = (k + 640u) + lid * 4u;
            MOE_DN_LOAD_XH(xh, k + 640u, k_lane)
            const uint g = k_lane / (uint)DOWN_GROUP_SIZE;
            unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
                const uint slm_idx = (sg_row_base + r) * (uint)MOE_DN_G_TOTAL + g;
                MOE_DN_DOT_TAIL64(slm_idx, r, dw64[r], xh)
            }
        }
        k += 704u;
    }
#            define MOE_DN_TAIL 0
#        elif MOE_DN_REM1024 >= 768
    {
        ushort4 dw0[N_BLOCK];
        ushort2 dw2[N_BLOCK];
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            dw0[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            dw2[r] = intel_sub_group_block_read_us2((const __global ushort*)(wei_row[r] + ((k + 512u) >> 1)));
        }
        MOE_DN_U4_512_STEP(dw0, k)
        {
            ushort dw_lo[N_BLOCK];
            unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
                dw_lo[r] = dw2[r].s0;
            }
            MOE_DN_U4_128_STEP(dw_lo, k + 512u)
        }
        {
            ushort dw_hi[N_BLOCK];
            unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
                dw_hi[r] = dw2[r].s1;
            }
            MOE_DN_U4_128_STEP(dw_hi, k + 640u)
        }
        k += 768u;
    }
#            define MOE_DN_TAIL (MOE_DN_REM1024 - 768)
#        elif MOE_DN_REM1024 >= 512
    {
        ushort4 dwv[N_BLOCK];
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            dwv[r] = intel_sub_group_block_read_us4((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        MOE_DN_U4_512_STEP(dwv, k)
        k += 512u;
    }
#            define MOE_DN_TAIL (MOE_DN_REM1024 - 512)
#        else
#            define MOE_DN_TAIL MOE_DN_REM1024
#        endif

#        if MOE_DN_TAIL >= 128
    __attribute__((opencl_unroll_hint(1)))
    for (; k + 128u <= (uint)INTERMEDIATE_SIZE; k += 128u) {
        ushort dw16[N_BLOCK];
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            dw16[r] = intel_sub_group_block_read_us((const __global ushort*)(wei_row[r] + (k >> 1)));
        }
        MOE_DN_U4_128_STEP(dw16, k)
    }
#        endif

#        if (MOE_DN_TAIL % 128) >= 64
    if (lid < 16u) {
        const uint k_lane = k + lid * 4u;
        MOE_DN_LOAD_XH(xh, k, k_lane)
        const uint g = k_lane / (uint)DOWN_GROUP_SIZE;
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            const ushort w16 = ((const __global ushort*)(wei_row[r] + (k >> 1)))[lid];
            const uint slm_idx = (sg_row_base + r) * (uint)MOE_DN_G_TOTAL + g;
            MOE_DN_DOT_TAIL64(slm_idx, r, w16, xh)
        }
    }
#        endif

#        undef MOE_DN_TAIL
#        undef MOE_DN_REM1024

#        undef MOE_DN_LOAD_XH
#        undef MOE_DN_U4_128_STEP
#        undef MOE_DN_U4_512_STEP
#        undef MOE_DN_DOT_TAIL64
#        undef MOE_DN_DOT_128
#        undef MOE_DN_DOT_512
#        ifdef MOE_DN_GET_SZ_U32_128
#            undef MOE_DN_GET_SZ_U32_128
#        endif
#        ifdef MOE_DN_GET_S_H_128
#            undef MOE_DN_GET_S_H_128
#        endif
#        undef MOE_DN_COMPUTE_G_128
#        ifdef MOE_DN_GET_SZ_U32
#            undef MOE_DN_GET_SZ_U32
#        endif
#        ifdef MOE_DN_GET_S_H
#            undef MOE_DN_GET_S_H
#        endif
#        undef MOE_DN_COMPUTE_G
#        undef MOE_DN_RELOAD_SLM_SZ_MID
#        undef MOE_DN_LOAD_SLM_SZ

    half out_vals[N_BLOCK];
#        if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
    const float rw = (float)routing_weight_val;
    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
        const float sum_r = sub_group_reduce_add(acc[r]) * 64.0f + (float)down_bias[n_start + r];
        out_vals[r] = (half)(sum_r * rw);
    }
#        else
    const float routing_w64 = (float)routing_weight_val * 64.0f;
    unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
        const float sum_r = sub_group_reduce_add(acc[r]);
        out_vals[r] = (half)(sum_r * routing_w64);
    }
#        endif
    if (lid == 0u) {
#        if N_BLOCK == 4
        vstore4((half4)(out_vals[0], out_vals[1], out_vals[2], out_vals[3]), 0, y + n_start);
#        elif N_BLOCK == 2
        vstore2((half2)(out_vals[0], out_vals[1]), 0, y + n_start);
#        else
        unroll_for (uint r = 0; r < (uint)N_BLOCK; ++r) {
            y[n_start + r] = out_vals[r];
        }
#        endif
    }
#    else
#    if !DOWN_SPLIT && DOWN_GROUP_SIZE % FAKE_GROUP_SIZE != 0
    if (get_sub_group_id() == 0 && get_sub_group_local_id() == 0) {
        printf("DOWN_GROUP_SIZE(%d) and FAKE_GROUP_SIZE(%d) must divide one another", DOWN_GROUP_SIZE, FAKE_GROUP_SIZE);
    }
    return;
#    endif

    int N = HIDDEN_SIZE;
    int K = INTERMEDIATE_SIZE;

    __local half x2[INTERMEDIATE_SIZE];
#if DOWN_XG_SUM
    __local float xg_sum[INTERMEDIATE_SIZE / FAKE_GROUP_SIZE];
#else
    __local float xg_sum[1];  // unused placeholder for function signature
#endif

#    if DOWN_WEIGHT_DT == 0 && !MOE_WIDE
    //# interleaving x into x2
    int id_sg = get_sub_group_id();
    int num_sg = get_num_sub_groups();
    int id_local = get_sub_group_local_id();
    half* px = x + id_sg * FAKE_GROUP_SIZE;
    half* px2 = x2 + id_sg * FAKE_GROUP_SIZE;
    unroll_for(int i = id_sg; i < INTERMEDIATE_SIZE / FAKE_GROUP_SIZE; i += num_sg, px += num_sg * FAKE_GROUP_SIZE, px2 += num_sg * FAKE_GROUP_SIZE) {
#if DOWN_XG_SUM
        float x_group_sum = 0;
#endif
        unroll_for(int j = id_local; j < FAKE_GROUP_SIZE / 2; j += SUBGROUP_SIZE) {
            half even = px[2 * j + 0];
            half odd = px[2 * j + 1];
            px2[j] = even;
            px2[j + FAKE_GROUP_SIZE / 2] = odd;
#if DOWN_XG_SUM
            x_group_sum += (float)even + (float)odd;
#endif
        }
#if DOWN_XG_SUM
        x_group_sum = sub_group_reduce_add(x_group_sum);
        if (id_local == 0) {
            xg_sum[i] = x_group_sum / SUBGROUP_SIZE;
        }
#endif
    }
#    else
    //# load x into slm
    int id_sg = get_sub_group_id();
    int num_sg = get_num_sub_groups();
    int id_local = get_sub_group_local_id();
    half* px = x + id_sg * FAKE_GROUP_SIZE;
    half* px2 = x2 + id_sg * FAKE_GROUP_SIZE;
#        if !MOE_WIDE
    unroll_for(int i = id_sg; i < INTERMEDIATE_SIZE / FAKE_GROUP_SIZE; i += num_sg, px += num_sg * FAKE_GROUP_SIZE, px2 += num_sg * FAKE_GROUP_SIZE) {
#if DOWN_XG_SUM
        float x_group_sum = 0;
#endif
        unroll_for(int j = id_local; j < FAKE_GROUP_SIZE; j += SUBGROUP_SIZE) {
            half value = px[j];
            px2[j] = value;
#if DOWN_XG_SUM
            x_group_sum += value;
#endif
        }
#if DOWN_XG_SUM
        x_group_sum = sub_group_reduce_add(x_group_sum);
        if (id_local == 0) {
            xg_sum[i] = x_group_sum / SUBGROUP_SIZE;
        }
#endif
    }
#        endif
#    endif

#    if !MOE_WIDE
    barrier(CLK_LOCAL_MEM_FENCE);
#    endif

#    if MOE_WIDE
    {
        const int n0 = sub_id * N_BLOCK;
        float acc[N_BLOCK];
        unroll_for(int r = 0; r < N_BLOCK; r++) {
            acc[r] = 0.0f;
        }
#        if SHARED_EXPERT_ENABLE && SHARED_MIXED
        if (is_shared) {
            const int ns = shared_part * (HIDDEN_SIZE / MOE_SHARED_SPLIT) + sub_id * MOE_SHARED_ROWS;
            FUNC_CALL(moe_w_rows8)(weight, scales, zps, ns, HIDDEN_SIZE, INTERMEDIATE_SIZE, SHARED_DOWN_GROUP_SIZE, SHARED_DOWN_ZP_SIGNED, x, acc);
            unroll_for(int r = 0; r < MOE_SHARED_ROWS; r++) {
                const float v = sub_group_reduce_add(acc[r]);
                if (id_local == 0) {
                    y[ns + r] = v * routing_weight_val;
                }
            }
            return;
        } else
#        endif
        {
            FUNC_CALL(moe_w_rows4)(weight, scales, zps, n0, HIDDEN_SIZE, INTERMEDIATE_SIZE, DOWN_GROUP_SIZE, DOWN_ZP_INT4, DOWN_ZP_SIGNED, x, acc);
        }
        unroll_for(int r = 0; r < N_BLOCK; r++) {
            const float v = sub_group_reduce_add(acc[r]);
            if (id_local == 0) {
                y[n0 + r] = v * routing_weight_val;
            }
        }
        return;
    }
#    endif

#    if SHARED_EXPERT_ENABLE && SHARED_MIXED
    if (is_shared) {
        const int n_start = get_global_id(2) * N_BLOCK;
        unroll_for(int n = n_start; n < n_start + N_BLOCK; n += 2) {
            const float2 r = FUNC_CALL(shared_u8_rows2)(weight, scales, zps, n, HIDDEN_SIZE, INTERMEDIATE_SIZE, SHARED_DOWN_GROUP_SIZE, SHARED_DOWN_ZP_SIGNED, x2, xg_sum);
            if (id_local == 0) {
                y[n] = r.s0 * routing_weight_val;
                y[n + 1] = r.s1 * routing_weight_val;
            }
        }
        return;
    }
#    endif

#    if defined(IS_GEMM2_CLAMP) && IS_GEMM2_CLAMP
#        if DOWN_WEIGHT_DT == 0
    FUNC_CALL(down_gemv_n2x_u4)(weight, scales, zps, down_bias, routing_weight_val, y, N, K, x2, xg_sum, DOWN_ZP_INT4, DOWN_ZP_SIGNED);
#        elif DOWN_WEIGHT_DT == 1
    FUNC_CALL(down_gemv_n2x_u8)(weight, scales, zps, down_bias, routing_weight_val, y, N, K, x2, xg_sum, DOWN_ZP_SIGNED);
#        elif DOWN_WEIGHT_DT == 2
    FUNC_CALL(down_gemv_n2x_f16)((const __global half*)weight, down_bias, routing_weight_val, y, N, K, x2);
#        endif
#    else
#    if DOWN_WEIGHT_DT == 0
    FUNC_CALL(down_gemv_n2x_u4)(weight, scales, zps, routing_weight_val, y, N, K, x2, xg_sum, DOWN_ZP_INT4, DOWN_ZP_SIGNED);
#    elif DOWN_WEIGHT_DT == 1
    FUNC_CALL(down_gemv_n2x_u8)(weight, scales, zps, routing_weight_val, y, N, K, x2, xg_sum, DOWN_ZP_SIGNED);
#    elif DOWN_WEIGHT_DT == 2
    FUNC_CALL(down_gemv_n2x_f16)((const __global half*)weight, routing_weight_val, y, N, K, x2);
#    endif
#    endif
#    endif
}

#else
__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE))) KERNEL(mlp_reduce)(const __global MOE_DTYPE* x,  // [token_num * REDUCE_COUNT, HIDDEN_SIZE]
#    if SHARED_EXPERT_INPUT
                                                                             const __global MOE_DTYPE* shared_x,  // [token_num, HIDDEN_SIZE]
#    endif
                                                                             __global MOE_DTYPE* y) {  // [token_num, HIDDEN_SIZE]
    // gws={token_num, HIDDEN_SIZE / REDUCE_VEC_SIZE}, lws={1, largest multiple of SUBGROUP_SIZE that divides the second
    // dimension and is <= min(max_wgs, 128 on Xe3p, 1024 otherwise)}
    const size_t token_idx = get_global_id(0);
#    if SHARED_EXPERT_ENABLE
#        define REDUCE_COUNT (MAX_TOPK + 1)
#    else
#        define REDUCE_COUNT MAX_TOPK
#    endif
#    if defined(REDUCE_VEC_SIZE) && REDUCE_VEC_SIZE == 4 && MOE_DTYPE_SIZE == 2
    const size_t base_col = get_global_id(1) * 4;
    float4 acc = (float4)(0.0f);
    __attribute__((opencl_unroll_hint(REDUCE_COUNT))) for (int i = 0; i < REDUCE_COUNT; i++) {
        const half4 v = vload4(0, x + (token_idx * REDUCE_COUNT + (size_t)i) * HIDDEN_SIZE + base_col);
        acc += convert_float4(v);
    }
#        if SHARED_EXPERT_INPUT
    acc += convert_float4(vload4(0, shared_x + token_idx * HIDDEN_SIZE + base_col));
#        endif
    vstore4(convert_half4_rte(acc), 0, y + token_idx * HIDDEN_SIZE + base_col);
#    elif MOE_DTYPE_SIZE == 2
    const size_t n = get_global_id(1);
    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(REDUCE_COUNT))) for (int i = 0; i < REDUCE_COUNT; i++) {
        const half v = as_half(intel_sub_group_block_read_us((const __global ushort*)(x + (token_idx * REDUCE_COUNT + (size_t)i) * HIDDEN_SIZE + n)));
        acc += (float)v;
    }
#        if SHARED_EXPERT_INPUT
    acc += (float)as_half(intel_sub_group_block_read_us((const __global ushort*)(shared_x + token_idx * HIDDEN_SIZE + n)));
#        endif
    intel_sub_group_block_write_us((__global ushort*)(y + token_idx * HIDDEN_SIZE + n), as_ushort((half)acc));
#    else
    const size_t n = get_global_id(1);
    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(REDUCE_COUNT))) for (int i = 0; i < REDUCE_COUNT; i++) {
        acc += x[(token_idx * REDUCE_COUNT + (size_t)i) * HIDDEN_SIZE + n];
    }
#        if SHARED_EXPERT_INPUT
    acc += shared_x[token_idx * HIDDEN_SIZE + n];
#        endif
    y[token_idx * HIDDEN_SIZE + n] = acc;
#    endif
#    undef REDUCE_COUNT
}
#endif

#undef MOE_GU_WGN_ROWS
#undef MOE_GU_G_TOTAL
#undef MOE_DN_WGN_ROWS
#undef MOE_DN_G_TOTAL
#undef MOE_GATE_ACT
#undef MOE_SYM_BIAS_H
#undef MOE_EXPERT_ZP_BYTES
#undef MOE_EXPERT_WEI_BYTES
#undef MOE_WEI_PROD
#undef MOE_SIGN_OFFSET
#undef DEQUANT_8BIT
#undef DEQUANT_4BIT_HI
#undef DEQUANT_4BIT_LO
#undef ZP_ADJUST_4
#undef ZP_ADJUST_2
#undef MOE_EXPERT_WEI_ELEMS
