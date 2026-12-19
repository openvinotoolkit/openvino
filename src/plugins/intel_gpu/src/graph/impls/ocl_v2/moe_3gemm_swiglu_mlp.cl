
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
#if (GATE_UP_SPLIT && GATE_UP_GROUP_SIZE != SUBGROUP_SIZE) || (DOWN_SPLIT && DOWN_GROUP_SIZE != SUBGROUP_SIZE)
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
    const int g0 = get_group_id(0);
    const int g2 = get_group_id(2);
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
#else
#    define DEQUANT_4BIT_LO(v) convert_half((v) & 0x0F)
#    define DEQUANT_4BIT_HI(v) convert_half((v) >> 4)
#    define DEQUANT_8BIT(v)    convert_half(v)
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
    const int lg_ = (gk * (FAKE_GROUP_SIZE / (GS)) + min(id_local, FAKE_GROUP_SIZE / (GS) - 1)) * N;        \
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
#define MOE_WEI_PROD (INTERMEDIATE_SIZE * HIDDEN_SIZE)
#define MOE_EXPERT_WEI_BYTES(DT) ((DT) == 0 ? (MOE_WEI_PROD) / 2 : (MOE_WEI_PROD))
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
#        if !WEIGHT_IS_SIGNED
    // Exact fp16 bit-pack for unsigned u4: (0x6400 | n) is 1024 + n in fp16.
    const half2 l02 = as_half2((w & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h);
    const half2 l13 = as_half2(((w >> 8) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h);
    const half2 h02 = as_half2(((w >> 4) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h);
    const half2 h13 = as_half2(((w >> 12) & 0x000F000Fu) | 0x64006400u) - (half2)(1024.0h, 1024.0h);
    const half2 p02 = fma((half2)(a.s1, a.s5), h02, (half2)(a.s0, a.s4) * l02);
    const half2 p13 = fma((half2)(a.s3, a.s7), h13, (half2)(a.s2, a.s6) * l13);
    return (float)p02.s0 + (float)p13.s0 + (float)p02.s1 + (float)p13.s1;
#        else
    const uchar4 b = as_uchar4(w);
    const half4 p = fma(a.odd, MOE_W_HI4(b), a.even * MOE_W_LO4(b));
    return (float)p.s0 + (float)p.s1 + (float)p.s2 + (float)p.s3;
#        endif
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
    // Mark n0 subgroup-uniform so weight/scale/zp row bases stay scalar.
    n0 = sub_group_broadcast(n0, 0);
    // Cooperative scale/zp load: only num_grps <= SUBGROUP_SIZE unique groups are read per K step.
    const int lanes_per_grp = gs / MOE_W_CH4;
    const int num_grps = (lanes_per_grp >= SUBGROUP_SIZE) ? 1 : (SUBGROUP_SIZE / lanes_per_grp);
    const int grp_idx = (lanes_per_grp >= SUBGROUP_SIZE) ? 0 : (lane / lanes_per_grp);
    const bool coop_ok = (gs >= K) || (MOE_W_KS4 % gs == 0) || (gs % MOE_W_KS4 == 0);
    __attribute__((opencl_unroll_hint(MOE_W_UNR))) for (int k0 = 0; k0 < K; k0 += MOE_W_KS4) {
        const int kl = k0 + MOE_W_CH4 * lane;
        half8 a[MOE_W_VEC];
        float xs = 0.0f;
        unroll_for(int j = 0; j < MOE_W_VEC; j++) {
            a[j] = vload8(0, xv + kl + 8 * j);
            const float4 af = convert_float4(a[j].even) + convert_float4(a[j].odd);
            xs += af.s0 + af.s1 + af.s2 + af.s3;
        }
        const int g0 = k0 / gs;
#        if N_BLOCK % 4 == 0
        if (coop_ok) {
        const int g_load = g0 + min(lane, num_grps - 1);
        unroll_for(int rb = 0; rb < N_BLOCK; rb += 4) {
            const int nb = n0 + rb;
            const half4 s_load = (lane < num_grps) ? vload4(0, s + g_load * N + nb) : (half4)(0.0h);
            const half4 sv4 = as_half4((uint2)(sub_group_shuffle(as_uint2(s_load).s0, grp_idx),
                                               sub_group_shuffle(as_uint2(s_load).s1, grp_idx)));
            const float sv_arr[4] = {(float)sv4.s0, (float)sv4.s1, (float)sv4.s2, (float)sv4.s3};
#            if HAS_ZP
            uint z_load = 0u;
            if (lane < num_grps) {
                const int z_base = g_load * N + nb;
                if (zp_int4) {
                    const uchar2 zb = vload2(0, z + z_base / 2);
                    z_load = (uint)zb.s0 | ((uint)zb.s1 << 8);
                } else {
                    z_load = as_uint(vload4(0, z + z_base));
                }
            }
            const uint zp_pack = sub_group_shuffle(z_load, grp_idx);
            float zv_arr[4];
            if (zp_int4) {
                const uchar z01 = (uchar)(zp_pack & 0xFFu);
                const uchar z23 = (uchar)((zp_pack >> 8) & 0xFFu);
                zv_arr[0] = FUNC_CALL(moe_zp4_lo)(z01, zp_signed);
                zv_arr[1] = FUNC_CALL(moe_zp4_hi)(z01, zp_signed);
                zv_arr[2] = FUNC_CALL(moe_zp4_lo)(z23, zp_signed);
                zv_arr[3] = FUNC_CALL(moe_zp4_hi)(z23, zp_signed);
            } else {
                const uchar4 zb4 = as_uchar4(zp_pack);
                zv_arr[0] = FUNC_CALL(moe_zp8)(zb4.s0, zp_signed);
                zv_arr[1] = FUNC_CALL(moe_zp8)(zb4.s1, zp_signed);
                zv_arr[2] = FUNC_CALL(moe_zp8)(zb4.s2, zp_signed);
                zv_arr[3] = FUNC_CALL(moe_zp8)(zb4.s3, zp_signed);
            }
#            endif
            unroll_for(int r = 0; r < 4; r++) {
                const int n = nb + r;
                const uint2 w2 = vload2(0, (const __global uint*)(w + n * (K / 2) + kl / 2));
                const float d = FUNC_CALL(moe_w_dot4)(w2.s0, a[0]) + FUNC_CALL(moe_w_dot4)(w2.s1, a[1]);
#            if HAS_ZP
                acc[rb + r] += (d - xs * zv_arr[r]) * sv_arr[r];
#            else
                acc[rb + r] += d * sv_arr[r];
#            endif
            }
        }
        } else {
            const int g = kl / gs;
            unroll_for(int r = 0; r < N_BLOCK; r++) {
                const int n = n0 + r;
                const uint2 w2 = vload2(0, (const __global uint*)(w + n * (K / 2) + kl / 2));
                const float d = FUNC_CALL(moe_w_dot4)(w2.s0, a[0]) + FUNC_CALL(moe_w_dot4)(w2.s1, a[1]);
                const float sv = (float)s[g * N + n];
                const float zv = FUNC_CALL(moe_w_zp)(z, g * N + n, zp_int4, zp_signed);
                acc[r] += (d - xs * zv) * sv;
            }
        }
#        else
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
#        endif
    }
}

#        if GATE_UP_ENABLE
// Fused up + gate pass: loads activation x and reduces xs once per K-step for both matrices.
inline void FUNC(moe_w_rows4_gate_up)(const __global uchar* wu, const __global half* su, const __global uchar* zu,
                                      bool u_zp_int4, bool u_zp_signed,
                                      const __global uchar* wg, const __global half* sg, const __global uchar* zg,
                                      bool g_zp_int4, bool g_zp_signed,
                                      int n0, int N, int K, int gs, const __global half* xv, float* au, float* ag) {
    const int lane = get_sub_group_local_id();
    n0 = sub_group_broadcast(n0, 0);
    const int lanes_per_grp = gs / MOE_W_CH4;
    const int num_grps = (lanes_per_grp >= SUBGROUP_SIZE) ? 1 : (SUBGROUP_SIZE / lanes_per_grp);
    const int grp_idx = (lanes_per_grp >= SUBGROUP_SIZE) ? 0 : (lane / lanes_per_grp);
    const bool coop_ok = (gs >= K) || (MOE_W_KS4 % gs == 0) || (gs % MOE_W_KS4 == 0);
    __attribute__((opencl_unroll_hint(MOE_W_UNR))) for (int k0 = 0; k0 < K; k0 += MOE_W_KS4) {
        const int kl = k0 + MOE_W_CH4 * lane;
        half8 a[MOE_W_VEC];
        float xs = 0.0f;
        unroll_for(int j = 0; j < MOE_W_VEC; j++) {
            a[j] = vload8(0, xv + kl + 8 * j);
            const float4 af = convert_float4(a[j].even) + convert_float4(a[j].odd);
            xs += af.s0 + af.s1 + af.s2 + af.s3;
        }
#            if N_BLOCK == 4 || N_BLOCK == 2
        if (coop_ok) {
#                if N_BLOCK == 4
        const int g0 = k0 / gs;
        const int g_load = g0 + min(lane, num_grps - 1);
        // Up projection
        {
            const half4 s_load = (lane < num_grps) ? vload4(0, su + g_load * N + n0) : (half4)(0.0h);
            const half4 sv4 = as_half4((uint2)(sub_group_shuffle(as_uint2(s_load).s0, grp_idx),
                                               sub_group_shuffle(as_uint2(s_load).s1, grp_idx)));
            const float sv_arr[4] = {(float)sv4.s0, (float)sv4.s1, (float)sv4.s2, (float)sv4.s3};
#                    if HAS_ZP
            uint z_load = 0u;
            if (lane < num_grps) {
                const int z_base = g_load * N + n0;
                if (u_zp_int4) {
                    const uchar2 zb = vload2(0, zu + z_base / 2);
                    z_load = (uint)zb.s0 | ((uint)zb.s1 << 8);
                } else {
                    z_load = as_uint(vload4(0, zu + z_base));
                }
            }
            const uint zp_pack = sub_group_shuffle(z_load, grp_idx);
            float zv_arr[4];
            if (u_zp_int4) {
                const uchar z01 = (uchar)(zp_pack & 0xFFu);
                const uchar z23 = (uchar)((zp_pack >> 8) & 0xFFu);
                zv_arr[0] = FUNC_CALL(moe_zp4_lo)(z01, u_zp_signed);
                zv_arr[1] = FUNC_CALL(moe_zp4_hi)(z01, u_zp_signed);
                zv_arr[2] = FUNC_CALL(moe_zp4_lo)(z23, u_zp_signed);
                zv_arr[3] = FUNC_CALL(moe_zp4_hi)(z23, u_zp_signed);
            } else {
                const uchar4 zb4 = as_uchar4(zp_pack);
                zv_arr[0] = FUNC_CALL(moe_zp8)(zb4.s0, u_zp_signed);
                zv_arr[1] = FUNC_CALL(moe_zp8)(zb4.s1, u_zp_signed);
                zv_arr[2] = FUNC_CALL(moe_zp8)(zb4.s2, u_zp_signed);
                zv_arr[3] = FUNC_CALL(moe_zp8)(zb4.s3, u_zp_signed);
            }
#                    endif
            unroll_for(int r = 0; r < 4; r++) {
                const int n = n0 + r;
                const uint2 w2 = vload2(0, (const __global uint*)(wu + n * (K / 2) + kl / 2));
                const float d = FUNC_CALL(moe_w_dot4)(w2.s0, a[0]) + FUNC_CALL(moe_w_dot4)(w2.s1, a[1]);
#                    if HAS_ZP
                au[r] += (d - xs * zv_arr[r]) * sv_arr[r];
#                    else
                au[r] += d * sv_arr[r];
#                    endif
            }
        }
        // Gate projection
        {
            const half4 s_load = (lane < num_grps) ? vload4(0, sg + g_load * N + n0) : (half4)(0.0h);
            const half4 sv4 = as_half4((uint2)(sub_group_shuffle(as_uint2(s_load).s0, grp_idx),
                                               sub_group_shuffle(as_uint2(s_load).s1, grp_idx)));
            const float sv_arr[4] = {(float)sv4.s0, (float)sv4.s1, (float)sv4.s2, (float)sv4.s3};
#                    if HAS_ZP
            uint z_load = 0u;
            if (lane < num_grps) {
                const int z_base = g_load * N + n0;
                if (g_zp_int4) {
                    const uchar2 zb = vload2(0, zg + z_base / 2);
                    z_load = (uint)zb.s0 | ((uint)zb.s1 << 8);
                } else {
                    z_load = as_uint(vload4(0, zg + z_base));
                }
            }
            const uint zp_pack = sub_group_shuffle(z_load, grp_idx);
            float zv_arr[4];
            if (g_zp_int4) {
                const uchar z01 = (uchar)(zp_pack & 0xFFu);
                const uchar z23 = (uchar)((zp_pack >> 8) & 0xFFu);
                zv_arr[0] = FUNC_CALL(moe_zp4_lo)(z01, g_zp_signed);
                zv_arr[1] = FUNC_CALL(moe_zp4_hi)(z01, g_zp_signed);
                zv_arr[2] = FUNC_CALL(moe_zp4_lo)(z23, g_zp_signed);
                zv_arr[3] = FUNC_CALL(moe_zp4_hi)(z23, g_zp_signed);
            } else {
                const uchar4 zb4 = as_uchar4(zp_pack);
                zv_arr[0] = FUNC_CALL(moe_zp8)(zb4.s0, g_zp_signed);
                zv_arr[1] = FUNC_CALL(moe_zp8)(zb4.s1, g_zp_signed);
                zv_arr[2] = FUNC_CALL(moe_zp8)(zb4.s2, g_zp_signed);
                zv_arr[3] = FUNC_CALL(moe_zp8)(zb4.s3, g_zp_signed);
            }
#                    endif
            unroll_for(int r = 0; r < 4; r++) {
                const int n = n0 + r;
                const uint2 w2 = vload2(0, (const __global uint*)(wg + n * (K / 2) + kl / 2));
                const float d = FUNC_CALL(moe_w_dot4)(w2.s0, a[0]) + FUNC_CALL(moe_w_dot4)(w2.s1, a[1]);
#                    if HAS_ZP
                ag[r] += (d - xs * zv_arr[r]) * sv_arr[r];
#                    else
                ag[r] += d * sv_arr[r];
#                    endif
            }
        }
#                else  // N_BLOCK == 2
        const int g0 = k0 / gs;
        const int g_load = g0 + min(lane, num_grps - 1);
        // Prefetch all 4 weight rows (2 up + 2 gate) before unpacking
        const uint2 wu0 = vload2(0, (const __global uint*)(wu + (n0 + 0) * (K / 2) + kl / 2));
        const uint2 wu1 = vload2(0, (const __global uint*)(wu + (n0 + 1) * (K / 2) + kl / 2));
        const uint2 wg0 = vload2(0, (const __global uint*)(wg + (n0 + 0) * (K / 2) + kl / 2));
        const uint2 wg1 = vload2(0, (const __global uint*)(wg + (n0 + 1) * (K / 2) + kl / 2));
        // Cooperative scale/zp load for up & gate (2 rows each)
        const half2 su_load = (lane < num_grps) ? vload2(0, su + g_load * N + n0) : (half2)(0.0h);
        const half2 su2 = as_half2(sub_group_shuffle(as_uint(su_load), grp_idx));
        const half2 sg_load = (lane < num_grps) ? vload2(0, sg + g_load * N + n0) : (half2)(0.0h);
        const half2 sg2 = as_half2(sub_group_shuffle(as_uint(sg_load), grp_idx));
#                    if HAS_ZP
        uint zu_load = 0u;
        uint zg_load = 0u;
        if (lane < num_grps) {
            const int z_base = g_load * N + n0;
            if (u_zp_int4) {
                zu_load = (uint)zu[z_base / 2];
            } else {
                const uchar2 zb = vload2(0, zu + z_base);
                zu_load = (uint)zb.s0 | ((uint)zb.s1 << 8);
            }
            if (g_zp_int4) {
                zg_load = (uint)zg[z_base / 2];
            } else {
                const uchar2 zb = vload2(0, zg + z_base);
                zg_load = (uint)zb.s0 | ((uint)zb.s1 << 8);
            }
        }
        const uint zu_pack = sub_group_shuffle(zu_load, grp_idx);
        const uint zg_pack = sub_group_shuffle(zg_load, grp_idx);
        const float zu0 = u_zp_int4 ? FUNC_CALL(moe_zp4_lo)((uchar)zu_pack, u_zp_signed)
                                    : FUNC_CALL(moe_zp8)((uchar)zu_pack, u_zp_signed);
        const float zu1 = u_zp_int4 ? FUNC_CALL(moe_zp4_hi)((uchar)zu_pack, u_zp_signed)
                                    : FUNC_CALL(moe_zp8)((uchar)(zu_pack >> 8), u_zp_signed);
        const float zg0 = g_zp_int4 ? FUNC_CALL(moe_zp4_lo)((uchar)zg_pack, g_zp_signed)
                                    : FUNC_CALL(moe_zp8)((uchar)zg_pack, g_zp_signed);
        const float zg1 = g_zp_int4 ? FUNC_CALL(moe_zp4_hi)((uchar)zg_pack, g_zp_signed)
                                    : FUNC_CALL(moe_zp8)((uchar)(zg_pack >> 8), g_zp_signed);
        au[0] += (FUNC_CALL(moe_w_dot4)(wu0.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wu0.s1, a[1]) - xs * zu0) * (float)su2.s0;
        au[1] += (FUNC_CALL(moe_w_dot4)(wu1.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wu1.s1, a[1]) - xs * zu1) * (float)su2.s1;
        ag[0] += (FUNC_CALL(moe_w_dot4)(wg0.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wg0.s1, a[1]) - xs * zg0) * (float)sg2.s0;
        ag[1] += (FUNC_CALL(moe_w_dot4)(wg1.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wg1.s1, a[1]) - xs * zg1) * (float)sg2.s1;
#                    else
        au[0] += (FUNC_CALL(moe_w_dot4)(wu0.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wu0.s1, a[1])) * (float)su2.s0;
        au[1] += (FUNC_CALL(moe_w_dot4)(wu1.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wu1.s1, a[1])) * (float)su2.s1;
        ag[0] += (FUNC_CALL(moe_w_dot4)(wg0.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wg0.s1, a[1])) * (float)sg2.s0;
        ag[1] += (FUNC_CALL(moe_w_dot4)(wg1.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wg1.s1, a[1])) * (float)sg2.s1;
#                    endif
#                endif
        } else {
            const int g = kl / gs;
            unroll_for(int r = 0; r < N_BLOCK; r++) {
                const int n = n0 + r;
                const uint2 wu2 = vload2(0, (const __global uint*)(wu + n * (K / 2) + kl / 2));
                const float du = FUNC_CALL(moe_w_dot4)(wu2.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wu2.s1, a[1]);
                au[r] += (du - xs * FUNC_CALL(moe_w_zp)(zu, g * N + n, u_zp_int4, u_zp_signed)) * (float)su[g * N + n];
                const uint2 wg2 = vload2(0, (const __global uint*)(wg + n * (K / 2) + kl / 2));
                const float dg = FUNC_CALL(moe_w_dot4)(wg2.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wg2.s1, a[1]);
                ag[r] += (dg - xs * FUNC_CALL(moe_w_zp)(zg, g * N + n, g_zp_int4, g_zp_signed)) * (float)sg[g * N + n];
            }
        }
#            else
        const int g = kl / gs;
        unroll_for(int r = 0; r < N_BLOCK; r++) {
            const int n = n0 + r;
            const uint2 wu2 = vload2(0, (const __global uint*)(wu + n * (K / 2) + kl / 2));
            const float du = FUNC_CALL(moe_w_dot4)(wu2.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wu2.s1, a[1]);
            au[r] += (du - xs * FUNC_CALL(moe_w_zp)(zu, g * N + n, u_zp_int4, u_zp_signed)) * (float)su[g * N + n];
            const uint2 wg2 = vload2(0, (const __global uint*)(wg + n * (K / 2) + kl / 2));
            const float dg = FUNC_CALL(moe_w_dot4)(wg2.s0, a[0]) + FUNC_CALL(moe_w_dot4)(wg2.s1, a[1]);
            ag[r] += (dg - xs * FUNC_CALL(moe_w_zp)(zg, g * N + n, g_zp_int4, g_zp_signed)) * (float)sg[g * N + n];
        }
#            endif
    }
}
#        endif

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

#if GATE_UP_ENABLE
inline void FUNC(gate_up_gemv_n2x_u4)(const __global uchar* weight,
                                __global half* scales,
                                __global uchar* zps,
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

    int n_start = MOE_SG_UNIFORM_GID(2) * N_BLOCK;
    int n_end = n_start + N_BLOCK;
    unroll_for(int n = n_start; n < n_end; n += 2) {
        const __global uchar* B = weight + n * K / 2;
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
            int scale_offset = (gk * FAKE_GROUP_SIZE / GATE_UP_GROUP_SIZE) * N;
            half s0 = S[scale_offset];
            half s1 = S[scale_offset + 1];
#if HAS_ZP
            int zp_offset = (gk * FAKE_GROUP_SIZE / GATE_UP_GROUP_SIZE) * N;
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
            if (silu) {
                y[n] *= MOE_GATE_ACT(sum_all0);
                y[n + 1] *= MOE_GATE_ACT(sum_all1);
            } else {
                y[n] = sum_all0;
                y[n + 1] = sum_all1;
            }
        }
    }
}

inline void FUNC(gate_up_gemv_n2x_u8)(const __global uchar* weight,
                                __global half* scales,
                                __global uchar* zps,
                                __global half* y,
                                int N,
                                int K,
                                half* x2,
                                float* xg_sum,
                                const bool silu,
                                const bool zp_signed) {
    int num_sg = get_num_sub_groups();
    int id_local = get_sub_group_local_id();

    int n_start = get_global_id(2) * N_BLOCK;
    int n_end = n_start + N_BLOCK;
    unroll_for(int n = n_start; n < n_end; n += 2) {
        const __global uchar* B = weight + n * K;
        float sum_all0 = 0;
        float sum_all1 = 0;
        __global half* S = scales + n;
#if HAS_ZP
        __global uchar* Z = zps + n;
#endif
        unroll_for(int gk = 0; gk < K / FAKE_GROUP_SIZE; gk++) {
#    if !GATE_UP_SPLIT
            int scale_offset = (gk * FAKE_GROUP_SIZE / GATE_UP_GROUP_SIZE) * N;
            half s0 = S[scale_offset];
            half s1 = S[scale_offset + 1];
#if HAS_ZP
            int zp_offset = (gk * FAKE_GROUP_SIZE / GATE_UP_GROUP_SIZE) * N;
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
            if (silu) {
                y[n] *= MOE_GATE_ACT(sum_all0);
                y[n + 1] *= MOE_GATE_ACT(sum_all1);
            } else {
                y[n] = sum_all0;
                y[n + 1] = sum_all1;
            }
        }
    }
}

inline void FUNC(gate_up_gemv_n2x_f16)(const __global half* weight, __global half* y, int N, int K, half* x2, const bool silu) {
    int num_sg = get_num_sub_groups();
    int id_local = get_sub_group_local_id();

    int n_start = get_global_id(2) * N_BLOCK;
    int n_end = n_start + N_BLOCK;
    unroll_for(int n = n_start; n < n_end; n += 2) {
        const __global half* B = weight + n * K;
        float sum_all0 = 0;
        float sum_all1 = 0;
        unroll_for(int gk = 0; gk < K / FAKE_GROUP_SIZE; gk++) {
#    if ELEMS_PER_LANE == 4
            half2 sum0;
            half2 sum1;
            half4 a = as_half4(intel_sub_group_block_read_us4((const __global ushort*)x2 + gk * FAKE_GROUP_SIZE));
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
            half2 a = as_half2(intel_sub_group_block_read_us2((const __global ushort*)x2 + gk * FAKE_GROUP_SIZE));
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
            half8 a = as_half8(intel_sub_group_block_read_us8((const __global ushort*)x2 + gk * FAKE_GROUP_SIZE));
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
            if (silu) {
                y[n] *= MOE_GATE_ACT(sum_all0);
                y[n + 1] *= MOE_GATE_ACT(sum_all1);
            } else {
                y[n] = sum_all0;
                y[n + 1] = sum_all1;
            }
        }
    }
}

__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE))) KERNEL(mlp_gate_up)(
    const __global int* expert_list,
    const __global MOE_WEI_DT* gate_weight_addr,
    const __global MOE_SCALE_DT* gate_scale_addr,
    const __global MOE_ZP_DT* gate_zp_addr,
    const __global MOE_WEI_DT* up_weight_addr,
    const __global MOE_SCALE_DT* up_scale_addr,
    const __global MOE_ZP_DT* up_zp_addr,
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
    y += flat_id * INTERMEDIATE_SIZE;

    // Check if we are processing the Shared Expert
#    if SHARED_EXPERT_ENABLE
    bool is_shared = (expert_slot == MAX_TOPK);
#    else
    bool is_shared = false;
#    endif
    const int shared_part = grid_slot - expert_slot;  // 0 .. MOE_SHARED_SPLIT - 1 of the shared expert, else 0

    const int gate_expert_wei_size = MOE_EXPERT_WEI_BYTES(GATE_WEIGHT_DT);
    const int up_expert_wei_size = MOE_EXPERT_WEI_BYTES(UP_WEIGHT_DT);
    const int expert_scale_size = INTERMEDIATE_SIZE * HIDDEN_SIZE / GATE_UP_GROUP_SIZE;  // f16 scale, dtype-independent
    const int gate_zp_stride = MOE_EXPERT_ZP_BYTES(GATE_ZP_INT4, GATE_UP_GROUP_SIZE);
    const int up_zp_stride = MOE_EXPERT_ZP_BYTES(UP_ZP_INT4, GATE_UP_GROUP_SIZE);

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
        gate_weight = (__global MOE_WEI_DT*)(gate_weight_addr + expert_id * gate_expert_wei_size);
        gate_scale = (__global MOE_SCALE_DT*)(gate_scale_addr + expert_id * expert_scale_size);
        gate_zp = (__global MOE_ZP_DT*)(gate_zp_addr + expert_id * gate_zp_stride);

        // up, [HIDDEN_SIZE, INTERMEDIATE_SIZE]
        up_weight = (__global MOE_WEI_DT*)(up_weight_addr + expert_id * up_expert_wei_size);
        up_scale = (__global MOE_SCALE_DT*)(up_scale_addr + expert_id * expert_scale_size);
        up_zp = (__global MOE_ZP_DT*)(up_zp_addr + expert_id * up_zp_stride);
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

#    if !GATE_UP_SPLIT && GATE_UP_GROUP_SIZE % FAKE_GROUP_SIZE != 0
    if (get_sub_group_id() == 0 && get_sub_group_local_id() == 0) {
        printf("GATE_UP_GROUP_SIZE(%d) and FAKE_GROUP_SIZE(%d) must divide one another", GATE_UP_GROUP_SIZE, FAKE_GROUP_SIZE);
    }
    return;
#    endif

#    if !MOE_WIDE
    __local half x2[HIDDEN_SIZE];
#if GATE_UP_XG_SUM
    __local float xg_sum[HIDDEN_SIZE / FAKE_GROUP_SIZE];
#else
    __local float xg_sum[1];  // unused placeholder for function signature
#endif
#    endif
#    if SHARED_EXPERT_ENABLE && !MOE_WIDE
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
#        if !MOE_WIDE
    half* px = x + token_idx * HIDDEN_SIZE + id_sg * FAKE_GROUP_SIZE;
    half* px2 = x2 + id_sg * FAKE_GROUP_SIZE;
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
#        if MOE_WIDE
    // Subgroup 0 of wg_block 0 computes the scalar shared-expert gate without SLM or workgroup barriers.
    if (is_shared && shared_part == 0 && wg_block == 0 && id_sg == 0) {
        float gate_val = 0.0f;
        const __global MOE_DTYPE* x_tok = x + token_idx * HIDDEN_SIZE;
        for (int i = id_local; i < HIDDEN_SIZE; i += SUBGROUP_SIZE) {
            gate_val += (float)x_tok[i] * (float)shared_gate_gate_weight[i];
        }
        gate_val = sub_group_reduce_add(gate_val);
        if (id_local == 0) {
            shared_gate_out[token_idx] = (MOE_DTYPE)(1.0f / (1.0f + exp(-gate_val)));
        }
    }
#        else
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
#        endif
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
#        if MOE_W_VEC > 1
            FUNC_CALL(moe_w_rows4_gate_up)(up_weight, up_scale, up_zp, UP_ZP_INT4, UP_ZP_SIGNED,
                                           gate_weight, gate_scale, gate_zp, GATE_ZP_INT4, GATE_ZP_SIGNED,
                                           n0, INTERMEDIATE_SIZE, HIDDEN_SIZE, GATE_UP_GROUP_SIZE, x + token_idx * HIDDEN_SIZE, au, ag);
#        else
            FUNC_CALL(moe_w_rows4)(up_weight, up_scale, up_zp, n0, INTERMEDIATE_SIZE, HIDDEN_SIZE, GATE_UP_GROUP_SIZE, UP_ZP_INT4, UP_ZP_SIGNED, x + token_idx * HIDDEN_SIZE, au);
            FUNC_CALL(moe_w_rows4)(gate_weight, gate_scale, gate_zp, n0, INTERMEDIATE_SIZE, HIDDEN_SIZE, GATE_UP_GROUP_SIZE, GATE_ZP_INT4, GATE_ZP_SIGNED, x + token_idx * HIDDEN_SIZE, ag);
#        endif
        }
#        if N_BLOCK == 2
        {
            const float u0 = sub_group_reduce_add(au[0]);
            const float g0 = sub_group_reduce_add(ag[0]);
            const float u1 = sub_group_reduce_add(au[1]);
            const float g1 = sub_group_reduce_add(ag[1]);
            if (id_local == 0) {
                vstore2((half2)((half)((float)(half)u0 * MOE_GATE_ACT(g0)),
                                (half)((float)(half)u1 * MOE_GATE_ACT(g1))),
                        0, y + n0);
            }
        }
#        else
        unroll_for(int r = 0; r < N_BLOCK; r++) {
            const float u = sub_group_reduce_add(au[r]);
            const float g = sub_group_reduce_add(ag[r]);
            if (id_local == 0) {
                // rounded as y[n] = up, then y[n] *= act(gate)
                y[n0 + r] = (half)((float)(half)u * MOE_GATE_ACT(g));
            }
        }
#        endif
        return;
    }
#    else

#        if SHARED_EXPERT_ENABLE && SHARED_MIXED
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
#        endif

#        if UP_WEIGHT_DT == 0
    FUNC_CALL(gate_up_gemv_n2x_u4)(up_weight, up_scale, up_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, false, UP_ZP_INT4, UP_ZP_SIGNED);
#        elif UP_WEIGHT_DT == 1
    FUNC_CALL(gate_up_gemv_n2x_u8)(up_weight, up_scale, up_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, false, UP_ZP_SIGNED);
#        elif UP_WEIGHT_DT == 2
    FUNC_CALL(gate_up_gemv_n2x_f16)(up_weight, up_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, false);
#        endif
#        if GATE_WEIGHT_DT == 0
    FUNC_CALL(gate_up_gemv_n2x_u4)(gate_weight, gate_scale, gate_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, true, GATE_ZP_INT4, GATE_ZP_SIGNED);
#        elif GATE_WEIGHT_DT == 1
    FUNC_CALL(gate_up_gemv_n2x_u8)(gate_weight, gate_scale, gate_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, xg_sum, true, GATE_ZP_SIGNED);
#        elif GATE_WEIGHT_DT == 2
    FUNC_CALL(gate_up_gemv_n2x_f16)(gate_weight, gate_zp, y, INTERMEDIATE_SIZE, HIDDEN_SIZE, x2, true);
#        endif
#    endif
}

#elif DOWN_ENABLE

inline void FUNC(down_gemv_n2x_u4)(const __global uchar* weight,
                             __global half* scales,
                             __global uchar* zps,
                             MOE_DTYPE routing_weight_val,
                             __global half* y,
                             int N,
                             int K,
                             half* x2,
                             float* xg_sum,
                             const bool zp_int4,
                             const bool zp_signed) {
    int id_local = get_sub_group_local_id();
    int n_start = MOE_SG_UNIFORM_GID(2) * N_BLOCK;
    int n_end = n_start + N_BLOCK;

    unroll_for(int n = n_start; n < n_end; n += 2) {
        const __global uchar* B = weight + n * K / 2;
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
            y[n] = sum_all0 * routing_weight_val;
            y[n + 1] = sum_all1 * routing_weight_val;
        }
    }
}

inline void FUNC(down_gemv_n2x_u8)(const __global uchar* weight,
                             __global half* scales,
                             __global uchar* zps,
                             MOE_DTYPE routing_weight_val,
                             __global half* y,
                             int N,
                             int K,
                             half* x2,
                             float* xg_sum,
                             const bool zp_signed) {
    int id_local = get_sub_group_local_id();
    int n_start = get_global_id(2) * N_BLOCK;
    int n_end = n_start + N_BLOCK;

    unroll_for(int n = n_start; n < n_end; n += 2) {
        const __global uchar* B = weight + n * K;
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
            y[n] = sum_all0 * routing_weight_val;
            y[n + 1] = sum_all1 * routing_weight_val;
        }
    }
}

inline void FUNC(down_gemv_n2x_f16)(const __global half* weight, MOE_DTYPE routing_weight_val, __global half* y, int N, int K, half* x2) {
    int id_local = get_sub_group_local_id();
    int n_start = get_global_id(2) * N_BLOCK;
    int n_end = n_start + N_BLOCK;

    unroll_for(int n = n_start; n < n_end; n += 2) {
        const __global half* B = weight + n * K;
        float sum_all0 = 0;
        float sum_all1 = 0;
        unroll_for(int gk = 0; gk < K / FAKE_GROUP_SIZE; gk++) {

#    if ELEMS_PER_LANE == 4
            half2 sum0;
            half2 sum1;
            half4 a = as_half4(intel_sub_group_block_read_us4((const __global ushort*)x2 + gk * FAKE_GROUP_SIZE));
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
            half2 a = as_half2(intel_sub_group_block_read_us2((const __global ushort*)x2 + gk * FAKE_GROUP_SIZE));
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
            y[n] = sum_all0 * routing_weight_val;
            y[n + 1] = sum_all1 * routing_weight_val;
        }
    }
}

__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE))) KERNEL(mlp_down)(const __global int* expert_list,
                                                                           const __global MOE_WEI_DT* down_weight_addr,
                                                                           const __global MOE_SCALE_DT* down_scale_addr,
                                                                           const __global MOE_ZP_DT* down_zp_addr,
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
    x += flat_id * INTERMEDIATE_SIZE;
    y += flat_id * HIDDEN_SIZE;

#    if SHARED_EXPERT_ENABLE
    bool is_shared = (expert_slot == MAX_TOPK);
#    else
    bool is_shared = false;
#    endif
    const int shared_part = grid_slot - expert_slot;  // 0 .. MOE_SHARED_SPLIT - 1 of the shared expert, else 0

    const int expert_wei_size = MOE_EXPERT_WEI_BYTES(DOWN_WEIGHT_DT);
    const int expert_scale_size = INTERMEDIATE_SIZE * HIDDEN_SIZE / DOWN_GROUP_SIZE;  // f16 scale, dtype-independent
    const int down_zp_stride = MOE_EXPERT_ZP_BYTES(DOWN_ZP_INT4, DOWN_GROUP_SIZE);
    int expert_id = 0;

    // down, [INTERMEDIATE_SIZE, HIDDEN_SIZE]
    __global MOE_WEI_DT* weight;
    __global MOE_SCALE_DT* scales;
    __global MOE_ZP_DT* zps;

    if (!is_shared) {
        expert_id = expert_list[token_idx * MAX_TOPK + expert_slot];
        // down, [INTERMEDIATE_SIZE, HIDDEN_SIZE]
        weight = (__global MOE_WEI_DT*)(down_weight_addr + expert_id * expert_wei_size);
        scales = (__global MOE_SCALE_DT*)(down_scale_addr + expert_id * expert_scale_size);
        zps = (__global MOE_ZP_DT*)(down_zp_addr + expert_id * down_zp_stride);
    }
#    if SHARED_EXPERT_ENABLE
    else {
        weight = (__global MOE_WEI_DT*)shared_down_weight;
        scales = (__global MOE_SCALE_DT*)shared_down_scale;
        zps = (__global MOE_ZP_DT*)shared_down_zp;
    }
#    endif

#    if !DOWN_SPLIT && DOWN_GROUP_SIZE % FAKE_GROUP_SIZE != 0
    if (get_sub_group_id() == 0 && get_sub_group_local_id() == 0) {
        printf("DOWN_GROUP_SIZE(%d) and FAKE_GROUP_SIZE(%d) must divide one another", DOWN_GROUP_SIZE, FAKE_GROUP_SIZE);
    }
    return;
#    endif

    int N = HIDDEN_SIZE;
    int K = INTERMEDIATE_SIZE;

#    if !MOE_WIDE
    __local half x2[INTERMEDIATE_SIZE];
#if DOWN_XG_SUM
    __local float xg_sum[INTERMEDIATE_SIZE / FAKE_GROUP_SIZE];
#else
    __local float xg_sum[1];  // unused placeholder for function signature
#endif
#    endif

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
#        if !MOE_WIDE
    half* px = x + id_sg * FAKE_GROUP_SIZE;
    half* px2 = x2 + id_sg * FAKE_GROUP_SIZE;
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

    // Compute the routing weight for this (token, expert) work item.
    // routing_weights is compact [token_num * MAX_TOPK]; shared expert gate is separate.
#    if SHARED_EXPERT_ENABLE
    MOE_DTYPE routing_weight_val = is_shared ? shared_gate_in[token_idx] : routing_weights[token_idx * MAX_TOPK + expert_slot];
#    else
    MOE_DTYPE routing_weight_val = routing_weights[token_idx * MAX_TOPK + expert_slot];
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
#        if N_BLOCK == 4
        {
            const float v0 = sub_group_reduce_add(acc[0]);
            const float v1 = sub_group_reduce_add(acc[1]);
            const float v2 = sub_group_reduce_add(acc[2]);
            const float v3 = sub_group_reduce_add(acc[3]);
            if (id_local == 0) {
                vstore4((half4)((half)(v0 * routing_weight_val),
                                (half)(v1 * routing_weight_val),
                                (half)(v2 * routing_weight_val),
                                (half)(v3 * routing_weight_val)),
                        0, y + n0);
            }
        }
#        else
        unroll_for(int r = 0; r < N_BLOCK; r++) {
            const float v = sub_group_reduce_add(acc[r]);
            if (id_local == 0) {
                y[n0 + r] = v * routing_weight_val;
            }
        }
#        endif
        return;
    }
#    else

#        if SHARED_EXPERT_ENABLE && SHARED_MIXED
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
#        endif

#        if DOWN_WEIGHT_DT == 0
    FUNC_CALL(down_gemv_n2x_u4)(weight, scales, zps, routing_weight_val, y, N, K, x2, xg_sum, DOWN_ZP_INT4, DOWN_ZP_SIGNED);
#        elif DOWN_WEIGHT_DT == 1
    FUNC_CALL(down_gemv_n2x_u8)(weight, scales, zps, routing_weight_val, y, N, K, x2, xg_sum, DOWN_ZP_SIGNED);
#        elif DOWN_WEIGHT_DT == 2
    FUNC_CALL(down_gemv_n2x_f16)(weight, routing_weight_val, y, N, K, x2);
#        endif
#    endif
}

#else
__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE))) KERNEL(mlp_reduce)(const __global MOE_DTYPE* x,  // [token_num * REDUCE_COUNT, HIDDEN_SIZE]
#    if SHARED_EXPERT_INPUT
                                                                             const __global MOE_DTYPE* shared_x,  // [token_num, HIDDEN_SIZE]
#    endif
                                                                             __global MOE_DTYPE* y) {  // [token_num, HIDDEN_SIZE]
    // gws={token_num, HIDDEN_SIZE}, lws={1, largest multiple of SUBGROUP_SIZE that divides HIDDEN_SIZE and is <= min(max_wgs, 1024)}
    int token_idx = get_global_id(0);
    int n = get_global_id(1);
#    if SHARED_EXPERT_ENABLE
#        define REDUCE_COUNT (MAX_TOPK + 1)
#    else
#        define REDUCE_COUNT MAX_TOPK
#    endif
    half vals[REDUCE_COUNT];
    __attribute__((opencl_unroll_hint(REDUCE_COUNT))) for (int i = 0; i < REDUCE_COUNT; i++) {
        vals[i] = as_half(intel_sub_group_block_read_us((const __global ushort*)(x + (token_idx * REDUCE_COUNT + i) * HIDDEN_SIZE + n)));
    }
    float sum = 0.0f;
    unroll_for(int i = 0; i < REDUCE_COUNT; i++) {
        sum += (float)vals[i];
    }
#    if SHARED_EXPERT_INPUT
    // The shared expert computed by its own dispatches
    sum += (float)as_half(intel_sub_group_block_read_us((const __global ushort*)(shared_x + token_idx * HIDDEN_SIZE + n)));
#    endif
    intel_sub_group_block_write_us((__global ushort*)(y + token_idx * HIDDEN_SIZE + n), as_ushort((half)sum));
}
#endif
