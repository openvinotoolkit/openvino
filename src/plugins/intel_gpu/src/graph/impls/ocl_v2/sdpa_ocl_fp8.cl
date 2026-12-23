// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// PagedAttention PREFILL and MIXED on an e4m3 KV cache (docs/sdpa_ocl.md, "FP8 KV cache"). Every key, old or new, is read
// from the cache pages kv_cache_update has just written, and both matmuls run on e4m3 DPAS:
//   Q  e4m3 hi + lo per query with one multiplier m = f16(min(448 / amax, 65504)): hi = e4m3(f16(q m)), lo = e4m3(fma(q, m,
//      -hi)); S takes one DPAS on each (Q_LO 0, a debug switch, keeps hi only). Dequant 1 / m (0 for an all-zero row). Staged
//      once per workgroup.
//   K  e4m3 page rows, one f32 dequant scale per token in the comp array after the 16 rows.
//   P  exp2(s - max + 8) in [0, 256] -> f16 -> e4m3. The row sum carries the same 2^8, so O / l cancels it.
//   V  e4m3, static scale 1, VNNI-blocked pages (pa_kv_cache_update_ref.cl).
// Workgroup: WG_TQ queries of one head over all of their keys, PWK x PWQ subgroups with TK x TQ score tiles; the S*V step
// splits the value columns over PSV subgroups and the queries over the rest. Only devices with native e4m3 DPAS and
// conversions compile this (paged_attention::fp8_kv_cache_supported()).

#pragma OPENCL EXTENSION cl_intel_subgroup_matrix_multiply_accumulate : enable
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "include/batch_headers/common.cl"

char8 __attribute__((overloadable)) __builtin_spirv_ConvertFP16ToE4M3EXT(half8);
half8 __attribute__((overloadable)) __builtin_spirv_ConvertE4M3ToFP16EXT(char8);
float8 __attribute__((overloadable)) __spirv_SubgroupMatrixMultiplyAccumulateINTEL(int k, short8 a, int8 b, float8 c, int operands);
float __builtin_IB_atomic_max_local_f32(__local float *, float);

#define FP8_SG 16
#define FP8_ROWS 8                    // DPAS repeat count
#define FP8_DEPTH 32                  // e4m3 DPAS depth: 32 head dims (KQ) or 32 keys (S*V)
#define FP8_NSG (PWK * PWQ)
#define WG_TK (TK * PWK)              // keys per step
#define WG_TQ (TQ * PWQ)              // queries per workgroup
#define KB (TK / FP8_ROWS)            // 8-key DPAS blocks of a subgroup's keys
#define QB (TQ / FP8_SG)              // 16-query blocks of a subgroup's queries
#define WG_QB (WG_TQ / FP8_SG)
#define NWIN (K_HEAD_SIZE / FP8_DEPTH)
#define SV_SB (SVS / FP8_ROWS)        // 8-query row blocks of an S*V subgroup
#define SV_VB (SVV / FP8_SG)          // 16-column blocks of an S*V subgroup
#define PAGE PAGED_ATTENTION_BLOCK_SIZE
#define TILE_PAGES (WG_TK / PAGE)
#define K_PAGE_BYTES (ADJUSTED_K_HEAD_SIZE * PAGE)
#define V_PAGE_BYTES (ADJUSTED_V_HEAD_SIZE * PAGE)
#define Q_IN_REGS (K_HEAD_SIZE <= 128)  // the subgroup's Q operands (NWIN * QB blocks of 8 GRF) stay in registers
#define Q_AHEAD (Q_LO ? 1 : 2)          // otherwise the hi operands are read from local memory this many windows ahead of their DPAS
#define QLO_AHEAD (K_HEAD_SIZE > 256 ? 2 : 1)  // and the lo operands this many (docs/sdpa_ocl.md, "FP8 KV cache")
#define P_AHEAD 2                       // P operands are read this many key blocks ahead of their DPAS
#define K_AHEAD (Q_LO && Q_IN_REGS ? 2 : NWIN <= 8 ? NWIN : 8)  // K windows read ahead of their DPAS (docs/sdpa_ocl.md, "FP8 KV cache")
#define LONGEST_FIRST (K_HEAD_SIZE > 128)  // workgroups with the most keys first (docs/sdpa_ocl.md, "FP8 KV cache")
#define Q_PARTS (FP8_NSG / WG_QB)       // the Q staging splits the head dims into this many parts, one subgroup each
#define Q_PART_DIMS (K_HEAD_SIZE / Q_PARTS)

#if K_PAGE_BYTES != V_PAGE_BYTES
#error "sdpa_ocl_fp8.cl: K and V pages must have the same size"
#endif
#if PAGE != 16 || TK % PAGE || TK % 16 || TQ % FP8_SG || K_HEAD_SIZE % FP8_DEPTH || SVV % FP8_SG || SVS % FP8_ROWS ||      \
    SVV * PSV != V_HEAD_SIZE || SVS * (FP8_NSG / PSV) != WG_TQ || WG_TK % FP8_DEPTH || (SV_VB > 1 && SV_VB % 2) || NWIN % 2 || \
    FP8_NSG % WG_QB || Q_PART_DIMS % FP8_DEPTH || SVS % FP8_SG || Q_AHEAD > NWIN || QLO_AHEAD > NWIN ||                    \
    P_AHEAD > WG_TK / FP8_DEPTH || K_AHEAD % 2 || K_AHEAD > NWIN
#error "sdpa_ocl_fp8.cl: unsupported tiling"
#endif

#define DPAS_E4M3(a, b, c) __spirv_SubgroupMatrixMultiplyAccumulateINTEL(FP8_DEPTH, a, b, c, 0x4000 | 0x8000)
#define CVT8(h) as_uchar8(__builtin_spirv_ConvertFP16ToE4M3EXT(h))
#define BACK8(c) __builtin_spirv_ConvertE4M3ToFP16EXT(as_char8(c))

// P (f32) -> f16 -> e4m3, keys 0..3 / 4..7 of each lane packed into the two dwords of the result (the S_slm store layout).
// The e4m3 conversions write their bytes at stride 4 straight into place; from OpenCL C, IGC converts element-major and
// then interleaves the bytes with extra moves (docs/sdpa_ocl.md, "FP8 KV cache").
__attribute__((always_inline)) inline uint2 FUNC(p_e4m3_pack)(const float8 p) {
    uint2 u;
    __asm__ volatile("{\n"
                     ".decl OB v_type=G type=hf8 num_elts=128 align=wordx32 alias=<%0,0>\n"
                     ".decl PF v_type=G type=f num_elts=128 alias=<%1,0>\n"
                     ".decl TH v_type=G type=hf num_elts=256 align=wordx32\n"
                     "mov (M1_NM, 16) TH(0,0)<2> PF(0,0)<1;1,0>\n"
                     "mov (M1_NM, 16) TH(1,0)<2> PF(1,0)<1;1,0>\n"
                     "mov (M1_NM, 16) TH(2,0)<2> PF(2,0)<1;1,0>\n"
                     "mov (M1_NM, 16) TH(3,0)<2> PF(3,0)<1;1,0>\n"
                     "mov (M1_NM, 16) TH(4,0)<2> PF(4,0)<1;1,0>\n"
                     "mov (M1_NM, 16) TH(5,0)<2> PF(5,0)<1;1,0>\n"
                     "mov (M1_NM, 16) TH(6,0)<2> PF(6,0)<1;1,0>\n"
                     "mov (M1_NM, 16) TH(7,0)<2> PF(7,0)<1;1,0>\n"
                     "mov (M1_NM, 16) OB(0,0)<4> TH(0,0)<2;1,0>\n"
                     "mov (M1_NM, 16) OB(0,1)<4> TH(1,0)<2;1,0>\n"
                     "mov (M1_NM, 16) OB(0,2)<4> TH(2,0)<2;1,0>\n"
                     "mov (M1_NM, 16) OB(0,3)<4> TH(3,0)<2;1,0>\n"
                     "mov (M1_NM, 16) OB(1,0)<4> TH(4,0)<2;1,0>\n"
                     "mov (M1_NM, 16) OB(1,1)<4> TH(5,0)<2;1,0>\n"
                     "mov (M1_NM, 16) OB(1,2)<4> TH(6,0)<2;1,0>\n"
                     "mov (M1_NM, 16) OB(1,3)<4> TH(7,0)<2;1,0>\n"
                     "}\n"
                     : "=rw"(u)
                     : "rw"(p));
    return u;
}

// Byte mask of a VNNI-4 dword (keys 4u .. 4u + 3) keeping the first `real` keys of a page. Branch-free: uniform branches
// in the masked pass make IGC allocate registers for the whole kernel in a slower mode (docs/sdpa_ocl.md).
inline uint FUNC(fp8_key_mask)(const int real, const int u) {
    const int r = clamp(real - 4 * u, 0, 4);
    const uint m = 0xFFFFFFFFu >> ((32 - 8 * r) & 31);
    return select(0u, m, (uint)(r > 0));
}

#if BIDIR_MASK
// Image-group bounds over token_type_ids (indices within the subsequence's new tokens), as sdpa_ocl_mask.cl: subgroup-uniform
// scans 16 entries at a time. End (exclusive) of the group holding token t, never above q.
inline int FUNC(fp8_group_end)(const global int *token_type_ids, const int t, const int q, const int lane) {
    int end = t + 1;
    while (end < q) {
        const int chunk_end = min(q, end + FP8_SG);
        const int idx = end + lane;
        const int first = sub_group_reduce_min(idx < chunk_end && token_type_ids[idx] != 1 ? idx : INT_MAX);
        if (first != INT_MAX)
            return first;
        end = chunk_end;
    }
    return end;
}
// Start of the group holding token t.
inline int FUNC(fp8_group_begin)(const global int *token_type_ids, const int t, const int lane) {
    int begin = t;
    while (begin > 0) {
        const int chunk_begin = max(0, begin - FP8_SG);
        const int idx = chunk_begin + lane;
        const int last = sub_group_reduce_max(idx < begin && token_type_ids[idx] != 1 ? idx : -1);
        if (last >= 0)
            return last + 1;
        begin = chunk_begin;
    }
    return begin;
}
#endif

__attribute__((intel_reqd_sub_group_size(FP8_SG)))
__attribute__((reqd_work_group_size(FP8_SG, FP8_NSG, 1)))
KERNEL(sdpa_ocl_fp8)(OPTIONAL_SHAPE_INFO_ARG
                     const global half *Q,
                     const global uchar *key_cache,
                     const global uchar *value_cache,
                     global half *A,
#if !HAS_CONST_SCALE
                     const global SCALE_DATA_T *scale_ptr,
#endif
                     const global int *meta) {
    // Device copy of the subsequence metadata (paged_attention_opt.cpp, fp8_meta_ints()): the inputs it comes from may sit in
    // host memory, which this kernel would otherwise read once per key tile.
    const global int *subsequence_begins = meta + meta[0];
    const global int *past_lens = meta + meta[1];
    const global int *block_indices_begins = meta + meta[2];
    const global int *block_indices = meta + meta[3];
    const global int *blocked_indexes_start_and_gws_mapping = meta + meta[4];
#if LONGEST_FIRST
    // In dispatch order, the query blocks from the last one (most keys) to the first, all heads of a block together.
    const uint wg_linear = get_group_id(1) * get_num_groups(0) + get_group_id(0);
    const uint query_block_idx = (get_num_groups(0) - 1 - wg_linear / get_num_groups(1)) << 1;
    const int head = wg_linear % get_num_groups(1);
#else
    const uint query_block_idx = get_group_id(0) << 1;
    const int head = get_group_id(1);
#endif
    const uint block_start_pos = blocked_indexes_start_and_gws_mapping[query_block_idx];
    const uint seq = blocked_indexes_start_and_gws_mapping[query_block_idx + 1];
    const int subsequence_begin = subsequence_begins[seq];
    const int q = subsequence_begins[seq + 1] - subsequence_begin;
    const int past_len = past_lens[seq];
    const int k = past_len + q;
    const int wg_q0 = (int)block_start_pos - subsequence_begin;  // first query of the workgroup, within the subsequence
    const int base_block_index = block_indices_begins[seq];

    const int kv_head = head / KV_GROUP_SIZE;
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int sg_k = sg % PWK, sg_q = sg / PWK;                     // score tile: keys sg_k * TK, queries sg_q * TQ
    const int sg_j0 = (sg % PSV) * SVV, sg_i0 = (sg / PSV) * SVS;  // S*V tile: value columns sg_j0, queries sg_i0

#if HAS_CONST_SCALE
    const float scale_log2 = (float)(SCALE_VAL) * 1.4426950408889634f;
#else
    const float scale_log2 = (float)scale_ptr[0] * 1.4426950408889634f;
#endif

    const uint ldq = K_HEAD_SIZE * HEADS_NUM + INPUT0_PAD_BEFORE_FEATURE_NUM + INPUT0_PAD_AFTER_FEATURE_NUM;
    const uint lda = V_HEAD_SIZE * HEADS_NUM;
    Q += (size_t)(subsequence_begin + wg_q0) * ldq + head * K_HEAD_SIZE + INPUT0_PAD_BEFORE_FEATURE_NUM;
    A += (size_t)(subsequence_begin + wg_q0) * lda + head * V_HEAD_SIZE;
    const int rows = min(q - wg_q0, WG_TQ);  // real queries of this workgroup
#if BIDIR_MASK
    // token_type_ids from the device metadata: one entry per new token of all subsequences, indexed within the subsequence
    // ([0, q); key = past_len + index). Count 0 (an empty tensor) means no image tokens.
    const bool bidir = meta[9] > 0;
    const global int *token_type_ids = meta + meta[8] + subsequence_begin;
#endif

    local uint Q_slm[K_HEAD_SIZE / 4 * WG_TQ];
#if Q_LO
    local uint Qlo_slm[K_HEAD_SIZE / 4 * WG_TQ];
#endif
    local uint S_slm[WG_TK * WG_TQ / 4];
    local float Sq_slm[WG_TQ];
    local half qamax_slm[Q_PARTS][WG_TQ];
    // The running max by tile parity: a subgroup may still read tile t's while another one updates tile t + 1's, so a tile
    // needs no barrier at its end.
    local float S_max_slm[2][WG_TQ];
    local float alpha_slm[WG_TQ];
    local float S_sum_slm[WG_TQ * PWK];

    for (int i = sg * FP8_SG + lane; i < WG_TQ; i += FP8_NSG * FP8_SG) {
        S_max_slm[0][i] = -INFINITY;
        S_max_slm[1][i] = -INFINITY;
    }

    // ---- Q staging over all subgroups: query block sg % WG_QB, head-dim part sg / WG_QB, lane = query (2D transposed block
    // reads of 16 dims where the layout allows; rows at/past `rows` read as 0). The parts' amax meet in local memory.
    {
        const int qb = sg % WG_QB, hh = sg / WG_QB;
        half16 h[Q_PART_DIMS / 16];
        #pragma unroll
        for (int t = 0; t < Q_PART_DIMS / 16; ++t) {
#if Q_BLOCK2D
            uint8 r;
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)Q, K_HEAD_SIZE * (int)sizeof(half), rows, ldq * (int)sizeof(half),
                                                               (int2)(hh * (Q_PART_DIMS / 2) + t * 8, qb * FP8_SG), (private uint *)&r);
            h[t] = as_half16(r);
#else
            const int query = qb * FP8_SG + lane;
            h[t] = query < rows ? vload16(0, Q + (size_t)query * ldq + hh * Q_PART_DIMS + t * 16) : (half16)0;
#endif
        }
        half amax = 0;
        #pragma unroll
        for (int t = 0; t < Q_PART_DIMS / 16; ++t) {
            amax = fmax(amax, fmax(fmax(fmax(fabs(h[t].s0), fabs(h[t].s1)), fmax(fabs(h[t].s2), fabs(h[t].s3))),
                                   fmax(fmax(fabs(h[t].s4), fabs(h[t].s5)), fmax(fabs(h[t].s6), fabs(h[t].s7)))));
            amax = fmax(amax, fmax(fmax(fmax(fabs(h[t].s8), fabs(h[t].s9)), fmax(fabs(h[t].sa), fabs(h[t].sb))),
                                   fmax(fmax(fabs(h[t].sc), fabs(h[t].sd)), fmax(fabs(h[t].se), fabs(h[t].sf)))));
        }
        qamax_slm[hh][qb * FP8_SG + lane] = amax;
        barrier(CLK_LOCAL_MEM_FENCE);
        half amax_q = qamax_slm[0][qb * FP8_SG + lane];
        #pragma unroll
        for (int p = 1; p < Q_PARTS; ++p)
            amax_q = fmax(amax_q, qamax_slm[p][qb * FP8_SG + lane]);
        const float amaxf = (float)amax_q;
        const half m = amaxf > 0.0f ? (half)fmin(448.0f / amaxf, 65504.0f) : (half)1.0f;
        if (hh == 0)
            Sq_slm[qb * FP8_SG + lane] = amaxf > 0.0f ? 1.0f / (float)m : 0.0f;
        // VNNI-4 B operands, one 8-dword block per 32-dim window: hi, and lo from the unrounded product q m - hi. The explicit
        // fma keeps lo independent of whether the compiler contracts f16(q m) - hi.
        #pragma unroll
        for (int w = 0; w < Q_PART_DIMS / FP8_DEPTH; ++w) {
#if Q_LO
            const half8 x0 = h[2 * w].lo * m, x1 = h[2 * w].hi * m, x2 = h[2 * w + 1].lo * m, x3 = h[2 * w + 1].hi * m;
            const uchar8 c0 = CVT8(x0), c1 = CVT8(x1), c2 = CVT8(x2), c3 = CVT8(x3);
            const uchar16 a = (uchar16)(c0, c1);
            const uchar16 b = (uchar16)(c2, c3);
#else  // the hi-only form of the kernel before Q hi + lo (IGC schedules the key loop differently with the form above)
            const uchar16 a = (uchar16)(CVT8(h[2 * w].lo * m), CVT8(h[2 * w].hi * m));
            const uchar16 b = (uchar16)(CVT8(h[2 * w + 1].lo * m), CVT8(h[2 * w + 1].hi * m));
#endif
            intel_sub_group_block_write8(&Q_slm[((hh * (Q_PART_DIMS / FP8_DEPTH) + w) * WG_QB + qb) * 8 * FP8_SG], (uint8)(as_uint4(a), as_uint4(b)));
#if Q_LO
            const uchar16 al = (uchar16)(CVT8(fma(h[2 * w].lo, (half8)m, -BACK8(c0))), CVT8(fma(h[2 * w].hi, (half8)m, -BACK8(c1))));
            const uchar16 bl = (uchar16)(CVT8(fma(h[2 * w + 1].lo, (half8)m, -BACK8(c2))), CVT8(fma(h[2 * w + 1].hi, (half8)m, -BACK8(c3))));
            intel_sub_group_block_write8(&Qlo_slm[((hh * (Q_PART_DIMS / FP8_DEPTH) + w) * WG_QB + qb) * 8 * FP8_SG], (uint8)(as_uint4(al), as_uint4(bl)));
#endif
        }
    }

    float S_max_tile[QB], S_sum_tile[QB];
    float8 A_tile[SV_SB][SV_VB];
    #pragma unroll
    for (int r = 0; r < SV_SB; ++r)
        #pragma unroll
        for (int cd = 0; cd < SV_VB; ++cd)
            A_tile[r][cd] = (float8)0.0f;

    // Causal: the last query of the workgroup sees keys up to past_len + wg_q0 + rows - 1.
#if BIDIR_MASK
    // An image group is bidirectional: a query in one also sees the group's later keys, up to the end of the group holding the
    // workgroup's last query.
    int k_end = min(k, past_len + wg_q0 + rows);
    if (bidir && token_type_ids[wg_q0 + rows - 1] == 1)
        k_end = max(k_end, past_len + FUNC_CALL(fp8_group_end)(token_type_ids, wg_q0 + rows - 1, q, lane));
#else
    const int k_end = min(k, past_len + wg_q0 + rows);
#endif
#if SLIDING_WINDOW_SIZE
    // The window keeps keys in (query - SLIDING_WINDOW_SIZE, query]: the first tile holds the first key of the first query.
    #if BIDIR_MASK
    // An image group also keeps its earlier keys: the window starts at the start of the group its first key falls into.
    int win_begin = max(0, past_len + wg_q0 - SLIDING_WINDOW_SIZE + 1);
    if (bidir && win_begin > past_len && token_type_ids[win_begin - past_len] == 1)
        win_begin = past_len + FUNC_CALL(fp8_group_begin)(token_type_ids, win_begin - past_len, lane);
    const int k_begin = win_begin / WG_TK * WG_TK;
    #else
    const int k_begin = max(0, past_len + wg_q0 - SLIDING_WINDOW_SIZE + 1) / WG_TK * WG_TK;
    #endif
#else
    const int k_begin = 0;
#endif
#if BIDIR_MASK
    // The query's own image group [grp_lo, grp_hi) in key coordinates, empty for a text token: the masked pass keeps its keys.
    // The scans stop at the keys this workgroup visits.
    int grp_lo[QB], grp_hi[QB];
    #pragma unroll
    for (int qb = 0; qb < QB; ++qb) {
        const int query = wg_q0 + sg_q * TQ + qb * FP8_SG + lane;
        int lo = 0, hi = 0;
        if (bidir && query < q && token_type_ids[query] == 1) {
            lo = query;
            while (lo > max(0, k_begin - past_len) && token_type_ids[lo - 1] == 1)
                --lo;
            hi = query + 1;
            while (hi < k_end - past_len && token_type_ids[hi] == 1)
                ++hi;
            lo += past_len;
            hi += past_len;
        }
        grp_lo[qb] = lo;
        grp_hi[qb] = hi;
    }
#endif
    // Block index of page `lane` of a key tile (lanes 0 .. TILE_PAGES - 1), loaded two tiles ahead; a page whose first key is
    // at/past k takes block 0, which exists.
    int blk_cur = lane < TILE_PAGES && k_begin + lane * PAGE < k ? block_indices[base_block_index + k_begin / PAGE + lane] : 0;
    int blk_nx = lane < TILE_PAGES && k_begin + WG_TK + lane * PAGE < k ? block_indices[base_block_index + k_begin / PAGE + TILE_PAGES + lane] : 0;
    barrier(CLK_LOCAL_MEM_FENCE);

    // The query's dequant scale with the softmax scale, in log2 units. With a positive scale it is applied after the max and
    // inside the exp's FMA; an all-zero query (scale 0) then takes FLT_MIN, so that a masked -inf stays -inf.
    float sq[QB];
    #pragma unroll
    for (int qb = 0; qb < QB; ++qb) {
        sq[qb] = Sq_slm[(sg_q * QB + qb) * FP8_SG + lane] * scale_log2;
#if SCALE_POSITIVE
        sq[qb] = fmax(sq[qb], FLT_MIN);
#endif
        S_max_tile[qb] = -INFINITY;
        S_sum_tile[qb] = 0.0f;
    }
#if Q_IN_REGS
    int8 qB[NWIN][QB];
    #pragma unroll
    for (int w = 0; w < NWIN; ++w)
        #pragma unroll
        for (int qb = 0; qb < QB; ++qb)
            qB[w][qb] = as_int8(intel_sub_group_block_read8(&Q_slm[(w * WG_QB + sg_q * QB + qb) * 8 * FP8_SG]));
#if Q_LO
    // The lo operands too, used by the clear pass. Keeping them through the masked pass as well makes IGC allocate registers
    // for the whole kernel in a slower mode, so that pass reads them from local memory per tile.
    int8 qL[NWIN][QB];
    #pragma unroll
    for (int w = 0; w < NWIN; ++w)
        #pragma unroll
        for (int qb = 0; qb < QB; ++qb)
            qL[w][qb] = as_int8(intel_sub_group_block_read8(&Qlo_slm[(w * WG_QB + sg_q * QB + qb) * 8 * FP8_SG]));
#endif
#endif

    // Two passes over the key tiles: first those where no key is masked for any query of the workgroup (every key real and
    // at/before the first query), then the rest. Unrolled, so the first copy carries no mask code at all.
    const int k_clear = min(k_end, ((past_len + wg_q0 + 1) / WG_TK) * WG_TK);
#if SLIDING_WINDOW_SIZE
    // With a window, clear tiles also keep every key for the last query (from the first tile whose first key is in its
    // window on), and masked tiles lie on both sides of them. The tiles still run in key order, which the running max and the
    // P rounding depend on: segment 0 (masked), 1 (clear), 2 (masked), each running only its copy. The segment loop stays
    // rolled, so there are still two copies (three would exceed the unroller's size limit and leave the mask code in all).
    const int k_wclear = clamp((max(0, past_len + wg_q0 + rows - SLIDING_WINDOW_SIZE) + WG_TK - 1) / WG_TK * WG_TK, k_begin, k_clear);
    #pragma unroll 1
    for (int seg = 0; seg < 3; ++seg)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass)
    for (int k0 = pass ? (seg == 0 ? k_begin : k_clear) : k_wclear; k0 < (pass ? (seg == 0 ? k_wclear : seg == 2 ? k_end : 0) : seg == 1 ? k_clear : 0);
         k0 += WG_TK) {
#else
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass)
    for (int k0 = pass ? k_clear : 0; k0 < (pass ? k_end : k_clear); k0 += WG_TK) {
#endif
        const int mbuf = (k0 / WG_TK) & 1;
        // Byte offset of page `lane` of this tile (K and V pages have the same size: k and v head sizes are equal).
        const ulong page_lane = ((ulong)blk_cur * KV_HEADS_NUM + kv_head) * K_PAGE_BYTES;
        blk_cur = blk_nx;
        {
            const int key = k0 + 2 * WG_TK + lane * PAGE;
            blk_nx = lane < TILE_PAGES && key < k ? block_indices[base_block_index + key / PAGE] : 0;
        }
        // ---- S = K^T Q for this subgroup's TK keys (TK / 16 pages) and TQ queries.
        const int key_base = k0 + sg_k * TK;
        float8 S_tile[KB][QB];
        #pragma unroll
        for (int mb = 0; mb < KB; ++mb)
            #pragma unroll
            for (int qb = 0; qb < QB; ++qb)
                S_tile[mb][qb] = 0.0f;
#if Q_IN_REGS && Q_LO
        int8 qLt[NWIN][QB];  // this tile's lo operands
        #pragma unroll
        for (int w = 0; w < NWIN; ++w)
            #pragma unroll
            for (int qb = 0; qb < QB; ++qb)
                qLt[w][qb] = pass == 0 ? qL[w][qb] : as_int8(intel_sub_group_block_read8(&Qlo_slm[(w * WG_QB + sg_q * QB + qb) * 8 * FP8_SG]));
#endif
        size_t k_page[TK / PAGE];
        #pragma unroll
        for (int p = 0; p < TK / PAGE; ++p)
            k_page[p] = sub_group_broadcast(page_lane, sg_k * (TK / PAGE) + p);
        // The K reads of the tile, two 32-dim windows per message (16 rows x 2 x 32 bytes: four A operands): the first K_AHEAD
        // windows up front, then the per-key K scales; the rest K_AHEAD windows ahead of their DPAS.
        ushort8 a_all[NWIN][KB];
        #pragma unroll
        for (int w = 0; w < K_AHEAD; w += 2)
            #pragma unroll
            for (int p = 0; p < TK / PAGE; ++p) {
                ushort8 t4[4];
                intel_sub_group_2d_block_read_8b_16r32x2c((global void *)(key_cache + k_page[p]), K_HEAD_SIZE, PAGE, K_HEAD_SIZE,
                                                          (int2)(w * FP8_DEPTH, 0), (private ushort *)t4);
                a_all[w][p * 2] = t4[0];
                a_all[w][p * 2 + 1] = t4[1];
                a_all[w + 1][p * 2] = t4[2];
                a_all[w + 1][p * 2 + 1] = t4[3];
            }
        float8 sk[KB];
        #pragma unroll
        for (int mb = 0; mb < KB; ++mb)
            sk[mb] = vload8(0, (const global float *)(key_cache + k_page[mb / 2] + K_HEAD_SIZE * PAGE) + (mb % 2) * 8);
#if !Q_IN_REGS
        // The hi reads, then the lo ones: interleaved per window, they gave IGC a slower schedule (docs/sdpa_ocl.md).
        int8 qB[NWIN][QB];
        #pragma unroll
        for (int w = 0; w < Q_AHEAD; ++w)
            #pragma unroll
            for (int qb = 0; qb < QB; ++qb)
                qB[w][qb] = as_int8(intel_sub_group_block_read8(&Q_slm[(w * WG_QB + sg_q * QB + qb) * 8 * FP8_SG]));
#if Q_LO
        int8 qL[NWIN][QB];
        #pragma unroll
        for (int w = 0; w < QLO_AHEAD; ++w)
            #pragma unroll
            for (int qb = 0; qb < QB; ++qb)
                qL[w][qb] = as_int8(intel_sub_group_block_read8(&Qlo_slm[(w * WG_QB + sg_q * QB + qb) * 8 * FP8_SG]));
#endif
#endif
        #pragma unroll
        for (int w = 0; w < NWIN; ++w) {
            if (w % 2 == 0 && w + K_AHEAD < NWIN)
                #pragma unroll
                for (int p = 0; p < TK / PAGE; ++p) {
                    ushort8 t4[4];
                    intel_sub_group_2d_block_read_8b_16r32x2c((global void *)(key_cache + k_page[p]), K_HEAD_SIZE, PAGE, K_HEAD_SIZE,
                                                              (int2)((w + K_AHEAD) * FP8_DEPTH, 0), (private ushort *)t4);
                    a_all[w + K_AHEAD][p * 2] = t4[0];
                    a_all[w + K_AHEAD][p * 2 + 1] = t4[1];
                    a_all[w + K_AHEAD + 1][p * 2] = t4[2];
                    a_all[w + K_AHEAD + 1][p * 2 + 1] = t4[3];
                }
#if !Q_IN_REGS
            if (w + Q_AHEAD < NWIN)
                #pragma unroll
                for (int qb = 0; qb < QB; ++qb)
                    qB[w + Q_AHEAD][qb] = as_int8(intel_sub_group_block_read8(&Q_slm[((w + Q_AHEAD) * WG_QB + sg_q * QB + qb) * 8 * FP8_SG]));
#if Q_LO
            if (w + QLO_AHEAD < NWIN)
                #pragma unroll
                for (int qb = 0; qb < QB; ++qb)
                    qL[w + QLO_AHEAD][qb] = as_int8(intel_sub_group_block_read8(&Qlo_slm[((w + QLO_AHEAD) * WG_QB + sg_q * QB + qb) * 8 * FP8_SG]));
#endif
#endif
            #pragma unroll
            for (int mb = 0; mb < KB; ++mb)
                #pragma unroll
                for (int qb = 0; qb < QB; ++qb)
                    S_tile[mb][qb] = DPAS_E4M3(as_short8(a_all[w][mb]), qB[w][qb], S_tile[mb][qb]);
#if !Q_IN_REGS && Q_LO
            #pragma unroll
            for (int mb = 0; mb < KB; ++mb)
                #pragma unroll
                for (int qb = 0; qb < QB; ++qb)
                    S_tile[mb][qb] = DPAS_E4M3(as_short8(a_all[w][mb]), qL[w][qb], S_tile[mb][qb]);
#endif
        }
#if Q_IN_REGS && Q_LO
        // The lo DPAS after all hi ones: IGC chains each accumulator's DPAS, and this order is faster than hi and lo by window.
        #pragma unroll
        for (int w = 0; w < NWIN; ++w)
            #pragma unroll
            for (int mb = 0; mb < KB; ++mb)
                #pragma unroll
                for (int qb = 0; qb < QB; ++qb)
                    S_tile[mb][qb] = DPAS_E4M3(as_short8(a_all[w][mb]), qLt[w][qb], S_tile[mb][qb]);
#endif

        // ---- This subgroup's V reads of the tile, issued now so that they arrive during the softmax. A V page is VNNI-blocked
        // (pa_kv_cache_update_ref.cl): the 16 columns of block cb take 256 contiguous bytes, dword u of lane c holding keys
        // 4u .. 4u + 3 of column 16 cb + c, so one block read per page gives this subgroup's SV_VB B-operand blocks.
        uint vraw[WG_TK / FP8_DEPTH][SV_VB][8];
        #pragma unroll
        for (int cp = 0; cp < WG_TK / FP8_DEPTH; ++cp)
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const global uint *vp = (const global uint *)(value_cache + sub_group_broadcast(page_lane, cp * 2 + p)) + (sg_j0 / FP8_SG) * 64;
                #pragma unroll
                for (int cd = 0; cd < SV_VB; cd += 2) {
#if SV_VB == 1
                    const uint4 vt = intel_sub_group_block_read4(vp);
#else
                    const uint8 vt = intel_sub_group_block_read8(vp + cd * 64);
#endif
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        vraw[cp][cd][p * 4 + u] = vt[u];
#if SV_VB > 1
                        vraw[cp][cd + 1][p * 4 + u] = vt[4 + u];
#endif
                    }
                }
            }

        // ---- Dequant, causal mask and the running max.
        #pragma unroll
        for (int qb = 0; qb < QB; ++qb) {
            const int query_pos0 = past_len + wg_q0 + sg_q * TQ + qb * FP8_SG;  // the block's first query
            const int query_pos = query_pos0 + lane;
            // Uniform: every key of the block is real and at/before the block's first query (and in the window of its last).
#if SLIDING_WINDOW_SIZE
            const bool clear = pass == 0 ||
                               (key_base + TK - 1 <= query_pos0 && key_base + TK <= k && key_base + SLIDING_WINDOW_SIZE > query_pos0 + FP8_SG - 1);
#else
            const bool clear = pass == 0 || (key_base + TK - 1 <= query_pos0 && key_base + TK <= k);
#endif
            float8 lmax8 = (float8)(-INFINITY);
            #pragma unroll
            for (int mb = 0; mb < KB; ++mb) {
#if SCALE_POSITIVE
                float8 s = S_tile[mb][qb] * sk[mb];
#else
                float8 s = S_tile[mb][qb] * sk[mb] * sq[qb];
#endif
                if (!clear) {
                    #pragma unroll
                    for (int mm = 0; mm < 8; ++mm) {
                        const int key = key_base + mb * 8 + mm;
#if SLIDING_WINDOW_SIZE
                        if (key > query_pos || key >= k || key + SLIDING_WINDOW_SIZE <= query_pos)
#else
                        if (key > query_pos || key >= k)
#endif
#if BIDIR_MASK
                            if (key < grp_lo[qb] || key >= grp_hi[qb])
#endif
                            s[mm] = -INFINITY;
                    }
                }
                lmax8 = fmax(lmax8, s);
                S_tile[mb][qb] = s;
            }
            float lmax = fmax(fmax(fmax(lmax8.s0, lmax8.s1), fmax(lmax8.s2, lmax8.s3)), fmax(fmax(lmax8.s4, lmax8.s5), fmax(lmax8.s6, lmax8.s7)));
#if SCALE_POSITIVE
            lmax *= sq[qb];
#endif
            // The other parity buffer holds a max two tiles old: fold in this subgroup's running max.
            lmax = fmax(lmax, S_max_tile[qb]);
            __builtin_IB_atomic_max_local_f32(&S_max_slm[mbuf][sg_q * TQ + qb * FP8_SG + lane], lmax);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // ---- P = exp2(s - max + 8) -> e4m3 rows of FP8_DEPTH keys in S_slm; alpha for the S*V subgroups.
        #pragma unroll
        for (int qb = 0; qb < QB; ++qb) {
            const int q_local = sg_q * TQ + qb * FP8_SG + lane;
            const float m_new = S_max_slm[mbuf][q_local];
            // A row with no real key so far keeps max -inf: its P is 0 and alpha 1.
            const float m_use = m_new == -INFINITY ? 0.0f : m_new;
            const float alpha = native_exp2(S_max_tile[qb] - m_use);
            S_max_tile[qb] = m_new;
            float psum = 0.0f;
            #pragma unroll
            for (int mb = 0; mb < KB; ++mb) {
#if SCALE_POSITIVE
                const float8 p = native_exp2(S_tile[mb][qb] * sq[qb] - (m_use - 8.0f));
#else
                const float8 p = native_exp2(S_tile[mb][qb] - (m_use - 8.0f));
#endif
                psum += ((p.s0 + p.s1) + (p.s2 + p.s3)) + ((p.s4 + p.s5) + (p.s6 + p.s7));
                const int key_local = sg_k * TK + mb * 8;
                const int off = ((key_local / FP8_DEPTH) * WG_TQ + q_local) * FP8_DEPTH + key_local % FP8_DEPTH;  // bytes
                vstore2(FUNC_CALL(p_e4m3_pack)(p), 0, &S_slm[off / 4]);
            }
            S_sum_tile[qb] = S_sum_tile[qb] * alpha + psum;
            if (sg_k == 0)
                alpha_slm[q_local] = alpha;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // ---- O = alpha O + P V for this subgroup's SVS queries x SVV columns.
        float8 A1[SV_SB][SV_VB];
        #pragma unroll
        for (int r = 0; r < SV_SB; ++r)
            #pragma unroll
            for (int cd = 0; cd < SV_VB; ++cd)
                A1[r][cd] = 0.0f;
        short8 pA[WG_TK / FP8_DEPTH][SV_SB];
        #pragma unroll
        for (int cp = 0; cp < P_AHEAD; ++cp)
            #pragma unroll
            for (int r = 0; r < SV_SB; ++r)
                pA[cp][r] = as_short8(intel_sub_group_block_read_us8((local ushort *)S_slm + (cp * WG_TQ + sg_i0 + r * FP8_ROWS) * (FP8_DEPTH / 2)));
        #pragma unroll
        for (int cp = 0; cp < WG_TK / FP8_DEPTH; ++cp) {
            if (cp + P_AHEAD < WG_TK / FP8_DEPTH)
                #pragma unroll
                for (int r = 0; r < SV_SB; ++r)
                    pA[cp + P_AHEAD][r] =
                        as_short8(intel_sub_group_block_read_us8((local ushort *)S_slm + ((cp + P_AHEAD) * WG_TQ + sg_i0 + r * FP8_ROWS) * (FP8_DEPTH / 2)));
            // The 32 keys of this block are two pages; a key at/past k was never written (an e4m3 NaN times P = 0 is NaN in
            // the DPAS), so the masked pass clears its bytes. The mask keeps every byte of a real key, so it is applied to all
            // tiles of that pass without a branch.
            int v_real[2];
            #pragma unroll
            for (int p = 0; p < 2; ++p)
                v_real[p] = clamp(k - (k0 + cp * FP8_DEPTH + p * PAGE), 0, PAGE);
            #pragma unroll
            for (int cd = 0; cd < SV_VB; ++cd) {
                uint vb[8];
                #pragma unroll
                for (int p = 0; p < 2; ++p)
                    #pragma unroll
                    for (int u = 0; u < 4; ++u)
                        vb[p * 4 + u] = pass != 0 ? vraw[cp][cd][p * 4 + u] & FUNC_CALL(fp8_key_mask)(v_real[p], u) : vraw[cp][cd][p * 4 + u];
                const int8 vbi = as_int8((uint8)(vb[0], vb[1], vb[2], vb[3], vb[4], vb[5], vb[6], vb[7]));
                #pragma unroll
                for (int r = 0; r < SV_SB; ++r)
                    A1[r][cd] = DPAS_E4M3(pA[cp][r], vbi, A1[r][cd]);
            }
        }
        #pragma unroll
        for (int r = 0; r < SV_SB; ++r) {
            const float8 al = vload8(0, &alpha_slm[sg_i0 + r * FP8_ROWS]);
            #pragma unroll
            for (int cd = 0; cd < SV_VB; ++cd)
                A_tile[r][cd] = A_tile[r][cd] * al + A1[r][cd];
        }
    }

    // ---- O / l, l summed over the PWK key subgroups.
    #pragma unroll
    for (int qb = 0; qb < QB; ++qb)
        S_sum_slm[(sg_q * TQ + qb * FP8_SG + lane) * PWK + sg_k] = S_sum_tile[qb];
    barrier(CLK_LOCAL_MEM_FENCE);
    // 1 / l of row sg_i0 + 16 j + lane in lane `lane`, then broadcast per row.
    float inv_lane[SVS / FP8_SG];
    #pragma unroll
    for (int j = 0; j < SVS / FP8_SG; ++j) {
        float l = 0.0f;
        #pragma unroll
        for (int p = 0; p < PWK; ++p)
            l += S_sum_slm[(sg_i0 + j * FP8_SG + lane) * PWK + p];
        inv_lane[j] = l > 0.0f ? native_recip(l) : 0.0f;
    }
    #pragma unroll
    for (int r = 0; r < SV_SB; ++r) {
        float8 inv_l;
        #pragma unroll
        for (int i = 0; i < FP8_ROWS; ++i)
            inv_l[i] = sub_group_broadcast(inv_lane[(r * FP8_ROWS + i) / FP8_SG], (r * FP8_ROWS + i) % FP8_SG);
        #pragma unroll
        for (int cd = 0; cd < SV_VB; ++cd) {
#if A_BLOCK2D
            // 8 rows x 16 columns per 2D block write; rows at/past `rows` fall outside the surface and are not written.
            ushort8 oh = as_ushort8(convert_half8(A_tile[r][cd] * inv_l));
            intel_sub_group_2d_block_write_16b_8r16x1c((global void *)A, V_HEAD_SIZE * (int)sizeof(half), rows, lda * (int)sizeof(half),
                                                       (int2)(sg_j0 + cd * FP8_SG, sg_i0 + r * FP8_ROWS), (private ushort *)&oh);
#else
            const float8 o = A_tile[r][cd] * inv_l;
            #pragma unroll
            for (int i = 0; i < FP8_ROWS; ++i) {
                const int row = sg_i0 + r * FP8_ROWS + i;
                if (row < rows)
                    A[(size_t)row * lda + sg_j0 + cd * FP8_SG + lane] = (half)o[i];
            }
#endif
        }
    }
}
