// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Q staging and K tile loaders for sdpa_ocl.cl. Included once, by sdpa_ocl.cl only.

// One Q_slm chunk: the 16 queries from query_base by the DPAS_K channels of depth tile db, packed as
// the KQ B operand (8 dwords per lane, lane == query). q_pack is the caller's loop variable: a
// helper-local vector changes register allocation ("Kernel helpers" in the docs).
#if PA_K_PERMUTED
// u4 (PA_K_PERMUTED): Q adopts the K page's permuted depth labelling (see
// PA_K_U4_CHANNEL), paid here once per workgroup instead of per k0 tile. A chunk spans its 32-channel
// window, read as two halves w0/w1, and q_pack dword j takes half `par` of dwords 2j and 2j+1, i.e.
// channels (win+4j+par, win+4j+2+par).
SDPA_OCL_INLINE void FUNC(q_chunk_u4)(__private uint8 *q_pack, const __global QRY_DATA_T *Q, const int QD_w,
                                      const int QD_h, const int QD_p, const uint ldq, const int q, const int d,
                                      const int query_base, const int db, const size_t lane) {
    const int u4_win = PA_K_U4_WIN(db);
    const int u4_par = PA_K_U4_PAR(db);
    uint8 w0, w1;
#if USE_2D_BLOCK_IO_Q
    if (query_base + SUBGROUP_SIZE <= q && u4_win + 2 * DPAS_K <= d) {
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (global void *)Q, QD_w, QD_h, QD_p,
            (int2)(u4_win / 2, query_base), (private uint *)&w0);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (global void *)Q, QD_w, QD_h, QD_p,
            (int2)(u4_win / 2 + DPAS_K / 2, query_base), (private uint *)&w1);
    } else
#endif
    {
        const int query = query_base + lane;
        ushort16 qv0 = (ushort16)0;
        ushort16 qv1 = (ushort16)0;
        if (query < q) {
            const global ushort *q_row = (const global ushort *)(Q + (size_t)query * ldq + u4_win);
            if (u4_win + 2 * DPAS_K <= d) {
                qv0 = vload16(0, q_row);
                qv1 = vload16(1, q_row);
            } else {
                #pragma unroll
                for (int head_offset = 0; head_offset < DPAS_K; ++head_offset) {
                    if (u4_win + head_offset < d)
                        qv0[head_offset] = q_row[head_offset];
                    if (u4_win + DPAS_K + head_offset < d)
                        qv1[head_offset] = q_row[DPAS_K + head_offset];
                }
            }
        }
        w0 = as_uint8(as_short16(qv0));
        w1 = as_uint8(as_short16(qv1));
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint a = (j < 4) ? w0[2 * j] : w1[2 * (j - 4)];
        const uint b = (j < 4) ? w0[2 * j + 1] : w1[2 * (j - 4) + 1];
        (*q_pack)[j] = u4_par ? ((a >> 16) | (b & 0xFFFF0000u)) : ((a & 0x0000FFFFu) | (b << 16));
    }
}
#else
SDPA_OCL_INLINE void FUNC(q_chunk)(__private uint8 *q_pack, const __global QRY_DATA_T *Q, const int QD_w,
                                   const int QD_h, const int QD_p, const uint ldq, const int q, const int d,
                                   const int query_base, const int db, const size_t lane) {
    const int head_base = db * DPAS_K;
#if USE_2D_BLOCK_IO_Q
    if (query_base + SUBGROUP_SIZE <= q && head_base + DPAS_K <= d) {
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (global void *)Q, QD_w, QD_h, QD_p,
            (int2)(head_base / 2, query_base), (private uint *)q_pack);
    } else
#endif
    {
        const int query = query_base + lane;
        ushort16 qv = (ushort16)0;
        if (query < q) {
            if (head_base + DPAS_K <= d) {
                qv = vload16(0, (global ushort *)(Q + (size_t)query * ldq + head_base));
            } else {
                #pragma unroll
                for (int head_offset = 0; head_offset < DPAS_K; ++head_offset) {
                    if (head_base + head_offset < d) {
                        qv[head_offset] = as_ushort(Q[(size_t)query * ldq + head_base + head_offset]);
                    }
                }
            }
        }
        *q_pack = as_uint8(as_short16(qv));
    }
}
#endif

// ---- Per-k0-tile K hoists: everything the K tile reads need that depends only on the key, loaded
// once per k0 tile instead of per (depth tile, key).

#if KV_COMP_PER_CHANNEL
// Plain SDPA, per-channel compression (see KV_K_BIAS). Lane l of K depth tile db carries channel K_COMP_CHANNEL(db, l),
// and dword j of a Q_slm chunk holds the channels of lanes 2j (low half) and 2j + 1 (high half) in both labellings
// (q_chunk(), q_chunk_u4()). The comp offset of channel ch: KEY_COMP_OFF(0, 0, 0, ch) from k_ch_base; NEG_X5 == 1
// (negative control) takes the neighbouring channel's scale and zp.
#  if NEG_X5 == 1
#    define K_COMP_CH_OFF(ch) KEY_COMP_OFF(0, 0, 0, (ch) ^ 1)
#  else
#    define K_COMP_CH_OFF(ch) KEY_COMP_OFF(0, 0, 0, (ch))
#  endif
#endif

#if KV_COMP_PER_CHANNEL && !SG8
// The SG16 fold (SG8 dequantizes K instead, k_tile_dword_ch()).

// Q chunk of depth tile db times the K scale of each channel, rounded to half once (the K/V dequantization before an
// uncompressed SDPA rounds k * scale instead): the scale is per channel, i.e. per element of the contraction. Channels
// at/past d get scale 0 (their Q is 0 anyway). db may be a runtime value (the staging loop deals tiles round-robin).
SDPA_OCL_INLINE void FUNC(q_fold_k_scale)(OPTIONAL_SHAPE_INFO_ARG __private uint8 *q_pack,
                                          const __global KEY_ATTR_SCALES_DATA_T *K_scales, const uint k_ch_base,
                                          const int d, const int db, const int lane_i) {
    const int ch = K_COMP_CHANNEL(db, lane_i);
    const half sc = (ch < d) ? K_COMP_SCALE_TO_HALF(K_scales[k_ch_base + K_COMP_CH_OFF(ch)]) : (half)0.0h;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const half2 s2 = (half2)(sub_group_broadcast(sc, 2 * j), sub_group_broadcast(sc, 2 * j + 1));
        (*q_pack)[j] = as_uint(as_half2((*q_pack)[j]) * s2);
    }
}

// Per-query score offset of the folded K: sum over the channels of q'_d * (zp_d + KV_K_BIAS), with q' the scaled Q the
// KQ DPAS reads from Q_slm, so the offset cancels exactly what the widened codes add (a product of two halves is exact in
// float). zp + KV_K_BIAS is kept in float: in half a non-integer zp would round. One value per lane (query) of each of
// this subgroup's query blocks, computed once per workgroup.
SDPA_OCL_INLINE void FUNC(k_comp_query_offset)(OPTIONAL_SHAPE_INFO_ARG __private float *k_off, const local uint *Q_slm,
    #if KEY_ZERO_POINTS
                                               const __global KEY_ATTR_ZP_DATA_T *K_zp,
    #endif
                                               const uint k_ch_base, const int d, const size_t sg_j0_kq, const int lane_i) {
    #pragma unroll
    for (int qb = 0; qb < kq_query_blocks; ++qb)
        k_off[qb] = 0.0f;
    for (int db = 0; db < DKS_ACTIVE; ++db) {
        const int ch = K_COMP_CHANNEL(db, lane_i);
    #if KEY_ZERO_POINTS
        const float zb = (ch < d) ? convert_float(K_zp[k_ch_base + K_COMP_CH_OFF(ch)]) + KV_K_BIAS : 0.0f;
    #else
        const float zb = (ch < d) ? KV_K_BIAS : 0.0f;
    #endif
        #pragma unroll
        for (int qb = 0; qb < kq_query_blocks; ++qb) {
            const uint8 qw = intel_sub_group_block_read8((const local uint *)&Q_slm[Q_SLM_OFF(db, sg_j0_kq / SUBGROUP_SIZE + qb)]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const half2 q2 = as_half2(qw[j]);
                k_off[qb] += convert_float(q2.s0) * sub_group_broadcast(zb, 2 * j) + convert_float(q2.s1) * sub_group_broadcast(zb, 2 * j + 1);
            }
        }
    }
}
#elif defined(KV_COMPRESSED) && !KV_COMP_PER_CHANNEL
// Plain SDPA: per-token K scale and zp of the keys key_base + ii * SUBGROUP_SIZE + lane, one 16-wide
// load each. Kept in half for the bias-trick dequant: zp absorbs the widen bias (+1152.0h), so a byte
// dequants as (as_half(0x6480 ^ byte) - (zp + 1152)) * scale. Keys at/past k get scale 0.
SDPA_OCL_INLINE void FUNC(k_comp_per_key)(OPTIONAL_SHAPE_INFO_ARG __private half *k_scale_lane,
                                          __private half *k_zpb_lane,
                                          const __global KEY_ATTR_SCALES_DATA_T *K_scales,
                                          const __global KEY_ATTR_ZP_DATA_T *K_zp, const uint k_comp_base,
                                          const int key_base, const int k, const size_t lane) {
    #pragma unroll
    for (int ii = 0; ii < kq_sg_tile_keys / SUBGROUP_SIZE; ++ii) {
        const int sc_key = key_base + ii * SUBGROUP_SIZE + lane;
        const uint sc_off = k_comp_base + KEY_COMP_OFF(0, 0, sc_key, 0);
        k_scale_lane[ii] = (sc_key < k) ? K_COMP_SCALE_TO_HALF(K_scales[sc_off]) : (half)0.0f;
        #if INPUT0_IS_BF16
        k_zpb_lane[ii] = (sc_key < k) ? convert_half(K_zp[sc_off]) : (half)0.0f;
        #else
        k_zpb_lane[ii] = (sc_key < k) ? (convert_half(K_zp[sc_off]) + (half)1152.0h) : (half)1152.0h;
        #endif
    }
}
#endif

#if IS_PA_MIXED
#if HAS_CHUNK_TABLE
// Global KV chunk table (see kv_chunk_table.hpp), viewed as u64 slots: [0] magic, [1] L, [2] C_max, [3] live chunks,
// [4] granule_shift, [5] live granules, [6] D_max; the u32 granule directory starts at slot 16 and is followed by the
// per-layer K/V chunk base pointers. The header constants are loaded once per kernel: (max_chunks, granule_shift, slot
// of the per-layer chunk pointer arrays).
SDPA_OCL_INLINE uint4 FUNC(pa_load_chunk_hdr)(const __global ulong *table) {
    const uint max_chunks = (uint)table[2];
    const uint granule_shift = (uint)table[4];
    const uint max_granules = (uint)table[6];
    const uint ptr_slot = 16u + ((max_granules + 1u) >> 1);
    // .w: slot of the u32 chunk_end[] array, which follows every layer's K / V chunk pointers.
    return (uint4)(max_chunks, granule_shift, ptr_slot, ptr_slot + (uint)table[1] * 2u * max_chunks);
}

// A chunk maps the dense global blocks [first_blk, first_blk + nblk) linearly onto its own storage, so each call site (K,
// V) remembers the last chunk it touched: later blocks of that chunk resolve as `off0 + (gbid - first_blk) * stride` without
// any dependent global load. Only a block outside the remembered range reads the directory, chunk_end[] and the chunk pointer.
// One type per stage (FUNC() suffix): the PREFILL and MIXED stages are compiled into one program, and two anonymous
// struct typedefs of the same name are different types.
typedef struct {
    uint first_blk;  // first global block of the remembered chunk
    uint nblk;       // its block count (0: nothing remembered yet)
    long off0;       // element offset of its first block from the chunk-0 pointer
} FUNC(pa_chunk_memo_t);

// The page (PA_PAGE_T, see sdpa_ocl_config.cl) of global block gbid: its element offset from the chunk-0 pointer `ref`.
SDPA_OCL_INLINE long FUNC(pa_chunk_page)(const __global ulong *table, const uint4 hdr, const uint layer, const uint is_value,
                                         const uint gbid, const ulong ref, const long esize, const long block_stride,
                                         __private FUNC(pa_chunk_memo_t) *memo) {
    const uint rel = gbid - memo->first_blk;
    if (rel < memo->nblk) {
        return memo->off0 + (long)rel * block_stride;
    }
    const __global uint *directory = (const __global uint *)(table + 16);
    const uint granule = gbid >> hdr.y;
    const uint entry = directory[granule];
    const uint chunk = entry >> 20;
    const uint granule_in_chunk = entry & 0xFFFFFu;
    const uint chunk_end = ((const __global uint *)(table + hdr.w))[chunk];
    const ulong base = table[hdr.z + (ulong)layer * 2u * hdr.x + (is_value ? hdr.x : 0u) + chunk];
    memo->first_blk = (granule - granule_in_chunk) << hdr.y;
    memo->nblk = min((chunk_end - (granule - granule_in_chunk)) << hdr.y, 0xFFFFFFFFu / (uint)block_stride);
    memo->off0 = ((long)(base - ref)) / esize;
    const uint local_block = (granule_in_chunk << hdr.y) | (gbid & ((1u << hdr.y) - 1u));
    return memo->off0 + (long)local_block * block_stride;
}

// Pages of n global blocks gb[] (bit i of `valid` clear: page 0). All block ids are loaded by the caller first, so the
// index loads overlap; the common case, every block inside the chunk the memo already holds, is then straight-line
// (no branch between an index load and its use). Any other block takes the resolving path.
SDPA_OCL_INLINE void FUNC(pa_chunk_pages)(__private long *pages, const __private uint *gb, const uint valid, const int n,
                                          const __global ulong *table, const uint4 hdr, const uint layer, const uint is_value,
                                          const ulong ref, const long esize, const long block_stride,
                                          __private FUNC(pa_chunk_memo_t) *memo) {
    const uint first = memo->first_blk, nblk = memo->nblk;
    const long off0 = memo->off0;
    // An invalid block carries gb == first (rel 0), so it can neither miss nor need a test.
    uint max_rel = 0;
    #pragma unroll
    for (int i = 0; i < n; ++i)
        max_rel = max(max_rel, gb[i] - first);
    if (max_rel < nblk) {
        // memo->nblk is capped so that rel * block_stride fits 32 bits (see pa_chunk_page).
        #pragma unroll
        for (int i = 0; i < n; ++i)
            pages[i] = ((valid >> i) & 1u) ? off0 + (long)((gb[i] - first) * (uint)block_stride) : 0;
    } else {
        #pragma unroll
        for (int i = 0; i < n; ++i)
            pages[i] = ((valid >> i) & 1u)
                ? FUNC_CALL(pa_chunk_page)(table, hdr, layer, is_value, gb[i], ref, esize, block_stride, memo) : 0;
    }
}
#endif

// block_indices[] entry of each DPAS row-block (an 8-aligned row-block never straddles a 16-key
// page). A row-block at/past k -- key_base can run past k on the last k0 tile -- takes page 0, so the
// lookup stays inside this subsequence's blocks.
SDPA_OCL_INLINE void FUNC(pa_k_pages)(__private PA_PAGE_T *k_page, const __global INPUT3_TYPE *block_indices,
                                      const uint base_block_index, const int key_base, const int k PA_CHUNK_PARAMS) {
#if HAS_CHUNK_TABLE
    uint gb[kq_key_blocks];
    uint valid = 0;
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        const int mb_key0 = key_base + mb * DPAS_ROWS;
        const bool v = mb_key0 < k;
        gb[mb] = v ? block_indices[base_block_index + mb_key0 / PAGED_ATTENTION_BLOCK_SIZE] : pa_k_memo->first_blk;
        valid |= v ? (1u << mb) : 0u;
    }
    FUNC_CALL(pa_chunk_pages)(k_page, gb, valid, kq_key_blocks, kv_chunk_table, pa_chunk_hdr, kv_layer_idx, 0u, (ulong)K,
                              (long)sizeof(KEY_DATA_T), (long)KV_HEADS_NUM * PA_K_PAGE_STRIDE, pa_k_memo);
#else
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        const int mb_key0 = key_base + mb * DPAS_ROWS;
        k_page[mb] = (mb_key0 < k) ? PA_K_PAGE_OF(block_indices[base_block_index + mb_key0 / PAGED_ATTENTION_BLOCK_SIZE])
                                   : (PA_PAGE_T)0;
    }
#endif
}

#if IS_PA_K_BY_CHANNEL
// BY_CHANNEL comp is indexed by CHANNEL, and the KQ A operand is K with lane == head dim, so a
// channel's (scale, zp) is a plain per-lane scalar: no sub_group_broadcast in the dequant, unlike
// BY_TOKEN's per-key comp. The pairs are interleaved, so one uint block read at dword db *
// SUBGROUP_SIZE gives lane L channel db * DPAS_K + L. Two guards, both mandatory:
//  - a tile reaching past K_HEAD_SIZE (a partial last tile, or u4's even-rounded DKS_ACTIVE) must
//    not read past the comp region, which is exactly K_HEAD_SIZE dwords;
//  - a key group at/past k had its page clamped to 0, whose comp bytes are arbitrary: sc = zp = 0
//    keeps the dequant finite, and a NaN would survive the -INFINITY mask (NaN + -INFINITY is NaN).
SDPA_OCL_INLINE void FUNC(pa_k_comp_by_channel)(__private half (*k_pa_sc_ch)[DKS_ACTIVE],
                                                __private half (*k_pa_zp_ch)[DKS_ACTIVE],
                                                const __global KEY_DATA_T *K, const __private PA_PAGE_T *k_page,
                                                const size_t b0_kv, const int key_base, const int k,
                                                const size_t lane, const int lane_i) {
    #pragma unroll
    for (int kg = 0; kg < kq_sg_tile_keys / SUBGROUP_SIZE; ++kg) {
        const global uint *k_comp_ch = (const global uint *)(
            K + PA_K_PAGE_OFF(k_page[kg * (SUBGROUP_SIZE / DPAS_ROWS)], b0_kv) +
            PA_K_COMP_OFF);
        const bool sc_valid = (key_base + kg * SUBGROUP_SIZE) < k;
    #if IS_PA_K_U4
        // u4: tiles 2g and 2g+1 want the comp of channels (win + 2L) and (win + 2L + 1), which are
        // adjacent, so one uint2 per lane covers the pair -- one coalesced 128-byte span. Same two
        // guards as i8.
        #pragma unroll
        for (int g = 0; g < DKS_ACTIVE / 2; ++g) {
            const int u4_win = g * (2 * DPAS_K);
            uint2 pair2 = (uint2)(0u, 0u);
            if (u4_win + 2 * DPAS_K <= K_HEAD_SIZE) {
                if (sc_valid)
                    pair2 = vload2(lane, k_comp_ch + u4_win);
            } else {
                const int c0 = u4_win + 2 * lane_i;
                pair2.s0 = (sc_valid && c0 < K_HEAD_SIZE) ? k_comp_ch[c0] : 0u;
                pair2.s1 = (sc_valid && c0 + 1 < K_HEAD_SIZE) ? k_comp_ch[c0 + 1] : 0u;
            }
            const half2 sc_zp0 = as_half2(pair2.s0);
            const half2 sc_zp1 = as_half2(pair2.s1);
            k_pa_sc_ch[kg][2 * g + 0] = sc_zp0.s0;
            k_pa_zp_ch[kg][2 * g + 0] = sc_zp0.s1;
            k_pa_sc_ch[kg][2 * g + 1] = sc_zp1.s0;
            k_pa_zp_ch[kg][2 * g + 1] = sc_zp1.s1;
        }
    #else
        #pragma unroll
        for (int db = 0; db < DKS_ACTIVE; ++db) {
            uint pair = 0u;
            if (db < K_HEAD_SIZE / DPAS_K) {
                pair = sc_valid ? intel_sub_group_block_read(k_comp_ch + db * SUBGROUP_SIZE) : 0u;
            } else if (db * DPAS_K + lane_i < K_HEAD_SIZE) {
                pair = sc_valid ? k_comp_ch[db * SUBGROUP_SIZE + lane] : 0u;
            }
            const half2 sc_zp = as_half2(pair);
            k_pa_sc_ch[kg][db] = sc_zp.s0;
            k_pa_zp_ch[kg][db] = sc_zp.s1;
        }
    #endif
    }
}
#elif IS_PA_KV_COMPRESSED
// BY_TOKEN comp: per-key scale/zp, indexed by token only, loaded once per page with one 16-wide load
// each (lane L = token L; a 16-key group is exactly one page). The dequant takes each key's value
// with a sub_group_broadcast at a constant lane, which folds into the consumer. Keys at/past k get
// sc = zp = 0: their comp bytes were never written and could be NaN, and the block reads have no
// per-key guard to discard them.
SDPA_OCL_INLINE void FUNC(pa_k_comp_by_token)(__private half *k_pa_sc_lane, __private half *k_pa_zp_lane,
                                              const __global KEY_DATA_T *K, const __private PA_PAGE_T *k_page,
                                              const size_t b0_kv, const int key_base, const int k,
                                              const size_t lane, const int lane_i) {
    #pragma unroll
    for (int kg = 0; kg < kq_sg_tile_keys / SUBGROUP_SIZE; ++kg) {
        const global half *k_comp = (const global half *)(
            K + PA_K_PAGE_OFF(k_page[kg * (SUBGROUP_SIZE / DPAS_ROWS)], b0_kv) +
            PA_K_COMP_OFF);
        const bool sc_valid = (key_base + kg * SUBGROUP_SIZE + lane_i) < k;
#if PAGED_ATTENTION_BLOCK_SIZE > SUBGROUP_SIZE
        // A page holds PAGED_ATTENTION_BLOCK_SIZE / SUBGROUP_SIZE key groups; group kg reads its own token slice
        // (without this, group 1 of a 16-token page re-reads tokens 0..7 at SG8).
#if defined(NEG_SG8) && NEG_SG8 == 19
        // Negative control: that bug, every group reads tokens 0..7.
        const int kg_tok0 = 0;
#else
        const int kg_tok0 = (kg * SUBGROUP_SIZE) % PAGED_ATTENTION_BLOCK_SIZE;
#endif
        k_pa_sc_lane[kg] = sc_valid ? k_comp[kg_tok0 + lane] : (half)0.0h;
        k_pa_zp_lane[kg] = sc_valid ? k_comp[PAGED_ATTENTION_BLOCK_SIZE + kg_tok0 + lane] : (half)0.0h;
#else
        k_pa_sc_lane[kg] = sc_valid ? k_comp[lane] : (half)0.0h;
        k_pa_zp_lane[kg] = sc_valid ? k_comp[PAGED_ATTENTION_BLOCK_SIZE + lane] : (half)0.0h;
#endif
    }
}
#endif

#if USE_1D_BLOCK_IO_K_PA_U4
// Whole u4 page per key group in PA_PAGE_READS uc16 reads, hoisted out of the db loop: the page bytes
// do not depend on db (a byte is a channel pair). The host only enables it where block2d cannot reach
// (u4 rows of 16 or 32 bytes), which keeps the live page small. A group at/past k reads page 0, which
// is always allocated.
SDPA_OCL_INLINE void FUNC(pa_k_page_read_1d)(__private uchar16 (*k_pg)[PA_PAGE_READS(PA_K_ROW_ELEMS)],
                                             const __global KEY_DATA_T *K, const __private PA_PAGE_T *k_page,
                                             const size_t b0_kv) {
    #pragma unroll
    for (int kg = 0; kg < kq_sg_tile_keys / SUBGROUP_SIZE; ++kg) {
        const global uchar *k_pg_base = (const global uchar *)(
            K + PA_K_PAGE_OFF(k_page[kg * (SUBGROUP_SIZE / DPAS_ROWS)], b0_kv));
        #pragma unroll
        for (int r = 0; r < PA_PAGE_READS(PA_K_ROW_ELEMS); ++r)
            k_pg[kg][r] = intel_sub_group_block_read_uc16(k_pg_base + r * PA_PAGE_RD_BYTES);
    }
}
#endif
#endif

// ---- K tile of one depth tile db: k_raw[mb] is the KQ A operand of DPAS row-block mb (lane == head
// dim, element == key). Scratch arrays (kt, kw) belong to the caller ("Kernel helpers" in the docs).

#if (USE_2D_BLOCK_IO_KV && !IS_PA_MIXED) || (PA_CUR_KV_F16 && !PA_K_PERMUTED && !SG8)
// f16 [key, head] surface (the K input, or MIXED's Kc) whose row key - y_sub holds key. The _16r
// builtin returns 16 key rows (2 row-blocks), so issue one read per 16-key group: with
// kq_sg_tile_keys == 32 a single read would leave k_raw[2..3] uninitialised.
SDPA_OCL_INLINE void FUNC(k_tile_b2d16)(__private ushort8 *k_raw, const __global void *surf, const int w, const int h,
                                        const int p, const int x0, const int db, const int key_base,
                                        const int y_sub) {
    #pragma unroll
    for (int kg = 0; kg < kq_sg_tile_keys / SUBGROUP_SIZE; ++kg) {
        intel_sub_group_2d_block_read_16b_16r16x1c(
            (global void *)surf, w, h, p,
            (int2)(x0 + db * DPAS_K, key_base + kg * SUBGROUP_SIZE - y_sub),
            (private ushort *)&k_raw[kg * (SUBGROUP_SIZE / DPAS_ROWS)]);
    }
}
#endif

#if USE_2D_BLOCK_IO_K_I8 && KV_COMP_PER_CHANNEL
// Per-channel int8 K: the read of k_tile_i8_b2d below (lane = head dim, 4 consecutive keys per uint), widened only (the
// scale and zp are folded, see KV_K_BIAS). Keys at/past k read as 0 (the surface ends at k) and are masked.
SDPA_OCL_INLINE void FUNC(k_tile_i8_b2d_ch)(__private ushort8 *k_raw, __private uint *kt, const __global KEY_DATA_T *K,
                                            const int KD_w, const int KD_h, const int KD_p, const int key_base, const int db) {
    intel_sub_group_2d_block_read_transform_8b_32r16x1c(
        (global void *)K, KD_w, KD_h, KD_p,
        (int2)(db * DPAS_K, key_base), (private uint *)&kt[0]);
    #pragma unroll
    for (int u = 0; u < kq_sg_tile_keys / 4; ++u) {
        const uint w = kt[u];
        #pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            const int krel = u * 4 + bb;
            k_raw[krel / 8][krel % 8] = as_ushort(I8_WIDE(w, bb * 8));
        }
    }
}
#endif

#if USE_2D_BLOCK_IO_K_U4
// Packed 4-bit K (PLAIN_KV_U4) via the 8-bit transform read of the packed rows: a read at byte PA_K_U4_WIN(db) / 2 hands
// lane L byte L of the tile pair's 16-byte window, i.e. channels win + 2L and win + 2L + 1, with 4 consecutive keys per
// uint. Depth tile db takes nibble PA_K_U4_PAR(db) of it: channel PA_K_U4_CHANNEL(db, L), the permuted labelling Q was
// staged in (q_chunk_u4), so the tile pair (2g, 2g + 1) shares one read, issued on the even tile into the caller's kt.
// Widened only, as k_tile_i8_b2d_ch. NEG_X5 == 3 (negative control) swaps the nibbles.
SDPA_OCL_INLINE void FUNC(k_tile_u4_b2d)(__private ushort8 *k_raw, __private uint *kt, const __global KEY_DATA_T *K,
                                         const int KD_w, const int KD_h, const int KD_p, const int key_base, const int db) {
    if ((db & 1) == 0) {
        intel_sub_group_2d_block_read_transform_8b_32r16x1c(
            (global void *)K, KD_w, KD_h, KD_p,
            (int2)(PA_K_U4_WIN(db) / 2, key_base), (private uint *)&kt[0]);
    }
#if NEG_X5 == 3
    const uint nsh = PA_K_U4_PAR(db) ? 0u : 4u;
#else
    const uint nsh = PA_K_U4_PAR(db) ? 4u : 0u;
#endif
    #pragma unroll
    for (int u = 0; u < kq_sg_tile_keys / 4; ++u) {
        const uint w = kt[u];
        #pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            const int krel = u * 4 + bb;
            k_raw[krel / 8][krel % 8] = as_ushort(PLAIN_K_U4_WIDE(w, bb * 8 + nsh));
        }
    }
}
#endif

#if USE_2D_BLOCK_IO_K_I8 && !KV_COMP_PER_CHANNEL
// Plain-SDPA int8 K via the 8-bit VNNI-transform read: row-major [key, head] read at (x = db *
// DPAS_K, y = key_base) gives lane = head with 4 consecutive keys per uint, no shuffle. One read spans
// 32 keys, of which this subgroup uses kq_sg_tile_keys (kq_sg_tile_keys / 4 uints). Bias-trick
// dequant, all in half: shift+mask each key byte, widen as as_half(0x6480 ^ byte) == byte + 1152,
// then subtract the folded (zp + 1152) and multiply by the scale.
SDPA_OCL_INLINE void FUNC(k_tile_i8_b2d)(__private ushort8 *k_raw, __private uint *kt, const __global KEY_DATA_T *K,
                                         const int KD_w, const int KD_h, const int KD_p,
                                         const __private half *k_scale_lane, const __private half *k_zpb_lane,
                                         const int key_base, const int db) {
    intel_sub_group_2d_block_read_transform_8b_32r16x1c(
        (global void *)K, KD_w, KD_h, KD_p,
        (int2)(db * DPAS_K, key_base), (private uint *)&kt[0]);
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb)
        k_raw[mb] = (ushort8)0;
    #pragma unroll
    for (int u = 0; u < kq_sg_tile_keys / 4; ++u) {
        const uint w = kt[u];
        #pragma unroll
        for (int bb = 0; bb < 4; ++bb) {
            const int krel = u * 4 + bb;           // key's subgroup-local index 0..kq_sg_tile_keys-1
#if INPUT0_IS_BF16
            const float wide = convert_float(as_char((uchar)((w >> (bb * 8)) & 0xFFu)));
            const float k_sc = convert_float(sub_group_broadcast(k_scale_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE));
            const float k_zpb = convert_float(sub_group_broadcast(k_zpb_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE));
            const float deq_k = (wide - k_zpb) * k_sc;
            k_raw[krel / 8][krel % 8] = _convert_bfloat16_as_ushort(deq_k);
#else
            const ushort wbits = (ushort)0x6480 ^ (ushort)((w >> (bb * 8)) & 0xFFu);
            const half wide = as_half(wbits);
            const half k_sc = sub_group_broadcast(k_scale_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE);
            const half k_zpb = sub_group_broadcast(k_zpb_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE);
            const half deq_k = (wide - k_zpb) * k_sc;
            k_raw[krel / 8][krel % 8] = as_ushort(deq_k);
#endif
        }
    }
}
#endif

#if IS_PA_MIXED && USE_2D_BLOCK_IO_K_PA && !PA_K_WIDE_READS
// Token-major f16 K page: a [PAGED_ATTENTION_BLOCK_SIZE keys, K_HEAD_SIZE] row-major tile, the [key,
// head] geometry of k_tile_b2d16 with the page as the surface and K_HEAD_SIZE as the pitch. One read
// covers one 16-key page, so loop per key group and take its page from k_page[] (indexed per
// row-block). The height is clamped to the keys the page holds: slots at/past k were never written,
// and a NaN from one would survive the masked-out score. A group entirely at/past k (height <= 0 is
// not a legal read) is zero-filled; reachable because key_base can run past k on the last k0 tile.
SDPA_OCL_INLINE void FUNC(pa_k_tile_b2d16)(__private ushort8 *k_raw, const __global KEY_DATA_T *K,
                                           const __private PA_PAGE_T *k_page, const size_t b0_kv, const int key_base,
                                           const int k, const int d, const int db) {
    #pragma unroll
    for (int kg = 0; kg < kq_sg_tile_keys / SUBGROUP_SIZE; ++kg) {
        const int kg_key0 = key_base + kg * SUBGROUP_SIZE;
        const int kg_mb = kg * (SUBGROUP_SIZE / DPAS_ROWS);
        const int kp_rows = PA_PAGE_ROWS(k, kg_key0);
        if (kp_rows > 0) {
            // PA_K_PAGE_STRIDE by value (the config #if proves the ADJUSTED_* collapse here), spelled out:
            // the compiler strength-reduces the two groupings differently at non-power-of-two heads.
            const global half *Kp =
                (const global half *)(K + PA_K_PAGE_OFF_SPELLED(k_page[kg_mb], b0_kv));
            const int KP_w = d * (int)sizeof(half);
            const int KP_p = K_HEAD_SIZE * (int)sizeof(half);
            intel_sub_group_2d_block_read_16b_16r16x1c(
                (global void *)Kp, KP_w, kp_rows, KP_p,
                (int2)(db * DPAS_K, 0), (private ushort *)&k_raw[kg_mb]);
        } else {
            #pragma unroll
            for (int mb = 0; mb < SUBGROUP_SIZE / DPAS_ROWS; ++mb)
                k_raw[kg_mb + mb] = (ushort8)0;
        }
    }
}
#endif

#if IS_PA_MIXED && USE_2D_BLOCK_IO_K_PA && PA_K_WIDE_READS
// pa_k_tile_b2d16 with two depth tiles per 16b_16r16x2c read and PA_K_WIDE_TILES / 2 reads in flight: on
// db % PA_K_WIDE_TILES == 0 each key group reads tiles db..db + PA_K_WIDE_TILES - 1 into its entries of the caller's
// k_wide (per read block-major: the first tile's 16 key rows, then the second's), and the following depth tiles take their
// rows from there ("Token-major f16 page" in the docs). Same height clamp and zero fill; columns past d come back zero
// from the surface width, so a head size that ends inside a group needs no special case.
SDPA_OCL_INLINE void FUNC(pa_k_tile_b2d16_pair)(__private ushort8 *k_raw, __private ushort8 *k_wide,
                                                const __global KEY_DATA_T *K, const __private PA_PAGE_T *k_page,
                                                const size_t b0_kv, const int key_base, const int k, const int d,
                                                const int db) {
    // k_wide entries per key group: PA_K_WIDE_TILES depth tiles x two row-blocks.
    const int kw_kg = PA_K_WIDE_TILES * (SUBGROUP_SIZE / DPAS_ROWS);
    #pragma unroll
    for (int kg = 0; kg < kq_sg_tile_keys / SUBGROUP_SIZE; ++kg) {
        const int kg_mb = kg * (SUBGROUP_SIZE / DPAS_ROWS);
        if ((db % PA_K_WIDE_TILES) == 0) {
            const int kg_key0 = key_base + kg * SUBGROUP_SIZE;
            const int kp_rows = PA_PAGE_ROWS(k, kg_key0);
            if (kp_rows > 0) {
                // Spelled as in pa_k_tile_b2d16.
                const global half *Kp =
                    (const global half *)(K + PA_K_PAGE_OFF_SPELLED(k_page[kg_mb], b0_kv));
                const int KP_w = d * (int)sizeof(half);
                const int KP_p = K_HEAD_SIZE * (int)sizeof(half);
                #pragma unroll
                for (int r = 0; r < PA_K_WIDE_TILES / 2; ++r) {
                    if (db + 2 * r < DKS_ACTIVE)
                        intel_sub_group_2d_block_read_16b_16r16x2c(
                            (global void *)Kp, KP_w, kp_rows, KP_p, (int2)((db + 2 * r) * DPAS_K, 0),
                            (private ushort *)&k_wide[kg * kw_kg + 4 * r]);
                }
            } else {
                #pragma unroll
                for (int mb = 0; mb < kw_kg; ++mb)
                    k_wide[kg * kw_kg + mb] = (ushort8)0;
            }
        }
        #pragma unroll
        for (int mb = 0; mb < SUBGROUP_SIZE / DPAS_ROWS; ++mb)
            k_raw[kg_mb + mb] = k_wide[kg * kw_kg + (db % PA_K_WIDE_TILES) * (SUBGROUP_SIZE / DPAS_ROWS) + mb];
    }
}
#endif

#if IS_PA_MIXED && USE_2D_BLOCK_IO_K_PA_I8
// Token-major i8/u4 K page, either quant mode (BY_CHANNEL's data region has BY_TOKEN's geometry; only
// the comp and the dequant index differ): the data is a [PAGED_ATTENTION_BLOCK_SIZE, PA_K_ROW_ELEMS]
// byte tile, so the 8-bit VNNI-transform read lands lane = head with 4 keys per uint. The builtin is
// 32-row only on Xe2 while a page has 16 tokens, so the height is clamped and uints 0..3 are used;
// two key groups cannot share a read (their pages are not adjacent). The dequant is an explicit (q -
// zp) * scale in half, identical to the scalar gather, so SDPA_OCL_K_PA_I8_2D=0 is a clean bisection
// toggle (and the bias trick would round the writer's non-integer zp).
SDPA_OCL_INLINE void FUNC(pa_k_tile_q_b2d)(__private ushort8 *k_raw, __private uint *kt, const __global KEY_DATA_T *K,
                                           const __private PA_PAGE_T *k_page,
#if IS_PA_K_BY_CHANNEL
                                           __private half (*k_pa_sc_ch)[DKS_ACTIVE],
                                           __private half (*k_pa_zp_ch)[DKS_ACTIVE],
#else
                                           const __private half *k_pa_sc_lane, const __private half *k_pa_zp_lane,
#endif
                                           const size_t b0_kv, const int key_base, const int k, const int d,
                                           const int db) {
    #pragma unroll
    for (int kg = 0; kg < kq_sg_tile_keys / SUBGROUP_SIZE; ++kg) {
        const int kg_key0 = key_base + kg * SUBGROUP_SIZE;
        const int kg_mb = kg * (SUBGROUP_SIZE / DPAS_ROWS);
        const int kp_rows = PA_PAGE_ROWS(k, kg_key0);
        // Zeroed in the else branch only: the dequant below writes every row.
        if (kp_rows > 0) {
            #if IS_PA_K_U4
            // u4: the row is PA_K_ROW_ELEMS bytes and a byte column is a channel pair, so one read at
            // byte column PA_K_U4_WIN(db)/2 covers the tile pair (db, db^1); the partner tile re-issues it.
            // x is in bytes and a multiple of SUBGROUP_SIZE, which meets the 8-bit "multiple of four" rule.
            intel_sub_group_2d_block_read_transform_8b_32r16x1c(
                (global void *)(K + PA_K_PAGE_OFF(k_page[kg_mb], b0_kv)),
                PA_K_ROW_ELEMS, kp_rows, PA_K_ROW_ELEMS, (int2)(PA_K_U4_WIN(db) / 2, 0),
                (private uint *)&kt[0]);
            #else
            intel_sub_group_2d_block_read_transform_8b_32r16x1c(
                (global void *)(K + PA_K_PAGE_OFF(k_page[kg_mb], b0_kv)),
                d, kp_rows, K_HEAD_SIZE, (int2)(db * DPAS_K, 0), (private uint *)&kt[0]);
            #endif
            #if IS_PA_K_BY_CHANNEL
            // Per-channel scale/zp are per LANE, so they leave the key loop entirely: one pair for the
            // whole (page, head-dim tile) instead of BY_TOKEN's broadcast per key.
            const half k_sc = k_pa_sc_ch[kg][db];
            const half k_zp = k_pa_zp_ch[kg][db];
            #endif
            #pragma unroll
            for (int u = 0; u < SUBGROUP_SIZE / 4; ++u) {
                const uint w = kt[u];
                // Byte bb of w is key u * 4 + bb, i.e. the low or high byte of word bb / 2.
                const ushort2 w2 = as_ushort2(w);
                #if IS_PA_K_U4
                // The nibble select is lane-UNIFORM (the parity is the tile's, not the lane's), so it folds into
                // the shift. Unsigned by construction: the int4 quantizer clamps to [0, 15] with zp = -min*scale.
                const ushort nsh = (ushort)(PA_K_U4_PAR(db) * 4);
                #endif
                #pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    const int krel = kg * SUBGROUP_SIZE + u * 4 + bb;
                    #if !IS_PA_K_BY_CHANNEL
                    const half k_sc = sub_group_broadcast(k_pa_sc_lane[kg], u * 4 + bb);
                    const half k_zp = sub_group_broadcast(k_pa_zp_lane[kg], u * 4 + bb);
                    #endif
                    #if IS_PA_K_U4
                    const half deq_k =
                        PA_DEQ(U4_TO_HALF((bb < 2) ? w2.s0 : w2.s1, (ushort)((bb & 1) * 8) + nsh), k_zp, k_sc);
                    #else
                    const half deq_k =
                        PA_DEQ(I8_TO_HALF((bb < 2) ? w2.s0 : w2.s1, (ushort)((bb & 1) * 8)), k_zp, k_sc);
                    #endif
                    k_raw[krel / DPAS_ROWS][krel % DPAS_ROWS] = as_ushort(deq_k);
                }
            }
        } else {
            #pragma unroll
            for (int mb = 0; mb < SUBGROUP_SIZE / DPAS_ROWS; ++mb)
                k_raw[kg_mb + mb] = (ushort8)0;
        }
    }
}
#endif

#if PA_MIXED_PREFETCH_K
// The subgroup's K cache pages, whole data rows, prefetched when the key tile starts (pa_k_tile_q_b2d() reads a page in
// 16-byte windows, one per depth-tile pair).
SDPA_OCL_INLINE void FUNC(pa_k_page_prefetch)(const __global KEY_DATA_T *K, const __private PA_PAGE_T *k_page, const size_t b0_kv,
                                              const int key_base, const int k) {
    #pragma unroll
    for (int kg = 0; kg < kq_sg_tile_keys / SUBGROUP_SIZE; ++kg) {
        const int kp_rows = PA_PAGE_ROWS(k, key_base + kg * SUBGROUP_SIZE);
        if (kp_rows > 0) {
            #pragma unroll
            for (int x = 0; x < PA_K_ROW_ELEMS; x += 64)
                intel_sub_group_2d_block_prefetch_8b_16r16x4c(
                    (global void *)(K + PA_K_PAGE_OFF(k_page[kg * (SUBGROUP_SIZE / DPAS_ROWS)], b0_kv)), PA_K_ROW_ELEMS,
                    kp_rows, PA_K_ROW_ELEMS, (int2)(x, 0));
        }
    }
}
#endif

#if IS_PA_MIXED && USE_1D_BLOCK_IO_K_PA_U4
// u4 K tile from the page pa_k_page_read_1d hoisted: the same dequant and k_raw writes as the scalar
// gather, only the load differs (a register subscript into the page), so SDPA_OCL_K_PA_1D=0 bisects
// the read alone. The column group is db >> 1, a constant, so PA_PAGE_R/I fold. The gather's per-key
// `head < d && key < k` guard is dropped, as in the block2d reads: keys at/past k only need to be
// FINITE (the mask adds -INFINITY; a nibble is bounded and sc/zp were zeroed), and `head < d` folds
// into the scale ((n - zp) * 0 == 0).
SDPA_OCL_INLINE void FUNC(pa_k_tile_u4_1d)(__private ushort8 *k_raw,
                                           __private uchar16 (*k_pg)[PA_PAGE_READS(PA_K_ROW_ELEMS)],
                                           __private half (*k_pa_sc_ch)[DKS_ACTIVE],
                                           __private half (*k_pa_zp_ch)[DKS_ACTIVE], const int d, const int db,
                                           const int lane_i) {
    const int head = PA_K_U4_CHANNEL(db, lane_i);
    const int k_pg_col = (PA_K_U4_WIN(db) / 2) / SUBGROUP_SIZE;
    const bool head_ok = (head < d);
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        const int kg = mb / (SUBGROUP_SIZE / DPAS_ROWS);
        // Per-channel comp is this lane's own and constant across the row-block's keys, exactly as in
        // the scalar gather.
        const half k_sc = head_ok ? k_pa_sc_ch[kg][db] : (half)0.0h;
        const half k_zp = k_pa_zp_ch[kg][db];
        #pragma unroll
        for (int key_offset = 0; key_offset < DPAS_ROWS; ++key_offset) {
            const int krel = mb * DPAS_ROWS + key_offset;   // key's subgroup-local index
            const int tok = krel % PAGED_ATTENTION_BLOCK_SIZE;
            const uint kb_ = (uint)k_pg[kg][PA_PAGE_R(PA_K_ROW_ELEMS, tok, k_pg_col)]
                                          [PA_PAGE_I(PA_K_ROW_ELEMS, tok, k_pg_col)];
            const half deq_k =
                PA_DEQ((half)U4_NIBBLE_SEL(kb_, PA_K_U4_PAR(db)), k_zp, k_sc);
            k_raw[mb][key_offset] = as_ushort(deq_k);
        }
    }
}
#endif

#if PA_K_PERMUTED && PA_CUR_KV_F16 && !SG8
// u4 Kc (PA_K_PERMUTED): tile db needs lane L = channel PA_K_U4_WIN(db) + 2L +
// PA_K_U4_PAR(db) (the permuted depth axis Q_slm is staged in), a stride-2 gather no 16b block read can do.
// Channels (win + 2L, win + 2L + 1) are adjacent halves, i.e. one dword at dword column win/2 + L, so a 32b
// read over Kc as a DWORD surface lands the pair in lane L and the parity is a half-select. Each window is read twice (once
// per parity). Width/pitch stay in bytes, x is in dwords.
SDPA_OCL_INLINE void FUNC(kc_tile_u4_dword)(__private ushort8 *k_raw, __private uint *kw, const __global half *Kc_b2d,
                                            const int KcD_w_b2d, const int KcD_h, const int KcD_p, const int KcD_x0_dw,
                                            const int key_base, const int past_len, const int db) {
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        intel_sub_group_2d_block_read_32b_8r16x1c(
            (global void *)Kc_b2d, KcD_w_b2d, KcD_h, KcD_p,
            (int2)(KcD_x0_dw + PA_K_U4_WIN(db) / 2,
                   key_base + mb * DPAS_ROWS - past_len),
            (private uint *)&kw[0]);
        #pragma unroll
        for (int key_offset = 0; key_offset < DPAS_ROWS; ++key_offset)
            k_raw[mb][key_offset] = PA_K_U4_PAR(db) ? (ushort)(kw[key_offset] >> 16)
                                                   : (ushort)kw[key_offset];
    }
}
#endif

#if SG8 && !defined(KV_COMPRESSED)
// SG8 K input read: the KQ DPAS A operand for DPAS_ROWS keys per row block. Component kk is key key_base + mb * DPAS_ROWS
// + kk; lane l holds dword l of the key's depth tile, i.e. head dims (db * DPAS_K + 2l, + 2l + 1) with the low half the
// even one. Rows are contiguous in the head dim, so a whole tile row is one 32 B block read (8 lanes x 4 B).
// A block read needs a 4 B aligned address (dword_ok: even row pitch and base, proved once per workgroup by the caller) and
// a whole in-bounds tile (an overrun would read the next head or past the buffer); the head-dim tail and the unaligned
// case read each lane's two halves separately. A key at/past k stays 0, and so does a half at/past d, which keeps NaN
// out of S_tile (Q is zero there too, but 0 * NaN is NaN). The key index is uniform across the subgroup, so the branches are.
// K is taken as 2-byte elements: PA MIXED points it at Kc (PA_CUR_KV_F16) with key_base and k shifted by past_len, Kc's
// rows being the new tokens, and there KEY_DATA_T is the cache's type.
SDPA_OCL_INLINE void FUNC(k_tile_dword)(__private int8 *k_raw, const __global ushort *K, const uint ldk,
                                        const int key_base, const int k, const int d, const int db, const size_t lane,
                                        const bool dword_ok) {
    const int head_base = db * DPAS_K;
    const int head = head_base + 2 * (int)lane;
    const bool whole_tile = head_base + DPAS_K <= d;
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        k_raw[mb] = (int8)0;
        #pragma unroll
        for (int key_offset = 0; key_offset < DPAS_ROWS; ++key_offset) {
            const int key = key_base + mb * DPAS_ROWS + key_offset;
            uint w = 0;
            if (key < k) {
                const __global ushort *row = K + (size_t)key * ldk + head_base;
                if (dword_ok && whole_tile) {
                    w = intel_sub_group_block_read((const __global uint *)row);
                } else {
                    // Aligned dword loads only: the dword holding half `head`, shifted down when that half is the high
                    // one, plus the next dword for the second half. Two ushort loads here miscompile on xe_hpg for some
                    // row pitches / views (query block 1 wrong).
                    w = 0;
                    if (head < d) {
                        const ulong addr = (ulong)((const __global char *)K) + ((ulong)key * ldk + (ulong)head) * sizeof(ushort);
                        const __global uint *aligned = (const __global uint *)(addr & ~(ulong)3);
                        if ((addr & 2) == 0) {
                            w = aligned[0];
                            if (head + 1 >= d)
                                w &= 0xFFFFu;
                        } else {
                            w = aligned[0] >> 16;
                            if (head + 1 < d)
                                w |= aligned[1] << 16;
                        }
                    }
                }
            }
#if defined(NEG_SG8) && NEG_SG8 == 1
            // Negative control: swap the two head dims packed in every dword.
            w = (w << 16) | (w >> 16);
#endif
            k_raw[mb][key_offset] = as_int(w);
        }
    }
}
#endif

#if SG8 && defined(KV_COMPRESSED)
// SG8 K input read of the plain-SDPA i8 cache: the same A operand as k_tile_dword (component kk = key key_base + mb * DPAS_ROWS
// + kk, lane l = head dims db * DPAS_K + 2l (low half) and + 2l + 1), with the per-token asymmetric dequant
// (q - zp) * scale applied per element, as k_tile_gather does. Bytes are loaded one at a time: a pair of i8 head dims has no
// alignment guarantee on a view. The scale/zp broadcasts are collective, so they stay outside the key and head guards; a key
// at/past k has scale 0 from k_comp_per_key and stays 0, and so does a head at/past d.
SDPA_OCL_INLINE void FUNC(k_tile_dword_i8)(__private int8 *k_raw, const __global KEY_DATA_T *K, const uint ldk,
                                           const __private half *k_scale_lane, const __private half *k_zpb_lane,
                                           const int key_base, const int k, const int d, const int db, const size_t lane) {
    const int head = db * DPAS_K + 2 * (int)lane;
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        k_raw[mb] = (int8)0;
        #pragma unroll
        for (int key_offset = 0; key_offset < DPAS_ROWS; ++key_offset) {
            const int key = key_base + mb * DPAS_ROWS + key_offset;
            const int krel = mb * DPAS_ROWS + key_offset;
            const float k_sc = convert_float(sub_group_broadcast(k_scale_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE));
            #if INPUT0_IS_BF16
            const float k_zp = convert_float(sub_group_broadcast(k_zpb_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE));
            #else
            // k_zpb_lane holds zp+1152.0h; recover the raw zp for this scalar path.
            const float k_zp = convert_float(sub_group_broadcast(k_zpb_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE)) - 1152.0f;
            #endif
            uint lo = 0, hi = 0;
            if (key < k) {
                // DT_BITS_FROM_F32 does not parenthesize its argument: name the float first.
                if (head < d) {
                    const float deq_lo = (convert_float(K[(size_t)key * ldk + head]) - k_zp) * k_sc;
                    lo = DT_BITS_FROM_F32(deq_lo);
                }
                if (head + 1 < d) {
                    const float deq_hi = (convert_float(K[(size_t)key * ldk + head + 1]) - k_zp) * k_sc;
                    hi = DT_BITS_FROM_F32(deq_hi);
                }
            }
#if defined(NEG_SG8) && NEG_SG8 == 1
            // Negative control: swap the two head dims packed in every dword.
            k_raw[mb][key_offset] = as_int(hi | (lo << 16));
#else
            k_raw[mb][key_offset] = as_int(lo | (hi << 16));
#endif
        }
    }
}
#endif

#if SG8 && KV_COMP_PER_CHANNEL
// SG8 K input read of the per-channel cache (i8, or PLAIN_KV_U4: the lane's two channels are one byte's nibbles): the A
// operand of k_tile_dword (component kk = key key_base + mb * DPAS_ROWS + kk, lane l = channels db * DPAS_K + 2l and + 1),
// each element (code - zp) * scale of its channel in float, rounded once: the K the dequantization before an uncompressed
// SDPA gives. Not folded into Q as on SG16 (q_fold_k_scale() takes one channel per lane of 16). A key at/past k or a
// channel at/past d stays 0. Bytes one at a time, as k_tile_dword_i8.
SDPA_OCL_INLINE void FUNC(k_tile_dword_ch)(OPTIONAL_SHAPE_INFO_ARG __private int8 *k_raw, const __global KEY_DATA_T *K,
                                           const uint ldk, const __global KEY_ATTR_SCALES_DATA_T *K_scales,
    #if KEY_ZERO_POINTS
                                           const __global KEY_ATTR_ZP_DATA_T *K_zp,
    #endif
                                           const uint k_ch_base, const int key_base, const int k, const int d, const int db,
                                           const size_t lane) {
    const int head = db * DPAS_K + 2 * (int)lane;
    const bool lo_ok = head < d;
    const bool hi_ok = head + 1 < d;
    const float sc_lo = lo_ok ? convert_float(K_COMP_SCALE_TO_HALF(K_scales[k_ch_base + K_COMP_CH_OFF(head)])) : 0.0f;
    const float sc_hi = hi_ok ? convert_float(K_COMP_SCALE_TO_HALF(K_scales[k_ch_base + K_COMP_CH_OFF(head + 1)])) : 0.0f;
    #if KEY_ZERO_POINTS
    const float zp_lo = lo_ok ? convert_float(K_zp[k_ch_base + K_COMP_CH_OFF(head)]) : 0.0f;
    const float zp_hi = hi_ok ? convert_float(K_zp[k_ch_base + K_COMP_CH_OFF(head + 1)]) : 0.0f;
    #else
    const float zp_lo = 0.0f;
    const float zp_hi = 0.0f;
    #endif
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        #pragma unroll
        for (int key_offset = 0; key_offset < DPAS_ROWS; ++key_offset) {
            const int key = key_base + mb * DPAS_ROWS + key_offset;
            uint lo = 0, hi = 0;
            if (key < k) {
                const __global KEY_DATA_T *row = K + (size_t)key * ldk;
    #if PLAIN_KV_U4
                // The channel pair's byte (row byte head / 2): the even channel in the low nibble.
                const uint byte = lo_ok ? ((const __global uchar *)row)[head / 2] : 0u;
                const float c_lo = convert_float(PLAIN_U4_TO_HALF(byte, 0));
                const float c_hi = convert_float(PLAIN_U4_TO_HALF(byte, 4));
    #else
                const float c_lo = lo_ok ? convert_float(row[head]) : 0.0f;
                const float c_hi = hi_ok ? convert_float(row[head + 1]) : 0.0f;
    #endif
                if (lo_ok) {
                    const float deq_lo = (c_lo - zp_lo) * sc_lo;
                    lo = DT_BITS_FROM_F32(deq_lo);
                }
                if (hi_ok) {
                    const float deq_hi = (c_hi - zp_hi) * sc_hi;
                    hi = DT_BITS_FROM_F32(deq_hi);
                }
            }
            k_raw[mb][key_offset] = as_int(lo | (hi << 16));
        }
    }
}
#endif

// ---- Per-key scalar gathers: the fallbacks wherever no block read applies. One message per (key,
// head); a key at/past k (or a head at/past d) leaves its element 0.

#if KV_COMP_PER_CHANNEL && !USE_2D_BLOCK_IO_K_I8 && !USE_2D_BLOCK_IO_K_U4 && !SG8
// Per-channel K where no block read applies: one byte per (key, lane), lane l = channel K_COMP_CHANNEL(db, l) (for the
// packed 4-bit cache byte PA_K_U4_WIN(db) / 2 + l, nibble PA_K_U4_PAR(db)), widened as k_tile_i8_b2d_ch. A key at/past k
// or a channel at/past d leaves its element 0 (the key is masked, the channel's Q is 0).
SDPA_OCL_INLINE void FUNC(k_tile_gather_ch)(__private ushort8 *k_raw, const __global KEY_DATA_T *K, const uint ldk,
                                            const int key_base, const int k, const int d, const int db, const int lane_i) {
    const int ch = K_COMP_CHANNEL(db, lane_i);
#if PLAIN_KV_U4
    const int col = PA_K_U4_WIN(db) / 2 + lane_i;
    #if NEG_X5 == 3
    const uint nsh = PA_K_U4_PAR(db) ? 0u : 4u;
    #else
    const uint nsh = PA_K_U4_PAR(db) ? 4u : 0u;
    #endif
#else
    const int col = ch;
#endif
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        k_raw[mb] = (ushort8)0;
        #pragma unroll
        for (int key_offset = 0; key_offset < 8; ++key_offset) {
            const int key = key_base + mb * 8 + key_offset;
            if (ch < d && key < k) {
                const uchar byte = ((const global uchar *)K)[(size_t)key * ldk + col];
#if PLAIN_KV_U4
                k_raw[mb][key_offset] = as_ushort(PLAIN_K_U4_WIDE(byte, nsh));
#else
                k_raw[mb][key_offset] = as_ushort(I8_WIDE(byte, 0));
#endif
            }
        }
    }
}
#endif

#if !IS_PA_MIXED && !USE_2D_BLOCK_IO_K_I8 && !USE_2D_BLOCK_IO_KV && !KV_COMP_PER_CHANNEL
// K input: f16/bf16 as-is, or plain-SDPA i8 with the per-token asymmetric dequant from the hoisted
// scale/zp.
SDPA_OCL_INLINE void FUNC(k_tile_gather)(__private ushort8 *k_raw, const __global KEY_DATA_T *K, const uint ldk,
#ifdef KV_COMPRESSED
                                         const __private half *k_scale_lane, const __private half *k_zpb_lane,
#endif
                                         const int key_base, const int k, const int d, const int db,
                                         const size_t lane) {
    const int head = db * DPAS_K + lane;
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        k_raw[mb] = (ushort8)0;
        #pragma unroll
        for (int key_offset = 0; key_offset < 8; ++key_offset) {
            const int key = key_base + mb * 8 + key_offset;
            #ifdef KV_COMPRESSED
                // sub_group_broadcast is a collective, so it must stay outside the per-lane (head < d)
                // guard; krel is a constant, so it folds.
                const int krel = mb * 8 + key_offset;
                const float k_sc = convert_float(sub_group_broadcast(k_scale_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE));
                #if INPUT0_IS_BF16
                const float k_zp = convert_float(sub_group_broadcast(k_zpb_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE));
                #else
                // k_zpb_lane holds zp+1152.0h; recover the raw zp for this scalar path.
                const float k_zp = convert_float(sub_group_broadcast(k_zpb_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE)) - 1152.0f;
                #endif
            #endif
            if (head < d && key < k) {
                #ifdef KV_COMPRESSED
                    const float deq_k = (convert_float(K[(size_t)key * ldk + head]) - k_zp) * k_sc;
                    k_raw[mb][key_offset] = DT_BITS_FROM_F32(deq_k);
                #else
                    k_raw[mb][key_offset] = as_ushort(K[(size_t)key * ldk + head]);
                #endif
            }
        }
    }
}
#endif

#if IS_PA_MIXED && !USE_2D_BLOCK_IO_K_PA && !USE_2D_BLOCK_IO_K_PA_I8 && !USE_1D_BLOCK_IO_K_PA_U4 && IS_PA_KV_COMPRESSED
#if SG8
// SG8 compressed K page, token-major: the KQ A operand is an int8 (component kk = key key_base + mb * DPAS_ROWS + kk, lane =
// the dword of depth positions 2 lane and 2 lane + 1 of tile db, the low half the even one); a lane reads its two channels
// as one 2 B aligned ushort. i8: c0 = db * DPAS_K + 2 lane, c1 = c0 + 1. u4 (permuted depth, PA_K_U4_CHANNEL):
// c0 = win + 4 lane + par, c1 = c0 + 2, in bytes win / 2 + 2 lane and the next one, nibble par of each. The dequant is
// (q - zp) * scale in half, as the SG16 gather; a channel at/past d is 0.
//  - BY_TOKEN: a row block is one key group of pa_k_comp_by_token(), so key kk's (scale, zp) is that group's lane kk; a key
//    at/past k has scale and zp 0, so its slot dequantizes to 0 whatever it holds.
//  - BY_CHANNEL: a lane reads the comp dwords of its two channels here (hoisted out of the depth loop, which SG8 does not
//    unroll, they would sit in private memory). A row block at/past k took page 0, whose comp is arbitrary (a NaN would
//    survive k_mask), so it reads none and stays 0; keys of a valid row block at/past k read finite bytes of their page.
SDPA_OCL_INLINE void FUNC(pa_k_tile_q_gather)(__private int8 *k_raw, const __global KEY_DATA_T *K,
                                              const __private PA_PAGE_T *k_page,
#if !IS_PA_K_BY_CHANNEL
                                              const __private half *k_pa_sc_lane, const __private half *k_pa_zp_lane,
#endif
                                              const size_t b0_kv, const int key_base, const int k, const int d, const int db,
                                              const size_t lane, const int lane_i) {
#if IS_PA_K_U4
    const int c0 = PA_K_U4_CHANNEL(db, 2 * lane_i);
    const int c1 = c0 + 2;
    const int byte0 = PA_K_U4_WIN(db) / 2 + 2 * lane_i;
    #if defined(NEG_SG8) && NEG_SG8 == 25
    // Negative control: the other nibble, i.e. the neighbouring channels c0 ^ 1 and c1 ^ 1.
    const uint nib_sh = PA_K_U4_PAR(db) ? 0u : 4u;
    #else
    const uint nib_sh = PA_K_U4_PAR(db) ? 4u : 0u;
    #endif
#else
    const int c0 = db * DPAS_K + 2 * lane_i;
    const int c1 = c0 + 1;
    const int byte0 = c0;
#endif
    const bool c0_ok = c0 < d;
    const bool c1_ok = c1 < d;
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        const size_t mb_page_base = PA_K_PAGE_OFF(k_page[mb], b0_kv) + (size_t)byte0 * PA_K_HIDDEN_STRIDE;
        // key_base is a multiple of PAGED_ATTENTION_BLOCK_SIZE, so the row block's first token is a constant.
        const int tok0 = (mb * DPAS_ROWS) % PAGED_ATTENTION_BLOCK_SIZE;
#if IS_PA_K_BY_CHANNEL
        const bool mb_valid = key_base + mb * DPAS_ROWS < k;
        const __global uint *mb_comp = (const __global uint *)(K + PA_K_PAGE_OFF(k_page[mb], b0_kv) + PA_K_COMP_OFF);
    #if defined(NEG_SG8) && NEG_SG8 == 23
        // Negative control: the pairs of the two channels swapped.
        const uint cc0 = (mb_valid && c1_ok) ? mb_comp[c1] : 0u;
        const uint cc1 = (mb_valid && c0_ok) ? mb_comp[c0] : 0u;
    #else
        const uint cc0 = (mb_valid && c0_ok) ? mb_comp[c0] : 0u;
        const uint cc1 = (mb_valid && c1_ok) ? mb_comp[c1] : 0u;
    #endif
    #if defined(NEG_SG8) && NEG_SG8 == 24
        // Negative control: scale and zp of a pair swapped (the BY_TOKEN comp keeps them in two arrays).
        const half2 ch_sc = (half2)(as_half2(cc0).s1, as_half2(cc1).s1);
        const half2 ch_zp = (half2)(as_half2(cc0).s0, as_half2(cc1).s0);
    #else
        const half2 ch_sc = (half2)(as_half2(cc0).s0, as_half2(cc1).s0);
        const half2 ch_zp = (half2)(as_half2(cc0).s1, as_half2(cc1).s1);
    #endif
#endif
        #pragma unroll
        for (int kk = 0; kk < DPAS_ROWS; ++kk) {
#if !IS_PA_K_BY_CHANNEL
            const int krel = mb * DPAS_ROWS + kk;
            // Collectives, so outside every per-lane guard; krel is an unroll constant and they fold.
            const half2 ch_sc = (half2)sub_group_broadcast(k_pa_sc_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE);
            const half2 ch_zp = (half2)sub_group_broadcast(k_pa_zp_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE);
#endif
            const uint pair =
                c0_ok ? (uint)*(const __global ushort *)(K + mb_page_base + (size_t)(tok0 + kk) * PA_K_TOKEN_STRIDE) : 0u;
#if IS_PA_K_U4
            // Unsigned nibbles (the u4 quantizer's).
            const half2 q = (half2)((half)((pair >> nib_sh) & 0x0Fu), (half)((pair >> (8u + nib_sh)) & 0x0Fu));
#elif defined(NEG_SG8) && NEG_SG8 == 22
            // Negative control: the two channels of the dword swapped.
            const half2 q = (half2)((half)(char)(pair >> 8), (half)(char)(pair & 0xFFu));
#else
            const half2 q = (half2)((half)(char)(pair & 0xFFu), (half)(char)(pair >> 8));
#endif
            // A channel at/past d is 0, not -zp * scale (BY_TOKEN's pair is the key's, not 0); c1 at/past d read a byte of
            // the next row (an odd d) or past the row's end.
            const half2 deq = PA_DEQ(q, ch_zp, ch_sc);
            k_raw[mb][kk] = as_int((half2)(c0_ok ? deq.s0 : (half)0.0h, c1_ok ? deq.s1 : (half)0.0h));
        }
    }
}
#else
// i8/u4 token-major K page whose pitch misses the host's block2d rule, addressed through PA_K_TOKEN_STRIDE /
// PA_K_HIDDEN_STRIDE. The dequant is (q - zp) * scale in half, matching the reference.
SDPA_OCL_INLINE void FUNC(pa_k_tile_q_gather)(__private ushort8 *k_raw, const __global KEY_DATA_T *K,
                                              const __private PA_PAGE_T *k_page,
#if IS_PA_K_BY_CHANNEL
                                              __private half (*k_pa_sc_ch)[DKS_ACTIVE],
                                              __private half (*k_pa_zp_ch)[DKS_ACTIVE],
#else
                                              const __private half *k_pa_sc_lane, const __private half *k_pa_zp_lane,
#endif
                                              const size_t b0_kv, const int key_base, const int k, const int d,
                                              const int db, const size_t lane, const int lane_i) {
    #if IS_PA_K_U4
    // Permuted depth: head is still the channel (so the `head < d` guard is unchanged), but two
    // channels share a byte, so the address is head >> 1 -- lane-contiguous bytes.
    const int head = PA_K_U4_CHANNEL(db, lane_i);
    const int head_addr = head >> 1;
    #else
    const int head = db * DPAS_K + lane;
    const int head_addr = head;
    #endif
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        k_raw[mb] = (ushort8)0;
        // Page base for this row-block, hoisted above; only the intra-page key offset and the head
        // vary here.
        const size_t mb_page_base =
            PA_K_PAGE_OFF(k_page[mb], b0_kv) +
            (size_t)head_addr * PA_K_HIDDEN_STRIDE;
        #if IS_PA_K_BY_CHANNEL
        // head == db * DPAS_K + lane here too, so the per-channel pair is this lane's own and is
        // constant across the row-block's keys: no broadcast, and it lifts out of the key loop. A
        // row-block maps to key group mb / (SUBGROUP_SIZE / DPAS_ROWS).
        const half k_sc = k_pa_sc_ch[mb / (SUBGROUP_SIZE / DPAS_ROWS)][db];
        const half k_zp = k_pa_zp_ch[mb / (SUBGROUP_SIZE / DPAS_ROWS)][db];
        #endif
        #pragma unroll
        for (int key_offset = 0; key_offset < DPAS_ROWS; ++key_offset) {
            const int krel = mb * DPAS_ROWS + key_offset;   // key's subgroup-local index
            const int key = key_base + krel;
            #if !IS_PA_K_BY_CHANNEL
            // sub_group_broadcast is a subgroup COLLECTIVE: keep it outside the per-lane (head < d) guard
            // below. krel is an unroll constant, so the broadcast folds into its consumer.
            const half k_sc = sub_group_broadcast(k_pa_sc_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE);
            const half k_zp = sub_group_broadcast(k_pa_zp_lane[krel / SUBGROUP_SIZE], krel % SUBGROUP_SIZE);
            #endif
            if (head < d && key < k) {
                // key_base is a multiple of PAGED_ATTENTION_BLOCK_SIZE, so the key's token within its
                // page is just its subgroup-local index.
                const int tok = krel % PAGED_ATTENTION_BLOCK_SIZE;
                #if IS_PA_K_U4
                const uint kb_ = (uint)(uchar)K[mb_page_base + (size_t)tok * PA_K_TOKEN_STRIDE];
                const half deq_k =
                    PA_DEQ((half)U4_NIBBLE_SEL(kb_, PA_K_U4_PAR(db)), k_zp, k_sc);
                #else
                const half deq_k = PA_DEQ((half)K[mb_page_base + (size_t)tok * PA_K_TOKEN_STRIDE], k_zp, k_sc);
                #endif
                k_raw[mb][key_offset] = as_ushort(deq_k);
            }
        }
    }
}
#endif  // SG8
#endif

#if IS_PA_MIXED && !USE_2D_BLOCK_IO_K_PA && !USE_2D_BLOCK_IO_K_PA_I8 && !USE_1D_BLOCK_IO_K_PA_U4 && !IS_PA_KV_COMPRESSED
// f16 token-major K page with a pitch the block2d rule rejects (and every SG8 one).
#if SG8
// SG8: the KQ A operand is an int8 (component = key row, lane = the dword of channels 2 lane, 2 lane + 1 of depth tile
// db). Dword loads only: two 16-bit loads packed into a dword miscompile under some jit constants on xe_hpg; the
// token-major page holds the two channels side by side, one dword per key. A key at/past k reads as 0.
SDPA_OCL_INLINE void FUNC(pa_k_tile_gather)(__private int8 *k_raw, const __global KEY_DATA_T *K,
                                            const __private PA_PAGE_T *k_page, const size_t b0_kv, const int key_base,
                                            const int k, const int d, const int db, const size_t lane) {
    const int head0 = db * DPAS_K + 2 * (int)lane;
    const bool head_ok = head0 < d;
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        const size_t mb_page_base = PA_K_PAGE_OFF(k_page[mb], b0_kv) + (size_t)head0 * PA_K_HIDDEN_STRIDE;
        #pragma unroll
        for (int key_offset = 0; key_offset < DPAS_ROWS; key_offset += 2) {
            const int key = key_base + mb * DPAS_ROWS + key_offset;
            const uint keep0 = (head_ok && key < k) ? 0xFFFFFFFFu : 0u;
            const uint keep1 = (head_ok && key + 1 < k) ? 0xFFFFFFFFu : 0u;
            const size_t tok = (size_t)(key % PAGED_ATTENTION_BLOCK_SIZE);
            const __global uint *row = (const __global uint *)(K + mb_page_base + tok * PA_K_TOKEN_STRIDE);
            const uint w0 = keep0 ? row[0] : 0u;
            const uint w1 = keep1 ? row[PA_K_TOKEN_STRIDE / 2] : 0u;
#if defined(NEG_SG8) && NEG_SG8 == 36
            // negative control: the two keys of a pair swapped
            k_raw[mb][key_offset] = as_int(w1);
            k_raw[mb][key_offset + 1] = as_int(w0);
#else
            k_raw[mb][key_offset] = as_int(w0);
            k_raw[mb][key_offset + 1] = as_int(w1);
#endif
        }
    }
}
#else
SDPA_OCL_INLINE void FUNC(pa_k_tile_gather)(__private ushort8 *k_raw, const __global KEY_DATA_T *K,
                                            const __private PA_PAGE_T *k_page, const size_t b0_kv, const int key_base,
                                            const int k, const int d, const int db, const size_t lane) {
    const int head = db * DPAS_K + lane;
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        k_raw[mb] = (ushort8)0;
        // Page base for this row-block, hoisted above; only the intra-page key offset and the head
        // vary here.
        const size_t mb_page_base =
            PA_K_PAGE_OFF(k_page[mb], b0_kv) +
            (size_t)head * PA_K_HIDDEN_STRIDE;
        #pragma unroll
        for (int key_offset = 0; key_offset < DPAS_ROWS; ++key_offset) {
            const int key = key_base + mb * DPAS_ROWS + key_offset;
            if (head < d && key < k) {
                const int tok = key % PAGED_ATTENTION_BLOCK_SIZE;
                k_raw[mb][key_offset] = as_ushort(K[mb_page_base + (size_t)tok * PA_K_TOKEN_STRIDE]);
            }
        }
    }
}
#endif  // SG8
#endif

#if PA_K_PERMUTED && PA_CUR_KV_F16 && SG8
// SG8 u4 Kc: lane l of the int8 A operand holds depth positions 2l and 2l + 1 of tile db, i.e. channels
// PA_K_U4_CHANNEL(db, 2l) = win + 4l + par and that + 2 (the labelling Q_slm is staged in): two ushorts of a Kc row, which
// holds the new token `key` in row key - past_len (k - past_len rows). Any pitch or base; a key at/past k or a channel at/past
// d is 0.
SDPA_OCL_INLINE void FUNC(kc_tile_u4_gather)(__private int8 *k_raw, const __global ushort *Kc, const uint ldk,
                                             const int key_base, const int past_len, const int k, const int d, const int db,
                                             const int lane_i) {
    const int c0 = PA_K_U4_CHANNEL(db, 2 * lane_i);
    const int c1 = c0 + 2;
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        #pragma unroll
        for (int kk = 0; kk < DPAS_ROWS; ++kk) {
            const int key = key_base + mb * DPAS_ROWS + kk;
    #if defined(NEG_SG8) && NEG_SG8 == 27
            // Negative control: the next token's Kc row (a row past the last still reads nothing).
            const int row = key - past_len + 1;
            const bool key_ok = key < k && row < k - past_len;
    #else
            const int row = key - past_len;
            const bool key_ok = key < k;
    #endif
            const __global ushort *kc_row = Kc + (size_t)row * ldk;
            const uint lo = (key_ok && c0 < d) ? (uint)kc_row[c0] : 0u;
            const uint hi = (key_ok && c1 < d) ? (uint)kc_row[c1] : 0u;
            k_raw[mb][kk] = (int)(lo | (hi << 16));
        }
    }
}
#elif PA_K_PERMUTED && PA_CUR_KV_F16
// u4 Kc when the dword read cannot represent an odd half offset from the aligned surface origin: stay
// on the exact Kc source and gather the permuted channels directly. Falling back to the cache here
// would reintroduce quantization error and would use page addressing with a potentially
// non-page-aligned k0.
SDPA_OCL_INLINE void FUNC(kc_tile_u4_gather)(__private ushort8 *k_raw, const __global QRY_DATA_T *Kc, const uint ldk,
                                             const int key_base, const int past_len, const int k0, const int k_chunk,
                                             const int d, const int db, const int lane_i) {
    const int current_head = PA_K_U4_CHANNEL(db, lane_i);
    #pragma unroll
    for (int mb = 0; mb < kq_key_blocks; ++mb) {
        k_raw[mb] = (ushort8)0;
        #pragma unroll
        for (int key_offset = 0; key_offset < DPAS_ROWS; ++key_offset) {
            const int key = key_base + mb * DPAS_ROWS + key_offset;
            if (current_head < d && key < k0 + k_chunk) {
                k_raw[mb][key_offset] =
                    as_ushort(Kc[(size_t)(key - past_len) * ldk + current_head]);
            }
        }
    }
}
#endif

#define SDPA_OCL_QK_LOAD_INL 1
