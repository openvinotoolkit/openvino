// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// V tile loaders for sdpa_ocl.cl. Included once, by sdpa_ocl.cl only.

#if IS_PA_MIXED
// block_indices[] entry of every cp page of the k0 tile, for PA_V_PAGE_OFF(). The comp arrays follow the data rows,
// so the page stride is PAGED_ATTENTION_BLOCK_SIZE * ADJUSTED_V_HEAD_SIZE while the data row pitch stays
// PA_V_ROW_ELEMS. A page whose first key is at/past k takes page 0, which is always allocated. Lane c loads page c
// of each group of SUBGROUP_SIZE pages, so the S*V loop starts no dependent index load per cp block; a lane past the
// tile reads an entry that exists (key < k) or none.
SDPA_OCL_INLINE void FUNC(pa_v_pages)(__private PA_PAGE_T *v_blk, const __global INPUT3_TYPE *block_indices,
                                      const uint base_block_index, const int k0, const int k, const int lane_i PA_CHUNK_PARAMS) {
#if HAS_CHUNK_TABLE
    uint gb[sv_key_blocks];
    uint valid = 0;
#if SG8
    // SG8: one uniform load per cp page (the broadcast form miscompiles on xe_hpg under some code shapes, see below).
    #pragma unroll
    for (int cp = 0; cp < sv_key_blocks; ++cp) {
        const int key = k0 + cp * DPAS_K;
        const bool v = key < k;
        gb[cp] = v ? block_indices[base_block_index + key / PAGED_ATTENTION_BLOCK_SIZE] : pa_v_memo->first_blk;
        valid |= v ? (1u << cp) : 0u;
    }
#else
    // Same lane-load + broadcast index fetch as the plain path (one load per SUBGROUP_SIZE pages), then the chunk lookup.
    #pragma unroll
    for (int g = 0; g < (sv_key_blocks + SUBGROUP_SIZE - 1) / SUBGROUP_SIZE; ++g) {
        const int key = k0 + (g * SUBGROUP_SIZE + lane_i) * DPAS_K;
        const uint blk = (key < k) ? block_indices[base_block_index + key / PAGED_ATTENTION_BLOCK_SIZE] : pa_v_memo->first_blk;
        #pragma unroll
        for (int c = 0; c < SUBGROUP_SIZE; ++c) {
            if (g * SUBGROUP_SIZE + c < sv_key_blocks) {
                gb[g * SUBGROUP_SIZE + c] = sub_group_broadcast(blk, c);
                valid |= (k0 + (g * SUBGROUP_SIZE + c) * DPAS_K < k) ? (1u << (g * SUBGROUP_SIZE + c)) : 0u;
            }
        }
    }
#endif
    FUNC_CALL(pa_chunk_pages)(v_blk, gb, valid, sv_key_blocks, kv_chunk_table, pa_chunk_hdr, kv_layer_idx, 1u, (ulong)V,
                              (long)sizeof(VAL_DATA_T), (long)KV_HEADS_NUM * PAGED_ATTENTION_BLOCK_SIZE * ADJUSTED_V_HEAD_SIZE,
                              pa_v_memo);
#elif SG8
    // SG8: one uniform load per cp page. The lane-load + sub_group_broadcast form below miscompiles on xe_hpg under some
    // code shapes (keys of a later page read another block), and which shapes fail moves with unrelated S*V loop edits.
    #pragma unroll
    for (int cp = 0; cp < sv_key_blocks; ++cp) {
#if defined(NEG_SG8) && NEG_SG8 == 37
        const int key = k0 + (cp ^ 1) * DPAS_K;  // negative control: the V pages of adjacent blocks swapped
#else
        const int key = k0 + cp * DPAS_K;
#endif
        v_blk[cp] = (key < k) ? PA_V_PAGE_OF(block_indices[base_block_index + key / PAGED_ATTENTION_BLOCK_SIZE]) : (PA_PAGE_T)0;
    }
#else
    #pragma unroll
    for (int g = 0; g < (sv_key_blocks + SUBGROUP_SIZE - 1) / SUBGROUP_SIZE; ++g) {
        const int key = k0 + (g * SUBGROUP_SIZE + lane_i) * DPAS_K;
        const uint blk = (key < k) ? block_indices[base_block_index + key / PAGED_ATTENTION_BLOCK_SIZE] : 0u;
        #pragma unroll
        for (int c = 0; c < SUBGROUP_SIZE; ++c) {
            if (g * SUBGROUP_SIZE + c < sv_key_blocks)
                v_blk[g * SUBGROUP_SIZE + c] = sub_group_broadcast(blk, c);
        }
    }
#endif
}
#endif

#if IS_PA_K_U4 && PA_CUR_KV_F16 && !SG8
// Prefetch this chunk's Vc tiles ahead of the softmax, without retaining a private payload. One
// query partition covers all value columns, so the caller runs it on one of them only and each tile
// is prefetched once.
SDPA_OCL_INLINE void FUNC(vc_prefetch)(const __global half *Vc_b2d, const int VcD_w_b2d, const int VcD_h,
                                       const int VcD_p, const int VcD_x0, const size_t sg_j0_sv, const int dv,
                                       const int k0, const int k_chunk, const int past_len) {
    #pragma unroll
    for (int cp = 0; cp < sv_key_blocks; ++cp) {
        if (cp * DPAS_K < k_chunk) {
            #pragma unroll
            for (int cd = 0; cd < sv_value_blocks; ++cd) {
                if (sg_j0_sv + cd * SUBGROUP_SIZE < dv) {
                    intel_sub_group_2d_block_prefetch_16b_16r16x1c(
                        (const global void *)Vc_b2d, VcD_w_b2d, VcD_h, VcD_p,
                        (int2)(VcD_x0 + sg_j0_sv + cd * SUBGROUP_SIZE,
                               k0 + cp * DPAS_K - past_len));
                }
            }
        }
    }
}
#endif

#if PREFETCH_V
// Workgroup-cooperative prefetch of the V rows of one key tile (kq_wg_tile_keys rows from k0): 16-row x 64 B
// blocks dealt round-robin over the subgroups. The surface bounds clip rows past the last key and bytes past
// the head, as they do for the reads.
SDPA_OCL_INLINE void FUNC(v_tile_prefetch)(const __global void *surf, const int w, const int h, const int p,
                                           const int x0, const int k0, const int sg_ij) {
    const int col_blocks = (V_HEAD_SIZE * 2 + 63) / 64;
    const int n_blk = (kq_wg_tile_keys / 16) * col_blocks;
    for (int blk = sg_ij; blk < n_blk; blk += sg_per_wg) {
        const int rb = blk / col_blocks;
        const int cb = blk - rb * col_blocks;
        intel_sub_group_2d_block_prefetch_16b_16r16x2c((global void *)surf, w, h, p, (int2)(x0 + cb * 32, k0 + rb * 16));
    }
}
#endif

#if PREFETCH_V_I8
// The same for the 8-bit V of v_i8_read(): 16-row blocks dealt over the subgroups, each the whole row in 64 B blocks.
SDPA_OCL_INLINE void FUNC(v_i8_tile_prefetch)(const __global VAL_DATA_T *V, const int w, const int h, const int p,
                                              const int k0, const int sg_ij) {
    for (int rb = sg_ij; rb < kq_wg_tile_keys / 16; rb += sg_per_wg) {
        #pragma unroll
        for (int cb = 0; cb < (V_HEAD_SIZE + 63) / 64; ++cb)
            intel_sub_group_2d_block_prefetch_8b_16r16x4c((global void *)V, w, h, p, (int2)(cb * 64, k0 + rb * 16));
    }
}
#endif

#if PREFETCH_V_L3
// L3-only prefetch of the same V rows: one byte address per 256 B L3 line, dealt over the workgroup's lanes, rows
// clamped to the last key; L1UC_L3C (2) keeps the lines out of L1.
SDPA_OCL_INLINE void FUNC(v_tile_prefetch_l3)(const __global VAL_DATA_T *V, const int VD_p, const int k0, const int k,
                                              const int sg_ij) {
    const int lines_per_row = (V_HEAD_SIZE * (int)sizeof(VAL_DATA_T) + 255) / 256;
    const int n_lines = lines_per_row * kq_wg_tile_keys;
    for (int i = sg_ij * SUBGROUP_SIZE + (int)get_sub_group_local_id(); i < n_lines; i += sg_per_wg * SUBGROUP_SIZE) {
        const int row = min(k0 + i / lines_per_row, k - 1);
        const int line = i % lines_per_row;
        __builtin_IB_lsc_prefetch_global_uchar((const __global uchar *)V + (size_t)row * VD_p + line * 256, 0, 2u);
    }
}
#endif

// ---- V tile of one cp block (DPAS_K keys): vb[cd] is the S*V B operand of value block cd,
// f16 VNNI (dword key_pair packs keys 2*key_pair and 2*key_pair + 1, lane == value). Scratch arrays
// belong to the caller, as for the K tiles.

#if USE_2D_BLOCK_IO_KV || (IS_PA_MIXED && !SG8)
// f16 [key, value] surface (the V input, MIXED's Vc, or one f16 V page) via the 16b VNNI-transform
// read: value block cd at column x0 + sg_j0_sv + cd * SUBGROUP_SIZE, the cp block at row k0 + cp *
// DPAS_K - y_sub, computed here from their leaves ("Kernel helpers" in the docs). SG8 has no 2D
// block IO, so an SG8 MIXED reads its f16 V page with pa_v_tile_gather.
SDPA_OCL_INLINE void FUNC(v_tile_b2d16)(__private int8 *vb, const __global void *surf, const int w, const int h,
                                        const int p, const int x0, const size_t sg_j0_sv, const int k0, const int cp,
                                        const int y_sub) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        intel_sub_group_2d_block_read_transform_16b_16r16x1c(
            (global void *)surf, w, h, p,
            (int2)(x0 + sg_j0_sv + cd * SUBGROUP_SIZE, k0 + cp * DPAS_K - y_sub), (private uint *)&vb[cd]);
    }
}
#endif

#if USE_2D_BLOCK_IO_V_I8 || (IS_PA_MIXED && USE_2D_BLOCK_IO_V_PA_I8)
// Per-key zp of a 16-key block, broadcast into the 4-key groups one 8-bit transform uint holds. The
// zp depends on the key only, so this is hoisted out of the value-block loop.
SDPA_OCL_INLINE void FUNC(zp_bcast16)(__private half4 *zp4, const half zp) {
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int k0r = u * 4;
        zp4[u] = (half4)(sub_group_broadcast(zp, k0r + 0),
                         sub_group_broadcast(zp, k0r + 1),
                         sub_group_broadcast(zp, k0r + 2),
                         sub_group_broadcast(zp, k0r + 3));
    }
}
#endif

#if USE_2D_BLOCK_IO_V_I8
// Plain-SDPA int8 V: one _8b_32r16x1c read covers 16 value columns and 32 key rows, i.e. two cp
// blocks, so the caller issues it on even cp only and both use it (uints 0..3 for cp, 4..7 for
// cp + 1). The x2c / x4c variants fetch the subgroup's 32 / 64 value columns in one message, into
// the same block-major layout the x1c loop writes into &vt[cd * 8], so the dequant indexing is
// shared. coord.x must be a multiple of 4 for 8-bit data, which sg_j0_sv is. Columns past dv read
// as 0 and the store drops them.
SDPA_OCL_INLINE void FUNC(v_i8_read)(__private uint *vt, const __global VAL_DATA_T *V, const int VD_w, const int VD_h,
                                     const int VD_p, const size_t sg_j0_sv, const int k0, const int cp) {
#if sv_value_blocks == 2
    intel_sub_group_2d_block_read_transform_8b_32r16x2c(
        (global void *)V, VD_w, VD_h, VD_p,
        (int2)(sg_j0_sv, k0 + cp * DPAS_K),
        (private uint *)&vt[0]);
#elif sv_value_blocks == 4
    intel_sub_group_2d_block_read_transform_8b_32r16x4c(
        (global void *)V, VD_w, VD_h, VD_p,
        (int2)(sg_j0_sv, k0 + cp * DPAS_K),
        (private uint *)&vt[0]);
#else
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        intel_sub_group_2d_block_read_transform_8b_32r16x1c(
            (global void *)V, VD_w, VD_h, VD_p,
            (int2)(sg_j0_sv + cd * SUBGROUP_SIZE, k0 + cp * DPAS_K),
            (private uint *)&vt[cd * 8]);
    }
#endif
}
#endif

#if (USE_2D_BLOCK_IO_V_I8 || V_TRANSPOSED) && KV_COMP_PER_CHANNEL
// Per-channel int8 V from v_i8_read's (or a transposed V's v_t_i8_read's) paired read (lane = value column, 4 consecutive
// keys per uint; this cp block uses the 4 uints at vt_half): the byte converts exactly and only the column's zp is
// subtracted here (an asymmetric cache), exactly for an integer zp. The column's scale multiplies the output instead
// (v_comp_per_channel()). V_I8_CONVERT (the i8 PREFILL tiling) takes convert_half4(char4) instead of I8_TO_HALF: the same
// halves, faster there and slower on the decode tiling.
SDPA_OCL_INLINE void FUNC(v_i8_dequant_ch)(__private int8 *vb, const __private uint *vt, const int vt_half,
                                           const __private half *v_zp_ch) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint w = vt[cd * 8 + vt_half + u];
#if V_I8_CONVERT && VAL_ZERO_POINTS
            const half4 deq4 = convert_half4(as_char4(w)) - (half4)v_zp_ch[cd];
#elif V_I8_CONVERT
            const half4 deq4 = convert_half4(as_char4(w));
#else
            const half4 deq4 = (half4)(I8_TO_HALF(w, 0), I8_TO_HALF(w, 8), I8_TO_HALF(w, 16), I8_TO_HALF(w, 24)) - (half4)v_zp_ch[cd];
#endif
            // f16 VNNI operand: vb[cd][key_pair] packs keys (2*key_pair, 2*key_pair+1).
            vb[cd][u * 2 + 0] = as_int(deq4.lo);
            vb[cd][u * 2 + 1] = as_int(deq4.hi);
        }
    }
}
#endif

#if USE_2D_BLOCK_IO_V_I8 && !KV_COMP_PER_CHANNEL
// Per-token V scale and zp of this cp block. The scale depends only on the key, and pA is already
// lane = key, so it folds into pA with a per-lane multiply instead of being broadcast across V's
// head-dim lanes; zp is a subtraction, so it stays on the V side and is returned. Kept in half:
// V_scales/V_zp are half (a bf16 scale widens to it exactly in half's normal range), and half
// arithmetic is bit-identical to the float path over the int8 range. The returned zp has
// the bias-trick widen bias folded in (zp + 1152.0h; bf16 keeps the raw zp); keys at/past k get
// scale 0 (and zp 0), which zeroes their product.
SDPA_OCL_INLINE half FUNC(v_i8_comp_fold)(OPTIONAL_SHAPE_INFO_ARG __private short8 *pA,
                                          const __global VAL_ATTR_SCALES_DATA_T *V_scales,
                                          const __global VAL_ATTR_ZP_DATA_T *V_zp, const uint v_comp_base,
                                          const int k0, const int cp, const int k, const size_t lane) {
    const int vs_key = k0 + cp * DPAS_K + lane;
    const uint vs_co = v_comp_base + VAL_COMP_OFF(0, 0, vs_key, 0);
    const half vs_c = (vs_key < k) ? V_COMP_SCALE_TO_HALF(V_scales[vs_co]) : (half)0.0f;
#if INPUT0_IS_BF16
    const half vzb_c = (vs_key < k) ? convert_half(V_zp[vs_co]) : (half)0.0f;
#else
    const half vzb_c = (vs_key < k) ? (convert_half(V_zp[vs_co]) + (half)1152.0h) : (half)1152.0h;
#endif
    #pragma unroll
    for (int r = 0; r < sv_score_blocks; ++r)
#if INPUT0_IS_BF16
        pA[r] = as_short8(_convert_bfloat168_as_ushort8(
            _convert_as_bfloat168_float8(as_ushort8(pA[r])) * convert_float(vs_c)));
#else
        pA[r] = as_short8(as_half8(pA[r]) * vs_c);
#endif
    return vzb_c;
}

// Dequant of the cp block's half (vt_half) of the paired read into the f16 VNNI operand, with no
// subgroup shuffle: shift+mask byte extract, widen as as_half(0x6480 ^ byte) == byte + 1152, subtract
// the folded zp + 1152 (the scale is already in pA).
SDPA_OCL_INLINE void FUNC(v_i8_dequant)(__private int8 *vb, __private half4 *zpb4, const __private uint *vt,
                                        const int vt_half, const half vzb_c) {
    FUNC_CALL(zp_bcast16)(zpb4, vzb_c);
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint w = vt[cd * 8 + vt_half + u];
#if INPUT0_IS_BF16
            const float4 wide4 = (float4)(convert_float(as_char((uchar)((w >>  0) & 0xFFu))),
                                          convert_float(as_char((uchar)((w >>  8) & 0xFFu))),
                                          convert_float(as_char((uchar)((w >> 16) & 0xFFu))),
                                          convert_float(as_char((uchar)((w >> 24) & 0xFFu))));
            const float4 deq4 = wide4 - convert_float4(zpb4[u]);
            const ushort4 enc4 = _convert_bfloat164_as_ushort4(deq4);
            vb[cd][u * 2 + 0] = as_int(enc4.lo);
            vb[cd][u * 2 + 1] = as_int(enc4.hi);
#else
            const half4 wide4 = (half4)(as_half((ushort)(0x6480 ^ ((w >>  0) & 0xFFu))),
                                        as_half((ushort)(0x6480 ^ ((w >>  8) & 0xFFu))),
                                        as_half((ushort)(0x6480 ^ ((w >> 16) & 0xFFu))),
                                        as_half((ushort)(0x6480 ^ ((w >> 24) & 0xFFu))));
            const half4 deq4 = wide4 - zpb4[u];
            // f16 VNNI operand: vb[cd][key_pair] packs keys (2*key_pair, 2*key_pair+1), which are
            // exactly deq4.lo / .hi for key_pairs (u*2, u*2+1).
            vb[cd][u * 2 + 0] = as_int(deq4.lo);
            vb[cd][u * 2 + 1] = as_int(deq4.hi);
#endif
        }
    }
}
#endif

#if KV_COMP_PER_CHANNEL
// Per-channel V zp and scale of every value block, for the whole workgroup: lane l of block cd is column
// V_COMP_COLUMN(sg_j0_sv, cd, l) (sg_j0_sv + cd * SUBGROUP_SIZE + l, or the permuted window of PLAIN_V_U4_PERMUTED). The V
// reads subtract the zp; the scale is linear in the S*V sum, so it multiplies the output
// column once in the epilogue (in float) instead of every V element. Columns at/past dv get 0 (they are not stored). A
// symmetric cache has zp 0. NEG_X5 == 2 (negative control) takes the neighbouring column's.
SDPA_OCL_INLINE void FUNC(v_comp_per_channel)(OPTIONAL_SHAPE_INFO_ARG __private half *v_zp_ch, __private float *v_sc_ch,
                                              const __global VAL_ATTR_SCALES_DATA_T *V_scales,
    #if VAL_ZERO_POINTS
                                              const __global VAL_ATTR_ZP_DATA_T *V_zp,
    #endif
                                              const uint v_ch_base, const int dv, const size_t sg_j0_sv, const int lane_i) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        const int col = V_COMP_COLUMN(sg_j0_sv, cd, lane_i);
        const bool ok = col < dv;
    #if NEG_X5 == 2
        const uint off = v_ch_base + VAL_COMP_OFF(0, 0, 0, col ^ 1);
    #else
        const uint off = v_ch_base + VAL_COMP_OFF(0, 0, 0, col);
    #endif
        v_sc_ch[cd] = ok ? V_COMP_SCALE_TO_FLOAT(V_scales[off]) : 0.0f;
    #if VAL_ZERO_POINTS
        v_zp_ch[cd] = ok ? convert_half(V_zp[off]) : (half)0.0h;
    #else
        v_zp_ch[cd] = (half)0.0h;
    #endif
    }
}
#endif

#if USE_2D_BLOCK_IO_V_U4
// Packed 4-bit V (PLAIN_KV_U4, column 2b in the low nibble of byte b, 2b + 1 in the high one). An 8-bit transform read
// of 16 packed bytes x 32 keys at the byte of the 32-column window holding block cd hands lane L byte L, i.e. columns
// 2L and 2L + 1 of the window, 4 consecutive keys per uint; uints 0..3 hold the keys of cp and 4..7 those of cp + 1. So,
// like v_i8_read, it is issued on even cp only, and once per value-block pair (one block per subgroup reads its pair's
// window; columns past the row read as 0).
SDPA_OCL_INLINE void FUNC(v_u4_read)(__private uint *vt, const __global VAL_DATA_T *V, const int VD_w, const int VD_h,
                                     const int VD_p, const size_t sg_j0_sv, const int k0, const int cp) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; cd += 2) {
        intel_sub_group_2d_block_read_transform_8b_32r16x1c(
            (global void *)V, VD_w, VD_h, VD_p,
            (int2)((((int)sg_j0_sv + cd * SUBGROUP_SIZE) / (2 * SUBGROUP_SIZE)) * SUBGROUP_SIZE, k0 + cp * DPAS_K),
            (private uint *)&vt[(cd / 2) * 8]);
    }
}
#endif

#if USE_2D_BLOCK_IO_V_U4 || (V_TRANSPOSED && PLAIN_KV_U4)
// Block cd takes nibble V_U4_PARITY of every lane's own byte (lane L = column 2L + parity of the window, see
// PLAIN_V_U4_PERMUTED), then v_i8_dequant_ch's zp subtraction. NEG_X5 == 4 (negative control) swaps the nibbles.
SDPA_OCL_INLINE void FUNC(v_u4_dequant)(__private int8 *vb, const __private uint *vt, const int vt_half,
                                        const __private half *v_zp_ch, const size_t sg_j0_sv) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
    #if NEG_X5 == 4
        const uint nsh = V_U4_PARITY(sg_j0_sv, cd) ? 0u : 4u;
    #else
        const uint nsh = V_U4_PARITY(sg_j0_sv, cd) ? 4u : 0u;
    #endif
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint w = vt[(cd / 2) * 8 + vt_half + u];
            const half4 deq4 = (half4)(PLAIN_U4_TO_HALF(w, nsh), PLAIN_U4_TO_HALF(w, 8 + nsh), PLAIN_U4_TO_HALF(w, 16 + nsh),
                                       PLAIN_U4_TO_HALF(w, 24 + nsh)) - (half4)v_zp_ch[cd];
            vb[cd][u * 2 + 0] = as_int(deq4.lo);
            vb[cd][u * 2 + 1] = as_int(deq4.hi);
        }
    }
}
#endif

#if KV_COMP_PER_CHANNEL && !USE_2D_BLOCK_IO_V_I8 && !USE_2D_BLOCK_IO_V_U4
// Per-channel V where no block read applies: one byte per (key, column), lane = column (for the packed 4-bit cache byte
// column / 2, nibble column & 1), with the zp subtraction of v_i8_dequant_ch. A key at/past k or a column at/past dv
// leaves its element 0.
SDPA_OCL_INLINE void FUNC(v_tile_gather_ch)(__private int8 *vb, const __global VAL_DATA_T *V, const uint ldv,
                                            const __private half *v_zp_ch, const int k0, const int cp, const int k,
                                            const int dv, const size_t sg_j0_sv, const int lane_i) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        vb[cd] = (int8)0;
        const int value = (int)sg_j0_sv + cd * SUBGROUP_SIZE + lane_i;
#if PLAIN_KV_U4
        const int col = value / 2;
    #if NEG_X5 == 4
        const uint nsh = (value & 1) ? 0u : 4u;
    #else
        const uint nsh = (value & 1) ? 4u : 0u;
    #endif
#else
        const int col = value;
#endif
        if (value < dv) {
            #pragma unroll
            for (int key_pair = 0; key_pair < 8; ++key_pair) {
                const int key0 = k0 + cp * DPAS_K + key_pair * 2;
                half2 vv = (half2)0.0h;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if (key0 + j < k) {
                        const uchar byte = ((const global uchar *)V)[(size_t)(key0 + j) * ldv + col];
#if PLAIN_KV_U4
                        vv[j] = PLAIN_U4_TO_HALF(byte, nsh) - v_zp_ch[cd];
#else
                        vv[j] = I8_TO_HALF(byte, 0) - v_zp_ch[cd];
#endif
                    }
                }
                vb[cd][key_pair] = as_int(vv);
            }
        }
    }
}
#endif

#if IS_PA_MIXED && IS_PA_KV_COMPRESSED
#if SG8
// SG8: lane l of pA holds keys (2l, 2l + 1) of the cp block (one page) for every query component, so the lane folds the
// scales of both keys -- one dword of the comp array, the keys being even-aligned in their page -- and returns both zps as
// a half2 for the V dequant (pa_v_tile_q_gather() broadcasts key pair kp from lane kp). Keys at/past k get scale and zp 0
// by a select, so a NaN in a slot no key filled stays out.
SDPA_OCL_INLINE half2 FUNC(pa_v_comp_fold)(__private int8 *pA, const __global VAL_DATA_T *V, const PA_PAGE_T v_blk,
                                           const int k0, const int cp, const int k, const size_t b0_kv,
                                           const size_t lane) {
    const int key0 = k0 + cp * DPAS_K + 2 * (int)lane;
    const global uint *v_comp_pa = (const global uint *)(V + PA_V_PAGE_OFF(v_blk, b0_kv) + PA_V_COMP_OFF);
    const int tok0 = key0 % PAGED_ATTENTION_BLOCK_SIZE;
    half2 vs_c = as_half2(v_comp_pa[tok0 / 2]);
    half2 v_zp = as_half2(v_comp_pa[(PAGED_ATTENTION_BLOCK_SIZE + tok0) / 2]);
    vs_c.s0 = (key0 < k) ? vs_c.s0 : (half)0.0h;
    v_zp.s0 = (key0 < k) ? v_zp.s0 : (half)0.0h;
    vs_c.s1 = (key0 + 1 < k) ? vs_c.s1 : (half)0.0h;
    v_zp.s1 = (key0 + 1 < k) ? v_zp.s1 : (half)0.0h;
#if defined(NEG_SG8) && NEG_SG8 == 20
    // Negative control: the scales of the two keys swapped.
    vs_c = vs_c.s10;
#endif
    const half16 vs_c16 = (half16)(vs_c, vs_c, vs_c, vs_c, vs_c, vs_c, vs_c, vs_c);
    #pragma unroll
    for (int r = 0; r < sv_score_blocks; ++r)
        pA[r] = as_int8(as_half16(pA[r]) * vs_c16);
    return v_zp;
}
#else
// Compressed V page comp of this cp block: per-key scale/zp from the page's comp region
// (PA_V_COMP_OFF: [token], [block_size + token]); a cp block is one page, so lane == token. The scale
// folds into pA as in the plain-SDPA path (f16 only: every PA compressed path assumes f16) and the
// zp is returned for the dequant. Keys at/past k get scale and zp 0.
SDPA_OCL_INLINE half FUNC(pa_v_comp_fold)(__private short8 *pA, const __global VAL_DATA_T *V, const PA_PAGE_T v_blk,
                                          const int k0, const int cp, const int k, const size_t b0_kv,
                                          const size_t lane) {
    const int vs_key_pa = k0 + cp * DPAS_K + lane;
    // v_blk is the page of the block's first key (pa_v_pages()); a lane at/past k reads that page or page 0 and
    // has its values replaced, so the loads need no per-lane branch.
    const global half *v_comp_pa =
        (const global half *)(V + PA_V_PAGE_OFF(v_blk, b0_kv) + PA_V_COMP_OFF);
    const int vs_tok_pa = vs_key_pa % PAGED_ATTENTION_BLOCK_SIZE;
    const half vs_c_raw = v_comp_pa[vs_tok_pa];
    const half v_zp_raw = v_comp_pa[PAGED_ATTENTION_BLOCK_SIZE + vs_tok_pa];
    const half vs_c_pa = (vs_key_pa < k) ? vs_c_raw : (half)0.0f;
    const half v_zp_c = (vs_key_pa < k) ? v_zp_raw : (half)0.0f;

    #pragma unroll
    for (int r = 0; r < sv_score_blocks; ++r)
        pA[r] = as_short8(as_half8(pA[r]) * vs_c_pa);
    return v_zp_c;
}
#endif  // SG8
#endif

#if IS_PA_MIXED && IS_PA_KV_COMPRESSED && USE_2D_BLOCK_IO_V_PA_I8
// i8/u4 V page: the data region is a [PAGED_ATTENTION_BLOCK_SIZE tokens, PA_V_ROW_ELEMS] byte tile
// whose pitch passes the host's block2d rule. The 8b transform is 32-row only on Xe2 while a page
// has 16 tokens, so the height is clamped and uints 0..3 are used; two cp blocks cannot share a read
// (pages not adjacent). The scale is already in pA, so only the zp subtraction happens here.
SDPA_OCL_INLINE void FUNC(pa_v_tile_q_b2d)(__private int8 *vb, __private uint *vt_pa, __private half4 *vzp4,
                                           const __global VAL_DATA_T *V, const size_t v_page_base, const int cp_key0,
                                           const int k, const int dv, const size_t sg_j0_sv, const half v_zp_c) {
    const int vp_rows = PA_PAGE_ROWS(k, cp_key0);
    if (vp_rows > 0) {
        #if IS_PA_K_U4
        // One byte per value PAIR, so the row is PA_V_ROW_ELEMS bytes wide.
        const int VP_w = PA_V_ROW_ELEMS;
        const int VP_p = PA_V_ROW_ELEMS;
        #else
        const int VP_w = dv;                  // bytes: i8, one byte per value
        const int VP_p = V_HEAD_SIZE;          // bytes: data row pitch, NOT ADJUSTED
        #endif
        #pragma unroll
        for (int cd = 0; cd < sv_value_blocks; ++cd) {
            const int vcol = sg_j0_sv + cd * SUBGROUP_SIZE;
            intel_sub_group_2d_block_read_transform_8b_32r16x1c(
                (global void *)(V + v_page_base), VP_w, vp_rows, VP_p,
                // u4 folds the upper half of the head dim back onto its low twin; the nibble select
                // below picks which one this tile wants. Both the base and PA_V_ROW_ELEMS are
                // multiples of SUBGROUP_SIZE, so a 16-lane tile never straddles the split. Identity
                // for i8.
                (int2)(PA_V_U4_COL(vcol), 0),
                (private uint *)&vt_pa[cd * 8]);
        }
    } else {
        #pragma unroll
        for (int u = 0; u < 8 * sv_value_blocks; ++u)
            vt_pa[u] = 0u;
    }
    FUNC_CALL(zp_bcast16)(vzp4, v_zp_c);
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        #if IS_PA_K_U4
        // Which nibble this tile's head dims live in. Uniform across the subgroup (the split point is
        // a multiple of SUBGROUP_SIZE), so it folds into the shift amount rather than a per-lane
        // select.
        const int v_hi = PA_V_U4_HI(sg_j0_sv + cd * SUBGROUP_SIZE);
        #endif
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint w = vt_pa[cd * 8 + u];
            // Each uint packs 4 consecutive tokens as signed bytes, token u*4+b in byte b -- the same
            // packing the plain-SDPA i8 V path decodes.
            #if IS_PA_K_U4
            // Token b is byte b of w, i.e. the low or high byte of word b / 2.
            const ushort2 w2 = as_ushort2(w);
            const ushort nsh = (ushort)(v_hi ? 4 : 0);
            const half4 q4 = (half4)(U4_TO_HALF(w2.s0, nsh), U4_TO_HALF(w2.s0, (ushort)(8 + nsh)),
                                     U4_TO_HALF(w2.s1, nsh), U4_TO_HALF(w2.s1, (ushort)(8 + nsh)));
            #else
            // Exact widen on 16-bit words, as for u4 (I8_TO_HALF).
            const ushort2 w2 = as_ushort2(w);
            const half4 q4 = (half4)(I8_TO_HALF(w2.s0, (ushort)0), I8_TO_HALF(w2.s0, (ushort)8),
                                     I8_TO_HALF(w2.s1, (ushort)0), I8_TO_HALF(w2.s1, (ushort)8));
            #endif
            const half4 deq4 = q4 - vzp4[u];
            // f16 VNNI operand: vb[cd][key_pair] packs keys (2*kp, 2*kp+1), and deq4 already holds
            // keys u*4..u*4+3 in order, so .lo/.hi are exactly key_pairs (u*2, u*2+1).
            vb[cd][u * 2 + 0] = as_int(deq4.lo);
            vb[cd][u * 2 + 1] = as_int(deq4.hi);
        }
    }
}
#endif

#if PA_MIXED_PREFETCH_V
// This key tile's V cache rows, the block columns pa_v_tile_q_b2d() reads for this subgroup, prefetched when the
// iteration starts so that they arrive during the KQ loop. Same surfaces and coordinates as the read.
SDPA_OCL_INLINE void FUNC(pa_v_tile_prefetch)(const __global VAL_DATA_T *V, const __private PA_PAGE_T *v_blk, const int k0,
                                              const int k, const int dv, const size_t sg_j0_sv, const size_t b0_kv) {
    #if IS_PA_K_U4
    const int VP_w = PA_V_ROW_ELEMS;
    const int VP_p = PA_V_ROW_ELEMS;
    #else
    const int VP_w = dv;
    const int VP_p = V_HEAD_SIZE;
    #endif
    #pragma unroll
    for (int cp = 0; cp < sv_key_blocks; ++cp) {
        const int vp_rows = PA_PAGE_ROWS(k, k0 + cp * DPAS_K);
        if (vp_rows > 0) {
            #pragma unroll
            for (int cd = 0; cd < sv_value_blocks; ++cd)
                intel_sub_group_2d_block_prefetch_8b_32r16x1c(
                    (global void *)(V + PA_V_PAGE_OFF(v_blk[cp], b0_kv)), VP_w, vp_rows, VP_p,
                    (int2)(PA_V_U4_COL(sg_j0_sv + cd * SUBGROUP_SIZE), 0));
        }
    }
}
#endif

#if IS_PA_MIXED && IS_PA_KV_COMPRESSED && USE_1D_BLOCK_IO_V_PA_U4
// u4 V page by whole-page 1D reads: the same dequant and vb writes as the scalar gather, only the
// load differs, so SDPA_OCL_V_PA_1D=0 bisects the read alone. The column group comes from sg_j0_sv
// (not a constant), so the base is biased by it and the index taken at c = 0 (see PA_PAGE_*), one
// read per cd. No per-key `key < k` guard (as in the block2d read): a key at/past k has a probability
// of exactly 0, so its V value only has to be finite -- a nibble is, and v_zp_c is 0 there.
SDPA_OCL_INLINE void FUNC(pa_v_tile_u4_1d)(__private int8 *vb, __private uchar16 *v_pg, const __global VAL_DATA_T *V,
                                           const size_t v_page_base, const int dv, const size_t sg_j0_sv,
                                           const size_t lane, const half v_zp_c) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        vb[cd] = (int8)0;
        const int value = sg_j0_sv + cd * SUBGROUP_SIZE + lane;
        const int v_base = sg_j0_sv + cd * SUBGROUP_SIZE;
        // Nibble select as a uniform shift amount (v_hi is subgroup-uniform, not a compile-time constant).
        const uint v_sh = PA_V_U4_HI(v_base) ? 4u : 0u;
        const global uchar *v_pg_base =
            (const global uchar *)(V + v_page_base) + PA_V_U4_COL(v_base);
        #pragma unroll
        for (int r = 0; r < PA_PAGE_READS(PA_V_ROW_ELEMS); ++r)
            v_pg[r] = intel_sub_group_block_read_uc16(v_pg_base + r * PA_PAGE_RD_BYTES);
        if (value < dv) {
            #pragma unroll
            for (int key_pair = 0; key_pair < DPAS_ROWS; ++key_pair) {
                // The token index IS the key's block-local index (the cp block is one page), spelled
                // as the loop constant because PA_PAGE_R/I need it at compile time.
                const int t0 = key_pair * 2;
                const int t1 = t0 + 1;
                const uint vb0 = (uint)v_pg[PA_PAGE_R(PA_V_ROW_ELEMS, t0, 0)]
                                           [PA_PAGE_I(PA_V_ROW_ELEMS, t0, 0)];
                const uint vb1 = (uint)v_pg[PA_PAGE_R(PA_V_ROW_ELEMS, t1, 0)]
                                           [PA_PAGE_I(PA_V_ROW_ELEMS, t1, 0)];
                half2 vv;
                vv[0] = (half)((vb0 >> v_sh) & 0x0Fu) -
                        sub_group_broadcast(v_zp_c, key_pair * 2 + 0);
                vv[1] = (half)((vb1 >> v_sh) & 0x0Fu) -
                        sub_group_broadcast(v_zp_c, key_pair * 2 + 1);
                vb[cd][key_pair] = as_int(vv);
            }
        }
    }
}
#endif

#if IS_PA_MIXED && !IS_PA_KV_COMPRESSED && USE_2D_BLOCK_IO_V_PA
// f16 V page: a [PAGED_ATTENTION_BLOCK_SIZE tokens, V_HEAD_SIZE] row-major tile, so the 16b
// VNNI-transform read applies with the page as the surface and V_HEAD_SIZE as the pitch. The height
// is clamped to the tokens the page holds (unwritten slots could be NaN, which would survive the zero
// score); a block entirely at/past k (height <= 0 is not a legal read) is zero-filled -- reachable on
// the last k0 tile, and cp_key0 is constant only in cp, so this stays a real (uniform) branch.
SDPA_OCL_INLINE void FUNC(pa_v_tile_b2d16)(__private int8 *vb, const __global VAL_DATA_T *V, const size_t v_page_base,
                                           const int cp_key0, const int k, const int dv, const size_t sg_j0_sv) {
    const int vp_rows = PA_PAGE_ROWS(k, cp_key0);
    if (vp_rows > 0) {
        const global half *Vp = (const global half *)(V + v_page_base);
        const int VP_w = dv * (int)sizeof(half);
        const int VP_p = V_HEAD_SIZE * (int)sizeof(half);
        FUNC_CALL(v_tile_b2d16)(vb, Vp, VP_w, vp_rows, VP_p, 0, sg_j0_sv, 0, 0, 0);   // row 0 of the page
    } else {
        #pragma unroll
        for (int cd = 0; cd < sv_value_blocks; ++cd)
            vb[cd] = (int8)0;
    }
}
#endif

// ---- Per-value scalar gathers: the fallbacks wherever no block read applies. One message per
// (value, key pair); a key at/past k (or a value at/past dv) leaves its element 0.

#if IS_PA_MIXED && IS_PA_KV_COMPRESSED && !USE_2D_BLOCK_IO_V_PA_I8 && !USE_1D_BLOCK_IO_V_PA_U4
#if SG8
// SG8 compressed V page: the same B operand as the SG16 gather (lane = value, component kp = keys (2 kp, 2 kp + 1) of the cp
// block), with the zps of key pair kp taken from lane kp of pa_v_comp_fold()'s half2 (SG8 has no lanes 8..15 to broadcast a
// key's zp from). The broadcasts are collectives, so they come first, outside the per-lane value guard. A u4 row is
// PA_V_ROW_ELEMS bytes in the split convention (byte b holds value b in its low nibble and b + PA_V_ROW_ELEMS in its high
// one); an 8-value group never straddles the split, since PA_V_ROW_ELEMS is a multiple of 16, so the nibble is uniform.
SDPA_OCL_INLINE void FUNC(pa_v_tile_q_gather)(__private int8 *vb, const __global VAL_DATA_T *V, const size_t v_page_base,
                                              const int cp_key0, const int k, const int dv, const size_t sg_j0_sv,
                                              const size_t lane, const int lane_i, const half2 v_zp_c) {
    half2 zp2[DPAS_ROWS];
    #pragma unroll
    for (int key_pair = 0; key_pair < DPAS_ROWS; ++key_pair) {
#if defined(NEG_SG8) && NEG_SG8 == 21
        // Negative control: the zps of the next key pair.
        zp2[key_pair] = as_half2(sub_group_broadcast(as_uint(v_zp_c), (key_pair + 1) % SUBGROUP_SIZE));
#else
        zp2[key_pair] = as_half2(sub_group_broadcast(as_uint(v_zp_c), key_pair));
#endif
    }
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        vb[cd] = (int8)0;
        const int value = sg_j0_sv + cd * SUBGROUP_SIZE + lane_i;
#if IS_PA_K_U4
        const int v_base = sg_j0_sv + cd * SUBGROUP_SIZE;
    #if defined(NEG_SG8) && NEG_SG8 == 26
        // Negative control: the other nibble, i.e. the value PA_V_ROW_ELEMS away.
        const uint v_sh = PA_V_U4_HI(v_base) ? 0u : 4u;
    #else
        const uint v_sh = PA_V_U4_HI(v_base) ? 4u : 0u;
    #endif
        const int v_addr = PA_V_U4_COL(v_base) + lane_i;
#endif
        if (value < dv) {
            #pragma unroll
            for (int key_pair = 0; key_pair < DPAS_ROWS; ++key_pair) {
                const int key0 = cp_key0 + key_pair * 2;
                const size_t row0 = v_page_base + (size_t)(key0 % PAGED_ATTENTION_BLOCK_SIZE) * PA_V_ROW_ELEMS;
                const size_t row1 = v_page_base + (size_t)((key0 + 1) % PAGED_ATTENTION_BLOCK_SIZE) * PA_V_ROW_ELEMS;
                half2 vv = (half2)0.0h;
#if IS_PA_K_U4
                if (key0 < k)
                    vv.s0 = (half)(((uint)(uchar)V[row0 + v_addr] >> v_sh) & 0x0Fu) - zp2[key_pair].s0;
                if (key0 + 1 < k)
                    vv.s1 = (half)(((uint)(uchar)V[row1 + v_addr] >> v_sh) & 0x0Fu) - zp2[key_pair].s1;
#else
                if (key0 < k)
                    vv.s0 = (half)(char)V[row0 + value] - zp2[key_pair].s0;
                if (key0 + 1 < k)
                    vv.s1 = (half)(char)V[row1 + value] - zp2[key_pair].s1;
#endif
                vb[cd][key_pair] = as_int(vv);
            }
        }
    }
}
#else
// Compressed V page (SDPA_OCL_V_PA_I8_2D=0, or a pitch that fails the block2d rule): the same dequant
// as the block reads, one message per value per key pair.
SDPA_OCL_INLINE void FUNC(pa_v_tile_q_gather)(__private int8 *vb, const __global VAL_DATA_T *V, const size_t v_page_base,
                                              const int cp_key0, const int k, const int dv, const size_t sg_j0_sv,
                                              const size_t lane, const int lane_i, const half v_zp_c) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        vb[cd] = (int8)0;
        const int value = sg_j0_sv + cd * SUBGROUP_SIZE + lane;
        #if IS_PA_K_U4
        // Two head dims share a byte, so the address is the folded byte column plus the lane; the
        // nibble is the TILE's, hence uniform across the subgroup.
        const int v_base = sg_j0_sv + cd * SUBGROUP_SIZE;
        const int v_hi = PA_V_U4_HI(v_base);
        const int v_addr = PA_V_U4_COL(v_base) + lane_i;
        #endif
        if (value < dv) {
            #pragma unroll
            for (int key_pair = 0; key_pair < DPAS_ROWS; ++key_pair) {
                const int key0 = cp_key0 + key_pair * 2;
                const int key1 = key0 + 1;
                half2 vv = (half2)0.0h;
                if (key0 < k) {
                    const int t0 = key0 % PAGED_ATTENTION_BLOCK_SIZE;
                    #if IS_PA_K_U4
                    const uint vb0 = (uint)(uchar)V[v_page_base + (size_t)t0 * PA_V_ROW_ELEMS + v_addr];
                    vv[0] = (half)U4_NIBBLE_SEL(vb0, v_hi) -
                            sub_group_broadcast(v_zp_c, key_pair * 2 + 0);
                    #else
                    vv[0] = (half)(char)V[v_page_base + (size_t)t0 * V_HEAD_SIZE + value] -
                            sub_group_broadcast(v_zp_c, key_pair * 2 + 0);
                    #endif
                }
                if (key1 < k) {
                    const int t1 = key1 % PAGED_ATTENTION_BLOCK_SIZE;
                    #if IS_PA_K_U4
                    const uint vb1 = (uint)(uchar)V[v_page_base + (size_t)t1 * PA_V_ROW_ELEMS + v_addr];
                    vv[1] = (half)U4_NIBBLE_SEL(vb1, v_hi) -
                            sub_group_broadcast(v_zp_c, key_pair * 2 + 1);
                    #else
                    vv[1] = (half)(char)V[v_page_base + (size_t)t1 * V_HEAD_SIZE + value] -
                            sub_group_broadcast(v_zp_c, key_pair * 2 + 1);
                    #endif
                }
                vb[cd][key_pair] = as_int(vv);
            }
        }
    }
}
#endif  // SG8
#endif

#if IS_PA_MIXED && !IS_PA_KV_COMPRESSED && !USE_2D_BLOCK_IO_V_PA
// f16 V page with a pitch the block2d rule rejects.
SDPA_OCL_INLINE void FUNC(pa_v_tile_gather)(__private int8 *vb, const __global VAL_DATA_T *V, const size_t v_page_base,
                                            const int cp_key0, const int k, const int dv, const size_t sg_j0_sv,
                                            const size_t lane) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        vb[cd] = (int8)0;
        const int value = sg_j0_sv + cd * SUBGROUP_SIZE + lane;
        if (value < dv) {
            #pragma unroll
            for (int key_pair = 0; key_pair < DPAS_ROWS; ++key_pair) {
                const int key0 = cp_key0 + key_pair * 2;
                const int key1 = key0 + 1;
                half2 vv = (half2)0.0h;
                if (key0 < k) {
                    vv[0] = V[v_page_base +
                              (size_t)(key0 % PAGED_ATTENTION_BLOCK_SIZE) * V_HEAD_SIZE + value];
                }
#if defined(NEG_SG8) && NEG_SG8 == 38
                if (true) {  // negative control: the odd row of a pair read at/past k too
#else
                if (key1 < k) {
#endif
                    vv[1] = V[v_page_base +
                              (size_t)(key1 % PAGED_ATTENTION_BLOCK_SIZE) * V_HEAD_SIZE + value];
                }
                vb[cd][key_pair] = as_int(vv);
            }
        }
    }
}
#endif

#if SG8 && IS_PA_MIXED && PA_CUR_KV_F16
// SG8 Vc read (PA_CUR_KV_F16): the S*V B operand of a tile of new tokens from the raw V input, in the page gathers' layout
// (lane = value, component kp = keys (2 kp, 2 kp + 1) of the cp block, the low half the even key). Vc holds the q new
// tokens, key `key` in row key - past_len; a key at/past k or a value at/past dv stays 0. Raw 2-byte elements: the DPAS
// takes them as they are.
SDPA_OCL_INLINE void FUNC(vc_tile_gather)(__private int8 *vb, const __global ushort *Vc, const uint ldv, const int k0,
                                          const int cp, const int k, const int past_len, const int dv,
                                          const size_t sg_j0_sv, const int lane_i) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        vb[cd] = (int8)0;
        const int value = sg_j0_sv + cd * SUBGROUP_SIZE + lane_i;
        if (value < dv) {
            #pragma unroll
            for (int key_pair = 0; key_pair < DPAS_ROWS; ++key_pair) {
                const int key0 = k0 + cp * DPAS_K + 2 * key_pair;
#if defined(NEG_SG8) && NEG_SG8 == 28
                // Negative control: the next token's V row (a key at/past k still reads nothing).
                const int row0 = key0 - past_len + 1;
                const int rows = k - past_len;
                const uint lo = (key0 < k && row0 < rows) ? Vc[(size_t)row0 * ldv + value] : 0u;
                const uint hi = (key0 + 1 < k && row0 + 1 < rows) ? Vc[(size_t)(row0 + 1) * ldv + value] : 0u;
#else
                const int row0 = key0 - past_len;
                const uint lo = (key0 < k) ? Vc[(size_t)row0 * ldv + value] : 0u;
                const uint hi = (key0 + 1 < k) ? Vc[(size_t)(row0 + 1) * ldv + value] : 0u;
#endif
                vb[cd][key_pair] = (int)(lo | (hi << 16));
            }
        }
    }
}
#endif

#if V_TRANSPOSED && !KV_COMP_PER_CHANNEL
// V stored [value][key] (value order {..,3,2}, e.g. the GQA decomposition's [B, KV heads, head size, S] cache): lane L of
// value block cd needs the 16 keys of the cp block in its OWN row (ldvt elements apart), i.e. 32 contiguous bytes, read as
// 8 dwords. A row that starts 2 B off a dword (value * ldvt + key odd, e.g. an odd S) reads them from the dword above its
// start, takes its first key from the dword below (kept from the previous cp block, vt_carry) and shifts by 16 bits. A cp
// block reaching the last key reads key by key, zero past k, and one past it reads nothing, so nothing past the key range
// is read (a windowed view's padding or the next row may hold anything). Lanes past dv read the last row and are zeroed.
// Where the 2D block rules hold (vt_2d, decided once per workgroup) a 32b transpose read does it all.
SDPA_OCL_INLINE void FUNC(v_tile_t)(__private int8 *vb, __private uint *vt_carry, const __global VAL_DATA_T *V,
                                    const uint ldvt, const int k0, const int cp, const int k, const int dv,
                                    const size_t sg_j0_sv, const size_t lane, const bool vt_2d, const bool vt_shift,
                                    const __global void *VT_b2d, const int VT_w, const int VT_p, const int VT_x0) {
    const int key0 = k0 + cp * DPAS_K;
#if V_T_2D
    if (vt_2d) {
        // The [value rows][key-pair dwords] surface: the 32b transpose read gives lane L row y + L (a value) with dword
        // i = keys (2i, 2i + 1), i.e. the B operand. The surface ends at the last key and the last value (zero past them).
        #pragma unroll
        for (int cd = 0; cd < sv_value_blocks; ++cd)
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)VT_b2d, VT_w, dv, VT_p,
                                                                (int2)(VT_x0 + key0 / 2, (int)sg_j0_sv + cd * SUBGROUP_SIZE),
                                                                (private uint *)&vb[cd]);
        return;
    }
#endif
    if (key0 + DPAS_K < k) {
        // Uniform. All value blocks' loads go out before any shift (no branch between them); with no row shifted
        // (vt_shift, uniform) they are the dwords themselves. A shifted row reads keys key0 + 1 .. key0 + 16 (key0 +
        // DPAS_K is a key) and takes (key0 - 1, key0) from the previous cp block's last dword, read here for the first
        // block: the blocks run in order from cp 0 and a skip drops only the last ones.
        uint8 a[sv_value_blocks];
        if (vt_shift) {
            uint mis[sv_value_blocks];
            #pragma unroll
            for (int cd = 0; cd < sv_value_blocks; ++cd) {
                const int value = (int)sg_j0_sv + cd * SUBGROUP_SIZE + (int)lane;
                const global ushort *row = (const global ushort *)V + (size_t)min(value, dv - 1) * ldvt + key0;
                mis[cd] = (uint)as_long(row) & 2u;
                a[cd] = vload8(0, (const global uint *)((const global char *)row + mis[cd]));
                if (cp == 0)
                    vt_carry[cd] = *(const global uint *)((const global char *)row - mis[cd]);
            }
            #pragma unroll
            for (int cd = 0; cd < sv_value_blocks; ++cd) {
                const int value = (int)sg_j0_sv + cd * SUBGROUP_SIZE + (int)lane;
                uint prev = vt_carry[cd];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint cur = a[cd][i];
                    const uint w = mis[cd] ? ((prev >> 16) | (cur << 16)) : cur;
                    prev = cur;
                    vb[cd][i] = (value < dv) ? as_int(w) : 0;
                }
                vt_carry[cd] = a[cd].s7;
            }
        } else {
            #pragma unroll
            for (int cd = 0; cd < sv_value_blocks; ++cd) {
                const int value = (int)sg_j0_sv + cd * SUBGROUP_SIZE + (int)lane;
                a[cd] = vload8(0, (const global uint *)((const global ushort *)V + (size_t)min(value, dv - 1) * ldvt + key0));
            }
            #pragma unroll
            for (int cd = 0; cd < sv_value_blocks; ++cd) {
                const int value = (int)sg_j0_sv + cd * SUBGROUP_SIZE + (int)lane;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    vb[cd][i] = (value < dv) ? as_int(a[cd][i]) : 0;
            }
        }
        return;
    }
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        const int value = (int)sg_j0_sv + cd * SUBGROUP_SIZE + (int)lane;
        const global ushort *row = (const global ushort *)V + (size_t)min(value, dv - 1) * ldvt + key0;
        uint w[8];
        if (key0 < k) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = key0 + 2 * i;
                const uint lo = (key < k) ? (uint)row[2 * i] : 0u;
                const uint hi = (key + 1 < k) ? (uint)row[2 * i + 1] : 0u;
                w[i] = lo | (hi << 16);
            }
        } else {
            // A block past the last key (a decode tile is 512 keys) reads nothing. Here, not as an early exit: a branch
            // ahead of the fast path slowed the large decode.
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                w[i] = 0u;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            vb[cd][i] = (value < dv) ? as_int(w[i]) : 0;
    }
}
#endif

#if V_TRANSPOSED && KV_COMP_PER_CHANNEL
// Per-channel V stored [row][key], 1 B per key: an i8 V (a row per value), or the packed 4-bit one (a row per channel
// pair, the even channel in the low nibble). Read j is a value block (i8), or a 32-column window (4-bit: two value
// blocks, lane L = byte row window / 2 + L, i.e. columns 2L and 2L + 1, as v_u4_read() hands them, PLAIN_V_U4_PERMUTED).
// Lane L needs the keys of its OWN row. As v_i8_read(), one read serves two cp blocks (the caller issues it on even cp)
// and gives vt[j * 8 + i] = keys 4i .. 4i + 3 of the pair, the layout v_i8_dequant_ch() / v_u4_dequant() take. Per
// lane: 8 dwords from the dword below the row start, plus one more and a shift by 8 bits per byte when the row starts off
// a dword (row * ldvt + key not a multiple of 4). A pair reaching the last key reads byte by byte, zero past k, and one
// past it reads nothing. Lanes past the rows read the last one (zp 0, not stored). Where the 2D block rules hold (vt_2d,
// decided once per workgroup) a 32b transpose read gives the same dwords.
#if PLAIN_KV_U4
#  define V_T_READS ((sv_value_blocks + 1) / 2)
#  define V_T_ROW(sg_j0, j, l) (V_U4_WINDOW(sg_j0, 2 * (j)) / 2 + (int)(l))
#  define V_T_ROWS(dv) ((dv) / 2)
#else
#  define V_T_READS sv_value_blocks
#  define V_T_ROW(sg_j0, j, l) ((int)(sg_j0) + (j) * SUBGROUP_SIZE + (int)(l))
#  define V_T_ROWS(dv) (dv)
#endif
SDPA_OCL_INLINE void FUNC(v_t_i8_read)(__private uint *vt, const __global VAL_DATA_T *V, const uint ldvt, const int k0,
                                       const int cp, const int k, const int dv, const size_t sg_j0_sv, const size_t lane,
                                       const bool vt_2d, const bool vt_shift, const __global void *VT_b2d, const int VT_w,
                                       const int VT_p, const int VT_x0) {
    const int key0 = k0 + cp * DPAS_K;
#if V_T_2D
    if (vt_2d) {
        // The [rows][4-key dwords] surface: lane L gets row y + L, dword i = keys 4i .. 4i + 3. The surface ends at the
        // last key and the last row (zero past them).
        #pragma unroll
        for (int cd = 0; cd < V_T_READS; ++cd)
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((global void *)VT_b2d, VT_w, V_T_ROWS(dv), VT_p,
                                                                (int2)(VT_x0 + key0 / 4, V_T_ROW(sg_j0_sv, cd, 0)),
                                                                (private uint *)&vt[cd * 8]);
        return;
    }
#endif
#if V_T_READS > 1
    if (key0 + 2 * DPAS_K + 2 < k) {
        // Uniform. With several reads all their loads go out before any shift (no branch between them); with no
        // row shifted (vt_shift, uniform) they are the dwords themselves. The extra dword of a shifted row ends at most 3
        // keys past the pair, all of them keys; an unshifted row reads its last dword again.
        uint8 a[V_T_READS];
        if (vt_shift) {
            uint e[V_T_READS];
            uint mis[V_T_READS];
            #pragma unroll
            for (int cd = 0; cd < V_T_READS; ++cd) {
                const int value = V_T_ROW(sg_j0_sv, cd, lane);
                const global uchar *row = (const global uchar *)V + (size_t)min(value, V_T_ROWS(dv) - 1) * ldvt + key0;
                mis[cd] = (uint)as_long(row) & 3u;
                const global uint *p = (const global uint *)(row - mis[cd]);
                a[cd] = vload8(0, p);
                e[cd] = p[mis[cd] ? 8 : 7];
            }
            #pragma unroll
            for (int cd = 0; cd < V_T_READS; ++cd) {
                const uint sh = mis[cd] * 8u;
                const uint hm = mis[cd] ? 0xFFFFFFFFu : 0u;
                const uint an[9] = {a[cd].s0, a[cd].s1, a[cd].s2, a[cd].s3, a[cd].s4, a[cd].s5, a[cd].s6, a[cd].s7, e[cd]};
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    vt[cd * 8 + i] = (an[i] >> sh) | ((an[i + 1] << ((32u - sh) & 31u)) & hm);
            }
        } else {
            #pragma unroll
            for (int cd = 0; cd < V_T_READS; ++cd) {
                const int value = V_T_ROW(sg_j0_sv, cd, lane);
                a[cd] = vload8(0, (const global uint *)((const global uchar *)V + (size_t)min(value, V_T_ROWS(dv) - 1) * ldvt + key0));
            }
            #pragma unroll
            for (int cd = 0; cd < V_T_READS; ++cd)
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    vt[cd * 8 + i] = a[cd][i];
        }
        return;
    }
#endif
    #pragma unroll
    for (int cd = 0; cd < V_T_READS; ++cd) {
        const int value = V_T_ROW(sg_j0_sv, cd, lane);
        const global uchar *row = (const global uchar *)V + (size_t)min(value, V_T_ROWS(dv) - 1) * ldvt + key0;
        uint w[8];
#if V_T_READS == 1
        if (key0 + 2 * DPAS_K + 2 < k) {
            // Uniform. The extra dword of a shifted row ends at most 3 keys past the pair, all of them keys.
            const uint mis = (uint)as_long(row) & 3u;
            const global uint *p = (const global uint *)(row - mis);
            const uint8 a = vload8(0, p);
            const uint e = mis ? p[8] : 0u;
            const uint sh = mis * 8u;
            const uint hm = mis ? 0xFFFFFFFFu : 0u;
            const uint an[9] = {a.s0, a.s1, a.s2, a.s3, a.s4, a.s5, a.s6, a.s7, e};
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                w[i] = (an[i] >> sh) | ((an[i + 1] << ((32u - sh) & 31u)) & hm);
        } else
#endif
        if (key0 < k) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint x = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    x |= (key0 + 4 * i + j < k) ? ((uint)row[4 * i + j] << (8 * j)) : 0u;
                w[i] = x;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                w[i] = 0u;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            vt[cd * 8 + i] = w[i];
    }
}
#endif

#if !IS_PA_MIXED && !USE_2D_BLOCK_IO_V_I8 && !USE_2D_BLOCK_IO_KV && !KV_COMP_PER_CHANNEL
// V input: f16/bf16 as-is, or plain-SDPA i8 with the per-token (per-kv-head) asymmetric dequant. The
// scale/zp vary per key (token), so they are indexed by key0/key1 here, not by the value (head-dim)
// index.
SDPA_OCL_INLINE void FUNC(v_tile_gather)(OPTIONAL_SHAPE_INFO_ARG __private int8 *vb, const __global VAL_DATA_T *V,
                                         const uint ldv,
#ifdef KV_COMPRESSED
                                         const __global VAL_ATTR_SCALES_DATA_T *V_scales,
                                         const __global VAL_ATTR_ZP_DATA_T *V_zp, const size_t b1, const size_t b0_kv,
#endif
                                         const int k0, const int cp, const int k, const int dv, const size_t sg_j0_sv,
                                         const size_t lane) {
    #pragma unroll
    for (int cd = 0; cd < sv_value_blocks; ++cd) {
        vb[cd] = (int8)0;
        const int value = sg_j0_sv + cd * SUBGROUP_SIZE + lane;
        if (value < dv) {
            #pragma unroll
            for (int key_pair = 0; key_pair < 8; ++key_pair) {
                const int key0 = k0 + cp * DPAS_K + key_pair * 2;
                const int key1 = key0 + 1;
                DT_ELEM2_T vv = DT_ELEM2_ZERO;
                if (key0 < k) {
                    #ifdef KV_COMPRESSED
                        const uint v_comp_off0 = VAL_COMP_OFF(b1, b0_kv, key0, 0);
                        vv[0] = DT_FROM_F32((convert_float(V[(size_t)key0 * ldv + value]) - convert_float(V_zp[v_comp_off0])) * V_COMP_SCALE_TO_FLOAT(V_scales[v_comp_off0]));
                    #else
                        vv[0] = DT_FROM_RAW(V[(size_t)key0 * ldv + value]);
                    #endif
                }
                if (key1 < k) {
                    #ifdef KV_COMPRESSED
                        const uint v_comp_off1 = VAL_COMP_OFF(b1, b0_kv, key1, 0);
                        vv[1] = DT_FROM_F32((convert_float(V[(size_t)key1 * ldv + value]) - convert_float(V_zp[v_comp_off1])) * V_COMP_SCALE_TO_FLOAT(V_scales[v_comp_off1]));
                    #else
                        vv[1] = DT_FROM_RAW(V[(size_t)key1 * ldv + value]);
                    #endif
                }
                vb[cd][key_pair] = as_int(vv);
            }
        }
    }
}
#endif

#define SDPA_OCL_V_LOAD_INL 1
