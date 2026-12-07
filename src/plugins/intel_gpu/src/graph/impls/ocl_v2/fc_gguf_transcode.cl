// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// GGUF weight transcode kernel (compute-bound / large-M prefill path).
//
// Converts a raw GGUF block-quantised weight matrix W[N, K] into a OneDNN-WOQ-native low-bit layout:
//   - a packed weight scratchpad: u4 (TRANSCODE_TO_I4=1) or u8 (unsigned asymmetric), in [N, K]
//     physical order (matches dnnl wei_md [K,N] with format_tag::ba), and
//   - a parallel f16 per-group scale scratchpad [K/REQUANT_GROUP, N] = dnnl scale md [K/group, N]
//     with element (g, n) at g*N + n (per-K-group x per-N mask), and
//   - a parallel u8 per-group zero-point scratchpad [K/REQUANT_GROUP, N] with the same indexing.
//
// The block bytes are decoded to half in registers with the SAME per-format decoders used by the
// native GEMV kernel (so numerics track exactly), then ASYMMETRICALLY re-quantized per REQUANT_GROUP
// elements to the target unsigned low-bit domain. Asymmetric quantization (u4/u8 + zero-point)
// matches the NNCF FP16-4BIT format consumed by oneDNN's jit:gemm:any W4A8 path on Xe2/B580:
//   val ≈ (q - zp) * scale,  q ∈ [0, QMAX],  zp = round(-vmin * QMAX / (vmax - vmin))
// dequant NEVER lands in an f16/f32 weight buffer (constraint C2): the only persisted weight is the
// low-bit scratchpad; the f16 values live only in registers.
//
// One work-item owns one (n, GGUF block): global = [N_SIZE, K_SIZE / GGUF_BLOCK_ELEM, 1], local = [SG, 1, 1].
// The block is decoded once and every REQUANT group inside it is requantized from the shared decoded
// window, so the heavy bit-unpacking runs a single time per block instead of
// (GGUF_BLOCK_ELEM / REQUANT_GROUP)x (8x for K-quants with a 256-elem block and a 32-elem group).
// REQUANT_GROUP must divide GGUF_BLOCK_ELEM (so a group never straddles two GGUF blocks).

#include "include/batch_headers/common.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"

inline half FUNC(tq_load_f16)(const __global uchar* p) {
    ushort bits = (ushort)p[0] | ((ushort)p[1] << 8);
    return as_half(bits);
}

// ---- per-format block decoders (identical math to fc_gguf_opt.cl) ----


#if defined(GGUF_IS_Q8_0)
inline void FUNC(tq_decode_block)(const __global uchar* blk, __private half* out) {
    const half d = FUNC_CALL(tq_load_f16)(blk);
    const __global char* qs = (const __global char*)(blk + 2);
    for (int j = 0; j < 32; ++j) {
        out[j] = (half)((float)qs[j] * (float)d);
    }
}
#endif


#if defined(GGUF_IS_Q4_K) || defined(GGUF_IS_Q5_K)
inline void FUNC(tq_scale_min_k4)(int j, const __global uchar* q, uchar* d, uchar* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uchar)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (uchar)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
#endif

#if defined(GGUF_IS_Q4_K)
inline void FUNC(tq_decode_block)(const __global uchar* blk, __private half* out) {
    const float d    = (float)FUNC_CALL(tq_load_f16)(blk);
    const float dmin = (float)FUNC_CALL(tq_load_f16)(blk + 2);
    const __global uchar* scales = blk + 4;
    const __global uchar* qs     = blk + 16;
    int o = 0, is = 0;
    for (int j = 0; j < 256; j += 64) {
        uchar sc, m;
        FUNC_CALL(tq_scale_min_k4)(is + 0, scales, &sc, &m);
        const float d1 = d * sc, m1 = dmin * m;
        FUNC_CALL(tq_scale_min_k4)(is + 1, scales, &sc, &m);
        const float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) out[o++] = (half)(d1 * (float)(qs[l] & 0x0F) - m1);
        for (int l = 0; l < 32; ++l) out[o++] = (half)(d2 * (float)(qs[l] >> 4) - m2);
        qs += 32; is += 2;
    }
}
#endif

#if defined(GGUF_IS_Q5_K)
inline void FUNC(tq_decode_block)(const __global uchar* blk, __private half* out) {
    const float d    = (float)FUNC_CALL(tq_load_f16)(blk);
    const float dmin = (float)FUNC_CALL(tq_load_f16)(blk + 2);
    const __global uchar* scales = blk + 4;
    const __global uchar* qh     = blk + 16;
    const __global uchar* ql     = blk + 48;
    int o = 0, is = 0; uchar u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uchar sc, m;
        FUNC_CALL(tq_scale_min_k4)(is + 0, scales, &sc, &m);
        const float d1 = d * sc, m1 = dmin * m;
        FUNC_CALL(tq_scale_min_k4)(is + 1, scales, &sc, &m);
        const float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) { const int q = (int)(ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0); out[o++] = (half)(d1 * (float)q - m1); }
        for (int l = 0; l < 32; ++l) { const int q = (int)(ql[l] >> 4)   + ((qh[l] & u2) ? 16 : 0); out[o++] = (half)(d2 * (float)q - m2); }
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
}
#endif

#if defined(GGUF_IS_Q6_K)
inline void FUNC(tq_decode_block)(const __global uchar* blk, __private half* out) {
    const __global uchar* ql = blk;
    const __global uchar* qh = blk + 128;
    const __global char*  sc = (const __global char*)(blk + 192);
    const float d = (float)FUNC_CALL(tq_load_f16)(blk + 208);
    int o = 0;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = (int)((ql[l + 0]  & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = (int)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql[l + 0]  >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
            out[o + l + 0]  = (half)(d * (float)sc[is + 0] * q1);
            out[o + l + 32] = (half)(d * (float)sc[is + 2] * q2);
            out[o + l + 64] = (half)(d * (float)sc[is + 4] * q3);
            out[o + l + 96] = (half)(d * (float)sc[is + 6] * q4);
        }
        o += 128; ql += 64; qh += 32; sc += 8;
    }
}
#endif






// ---- shuffle-layout prefill: decode the SG-shuffled Q4_K / Q6_K weight (fc_gguf_gemv_opt.cl
//      layout) directly into the 256 f16 block values, then requant as usual. ----
// When GGUF_SHUFFLE, the weight Constant was reordered at compile_model into the plane-separated,
// SG-transposed layout (RepackGGUFWeightsShuffle). The transcode work-item owns one (n, blk); it reads
// its own block's shuffled bytes (per-lane 4-byte chunks) and reconstructs the 256 decoded values,
// bit-exactly matching the native tq_decode_block (only the byte source order differs). This keeps the
// single-weight-copy invariant for the prefill path.
//
// SG-shuffled layout (SG = 16, nbpr = blocks-per-row):
//   row n -> group h = n/16, lane lid = n%16.
//   Q4_K: pqs base 0, entry (h,bid) at (h*nbpr+bid)*16*128, lane lid byte o at chunk (o/4)*16*4 + lid*4 + o%4.
//         psl base N*nbpr*128, entry (h,bid) at (h*nbpr+bid)*16*16; SoA: sl@lid*4, ml@64+lid*4,
//         sh@128+lid*2, mh@160+lid*2, d@192+lid*2, dmin@224+lid*2.
//   Q6_K: pql base 0 (like pqs); pqh base N*nbpr*128, entry (h,bid) at (h*nbpr+bid)*16*64, lane lid byte
//         o at chunk (o/4)*16*4 + lid*4 + o%4; ps base +N*nbpr*64, entry (h,bid) at (h*nbpr+bid)*16*16,
//         scale si at si*16 + lid; pd base +N*nbpr*16, entry (h,bid) at (h*nbpr+bid)*16*2, half at lid*2.
#ifndef GGUF_SHUFFLE
#define GGUF_SHUFFLE 0
#endif
#ifndef TRANSCODE_ASYMMETRIC
#define TRANSCODE_ASYMMETRIC 1  // default: asymmetric (set by host based on format)
#endif
#ifndef TRANSCODE_TO_F16
#define TRANSCODE_TO_F16 0
#endif
#define SG_T 16                  // SG group width (matches RepackGGUFWeightsShuffle kSG / OPG)

#if GGUF_SHUFFLE
#pragma OPENCL EXTENSION cl_intel_subgroups       : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char  : enable

// Coalesced sub-group block gather of this SG-entry's plane bytes into private uints.
//
// This kernel is memory-bound: for the shuffle prefill the dominant cost is streaming the plane-
// separated weight bytes in from global memory. The shuffle layout stores, for 4-byte chunk c and
// lane lid, the uint at byte offset (entry + c*SG_T*4 + lid*4); i.e. across the SG_T lanes chunk c
// spans a contiguous SG_T*4-byte (SG_T-uint) region. That is EXACTLY the access pattern
// intel_sub_group_block_read consumes -> component c of a wide read8 delivers chunk (c0+c) to lane
// lid in a single hardware block-load transaction (512 B / call), replacing the previous SG_T*4
// scattered scalar uchar loads per chunk that the compiler could not coalesce. This mirrors the
// coalesced-weight-load path the sibling GEMV kernels (fc_gguf_gemv_opt.cl) use.
//
// out_u is a private uint[n_uint]; the byte-wise decoders reinterpret it as uchar* (little-endian,
// bit-exact with the previous per-byte gather). Requires the launch sub-group width == SG_T, which
// the transcode dispatch guarantees (local = {GGUF_GEMV_SG_SIZE=16, 1, 1}; lane lid == n % SG_T).
inline void FUNC(sh_gather_plane)(const __global uchar* base, uint entry, __private uint* out_u, int n_uint) {
    const __global uint* p = (const __global uint*)(base + entry);
    int c = 0;
    // Wide 8-chunk (512 B) block reads to keep many loads in flight.
    __attribute__((opencl_unroll_hint))
    for (; c + 8 <= n_uint; c += 8) {
        const uint8 v = BLOCK_READN(uint, 8, p, (uint)c * (uint)SG_T);
        out_u[c + 0] = v.s0; out_u[c + 1] = v.s1; out_u[c + 2] = v.s2; out_u[c + 3] = v.s3;
        out_u[c + 4] = v.s4; out_u[c + 5] = v.s5; out_u[c + 6] = v.s6; out_u[c + 7] = v.s7;
    }
    // Tail (n_uint not a multiple of 8): one chunk per block read.
    __attribute__((opencl_unroll_hint))
    for (; c < n_uint; ++c) {
        out_u[c] = BLOCK_READN(uint, 1, p, (uint)c * (uint)SG_T);
    }
}
#endif

#if GGUF_SHUFFLE && defined(GGUF_IS_Q4_K)
// Decode one SG-shuffled Q4_K block -> 256 halfs, matching the native GGUF_IS_Q4_K decode order.
inline void FUNC(tq_decode_shuffle_q4k)(const __private uchar* pqs, const __private uchar* psl, __private half* out) {
    const uint sl = (uint)psl[0] | ((uint)psl[1] << 8) | ((uint)psl[2] << 16) | ((uint)psl[3] << 24);
    const uint ml = (uint)psl[4] | ((uint)psl[5] << 8) | ((uint)psl[6] << 16) | ((uint)psl[7] << 24);
    const uint sh = (uint)psl[8] | ((uint)psl[9] << 8);
    const uint mh = (uint)psl[10] | ((uint)psl[11] << 8);
    const ushort d_bits = (ushort)psl[12] | ((ushort)psl[13] << 8);
    const ushort dn_bits = (ushort)psl[14] | ((ushort)psl[15] << 8);
    const float d = (float)as_half(d_bits);
    const float dmin = (float)as_half(dn_bits);
    // The shuffle stored, for sub-block j, byte pqs[j*16+k] = low(pos k) | (high(pos 16+k) << 4), and
    // the reference dequant maps sub-block j's 32 elems to K positions j*32 + {0..31}.
    for (int j = 0; j < 8; ++j) {
        const uint sq = ((sl >> (j * 4)) & 0xFu) | (((sh >> (j * 2)) & 0x3u) << 4);
        const uint mq = ((ml >> (j * 4)) & 0xFu) | (((mh >> (j * 2)) & 0x3u) << 4);
        const float sc = (float)sq * d;
        const float mv = (float)mq * dmin;
        const int base = j * 32;
        __attribute__((opencl_unroll_hint))
        for (int k = 0; k < 16; ++k) {
            const uchar b = pqs[j * 16 + k];
            out[base + k]      = (half)((float)(b & 0x0F) * sc - mv);
            out[base + 16 + k] = (half)((float)((b >> 4) & 0x0F) * sc - mv);
        }
    }
}
#endif

#if GGUF_SHUFFLE && defined(GGUF_IS_Q5_K)
// Decode one SG-shuffled Q5_K block -> 256 halfs, matching the native GGUF_IS_Q5_K decode order.
// Q5_K == Q4_K plus one high bit per weight. pqs/psl are read exactly like Q4_K; pqh holds, for
// sub-block j, a 4-byte word whose bit (wi/4) of byte (wi%4) is the high bit of weight wi (0..31).
inline void FUNC(tq_decode_shuffle_q5k)(const __private uchar* pqs, const __private uchar* pqh, const __private uchar* psl, __private half* out) {
    const uint sl = (uint)psl[0] | ((uint)psl[1] << 8) | ((uint)psl[2] << 16) | ((uint)psl[3] << 24);
    const uint ml = (uint)psl[4] | ((uint)psl[5] << 8) | ((uint)psl[6] << 16) | ((uint)psl[7] << 24);
    const uint sh = (uint)psl[8] | ((uint)psl[9] << 8);
    const uint mh = (uint)psl[10] | ((uint)psl[11] << 8);
    const ushort d_bits = (ushort)psl[12] | ((ushort)psl[13] << 8);
    const ushort dn_bits = (ushort)psl[14] | ((ushort)psl[15] << 8);
    const float d = (float)as_half(d_bits);
    const float dmin = (float)as_half(dn_bits);
    for (int j = 0; j < 8; ++j) {
        const uint sq = ((sl >> (j * 4)) & 0xFu) | (((sh >> (j * 2)) & 0x3u) << 4);
        const uint mq = ((ml >> (j * 4)) & 0xFu) | (((mh >> (j * 2)) & 0x3u) << 4);
        const float sc = (float)sq * d;
        const float mv = (float)mq * dmin;
        const uint qhw = (uint)pqh[j * 4 + 0] | ((uint)pqh[j * 4 + 1] << 8) | ((uint)pqh[j * 4 + 2] << 16) | ((uint)pqh[j * 4 + 3] << 24);
        const int base = j * 32;
        __attribute__((opencl_unroll_hint))
        for (int k = 0; k < 16; ++k) {
            const uchar b = pqs[j * 16 + k];
            // low-half weight wi=k -> byte k%4 bit k/4; high-half weight wi=16+k -> byte k%4 bit k/4+4.
            const uint lo_hb = (qhw >> ((uint)(k & 3) * 8u + (uint)(k >> 2)))        & 1u;
            const uint hi_hb = (qhw >> ((uint)(k & 3) * 8u + (uint)(k >> 2) + 4u))   & 1u;
            const int qlo = (int)((b & 0x0F)        | (lo_hb << 4));
            const int qhi = (int)(((b >> 4) & 0x0F) | (hi_hb << 4));
            out[base + k]      = (half)((float)qlo * sc - mv);
            out[base + 16 + k] = (half)((float)qhi * sc - mv);
        }
    }
}
#endif

#if GGUF_SHUFFLE && defined(GGUF_IS_Q6_K)
// Decode one SG-shuffled Q6_K block -> 256 halfs, matching the native GGUF_IS_Q6_K decode order.
// Shift table for the 16 positions in a pqh group: {0,8,16,24, 2,10,18,26, 4,12,20,28, 6,14,22,30}.
inline void FUNC(tq_decode_shuffle_q6k)(const __private uchar* pql, const __private uchar* pqh, const __private char* ps, half dh, __private half* out) {
    const int SH[16] = {0, 8, 16, 24, 2, 10, 18, 26, 4, 12, 20, 28, 6, 14, 22, 30};
    const float d = (float)dh;
    for (int j = 0; j < 8; ++j) {
        const float clo = d * (float)ps[2 * j];
        const float chi = d * (float)ps[2 * j + 1];
        const uint hlo = (uint)pqh[j * 8 + 0] | ((uint)pqh[j * 8 + 1] << 8) | ((uint)pqh[j * 8 + 2] << 16) | ((uint)pqh[j * 8 + 3] << 24);
        const uint hhi = (uint)pqh[j * 8 + 4] | ((uint)pqh[j * 8 + 5] << 8) | ((uint)pqh[j * 8 + 6] << 16) | ((uint)pqh[j * 8 + 7] << 24);
        const int base = j * 32;
        __attribute__((opencl_unroll_hint))
        for (int k = 0; k < 16; ++k) {
            const uchar b = pql[j * 16 + k];
            const int sh = SH[k];
            const int qlo = (int)((b & 0x0F) | (((hlo >> sh) & 3u) << 4)) - 32;
            const int qhi = (int)(((b >> 4) & 0x0F) | (((hhi >> sh) & 3u) << 4)) - 32;
            out[base + k]      = (half)(clo * (float)qlo);
            out[base + 16 + k] = (half)(chi * (float)qhi);
        }
    }
}
#endif

// ---- SG-shuffle small-block super-block decoders (only Q8_0 is selected for new graphs). EIGHT native 32-weight
//      blocks are grouped into one 256-weight super-block; the shuffle scatter (RepackGGUFWeightsShuffle)
//      is byte-identical to the sibling GEMV kernels (fc_gguf_gemv_opt.cl: Q4_0 / Q4_1 / Q8_0). pd/pm are SoA
//      fp16 per-lane fields; pqs is chunk-interleaved (128 B for 4-bit, 256 B for 8-bit). ----


#if GGUF_SHUFFLE && defined(GGUF_IS_Q8_0)
// Q8_0: w = q * d_j (q signed int8). pqs sub-block j = 32 int8 weights of native block j.
inline void FUNC(tq_decode_shuffle_q8_0)(const __private char* pqs, const __private half* dv, __private half* out) {
    for (int j = 0; j < 8; ++j) {
        const float d = (float)dv[j];
        const int base = j * 32;
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < 32; ++i) {
            out[base + i] = (half)((float)pqs[j * 32 + i] * d);
        }
    }
}
#endif

// ---- main transcode kernel ----
// TRANSCODE_TO_I4 : 1 -> pack two u4 nibbles per output byte; 0 -> one u8 per byte.
// QMAX            : 15 (u4 asymmetric) or 255 (u8 asymmetric).
// REQUANT_GROUP   : elements sharing one f16 scale and one u8 zero-point (divides GGUF_BLOCK_ELEM).
#if GGUF_SHUFFLE
// The shuffle prefill uses intel_sub_group_block_read on the plane-separated weight, which requires
// the sub-group width to equal SG_T. The dispatch launches local = {GGUF_GEMV_SG_SIZE=SG_T,1,1}.
__attribute__((intel_reqd_sub_group_size(SG_T)))
#endif
KERNEL(fc_gguf_transcode)(
    const __global uchar* W,        // GGUF block weights [N, K] (raw, or SG-shuffled if GGUF_SHUFFLE)
          __global uchar* WQ,       // out: packed low-bit weight [N, K] (u4 packed / u8) or f16
          __global half*  SC,       // out: per-group f16 scale [N, K/REQUANT_GROUP]
          __global uchar* ZP        // out: per-group u8 zero-point [N, K/REQUANT_GROUP] (unused for TRANSCODE_TO_F16)
)
{
    const int blocks_per_row = K_SIZE / GGUF_BLOCK_ELEM;
    half blk_vals[GGUF_BLOCK_ELEM];
#if GGUF_SHUFFLE && (defined(GGUF_IS_Q4_K) || defined(GGUF_IS_Q5_K) || defined(GGUF_IS_Q6_K) || \
                    defined(GGUF_IS_Q8_0))
    // ---- SG-shuffle prefill: one work-item owns one (n, blk); it gathers its lane's shuffled block
    //      bytes from the plane-separated SG layout and decodes them to 256 halfs (bit-exact). ----
    const int n   = (int)get_global_id(0);          // output row
    const int blk = (int)get_global_id(1);          // GGUF block index along K
    if (n >= N_SIZE || blk >= blocks_per_row)
        return;
    const int h   = n / SG_T;                        // row group (== sub-group; lane = get_sub_group_local_id())
    const uint entry_idx = (uint)h * (uint)blocks_per_row + (uint)blk;
#if defined(GGUF_IS_Q4_K)
    const uint off_pqs = 0u;
    const uint off_psl = (uint)N_SIZE * (uint)blocks_per_row * 128u;
    __private uint  pqs_u[32];   // 128 payload bytes, gathered as 32 uints via block reads
    __private uchar psl[16];
    FUNC_CALL(sh_gather_plane)(W, off_pqs + entry_idx * (uint)SG_T * 128u, pqs_u, 32);
    // psl SoA (per-lane, coalesced): sl@lid*4 ml@64+lid*4 sh@128+lid*2 mh@160+lid*2 d@192+lid*2 dmin@224+lid*2.
    // sl/ml are one uint per lane (block_read); sh/mh/d/dmin are one ushort per lane (block_read_us).
    {
        const __global uchar*  pe   = W + off_psl + entry_idx * (uint)SG_T * 16u;
        const __global uint*   pe_u = (const __global uint*)pe;
        const __global ushort* pe_s = (const __global ushort*)pe;
        const uint   sl = intel_sub_group_block_read   (pe_u + 0u);           // sl   @   0
        const uint   ml = intel_sub_group_block_read   (pe_u + (uint)SG_T);   // ml   @  64B (16 uints)
        const ushort sh = BLOCK_READN(ushort, 1, pe_s, 64u);          // sh   @ 128B (64 ushort)
        const ushort mh = BLOCK_READN(ushort, 1, pe_s, 80u);          // mh   @ 160B
        const ushort dd = BLOCK_READN(ushort, 1, pe_s, 96u);          // d    @ 192B
        const ushort dn = BLOCK_READN(ushort, 1, pe_s, 112u);         // dmin @ 224B
        psl[0]=(uchar)sl; psl[1]=(uchar)(sl>>8); psl[2]=(uchar)(sl>>16); psl[3]=(uchar)(sl>>24);
        psl[4]=(uchar)ml; psl[5]=(uchar)(ml>>8); psl[6]=(uchar)(ml>>16); psl[7]=(uchar)(ml>>24);
        psl[8]=(uchar)sh;  psl[9]=(uchar)(sh>>8);
        psl[10]=(uchar)mh; psl[11]=(uchar)(mh>>8);
        psl[12]=(uchar)dd; psl[13]=(uchar)(dd>>8);
        psl[14]=(uchar)dn; psl[15]=(uchar)(dn>>8);
    }
    FUNC_CALL(tq_decode_shuffle_q4k)((const __private uchar*)pqs_u, (const __private uchar*)psl, blk_vals);
#elif defined(GGUF_IS_Q5_K)
    const uint off_pqs = 0u;
    const uint off_pqh = (uint)N_SIZE * (uint)blocks_per_row * 128u;
    const uint off_psl = off_pqh + (uint)N_SIZE * (uint)blocks_per_row * 32u;
    __private uint  pqs_u[32];   // 128 low-nibble bytes, gathered as 32 uints via block reads
    __private uint  pqh_u[8];    // 32 high-bit bytes, gathered as 8 uints
    __private uchar psl[16];
    FUNC_CALL(sh_gather_plane)(W, off_pqs + entry_idx * (uint)SG_T * 128u, pqs_u, 32);
    FUNC_CALL(sh_gather_plane)(W, off_pqh + entry_idx * (uint)SG_T * 32u,  pqh_u, 8);
    // psl SoA (per-lane, coalesced): sl@lid*4 ml@64+lid*4 sh@128+lid*2 mh@160+lid*2 d@192+lid*2 dmin@224+lid*2.
    {
        const __global uchar*  pe   = W + off_psl + entry_idx * (uint)SG_T * 16u;
        const __global uint*   pe_u = (const __global uint*)pe;
        const __global ushort* pe_s = (const __global ushort*)pe;
        const uint   sl = intel_sub_group_block_read   (pe_u + 0u);           // sl   @   0
        const uint   ml = intel_sub_group_block_read   (pe_u + (uint)SG_T);   // ml   @  64B (16 uints)
        const ushort sh = BLOCK_READN(ushort, 1, pe_s, 64u);          // sh   @ 128B (64 ushort)
        const ushort mh = BLOCK_READN(ushort, 1, pe_s, 80u);          // mh   @ 160B
        const ushort dd = BLOCK_READN(ushort, 1, pe_s, 96u);          // d    @ 192B
        const ushort dn = BLOCK_READN(ushort, 1, pe_s, 112u);         // dmin @ 224B
        psl[0]=(uchar)sl; psl[1]=(uchar)(sl>>8); psl[2]=(uchar)(sl>>16); psl[3]=(uchar)(sl>>24);
        psl[4]=(uchar)ml; psl[5]=(uchar)(ml>>8); psl[6]=(uchar)(ml>>16); psl[7]=(uchar)(ml>>24);
        psl[8]=(uchar)sh;  psl[9]=(uchar)(sh>>8);
        psl[10]=(uchar)mh; psl[11]=(uchar)(mh>>8);
        psl[12]=(uchar)dd; psl[13]=(uchar)(dd>>8);
        psl[14]=(uchar)dn; psl[15]=(uchar)(dn>>8);
    }
    FUNC_CALL(tq_decode_shuffle_q5k)((const __private uchar*)pqs_u, (const __private uchar*)pqh_u, (const __private uchar*)psl, blk_vals);
#elif defined(GGUF_IS_Q6_K)
    const uint off_pql = 0u;
    const uint off_pqh = (uint)N_SIZE * (uint)blocks_per_row * 128u;
    const uint off_ps  = off_pqh + (uint)N_SIZE * (uint)blocks_per_row * 64u;
    const uint off_pd  = off_ps + (uint)N_SIZE * (uint)blocks_per_row * 16u;
    __private uint pql_u[32];    // 128 low-nibble bytes, gathered as 32 uints
    __private uint pqh_u[16];    // 64 high-bit bytes, gathered as 16 uints
    __private char ps[16];
    FUNC_CALL(sh_gather_plane)(W, off_pql + entry_idx * (uint)SG_T * 128u, pql_u, 32);
    FUNC_CALL(sh_gather_plane)(W, off_pqh + entry_idx * (uint)SG_T * 64u,  pqh_u, 16);
    {
        // ps: 16 scale bytes, scale si @ si*SG_T + lid -> one uchar block read (component si -> lane lid).
        const uchar16 scq = BLOCK_READN(uchar, 16, (W + off_ps + entry_idx * (uint)SG_T * 16u), 0);
        ps[0]=as_char(scq.s0);  ps[1]=as_char(scq.s1);  ps[2]=as_char(scq.s2);  ps[3]=as_char(scq.s3);
        ps[4]=as_char(scq.s4);  ps[5]=as_char(scq.s5);  ps[6]=as_char(scq.s6);  ps[7]=as_char(scq.s7);
        ps[8]=as_char(scq.s8);  ps[9]=as_char(scq.s9);  ps[10]=as_char(scq.sa); ps[11]=as_char(scq.sb);
        ps[12]=as_char(scq.sc); ps[13]=as_char(scq.sd); ps[14]=as_char(scq.se); ps[15]=as_char(scq.sf);
        // pd: one f16 per lane @ lid*2 -> one ushort block read.
        const ushort dbits = BLOCK_READN(ushort, 1, (W + off_pd + entry_idx * (uint)SG_T * 2u), 0);
        FUNC_CALL(tq_decode_shuffle_q6k)((const __private uchar*)pql_u, (const __private uchar*)pqh_u, (const __private char*)ps, as_half(dbits), blk_vals);
    }
#else  // GGUF_IS_Q8_0
    // Q8_0 super-block: pqs[256] (64 uints) + pd[8 fp16].
    const uint off_pqs = 0u;
    const uint off_pd  = (uint)N_SIZE * (uint)blocks_per_row * 256u;
    __private uint pqs_u[64];
    __private half dv[8];
    FUNC_CALL(sh_gather_plane)(W, off_pqs + entry_idx * (uint)SG_T * 256u, pqs_u, 64);
    {
        const __global ushort* pd_s = (const __global ushort*)(W + off_pd);
        const ushort8 d8 = BLOCK_READN(ushort, 8, pd_s, entry_idx * (uint)SG_T * 8u);
        dv[0]=as_half(d8.s0); dv[1]=as_half(d8.s1); dv[2]=as_half(d8.s2); dv[3]=as_half(d8.s3);
        dv[4]=as_half(d8.s4); dv[5]=as_half(d8.s5); dv[6]=as_half(d8.s6); dv[7]=as_half(d8.s7);
    }
    FUNC_CALL(tq_decode_shuffle_q8_0)((const __private char*)pqs_u, (const __private half*)dv, blk_vals);
#endif
#else
    const int n   = (int)get_global_id(0);          // output row (subgroup lane axis, padded to SG)
    const int blk = (int)get_global_id(1);          // GGUF block index along K
    if (n >= N_SIZE || blk >= blocks_per_row)
        return;
    // Decode the whole GGUF block ONCE. Every REQUANT group inside it reuses this decoded window, so
    // the expensive bit-unpacking runs a single time per block instead of once per group.
    const __global uchar* w_row = W + (uint)n * (uint)blocks_per_row * GGUF_BLOCK_BYTES;
    FUNC_CALL(tq_decode_block)(w_row + (uint)blk * GGUF_BLOCK_BYTES, blk_vals);
#endif

    const uint row_base = (uint)n * (uint)K_SIZE;
#if TRANSCODE_TO_F16
    // f16 prefill (OV_GPU_GGUF_PREFILL_F16=1): write the decoded block straight to the f16 weight
    // scratchpad. No per-group requant, no scale, no zero-point. Weight md [K,N] `ba` -> physical
    // [N,K] f16: element (n,k) at n*K + k. SC and ZP are left untouched.
    __global half* wq_f16 = (__global half*)WQ;
    const uint k_base   = (uint)blk * (uint)GGUF_BLOCK_ELEM;
    const uint f16_base = row_base + k_base;
    // Per-lane wide store: 256 scalar half stores -> 32 half8 stores, i.e. 8x fewer store messages.
    __attribute__((opencl_unroll_hint))
    for (int i = 0; i < GGUF_BLOCK_ELEM; i += 8) {
        const half8 v = (half8)(blk_vals[i + 0], blk_vals[i + 1], blk_vals[i + 2], blk_vals[i + 3],
                                blk_vals[i + 4], blk_vals[i + 5], blk_vals[i + 6], blk_vals[i + 7]);
        vstore8(v, 0, wq_f16 + f16_base + (uint)i);
    }
#else
    const int groups_per_block = GGUF_BLOCK_ELEM / REQUANT_GROUP;

    // Per-group requantization for each REQUANT group within the decoded block.
    // TRANSCODE_ASYMMETRIC=1 (u4/u8 unsigned + u8 ZP): Q4_K, Q4_0, Q4_1, Q3_K, IQ3_*.
    //   val ≈ (q - zp) * scale,  q ∈ [0, QMAX]  — matches NNCF FP16-4BIT / jit:gemm:any u4/u8
    // TRANSCODE_ASYMMETRIC=0 (s8 signed symmetric, no ZP): Q5_K, Q6_K, IQ2_*.
    //   val ≈ q * scale,  q ∈ [-QMAX, QMAX]  — jit:gemm:any dy_quant_enabled s8×s8
    //
    // Performance: the reduction and quantize inner loops are 8-wide vectorized (REQUANT_GROUP=32
    // -> 4 vector ops instead of 32 scalar) and use hardware `convert_<t><n>_sat_rte` which fuses
    // round-to-nearest-even + saturating clamp + narrowing convert into ONE instruction per lane,
    // replacing the old round()+clamp()+cast chain (3 ops -> 1). min/max reductions run in half
    // (native 2x rate, exact for comparisons); scale/inv_scale are computed in float.
#if (REQUANT_GROUP % 8) != 0
#error "fc_gguf_transcode: REQUANT_GROUP must be a multiple of 8 for the vectorized requant path"
#endif
    for (int gi = 0; gi < groups_per_block; ++gi) {
        const int off_in_blk = gi * REQUANT_GROUP;
        const int g  = blk * groups_per_block + gi;
        const int k0 = g * REQUANT_GROUP;
        const uint group_off = (uint)g * (uint)N_SIZE + (uint)n;
        const __private half* grp = blk_vals + off_in_blk;

#if TRANSCODE_ASYMMETRIC
        // ---- Asymmetric: vectorized min/max (half, exact), unsigned output [0..QMAX] + u8 ZP ----
        half8 vmx = vload8(0, grp);
        half8 vmn = vmx;
        __attribute__((opencl_unroll_hint))
        for (int i = 8; i < REQUANT_GROUP; i += 8) {
            const half8 v = vload8(0, grp + i);
            vmx = fmax(vmx, v);
            vmn = fmin(vmn, v);
        }
        const half4 mx4 = fmax(vmx.lo, vmx.hi);
        const half4 mn4 = fmin(vmn.lo, vmn.hi);
        const half2 mx2 = fmax(mx4.lo, mx4.hi);
        const half2 mn2 = fmin(mn4.lo, mn4.hi);
        const float vmax = fmax((float)fmax(mx2.s0, mx2.s1), 0.0f);
        const float vmin = fmin((float)fmin(mn2.s0, mn2.s1), 0.0f);

        const float range     = vmax - vmin;
        const float scale     = (range > 0.0f) ? (range * (1.0f / (float)QMAX)) : 1.0f;
        const float inv_scale = (range > 0.0f) ? ((float)QMAX / range) : 0.0f;
        const float zp_f      = -vmin * inv_scale;
        SC[group_off] = (half)scale;
        // zp_f ∈ [0, QMAX] by construction; sat-convert to u8 then clamp to QMAX (u4: 15, u8: 255).
        ZP[group_off] = min(convert_uchar_sat_rte(zp_f), (uchar)QMAX);

#  if TRANSCODE_TO_I4
        // u4: quantize 8 at a time (float8 FMA + fused sat-rte convert), pack even|odd<<4 into 4 bytes.
        uchar u4buf[REQUANT_GROUP / 2];
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < REQUANT_GROUP; i += 8) {
            const float8 v  = convert_float8(vload8(0, grp + i));
            const float8 qf = v * inv_scale + zp_f;                    // = (v - vmin) * inv_scale
            const uchar8 q  = min(convert_uchar8_sat_rte(qf), (uchar8)QMAX);  // round+clamp[0,QMAX]
            // byte j holds element 2j (low nibble) | element 2j+1 (high nibble).
            const uchar4 packed = q.even | (uchar4)(q.odd << (uchar4)4);
            vstore4(packed, 0, u4buf + (i >> 1));
        }
        // Flush u4buf (REQUANT_GROUP/2 bytes) in 16-byte chunks; unrolled at compile time.
        const uint byte_base = (row_base + (uint)k0) >> 1;
        __attribute__((opencl_unroll_hint))
        for (int bi = 0; bi < REQUANT_GROUP / 2; bi += 16)
            vstore16(vload16(0, u4buf + bi), 0, WQ + byte_base + bi);
#  else
        // u8: quantize 8 at a time; convert_uchar8_sat_rte rounds + clamps to [0, 255] = [0, QMAX].
        __global uchar* dst = WQ + row_base + (uint)k0;
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < REQUANT_GROUP; i += 8) {
            const float8 v  = convert_float8(vload8(0, grp + i));
            const float8 qf = v * inv_scale + zp_f;
            const uchar8 q  = convert_uchar8_sat_rte(qf);
            vstore8(q, 0, dst + i);
        }
#  endif  // TRANSCODE_TO_I4

#else  // TRANSCODE_ASYMMETRIC=0: symmetric s8
        // ---- Symmetric: vectorized max(|v|) (half), signed s8 output [-QMAX..QMAX], ZP not written ----
        // For Q5_K/Q6_K: jit:gemm:any dy_quant_enabled s8×s8 W4A8 on Xe2/B580.
        half8 amx = fabs(vload8(0, grp));
        __attribute__((opencl_unroll_hint))
        for (int i = 8; i < REQUANT_GROUP; i += 8) {
            amx = fmax(amx, fabs(vload8(0, grp + i)));
        }
        const half4 a4 = fmax(amx.lo, amx.hi);
        const half2 a2 = fmax(a4.lo, a4.hi);
        const float amax = (float)fmax(a2.s0, a2.s1);

        const float scale     = (amax > 0.0f) ? (amax * (1.0f / (float)QMAX)) : 1.0f;
        const float inv_scale = (amax > 0.0f) ? ((float)QMAX / amax) : 0.0f;
        SC[group_off] = (half)scale;
        // ZP not written (symmetric: zero-point = 0)

        // s8: quantize 8 at a time; convert_char8_sat_rte rounds + clamps to [-128,127].
        // With amax scaling, qf ∈ [-QMAX, QMAX] = [-127, 127], so -128 never occurs (matches [-QMAX,QMAX]).
        __global char* dst_s8 = (__global char*)WQ + row_base + (uint)k0;
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < REQUANT_GROUP; i += 8) {
            const float8 v  = convert_float8(vload8(0, grp + i));
            const float8 qf = v * inv_scale;
            const char8  q  = convert_char8_sat_rte(qf);
            vstore8(q, 0, dst_s8 + i);
        }
#endif  // TRANSCODE_ASYMMETRIC
    }
#endif  // TRANSCODE_TO_F16
}
