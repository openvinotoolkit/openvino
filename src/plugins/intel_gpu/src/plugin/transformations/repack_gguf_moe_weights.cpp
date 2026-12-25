// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "repack_gguf_moe_weights.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <vector>

#include "openvino/core/parallel.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/core/graph_util.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "openvino/runtime/aligned_buffer.hpp"
#include "openvino/util/pp.hpp"
#include "ov_ops/moe_compressed.hpp"
#include "transformations/utils/gguf_weight_graph.hpp"

namespace ov::intel_gpu {

namespace {

// ============================================================================================
// SG (sub-group block-read) repack for the Q4_K / Q5_K / Q6_K native GGUF MoE GEMV kernels
// (ocl_v2/moe_gguf_sg_gemv.cl). See moe_gguf_sg_gemv.cl and
// q4k_moe_gemv/test_moe_gemv_sg_kernels.py (pack_qk_pqs_sg / pack_qk_psl_sg / pack_q5k_pqh_sg /
// pack_q6k_pqh_sg / pack_q6k_ps_sg / pack_q6k_pd_sg) for the reference byte layout this mirrors.
//
// Mirror of moe_3gemm_swiglu_opt.cpp's gguf_moe_sg_enabled(): keep the gate identical so the
// transform and the impl agree on whether the weights were repacked. Default ON: the new "SG"
// kernels are the intended replacement for the (slower) raw-GGUF-block decode kernels for these
// three types, so packing runs unconditionally unless explicitly disabled.
// ============================================================================================
bool moe_sg_enabled() {
    if (const char* env = std::getenv("OV_GPU_GGUF_MOE_SG")) {
        return std::atol(env) != 0;
    }
    return true;
}

constexpr size_t kSgOPG = 16;
constexpr const char* kPackedMoEWeights = "intel_gpu_gguf_moe_weights_sg";

void copy_packed_weight_info(const std::shared_ptr<ov::op::v0::Constant>& original,
                             const std::shared_ptr<ov::op::v0::Constant>& packed) {
    ov::copy_runtime_info(original, packed);
    for (const char* key : {"gguf_ext_source", "gguf_ext_offset", "gguf_ext_size", "gguf_ext_source_path"}) {
        packed->get_rt_info().erase(key);
    }
    packed->get_rt_info()[kPackedMoEWeights] = true;
}

// ---- Stage A: raw GGUF block -> "shuffled" (row-major, separated-section) per-block layout ----
// Identical byte transform to shuffle_q4k / shuffle_q5k / shuffle_q6k in
// q4k_moe_gemv/test_moe_gemv_sg_kernels.py (verified byte-exact against the python reference).

// Shared by Q4_K/Q5_K: 12-byte packed 6-bit scale/min record (ggml get_scale_min_k4) -> 16-byte
// psl "SoA seed" record (sl[8]x4bit | ml[8]x4bit | sh[8]x2bit | mh[8]x2bit | d(f16) | dmin(f16),
// bit-packed 4 values/byte for sl/ml and 4 values/byte for sh/mh as in the reference).
inline void scale_min_to_psl(const uint8_t* d0, const uint8_t* d1, const uint8_t* sc, uint8_t* opsl) {
    const uint8_t sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3];
    const uint8_t sc4 = sc[4], sc5 = sc[5], sc6 = sc[6], sc7 = sc[7];
    const uint8_t sc8 = sc[8], sc9 = sc[9], sc10 = sc[10], sc11 = sc[11];

    uint8_t rs[8], rm[8];
    rs[0] = sc0 & 63;
    rs[1] = sc1 & 63;
    rs[2] = sc2 & 63;
    rs[3] = sc3 & 63;
    rs[4] = static_cast<uint8_t>((sc8 & 0x0F) | ((sc0 >> 2) & 0x30));
    rs[5] = static_cast<uint8_t>((sc9 & 0x0F) | ((sc1 >> 2) & 0x30));
    rs[6] = static_cast<uint8_t>((sc10 & 0x0F) | ((sc2 >> 2) & 0x30));
    rs[7] = static_cast<uint8_t>((sc11 & 0x0F) | ((sc3 >> 2) & 0x30));
    rm[0] = sc4 & 63;
    rm[1] = sc5 & 63;
    rm[2] = sc6 & 63;
    rm[3] = sc7 & 63;
    rm[4] = static_cast<uint8_t>(((sc8 >> 4) & 0x0F) | ((sc4 >> 2) & 0x30));
    rm[5] = static_cast<uint8_t>(((sc9 >> 4) & 0x0F) | ((sc5 >> 2) & 0x30));
    rm[6] = static_cast<uint8_t>(((sc10 >> 4) & 0x0F) | ((sc6 >> 2) & 0x30));
    rm[7] = static_cast<uint8_t>(((sc11 >> 4) & 0x0F) | ((sc7 >> 2) & 0x30));

    opsl[0] = static_cast<uint8_t>((rs[0] & 0x0F) | ((rs[1] & 0x0F) << 4));
    opsl[1] = static_cast<uint8_t>((rs[2] & 0x0F) | ((rs[3] & 0x0F) << 4));
    opsl[2] = static_cast<uint8_t>((rs[4] & 0x0F) | ((rs[5] & 0x0F) << 4));
    opsl[3] = static_cast<uint8_t>((rs[6] & 0x0F) | ((rs[7] & 0x0F) << 4));
    opsl[4] = static_cast<uint8_t>((rm[0] & 0x0F) | ((rm[1] & 0x0F) << 4));
    opsl[5] = static_cast<uint8_t>((rm[2] & 0x0F) | ((rm[3] & 0x0F) << 4));
    opsl[6] = static_cast<uint8_t>((rm[4] & 0x0F) | ((rm[5] & 0x0F) << 4));
    opsl[7] = static_cast<uint8_t>((rm[6] & 0x0F) | ((rm[7] & 0x0F) << 4));
    opsl[8] = static_cast<uint8_t>(((rs[0] & 0x30) >> 4) | ((rs[1] & 0x30) >> 2) | (rs[2] & 0x30) | ((rs[3] & 0x30) << 2));
    opsl[9] = static_cast<uint8_t>(((rs[4] & 0x30) >> 4) | ((rs[5] & 0x30) >> 2) | (rs[6] & 0x30) | ((rs[7] & 0x30) << 2));
    opsl[10] = static_cast<uint8_t>(((rm[0] & 0x30) >> 4) | ((rm[1] & 0x30) >> 2) | (rm[2] & 0x30) | ((rm[3] & 0x30) << 2));
    opsl[11] = static_cast<uint8_t>(((rm[4] & 0x30) >> 4) | ((rm[5] & 0x30) >> 2) | (rm[6] & 0x30) | ((rm[7] & 0x30) << 2));
    opsl[12] = d0[0];
    opsl[13] = d0[1];
    opsl[14] = d1[0];
    opsl[15] = d1[1];
}

// Shared by Q4_K/Q5_K: 4 chunks of 32-byte packed-nibble qs -> 128-byte opqs (8 sub-blocks x 16
// bytes, low/high nibble pairs already reorganized so a single mask extracts a whole sub-block).
inline void qs_to_opqs(const uint8_t* qs, uint8_t* opqs) {
    for (int gc = 0; gc < 4; ++gc) {
        const uint8_t* qc = qs + gc * 32;
        const int j0 = 2 * gc, j1 = 2 * gc + 1;
        for (int i = 0; i < 16; ++i) {
            const uint8_t lo_i = qc[i] & 0x0F;
            const uint8_t lo_i16 = qc[16 + i] & 0x0F;
            const uint8_t hi_i = (qc[i] >> 4) & 0x0F;
            const uint8_t hi_i16 = (qc[16 + i] >> 4) & 0x0F;
            opqs[j0 * 16 + i] = static_cast<uint8_t>(lo_i | (lo_i16 << 4));
            opqs[j1 * 16 + i] = static_cast<uint8_t>(hi_i | (hi_i16 << 4));
        }
    }
}

// Q4_K raw block (144B: d(2) dmin(2) sc(12) qs(128)) -> opqs(128B) + opsl(16B).
inline void shuffle_q4k_block(const uint8_t* blk, uint8_t* opqs, uint8_t* opsl) {
    scale_min_to_psl(blk + 0, blk + 2, blk + 4, opsl);
    qs_to_opqs(blk + 16, opqs);
}

// Q5_K raw block (176B: d(2) dmin(2) sc(12) qh(32) qs(128)) -> opqs(128B) + opqh(32B) + opsl(16B).
inline void shuffle_q5k_block(const uint8_t* blk, uint8_t* opqs, uint8_t* opqh, uint8_t* opsl) {
    scale_min_to_psl(blk + 0, blk + 2, blk + 4, opsl);
    qs_to_opqs(blk + 48, opqs);

    const uint8_t* qh = blk + 16;
    std::memset(opqh, 0, 32);
    // opqh[j*4+i4] = OR_{s=0..7} ( ((qh[s*4+i4] >> j) & 1) << s ), j=0..7 (sub-block), i4=0..3
    for (int pos = 0; pos < 32; ++pos) {
        const int s = pos / 4, i4 = pos % 4;
        const uint8_t byte = qh[pos];
        for (int j = 0; j < 8; ++j) {
            const uint8_t bit = (byte >> j) & 1;
            opqh[j * 4 + i4] = static_cast<uint8_t>(opqh[j * 4 + i4] | (bit << s));
        }
    }
}

// Q6_K raw block (210B: ql(128) qh(64) sc(16,int8) d(2,f16)) -> opql(128B) + opqh(64B) + ps(16B) +
// pd(2B). ps/pd are a straight byte copy (int8 scales / f16 super-scale, unchanged).
inline void shuffle_q6k_block(const uint8_t* blk, uint8_t* opql, uint8_t* opqh, uint8_t* ps, uint8_t* pd) {
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    std::memcpy(ps, blk + 192, 16);
    std::memcpy(pd, blk + 208, 2);

    uint8_t rw_flat[256];
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_h = ql + half * 64;
        const uint8_t* qh_h = qh + half * 32;
        uint8_t* rw = rw_flat + half * 128;
        for (int p = 0; p < 64; ++p) {
            rw[p] = ql_h[p] & 0x0F;
            rw[64 + p] = (ql_h[p] >> 4) & 0x0F;
        }
        for (int p = 0; p < 32; ++p) {
            const uint8_t qb = qh_h[p];
            rw[p] = static_cast<uint8_t>(rw[p] + ((qb & 0x03) << 4));
            rw[32 + p] = static_cast<uint8_t>(rw[32 + p] + ((qb & 0x0C) << 2));
            rw[64 + p] = static_cast<uint8_t>(rw[64 + p] + (qb & 0x30));
            rw[96 + p] = static_cast<uint8_t>(rw[96 + p] + ((qb & 0xC0) >> 2));
        }
    }

    // opql[j*16+i] = (rw_flat[j*32+i]&0xF) | ((rw_flat[j*32+16+i]&0xF)<<4), j=0..7, i=0..15
    for (int j = 0; j < 8; ++j) {
        for (int i = 0; i < 16; ++i) {
            const uint8_t lo = rw_flat[j * 32 + i] & 0x0F;
            const uint8_t hi = rw_flat[j * 32 + 16 + i] & 0x0F;
            opql[j * 16 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    // opqh[g*4+k] = ((rw_flat[g*16+k]&0x30)>>4) | ((rw_flat[g*16+4+k]&0x30)>>2)
    //             | (rw_flat[g*16+8+k]&0x30) | ((rw_flat[g*16+12+k]&0x30)<<2), g=0..15, k=0..3
    for (int g = 0; g < 16; ++g) {
        for (int k = 0; k < 4; ++k) {
            const uint8_t a = rw_flat[g * 16 + 0 + k] & 0x30;
            const uint8_t b = rw_flat[g * 16 + 4 + k] & 0x30;
            const uint8_t c = rw_flat[g * 16 + 8 + k] & 0x30;
            const uint8_t e = rw_flat[g * 16 + 12 + k] & 0x30;
            opqh[g * 4 + k] = static_cast<uint8_t>((a >> 4) | (b >> 2) | c | (e << 2));
        }
    }
}

// ---- Stage B: shuffled per-block sections -> transposed "SG" (sub-group column-major) layout.
// One work-group ("row-group") covers kSgOPG=16 consecutive output rows; within a row-group all
// lanes' bytes for a given (block, sub-block, chunk) are stored contiguously so a single
// intel_sub_group_block_read delivers one 4-byte word per lane. Identical to pack_qk_pqs_sg /
// pack_qk_psl_sg / pack_q5k_pqh_sg / pack_q6k_pqh_sg / pack_q6k_ps_sg / pack_q6k_pd_sg.

// 128-byte "qs"/"ql" section (Q4_K pqs, Q5_K pqs, Q6_K pql): dst[(((h*nbpr+bid)*8+j)*4+kc)*OPG*4
// + lid*4 + kb] = src[j*16 + kc*4 + kb], j=0..7 (sub-block), kc=0..3 (chunk), kb=0..3 (byte).
inline void pack_qs128_sg(const uint8_t* src, uint8_t* dst_group_base, int lid) {
    for (int j = 0; j < 8; ++j) {
        for (int kc = 0; kc < 4; ++kc) {
            uint8_t* dst = dst_group_base + (size_t)(j * 4 + kc) * kSgOPG * 4 + (size_t)lid * 4;
            const uint8_t* src4 = src + j * 16 + kc * 4;
            dst[0] = src4[0];
            dst[1] = src4[1];
            dst[2] = src4[2];
            dst[3] = src4[3];
        }
    }
}

// 16-byte psl "SoA seed" section (Q4_K / Q5_K): dst layout per (h,bid) group (256 bytes) =
// [sl_u32 x OPG=64B | ml_u32 x OPG=64B | sh_u16 x OPG=32B | mh_u16 x OPG=32B | d_u16 x OPG=32B |
//  dmin_u16 x OPG=32B].
inline void pack_psl16_sg(const uint8_t* src, uint8_t* dst_group_base, int lid) {
    std::memcpy(dst_group_base + lid * 4, src + 0, 4);
    std::memcpy(dst_group_base + 64 + lid * 4, src + 4, 4);
    std::memcpy(dst_group_base + 128 + lid * 2, src + 8, 2);
    std::memcpy(dst_group_base + 160 + lid * 2, src + 10, 2);
    std::memcpy(dst_group_base + 192 + lid * 2, src + 12, 2);
    std::memcpy(dst_group_base + 224 + lid * 2, src + 14, 2);
}

// 32-byte Q5_K qh section: dst[((h*nbpr+bid)*8+j)*OPG + lid)*4 + b] = src[j*4+b].
inline void pack_q5k_pqh32_sg(const uint8_t* src, uint8_t* dst_group_base, int lid) {
    for (int j = 0; j < 8; ++j) {
        uint8_t* dst = dst_group_base + (size_t)(j * kSgOPG + lid) * 4;
        const uint8_t* src4 = src + j * 4;
        dst[0] = src4[0];
        dst[1] = src4[1];
        dst[2] = src4[2];
        dst[3] = src4[3];
    }
}

// 64-byte Q6_K qh section: dst[(((h*nbpr+bid)*8+j)*2+c)*OPG + lid)*4 + b] = src[j*8+c*4+b].
inline void pack_q6k_pqh64_sg(const uint8_t* src, uint8_t* dst_group_base, int lid) {
    for (int j = 0; j < 8; ++j) {
        for (int c = 0; c < 2; ++c) {
            uint8_t* dst = dst_group_base + (size_t)((j * 2 + c) * kSgOPG + lid) * 4;
            const uint8_t* src4 = src + j * 8 + c * 4;
            dst[0] = src4[0];
            dst[1] = src4[1];
            dst[2] = src4[2];
            dst[3] = src4[3];
        }
    }
}

// 16-byte Q6_K int8-scale section: dst[si*OPG + lid] = src[si], si=0..15.
inline void pack_q6k_ps16_sg(const uint8_t* src, uint8_t* dst_group_base, int lid) {
    for (int si = 0; si < 16; ++si) {
        dst_group_base[si * kSgOPG + lid] = src[si];
    }
}

// 2-byte Q6_K f16 super-scale: dst[lid*2 + b] = src[b], b=0..1.
inline void pack_q6k_pd2_sg(const uint8_t* src, uint8_t* dst_group_base, int lid) {
    dst_group_base[lid * 2 + 0] = src[0];
    dst_group_base[lid * 2 + 1] = src[1];
}

// Repack ONE expert's raw GGUF weight bytes [N, K] (block-quantized, block_elem=256) into the
// transposed "SG" layout consumed by moe_gguf_sg_gemv.cl. `code` selects Q4_K(1)/Q5_K(2)/Q6_K(3).
// expert_size (== output buffer size for this expert) is unchanged from the raw layout.
void pack_expert_sg(int code, const uint8_t* raw_expert, uint8_t* dst_expert, size_t N, size_t nprow) {
    const size_t OPG = kSgOPG;
    const size_t nrg = N / OPG;
    const size_t num_blocks = N * nprow;

    size_t sec_qs = 0, sec_qh = 0, sec_psl_ps = 0;
    size_t blk_bytes = 0;
    switch (code) {
    case 1:  // Q4_K
        blk_bytes = 144;
        sec_qs = num_blocks * 128;
        sec_psl_ps = num_blocks * 16;
        break;
    case 2:  // Q5_K
        blk_bytes = 176;
        sec_qs = num_blocks * 128;
        sec_qh = num_blocks * 32;
        sec_psl_ps = num_blocks * 16;
        break;
    case 3:  // Q6_K
        blk_bytes = 210;
        sec_qs = num_blocks * 128;
        sec_qh = num_blocks * 64;
        sec_psl_ps = num_blocks * 16;
        break;
    default:
        return;
    }

    uint8_t* dst_qs = dst_expert;
    uint8_t* dst_qh = dst_qs + sec_qs;
    uint8_t* dst_psl_ps = dst_qh + sec_qh;
    uint8_t* dst_pd = dst_psl_ps + sec_psl_ps;

    ov::parallel_for(nrg * nprow, [&](size_t hb) {
        const size_t h = hb / nprow;
        const size_t bid = hb % nprow;
        const size_t group_idx = h * nprow + bid;  // (h*nbpr+bid), used by every section's stride

        uint8_t* qs_group = dst_qs + group_idx * OPG * 128;
        uint8_t* qh_group = dst_qh + group_idx * OPG * (code == 2 ? 32 : (code == 3 ? 64 : 0));
        uint8_t* psl_ps_group = dst_psl_ps + group_idx * OPG * 16;
        uint8_t* pd_group = dst_pd + group_idx * OPG * 2;

        for (size_t lid = 0; lid < OPG; ++lid) {
            const size_t n = h * OPG + lid;
            const size_t blk = n * nprow + bid;
            const uint8_t* raw_blk = raw_expert + blk * blk_bytes;

            if (code == 1) {
                uint8_t opqs[128], opsl[16];
                shuffle_q4k_block(raw_blk, opqs, opsl);
                pack_qs128_sg(opqs, qs_group, static_cast<int>(lid));
                pack_psl16_sg(opsl, psl_ps_group, static_cast<int>(lid));
            } else if (code == 2) {
                uint8_t opqs[128], opqh[32], opsl[16];
                shuffle_q5k_block(raw_blk, opqs, opqh, opsl);
                pack_qs128_sg(opqs, qs_group, static_cast<int>(lid));
                pack_q5k_pqh32_sg(opqh, qh_group, static_cast<int>(lid));
                pack_psl16_sg(opsl, psl_ps_group, static_cast<int>(lid));
            } else {  // code == 3
                uint8_t opql[128], opqh[64], ps[16], pd[2];
                shuffle_q6k_block(raw_blk, opql, opqh, ps, pd);
                pack_qs128_sg(opql, qs_group, static_cast<int>(lid));
                pack_q6k_pqh64_sg(opqh, qh_group, static_cast<int>(lid));
                pack_q6k_ps16_sg(ps, psl_ps_group, static_cast<int>(lid));
                pack_q6k_pd2_sg(pd, pd_group, static_cast<int>(lid));
            }
        }
    });
}

// Returns the Q4_K/Q5_K/Q6_K decode code (1/2/3) for the SG repack, or 0 if `t` is not one of
// these three types (e.g. Q4_0/Q8_0, handled by the existing raw-GGUF-block decode kernel /
// moe_gguf_sg_gemv.cl's dedicated Q8_0 shared-expert kernels -- see moe_3gemm_swiglu_opt.cpp).
int moe_sg_decode_code(const ov::element::Type& t) {
    if (t == ov::element::ggufq4k)
        return 1;
    if (t == ov::element::ggufq5k)
        return 2;
    if (t == ov::element::ggufq6k)
        return 3;
    return 0;
}

// N-grouped byte-transpose of one Q4_K/Q5_K/Q6_K GGUF weight Constant (routed [E, N, K] or shared
// [N, K]) into the SG layout. Returns nullptr if the Constant cannot be packed (N not a multiple of
// kSgOPG, or K not a whole number of 256-element blocks).
std::shared_ptr<ov::op::v0::Constant> pack_moe_weight_sg(const std::shared_ptr<ov::op::v0::Constant>& w_const,
                                                        std::optional<size_t> half = std::nullopt) {
    if (w_const->get_rt_info().count(kPackedMoEWeights)) {
        return nullptr;
    }
    const ov::element::Type wt = w_const->get_element_type();
    const int code = moe_sg_decode_code(wt);
    if (code == 0) {
        return nullptr;
    }
    auto shape = w_const->get_shape();
    if (half) {
        if (*half > 1 || shape.size() != 3 || shape[1] % 2 != 0)
            return nullptr;
        shape[1] /= 2;
    }
    size_t E, N, K;
    if (shape.size() == 3) {
        E = shape[0];
        N = shape[1];
        K = shape[2];
    } else if (shape.size() == 2) {
        E = 1;
        N = shape[0];
        K = shape[1];
    } else {
        return nullptr;
    }

    constexpr size_t kBlockElem = 256;  // Q4_K/Q5_K/Q6_K all use a 256-element super-block.
    if (!E || !N || !K || K % kBlockElem != 0 || N % kSgOPG != 0) {
        return nullptr;
    }
    const size_t nprow = K / kBlockElem;
    const size_t source_bytes = w_const->get_byte_size();
    const size_t parts = half ? 2 : 1;
    if (source_bytes % E != 0 || (source_bytes / E) % parts != 0) {
        return nullptr;
    }
    const size_t source_stride = source_bytes / E;
    const size_t expert_bytes = source_stride / parts;
    const size_t source_offset = half.value_or(0) * expert_bytes;
    const size_t total_bytes = E * expert_bytes;

    const auto* src = static_cast<const uint8_t*>(w_const->get_data_ptr());
    auto dst_buf = std::make_shared<ov::AlignedBuffer>(total_bytes, 64);
    auto* dst = reinterpret_cast<uint8_t*>(dst_buf->data());

    ov::parallel_for(E, [&](size_t e) {
        pack_expert_sg(code, src + e * source_stride + source_offset, dst + e * expert_bytes, N, nprow);
    });

    auto packed = std::make_shared<ov::op::v0::Constant>(wt, shape, dst_buf);
    packed->set_friendly_name(w_const->get_friendly_name() + (half ? (*half ? "/up" : "/gate") : ""));
    copy_packed_weight_info(w_const, packed);
    return packed;
}

// Full GGUF MoE decode-type code (mirrors moe_3gemm_swiglu_opt.cpp's moe_gguf_decode_code):
// 1=Q4_K, 2=Q5_K, 3=Q6_K, 4=Q8_0. 0 = not a supported GGUF MoE block. Unlike
// moe_sg_decode_code() above (which only covers the three SG-repackable K-types), this also
// recognizes Q8_0 so the shared-expert Q8_0 packing gate below can mirror
// moe_3gemm_swiglu_opt.cpp's shared_expert_sg_ok / _use_gguf_moe_sg checks exactly.
int moe_gguf_full_decode_code(const ov::element::Type& t) {
    const int code = moe_sg_decode_code(t);
    if (code != 0) {
        return code;
    }
    if (t == ov::element::ggufq80) {
        return 4;
    }
    return 0;
}

// ============================================================================================
// Shared-expert Q8_0 SG repack: identical byte transform to RepackGGUFWeightsShuffle's Q8_0
// branch (repack_gguf_weights.cpp, is_small && is_q8_0) and to the layout fc_gguf_q8_0_sg.cl
// decodes -- see moe_gguf_sg_gemv.cl's "Shared-expert Q8_0 kernels" header comment for the
// full byte-layout description. `src` is one native raw-GGUF Q8_0 weight matrix [N, K]
// (34 bytes/block = f16 d + int8 qs[32]); `dst` (same total byte size) receives the SG-packed
// [pqs | pd] layout consumed by shared_gate_up_q8_0 / shared_down_merge_q8_0.
// ============================================================================================
void pack_shared_q8_0_sg(const uint8_t* src, uint8_t* dst, size_t N, size_t K) {
    constexpr size_t kBlkBytes = 34;      // native q8_0 block: half d + int8 qs[32]
    const size_t nbpr_native = K / 32;    // native 32-wide blocks per row
    const size_t nbpr = K / 256;          // 256-elem super-blocks per row (== nbpr_native / 8)
    const size_t nrg = N / kSgOPG;
    const size_t off_pd = N * nbpr * 256;

    ov::parallel_for(nrg * nbpr, [&](size_t hb) {
        const size_t h = hb / nbpr;
        const size_t bid = hb % nbpr;
        uint8_t* pqs_entry = dst + (h * nbpr + bid) * kSgOPG * 256;
        uint8_t* pd_entry = dst + off_pd + (h * nbpr + bid) * kSgOPG * 16;

        for (size_t lid = 0; lid < kSgOPG; ++lid) {
            const size_t row = h * kSgOPG + lid;
            uint8_t pqs[256];
            uint8_t pd[16];
            for (size_t j = 0; j < 8; ++j) {
                const size_t nb = bid * 8 + j;
                const uint8_t* blk = src + (row * nbpr_native + nb) * kBlkBytes;
                pd[j * 2 + 0] = blk[0];
                pd[j * 2 + 1] = blk[1];
                std::memcpy(pqs + j * 32, blk + 2, 32);
            }
            // chunk-interleave pqs (256 bytes = 64 x 4-byte chunks), matching pack_qs128_sg's
            // scatter pattern (same as RepackGGUFWeightsShuffle's sg_scatter_chunks for Q8_0).
            for (size_t c = 0; c < 64; ++c) {
                std::memcpy(pqs_entry + c * kSgOPG * 4 + lid * 4, pqs + c * 4, 4);
            }
            // pd SoA: field j (0..7) at j*kSgOPG*2 + lid*2.
            for (size_t j = 0; j < 8; ++j) {
                std::memcpy(pd_entry + j * kSgOPG * 2 + lid * 2, pd + j * 2, 2);
            }
        }
    });
}

}  // namespace

namespace {
using namespace ov::opset13;
using NodePtr = std::shared_ptr<ov::Node>;

template <typename Op>
std::shared_ptr<Op> input_op(const NodePtr& node, size_t index = 0) {
    if (!node || index >= node->get_input_size())
        return nullptr;
    auto input = node->get_input_node_shared_ptr(index);
    return input->get_type_info() == Op::get_type_info_static() ? ov::as_type_ptr<Op>(input) : nullptr;
}

bool literals(const NodePtr& node, size_t index, std::vector<int64_t> expected) {
    auto value = input_op<Constant>(node, index);
    return value && (value->get_element_type() == ov::element::i64 || value->get_element_type() == ov::element::i32) &&
           value->get_shape() == ov::Shape{expected.size()} && value->cast_vector<int64_t>() == expected;
}

bool empty_constant(const NodePtr& node, size_t index) {
    auto value = input_op<Constant>(node, index);
    return value && value->get_shape() == ov::Shape{0};
}

bool layout_is(const NodePtr& node, const ov::PartialShape& expected) {
    if (!node)
        return false;
    const auto& shape = node->get_output_partial_shape(0);
    if (shape.rank() != expected.rank())
        return false;
    for (size_t axis = 0; axis < expected.size(); ++axis) {
        if (expected[axis].is_static() && shape[axis] != expected[axis])
            return false;
    }
    return true;
}

using GatherMM = ov::op::internal::GatherMatmul;
using CompressedFC = ov::op::internal::FullyConnectedCompressed;

NodePtr shared_projection(const NodePtr& consumer, size_t index = 0) {
    if (auto fc = input_op<CompressedFC>(consumer, index)) {
        if (fc->get_input_size() == 5 && empty_constant(fc, 2) && empty_constant(fc, 3) && empty_constant(fc, 4))
            return fc;
        return nullptr;
    }
    auto mm = input_op<MatMul>(consumer, index);
    return mm && !mm->get_transpose_a() && mm->get_transpose_b() ? mm : nullptr;
}

std::shared_ptr<Constant> projection_weight(const NodePtr& projection) {
    auto file = input_op<ov::op::internal::GGUFFileWeight>(projection, 1);
    if (!file)
        return input_op<Constant>(projection, 1);
    if (file->get_input_size() != 1 || file->has_column_selection())
        return nullptr;
    auto packed = input_op<Constant>(file);
    if (!packed || packed->get_shape() != file->get_output_shape(0) ||
        packed->get_element_type() != ov::frontend::gguf::gguf_native_element_type(file->get_gguf_type()))
        return nullptr;
    return packed;
}

std::shared_ptr<GatherMM> routed_projection(const NodePtr& consumer, size_t index) {
    auto view = input_op<Reshape>(consumer, index);
    auto transpose = input_op<Transpose>(view);
    return literals(transpose, 1, {1, 0, 2}) ? input_op<GatherMM>(transpose) : nullptr;
}

std::shared_ptr<Constant> pack_shared_weight(const std::shared_ptr<Constant>& weight) {
    const auto& shape = weight->get_shape();
    auto buffer = std::make_shared<ov::AlignedBuffer>(weight->get_byte_size(), 64);
    pack_shared_q8_0_sg(static_cast<const uint8_t*>(weight->get_data_ptr()),
                       reinterpret_cast<uint8_t*>(buffer->data()), shape[0], shape[1]);
    auto packed = std::make_shared<Constant>(weight->get_element_type(), shape, buffer);
    packed->set_friendly_name(weight->get_friendly_name());
    copy_packed_weight_info(weight, packed);
    return packed;
}

bool fuse_gguf_moe(const NodePtr& root, bool has_shared) {
    if (!moe_sg_enabled())
        return false;
    auto out_view = has_shared ? input_op<Reshape>(root) : ov::as_type_ptr<Reshape>(root);
    if (!has_shared) {
        for (const auto& target : root->output(0).get_target_inputs()) {
            if (ov::is_type<ov::opset13::Add>(target.get_node()))
                return false;
        }
    }
    auto sum = input_op<ReduceSum>(out_view);
    const bool expert_major = sum && !sum->get_keep_dims() && literals(sum, 1, {0});
    auto perm = input_op<Transpose>(sum);
    auto weighted = expert_major ? input_op<Multiply>(sum) : input_op<Multiply>(perm);
    auto down = expert_major ? input_op<GatherMM>(weighted) : routed_projection(weighted, 0);
    auto down_perm = input_op<Transpose>(down);
    auto down_view = input_op<Reshape>(down_perm);
    auto activation = expert_major ? input_op<Multiply>(down) : input_op<Multiply>(down_view);
    auto silu = input_op<Swish>(activation);
    auto gate = expert_major ? input_op<GatherMM>(silu) : routed_projection(silu, 0);
    auto up = expert_major ? input_op<GatherMM>(activation, 1) : routed_projection(activation, 1);
    const auto split = expert_major ? input_op<VariadicSplit>(silu) : nullptr;
    const auto joint = input_op<GatherMM>(split);
    const bool fused_gate_up = joint && split->get_output_size() == 2 &&
                               silu->input_value(0) == split->output(0) && activation->input_value(1) == split->output(1);
    if (fused_gate_up)
        gate = up = joint;
    auto shared_squeeze = has_shared ? input_op<ov::op::v0::Squeeze>(root, 1) : nullptr;
    auto shared = shared_squeeze ? input_op<Multiply>(shared_squeeze) : (has_shared ? input_op<Multiply>(root, 1) : nullptr);
    auto shared_down = shared_projection(shared);
    auto sigmoid = input_op<Sigmoid>(shared, 1);
    const bool flat = layout_is(root, {1,-1,-1});
    auto leading_axis = [](const NodePtr& view) {
        auto axis = input_op<Constant>(view, 1);
        if (!axis || (axis->get_element_type() != ov::element::i64 && axis->get_element_type() != ov::element::i32) ||
            ov::shape_size(axis->get_shape()) != 1)
            return false;
        const auto value = axis->cast_vector<int64_t>().front();
        return value == 0 || value == 1;
    };
    NodePtr shared_view = input_op<Reshape>(shared_down);
    if (shared_squeeze) {
        if (!flat || !leading_axis(shared_squeeze) || !layout_is(shared, {1,1,-1,-1}) ||
            !layout_is(sigmoid, {1,1,-1,1}))
            return false;
    } else if (has_shared && flat) {
        if (!shared)
            return false;
        auto down_sq = shared->get_input_node_shared_ptr(0);
        auto scalar_sq = shared->get_input_node_shared_ptr(1);
        if (!ov::is_type<ov::op::v0::Squeeze>(down_sq) || !ov::is_type<ov::op::v0::Squeeze>(scalar_sq) ||
            !leading_axis(down_sq) || !leading_axis(scalar_sq))
            return false;
        shared_down = shared_projection(down_sq);
        sigmoid = input_op<Sigmoid>(scalar_sq);
        shared_view = input_op<Unsqueeze>(shared_down);
        if (!leading_axis(shared_view))
            return false;
    }
    auto shared_act = input_op<Multiply>(shared_view);
    auto shared_silu = input_op<Swish>(shared_act);
    auto shared_gate = shared_projection(shared_silu);
    auto shared_up = shared_projection(shared_act, 1);
    auto scalar_mm = input_op<MatMul>(sigmoid);
    auto scalar_view = input_op<Reshape>(scalar_mm, 1);
    auto scalar = input_op<Constant>(scalar_view);
    if (!gate || !up || !down ||
        (!expert_major && (!sum->get_keep_dims() || !literals(sum, 1, {-1}) || !literals(perm, 1, {0, 1, 3, 2}) ||
                           !literals(down_perm, 1, {1, 0, 2}))) ||
        silu->get_input_size() != 1 ||
        (has_shared && (!shared_gate || !shared_up || !shared_down || !scalar || shared_silu->get_input_size() != 1 ||
                        scalar_mm->get_transpose_a() || !scalar_mm->get_transpose_b())))
        return false;

    std::vector<std::shared_ptr<Constant>> weights;
    std::vector<NodePtr> projections{gate, up, down};
    if (has_shared)
        projections.insert(projections.end(), {shared_gate, shared_up, shared_down});
    for (const auto& proj : projections) {
        auto weight = projection_weight(proj);
        if (!weight || weight->get_rt_info().count(kPackedMoEWeights))
            return false;
        weights.push_back(weight);
    }
    auto shape = weights[0]->get_shape();
    if (fused_gate_up) {
        const auto axis = input_op<Constant>(split, 1);
        if (shape.size() != 3 || shape[1] % 2 != 0 || !axis || axis->get_shape() != ov::Shape{} ||
            axis->cast_vector<int64_t>() != std::vector<int64_t>{2})
            return false;
        shape[1] /= 2;
        const auto width = static_cast<int64_t>(shape[1]);
        if (!literals(split, 2, {width, width}))
            return false;
    }
    if (shape.size() != 3 || !shape[0] || !shape[1] || !shape[2] || shape[1] % 256 || shape[2] % 256 ||
        !moe_sg_decode_code(weights[0]->get_element_type()) || weights[1]->get_element_type() != weights[0]->get_element_type() ||
        !moe_sg_decode_code(weights[2]->get_element_type()) || (!fused_gate_up && weights[1]->get_shape() != shape) ||
        weights[2]->get_shape() != ov::Shape{shape[0], shape[2], shape[1]})
        return false;
    for (size_t idx = 3; idx < weights.size(); ++idx) {
        const auto& routed = idx < 5 ? shape : weights[2]->get_shape();
        if (weights[idx]->get_element_type() != ov::element::ggufq80 || weights[idx]->get_shape() != ov::Shape{routed[1], routed[2]})
            return false;
    }
    const int64_t hidden = shape[2], intermediate = shape[1];
    auto gate_expand = input_op<Unsqueeze>(gate);
    auto gate_in = expert_major ? input_op<Reshape>(gate_expand) : input_op<Reshape>(gate);
    auto up_in = expert_major ? input_op<Reshape>(input_op<Unsqueeze>(up)) : input_op<Reshape>(up);
    auto shared_in = input_op<Reshape>(shared_gate);
    if (!gate_in || !up_in || gate_in->input_value(0) != up_in->input_value(0) ||
        (expert_major ? (!literals(gate_expand, 1, {0}) || !literals(input_op<Unsqueeze>(up), 1, {0}) ||
                 !literals(gate_in, 1, {-1,hidden}) || !literals(up_in, 1, {-1,hidden}))
                  : (!literals(gate_in, 1, {1,-1,hidden}) || !literals(up_in, 1, {1,-1,hidden}))) ||
        !(flat ? layout_is(out_view, {1,-1,hidden}) : literals(out_view, 1, {1,1,-1,hidden})))
        return false;
    if (has_shared && (!shared_in || shared_gate->input_value(0) != shared_up->input_value(0) ||
                       gate_in->input_value(0) != shared_in->input_value(0) || gate_in->input_value(0) != scalar_mm->input_value(0) ||
                       !layout_is(scalar_mm->get_input_node_shared_ptr(0), {1,1,-1,hidden}) ||
                       !layout_is(shared_in, {1,-1,hidden}) || !layout_is(shared_view, {1,1,-1,intermediate}) ||
                       !literals(scalar_view, 1, {1,1,1,hidden}) || scalar->get_shape() != ov::Shape{shape[2]} ||
                       scalar->get_element_type() != ov::element::f32))
        return false;
    auto indices = input_op<Reshape>(gate, 2);
    if (!indices || indices->get_output_element_type(0) != ov::element::i32 || indices->get_output_partial_shape(0).rank() != 2 ||
        indices->get_output_partial_shape(0)[1].is_dynamic())
        return false;
    const int64_t slots = indices->get_output_partial_shape(0)[1].get_length();
    if (slots <= 0 || size_t(slots) > shape[0])
        return false;
    ov::Output<ov::Node> routing = weighted->input_value(1);
    if (expert_major) {
        auto expand = input_op<Unsqueeze>(weighted, 1);
        auto transposed = input_op<Transpose>(expand);
        auto token_major = input_op<Reshape>(transposed);
        if (!literals(expand, 1, {-1}) || !literals(transposed, 1, {1,0}) ||
            !literals(token_major, 1, {-1,slots}) || !literals(indices, 1, {-1,slots}) ||
            !layout_is(down, {slots,-1,hidden}) || !layout_is(expand, {slots,-1,1}))
            return false;
        routing = token_major;
    } else if (!literals(down_view, 1, {-1,slots,intermediate}) ||
               !literals(input_op<Reshape>(weighted), 1, {1,-1,slots,hidden}) ||
               !literals(input_op<Reshape>(silu), 1, {1,-1,slots,intermediate}) ||
               !literals(input_op<Reshape>(activation, 1), 1, {1,-1,slots,intermediate}) ||
               !layout_is(weighted->get_input_node_shared_ptr(1), {1,-1,slots,1})) {
        return false;
    }
    for (auto proj : {gate, up, down}) {
        auto ids = input_op<Reshape>(proj, 2);
        if (!ids || ids->input_value(0) != indices->input_value(0) || !layout_is(ids, {-1,slots}) ||
            (expert_major && !literals(ids, 1, {-1,slots})) || !empty_constant(proj, 3))
            return false;
    }
    auto reshape = [](const ov::Output<ov::Node>& input, std::vector<int64_t> dims) {
        return std::make_shared<Reshape>(input, Constant::create(ov::element::i64, ov::Shape{dims.size()}, dims), false);
    };
    auto half = [](const ov::Output<ov::Node>& input) { return std::make_shared<Convert>(input, ov::element::f16); };
    ov::OutputVector inputs{half(reshape(gate_in->input_value(0), {1,-1,hidden})), half(reshape(routing, {1,-1,slots})),
                            reshape(indices, {1,-1,slots})};
    auto absent = Constant::create(ov::element::f16, ov::Shape{shape[0],0,1}, {});
    if (fused_gate_up) {
        for (size_t index = 0; index < weights.size(); ++index) {
            auto packed = index < 3 ? pack_moe_weight_sg(weights[index], index < 2 ? std::optional<size_t>{index}
                                                                                 : std::nullopt)
                                    : pack_shared_weight(weights[index]);
            if (!packed)
                return false;
            weights[index] = std::move(packed);
        }
    }
    for (auto weight : weights)
        inputs.insert(inputs.end(), {weight, absent, absent});
    if (has_shared)
        inputs.push_back(reshape(half(scalar), {1,hidden}));
    using MoE = ov::op::internal::MOECompressed;
    MoE::Config config{};
    config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
    config.activation_type = ov::op::internal::MOE::Activation_type::SWIGLU;
    config.hidden_size = hidden;
    config.inter_size = intermediate;
    config.num_expert = shape[0];
    config.top_k = slots;
    config.num_shared_expert = has_shared ? 1 : 0;
    config.group_size = std::numeric_limits<size_t>::max();
    config.has_zp = true;
    config.out_type = ov::element::f16;
    auto fused = std::make_shared<MoE>(inputs, config);
    if (!fused_gate_up && !RepackGGUFMoEWeights().apply(fused))
        return false;
    NodePtr output = fused;
    if (!flat)
        output = reshape(fused, {1,1,-1,hidden});
    auto result = std::make_shared<Convert>(output, root->get_output_element_type(0));
    result->set_friendly_name(root->get_friendly_name());
    ov::copy_runtime_info(root, {fused, result});
    ov::replace_node(root, result);
    return true;
}
}  // namespace

FuseGGUFMoEShared::FuseGGUFMoEShared() {
    auto root = ov::pass::pattern::wrap_type<ov::opset13::Add>();
    register_matcher(std::make_shared<ov::pass::pattern::Matcher>(root, "FuseGGUFMoEShared"),
                     [](ov::pass::pattern::Matcher& matcher) { return fuse_gguf_moe(matcher.get_match_root(), true); });
}

FuseGGUFMoERouted::FuseGGUFMoERouted() {
    auto root = ov::pass::pattern::wrap_type<Reshape>();
    register_matcher(std::make_shared<ov::pass::pattern::Matcher>(root, "FuseGGUFMoERouted"),
                     [](ov::pass::pattern::Matcher& matcher) { return fuse_gguf_moe(matcher.get_match_root(), false); });
}

RepackGGUFMoEWeights::RepackGGUFMoEWeights() {
    using namespace ov::pass::pattern;

    auto moe_m = wrap_type<ov::op::internal::MOECompressed>();

    ov::matcher_pass_callback callback = [this](ov::pass::pattern::Matcher& m) {
        if (!moe_sg_enabled()) {
            return false;
        }
        auto moe = ov::as_type_ptr<ov::op::internal::MOECompressed>(m.get_match_root());
        if (!moe) {
            return false;
        }

        const auto& config = moe->get_config();
        if (config.expert_type != ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU ||
            config.num_shared_expert > 1 || moe->get_input_size() < 12) {
            return false;
        }
        const bool has_shared = config.num_shared_expert == 1;
        if (has_shared ? moe->get_input_size() < 21 : moe->get_input_size() != 12) {
            return false;
        }
        std::vector<size_t> weight_indices{3, 6, 9};
        if (has_shared) {
            weight_indices.insert(weight_indices.end(), {12, 15, 18});
        }
        std::vector<std::shared_ptr<ov::op::v0::Constant>> weights;
        for (size_t weight_index = 0; weight_index < weight_indices.size(); ++weight_index) {
            auto weight = ov::as_type_ptr<ov::op::v0::Constant>(moe->get_input_node_shared_ptr(weight_indices[weight_index]));
            if (!weight || weight->get_rt_info().count(kPackedMoEWeights)) {
                return false;
            }
            const bool routed = weight_index < 3;
            const int code = moe_gguf_full_decode_code(weight->get_element_type());
            if (routed ? code < 1 || code > 3 : code != 4) {
                return false;
            }
            const auto& shape = weight->get_shape();
            if (shape.size() != (routed ? 3 : 2)) {
                return false;
            }
            const size_t rows = shape[shape.size() - 2];
            const size_t columns = shape.back();
            if ((routed && shape[0] == 0) || rows == 0 || columns == 0 ||
                rows % kSgOPG != 0 || columns % 256 != 0) {
                return false;
            }
            weights.push_back(weight);
        }
        const auto& gate_shape = weights[0]->get_shape();
        const auto& up_shape = weights[1]->get_shape();
        const auto& down_shape = weights[2]->get_shape();
        if (up_shape != gate_shape || down_shape[0] != gate_shape[0] ||
            down_shape[1] != gate_shape[2] || down_shape[2] != gate_shape[1]) {
            return false;
        }
        if (has_shared) {
            for (size_t weight_index = 3; weight_index < weights.size(); ++weight_index) {
                const auto& routed_shape = weights[weight_index - 3]->get_shape();
                if (weights[weight_index]->get_shape() != ov::Shape{routed_shape[1], routed_shape[2]}) {
                    return false;
                }
            }
        }
        std::vector<std::shared_ptr<ov::op::v0::Constant>> packed_weights;
        for (size_t weight_index = 0; weight_index < weights.size(); ++weight_index) {
            const auto& weight = weights[weight_index];
            if (weight_index < 3) {
                auto packed = pack_moe_weight_sg(weight);
                if (!packed) {
                    return false;
                }
                packed_weights.push_back(packed);
            } else {
                packed_weights.push_back(pack_shared_weight(weight));
            }
        }
        for (size_t weight_index = 0; weight_index < weight_indices.size(); ++weight_index) {
            moe->input(weight_indices[weight_index]).replace_source_output(packed_weights[weight_index]->output(0));
        }
        return true;
    };

    auto m = std::make_shared<ov::pass::pattern::Matcher>(moe_m, "RepackGGUFMoEWeights");
    this->register_matcher(m, callback);
}

}  // namespace ov::intel_gpu
