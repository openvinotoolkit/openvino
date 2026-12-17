// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sparse_i8mm_kernel.hpp"

#if defined(HAVE_ARM_I8MM) && defined(__ARM_FEATURE_MATMUL_INT8)

#    include <arm_neon.h>

#    include <cstddef>
#    include <cstdint>
#    include <cstring>

namespace ov::Extensions::Cpu::XARCH {
namespace {

using ov::intel_cpu::aarch64::SparseI8mmF32Epilogue;
using ov::intel_cpu::aarch64::SparseI8mmScratchBuffers;
using ov::intel_cpu::aarch64::SparseI8mmStripParams;
using ov::intel_cpu::aarch64::SparseI8mmU8Epilogue;

// Sparse Mr=4, Nr=16 SUDOT microkernel (16 linear int32x4_t accumulators, 2x unrolled in K).
// One 16-byte A load packs 4 pixels x 4 channels; four 16-byte B loads cover 16 OC x 4 K.
inline void ukernelMr4Nr16Sparse(const uint8_t* __restrict__ a4x4,
                                 const uint16_t* __restrict__ kIdx,
                                 size_t nz,
                                 const int8_t* __restrict__ bOc,
                                 int32_t* __restrict__ acc4) {
    int32x4_t c00 = vld1q_s32(acc4 + 0);
    int32x4_t c01 = vld1q_s32(acc4 + 4);
    int32x4_t c02 = vld1q_s32(acc4 + 8);
    int32x4_t c03 = vld1q_s32(acc4 + 12);

    int32x4_t c10 = vld1q_s32(acc4 + 16);
    int32x4_t c11 = vld1q_s32(acc4 + 20);
    int32x4_t c12 = vld1q_s32(acc4 + 24);
    int32x4_t c13 = vld1q_s32(acc4 + 28);

    int32x4_t c20 = vld1q_s32(acc4 + 32);
    int32x4_t c21 = vld1q_s32(acc4 + 36);
    int32x4_t c22 = vld1q_s32(acc4 + 40);
    int32x4_t c23 = vld1q_s32(acc4 + 44);

    int32x4_t c30 = vld1q_s32(acc4 + 48);
    int32x4_t c31 = vld1q_s32(acc4 + 52);
    int32x4_t c32 = vld1q_s32(acc4 + 56);
    int32x4_t c33 = vld1q_s32(acc4 + 60);

#    define OV_SPARSE_MR4_STEP(A_VEC, BP)               \
        {                                               \
            const int8x16_t b0 = vld1q_s8((BP) + 0);    \
            const int8x16_t b1 = vld1q_s8((BP) + 16);   \
            const int8x16_t b2 = vld1q_s8((BP) + 32);   \
            const int8x16_t b3 = vld1q_s8((BP) + 48);   \
            c00 = vsudotq_laneq_s32(c00, b0, A_VEC, 0); \
            c01 = vsudotq_laneq_s32(c01, b1, A_VEC, 0); \
            c02 = vsudotq_laneq_s32(c02, b2, A_VEC, 0); \
            c03 = vsudotq_laneq_s32(c03, b3, A_VEC, 0); \
            c10 = vsudotq_laneq_s32(c10, b0, A_VEC, 1); \
            c11 = vsudotq_laneq_s32(c11, b1, A_VEC, 1); \
            c12 = vsudotq_laneq_s32(c12, b2, A_VEC, 1); \
            c13 = vsudotq_laneq_s32(c13, b3, A_VEC, 1); \
            c20 = vsudotq_laneq_s32(c20, b0, A_VEC, 2); \
            c21 = vsudotq_laneq_s32(c21, b1, A_VEC, 2); \
            c22 = vsudotq_laneq_s32(c22, b2, A_VEC, 2); \
            c23 = vsudotq_laneq_s32(c23, b3, A_VEC, 2); \
            c30 = vsudotq_laneq_s32(c30, b0, A_VEC, 3); \
            c31 = vsudotq_laneq_s32(c31, b1, A_VEC, 3); \
            c32 = vsudotq_laneq_s32(c32, b2, A_VEC, 3); \
            c33 = vsudotq_laneq_s32(c33, b3, A_VEC, 3); \
        }

    size_t i = 0;
    for (; i + 1 < nz; i += 2) {
        const uint8x16_t a0 = vld1q_u8(a4x4 + i * 16);
        const uint8x16_t a1 = vld1q_u8(a4x4 + (i + 1) * 16);
        const int8_t* bp0 = bOc + static_cast<size_t>(kIdx[i]) * 64;
        const int8_t* bp1 = bOc + static_cast<size_t>(kIdx[i + 1]) * 64;
        OV_SPARSE_MR4_STEP(a0, bp0);
        OV_SPARSE_MR4_STEP(a1, bp1);
    }
    if (i < nz) {
        const uint8x16_t a0 = vld1q_u8(a4x4 + i * 16);
        const int8_t* bp0 = bOc + static_cast<size_t>(kIdx[i]) * 64;
        OV_SPARSE_MR4_STEP(a0, bp0);
    }
#    undef OV_SPARSE_MR4_STEP

    vst1q_s32(acc4 + 0, c00);
    vst1q_s32(acc4 + 4, c01);
    vst1q_s32(acc4 + 8, c02);
    vst1q_s32(acc4 + 12, c03);
    vst1q_s32(acc4 + 16, c10);
    vst1q_s32(acc4 + 20, c11);
    vst1q_s32(acc4 + 24, c12);
    vst1q_s32(acc4 + 28, c13);
    vst1q_s32(acc4 + 32, c20);
    vst1q_s32(acc4 + 36, c21);
    vst1q_s32(acc4 + 40, c22);
    vst1q_s32(acc4 + 44, c23);
    vst1q_s32(acc4 + 48, c30);
    vst1q_s32(acc4 + 52, c31);
    vst1q_s32(acc4 + 56, c32);
    vst1q_s32(acc4 + 60, c33);
}

// Tail pixel Mr=1, Nr=16 SUDOT microkernel with dual accumulators to hide SUDOT latency.
inline void ukernelMr1Nr16Sparse(const uint32_t* __restrict__ aU32,
                                 const uint16_t* __restrict__ kIdx,
                                 size_t nz,
                                 const int8_t* __restrict__ bOc,
                                 int32_t* __restrict__ acc) {
    int32x4_t c0 = vld1q_s32(acc + 0);
    int32x4_t c1 = vld1q_s32(acc + 4);
    int32x4_t c2 = vld1q_s32(acc + 8);
    int32x4_t c3 = vld1q_s32(acc + 12);
    int32x4_t d0 = vdupq_n_s32(0);
    int32x4_t d1 = vdupq_n_s32(0);
    int32x4_t d2 = vdupq_n_s32(0);
    int32x4_t d3 = vdupq_n_s32(0);

    size_t i = 0;
    for (; i + 3 < nz; i += 4) {
        const uint8x16_t a4 = vreinterpretq_u8_u32(vld1q_u32(aU32 + i));
        const int8_t* bp0 = bOc + static_cast<size_t>(kIdx[i + 0]) * 64;
        const int8_t* bp1 = bOc + static_cast<size_t>(kIdx[i + 1]) * 64;
        const int8_t* bp2 = bOc + static_cast<size_t>(kIdx[i + 2]) * 64;
        const int8_t* bp3 = bOc + static_cast<size_t>(kIdx[i + 3]) * 64;

        c0 = vsudotq_laneq_s32(c0, vld1q_s8(bp0 + 0), a4, 0);
        c1 = vsudotq_laneq_s32(c1, vld1q_s8(bp0 + 16), a4, 0);
        c2 = vsudotq_laneq_s32(c2, vld1q_s8(bp0 + 32), a4, 0);
        c3 = vsudotq_laneq_s32(c3, vld1q_s8(bp0 + 48), a4, 0);

        d0 = vsudotq_laneq_s32(d0, vld1q_s8(bp1 + 0), a4, 1);
        d1 = vsudotq_laneq_s32(d1, vld1q_s8(bp1 + 16), a4, 1);
        d2 = vsudotq_laneq_s32(d2, vld1q_s8(bp1 + 32), a4, 1);
        d3 = vsudotq_laneq_s32(d3, vld1q_s8(bp1 + 48), a4, 1);

        c0 = vsudotq_laneq_s32(c0, vld1q_s8(bp2 + 0), a4, 2);
        c1 = vsudotq_laneq_s32(c1, vld1q_s8(bp2 + 16), a4, 2);
        c2 = vsudotq_laneq_s32(c2, vld1q_s8(bp2 + 32), a4, 2);
        c3 = vsudotq_laneq_s32(c3, vld1q_s8(bp2 + 48), a4, 2);

        d0 = vsudotq_laneq_s32(d0, vld1q_s8(bp3 + 0), a4, 3);
        d1 = vsudotq_laneq_s32(d1, vld1q_s8(bp3 + 16), a4, 3);
        d2 = vsudotq_laneq_s32(d2, vld1q_s8(bp3 + 32), a4, 3);
        d3 = vsudotq_laneq_s32(d3, vld1q_s8(bp3 + 48), a4, 3);
    }
    c0 = vaddq_s32(c0, d0);
    c1 = vaddq_s32(c1, d1);
    c2 = vaddq_s32(c2, d2);
    c3 = vaddq_s32(c3, d3);
    for (; i < nz; ++i) {
        const uint8x16_t a1 = vreinterpretq_u8_u32(vdupq_n_u32(aU32[i]));
        const int8_t* bp = bOc + static_cast<size_t>(kIdx[i]) * 64;
        c0 = vsudotq_laneq_s32(c0, vld1q_s8(bp + 0), a1, 0);
        c1 = vsudotq_laneq_s32(c1, vld1q_s8(bp + 16), a1, 0);
        c2 = vsudotq_laneq_s32(c2, vld1q_s8(bp + 32), a1, 0);
        c3 = vsudotq_laneq_s32(c3, vld1q_s8(bp + 48), a1, 0);
    }

    vst1q_s32(acc + 0, c0);
    vst1q_s32(acc + 4, c1);
    vst1q_s32(acc + 8, c2);
    vst1q_s32(acc + 12, c3);
}

// Branchless 4-pixel sparse packer: transposes 4 pixels x 4 K4-steps and compacts non-zero K4 vectors.
inline size_t packGroup4Branchless(const uint8_t* p0,
                                   const uint8_t* p1,
                                   const uint8_t* p2,
                                   const uint8_t* p3,
                                   size_t k4PerTap,
                                   uint8_t* __restrict__ dstA,
                                   uint16_t* __restrict__ dstK) {
    size_t cnt = 0;
    for (size_t k4 = 0; k4 < k4PerTap; k4 += 4) {
        const uint32x4_t v0 = vreinterpretq_u32_u8(vld1q_u8(p0 + k4 * 4));
        const uint32x4_t v1 = vreinterpretq_u32_u8(vld1q_u8(p1 + k4 * 4));
        const uint32x4_t v2 = vreinterpretq_u32_u8(vld1q_u8(p2 + k4 * 4));
        const uint32x4_t v3 = vreinterpretq_u32_u8(vld1q_u8(p3 + k4 * 4));
        const uint32x4_t orAll = vorrq_u32(vorrq_u32(v0, v1), vorrq_u32(v2, v3));
        const uint32x4_t t0 = vtrn1q_u32(v0, v1);
        const uint32x4_t t1 = vtrn2q_u32(v0, v1);
        const uint32x4_t t2 = vtrn1q_u32(v2, v3);
        const uint32x4_t t3 = vtrn2q_u32(v2, v3);

        const uint8x16_t r0 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        const uint8x16_t r1 = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
        const uint8x16_t r2 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        const uint8x16_t r3 = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));

        vst1q_u8(dstA + cnt * 16, r0);
        dstK[cnt] = static_cast<uint16_t>(k4 + 0);
        cnt += static_cast<size_t>(vgetq_lane_u32(orAll, 0) != 0);

        vst1q_u8(dstA + cnt * 16, r1);
        dstK[cnt] = static_cast<uint16_t>(k4 + 1);
        cnt += static_cast<size_t>(vgetq_lane_u32(orAll, 1) != 0);

        vst1q_u8(dstA + cnt * 16, r2);
        dstK[cnt] = static_cast<uint16_t>(k4 + 2);
        cnt += static_cast<size_t>(vgetq_lane_u32(orAll, 2) != 0);

        vst1q_u8(dstA + cnt * 16, r3);
        dstK[cnt] = static_cast<uint16_t>(k4 + 3);
        cnt += static_cast<size_t>(vgetq_lane_u32(orAll, 3) != 0);
    }
    return cnt;
}

inline size_t packPixel1Branchless(const uint8_t* p0,
                                   size_t k4PerTap,
                                   uint32_t* __restrict__ dstA,
                                   uint16_t* __restrict__ dstK) {
    size_t cnt = 0;
    for (size_t k4 = 0; k4 < k4PerTap; k4 += 4) {
        const uint32x4_t v = vreinterpretq_u32_u8(vld1q_u8(p0 + k4 * 4));
        const uint32_t x0 = vgetq_lane_u32(v, 0);
        dstA[cnt] = x0;
        dstK[cnt] = static_cast<uint16_t>(k4 + 0);
        cnt += static_cast<size_t>(x0 != 0);

        const uint32_t x1 = vgetq_lane_u32(v, 1);
        dstA[cnt] = x1;
        dstK[cnt] = static_cast<uint16_t>(k4 + 1);
        cnt += static_cast<size_t>(x1 != 0);

        const uint32_t x2 = vgetq_lane_u32(v, 2);
        dstA[cnt] = x2;
        dstK[cnt] = static_cast<uint16_t>(k4 + 2);
        cnt += static_cast<size_t>(x2 != 0);

        const uint32_t x3 = vgetq_lane_u32(v, 3);
        dstA[cnt] = x3;
        dstK[cnt] = static_cast<uint16_t>(k4 + 3);
        cnt += static_cast<size_t>(x3 != 0);
    }
    return cnt;
}

inline int32x4_t requantize4(int32x4_t acc, const int32_t* bias, int32x4_t multiplier, int32x4_t shift) {
    if (bias != nullptr) {
        const int32x4_t biasValues = vld1q_s32(bias);
        const int32x4_t sum = vaddq_s32(acc, biasValues);
        if (vminvq_u32(vceqq_s32(sum, vqaddq_s32(acc, biasValues))) == 0) {
            const int64x2_t lowProduct = vmlal_s32(vmull_s32(vget_low_s32(acc), vget_low_s32(multiplier)),
                                                   vget_low_s32(biasValues),
                                                   vget_low_s32(multiplier));
            const int64x2_t highProduct = vmlal_high_s32(vmull_high_s32(acc, multiplier), biasValues, multiplier);
            const int64x2_t low = vrshlq_s64(vshrq_n_s64(lowProduct, 31), vmovl_s32(vget_low_s32(shift)));
            const int64x2_t high = vrshlq_s64(vshrq_n_s64(highProduct, 31), vmovl_high_s32(shift));
            return vqmovn_high_s64(vqmovn_s64(low), high);
        }
        acc = sum;
    }
    return vrshlq_s32(vqdmulhq_s32(acc, multiplier), shift);
}

// ACL-compatible mixed-precision per-channel requantization for 16 consecutive output channels.
inline void requantize16(const int32_t* __restrict__ acc,
                         const int32_t* __restrict__ bias,
                         const int32_t* __restrict__ corr,
                         const int32_t* __restrict__ mult,
                         const int32_t* __restrict__ rsh,
                         int32_t dstZp,
                         uint8_t clampMin,
                         uint8_t clampMax,
                         uint8_t* __restrict__ dst) {
    const int32x4_t vzp = vdupq_n_s32(dstZp);
    const int32x4_t vmin = vdupq_n_s32(clampMin);
    const int32x4_t vmax = vdupq_n_s32(clampMax);
    for (size_t g = 0; g < 4; g += 2) {
        const size_t o0 = g * 4;
        const size_t o1 = o0 + 4;
        int32x4_t r0 = vld1q_s32(acc + o0);
        int32x4_t r1 = vld1q_s32(acc + o1);
        if (corr != nullptr) {
            r0 = vaddq_s32(r0, vld1q_s32(corr + o0));
            r1 = vaddq_s32(r1, vld1q_s32(corr + o1));
        }
        r0 = requantize4(r0, bias != nullptr ? bias + o0 : nullptr, vld1q_s32(mult + o0), vld1q_s32(rsh + o0));
        r1 = requantize4(r1, bias != nullptr ? bias + o1 : nullptr, vld1q_s32(mult + o1), vld1q_s32(rsh + o1));
        r0 = vqaddq_s32(r0, vzp);
        r1 = vqaddq_s32(r1, vzp);
        r0 = vminq_s32(vmaxq_s32(r0, vmin), vmax);
        r1 = vminq_s32(vmaxq_s32(r1, vmin), vmax);
        const uint16x8_t u16 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(r0)), vmovn_u32(vreinterpretq_u32_s32(r1)));
        vst1_u8(dst + o0, vmovn_u16(u16));
    }
}

// FP32 epilogue for 16 consecutive output channels: (float(acc + corr) + bias) * scale (ARM bias-then-scale order).
inline void dequantize16(const int32_t* __restrict__ acc,
                         const int32_t* __restrict__ corr,
                         const float* __restrict__ bias,
                         const float* __restrict__ scale,
                         float* __restrict__ dst) {
    for (size_t g = 0; g < 4; ++g) {
        const size_t o = g * 4;
        int32x4_t r = vld1q_s32(acc + o);
        if (corr != nullptr) {
            r = vaddq_s32(r, vld1q_s32(corr + o));
        }
        float32x4_t f = vcvtq_f32_s32(r);
        if (bias != nullptr) {
            f = vaddq_f32(f, vld1q_f32(bias + o));
        }
        if (scale != nullptr) {
            f = vmulq_f32(f, vld1q_f32(scale + o));
        }
        vst1q_f32(dst + o, f);
    }
}

void accumulateStrip(const SparseI8mmStripParams& params,
                     const SparseI8mmScratchBuffers& scratch,
                     const uint8_t* srcRoi,
                     size_t yStart,
                     size_t yEnd) {
    constexpr size_t ocBlock = SparseI8mmStripParams::ocBlock;
    constexpr size_t mr = SparseI8mmStripParams::mr;
    const size_t nRows = yEnd - yStart;
    const size_t k4Stride = params.k4PerTap + 1;
    const size_t accBlockStride = nRows * params.width * ocBlock;
    uint8_t* const a4Base = scratch.a4;
    uint16_t* const k4Base = scratch.k4;
    uint16_t* const nz4Base = scratch.nz4;
    uint32_t* const a1Base = scratch.a1;
    uint16_t* const k1Base = scratch.k1;
    uint16_t* const nz1Base = scratch.nz1;
    const uint8_t* const padPixel = scratch.padPixel;
    int32_t* const accBase = scratch.acc;
    const int8_t* const weightsBase = params.packedWeights;
    std::memset(accBase, 0, params.ocBlocks * accBlockStride * sizeof(int32_t));

    // Process input rows outer so each (iy, kx) alignment is packed once and reused across up to 3 output rows.
    const size_t iyBegin = yStart > 0 ? (yStart - 1) : 0;
    const size_t iyEnd = yEnd < params.height ? (yEnd + 1) : params.height;

    for (size_t iy = iyBegin; iy < iyEnd; ++iy) {
        const uint8_t* srcRow = srcRoi + iy * params.width * params.inputChannels;
        for (size_t kx = 0; kx < 3; ++kx) {
            size_t totalNz = 0;
            for (size_t g = 0; g < params.groupsPerRow; ++g) {
                const size_t x0 = g * mr;
                const size_t ix0 = x0 + 0 + kx - 1;
                const size_t ix1 = x0 + 1 + kx - 1;
                const size_t ix2 = x0 + 2 + kx - 1;
                const size_t ix3 = x0 + 3 + kx - 1;
                const uint8_t* p0 = ix0 < params.width ? (srcRow + ix0 * params.inputChannels) : padPixel;
                const uint8_t* p1 = ix1 < params.width ? (srcRow + ix1 * params.inputChannels) : padPixel;
                const uint8_t* p2 = ix2 < params.width ? (srcRow + ix2 * params.inputChannels) : padPixel;
                const uint8_t* p3 = ix3 < params.width ? (srcRow + ix3 * params.inputChannels) : padPixel;
                nz4Base[g] = static_cast<uint16_t>(packGroup4Branchless(p0,
                                                                        p1,
                                                                        p2,
                                                                        p3,
                                                                        params.k4PerTap,
                                                                        a4Base + g * k4Stride * 16,
                                                                        k4Base + g * k4Stride));
                totalNz += nz4Base[g];
            }
            for (size_t t = 0; t < params.tailPixels; ++t) {
                const size_t xTail = params.groupsPerRow * mr + t;
                const size_t ixTail = xTail + kx - 1;
                nz1Base[t] = ixTail < params.width
                                 ? static_cast<uint16_t>(packPixel1Branchless(srcRow + ixTail * params.inputChannels,
                                                                              params.k4PerTap,
                                                                              a1Base + t * k4Stride,
                                                                              k1Base + t * k4Stride))
                                 : 0;
                totalNz += nz1Base[t];
            }
            if (totalNz == 0) {
                continue;
            }

            for (size_t ky = 0; ky < 3; ++ky) {
                const ptrdiff_t y = static_cast<ptrdiff_t>(iy) + 1 - static_cast<ptrdiff_t>(ky);
                if (y < static_cast<ptrdiff_t>(yStart) || y >= static_cast<ptrdiff_t>(yEnd)) {
                    continue;
                }
                const size_t ly = static_cast<size_t>(y) - yStart;
                const size_t tap = ky * 3 + kx;
                const int8_t* bTap = weightsBase + tap * params.ocBlocks * params.k4PerTap * 64;
                for (size_t ob = 0; ob < params.ocBlocks; ++ob) {
                    const int8_t* bOc = bTap + ob * params.k4PerTap * 64;
                    int32_t* accRow = accBase + (ob * nRows + ly) * params.width * ocBlock;
                    for (size_t g = 0; g < params.groupsPerRow; ++g) {
                        if (nz4Base[g] != 0) {
                            ukernelMr4Nr16Sparse(a4Base + g * k4Stride * 16,
                                                 k4Base + g * k4Stride,
                                                 nz4Base[g],
                                                 bOc,
                                                 accRow + g * mr * ocBlock);
                        }
                    }
                    for (size_t t = 0; t < params.tailPixels; ++t) {
                        if (nz1Base[t] != 0) {
                            const size_t xTail = params.groupsPerRow * mr + t;
                            ukernelMr1Nr16Sparse(a1Base + t * k4Stride,
                                                 k1Base + t * k4Stride,
                                                 nz1Base[t],
                                                 bOc,
                                                 accRow + xTail * ocBlock);
                        }
                    }
                }
            }
        }
    }
}

void runStripU8(const SparseI8mmStripParams& params,
                const SparseI8mmScratchBuffers& scratch,
                const SparseI8mmU8Epilogue& epilogue,
                const uint8_t* srcRoi,
                uint8_t* dstRoi,
                size_t yStart,
                size_t yEnd) {
    constexpr size_t ocBlock = SparseI8mmStripParams::ocBlock;
    accumulateStrip(params, scratch, srcRoi, yStart, yEnd);
    const size_t nRows = yEnd - yStart;
    const int32_t* const accBase = scratch.acc;

    for (size_t ly = 0; ly < nRows; ++ly) {
        const size_t y = yStart + ly;
        const size_t ym = (y == 0 ? 1U : 0U) | (y + 1 == params.height ? 2U : 0U);
        uint8_t* dstRow = dstRoi + y * params.width * params.outputChannels;
        for (size_t ob = 0; ob < params.ocBlocks; ++ob) {
            const size_t oc = ob * ocBlock;
            const int32_t* accRow = accBase + (ob * nRows + ly) * params.width * ocBlock;
            const int32_t* biasOc = epilogue.bias != nullptr ? (epilogue.bias + oc) : nullptr;
            for (size_t x = 0; x < params.width; ++x) {
                const int32_t* corr = nullptr;
                if (params.inputZeroPoint != 0) {
                    const size_t xm = (x == 0 ? 1U : 0U) | (x + 1 == params.width ? 2U : 0U);
                    corr = params.borderCorr + (ym * 4 + xm) * params.outputChannels + oc;
                }
                requantize16(accRow + x * ocBlock,
                             biasOc,
                             corr,
                             epilogue.multiplier + oc,
                             epilogue.rightShift + oc,
                             epilogue.zeroPoint,
                             epilogue.clampMin,
                             epilogue.clampMax,
                             dstRow + x * params.outputChannels + oc);
            }
        }
    }
}

void runStripF32(const SparseI8mmStripParams& params,
                 const SparseI8mmScratchBuffers& scratch,
                 const SparseI8mmF32Epilogue& epilogue,
                 const uint8_t* srcRoi,
                 float* dstRoi,
                 size_t yStart,
                 size_t yEnd) {
    constexpr size_t ocBlock = SparseI8mmStripParams::ocBlock;
    accumulateStrip(params, scratch, srcRoi, yStart, yEnd);
    const size_t nRows = yEnd - yStart;
    const int32_t* const accBase = scratch.acc;

    for (size_t ly = 0; ly < nRows; ++ly) {
        const size_t y = yStart + ly;
        const size_t ym = (y == 0 ? 1U : 0U) | (y + 1 == params.height ? 2U : 0U);
        float* dstRow = dstRoi + y * params.width * params.outputChannels;
        for (size_t ob = 0; ob < params.ocBlocks; ++ob) {
            const size_t oc = ob * ocBlock;
            const int32_t* accRow = accBase + (ob * nRows + ly) * params.width * ocBlock;
            const float* biasOc = epilogue.bias != nullptr ? (epilogue.bias + oc) : nullptr;
            const float* scaleOc = epilogue.dqScales != nullptr ? (epilogue.dqScales + oc) : nullptr;
            for (size_t x = 0; x < params.width; ++x) {
                const int32_t* corr = nullptr;
                if (params.inputZeroPoint != 0) {
                    const size_t xm = (x == 0 ? 1U : 0U) | (x + 1 == params.width ? 2U : 0U);
                    corr = params.borderCorr + (ym * 4 + xm) * params.outputChannels + oc;
                }
                dequantize16(accRow + x * ocBlock, corr, biasOc, scaleOc, dstRow + x * params.outputChannels + oc);
            }
        }
    }
}

}  // namespace

ov::intel_cpu::aarch64::SparseI8mmKernels get_sparse_i8mm_kernels() {
    return {.runStripU8 = &runStripU8, .runStripF32 = &runStripF32};
}

}  // namespace ov::Extensions::Cpu::XARCH

#else

namespace ov::Extensions::Cpu::XARCH {

ov::intel_cpu::aarch64::SparseI8mmKernels get_sparse_i8mm_kernels() {
    return {};
}

}  // namespace ov::Extensions::Cpu::XARCH

#endif
