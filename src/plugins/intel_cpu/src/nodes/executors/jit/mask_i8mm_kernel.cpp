// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#if defined(__APPLE__) && defined(__aarch64__)

#    include "mask_i8mm_kernel.hpp"

#    include <arm_neon.h>

#    include <chrono>
#    include <cstring>

namespace ov::intel_cpu::aarch64 {
namespace {

using Clock = std::chrono::steady_clock;

inline double elapsedMs(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Sparse Mr=4, Nr=16 SUDOT microkernel (16 linear int32x4_t accumulators, 2x unrolled in K).
// One 16-byte A load packs 4 pixels x 4 channels; four 16-byte B loads cover 16 OC x 4 K (32 KiB/tap in L1D).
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

#    define OV_MASK_MR4_STEP(A_VEC, BP)                 \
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
        OV_MASK_MR4_STEP(a0, bp0);
        OV_MASK_MR4_STEP(a1, bp1);
    }
    if (i < nz) {
        const uint8x16_t a0 = vld1q_u8(a4x4 + i * 16);
        const int8_t* bp0 = bOc + static_cast<size_t>(kIdx[i]) * 64;
        OV_MASK_MR4_STEP(a0, bp0);
    }
#    undef OV_MASK_MR4_STEP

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

// Tail pixel (x = 32) Mr=1, Nr=16 SUDOT microkernel with dual accumulators to hide SUDOT latency.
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
                                   uint8_t* __restrict__ dstA,
                                   uint16_t* __restrict__ dstK) {
    size_t cnt = 0;
    for (size_t k4 = 0; k4 < MaskI8mmKernel::k4PerTap; k4 += 4) {
        const uint32x4_t v0 = vld1q_u32(reinterpret_cast<const uint32_t*>(p0 + k4 * 4));
        const uint32x4_t v1 = vld1q_u32(reinterpret_cast<const uint32_t*>(p1 + k4 * 4));
        const uint32x4_t v2 = vld1q_u32(reinterpret_cast<const uint32_t*>(p2 + k4 * 4));
        const uint32x4_t v3 = vld1q_u32(reinterpret_cast<const uint32_t*>(p3 + k4 * 4));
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
        cnt += (vgetq_lane_u32(orAll, 0) != 0);

        vst1q_u8(dstA + cnt * 16, r1);
        dstK[cnt] = static_cast<uint16_t>(k4 + 1);
        cnt += (vgetq_lane_u32(orAll, 1) != 0);

        vst1q_u8(dstA + cnt * 16, r2);
        dstK[cnt] = static_cast<uint16_t>(k4 + 2);
        cnt += (vgetq_lane_u32(orAll, 2) != 0);

        vst1q_u8(dstA + cnt * 16, r3);
        dstK[cnt] = static_cast<uint16_t>(k4 + 3);
        cnt += (vgetq_lane_u32(orAll, 3) != 0);
    }
    return cnt;
}

inline size_t packPixel1Branchless(const uint8_t* p0, uint32_t* __restrict__ dstA, uint16_t* __restrict__ dstK) {
    size_t cnt = 0;
    const auto* p = reinterpret_cast<const uint32_t*>(p0);
    for (size_t k4 = 0; k4 < MaskI8mmKernel::k4PerTap; k4 += 4) {
        const uint32x4_t v = vld1q_u32(p + k4);
        const uint32_t x0 = vgetq_lane_u32(v, 0);
        dstA[cnt] = x0;
        dstK[cnt] = static_cast<uint16_t>(k4 + 0);
        cnt += (x0 != 0);

        const uint32_t x1 = vgetq_lane_u32(v, 1);
        dstA[cnt] = x1;
        dstK[cnt] = static_cast<uint16_t>(k4 + 1);
        cnt += (x1 != 0);

        const uint32_t x2 = vgetq_lane_u32(v, 2);
        dstA[cnt] = x2;
        dstK[cnt] = static_cast<uint16_t>(k4 + 2);
        cnt += (x2 != 0);

        const uint32_t x3 = vgetq_lane_u32(v, 3);
        dstA[cnt] = x3;
        dstK[cnt] = static_cast<uint16_t>(k4 + 3);
        cnt += (x3 != 0);
    }
    return cnt;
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
        r0 = vaddq_s32(r0, vld1q_s32(bias + o0));
        r1 = vaddq_s32(r1, vld1q_s32(bias + o1));
        r0 = vqdmulhq_s32(r0, vld1q_s32(mult + o0));
        r1 = vqdmulhq_s32(r1, vld1q_s32(mult + o1));
        r0 = vrshlq_s32(r0, vld1q_s32(rsh + o0));
        r1 = vrshlq_s32(r1, vld1q_s32(rsh + o1));
        r0 = vaddq_s32(r0, vzp);
        r1 = vaddq_s32(r1, vzp);
        r0 = vminq_s32(vmaxq_s32(r0, vmin), vmax);
        r1 = vminq_s32(vmaxq_s32(r1, vmin), vmax);
        const uint16x8_t u16 = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(r0)), vmovn_u32(vreinterpretq_u32_s32(r1)));
        vst1_u8(dst + o0, vmovn_u16(u16));
    }
}

}  // namespace

MaskI8mmKernel::MaskI8mmKernel(uint8_t inputZeroPoint, const Requantization& rq)
    : m_inputZeroPoint(inputZeroPoint),
      m_rq(rq) {}

void MaskI8mmKernel::packWeights(const int8_t* weights) {
    // Prepack OHWI weights [OC, 3, 3, IC] into [9 taps][OC/16][K/4][4 groups of 4 OC x 4 K].
    m_packedWeights.resize(9 * ocBlocks * k4PerTap * 64);
    int8_t* dst = m_packedWeights.data();
    for (size_t tap = 0; tap < 9; ++tap) {
        for (size_t ob = 0; ob < outputChannels; ob += ocBlock) {
            for (size_t k4 = 0; k4 < k4PerTap; ++k4) {
                for (size_t g = 0; g < 4; ++g) {
                    const size_t oc0 = ob + g * 4;
                    for (size_t i = 0; i < 4; ++i) {
                        std::memcpy(dst + i * 4, weights + ((oc0 + i) * 9 + tap) * inputChannels + k4 * 4, 4);
                    }
                    dst += 16;
                }
            }
        }
    }

    if (m_inputZeroPoint != 0) {
        std::array<Channels, 9> tapSum{};
        for (size_t oc = 0; oc < outputChannels; ++oc) {
            for (size_t tap = 0; tap < 9; ++tap) {
                const auto* w = weights + (oc * 9 + tap) * inputChannels;
                int32_t sum = 0;
                for (size_t c = 0; c < inputChannels; ++c) {
                    sum += w[c];
                }
                tapSum[tap][oc] = sum;
            }
        }
        // Precompute exact -zp * sum(valid_tap_weights) for all 9 (yClass, xClass) border/corner classes.
        // Padded taps satisfy (zp - zp) * w == 0 and are omitted from both compute and correction.
        for (size_t yc = 0; yc < 3; ++yc) {
            for (size_t xc = 0; xc < 3; ++xc) {
                auto& corr = m_borderCorr[yc * 3 + xc];
                corr.fill(0);
                for (size_t ky = 0; ky < 3; ++ky) {
                    if ((yc == 0 && ky == 0) || (yc == 2 && ky == 2)) {
                        continue;
                    }
                    for (size_t kx = 0; kx < 3; ++kx) {
                        if ((xc == 0 && kx == 0) || (xc == 2 && kx == 2)) {
                            continue;
                        }
                        const size_t tap = ky * 3 + kx;
                        for (size_t oc = 0; oc < outputChannels; ++oc) {
                            corr[oc] -= static_cast<int32_t>(m_inputZeroPoint) * tapSum[tap][oc];
                        }
                    }
                }
            }
        }
    }
}

void MaskI8mmKernel::runStrip(const uint8_t* srcRoi,
                              const int32_t* bias,
                              uint8_t* dstRoi,
                              size_t yStart,
                              size_t yEnd,
                              StripScratch& scratch,
                              PhaseTimings* timings) const {
    const size_t nRows = yEnd - yStart;
    std::memset(scratch.acc, 0, sizeof(scratch.acc));

    // Process input rows outer so each (iy, kx) alignment is packed once and reused across up to 3 output rows.
    const size_t iyBegin = yStart > 0 ? (yStart - 1) : 0;
    const size_t iyEnd = yEnd < spatial ? (yEnd + 1) : spatial;

    for (size_t iy = iyBegin; iy < iyEnd; ++iy) {
        const uint8_t* srcRow = srcRoi + iy * spatial * inputChannels;
        for (size_t kx = 0; kx < 3; ++kx) {
            const auto tp0 = timings ? Clock::now() : Clock::time_point{};
            size_t totalNz = 0;
            for (size_t g = 0; g < groupsPerRow; ++g) {
                const size_t x0 = g * 4;
                const size_t ix0 = x0 + 0 + kx - 1;
                const size_t ix1 = x0 + 1 + kx - 1;
                const size_t ix2 = x0 + 2 + kx - 1;
                const size_t ix3 = x0 + 3 + kx - 1;
                const uint8_t* p0 = ix0 < spatial ? (srcRow + ix0 * inputChannels) : scratch.padPixel;
                const uint8_t* p1 = ix1 < spatial ? (srcRow + ix1 * inputChannels) : scratch.padPixel;
                const uint8_t* p2 = ix2 < spatial ? (srcRow + ix2 * inputChannels) : scratch.padPixel;
                const uint8_t* p3 = ix3 < spatial ? (srcRow + ix3 * inputChannels) : scratch.padPixel;
                scratch.nz4[g] =
                    static_cast<uint16_t>(packGroup4Branchless(p0, p1, p2, p3, scratch.a4[g], scratch.k4[g]));
                totalNz += scratch.nz4[g];
            }
            {
                const size_t ixTail = (spatial - 1) + kx - 1;
                scratch.nz1 = ixTail < spatial
                                  ? static_cast<uint16_t>(
                                        packPixel1Branchless(srcRow + ixTail * inputChannels, scratch.a1, scratch.k1))
                                  : 0;
                totalNz += scratch.nz1;
            }
            if (timings) {
                timings->packMs += elapsedMs(tp0);
            }
            if (totalNz == 0) {
                continue;
            }

            const auto tc0 = timings ? Clock::now() : Clock::time_point{};
            for (size_t ky = 0; ky < 3; ++ky) {
                const ptrdiff_t y = static_cast<ptrdiff_t>(iy) + 1 - static_cast<ptrdiff_t>(ky);
                if (y < static_cast<ptrdiff_t>(yStart) || y >= static_cast<ptrdiff_t>(yEnd)) {
                    continue;
                }
                const size_t ly = static_cast<size_t>(y) - yStart;
                if (timings) {
                    timings->totalK4Steps += (groupsPerRow + 1) * k4PerTap;
                    timings->nonzeroK4Steps += totalNz;
                }
                const size_t tap = ky * 3 + kx;
                const int8_t* bTap = m_packedWeights.data() + tap * ocBlocks * k4PerTap * 64;
                for (size_t ob = 0; ob < ocBlocks; ++ob) {
                    const int8_t* bOc = bTap + ob * k4PerTap * 64;
                    for (size_t g = 0; g < groupsPerRow; ++g) {
                        if (scratch.nz4[g] != 0) {
                            ukernelMr4Nr16Sparse(scratch.a4[g],
                                                 scratch.k4[g],
                                                 scratch.nz4[g],
                                                 bOc,
                                                 scratch.acc[ob][ly][g * 4]);
                        }
                    }
                    if (scratch.nz1 != 0) {
                        ukernelMr1Nr16Sparse(scratch.a1,
                                             scratch.k1,
                                             scratch.nz1,
                                             bOc,
                                             scratch.acc[ob][ly][spatial - 1]);
                    }
                }
            }
            if (timings) {
                timings->computeMs += elapsedMs(tc0);
            }
        }
    }

    const auto te0 = timings ? Clock::now() : Clock::time_point{};
    for (size_t ly = 0; ly < nRows; ++ly) {
        const size_t y = yStart + ly;
        const size_t yc = (y == 0) ? 0 : (y == spatial - 1 ? 2 : 1);
        uint8_t* dstRow = dstRoi + y * spatial * outputChannels;
        for (size_t ob = 0; ob < ocBlocks; ++ob) {
            const size_t oc = ob * ocBlock;
            for (size_t x = 0; x < spatial; ++x) {
                const int32_t* corr = nullptr;
                if (m_inputZeroPoint != 0) {
                    const size_t xc = (x == 0) ? 0 : (x == spatial - 1 ? 2 : 1);
                    corr = m_borderCorr[yc * 3 + xc].data() + oc;
                }
                requantize16(scratch.acc[ob][ly][x],
                             bias + oc,
                             corr,
                             m_rq.multiplier.data() + oc,
                             m_rq.rightShift.data() + oc,
                             m_rq.zeroPoint,
                             m_rq.min,
                             m_rq.max,
                             dstRow + x * outputChannels + oc);
            }
        }
    }
    if (timings) {
        timings->epilogueMs += elapsedMs(te0);
    }
}

}  // namespace ov::intel_cpu::aarch64

#endif
