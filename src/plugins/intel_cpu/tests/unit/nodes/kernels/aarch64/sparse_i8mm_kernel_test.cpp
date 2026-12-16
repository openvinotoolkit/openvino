// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/kernels/aarch64/sparse_i8mm_kernel.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "openvino/runtime/system_conf.hpp"

namespace {

using ov::intel_cpu::aarch64::SparseI8mmF32Epilogue;
using ov::intel_cpu::aarch64::SparseI8mmKernels;
using ov::intel_cpu::aarch64::SparseI8mmScratchBuffers;
using ov::intel_cpu::aarch64::SparseI8mmStripParams;
using ov::intel_cpu::aarch64::SparseI8mmU8Epilogue;

struct TestScratch {
    std::vector<uint8_t> a4;
    std::vector<uint16_t> k4;
    std::vector<uint16_t> nz4;
    std::vector<uint32_t> a1;
    std::vector<uint16_t> k1;
    std::array<uint16_t, 3> nz1{};
    std::vector<uint8_t> padPixel;
    std::vector<int32_t> acc;

    TestScratch(size_t maxRows, size_t width, size_t ic, size_t oc) {
        const size_t k4Stride = ic / 4 + 1;
        const size_t groupsPerRow = width / SparseI8mmStripParams::mr;
        const size_t tailPixels = width % SparseI8mmStripParams::mr;
        a4.resize(groupsPerRow * k4Stride * 16);
        k4.resize(groupsPerRow * k4Stride);
        nz4.resize(groupsPerRow);
        a1.resize(tailPixels * k4Stride);
        k1.resize(tailPixels * k4Stride);
        padPixel.assign(ic, 0);
        acc.resize(maxRows * width * oc);
    }

    SparseI8mmScratchBuffers buffers() {
        return {a4.data(), k4.data(), nz4.data(), a1.data(), k1.data(), nz1.data(), padPixel.data(), acc.data()};
    }
};

void packWeightsAndBorderCorr(const std::vector<int8_t>& weightsOhwi,
                              size_t ic,
                              size_t oc,
                              uint8_t inputZeroPoint,
                              std::vector<int8_t>& packedWeights,
                              std::vector<int32_t>& borderCorr) {
    const size_t k4PerTap = ic / 4;
    const size_t ocBlocks = oc / SparseI8mmStripParams::ocBlock;
    packedWeights.resize(9 * ocBlocks * k4PerTap * 64);
    int8_t* dst = packedWeights.data();
    for (size_t tap = 0; tap < 9; ++tap) {
        for (size_t ob = 0; ob < oc; ob += SparseI8mmStripParams::ocBlock) {
            for (size_t k4 = 0; k4 < k4PerTap; ++k4) {
                for (size_t g = 0; g < 4; ++g) {
                    const size_t oc0 = ob + g * 4;
                    for (size_t i = 0; i < 4; ++i) {
                        std::memcpy(dst + i * 4, weightsOhwi.data() + ((oc0 + i) * 9 + tap) * ic + k4 * 4, 4);
                    }
                    dst += 16;
                }
            }
        }
    }

    borderCorr.clear();
    if (inputZeroPoint == 0) {
        return;
    }

    std::array<std::vector<int32_t>, 9> tapSum;
    for (size_t tap = 0; tap < 9; ++tap) {
        tapSum[tap].assign(oc, 0);
    }
    for (size_t cOut = 0; cOut < oc; ++cOut) {
        for (size_t tap = 0; tap < 9; ++tap) {
            int32_t sum = 0;
            const int8_t* w = weightsOhwi.data() + (cOut * 9 + tap) * ic;
            for (size_t cIn = 0; cIn < ic; ++cIn) {
                sum += w[cIn];
            }
            tapSum[tap][cOut] = sum;
        }
    }

    borderCorr.assign(16 * oc, 0);
    for (size_t ym = 0; ym < 4; ++ym) {
        for (size_t xm = 0; xm < 4; ++xm) {
            int32_t* corr = borderCorr.data() + (ym * 4 + xm) * oc;
            for (size_t ky = 0; ky < 3; ++ky) {
                if (((ym & 1U) != 0 && ky == 0) || ((ym & 2U) != 0 && ky == 2)) {
                    continue;
                }
                for (size_t kx = 0; kx < 3; ++kx) {
                    if (((xm & 1U) != 0 && kx == 0) || ((xm & 2U) != 0 && kx == 2)) {
                        continue;
                    }
                    const size_t tap = ky * 3 + kx;
                    for (size_t cOut = 0; cOut < oc; ++cOut) {
                        corr[cOut] -= static_cast<int32_t>(inputZeroPoint) * tapSum[tap][cOut];
                    }
                }
            }
        }
    }
}

std::vector<uint8_t> makeSparseInput(size_t height, size_t width, size_t ic) {
    std::vector<uint8_t> src(height * width * ic, 0);
    for (size_t y = 0; y < height; ++y) {
        // Leave every 3rd row completely zero when height >= 3 to exercise empty-row skipping.
        if (height >= 3 && y % 3 == 1) {
            continue;
        }
        for (size_t x = 0; x < width; ++x) {
            for (size_t c = 0; c < ic; ++c) {
                // Leave alternating 4-channel blocks zero to exercise sparse k4 block skipping.
                if (((x / 4) + (c / 4)) % 2 == 0) {
                    continue;
                }
                src[(y * width + x) * ic + c] = static_cast<uint8_t>((y * 53 + x * 29 + c * 17 + 11) & 0xffU);
            }
        }
    }
    return src;
}

std::vector<int8_t> makeWeights(size_t oc, size_t ic) {
    constexpr size_t weightStride = 19;
    constexpr size_t weightOffset = 7;
    constexpr int weightMaxAbs = 15;
    constexpr size_t weightValueCount = 2 * weightMaxAbs + 1;
    std::vector<int8_t> weights(oc * 9 * ic);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] =
            static_cast<int8_t>(static_cast<int>((i * weightStride + weightOffset) % weightValueCount) - weightMaxAbs);
    }
    return weights;
}

int32_t refConvPixel(const std::vector<uint8_t>& src,
                     const std::vector<int8_t>& weights,
                     size_t height,
                     size_t width,
                     size_t ic,
                     uint8_t inputZeroPoint,
                     size_t y,
                     size_t x,
                     size_t cOut) {
    int32_t acc = 0;
    for (size_t ky = 0; ky < 3; ++ky) {
        const ptrdiff_t iy = static_cast<ptrdiff_t>(y + ky) - 1;
        if (iy < 0 || static_cast<size_t>(iy) >= height) {
            continue;
        }
        for (size_t kx = 0; kx < 3; ++kx) {
            const ptrdiff_t ix = static_cast<ptrdiff_t>(x + kx) - 1;
            if (ix < 0 || static_cast<size_t>(ix) >= width) {
                continue;
            }
            const size_t tap = ky * 3 + kx;
            const uint8_t* px = src.data() + (static_cast<size_t>(iy) * width + static_cast<size_t>(ix)) * ic;
            const int8_t* w = weights.data() + (cOut * 9 + tap) * ic;
            for (size_t cIn = 0; cIn < ic; ++cIn) {
                acc += (static_cast<int32_t>(px[cIn]) - static_cast<int32_t>(inputZeroPoint)) *
                       static_cast<int32_t>(w[cIn]);
            }
        }
    }
    return acc;
}

// Scalar equivalent of NEON vqdmulhq_s32 + vrshlq_s32 (negative right shift) + vqaddq_s32 + clamp.
uint8_t refRequantize(int32_t value,
                      int32_t multiplier,
                      int32_t negRightShift,
                      int32_t dstZeroPoint,
                      uint8_t clampMin,
                      uint8_t clampMax) {
    const int64_t doubled = 2LL * static_cast<int64_t>(value) * static_cast<int64_t>(multiplier);
    int32_t scaled = static_cast<int32_t>(doubled >> 32);
    const int32_t rightShift = -negRightShift;
    if (rightShift > 0) {
        scaled = static_cast<int32_t>((static_cast<int64_t>(scaled) + (int64_t{1} << (rightShift - 1))) >> rightShift);
    }
    const int64_t shifted = std::clamp<int64_t>(static_cast<int64_t>(scaled) + static_cast<int64_t>(dstZeroPoint),
                                                std::numeric_limits<int32_t>::min(),
                                                std::numeric_limits<int32_t>::max());
    return static_cast<uint8_t>(std::clamp<int64_t>(shifted, clampMin, clampMax));
}

bool requireSparseI8mmKernels(SparseI8mmKernels& kernels) {
    kernels = ov::Extensions::Cpu::XARCH::get_sparse_i8mm_kernels();
#if !defined(OV_CPU_WITH_ARM_I8MM)
    EXPECT_EQ(kernels.runStripU8, nullptr);
    EXPECT_EQ(kernels.runStripF32, nullptr);
    return false;
#else
    if (!ov::with_cpu_arm_i8mm()) {
        EXPECT_EQ(kernels.runStripU8, nullptr);
        EXPECT_EQ(kernels.runStripF32, nullptr);
        return false;
    }
    EXPECT_NE(kernels.runStripU8, nullptr);
    EXPECT_NE(kernels.runStripF32, nullptr);
    return kernels.runStripU8 != nullptr && kernels.runStripF32 != nullptr;
#endif
}

TEST(SparseI8mmKernelTest, MatchesReferenceU8AcrossTailsBordersBiasAndRelu) {
    SparseI8mmKernels kernels{};
    if (!requireSparseI8mmKernels(kernels)) {
        GTEST_SKIP() << "Arm I8MM kernel is unavailable on this host/build";
    }

    struct ShapeCase {
        size_t height;
        size_t width;
        size_t ic;
        size_t oc;
        size_t rowsPerStrip;
    };
    // Cover H=1/W=1 (all 16 border bitmasks), all width%4 tails {0,1,2,3}, multiple OC blocks, and multi-strip runs.
    const std::vector<ShapeCase> cases{
        {1, 1, 16, 16, 1},
        {1, 5, 16, 32, 1},
        {5, 1, 32, 16, 2},
        {5, 6, 32, 32, 2},
        {6, 7, 64, 32, 4},
        {4, 8, 16, 16, 2},
    };

    for (const auto& sc : cases) {
        const auto src = makeSparseInput(sc.height, sc.width, sc.ic);
        const auto weights = makeWeights(sc.oc, sc.ic);
        std::vector<int32_t> bias(sc.oc);
        std::vector<int32_t> mult(sc.oc);
        std::vector<int32_t> rsh(sc.oc);
        for (size_t c = 0; c < sc.oc; ++c) {
            bias[c] = static_cast<int32_t>((static_cast<int>(c) - 10) * 137);
            mult[c] = 0x40000000 + static_cast<int32_t>((c * 0x013579BD) & 0x3FFFFFFF);
            rsh[c] = -static_cast<int32_t>(4 + (c % 7));
        }

        for (const uint8_t zp : {uint8_t{0}, uint8_t{137}, uint8_t{255}}) {
            std::vector<int8_t> packedWeights;
            std::vector<int32_t> borderCorr;
            packWeightsAndBorderCorr(weights, sc.ic, sc.oc, zp, packedWeights, borderCorr);

            SparseI8mmStripParams params{};
            params.height = sc.height;
            params.width = sc.width;
            params.inputChannels = sc.ic;
            params.outputChannels = sc.oc;
            params.k4PerTap = sc.ic / 4;
            params.ocBlocks = sc.oc / SparseI8mmStripParams::ocBlock;
            params.groupsPerRow = sc.width / SparseI8mmStripParams::mr;
            params.tailPixels = sc.width % SparseI8mmStripParams::mr;
            params.inputZeroPoint = zp;
            params.packedWeights = packedWeights.data();
            params.borderCorr = borderCorr.empty() ? nullptr : borderCorr.data();

            TestScratch scratch(sc.rowsPerStrip, sc.width, sc.ic, sc.oc);
            const auto scratchBufs = scratch.buffers();

            for (const bool withBias : {false, true}) {
                for (const auto& [dstZp, clampMin] : {std::pair{0, uint8_t{0}}, std::pair{42, uint8_t{42}}}) {
                    const SparseI8mmU8Epilogue epilogue{withBias ? bias.data() : nullptr,
                                                        mult.data(),
                                                        rsh.data(),
                                                        dstZp,
                                                        clampMin,
                                                        255};
                    std::vector<uint8_t> got(sc.height * sc.width * sc.oc, 0);
                    for (size_t yStart = 0; yStart < sc.height; yStart += sc.rowsPerStrip) {
                        const size_t yEnd = std::min(sc.height, yStart + sc.rowsPerStrip);
                        kernels.runStripU8(params, scratchBufs, epilogue, src.data(), got.data(), yStart, yEnd);
                    }

                    for (size_t y = 0; y < sc.height; ++y) {
                        for (size_t x = 0; x < sc.width; ++x) {
                            for (size_t cOut = 0; cOut < sc.oc; ++cOut) {
                                int32_t acc = refConvPixel(src, weights, sc.height, sc.width, sc.ic, zp, y, x, cOut);
                                if (withBias) {
                                    acc += bias[cOut];
                                }
                                const uint8_t ref = refRequantize(acc, mult[cOut], rsh[cOut], dstZp, clampMin, 255);
                                ASSERT_EQ(got[(y * sc.width + x) * sc.oc + cOut], ref)
                                    << "H=" << sc.height << " W=" << sc.width << " IC=" << sc.ic << " OC=" << sc.oc
                                    << " zp=" << static_cast<int>(zp) << " bias=" << withBias << " dstZp=" << dstZp
                                    << " y=" << y << " x=" << x << " oc=" << cOut;
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(SparseI8mmKernelTest, MatchesReferenceF32BiasThenScaleAndMultiStrip) {
    SparseI8mmKernels kernels{};
    if (!requireSparseI8mmKernels(kernels)) {
        GTEST_SKIP() << "Arm I8MM kernel is unavailable on this host/build";
    }

    struct ShapeCase {
        size_t height;
        size_t width;
        size_t ic;
        size_t oc;
        size_t rowsPerStrip;
    };
    const std::vector<ShapeCase> cases{
        {1, 1, 16, 16, 1},
        {5, 7, 16, 32, 2},
        {6, 5, 32, 16, 4},
    };

    for (const auto& sc : cases) {
        const auto src = makeSparseInput(sc.height, sc.width, sc.ic);
        const auto weights = makeWeights(sc.oc, sc.ic);
        std::vector<float> bias(sc.oc);
        std::vector<float> scales(sc.oc);
        for (size_t c = 0; c < sc.oc; ++c) {
            bias[c] = -3.25F + 0.5F * static_cast<float>(c);
            scales[c] = 0.03125F * static_cast<float>(1 + (c % 5));
        }

        for (const uint8_t zp : {uint8_t{0}, uint8_t{137}}) {
            std::vector<int8_t> packedWeights;
            std::vector<int32_t> borderCorr;
            packWeightsAndBorderCorr(weights, sc.ic, sc.oc, zp, packedWeights, borderCorr);

            SparseI8mmStripParams params{};
            params.height = sc.height;
            params.width = sc.width;
            params.inputChannels = sc.ic;
            params.outputChannels = sc.oc;
            params.k4PerTap = sc.ic / 4;
            params.ocBlocks = sc.oc / SparseI8mmStripParams::ocBlock;
            params.groupsPerRow = sc.width / SparseI8mmStripParams::mr;
            params.tailPixels = sc.width % SparseI8mmStripParams::mr;
            params.inputZeroPoint = zp;
            params.packedWeights = packedWeights.data();
            params.borderCorr = borderCorr.empty() ? nullptr : borderCorr.data();

            TestScratch scratch(sc.rowsPerStrip, sc.width, sc.ic, sc.oc);
            const auto scratchBufs = scratch.buffers();

            for (const bool withBias : {false, true}) {
                for (const bool withScale : {false, true}) {
                    const SparseI8mmF32Epilogue epilogue{withBias ? bias.data() : nullptr,
                                                         withScale ? scales.data() : nullptr};
                    std::vector<float> got(sc.height * sc.width * sc.oc, 0.F);
                    for (size_t yStart = 0; yStart < sc.height; yStart += sc.rowsPerStrip) {
                        const size_t yEnd = std::min(sc.height, yStart + sc.rowsPerStrip);
                        kernels.runStripF32(params, scratchBufs, epilogue, src.data(), got.data(), yStart, yEnd);
                    }

                    for (size_t y = 0; y < sc.height; ++y) {
                        for (size_t x = 0; x < sc.width; ++x) {
                            for (size_t cOut = 0; cOut < sc.oc; ++cOut) {
                                const int32_t acc =
                                    refConvPixel(src, weights, sc.height, sc.width, sc.ic, zp, y, x, cOut);
                                float ref = static_cast<float>(acc);
                                // ARM bias-then-scale order.
                                if (withBias) {
                                    ref += bias[cOut];
                                }
                                if (withScale) {
                                    ref *= scales[cOut];
                                }
                                ASSERT_FLOAT_EQ(got[(y * sc.width + x) * sc.oc + cOut], ref)
                                    << "H=" << sc.height << " W=" << sc.width << " IC=" << sc.ic << " OC=" << sc.oc
                                    << " zp=" << static_cast<int>(zp) << " bias=" << withBias << " scale=" << withScale
                                    << " y=" << y << " x=" << x << " oc=" << cOut;
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace
