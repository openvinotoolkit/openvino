// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>

namespace ov::intel_cpu::aarch64 {

// Native ARM64 FEAT_I8MM (SUDOT) sparse-capable Mr=4, Nr=16 3x3 stride-1 pad-1 INT8 convolution kernel.
// Prepacked weights are laid out as [9 taps][OC/16][IC/4][64B]; skips exact-zero 4-pixel x 4-channel
// activation blocks via branchless iy-outer packing (bit-exact for all inputZeroPoint in [0, 255]) and runs
// direct S32 accumulation with integrated ACL-compatible U8 requantization or FP32 dequantization.
// Preconditions: inputChannels % 16 == 0, outputChannels % 16 == 0, and k4PerTap == inputChannels / 4 <= UINT16_MAX.
struct SparseI8mmStripParams {
    static constexpr size_t ocBlock = 16;
    static constexpr size_t mr = 4;

    size_t height = 0;
    size_t width = 0;
    size_t inputChannels = 0;
    size_t outputChannels = 0;
    size_t k4PerTap = 0;
    size_t ocBlocks = 0;
    size_t groupsPerRow = 0;
    size_t tailPixels = 0;
    uint8_t inputZeroPoint = 0;
    const int8_t* packedWeights = nullptr;
    // Flat [16][outputChannels] table of -zp * sum(valid_tap_weights) for all 16 (yMask, xMask) border classes.
    const int32_t* borderCorr = nullptr;
};

struct SparseI8mmScratchBuffers {
    uint8_t* a4 = nullptr;
    uint16_t* k4 = nullptr;
    uint16_t* nz4 = nullptr;
    uint32_t* a1 = nullptr;
    uint16_t* k1 = nullptr;
    uint16_t* nz1 = nullptr;
    const uint8_t* padPixel = nullptr;
    int32_t* acc = nullptr;
};

struct SparseI8mmU8Epilogue {
    const int32_t* bias = nullptr;
    const int32_t* multiplier = nullptr;
    const int32_t* rightShift = nullptr;
    int32_t zeroPoint = 0;
    uint8_t clampMin = 0;
    uint8_t clampMax = 255;
};

struct SparseI8mmF32Epilogue {
    const float* bias = nullptr;
    const float* dqScales = nullptr;
};

using SparseI8mmRunStripU8Fn = void (*)(const SparseI8mmStripParams& params,
                                        const SparseI8mmScratchBuffers& scratch,
                                        const SparseI8mmU8Epilogue& epilogue,
                                        const uint8_t* srcRoi,
                                        uint8_t* dstRoi,
                                        size_t yStart,
                                        size_t yEnd);

using SparseI8mmRunStripF32Fn = void (*)(const SparseI8mmStripParams& params,
                                         const SparseI8mmScratchBuffers& scratch,
                                         const SparseI8mmF32Epilogue& epilogue,
                                         const uint8_t* srcRoi,
                                         float* dstRoi,
                                         size_t yStart,
                                         size_t yEnd);

struct SparseI8mmKernels {
    SparseI8mmRunStripU8Fn runStripU8 = nullptr;
    SparseI8mmRunStripF32Fn runStripF32 = nullptr;
};

}  // namespace ov::intel_cpu::aarch64

namespace ov::Extensions::Cpu::XARCH {

// Cross-compiled runtime dispatcher entry point (ARM_I8MM / ANY).
ov::intel_cpu::aarch64::SparseI8mmKernels get_sparse_i8mm_kernels();

}  // namespace ov::Extensions::Cpu::XARCH
