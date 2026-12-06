// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ov::intel_cpu::aarch64 {

// Native ARM64 FEAT_I8MM (SUDOT) sparse-capable Mr=4, Nr=16 3x3 stride-1 pad-1 INT8 convolution kernel.
// Prepacks constant OHWI weights once into [9 taps][OC/16][IC/4][64B], skips exact-zero 4-pixel x 4-channel
// activation blocks via branchless iy-outer packing (bit-exact for all inputZeroPoint in [0, 255]), and runs
// direct S32 accumulation with integrated ACL-compatible per-channel U8 requantization.
class SparseI8mmKernel {
public:
    static constexpr size_t ocBlock = 16;
    static constexpr size_t mr = 4;

    static bool isCompiled();

    enum class DstMode : uint8_t { U8, F32 };

    struct Requantization {
        std::vector<int32_t> multiplier;
        std::vector<int32_t> rightShift;
        int32_t zeroPoint = 0;
        uint8_t min = 0;
        uint8_t max = 255;
    };

    struct PhaseTimings {
        double packMs = 0.0;
        double computeMs = 0.0;
        double epilogueMs = 0.0;
        size_t totalK4Steps = 0;
        size_t nonzeroK4Steps = 0;
    };

    struct StripScratch {
        std::vector<uint8_t> a4;
        std::vector<uint16_t> k4;
        std::vector<uint16_t> nz4;
        std::vector<uint32_t> a1;
        std::vector<uint16_t> k1;
        std::array<uint16_t, 3> nz1{};
        std::vector<uint8_t> padPixel;
        std::vector<int32_t> acc;

        void ensureCapacity(size_t rowsPerStrip, size_t width, size_t inputChannels, size_t outputChannels);
    };

    SparseI8mmKernel(size_t batch,
                     size_t height,
                     size_t width,
                     size_t inputChannels,
                     size_t outputChannels,
                     uint8_t inputZeroPoint,
                     Requantization rq);

    SparseI8mmKernel(size_t batch,
                     size_t height,
                     size_t width,
                     size_t inputChannels,
                     size_t outputChannels,
                     uint8_t inputZeroPoint,
                     std::vector<float> dqScales);

    void packWeights(const int8_t* weightsOhwi);

    // Must only be called on hosts supporting ArmISA::I8MM.
    void runStrip(const uint8_t* srcRoi,
                  const int32_t* bias,
                  uint8_t* dstRoi,
                  size_t yStart,
                  size_t yEnd,
                  StripScratch& scratch,
                  PhaseTimings* timings = nullptr) const;

    // FP32 output mode: accumulates u8 x i8 -> s32 with border/zero-point correction, then applies optional
    // bias and dqScales -> f32. Must only be called on hosts supporting ArmISA::I8MM.
    void runStripF32(const uint8_t* srcRoi,
                     const float* bias,
                     float* dstRoi,
                     size_t yStart,
                     size_t yEnd,
                     StripScratch& scratch,
                     PhaseTimings* timings = nullptr) const;

    [[nodiscard]] DstMode dstMode() const {
        return m_dstMode;
    }

    [[nodiscard]] size_t height() const {
        return m_height;
    }
    [[nodiscard]] size_t width() const {
        return m_width;
    }
    [[nodiscard]] size_t inputChannels() const {
        return m_inputChannels;
    }
    [[nodiscard]] size_t outputChannels() const {
        return m_outputChannels;
    }
    [[nodiscard]] size_t rowsPerStrip() const {
        return m_rowsPerStrip;
    }
    [[nodiscard]] size_t stripsPerImage() const {
        return (m_height + m_rowsPerStrip - 1) / m_rowsPerStrip;
    }

private:
    void accumulateStrip(const uint8_t* srcRoi,
                         size_t yStart,
                         size_t yEnd,
                         StripScratch& scratch,
                         PhaseTimings* timings) const;

    DstMode m_dstMode;
    size_t m_height;
    size_t m_width;
    size_t m_inputChannels;
    size_t m_outputChannels;
    size_t m_k4PerTap;
    size_t m_ocBlocks;
    size_t m_groupsPerRow;
    size_t m_tailPixels;
    size_t m_rowsPerStrip;
    uint8_t m_inputZeroPoint;
    Requantization m_rq;
    std::vector<float> m_dqScales;
    // Precomputed -zp * sum(valid_tap_weights) for all 16 (yMask, xMask) border classes (handles H==1/W==1 too).
    std::array<std::vector<int32_t>, 16> m_borderCorr;
    // Prepacked constant weights: [9 taps][OC/16][IC/4][64 bytes].
    std::vector<int8_t> m_packedWeights;
};

}  // namespace ov::intel_cpu::aarch64
