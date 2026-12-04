// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ov::intel_cpu::aarch64 {

class MaskI8mmKernel {
public:
    static constexpr size_t inputChannels = 2048;
    static constexpr size_t outputChannels = 256;
    static constexpr size_t spatial = 33;
    static constexpr size_t area = spatial * spatial;
    static constexpr size_t k4PerTap = inputChannels / 4;
    static constexpr size_t ocBlock = 16;
    static constexpr size_t ocBlocks = outputChannels / ocBlock;
    static constexpr size_t stripsPerRoi = 3;
    static constexpr size_t rowsPerStrip = spatial / stripsPerRoi;
    static constexpr size_t groupsPerRow = (spatial - 1) / 4;

    using Channels = std::array<int32_t, outputChannels>;

    struct Requantization {
        Channels multiplier{};
        Channels rightShift{};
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
        // Tile-local scratch (~446 KiB per worker): 1-row packed sparse activations + 11-row S32 accumulators.
        alignas(64) uint8_t a4[groupsPerRow][(k4PerTap + 1) * 16];
        alignas(64) uint16_t k4[groupsPerRow][k4PerTap + 1];
        uint16_t nz4[groupsPerRow]{};
        alignas(64) uint32_t a1[k4PerTap + 1];
        alignas(64) uint16_t k1[k4PerTap + 1];
        uint16_t nz1 = 0;
        alignas(64) uint8_t padPixel[inputChannels]{};
        alignas(64) int32_t acc[ocBlocks][rowsPerStrip][spatial][ocBlock];
    };

    MaskI8mmKernel(uint8_t inputZeroPoint, const Requantization& rq);

    void packWeights(const int8_t* weights);

    // Must only be called on hosts supporting ArmISA::I8MM.
    void runStrip(const uint8_t* srcRoi,
                  const int32_t* bias,
                  uint8_t* dstRoi,
                  size_t yStart,
                  size_t yEnd,
                  StripScratch& scratch,
                  PhaseTimings* timings = nullptr) const;

private:
    uint8_t m_inputZeroPoint;
    Requantization m_rq;
    std::array<Channels, 9> m_borderCorr{};
    // Prepacked constant weights: [9 taps][OC/16][K/4][64 bytes] = 4.5 MiB (32 KiB per tap x 16 OC).
    std::vector<int8_t> m_packedWeights;
};

}  // namespace ov::intel_cpu::aarch64
