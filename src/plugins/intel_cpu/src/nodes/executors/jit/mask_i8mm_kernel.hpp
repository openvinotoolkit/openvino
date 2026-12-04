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
    static constexpr size_t ocBlock = 16;
    static constexpr size_t maxRowsPerStrip = 11;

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
        // Tile-local scratch resized once per worker thread: 1-row packed sparse activations + strip S32 accumulators.
        std::vector<uint8_t> a4;
        std::vector<uint16_t> k4;
        std::vector<uint16_t> nz4;
        std::vector<uint32_t> a1;
        std::vector<uint16_t> k1;
        std::array<uint16_t, 3> nz1{};
        std::vector<uint8_t> padPixel;
        std::vector<int32_t> acc;

        void ensureCapacity(size_t ic, size_t oc, size_t w, size_t nRows);
    };

    MaskI8mmKernel(size_t ic, size_t oc, size_t h, size_t w, uint8_t inputZeroPoint, Requantization rq);

    void packWeights(const int8_t* weights);

    [[nodiscard]] size_t inputChannels() const {
        return m_ic;
    }
    [[nodiscard]] size_t outputChannels() const {
        return m_oc;
    }
    [[nodiscard]] size_t height() const {
        return m_h;
    }
    [[nodiscard]] size_t width() const {
        return m_w;
    }
    [[nodiscard]] size_t stripsPerRoi() const {
        return (m_h + maxRowsPerStrip - 1) / maxRowsPerStrip;
    }

    // Must only be called on hosts supporting ArmISA::I8MM.
    void runStrip(const uint8_t* srcRoi,
                  const int32_t* bias,
                  uint8_t* dstRoi,
                  size_t yStart,
                  size_t yEnd,
                  StripScratch& scratch,
                  PhaseTimings* timings = nullptr) const;

private:
    size_t m_ic;
    size_t m_oc;
    size_t m_h;
    size_t m_w;
    size_t m_k4PerTap;
    size_t m_ocBlocks;
    size_t m_groupsPerRow;
    size_t m_tailPixels;
    uint8_t m_inputZeroPoint;
    Requantization m_rq;
    // 16 border/corner bitmasks (yTop|yBot|xLeft|xRight) handle any H >= 1, W >= 1 including 1x1.
    std::array<std::vector<int32_t>, 16> m_borderCorr;
    // Prepacked constant weights: [9 taps][OC/16][K/4][64 bytes].
    std::vector<int8_t> m_packedWeights;
};

}  // namespace ov::intel_cpu::aarch64
