// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <xbyak_aarch64/xbyak_aarch64.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace ov::intel_cpu::aarch64 {

class U8Oc16DotKernel : public Xbyak_aarch64::CodeGenerator {
public:
    enum class InputLayout : uint8_t { Nspc, Ncsp };

    static constexpr size_t inputChannels = 3;
    static constexpr size_t outputChannels = 16;
    static constexpr size_t filterElements = 27;
    static constexpr size_t kSteps = 7;
    static constexpr size_t packedWeightBytes = kSteps * outputChannels * 4;
    static constexpr size_t mr = 4;

    explicit U8Oc16DotKernel(bool useI8mm, InputLayout inputLayout = InputLayout::Nspc);

    // Pack OHWI weights [OC=16, KH=3, KW=3, IC=3] into [kSteps=7][OC=16][4].
    // For DotProd, corrections receives 128 * sum(weights[oc]) per output channel.
    static void packWeights(const int8_t* weightsOhwi,
                            InputLayout inputLayout,
                            std::array<int8_t, packedWeightBytes>& packedWeights,
                            std::array<int32_t, outputChannels>& corrections);

    // NSPC direct-row kernel: processes count4 * 4 consecutive output pixels for a 16-OC block.
    // row0/row1/row2 point to input pixel (x - 1) on each of the 3 source rows (18 bytes readable per group).
    void runNspc(const uint8_t* row0,
                 const uint8_t* row1,
                 const uint8_t* row2,
                 const int8_t* packedWeights,
                 float* dst,
                 size_t count4,
                 const int32_t* correction,
                 size_t dstPixelStrideBytes = outputChannels * sizeof(float)) const;

    // NCSP (planar RGB) direct-row kernel: processes count4 * 4 consecutive output pixels for a 16-OC block.
    // rows9 points to 9 row pointers {r0, g0, b0, r1, g1, b1, r2, g2, b2} at pixel (x - 1) (8 bytes readable per
    // group).
    void runNcsp(const uint8_t* const* rows9,
                 const int8_t* packedWeights,
                 float* dst,
                 size_t count4,
                 const int32_t* correction,
                 size_t dstPixelStrideBytes = outputChannels * sizeof(float)) const;

    [[nodiscard]] bool usesI8mm() const {
        return m_useI8mm;
    }

    [[nodiscard]] InputLayout inputLayout() const {
        return m_inputLayout;
    }

private:
    bool m_useI8mm;
    InputLayout m_inputLayout;
};

class Oc1DotKernel : public Xbyak_aarch64::CodeGenerator {
public:
    static constexpr size_t mr = 4;

    Oc1DotKernel(size_t channels, bool unsignedInput, bool useI8mm);

    // Processes count4 * 4 consecutive output pixels directly from 3 NHWC input rows.
    // Any row pointer may be nullptr when that vertical tap lies in padding; caller adjusts correction accordingly.
    void operator()(const int8_t* row0,
                    const int8_t* row1,
                    const int8_t* row2,
                    const int8_t* weights,
                    float* dst,
                    size_t count4,
                    int32_t correction,
                    float scale,
                    float bias) const;

    [[nodiscard]] bool usesI8mm() const {
        return m_useI8mm;
    }

private:
    bool m_useI8mm;
};

}  // namespace ov::intel_cpu::aarch64
