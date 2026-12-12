// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/kernels/aarch64/jit_sdot_convolution.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "openvino/runtime/system_conf.hpp"

namespace {

TEST(Oc1DotKernelTest, AppliesBiasBeforeDequantizationScale) {
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    constexpr size_t channels = 4;
    constexpr size_t width = 6;
    const std::array<int8_t, channels> pixel{-4, 3, 5, -2};
    std::vector<int8_t> row(width * channels);
    for (size_t x = 0; x < width; ++x) {
        std::copy(pixel.begin(), pixel.end(), row.data() + x * channels);
    }
    std::array<int8_t, 9 * channels> weights{};
    weights.fill(1);
    constexpr float bias = 7.F;
    constexpr float scale = 0.125F;

    for (const bool useI8mm : {false, true}) {
        if (useI8mm && !ov::with_cpu_arm_i8mm()) {
            continue;
        }
        ov::intel_cpu::aarch64::Oc1DotKernel kernel(channels, false, useI8mm);
        std::array<float, 4> output{};
        kernel(row.data(), row.data(), row.data(), weights.data(), output.data(), 1, 0, scale, bias);
        for (float v : output) {
            EXPECT_FLOAT_EQ(v, 3.125F);
        }
    }
}

TEST(Oc1DotKernelTest, MatchesReferenceSignedAndUnsignedBothISAs) {
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    for (const size_t channels : {4U, 8U, 12U, 20U, 28U, 32U, 64U, 128U}) {
        for (const bool unsignedInput : {false, true}) {
            for (const bool useI8mm : {false, true}) {
                if (useI8mm && !ov::with_cpu_arm_i8mm()) {
                    continue;
                }
                constexpr size_t count4 = 3;
                constexpr size_t inW = count4 * 4 + 2;
                std::vector<int8_t> r0(inW * channels), r1(inW * channels), r2(inW * channels);
                std::vector<int8_t> weights(9 * channels);
                for (size_t i = 0; i < r0.size(); ++i) {
                    r0[i] = static_cast<int8_t>((i * 17 + 3) & 0xff);
                    r1[i] = static_cast<int8_t>((i * 31 + 11) & 0xff);
                    r2[i] = static_cast<int8_t>((i * 47 + 29) & 0xff);
                }
                constexpr size_t weightStride = 13;
                constexpr size_t weightOffset = 5;
                constexpr int weightMaxAbs = 12;
                constexpr size_t weightValueCount = 2 * weightMaxAbs + 1;
                for (size_t i = 0; i < weights.size(); ++i) {
                    weights[i] = static_cast<int8_t>(
                        static_cast<int>((i * weightStride + weightOffset) % weightValueCount) - weightMaxAbs);
                }
                const int32_t zp = unsignedInput ? 137 : 0;
                const int32_t factor = unsignedInput ? (useI8mm ? -zp : (128 - zp)) : 0;
                // Test both all-rows-valid and top-row-nullptr (vertical padding).
                for (const bool dropTop : {false, true}) {
                    int32_t wSum = 0;
                    for (size_t ky = dropTop ? 1 : 0; ky < 3; ++ky) {
                        for (size_t i = 0; i < 3 * channels; ++i) {
                            wSum += weights[ky * 3 * channels + i];
                        }
                    }
                    const int32_t corr = factor * wSum;
                    constexpr float scale = 0.0625F;
                    constexpr float bias = -3.5F;
                    ov::intel_cpu::aarch64::Oc1DotKernel kernel(channels, unsignedInput, useI8mm);
                    std::vector<float> got(count4 * 4, 0.F);
                    kernel(dropTop ? nullptr : r0.data(),
                           r1.data(),
                           r2.data(),
                           weights.data(),
                           got.data(),
                           count4,
                           corr,
                           scale,
                           bias);
                    const std::array<const int8_t*, 3> rows{dropTop ? nullptr : r0.data(), r1.data(), r2.data()};
                    for (size_t x = 0; x < count4 * 4; ++x) {
                        int32_t acc = 0;
                        for (size_t ky = 0; ky < 3; ++ky) {
                            if (!rows[ky]) {
                                continue;
                            }
                            for (size_t kx = 0; kx < 3; ++kx) {
                                for (size_t c = 0; c < channels; ++c) {
                                    const int8_t raw = rows[ky][(x + kx) * channels + c];
                                    const int32_t a = unsignedInput
                                                          ? (static_cast<int32_t>(static_cast<uint8_t>(raw)) - zp)
                                                          : static_cast<int32_t>(raw);
                                    acc += a * static_cast<int32_t>(weights[(ky * 3 + kx) * channels + c]);
                                }
                            }
                        }
                        const float ref = (static_cast<float>(acc) + bias) * scale;
                        ASSERT_FLOAT_EQ(got[x], ref) << "ch=" << channels << " u8=" << unsignedInput
                                                     << " i8mm=" << useI8mm << " dropTop=" << dropTop << " x=" << x;
                    }
                }
            }
        }
    }
}

TEST(U8Oc16DotKernelTest, MatchesReferenceNspcAndNcspBothISAs) {
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    using K = ov::intel_cpu::aarch64::U8Oc16DotKernel;
    constexpr size_t count4 = 3;
    constexpr size_t inW = count4 * 4 + 4;  // >= count4*4 + 2 (NSPC) and + 4 (NCSP 8B load)
    std::vector<uint8_t> nspcRows(3 * inW * 3);
    std::vector<uint8_t> ncspRows(9 * inW);
    for (size_t ky = 0; ky < 3; ++ky) {
        for (size_t x = 0; x < inW; ++x) {
            for (size_t c = 0; c < 3; ++c) {
                const uint8_t v = static_cast<uint8_t>((ky * 73 + x * 19 + c * 41 + 7) & 0xff);
                nspcRows[(ky * inW + x) * 3 + c] = v;
                ncspRows[(ky * 3 + c) * inW + x] = v;
            }
        }
    }
    for (const size_t totalOc : {16U, 32U, 64U}) {
        const size_t ocBlocks = totalOc / K::outputChannels;
        constexpr size_t weightStride = 23;
        constexpr size_t weightOffset = 11;
        constexpr int weightMaxAbs = 15;
        constexpr size_t weightValueCount = 2 * weightMaxAbs + 1;
        std::vector<int8_t> weights(totalOc * K::filterElements);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<int8_t>(static_cast<int>((i * weightStride + weightOffset) % weightValueCount) -
                                             weightMaxAbs);
        }

        std::vector<float> ref(count4 * 4 * totalOc, 0.F);
        for (size_t x = 0; x < count4 * 4; ++x) {
            for (size_t oc = 0; oc < totalOc; ++oc) {
                int32_t acc = 0;
                for (size_t ky = 0; ky < 3; ++ky) {
                    for (size_t kx = 0; kx < 3; ++kx) {
                        for (size_t c = 0; c < 3; ++c) {
                            const uint8_t a = nspcRows[(ky * inW + x + kx) * 3 + c];
                            const int8_t w = weights[((oc * 3 + ky) * 3 + kx) * 3 + c];
                            acc += static_cast<int32_t>(a) * static_cast<int32_t>(w);
                        }
                    }
                }
                ref[x * totalOc + oc] = static_cast<float>(acc);
            }
        }

        for (const auto layout : {K::InputLayout::Nspc, K::InputLayout::Ncsp}) {
            std::vector<std::array<int8_t, K::packedWeightBytes>> packed(ocBlocks);
            std::vector<std::array<int32_t, K::outputChannels>> corr(ocBlocks);
            for (size_t ob = 0; ob < ocBlocks; ++ob) {
                K::packWeights(weights.data() + ob * K::outputChannels * K::filterElements,
                               layout,
                               packed[ob],
                               corr[ob]);
            }

            for (const bool useI8mm : {false, true}) {
                if (useI8mm && !ov::with_cpu_arm_i8mm()) {
                    continue;
                }
                K kernel(useI8mm, layout);
                std::vector<float> got(count4 * 4 * totalOc, 0.F);
                const size_t strideBytes = totalOc * sizeof(float);
                for (size_t ob = 0; ob < ocBlocks; ++ob) {
                    if (layout == K::InputLayout::Nspc) {
                        kernel.runNspc(nspcRows.data(),
                                       nspcRows.data() + inW * 3,
                                       nspcRows.data() + 2 * inW * 3,
                                       packed[ob].data(),
                                       got.data() + ob * K::outputChannels,
                                       count4,
                                       corr[ob].data(),
                                       strideBytes);
                    } else {
                        std::array<const uint8_t*, 9> ptrs{};
                        for (size_t r = 0; r < 9; ++r) {
                            ptrs[r] = ncspRows.data() + r * inW;
                        }
                        kernel.runNcsp(ptrs.data(),
                                       packed[ob].data(),
                                       got.data() + ob * K::outputChannels,
                                       count4,
                                       corr[ob].data(),
                                       strideBytes);
                    }
                }
                for (size_t i = 0; i < ref.size(); ++i) {
                    ASSERT_FLOAT_EQ(got[i], ref[i]) << "oc=" << totalOc << " layout=" << static_cast<int>(layout)
                                                    << " i8mm=" << useI8mm << " idx=" << i;
                }
            }
        }
    }
}

}  // namespace
