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
