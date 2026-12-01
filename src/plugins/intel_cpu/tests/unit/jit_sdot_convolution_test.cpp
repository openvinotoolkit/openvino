// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/kernels/aarch64/jit_sdot_convolution.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

#include "gtest/gtest.h"
#include "openvino/runtime/system_conf.hpp"

namespace {

TEST(Oc1DotKernelTest, AppliesBiasBeforeDequantizationScale) {
    if (!ov::with_cpu_arm_dotprod()) {
        GTEST_SKIP() << "Arm DotProd is required";
    }

    constexpr size_t channels = 4;
    constexpr size_t taps = 9;
    const std::array<int8_t, channels> pixel{-4, 3, 5, -2};
    std::array<const int8_t*, taps> input{};
    input.fill(pixel.data());
    std::array<int8_t, taps * channels> weights{};
    weights.fill(1);
    constexpr float bias = 7.F;
    constexpr float scale = 0.125F;

    ov::intel_cpu::aarch64::Oc1DotKernel kernel(channels, false);
    float output = 0.F;
    kernel(input.data(), weights.data(), &output, 1, 0, scale, bias);
    EXPECT_FLOAT_EQ(output, 3.125F);
}

}  // namespace
