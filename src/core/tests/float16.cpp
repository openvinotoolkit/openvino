// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/type/float16.hpp"

#include <gtest/gtest.h>

#include <climits>
#include <cstdint>
#include <cstring>
#include <random>
#include <tuple>

#include "common_test_utils/float_util.hpp"
#include "openvino/core/type/float_util.hpp"

namespace ov::test {

TEST(float16, conversions) {
    float16 f16;
    const char* source_string;
    std::string f16_string;

    // 1.f
    source_string = "0  01111  00 0000 0000";
    f16 = ov::test::utils::bits_to_float16(source_string);
    EXPECT_EQ(f16, float16(1.0));
    f16_string = ov::test::utils::float16_to_bits(f16);
    EXPECT_STREQ(source_string, f16_string.c_str());
    EXPECT_EQ(static_cast<float>(f16), 1.0);

    // -1.f
    source_string = "1  01111  00 0000 0000";
    f16 = ov::test::utils::bits_to_float16(source_string);
    EXPECT_EQ(f16, float16(-1.0));
    f16_string = ov::test::utils::float16_to_bits(f16);
    EXPECT_STREQ(source_string, f16_string.c_str());
    EXPECT_EQ(static_cast<float>(f16), -1.0);

    // 0.f
    source_string = "0  00000  00 0000 0000";
    f16 = ov::test::utils::bits_to_float16(source_string);
    EXPECT_EQ(f16, float16(0.0));
    f16_string = ov::test::utils::float16_to_bits(f16);
    EXPECT_STREQ(source_string, f16_string.c_str());
    EXPECT_EQ(static_cast<float>(f16), 0.0);

    // 1.5f
    source_string = "0  01111  10 0000 0000";
    f16 = ov::test::utils::bits_to_float16(source_string);
    EXPECT_EQ(f16, float16(1.5));
    f16_string = ov::test::utils::float16_to_bits(f16);
    EXPECT_STREQ(source_string, f16_string.c_str());
    EXPECT_EQ(static_cast<float>(f16), 1.5);
}

TEST(float16, assigns) {
    float16 f16;
    f16 = 2.0;
    EXPECT_EQ(f16, float16(2.0));

    std::vector<float> f32vec{1.0, 2.0, 4.0};
    std::vector<float16> f16vec;
    std::copy(f32vec.begin(), f32vec.end(), std::back_inserter(f16vec));
    for (size_t i = 0; i < f32vec.size(); ++i) {
        EXPECT_EQ(f32vec.at(i), f16vec.at(i));
    }

    float f32arr[] = {1.0, 2.0, 4.0};
    float16 f16arr[sizeof(f32arr)];
    for (size_t i = 0; i < sizeof(f32arr) / sizeof(f32arr[0]); ++i) {
        f16arr[i] = f32arr[i];
        EXPECT_EQ(f32arr[i], f16arr[i]);
    }
}

TEST(float16, values) {
    EXPECT_EQ(static_cast<float16>(ov::test::utils::FloatUnion(0, 112 - 8, (1 << 21) + 0).f).to_bits(),
              float16(0, 0, 2).to_bits());
    EXPECT_EQ(static_cast<float16>(ov::test::utils::FloatUnion(0, 112 - 8, (1 << 21) + 1).f).to_bits(),
              float16(0, 0, 3).to_bits());
    EXPECT_EQ(static_cast<float16>(1.0 / (256.0 * 65536.0)).to_bits(), float16(0, 0, 1).to_bits());
    EXPECT_EQ(static_cast<float16>(1.5 / (256.0 * 65536.0)).to_bits(), float16(0, 0, 2).to_bits());
    EXPECT_EQ(static_cast<float16>(1.25 / (256.0 * 65536.0)).to_bits(), float16(0, 0, 1).to_bits());
    EXPECT_EQ(static_cast<float16>(1.0 / (128.0 * 65536.0)).to_bits(), float16(0, 0, 2).to_bits());
    EXPECT_EQ(static_cast<float16>(1.5 / (128.0 * 65536.0)).to_bits(), float16(0, 0, 3).to_bits());
    EXPECT_EQ(static_cast<float16>(1.25 / (128.0 * 65536.0)).to_bits(), float16(0, 0, 2).to_bits());
    EXPECT_EQ(static_cast<float16>(std::numeric_limits<float>::infinity()).to_bits(), float16(0, 0x1F, 0).to_bits());
    EXPECT_EQ(static_cast<float16>(-std::numeric_limits<float>::infinity()).to_bits(), float16(1, 0x1F, 0).to_bits());
    EXPECT_TRUE(std::isnan(static_cast<float16>(std::numeric_limits<float>::quiet_NaN())));
    EXPECT_TRUE(std::isnan(static_cast<float16>(std::numeric_limits<float>::signaling_NaN())));
    EXPECT_EQ(static_cast<float16>(2.73786e-05).to_bits(), 459);
    EXPECT_EQ(static_cast<float16>(3.87722e-05).to_bits(), 650);
    EXPECT_EQ(static_cast<float16>(-0.0223043).to_bits(), 42422);
    EXPECT_EQ(static_cast<float16>(5.10779e-05).to_bits(), 857);
    EXPECT_EQ(static_cast<float16>(-5.10779e-05).to_bits(), 0x8359);
    EXPECT_EQ(static_cast<float16>(-2.553895e-05).to_bits(), 0x81ac);
    EXPECT_EQ(static_cast<float16>(-0.0001021558).to_bits(), 0x86b2);
    EXPECT_EQ(static_cast<float16>(5.960464477539063e-08).to_bits(), 0x01);
    EXPECT_EQ(static_cast<float16>(8.940696716308594e-08).to_bits(), 0x02);
    EXPECT_EQ(static_cast<float16>(65536.0).to_bits(), 0x7c00);
    EXPECT_EQ(static_cast<float16>(65519.0).to_bits(), 0x7bff);
    EXPECT_EQ(static_cast<float16>(65520.0).to_bits(), 0x7c00);
}

TEST(float16, f32_subnormal_rounding) {
    // values just below a power of two in f16 subnormal range, carry of the mantissa rounding must not be lost
    EXPECT_EQ(float16(ov::util::u32_bits_to_f32(0x337FFFFF)).to_bits(), 0x0001);
    EXPECT_EQ(float16(ov::util::u32_bits_to_f32(0x33FFFFFF)).to_bits(), 0x0002);
    EXPECT_EQ(float16(ov::util::u32_bits_to_f32(0x377FFFFF)).to_bits(), 0x0100);
    // rounded up from the largest subnormal to the smallest normal
    EXPECT_EQ(float16(ov::util::u32_bits_to_f32(0x387FFFFF)).to_bits(), 0x0400);
}

TEST(float16, to_string) {
    const float16 f16{1.5f};
    EXPECT_EQ(std::to_string(f16), std::to_string(1.5f));
}

TEST(float16, size) {
    const float16 f16{10.12f};
    EXPECT_EQ(sizeof(f16), 2);
}

// Convert an IEEE-754 binary32 (float) bit pattern to the raw 16-bit ov::float16 representation.
static uint16_t float16_bits_from_float32_bits(uint32_t bitpattern) {
    float f;
    std::memcpy(&f, &bitpattern, sizeof(float));
    return static_cast<float16>(f).to_bits();
}

class Float16SubnormalRoundingTest : public ::testing::TestWithParam<std::tuple<uint32_t, uint16_t>> {};

TEST_P(Float16SubnormalRoundingTest, converts_bitpattern) {
    const auto [input, expected] = GetParam();
    EXPECT_EQ(float16_bits_from_float32_bits(input), expected) << std::hex << input;
}

INSTANTIATE_TEST_SUITE_P(Float16SubnormalRounding,
                         Float16SubnormalRoundingTest,
                         ::testing::Values(std::tuple<uint32_t, uint16_t>{0x337FFFFF, 0x0001},
                                           // Immediately below the midpoint between 0x0001 and 0x0002.
                                           std::tuple<uint32_t, uint16_t>{0x33BFFFFF, 0x0001},
                                           std::tuple<uint32_t, uint16_t>{0x33C00000, 0x0002},
                                           std::tuple<uint32_t, uint16_t>{0x377FFFFF, 0x0100},
                                           std::tuple<uint32_t, uint16_t>{0xB37FFFFF, 0x8001},
                                           // Immediately below the negative midpoint between 0x8001 and 0x8002.
                                           std::tuple<uint32_t, uint16_t>{0xB3BFFFFF, 0x8001},
                                           std::tuple<uint32_t, uint16_t>{0xB3C00000, 0x8002},
                                           std::tuple<uint32_t, uint16_t>{0xB77FFFFF, 0x8100},
                                           std::tuple<uint32_t, uint16_t>{0x00000000, 0x0000},
                                           std::tuple<uint32_t, uint16_t>{0x80000000, 0x8000},
                                           std::tuple<uint32_t, uint16_t>{0x00800000, 0x0000},
                                           std::tuple<uint32_t, uint16_t>{0x00400000, 0x0000},
                                           std::tuple<uint32_t, uint16_t>{0x007FFFFF, 0x0000},
                                           std::tuple<uint32_t, uint16_t>{0x00010000, 0x0000},
                                           std::tuple<uint32_t, uint16_t>{0x33800000, 0x0001},
                                           std::tuple<uint32_t, uint16_t>{0x387FC000, 0x03FF},
                                           std::tuple<uint32_t, uint16_t>{0x387FE000, 0x0400},
                                           std::tuple<uint32_t, uint16_t>{0x387FFFFF, 0x0400},
                                           std::tuple<uint32_t, uint16_t>{0x38800000, 0x0400}));
}  // namespace ov::test
