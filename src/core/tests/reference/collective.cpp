// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <vector>

#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/reference/collective_all_reduce.hpp"

namespace ov::test {
namespace {

using reference::collective_all_reduce_sum;

TEST(CollectiveAllReduceReferenceTest, AddsInRankOrder) {
    // In another order the second sum would be 1.
    const std::vector<float> first{1.0f, 1e8f}, second{2.0f, 1.0f}, third{3.0f, -1e8f};
    std::vector<float> out(2);
    collective_all_reduce_sum<float>({first.data(), second.data(), third.data()}, out.data(), out.size());
    EXPECT_EQ(out, (std::vector<float>{6.0f, 0.0f}));
}

TEST(CollectiveAllReduceReferenceTest, AddsHalfPrecisionInF32) {
    // In f16, 2048 + 1 rounds back to 2048, and so would the sum; in f32 it is 2050, which f16 holds.
    const std::vector<float16> first{float16(2048.0f), float16(1.0f)}, ones{float16(1.0f), float16(1.0f)};
    std::vector<float16> out(2);
    collective_all_reduce_sum<float16>({first.data(), ones.data(), ones.data()}, out.data(), out.size());
    EXPECT_EQ(out, (std::vector<float16>{float16(2050.0f), float16(3.0f)}));
}

TEST(CollectiveAllReduceReferenceTest, AddsBfloat16InF32) {
    // In bf16, 256 + 1 rounds back to 256; in f32 the sum is 258, which bf16 holds.
    const std::vector<bfloat16> first{bfloat16(256.0f)}, one{bfloat16(1.0f)};
    std::vector<bfloat16> out(1);
    collective_all_reduce_sum<bfloat16>({first.data(), one.data(), one.data()}, out.data(), out.size());
    EXPECT_EQ(out, (std::vector<bfloat16>{bfloat16(258.0f)}));
}

}  // namespace
}  // namespace ov::test
