// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "util.hpp"

namespace {

// The smallest positive normal f16 value (2^-14) and the largest subnormal one.
const float kF16MinNormal = ov::float16::from_bits(0x0400);
const float kF16MaxSubnormal = ov::float16::from_bits(0x03ff);
const float kF16MinSubnormal = ov::float16::from_bits(0x0001);

std::shared_ptr<ov::op::v0::Constant> make_constant(const ov::element::Type& type, const std::vector<float>& values) {
    return ov::op::v0::Constant::create(type, ov::Shape{values.size()}, values);
}

TEST(NpuwUtilHasF16Subnormal, NullConstant) {
    EXPECT_FALSE(ov::npuw::util::has_f16_subnormal(nullptr));
}

TEST(NpuwUtilHasF16Subnormal, F16Subnormal) {
    EXPECT_TRUE(ov::npuw::util::has_f16_subnormal(make_constant(ov::element::f16, {0.5f, kF16MaxSubnormal})));
    EXPECT_TRUE(ov::npuw::util::has_f16_subnormal(make_constant(ov::element::f16, {kF16MinSubnormal})));
    EXPECT_TRUE(ov::npuw::util::has_f16_subnormal(make_constant(ov::element::f16, {-kF16MaxSubnormal})));
}

TEST(NpuwUtilHasF16Subnormal, F16Normal) {
    EXPECT_FALSE(ov::npuw::util::has_f16_subnormal(make_constant(ov::element::f16, {kF16MinNormal, -kF16MinNormal})));
    EXPECT_FALSE(ov::npuw::util::has_f16_subnormal(make_constant(ov::element::f16, {0.01f, 1.0f, 65504.0f})));
}

TEST(NpuwUtilHasF16Subnormal, F16Zero) {
    EXPECT_FALSE(ov::npuw::util::has_f16_subnormal(make_constant(ov::element::f16, {0.0f, -0.0f})));
}

// Only f16 constants are checked: a value that would be an f16 subnormal is a normal value in other types.
TEST(NpuwUtilHasF16Subnormal, NonF16FloatIsNotChecked) {
    for (const auto& type : {ov::element::f32, ov::element::bf16, ov::element::f64}) {
        EXPECT_FALSE(ov::npuw::util::has_f16_subnormal(make_constant(type, {kF16MaxSubnormal, 1e-6f})))
            << type;
    }
}

TEST(NpuwUtilHasF16Subnormal, IntegerIsNotChecked) {
    for (const auto& type : {ov::element::u8, ov::element::i8, ov::element::i32, ov::element::u4}) {
        EXPECT_FALSE(ov::npuw::util::has_f16_subnormal(make_constant(type, {0.0f, 1.0f}))) << type;
    }
}

}  // namespace
