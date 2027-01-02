// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/reference/segment_max.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"

namespace ov::test {

TEST(ReferenceSegmentMaxTest, neg_inf_and_nan_f32) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> data = {neg_inf, neg_inf, 1.0f, nan_val, nan_val, 2.0f};
    const std::vector<int64_t> segment_ids = {0, 0, 1, 1, 2, 2};
    std::vector<float> out(4, 0.0f);

    ov::reference::segment_max(data.data(), Shape{6}, segment_ids.data(), out.data(), Shape{4}, 0.0f);

    EXPECT_TRUE(std::isinf(out[0]) && out[0] < 0.0f);
    EXPECT_TRUE(std::isnan(out[1]));
    EXPECT_TRUE(std::isnan(out[2]));
    EXPECT_FLOAT_EQ(out[3], 0.0f);
}

TEST(ReferenceSegmentMaxTest, neg_inf_f16_and_bf16) {
    {
        const ov::float16 neg_inf = -std::numeric_limits<ov::float16>::infinity();
        const std::vector<ov::float16> data = {neg_inf, ov::float16(3.0f)};
        const std::vector<int64_t> ids = {0, 1};
        std::vector<ov::float16> out(2, ov::float16(0.0f));
        ov::reference::segment_max(data.data(), Shape{2}, ids.data(), out.data(), Shape{2}, ov::float16(0.0f));
        EXPECT_TRUE(std::isinf(static_cast<float>(out[0])) && static_cast<float>(out[0]) < 0.0f);
        EXPECT_FLOAT_EQ(static_cast<float>(out[1]), 3.0f);
    }
    {
        const ov::bfloat16 neg_inf = -std::numeric_limits<ov::bfloat16>::infinity();
        const std::vector<ov::bfloat16> data = {neg_inf, ov::bfloat16(2.5f)};
        const std::vector<int64_t> ids = {0, 1};
        std::vector<ov::bfloat16> out(2, ov::bfloat16(0.0f));
        ov::reference::segment_max(data.data(), Shape{2}, ids.data(), out.data(), Shape{2}, ov::bfloat16(0.0f));
        EXPECT_TRUE(std::isinf(static_cast<float>(out[0])) && static_cast<float>(out[0]) < 0.0f);
        EXPECT_FLOAT_EQ(static_cast<float>(out[1]), 2.5f);
    }
}

TEST(ReferenceSegmentMaxTest, negative_segment_id_ignored_safely) {
    const std::vector<float> data = {1.0f, 2.0f, 5.0f, 6.0f};
    const std::vector<int64_t> segment_ids = {-1, 0};
    std::vector<float> out(4, -99.0f);

    ov::reference::segment_max(data.data(), Shape{2, 2}, segment_ids.data(), out.data(), Shape{2, 2}, 0.0f);

    EXPECT_FLOAT_EQ(out[0], 5.0f);
    EXPECT_FLOAT_EQ(out[1], 6.0f);
    EXPECT_FLOAT_EQ(out[2], 0.0f);
    EXPECT_FLOAT_EQ(out[3], 0.0f);
}

TEST(ReferenceSegmentMaxTest, empty_data_and_zero_segments) {
    const std::vector<float> data;
    const std::vector<int64_t> segment_ids;
    std::vector<float> out;
    ov::reference::segment_max(data.data(), Shape{0, 2}, segment_ids.data(), out.data(), Shape{0, 2}, 0.0f);
    EXPECT_TRUE(out.empty());
}

}  // namespace ov::test
