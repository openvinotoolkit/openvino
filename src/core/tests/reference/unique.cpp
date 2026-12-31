// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "openvino/reference/unique.hpp"

TEST(reference_unique, empty_descriptor_output) {
    for (bool sorted : {false, true}) {
        for (const auto& shape : {ov::Shape{0}, ov::Shape{2, 0, 3}}) {
            const float unused = 0;
            auto descriptors = ov::reference::find_unique_elements<float, int64_t>(&unused, shape, nullptr, sorted);

            ASSERT_TRUE(descriptors.all_tensor_elements.empty());
            ASSERT_TRUE(descriptors.unique_tensor_elements.empty());

            float value = 1;
            int64_t index = 1, reverse_index = 1, count = 1;
            ov::reference::unique(&value, &index, &reverse_index, &count, &unused, shape, ov::Shape{0}, descriptors);
            EXPECT_EQ(value, 1);
            EXPECT_EQ(index, 1);
            EXPECT_EQ(reverse_index, 1);
            EXPECT_EQ(count, 1);
        }
    }
}

TEST(reference_unique, distinct_empty_slice_on_nonempty_axis) {
    const ov::Shape shape{2, 0, 3};
    const float unused = 0;
    for (bool sorted : {false, true}) {
        auto descriptors =
            ov::reference::find_unique_elements<float, int64_t>(&unused, shape, std::make_unique<int64_t>(0), sorted);
        auto [output, indices, reverse_indices] =
            ov::reference::make_tensor_shapes(descriptors, shape, std::make_unique<int64_t>(0));

        ASSERT_EQ(output, (ov::Shape{1, 0, 3}));
        ASSERT_EQ(indices, ov::Shape{1});
        ASSERT_EQ(reverse_indices, ov::Shape{2});
        float value = 1;
        int64_t index = -1;
        int64_t reverse[2] = {-1, -1};
        int64_t count = 0;
        ov::reference::unique(&value, &index, reverse, &count, &unused, shape, output, descriptors);
        EXPECT_EQ(value, 1);
        EXPECT_EQ(index, 0);
        EXPECT_EQ(reverse[0], 0);
        EXPECT_EQ(reverse[1], 0);
        EXPECT_EQ(count, 2);
    }
}
