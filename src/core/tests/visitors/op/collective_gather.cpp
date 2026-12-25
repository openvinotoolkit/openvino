// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/collective_gather.hpp"

#include <gtest/gtest.h>

#include "visitors/visitors.hpp"

namespace ov::test {

using ov::op::v0::Parameter;

TEST(attributes, collective_gather) {
    NodeBuilder::opset().insert<ov::op::internal::CollectiveGather>();
    const auto data = std::make_shared<Parameter>(element::f16, PartialShape{2, 8});
    const auto op = std::make_shared<ov::op::internal::CollectiveGather>(data, 0, 4, 1, 0xFEDCBA9876543210ULL, 0);

    NodeBuilder builder(op, {data});
    const auto g_op = as_type_ptr<ov::op::internal::CollectiveGather>(builder.create());
    ASSERT_NE(g_op, nullptr);

    constexpr auto expected_attr_count = 5;
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);
    EXPECT_EQ(g_op->get_group_rank(), op->get_group_rank());
    EXPECT_EQ(g_op->get_group_size(), op->get_group_size());
    EXPECT_EQ(g_op->get_group_id(), op->get_group_id());
    EXPECT_EQ(g_op->get_collective_id(), op->get_collective_id());
    EXPECT_EQ(g_op->get_axis(), op->get_axis());
    EXPECT_EQ(g_op->get_output_element_type(0), op->get_output_element_type(0));
    EXPECT_EQ(g_op->get_output_partial_shape(0), op->get_output_partial_shape(0));
}

}  // namespace ov::test
