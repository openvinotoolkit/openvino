// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/collective_all_reduce.hpp"

#include <gtest/gtest.h>

#include "visitors/visitors.hpp"

namespace ov::test {

using ov::op::v0::Parameter;

// An orchestrator may hand out any 64-bit collective id, a hash for instance; the whole of it survives.
TEST(attributes, collective_all_reduce_round_trip) {
    NodeBuilder::opset().insert<ov::op::internal::CollectiveAllReduce>();
    constexpr uint64_t collective_id = 0xFEDCBA9876543210ULL;
    const auto data = std::make_shared<Parameter>(element::f16, PartialShape{2, 8});
    const auto op = std::make_shared<ov::op::internal::CollectiveAllReduce>(data,
                                                                            1,
                                                                            3,
                                                                            2,
                                                                            collective_id,
                                                                            ov::op::internal::ReduceOp::SUM);

    NodeBuilder builder(op, {data});
    const auto g_op = as_type_ptr<ov::op::internal::CollectiveAllReduce>(builder.create());
    ASSERT_NE(g_op, nullptr);

    constexpr auto expected_attr_count = 5;
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);
    EXPECT_EQ(g_op->get_group_rank(), op->get_group_rank());
    EXPECT_EQ(g_op->get_group_size(), op->get_group_size());
    EXPECT_EQ(g_op->get_group_id(), op->get_group_id());
    EXPECT_EQ(g_op->get_collective_id(), collective_id);
    EXPECT_EQ(g_op->get_reduce_op(), ov::op::internal::ReduceOp::SUM);
    EXPECT_EQ(g_op->get_output_element_type(0), op->get_output_element_type(0));
    EXPECT_EQ(g_op->get_output_partial_shape(0), op->get_output_partial_shape(0));
}

// The names are what the IR stores.
TEST(attributes, collective_all_reduce_reduce_op_names) {
    EXPECT_EQ(as_string(ov::op::internal::ReduceOp::SUM), "sum");
    EXPECT_EQ(as_enum<ov::op::internal::ReduceOp>("sum"), ov::op::internal::ReduceOp::SUM);
}

}  // namespace ov::test
