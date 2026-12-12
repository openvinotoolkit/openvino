// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/tp_all_reduce.hpp"

#include <gtest/gtest.h>

#include "visitors/visitors.hpp"

namespace ov::test {

using ov::op::v0::Parameter;

class TPAllReduceAttributesTest : public testing::TestWithParam<ov::op::internal::ReduceOp> {};

// An orchestrator may hand out any 64-bit collective id, a hash for instance; the whole of it survives.
TEST_P(TPAllReduceAttributesTest, round_trip) {
    NodeBuilder::opset().insert<ov::op::internal::TPAllReduce>();
    constexpr uint64_t collective_id = 0xFEDCBA9876543210ULL;
    const auto data = std::make_shared<Parameter>(element::f16, PartialShape{2, 8});
    const auto op = std::make_shared<ov::op::internal::TPAllReduce>(data, 1, 3, 2, collective_id, GetParam());

    NodeBuilder builder(op, {data});
    const auto g_op = as_type_ptr<ov::op::internal::TPAllReduce>(builder.create());
    ASSERT_NE(g_op, nullptr);

    constexpr auto expected_attr_count = 5;
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);
    EXPECT_EQ(g_op->get_group_rank(), op->get_group_rank());
    EXPECT_EQ(g_op->get_group_size(), op->get_group_size());
    EXPECT_EQ(g_op->get_group_id(), op->get_group_id());
    EXPECT_EQ(g_op->get_collective_id(), collective_id);
    EXPECT_EQ(g_op->get_reduce_op(), GetParam());
    EXPECT_EQ(g_op->get_output_element_type(0), op->get_output_element_type(0));
    EXPECT_EQ(g_op->get_output_partial_shape(0), op->get_output_partial_shape(0));
}

INSTANTIATE_TEST_SUITE_P(attributes,
                         TPAllReduceAttributesTest,
                         testing::Values(ov::op::internal::ReduceOp::SUM,
                                         ov::op::internal::ReduceOp::MAX,
                                         ov::op::internal::ReduceOp::MIN),
                         [](const testing::TestParamInfo<ov::op::internal::ReduceOp>& info) {
                             return as_string(info.param);
                         });

// The names are what the IR stores.
TEST(attributes, tp_all_reduce_reduce_op_names) {
    EXPECT_EQ(as_string(ov::op::internal::ReduceOp::SUM), "sum");
    EXPECT_EQ(as_string(ov::op::internal::ReduceOp::MAX), "max");
    EXPECT_EQ(as_string(ov::op::internal::ReduceOp::MIN), "min");
    EXPECT_EQ(as_enum<ov::op::internal::ReduceOp>("max"), ov::op::internal::ReduceOp::MAX);
}

}  // namespace ov::test
