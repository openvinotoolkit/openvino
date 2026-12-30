// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/collective_all_reduce.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/type_prop.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"

namespace ov::test {

using ov::op::v0::Parameter;
using testing::HasSubstr;

class TypePropCollectiveAllReduceTest : public TypePropOpTest<ov::op::internal::CollectiveAllReduce> {};

TEST_F(TypePropCollectiveAllReduceTest, keeps_shape_and_type) {
    const auto op = make_op(std::make_shared<Parameter>(element::f16, PartialShape{1, -1, 4096}),
                            1,
                            4,
                            0,
                            7,
                            ov::op::internal::ReduceOp::SUM);
    EXPECT_EQ(op->get_output_element_type(0), element::f16);
    EXPECT_EQ(op->get_output_partial_shape(0), (PartialShape{1, -1, 4096}));
    EXPECT_EQ(op->get_group_rank(), 1u);
    EXPECT_EQ(op->get_group_size(), 4u);
    EXPECT_EQ(op->get_group_id(), 0u);
    EXPECT_EQ(op->get_collective_id(), 7u);
    EXPECT_EQ(op->get_reduce_op(), ov::op::internal::ReduceOp::SUM);
}

TEST_F(TypePropCollectiveAllReduceTest, dynamic_rank_and_type) {
    const auto op = make_op(std::make_shared<Parameter>(element::dynamic, PartialShape::dynamic()),
                            0,
                            2,
                            0,
                            0,
                            ov::op::internal::ReduceOp::SUM);
    EXPECT_EQ(op->get_output_element_type(0), element::dynamic);
    EXPECT_EQ(op->get_output_partial_shape(0), PartialShape::dynamic());
}

TEST_F(TypePropCollectiveAllReduceTest, clone_keeps_attributes) {
    const auto input = std::make_shared<Parameter>(element::f16, PartialShape{2, 8});
    const auto op = make_op(input, 2, 3, 1, 42, ov::op::internal::ReduceOp::SUM);
    const auto clone = as_type_ptr<ov::op::internal::CollectiveAllReduce>(op->clone_with_new_inputs({input}));
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->get_group_rank(), 2u);
    EXPECT_EQ(clone->get_group_size(), 3u);
    EXPECT_EQ(clone->get_group_id(), 1u);
    EXPECT_EQ(clone->get_collective_id(), 42u);
    EXPECT_EQ(clone->get_reduce_op(), ov::op::internal::ReduceOp::SUM);
}

TEST_F(TypePropCollectiveAllReduceTest, is_a_collective) {
    const auto input = std::make_shared<Parameter>(element::f16, PartialShape{2, 8});
    EXPECT_TRUE(is_type<ov::op::util::MPCollectiveBase>(make_op(input, 0, 2, 0, 0, ov::op::internal::ReduceOp::SUM)));
    EXPECT_FALSE(is_type<ov::op::util::MPCollectiveBase>(std::make_shared<ov::op::v0::Relu>(input)));
}

TEST_F(TypePropCollectiveAllReduceTest, rejects_a_group_rank_outside_the_group) {
    const auto input = std::make_shared<Parameter>(element::f16, PartialShape{2});
    OV_EXPECT_THROW(std::ignore = make_op(input, 2, 2, 0, 0, ov::op::internal::ReduceOp::SUM),
                    NodeValidationFailure,
                    HasSubstr("group rank 2 is outside of a group of 2"));
}

}  // namespace ov::test
