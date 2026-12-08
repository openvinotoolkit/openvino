// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/tp_gather.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/type_prop.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::test {

using ov::op::v0::Parameter;
using testing::HasSubstr;

class TypePropTPGatherTest : public TypePropOpTest<ov::op::internal::TPGather> {
protected:
    std::shared_ptr<ov::op::internal::TPGather> make_gather(const PartialShape& shape,
                                                            uint32_t group_rank,
                                                            int64_t axis = -1) {
        return make_op(std::make_shared<Parameter>(element::f16, shape), group_rank, 4, 0, 0, axis);
    }
};

TEST_F(TypePropTPGatherTest, widens_the_axis_on_the_root_only) {
    EXPECT_EQ(make_gather({1, 1, 32000}, 0)->get_output_partial_shape(0), (PartialShape{1, 1, 128000}));
    EXPECT_EQ(make_gather({1, 1, 32000}, 3)->get_output_partial_shape(0), (PartialShape{1, 1, 32000}));
    EXPECT_EQ(make_gather({1, 1, 32000}, 0)->get_output_element_type(0), element::f16);
}

TEST_F(TypePropTPGatherTest, dynamic_dimensions) {
    EXPECT_EQ(make_gather({1, 1, -1}, 0)->get_output_partial_shape(0), (PartialShape{1, 1, -1}));
    EXPECT_EQ(make_gather({1, 1, {2, 8}}, 0)->get_output_partial_shape(0), (PartialShape{1, 1, {8, 32}}));
    EXPECT_EQ(make_gather(PartialShape::dynamic(), 0)->get_output_partial_shape(0), PartialShape::dynamic());
}

TEST_F(TypePropTPGatherTest, negative_axis) {
    EXPECT_EQ(make_gather({2, 8}, 0, -2)->get_output_partial_shape(0), (PartialShape{8, 8}));
}

TEST_F(TypePropTPGatherTest, clone_keeps_attributes) {
    const auto input = std::make_shared<Parameter>(element::f16, PartialShape{2, 8});
    const auto op = make_op(input, 0, 2, 1, 43, 0);
    const auto clone = as_type_ptr<ov::op::internal::TPGather>(op->clone_with_new_inputs({input}));
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->get_group_rank(), 0u);
    EXPECT_EQ(clone->get_group_size(), 2u);
    EXPECT_EQ(clone->get_group_id(), 1u);
    EXPECT_EQ(clone->get_collective_id(), 43u);
    EXPECT_EQ(clone->get_axis(), 0);
    EXPECT_EQ(clone->get_output_partial_shape(0), (PartialShape{4, 8}));
}

TEST_F(TypePropTPGatherTest, is_a_collective) {
    EXPECT_TRUE(is_type<ov::op::util::MPCollectiveBase>(make_gather({2, 8}, 0)));
}

TEST_F(TypePropTPGatherTest, rejects_a_group_rank_outside_the_group) {
    OV_EXPECT_THROW(make_gather({2}, 5), NodeValidationFailure, HasSubstr("group rank 5 is outside of a group of 4"));
}

TEST_F(TypePropTPGatherTest, rejects_an_axis_its_input_does_not_have) {
    OV_EXPECT_THROW(make_gather({2, 8}, 0, 2),
                    NodeValidationFailure,
                    HasSubstr("Axis 2 out of the tensor rank range [-2, 1]"));
    OV_EXPECT_THROW(make_gather({2, 8}, 0, -3),
                    NodeValidationFailure,
                    HasSubstr("Axis -3 out of the tensor rank range [-2, 1]"));
    OV_EXPECT_THROW(make_gather(PartialShape{}, 0), NodeValidationFailure, HasSubstr("A scalar has no axis"));
}

TEST_F(TypePropTPGatherTest, checks_the_axis_on_every_rank) {
    OV_EXPECT_THROW(make_gather({2, 8}, 3, 2),
                    NodeValidationFailure,
                    HasSubstr("Axis 2 out of the tensor rank range [-2, 1]"));
    OV_EXPECT_THROW(make_gather({2, 8}, 3, -3),
                    NodeValidationFailure,
                    HasSubstr("Axis -3 out of the tensor rank range [-2, 1]"));
    OV_EXPECT_THROW(make_gather(PartialShape{}, 3), NodeValidationFailure, HasSubstr("A scalar has no axis"));
}

}  // namespace ov::test
