// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/collective_gather.hpp"

#include <gtest/gtest.h>

#include "collective_gather_shape_inference.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/type_prop.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::test {

using ov::op::v0::Parameter;
using testing::HasSubstr;

class TypePropCollectiveGatherTest : public TypePropOpTest<ov::op::internal::CollectiveGather> {
protected:
    std::shared_ptr<ov::op::internal::CollectiveGather> make_gather(const PartialShape& shape,
                                                                    uint32_t group_rank,
                                                                    int64_t axis = -1) {
        return make_op(std::make_shared<Parameter>(element::f16, shape), group_rank, 4, 0, 0, axis);
    }
};

TEST_F(TypePropCollectiveGatherTest, widens_the_axis_on_the_root_only) {
    EXPECT_EQ(make_gather({1, 1, 32000}, 0)->get_output_partial_shape(0), (PartialShape{1, 1, 128000}));
    EXPECT_EQ(make_gather({1, 1, 32000}, 3)->get_output_partial_shape(0), (PartialShape{1, 1, 32000}));
    EXPECT_EQ(make_gather({1, 1, 32000}, 0)->get_output_element_type(0), element::f16);
}

TEST_F(TypePropCollectiveGatherTest, dynamic_dimensions) {
    EXPECT_EQ(make_gather({1, 1, -1}, 0)->get_output_partial_shape(0), (PartialShape{1, 1, -1}));
    EXPECT_EQ(make_gather({1, 1, {2, 8}}, 0)->get_output_partial_shape(0), (PartialShape{1, 1, {8, 32}}));
    EXPECT_EQ(make_gather(PartialShape::dynamic(), 0)->get_output_partial_shape(0), PartialShape::dynamic());
}

TEST_F(TypePropCollectiveGatherTest, negative_axis) {
    EXPECT_EQ(make_gather({2, 8}, 0, -2)->get_output_partial_shape(0), (PartialShape{8, 8}));
}

TEST_F(TypePropCollectiveGatherTest, interval_bounds_of_the_axis_scale_on_the_root) {
    EXPECT_EQ(make_gather({2, {3, -1}}, 0)->get_output_partial_shape(0), (PartialShape{2, {12, -1}}));
    EXPECT_EQ(make_gather({2, {0, 5}}, 0)->get_output_partial_shape(0), (PartialShape{2, {0, 20}}));
    EXPECT_EQ(make_gather({{1, 3}, {2, 8}}, 0)->get_output_partial_shape(0), (PartialShape{{1, 3}, {8, 32}}));
    EXPECT_EQ(make_gather({{1, 3}, {2, 8}}, 1)->get_output_partial_shape(0), (PartialShape{{1, 3}, {2, 8}}));
}

TEST_F(TypePropCollectiveGatherTest, symbols_stay_off_the_gathered_axis_of_the_root) {
    PartialShape shape{2, -1, {4, 8}};
    const auto symbols = set_shape_symbols(shape);

    const auto root = make_gather(shape, 0)->get_output_partial_shape(0);
    EXPECT_THAT(get_shape_symbols(root), testing::ElementsAre(symbols[0], symbols[1], nullptr));

    const auto other = make_gather(shape, 2)->get_output_partial_shape(0);
    EXPECT_EQ(get_shape_symbols(other), symbols);
}

// The GPU plugin infers the layout of its tp_gather primitive on an op configured through the setters, without inputs.
TEST_F(TypePropCollectiveGatherTest, shape_infer_of_an_op_set_up_through_setters) {
    ov::op::internal::CollectiveGather op;
    op.set_group_size(4);
    op.set_axis(-1);
    const std::vector<PartialShape> input{{1, -1, {2, 8}}};

    op.set_group_rank(0);
    EXPECT_EQ(ov::op::internal::shape_infer(&op, input), (std::vector<PartialShape>{{1, -1, {8, 32}}}));
    op.set_group_rank(3);
    EXPECT_EQ(ov::op::internal::shape_infer(&op, input), input);

    op.set_group_rank(0);
    op.set_axis(0);
    EXPECT_EQ(ov::op::internal::shape_infer(&op, std::vector<PartialShape>{{2, 8}}),
              (std::vector<PartialShape>{{8, 8}}));
    EXPECT_EQ(ov::op::internal::shape_infer(&op, std::vector<PartialShape>{PartialShape::dynamic()}),
              (std::vector<PartialShape>{PartialShape::dynamic()}));
    OV_EXPECT_THROW(ov::op::internal::shape_infer(&op, std::vector<PartialShape>{{}}),
                    NodeValidationFailure,
                    HasSubstr("A scalar has no axis"));
    op.set_axis(2);
    OV_EXPECT_THROW(ov::op::internal::shape_infer(&op, std::vector<PartialShape>{{2, 8}}),
                    ov::Exception,
                    HasSubstr("Axis 2 out of the tensor rank range [-2, 1]"));
}

TEST_F(TypePropCollectiveGatherTest, clone_keeps_attributes) {
    const auto input = std::make_shared<Parameter>(element::f16, PartialShape{2, 8});
    const auto op = make_op(input, 0, 2, 1, 43, 0);
    const auto clone = as_type_ptr<ov::op::internal::CollectiveGather>(op->clone_with_new_inputs({input}));
    ASSERT_NE(clone, nullptr);
    EXPECT_EQ(clone->get_group_rank(), 0u);
    EXPECT_EQ(clone->get_group_size(), 2u);
    EXPECT_EQ(clone->get_group_id(), 1u);
    EXPECT_EQ(clone->get_collective_id(), 43u);
    EXPECT_EQ(clone->get_axis(), 0);
    EXPECT_EQ(clone->get_output_partial_shape(0), (PartialShape{4, 8}));
}

TEST_F(TypePropCollectiveGatherTest, is_a_collective) {
    EXPECT_TRUE(is_type<ov::op::util::MPCollectiveBase>(make_gather({2, 8}, 0)));
}

TEST_F(TypePropCollectiveGatherTest, rejects_a_group_rank_outside_the_group) {
    OV_EXPECT_THROW(make_gather({2}, 5), NodeValidationFailure, HasSubstr("group rank 5 is outside of a group of 4"));
}

TEST_F(TypePropCollectiveGatherTest, rejects_an_axis_its_input_does_not_have) {
    OV_EXPECT_THROW(make_gather({2, 8}, 0, 2),
                    NodeValidationFailure,
                    HasSubstr("Axis 2 out of the tensor rank range [-2, 1]"));
    OV_EXPECT_THROW(make_gather({2, 8}, 0, -3),
                    NodeValidationFailure,
                    HasSubstr("Axis -3 out of the tensor rank range [-2, 1]"));
    OV_EXPECT_THROW(make_gather(PartialShape{}, 0), NodeValidationFailure, HasSubstr("A scalar has no axis"));
}

TEST_F(TypePropCollectiveGatherTest, checks_the_axis_on_every_rank) {
    OV_EXPECT_THROW(make_gather({2, 8}, 3, 2),
                    NodeValidationFailure,
                    HasSubstr("Axis 2 out of the tensor rank range [-2, 1]"));
    OV_EXPECT_THROW(make_gather({2, 8}, 3, -3),
                    NodeValidationFailure,
                    HasSubstr("Axis -3 out of the tensor rank range [-2, 1]"));
    OV_EXPECT_THROW(make_gather(PartialShape{}, 3), NodeValidationFailure, HasSubstr("A scalar has no axis"));
}

}  // namespace ov::test
