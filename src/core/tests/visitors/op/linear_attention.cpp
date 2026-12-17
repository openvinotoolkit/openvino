// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/linear_attention.hpp"

#include <gtest/gtest.h>

#include "visitors/visitors.hpp"

namespace ov::test {
using ov::op::v0::Parameter, ov::op::v17::LinearAttention, ov::test::NodeBuilder;

TEST(attributes, linear_attention_v17) {
    NodeBuilder::opset().insert<LinearAttention>();

    const auto f16 = element::f16;
    const OutputVector args{std::make_shared<Parameter>(f16, PartialShape{1, -1, 4, 16}),
                            std::make_shared<Parameter>(f16, PartialShape{1, -1, 2, 16}),
                            std::make_shared<Parameter>(f16, PartialShape{1, -1, 2, 32}),
                            std::make_shared<Parameter>(element::f32, PartialShape{1, 2, 16, 32}),
                            std::make_shared<Parameter>(f16, PartialShape{1, -1, 2}),
                            std::make_shared<Parameter>(f16, PartialShape{1, -1, 1})};
    const auto op = std::make_shared<LinearAttention>(args, LinearAttention::UpdateRule::GATED_DELTA, 0.25f);

    NodeBuilder builder(op, args);
    const auto g_op = ov::as_type_ptr<LinearAttention>(builder.create());
    ASSERT_NE(g_op, nullptr);

    constexpr auto expected_attr_count = 2;
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);
    EXPECT_EQ(g_op->get_update_rule(), op->get_update_rule());
    EXPECT_EQ(g_op->get_scale(), op->get_scale());
    for (size_t i = 0; i < op->get_output_size(); ++i) {
        EXPECT_EQ(g_op->get_output_partial_shape(i), op->get_output_partial_shape(i));
        EXPECT_EQ(g_op->get_output_element_type(i), op->get_output_element_type(i));
    }
}
}  // namespace ov::test
