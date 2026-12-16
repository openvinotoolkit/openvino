// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/linear_attention.hpp"

#include <gtest/gtest.h>

#include "visitors/visitors.hpp"

using ov::PartialShape;
using ov::op::v0::Parameter;
using ov::test::NodeBuilder;

TEST(attributes, linear_attention_attrs) {
    using ov::op::internal::LinearAttention;
    using ov::op::internal::LinearAttentionUpdateRule;
    NodeBuilder::opset().insert<LinearAttention>();

    const auto f16 = ov::element::f16;
    const ov::OutputVector args{std::make_shared<Parameter>(f16, PartialShape{1, -1, 4 * 16}),
                                std::make_shared<Parameter>(f16, PartialShape{1, -1, 2 * 16}),
                                std::make_shared<Parameter>(f16, PartialShape{1, -1, 2 * 32}),
                                std::make_shared<Parameter>(ov::element::f32, PartialShape{1, 2, 16, 32}),
                                std::make_shared<Parameter>(f16, PartialShape{1, -1, 2}),
                                std::make_shared<Parameter>(f16, PartialShape{1, -1, 1})};
    const auto op =
        std::make_shared<LinearAttention>(args,
                                          LinearAttention::Config{4, 2, LinearAttentionUpdateRule::GATED_DELTA, 0.25f});

    NodeBuilder builder(op, args);
    const auto g_op = ov::as_type_ptr<LinearAttention>(builder.create());
    ASSERT_NE(g_op, nullptr);
    EXPECT_EQ(builder.get_value_map_size(), 4);
    EXPECT_EQ(g_op->get_q_num_heads(), op->get_q_num_heads());
    EXPECT_EQ(g_op->get_kv_num_heads(), op->get_kv_num_heads());
    EXPECT_EQ(g_op->get_update_rule(), op->get_update_rule());
    EXPECT_EQ(g_op->get_scale(), op->get_scale());
    EXPECT_EQ(g_op->get_output_partial_shape(0), op->get_output_partial_shape(0));
    EXPECT_EQ(g_op->get_output_partial_shape(1), op->get_output_partial_shape(1));
    EXPECT_EQ(g_op->get_output_element_type(1), ov::element::f32);
}
