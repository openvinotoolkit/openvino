// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/multi_head_latent_attention.hpp"

#include <gtest/gtest.h>

#include "visitors/visitors.hpp"

using ov::PartialShape;
using ov::op::v0::Parameter;
using ov::test::NodeBuilder;

TEST(attributes, multi_head_latent_attention_attrs) {
    using ov::op::internal::MultiHeadLatentAttention;
    NodeBuilder::opset().insert<MultiHeadLatentAttention>();

    const auto f16 = ov::element::f16;
    const ov::OutputVector args{std::make_shared<Parameter>(f16, PartialShape{1, -1, 4 * 96}),
                                std::make_shared<Parameter>(f16, PartialShape{1, -1, 96}),
                                std::make_shared<Parameter>(f16, PartialShape{1, 1, 64, 96}),
                                std::make_shared<Parameter>(ov::element::i32, PartialShape{1}),
                                std::make_shared<Parameter>(ov::element::i32, PartialShape{1})};
    const auto op =
        std::make_shared<MultiHeadLatentAttention>(args, MultiHeadLatentAttention::Config{4, 64, 16, 0.125f});

    NodeBuilder builder(op, args);
    const auto g_op = ov::as_type_ptr<MultiHeadLatentAttention>(builder.create());
    ASSERT_NE(g_op, nullptr);
    EXPECT_EQ(builder.get_value_map_size(), 4);
    EXPECT_EQ(g_op->get_num_heads(), op->get_num_heads());
    EXPECT_EQ(g_op->get_v_head_size(), op->get_v_head_size());
    EXPECT_EQ(g_op->get_v_offset(), op->get_v_offset());
    EXPECT_EQ(g_op->get_scale(), op->get_scale());
    EXPECT_EQ(g_op->get_output_partial_shape(0), op->get_output_partial_shape(0));
    EXPECT_EQ(g_op->get_output_partial_shape(1), op->get_output_partial_shape(1));
}
