// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/dsa_prepare.hpp"

#include <gtest/gtest.h>

#include "openvino/op/parameter.hpp"
#include "visitors/visitors.hpp"

using ov::PartialShape;
using ov::op::v0::Parameter;
using ov::test::NodeBuilder;

TEST(attributes, dsa_prepare) {
    using ov::op::internal::DSAPrepare;
    NodeBuilder::opset().insert<DSAPrepare>();
    const auto f32 = ov::element::f32;
    const ov::OutputVector args{std::make_shared<Parameter>(f32, PartialShape{2, 3, 16}),
                                std::make_shared<Parameter>(f32, PartialShape{2, 5, 8}),
                                std::make_shared<Parameter>(ov::element::i32, PartialShape{2}),
                                std::make_shared<Parameter>(f32, PartialShape{2, 7, 16}),
                                std::make_shared<Parameter>(f32, PartialShape{8, 8})};
    const auto op = std::make_shared<DSAPrepare>(args, 8);

    NodeBuilder builder(op, args);
    const auto restored = ov::as_type_ptr<DSAPrepare>(builder.create());
    ASSERT_NE(restored, nullptr);
    constexpr auto expected_attr_count = 1;
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);
    EXPECT_EQ(restored->get_key_block_size(), op->get_key_block_size());
    EXPECT_EQ(restored->get_output_size(), 2);
}
