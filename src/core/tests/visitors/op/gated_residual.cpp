// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/gated_residual.hpp"

#include <gtest/gtest.h>

#include "visitors/visitors.hpp"

namespace ov::test {

TEST(attributes, gated_residual_read_default_attrs) {
    NodeBuilder::opset().insert<op::internal::GatedResidual>();
    const auto residual = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 3, 16});
    const auto norm_weight = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{16});
    const auto w_down = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{8, 16});
    const auto w_up = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{16, 8});

    const auto op = std::make_shared<op::internal::GatedResidual>(
        OutputVector{residual, norm_weight, w_down, w_up},
        ov::op::internal::GatedResidual::Config{op::internal::GatedResidual::Mode::READ, 4, 4, 8, 1e-6F, false});

    NodeBuilder builder(op, {residual, norm_weight, w_down, w_up});
    auto g_op = ov::as_type_ptr<op::internal::GatedResidual>(builder.create());

    constexpr auto expected_attr_count = 7;  // with kind
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);

    EXPECT_EQ(g_op->get_config().mode, op->get_config().mode);
    EXPECT_EQ(g_op->get_config().hc_count, op->get_config().hc_count);
    EXPECT_EQ(g_op->get_config().hidden_size, op->get_config().hidden_size);
    EXPECT_EQ(g_op->get_config().lowrank, op->get_config().lowrank);
    EXPECT_FLOAT_EQ(g_op->get_config().epsilon, op->get_config().epsilon);
    EXPECT_EQ(g_op->get_config().produce_write_gate, op->get_config().produce_write_gate);
}

TEST(attributes, gated_residual_read_compressed_weights_attrs) {
    NodeBuilder::opset().insert<op::internal::GatedResidual>();
    // The compressed form is not an attribute: it follows from the weight types and the input count.
    const auto residual = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 3, 16});
    const auto norm_weight = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{16});
    const auto w_down = std::make_shared<op::v0::Parameter>(element::u4, PartialShape{8, 16});
    const auto w_up = std::make_shared<op::v0::Parameter>(element::u4, PartialShape{16, 8});
    const auto w_down_scale = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{8, 2});
    const auto w_up_scale = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{16, 2});
    const auto w_down_zp = std::make_shared<op::v0::Parameter>(element::u4, PartialShape{8, 2});
    const auto w_up_zp = std::make_shared<op::v0::Parameter>(element::u4, PartialShape{16, 2});

    const OutputVector args{residual, norm_weight, w_down, w_up, w_down_scale, w_up_scale, w_down_zp, w_up_zp};
    const auto op = std::make_shared<op::internal::GatedResidual>(
        args,
        ov::op::internal::GatedResidual::Config{op::internal::GatedResidual::Mode::READ, 4, 4, 8, 1e-6F, false});

    NodeBuilder builder(op, args);
    auto g_op = ov::as_type_ptr<op::internal::GatedResidual>(builder.create());

    constexpr auto expected_attr_count = 7;  // with kind
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);

    const auto layout = g_op->get_read_layout();
    ASSERT_TRUE(layout.has_value());
    EXPECT_TRUE(layout->compressed);
    EXPECT_TRUE(layout->has_zp);
}

TEST(attributes, gated_residual_write_non_default_attrs) {
    NodeBuilder::opset().insert<op::internal::GatedResidual>();
    const auto residual = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{2, 3, 16});
    const auto sublayer_y = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{2, 3, 4});
    const auto write_gate = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{2, 3, 4});

    const auto op = std::make_shared<op::internal::GatedResidual>(
        OutputVector{residual, sublayer_y, write_gate},
        ov::op::internal::GatedResidual::Config{op::internal::GatedResidual::Mode::WRITE, 4, 4, 0, 1e-3F, false});

    NodeBuilder builder(op, {residual, sublayer_y, write_gate});
    auto g_op = ov::as_type_ptr<op::internal::GatedResidual>(builder.create());

    constexpr auto expected_attr_count = 7;  // with kind
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);

    EXPECT_EQ(g_op->get_config().mode, op::internal::GatedResidual::Mode::WRITE);
    EXPECT_EQ(g_op->get_config().hc_count, 4U);
    EXPECT_EQ(g_op->get_config().hidden_size, 4U);
    EXPECT_EQ(g_op->get_config().lowrank, 0U);
    EXPECT_FLOAT_EQ(g_op->get_config().epsilon, 1e-3F);
    EXPECT_FALSE(g_op->get_config().produce_write_gate);

    EXPECT_EQ(g_op->get_config().mode, op->get_config().mode);
    EXPECT_EQ(g_op->get_config().hc_count, op->get_config().hc_count);
    EXPECT_EQ(g_op->get_config().hidden_size, op->get_config().hidden_size);
    EXPECT_EQ(g_op->get_config().lowrank, op->get_config().lowrank);
    EXPECT_FLOAT_EQ(g_op->get_config().epsilon, op->get_config().epsilon);
    EXPECT_EQ(g_op->get_config().produce_write_gate, op->get_config().produce_write_gate);
}

TEST(attributes, gated_residual_manifold_write_attrs) {
    NodeBuilder::opset().insert<op::internal::GatedResidual>();
    const auto residual = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 3, 16});
    const auto sublayer_y = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 3, 4});
    const auto post = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 3, 4});
    const auto comb = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 3, 4, 4});

    op::internal::GatedResidual::Config config{op::internal::GatedResidual::Mode::WRITE, 4, 4, 0, 1e-6F, false};
    config.kind = op::internal::GatedResidual::Kind::MANIFOLD;
    config.sinkhorn_iterations = 7;
    config.mix_eps = 1e-5F;
    const auto op =
        std::make_shared<op::internal::GatedResidual>(OutputVector{residual, sublayer_y, post, comb}, config);

    NodeBuilder builder(op, {residual, sublayer_y, post, comb});
    auto g_op = ov::as_type_ptr<op::internal::GatedResidual>(builder.create());

    constexpr auto expected_attr_count = 9;  // with kind, sinkhorn_iterations and manifold_mix_eps
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);

    EXPECT_EQ(g_op->get_config().kind, op::internal::GatedResidual::Kind::MANIFOLD);
    EXPECT_EQ(g_op->get_config().mode, op::internal::GatedResidual::Mode::WRITE);
    EXPECT_EQ(g_op->get_config().hc_count, 4U);
    EXPECT_EQ(g_op->get_config().hidden_size, 4U);
    EXPECT_EQ(g_op->get_config().sinkhorn_iterations, 7U);
    EXPECT_FLOAT_EQ(g_op->get_config().mix_eps, 1e-5F);
}

TEST(attributes, gated_residual_manifold_read_attrs) {
    NodeBuilder::opset().insert<op::internal::GatedResidual>();
    const auto residual = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, 3, 32});
    const auto norm = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{32});
    const auto fn = std::make_shared<op::v0::Parameter>(element::f16, PartialShape{24, 32});
    const auto scale = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{3});
    const auto base = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{24});

    op::internal::GatedResidual::Config config{op::internal::GatedResidual::Mode::READ, 4, 8, 0, 1e-5F, true};
    config.kind = op::internal::GatedResidual::Kind::MANIFOLD;
    config.sinkhorn_iterations = 20;
    config.mix_eps = 1e-6F;
    const OutputVector args{residual, norm, fn, scale, base};
    const auto op = std::make_shared<op::internal::GatedResidual>(args, config);

    NodeBuilder builder(op, args);
    auto g_op = ov::as_type_ptr<op::internal::GatedResidual>(builder.create());

    constexpr auto expected_attr_count = 9;  // with kind, sinkhorn_iterations and manifold_mix_eps
    EXPECT_EQ(builder.get_value_map_size(), expected_attr_count);

    EXPECT_EQ(g_op->get_config().kind, op::internal::GatedResidual::Kind::MANIFOLD);
    EXPECT_EQ(g_op->get_config().mode, op::internal::GatedResidual::Mode::READ);
    EXPECT_EQ(g_op->get_config().hc_count, 4U);
    EXPECT_EQ(g_op->get_config().hidden_size, 8U);
    EXPECT_FLOAT_EQ(g_op->get_config().epsilon, 1e-5F);
    EXPECT_TRUE(g_op->get_config().produce_write_gate);
    EXPECT_EQ(g_op->get_config().sinkhorn_iterations, 20U);
    EXPECT_FLOAT_EQ(g_op->get_config().mix_eps, 1e-6F);
    EXPECT_EQ(g_op->get_output_size(), 3);
}

}  // namespace ov::test
