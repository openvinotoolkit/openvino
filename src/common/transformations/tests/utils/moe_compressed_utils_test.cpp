// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/utils/moe_compressed_utils.hpp"

#include <gtest/gtest.h>

#include <limits>

#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/swish.hpp"

namespace {

using namespace ov::op::util;
using Activation_type = ov::op::internal::MOE::Activation_type;

constexpr size_t per_channel = std::numeric_limits<size_t>::max();

struct GroupSizeParams {
    std::vector<std::pair<size_t, size_t>> k_and_groups;
    std::optional<size_t> expected;
};

class MoEGroupSizeTest : public testing::TestWithParam<GroupSizeParams> {};

TEST_P(MoEGroupSizeTest, GroupSize) {
    EXPECT_EQ(get_moe_group_size(GetParam().k_and_groups), GetParam().expected);
}

INSTANTIATE_TEST_SUITE_P(MoECompressedUtils,
                         MoEGroupSizeTest,
                         testing::Values(GroupSizeParams{{{256, 1}, {128, 1}, {128, 1}}, per_channel},
                                         GroupSizeParams{{{256, 2}, {256, 2}, {128, 1}}, 128},
                                         GroupSizeParams{{{256, 2}, {256, 2}, {256, 1}}, std::nullopt},
                                         GroupSizeParams{{{256, 2}, {256, 2}, {256, 2}}, 128},
                                         GroupSizeParams{{{256, 2}, {512, 4}}, 128},
                                         GroupSizeParams{{{256, 2}, {512, 2}}, std::nullopt},
                                         GroupSizeParams{{{250, 3}, {250, 3}}, std::nullopt}));

TEST(MoECompressedUtilsTest, WeightKAndScaleGroups) {
    EXPECT_EQ(get_moe_weight_k(ov::Shape{4, 8, 64}), 64u);
    EXPECT_EQ(get_moe_weight_k(ov::Shape{4, 8, 2, 32}), 64u);
    EXPECT_EQ(get_moe_scale_groups(ov::Shape{4, 8, 2}), 2u);
    EXPECT_EQ(get_moe_scale_groups(ov::Shape{4, 8, 2, 1}), 2u);
    EXPECT_EQ(get_moe_scale_groups(ov::Shape{4, 8}), 1u);
}

TEST(MoECompressedUtilsTest, ScalarZeroPointOnlyForU3) {
    auto u3_weights = ov::op::v0::Constant::create(ov::element::u3, {2, 4, 8}, std::vector<int>(64, 1));
    auto u4_weights = ov::op::v0::Constant::create(ov::element::u4, {2, 4, 8}, std::vector<int>(64, 1));
    auto scalar = ov::op::v0::Constant::create(ov::element::u8, {1, 1, 1}, {1});
    auto per_group = ov::op::v0::Constant::create(ov::element::u8, {2, 4, 1}, std::vector<int>(8, 1));
    EXPECT_TRUE(is_moe_zero_point_supported(scalar, u3_weights));
    EXPECT_FALSE(is_moe_zero_point_supported(scalar, u4_weights));
    EXPECT_TRUE(is_moe_zero_point_supported(per_group, u4_weights));
}

TEST(MoECompressedUtilsTest, U3ZeroPointIsConvertedToU8) {
    auto u3_weights = ov::op::v0::Constant::create(ov::element::u3, {2, 4, 8}, std::vector<int>(64, 1));
    auto u4_weights = ov::op::v0::Constant::create(ov::element::u4, {2, 4, 8}, std::vector<int>(64, 1));
    auto u3_zp = ov::op::v0::Constant::create(ov::element::u3, {2, 4, 1}, std::vector<int>(8, 5));
    auto u4_zp = ov::op::v0::Constant::create(ov::element::u4, {2, 4, 1}, std::vector<int>(8, 5));
    EXPECT_EQ(prepare_moe_zero_point(u3_zp, u3_weights).get_element_type(), ov::element::u8);
    EXPECT_EQ(prepare_moe_zero_point(u4_zp, u4_weights).get_element_type(), ov::element::u4);
}

TEST(MoECompressedUtilsTest, GateActivation) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{2, 4});
    const auto swish = get_moe_gate_activation(std::make_shared<ov::op::v4::Swish>(data));
    ASSERT_TRUE(swish);
    EXPECT_EQ(swish->type, Activation_type::SWIGLU);
    EXPECT_FLOAT_EQ(swish->beta, 1.0F);

    auto beta = ov::op::v0::Constant::create(ov::element::f16, {}, {1.702F});
    const auto swish_beta = get_moe_gate_activation(std::make_shared<ov::op::v4::Swish>(data, beta));
    ASSERT_TRUE(swish_beta);
    EXPECT_NEAR(swish_beta->beta, 1.702F, 1e-2);

    const auto gelu_tanh =
        get_moe_gate_activation(std::make_shared<ov::op::v7::Gelu>(data, ov::op::GeluApproximationMode::TANH));
    ASSERT_TRUE(gelu_tanh);
    EXPECT_EQ(gelu_tanh->type, Activation_type::GEGLU_TANH);
    const auto gelu_erf =
        get_moe_gate_activation(std::make_shared<ov::op::v7::Gelu>(data, ov::op::GeluApproximationMode::ERF));
    ASSERT_TRUE(gelu_erf);
    EXPECT_EQ(gelu_erf->type, Activation_type::GEGLU_ERF);
}

TEST(MoECompressedUtilsTest, GateActivationDeclinesNonConstantBeta) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{2, 4});
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{});
    EXPECT_FALSE(get_moe_gate_activation(std::make_shared<ov::op::v4::Swish>(data, beta)));
    EXPECT_FALSE(get_moe_gate_activation(std::make_shared<ov::op::v0::Convert>(data, ov::element::f32)));
}

// Projections of 4 experts, hidden size 64, intermediate size 32
class MakeGemm3MoECompressedTest : public testing::Test {
protected:
    ov::Output<ov::Node> constant(const ov::element::Type& type, const ov::Shape& shape) {
        return ov::op::v0::Constant::create(type, shape, std::vector<int>(ov::shape_size(shape), 1));
    }
    MoECompressedProjection projection(size_t out,
                                       size_t in,
                                       size_t groups,
                                       bool zero_point,
                                       const ov::element::Type& type = ov::element::u4) {
        return {constant(type, {4, out, in}),
                constant(ov::element::f16, {4, out, groups}),
                zero_point ? constant(type, {4, out, groups}) : ov::Output<ov::Node>{}};
    }
    std::shared_ptr<ov::op::internal::MOECompressed> make(const MoECompressedProjection& gate,
                                                          const MoECompressedProjection& up,
                                                          const MoECompressedProjection& down) {
        auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64});
        auto routing = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 2});
        auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, 2});
        return make_gemm3_moe_compressed(hidden, routing, ids, gate, up, down, MoEGateActivation{}, false);
    }
};

TEST_F(MakeGemm3MoECompressedTest, ConfigFromShapes) {
    const auto moe = make(projection(32, 64, 2, true), projection(32, 64, 2, true), projection(64, 32, 2, true));
    ASSERT_TRUE(moe);
    const auto& config = moe->get_config();
    EXPECT_EQ(config.hidden_size, 64u);
    EXPECT_EQ(config.inter_size, 32u);
    EXPECT_EQ(config.num_expert, 4u);
    EXPECT_EQ(config.top_k, 2u);
    EXPECT_EQ(config.group_size, 32u);
    EXPECT_TRUE(config.has_zp);
    EXPECT_EQ(moe->get_input_size(), 12u);
}

TEST_F(MakeGemm3MoECompressedTest, DeclinesProjectionsInGroupsOfDifferentSize) {
    EXPECT_FALSE(make(projection(32, 64, 2, true), projection(32, 64, 2, true), projection(64, 32, 1, true)));
}

TEST_F(MakeGemm3MoECompressedTest, SymmetricQuantizationHasDynamicZeroPoints) {
    const auto moe = make(projection(32, 64, 1, false), projection(32, 64, 1, false), projection(64, 32, 1, false));
    ASSERT_TRUE(moe);
    EXPECT_FALSE(moe->get_config().has_zp);
    EXPECT_EQ(moe->get_config().group_size, per_channel);
    EXPECT_EQ(moe->get_input_element_type(5), ov::element::dynamic);
}

TEST_F(MakeGemm3MoECompressedTest, DeclinesZeroPointOnSomeProjectionsOnly) {
    EXPECT_FALSE(make(projection(32, 64, 2, true), projection(32, 64, 2, true), projection(64, 32, 2, false)));
}

TEST_F(MakeGemm3MoECompressedTest, DeclinesScalarZeroPointOfNonU3Weights) {
    auto down = projection(64, 32, 2, true);
    down.zero_point = constant(ov::element::u4, {1, 1, 1});
    EXPECT_FALSE(make(projection(32, 64, 2, true), projection(32, 64, 2, true), down));
}

TEST_F(MakeGemm3MoECompressedTest, DeclinesInconsistentWeightShapes) {
    EXPECT_FALSE(make(projection(32, 64, 2, true), projection(16, 64, 2, true), projection(64, 32, 2, true)));
    EXPECT_FALSE(make(projection(32, 64, 2, true), projection(32, 64, 2, true), projection(48, 32, 2, true)));
}

}  // namespace
