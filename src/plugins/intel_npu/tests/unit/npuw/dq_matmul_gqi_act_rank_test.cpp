// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>

#include "openvino/core/model.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/validate.hpp"
#include "partitioning/patterns/opt.hpp"

namespace {

using namespace ov;

constexpr size_t kOutFeatures = 4;
constexpr size_t kGroups = 2;
constexpr size_t kGroupSize = 8;
constexpr size_t kInFeatures = kGroups * kGroupSize;

struct GroupQuantModel {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<op::v0::Parameter> weight;
    std::shared_ptr<op::v0::Parameter> scale;
    std::shared_ptr<op::v0::MatMul> matmul;
};

// Param(W)[G,GS,OC] -> Convert(f32) -> Multiply(Param(S)[G,1,OC]) -> Reshape[IC,OC] -> MatMul(Act, transpose_b=false)
GroupQuantModel make_model(const Shape& act_shape) {
    auto weight = std::make_shared<op::v0::Parameter>(element::i4, Shape{kGroups, kGroupSize, kOutFeatures});
    auto scale = std::make_shared<op::v0::Parameter>(element::f32, Shape{kGroups, 1, kOutFeatures});
    auto act = std::make_shared<op::v0::Parameter>(element::f32, act_shape);

    auto weight_cvt = std::make_shared<op::v0::Convert>(weight, element::f32);
    auto multiply = std::make_shared<op::v1::Multiply>(weight_cvt, scale);
    auto reshape_shape = op::v0::Constant::create(element::i64, Shape{2}, {kInFeatures, kOutFeatures});
    auto reshape = std::make_shared<op::v1::Reshape>(multiply, reshape_shape, false);
    auto matmul = std::make_shared<op::v0::MatMul>(act, reshape, false, false);

    return {std::make_shared<ov::Model>(ResultVector{std::make_shared<op::v0::Result>(matmul)},
                                        ParameterVector{weight, scale, act}),
            weight,
            scale,
            matmul};
}

template <class Pattern>
ov::npuw::patterns::opt::Context run_pattern(const GroupQuantModel& m, const bool mm_dq_full) {
    ov::npuw::patterns::opt::Context ctx(m.model, 0);
    ctx.mm_dq_full = mm_dq_full;
    ov::pass::GraphRewrite rewr;
    rewr.add_matcher<Pattern>(std::ref(ctx));
    rewr.run_on_model(m.model);
    ov::pass::Validate().run_on_model(m.model);
    return ctx;
}

size_t count_transposes(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ops();
    return std::count_if(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& op) {
        return ov::is_type<op::v1::Transpose>(op);
    });
}

void expect_permuted(const GroupQuantModel& m, const ov::npuw::patterns::opt::Context& ctx) {
    EXPECT_EQ(ctx.closures_to_permute.size(), 2u);
    EXPECT_EQ(m.weight->get_shape(), (Shape{kGroups, kOutFeatures, kGroupSize}));
    EXPECT_EQ(m.scale->get_shape(), (Shape{kGroups, kOutFeatures, 1}));
    EXPECT_EQ(count_transposes(m.model), 1u);
    EXPECT_TRUE(m.matmul->get_transpose_b());
    EXPECT_EQ(m.matmul->get_output_shape(0).back(), kOutFeatures);
}

void expect_untouched(const GroupQuantModel& m, const ov::npuw::patterns::opt::Context& ctx) {
    EXPECT_TRUE(ctx.closures_to_permute.empty());
    EXPECT_EQ(m.weight->get_shape(), (Shape{kGroups, kGroupSize, kOutFeatures}));
    EXPECT_EQ(count_transposes(m.model), 0u);
    EXPECT_FALSE(m.matmul->get_transpose_b());
}

}  // namespace

// Generate (single token)

TEST(DQMatMulGQiActRankTest, PermutesWeightsForRank3SingleTokenActivation) {
    const auto m = make_model(Shape{1, 1, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, false);

    expect_permuted(m, ctx);
}

TEST(DQMatMulGQiActRankTest, PermutesWeightsForRank2SingleTokenActivation) {
    const auto m = make_model(Shape{1, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, false);

    expect_permuted(m, ctx);
}

TEST(DQMatMulGQiActRankTest, KeepsGraphForRank2SingleTokenActivationInFullMode) {
    const auto m = make_model(Shape{1, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, true);

    expect_untouched(m, ctx);
}

TEST(DQMatMulGQiActRankTest, KeepsGraphForRank2MultiTokenActivation) {
    const auto m = make_model(Shape{3, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, false);

    expect_untouched(m, ctx);
}

// Prefill (multiple tokens)

TEST(DQMatMulGQiPActRankTest, PermutesWeightsForRank3MultiTokenActivation) {
    const auto m = make_model(Shape{1, 3, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false);

    expect_permuted(m, ctx);
}

TEST(DQMatMulGQiPActRankTest, PermutesWeightsForRank2MultiTokenActivation) {
    const auto m = make_model(Shape{3, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false);

    expect_permuted(m, ctx);
}

TEST(DQMatMulGQiPActRankTest, KeepsGraphForRank2MultiTokenActivationInFullMode) {
    const auto m = make_model(Shape{3, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, true);

    expect_untouched(m, ctx);
}

TEST(DQMatMulGQiPActRankTest, KeepsGraphForRank2SingleTokenActivation) {
    const auto m = make_model(Shape{1, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false);

    expect_untouched(m, ctx);
}
