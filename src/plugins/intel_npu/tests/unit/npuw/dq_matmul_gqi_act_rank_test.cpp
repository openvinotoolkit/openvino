// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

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
    std::shared_ptr<op::v0::MatMul> other_matmul;  // a second reader of the same dequantized RHS, if any
};

// Param(W)[G,GS,OC] -> Convert(f32) -> Multiply(Param(S)[G,1,OC]) -> Reshape[rhs_shape] -> MatMul(Act,
// transpose_b=false)
GroupQuantModel make_model(const Shape& act_shape, const Shape& rhs_shape = Shape{kInFeatures, kOutFeatures}) {
    auto weight = std::make_shared<op::v0::Parameter>(element::i4, Shape{kGroups, kGroupSize, kOutFeatures});
    auto scale = std::make_shared<op::v0::Parameter>(element::f32, Shape{kGroups, 1, kOutFeatures});
    auto act = std::make_shared<op::v0::Parameter>(element::f32, act_shape);

    auto weight_cvt = std::make_shared<op::v0::Convert>(weight, element::f32);
    auto multiply = std::make_shared<op::v1::Multiply>(weight_cvt, scale);
    auto reshape_shape =
        op::v0::Constant::create(element::i64, Shape{rhs_shape.size()}, std::vector<size_t>(rhs_shape));
    auto reshape = std::make_shared<op::v1::Reshape>(multiply, reshape_shape, false);
    auto matmul = std::make_shared<op::v0::MatMul>(act, reshape, false, false);

    return {std::make_shared<ov::Model>(ResultVector{std::make_shared<op::v0::Result>(matmul)},
                                        ParameterVector{weight, scale, act}),
            weight,
            scale,
            matmul,
            nullptr};
}

// Same as make_model(), but a second MatMul reads the same dequantized RHS.
GroupQuantModel make_shared_rhs_model(const Shape& act_shape) {
    auto weight = std::make_shared<op::v0::Parameter>(element::i4, Shape{kGroups, kGroupSize, kOutFeatures});
    auto scale = std::make_shared<op::v0::Parameter>(element::f32, Shape{kGroups, 1, kOutFeatures});
    auto act = std::make_shared<op::v0::Parameter>(element::f32, act_shape);
    auto other_act = std::make_shared<op::v0::Parameter>(element::f32, act_shape);

    auto weight_cvt = std::make_shared<op::v0::Convert>(weight, element::f32);
    auto multiply = std::make_shared<op::v1::Multiply>(weight_cvt, scale);
    auto reshape_shape =
        op::v0::Constant::create(element::i64, Shape{2}, std::vector<size_t>{kInFeatures, kOutFeatures});
    auto reshape = std::make_shared<op::v1::Reshape>(multiply, reshape_shape, false);
    auto matmul = std::make_shared<op::v0::MatMul>(act, reshape, false, false);
    auto other_matmul = std::make_shared<op::v0::MatMul>(other_act, reshape, false, false);

    return {std::make_shared<ov::Model>(
                ResultVector{std::make_shared<op::v0::Result>(matmul), std::make_shared<op::v0::Result>(other_matmul)},
                ParameterVector{weight, scale, act, other_act}),
            weight,
            scale,
            matmul,
            other_matmul};
}

template <class Pattern>
ov::npuw::patterns::opt::Context run_pattern(const GroupQuantModel& m,
                                             const bool mm_dq_full,
                                             const size_t param_base_idx = 0) {
    ov::npuw::patterns::opt::Context ctx(m.model, param_base_idx);
    ctx.mm_dq_full = mm_dq_full;
    ov::pass::GraphRewrite rewr;
    rewr.add_matcher<Pattern>(std::ref(ctx));
    rewr.run_on_model(m.model);
    ov::pass::Validate().run_on_model(m.model);
    return ctx;
}

// Parameters [0, param_base_idx) of the model are function inputs, the rest are closures.
GroupQuantModel with_param_order(const GroupQuantModel& m, const ov::ParameterVector& params) {
    auto reordered = m;
    reordered.model = std::make_shared<ov::Model>(m.model->get_results(), params);
    return reordered;
}

size_t count_transposes(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ops();
    return std::count_if(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& op) {
        return ov::is_type<op::v1::Transpose>(op);
    });
}

std::vector<size_t> transpose_order(const std::shared_ptr<ov::Model>& model) {
    for (const auto& op : model->get_ordered_ops()) {
        if (const auto transpose = ov::as_type_ptr<op::v1::Transpose>(op)) {
            return ov::as_type_ptr<op::v0::Constant>(transpose->get_input_node_shared_ptr(1))->cast_vector<size_t>();
        }
    }
    return {};
}

void expect_permuted(const GroupQuantModel& m, const ov::npuw::patterns::opt::Context& ctx) {
    EXPECT_EQ(ctx.closures_to_permute.size(), 2u);
    for (const auto& closure : ctx.closures_to_permute) {
        EXPECT_EQ(closure.second, (std::vector<size_t>{0, 2, 1}));
    }
    EXPECT_EQ(transpose_order(m.model), (std::vector<size_t>{1, 0, 2}));
    EXPECT_EQ(m.matmul->input_value(1).get_shape(), (Shape{kOutFeatures, kInFeatures}));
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

// The permute-only rewrite changes the weight to a rank-2 [OC, IC], so it must not change the MatMul output shape.

TEST(DQMatMulGQiActRankTest, KeepsGraphForRank2ActivationWithOtherWeightReshapeK) {
    const auto m = make_model(Shape{1, kGroupSize}, Shape{kGroupSize, kGroupSize});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, false);

    expect_untouched(m, ctx);
}

TEST(DQMatMulGQiActRankTest, PermutesWeightsForRank3ActivationWithBatchedWeightReshape) {
    const auto m = make_model(Shape{1, 1, kInFeatures}, Shape{1, kInFeatures, kOutFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, false);

    expect_permuted(m, ctx);
}

TEST(DQMatMulGQiActRankTest, KeepsGraphForRank2ActivationWithBatchedWeightReshape) {
    const auto m = make_model(Shape{1, kInFeatures}, Shape{1, kInFeatures, kOutFeatures});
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

TEST(DQMatMulGQiPActRankTest, KeepsGraphForRank2ActivationWithOtherWeightReshapeK) {
    const auto m = make_model(Shape{3, kGroupSize}, Shape{kGroupSize, kGroupSize});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false);

    expect_untouched(m, ctx);
}

TEST(DQMatMulGQiPActRankTest, PermutesWeightsForRank3ActivationWithBatchedWeightReshape) {
    const auto m = make_model(Shape{1, 3, kInFeatures}, Shape{1, kInFeatures, kOutFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false);

    expect_permuted(m, ctx);
}

TEST(DQMatMulGQiPActRankTest, KeepsGraphForRank2ActivationWithBatchedWeightReshape) {
    const auto m = make_model(Shape{3, kInFeatures}, Shape{1, kInFeatures, kOutFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false);

    expect_untouched(m, ctx);
}

// The permute-only rewrite changes the layout of the weight chain, so no other reader may depend on it.

TEST(DQMatMulGQiActRankTest, KeepsGraphForSharedWeightReshape) {
    const auto m = make_shared_rhs_model(Shape{1, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, false);

    expect_untouched(m, ctx);
    EXPECT_FALSE(m.other_matmul->get_transpose_b());
}

TEST(DQMatMulGQiPActRankTest, KeepsGraphForSharedWeightReshape) {
    const auto m = make_shared_rhs_model(Shape{3, kInFeatures});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false);

    expect_untouched(m, ctx);
    EXPECT_FALSE(m.other_matmul->get_transpose_b());
}

// Function inputs are not closures and must not be permuted.

TEST(DQMatMulGQiActRankTest, PermutesWeightsWithNonZeroClosureOffset) {
    const auto base = make_model(Shape{1, kInFeatures});
    const auto p = base.model->get_parameters();  // weight, scale, act
    const auto m = with_param_order(base, {p[2], p[0], p[1]});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, false, 1);

    expect_permuted(m, ctx);
}

TEST(DQMatMulGQiActRankTest, KeepsGraphWhenWeightIsFunctionInput) {
    const auto m = make_model(Shape{1, kInFeatures});  // weight, scale, act
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, false, 1);

    expect_untouched(m, ctx);
}

TEST(DQMatMulGQiActRankTest, KeepsGraphWhenScaleIsFunctionInput) {
    const auto base = make_model(Shape{1, kInFeatures});
    const auto p = base.model->get_parameters();  // weight, scale, act
    const auto m = with_param_order(base, {p[1], p[0], p[2]});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQi>(m, false, 1);

    expect_untouched(m, ctx);
}

TEST(DQMatMulGQiPActRankTest, PermutesWeightsWithNonZeroClosureOffset) {
    const auto base = make_model(Shape{3, kInFeatures});
    const auto p = base.model->get_parameters();  // weight, scale, act
    const auto m = with_param_order(base, {p[2], p[0], p[1]});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false, 1);

    expect_permuted(m, ctx);
}

TEST(DQMatMulGQiPActRankTest, KeepsGraphWhenWeightIsFunctionInput) {
    const auto m = make_model(Shape{3, kInFeatures});  // weight, scale, act
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false, 1);

    expect_untouched(m, ctx);
}

TEST(DQMatMulGQiPActRankTest, KeepsGraphWhenScaleIsFunctionInput) {
    const auto base = make_model(Shape{3, kInFeatures});
    const auto p = base.model->get_parameters();  // weight, scale, act
    const auto m = with_param_order(base, {p[1], p[0], p[2]});
    const auto ctx = run_pattern<ov::npuw::patterns::opt::DQMatMulGQiP>(m, false, 1);

    expect_untouched(m, ctx);
}
