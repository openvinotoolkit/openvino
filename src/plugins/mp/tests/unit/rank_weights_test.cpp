// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp_transformations/rank_weights.hpp"

#include <gtest/gtest.h>

#include "openvino/op/ops.hpp"
#include "tp_test_models.hpp"
#include "transformation_test_utils.hpp"
#include "transformations/src/block_utils.hpp"

namespace ov::mp::tp::tests {
namespace {

/// The constants' bytes the way rank_weights counts them: f32 at two bytes per element.
size_t device_bytes(const ov::Model& model) {
    size_t bytes = 0;
    for (const auto& node : model.get_ops()) {
        if (const auto c = ov::as_type_ptr<ov::op::v0::Constant>(node))
            bytes += c->get_element_type() == ov::element::f32 ? ov::shape_size(c->get_shape()) * 2
                                                               : c->get_byte_size();
    }
    return bytes;
}

// Read off the analyzed model, the estimate is what each rank model holds once it is built.
TEST(TPRankWeightsTest, MatchTheRankModels) {
    for (const uint32_t world_size : {2u, 4u}) {
        SCOPED_TRACE(world_size);
        auto analyzed = make_block_with_lm_head(BlockConfig{}, 768);
        analyze(analyzed, world_size);
        const auto weights = rank_weights(*analyzed, world_size);
        ASSERT_EQ(weights.per_rank.size(), world_size);
        EXPECT_GT(weights.split, weights.replicated);
        for (uint32_t rank = 0; rank < world_size; ++rank) {
            const auto model = rank_model(analyzed, rank, world_size);
            // Shape constants of the rank model differ in value, never in size; the collectives add none.
            EXPECT_EQ(weights.per_rank[rank], device_bytes(*model)) << "rank " << rank;
        }
    }
}

TEST(TPRankWeightsTest, MinWorldSize) {
    RankWeights weights;
    weights.replicated = 2;
    weights.split = 10;
    EXPECT_EQ(min_world_size(weights, 12), 1u);
    EXPECT_EQ(min_world_size(weights, 7), 2u);
    EXPECT_EQ(min_world_size(weights, 5), 4u);  // 2 + ceil(10 / 4) = 5
    EXPECT_EQ(min_world_size(weights, 2), 0u);  // the whole part alone fills the device
}

TEST(TPRankWeightsTest, MatchesRankModelsFor3DAnd4DMoEWeights) {
    constexpr size_t E = 4;
    constexpr size_t GS = 128;

    auto make_4d_chain = [](ov::element::Type et, size_t experts, size_t out_dim, size_t groups) {
        auto w = ov::op::v0::Constant::create(et, ov::Shape{experts, out_dim, groups, GS}, {0});
        auto zp = ov::op::v0::Constant::create(et, ov::Shape{experts, out_dim, groups, 1}, {0});
        auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{experts, out_dim, groups, 1}, {1.0f});
        auto sub = std::make_shared<ov::op::v1::Subtract>(std::make_shared<ov::op::v0::Convert>(w, ov::element::f16),
                                                          std::make_shared<ov::op::v0::Convert>(zp, ov::element::f16));
        auto mul = std::make_shared<ov::op::v1::Multiply>(sub, scale);
        auto shape = ov::op::v0::Constant::create(
            ov::element::i64,
            ov::Shape{3},
            std::vector<int64_t>{static_cast<int64_t>(experts),
                                 static_cast<int64_t>(out_dim),
                                 static_cast<int64_t>(groups * GS)});
        return std::make_shared<ov::op::v1::Reshape>(mul, shape, false);
    };

    for (const uint32_t world_size : {2u, 4u, 8u}) {
        SCOPED_TRACE("world_size=" + std::to_string(world_size));
        auto x_3d = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{E, 2, 16});
        auto w_f32 = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{E, 32, 16}, {0.f});
        auto mm_f32 = std::make_shared<ov::op::v0::MatMul>(x_3d, w_f32, false, true);

        auto x_f16 = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{E, 2, 16});
        auto w_f16 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{E, 16, 32}, {0.f});
        auto mm_f16 = std::make_shared<ov::op::v0::MatMul>(x_f16, w_f16, false, false);
        auto b_f16 = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{E, 1, 32}, {0.f});
        auto add_f16 = std::make_shared<ov::op::v1::Add>(mm_f16, b_f16);

        auto x_moe = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{E, 2, 3072});
        auto gate_w = make_4d_chain(ov::element::u4, E, 1024, 24);
        auto gate_mm = std::make_shared<ov::op::v0::MatMul>(x_moe, gate_w, false, true);
        auto down_w = make_4d_chain(ov::element::i4, E, 3072, 8);
        auto down_mm = std::make_shared<ov::op::v0::MatMul>(gate_mm, down_w, false, true);

        // Replicated router weight.
        auto router_w = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{256, 3072}, {0.f});
        auto router_x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{2, 3072});
        auto router_mm = std::make_shared<ov::op::v0::MatMul>(router_x, router_w, false, true);

        auto analyzed = std::make_shared<ov::Model>(ov::OutputVector{mm_f32, add_f16, down_mm, router_mm},
                                                    ov::ParameterVector{x_3d, x_f16, x_moe, router_x});

        blocks::annotate_projection(mm_f32, ShardStrategy::COLUMN_PARALLEL, {{32, 1}}, Collective::NONE, world_size, "t");
        blocks::annotate_projection(mm_f16, ShardStrategy::COLUMN_PARALLEL, {{32, 1}}, Collective::NONE, world_size, "t");
        blocks::annotate_projection(gate_mm, ShardStrategy::COLUMN_PARALLEL, {{1024, 1}}, Collective::NONE, world_size, "t");
        blocks::annotate_projection(down_mm, ShardStrategy::ROW_PARALLEL, {{1024, GS}}, Collective::ALL_REDUCE, world_size, "t");

        const auto weights = rank_weights(*analyzed, world_size);
        ASSERT_EQ(weights.per_rank.size(), world_size);
        EXPECT_GT(weights.split, weights.replicated);
        for (uint32_t rank = 0; rank < world_size; ++rank) {
            const auto model = rank_model(analyzed, rank, world_size);
            EXPECT_EQ(weights.per_rank[rank], device_bytes(*model)) << "rank " << rank;
        }
    }
}

TEST(TPRankWeightsTest, MatchesRankModelsForOddElement4DNibbleZeroPoints) {
    // 3 * 5 * 6 * 1 = 90 u4 elements (45 bytes total); each of 2 ranks holds 45 elements (23 bytes).
    auto zp = ov::op::v0::Constant::create(ov::element::u4, ov::Shape{3, 5, 6, 1}, {0});
    auto analyzed = std::make_shared<ov::Model>(ov::OutputVector{zp}, ov::ParameterVector{});
    set_shard(zp, ShardAnnotation(ShardStrategy::ROW_PARALLEL, 2, {{6, 1}}, "odd_u4"));

    const auto weights = rank_weights(*analyzed, 2);
    ASSERT_EQ(weights.per_rank.size(), 2u);
    for (uint32_t rank = 0; rank < 2; ++rank) {
        const auto model = rank_model(analyzed, rank, 2);
        EXPECT_EQ(weights.per_rank[rank], device_bytes(*model)) << "rank " << rank;
        EXPECT_EQ(weights.per_rank[rank], 23u);
    }
}

}  // namespace
}  // namespace ov::mp::tp::tests
