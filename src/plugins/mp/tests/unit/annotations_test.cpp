// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp_transformations/annotations.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "transformations/src/block_utils.hpp"

namespace ov::mp::tp::tests {
namespace {

using ::testing::HasSubstr;

TEST(TPAnnotationsTest, RangesSplitWholeUnitsEvenly) {
    // 6 KV heads x 128 over 3 ranks: 2 heads each.
    const std::vector<Segment> heads{{768, 128}};
    EXPECT_EQ(rank_ranges(heads, 0, 3), (std::vector<Range>{{0, 256}}));
    EXPECT_EQ(rank_ranges(heads, 1, 3), (std::vector<Range>{{256, 256}}));
    EXPECT_EQ(rank_ranges(heads, 2, 3), (std::vector<Range>{{512, 256}}));
}

TEST(TPAnnotationsTest, RangesOfFusedSegmentsAreOffsetBySegment) {
    // Q 8 heads, K 2 heads, V 2 heads of 4; rank 1 of 2.
    const std::vector<Segment> qkv{{32, 16}, {8, 4}, {8, 4}};
    EXPECT_EQ(rank_ranges(qkv, 1, 2), (std::vector<Range>{{16, 16}, {36, 4}, {44, 4}}));
    EXPECT_EQ(rank_length(qkv, 1, 2), 24u);
}

TEST(TPAnnotationsTest, RangesRejectASplitThatIsNotWholeEqualUnits) {
    OV_EXPECT_THROW(rank_ranges({{100, 32}}, 0, 2), ov::Exception, HasSubstr("in units of 32"));
    // 8 KV heads x 128 over 3 ranks.
    OV_EXPECT_THROW(rank_ranges({{1024, 128}}, 0, 3),
                    ov::Exception,
                    HasSubstr("cannot split 8 units of 128 elements evenly in 3 shares"));
}

TEST(TPAnnotationsTest, AnnotationsSurviveCloneAndConflictsAreRejected) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4});
    auto c = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {1, 2, 3, 4});
    auto add = std::make_shared<ov::op::v1::Add>(x, c);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{x});

    const ShardAnnotation shard(ShardStrategy::COLUMN_PARALLEL, 0, {{4, 2}}, "test");
    set_shard(c, shard);
    set_shard(c, shard);  // the same claim again is fine
    set_role(add, ProjectionRole(ShardStrategy::ROW_PARALLEL, Collective::ALL_REDUCE, 0, "test"));
    OV_EXPECT_THROW(set_shard(c, ShardAnnotation(ShardStrategy::ROW_PARALLEL, 0, {{4, 1}}, "other")),
                    ov::Exception,
                    HasSubstr("claimed twice"));

    const auto clone = model->clone();
    for (const auto& node : clone->get_ordered_ops()) {
        if (ov::is_type<ov::op::v0::Constant>(node)) {
            ASSERT_NE(get_shard(*node), nullptr);
            EXPECT_EQ(*get_shard(*node), shard);
        }
        if (ov::is_type<ov::op::v1::Add>(node)) {
            ASSERT_NE(get_role(*node), nullptr);
            EXPECT_EQ(get_role(*node)->collective, Collective::ALL_REDUCE);
        }
    }

    strip_annotations(*clone);
    for (const auto& node : clone->get_ordered_ops()) {
        EXPECT_EQ(get_shard(*node), nullptr);
        EXPECT_EQ(get_role(*node), nullptr);
    }
    EXPECT_NE(get_shard(*c), nullptr) << "stripping a clone must not touch the original";
}

struct Compressed4DChain {
    std::shared_ptr<ov::Node> reshape;
    std::shared_ptr<ov::op::v0::Constant> weight;
    std::shared_ptr<ov::op::v0::Constant> zp;
    std::shared_ptr<ov::op::v0::Constant> scale;
    std::shared_ptr<ov::op::v0::Constant> target_shape;
};

Compressed4DChain make_4d_compressed_weight(ov::element::Type et,
                                            size_t experts,
                                            size_t out_dim,
                                            size_t num_groups,
                                            size_t group_size,
                                            bool broadcast_scale = false,
                                            ov::element::Type zp_et = ov::element::dynamic) {
    if (zp_et.is_dynamic())
        zp_et = et;
    auto weight = ov::op::v0::Constant::create(et, ov::Shape{experts, out_dim, num_groups, group_size}, {0});
    weight->set_friendly_name("w4d");
    auto cvt_w = std::make_shared<ov::op::v0::Convert>(weight, ov::element::f16);
    auto zp = ov::op::v0::Constant::create(zp_et, ov::Shape{experts, out_dim, num_groups, 1}, {0});
    zp->set_friendly_name("zp4d");
    auto cvt_zp = std::make_shared<ov::op::v0::Convert>(zp, ov::element::f16);
    auto sub = std::make_shared<ov::op::v1::Subtract>(cvt_w, cvt_zp);
    const auto scale_shape = broadcast_scale ? ov::Shape{out_dim, num_groups, 1}
                                             : ov::Shape{experts, out_dim, num_groups, 1};
    auto scale = ov::op::v0::Constant::create(ov::element::f16, scale_shape, {1.0f});
    scale->set_friendly_name("scale4d");
    auto mul = std::make_shared<ov::op::v1::Multiply>(sub, scale);
    auto target_shape = ov::op::v0::Constant::create(
        ov::element::i64,
        ov::Shape{3},
        std::vector<int64_t>{static_cast<int64_t>(experts),
                             static_cast<int64_t>(out_dim),
                             static_cast<int64_t>(num_groups * group_size)});
    target_shape->set_friendly_name("shape3d");
    auto reshape = std::make_shared<ov::op::v1::Reshape>(mul, target_shape, false);
    reshape->set_friendly_name("reshape_w");
    return {reshape, weight, zp, scale, target_shape};
}

TEST(TPAnnotationsTest, WeightAxesSupports2DAnd3DBatchedWeights) {
    auto x2d = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 16});
    auto w2d_t = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{32, 16}, {0.f});
    auto w2d_nt = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16, 32}, {0.f});
    auto mm2d_t = std::make_shared<ov::op::v0::MatMul>(x2d, w2d_t, false, true);
    auto mm2d_nt = std::make_shared<ov::op::v0::MatMul>(x2d, w2d_nt, false, false);
    EXPECT_EQ(blocks::weight_axes(mm2d_t).out_features, 0);
    EXPECT_EQ(blocks::weight_axes(mm2d_t).in_features, 1);
    EXPECT_EQ(blocks::weight_axes(mm2d_nt).out_features, 1);
    EXPECT_EQ(blocks::weight_axes(mm2d_nt).in_features, 0);

    auto x3d = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, 2, 16});
    auto w3d_t = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 32, 16}, {0.f});
    auto w3d_nt = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 16, 32}, {0.f});
    auto mm3d_t = std::make_shared<ov::op::v0::MatMul>(x3d, w3d_t, false, true);
    auto mm3d_nt = std::make_shared<ov::op::v0::MatMul>(x3d, w3d_nt, false, false);
    EXPECT_EQ(blocks::weight_axes(mm3d_t).out_features, 1);
    EXPECT_EQ(blocks::weight_axes(mm3d_t).in_features, 2);
    EXPECT_EQ(blocks::weight_axes(mm3d_nt).out_features, 2);
    EXPECT_EQ(blocks::weight_axes(mm3d_nt).in_features, 1);

    auto x_ta = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, 16, 2});
    auto mm_ta = std::make_shared<ov::op::v0::MatMul>(x_ta, w3d_t, true, true);
    OV_EXPECT_THROW(blocks::weight_axes(mm_ta),
                    ov::Exception,
                    HasSubstr("transposes its activation input, which is not supported"));

    auto x1d = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{16});
    auto w1d = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{16}, {0.f});
    auto mm1d = std::make_shared<ov::op::v0::MatMul>(x1d, w1d, false, false);
    OV_EXPECT_THROW(blocks::weight_axes(mm1d), ov::Exception, HasSubstr("only 2D and 3D weights can be sharded"));

    auto x4d = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4, 2, 16});
    auto w4d = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4, 32, 16}, {0.f});
    auto mm4d = std::make_shared<ov::op::v0::MatMul>(x4d, w4d, false, true);
    OV_EXPECT_THROW(blocks::weight_axes(mm4d), ov::Exception, HasSubstr("only 2D and 3D weights can be sharded"));

    auto x_dyn = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto w_dyn = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
    auto mm_dyn = std::make_shared<ov::op::v0::MatMul>(x_dyn, w_dyn, false, true);
    OV_EXPECT_THROW(blocks::weight_axes(mm_dyn), ov::Exception, HasSubstr("only 2D and 3D weights can be sharded"));

    OV_EXPECT_THROW(blocks::weight_axes(x2d), ov::Exception, HasSubstr("is not a MatMul"));
}

TEST(TPAnnotationsTest, ChainGranularityAndRefusalFor4DCompressedMoEWeights) {
    for (const size_t experts : {size_t{4}, size_t{1}}) {
        SCOPED_TRACE("experts=" + std::to_string(experts));
        const auto gate = make_4d_compressed_weight(ov::element::u4, experts, 1024, 24, 128);
        EXPECT_EQ(blocks::chain_granularity(gate.reshape->output(0), 1, 1024), 1);
        EXPECT_EQ(blocks::chain_granularity(gate.reshape->output(0), 2, 3072), 128);

        const auto down = make_4d_compressed_weight(ov::element::u4, experts, 3072, 8, 128);
        EXPECT_EQ(blocks::chain_granularity(down.reshape->output(0), 2, 1024), 128);
        EXPECT_EQ(blocks::chain_granularity(down.reshape->output(0), 1, 3072), 1);

        // Single quantization group along axis 2 still reports group_size granularity.
        const auto single_group = make_4d_compressed_weight(ov::element::u4, experts, 64, 1, 128);
        EXPECT_EQ(blocks::chain_granularity(single_group.reshape->output(0), 2, 128), 128);
    }

    // Refusal when a quantization group boundary does not divide evenly across ranks:
    // 6 groups of 128 = 768 features over 4 ranks -> 192 features/rank, which cuts inside a group of 128.
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{4, 2, 768});
        const auto chain = make_4d_compressed_weight(ov::element::u4, 4, 64, 6, 128);
        auto mm = std::make_shared<ov::op::v0::MatMul>(x, chain.reshape, false, true);
        mm->set_friendly_name("moe_down");
        OV_EXPECT_THROW(
            blocks::annotate_projection(mm, ShardStrategy::ROW_PARALLEL, {{768, 1}}, Collective::ALL_REDUCE, 4, "moe"),
            ov::Exception,
            HasSubstr("not a whole number of the groups of 128"));
    }

    // Single group of 128 cannot be cut across 2 ranks.
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{4, 2, 128});
        const auto chain = make_4d_compressed_weight(ov::element::u4, 4, 64, 1, 128);
        auto mm = std::make_shared<ov::op::v0::MatMul>(x, chain.reshape, false, true);
        mm->set_friendly_name("moe_down_1g");
        OV_EXPECT_THROW(
            blocks::annotate_projection(mm, ShardStrategy::ROW_PARALLEL, {{128, 1}}, Collective::ALL_REDUCE, 2, "moe"),
            ov::Exception,
            HasSubstr("not a whole number of the groups of 128"));
    }

    // Check weight element-type enforcement on 4D chains (4-bit and >=8-bit allowed; 2/3/6-bit rejected).
    for (const auto et : {ov::element::u4, ov::element::i4, ov::element::nf4, ov::element::u8}) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{4, 2, 512});
        const auto chain = make_4d_compressed_weight(et, 4, 64, 4, 128);
        auto mm = std::make_shared<ov::op::v0::MatMul>(x, chain.reshape, false, true);
        EXPECT_NO_THROW(
            blocks::annotate_projection(mm, ShardStrategy::ROW_PARALLEL, {{512, 128}}, Collective::ALL_REDUCE, 4, "moe"))
            << et;
    }
    for (const auto et : {ov::element::u2, ov::element::u3, ov::element::u6}) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{4, 2, 512});
        const auto chain = make_4d_compressed_weight(et, 4, 64, 4, 128, false, ov::element::u4);
        auto mm = std::make_shared<ov::op::v0::MatMul>(x, chain.reshape, false, true);
        OV_EXPECT_THROW(
            blocks::annotate_projection(mm, ShardStrategy::ROW_PARALLEL, {{512, 128}}, Collective::ALL_REDUCE, 4, "moe"),
            ov::Exception,
            HasSubstr("weight constant 'w4d' of element type " + std::string(et.get_type_name())));
    }
}

TEST(TPAnnotationsTest, AnnotateProjectionHandles3DBiasSharedChainAndBroadcastScale) {
    // Column-parallel 3D bias is annotated along its last axis; row-parallel 3D bias stays whole.
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{4, 2, 32});
        auto w_col = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4, 64, 32}, {0.f});
        auto mm_col = std::make_shared<ov::op::v0::MatMul>(x, w_col, false, true);
        auto b_col = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4, 1, 64}, {0.f});
        auto add_col = std::make_shared<ov::op::v1::Add>(mm_col, b_col);
        auto w_row = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4, 32, 64}, {0.f});
        auto mm_row = std::make_shared<ov::op::v0::MatMul>(add_col, w_row, false, true);
        auto b_row = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4, 1, 32}, {0.f});
        auto add_row = std::make_shared<ov::op::v1::Add>(mm_row, b_row);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{add_row}, ov::ParameterVector{x});

        blocks::annotate_projection(mm_col, ShardStrategy::COLUMN_PARALLEL, {{64, 1}}, Collective::NONE, 4, "moe");
        blocks::annotate_projection(mm_row, ShardStrategy::ROW_PARALLEL, {{64, 1}}, Collective::ALL_REDUCE, 4, "moe");

        ASSERT_NE(get_shard(*b_col), nullptr);
        EXPECT_EQ(get_shard(*b_col)->axis, 2);
        EXPECT_EQ(get_shard(*b_row), nullptr);
    }

    // Shared 4D weight chain is privatized so a second consumer stays unannotated, and lower-rank
    // broadcast scales are mapped to their right-aligned axis.
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{4, 2, 512});
        const auto chain = make_4d_compressed_weight(ov::element::u4, 4, 64, 4, 128, /*broadcast_scale=*/true);
        auto mm = std::make_shared<ov::op::v0::MatMul>(x, chain.reshape, false, true);
        auto other = std::make_shared<ov::op::v0::Result>(chain.reshape);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{mm, other}, ov::ParameterVector{x});

        blocks::annotate_projection(mm, ShardStrategy::COLUMN_PARALLEL, {{64, 1}}, Collective::NONE, 4, "moe");

        EXPECT_EQ(get_shard(*chain.weight), nullptr) << "shared reader's weight must stay unannotated";
        EXPECT_EQ(get_shard(*chain.scale), nullptr) << "shared reader's scale must stay unannotated";
        EXPECT_NE(mm->get_input_node_ptr(1), other->get_input_node_ptr(0));

        // Find the privatized broadcast scale [64, 4, 1] inside mm's chain: it must be annotated on axis 0.
        bool found_scale = false;
        for (const auto& op : model->get_ordered_ops()) {
            if (auto c = ov::as_type_ptr<ov::op::v0::Constant>(op);
                c && c->get_friendly_name() == "scale4d" && c != chain.scale) {
                ASSERT_NE(get_shard(*c), nullptr);
                EXPECT_EQ(get_shard(*c)->axis, 0);
                found_scale = true;
            }
        }
        EXPECT_TRUE(found_scale);
    }
}

}  // namespace
}  // namespace ov::mp::tp::tests
