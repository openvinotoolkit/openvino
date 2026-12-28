// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "block_utils.hpp"

#include <gtest/gtest.h>

#include <string>
#include <tuple>

#include "common_test_utils/test_assertions.hpp"
#include "mp_transformations/annotations.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::mp::tp::blocks {
namespace {

using ::testing::HasSubstr;

class TPBlockUtilsWeightShapeTest : public ::testing::TestWithParam<ov::PartialShape> {};

// The features the block splits are those of the projection's weight; a weight dimension known only at runtime spans
// none.
TEST_P(TPBlockUtilsWeightShapeTest, RefusesAWeightThatDoesNotSpanTheFeaturesOfItsBlock) {
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 16});
    const auto weight = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, GetParam());
    const auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
    matmul->set_friendly_name("projection");
    OV_EXPECT_THROW(annotate_projection(matmul, ShardStrategy::COLUMN_PARALLEL, {{32, 8}}, Collective::NONE, 2, "test"),
                    ov::Exception,
                    HasSubstr("The weight of projection 'projection' does not span the features its block splits"));
}

INSTANTIATE_TEST_SUITE_P(TPBlockUtils,
                         TPBlockUtilsWeightShapeTest,
                         ::testing::Values(ov::PartialShape{24, 16}, ov::PartialShape{-1, 16}),
                         [](const ::testing::TestParamInfo<ov::PartialShape>& info) {
                             return info.param[0].is_static() ? "FewerFeatures" : "DynamicFeatures";
                         });

TEST(TPBlockUtilsTest, RefusesABatchedWeight) {
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 16});
    const auto weight = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, 32, 16});
    const auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
    matmul->set_friendly_name("projection");
    OV_EXPECT_THROW(weight_axes(matmul), ov::Exception, HasSubstr("The weight of projection 'projection' is not 2D"));
}

/// The output features of a weight [O, 8] and how it is split.
using ScaleCut = std::tuple<size_t, ShardStrategy>;

class TPBlockUtilsScaleTest : public ::testing::TestWithParam<ScaleCut> {};

// A scale of lower rank lines up with the weight from the back: a per-input-feature scale [I] of a weight [O, I] is
// cut by a row-parallel split and left whole by a column-parallel one, square weight or not.
TEST_P(TPBlockUtilsScaleTest, CutsABroadcastScaleAlongTheWeightAxis) {
    constexpr size_t in_features = 8;
    const auto [out_features, strategy] = GetParam();
    const bool row = strategy == ShardStrategy::ROW_PARALLEL;
    const auto x =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, int64_t{in_features}});
    const auto weight = ov::op::v0::Constant::create(ov::element::f32,
                                                     ov::Shape{out_features, in_features},
                                                     std::vector<float>(out_features * in_features, 1.0f));
    const auto scale =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{in_features}, std::vector<float>(in_features, 0.5f));
    const auto matmul =
        std::make_shared<ov::op::v0::MatMul>(x, std::make_shared<ov::op::v1::Multiply>(weight, scale), false, true);
    annotate_projection(matmul,
                        strategy,
                        {{row ? in_features : out_features, 1}},
                        row ? Collective::ALL_REDUCE : Collective::NONE,
                        2,
                        "test");
    ASSERT_NE(get_shard(*weight), nullptr);
    EXPECT_EQ(get_shard(*weight)->axis, row ? 1 : 0);
    if (row) {
        ASSERT_NE(get_shard(*scale), nullptr);
        EXPECT_EQ(get_shard(*scale)->axis, 0);
    } else {
        EXPECT_EQ(get_shard(*scale), nullptr);
    }
}

INSTANTIATE_TEST_SUITE_P(TPBlockUtils,
                         TPBlockUtilsScaleTest,
                         ::testing::Combine(::testing::Values(size_t{8}, size_t{4}),
                                            ::testing::Values(ShardStrategy::COLUMN_PARALLEL,
                                                              ShardStrategy::ROW_PARALLEL)),
                         [](const ::testing::TestParamInfo<ScaleCut>& info) {
                             const bool row = std::get<1>(info.param) == ShardStrategy::ROW_PARALLEL;
                             return "out" + std::to_string(std::get<0>(info.param)) + (row ? "_row" : "_column");
                         });

}  // namespace
}  // namespace ov::mp::tp::blocks
