// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "block_utils.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::mp::tp::blocks {
namespace {

using ::testing::HasSubstr;

// The features the block splits are those of the projection's weight; a weight dimension known only at runtime spans
// none.
TEST(TPBlockUtilsTest, RefusesAWeightThatDoesNotSpanTheFeaturesOfItsBlock) {
    for (const auto& weight_shape : {ov::PartialShape{24, 16}, ov::PartialShape{-1, 16}}) {
        const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 16});
        const auto weight = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, weight_shape);
        const auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
        matmul->set_friendly_name("projection");
        OV_EXPECT_THROW(
            annotate_projection(matmul, ShardStrategy::COLUMN_PARALLEL, {{32, 8}}, Collective::NONE, 2, "test"),
            ov::Exception,
            HasSubstr("The weight of projection 'projection' does not span the features its block splits"));
    }
}

TEST(TPBlockUtilsTest, RefusesABatchedWeight) {
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 16});
    const auto weight = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, 32, 16});
    const auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
    matmul->set_friendly_name("projection");
    OV_EXPECT_THROW(weight_axes(matmul), ov::Exception, HasSubstr("The weight of projection 'projection' is not 2D"));
}

}  // namespace
}  // namespace ov::mp::tp::blocks
