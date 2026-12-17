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

// The analysis only finds projections with constant weights, whose shapes are static; a weight dimension known only
// at runtime is still refused rather than cut.
TEST(TPBlockUtilsTest, RefusesToShardAProjectionWithADynamicWeightDimension) {
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, 16});
    const auto weight = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 16});
    const auto matmul = std::make_shared<ov::op::v0::MatMul>(x, weight, false, true);
    matmul->set_friendly_name("projection");
    OV_EXPECT_THROW(annotate_projection(matmul, ShardStrategy::COLUMN_PARALLEL, {{32, 8}}, Collective::NONE, 2, "test"),
                    ov::Exception,
                    HasSubstr("Projection 'projection' has a dynamic weight dimension and cannot be sharded"));
}

}  // namespace
}  // namespace ov::mp::tp::blocks
