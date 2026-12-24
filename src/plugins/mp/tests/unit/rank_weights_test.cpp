// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp_transformations/rank_weights.hpp"

#include <gtest/gtest.h>

#include <optional>
#include <string>
#include <tuple>

#include "tp_test_models.hpp"
#include "transformation_test_utils.hpp"

namespace ov::mp::tp::tests {
namespace {

/// World size and the precision the devices keep floating-point constants in.
using RankModelWeightsParams = std::tuple<uint32_t, ov::element::Type>;

class TPRankModelWeightsTest : public ::testing::TestWithParam<RankModelWeightsParams> {
public:
    static std::string name(const ::testing::TestParamInfo<RankModelWeightsParams>& info) {
        return "world" + std::to_string(std::get<0>(info.param)) + "_" + std::get<1>(info.param).get_type_name();
    }
};

// Read off the analyzed model, the estimate is what each rank model holds once it is built.
TEST_P(TPRankModelWeightsTest, MatchTheRankModels) {
    const auto& [world_size, precision] = GetParam();
    const auto real_bytes = precision == ov::element::f16 ? std::optional<size_t>{2} : std::nullopt;
    auto analyzed = make_block_with_lm_head(BlockConfig{}, 768);
    ASSERT_NE(constant_bytes(*analyzed, 2), constant_bytes(*analyzed)) << "the model has no f32 constants";
    analyze(analyzed, world_size);
    const auto weights = rank_weights(*analyzed, world_size, precision);
    ASSERT_EQ(weights.per_rank.size(), world_size);
    EXPECT_GT(weights.split, weights.replicated);
    for (uint32_t rank = 0; rank < world_size; ++rank) {
        const auto model = rank_model(analyzed, rank, world_size);
        // Shape constants of the rank model differ in value, never in size; the collectives add none.
        EXPECT_EQ(weights.per_rank[rank], constant_bytes(*model, real_bytes)) << "rank " << rank;
    }
}

INSTANTIATE_TEST_SUITE_P(
    MP,
    TPRankModelWeightsTest,
    ::testing::Combine(::testing::Values(2u, 4u),
                       ::testing::Values(ov::element::f16, ov::element::f32, ov::element::dynamic)),
    TPRankModelWeightsTest::name);

TEST(TPRankWeightsTest, MinWorldSize) {
    RankWeights weights;
    weights.replicated = 2;
    weights.split = 10;
    EXPECT_EQ(min_world_size(weights, 12), 1u);
    EXPECT_EQ(min_world_size(weights, 7), 2u);
    EXPECT_EQ(min_world_size(weights, 5), 4u);  // 2 + ceil(10 / 4) = 5
    EXPECT_EQ(min_world_size(weights, 2), 0u);  // the whole part alone fills the device
}

}  // namespace
}  // namespace ov::mp::tp::tests
