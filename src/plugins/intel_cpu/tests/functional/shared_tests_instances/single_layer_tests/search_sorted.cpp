// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "single_op_tests/search_sorted.hpp"

namespace ov {
namespace test {

INSTANTIATE_TEST_SUITE_P(smoke_SearchSortedTest,
                         SearchSortedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(SearchSortedLayerTest::GenerateParams()),
                                            testing::Values(ElementType::f32, ElementType::f16, ElementType::i64, ElementType::u32),
                                            testing::Values(ov::test::utils::DEVICE_CPU)),
                         SearchSortedLayerTest::getTestCaseName);

// An empty sorted sequence must give index 0 for every value, also right after an inference with a non-empty
// sequence (the output must not keep the previous results).
const std::vector<SearchSortedSpecificParams> emptySortedSequenceParams = {
    SearchSortedSpecificParams{InputShape{{}, {{2, 0}}}, InputShape{{}, {{2, 4}}}, false},
    SearchSortedSpecificParams{InputShape{{}, {{2, 0}}}, InputShape{{}, {{2, 4}}}, true},
    SearchSortedSpecificParams{InputShape{{}, {{0}}}, InputShape{{}, {{2, 3}}}, false},
    SearchSortedSpecificParams{InputShape{{2, -1}, {{2, 5}, {2, 0}, {2, 5}}},
                               InputShape{{2, -1}, {{2, 4}, {2, 4}, {2, 4}}},
                               false},
    SearchSortedSpecificParams{InputShape{{2, -1}, {{2, 5}, {2, 0}, {2, 5}}},
                               InputShape{{2, -1}, {{2, 4}, {2, 4}, {2, 4}}},
                               true},
    SearchSortedSpecificParams{InputShape{{2, -1}, {{2, 5}, {2, 0}, {2, 0}}},
                               InputShape{{2, -1}, {{2, 4}, {2, 0}, {2, 4}}},
                               false},
};

INSTANTIATE_TEST_SUITE_P(smoke_SearchSortedTest_EmptySortedSequence,
                         SearchSortedLayerTest,
                         ::testing::Combine(::testing::ValuesIn(emptySortedSequenceParams),
                                            testing::Values(ElementType::f32),
                                            testing::Values(ov::test::utils::DEVICE_CPU)),
                         SearchSortedLayerTest::getTestCaseName);

}  // namespace test
}  // namespace ov
