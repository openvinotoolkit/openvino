// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "subgraph_tests/stacked_weighted_sum.hpp"

using namespace ov::test;

namespace {
const std::vector<InputShape> part_shapes = {
    {{1, 64, 32}, {{1, 64, 32}}},
    {{-1, -1, 32}, {{1, 64, 32}, {2, 16, 32}, {1, 8, 32}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_StackedWeightedSum,
                         StackedWeightedSum,
                         ::testing::Combine(::testing::ValuesIn(part_shapes),
                                            ::testing::Bool(),
                                            ::testing::Values(ov::element::f32, ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         StackedWeightedSum::getTestCaseName);

}  // namespace