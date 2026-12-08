// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "subgraph_tests/stacked_weighted_sum.hpp"

using namespace ov::test;

namespace {
INSTANTIATE_TEST_SUITE_P(smoke_StackedWeightedSum,
                         StackedWeightedSum,
                         ::testing::Combine(::testing::Bool(),
                                            ::testing::Values(ov::element::f32, ov::element::f16),
                                            ::testing::Values(ov::test::utils::DEVICE_GPU)),
                         StackedWeightedSum::getTestCaseName);

}  // namespace
