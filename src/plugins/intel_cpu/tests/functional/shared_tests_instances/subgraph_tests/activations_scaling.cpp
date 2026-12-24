// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "subgraph_tests/activations_scaling.hpp"

#include <vector>

#include "common_test_utils/test_constants.hpp"

namespace ov::test {
namespace {

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScaling,
                         ActivationsScalingResidualRMS,
                         ::testing::Combine(::testing::Values(8.F),
                                            ::testing::Bool(),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         ActivationsScalingResidualRMS::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScaling,
                         ActivationsScalingQKV,
                         ::testing::Combine(::testing::Values(InputShape{{-1, 32, 128}, {{1, 32, 128}}}),
                                            ::testing::Values(std::vector<ov::Shape>{{128, 128}, {128, 64}}),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         ActivationsScalingQKV::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScaling,
                         ActivationsScalingFeatureAxisRMS,
                         ::testing::Values(ov::test::utils::DEVICE_CPU),
                         ActivationsScalingFeatureAxisRMS::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScaling,
                         ActivationsScalingF32Norm,
                         ::testing::Values(ov::test::utils::DEVICE_CPU),
                         ActivationsScalingF32Norm::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_ActivationsScaling,
                         ActivationsScalingFakeQuantizeSDPA,
                         ::testing::Values(ov::test::utils::DEVICE_CPU),
                         ActivationsScalingFakeQuantizeSDPA::getTestCaseName);

}  // namespace
}  // namespace ov::test
