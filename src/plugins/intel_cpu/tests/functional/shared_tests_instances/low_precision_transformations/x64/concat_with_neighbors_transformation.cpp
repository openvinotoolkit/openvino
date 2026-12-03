// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <tuple>
#include <vector>

#include "common_test_utils/test_constants.hpp"
#include "low_precision_transformations/concat_with_neighbors_graph_transformation.hpp"
#include "utils/precision_support.h"

using namespace LayerTestsDefinitions;

namespace {
const std::vector<ov::element::Type> precisions = {
        ov::element::f32
};

const std::vector<ov::PartialShape> shapes = {
    { 1, 3, 16, 16 },
    { 4, 3, 16, 16 }
};

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         ConcatWithNeighborsGraphTransformation,
                         ::testing::Combine(::testing::ValuesIn(precisions),
                                            ::testing::ValuesIn(shapes),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::Values(ov::intel_cpu::hasAvx2Support()
                                                                  ? "convolution_addition_original"
                                                                  : "convolution_addition"),
                                            ::testing::Values(ov::intel_cpu::hasAvx2Support() ? "u8" : "f32")),
                         [](const auto& info) {
                             auto originalInfo = info;
                             std::get<3>(originalInfo.param) = "convolution_addition_original";
                             std::get<4>(originalInfo.param) = "u8";
                             return ConcatWithNeighborsGraphTransformation::getTestCaseName(originalInfo);
                         });
}  // namespace
