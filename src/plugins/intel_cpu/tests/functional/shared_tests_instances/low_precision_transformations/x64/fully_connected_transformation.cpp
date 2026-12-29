// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "low_precision_transformations/fully_connected_transformation.hpp"

#include <tuple>
#include <vector>

#include "common_test_utils/test_constants.hpp"
#include "utils/precision_support.h"

using namespace LayerTestsDefinitions;

namespace {
const std::vector<ov::element::Type> netPrecisions = {
        ov::element::f32
};

const std::vector<FullyConnectedShapes> shapes = {
    {
        ov::PartialShape{ 1, 16 },
        ov::PartialShape{ 16, 8 },
        false,
        false
    },
    {
        ov::PartialShape{ 1, 16 },
        ov::PartialShape{ 8, 16 },
        false,
        true
    },
    {
        ov::PartialShape{ 16, 1 },
        ov::PartialShape{ 16, 8 },
        true,
        false
    },
};

const std::vector<FullyConnectedParams> activations = {
    {
        true,  // activation
        false, // per-channel
        true,  // FQ
        false, // bias
        "fullyconnected,relu_original,relu"
    },
    {
        false, // activation
        false, // per-channel
        true,  // FQ
        false, // bias
        "fullyconnected"
    },
    {
        true,  // activation
        true,  // per-channel
        false, // FQ
        false, // bias
        "fullyconnected,relu_original,relu"
    },
    {
        true,  // activation
        false, // per-channel
        true,  // FQ
        true,  // bias
        "fullyconnected/dequantizationmultiply,add,relu"
    },
};

const auto cpuActivations = [] {
    auto values = activations;
    if (!ov::intel_cpu::hasAvx2Support()) {
        for (auto& value : values) {
            if (value.originalLayersNames == "fullyconnected") {
                value.originalLayersNames = "fullyconnected_original,fullyconnected";
            } else if (value.originalLayersNames == "fullyconnected/dequantizationmultiply,add,relu") {
                value.originalLayersNames = "fullyconnected," + value.originalLayersNames;
            }
        }
    }
    return values;
}();

INSTANTIATE_TEST_SUITE_P(smoke_LPT,
                         FullyConnectedTransformation,
                         ::testing::Combine(::testing::ValuesIn(netPrecisions),
                                            ::testing::ValuesIn(shapes),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU),
                                            ::testing::ValuesIn({ov::element::i8 /*, ov::element::u8*/}),
                                            ::testing::ValuesIn(cpuActivations),
                                            ::testing::Values("")),
                         [](const auto& info) {
                             auto originalInfo = info;
                             std::get<4>(originalInfo.param) = activations.at(info.index % activations.size());
                             return FullyConnectedTransformation::getTestCaseName(originalInfo);
                         });
}  // namespace
