// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "low_precision_transformations/reduce_mean_transformation.hpp"

#include <gtest/gtest.h>

#include <vector>

#include "utils/precision_support.h"

using namespace LayerTestsDefinitions;

namespace {
const std::vector<ov::element::Type> netPrecisions = {
        ov::element::f32
};

const std::vector<LayerTestsDefinitions::ReduceMeanTransformationParam> params = {
    {
        { 256ul, ov::Shape{ 1, 1, 1, 1 }, { 0.f }, { 1.27f }, { 0.f }, { 1.27f } },
        {},
        {},
        {{ 2, 3 }, true},
        {},
        "Output_original",
        "u8"
    },
    {
        { 256ul, ov::Shape{ 1, 1, 1, 1 }, { -128.f }, { 1.27f }, { 0.f }, { 255.f }, ov::element::f32 },
        { ov::element::u8 },
        {
            { ov::element::f32 },
            { 128.f },
            { 0.01f }
        },
        {{ 2, 3 }, true},
        {},
        "Output_original",
        "u8"
    },
    {
        { 256ul, ov::Shape{ 1, 1, 1, 1 }, { -128.f }, { 1.27f }, { 0.f }, { 255.f }, ov::element::f32 },
        { ov::element::u8 },
        {
            { ov::element::f32 },
            {},
            { 0.01f }
        },
        {{ 2, 3 }, true},
        {},
        "Output_original",
        "u8"
    },
    {
        { 256ul, ov::Shape{ 1, 1, 1, 1 }, { 0.f }, { 255.f }, { 0.f }, { 127.f } },
        {},
        {},
        {{ 2, 3 }, false},
        {},
        "Output_original",
        "u8"
    },
    {
        { 256ul, ov::Shape{ 1, 1, 1, 1 }, { 0.f }, { 255.f }, { 0.f }, { 127.f } },
        {},
        {},
        {{ 1 }, true},
        {},
        "Output_original",
        "u8"
    },
    {
        { 256ul, ov::Shape{ 1, 1, 1, 1 }, { 0.f }, { 255.f }, { 0.f }, { 127.f } },
        {},
        {},
        {{ 1 }, false},
        {},
        "Output_original",
        "u8"
    },
    {
        {
            256ul, ov::Shape{ 1, 3, 1, 1 },
            { -127.f, -127.f, -127.f },
            { 128.f, 128.f, 128.f },
            { 0.f, 0.f, 0.f },
            { 255.f, 25.5f, 2.55f }
        },
        {},
        {},
        {{ 2, 3 }, true},
        {},
        "Output_original",
        "u8"
    },
    {
        {
            256ul, ov::Shape{ 1, 3, 1, 1 },
            { -127.f, -127.f, -127.f },
            { 128.f, 128.f, 128.f },
            { 0.f, 0.f, 0.f },
            { 255.f, 25.5f, 2.55f }
        },
        {},
        {},
        {{2, 3}, false},
        {},
        "Output_original",
        "u8"
    },
    {
        {
            256ul, ov::Shape{ 1, 3, 1, 1 },
            { -127.f, -127.f, -127.f },
            { 128.f, 128.f, 128.f },
            { 0.f, 0.f, 0.f },
            { 255.f, 25.5f, 2.55f }
        },
        {},
        {},
        {{0, 1}, true},
        {},
        "Output",
        "f32"
    },
    {
        {
            256ul, ov::Shape{ 1, 3, 1, 1 },
            { -127.f, -127.f, -127.f },
            { 128.f, 128.f, 128.f },
            { 0.f, 0.f, 0.f },
            { 255.f, 25.5f, 2.55f }
        },
        {},
        {},
        {{0, 1}, false},
        {},
        "Output",
        "f32"
    },
};

const auto cpuParams = [] {
    auto values = params;
    if (!ov::intel_cpu::hasAvx2Support()) {
        for (auto& value : values) {
            if (value.expectedKernelType == "u8") {
                value.expectedKernelType = "f32";
            }
        }
    }
    return values;
}();

INSTANTIATE_TEST_SUITE_P(smoke_LPT, ReduceMeanTransformation,
    ::testing::Combine(
        ::testing::ValuesIn(netPrecisions),
        ::testing::Values(ov::PartialShape({ 1, 3, 10, 10 })),
        ::testing::Values(ov::test::utils::DEVICE_CPU),
        ::testing::ValuesIn(cpuParams)),
    ReduceMeanTransformation::getTestCaseName);
}  // namespace
