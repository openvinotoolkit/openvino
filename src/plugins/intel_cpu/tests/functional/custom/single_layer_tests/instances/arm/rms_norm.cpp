// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/rms_norm.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace RMSNorm {
const auto cpuSpec = CPUSpecificParams{{}, {}, {"ref"}, "ref"};

const std::vector<std::vector<InputShape>> shapes{
    // normal: exercises the 16-wide main loop, the 4-wide loop and the scalar tail
    {
        // data shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, 1024 + 16 + 1},
            {ov::Shape{1, 8, 1024 + 16 + 1}, ov::Shape{2, 3, 1024 + 16 + 1}}}
        },
        // scale shape
        {ov::test::InputShape{ov::PartialShape{1024 + 16 + 1},
            {ov::Shape{1024 + 16 + 1}, ov::Shape{1024 + 16 + 1}}}
        },
    },
    // small data size
    {
        // data shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, 31},
            {ov::Shape{1, 8, 31}, ov::Shape{2, 3, 31}}}
        },
        // scale shape
        {ov::test::InputShape{ov::PartialShape{31},
            {ov::Shape{31}, ov::Shape{31}}}
        },
    },
    // tiny rows: tail-only path
    {
        // data shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, 3},
            {ov::Shape{1, 8, 3}, ov::Shape{2, 3, 3}}}
        },
        // scale shape
        {ov::test::InputShape{ov::PartialShape{3},
            {ov::Shape{3}, ov::Shape{3}}}
        },
    },
    // scale is scalar
    {
        // data shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, 1094},
            {ov::Shape{1, 8, 1094}, ov::Shape{2, 3, 1094}}}
        },
        // scale shape
        {ov::test::InputShape{ov::PartialShape{1},
            {ov::Shape{1}, ov::Shape{1}}}
        },
    },
};

// decomposition path: a [1,8,64] gain is not a vector, and the decomposition needs the gain at the data precision
const std::vector<std::vector<InputShape>> decomposedShapes{
    {
        // data shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, 64},
            {ov::Shape{1, 8, 64}}}
        },
        // scale shape
        {ov::test::InputShape{ov::PartialShape{1, 8, 64},
            {ov::Shape{1, 8, 64}}}
        },
    },
};

// no scale: data shape only
const std::vector<std::vector<InputShape>> noScaleShapes{
    {
        {ov::test::InputShape{ov::PartialShape{-1, -1, 1024 + 16 + 1},
            {ov::Shape{1, 8, 1024 + 16 + 1}, ov::Shape{2, 3, 1024 + 16 + 1}}}
        },
    },
    {
        {ov::test::InputShape{ov::PartialShape{-1, -1, 31},
            {ov::Shape{1, 8, 31}, ov::Shape{2, 3, 31}}}
        },
    },
};

static std::vector<RMSNormCPUTestParams> params() {
    std::vector<RMSNormCPUTestParams> res;
    for (const auto prc : {ElementType::f32, ElementType::f16}) {
        for (const auto& shape : shapes) {
            for (const auto scale_prc : {ElementType::f32, ElementType::f16}) {
                res.emplace_back(prc, scale_prc, shape, ov::test::utils::DEVICE_CPU, cpuSpec);
            }
        }
        for (const auto& shape : decomposedShapes) {
            res.emplace_back(prc, prc, shape, ov::test::utils::DEVICE_CPU, cpuSpec);
        }
        for (const auto& shape : noScaleShapes) {
            res.emplace_back(prc, ElementType::f32, shape, ov::test::utils::DEVICE_CPU, cpuSpec);
        }
    }
    return res;
}

INSTANTIATE_TEST_SUITE_P(smoke_RMSNorm_CPU,
                         RMSNormLayerCPUTest,
                         testing::ValuesIn(params()),
                         RMSNormLayerCPUTest::getTestCaseName);

}  // namespace RMSNorm
}  // namespace test
}  // namespace ov
