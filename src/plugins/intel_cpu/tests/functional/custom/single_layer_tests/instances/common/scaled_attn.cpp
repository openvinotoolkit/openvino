// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/scaled_attn.hpp"
#include "utils/cpu_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace ScaledAttn {
const auto cpuSpec = CPUSpecificParams{{}, {}, {"ref_any"}, "ref_any"};

const std::vector<std::vector<InputShape>> shapes{
    // normal case, shapes of q,k,v are same
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64},
             ov::Shape{2, 8, 10, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // kv shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64},
             ov::Shape{2, 8, 10, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // attn shape: [B, 1, -1, L0+L1]
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, -1},
            {ov::Shape{1, 1, 1, 100}, ov::Shape{1, 1, 1, 1},
             ov::Shape{2, 1, 1, 10}, ov::Shape{2, 1, 10, 10}}}
        },
    },
    // heads number of kv is 1, attn mask: [B, H, L1, L0+L1]
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // kv shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, 64},
            {ov::Shape{1, 1, 100, 64}, ov::Shape{1, 1, 1, 64}, ov::Shape{2, 1, 10, 64}}}
        },
        // attn shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, -1},
            {ov::Shape{1, 8, 100, 100}, ov::Shape{1, 8, 1, 1}, ov::Shape{2, 8, 10, 10}}}
        },
    },
    // heads number of kv is 1, attn mask: [H, L1, L0+L1]
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, 8, -1, 64},
            {ov::Shape{1, 8, 100, 64}, ov::Shape{1, 8, 1, 64}, ov::Shape{2, 8, 10, 64}}}
        },
        // kv shape
        {ov::test::InputShape{ov::PartialShape{-1, 1, -1, 64},
            {ov::Shape{1, 1, 100, 64}, ov::Shape{1, 1, 1, 64}, ov::Shape{2, 1, 10, 64}}}
        },
        // attn shape
        {ov::test::InputShape{ov::PartialShape{8, -1, -1},
            {ov::Shape{8, 100, 100}, ov::Shape{8, 1, 1}, ov::Shape{8, 10, 10}}}
        },
    },
    // More attention mask broadcast cases
    {
        // q shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, -1, -1},
            {ov::Shape{2, 8, 16, 32}, ov::Shape{2, 8, 16, 32}, ov::Shape{2, 8, 16, 32}}}
        },
        // kv shape
        {ov::test::InputShape{ov::PartialShape{-1, -1, -1, -1},
            {ov::Shape{1, 8, 48, 32}, ov::Shape{1, 8, 48, 32}, ov::Shape{1, 8, 48, 32}}}
        },
        // attn shape
        {ov::test::InputShape{ov::PartialShape{-1, -1},
           {ov::Shape{16, 48},  ov::Shape{16, 1}, ov::Shape{1, 48}}}
        },
    },
};

// Q, K, V and mask shapes. The sequence and head-size tails exercise distinct K/V layouts.
const std::vector<std::vector<InputShape>> fp16_shapes{
    {
        {{-1, 4, -1, 65}, {{2, 4, 33, 65}, {2, 4, 1, 65}}},
        {{-1, 4, -1, 65}, {{2, 4, 65, 65}, {2, 4, 65, 65}}},
        {{-1, 4, -1, 35}, {{2, 4, 65, 35}, {2, 4, 65, 35}}},
        {{-1, 1, -1, -1}, {{2, 1, 33, 65}, {2, 1, 1, 65}}},
    },
    {
        {{-1, 4, -1, 35}, {{2, 4, 33, 35}, {2, 4, 1, 35}}},
        {{-1, 1, -1, 35}, {{2, 1, 65, 35}, {2, 1, 65, 35}}},
        {{-1, 1, -1, 65}, {{2, 1, 65, 65}, {2, 1, 65, 65}}},
        {{-1, 1, -1, -1}, {{2, 1, 33, 65}, {2, 1, 1, 65}}},
    },
};

INSTANTIATE_TEST_SUITE_P(smoke_ScaledAttn_FP16_CPU,
                         ScaledAttnLayerCPUTest,
                         testing::Combine(testing::Values(ElementType::f16),
                                          testing::ValuesIn(fp16_shapes),
                                          testing::Values(true, false),
                                          testing::Values(true, false),
                                          testing::Values(true, false),
                                          testing::Values(ov::test::utils::DEVICE_CPU),
                                          testing::Values(cpuSpec)),
                         ScaledAttnLayerCPUTest::getTestCaseName);

const auto params = testing::Combine(testing::Values(ElementType::f32, ElementType::bf16),
                                                 testing::ValuesIn(shapes),
                                                 testing::Values(true, false),
                                                 testing::Values(true, false),
                                                 testing::Values(true, false),
                                                 testing::Values(ov::test::utils::DEVICE_CPU),
                                                 testing::Values(cpuSpec));

INSTANTIATE_TEST_SUITE_P(smoke_ScaledAttn_CPU,
                         ScaledAttnLayerCPUTest,
                         params,
                         ScaledAttnLayerCPUTest::getTestCaseName);

}  // namespace ScaledAttn
}  // namespace test
}  // namespace ov
