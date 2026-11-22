// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/pooling.hpp"

#include <cstddef>
#include <vector>

#include "common_test_utils/test_enums.hpp"
#include "gtest/gtest.h"
#include "openvino/core/shape.hpp"
#include "openvino/core/strides.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/util/attr_types.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/single_op/pooling.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"
#include "utils/fusing_test_utils.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace Pooling {

// Alternate shapes whose last CEIL window starts inside and outside the trailing padding.
const std::vector<poolSpecificParams> paramsAvgV14CeilTorchDynamic = {
    {utils::PoolingTypes::AVG,
     {2, 2},
     {2, 2},
     {1, 1},
     {1, 1},
     ov::op::RoundingType::CEIL_TORCH,
     ov::op::PadType::EXPLICIT,
     false},
    {utils::PoolingTypes::AVG,
     {2, 2},
     {2, 2},
     {1, 1},
     {1, 1},
     ov::op::RoundingType::CEIL_TORCH,
     ov::op::PadType::EXPLICIT,
     true},
    {utils::PoolingTypes::AVG,
     {1, 1},
     {2, 2},
     {0, 0},
     {0, 0},
     ov::op::RoundingType::CEIL_TORCH,
     ov::op::PadType::EXPLICIT,
     true},
    {utils::PoolingTypes::AVG,
     {3, 2},
     {2, 2},
     {1, 1},
     {1, 1},
     ov::op::RoundingType::CEIL_TORCH,
     ov::op::PadType::EXPLICIT,
     true},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_AvgPoolV14CeilTorchDynamic_CPU_4D,
    AvgPoolingV14LayerCPUTest,
    ::testing::Combine(::testing::ValuesIn(paramsAvgV14CeilTorchDynamic),
                       ::testing::Values(InputShape{
                           {1, 3, -1, -1},
                           {{1, 3, 4, 4}, {1, 3, 5, 5}, {1, 3, 6, 6}, {1, 3, 7, 7}, {1, 3, 5, 5}, {1, 3, 4, 4}}}),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(false),
                       ::testing::Values(CPUSpecificParams{{}, {}, {}, CPUTestsBase::any_type}),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(ov::AnyMap{}, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)})),
    AvgPoolingV14LayerCPUTest::getTestCaseName);

const std::vector<poolSpecificParams> paramsAvgV14CeilTorchDynamicAcl = {
    {utils::PoolingTypes::AVG,
     {2, 2},
     {2, 2},
     {0, 0},
     {0, 0},
     ov::op::RoundingType::CEIL_TORCH,
     ov::op::PadType::EXPLICIT,
     false},
    {utils::PoolingTypes::AVG,
     {2, 2},
     {2, 2},
     {0, 0},
     {0, 0},
     ov::op::RoundingType::CEIL_TORCH,
     ov::op::PadType::EXPLICIT,
     true},
    {utils::PoolingTypes::AVG,
     {3, 3},
     {2, 2},
     {1, 1},
     {1, 1},
     ov::op::RoundingType::CEIL_TORCH,
     ov::op::PadType::EXPLICIT,
     true},
    {utils::PoolingTypes::AVG,
     {3, 3},
     {1, 1},
     {0, 0},
     {0, 0},
     ov::op::RoundingType::CEIL_TORCH,
     ov::op::PadType::EXPLICIT,
     true},
};

INSTANTIATE_TEST_SUITE_P(
    smoke_AvgPoolV14CeilTorchDynamicAcl_CPU_4D,
    AvgPoolingV14LayerCPUTest,
    ::testing::Combine(::testing::ValuesIn(paramsAvgV14CeilTorchDynamicAcl),
                       ::testing::Values(InputShape{
                           {1, 3, -1, -1},
                           {{1, 3, 4, 4}, {1, 3, 5, 5}, {1, 3, 5, 6}, {1, 3, 6, 5}, {1, 3, 7, 7}, {1, 3, 4, 4}}}),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(false),
                       ::testing::Values(CPUSpecificParams{{}, {}, {}, "acl"}),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(ov::AnyMap{}, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)})),
    AvgPoolingV14LayerCPUTest::getTestCaseName);

// SAME with unit dilation and kernel >= stride cannot drop the last CEIL window.
const std::vector<poolSpecificParams> paramsAvgV14CeilTorchSame = [] {
    std::vector<poolSpecificParams> params;
    for (const auto pad : {ov::op::PadType::SAME_UPPER, ov::op::PadType::SAME_LOWER}) {
        for (std::size_t stride : {1, 2, 3}) {
            for (bool excludePad : {false, true}) {
                params.emplace_back(utils::PoolingTypes::AVG,
                                    ov::Shape{3},
                                    ov::Strides{stride},
                                    ov::Shape{0},
                                    ov::Shape{0},
                                    ov::op::RoundingType::CEIL_TORCH,
                                    pad,
                                    excludePad);
            }
        }
    }
    return params;
}();

INSTANTIATE_TEST_SUITE_P(
    smoke_AvgPoolV14CeilTorchSameAcl_CPU_3D,
    AvgPoolingV14LayerCPUTest,
    ::testing::Combine(::testing::ValuesIn(paramsAvgV14CeilTorchSame),
                       ::testing::Values(InputShape{
                           {1, 3, -1},
                           {{1, 3, 1}, {1, 3, 2}, {1, 3, 3}, {1, 3, 4}, {1, 3, 7}, {1, 3, 8}, {1, 3, 1}}}),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(false),
                       ::testing::Values(CPUSpecificParams{{}, {}, {}, "acl"}),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(ov::AnyMap{}, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)})),
    AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_AvgPoolV14CeilTorchSameFallback_CPU_3D,
    AvgPoolingV14LayerCPUTest,
    ::testing::Combine(
        ::testing::Values(poolSpecificParams{utils::PoolingTypes::AVG,
                                             {2},
                                             {3},
                                             {0},
                                             {0},
                                             ov::op::RoundingType::CEIL_TORCH,
                                             ov::op::PadType::SAME_UPPER,
                                             true},
                          poolSpecificParams{utils::PoolingTypes::AVG,
                                             {2},
                                             {3},
                                             {0},
                                             {0},
                                             ov::op::RoundingType::CEIL_TORCH,
                                             ov::op::PadType::SAME_LOWER,
                                             true}),
        ::testing::Values(InputShape{{1, 3, -1}, {{1, 3, 2}, {1, 3, 3}, {1, 3, 4}, {1, 3, 7}, {1, 3, 8}, {1, 3, 3}}}),
        ::testing::Values(ov::element::f32),
        ::testing::Values(false),
        ::testing::Values(CPUSpecificParams{{}, {}, {}, "ref_any"}),
        ::testing::Values(emptyFusingSpec),
        ::testing::Values(ov::AnyMap{}, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)})),
    AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_AvgPoolDivisor_CPU,
    AvgPoolingV14DivisorCPUTest,
    ::testing::Values(avgPoolDivisorParams{{2, 2},
                                           {1, 1},
                                           {1, 1},
                                           {{1, 1, 4, 4}, {1, 1, 5, 5}, {1, 1, 6, 6}, {1, 1, 7, 7}, {1, 1, 4, 4}},
                                           {{1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 4, 4}, {1, 1, 4, 4}, {1, 1, 3, 3}},
                                           {0.25F, 4.0F / 9.0F, 0.25F, 4.0F / 9.0F, 0.25F},
                                           {3, 3}},
                      avgPoolDivisorParams{{3, 3},
                                           {1, 1},
                                           {1, 1},
                                           {{1, 1, 6, 6}, {1, 1, 8, 8}, {1, 1, 6, 6}},
                                           {{1, 1, 3, 3}, {1, 1, 3, 3}, {1, 1, 3, 3}},
                                           {0.25F, 1.0F, 0.25F},
                                           {3, 3}},
                      avgPoolDivisorParams{{3},
                                           {3},
                                           {1},
                                           {{1, 1, 4}, {1, 1, 7}, {1, 1, 4}},
                                           {{1, 1, 3}, {1, 1, 4}, {1, 1, 3}},
                                           {0.5F, 0.5F, 0.5F},
                                           {3}},
                      avgPoolDivisorParams{{3, 3},
                                           {3, 1},
                                           {1, 3},
                                           {{1, 1, 4, 4}, {1, 1, 7, 7}, {1, 1, 4, 4}},
                                           {{1, 1, 3, 2}, {1, 1, 4, 3}, {1, 1, 3, 2}},
                                           {1.0F / 3.0F, 1.0F / 3.0F, 1.0F / 3.0F},
                                           {3, 3}},
                      avgPoolDivisorParams{{1, 3},
                                           {0, 1},
                                           {1, 1},
                                           {{1, 1, 1, 6}, {1, 1, 0, 6}, {1, 1, 1, 6}},
                                           {{1, 1, 1, 3}, {1, 1, 1, 3}, {1, 1, 1, 3}},
                                           {0.5F, 0.0F, 0.5F},
                                           {1, 3}}));

INSTANTIATE_TEST_SUITE_P(
    smoke_AvgPoolFixedSpatialAcl_CPU_3D,
    AvgPoolingV14LayerCPUTest,
    ::testing::Combine(::testing::Values(poolSpecificParams{utils::PoolingTypes::AVG,
                                                            {3},
                                                            {3},
                                                            {1},
                                                            {1},
                                                            ov::op::RoundingType::CEIL_TORCH,
                                                            ov::op::PadType::EXPLICIT,
                                                            true}),
                       ::testing::Values(InputShape{{-1, 3, 7}, {{1, 3, 7}, {2, 3, 7}, {4, 3, 7}, {1, 3, 7}}}),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(false),
                       ::testing::Values(CPUSpecificParams{{}, {}, {}, "acl"}),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(ov::AnyMap{}, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)})),
    AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_AvgPoolFixedSpatialFallback_CPU_3D,
    AvgPoolingV14LayerCPUTest,
    ::testing::Combine(::testing::Values(poolSpecificParams{utils::PoolingTypes::AVG,
                                                            {3},
                                                            {3},
                                                            {1},
                                                            {1},
                                                            ov::op::RoundingType::CEIL_TORCH,
                                                            ov::op::PadType::EXPLICIT,
                                                            true}),
                       ::testing::Values(InputShape{{-1, 3, 8}, {{1, 3, 8}, {2, 3, 8}, {1, 3, 8}}}),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(false),
                       ::testing::Values(CPUSpecificParams{{}, {}, {}, CPUTestsBase::any_type}),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(ov::AnyMap{}, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)})),
    AvgPoolingV14LayerCPUTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_AvgPoolFixedSpatialSameAcl_CPU_3D,
    AvgPoolingV14LayerCPUTest,
    ::testing::Combine(::testing::Values(poolSpecificParams{utils::PoolingTypes::AVG,
                                                            {2},
                                                            {3},
                                                            {0},
                                                            {0},
                                                            ov::op::RoundingType::CEIL_TORCH,
                                                            ov::op::PadType::SAME_UPPER,
                                                            true},
                                         poolSpecificParams{utils::PoolingTypes::AVG,
                                                            {2},
                                                            {3},
                                                            {0},
                                                            {0},
                                                            ov::op::RoundingType::CEIL_TORCH,
                                                            ov::op::PadType::SAME_LOWER,
                                                            true}),
                       ::testing::Values(InputShape{{-1, 3, 4}, {{1, 3, 4}, {2, 3, 4}, {1, 3, 4}}}),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(false),
                       ::testing::Values(CPUSpecificParams{{}, {}, {}, "acl"}),
                       ::testing::Values(emptyFusingSpec),
                       ::testing::Values(ov::AnyMap{}, ov::AnyMap{ov::hint::inference_precision(ov::element::f32)})),
    AvgPoolingV14LayerCPUTest::getTestCaseName);

const std::vector<maxPoolV8SpecificParams>& paramsMaxV144D_2x2kernel = {
        maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {1, 1}, {0, 0}, {0, 0},
                                                          ov::element::Type_t::i32, 0,
                                                          ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_UPPER },
        maxPoolV8SpecificParams{ {2, 2}, {2, 2}, {1, 1}, {0, 0}, {0, 0},
                                                          ov::element::Type_t::i32, 0,
                                                          ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::SAME_LOWER }
};

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_4D_2x2Kernel, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV144D_2x2kernel),
                                 ::testing::ValuesIn(inputShapes4D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::ValuesIn(filterCPUInfo(vecCpuConfigsFusing_4D())),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

const std::vector<maxPoolV8SpecificParams>& paramsMaxV144D_non2x2kernel = {
            maxPoolV8SpecificParams{ {11, 7}, {2, 2}, {1, 1}, {2, 2}, {2, 2},
                                                            ov::element::Type_t::i32, 0,
                                                            ov::op::RoundingType::CEIL_TORCH, ov::op::PadType::EXPLICIT},
};

//The test checks that fallback to nGraph works for ACL non-supported cases
INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV14_CPU_4D_non2x2Kernel_ref, MaxPoolingV14LayerCPUTest,
                         ::testing::Combine(
                                 ::testing::ValuesIn(paramsMaxV144D_non2x2kernel),
                                 ::testing::ValuesIn(inputShapes4D()),
                                 ::testing::ValuesIn((inpOutPrecision())),
                                 ::testing::Values(CPUSpecificParams{{}, {}, {"ref_any"}, "ref_any"}),
                                 ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV14LayerCPUTest::getTestCaseName);

// ACL pooling ignores dilation. With kernel 2, stride 2, dilation 2 the dilated and undilated output sizes
// are equal for these inputs (5 and 9), so the output-shape check alone used to pick ACL and give wrong values.
const std::vector<maxPoolV8SpecificParams> paramsMaxV84D_dilation = {
    maxPoolV8SpecificParams{{2, 2},
                            {2, 2},
                            {2, 2},
                            {0, 0},
                            {0, 0},
                            ov::element::Type_t::i32,
                            0,
                            ov::op::RoundingType::FLOOR,
                            ov::op::PadType::EXPLICIT},
};

INSTANTIATE_TEST_SUITE_P(smoke_MaxPoolV8_CPU_4D_Dilation_ref,
                         MaxPoolingV8LayerCPUTest,
                         ::testing::Combine(::testing::ValuesIn(paramsMaxV84D_dilation),
                                            ::testing::Values(InputShape{{}, {{1, 3, 5, 5}}},
                                                              InputShape{{}, {{1, 3, 9, 9}}}),
                                            ::testing::Values(ElementType::f32),
                                            ::testing::Values(CPUSpecificParams{{}, {}, {"ref_any"}, "ref_any"}),
                                            ::testing::Values(CPUTestUtils::empty_plugin_config)),
                         MaxPoolingV8LayerCPUTest::getTestCaseName);

}  // namespace Pooling
}  // namespace test
}  // namespace ov
