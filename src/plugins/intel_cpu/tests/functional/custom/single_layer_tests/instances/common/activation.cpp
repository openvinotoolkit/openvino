// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/activation.hpp"
#include "utils/cpu_test_utils.hpp"
#include "utils/filter_cpu_info.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace Activation {

/* ============= Activation (1D) ============= */
const auto basicCases3D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypes())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3D())),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation3D_Eltwise_CPU, ActivationLayerCPUTest, basicCases3D, ActivationLayerCPUTest::getTestCaseName);

const auto basicCasesSnippets3D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic3D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypesSnippets())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3D())),
    ::testing::Values(true)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation3D_Snippets_CPU, ActivationLayerCPUTest, basicCasesSnippets3D, ActivationLayerCPUTest::getTestCaseName);

/* ============= Activation (2D) ============= */
const auto basicCases4D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic4D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypes())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams4D())),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation4D_Eltwise_CPU, ActivationLayerCPUTest, basicCases4D, ActivationLayerCPUTest::getTestCaseName);

const auto basicCasesSnippets4D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic4D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypesSnippets())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams4D())),
    ::testing::Values(true)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation4D_Snippets_CPU, ActivationLayerCPUTest, basicCasesSnippets4D, ActivationLayerCPUTest::getTestCaseName);

/* ============= Activation (5D) ============= */
const auto basicCases5D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic5D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypes())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams5D())),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation5D_Eltwise_CPU, ActivationLayerCPUTest, basicCases5D, ActivationLayerCPUTest::getTestCaseName);

const auto basicCasesSnippets5D = ::testing::Combine(
    ::testing::ValuesIn(static_shapes_to_test_representation(basic5D())),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypesSnippets())),
    ::testing::ValuesIn(netPrc()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(filterCPUSpecificParams(cpuParams5D())),
    ::testing::Values(true)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation5D_Snippets_CPU, ActivationLayerCPUTest, basicCasesSnippets5D, ActivationLayerCPUTest::getTestCaseName);

const auto scalarToVectorSnippetsCases =
    ::testing::Combine(::testing::Values(std::vector<InputShape>{{{1, -1}, {{1, 1}, {1, 29}}}}),
                       ::testing::Values(activationShapes()),
                       ::testing::Values(std::make_pair(utils::ActivationTypes::Abs, std::vector<float>{})),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(emptyCPUSpec),
                       ::testing::Values(true));

INSTANTIATE_TEST_SUITE_P(smoke_Activation_SnippetsScalarToVector,
                         ActivationLayerCPUTest,
                         scalarToVectorSnippetsCases,
                         ActivationLayerCPUTest::getTestCaseName);

const auto dynamicMathBasicCases = ::testing::Combine(
    ::testing::ValuesIn(dynamicMathBasic()),
    ::testing::Values(activationShapes()),
    ::testing::ValuesIn(ov::test::utils::combineParams(activationTypesDynamicMath())),
    ::testing::ValuesIn(netPrecisions()),
    ::testing::Values(ov::element::f32),
    ::testing::Values(ov::element::f32),
    ::testing::ValuesIn(cpuParamsDynamicMath()),
    ::testing::Values(false)
);

INSTANTIATE_TEST_SUITE_P(smoke_Activation5D_dynamicMath_CPU, ActivationLayerCPUTest, dynamicMathBasicCases, ActivationLayerCPUTest::getTestCaseName);

const std::vector<ActivationLayerCPUTestParamSet> mathRoundingCases = [] {
    std::vector<ActivationLayerCPUTestParamSet> cases;
    const std::vector<std::vector<InputShape>> shapes = {
        {{{3}, {{3}}}},
        {{{-1}, {{1}, {3}, {256}, {255}, {1}}}},
    };
    for (const auto precision : {ov::element::f16,
                                 ov::element::bf16,
                                 ov::element::f8e4m3,
                                 ov::element::f8e5m2,
                                 ov::element::f4e2m1}) {
        for (const auto activation : {ov::test::utils::ActivationTypes::Cos, ov::test::utils::ActivationTypes::Sin}) {
            for (const auto& shape : shapes) {
                cases.emplace_back(shape,
                                   activationShapes(),
                                   std::make_pair(activation, std::vector<float>{}),
                                   precision,
                                   precision,
                                   ov::element::f32,
                                   CPUSpecificParams({}, {}, {}, {}),
                                   false);
            }
        }
    }
    return cases;
}();

INSTANTIATE_TEST_SUITE_P(smoke_Activation_MathRounding_CPU, ActivationLayerCPUTest,
                        ::testing::ValuesIn(mathRoundingCases), ActivationLayerCPUTest::getTestCaseName);
/* ============= Exp boundary values near ln(FLT_MIN) and ln(FLT_MAX) ============= */
INSTANTIATE_TEST_SUITE_P(
    smoke_ExpBoundary_CPU,
    ExpBoundaryLayerCPUTest,
    ::testing::Combine(
        ::testing::ValuesIn(static_shapes_to_test_representation(std::vector<std::vector<ov::Shape>>{{{1, 5, 5}}})),
        ::testing::Values(activationShapes()),
        ::testing::Values(std::make_pair(ov::test::utils::ActivationTypes::Exp, std::vector<float>{})),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::ValuesIn(filterCPUSpecificParams(cpuParams3D())),
        ::testing::Values(false, true)),
    ExpBoundaryLayerCPUTest::getTestCaseName);

} // namespace Activation
}  // namespace test
}  // namespace ov
