// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/comparison.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
namespace comparison {
namespace {

const auto i32WithParameterCases = ::testing::Combine(::testing::ValuesIn(inShapesWithParameter()),
                                                      ::testing::ValuesIn(comparisonTypes()),
                                                      ::testing::Values(ov::test::utils::InputLayerType::PARAMETER),
                                                      ::testing::Values(ov::element::i32),
                                                      ::testing::Values(ov::element::f32),
                                                      ::testing::ValuesIn(enforceSnippets()),
                                                      ::testing::ValuesIn(i32Windows()));
INSTANTIATE_TEST_SUITE_P(smoke_Comparison_I32Exact_WithParameter,
                         ComparisonLayerCPUTest,
                         i32WithParameterCases,
                         ComparisonLayerCPUTest::getTestCaseName);

const auto i32WithConstantCases = ::testing::Combine(::testing::ValuesIn(inShapesWithConstant()),
                                                     ::testing::ValuesIn(comparisonTypes()),
                                                     ::testing::Values(ov::test::utils::InputLayerType::CONSTANT),
                                                     ::testing::Values(ov::element::i32),
                                                     ::testing::Values(ov::element::f32),
                                                     ::testing::ValuesIn(enforceSnippets()),
                                                     ::testing::ValuesIn(i32Windows()));
INSTANTIATE_TEST_SUITE_P(smoke_Comparison_I32Exact_WithConstant,
                         ComparisonLayerCPUTest,
                         i32WithConstantCases,
                         ComparisonLayerCPUTest::getTestCaseName);

/* ============= Comparison with NaN and inf ============= */
// Every comparison with NaN is false, except NotEqual. Each input repeats the pattern so that NaN lands in every
// vector lane and in the tail.
class ComparisonNanLayerCPUTest : public ComparisonLayerCPUTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        ComparisonLayerCPUTest::generate_inputs(targetInputStaticShapes);
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        const auto inf = std::numeric_limits<float>::infinity();
        const std::vector<std::vector<float>> patterns{
            {nan, 1.0f, nan, -nan, inf, -inf, nan, inf, 0.0f, -inf, nan},
            {1.0f, nan, nan, 2.0f, inf, -inf, inf, nan, -0.0f, nan, -inf},
        };
        const auto& params = function->get_parameters();
        for (size_t i = 0; i < params.size(); ++i) {
            auto& tensor = inputs.at(params[i]);
            auto* data = tensor.data<float>();
            const auto& pattern = patterns[i % patterns.size()];
            for (size_t j = 0; j < tensor.get_size(); ++j) {
                data[j] = pattern[j % pattern.size()];
            }
        }
    }
};

TEST_P(ComparisonNanLayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, std::set<std::string>{"Eltwise", "Subgraph"});
}

const std::vector<std::vector<InputShape>> nanShapes{
    {{{}, {{2, 37}}}, {{}, {{2, 37}}}},
    {{{}, {{3, 7}}}, {{}, {{3, 7}}}},
};

INSTANTIATE_TEST_SUITE_P(smoke_Comparison_Nan, ComparisonNanLayerCPUTest,
    ::testing::Combine(
        ::testing::ValuesIn(nanShapes),
        ::testing::ValuesIn(comparisonTypes()),
        ::testing::Values(ov::test::utils::InputLayerType::PARAMETER),
        ::testing::Values(ov::element::f32),
        ::testing::Values(ov::element::f32),
        ::testing::ValuesIn(enforceSnippets()),
        ::testing::Values(std::nullopt)),
    ComparisonNanLayerCPUTest::getTestCaseName);

}  // namespace
}  // namespace comparison
}  // namespace test
}  // namespace ov
