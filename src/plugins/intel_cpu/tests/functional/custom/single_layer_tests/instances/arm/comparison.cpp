// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/comparison.hpp"

#include <array>
#include <limits>
#include <utility>

namespace ov::test::comparison {
namespace {

class ComparisonNaNLayerCPUTest : public ComparisonLayerCPUTest {
protected:
    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        constexpr float nan = std::numeric_limits<float>::quiet_NaN();
        // NaN on either side and on both, followed by ordered pairs. The odd length moves each pair through all lanes.
        constexpr std::array<std::pair<float, float>, 7> pairs{
            {{1.f, nan}, {nan, 1.f}, {nan, nan}, {1.f, 2.f}, {2.f, 1.f}, {1.f, 1.f}, {-1.f, 0.f}}};

        inputs.clear();
        const auto& parameters = function->get_parameters();
        for (size_t i = 0; i < parameters.size(); ++i) {
            ov::Tensor tensor(ov::element::f32, targetInputStaticShapes[i]);
            auto* data = tensor.data<float>();
            for (size_t j = 0; j < tensor.get_size(); ++j) {
                const auto& pair = pairs[j % pairs.size()];
                data[j] = i == 0 ? pair.first : pair.second;
            }
            inputs.emplace(parameters[i], tensor);
        }
    }
};

TEST_P(ComparisonNaNLayerCPUTest, CompareWithRefs) {
    run();
    CheckPluginRelatedResults(compiledModel, std::set<std::string>{"Eltwise", "Subgraph"});
}

const auto f32NaNCases =
    ::testing::Combine(::testing::Values(std::vector<InputShape>{{{}, {{3, 33}}}, {{}, {{3, 33}}}}),
                       ::testing::ValuesIn(comparisonTypes()),
                       ::testing::Values(ov::test::utils::InputLayerType::PARAMETER),
                       ::testing::Values(ov::element::f32),
                       ::testing::Values(ov::element::f32),
                       ::testing::ValuesIn(enforceSnippets()),
                       ::testing::Values(std::optional<ov::test::utils::InputGenerateData>{}));
INSTANTIATE_TEST_SUITE_P(smoke_Comparison_F32NaN,
                         ComparisonNaNLayerCPUTest,
                         f32NaNCases,
                         ComparisonNaNLayerCPUTest::getTestCaseName);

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

}  // namespace
}  // namespace ov::test::comparison
