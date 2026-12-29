// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/extremum.hpp"

#include <set>

#include "custom/single_layer_tests/classes/comparison.hpp"

namespace ov::test::extremum {
namespace {

class ExtremumLayerI32CPUTest : public ExtremumLayerCPUTest {
protected:
    void SetUp() override {
        ExtremumLayerCPUTest::SetUp();
        // These i32 operations must match the reference exactly.
        abs_threshold = rel_threshold = 0;
        selectedType = "jit_i32";
    }

    void generate_inputs(const std::vector<ov::Shape>& shapes) override {
        const auto extremum = std::get<1>(GetParam());
        const auto window =
            extremum == utils::MinMaxOpType::MINIMUM ? comparison::i32WindowNearMax : comparison::i32WindowNearMin;
        comparison::generate_i32_inputs(*function, shapes, window, inputs);
    }

    void validate() override {
        ExtremumLayerCPUTest::validate();
        if (std::get<6>(GetParam())) {
            CheckNumberOfNodesWithType(compiledModel, "Subgraph", 1);
        }
        CheckPluginRelatedResults(compiledModel, std::set<std::string>{"Eltwise", "Subgraph"});
    }
};

TEST_P(ExtremumLayerI32CPUTest, CompareWithRefs) {
    run();
}

// Scalar, vector and dynamic execution are covered by the existing suites; use a tail and a broadcast here.
const std::vector<std::vector<InputShape>> i32ExtremumShapes = {
    {{{}, {{1, 29}}}, {{}, {{1, 29}}}},
    {{{}, {{2, 29}}}, {{}, {{1, 1}}}},
};

const auto i32ExtremumParams = ::testing::Combine(::testing::ValuesIn(i32ExtremumShapes),
                                                  ::testing::ValuesIn(extremumTypes()),
                                                  ::testing::Values(ov::element::i32),
                                                  ::testing::Values(ov::element::i32),
                                                  ::testing::Values(ov::element::i32),
                                                  ::testing::Values(CPUTestUtils::emptyCPUSpec),
                                                  ::testing::Values(false, true));

INSTANTIATE_TEST_SUITE_P(smoke_Extremum_I32Exact_ARM64,
                         ExtremumLayerI32CPUTest,
                         i32ExtremumParams,
                         ExtremumLayerI32CPUTest::getTestCaseName);

}  // namespace
}  // namespace ov::test::extremum
