// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/single_layer_tests/classes/activation.hpp"

#include <set>

#include "custom/single_layer_tests/classes/comparison.hpp"

namespace ov::test::Activation {
namespace {

class ActivationLayerI32CPUTest : public ActivationLayerCPUTest {
protected:
    void SetUp() override {
        ActivationLayerCPUTest::SetUp();
        // These i32 operations must match the reference exactly.
        abs_threshold = rel_threshold = 0;
        selectedType = "jit_i32";
    }

    void generate_inputs(const std::vector<ov::Shape>& shapes) override {
        const auto activation = std::get<2>(GetParam()).first;
        const auto window = activation == utils::ActivationTypes::Floor ? comparison::i32WindowAtPositiveF32Boundary
                                                                        : comparison::i32WindowAtNegativeF32Boundary;
        comparison::generate_i32_inputs(*function, shapes, window, inputs);
    }

    void validate() override {
        ActivationLayerCPUTest::validate();
        if (std::get<7>(GetParam())) {
            CheckNumberOfNodesWithType(compiledModel, "Subgraph", 1);
        }
        CheckPluginRelatedResults(compiledModel, std::set<std::string>{"Eltwise", "Subgraph"});
    }
};

TEST_P(ActivationLayerI32CPUTest, CompareWithRefs) {
    run();
}

// Scalar and full-vector execution are covered by the existing suites; the exact i32 cases use a tail and dynamic
// input.
const std::vector<std::vector<InputShape>> i32ActivationShapes = {
    {{{}, {{1, 29}}}},
    {{{-1, -1}, {{1, 29}, {3, 4}, {5, 1}}}},
};

const auto i32ActivationParams =
    ::testing::Combine(::testing::ValuesIn(i32ActivationShapes),
                       ::testing::Values(activationShapes()),
                       ::testing::Values(std::make_pair(utils::ActivationTypes::Abs, std::vector<float>{}),
                                         std::make_pair(utils::ActivationTypes::Negative, std::vector<float>{}),
                                         std::make_pair(utils::ActivationTypes::Floor, std::vector<float>{})),
                       ::testing::Values(ov::element::i32),
                       ::testing::Values(ov::element::i32),
                       ::testing::Values(ov::element::i32),
                       ::testing::Values(CPUTestUtils::emptyCPUSpec),
                       ::testing::Values(false, true));

INSTANTIATE_TEST_SUITE_P(smoke_Activation_I32Exact_ARM64,
                         ActivationLayerI32CPUTest,
                         i32ActivationParams,
                         ActivationLayerI32CPUTest::getTestCaseName);

}  // namespace
}  // namespace ov::test::Activation
