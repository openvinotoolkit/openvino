// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/subgraph_tests/src/classes/eltwise_chain.hpp"

#include <vector>

using namespace CPUTestUtils;

namespace ov {
namespace test {
using namespace ov::test::utils;
using namespace ov::test::eltwise_chain;

namespace {

// An 8-bit SquaredDifference is computed in i32 by the snippets kernel.
// The parameters are in [10, 20), so the result never leaves the 8-bit range.
// The chain must run as a snippets Subgraph: the Eltwise node would leave the emitter untested.
class EltwiseChainSnippetsTest : public EltwiseChainTest {
protected:
    void validate() override {
        EltwiseChainTest::validate();
        CheckNumberOfNodesWithType(compiledModel, "Subgraph", 1);
    }
};

TEST_P(EltwiseChainSnippetsTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChain_SquaredDifference_8bit,
                         EltwiseChainSnippetsTest,
                         ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inputShapes())),
                                            ::testing::Values(InputLayerType::PARAMETER),
                                            ::testing::Values(std::vector<ElementType>(4, ElementType::i8),
                                                              std::vector<ElementType>(4, ElementType::u8)),
                                            ::testing::Values(std::vector<EltwiseChainOp>{EltwiseTypes::SQUARED_DIFF}),
                                            ::testing::Values(PostNode::EMPTY),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         EltwiseChainTest::getTestCaseName);

}  // namespace
}  // namespace test
}  // namespace ov
