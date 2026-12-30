// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/subgraph_tests/src/classes/eltwise_chain.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/squared_difference.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/system_conf.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
using namespace ov::test::utils;
using namespace ov::test::eltwise_chain;

namespace {

TEST(EltwiseI32Reference, SquaredDifferenceWithBroadcast) {
    const std::vector<int32_t> inputValues{16777217, -16777217, 20000003, 16777218, -16777218, 19999996};
    const std::vector<int32_t> otherValues{16777216, -16777216, 20000000};
    const std::vector<int32_t> expectedValues{1, 1, 9, 4, 4, 16};
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{2, 3});
    const auto other = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 3});
    const auto result = std::make_shared<ov::op::v0::SquaredDifference>(input, other);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input, other});
    ov::Core core;
    auto compiled = core.compile_model(model, ov::test::utils::DEVICE_CPU);
    auto request = compiled.create_infer_request();
    auto inputTensor = request.get_input_tensor(0);
    auto otherTensor = request.get_input_tensor(1);
    std::copy(inputValues.begin(), inputValues.end(), inputTensor.data<int32_t>());
    std::copy(otherValues.begin(), otherValues.end(), otherTensor.data<int32_t>());
    request.infer();
    const auto output = request.get_output_tensor();
    const auto* actual = output.data<const int32_t>();
    EXPECT_EQ(std::vector<int32_t>(actual, actual + output.get_size()), expectedValues);
}

TEST(EltwiseI32Reference, ArithmeticWithBroadcast) {
    const std::vector<int32_t> inputValues{16777217, -16777217, std::numeric_limits<int32_t>::max(),
                                           std::numeric_limits<int32_t>::min(), 1073741824, 3};
    const std::vector<int32_t> otherValues{1, -1, 2};
    const std::vector<std::vector<int32_t>> expectedValues{
        {16777218, -16777218, -2147483647, -2147483647, 1073741823, 5},
        {16777216, -16777216, 2147483645, 2147483647, 1073741825, 1},
        {16777217, 16777217, -2, std::numeric_limits<int32_t>::min(), -1073741824, 6}};

    for (size_t operation = 0; operation < expectedValues.size(); ++operation) {
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{2, 3});
        const auto other = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 3});
        std::shared_ptr<ov::Node> result;
        if (operation == 0) {
            result = std::make_shared<ov::op::v1::Add>(input, other);
        } else if (operation == 1) {
            result = std::make_shared<ov::op::v1::Subtract>(input, other);
        } else {
            result = std::make_shared<ov::op::v1::Multiply>(input, other);
        }
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{input, other});
        ov::Core core;
        auto compiled = core.compile_model(model, ov::test::utils::DEVICE_CPU);
        auto request = compiled.create_infer_request();
        auto inputTensor = request.get_input_tensor(0);
        auto otherTensor = request.get_input_tensor(1);
        std::copy(inputValues.begin(), inputValues.end(), inputTensor.data<int32_t>());
        std::copy(otherValues.begin(), otherValues.end(), otherTensor.data<int32_t>());
        request.infer();
        const auto output = request.get_output_tensor();
        const auto* actual = output.data<const int32_t>();
        EXPECT_EQ(std::vector<int32_t>(actual, actual + output.get_size()), expectedValues[operation]);
    }
}

// An i32 comparison is fused into a chain of i32 arithmetic operations.
// x64 only until the ARM64 and RISC-V i32 comparisons are exact (#39337).
std::vector<std::vector<EltwiseChainOp>> eltwiseOpsComparison() {
    std::vector<std::vector<EltwiseChainOp>> ops;
    for (const auto comparison : {ComparisonTypes::EQUAL,
                                  ComparisonTypes::NOT_EQUAL,
                                  ComparisonTypes::GREATER,
                                  ComparisonTypes::GREATER_EQUAL,
                                  ComparisonTypes::LESS,
                                  ComparisonTypes::LESS_EQUAL}) {
        ops.push_back({EltwiseTypes::ADD, EltwiseTypes::SUBTRACT, comparison});
    }
    return ops;
}

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChain_Comparison,
                         EltwiseChainTest,
                         ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inputShapes())),
                                            ::testing::Values(InputLayerType::CONSTANT, InputLayerType::PARAMETER),
                                            ::testing::Values(std::vector<ElementType>(4, ElementType::i32)),
                                            ::testing::ValuesIn(eltwiseOpsComparison()),
                                            ::testing::Values(PostNode::EMPTY),
                                            ::testing::Values(ov::element::dynamic),
                                            ::testing::Values(ov::test::utils::DEVICE_CPU)),
                         EltwiseChainTest::getTestCaseName);

// An 8-bit SquaredDifference is computed in i32 by the snippets kernel.
// The parameters are in [10, 20), so the result never leaves the 8-bit range.
// On AVX2 and newer the chain must run as a snippets Subgraph to test the emitter.
class EltwiseChainSnippetsTest : public EltwiseChainTest {
protected:
    void validate() override {
        EltwiseChainTest::validate();
        const bool snippetsAvailable = ov::with_cpu_x86_avx2();
        CheckNumberOfNodesWithType(compiledModel, "Subgraph", snippetsAvailable ? 1 : 0);
        if (!snippetsAvailable) {
            CheckNumberOfNodesWithType(compiledModel, "Eltwise", 1);
        }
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
