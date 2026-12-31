// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "custom/subgraph_tests/src/classes/eltwise_chain.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/node_builders/eltwise.hpp"
#include "common_test_utils/ov_tensor_utils.hpp"
#include "custom/single_layer_tests/classes/comparison.hpp"
#include "internal_properties.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

using namespace CPUTestUtils;

namespace ov {
namespace test {
using namespace ov::test::utils;
using namespace ov::test::eltwise_chain;

namespace {

std::vector<std::vector<EltwiseChainOp>> eltwiseOpsConvertInt8 = {
        { EltwiseTypes::MULTIPLY },
        { EltwiseTypes::ADD },
        { EltwiseTypes::DIVIDE }
};

INSTANTIATE_TEST_SUITE_P(
    smoke_EltwiseChain_MergeConvert_int8,
    EltwiseChainTest,
    ::testing::Combine(::testing::ValuesIn(static_shapes_to_test_representation(inputShapesConvert())),
                       ::testing::Values(InputLayerType::CONSTANT),
                       ::testing::ValuesIn(inputPrecisionsConvert()),
                       ::testing::ValuesIn(eltwiseOpsConvertInt8),
                       ::testing::Values(PostNode::EMPTY),
                       ::testing::ValuesIn({ov::element::i8, ov::element::u8}),
                       ::testing::Values(ov::test::utils::DEVICE_CPU)),
    EltwiseChainTest::getTestCaseName);

#if defined(OPENVINO_ARCH_ARM64)
const InputShape scalar{{}, {{1, 1}}};
const InputShape vectorShape{{}, {{1, 4}}};
const InputShape tail{{}, {{1, 29}}};
const InputShape broadcast{{}, {{2, 29}}};
const InputShape dynamic{{-1, -1}, {{1, 29}, {3, 29}, {5, 1}, {2, 29}}};
const InputShape dynamicBroadcast{{1, -1}, {{1, 29}, {1, 29}, {1, 1}, {1, 29}}};
const InputShape dynamicScalar{{1, -1}, {{1, 1}}};

const std::vector<ElementType> twoI32Inputs(2, ElementType::i32);
const std::vector<ElementType> threeI32Inputs(3, ElementType::i32);
const std::vector<ElementType> fourI32Inputs(4, ElementType::i32);
const std::vector<EltwiseChainOp> mulAdd{EltwiseTypes::MULTIPLY, EltwiseTypes::ADD};
const std::vector<EltwiseChainOp> addMulAdd{EltwiseTypes::ADD, EltwiseTypes::MULTIPLY, EltwiseTypes::ADD};
const std::vector<EltwiseChainOp> addDivide{EltwiseTypes::ADD, EltwiseTypes::DIVIDE};
const std::vector<EltwiseChainOp> equalOp{ComparisonTypes::EQUAL};
const std::vector<EltwiseChainOp> multiply{EltwiseTypes::MULTIPLY};
const std::vector<EltwiseChainOp> floorOp{EltwiseTypes::FLOOR};

EltwiseChainTuple chain_case(std::vector<InputShape> shapes,
                             std::vector<ElementType> precisions,
                             std::vector<EltwiseChainOp> ops,
                             ElementType conversion = ElementType::dynamic,
                             InputLayerType inputType = InputLayerType::PARAMETER) {
    return {std::move(shapes),
            inputType,
            std::move(precisions),
            std::move(ops),
            PostNode::EMPTY,
            conversion,
            DEVICE_CPU};
}

const std::vector<EltwiseChainTuple> chainCases = {
    chain_case({scalar, scalar, scalar}, threeI32Inputs, mulAdd),
    chain_case({vectorShape, vectorShape, vectorShape}, threeI32Inputs, mulAdd),
    chain_case({tail, tail, tail}, threeI32Inputs, mulAdd),
    chain_case({broadcast, scalar, broadcast}, threeI32Inputs, mulAdd),
    chain_case({dynamic, dynamicBroadcast, dynamic}, threeI32Inputs, mulAdd),
    chain_case({tail, tail, tail, tail}, fourI32Inputs, addMulAdd),
    // Cover the boolean fusion boundary separately from the shared comparison chain.
    chain_case({tail, tail}, twoI32Inputs, equalOp),
    chain_case({tail, tail}, {ElementType::i8, ElementType::i32}, multiply, ElementType::i32),
    chain_case({tail, tail}, {ElementType::u8, ElementType::i32}, multiply, ElementType::i32),
    chain_case({tail, tail}, {ElementType::i32, ElementType::i8}, multiply, ElementType::i32),
    chain_case({tail, tail}, {ElementType::i32, ElementType::u8}, multiply, ElementType::i32),
    chain_case({tail}, {ElementType::f16}, floorOp, ElementType::i32),
    chain_case({tail}, {ElementType::f32}, floorOp, ElementType::i32),
};

const std::vector<EltwiseChainTuple> eltwiseOnlyCases = {
    chain_case({tail, tail, tail}, threeI32Inputs, addDivide),
    chain_case({scalar, scalar}, twoI32Inputs, {EltwiseTypes::ADD}, ElementType::f32),
    chain_case({tail, tail}, twoI32Inputs, {EltwiseTypes::ADD}, ElementType::f32),
};

const auto narrowingCases = [] {
    std::vector<EltwiseChainTuple> cases;
    for (const auto type : {ElementType::i8, ElementType::u8}) {
        cases.push_back(chain_case({dynamicScalar}, {ElementType::i32}, floorOp, type));
        cases.push_back(chain_case({tail, tail}, {ElementType::i32, type}, {EltwiseTypes::ADD}, type));
        cases.push_back(chain_case({tail, tail}, {ElementType::i32, type}, multiply, type));
    }
    return cases;
}();

template <bool snippets>
class EltwiseChainI32Test : public EltwiseChainTest, public CPUTestsBase {
protected:
    void SetUp() override {
        const auto& [shapes, inputType, precisions, ops, post, conversion, device] = GetParam();
        if (ops == floorOp) {
            // The shared chain builder takes two operands. Floor only consumes one.
            targetDevice = device;
            init_input_shapes(shapes);
            const auto param = std::make_shared<ov::op::v0::Parameter>(precisions.front(), inputDynamicShapes.front());
            const auto convert = std::make_shared<ov::op::v0::Convert>(param, conversion);
            const auto floorNode = std::make_shared<ov::op::v0::Floor>(convert);
            function = std::make_shared<ov::Model>(ov::OutputVector{floorNode}, ov::ParameterVector{param});
        } else {
            EltwiseChainTest::SetUp();
            if (ops == equalOp) {
                auto result = function->get_result();
                result->input(0).replace_source_output(
                    std::make_shared<ov::op::v1::LogicalNot>(result->input_value(0)));
            }
        }

        // Exact comparison catches rounding errors in integer operations and at Convert boundaries.
        abs_threshold = rel_threshold = 0;
        // Use the default CPU settings when Floor follows a Convert from i32 to i8 or u8.
        if (ops != floorOp || !is_byte(conversion)) {
            configuration.insert(ov::intel_cpu::snippets_mode(snippets ? ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK
                                                                       : ov::intel_cpu::SnippetsMode::DISABLE));
        }
        if (conversion == ElementType::f32) {
            configuration.insert(ov::hint::inference_precision(ov::element::f32));
        }
        if (inputType == InputLayerType::CONSTANT) {
            configuration.insert(ov::enable_profiling(true));
        }
    }

    void validate() override {
        EltwiseChainTest::validate();
        const auto& [shapes, inputType, precisions, ops, post, conversion, device] = GetParam();
        if (is_byte(conversion)) {
            CheckNumberOfNodesWithType(compiledModel, "Convert", 1);
            return;
        }
        if (inputType == InputLayerType::CONSTANT) {
            const auto profiling = inferRequest.get_profiling_info();
            EXPECT_TRUE(std::any_of(profiling.begin(), profiling.end(), [](const auto& entry) {
                return entry.node_type == "MulAdd" && entry.exec_type == "jit_i32";
            })) << "Expected a fused i32 MulAdd kernel";
        }
        const bool divide = ops == addDivide;
        const bool logicalNot = ops == equalOp;
        if (conversion == ElementType::f32) {
            selectedType = "jit_f32";
        } else if (logicalNot || is_byte(precisions.front())) {
            selectedType = "jit_(i32|I8)";
        } else if (divide) {
            selectedType = "(jit|ref)_i32";
        } else {
            selectedType = "jit_i32";
        }
        CheckPluginRelatedResults(compiledModel, std::set<std::string>{"Eltwise", "Subgraph"});

        if (snippets) {
            CheckNumberOfNodesWithType(compiledModel, "Subgraph", 1);
        } else {
            CheckNumberOfNodesWithType(compiledModel, "Eltwise", divide ? 3 : logicalNot ? 2 : 1);
        }
        if (conversion == ElementType::i32) {
            CheckNumberOfNodesWithType(compiledModel,
                                       "Convert",
                                       snippets || ov::element::Type(precisions.front()).is_real() ? 1 : 0);
        }
        if (divide) {
            std::set<std::string> implementations;
            for (const std::shared_ptr<ov::Node>& node :
                 GetNodesWithTypes(compiledModel.get_runtime_model(), {"Eltwise"})) {
                implementations.insert(node->get_rt_info().at(ov::exec_model_info::IMPL_TYPE).as<std::string>());
            }
            EXPECT_EQ(implementations, (std::set<std::string>{"jit_i32", "ref_i32"}));
        }
    }

    ov::Tensor generate_eltwise_input(const ov::element::Type& type, const ov::Shape& shape, int32_t seed) override {
        return create_and_fill_tensor(type, shape, input_data(type, seed));
    }

private:
    static bool is_byte(ElementType type) {
        return type == ElementType::i8 || type == ElementType::u8;
    }

    InputGenerateData input_data(const ov::element::Type& type, int32_t seed) const {
        const auto& [shapes, inputType, precisions, ops, post, conversion, device] = GetParam();
        const bool firstInput = seed == 1;
        if (is_byte(conversion)) {
            // The i32 value narrows to 1, and the byte operand keeps the exact result in range.
            return {type == ElementType::i32 ? (1 << 24) + 1.0 : 2.0, 0, 1, seed};
        }
        if (type == ElementType::i8) {
            return {-128, 256, 1, seed};
        }
        if (type == ElementType::u8) {
            return {0, 256, 1, seed};
        }
        if (type.is_real()) {
            // Negative fractions distinguish truncation before Floor from truncation after Floor.
            return {-127.75, 256, 4, seed};
        }
        if (conversion == ElementType::f32) {
            // Rounding the left input before Add gives a different result from rounding the sum.
            return {firstInput ? (1 << 24) + 1.0 : 1.0, 0, 1, seed};
        }
        if (conversion == ElementType::i32) {
            return {(1 << 23) + 1, 0, 1, seed};
        }
        if (inputType == InputLayerType::CONSTANT) {
            return {(1 << 24) + 1.0, 0, 1, seed};
        }
        if (firstInput || ops == equalOp) {
            return comparison::i32_window(comparison::i32WindowAtPositiveF32Boundary, seed);
        }
        if (ops == addDivide) {
            return {seed == 2 ? 1.0 : 2.0, 0, 1, seed};
        }
        // Small operands keep the intermediate results representable.
        return {1, 2, 1, seed};
    }
};

using EltwiseChainI32EltwiseTest = EltwiseChainI32Test<false>;
using EltwiseChainI32SnippetsTest = EltwiseChainI32Test<true>;

TEST_P(EltwiseChainI32EltwiseTest, CompareWithRefs) {
    run();
}

TEST_P(EltwiseChainI32SnippetsTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChain_I32,
                         EltwiseChainI32EltwiseTest,
                         ::testing::ValuesIn(chainCases),
                         EltwiseChainTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChain_I32Snippets,
                         EltwiseChainI32SnippetsTest,
                         ::testing::ValuesIn(chainCases),
                         EltwiseChainTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChain_I32Fallback,
                         EltwiseChainI32EltwiseTest,
                         ::testing::ValuesIn(eltwiseOnlyCases),
                         EltwiseChainTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChain_I32NarrowConvert,
                         EltwiseChainI32EltwiseTest,
                         ::testing::ValuesIn(narrowingCases),
                         EltwiseChainTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_EltwiseChain_I32FusedMulAdd,
    EltwiseChainI32EltwiseTest,
    ::testing::Values(
        chain_case({tail, tail, tail}, threeI32Inputs, mulAdd, ElementType::dynamic, InputLayerType::CONSTANT)),
    EltwiseChainTest::getTestCaseName);

// An i8 Divide chain is upcast to i32 by the jit kernel, where the emitter must
// honor is_pythondiv: floor division for Python-style division, truncation otherwise.
class EltwiseChainI8DivideTest : public testing::WithParamInterface<bool>,
                                 virtual public SubgraphBaseTest,
                                 public CPUTestsBase {
protected:
    void SetUp() override {
        const bool pythondiv = GetParam();
        targetDevice = ov::test::utils::DEVICE_CPU;
        init_input_shapes({tail, tail});

        ov::ParameterVector parameters;
        for (const auto& shape : inputDynamicShapes) {
            parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i8, shape));
        }
        auto divide = std::make_shared<ov::op::v1::Divide>(parameters[0], parameters[1], pythondiv);
        function = std::make_shared<ov::Model>(ov::OutputVector{divide}, parameters, "EltwiseChainI8Divide");

        // Exact comparison catches rounding differences in integer division.
        abs_threshold = rel_threshold = 0;
        configuration.insert(ov::intel_cpu::snippets_mode(ov::intel_cpu::SnippetsMode::IGNORE_CALLBACK));
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        // Mixed-sign operands with non-exact quotients distinguish floor division
        // from truncation. Divisors are non-zero to keep the reference checks happy.
        static constexpr std::array<std::array<int8_t, 4>, 2> values = {{{-7, -6, 5, 7}, {2, 3, -2, -3}}};
        const auto& modelInputs = function->inputs();
        for (size_t i = 0; i < modelInputs.size(); ++i) {
            ov::Tensor tensor(ov::element::i8, targetInputStaticShapes[i]);
            const auto& input = values[i];
            for (size_t j = 0; j < tensor.get_size(); ++j) {
                tensor.data<int8_t>()[j] = input[j % input.size()];
            }
            inputs.insert({modelInputs[i].get_node_shared_ptr(), std::move(tensor)});
        }
    }

    void validate() override {
        SubgraphBaseTest::validate();
        // The chain must run as a subgraph to cover the jit Divide emitter.
        CheckNumberOfNodesWithType(compiledModel, "Subgraph", 1);
    }
};

TEST_P(EltwiseChainI8DivideTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseChain_I8Divide,
                         EltwiseChainI8DivideTest,
                         ::testing::Values(false, true),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "PythonDiv" : "TruncateDiv";
                         });
#endif

}  // namespace
}  // namespace test
}  // namespace ov
