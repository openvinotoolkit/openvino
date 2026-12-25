// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cstdint>
#include <sstream>
#include <string>
#include <tuple>

#include "common_test_utils/node_builders/eltwise.hpp"
#include "common_test_utils/test_enums.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"

namespace ov::test {

class DividePythonDivCPUTest : public testing::WithParamInterface<bool>, public SubgraphBaseTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const bool pythondiv = GetParam();
        init_input_shapes({InputShape{{8}, {{8}}}, InputShape{{8}, {{8}}}});

        ov::ParameterVector parameters;
        for (const auto& shape : inputDynamicShapes) {
            parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i32, shape));
        }
        auto divide = std::make_shared<ov::op::v1::Divide>(parameters[0], parameters[1], pythondiv);
        function = std::make_shared<ov::Model>(ov::OutputVector{divide}, parameters, "DividePythonDiv");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        static constexpr std::array<std::array<int32_t, 8>, 2> values = {
            {{-7, -6, -5, 5, 6, -6, 12, -12}, {3, 3, 3, 3, 3, 3, 3, 3}}};
        const auto& modelInputs = function->inputs();
        for (size_t i = 0; i < modelInputs.size(); ++i) {
            ov::Tensor tensor(ov::element::i32, targetInputStaticShapes[i]);
            std::copy(values[i].begin(), values[i].end(), tensor.data<int32_t>());
            inputs.insert({modelInputs[i].get_node_shared_ptr(), tensor});
        }
    }
};

class DividePythonDivFusedCPUTest : public testing::WithParamInterface<bool>, public SubgraphBaseTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const bool pythondiv = GetParam();
        init_input_shapes({InputShape{{8}, {{8}}}, InputShape{{8}, {{8}}}});

        ov::ParameterVector parameters;
        for (const auto& shape : inputDynamicShapes) {
            parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i32, shape));
        }

        auto divide = std::make_shared<ov::op::v1::Divide>(parameters[0], parameters[1], pythondiv);
        auto multiply = std::make_shared<ov::op::v1::Multiply>(
            divide,
            ov::op::v0::Constant::create(ov::element::i32, {1}, {2}));
        auto add = std::make_shared<ov::op::v1::Add>(
            multiply,
            ov::op::v0::Constant::create(ov::element::i32, {1}, {5}));
        function = std::make_shared<ov::Model>(ov::OutputVector{add}, parameters, "DividePythonDivFused");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        static constexpr std::array<std::array<int32_t, 8>, 2> values = {
            {{-7, -6, -5, 5, 6, -6, 12, -12}, {3, 3, 3, 3, 3, 3, 3, 3}}};
        const auto& modelInputs = function->inputs();
        for (size_t i = 0; i < modelInputs.size(); ++i) {
            ov::Tensor tensor(ov::element::i32, targetInputStaticShapes[i]);
            std::copy(values[i].begin(), values[i].end(), tensor.data<int32_t>());
            inputs.insert({modelInputs[i].get_node_shared_ptr(), tensor});
        }
    }
};

using DividePythonDivPostOpParams = std::tuple<utils::EltwiseTypes, ov::element::Type, InputShape, bool>;

class DividePythonDivPostOpCPUTest : public testing::WithParamInterface<DividePythonDivPostOpParams>,
                                     public SubgraphBaseTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<DividePythonDivPostOpParams>& obj) {
        const auto& [eltwiseType, precision, shape, pythondiv] = obj.param;
        std::ostringstream result;
        result << eltwiseType << "_" << precision << "_IS=" << shape.first << "_TS=";
        for (const auto& staticShape : shape.second) {
            result << ov::test::utils::vec2str(staticShape) << "_";
        }
        result << (pythondiv ? "PythonDiv" : "TruncateDiv");
        return result.str();
    }

protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const auto& [eltwiseType, precision, shape, pythondiv] = GetParam();
        init_input_shapes({shape, shape});

        ov::ParameterVector parameters;
        for (const auto& inputShape : inputDynamicShapes) {
            parameters.push_back(std::make_shared<ov::op::v0::Parameter>(precision, inputShape));
        }

        const int64_t constValue = eltwiseType == utils::EltwiseTypes::MULTIPLY ? 3 : 1;
        auto eltwise =
            utils::make_eltwise(parameters[0], ov::op::v0::Constant::create(precision, {1}, {constValue}), eltwiseType);
        auto divide = std::make_shared<ov::op::v1::Divide>(eltwise, parameters[1], pythondiv);
        function = std::make_shared<ov::Model>(ov::OutputVector{divide}, parameters, "DividePythonDivPostOp");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        static constexpr std::array<int64_t, 12> dividends = {-7, -6, -5, 5, 6, -6, 12, -12, -1, 1, 0, -3};
        static constexpr std::array<int64_t, 12> divisors = {3, 3, 3, 3, 3, -3, 5, 5, 2, -2, 7, 2};
        inputs.clear();
        const auto& modelInputs = function->inputs();
        for (size_t i = 0; i < modelInputs.size(); ++i) {
            const auto& values = i == 0 ? dividends : divisors;
            const auto& precision = modelInputs[i].get_element_type();
            ov::Tensor tensor(precision, targetInputStaticShapes[i]);
            for (size_t j = 0; j < tensor.get_size(); ++j) {
                const auto value = values[j % values.size()];
                if (precision == ov::element::i64) {
                    tensor.data<int64_t>()[j] = value;
                } else {
                    tensor.data<int32_t>()[j] = static_cast<int32_t>(value);
                }
            }
            inputs.insert({modelInputs[i].get_node_shared_ptr(), tensor});
        }
    }
};

TEST_P(DividePythonDivCPUTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_IntegerDivide,
                         DividePythonDivCPUTest,
                         testing::Values(false, true),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "PythonDiv" : "TruncateDiv";
                         });

TEST_P(DividePythonDivFusedCPUTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_IntegerDivide,
                         DividePythonDivFusedCPUTest,
                         testing::Values(false, true),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "PythonDiv" : "TruncateDiv";
                         });

TEST_P(DividePythonDivPostOpCPUTest, CompareWithRefs) {
    run();
#if defined(OPENVINO_ARCH_X86_64)
    CheckNumberOfNodesWithType(compiledModel, "Eltwise", 1);
#endif
}

INSTANTIATE_TEST_SUITE_P(smoke_IntegerDivide,
                         DividePythonDivPostOpCPUTest,
                         ::testing::Combine(::testing::Values(utils::EltwiseTypes::ADD,
                                                              utils::EltwiseTypes::SUBTRACT,
                                                              utils::EltwiseTypes::MULTIPLY),
                                            ::testing::Values(ov::element::i32, ov::element::i64),
                                            ::testing::Values(InputShape{{12}, {{12}}},
                                                              InputShape{{-1}, {{12}, {7}, {12}}}),
                                            ::testing::Values(false, true)),
                         DividePythonDivPostOpCPUTest::getTestCaseName);

}  // namespace ov::test
