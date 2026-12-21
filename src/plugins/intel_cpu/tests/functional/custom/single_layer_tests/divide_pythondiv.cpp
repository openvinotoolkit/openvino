// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cstdint>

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

// The CPU plugin executes u32 as i32, so divisors of 2^31 or more are seen as negative numbers.
// Each such divisor here satisfies divisor < 2^32 - dividend, so that the signed quotient stays in (-1, 0].
class DividePythonDivUnsignedCPUTest : public testing::WithParamInterface<bool>, public SubgraphBaseTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        const bool pythondiv = GetParam();
        init_input_shapes({InputShape{{8}, {{8}}}, InputShape{{8}, {{8}}}});

        ov::ParameterVector parameters;
        for (const auto& shape : inputDynamicShapes) {
            parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::u32, shape));
        }
        auto divide = std::make_shared<ov::op::v1::Divide>(parameters[0], parameters[1], pythondiv);
        function = std::make_shared<ov::Model>(ov::OutputVector{divide}, parameters, "DividePythonDivUnsigned");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        static constexpr std::array<std::array<uint32_t, 8>, 2> values = {
            {{16, 4, 1, 0, 7, 100, 12, 5}, {2147483648U, 2147483649U, 4294967195U, 3, 2, 7, 3000000000U, 2147483648U}}};
        const auto& modelInputs = function->inputs();
        for (size_t i = 0; i < modelInputs.size(); ++i) {
            ov::Tensor tensor(ov::element::u32, targetInputStaticShapes[i]);
            std::copy(values[i].begin(), values[i].end(), tensor.data<uint32_t>());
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

TEST_P(DividePythonDivUnsignedCPUTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_IntegerDivide,
                         DividePythonDivUnsignedCPUTest,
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

}  // namespace ov::test
