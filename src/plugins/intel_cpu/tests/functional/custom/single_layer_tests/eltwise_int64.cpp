// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "shared_test_classes/base/ov_subgraph.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::test {

namespace {

enum class Int64EltwiseOp {
    Add,
    Subtract,
    Multiply,
    Maximum,
    Minimum,
    Negative,
};

std::string toString(const Int64EltwiseOp op) {
    switch (op) {
    case Int64EltwiseOp::Add:
        return "Add";
    case Int64EltwiseOp::Subtract:
        return "Subtract";
    case Int64EltwiseOp::Multiply:
        return "Multiply";
    case Int64EltwiseOp::Maximum:
        return "Maximum";
    case Int64EltwiseOp::Minimum:
        return "Minimum";
    case Int64EltwiseOp::Negative:
        return "Negative";
    }
    return "Unknown";
}

using Int64EltwiseParams = std::tuple<Int64EltwiseOp, ov::element::Type>;

std::string getInt64EltwiseTestCaseName(const testing::TestParamInfo<Int64EltwiseParams>& info) {
    const auto& [op, prc] = info.param;
    return toString(op) + "_" + prc.get_type_name();
}

}  // namespace

class EltwiseInt64CPUTest : public testing::WithParamInterface<Int64EltwiseParams>, public SubgraphBaseTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        abs_threshold = 0.0;
        rel_threshold = 0.0;

        const auto& [op, prc] = GetParam();
        const bool isUnary = (op == Int64EltwiseOp::Negative);
        if (isUnary) {
            init_input_shapes({InputShape{{8}, {{8}}}});
        } else {
            init_input_shapes({InputShape{{8}, {{8}}}, InputShape{{8}, {{8}}}});
        }

        ov::ParameterVector parameters;
        for (const auto& shape : inputDynamicShapes) {
            parameters.push_back(std::make_shared<ov::op::v0::Parameter>(prc, shape));
        }

        std::shared_ptr<ov::Node> eltwise;
        switch (op) {
        case Int64EltwiseOp::Add:
            eltwise = std::make_shared<ov::op::v1::Add>(parameters[0], parameters[1]);
            break;
        case Int64EltwiseOp::Subtract:
            eltwise = std::make_shared<ov::op::v1::Subtract>(parameters[0], parameters[1]);
            break;
        case Int64EltwiseOp::Multiply:
            eltwise = std::make_shared<ov::op::v1::Multiply>(parameters[0], parameters[1]);
            break;
        case Int64EltwiseOp::Maximum:
            eltwise = std::make_shared<ov::op::v1::Maximum>(parameters[0], parameters[1]);
            break;
        case Int64EltwiseOp::Minimum:
            eltwise = std::make_shared<ov::op::v1::Minimum>(parameters[0], parameters[1]);
            break;
        case Int64EltwiseOp::Negative:
            eltwise = std::make_shared<ov::op::v0::Negative>(parameters[0]);
            break;
        }
        ov::disable_conversion(eltwise, prc, ov::element::i32);

        function = std::make_shared<ov::Model>(ov::OutputVector{eltwise}, parameters, "EltwiseInt64");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto& [op, prc] = GetParam();
        const auto& modelInputs = function->inputs();

        if (prc == ov::element::i64) {
            // Values exceed i32, f32, and f64 exact integer precision (2^53) without triggering signed overflow.
            static constexpr int64_t kBeyondF64 = (int64_t{1} << 53) + 1;
            static constexpr int64_t kBeyondI32 = (int64_t{1} << 32) + 3;
            std::array<int64_t, 8> lhs;
            std::array<int64_t, 8> rhs;
            if (op == Int64EltwiseOp::Maximum || op == Int64EltwiseOp::Minimum) {
                lhs = {std::numeric_limits<int64_t>::min(),
                       std::numeric_limits<int64_t>::max(),
                       -kBeyondF64,
                       kBeyondF64,
                       -(int64_t{1} << 31) - 1,
                       int64_t{1} << 31,
                       -5,
                       5};
                rhs = {-3, 3, -kBeyondF64 + 1, kBeyondF64 - 1, 0, 0, 4, -4};
            } else if (op == Int64EltwiseOp::Multiply) {
                lhs = {kBeyondF64, -kBeyondF64, kBeyondI32, -kBeyondI32, int64_t{1} << 31, -(int64_t{1} << 31), 0, -7};
                rhs = {3, 3, 7, -5, 5, 3, 11, 13};
            } else {
                lhs = {std::numeric_limits<int64_t>::min() + 10,
                       std::numeric_limits<int64_t>::max() - 10,
                       -kBeyondF64,
                       kBeyondF64,
                       -(int64_t{1} << 31) - 1,
                       int64_t{1} << 31,
                       0,
                       -1};
                rhs = {3, 3, -2, 2, -5, 5, 7, -9};
            }

            ov::Tensor lhsTensor(ov::element::i64, targetInputStaticShapes[0]);
            std::copy(lhs.begin(), lhs.end(), lhsTensor.data<int64_t>());
            inputs.insert({modelInputs[0].get_node_shared_ptr(), lhsTensor});

            if (modelInputs.size() > 1) {
                ov::Tensor rhsTensor(ov::element::i64, targetInputStaticShapes[1]);
                std::copy(rhs.begin(), rhs.end(), rhsTensor.data<int64_t>());
                inputs.insert({modelInputs[1].get_node_shared_ptr(), rhsTensor});
            }
        } else {
            static constexpr uint64_t kBeyondF64 = (uint64_t{1} << 53) + 1;
            static constexpr uint64_t kBeyondU32 = (uint64_t{1} << 32) + 5;
            std::array<uint64_t, 8> lhs;
            std::array<uint64_t, 8> rhs;
            if (op == Int64EltwiseOp::Multiply) {
                lhs = {kBeyondF64, kBeyondF64 + 2, kBeyondU32, uint64_t{1} << 31, 0, 1, 7, 13};
                rhs = {3, 5, 7, 5, 11, 1, 17, 19};
            } else if (op == Int64EltwiseOp::Subtract) {
                // Include unsigned underflow/wraparound (well-defined modulo 2^64).
                lhs = {std::numeric_limits<uint64_t>::max() - 10,
                       kBeyondF64,
                       kBeyondF64 + 2,
                       kBeyondU32,
                       uint64_t{1} << 31,
                       0,
                       3,
                       5};
                rhs = {3, 2, 5, 7, 5, 1, 10, 5};
            } else {
                lhs = {std::numeric_limits<uint64_t>::max() - 10,
                       kBeyondF64,
                       kBeyondF64 + 2,
                       kBeyondU32,
                       uint64_t{1} << 31,
                       100,
                       10,
                       5};
                rhs = {3, 2, 5, 7, 5, 100, 3, 5};
            }

            ov::Tensor lhsTensor(ov::element::u64, targetInputStaticShapes[0]);
            std::copy(lhs.begin(), lhs.end(), lhsTensor.data<uint64_t>());
            inputs.insert({modelInputs[0].get_node_shared_ptr(), lhsTensor});

            ov::Tensor rhsTensor(ov::element::u64, targetInputStaticShapes[1]);
            std::copy(rhs.begin(), rhs.end(), rhsTensor.data<uint64_t>());
            inputs.insert({modelInputs[1].get_node_shared_ptr(), rhsTensor});
        }
    }
};

// Exercises chained 64-bit integer eltwise nodes to verify Eltwise::canFuse keeps them unfused
// and preserves exact 64-bit bounds (as used by runtime-offset clamping in aten::diagonal).
class EltwiseInt64ChainCPUTest : public testing::WithParamInterface<ov::element::Type>, public SubgraphBaseTest {
protected:
    void SetUp() override {
        targetDevice = ov::test::utils::DEVICE_CPU;
        abs_threshold = 0.0;
        rel_threshold = 0.0;

        const auto prc = GetParam();
        init_input_shapes({InputShape{{8}, {{8}}}, InputShape{{1}, {{1}}}});

        auto data = std::make_shared<ov::op::v0::Parameter>(prc, inputDynamicShapes[0]);
        auto bound = std::make_shared<ov::op::v0::Parameter>(prc, inputDynamicShapes[1]);

        std::shared_ptr<ov::Node> clamped;
        if (prc == ov::element::i64) {
            auto negBound = std::make_shared<ov::op::v0::Negative>(bound);
            auto clampedLow = std::make_shared<ov::op::v1::Maximum>(data, negBound);
            auto clampedHigh = std::make_shared<ov::op::v1::Minimum>(clampedLow, bound);
            auto shift = ov::op::v0::Constant::create(ov::element::i64, {1}, {int64_t{1} << 40});
            auto shifted = std::make_shared<ov::op::v1::Add>(clampedHigh, shift);
            ov::disable_conversion(negBound, prc, ov::element::i32);
            ov::disable_conversion(clampedLow, prc, ov::element::i32);
            ov::disable_conversion(clampedHigh, prc, ov::element::i32);
            ov::disable_conversion(shift, prc, ov::element::i32);
            ov::disable_conversion(shifted, prc, ov::element::i32);
            clamped = shifted;
        } else {
            auto low = ov::op::v0::Constant::create(ov::element::u64, {1}, {uint64_t{1} << 40});
            auto clampedLow = std::make_shared<ov::op::v1::Maximum>(data, low);
            auto clampedHigh = std::make_shared<ov::op::v1::Minimum>(clampedLow, bound);
            ov::disable_conversion(low, prc, ov::element::i32);
            ov::disable_conversion(clampedLow, prc, ov::element::i32);
            ov::disable_conversion(clampedHigh, prc, ov::element::i32);
            clamped = clampedHigh;
        }

        function = std::make_shared<ov::Model>(ov::OutputVector{clamped},
                                               ov::ParameterVector{data, bound},
                                               "EltwiseInt64Chain");
    }

    void generate_inputs(const std::vector<ov::Shape>& targetInputStaticShapes) override {
        inputs.clear();
        const auto prc = GetParam();
        const auto& modelInputs = function->inputs();

        if (prc == ov::element::i64) {
            static constexpr std::array<int64_t, 8> dataVals = {
                std::numeric_limits<int64_t>::min(),
                -(int64_t{1} << 53) - 1,
                -(int64_t{1} << 31) - 1,
                -2,
                0,
                2,
                int64_t{1} << 31,
                std::numeric_limits<int64_t>::max(),
            };
            ov::Tensor dataTensor(ov::element::i64, targetInputStaticShapes[0]);
            std::copy(dataVals.begin(), dataVals.end(), dataTensor.data<int64_t>());
            inputs.insert({modelInputs[0].get_node_shared_ptr(), dataTensor});

            ov::Tensor boundTensor(ov::element::i64, targetInputStaticShapes[1]);
            boundTensor.data<int64_t>()[0] = 3;
            inputs.insert({modelInputs[1].get_node_shared_ptr(), boundTensor});
        } else {
            static constexpr uint64_t kHigh = (uint64_t{1} << 53) + 5;
            static constexpr std::array<uint64_t, 8> dataVals = {
                0,
                uint64_t{1} << 31,
                (uint64_t{1} << 40) - 1,
                (uint64_t{1} << 40) + 1,
                (uint64_t{1} << 53) + 1,
                kHigh,
                kHigh + 10,
                std::numeric_limits<uint64_t>::max(),
            };
            ov::Tensor dataTensor(ov::element::u64, targetInputStaticShapes[0]);
            std::copy(dataVals.begin(), dataVals.end(), dataTensor.data<uint64_t>());
            inputs.insert({modelInputs[0].get_node_shared_ptr(), dataTensor});

            ov::Tensor boundTensor(ov::element::u64, targetInputStaticShapes[1]);
            boundTensor.data<uint64_t>()[0] = kHigh;
            inputs.insert({modelInputs[1].get_node_shared_ptr(), boundTensor});
        }
    }
};

TEST_P(EltwiseInt64CPUTest, CompareWithRefs) {
    run();
}

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseInt64_Binary,
                         EltwiseInt64CPUTest,
                         testing::Combine(testing::Values(Int64EltwiseOp::Add,
                                                          Int64EltwiseOp::Subtract,
                                                          Int64EltwiseOp::Multiply,
                                                          Int64EltwiseOp::Maximum,
                                                          Int64EltwiseOp::Minimum),
                                          testing::Values(ov::element::i64, ov::element::u64)),
                         getInt64EltwiseTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseInt64_Unary,
                         EltwiseInt64CPUTest,
                         testing::Combine(testing::Values(Int64EltwiseOp::Negative), testing::Values(ov::element::i64)),
                         getInt64EltwiseTestCaseName);

TEST_P(EltwiseInt64ChainCPUTest, CompareWithRefs) {
    run();

    size_t eltwiseCount = 0;
    for (const auto& node : compiledModel.get_runtime_model()->get_ops()) {
        const auto& info = node->get_rt_info();
        if (info.at(ov::exec_model_info::LAYER_TYPE).as<std::string>() != "Eltwise") {
            continue;
        }
        ++eltwiseCount;
        EXPECT_EQ(info.at(ov::exec_model_info::RUNTIME_PRECISION).as<ov::element::Type>(), GetParam());
    }
    EXPECT_GT(eltwiseCount, 0u);
}

INSTANTIATE_TEST_SUITE_P(smoke_EltwiseInt64_Chain,
                         EltwiseInt64ChainCPUTest,
                         testing::Values(ov::element::i64, ov::element::u64),
                         [](const testing::TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

}  // namespace ov::test
