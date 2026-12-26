// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <string>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/tensor.hpp"
#include "utils/precision_support.h"

namespace ov::test {
namespace {

std::string get_matmul_exec_type(const PartialShape& a_shape,
                                 const PartialShape& b_shape,
                                 const Shape& a_input_shape,
                                 const Shape& b_input_shape,
                                 const element::Type& inference_precision) {
    auto a = std::make_shared<op::v0::Parameter>(element::f32, a_shape);
    auto b = std::make_shared<op::v0::Parameter>(element::f32, b_shape);
    auto matmul = std::make_shared<op::v0::MatMul>(a, b, false, false);
    auto model = std::make_shared<Model>(OutputVector{matmul}, ParameterVector{a, b});

    auto compiled =
        Core().compile_model(model, "CPU", {enable_profiling(true), hint::inference_precision(inference_precision)});
    auto request = compiled.create_infer_request();
    request.set_input_tensor(
        0,
        utils::create_and_fill_tensor(element::f32, a_input_shape, utils::InputGenerateData(0, 10, 1, 1)));
    request.set_input_tensor(
        1,
        utils::create_and_fill_tensor(element::f32, b_input_shape, utils::InputGenerateData(0, 10, 1, 2)));
    request.infer();

    for (const auto& info : request.get_profiling_info()) {
        if (info.node_type == "MatMul") {
            return info.exec_type;
        }
    }
    return {};
}

TEST(smoke_MatMulDynamicBroadcastExecType, MatchesStaticExecType) {
    const auto static_exec_type =
        get_matmul_exec_type({2, 4, 32, 32}, {2, 1, 32, 16}, {2, 4, 32, 32}, {2, 1, 32, 16}, element::f32);
    const auto dynamic_exec_type =
        get_matmul_exec_type({2, 4, -1, -1}, {2, 1, -1, 16}, {2, 4, 32, 32}, {2, 1, 32, 16}, element::f32);

    EXPECT_FALSE(static_exec_type.empty());
    EXPECT_EQ(dynamic_exec_type, static_exec_type);
}

TEST(smoke_MatMulDynamicBroadcastExecType, DynamicBatchRangeKeepsSupportedShape) {
    // The dummy batch must not turn the one-sided [4] vs [1] broadcast into the unsupported [8] vs [2] one,
    // even though 2 is a valid value of the dynamic batch range.
    const auto static_exec_type =
        get_matmul_exec_type({1, 4, 32, 32}, {1, 1, 32, 16}, {1, 4, 32, 32}, {1, 1, 32, 16}, element::f32);
    const auto dynamic_exec_type = get_matmul_exec_type(PartialShape{Dimension(1, 2), 4, 32, 32},
                                                        PartialShape{Dimension(1, 2), 1, 32, 16},
                                                        {1, 4, 32, 32},
                                                        {1, 1, 32, 16},
                                                        element::f32);

    EXPECT_FALSE(static_exec_type.empty());
    EXPECT_EQ(dynamic_exec_type, static_exec_type);
}

TEST(smoke_MatMulDynamicBroadcastExecType, F16DynamicBatchRangeKeepsSupportedShape) {
    if (!intel_cpu::hasHardwareSupport(element::f16)) {
        GTEST_SKIP() << "Host does not support f16 inference.";
    }

    const auto static_exec_type =
        get_matmul_exec_type({1, 4, 32, 32}, {1, 1, 32, 16}, {1, 4, 32, 32}, {1, 1, 32, 16}, element::f16);
    const auto dynamic_exec_type = get_matmul_exec_type(PartialShape{Dimension(1, 2), 4, 32, 32},
                                                        PartialShape{Dimension(1, 2), 1, 32, 16},
                                                        {1, 4, 32, 32},
                                                        {1, 1, 32, 16},
                                                        element::f16);

    EXPECT_FALSE(static_exec_type.empty());
    EXPECT_EQ(dynamic_exec_type, static_exec_type);
}

TEST(smoke_MatMulDynamicBroadcastExecType, F16AsymmetricDynamicBatchRangeKeepsSupportedShape) {
    if (!intel_cpu::hasHardwareSupport(element::f16)) {
        GTEST_SKIP() << "Host does not support f16 inference.";
    }

    const auto static_exec_type =
        get_matmul_exec_type({2, 4, 32, 32}, {1, 1, 32, 16}, {2, 4, 32, 32}, {1, 1, 32, 16}, element::f16);
    const auto dynamic_exec_type = get_matmul_exec_type(PartialShape{Dimension(2, 4), 4, 32, 32},
                                                        PartialShape{Dimension(1, 4), 1, 32, 16},
                                                        {2, 4, 32, 32},
                                                        {1, 1, 32, 16},
                                                        element::f16);

    EXPECT_FALSE(static_exec_type.empty());
    EXPECT_EQ(dynamic_exec_type, static_exec_type);
}

TEST(smoke_MatMulDynamicBroadcastExecType, DynamicOutputBatchNonSingletonIntersection) {
    const auto static_exec_type =
        get_matmul_exec_type({3, 4, 32, 32}, {3, 1, 32, 16}, {3, 4, 32, 32}, {3, 1, 32, 16}, element::f32);
    const auto dynamic_exec_type = get_matmul_exec_type(PartialShape{Dimension(2, 4), 4, 32, 32},
                                                        PartialShape{Dimension(3, 5), 1, 32, 16},
                                                        {3, 4, 32, 32},
                                                        {3, 1, 32, 16},
                                                        element::f32);

    EXPECT_FALSE(static_exec_type.empty());
    EXPECT_EQ(dynamic_exec_type, static_exec_type);
}

}  // namespace
}  // namespace ov::test
