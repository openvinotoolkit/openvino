// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <string>

#include "openvino/core/model.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/tensor.hpp"

namespace ov::test {
namespace {

std::string get_matmul_exec_type(const PartialShape& a_shape, const PartialShape& b_shape) {
    auto a = std::make_shared<op::v0::Parameter>(element::f32, a_shape);
    auto b = std::make_shared<op::v0::Parameter>(element::f32, b_shape);
    auto matmul = std::make_shared<op::v0::MatMul>(a, b, false, false);
    auto model = std::make_shared<Model>(OutputVector{matmul}, ParameterVector{a, b});

    auto compiled = Core().compile_model(model,
                                         "CPU",
                                         {enable_profiling(true), hint::inference_precision(element::f32)});
    auto request = compiled.create_infer_request();
    request.set_input_tensor(0, Tensor(element::f32, Shape{2, 4, 32, 32}));
    request.set_input_tensor(1, Tensor(element::f32, Shape{2, 1, 32, 16}));
    request.infer();

    for (const auto& info : request.get_profiling_info()) {
        if (info.node_type == "MatMul") {
            return info.exec_type;
        }
    }
    return {};
}

TEST(smoke_MatMulDynamicBroadcastExecType, MatchesStaticExecType) {
    const auto static_exec_type = get_matmul_exec_type({2, 4, 32, 32}, {2, 1, 32, 16});
    const auto dynamic_exec_type = get_matmul_exec_type({2, 4, -1, -1}, {2, 1, -1, 16});

    EXPECT_FALSE(static_exec_type.empty());
    EXPECT_EQ(dynamic_exec_type, static_exec_type);
}

}  // namespace
}  // namespace ov::test
