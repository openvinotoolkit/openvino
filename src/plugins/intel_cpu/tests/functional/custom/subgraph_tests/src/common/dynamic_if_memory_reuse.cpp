// Copyright (C) 2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <numeric>

#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::test {
namespace {

class DynamicIfMemoryReuseCPUTest : public testing::TestWithParam<bool> {};

TEST_P(DynamicIfMemoryReuseCPUTest, GrowingAndShrinkingShapes) {
    const auto control = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1});
    const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    const auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {0});
    const auto zero = ov::op::v0::Constant::create(ov::element::f32, {}, {0.0F});
    const auto mean = std::make_shared<ov::op::v1::ReduceMean>(control, axis, false);
    const auto condition = std::make_shared<ov::op::v1::Greater>(mean, zero);

    const auto then_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    const auto else_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    const auto then_result = std::make_shared<ov::op::v0::Result>(then_param);
    const auto else_result = std::make_shared<ov::op::v0::Result>(else_param);
    const auto then_body = std::make_shared<ov::Model>(ov::ResultVector{then_result}, ov::ParameterVector{then_param});
    const auto else_body = std::make_shared<ov::Model>(ov::ResultVector{else_result}, ov::ParameterVector{else_param});

    const auto if_op = std::make_shared<ov::op::v8::If>(condition);
    if_op->set_then_body(then_body);
    if_op->set_else_body(else_body);
    if_op->set_input(data, then_param, else_param);
    const auto if_output = if_op->set_output(then_result, else_result);

    const auto padding = ov::op::v0::Constant::create(ov::element::f32, {2, 4}, {1.0F});
    const auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{padding, if_output, padding}, 0);
    const auto one = ov::op::v0::Constant::create(ov::element::f32, {}, {1.0F});
    const auto add = std::make_shared<ov::op::v1::Add>(concat, one);
    const auto start = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    const auto stop = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    const auto step = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    const auto slice = std::make_shared<ov::op::v8::Slice>(add, start, stop, step, axis);

    const auto model = std::make_shared<ov::Model>(ov::OutputVector{slice}, ov::ParameterVector{control, data});
    ov::Core core;
    auto compiled_model =
        core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32), ov::inference_num_threads(1));
    auto request = compiled_model.create_infer_request();

    // Reusing the request with larger shapes forces dynamic memory reallocation.
    for (const size_t rows : {1, 3, 2, 5}) {
        SCOPED_TRACE(rows);
        ov::Tensor control_tensor(ov::element::f32, {rows});
        std::fill_n(control_tensor.data<float>(), rows, GetParam() ? 1.0F : -1.0F);
        ov::Tensor data_tensor(ov::element::f32, {rows, 4});
        std::iota(data_tensor.data<float>(), data_tensor.data<float>() + data_tensor.get_size(), 3.0F);
        request.set_input_tensor(0, control_tensor);
        request.set_input_tensor(1, data_tensor);
        request.infer();

        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (ov::Shape{rows + 2, 4}));
        const auto* values = output.data<const float>();
        for (size_t i = 0; i < output.get_size(); ++i) {
            const float expected = i < 4 || i >= (rows + 1) * 4 ? 2.0F : data_tensor.data<const float>()[i - 4] + 1.0F;
            EXPECT_FLOAT_EQ(values[i], expected) << "element " << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_DynamicIfMemoryReuse, DynamicIfMemoryReuseCPUTest, testing::Bool());

}  // namespace
}  // namespace ov::test
