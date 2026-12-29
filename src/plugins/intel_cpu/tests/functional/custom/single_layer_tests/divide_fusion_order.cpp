// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <string>
#include <tuple>
#include <vector>

#include "openvino/openvino.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "transformations/rt_info/nonconvertible_divide.hpp"

namespace ov::test {

using DivideFusionOrderParams = std::tuple<std::string, bool, bool>;

class DivideFusionOrderCPUTest : public testing::TestWithParam<DivideFusionOrderParams> {};

TEST_P(DivideFusionOrderCPUTest, CompareWithExpected) {
    const auto& [parent_type, reverse, per_channel] = GetParam();
    const auto precision = ov::element::f32;
    ov::Shape input_shape{1, 3};
    std::vector<float> input_values{1.f, 2.f, 4.f};
    std::vector<float> parent_values = input_values;
    if (parent_type == "ReduceMax" || parent_type == "ReduceMean") {
        input_shape = {1, 3, 2};
        input_values = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f};
        parent_values = parent_type == "ReduceMax" ? std::vector<float>{2.f, 4.f, 6.f}
                                                   : std::vector<float>{1.5f, 3.5f, 5.5f};
    } else if (parent_type == "Convolution") {
        input_shape = {1, 3, 1, 1};
    }

    const auto input = std::make_shared<ov::op::v0::Parameter>(precision, input_shape);
    std::shared_ptr<ov::Node> parent;
    const std::vector<float> identity{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
    if (parent_type == "MatMul") {
        const auto weights = ov::op::v0::Constant::create(precision, {3, 3}, identity);
        parent = std::make_shared<ov::op::v0::MatMul>(input, weights);
    } else if (parent_type == "Convolution") {
        const auto weights = ov::op::v0::Constant::create(precision, {3, 3, 1, 1}, identity);
        parent = std::make_shared<ov::op::v1::Convolution>(input,
                                                         weights,
                                                         ov::Strides{1, 1},
                                                         ov::CoordinateDiff{0, 0},
                                                         ov::CoordinateDiff{0, 0},
                                                         ov::Strides{1, 1});
    } else {
        const auto axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
        if (parent_type == "ReduceMax") {
            parent = std::make_shared<ov::op::v1::ReduceMax>(input, axis, false);
        } else {
            parent = std::make_shared<ov::op::v1::ReduceMean>(input, axis, false);
        }
    }
    const auto shape = parent->get_output_shape(0);
    const std::vector<float> constants = per_channel ? std::vector<float>{2.f, 3.f, 5.f} : std::vector<float>{2.f};
    const auto constant = ov::op::v0::Constant::create(precision, per_channel ? shape : ov::Shape{}, constants);
    const auto divide = reverse ? std::make_shared<ov::op::v1::Divide>(constant, parent)
                                : std::make_shared<ov::op::v1::Divide>(parent, constant);
    // Match the PyTorch frontend, which marks aten::div as non-convertible.
    ov::disable_divide_conversion(divide);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{divide}, ov::ParameterVector{input});
    ov::Core core;
    auto compiled = core.compile_model(model, "CPU", ov::hint::inference_precision(precision));
    auto request = compiled.create_infer_request();
    ov::Tensor tensor(precision, input_shape);
    std::copy(input_values.begin(), input_values.end(), tensor.data<float>());
    request.set_input_tensor(tensor);
    request.infer();
    const auto actual = request.get_output_tensor();
    ASSERT_EQ(actual.get_shape(), shape);
    ASSERT_EQ(actual.get_size(), parent_values.size());
    for (size_t i = 0; i < parent_values.size(); ++i) {
        const auto c = constants[per_channel ? i : 0];
        const auto expected = reverse ? c / parent_values[i] : parent_values[i] / c;
        EXPECT_NEAR(actual.data<const float>()[i], expected, 1e-5f);
    }
}

static std::string divide_fusion_order_name(const testing::TestParamInfo<DivideFusionOrderParams>& info) {
    const auto& [parent, reverse, per_channel] = info.param;
    return parent + (reverse ? "_Reverse" : "_Forward") + (per_channel ? "_PerChannel" : "_Scalar");
}

INSTANTIATE_TEST_SUITE_P(smoke_DivideFusionOrder,
                         DivideFusionOrderCPUTest,
                         testing::Combine(testing::Values("MatMul", "Convolution", "ReduceMax", "ReduceMean"),
                                          testing::Bool(),
                                          testing::Bool()),
                         divide_fusion_order_name);

}  // namespace ov::test
