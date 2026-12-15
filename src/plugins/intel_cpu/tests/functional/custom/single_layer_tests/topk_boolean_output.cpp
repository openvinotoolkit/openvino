// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "openvino/openvino.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/topk.hpp"

namespace ov::test {
namespace {
class TopKIndicesToBooleanCPU : public testing::TestWithParam<element::Type> {};

TEST_P(TopKIndicesToBooleanCPU, PreservesIndicesOutput) {
    const auto data = std::make_shared<op::v0::Parameter>(element::f32, Shape{2});
    const auto k = op::v0::Constant::create(element::i64, Shape{}, {2});
    const auto topk = std::make_shared<op::v11::TopK>(data, k, 0, "max", "value", GetParam());
    const auto convert = std::make_shared<op::v0::Convert>(topk->output(1), element::boolean);
    const auto model = std::make_shared<Model>(OutputVector{convert}, ParameterVector{data});
    Core core;
    auto request = core.compile_model(model, "CPU").create_infer_request();
    auto input = request.get_input_tensor();
    input.data<float>()[0] = 5.0f;
    input.data<float>()[1] = 6.0f;
    request.infer();

    const auto output = request.get_output_tensor();
    ASSERT_EQ(output.get_element_type(), element::boolean);
    ASSERT_EQ(output.get_shape(), (Shape{2}));
    EXPECT_TRUE(output.data<const bool>()[0]);
    EXPECT_FALSE(output.data<const bool>()[1]);
}

INSTANTIATE_TEST_SUITE_P(smoke, TopKIndicesToBooleanCPU, testing::Values(element::Type(element::i32), element::Type(element::i64)));
}  // namespace
}  // namespace ov::test
