// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "openvino/op/assign.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/exec_model_info.hpp"

namespace {

std::shared_ptr<ov::Model> make_stateful_sdpa_model(bool keep_state_values) {
    using namespace ov;
    const PartialShape current_shape{2, 2, 1, 4};
    const PartialShape state_shape{2, 2, -1, 4};
    auto q = std::make_shared<op::v0::Parameter>(element::f16, current_shape);
    auto k = std::make_shared<op::v0::Parameter>(element::f16, current_shape);
    auto v = std::make_shared<op::v0::Parameter>(element::f16, current_shape);
    auto init = std::make_shared<op::v0::Parameter>(element::f32, state_shape);
    auto beam = std::make_shared<op::v0::Parameter>(element::i32, Shape{2});
    auto var_k = std::make_shared<op::util::Variable>(op::util::VariableInfo{state_shape, element::f32, "k"});
    auto var_v = std::make_shared<op::util::Variable>(op::util::VariableInfo{state_shape, element::f32, "v"});
    auto past_k = std::make_shared<op::v6::ReadValue>(init, var_k);
    auto past_v = std::make_shared<op::v6::ReadValue>(init, var_v);
    auto converted_k = std::make_shared<op::v0::Convert>(past_k, element::f16);
    auto converted_v = std::make_shared<op::v0::Convert>(past_v, element::f16);
    auto axis = op::v0::Constant::create(element::i32, {}, {0});
    auto gather_k = std::make_shared<op::v8::Gather>(converted_k, beam, axis);
    auto gather_v = std::make_shared<op::v8::Gather>(converted_v, beam, axis);
    auto concat_k = std::make_shared<op::v0::Concat>(OutputVector{gather_k, k}, 2);
    auto concat_v = std::make_shared<op::v0::Concat>(OutputVector{gather_v, v}, 2);
    auto sdpa = std::make_shared<op::v13::ScaledDotProductAttention>(q, concat_k, concat_v, false);
    auto shape_k = std::make_shared<op::v3::ShapeOf>(converted_k, element::i64);
    auto shape_v = std::make_shared<op::v3::ShapeOf>(converted_v, element::i64);
    auto assign_k = std::make_shared<op::v6::Assign>(std::make_shared<op::v0::Convert>(concat_k, element::f32), var_k);
    auto assign_v = std::make_shared<op::v6::Assign>(std::make_shared<op::v0::Convert>(concat_v, element::f32), var_v);
    OutputVector results{sdpa, shape_k, shape_v};
    if (keep_state_values) {
        // Keep the reference graph unfused by exposing a state value.
        results.push_back(converted_k);
    }
    return std::make_shared<Model>(results, SinkVector{assign_k, assign_v}, ParameterVector{q, k, v, init, beam});
}

class StatefulSdpaShapeOfTest : public testing::TestWithParam<ov::element::Type> {};

TEST_P(StatefulSdpaShapeOfTest, DecodeWithShapeObservers) {
    ov::Core core;
    const auto precision = GetParam();
    auto compiled =
        core.compile_model(make_stateful_sdpa_model(false), "CPU", ov::hint::inference_precision(precision));
    if (compiled.get_property(ov::hint::inference_precision) != precision) {
        GTEST_SKIP() << "CPU does not support requested inference precision " << precision;
    }
    auto reference_model =
        core.compile_model(make_stateful_sdpa_model(true), "CPU", ov::hint::inference_precision(precision));
    auto actual = compiled.create_infer_request();
    auto reference = reference_model.create_infer_request();

    size_t sdpa_count = 0;
    size_t gather_count = 0;
    size_t concat_count = 0;
    for (const auto& node : compiled.get_runtime_model()->get_ops()) {
        const auto& rt_info = node->get_rt_info();
        const auto it = rt_info.find(ov::exec_model_info::LAYER_TYPE);
        if (it != rt_info.end()) {
            const auto& type = it->second.as<std::string>();
            sdpa_count += type == "ScaledDotProductAttention";
            gather_count += type == "Gather";
            concat_count += type == "Concatenation";
        }
    }
    if (precision == ov::element::f16) {
        EXPECT_EQ(sdpa_count, 1);
        EXPECT_EQ(gather_count, 0);
        EXPECT_EQ(concat_count, 0);
    }

    ov::Tensor init(ov::element::f32, ov::Shape{2, 2, 0, 4});
    ov::Tensor beam(ov::element::i32, ov::Shape{2});
    beam.data<int32_t>()[0] = 1;
    beam.data<int32_t>()[1] = 0;
    for (size_t step = 0; step < 4; ++step) {
        ov::Tensor q(ov::element::f16, ov::Shape{2, 2, 1, 4});
        ov::Tensor k(ov::element::f16, ov::Shape{2, 2, 1, 4});
        ov::Tensor v(ov::element::f16, ov::Shape{2, 2, 1, 4});
        for (size_t i = 0; i < q.get_size(); ++i) {
            q.data<ov::float16>()[i] = static_cast<float>(i + step + 1) / 17.f;
            k.data<ov::float16>()[i] = static_cast<float>(i + 2 * step + 2) / 19.f;
            v.data<ov::float16>()[i] = static_cast<float>(i + 3 * step + 3) / 23.f;
        }
        for (auto* request : {&reference, &actual}) {
            request->set_input_tensor(0, q);
            request->set_input_tensor(1, k);
            request->set_input_tensor(2, v);
            request->set_input_tensor(3, init);
            request->set_input_tensor(4, beam);
            request->infer();
        }
        const auto expected = reference.get_output_tensor(0);
        const auto result = actual.get_output_tensor(0);
        ASSERT_EQ(expected.get_shape(), result.get_shape());
        for (size_t i = 0; i < expected.get_size(); ++i) {
            EXPECT_NEAR(static_cast<float>(expected.data<const ov::float16>()[i]),
                        static_cast<float>(result.data<const ov::float16>()[i]),
                        0.003f);
        }
        for (size_t output = 1; output < 3; ++output) {
            const auto expected_shape = reference.get_output_tensor(output);
            const auto result_shape = actual.get_output_tensor(output);
            ASSERT_EQ(expected_shape.get_shape(), result_shape.get_shape());
            for (size_t i = 0; i < expected_shape.get_size(); ++i) {
                EXPECT_EQ(expected_shape.data<const int64_t>()[i], result_shape.data<const int64_t>()[i]);
            }
            EXPECT_EQ(result_shape.data<const int64_t>()[2], static_cast<int64_t>(step));
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_CPU, StatefulSdpaShapeOfTest, testing::Values(ov::element::f32, ov::element::f16));

}  // namespace
