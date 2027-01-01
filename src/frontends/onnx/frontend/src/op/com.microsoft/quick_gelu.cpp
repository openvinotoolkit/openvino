// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/sigmoid.hpp"
#include "utils/common.hpp"

using namespace ov::op;

namespace ov::frontend::onnx::com_microsoft::opset_1 {
ov::OutputVector quick_gelu(const ov::frontend::onnx::Node& node) {
    // Original Documentation:
    // https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.QuickGelu
    // Goal: Compute x * Sigmoid(alpha * x)
    common::default_op_checks(node, 1);

    const auto inputs = node.get_ov_inputs();
    const auto& x = inputs[0];

    // Constrain input type to float16, float, double (f64), bfloat16
    auto element_type = x.get_element_type();
    CHECK_VALID_NODE(node,
                     element_type == ov::element::f16 || element_type == ov::element::f32 ||
                         element_type == ov::element::f64 || element_type == ov::element::bf16,
                     "Unsupported input x type, accepted FP16, FP32, FP64, BFP16 but got: ",
                     element_type);

    constexpr auto ort_default = 1.702f;
    const float alpha = node.get_attribute_value<float>("alpha", ort_default);

    // alpha must have the element type of x, and it is a scalar so that the output keeps the shape of x for any rank
    const auto alpha_tensor = v0::Constant::create(element_type, ov::Shape{}, {alpha});

    auto alpha_x = std::make_shared<v1::Multiply>(alpha_tensor, x);
    auto sig_alpha_x = std::make_shared<v0::Sigmoid>(alpha_x);
    auto result = std::make_shared<v1::Multiply>(x, sig_alpha_x);

    return {result};
}  // func end

ONNX_OP("QuickGelu", OPSET_SINCE(1), com_microsoft::opset_1::quick_gelu, MICROSOFT_DOMAIN);

}  // namespace ov::frontend::onnx::com_microsoft::opset_1
