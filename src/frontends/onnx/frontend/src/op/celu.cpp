// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/elu.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/subtract.hpp"
#include "utils/common.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx::opset_1 {
ov::OutputVector celu(const ov::frontend::onnx::Node& node) {
    auto x_celu = node.get_ov_inputs().at(0);
    const auto alpha = node.get_attribute_value<float>("alpha", 1.0f);
    // Falls back to f32 when the input element type is dynamic.
    auto alpha_node = node.get_attribute_as_constant<float>("alpha", 1.0f, x_celu.get_element_type());
    const auto& data_type = alpha_node->get_element_type();
    auto zero = v0::Constant::create(data_type, ov::Shape{}, {0.0f});

    auto x_max = std::make_shared<v1::Maximum>(x_celu, zero);

    auto divide_node = std::make_shared<v1::Divide>(x_celu, alpha_node);
    std::shared_ptr<ov::Node> expm1_node;
    if (alpha > 0.0f) {
        // Only x / alpha <= 0 survives Minimum, where Elu(y) == expm1(y) without exp(y) - 1 cancellation in f16/bf16.
        expm1_node = std::make_shared<v0::Elu>(divide_node, 1.0);
    } else {
        expm1_node = std::make_shared<v1::Subtract>(std::make_shared<v0::Exp>(divide_node),
                                                    v0::Constant::create(data_type, ov::Shape{}, {1.0f}));
    }
    auto celu_temp = std::make_shared<v1::Multiply>(alpha_node, expm1_node);
    auto min_node = std::make_shared<v1::Minimum>(celu_temp, zero);

    return {std::make_shared<v1::Add>(x_max, min_node)};
}
ONNX_OP("Celu", OPSET_SINCE(1), ai_onnx::opset_1::celu);
}  // namespace ov::frontend::onnx::ai_onnx::opset_1
