// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/operator_set.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/select.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx::opset_1 {
ov::OutputVector thresholded_relu(const ov::frontend::onnx::Node& node) {
    const auto data = node.get_ov_inputs().at(0);
    const double alpha = node.get_attribute_value<double>("alpha", 1.0);

    const auto alpha_node = v0::Constant::create(data.get_element_type(), ov::Shape{}, {alpha});

    const auto active = std::make_shared<v1::Greater>(data, alpha_node);
    const auto zero = v0::Constant::create(data.get_element_type(), ov::Shape{}, {0});
    return {std::make_shared<v1::Select>(active, data, zero)};
}

ONNX_OP("ThresholdedRelu", OPSET_SINCE(1), ai_onnx::opset_1::thresholded_relu);
}  // namespace ov::frontend::onnx::ai_onnx::opset_1
