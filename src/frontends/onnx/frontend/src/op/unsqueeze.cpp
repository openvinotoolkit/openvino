// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/unsqueeze.hpp"

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/op/identity.hpp"
#include "utils/common.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx {
namespace opset_1 {
ov::OutputVector unsqueeze(const ov::frontend::onnx::Node& node) {
    auto data = node.get_ov_inputs().at(0);
    const auto axes = node.get_attribute_value<std::vector<std::int64_t>>("axes");
    if (axes.empty()) {
        // ONNX defines the output rank as input rank plus the number of axes, so an empty list is a no-op.
        return {std::make_shared<v16::Identity>(data)};
    }
    auto axes_node = node.get_attribute_as_constant<std::vector<std::int64_t>>("axes");
    return {std::make_shared<v0::Unsqueeze>(data, axes_node)};
}

ONNX_OP("Unsqueeze", OPSET_RANGE(1, 12), ai_onnx::opset_1::unsqueeze);
}  // namespace opset_1

namespace opset_13 {
ov::OutputVector unsqueeze(const ov::frontend::onnx::Node& node) {
    auto inputs = node.get_ov_inputs();
    const auto& axes = inputs.at(1);
    const auto& axes_shape = axes.get_partial_shape();
    const bool is_empty_axes = common::is_failsafe_node(axes.get_node_shared_ptr()) ||
                               (axes_shape.is_static() && axes_shape.to_shape() == ov::Shape{0});
    if (is_empty_axes) {
        // An empty axes tensor inserts no dimensions and must preserve the input shape.
        // The legacy importer may represent an empty initializer as a failsafe scalar Constant.
        return {std::make_shared<v16::Identity>(inputs.at(0))};
    }
    return {std::make_shared<v0::Unsqueeze>(inputs.at(0), axes)};
}

ONNX_OP("Unsqueeze", OPSET_SINCE(13), ai_onnx::opset_13::unsqueeze);
}  // namespace opset_13
}  // namespace ov::frontend::onnx::ai_onnx
