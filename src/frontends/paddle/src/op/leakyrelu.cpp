// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/paddle/node_context.hpp"
#include "openvino/opsets/opset6.hpp"

namespace ov::frontend::paddle::op {
NamedOutputs leaky_relu(const NodeContext& node) {
    auto data = node.get_input("X");
    auto alpha = ov::opset6::Constant::create(ov::element::f32, {1}, {node.get_attribute<float>("alpha")});
    // PRelu expects data and slope to have the same element type. The alpha attribute is
    // always read as f32, so it is converted to the input type only when needed: keeping
    // the constant directly for f32 inputs preserves the original graph.
    ov::Output<ov::Node> alpha_like = alpha;
    if (data.get_element_type() != ov::element::f32) {
        alpha_like = std::make_shared<ov::opset6::ConvertLike>(alpha, data);
    }
    return node.default_single_output_mapping({std::make_shared<ov::opset6::PRelu>(data, alpha_like)}, {"Out"});
}
}  // namespace ov::frontend::paddle::op
