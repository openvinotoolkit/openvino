// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/paddle/node_context.hpp"
#include "openvino/opsets/opset6.hpp"

namespace ov::frontend::paddle::op {
NamedOutputs clip(const NodeContext& node) {
    auto data = node.get_input("X");
    if (node.has_input("Min") || node.has_input("Max")) {
        const auto scalar_shape = ov::opset6::Constant::create(element::i64, Shape{0}, std::vector<int64_t>{});
        const auto get_bound = [&](const char* input_name, const char* attribute_name) -> Output<Node> {
            Output<Node> bound;
            if (node.has_input(input_name)) {
                bound = std::make_shared<ov::opset6::Reshape>(node.get_input(input_name), scalar_shape, false);
            } else {
                bound = ov::opset6::Constant::create(element::f32, Shape{}, {node.get_attribute<float>(attribute_name)});
            }
            return std::make_shared<ov::opset6::ConvertLike>(bound, data);
        };
        const auto lower = get_bound("Min", "min");
        const auto upper = get_bound("Max", "max");
        const auto below = std::make_shared<ov::opset6::Less>(data, lower);
        const auto above = std::make_shared<ov::opset6::Greater>(data, upper);
        const auto capped = std::make_shared<ov::opset6::Select>(above, upper, data);
        return node.default_single_output_mapping({std::make_shared<ov::opset6::Select>(below, lower, capped)},
                                                  {"Out"});
    }
    auto min = node.get_attribute<float>("min");
    auto max = node.get_attribute<float>("max");
    PADDLE_OP_CHECK(node, max >= min, "clip: max value must greater than min value!");

    return node.default_single_output_mapping({std::make_shared<ov::opset6::Clamp>(data, min, max)}, {"Out"});
}

}  // namespace ov::frontend::paddle::op
