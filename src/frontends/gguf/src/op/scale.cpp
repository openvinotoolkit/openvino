// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/multiply.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

OutputVector translate_scale(const NodeContext& context) {
    num_inputs_check(context, 1, 1);

    // bias is optional in ggml SCALE; default it so a missing op-param does not abort conversion.
    float scale = context.get_attribute<float>("scale", 1.0f);
    float bias = context.get_attribute<float>("bias", 0.0f);

    auto scale_node = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{}, std::vector<float>{scale});
    ov::Output<ov::Node> value = context.get_input(0);
    const auto output_type = value.get_element_type();
    if (output_type == ov::element::f16 || output_type == ov::element::bf16) {
        value = std::make_shared<ov::op::v0::Convert>(value, ov::element::f32);
    }
    ov::Output<ov::Node> scaled;
    if (is_recurrent_cache_reset(context)) {
        scaled = update_recurrent_cache_slots(context, value, [&](const ov::Output<ov::Node>& slots) {
            return std::make_shared<ov::op::v1::Multiply>(slots, scale_node)->output(0);
        });
    } else {
        scaled = std::make_shared<ov::op::v1::Multiply>(value, scale_node);
    }

    std::shared_ptr<ov::Node> res;
    if (bias != 0.0f) {
        auto bias_node =
            std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{}, std::vector<float>{bias});
        res = std::make_shared<ov::op::v1::Add>(scaled, bias_node);
    } else {
        res = scaled.get_node_shared_ptr();
    }
    if (res->get_output_element_type(0) != output_type) {
        res = std::make_shared<ov::op::v0::Convert>(res, output_type);
    }

    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
