// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/linear_attention.hpp"

#include <string>

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/op/constant.hpp"
#include "utils/common.hpp"

using namespace ov::op;

namespace ov::frontend::onnx::com_microsoft {
namespace opset_1 {
ov::OutputVector linear_attention(const ov::frontend::onnx::Node& node) {
    // query, key, value, past_state (optional), decay (optional), beta (optional)
    common::default_op_checks(node, 3, 6);
    using Inputs = ov::op::internal::LinearAttentionInputs;
    using Rule = ov::op::internal::LinearAttentionUpdateRule;
    const auto onnx_inputs = node.get_ov_inputs();
    const auto present = [&](Inputs idx) {
        return common::is_input_valid(onnx_inputs, static_cast<size_t>(idx));
    };
    for (const auto idx : {Inputs::QUERY, Inputs::KEY, Inputs::VALUE}) {
        CHECK_VALID_NODE(node, present(idx), "LinearAttention input ", static_cast<size_t>(idx), " is required");
    }

    for (const auto* name : {"q_num_heads", "kv_num_heads"}) {
        CHECK_VALID_NODE(node, node.has_attribute(name), "LinearAttention requires the '", name, "' attribute");
    }
    ov::op::internal::LinearAttention::Config config;
    config.q_num_heads = node.get_attribute_value<int64_t>("q_num_heads");
    config.kv_num_heads = node.get_attribute_value<int64_t>("kv_num_heads");
    config.scale = node.get_attribute_value<float>("scale", 0.0f);
    const auto rule = node.get_attribute_value<std::string>("update_rule", "gated_delta");
    if (rule == "linear") {
        config.update_rule = Rule::LINEAR;
    } else if (rule == "gated") {
        config.update_rule = Rule::GATED;
    } else if (rule == "delta") {
        config.update_rule = Rule::DELTA;
    } else {
        CHECK_VALID_NODE(node, rule == "gated_delta", "LinearAttention update_rule '", rule, "' is not supported");
        config.update_rule = Rule::GATED_DELTA;
    }
    // chunk_size is a scheduling hint only; the windowed 5D state layout is not supported.
    CHECK_VALID_NODE(node,
                     node.get_attribute_value<int64_t>("state_window", 0) == 0,
                     "LinearAttention state_window is not supported");

    const bool gated = config.update_rule == Rule::GATED || config.update_rule == Rule::GATED_DELTA;
    const bool delta = config.update_rule == Rule::DELTA || config.update_rule == Rule::GATED_DELTA;
    CHECK_VALID_NODE(node, !gated || present(Inputs::DECAY), "LinearAttention requires `decay` for update_rule ", rule);
    CHECK_VALID_NODE(node, !delta || present(Inputs::BETA), "LinearAttention requires `beta` for update_rule ", rule);

    // Typed empty Constants mark absent inputs; decay and beta are dropped for rules that ignore them, as in ORT.
    const auto absent = v0::Constant::create(onnx_inputs[0].get_element_type(), ov::Shape{0}, {});
    ov::OutputVector inputs(6, absent);
    for (const auto idx : {Inputs::QUERY, Inputs::KEY, Inputs::VALUE, Inputs::PAST_STATE}) {
        if (present(idx)) {
            inputs[static_cast<size_t>(idx)] = onnx_inputs[static_cast<size_t>(idx)];
        }
    }
    if (gated) {
        inputs[static_cast<size_t>(Inputs::DECAY)] = onnx_inputs[static_cast<size_t>(Inputs::DECAY)];
    }
    if (delta) {
        inputs[static_cast<size_t>(Inputs::BETA)] = onnx_inputs[static_cast<size_t>(Inputs::BETA)];
    }

    return std::make_shared<ov::op::internal::LinearAttention>(inputs, config)->outputs();
}

ONNX_OP("LinearAttention", OPSET_SINCE(1), com_microsoft::opset_1::linear_attention, MICROSOFT_DOMAIN);
}  // namespace opset_1
}  // namespace ov::frontend::onnx::com_microsoft
