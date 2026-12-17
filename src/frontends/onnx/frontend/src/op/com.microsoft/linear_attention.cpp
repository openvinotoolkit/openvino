// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/linear_attention.hpp"

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "utils/common.hpp"

namespace ov::frontend::onnx::com_microsoft {
namespace opset_1 {
ov::OutputVector linear_attention(const ov::frontend::onnx::Node& node) {
    // query, key, value, past_state (optional), decay (optional), beta (optional)
    common::default_op_checks(node, 3, 6);
    for (const auto* name : {"q_num_heads", "kv_num_heads"}) {
        CHECK_VALID_NODE(node, node.has_attribute(name), "LinearAttention requires the '", name, "' attribute");
    }
    // chunk_size is a scheduling hint only; the windowed 5D state layout is not supported.
    CHECK_VALID_NODE(node,
                     node.get_attribute_value<int64_t>("state_window", 0) == 0,
                     "LinearAttention state_window is not supported");

    // kv_num_heads counts the value and state heads; key heads follow from the key width.
    auto outputs = linear_attention::make_linear_attention(node,
                                                           node.get_attribute_value<int64_t>("q_num_heads"),
                                                           node.get_attribute_value<int64_t>("kv_num_heads"));
    // The contrib op has no per-token states output.
    outputs.pop_back();
    return outputs;
}

ONNX_OP("LinearAttention", OPSET_SINCE(1), com_microsoft::opset_1::linear_attention, MICROSOFT_DOMAIN);
}  // namespace opset_1
}  // namespace ov::frontend::onnx::com_microsoft
