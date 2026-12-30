// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/linear_attention.hpp"

#include "core/operator_set.hpp"
#include "exceptions.hpp"

namespace ov::frontend::onnx::ai_onnx {
namespace opset_29 {
ov::OutputVector linear_attention(const ov::frontend::onnx::Node& node) {
    // Operator definition: https://onnx.ai/onnx/operators/onnx__LinearAttention.html
    // Inputs: query, key, value, past_state (optional), decay (optional), beta (optional).
    // Outputs: output, present_state, states (optional).
    linear_attention::check_common(node);
    const auto q_heads = node.get_attribute_value<int64_t>("q_num_heads");
    const auto kv_heads = node.get_attribute_value<int64_t>("kv_num_heads");
    const auto v_num_heads = node.get_attribute_value<int64_t>("v_num_heads", 0);
    CHECK_VALID_NODE(node, v_num_heads >= 0, "LinearAttention v_num_heads must not be negative; got ", v_num_heads);
    CHECK_VALID_NODE(node,
                     q_heads > 0 && kv_heads > 0,
                     "LinearAttention q_num_heads and kv_num_heads must be positive; got ",
                     q_heads,
                     " and ",
                     kv_heads);
    if (v_num_heads > 0) {
        CHECK_VALID_NODE(node,
                         q_heads == kv_heads && v_num_heads % kv_heads == 0,
                         "LinearAttention v_num_heads requires q_num_heads == kv_num_heads and a multiple of "
                         "kv_num_heads; got q_num_heads=",
                         q_heads,
                         ", kv_num_heads=",
                         kv_heads,
                         ", v_num_heads=",
                         v_num_heads);
    } else {
        CHECK_VALID_NODE(node,
                         q_heads % kv_heads == 0,
                         "LinearAttention q_num_heads must be a multiple of kv_num_heads; got ",
                         q_heads,
                         " and ",
                         kv_heads);
    }
    // Value and state heads are v_num_heads, or kv_num_heads when it is 0. `states` is optional.
    return linear_attention::make_linear_attention(node,
                                                   q_heads,
                                                   v_num_heads > 0 ? v_num_heads : kv_heads,
                                                   node.get_outputs_size() >= 3);
}

// The lookup of an opset resolves every registered op to a version at or below it, so the range starts at 1: a
// registration from 29 only would make any model with a lower opset fail. since() would stop at the libonnx opset the
// frontend is built with (below 29); newer imports fall back to the closest lower version.
ONNX_OP("LinearAttention", OPSET_RANGE(1, 29), ai_onnx::opset_29::linear_attention);
}  // namespace opset_29
}  // namespace ov::frontend::onnx::ai_onnx
