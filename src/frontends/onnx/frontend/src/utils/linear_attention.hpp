// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cstdint>

#include "core/node.hpp"
#include "openvino/core/node.hpp"

namespace ov::frontend::onnx::linear_attention {

/// \brief Checks what com.microsoft.LinearAttention and ai.onnx LinearAttention share: 3 to 6 inputs and the
/// required q_num_heads and kv_num_heads attributes. chunk_size is a scheduling hint and is ignored.
void check_common(const ov::frontend::onnx::Node& node);

/// \brief Builds ov::op::v17::LinearAttention from the ONNX inputs query, key, value [B, T, H * D] and the optional
/// past_state, decay and beta, and the attributes update_rule and scale. The packed inputs are split into heads:
/// query into q_heads, value, decay and the state into v_heads, key into heads of the query head size.
///
/// \param node        ONNX node.
/// \param q_heads     Query heads.
/// \param v_heads     Value and state heads.
/// \param with_states Whether to return the per-token states output.
/// \return {output [B, T, max(q_heads, v_heads) * dv], present_state [B, v_heads, dk, dv]} and, with `with_states`,
///          states [B, T, v_heads, dk, dv].
ov::OutputVector make_linear_attention(const ov::frontend::onnx::Node& node,
                                       int64_t q_heads,
                                       int64_t v_heads,
                                       bool with_states);

}  // namespace ov::frontend::onnx::linear_attention
