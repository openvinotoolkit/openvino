// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cstdint>

#include "core/node.hpp"
#include "openvino/core/node.hpp"

namespace ov::frontend::onnx::linear_attention {

/// \brief Builds ov::op::v17::LinearAttention from the ONNX LinearAttention inputs and attributes shared by
/// com.microsoft.LinearAttention and ai.onnx LinearAttention: inputs query, key, value [B, T, H * D] and the
/// optional past_state, decay and beta; attributes update_rule and scale.
///
/// The packed inputs are split into heads: query into q_heads, value, decay and the state into v_heads, key into
/// heads of the query head size. Absent past_state and the decay or beta of a rule that does not read them become
/// Constant placeholders of Shape{0}.
///
/// \param node    ONNX node.
/// \param q_heads Query heads.
/// \param v_heads Value and state heads.
/// \return {output [B, T, max(q_heads, v_heads) * dv], present_state [B, v_heads, dk, dv],
///          states [B, T, v_heads, dk, dv]}.
ov::OutputVector make_linear_attention(const ov::frontend::onnx::Node& node, int64_t q_heads, int64_t v_heads);

}  // namespace ov::frontend::onnx::linear_attention
