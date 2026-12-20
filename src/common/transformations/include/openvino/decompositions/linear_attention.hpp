// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/op/linear_attention.hpp"
#include "openvino/pass/node_registry.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {
class NodeRegistry;
}  // namespace pass

namespace decomposition {

/// \brief Lowers v17::LinearAttention to a v5::Loop over the sequence that carries the [dk, dv] state of every value
/// head.
///
/// Everything that does not depend on the recurrence runs once, vectorised, before the Loop: the f32 up-conversion,
/// exp(decay) and the head expansion (query heads when Hq < Hv, shared key heads). The tensors are reshaped so that
/// one token slice broadcasts against the state without any reshape in the Loop body:
///   q [B, T, Hv, G, dk], k [B, T, Hv, dk, 1], v [B, T, Hv, 1, dv], exp(decay) [B, T, Hv, dk | 1, 1],
///   beta [B, T, Hv | 1, 1, 1], state [B, 1, Hv, dk, dv]; G = Hq / Hv query heads share a state (1 when Hq < Hv).
///
/// Loop body for token t, specialised to the update rule:
///   S = S * exp(g_t)                                   (gated rules)
///   S = S + k_t * beta_t * (v_t - MatMul(k_t^T, S))    (delta rules; S + k_t * v_t otherwise)
///   o_t = MatMul(q_t, S)
///
/// The recurrence runs in f32 and the outputs are converted back to the query and state types. Head counts, head
/// sizes and gate layouts must be static and the output element types concrete.
///
/// \param reg   Node registry that collects every node created by the helper.
/// \param node  The LinearAttention node to lower.
/// \return {output, present_state, states}; `states` is an empty Output when it has no consumers.
ov::OutputVector TRANSFORMATIONS_API linear_attention(ov::pass::NodeRegistry& reg,
                                                      const std::shared_ptr<ov::op::v17::LinearAttention>& node);

}  // namespace decomposition
}  // namespace ov
