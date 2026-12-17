// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/linear_attention.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API LinearAttentionDecomposition;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief Lowers v17::LinearAttention to a v5::Loop over the sequence that carries the [dk, dv] state of every value
 * head.
 *
 * Everything that does not depend on the recurrence runs once, vectorised, before the Loop: the f32 up-conversion,
 * exp(decay) and the head expansion (query heads when Hq < Hv, shared key heads). The tensors are reshaped so that
 * one token slice broadcasts against the state without any reshape in the Loop body:
 *   q [B, T, Hv, G, dk], k [B, T, Hv, dk, 1], v [B, T, Hv, 1, dv], exp(decay) [B, T, Hv, dk | 1, 1],
 *   beta [B, T, Hv | 1, 1, 1], state [B, 1, Hv, dk, dv]; G = Hq / Hv query heads share a state (1 when Hq < Hv).
 *
 * Loop body for token t, specialised to the update rule:
 *   S = S * exp(g_t)                                   (gated rules)
 *   S = S + k_t * beta_t * (v_t - MatMul(k_t^T, S))    (delta rules; S + k_t * v_t otherwise)
 *   o_t = MatMul(q_t, S)
 *
 * Before:
 *   query, key, value, [past_state], [decay], [beta] -> LinearAttention -> output, present_state, states
 * After:
 *   output = Reshape(scale * Loop.concat(o_t)) [B, T, max(Hq, Hv), dv], present_state = Squeeze(Loop.final(S)),
 *   states = Loop.concat(S) [B, T, Hv, dk, dv], built only when `states` has consumers.
 *
 * The recurrence runs in f32 and the outputs are converted back to the query and state types. The rewrite needs
 * static head counts, head sizes and gate layouts and a concrete element type. A plugin that implements the op
 * natively disables it through the transformation callback.
 */
class ov::pass::LinearAttentionDecomposition : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("LinearAttentionDecomposition");
    LinearAttentionDecomposition();

private:
    // Returns {output, present_state, states}; states is an empty Output when it has no consumers.
    ov::OutputVector decompose(const std::shared_ptr<ov::op::v17::LinearAttention>& node);

    // Runs the recurrence over axis 1 on the prepared f32 tensors (layouts above; gate and beta are empty outputs
    // when the rule does not use them). Returns {o [B, T, Hv, G, dv], final state [B, 1, Hv, dk, dv]} and, with
    // with_states, the per-token states [B, T, Hv, dk, dv].
    ov::OutputVector make_recurrence(const ov::Output<ov::Node>& query,
                                     const ov::Output<ov::Node>& key,
                                     const ov::Output<ov::Node>& value,
                                     const ov::Output<ov::Node>& state,
                                     const ov::Output<ov::Node>& gate,
                                     const ov::Output<ov::Node>& beta,
                                     bool with_states);
};
