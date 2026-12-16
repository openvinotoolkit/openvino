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
 * @brief Lowers LinearAttention to a v5::Loop over the sequence that carries the [dk, dv] state of every kv head.
 *
 * Everything that does not depend on the recurrence runs once, vectorised, before the Loop: the f32 up-conversion,
 * the query scale, exp(decay) and the head expansion (query heads for inverse GQA, shared key heads). The tensors
 * are reshaped so that one token slice broadcasts against the state without any reshape in the Loop body:
 *   q [B, T, Hkv, G, dk], k [B, T, Hkv, dk, 1], v [B, T, Hkv, 1, dv], exp(decay) [B, T, Hkv, dk | 1, 1],
 *   beta [B, T, Hkv | 1, 1, 1], state [B, 1, Hkv, dk, dv]; G = q_num_heads / kv_num_heads query heads share a state.
 *
 * Loop body for token t, specialised to the update rule:
 *   S = S * exp(g_t)                                   (gated rules)
 *   S = S + k_t * beta_t * (v_t - MatMul(k_t^T, S))    (delta rules; S + k_t * v_t otherwise)
 *   o_t = MatMul(q_t, S)
 *
 * Before:
 *   query, key, value, past_state, decay, beta -> LinearAttention -> output, present_state
 * After:
 *   output = Reshape(Loop.concat(o_t)) [B, T, max(Hq, Hkv) * dv], present_state = Squeeze(Loop.final(S))
 *
 * The recurrence runs in f32 and the outputs are converted back to the query and state types. The rewrite needs
 * static hidden sizes and a concrete element type. A plugin that implements the op natively disables it through
 * the transformation callback.
 */
class ov::pass::LinearAttentionDecomposition : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("LinearAttentionDecomposition");
    LinearAttentionDecomposition();

protected:
    ov::OutputVector decompose(const std::shared_ptr<ov::op::internal::LinearAttention>& node);

    // Runs the recurrence over axis 1 on the prepared f32 tensors (layouts above; gate and beta are null outputs
    // when the rule does not use them). Returns {o [B, T, Hkv, G, dv], final state [B, 1, Hkv, dk, dv]}.
    virtual ov::OutputVector make_recurrence(const ov::Output<ov::Node>& query,
                                             const ov::Output<ov::Node>& key,
                                             const ov::Output<ov::Node>& value,
                                             const ov::Output<ov::Node>& state,
                                             const ov::Output<ov::Node>& gate,
                                             const ov::Output<ov::Node>& beta);
};
