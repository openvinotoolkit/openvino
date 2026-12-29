// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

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
 * The graph is built by ov::decomposition::linear_attention (see openvino/decompositions/linear_attention.hpp).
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
};
