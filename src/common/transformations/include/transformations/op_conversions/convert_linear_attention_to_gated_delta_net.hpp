// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API ConvertLinearAttentionToGatedDeltaNet;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief Maps a v17::LinearAttention node that GatedDeltaNet can express onto it, so plugins with a native
 * GatedDeltaNet kernel skip the Loop decomposition.
 *
 * Applies to the gated_delta rule with a per-head decay [B, T, Hv], query heads equal to key heads, value heads a
 * multiple of them (GatedDeltaNet's value-head grouping), an f32 or f16 query whose type the state shares
 * (GatedDeltaNet carries the state in the query type; f16 only with the default scale), a sequence that is not
 * statically empty and an unused `states` output. Everything else is left to LinearAttentionDecomposition.
 *
 * Before:
 *   query [B, T, H, dk], key [B, T, H, dk], value [B, T, Hv, dv], past_state, decay [B, T, Hv], beta
 *       -> LinearAttention -> output, present_state
 * After:
 *   GatedDeltaNet(query, key, value, past_state or zeros, decay, beta broadcast to [B, T, Hv])
 *   output = GatedDeltaNet.0 (* scale * sqrt(dk) for a non-default f32 scale), present_state = GatedDeltaNet.1
 */
class ov::pass::ConvertLinearAttentionToGatedDeltaNet : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvertLinearAttentionToGatedDeltaNet");
    ConvertLinearAttentionToGatedDeltaNet();
};
