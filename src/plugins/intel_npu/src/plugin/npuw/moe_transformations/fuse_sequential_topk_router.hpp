// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov {
namespace npuw {
namespace pass {

/**
 * @brief Derive a two-step argmax router selection from one TopK(k=2).
 *
 * PhiMoE (sparsemixer) selects its two experts in two steps:
 *
 *   logits = MatMul(hidden, router_weight)
 *   v1, i1 = TopK(logits, k=1, MAX)
 *   masked = ScatterElementsUpdate(logits, i1, -inf, axis)
 *   v2, i2 = TopK(masked, k=1, MAX)
 *   sel    = Concat(i1, i2, axis)
 *
 * BatchedMoEPattern can attach the top-k metadata (needed by HOST_ROUTED and DEVICE_ROUTED MoE) only when
 * the expert-mask indices come from one TopK. The pass rewrites the router to
 *
 *   v, i   = TopK(logits, k=2, MAX, SORT_VALUES, stable)
 *   sel    = i
 *   v1, i1 = Slice(v, 0:1, axis), Slice(i, 0:1, axis)
 *   v2, i2 = Slice(v, 1:2, axis), Slice(i, 1:2, axis)
 *
 * The selection and all other users of the two steps (the routing-weight math) then read the same TopK, so
 * experts and weights pair the same way whatever tie rule the backend uses for TopK. When several selections
 * read the same two steps (directly or through index Converts, e.g. one per expert boundary), all of them are
 * replaced, so each one keeps its top-k metadata.
 *
 * The result equals the original when no logit equals the masking value: the stable TopK keeps the lower
 * index first for equal logits, as the two argmax steps do in the reference. When a logit equals the masking
 * value, the original selects the first expert twice; the rewritten router selects two different experts.
 * To keep the pass to router logits, they must come directly from a MatMul.
 *
 * The pass fires only for this structure: TopK k=1 and mode MAX, the same axis everywhere, a masking value
 * of -inf or the lowest finite value of the logits type, the first step's indices in Concat input 0, and at
 * least two candidates on the selection axis for every accepted shape. Other graphs are not changed.
 */
class FuseSequentialTopKRouter : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::npuw::pass::FuseSequentialTopKRouter");
    FuseSequentialTopKRouter();
};

}  // namespace pass
}  // namespace npuw
}  // namespace ov
