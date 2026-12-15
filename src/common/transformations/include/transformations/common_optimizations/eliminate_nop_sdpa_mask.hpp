// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API EliminateNopSDPAMask;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief Eliminates constant no-op attention masks from non-causal ScaledDotProductAttention ops.
 *
 * Matches a non-causal v13::ScaledDotProductAttention whose port 3 (attn_mask) originates from a
 * Constant (optionally through Convert and/or BroadcastBase) whose effective values are a no-op:
 *  - element::boolean with all elements equal to true; or
 *  - floating-point (is_real) with all elements equal to 0.0 (including -0.0).
 *
 * Exporters (e.g. torch.export on transformers bidirectional attention) can materialize large
 * constant all-true boolean or all-zero float masks. Removing or collapsing them shrinks IR size,
 * avoids redundant mask reads inside fused SDPA kernels, and prevents backends that do not accept
 * boolean masks from decomposing SDPA into separate MatMul + SoftMax ops.
 *
 * Before (4 inputs):                   After (3 inputs):
 *
 *   Q   K   V   Const(all-true/0)         Q   K   V
 *   │   │   │          │                  │   │   │
 *   │   │   │   [Convert/Broadcast]       │   │   │
 *   └───┴───┴──────────┘                  └───┴───┘
 *     ┌────────┴────────┐             ┌────────┴────────┐
 *     │ SDPA (causal=0) │             │ SDPA (causal=0) │
 *     └─────────────────┘             └─────────────────┘
 *
 * Before (5 or 6 inputs):              After (5 or 6 inputs):
 *
 *   Q   K   V   Const(all-true/0)  scale [sink]    Q   K   V   Const(0.0, [])  scale [sink]
 *   │   │   │          │             │     │       │   │   │         │           │     │
 *   │   │   │   [Convert/Broadcast]  │     │       └───┴───┴─────────┴───────────┴─────┘
 *   └───┴───┴──────────┴─────────────┴─────┘                ┌────────┴────────┐
 *                ┌─────┴───────────┐                        │ SDPA (causal=0) │
 *                │ SDPA (causal=0) │                        └─────────────────┘
 *                └─────────────────┘
 *
 * The mask is simplified only when removing or collapsing it to a scalar cannot change SDPA shape
 * inference, output element type, or hide a runtime broadcast mismatch:
 *  - mask rank is 0 (scalar), or mask rank is in [2, max(rank(Q), rank(K), rank(V))];
 *  - mask[-2], mask[-1], and every leading right-aligned mask batch dimension is 1, or preserves
 *    the pre-mask Q/K/V dimension interval and is proven equal to Q[-2], K[-2]/V[-2], or the
 *    corresponding Q/K/V batch dimension independently of SDPA's own broadcast validation (by
 *    static value, shape symbol when at least one side contains 1, or direct ShapeOf provenance);
 *  - if a BroadcastBase is present, its source-to-target compatibility (including constant
 *    axes_mapping for explicit NONE mode) is statically proven;
 *  - for 4-input SDPA, removing the mask preserves SDPA's output element type (e.g. skipped when
 *    Q, K, and V are all dynamically typed and a floating-point mask constrains the output type);
 *  - for 5- or 6-input SDPA, SDPA's output element type is a supported static floating-point type.
 */
class ov::pass::EliminateNopSDPAMask : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("EliminateNopSDPAMask");
    EliminateNopSDPAMask();
};
