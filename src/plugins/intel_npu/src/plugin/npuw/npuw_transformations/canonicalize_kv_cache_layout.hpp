// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "kv_axes_position.hpp"
#include "openvino/pass/pass.hpp"

namespace ov::npuw {

// NPUW expects the KV cache as [batch, heads, seq, head_size], appended on axis 2. Some frontends (the GGUF one)
// keep it as [batch, seq, heads, head_size], appended on axis 1. This pass moves such a cache to the NPUW layout.
//
// Runs on a stateless model, that is after StatefulToStateless. A cache is recognized by name, dataflow and use:
// a past_key_values.N.* Parameter appended to by a Concat that feeds the present.N.* Result, and read by
// ScaledDotProductAttention through an optional head repetition and a [0, 2, 1, 3] Transpose. The repetition must
// be shown to keep the batch and sequence axes. All of the cache moves or none of it does: the model is left
// unchanged unless every KV cache port and every state read by attention belongs to one past/present pair of this
// form, with the same head counts.
//
// Before ([B, S, H, D] cache):                  After ([B, H, S, D] cache):
//
//   past      current                             past      current
//     |          |                                  |          |
//     |          |                                  |   Transpose[0,2,1,3]
//   Concat(axis=1) ----> present                  Concat(axis=2) ----> present
//     |                                             |
//   (Unsqueeze -> Broadcast -> Reshape)           (Unsqueeze -> Broadcast -> Reshape)
//     |                                             |
//   Transpose[0,2,1,3]                              |
//     |                                             |
//   ScaledDotProductAttention                     ScaledDotProductAttention
//
// The head repetition in parentheses is optional, and after the move it repeats axis 1. Convert ops are allowed
// between these, as is a Gather on the batch axis between past and Concat. Any other consumer of a past or of the
// appended cache keeps [B, S, H, D] through an added Transpose[0,2,1,3].
//
// The configured axes may describe the model's own cache (GenAI reads them from the states, so it passes sequence
// axis 1 for such a model) or be the NPUW default (batch 0, sequence 2). Any other value leaves the model alone.
// When the pass returns true the cache is at sequence axis 2, whatever was configured.
class CanonicalizeKVCacheLayout : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::CanonicalizeKVCacheLayout");

    explicit CanonicalizeKVCacheLayout(KVAxesPosition axes) : m_axes(axes) {}

    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    KVAxesPosition m_axes;
};

}  // namespace ov::npuw
