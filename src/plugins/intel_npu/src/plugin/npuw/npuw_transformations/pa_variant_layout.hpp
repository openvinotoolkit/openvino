// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "openvino/pass/pass.hpp"

namespace ov::npuw {

// Gives the layers of a PagedAttention model the layout of the NPUW LLM
// models, so that it can be reshaped into static variants for NPU.
//
// The CB pipeline's model takes its tokens in the batch position. That comes
// from SDPAToPagedAttention::run_on_model (sdpa_to_paged_attention.cpp): it
// flattens input_ids, or the inputs_embeds of a VLM, and position_ids, and
// unsqueezes them to [tokens, 1, ...] for layers it leaves as exported, on
// [batch, tokens, hidden]. The pass gives them a batch of one, per_layer_inputs
// too, which the NPU compiler and the NPUW patterns are written for:
//
//     input_ids [tokens]                    input_ids [1, tokens]
//     Unsqueeze [tokens, 1]
//     layers    [tokens, 1, hidden]         layers    [1, tokens, hidden]
//                                           Reshape   added
//     PA op     [tokens, heads * size]      PA op     [tokens, heads * size]
//     Reshape   [tokens, 1, heads, size]    Reshape   [1, tokens, heads, size]
//     layers    [tokens, 1, hidden]         layers    [1, tokens, hidden]
//                                           Reshape   added
//     Gather    [tokens, 1, hidden]         Gather    [tokens, 1, hidden]
//
// The 1 moves past the tokens without moving data, so the Reshapes are exact.
// Outside the PA ops a layer works on each token on its own, so it gives the
// same rows for a batch as for a sequence. The pass asserts this layout.
//
// The PA blocks of a variant fold into one body only when they are alike, so
// the settings a PA op computes from Constants become Constants.
class PAVariantLayout : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::PAVariantLayout");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::npuw
