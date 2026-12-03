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
// The CB pipeline's model takes its tokens in the batch position:
// SDPAToPagedAttention unsqueezes input_ids, or the inputs_embeds of a VLM, and
// position_ids to [tokens, 1, ...]. After the pass the model takes them as
// [1, tokens, ...], per_layer_inputs too, so its layers work on
// [1, tokens, hidden], which the NPU compiler and the NPUW patterns are
// written for. What reads the tokens first, the PA ops and the pick of the
// sampled rows, keeps its shapes through a Reshape.
//
// The PA blocks of a variant fold into one body only when they are alike, so
// the settings a PA op computes from Constants become Constants, one for all
// layers where they are the same, and the Transposes around a PA op do not
// share their order.
//
// Returns false for a model whose tokens, PA ops or sampled rows are not read
// this way. Such a model may be left half changed.
class PAVariantLayout : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::npuw::PAVariantLayout");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::npuw
