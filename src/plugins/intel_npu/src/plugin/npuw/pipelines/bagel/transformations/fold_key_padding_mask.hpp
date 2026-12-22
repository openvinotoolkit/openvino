// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "../bagel_compiled_model.hpp"
#include "openvino/pass/matcher_pass.hpp"

namespace ov::npuw::bagel {

/**
 * @brief Folds an external key-padding attention_mask into Q and K of non-causal 4-input SDPA ops.
 *
 * Rewrites:
 *   Q' = [Q * sqrt((E + 1) / E) | 1]
 *   K' = [K | clamp(mask_row, -limit, limit) * sqrt(E + 1)]
 *   SDPA(Q, K, V, attention_mask) -> SDPA(Q', K', V)
 *
 * SDPA without a scale input divides by sqrt(E + 1), which turns the Q scale into the original
 * 1 / sqrt(E) and the appended column into the original additive key-padding mask. Exact for masks
 * accepted by mask_can_be_folded(), which BagelInferRequest checks per call.
 */
class FoldKeyPaddingMask : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::npuw::bagel::FoldKeyPaddingMask");
    explicit FoldKeyPaddingMask(double bias_limit = kFoldedMaskBiasLimit);
};

}  // namespace ov::npuw::bagel
