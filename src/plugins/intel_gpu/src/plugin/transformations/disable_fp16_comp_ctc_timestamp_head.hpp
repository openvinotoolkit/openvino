// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/**
 * @brief Keeps the PyTorch-exported Cohere ASR timestamp projection in FP32.
 *
 * Matches Conv1D(kernel=1) -> Add(bias) in the alignment_head.word_timestamp_head
 * module. Its pre-normalization encoder activations can produce logits outside
 * the FP16 range. The module scope avoids promoting ordinary pointwise convolutions.
 */
class DisableFP16CompForCTCTimestampHead : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DisableFP16CompForCTCTimestampHead");
    DisableFP16CompForCTCTimestampHead();
};

}  // namespace ov::intel_gpu
