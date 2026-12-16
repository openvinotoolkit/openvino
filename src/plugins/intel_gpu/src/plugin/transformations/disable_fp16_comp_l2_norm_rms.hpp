// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/**
 * @brief Marks the RMS fused by L2NormToRMSLastAxis to stay in FP32, as DisableFP16CompForGemma3RMSPattern does, except
 * the norm of a q/k projection, which runs in f16. The mark takes effect only in an f32 -> f16 ConvertPrecision.
 *
 * ConvertPrecision propagates the mark from the RMS through the same ops as the mark that MarkDivWithEps puts on the
 * decomposed norm, so e.g. a residual stream feeding the norm stays in FP32 too. Known limit: an Exp above the norm
 * behind a Convert of a non-constant input runs in f16 (MarkExpInReduceOpPath kept it in FP32).
 *
 * The RMS is left unmarked when:
 *  - x is a q/k projection output, MatMul -> [VariadicSplit] -> [Reshape | Squeeze | Unsqueeze] -> [Transpose] ->
 *    [Gather], with no node marked to stay in FP32;
 *  - the scaled gamma (gamma / sqrt(N)) is known at compile time.
 * The RMS is found by the rt_info tag that L2NormToRMSLastAxis sets; the tag is erased here. Registered after
 * FoldRMSTransposes, which rebuilds an RMS without the mark.
 */
class DisableFP16CompForL2NormRMS : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DisableFP16CompForL2NormRMS");
    DisableFP16CompForL2NormRMS();
};

}  // namespace ov::intel_gpu
