// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/// Folds a positive scalar Multiply in front of an RMS into the RMS epsilon: RMS(c * x) = RMS(x) with eps / c^2.
/// ActivationsScaling keeps such a Multiply when c < 1 (EliminateScalarMul removes only a scale-up), so that a norm
/// accumulating in FP16 gets a scaled-down input. The GPU RMS kernels accumulate in FP32, which the unscaled sum of
/// squares of f16 values fits, so for data with f16 values (f16, or f32 converted from f16) the Multiply is only an
/// extra kernel. ActivationsScaling leaves it e.g. on the residual stream of weight-compressed LLMs.
class FuseScalarMultiplyIntoRMS : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseScalarMultiplyIntoRMS");
    FuseScalarMultiplyIntoRMS();
};

}  // namespace ov::intel_gpu
