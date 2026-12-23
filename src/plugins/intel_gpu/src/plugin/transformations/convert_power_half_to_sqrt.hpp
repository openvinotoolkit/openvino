// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

// Rewrites shape- and type-preserving v1::Power(variance, 0.5) (with an optional standard floating-point Convert
// on the constant) to v0::Sqrt(variance) when variance is a non-negative normalization input
// (ReduceMean/ReduceSum of squared standard floating-point values, with optional non-negative Add/Maximum eps and
// optional Reshape). Restricting to non-negative variance inputs preserves Power(-0.0, 0.5) == +0.0 and
// Power(-inf, 0.5) == +inf semantics on arbitrary tensors while enabling downstream RMSFusion, L2NormToRMS, and
// Convert-wrapped MVNFusion patterns that match v0::Sqrt.
class ConvertPowerHalfToSqrt : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvertPowerHalfToSqrt");
    ConvertPowerHalfToSqrt();
};

}  // namespace ov::intel_gpu
