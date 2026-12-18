// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/// Fuses VariadicSplit of f16 data -> Multiply(gate, s) -> Swish / Gelu -> Multiply(act, up) into one SwiGluWithClamp
/// with scale_factor s, i.e. act(s * gate) * up. ActivationsScaling leaves this pattern: the scale_up of the gate/up
/// projection moves below the split, cancels on the up branch and stays in front of the non-linear activation,
/// which ov::pass::GLUFusion does not match.
class ScaledGLUFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ScaledGLUFusion");
    ScaledGLUFusion();
};

}  // namespace ov::intel_gpu
