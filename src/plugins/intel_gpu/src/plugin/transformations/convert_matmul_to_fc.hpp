// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

class ConvertMatMulToFullyConnected: public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvertMatMulToFullyConnected");
    // keep_f16_weights: pass f16 weights kept by KeepConstantsPrecisionAndAddConverts to FullyConnected with f32 activations
    // as is, instead of through a Convert that is constant folded into f32 weights.
    ConvertMatMulToFullyConnected(bool supports_immad = false, bool keep_f16_weights = false);
};

}   // namespace ov::intel_gpu
