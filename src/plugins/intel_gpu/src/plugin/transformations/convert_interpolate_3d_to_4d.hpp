// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/**
 * @brief Converts eligible rank-3 LINEAR_ONNX Interpolate-4/11 operations to
 *        rank 4 using Unsqueeze -> Interpolate -> Squeeze for GPU execution.
 *
 * Supports constant scales/sizes and constant or omitted axes when resizing
 * only the last spatial dimension, preserving batch and channel dimensions.
 * Padding must be zero and antialiasing disabled.
 */
class ConvertInterpolate3DTo4D : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvertInterpolate3DTo4D");
    ConvertInterpolate3DTo4D();
};

}  // namespace ov::intel_gpu
