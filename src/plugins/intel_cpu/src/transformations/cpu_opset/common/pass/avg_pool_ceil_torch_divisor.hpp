// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Makes the divisor of AvgPool(CEIL_TORCH, exclude_pad=false) count only positions inside the explicitly
 * padded input, as ONNX and PyTorch define it.
 *
 * With ceil rounding the last window can extend past `in + pads_end`. oneDNN's include-padding mode divides by the
 * full kernel size, so that extra area is counted. The pass rewrites the pool as
 *     AvgPool(x, exclude_pad=true) * (real positions / padded positions)
 * where exclude_pad semantics agree on every executor. The ratio only depends on shapes: for static spatial
 * dimensions it is one small constant per padded axis, for dynamic ones it is computed in the graph. Windows made
 * only of explicit padding (possible with dilation) are set to 0. Pools whose windows can never extend past the
 * padding are left unchanged.
 */
class AvgPoolCeilTorchDivisor : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("AvgPoolCeilTorchDivisor");
    AvgPoolCeilTorchDivisor();
};

/**
 * @brief Materializes large explicit padding before include-padding CEIL_TORCH AvgPool.
 *
 * Pad(data, explicit zeros) -> AvgPool(exclude_pad=true, zero padding) -> Slice
 * counts explicit zeros in the divisor and excludes ceil overhang. Slice preserves the
 * original output shape, since materializing trailing padding can keep extra windows.
 * Applies only when padding reaches the dilated kernel span and an axis can overhang.
 */
class AvgPoolCeilTorchLargePadding : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("AvgPoolCeilTorchLargePadding");
    AvgPoolCeilTorchLargePadding();
};

}  // namespace ov::intel_cpu
