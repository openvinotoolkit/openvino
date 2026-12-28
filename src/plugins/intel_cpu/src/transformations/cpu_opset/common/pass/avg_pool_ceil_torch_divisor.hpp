// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Rewrites AvgPool(CEIL_TORCH, exclude_pad=false) on static spatial dims (see AvgPoolCeilTorchDivisor).
 *
 * The ratio of a window is the product of its per-axis ratios, so the pool is multiplied by one small constant per
 * spatial axis i whose ratios are not all 1, shaped [1, 1, ..., outputs on axis i, ..., 1].
 *
 * Before:                         After:
 *
 *        Data                            Data
 *          │                               │
 *   ┌──────┴──────┐                 ┌──────┴──────┐
 *   │   AvgPool   │                 │   AvgPool   │
 *   │ ceil_torch  │                 │ ceil_torch  │
 *   │ include pad │                 │ exclude pad │
 *   └─────────────┘                 └──────┬──────┘
 *                                          │    ratios of axis i
 *                                     ┌────┴─────┐      │
 *                                     │ Multiply ├──────┘   one per axis with a ratio other than 1
 *                                     └────┬─────┘
 *                                    ┌─────┴──────┐
 *                                    │  [Select]  │   (ratio > 0, x, 0): only if a window has no real input
 *                                    └────────────┘
 */
class AvgPoolCeilTorchDivisorStatic : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("AvgPoolCeilTorchDivisorStatic");
    AvgPoolCeilTorchDivisorStatic();
};

/**
 * @brief Rewrites AvgPool(CEIL_TORCH, exclude_pad=false) on dynamic spatial dims (see AvgPoolCeilTorchDivisor).
 *
 * The ratio is computed in the graph: a tensor of ones shaped [1, 1, spatial dims of Data], zero-padded by the
 * explicit pads, is pooled with exclude_pad, which leaves only the ceil overhang out of its divisor.
 *
 * Before:                         After:
 *
 *        Data                            Data ──────────────┐
 *          │                               │                │
 *   ┌──────┴──────┐                 ┌──────┴──────┐  ┌──────┴───────┐
 *   │   AvgPool   │                 │   AvgPool   │  │ ones of the  │   ShapeOf, Slice, Concat, Broadcast
 *   │ ceil_torch  │                 │ ceil_torch  │  │ spatial dims │
 *   │ include pad │                 │ exclude pad │  └──────┬───────┘
 *   └─────────────┘                 └──────┬──────┘  ┌──────┴───────┐
 *                                          │         │ Pad(explicit │
 *                                          │         │ pads, 0)     │
 *                                          │         └──────┬───────┘
 *                                          │         ┌──────┴───────┐
 *                                          │         │   AvgPool    │   ceil_torch, exclude pad, no pads
 *                                          │         └──────┬───────┘
 *                                          │         ┌──────┴───────┐
 *                                          │         │Slice, Convert│   cut to the output shape
 *                                          │         └──────┬───────┘
 *                                     ┌────┴─────┐          │
 *                                     │ Multiply ├──────────┘
 *                                     └────┬─────┘
 *                                    ┌─────┴──────┐
 *                                    │  [Select]  │   (ratio > 0, x, 0): only if the pool is dilated
 *                                    └────────────┘
 */
class AvgPoolCeilTorchDivisorDynamic : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("AvgPoolCeilTorchDivisorDynamic");
    AvgPoolCeilTorchDivisorDynamic();
};

/**
 * @brief Makes the divisor of AvgPool(CEIL_TORCH, exclude_pad=false) count only positions inside the explicitly
 * padded input, as ONNX and PyTorch define it.
 *
 * With ceil rounding the last window can extend past `in + pads_end`. oneDNN's include-padding mode divides by the
 * full kernel size, so that extra area is counted. The pass rewrites the pool as
 *     AvgPool(x, exclude_pad=true) * (real positions / padded positions)
 * where exclude_pad semantics agree on every executor. The ratio only depends on shapes. Windows made only of
 * explicit padding (possible with dilation) are set to 0.
 *
 * A pool is rewritten when:
 *  - it is AvgPool-14 or AvgPool-16 with explicit pads, exclude_pad=false, CEIL_TORCH rounding and a floating-point
 *    type, on an input of static rank;
 *  - some explicit pad is not zero (without padding both divisors are the same);
 *  - every pad is smaller than the dilated kernel, as the exclude_pad pool requires;
 *  - some input size allowed by the input shape gives a last window that reaches past the explicit padding;
 *  - attributes, dilated kernels and input sizes are at most 2^60, so the geometry fits in int64_t.
 */
class AvgPoolCeilTorchDivisor : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("AvgPoolCeilTorchDivisor");
    AvgPoolCeilTorchDivisor() {
        add_matcher<AvgPoolCeilTorchDivisorStatic>();
        add_matcher<AvgPoolCeilTorchDivisorDynamic>();
    }
};

}  // namespace ov::intel_cpu
