// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

/**
 * @ingroup ov_transformation_common_api
 * @brief MarkSumDivCount keeps a mean computed as a sum divided by a count or a length in fp32: sum(x * mask, 1) /
 * mask.sum(1) (HF ModernBERT, wav2vec2 heads) or x.sum(1) / x.shape[1]. The sum grows with the length and can exceed
 * the fp16 range although the mean does not. With a static length, ConvertDivideWithConstant turns the division into
 * a Multiply by c = 1 / L.
 *
 *        X        divisor                              X
 *        │           │                                 │
 *   ReduceSum*       │                            ReduceSum*    Constant* c [-> Convert*]
 *        └─ Divide* ─┘                                 └─── Multiply* ───┘
 *
 *   *:        marked by the pass: its conversion to f16 is disabled, so an f32 node stays in f32
 *   divisor:  count | Maximum*(count, B) | Clamp*(count) | Minimum*(Maximum*(count, B), B) | any other (unmarked)
 *   count:    ReduceSum* | Convert*
 *   B:        Constant* [-> Convert*]
 *
 * - ReduceSum of the numerator: f32 only, as MarkSugraphsToKeepInMixedPrecision and AlignMixedFP32FP16Types skip
 *   models without f32: a marked sum of another type (bf16 on GPU, which also maps bf16 -> f16) would keep it with no
 *   Converts around it.
 * - Guard against a zero count: PyTorch clamp(min=1) -> Maximum, ONNX Clip <= 10 -> Clamp, ONNX Clip-11 and TF
 *   clip_by_value -> Minimum(Maximum) (fused into Clamp only by MOC). Maximum and Minimum match in both input orders.
 * - Multiply: c is a floating-point single value with |c| < 1 (negative allowed: a negated mean); with |c| >= 1 the
 *   product overflows whenever the sum does.
 * - Numerator ReduceSum and the root: the overflow is in the sum, and the root reads it.
 * - The count and its guard with the bounds B: unmarked, they would compute or output f16, where a count above 2048 is
 *   not exact; marking the guard alone leaves the count it reads in f16.
 * - Constant c (and its decompression Convert): 1 / L is subnormal in fp16 from L = 16385.
 *
 * The CPU and GPU plugins register it between MarkSugraphsToKeepInMixedPrecision and AlignMixedFP32FP16Types: after
 * the mark propagation of the model and of all its bodies, so the marks spread neither up the residual stream nor
 * down, and before the Converts are inserted around the marked nodes. Bodies are visited by the usual GraphRewrite
 * recursion.
 * Out of scope (the divisor is not marked): a computed guard bound, as it would stay f16 and be the divisor whenever
 * above the count; a shape op between a count ReduceSum and its guard, or between the count or its guard and the
 * Divide. Also out of scope: a product before the sum that overflows by itself (non-0/1 weights: only the sum is
 * kept); a shape op between the sum and the root (no match).
 */
class TRANSFORMATIONS_API MarkSumDivCount : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MarkSumDivCount");
    MarkSumDivCount();
};

}  // namespace pass
}  // namespace ov
