// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::snippets::pass {

/**
 * @interface DeferSoftmaxNormalization
 * @brief Moves the softmax row sums of a decomposed Softmax past the int8 Brgemm that consumes it, so that the
 *        quantizer in between sees exp(x - rowmax) instead of the normalized probabilities.
 *
 * Runs after SoftmaxDecomposition:
 *
 *   Exp ----------> ReduceSum -> PowerStatic(-1)              Exp ----------> ReduceSum -> PowerStatic(-1)
 *    |                              |                          |                              |
 *    +------------> Multiply <------+                          |                              |
 *                      |                                       |                              |
 *   Maximum -> Minimum -> Multiply -> [Round] -> Convert(u8)   Maximum -> ... -> Convert(u8)  |
 *                      |                                 ==>                 |                |
 *                Brgemm(i32) -> Convert(f32)                     Brgemm(i32) -> Convert(f32)  |
 *                                    |                                              |         |
 *                                                                                Multiply <---+
 *
 * The two graphs compute the same function in exact arithmetic. With a quantizer on [0, 1], the left one rounds the
 * probabilities of a long row (about 1/N each) on a grid of step 1/255, while exp(x - rowmax) is exactly 1.0 at every
 * row's maximum. The result differs from the graph as written, so the CPU plugin registers this pass only on request.
 *
 * Applied only when Exp reads x - ReduceMax(x), the clamp leaves [0, 1] untouched, the scaled operand fits in u8, the
 * row max and the row sums reduce the axis the Brgemm contracts, the Brgemm layouts are planar, and the contracted
 * dimension is static and short enough for the i32 accumulator to hold a deferred row.
 * @ingroup snippets
 */
class DeferSoftmaxNormalization : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("snippets::pass::DeferSoftmaxNormalization");
    DeferSoftmaxNormalization();
};

}  // namespace ov::snippets::pass
