// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Decomposes an f16 ReduceL2 into sqrt(ReduceSum(x * x)) with the sum and the square root in f32.
 *
 * ACL has no L2 reduction, so ReduceL2 is decomposed (ReduceL2Decomposition, in CommonOptimizations) after
 * ConvertPrecision. In f16 the sum of squares exceeds the f16 range (65504) although its square root does not, e.g. at
 * 8192 values about 5: the result is inf. The square is computed in f16 and converted to f32 before the sum, as the
 * Reduce node reads f32 for ReduceSum under f16 anyway; only the reduced tensor is converted back to f16:
 *
 *   x (f16) -> Power(2) -> Convert(f32) -> ReduceSum -> Sqrt -> Convert(f16)
 *
 * Applied to f16 inputs only: the other types (f32; bf16 has the f32 range) do not overflow before the square root.
 */
class DecomposeReduceL2F16 : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DecomposeReduceL2F16");
    DecomposeReduceL2F16();
};

}  // namespace ov::intel_cpu
