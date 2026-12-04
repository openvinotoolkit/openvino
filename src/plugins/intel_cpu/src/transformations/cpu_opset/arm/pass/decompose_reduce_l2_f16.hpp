// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Decomposes an f16 ReduceL2 into sqrt(ReduceSum(x * x)) with the square, the sum and the square root in f32.
 *
 * In f16 the squares and their sum leave the f16 range although the square root does not: 256 squared is inf (above
 * 65504), 2^-13 squared is 0 (below 2^-25, half the smallest f16 subnormal), and 8192 values about 5 sum to inf. The
 * input is converted to f32 first and only the reduced tensor is converted back to f16:
 *
 *   x (f16) -> Convert(f32) -> Power(2) -> ReduceSum -> Sqrt -> Convert(f16)
 *
 * Runs after ConvertPrecision and ReduceMerge (CommonOptimizations, where the CPU plugin keeps an f16 ReduceL2 from
 * ReduceL2Decomposition), so the element types are final and consecutive ReduceL2 are merged into one. The ReduceL2
 * nodes the f16 Reduce executor takes whole (the transformation callback returns true) stay whole.
 *
 * Applied to f16 inputs only: the other types (f32; bf16 has the f32 range) do not overflow before the square root.
 */
class DecomposeReduceL2F16 : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DecomposeReduceL2F16");
    DecomposeReduceL2F16();
};

}  // namespace ov::intel_cpu
