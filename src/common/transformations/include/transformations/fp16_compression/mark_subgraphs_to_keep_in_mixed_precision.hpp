// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/backward_graph_rewrite.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API MarkSugraphsToKeepInMixedPrecision;

constexpr auto float16_min_normalized = float16::from_bits(0x0400);

}  // namespace pass
}  // namespace ov

/*
 * @ingroup ov_transformation_common_api
 * @brief: MarkSugraphsToKeepInMixedPrecision container for marking passes which marks subgraphs
 * to be kept in f32 for mixed precision inference. Includes passes for the following patterns:
 * L2Normalize, MVN, ShapeOf subgraphs, Exp in ReduceOp paths, Division with small eps values,
 * and cumulative trigonometric phases.
 *
 * Cumulative phase can exceed the finite FP16 range before Sin or Cos bounds
 * it. The pass marks the FP32 phase chain without changing its topology.
 *
 * Example after FP16 lowering, with one optional Multiply shown:
 *
 *   Before (without markup)               After (with markup)
 *
 *     Phase input (FP16 eligible)           Phase input (FP16 eligible)
 *               |                                     |
 *               |                            Convert to FP32 if needed
 *               v                                     v
 *           CumSum (FP16)                         CumSum (FP32)
 *               |                                     |
 *               v                                     v
 *       [Multiply] (FP16) <-- scale           [Multiply] (FP32) <-- scale (FP32)
 *               |                                     |
 *               v                                     v
 *       [Layout/resize] (FP16)                [Layout/resize] (FP32)
 *               |                                     |
 *               v                                     v
 *          Sin or Cos (FP16)                    Sin or Cos (FP32)
 *               |                                     |
 *               |                            Convert to FP16 if needed
 *               v                                     v
 *     Consumer (FP16 eligible)              Consumer (FP16 eligible)
 *
 * Brackets denote optional steps. Multiply, Transpose, Reshape, and
 * Interpolate may repeat in any order along the FP32 chain. A Multiply is
 * followed only if its other operand is a Constant or Convert(Constant).
 * The matched region starts at CumSum and ends at Sin or Cos; precision
 * alignment, not this marking pass, inserts boundary Converts.
 */
class ov::pass::MarkSugraphsToKeepInMixedPrecision : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("MarkSugraphsToKeepInMixedPrecision");
    bool run_on_model(const std::shared_ptr<ov::Model>& m) override;
};
