// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "transformations_visibility.hpp"

namespace ov::pass {

/**
 * @ingroup ov_transformation_common_api
 * @brief Marks f16 Math-type operations that directly feed a discontinuous operation with the KeepF16Rounding
 * rt_info attribute.
 *
 * A plugin that runs an f16 model in f32 drops the f16 rounding of every intermediate value. That rounding matters
 * right before an operation whose result jumps at some value: cos(x) == 0.99991 stays below 1.0 in f32, but rounds to
 * exactly 1.0 in f16, so Floor gives 0 instead of 1. The discontinuous operations handled are Floor, Ceiling, Round,
 * Sign, Mod and FloorMod (Mod and FloorMod are matched on either input).
 *
 * +------------+     +-------------------------------------------------+
 * | Math (f16) |---->| Floor / Ceiling / Round / Sign / Mod / FloorMod |
 * +------------+     +-------------------------------------------------+
 *
 * The pass changes no element types and inserts no nodes. A plugin that runs the marked node in f32 reads the
 * attribute and rounds the node output to f16 inside its kernel, as an f16 kernel would.
 */
class TRANSFORMATIONS_API MarkMathBeforeDiscontinuousOpsToKeepF16Rounding : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MarkMathBeforeDiscontinuousOpsToKeepF16Rounding");
    MarkMathBeforeDiscontinuousOpsToKeepF16Rounding();
};

}  // namespace ov::pass
