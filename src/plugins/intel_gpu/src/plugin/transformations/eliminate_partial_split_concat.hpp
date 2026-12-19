// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/**
 * @brief Replaces a contiguous, in-order run of all outputs of a v1::Split / v1::VariadicSplit inside the input list
 * of a v0::Concat with the Split data input, when both ops use the same (normalized) axis.
 *
 * Before:
 *
 *     x -> Split(axis) -> out0, out1, ..., outN-1
 *     Concat(axis)(a, out0, out1, ..., outN-1, b)
 *
 * After:
 *
 *     Concat(axis)(a, x, b)
 *
 * Conditions:
 * - the Concat has a static rank (pattern predicate) and the Split axis is a scalar constant;
 * - the run starts at Split output 0 and holds every Split output in order;
 * - at least one Concat input is not part of the run: a Concat made only of the run is left to
 *   ov::pass::EliminateSplitConcat.
 * The Split is kept for its other consumers. Several runs in one Concat are all replaced.
 *
 * Example: YOLO C2f / C3k2 blocks, Concat(split.0, split.1, bottleneck(split.1)).
 *
 * Why the pass is in the GPU plugin and not in ov::pass::EliminateSplitConcat:
 * - EliminateSplitConcat is part of NopElimination and removes a Concat that is a no-op. This pass rewrites a Concat
 *   that is still needed, and the Split usually stays alive, so the data input gets one more consumer.
 * - Whether this helps depends on how a plugin runs Split and Concat. In the GPU plugin each Split output becomes a
 *   Crop, and a Crop that cannot be fused in place runs as a kernel. On YOLO26m the pass reduced the executed Crops
 *   from 23 to 15. The change was measured only with the GPU plugin. In common transformations it would change the
 *   graph for every plugin without data on the others.
 */
class EliminatePartialSplitConcat : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("EliminatePartialSplitConcat");
    EliminatePartialSplitConcat();
};

}  // namespace ov::intel_gpu
