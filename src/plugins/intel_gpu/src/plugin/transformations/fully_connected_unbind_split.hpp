// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/// Splits an FC whose output is unbound into P parts into P FCs, one per part, so the wide output is never written
/// and re-read:
///
///   FC(A, W[N, K]) [-> Add(bias)] -> Reshape [-> Transpose] -> Gather(p) for every part p
///   => FC(A, W[p*R:(p+1)*R]) [-> Add(bias part)] -> Reshape [-> Transpose]
///
/// Applies only when every reader of the block is such a Gather, the shapes are static, the weight is a byte-wide
/// rank-2 Constant, and the saved traffic outweighs re-reading the activation P - 1 more times.
class FullyConnectedUnbindSplit : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FullyConnectedUnbindSplit");
    FullyConnectedUnbindSplit();
};

}  // namespace ov::intel_gpu
