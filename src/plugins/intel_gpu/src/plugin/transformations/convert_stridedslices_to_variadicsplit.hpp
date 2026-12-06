// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/**
 * @brief Replaces 2..8 unit-stride StridedSlice consumers that form a complete,
 *        contiguous, non-overlapping partition of a FullyConnected / FullyConnectedCompressed
 *        output along a static axis with a single VariadicSplit (enabling zero-copy Crop
 *        buffer views and downstream GLUFusion).
 */
class ConvertStridedSlicesToVariadicSplit : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ConvertStridedSlicesToVariadicSplit");
    ConvertStridedSlicesToVariadicSplit();
};

}   // namespace ov::intel_gpu
