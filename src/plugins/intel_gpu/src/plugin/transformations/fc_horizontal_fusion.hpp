// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

class FullyConnectedHorizontalFusion: public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FullyConnectedHorizontalFusion");
    FullyConnectedHorizontalFusion(bool fuse_mlp_swiglu = false,
                                   bool use_segmented_gguf_weights = false,
                                   bool evict_folded_weights = false);
};

}   // namespace ov::intel_gpu
