// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

// Masked pending GDN -> live GDN -> state Select becomes one GPU replay op.
class GatedDeltaNetReplayFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("GatedDeltaNetReplayFusion");
    GatedDeltaNetReplayFusion();
};

}  // namespace ov::intel_gpu
