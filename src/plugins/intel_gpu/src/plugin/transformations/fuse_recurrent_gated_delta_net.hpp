// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

inline constexpr char chunked_gdn_stateless[] = "gpu::chunked_gdn_stateless";

class FuseRecurrentGatedDeltaNet : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseRecurrentGatedDeltaNet");
    FuseRecurrentGatedDeltaNet();
};

}  // namespace ov::intel_gpu
