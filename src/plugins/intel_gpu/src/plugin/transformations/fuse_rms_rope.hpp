// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/manager.hpp"

namespace ov::intel_gpu {

inline constexpr char fuse_rms_rope_epsilon_key[] = "intel_gpu_fuse_rms_rope_epsilon";

class FuseRMSRoPE : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("FuseRMSRoPE");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

class FoldPrefixSliceBeforeGather : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FoldPrefixSliceBeforeGather");
    explicit FoldPrefixSliceBeforeGather(bool require_const_table = false);
};

class TransposeRoPEMatcher : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("TransposeRoPEMatcher");
    TransposeRoPEMatcher();
};

class FuseRoPEGatherCosSin : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseRoPEGatherCosSin");
    FuseRoPEGatherCosSin();
};

class CommuteReshapeBeforeUnaryActivation : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("CommuteReshapeBeforeUnaryActivation");
    CommuteReshapeBeforeUnaryActivation();
};

class CollapseConsecutiveReshapes : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("CollapseConsecutiveReshapes");
    CollapseConsecutiveReshapes();
};

class FoldScalarConstantGather : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("FoldScalarConstantGather");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::intel_gpu
