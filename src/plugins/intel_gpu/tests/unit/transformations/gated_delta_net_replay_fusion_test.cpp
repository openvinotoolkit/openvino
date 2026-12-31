// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/gated_delta_net_replay_fusion.hpp"

#include "common_test_utils/ov_test_utils.hpp"
#include "gated_delta_net_replay_model.hpp"
#include "intel_gpu/op/gated_delta_net_replay.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::test::intel_gpu {
namespace {

class GatedDeltaNetReplayFusionTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::intel_gpu::GatedDeltaNetReplayFusion>();
    }

    void expect_fusion(bool interleaved) {
        model = make_gated_delta_net_replay_model(-1, -1, 16, 8, interleaved).model;

        const auto reference = make_gated_delta_net_replay_model(-1, -1, 16, 8, interleaved);
        const auto fused = std::make_shared<ov::intel_gpu::op::GatedDeltaNetReplay>(reference.fused_inputs, !interleaved);
        fused->set_friendly_name("live_gdn");
        ov::disable_conversion(fused, element::f16);
        model_ref = std::make_shared<Model>(fused->outputs(), reference.model->get_parameters());
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        // The replay node replaces two output producers with different names.
        disable_result_friendly_names_check();
    }
};

TEST_F(GatedDeltaNetReplayFusionTest, GroupedHeads) {
    expect_fusion(false);
}

TEST_F(GatedDeltaNetReplayFusionTest, InterleavedHeadsWithGather) {
    expect_fusion(true);
}

TEST_F(GatedDeltaNetReplayFusionTest, PreservesUsedPendingAttention) {
    model = make_gated_delta_net_replay_model(-1, -1, 16, 8, false, ReplayPattern::expose_pending_attention).model;
}

TEST_F(GatedDeltaNetReplayFusionTest, PreservesFusedQkNormalization) {
    model = make_gated_delta_net_replay_model(-1, -1, 16, 8, false, ReplayPattern::fuse_qk_l2norm).model;
}

TEST_F(GatedDeltaNetReplayFusionTest, PreservesNonIotaMask) {
    model = make_gated_delta_net_replay_model(-1, -1, 16, 8, false, ReplayPattern::non_iota_mask).model;
}

TEST_F(GatedDeltaNetReplayFusionTest, PreservesFp16Graph) {
    model = make_gated_delta_net_replay_model(-1, -1, 16, 8, false, ReplayPattern::canonical, element::f16).model;
}

TEST_F(GatedDeltaNetReplayFusionTest, PreservesConvertedCommit) {
    model = make_gated_delta_net_replay_model(-1, -1, 16, 8, false, ReplayPattern::convert_commit).model;
}

}  // namespace
}  // namespace ov::test::intel_gpu
