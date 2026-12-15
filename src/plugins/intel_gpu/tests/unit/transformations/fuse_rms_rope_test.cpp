// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_rms_rope.hpp"

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

namespace ov::test::intel_gpu {
namespace {

struct RmsRopeSpec {
    ov::PartialShape input_shape{1, 4, -1, 256};
    ov::element::Type rms_in_type = ov::element::f16;
    ov::element::Type rms_out_type = ov::element::f16;
    ov::element::Type gamma_type = ov::element::f16;
    ov::Shape gamma_shape{256};
    ov::element::Type cos_sin_type = ov::element::f16;
    double epsilon = 1e-6;
    bool elementwise_affine = true;
    int64_t rms_axis = -1;
    size_t rotary_ndims = 64;
    size_t config_head_size = 64;  // RoPEFusionIOSlicing keeps config.head_size == rotary_ndims
    bool input_trans0213 = false;
    bool output_trans0213 = false;
    bool is_interleaved = false;
    bool input_interleaved = false;
    size_t slice_start = 0;
    size_t slice_stop = 0;
    bool extra_rms_consumer = false;
    bool add_transpose = false;
    std::vector<int64_t> transpose_perm{0, 2, 1, 3};
    bool add_reshape = false;
    std::vector<int64_t> reshape_target{1, 1, 4, 256};
};

std::shared_ptr<ov::Model> build_rms_rope_model(const RmsRopeSpec& spec) {
    auto x = std::make_shared<ov::op::v0::Parameter>(spec.rms_in_type, spec.input_shape);
    auto cos = std::make_shared<ov::op::v0::Parameter>(spec.cos_sin_type, ov::PartialShape{1, 1, -1, static_cast<int64_t>(spec.rotary_ndims)});
    auto sin = std::make_shared<ov::op::v0::Parameter>(spec.cos_sin_type, ov::PartialShape{1, 1, -1, static_cast<int64_t>(spec.rotary_ndims)});
    ov::ParameterVector params{x, cos, sin};

    std::shared_ptr<ov::op::internal::RMS> rms;
    if (spec.elementwise_affine) {
        auto gamma = std::make_shared<ov::op::v0::Parameter>(spec.gamma_type, spec.gamma_shape);
        params.push_back(gamma);
        rms = std::make_shared<ov::op::internal::RMS>(x, gamma, spec.epsilon, spec.rms_out_type, spec.rms_axis);
    } else {
        rms = std::make_shared<ov::op::internal::RMS>(x, spec.epsilon, spec.rms_out_type, spec.rms_axis);
    }

    ov::Output<ov::Node> cur = rms->output(0);
    if (spec.add_reshape) {
        auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{spec.reshape_target.size()}, spec.reshape_target);
        cur = std::make_shared<ov::op::v1::Reshape>(cur, pattern, false);
    }
    if (spec.add_transpose) {
        auto perm = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{spec.transpose_perm.size()}, spec.transpose_perm);
        cur = std::make_shared<ov::op::v1::Transpose>(cur, perm);
    }

    ov::op::internal::RoPE::Config cfg;
    cfg.head_cnt = 4;
    cfg.head_size = spec.config_head_size;
    cfg.rotary_ndims = spec.rotary_ndims;
    cfg.input_trans0213 = spec.input_trans0213;
    cfg.output_trans0213 = spec.output_trans0213;
    cfg.is_interleaved = spec.is_interleaved;
    cfg.input_interleaved = spec.input_interleaved;
    cfg.slice_start = spec.slice_start;
    cfg.slice_stop = spec.slice_stop;

    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{cur, cos, sin}, cfg);
    ov::OutputVector outputs{rope};
    if (spec.extra_rms_consumer) {
        outputs.push_back(rms);
    }
    return std::make_shared<ov::Model>(outputs, params);
}

void expect_fused(const std::shared_ptr<ov::Model>& model, size_t expected_head_size, float expected_eps) {
    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::FuseRMSRoPE>();
    ASSERT_TRUE(manager.run_passes(model));

    size_t rms_count = 0;
    std::shared_ptr<ov::op::internal::RoPE> fused_rope;
    for (const auto& op : model->get_ops()) {
        rms_count += ov::is_type<ov::op::internal::RMS>(op);
        if (auto r = ov::as_type_ptr<ov::op::internal::RoPE>(op)) {
            fused_rope = r;
        }
    }
    EXPECT_EQ(rms_count, 0u);
    ASSERT_NE(fused_rope, nullptr);
    EXPECT_EQ(fused_rope->get_input_size(), 4u);
    EXPECT_EQ(fused_rope->get_config().head_size, expected_head_size);
    const auto it = fused_rope->get_rt_info().find(ov::intel_gpu::fuse_rms_rope_epsilon_key);
    ASSERT_NE(it, fused_rope->get_rt_info().end());
    EXPECT_FLOAT_EQ(it->second.as<float>(), expected_eps);
}

void expect_not_fused(const std::shared_ptr<ov::Model>& model) {
    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::FuseRMSRoPE>();
    EXPECT_FALSE(manager.run_passes(model));

    size_t rms_count = 0;
    std::shared_ptr<ov::op::internal::RoPE> rope;
    for (const auto& op : model->get_ops()) {
        rms_count += ov::is_type<ov::op::internal::RMS>(op);
        if (auto r = ov::as_type_ptr<ov::op::internal::RoPE>(op)) {
            rope = r;
        }
    }
    EXPECT_EQ(rms_count, 1u);
    ASSERT_NE(rope, nullptr);
    EXPECT_EQ(rope->get_input_size(), 3u);
    EXPECT_EQ(rope->get_rt_info().count(ov::intel_gpu::fuse_rms_rope_epsilon_key), 0u);
}

}  // namespace

TEST(FuseRMSRoPETest, FusesFullHead) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 4, -1, 128};
    spec.gamma_shape = {128};
    spec.rotary_ndims = 128;
    spec.config_head_size = 128;
    expect_fused(build_rms_rope_model(spec), 128, 1e-6f);
}

TEST(FuseRMSRoPETest, FusesPartialRoPEHead256Rotary64) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 16, -1, 256};
    spec.gamma_shape = {256};
    spec.rotary_ndims = 64;
    spec.config_head_size = 64;
    expect_fused(build_rms_rope_model(spec), 256, 1e-6f);
}

TEST(FuseRMSRoPETest, FusesPartialRoPEWithInputTrans0213) {
    RmsRopeSpec spec;
    spec.input_shape = {1, -1, 16, 256};
    spec.gamma_shape = {256};
    spec.rotary_ndims = 64;
    spec.config_head_size = 64;
    spec.input_trans0213 = true;
    expect_fused(build_rms_rope_model(spec), 256, 1e-6f);
}

TEST(FuseRMSRoPETest, FusesPartialRoPEThroughViewChain) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 4, 256};
    spec.gamma_shape = {1, 1, 256};
    spec.rotary_ndims = 64;
    spec.config_head_size = 64;
    spec.add_reshape = true;
    spec.reshape_target = {1, 1, 4, 256};
    spec.add_transpose = true;
    spec.transpose_perm = {0, 2, 1, 3};
    expect_fused(build_rms_rope_model(spec), 256, 1e-6f);
}

TEST(FuseRMSRoPETest, FusesPartialRoPENonVectorAlignedTail) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 4, 8, 72};
    spec.gamma_shape = {72};
    spec.rotary_ndims = 64;
    spec.config_head_size = 64;
    expect_fused(build_rms_rope_model(spec), 72, 1e-6f);
}

TEST(FuseRMSRoPETest, RejectsUnalignedRotaryNdims) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 4, 8, 128};
    spec.gamma_shape = {128};
    spec.rotary_ndims = 48;
    spec.config_head_size = 48;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsRotaryNdimsExceedingHeadSize) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 4, 8, 64};
    spec.gamma_shape = {64};
    spec.rotary_ndims = 128;
    spec.config_head_size = 64;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsGammaSizeMismatch) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 4, 8, 256};
    spec.gamma_shape = {64};
    spec.rotary_ndims = 64;
    spec.config_head_size = 64;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsGammaNonLastDimensionBroadcast) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 4, 256, 256};
    spec.gamma_shape = {256, 1};
    spec.rotary_ndims = 64;
    spec.config_head_size = 64;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsNonF16Data) {
    RmsRopeSpec spec;
    spec.rms_in_type = ov::element::f32;
    spec.rms_out_type = ov::element::f32;
    spec.gamma_type = ov::element::f32;
    spec.cos_sin_type = ov::element::f32;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsF32RmsInputWithF16Output) {
    RmsRopeSpec spec;
    spec.rms_in_type = ov::element::f32;
    spec.rms_out_type = ov::element::f16;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsNonF16CosSin) {
    RmsRopeSpec spec;
    spec.cos_sin_type = ov::element::f32;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsNonLastRmsAxis) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 256, 4, 256};
    spec.rms_axis = 1;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsNoAffineGamma) {
    RmsRopeSpec spec;
    spec.elementwise_affine = false;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsMultipleRmsConsumers) {
    RmsRopeSpec spec;
    spec.extra_rms_consumer = true;
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsTransposeMovingLastAxis) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 4, 256, 8};
    spec.gamma_shape = {8};
    spec.add_transpose = true;
    spec.transpose_perm = {0, 1, 3, 2};
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsReshapeChangingLastDim) {
    RmsRopeSpec spec;
    spec.input_shape = {1, 1, 1024};
    spec.gamma_shape = {1024};
    spec.add_reshape = true;
    spec.reshape_target = {1, 4, 1, 256};
    expect_not_fused(build_rms_rope_model(spec));
}

TEST(FuseRMSRoPETest, RejectsInterleavedAndSlicedRoPE) {
    {
        RmsRopeSpec spec;
        spec.is_interleaved = true;
        expect_not_fused(build_rms_rope_model(spec));
    }
    {
        RmsRopeSpec spec;
        spec.input_interleaved = true;
        expect_not_fused(build_rms_rope_model(spec));
    }
    {
        RmsRopeSpec spec;
        spec.slice_start = 0;
        spec.slice_stop = 256;
        expect_not_fused(build_rms_rope_model(spec));
    }
}

}  // namespace ov::test::intel_gpu
