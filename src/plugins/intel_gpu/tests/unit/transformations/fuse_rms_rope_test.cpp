// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_rms_rope.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/manager.hpp"
#include "ov_ops/rms.hpp"
#include "ov_ops/rotary_positional_embeddings.hpp"

namespace ov::test::intel_gpu {

TEST(FuseRMSRoPETests, PartialRoPEAndFp32CosSinFusesCleanly) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 8, -1, 256});
    auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, 64});
    auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, 64});
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1, 256}, {1.0f});

    auto rms = std::make_shared<ov::op::internal::RMS>(input, gamma, 1e-6);
    ov::op::internal::RoPE::Config config;
    config.head_cnt = 8;
    config.head_size = 256;
    config.rotary_ndims = 64;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rms, cos, sin}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos, sin});

    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::FuseRMSRoPE>();
    manager.run_passes(model);

    size_t rms_cnt = 0;
    std::shared_ptr<ov::op::internal::RoPE> fused_rope;
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::internal::RMS>(op)) {
            ++rms_cnt;
        }
        if (auto r = ov::as_type_ptr<ov::op::internal::RoPE>(op)) {
            fused_rope = r;
        }
    }
    EXPECT_EQ(rms_cnt, 0u);
    ASSERT_NE(fused_rope, nullptr);
    EXPECT_EQ(fused_rope->get_input_size(), 4u);
    ASSERT_TRUE(fused_rope->get_rt_info().count(ov::intel_gpu::fuse_rms_rope_epsilon_key) > 0);
    EXPECT_FLOAT_EQ(fused_rope->get_rt_info().at(ov::intel_gpu::fuse_rms_rope_epsilon_key).as<float>(), 1e-6f);
}

TEST(FuseRMSRoPETests, NonAffineRMSAndPostTransposePreservesEpsilonKey) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 8, 256});
    auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 256});
    auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 256});

    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
    auto tr = std::make_shared<ov::op::v1::Transpose>(input, order);
    auto rms = std::make_shared<ov::op::internal::RMS>(tr, 1e-5);

    ov::op::internal::RoPE::Config config;
    config.head_cnt = 8;
    config.head_size = 256;
    config.rotary_ndims = 256;
    config.input_trans0213 = false;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rms, cos, sin}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos, sin});

    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::FuseRMSRoPE>();
    auto cleanup = manager.register_pass<ov::pass::GraphRewrite>();
    cleanup->add_matcher<ov::intel_gpu::TransposeRoPEMatcher>();
    manager.run_passes(model);

    size_t rms_cnt = 0;
    size_t tr_cnt = 0;
    std::shared_ptr<ov::op::internal::RoPE> fused_rope;
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::internal::RMS>(op)) {
            ++rms_cnt;
        }
        if (ov::is_type<ov::op::v1::Transpose>(op)) {
            ++tr_cnt;
        }
        if (auto r = ov::as_type_ptr<ov::op::internal::RoPE>(op)) {
            fused_rope = r;
        }
    }
    EXPECT_EQ(rms_cnt, 0u);
    EXPECT_EQ(tr_cnt, 0u);
    ASSERT_NE(fused_rope, nullptr);
    EXPECT_EQ(fused_rope->get_input_size(), 3u);
    EXPECT_TRUE(fused_rope->get_config().input_trans0213);
    ASSERT_TRUE(fused_rope->get_rt_info().count(ov::intel_gpu::fuse_rms_rope_epsilon_key) > 0);
    EXPECT_FLOAT_EQ(fused_rope->get_rt_info().at(ov::intel_gpu::fuse_rms_rope_epsilon_key).as<float>(), 1e-5f);
}

TEST(FuseRMSRoPETests, RejectsNonPerHeadRMS) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 2048});
    auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 256});
    auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 256});

    // Non-affine RMS over full 2048 hidden size followed by Reshape to [1, -1, 8, 256] MUST NOT fuse as per-head RMS!
    auto rms_full = std::make_shared<ov::op::internal::RMS>(input, 1e-6);
    auto shape_4d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 0, 8, 256});
    auto view = std::make_shared<ov::op::v1::Reshape>(rms_full, shape_4d, true);

    ov::op::internal::RoPE::Config config;
    config.head_cnt = 8;
    config.head_size = 256;
    config.rotary_ndims = 256;
    config.input_trans0213 = true;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{view, cos, sin}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos, sin});

    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::FuseRMSRoPE>();
    ASSERT_FALSE(manager.run_passes(model));
}

TEST(FuseRMSRoPETests, PrefixSliceGatherFoldsIntoRoPEGatherPositionArg) {
    // Case 1: Standard [1, 16, ?, 64] RoPE with [1, ?] pos_ids -> keeps [1, ?] pos_ids directly.
    {
        auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 16, -1, 64});
        auto pos = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, -1});
        auto seq_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1});

        auto cos_tbl = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32768, 64}, {0.5f});
        auto sin_tbl = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32768, 64}, {0.5f});
        auto zero = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto one = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});

        auto c_sl = std::make_shared<ov::op::v8::Slice>(cos_tbl, zero, seq_len, one, zero);
        auto s_sl = std::make_shared<ov::op::v8::Slice>(sin_tbl, zero, seq_len, one, zero);
        auto g_axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
        auto c_g = std::make_shared<ov::op::v8::Gather>(c_sl, pos, g_axis);
        auto s_g = std::make_shared<ov::op::v8::Gather>(s_sl, pos, g_axis);
        auto u_ax = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto c_u = std::make_shared<ov::op::v0::Unsqueeze>(c_g, u_ax);
        auto s_u = std::make_shared<ov::op::v0::Unsqueeze>(s_g, u_ax);

        ov::op::internal::RoPE::Config config;
        config.head_cnt = 16;
        config.head_size = 64;
        config.rotary_ndims = 64;
        auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{q, c_u, s_u}, config);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{q, pos, seq_len});

        ov::pass::Manager manager;
        auto rw = manager.register_pass<ov::pass::GraphRewrite>();
        rw->add_matcher<ov::intel_gpu::FoldPrefixSliceBeforeGather>();
        rw->add_matcher<ov::intel_gpu::FuseRoPEGatherCosSin>();
        manager.run_passes(model);

        size_t slice_cnt = 0;
        size_t gather_cnt = 0;
        std::shared_ptr<ov::op::internal::RoPE> fused_rope;
        for (const auto& op : model->get_ordered_ops()) {
            if (ov::is_type<ov::op::v8::Slice>(op)) {
                ++slice_cnt;
            }
            if (ov::is_type<ov::op::v8::Gather>(op)) {
                ++gather_cnt;
            }
            if (auto r = ov::as_type_ptr<ov::op::internal::RoPE>(op)) {
                fused_rope = r;
            }
        }
        EXPECT_EQ(slice_cnt, 0u);
        EXPECT_EQ(gather_cnt, 0u);
        ASSERT_NE(fused_rope, nullptr);
        EXPECT_EQ(fused_rope->get_input_size(), 4u);
        EXPECT_EQ(fused_rope->get_config().gather_position_arg_id, 3);
        EXPECT_EQ(fused_rope->get_input_partial_shape(3), (ov::PartialShape{1, -1}));
    }

    // Case 2: PA flattened-token [?, 16, 1, 64] RoPE with [1, ?] pos_ids and Unsqueeze -> Reshape([-1, 1, 1, 64])
    // -> aligns INPUT3 pos_ids to [-1, 1] (shared across Q and K RoPE nodes).
    {
        auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16, 1, 64});
        auto k = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16, 1, 64});
        auto pos = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, -1});
        auto seq_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1});

        auto cos_tbl = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32768, 64}, {0.5f});
        auto sin_tbl = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32768, 64}, {0.5f});
        auto zero = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto one = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});

        auto c_sl = std::make_shared<ov::op::v8::Slice>(cos_tbl, zero, seq_len, one, zero);
        auto s_sl = std::make_shared<ov::op::v8::Slice>(sin_tbl, zero, seq_len, one, zero);
        auto g_axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
        auto c_g = std::make_shared<ov::op::v8::Gather>(c_sl, pos, g_axis);
        auto s_g = std::make_shared<ov::op::v8::Gather>(s_sl, pos, g_axis);
        auto u_ax = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto c_u = std::make_shared<ov::op::v0::Unsqueeze>(c_g, u_ax);
        auto s_u = std::make_shared<ov::op::v0::Unsqueeze>(s_g, u_ax);
        auto r_pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {-1, 1, 1, 64});
        auto c_r = std::make_shared<ov::op::v1::Reshape>(c_u, r_pat, false);
        auto s_r = std::make_shared<ov::op::v1::Reshape>(s_u, r_pat, false);

        ov::op::internal::RoPE::Config config;
        config.head_cnt = 16;
        config.head_size = 64;
        config.rotary_ndims = 64;
        auto rope_q = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{q, c_r, s_r}, config);
        auto rope_k = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{k, c_r, s_r}, config);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{rope_q, rope_k}, ov::ParameterVector{q, k, pos, seq_len});

        ov::pass::Manager manager;
        auto rw = manager.register_pass<ov::pass::GraphRewrite>();
        rw->add_matcher<ov::intel_gpu::FoldPrefixSliceBeforeGather>();
        rw->add_matcher<ov::intel_gpu::FuseRoPEGatherCosSin>();
        manager.run_passes(model);

        size_t slice_cnt = 0;
        size_t gather_cnt = 0;
        size_t reshape_cnt = 0;
        std::vector<std::shared_ptr<ov::op::internal::RoPE>> fused_ropes;
        for (const auto& op : model->get_ordered_ops()) {
            if (ov::is_type<ov::op::v8::Slice>(op)) {
                ++slice_cnt;
            }
            if (ov::is_type<ov::op::v8::Gather>(op)) {
                ++gather_cnt;
            }
            if (ov::is_type<ov::op::v1::Reshape>(op)) {
                ++reshape_cnt;
            }
            if (auto r = ov::as_type_ptr<ov::op::internal::RoPE>(op)) {
                fused_ropes.push_back(r);
            }
        }
        EXPECT_EQ(slice_cnt, 0u);
        EXPECT_EQ(gather_cnt, 0u);
        EXPECT_EQ(reshape_cnt, 1u);
        ASSERT_EQ(fused_ropes.size(), 2u);
        for (const auto& fused_rope : fused_ropes) {
            EXPECT_EQ(fused_rope->get_input_size(), 4u);
            EXPECT_EQ(fused_rope->get_config().gather_position_arg_id, 3);
            EXPECT_EQ(fused_rope->get_input_partial_shape(3), (ov::PartialShape{-1, 1}));
        }
    }
}

TEST(FuseRMSRoPETests, CollapseConsecutiveReshapesHandlesSpecialZeroAndIdentity) {
    // Pattern 1: [?, 1, 1024] -> Reshape([0, 0, 4, 256], sz=true) -> Reshape([0, -1], sz=true) => single Reshape([0, -1], sz=true)
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 1024});
        auto p1 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 4, 256});
        auto p2 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, -1});
        auto r1 = std::make_shared<ov::op::v1::Reshape>(x, p1, true);
        auto r2 = std::make_shared<ov::op::v1::Reshape>(r1, p2, true);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{r2}, ov::ParameterVector{x});

        ov::pass::Manager manager;
        auto rw = manager.register_pass<ov::pass::GraphRewrite>();
        rw->add_matcher<ov::intel_gpu::CollapseConsecutiveReshapes>();
        manager.run_passes(model);

        size_t reshape_cnt = 0;
        for (const auto& op : model->get_ordered_ops()) {
            if (ov::is_type<ov::op::v1::Reshape>(op)) {
                ++reshape_cnt;
            }
        }
        EXPECT_EQ(reshape_cnt, 1u);
        EXPECT_EQ(model->get_output_partial_shape(0), (ov::PartialShape{-1, 1024}));
    }

    // Pattern 2: [1, ?, 1024] -> Reshape([1, 0, 4, 256], sz=true) -> Reshape([0, 1024], sz=true)
    // Dynamic input -> static output is intentionally NOT collapsed to preserve dynamic runtime shape validation.
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 1024});
        auto p1 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 0, 4, 256});
        auto p2 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 1024});
        auto r1 = std::make_shared<ov::op::v1::Reshape>(x, p1, true);
        auto r2 = std::make_shared<ov::op::v1::Reshape>(r1, p2, true);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{r2}, ov::ParameterVector{x});

        ov::pass::Manager manager;
        auto rw = manager.register_pass<ov::pass::GraphRewrite>();
        rw->add_matcher<ov::intel_gpu::CollapseConsecutiveReshapes>();
        manager.run_passes(model);

        size_t reshape_cnt = 0;
        for (const auto& op : model->get_ordered_ops()) {
            if (ov::is_type<ov::op::v1::Reshape>(op)) {
                ++reshape_cnt;
            }
        }
        EXPECT_EQ(reshape_cnt, 2u);
        EXPECT_EQ(model->get_output_partial_shape(0), (ov::PartialShape{1, 1024}));
    }

    // Pattern 3: [1, ?, 1024] -> Reshape([1, 0, 4, 256], sz=true) -> Reshape([-1, 1024], sz=true) => single Reshape([-1, 1024], sz=false)
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 1024});
        auto p1 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 0, 4, 256});
        auto p2 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 1024});
        auto r1 = std::make_shared<ov::op::v1::Reshape>(x, p1, true);
        auto r2 = std::make_shared<ov::op::v1::Reshape>(r1, p2, true);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{r2}, ov::ParameterVector{x});

        ov::pass::Manager manager;
        auto rw = manager.register_pass<ov::pass::GraphRewrite>();
        rw->add_matcher<ov::intel_gpu::CollapseConsecutiveReshapes>();
        manager.run_passes(model);

        size_t reshape_cnt = 0;
        for (const auto& op : model->get_ordered_ops()) {
            if (ov::is_type<ov::op::v1::Reshape>(op)) {
                ++reshape_cnt;
            }
        }
        EXPECT_EQ(reshape_cnt, 1u);
        EXPECT_EQ(model->get_output_partial_shape(0), (ov::PartialShape{-1, 1024}));
    }
}

TEST(FuseRMSRoPETests, FoldScalarConstantGatherPLEAndSingleSlice) {
    auto ple = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 4, 256});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2});

    ov::OutputVector outs;
    for (int64_t i = 0; i < 4; ++i) {
        auto idx_scalar = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {i});
        outs.push_back(std::make_shared<ov::op::v8::Gather>(ple, idx_scalar, axis));
    }
    auto idx_1d = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    outs.push_back(std::make_shared<ov::op::v8::Gather>(ple, idx_1d, axis));

    auto model = std::make_shared<ov::Model>(outs, ov::ParameterVector{ple});
    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::FoldScalarConstantGather>();
    ASSERT_TRUE(manager.run_passes(model));

    size_t gather_cnt = 0;
    size_t split_cnt = 0;
    size_t vsplit_cnt = 0;
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v8::Gather>(op)) {
            ++gather_cnt;
        }
        if (ov::is_type<ov::op::v1::Split>(op)) {
            ++split_cnt;
        }
        if (ov::is_type<ov::op::v1::VariadicSplit>(op)) {
            ++vsplit_cnt;
        }
    }
    EXPECT_EQ(gather_cnt, 0u);
    EXPECT_EQ(split_cnt, 1u);
    EXPECT_EQ(vsplit_cnt, 1u);
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(model->get_output_partial_shape(i), (ov::PartialShape{1, -1, 256}));
    }
    EXPECT_EQ(model->get_output_partial_shape(4), (ov::PartialShape{1, -1, 1, 256}));
}

TEST(FuseRMSRoPETests, CommuteReshapeBeforeUnaryActivationMatchesAndGuardsCleanly) {
    // Case 1: MatMul([-1, 1, 4096]) -> Reshape([-1, 32, 128]) -> Swish(beta=1.0) => MatMul -> Swish -> Reshape
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 2048});
        auto w = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4096, 2048}, {0.1f});
        auto mm = std::make_shared<ov::op::v0::MatMul>(x, w, false, true);
        auto pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {-1, 32, 128});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(mm, pat, false);
        auto beta = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1.0f});
        auto swish = std::make_shared<ov::op::v4::Swish>(reshape, beta);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{swish}, ov::ParameterVector{x});

        ov::pass::Manager manager;
        auto rw = manager.register_pass<ov::pass::GraphRewrite>();
        rw->add_matcher<ov::intel_gpu::CommuteReshapeBeforeUnaryActivation>();
        ASSERT_TRUE(manager.run_passes(model));

        auto out_node = model->get_result()->get_input_node_shared_ptr(0);
        auto new_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(out_node);
        ASSERT_NE(new_reshape, nullptr);
        EXPECT_EQ(new_reshape->get_output_partial_shape(0), (ov::PartialShape{-1, 32, 128}));
        auto new_swish = ov::as_type_ptr<ov::op::v4::Swish>(new_reshape->get_input_node_shared_ptr(0));
        ASSERT_NE(new_swish, nullptr);
        EXPECT_EQ(new_swish->get_input_size(), 2u);
        EXPECT_EQ(new_swish->get_input_node_shared_ptr(0), mm);
        EXPECT_EQ(new_swish->get_output_partial_shape(0), (ov::PartialShape{-1, 1, 4096}));
    }

    // Case 2: MatMul + bias Add -> Reshape([0, -1], sz=true) -> v7::Gelu(TANH) => MatMul -> Add -> Gelu -> Reshape
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 1024});
        auto w = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{2048, 1024}, {0.1f});
        auto bias = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1, 1, 2048}, {0.01f});
        auto mm = std::make_shared<ov::op::v0::MatMul>(x, w, false, true);
        auto add = std::make_shared<ov::op::v1::Add>(mm, bias);
        auto pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 16, 128});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(add, pat, true);
        auto gelu = std::make_shared<ov::op::v7::Gelu>(reshape, ov::op::GeluApproximationMode::TANH);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{gelu}, ov::ParameterVector{x});

        ov::pass::Manager manager;
        auto rw = manager.register_pass<ov::pass::GraphRewrite>();
        rw->add_matcher<ov::intel_gpu::CommuteReshapeBeforeUnaryActivation>();
        ASSERT_TRUE(manager.run_passes(model));

        auto new_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(model->get_result()->get_input_node_shared_ptr(0));
        ASSERT_NE(new_reshape, nullptr);
        EXPECT_EQ(new_reshape->get_output_partial_shape(0), (ov::PartialShape{-1, 16, 128}));
        auto new_gelu = ov::as_type_ptr<ov::op::v7::Gelu>(new_reshape->get_input_node_shared_ptr(0));
        ASSERT_NE(new_gelu, nullptr);
        EXPECT_EQ(new_gelu->get_approximation_mode(), ov::op::GeluApproximationMode::TANH);
        EXPECT_EQ(new_gelu->get_input_node_shared_ptr(0), add);
    }

    // Case 3 (Negative): Reshape has multiple consumers -> must NOT commute.
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 2048});
        auto w = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4096, 2048}, {0.1f});
        auto mm = std::make_shared<ov::op::v0::MatMul>(x, w, false, true);
        auto pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {-1, 32, 128});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(mm, pat, false);
        auto swish = std::make_shared<ov::op::v4::Swish>(reshape);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{swish, reshape}, ov::ParameterVector{x});

        ov::pass::Manager manager;
        auto rw = manager.register_pass<ov::pass::GraphRewrite>();
        rw->add_matcher<ov::intel_gpu::CommuteReshapeBeforeUnaryActivation>();
        ASSERT_FALSE(manager.run_passes(model));
    }

    // Case 4 (Negative): Non-MatMul producer -> must NOT commute.
    {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 4096});
        auto pat = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {-1, 32, 128});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(x, pat, false);
        auto swish = std::make_shared<ov::op::v4::Swish>(reshape);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{swish}, ov::ParameterVector{x});

        ov::pass::Manager manager;
        auto rw = manager.register_pass<ov::pass::GraphRewrite>();
        rw->add_matcher<ov::intel_gpu::CommuteReshapeBeforeUnaryActivation>();
        ASSERT_FALSE(manager.run_passes(model));
    }
}

}  // namespace ov::test::intel_gpu
