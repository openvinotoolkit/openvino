// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_rms_rope.hpp"

#include <gtest/gtest.h>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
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

    size_t rms_count = 0;
    std::shared_ptr<ov::op::internal::RoPE> fused_rope;
    for (const auto& operation : model->get_ordered_ops()) {
        rms_count += ov::is_type<ov::op::internal::RMS>(operation);
        if (auto current = ov::as_type_ptr<ov::op::internal::RoPE>(operation)) {
            fused_rope = current;
        }
    }
    EXPECT_EQ(rms_count, 0u);
    ASSERT_NE(fused_rope, nullptr);
    EXPECT_EQ(fused_rope->get_input_size(), 4u);
    EXPECT_FLOAT_EQ(fused_rope->get_rt_info().at(ov::intel_gpu::fuse_rms_rope_epsilon_key).as<float>(), 1e-6f);
}

TEST(FuseRMSRoPETests, NonAffineRMSAndPostTransposePreservesEpsilon) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 8, 256});
    auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 256});
    auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, -1, 256});
    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(input, order);
    auto rms = std::make_shared<ov::op::internal::RMS>(transpose, 1e-5);

    ov::op::internal::RoPE::Config config;
    config.head_cnt = 8;
    config.head_size = 256;
    config.rotary_ndims = 256;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{rms, cos, sin}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{input, cos, sin});

    ov::pass::Manager manager;
    manager.register_pass<ov::intel_gpu::FuseRMSRoPE>();
    auto cleanup = manager.register_pass<ov::pass::GraphRewrite>();
    cleanup->add_matcher<ov::intel_gpu::TransposeRoPEMatcher>();
    manager.run_passes(model);

    std::shared_ptr<ov::op::internal::RoPE> fused_rope;
    for (const auto& operation : model->get_ordered_ops()) {
        EXPECT_FALSE(ov::is_type<ov::op::internal::RMS>(operation));
        EXPECT_FALSE(ov::is_type<ov::op::v1::Transpose>(operation));
        if (auto current = ov::as_type_ptr<ov::op::internal::RoPE>(operation)) {
            fused_rope = current;
        }
    }
    ASSERT_NE(fused_rope, nullptr);
    EXPECT_EQ(fused_rope->get_input_size(), 3u);
    EXPECT_TRUE(fused_rope->get_config().input_trans0213);
    EXPECT_FLOAT_EQ(fused_rope->get_rt_info().at(ov::intel_gpu::fuse_rms_rope_epsilon_key).as<float>(), 1e-5f);
}

TEST(FuseRMSRoPETests, PrefixSliceGatherBecomesInternalPositionInput) {
    auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16, 1, 64});
    auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 16, 1, 64});
    auto positions = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, -1});
    auto sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1});
    auto cos_table = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32768, 64}, {0.5f});
    auto sin_table = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{32768, 64}, {0.5f});
    auto zero = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto one = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto cos_slice = std::make_shared<ov::op::v8::Slice>(cos_table, zero, sequence_length, one, zero);
    auto sin_slice = std::make_shared<ov::op::v8::Slice>(sin_table, zero, sequence_length, one, zero);
    auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    auto cos_gather = std::make_shared<ov::op::v8::Gather>(cos_slice, positions, axis);
    auto sin_gather = std::make_shared<ov::op::v8::Gather>(sin_slice, positions, axis);
    auto unsqueeze_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto cos_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(cos_gather, unsqueeze_axis);
    auto sin_unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(sin_gather, unsqueeze_axis);
    auto reshape_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {-1, 1, 1, 64});
    auto cos_reshape = std::make_shared<ov::op::v1::Reshape>(cos_unsqueeze, reshape_pattern, false);
    auto sin_reshape = std::make_shared<ov::op::v1::Reshape>(sin_unsqueeze, reshape_pattern, false);

    ov::op::internal::RoPE::Config config;
    config.head_cnt = 16;
    config.head_size = 64;
    config.rotary_ndims = 64;
    auto query_rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{query, cos_reshape, sin_reshape}, config);
    auto key_rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{key, cos_reshape, sin_reshape}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{query_rope, key_rope}, ov::ParameterVector{query, key, positions, sequence_length});

    ov::pass::Manager manager;
    auto rewrite = manager.register_pass<ov::pass::GraphRewrite>();
    rewrite->add_matcher<ov::intel_gpu::FoldPrefixSliceBeforeGather>();
    rewrite->add_matcher<ov::intel_gpu::FuseRoPEGatherCosSin>();
    manager.run_passes(model);

    size_t slice_count = 0;
    size_t gather_count = 0;
    size_t reshape_count = 0;
    std::vector<std::shared_ptr<ov::op::internal::RoPE>> fused_ropes;
    for (const auto& operation : model->get_ordered_ops()) {
        slice_count += ov::is_type<ov::op::v8::Slice>(operation);
        gather_count += ov::is_type<ov::op::v8::Gather>(operation);
        reshape_count += ov::is_type<ov::op::v1::Reshape>(operation);
        if (auto current = ov::as_type_ptr<ov::op::internal::RoPE>(operation)) {
            fused_ropes.push_back(current);
        }
    }
    EXPECT_EQ(slice_count, 0u);
    EXPECT_EQ(gather_count, 0u);
    EXPECT_EQ(reshape_count, 1u);
    ASSERT_EQ(fused_ropes.size(), 2u);
    for (const auto& fused_rope : fused_ropes) {
        EXPECT_EQ(fused_rope->get_input_size(), 4u);
        EXPECT_EQ(fused_rope->get_config().gather_position_arg_id, 3u);
        EXPECT_EQ(fused_rope->get_input_partial_shape(3), (ov::PartialShape{-1, 1}));
    }
}

TEST(FuseRMSRoPETests, GatherTableKeepsNarrowingConvert) {
    constexpr float value = 0.5009f;
    auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 16, -1, 64});
    auto positions = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, -1});
    auto table = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{128, 64}, {value});
    auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    auto unsqueeze_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto gather = std::make_shared<ov::op::v8::Gather>(table, positions, axis);
    auto narrow = std::make_shared<ov::op::v0::Convert>(gather, ov::element::bf16);
    auto widen = std::make_shared<ov::op::v0::Convert>(narrow, ov::element::f32);
    auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(widen, unsqueeze_axis);

    ov::op::internal::RoPE::Config config;
    config.head_cnt = 16;
    config.head_size = 64;
    config.rotary_ndims = 64;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{query, unsqueeze, unsqueeze}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{query, positions});

    ov::pass::Manager manager;
    auto rewrite = manager.register_pass<ov::pass::GraphRewrite>();
    rewrite->add_matcher<ov::intel_gpu::FuseRoPEGatherCosSin>();
    manager.run_passes(model);

    std::shared_ptr<ov::op::internal::RoPE> fused_rope;
    for (const auto& operation : model->get_ordered_ops()) {
        if (auto current = ov::as_type_ptr<ov::op::internal::RoPE>(operation)) {
            fused_rope = current;
        }
    }
    ASSERT_NE(fused_rope, nullptr);
    ASSERT_EQ(fused_rope->get_input_size(), 4u);
    const auto fused_table = ov::as_type_ptr<ov::op::v0::Constant>(fused_rope->get_input_node_shared_ptr(1));
    ASSERT_NE(fused_table, nullptr);
    EXPECT_FLOAT_EQ(fused_table->cast_vector<float>().front(), static_cast<float>(ov::bfloat16(value)));
}

TEST(FuseRMSRoPETests, PrefixSliceIsKeptForNegativeGatherIndex) {
    auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 1024});
    auto sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1});
    auto cos_table = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{256, 64}, {0.5f});
    auto sin_table = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{256, 64}, {0.5f});
    auto zero = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto one = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto cos_slice = std::make_shared<ov::op::v8::Slice>(cos_table, zero, sequence_length, one, zero);
    auto sin_slice = std::make_shared<ov::op::v8::Slice>(sin_table, zero, sequence_length, one, zero);
    // the last row of the prefix, not the last row of the table
    auto last = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    auto axis = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    auto cos_gather = std::make_shared<ov::op::v8::Gather>(cos_slice, last, axis);
    auto sin_gather = std::make_shared<ov::op::v8::Gather>(sin_slice, last, axis);
    auto reshape_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {-1, 1, 1, 64});
    auto cos_reshape = std::make_shared<ov::op::v1::Reshape>(cos_gather, reshape_pattern, false);
    auto sin_reshape = std::make_shared<ov::op::v1::Reshape>(sin_gather, reshape_pattern, false);

    ov::op::internal::RoPE::Config config;
    config.head_cnt = 16;
    config.head_size = 64;
    config.rotary_ndims = 64;
    auto rope = std::make_shared<ov::op::internal::RoPE>(ov::OutputVector{query, cos_reshape, sin_reshape}, config);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{rope}, ov::ParameterVector{query, sequence_length});

    ov::pass::Manager manager;
    auto rewrite = manager.register_pass<ov::pass::GraphRewrite>();
    rewrite->add_matcher<ov::intel_gpu::FoldPrefixSliceBeforeGather>();
    manager.run_passes(model);

    size_t slice_count = 0;
    for (const auto& operation : model->get_ordered_ops()) {
        slice_count += ov::is_type<ov::op::v8::Slice>(operation);
    }
    EXPECT_EQ(slice_count, 2u);
}

TEST(FuseRMSRoPETests, CleanupPassesCollapseReshapesAndScalarGather) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 1024});
        auto first_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 4, 256});
        auto second_pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, -1});
        auto first = std::make_shared<ov::op::v1::Reshape>(input, first_pattern, true);
        auto second = std::make_shared<ov::op::v1::Reshape>(first, second_pattern, true);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{second}, ov::ParameterVector{input});
        ov::pass::Manager manager;
        auto rewrite = manager.register_pass<ov::pass::GraphRewrite>();
        rewrite->add_matcher<ov::intel_gpu::CollapseConsecutiveReshapes>();
        manager.run_passes(model);
        size_t reshape_count = 0;
        for (const auto& operation : model->get_ordered_ops()) {
            reshape_count += ov::is_type<ov::op::v1::Reshape>(operation);
        }
        EXPECT_EQ(reshape_count, 1u);
        EXPECT_EQ(model->get_output_partial_shape(0), (ov::PartialShape{-1, 1024}));
    }
    {
        auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, -1, 4, 256});
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2});
        ov::OutputVector outputs;
        for (int64_t index = 0; index < 4; ++index) {
            auto index_constant = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {index});
            outputs.push_back(std::make_shared<ov::op::v8::Gather>(data, index_constant, axis));
        }
        auto vector_index = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        outputs.push_back(std::make_shared<ov::op::v8::Gather>(data, vector_index, axis));
        auto model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{data});
        ov::pass::Manager manager;
        manager.register_pass<ov::intel_gpu::FoldScalarConstantGather>();
        ASSERT_TRUE(manager.run_passes(model));
        size_t gather_count = 0;
        size_t split_count = 0;
        size_t variadic_split_count = 0;
        for (const auto& operation : model->get_ordered_ops()) {
            gather_count += ov::is_type<ov::op::v8::Gather>(operation);
            split_count += ov::is_type<ov::op::v1::Split>(operation);
            variadic_split_count += ov::is_type<ov::op::v1::VariadicSplit>(operation);
        }
        EXPECT_EQ(gather_count, 0u);
        EXPECT_EQ(split_count, 1u);
        EXPECT_EQ(variadic_split_count, 1u);
    }
}

TEST(FuseRMSRoPETests, CommutesActivationOnlyForMatMulProducer) {
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 2048});
        auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{4096, 2048}, {0.1f});
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input, weights, false, true);
        auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {-1, 32, 128});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(matmul, pattern, false);
        auto beta = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1.0f});
        auto swish = std::make_shared<ov::op::v4::Swish>(reshape, beta);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{swish}, ov::ParameterVector{input});
        ov::pass::Manager manager;
        auto rewrite = manager.register_pass<ov::pass::GraphRewrite>();
        rewrite->add_matcher<ov::intel_gpu::CommuteReshapeBeforeUnaryActivation>();
        ASSERT_TRUE(manager.run_passes(model));
        auto new_reshape = ov::as_type_ptr<ov::op::v1::Reshape>(model->get_result()->get_input_node_shared_ptr(0));
        ASSERT_NE(new_reshape, nullptr);
        auto new_swish = ov::as_type_ptr<ov::op::v4::Swish>(new_reshape->get_input_node_shared_ptr(0));
        ASSERT_NE(new_swish, nullptr);
        EXPECT_EQ(new_swish->get_input_node_shared_ptr(0), matmul);
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 1, 4096});
        auto pattern = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {-1, 32, 128});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(input, pattern, false);
        auto swish = std::make_shared<ov::op::v4::Swish>(reshape);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{swish}, ov::ParameterVector{input});
        ov::pass::Manager manager;
        auto rewrite = manager.register_pass<ov::pass::GraphRewrite>();
        rewrite->add_matcher<ov::intel_gpu::CommuteReshapeBeforeUnaryActivation>();
        EXPECT_FALSE(manager.run_passes(model));
    }
}

}  // namespace ov::test::intel_gpu
