// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/common/pass/sdpa_valid_kv_lengths_fusion.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/cpu_opset/common/op/sdpa.hpp"
#include "transformations/op_conversions/group_query_attention_decomposition.hpp"

using namespace testing;
using namespace ov;
using namespace ov::intel_cpu;

namespace {

struct ValidKVLengthsCase {
    PartialShape q_shape = {-1, 8, -1, 64};
    PartialShape k_shape = {-1, 8, -1, 64};
    PartialShape v_shape = {-1, 8, -1, 64};
    PartialShape valid_rows_shape = {-1, 1, 1};
    bool mark_less = true;
    bool shared_pred = true;
    float fill_value = 0.0F;
    bool causal = false;
    bool has_mask = true;
    bool has_scale = false;
    float scale_value = 0.125F;
    bool has_sink = false;
};

std::shared_ptr<ov::Model> make_valid_kv_lengths_model(const ValidKVLengthsCase& c, bool is_ref) {
    ParameterVector params;
    auto add_param = [&](const element::Type& type, const PartialShape& shape) {
        params.push_back(std::make_shared<op::v0::Parameter>(type, shape));
        return params.back();
    };

    const auto q = add_param(element::f32, c.q_shape);
    const auto k = add_param(element::f32, c.k_shape);
    const auto v = add_param(element::f32, c.v_shape);
    const auto valid_rows = add_param(element::i64, c.valid_rows_shape);

    OutputVector extra_inputs;
    if (c.has_mask) {
        extra_inputs.push_back(add_param(element::f32, PartialShape{c.q_shape[0], 1, c.q_shape[2], c.k_shape[2]}));
    } else if (c.has_scale || c.has_sink) {
        extra_inputs.push_back(op::v0::Constant::create(element::f32, Shape{}, {0.0F}));
    }
    if (c.has_scale || c.has_sink) {
        extra_inputs.push_back(op::v0::Constant::create(element::f32, Shape{}, {c.scale_value}));
    }
    if (c.has_sink) {
        extra_inputs.push_back(add_param(element::f32, PartialShape{1, c.q_shape[1], 1, 1}));
    }

    if (is_ref) {
        OutputVector args{q, k, v};
        args.insert(args.end(), extra_inputs.begin(), extra_inputs.end());
        args.push_back(valid_rows);
        ScaledDotProductAttentionWithKVCache::Config config;
        config.is_causal = c.causal;
        config.fuse_concat = false;
        config.has_valid_kv_lengths = true;
        auto fused = std::make_shared<ScaledDotProductAttentionWithKVCache>(args, config);
        return std::make_shared<Model>(OutputVector{fused->output(0)}, params);
    }

    auto make_pred = [&]() {
        const auto k_shape = std::make_shared<op::v3::ShapeOf>(k, element::i64);
        const auto kv_len = std::make_shared<op::v8::Gather>(k_shape,
                                                             op::v0::Constant::create(element::i64, Shape{1}, {2}),
                                                             op::v0::Constant::create(element::i64, Shape{}, {0}));
        const auto end = std::make_shared<op::v15::Squeeze>(kv_len);
        const auto rows = std::make_shared<op::v4::Range>(op::v0::Constant::create(element::i64, Shape{}, {0}),
                                                          end,
                                                          op::v0::Constant::create(element::i64, Shape{}, {1}),
                                                          element::i64);
        const auto lhs =
            std::make_shared<op::v1::Reshape>(rows,
                                              op::v0::Constant::create(element::i64, Shape{4}, {1, 1, -1, 1}),
                                              false);
        const auto rhs =
            std::make_shared<op::v1::Reshape>(valid_rows,
                                              op::v0::Constant::create(element::i64, Shape{4}, {-1, 1, 1, 1}),
                                              false);
        auto less = std::make_shared<op::v1::Less>(lhs, rhs);
        if (c.mark_less) {
            less->get_rt_info()["gqa_valid_kv_rows"] = true;
        }
        return less;
    };

    const auto pred_k = make_pred();
    const auto pred_v = c.shared_pred ? pred_k : make_pred();
    const auto fill = op::v0::Constant::create(element::f32, Shape{}, {c.fill_value});
    const auto guarded_k = std::make_shared<op::v1::Select>(pred_k, k, fill);
    const auto guarded_v = std::make_shared<op::v1::Select>(pred_v, v, fill);

    OutputVector args{q, guarded_k, guarded_v};
    args.insert(args.end(), extra_inputs.begin(), extra_inputs.end());
    const auto sdpa = std::make_shared<op::v13::ScaledDotProductAttention>(args, c.causal);
    return std::make_shared<Model>(OutputVector{sdpa->output(0)}, params);
}

}  // namespace

class SDPAValidKVLengthsFusedTest : public TransformationTestsF, public WithParamInterface<ValidKVLengthsCase> {};

TEST_P(SDPAValidKVLengthsFusedTest, Fused) {
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    model = make_valid_kv_lengths_model(GetParam(), false);
    model_ref = make_valid_kv_lengths_model(GetParam(), true);
    manager.register_pass<SDPAValidKVLengthsFusion>();
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         SDPAValidKVLengthsFusedTest,
                         ::testing::Values(
                             // dynamic batch, replicated/MHA heads with mask
                             ValidKVLengthsCase{},
                             // MQA (Hk=1) with dynamic batch and explicit scale + sink
                             ValidKVLengthsCase{{-1, 8, -1, 64},
                                                {-1, 1, -1, 64},
                                                {-1, 1, -1, 64},
                                                {-1, 1, 1},
                                                true,
                                                true,
                                                0.0F,
                                                false,
                                                true,
                                                true,
                                                0.125F,
                                                true},
                             // static batch=1, dynamic seq len, [1] valid_rows
                             ValidKVLengthsCase{{1, 8, -1, 64},
                                                {1, 8, -1, 64},
                                                {1, 8, -1, 64},
                                                {1},
                                                true,
                                                true,
                                                0.0F,
                                                false,
                                                true,
                                                true,
                                                0.125F,
                                                false},
                             // scale without additive mask (scalar zero placeholder mask)
                             ValidKVLengthsCase{{-1, 8, -1, 64},
                                                {-1, 1, -1, 64},
                                                {-1, 1, -1, 64},
                                                {-1},
                                                true,
                                                true,
                                                0.0F,
                                                false,
                                                false,
                                                true,
                                                0.125F,
                                                false}));

class SDPAValidKVLengthsNotFusedTest : public TransformationTestsF, public WithParamInterface<ValidKVLengthsCase> {};

TEST_P(SDPAValidKVLengthsNotFusedTest, NotFused) {
    model = make_valid_kv_lengths_model(GetParam(), false);
    manager.register_pass<SDPAValidKVLengthsFusion>();
}

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    SDPAValidKVLengthsNotFusedTest,
    ::testing::Values(
        // unmarked Less must not fuse
        ValidKVLengthsCase{{-1, 8, -1, 64}, {-1, 8, -1, 64}, {-1, 8, -1, 64}, {-1, 1, 1}, false},
        // distinct predicates on K and V must not fuse
        ValidKVLengthsCase{{-1, 8, -1, 64}, {-1, 8, -1, 64}, {-1, 8, -1, 64}, {-1, 1, 1}, true, false},
        // non-zero Select fill must not fuse
        ValidKVLengthsCase{{-1, 8, -1, 64}, {-1, 8, -1, 64}, {-1, 8, -1, 64}, {-1, 1, 1}, true, true, 1.0F},
        // causal v13 SDPA must not fuse (top-left vs bottom-right mismatch)
        ValidKVLengthsCase{{-1, 8, -1, 64},
                           {-1, 8, -1, 64},
                           {-1, 8, -1, 64},
                           {-1, 1, 1},
                           true,
                           true,
                           0.0F,
                           true,
                           false},
        // static SDPA must not fuse (CPU ScaledAttn node only supports dynamic mode)
        ValidKVLengthsCase{{1, 8, 16, 64}, {1, 8, 16, 64}, {1, 8, 16, 64}, {1}, true, true, 0.0F, false, true},
        // explicit zero scale must not fuse
        ValidKVLengthsCase{{-1, 8, -1, 64},
                           {-1, 8, -1, 64},
                           {-1, 8, -1, 64},
                           {-1, 1, 1},
                           true,
                           true,
                           0.0F,
                           false,
                           true,
                           true,
                           0.0F},
        // v13 broadcasts K independently of V; the native kernel requires matching KV head counts.
        ValidKVLengthsCase{{-1, 8, -1, 64},
                           {-1, 1, -1, 64},
                           {-1, 8, -1, 64},
                           {-1, 1, 1},
                           true,
                           true,
                           0.0F,
                           false,
                           true}));

TEST(SDPAValidKVLengthsProductionGQATest, FusesDynamicBatchPreallocatedWithQuerySeqlensAndGroupedHeads) {
    constexpr int64_t num_heads = 4;
    constexpr int64_t kv_heads = 2;
    constexpr int64_t head_dim = 16;
    constexpr int64_t cache_cap = 16;

    const auto q = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, num_heads, -1, head_dim});
    const auto k = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, kv_heads, -1, head_dim});
    const auto v = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, kv_heads, -1, head_dim});
    const auto past_k =
        std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, kv_heads, cache_cap, head_dim});
    const auto past_v =
        std::make_shared<op::v0::Parameter>(element::f32, PartialShape{-1, kv_heads, cache_cap, head_dim});
    const auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{-1});
    const auto total_seq_len = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{});
    const auto query_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{-1});

    OutputVector args = {q, k, v, past_k, past_v, seqlens_k, total_seq_len};
    while (args.size() < static_cast<size_t>(op::internal::GroupQueryAttentionInputs::QUERY_SEQLENS)) {
        args.push_back(op::v0::Constant::create(element::f32, Shape{0}, {}));
    }
    args.push_back(query_seqlens);

    const auto gqa = std::make_shared<op::internal::GroupQueryAttention>(args, num_heads, kv_heads, 0.0F, false, false);
    auto model =
        std::make_shared<Model>(ResultVector{std::make_shared<op::v0::Result>(gqa->output(0)),
                                             std::make_shared<op::v0::Result>(gqa->output(1)),
                                             std::make_shared<op::v0::Result>(gqa->output(2))},
                                ParameterVector{q, k, v, past_k, past_v, seqlens_k, total_seq_len, query_seqlens});

    ov::pass::Manager manager;
    manager.register_pass<ov::pass::GroupQueryAttentionDecomposition>();
    manager.register_pass<SDPAValidKVLengthsFusion>();
    manager.run_passes(model);

    std::shared_ptr<ScaledDotProductAttentionWithKVCache> fused;
    for (const auto& node : model->get_ordered_ops()) {
        EXPECT_FALSE(ov::is_type<op::v13::ScaledDotProductAttention>(node));
        if (auto sdpa = ov::as_type_ptr<ScaledDotProductAttentionWithKVCache>(node)) {
            fused = sdpa;
        }
    }
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(fused->get_config().has_valid_kv_lengths);
    EXPECT_FALSE(fused->get_config().fuse_concat);
    // KV-head replication must be unwrapped so native SDPA receives un-replicated [?, kv_heads, ?, head_dim] inputs.
    EXPECT_EQ(fused->get_input_partial_shape(1)[1], Dimension(kv_heads));
    EXPECT_EQ(fused->get_input_partial_shape(2)[1], Dimension(kv_heads));
}

TEST(SDPAValidKVLengthsProductionGQATest, FusesSingleBatchDynamicRightPaddedGroupedHeads) {
    constexpr int64_t num_heads = 4;
    constexpr int64_t kv_heads = 2;
    constexpr int64_t head_dim = 16;

    const auto q = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, num_heads, -1, head_dim});
    const auto k = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, kv_heads, -1, head_dim});
    const auto v = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, kv_heads, -1, head_dim});
    const auto past_k = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, kv_heads, -1, head_dim});
    const auto past_v = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, kv_heads, -1, head_dim});
    const auto seqlens_k = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
    const auto total_seq_len = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{});

    const auto gqa = std::make_shared<op::internal::GroupQueryAttention>(
        OutputVector{q, k, v, past_k, past_v, seqlens_k, total_seq_len},
        num_heads,
        kv_heads,
        0.0F,
        false,
        false);
    auto model = std::make_shared<Model>(ResultVector{std::make_shared<op::v0::Result>(gqa->output(0)),
                                                      std::make_shared<op::v0::Result>(gqa->output(1)),
                                                      std::make_shared<op::v0::Result>(gqa->output(2))},
                                         ParameterVector{q, k, v, past_k, past_v, seqlens_k, total_seq_len});

    ov::pass::Manager manager;
    manager.register_pass<ov::pass::GroupQueryAttentionDecomposition>();
    manager.register_pass<SDPAValidKVLengthsFusion>();
    manager.run_passes(model);

    std::shared_ptr<ScaledDotProductAttentionWithKVCache> fused;
    for (const auto& node : model->get_ordered_ops()) {
        EXPECT_FALSE(ov::is_type<op::v13::ScaledDotProductAttention>(node));
        if (auto sdpa = ov::as_type_ptr<ScaledDotProductAttentionWithKVCache>(node)) {
            fused = sdpa;
        }
    }
    ASSERT_NE(fused, nullptr);
    EXPECT_TRUE(fused->get_config().has_valid_kv_lengths);
    EXPECT_FALSE(fused->get_config().fuse_concat);
}
