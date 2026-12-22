// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/pass/manager.hpp"
#include "pipelines/bagel/transformations/convert_index_copy_to_scatter_update.hpp"
#include "pipelines/bagel/transformations/fold_key_padding_mask.hpp"
#include "pipelines/bagel/transformations/output_new_kv_only.hpp"
#include "pipelines/bagel/transformations/remove_result_by_name.hpp"

namespace {

namespace bagel = ov::npuw::bagel;

std::shared_ptr<ov::op::v0::Parameter> make_param(const std::string& name,
                                                  const ov::element::Type& type,
                                                  const ov::PartialShape& shape) {
    auto param = std::make_shared<ov::op::v0::Parameter>(type, shape);
    param->output(0).set_names({name});
    return param;
}

template <typename Op>
std::size_t count_ops(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ops();
    return std::count_if(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<Op>(op);
    });
}

std::shared_ptr<ov::Model> make_index_copy_model(
    std::size_t index_len,
    std::size_t update_rows,
    int64_t axis_val = 0,
    ov::op::v12::ScatterElementsUpdate::Reduction reduction = ov::op::v12::ScatterElementsUpdate::Reduction::NONE) {
    auto data = make_param("data", ov::element::f32, {4, 8});
    auto index = make_param("index", ov::element::i64, {index_len});
    auto updates = make_param("updates", ov::element::f32, {update_rows, 8});
    auto bcast = std::make_shared<ov::op::v1::Broadcast>(index,
                                                         std::make_shared<ov::op::v3::ShapeOf>(updates),
                                                         ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
    auto seu = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        data,
        bcast,
        updates,
        ov::op::v0::Constant::create(ov::element::i64, {}, {axis_val}),
        reduction);
    seu->set_friendly_name("index_copy_0");
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(seu)},
                                       ov::ParameterVector{data, index, updates});
}

std::shared_ptr<ov::Model> make_sdpa_model(const ov::element::Type& qk_type,
                                           const std::string& mask_name = "attention_mask",
                                           bool causal = false,
                                           std::size_t head_dim = 4) {
    auto q = make_param("q", qk_type, {1, 2, 4, head_dim});
    auto k = make_param("k", qk_type, {1, 2, 8, head_dim});
    auto v = make_param("v", qk_type, {1, 2, 8, head_dim});
    auto mask = make_param(mask_name, qk_type, {1, 1, 4, 8});
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, mask, causal);
    sdpa->set_friendly_name("sdpa_0");
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(sdpa)},
                                       ov::ParameterVector{q, k, v, mask});
}

// --- ConvertIndexCopyToScatterUpdate ----------------------------------------

TEST(BagelTransformationsTest, ConvertIndexCopyToScatterUpdateRewritesAndIsIdempotent) {
    auto model = make_index_copy_model(2, 2);
    ov::pass::Manager manager;
    manager.register_pass<bagel::ConvertIndexCopyToScatterUpdate>();

    EXPECT_TRUE(manager.run_passes(model));
    EXPECT_EQ(count_ops<ov::op::v12::ScatterElementsUpdate>(model), 0u);
    EXPECT_EQ(count_ops<ov::op::v3::ScatterUpdate>(model), 1u);
    EXPECT_EQ(model->get_results()[0]->get_input_node_shared_ptr(0)->get_friendly_name(), "index_copy_0");
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    EXPECT_FALSE(manager.run_passes(model));
}

TEST(BagelTransformationsTest, ConvertIndexCopyToScatterUpdateSkipsUnsupportedPatterns) {
    ov::pass::Manager manager;
    manager.register_pass<bagel::ConvertIndexCopyToScatterUpdate>();

    // Singleton index broadcast across multiple rows
    auto singleton_multi = make_index_copy_model(1, 2);
    EXPECT_FALSE(manager.run_passes(singleton_multi));
    EXPECT_EQ(count_ops<ov::op::v12::ScatterElementsUpdate>(singleton_multi), 1u);

    // Non-zero axis
    auto axis_one = make_index_copy_model(2, 2, 1);
    EXPECT_FALSE(manager.run_passes(axis_one));
    EXPECT_EQ(count_ops<ov::op::v12::ScatterElementsUpdate>(axis_one), 1u);

    // Non-NONE reduction
    auto sum_reduction = make_index_copy_model(2, 2, 0, ov::op::v12::ScatterElementsUpdate::Reduction::SUM);
    EXPECT_FALSE(manager.run_passes(sum_reduction));
    EXPECT_EQ(count_ops<ov::op::v12::ScatterElementsUpdate>(sum_reduction), 1u);
}

// --- FoldKeyPaddingMask -----------------------------------------------------

TEST(BagelTransformationsTest, FoldKeyPaddingMaskRewritesF32AttentionAndIsIdempotent) {
    auto model = make_sdpa_model(ov::element::f32);
    ov::pass::Manager manager;
    manager.register_pass<bagel::FoldKeyPaddingMask>();

    EXPECT_TRUE(manager.run_passes(model));
    ASSERT_EQ(count_ops<ov::op::v13::ScaledDotProductAttention>(model), 1u);
    const auto sdpa = model->get_results()[0]->get_input_node_shared_ptr(0);
    EXPECT_EQ(sdpa->get_input_size(), 3u);
    EXPECT_EQ(sdpa->get_friendly_name(), "sdpa_0");
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    EXPECT_FALSE(manager.run_passes(model));
}

TEST(BagelTransformationsTest, FoldKeyPaddingMaskSkipsUnsupportedAttention) {
    ov::pass::Manager manager;
    manager.register_pass<bagel::FoldKeyPaddingMask>();

    // fp16 Q/K stays unfolded to avoid overflow when scaling Q by sqrt((E + 1) / E)
    auto fp16_model = make_sdpa_model(ov::element::f16);
    EXPECT_FALSE(manager.run_passes(fp16_model));
    EXPECT_EQ(fp16_model->get_results()[0]->get_input_node_shared_ptr(0)->get_input_size(), 4u);

    // Causal SDPA stays unfolded
    auto causal_model = make_sdpa_model(ov::element::f32, "attention_mask", true);
    EXPECT_FALSE(manager.run_passes(causal_model));

    // Mask input that is not the external attention_mask parameter stays unfolded
    auto other_mask_model = make_sdpa_model(ov::element::f32, "custom_mask", false);
    EXPECT_FALSE(manager.run_passes(other_mask_model));

    // Custom bias limit that exceeds fp16 folded range stays unfolded
    ov::pass::Manager large_limit_manager;
    large_limit_manager.register_pass<bagel::FoldKeyPaddingMask>(20000.0);
    auto overflow_model = make_sdpa_model(ov::element::f32);
    EXPECT_FALSE(large_limit_manager.run_passes(overflow_model));
}

// --- OutputNewKVOnly --------------------------------------------------------

TEST(BagelTransformationsTest, OutputNewKVOnlyRedirectsMatchingPresentOutputsAndIsIdempotent) {
    auto past = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
    auto new_kv = make_param("new_key", ov::element::f32, {1, 2, 2, 8});
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, new_kv}, 2);
    concat->output(0).set_names({"present.0.key", "internal_alias"});
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(concat)},
                                             ov::ParameterVector{past, new_kv});

    ov::pass::Manager manager;
    manager.register_pass<bagel::OutputNewKVOnly>();

    EXPECT_TRUE(manager.run_passes(model));
    const auto out = model->output(0);
    EXPECT_EQ(out.get_shape(), (ov::Shape{1, 2, 2, 8}));
    EXPECT_EQ(out.get_names().count("present.0.key"), 1u);
    EXPECT_EQ(concat->output(0).get_names().count("present.0.key"), 0u);
    EXPECT_EQ(concat->output(0).get_names().count("internal_alias"), 1u);

    EXPECT_FALSE(manager.run_passes(model));
}

TEST(BagelTransformationsTest, OutputNewKVOnlySkipsMismatchedSuffixAndSharedNewKV) {
    // Mismatched suffix (past is 0.key, present is 0.value)
    {
        auto past = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
        auto new_kv = make_param("new_val", ov::element::f32, {1, 2, 2, 8});
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, new_kv}, 2);
        concat->output(0).set_names({"present.0.value"});
        auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(concat)},
                                                 ov::ParameterVector{past, new_kv});

        ov::pass::Manager manager;
        manager.register_pass<bagel::OutputNewKVOnly>();
        EXPECT_FALSE(manager.run_passes(model));
        EXPECT_EQ(model->output(0).get_shape(), (ov::Shape{1, 2, 6, 8}));
    }

    // Shared new_kv feeding two present results: second must not overwrite the first's tensor names
    {
        auto past0 = make_param("past_key_values.0.key", ov::element::f32, {1, 2, 4, 8});
        auto past1 = make_param("past_key_values.1.key", ov::element::f32, {1, 2, 4, 8});
        auto shared_new = make_param("shared_new", ov::element::f32, {1, 2, 2, 8});
        auto concat0 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past0, shared_new}, 2);
        concat0->output(0).set_names({"present.0.key"});
        auto concat1 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past1, shared_new}, 2);
        concat1->output(0).set_names({"present.1.key"});
        auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(concat0),
                                                                  std::make_shared<ov::op::v0::Result>(concat1)},
                                                 ov::ParameterVector{past0, past1, shared_new});

        ov::pass::Manager manager;
        manager.register_pass<bagel::OutputNewKVOnly>();
        EXPECT_TRUE(manager.run_passes(model));
        EXPECT_EQ(model->output(0).get_shape(), (ov::Shape{1, 2, 2, 8}));
        EXPECT_EQ(model->output(1).get_shape(), (ov::Shape{1, 2, 6, 8}));
    }
}

// --- RemoveResultByName -----------------------------------------------------

TEST(BagelTransformationsTest, RemoveResultByNameRemovesOnlyMatchingResult) {
    auto x = make_param("x", ov::element::f32, {2, 4});
    auto zero = ov::op::v0::Constant::create(ov::element::f32, {1}, {0.f});
    auto logits = std::make_shared<ov::op::v1::Add>(x, zero);
    logits->output(0).set_names({"logits"});
    auto keep = std::make_shared<ov::op::v1::Add>(x, zero);
    keep->output(0).set_names({"hidden_states"});
    auto model = std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(logits), std::make_shared<ov::op::v0::Result>(keep)},
        ov::ParameterVector{x});

    ov::pass::Manager manager;
    manager.register_pass<bagel::RemoveResultByName>("logits");

    EXPECT_TRUE(manager.run_passes(model));
    ASSERT_EQ(model->outputs().size(), 1u);
    EXPECT_EQ(model->output(0).get_names().count("hidden_states"), 1u);

    EXPECT_FALSE(manager.run_passes(model));
}

}  // namespace
