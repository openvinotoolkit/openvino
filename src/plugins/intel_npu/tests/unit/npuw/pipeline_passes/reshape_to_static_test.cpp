// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "npuw_transformations/reshape_to_static.hpp"

#include <gtest/gtest.h>

#include "llm_pass_test_fixture.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"

namespace {

using ov::test::npuw::RecordingFactory;

class ReshapeToStaticPassTest : public ov::test::npuw::LLMPassTestFixture {};

std::shared_ptr<ov::Model> build_model_with_per_layer_inputs_add() {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    input_ids->output(0).set_names({"input_ids"});

    auto attention_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    attention_mask->output(0).set_names({"attention_mask"});

    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    position_ids->output(0).set_names({"position_ids"});

    auto per_layer_inputs = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, -1, -1, -1});
    per_layer_inputs->output(0).set_names({"per_layer_inputs"});

    auto sibling = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 42, 256}, {0.0f});
    auto add = std::make_shared<ov::op::v1::Add>(per_layer_inputs, sibling);
    auto result = std::make_shared<ov::op::v0::Result>(add);

    return std::make_shared<ov::Model>(ov::ResultVector{result},
                                       ov::ParameterVector{input_ids, attention_mask, position_ids, per_layer_inputs},
                                       "per_layer_inputs_reshape_model");
}

// --- Test 1 -------------------------------------------------------------------------
// Every input of the prefill sub-model must be fully static after ReshapeToStatic.
// We additionally verify the concrete shapes of the two most representative inputs.
TEST_F(ReshapeToStaticPassTest, AllPrefillInputsAreStatic) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    // Default props: MAX_PROMPT_LEN=128, MIN_RESPONSE_LEN=64
    ASSERT_NO_THROW(compiled = create_compiled_model({}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& prefill = require_sub_model(recorder, "_prefill");

    EXPECT_TRUE(all_inputs_static(prefill.model))
        << "At least one prefill input still has a dynamic dimension after ReshapeToStatic";

    // Spot-check concrete shapes
    const auto ids_shape = input_shape(prefill.model, "input_ids");
    ASSERT_TRUE(ids_shape.has_value()) << "input_ids not found in prefill model";
    EXPECT_EQ(*ids_shape, (ov::Shape{1, 128}));

    const auto mask_shape = input_shape(prefill.model, "attention_mask");
    ASSERT_TRUE(mask_shape.has_value()) << "attention_mask not found in prefill model";
    EXPECT_EQ(*mask_shape, (ov::Shape{1, 128}));
}

// --- Test 2 -------------------------------------------------------------------------
// Every input of the generate sub-model must be fully static after ReshapeToStatic.
// kvcache_size = 128 + 64 = 192, so the model is named _kv192.
// Model config: num_kv_heads=4, head_dim=16, max_generation_token_len=1 (default).
TEST_F(ReshapeToStaticPassTest, AllGenerateInputsAreStatic) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    // Default props: MAX_PROMPT_LEN=128, MIN_RESPONSE_LEN=64, single-token generate
    ASSERT_NO_THROW(compiled = create_compiled_model({}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& generate = require_sub_model_containing(recorder, "_kv");

    EXPECT_TRUE(all_inputs_static(generate.model))
        << "At least one generate input still has a dynamic dimension after ReshapeToStatic";

    // input_ids: one token at a time (default max_generation_token_len=1)
    const auto ids_shape = input_shape(generate.model, "input_ids");
    ASSERT_TRUE(ids_shape.has_value()) << "input_ids not found in generate model";
    EXPECT_EQ(*ids_shape, (ov::Shape{1, 1}));

    // attention_mask covers the full kvcache window
    const auto mask_shape = input_shape(generate.model, "attention_mask");
    ASSERT_TRUE(mask_shape.has_value()) << "attention_mask not found in generate model";
    EXPECT_EQ(*mask_shape, (ov::Shape{1, 192}));

    // past_key_values: [batch=1, num_kv_heads=4, past_seq=kvcache-input_size=191, head_dim=16]
    const auto kv_shape = input_shape(generate.model, "past_key_values");
    ASSERT_TRUE(kv_shape.has_value()) << "past_key_values not found in generate model";
    ASSERT_EQ(kv_shape->size(), 4u);
    EXPECT_EQ((*kv_shape)[0], 1u);    // batch
    EXPECT_EQ((*kv_shape)[1], 4u);    // num_kv_heads
    EXPECT_EQ((*kv_shape)[2], 191u);  // kvcache_size(192) - input_size(1)
    EXPECT_EQ((*kv_shape)[3], 16u);   // head_dim
}

// --- Test 3 -------------------------------------------------------------------------
// The past_key_values sequence dimension in the generate model must equal
// kvcache_size - input_size.  With MAX_PROMPT_LEN=256 and MIN_RESPONSE_LEN=128:
//   kvcache_size = 256 + 128 = 384
//   past seq dim = 384 - 1 = 383
TEST_F(ReshapeToStaticPassTest, GenerateModelKVCacheShapeReflectsKVCacheSize) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(
        compiled = create_compiled_model({{"NPUW_LLM_MAX_PROMPT_LEN", "256"}, {"NPUW_LLM_MIN_RESPONSE_LEN", "128"}},
                                         recorder));
    ASSERT_NE(compiled, nullptr);

    // kvcache_size = 256 + 128 = 384
    const auto& generate = require_sub_model_containing(recorder, "_kv");

    EXPECT_TRUE(all_inputs_static(generate.model))
        << "At least one generate input still has a dynamic dimension after ReshapeToStatic";

    const auto kv_shape = input_shape(generate.model, "past_key_values");
    ASSERT_TRUE(kv_shape.has_value()) << "past_key_values not found in generate model";
    ASSERT_EQ(kv_shape->size(), 4u);
    // seq dim = kvcache_size(384) - input_size(1) = 383
    EXPECT_EQ((*kv_shape)[2], 383u);

    // Sanity-check the other dims while we're here
    EXPECT_EQ((*kv_shape)[0], 1u);   // batch
    EXPECT_EQ((*kv_shape)[1], 4u);   // num_kv_heads
    EXPECT_EQ((*kv_shape)[3], 16u);  // head_dim
}

// --- Test 4 -------------------------------------------------------------------------
// When NPUW_LLM_MAX_GENERATION_TOKEN_LEN=8:
//   * input_ids in the generate model has shape {1, 8}
//   * past_key_values seq dim = kvcache_size(192) - input_size(8) = 184
TEST_F(ReshapeToStaticPassTest, MaxGenerationTokenLenDrivesGenerateInputShape) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::LLMCompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model({{"NPUW_LLM_MAX_GENERATION_TOKEN_LEN", "8"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    // MAX_PROMPT_LEN=128, MIN_RESPONSE_LEN=64 from base_props -> kvcache_size=192
    const auto& generate = require_sub_model_containing(recorder, "_kv");

    EXPECT_TRUE(all_inputs_static(generate.model))
        << "At least one generate input still has a dynamic dimension after ReshapeToStatic";

    // input_ids must accommodate MAX_GENERATION_TOKEN_LEN tokens
    const auto ids_shape = input_shape(generate.model, "input_ids");
    ASSERT_TRUE(ids_shape.has_value()) << "input_ids not found in generate model";
    EXPECT_EQ(*ids_shape, (ov::Shape{1, 8}));

    // attention_mask still spans the full kvcache window
    const auto mask_shape = input_shape(generate.model, "attention_mask");
    ASSERT_TRUE(mask_shape.has_value()) << "attention_mask not found in generate model";
    EXPECT_EQ(*mask_shape, (ov::Shape{1, 192}));

    // past_key_values seq dim = 192 - 8 = 184
    const auto kv_shape = input_shape(generate.model, "past_key_values");
    ASSERT_TRUE(kv_shape.has_value()) << "past_key_values not found in generate model";
    ASSERT_EQ(kv_shape->size(), 4u);
    EXPECT_EQ((*kv_shape)[0], 1u);    // batch
    EXPECT_EQ((*kv_shape)[1], 4u);    // num_kv_heads
    EXPECT_EQ((*kv_shape)[2], 184u);  // kvcache_size(192) - input_size(8)
    EXPECT_EQ((*kv_shape)[3], 16u);   // head_dim
}

}  // namespace

// ---------------------------------------------------------------------------
// Direct ReshapeToStatic unit tests for Qwen3-VL inputs
// ---------------------------------------------------------------------------
// These tests build a minimal model graph with only the VLM-specific inputs
// and apply ReshapeToStatic directly, without going through LLMCompiledModel.
// This keeps the tests fast and free of plugin/mock overhead.
// ---------------------------------------------------------------------------

namespace {

using ov::npuw::KVAxesPosition;
using ov::npuw::ReshapeToStatic;

// --- Test 5 -------------------------------------------------------------------------
// per_layer_inputs is consumed by Add with a static sibling tensor. The pass should
// resolve dynamic {num_layers, projection_dim} from that sibling and set seq_len=input_size.
TEST_F(ReshapeToStaticPassTest, PerLayerInputsResolvedToStaticForPrefillAndGenerate) {
    const ov::npuw::KVAxesPosition kv_axes_position{0u, 2u};

    auto prefill_model = build_model_with_per_layer_inputs_add();
    ASSERT_TRUE(ov::npuw::ReshapeToStatic(/*input_size=*/128,
                                          /*kvcache_size=*/192,
                                          kv_axes_position,
                                          /*lora_rank=*/64)
                    .run_on_model(prefill_model));
    const auto prefill_per_layer_shape = input_shape(prefill_model, "per_layer_inputs");
    ASSERT_TRUE(prefill_per_layer_shape.has_value()) << "per_layer_inputs not found in prefill model";
    EXPECT_EQ(*prefill_per_layer_shape, (ov::Shape{1, 128, 42, 256}));

    auto generate_model = build_model_with_per_layer_inputs_add();
    ASSERT_TRUE(ov::npuw::ReshapeToStatic(/*input_size=*/1,
                                          /*kvcache_size=*/192,
                                          kv_axes_position,
                                          /*lora_rank=*/64)
                    .run_on_model(generate_model));
    const auto generate_per_layer_shape = input_shape(generate_model, "per_layer_inputs");
    ASSERT_TRUE(generate_per_layer_shape.has_value()) << "per_layer_inputs not found in generate model";
    EXPECT_EQ(*generate_per_layer_shape, (ov::Shape{1, 1, 42, 256}));
}

// Builds a stateless model with standard LLM inputs plus linear cache inputs
// (cache_params.past.conv.N, cache_params.past.ssm.N) to test the matchLinCacheString
// branch of ReshapeToStatic independently.
std::shared_ptr<ov::Model> build_model_with_lincache_inputs() {
    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    input_ids->output(0).set_names({"input_ids"});

    auto attention_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    attention_mask->output(0).set_names({"attention_mask"});

    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    position_ids->output(0).set_names({"position_ids"});

    // Standard KV cache input
    auto kv_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4, -1, 64});
    kv_key->output(0).set_names({"past_key_values.0.key"});
    auto kv_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4, -1, 64});
    kv_value->output(0).set_names({"past_key_values.0.value"});

    // Linear cache: conv (e.g. Gated Short Convolution in LFM2/Qwen3.5)
    auto conv = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 2048, 3});
    conv->output(0).set_names({"cache_params.past.conv.0"});

    // Linear cache: ssm (e.g. GatedDeltaNet in Qwen3.5)
    auto ssm = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 16, 128, 128});
    ssm->output(0).set_names({"cache_params.past.ssm.0"});

    auto result = std::make_shared<ov::op::v0::Result>(input_ids);
    return std::make_shared<ov::Model>(
        ov::ResultVector{result},
        ov::ParameterVector{input_ids, attention_mask, position_ids, kv_key, kv_value, conv, ssm},
        "lincache_reshape_model");
}

// --- Test 6 -------------------------------------------------------------------------
// Linear cache inputs (cache_params.past.conv.N, cache_params.past.ssm.N) should only
// have their batch dimension set to 1 — all other dimensions must be preserved as-is.
// This contrasts with standard KV cache inputs where seq_len = kvcache_size - input_size.
TEST_F(ReshapeToStaticPassTest, LinCacheInputsOnlyBatchIsReshaped) {
    const ov::npuw::KVAxesPosition kv_axes_position{0u, 2u};

    auto model = build_model_with_lincache_inputs();
    ASSERT_TRUE(ov::npuw::ReshapeToStatic(/*input_size=*/1,
                                          /*kvcache_size=*/192,
                                          kv_axes_position,
                                          /*lora_rank=*/0)
                    .run_on_model(model));

    EXPECT_TRUE(all_inputs_static(model)) << "At least one input still has a dynamic dimension after ReshapeToStatic";

    // Conv linear cache: batch=1, other dims unchanged
    const auto conv_shape = input_shape(model, "cache_params.past.conv.0");
    ASSERT_TRUE(conv_shape.has_value()) << "cache_params.past.conv.0 not found";
    EXPECT_EQ(*conv_shape, (ov::Shape{1, 2048, 3}));

    // SSM linear cache: batch=1, other dims unchanged
    const auto ssm_shape = input_shape(model, "cache_params.past.ssm.0");
    ASSERT_TRUE(ssm_shape.has_value()) << "cache_params.past.ssm.0 not found";
    EXPECT_EQ(*ssm_shape, (ov::Shape{1, 16, 128, 128}));

    // Standard KV cache: batch=1, seq_len = kvcache_size(192) - input_size(1) = 191
    const auto kv_key_shape = input_shape(model, "past_key_values.0.key");
    ASSERT_TRUE(kv_key_shape.has_value()) << "past_key_values.0.key not found";
    EXPECT_EQ(*kv_key_shape, (ov::Shape{1, 4, 191, 64}));

    const auto kv_value_shape = input_shape(model, "past_key_values.0.value");
    ASSERT_TRUE(kv_value_shape.has_value()) << "past_key_values.0.value not found";
    EXPECT_EQ(*kv_value_shape, (ov::Shape{1, 4, 191, 64}));
}

// --- Test 7 -------------------------------------------------------------------------
// The QSA states (renamed by ConvertSparseAttentionToDense) are batch-first [N, ...] with
// the other dimensions already static: only the batch is set, nothing follows the KV axes.
TEST_F(ReshapeToStaticPassTest, QSAStateInputsOnlyBatchIsReshaped) {
    const ov::npuw::KVAxesPosition kv_axes_position{0u, 2u};

    auto input_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    input_ids->output(0).set_names({"input_ids"});
    ov::ParameterVector params{input_ids};
    const std::vector<std::pair<std::string, ov::PartialShape>> states = {
        {"cache_params.past.block_index_key.0", {-1, 48, 128}},
        {"cache_params.past.incomplete_index_key.0", {-1, 3, 128}},
        {"cache_params.past.incomplete_index_rope.0", {1, 64}},
    };
    for (const auto& [name, shape] : states) {
        auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        param->output(0).set_names({name});
        params.push_back(param);
    }
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_ids)},
                                             params,
                                             "qsa_state_reshape_model");

    ASSERT_TRUE(ov::npuw::ReshapeToStatic(/*input_size=*/1,
                                          /*kvcache_size=*/256,
                                          kv_axes_position,
                                          /*lora_rank=*/0)
                    .run_on_model(model));

    EXPECT_TRUE(all_inputs_static(model)) << "At least one input still has a dynamic dimension after ReshapeToStatic";
    EXPECT_EQ(input_shape(model, "cache_params.past.block_index_key.0"), (ov::Shape{1, 48, 128}));
    EXPECT_EQ(input_shape(model, "cache_params.past.incomplete_index_key.0"), (ov::Shape{1, 3, 128}));
    EXPECT_EQ(input_shape(model, "cache_params.past.incomplete_index_rope.0"), (ov::Shape{1, 64}));
}

TEST_F(ReshapeToStaticPassTest, QSAIndexerStateUsesBlockCapacityAndFixedTailShapes) {
    auto model = build_model_with_lincache_inputs();
    auto blocks = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 128});
    blocks->output(0).set_names({"cache_params.past.block_index_key.2"});
    auto pending = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 3, 128});
    pending->output(0).set_names({"cache_params.past.incomplete_index_key.2"});
    auto rope = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 128});
    rope->output(0).set_names({"cache_params.past.incomplete_index_rope.2"});
    model->add_parameters({blocks, pending, rope});

    ASSERT_TRUE(ov::npuw::ReshapeToStatic(1, 192, ov::npuw::KVAxesPosition{0u, 2u}, 0u).run_on_model(model));
    EXPECT_EQ(blocks->get_shape(), (ov::Shape{1, 48, 128}));
    EXPECT_EQ(pending->get_shape(), (ov::Shape{1, 3, 128}));
    EXPECT_EQ(rope->get_shape(), (ov::Shape{1, 128}));
}

TEST_F(ReshapeToStaticPassTest, QSAIndexerStateRequiresMatchingIncompleteCache) {
    auto model = build_model_with_lincache_inputs();
    auto blocks = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, 128});
    blocks->output(0).set_names({"cache_params.past.block_index_key.2"});
    model->add_parameters({blocks});
    EXPECT_THROW(ov::npuw::ReshapeToStatic(1, 192, ov::npuw::KVAxesPosition{0u, 2u}, 0u).run_on_model(model),
                 ov::Exception);
}

}  // namespace

// ---------------------------------------------------------------------------
// Direct ReshapeToStatic unit tests for Qwen3-VL inputs
// ---------------------------------------------------------------------------
// These tests build a minimal model graph with only the VLM-specific inputs
// and apply ReshapeToStatic directly, without going through LLMCompiledModel.
// This keeps the tests fast and free of plugin/mock overhead.
// ---------------------------------------------------------------------------

namespace {

using ov::npuw::KVAxesPosition;
using ov::npuw::ReshapeToStatic;

// Build a minimal model that contains visual_pos_masks and attention_mask.
// Both are dynamic so ReshapeToStatic must assign static shapes to them.
static std::shared_ptr<ov::Model> build_vlm_inputs_model() {
    auto visual_pos_masks = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::PartialShape{-1, -1});
    visual_pos_masks->set_friendly_name("visual_pos_masks");
    visual_pos_masks->output(0).set_names({"visual_pos_masks"});

    auto attention_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::PartialShape{-1, -1});
    attention_mask->set_friendly_name("attention_mask");
    attention_mask->output(0).set_names({"attention_mask"});

    auto r1 = std::make_shared<ov::op::v0::Result>(visual_pos_masks);
    auto r2 = std::make_shared<ov::op::v0::Result>(attention_mask);

    return std::make_shared<ov::Model>(ov::ResultVector{r1, r2},
                                       ov::ParameterVector{visual_pos_masks, attention_mask},
                                       "vlm_inputs_model");
}

// --- Test 6 -------------------------------------------------------------------
// visual_pos_masks must be reshaped to {1, input_size}.
// The Whisper kvcache override (lhs_seq_size && kvcache_size > 4) must NOT
// affect visual_pos_masks — even when lhs_seq_size is non-zero.
TEST(ReshapeToStaticVLMTest, VisualPosMasksShapeIsRowsByInputSize) {
    auto model = build_vlm_inputs_model();

    constexpr uint32_t input_size = 128;
    constexpr uint32_t kvcache_size = 192;
    KVAxesPosition kv_axes{0, 1};

    // lhs_seq_size=8 would trigger the Whisper branch for attention_mask;
    // visual_pos_masks must NOT be overwritten by it.
    ReshapeToStatic pass(input_size, kvcache_size, kv_axes, /*lora_rank=*/0, /*lhs_seq_size=*/8);
    ASSERT_TRUE(pass.run_on_model(model));

    bool found = false;
    for (const auto& input : model->inputs()) {
        const auto& names = input.get_names();
        if (names.count("visual_pos_masks")) {
            found = true;
            const auto& shape = input.get_partial_shape();
            ASSERT_TRUE(shape.is_static()) << "visual_pos_masks must be static after ReshapeToStatic";
            EXPECT_EQ(shape.to_shape(), (ov::Shape{1, input_size}))
                << "visual_pos_masks must have shape {1, input_size}";
        }
    }
    EXPECT_TRUE(found) << "visual_pos_masks input not found in model";
}

// --- Test 7 -------------------------------------------------------------------
// Sanity check: attention_mask IS affected by lhs_seq_size (Whisper path).
// This test documents the intentional difference between visual_pos_masks
// and attention_mask under the same Whisper-mode conditions.
TEST(ReshapeToStaticVLMTest, AttentionMaskIsAffectedByWhisperPath) {
    auto model = build_vlm_inputs_model();

    constexpr uint32_t input_size = 128;
    constexpr uint32_t kvcache_size = 192;
    KVAxesPosition kv_axes{0, 1};

    ReshapeToStatic pass(input_size, kvcache_size, kv_axes, /*lora_rank=*/0, /*lhs_seq_size=*/8);
    ASSERT_TRUE(pass.run_on_model(model));

    bool found = false;
    for (const auto& input : model->inputs()) {
        const auto& names = input.get_names();
        if (names.count("attention_mask")) {
            found = true;
            const auto& shape = input.get_partial_shape();
            ASSERT_TRUE(shape.is_static());
            // Whisper path: kvcache_size + 1
            EXPECT_EQ(shape.to_shape(), (ov::Shape{1, kvcache_size + 1}));
        }
    }
    EXPECT_TRUE(found) << "attention_mask input not found in model";
}

TEST(ReshapeToStaticVLMTest, FourDimensionalFloatAttentionMaskHasStaticQueryAndKeyDimensions) {
    auto attention_mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, -1, -1});
    attention_mask->output(0).set_names({"attention_mask"});
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(attention_mask)},
                                             ov::ParameterVector{attention_mask});
    auto generate_model = model->clone();
    KVAxesPosition kv_axes{0, 1};

    ReshapeToStatic prefill(128, 128, kv_axes, 0, 0, true);
    ASSERT_TRUE(prefill.run_on_model(model));
    EXPECT_EQ(model->input("attention_mask").get_shape(), (ov::Shape{1, 1, 128, 128}));

    ReshapeToStatic generate(1, 192, kv_axes, 0, 0, false);
    ASSERT_TRUE(generate.run_on_model(generate_model));
    EXPECT_EQ(generate_model->input("attention_mask").get_shape(), (ov::Shape{1, 1, 1, 192}));
}

}  // namespace
