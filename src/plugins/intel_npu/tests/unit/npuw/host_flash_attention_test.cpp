// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "host_flash_attention.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "host_causal_mask_tensor.hpp"
#include "host_causal_templates.hpp"
#include "host_mask_catalogue_models.hpp"
#include "infer_request_utils.hpp"
#include "intel_npu/ops/flash_attention_tile.hpp"
#include "model_builder_masks.hpp"
#include "npuw_transformations/detect_causal_mask.hpp"
#include "npuw_transformations/optimize_value_tensors.hpp"
#include "npuw_transformations/propagate_slice.hpp"
#include "openvino/core/op_extension.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "variable_state.hpp"

#define private public
#include "compiled_model.hpp"
#undef private
#include "attn/attn_subgraph.hpp"
#include "llm_compiled_model.hpp"
#include "llm_test_helpers.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/threading/itask_executor.hpp"
#include "pyramid_attention.hpp"
#include "serialization.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"

namespace {

static constexpr size_t BATCH = 1;
static constexpr size_t NUM_HEADS = 8;
static constexpr size_t HEAD_DIM = 64;
static constexpr size_t QUERY_SIZE = 16;
static constexpr size_t PAST_LEN = 48;

// Build a minimal SDPA model that HostFlashAttention::from() can parse.
std::shared_ptr<ov::Model> build_sdpa_model(size_t query_size = QUERY_SIZE,
                                            size_t past_len = PAST_LEN,
                                            size_t num_heads = NUM_HEADS,
                                            size_t head_dim = HEAD_DIM) {
    using namespace ov;

    const size_t context_size = past_len + query_size;
    const Shape past_shape = {BATCH, num_heads, past_len, head_dim};
    const Shape new_shape = {BATCH, num_heads, query_size, head_dim};
    const Shape mask_shape = {BATCH, 1, query_size, context_size};

    ResultVector results;

    auto query = ov::test::utils::make_param(element::f32, new_shape, "query.0");
    auto past_key = ov::test::utils::make_param(element::f32, past_shape, "past_key_values.0.key");
    auto past_val = ov::test::utils::make_param(element::f32, past_shape, "past_key_values.0.value");
    auto new_key = ov::test::utils::make_param(element::f32, new_shape, "new_key.0");
    auto new_val = ov::test::utils::make_param(element::f32, new_shape, "new_value.0");
    auto mask = ov::test::utils::make_param(element::f32, mask_shape, "mask.0");
    ParameterVector params = {query, past_key, past_val, new_key, new_val, mask};

    auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{past_key, new_key}, 2);
    key_concat->set_friendly_name("concat_key.0");
    auto val_concat = std::make_shared<op::v0::Concat>(OutputVector{past_val, new_val}, 2);
    val_concat->set_friendly_name("concat_value.0");

    auto qk = std::make_shared<op::v0::MatMul>(query, key_concat, false, true);
    qk->set_friendly_name("matmul1.0");
    auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
    add->set_friendly_name("add.0");
    auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
    softmax->set_friendly_name("softmax.0");
    auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), val_concat->output(0));
    matmul2->set_friendly_name("matmul2.0");

    auto make_result = [&](const Output<Node>& out, const std::string& name) {
        results.push_back(std::make_shared<op::v0::Result>(out));
        results.back()->set_friendly_name(name);
    };
    make_result(key_concat->output(0), "present.0.key");
    make_result(val_concat->output(0), "present.0.value");
    make_result(matmul2->output(0), "attn_out.0");

    auto model = std::make_shared<Model>(results, params, "sdpa_model");
    model->validate_nodes_and_infer_types();
    return model;
}

// Build a model where Q is f32 but K/V cache are f16 (Gemma-4 style mixed precision).
std::shared_ptr<ov::Model> build_sdpa_model_mixed_dtype(size_t query_size = QUERY_SIZE,
                                                        size_t past_len = PAST_LEN,
                                                        size_t num_heads = NUM_HEADS,
                                                        size_t head_dim = HEAD_DIM) {
    using namespace ov;
    const size_t context_size = past_len + query_size;
    const Shape kv_shape = {BATCH, num_heads, past_len, head_dim};
    const Shape new_kv_shape = {BATCH, num_heads, query_size, head_dim};
    const Shape q_shape_s = {BATCH, num_heads, query_size, head_dim};
    const Shape mask_shape = {BATCH, 1, query_size, context_size};

    ResultVector results;

    // Q is f32 (compute precision), KV cache stored as f16 (storage precision),
    // present-KV from the upstream NPU subgraph is f32.
    // This mirrors the real Gemma-4 pattern:
    //   Convert(f16 past_block) ─┐
    //   f32 present_kv           ┴→ Concat(f32) → MatMul
    auto query = ov::test::utils::make_param(element::f32, q_shape_s, "query.0");
    auto past_key = ov::test::utils::make_param(element::f16, kv_shape, "past_key_values.0.key");
    auto past_val = ov::test::utils::make_param(element::f16, kv_shape, "past_key_values.0.value");
    auto new_key = ov::test::utils::make_param(element::f32, new_kv_shape, "new_key.0");
    auto new_val = ov::test::utils::make_param(element::f32, new_kv_shape, "new_value.0");
    auto mask = ov::test::utils::make_param(element::f32, mask_shape, "mask.0");
    ParameterVector params = {query, past_key, past_val, new_key, new_val, mask};

    // Upcast stored f16 KV blocks before Concat (matches block_kv_dtype derivation).
    auto past_key_f32 = std::make_shared<op::v0::Convert>(past_key, element::f32);
    auto past_val_f32 = std::make_shared<op::v0::Convert>(past_val, element::f32);

    auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{past_key_f32, new_key}, 2);
    key_concat->set_friendly_name("concat_key.0");
    auto val_concat = std::make_shared<op::v0::Concat>(OutputVector{past_val_f32, new_val}, 2);
    val_concat->set_friendly_name("concat_value.0");

    // Q@K and softmax@V — both sides already f32, no extra Convert needed.
    auto qk = std::make_shared<op::v0::MatMul>(query, key_concat, false, true);
    qk->set_friendly_name("matmul1.0");
    auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
    add->set_friendly_name("add.0");
    auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
    softmax->set_friendly_name("softmax.0");
    auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), val_concat);
    matmul2->set_friendly_name("matmul2.0");

    auto make_result = [&](const Output<Node>& out, const std::string& name) {
        results.push_back(std::make_shared<op::v0::Result>(out));
        results.back()->set_friendly_name(name);
    };
    make_result(key_concat->output(0), "present.0.key");
    make_result(val_concat->output(0), "present.0.value");
    make_result(matmul2->output(0), "attn_out.0");

    auto model = std::make_shared<Model>(results, params, "sdpa_model_mixed_dtype");
    model->validate_nodes_and_infer_types();
    return model;
}

}  // namespace

// ============================================================================
// MixedDtype suite — Q=f32, KV=f16.  The tile model must declare the Q
// parameter as f32 and KV/state parameters as f16, matching runtime tensors.
// ============================================================================

TEST(HostFlashAttentionMixedDtypeTest, FromReturnsValue) {
    EXPECT_TRUE(ov::npuw::function::HostFlashAttention::from(build_sdpa_model_mixed_dtype(), true).has_value());
}

// Helper: get element type of a model input by HFATileInputId name
static ov::element::Type get_input_dtype(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& in : model->inputs()) {
        if (in.get_names().count(name))
            return in.get_element_type();
    }
    throw std::runtime_error("input '" + name + "' not found in model");
}

// Q parameter must be f32 (matching query_tensor dtype at runtime)
TEST(HostFlashAttentionMixedDtypeTest, Fused_QParamIsF32) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_mixed_dtype(), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(get_input_dtype(result->_tile_model, "Q"), ov::element::f32)
        << "Q tile parameter must match query tensor dtype (f32)";
    EXPECT_EQ(get_input_dtype(result->_final_tile_model, "Q"), ov::element::f32);
}

// KV tile parameters: regular tile = f16 (KV block storage), final tile = f32 (present-KV).
// This is the core invariant of the mixed-dtype fix.
TEST(HostFlashAttentionMixedDtypeTest, Fused_KVTileParamsAreF16) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_mixed_dtype(), true);
    ASSERT_TRUE(result.has_value());
    // Regular tile reads stored KV blocks → f16.
    EXPECT_EQ(get_input_dtype(result->_tile_model, "K_TILE"), ov::element::f16)
        << "K_TILE parameter must match KV cache dtype (f16)";
    EXPECT_EQ(get_input_dtype(result->_tile_model, "V_TILE"), ov::element::f16)
        << "V_TILE parameter must match KV cache dtype (f16)";
    // Final tile receives present-KV from upstream NPU subgraph → f32.
    EXPECT_EQ(get_input_dtype(result->_final_tile_model, "K_TILE"), ov::element::f32)
        << "Final tile K_TILE must match present-KV dtype (f32)";
    EXPECT_EQ(get_input_dtype(result->_final_tile_model, "V_TILE"), ov::element::f32)
        << "Final tile V_TILE must match present-KV dtype (f32)";
}

// State parameters: both tile models use f16 so regular-tile outputs feed final-tile
// inputs without conversion.
TEST(HostFlashAttentionMixedDtypeTest, Fused_StateParamsAreF16) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_mixed_dtype(), true);
    ASSERT_TRUE(result.has_value());
    for (const auto& tile_model : {result->_tile_model, result->_final_tile_model}) {
        EXPECT_EQ(get_input_dtype(tile_model, "PAST_ACC"), ov::element::f16);
        EXPECT_EQ(get_input_dtype(tile_model, "PAST_MAX"), ov::element::f16);
        EXPECT_EQ(get_input_dtype(tile_model, "PAST_D"), ov::element::f16);
    }
}

namespace {

void expect_input_name(const std::shared_ptr<ov::Model>& model,
                       size_t idx,
                       const std::string& expected_name,
                       const char* context) {
    ASSERT_LT(idx, model->inputs().size()) << context << ": model has too few inputs";
    const auto& names = model->inputs()[idx].get_names();
    EXPECT_TRUE(names.count(expected_name) > 0) << context << ": expected \"" << expected_name << "\" at index " << idx
                                                << ", got: " << (names.empty() ? "(none)" : *names.begin());
}

void check_input_shapes(const std::shared_ptr<ov::Model>& model,
                        const std::vector<ov::Shape>& expected,
                        const char* ctx) {
    ASSERT_EQ(model->inputs().size(), expected.size()) << ctx << ": unexpected number of inputs";
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(model->inputs()[i].get_shape(), expected[i])
            << ctx << ": shape mismatch at input[" << i << "] (" << model->inputs()[i].get_any_name() << ")";
    }
}

void check_output_shapes(const std::shared_ptr<ov::Model>& model,
                         const std::vector<ov::Shape>& expected,
                         const char* ctx) {
    ASSERT_EQ(model->outputs().size(), expected.size()) << ctx << ": unexpected number of outputs";
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(model->outputs()[i].get_shape(), expected[i]) << ctx << ": shape mismatch at output[" << i << "]";
    }
}

// Test models built in this file don't run DetectAttentionMask, so their Add(QK, mask)
// node starts unannotated (Unknown). This helper emulates what DetectAttentionMask would
// have written, so tests can exercise HostFlashAttention::from()'s per-SDPA mask-skipping
// decision directly. `encoded_value` follows NPUW_SDPA_MASK_RT_KEY's encoding: negative
// (e.g. ov::npuw::NPUW_SDPA_MASK_CAUSAL) for Causal, >= 0 for SlidingWindow(window_size).
void annotate_mask_rt_info(const std::shared_ptr<ov::Model>& model,
                           int64_t encoded_value,
                           const std::string& add_name = "add.0") {
    for (const auto& node : model->get_ops()) {
        auto add = ov::as_type_ptr<ov::op::v1::Add>(node);
        if (add && add->get_friendly_name() == add_name) {
            add->get_rt_info()[ov::npuw::NPUW_SDPA_MASK_RT_KEY] = encoded_value;
            return;
        }
    }
    throw std::runtime_error("add node '" + add_name + "' not found");
}

}  // namespace

TEST(HostFlashAttentionFromTest, ReturnsNulloptForNonSDPAModel) {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{BATCH, NUM_HEADS * HEAD_DIM});
    auto model = std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(param)},
                                             ov::ParameterVector{param},
                                             "plain_model");
    EXPECT_FALSE(ov::npuw::function::HostFlashAttention::from(model, false).has_value());
    EXPECT_FALSE(ov::npuw::function::HostFlashAttention::from(model, true).has_value());
}

TEST(HostFlashAttentionFromTest, NonFused_FinalTileHasSevenInputs) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), false);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_final_tile_model->inputs().size(), 7u);
}

// ============================================================================
// Parameter index consistency: indices 0-5 identical in both tile models
// ============================================================================

TEST(HostFlashAttentionFromTest, NonFused_TileInputNamesMatchAtIndicesZeroToFive) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), false);
    ASSERT_TRUE(result.has_value());
    const auto& reg = result->_tile_model->inputs();
    const auto& fin = result->_final_tile_model->inputs();
    ASSERT_GE(reg.size(), 6u);
    ASSERT_GE(fin.size(), 6u);
    for (size_t i = 0; i < 6; ++i) {
        EXPECT_EQ(reg[i].get_names(), fin[i].get_names()) << "mismatch at index " << i;
    }
}

TEST(HostFlashAttentionFromTest, Fused_TileInputNamesMatchAtIndicesZeroToFive) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true);
    ASSERT_TRUE(result.has_value());
    const auto& reg = result->_tile_model->inputs();
    const auto& fin = result->_final_tile_model->inputs();
    ASSERT_GE(reg.size(), 6u);
    ASSERT_GE(fin.size(), 6u);
    for (size_t i = 0; i < 6; ++i) {
        EXPECT_EQ(reg[i].get_names(), fin[i].get_names()) << "mismatch at index " << i;
    }
}

// ============================================================================
// Mask tensor is at index 6 with correct name
// ============================================================================

TEST(HostFlashAttentionFromTest, NonFused_MaskTileAtIndexSixInBothModels) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), false);
    ASSERT_TRUE(result.has_value());
    expect_input_name(result->_tile_model, 6, "MASK_TILE", "non-fused regular tile");
    expect_input_name(result->_final_tile_model, 6, "MASK_TILE", "non-fused final tile");
}

TEST(HostFlashAttentionFromTest, Fused_NoRtInfoAnnotation_KeepsMaskEvenWhenGlobalYes) {
    // Without a DetectAttentionMask annotation (Unknown), mask skipping must stay
    // disabled even when the global switch is on -- the mask shape/semantics are
    // unproven, so skipping it could silently change results.
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true, true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_tile_model->inputs().size(), 7u);
    EXPECT_EQ(result->_final_tile_model->inputs().size(), 7u);
    expect_input_name(result->_tile_model, 6, "MASK_TILE", "fused regular tile without rt_info annotation");
    expect_input_name(result->_final_tile_model, 6, "MASK_TILE", "fused final tile");
}

TEST(HostFlashAttentionFromTest, Fused_MaskTileAtIndexSixInFinalTileOnly) {
    auto model = build_sdpa_model();
    annotate_mask_rt_info(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);

    auto result = ov::npuw::function::HostFlashAttention::from(model, true, true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_tile_model->inputs().size(), 6u);
    EXPECT_EQ(result->_final_tile_model->inputs().size(), 7u);
    expect_input_name(result->_final_tile_model, 6, "MASK_TILE", "fused final tile");
}

TEST(HostFlashAttentionFromTest, Fused_MaskTileAtIndexSixInRegularTileWhenMaskSkippingDisabled) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true, false);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_tile_model->inputs().size(), 7u);
    EXPECT_EQ(result->_final_tile_model->inputs().size(), 7u);
    expect_input_name(result->_tile_model, 6, "MASK_TILE", "fused regular tile with mask skipping disabled");
    expect_input_name(result->_final_tile_model, 6, "MASK_TILE", "fused final tile");
}

TEST(HostFlashAttentionFromTest, Fused_PerSDPACausalRtInfo_EnablesRegularTileMaskSkipping) {
    auto model = build_sdpa_model();
    annotate_mask_rt_info(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);

    auto result = ov::npuw::function::HostFlashAttention::from(model, true, true);
    ASSERT_TRUE(result.has_value());

    // Regular tile skips mask (6 inputs), final tile still keeps mask (7 inputs).
    EXPECT_EQ(result->_tile_model->inputs().size(), 6u);
    EXPECT_EQ(result->_final_tile_model->inputs().size(), 7u);
}

TEST(HostFlashAttentionFromTest, Fused_PerSDPACausalRtInfo_DisabledByGlobalKillSwitch) {
    auto model = build_sdpa_model();
    annotate_mask_rt_info(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);

    // NPUW_ATTN_HFA_MASK_SKIPPING=NO (global) acts as a master kill switch: even a
    // Causal per-SDPA annotation cannot re-enable mask skipping.
    auto result = ov::npuw::function::HostFlashAttention::from(model, true, false);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_tile_model->inputs().size(), 7u);
    EXPECT_EQ(result->_final_tile_model->inputs().size(), 7u);
}

TEST(HostFlashAttentionFromTest, Fused_PerSDPASlidingRtInfo_NarrowerThanContext_KeepsMask) {
    auto model = build_sdpa_model();  // context_size = QUERY_SIZE + PAST_LEN
    annotate_mask_rt_info(model, /*window_size=*/8);

    auto result = ov::npuw::function::HostFlashAttention::from(model, true, true);
    ASSERT_TRUE(result.has_value());

    // Window is narrower than the context, so a regular tile can't safely skip the
    // mask -- keeps mask (7 inputs) in both tiles.
    EXPECT_EQ(result->_tile_model->inputs().size(), 7u);
    EXPECT_EQ(result->_final_tile_model->inputs().size(), 7u);
}

TEST(HostFlashAttentionFromTest, Fused_PerSDPASlidingRtInfo_CoversWholeContext_SkipsRegularMask) {
    auto model = build_sdpa_model();  // context_size = QUERY_SIZE + PAST_LEN
    annotate_mask_rt_info(model, /*window_size=*/static_cast<int64_t>(QUERY_SIZE + PAST_LEN));

    auto result = ov::npuw::function::HostFlashAttention::from(model, true, true);
    ASSERT_TRUE(result.has_value());

    // Window covers the whole context, behaves like Causal -- skips mask (6 inputs)
    // in the regular tile, final tile still keeps mask (7 inputs).
    EXPECT_EQ(result->_tile_model->inputs().size(), 6u);
    EXPECT_EQ(result->_final_tile_model->inputs().size(), 7u);
}

// ============================================================================
// Tile param index map
// ============================================================================

TEST(HostFlashAttentionFromTest, NonFused_ParamIndexMapHasAllSevenEntries) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), false);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_tile_param_index_map.size(), static_cast<size_t>(ov::npuw::HFATileInputId::COUNT));
}

TEST(HostFlashAttentionFromTest, Fused_ParamIndexMapHasAllSevenEntries) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_tile_param_index_map.size(), static_cast<size_t>(ov::npuw::HFATileInputId::COUNT));
}

TEST(HostFlashAttentionFromTest, Fused_MaskTileIndexInMapIsSix) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true);
    ASSERT_TRUE(result.has_value());
    auto it = result->_tile_param_index_map.find(ov::npuw::HFATileInputId::MASK_TILE);
    ASSERT_NE(it, result->_tile_param_index_map.end());
    EXPECT_EQ(it->second, 6u);
}

TEST(HostFlashAttentionFromTest, Fused_TileSizeAndQuerySizeAreCorrect) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_past_tile_size, static_cast<int64_t>(QUERY_SIZE));
    EXPECT_EQ(result->_final_tile_size, static_cast<int64_t>(QUERY_SIZE));
    EXPECT_EQ(result->_query_size, QUERY_SIZE);
}

TEST(HostFlashAttentionFromTest, Fused_ContextSizeIsCorrect) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_context_size, QUERY_SIZE + PAST_LEN);
}

// ============================================================================
// analyze_past_tiling (past_tile_size / final_tile_size split for SWA support)
// ============================================================================

// SWA-shrunk past (past_len < query_size): the single past input has nothing to chunk
// with, so past_tile_size takes on its own (shorter) length instead of query_size.
TEST(HostFlashAttentionFromTest, Fused_ShortPastYieldsPastTileSizeEqualToPastLen) {
    constexpr size_t short_past_len = QUERY_SIZE / 2;
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(QUERY_SIZE, short_past_len), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_past_tile_size, static_cast<int64_t>(short_past_len));
    EXPECT_EQ(result->_final_tile_size, static_cast<int64_t>(QUERY_SIZE));
}

// Past length that is an exact multiple of query_size (block-split/continuous, non-SWA):
// past_tile_size stays equal to query_size regardless of how many multiples the past holds.
TEST(HostFlashAttentionFromTest, Fused_PastMultipleOfQuerySizeYieldsPastTileSizeEqualToQuerySize) {
    constexpr size_t multi_past_len = QUERY_SIZE * 3;
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(QUERY_SIZE, multi_past_len), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_past_tile_size, static_cast<int64_t>(QUERY_SIZE));
    EXPECT_EQ(result->_final_tile_size, static_cast<int64_t>(QUERY_SIZE));
}

// Past length >= query_size but not an exact multiple of it: analyze_past_tiling must
// reject this (PREFILL is expected to fill the KV cache in exact query_size increments).
TEST(HostFlashAttentionFromTest, Fused_PastNotMultipleOfQuerySizeThrows) {
    constexpr size_t bad_past_len = QUERY_SIZE + QUERY_SIZE / 2;
    EXPECT_THROW(ov::npuw::function::HostFlashAttention::from(build_sdpa_model(QUERY_SIZE, bad_past_len), true),
                 ov::Exception);
}

namespace {
// ============================================================================
// Build a model where V is pre-transposed (axis=3), simulating a model that
// has been processed by OptimizeValueTensors.  V parameters are stored as
// [B, H, head_dim, seq] and the V-Concat is along axis 3.
// ============================================================================
std::shared_ptr<ov::Model> build_sdpa_model_transposed_v(size_t query_size = QUERY_SIZE,
                                                         size_t past_len = PAST_LEN,
                                                         size_t num_heads = NUM_HEADS,
                                                         size_t head_dim = HEAD_DIM) {
    using namespace ov;
    const Shape past_k_shape = {BATCH, num_heads, past_len, head_dim};  // K: normal layout
    const Shape new_k_shape = {BATCH, num_heads, query_size, head_dim};
    const Shape past_v_shape = {BATCH, num_heads, head_dim, past_len};  // V: pre-transposed
    const Shape new_v_shape = {BATCH, num_heads, head_dim, query_size};
    const Shape q_shape = {BATCH, num_heads, query_size, head_dim};
    const Shape mask_shape = {BATCH, 1, query_size, past_len + query_size};

    ResultVector results;
    auto query = ov::test::utils::make_param(element::f32, q_shape, "query.0");
    auto past_key = ov::test::utils::make_param(element::f32, past_k_shape, "past_key_values.0.key");
    auto past_val = ov::test::utils::make_param(element::f32, past_v_shape, "past_key_values.0.value");
    auto new_key = ov::test::utils::make_param(element::f32, new_k_shape, "new_key.0");
    auto new_val = ov::test::utils::make_param(element::f32, new_v_shape, "new_value.0");
    auto mask = ov::test::utils::make_param(element::f32, mask_shape, "mask.0");
    ParameterVector params = {query, past_key, past_val, new_key, new_val, mask};

    auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{past_key, new_key}, 2);
    key_concat->set_friendly_name("concat_key.0");
    // axis=3: concat along the last dim, which is the sequence dimension in transposed V layout
    auto val_concat = std::make_shared<op::v0::Concat>(OutputVector{past_val, new_val}, 3);
    val_concat->set_friendly_name("concat_value.0");

    auto qk = std::make_shared<op::v0::MatMul>(query, key_concat, false, true);
    qk->set_friendly_name("matmul1.0");
    auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
    add->set_friendly_name("add.0");
    auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
    softmax->set_friendly_name("softmax.0");
    // transpose_b=true: softmax[B,H,q,k] x V[B,H,head_dim,k]^T -> [B,H,q,head_dim]
    auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), val_concat->output(0), false, true);
    matmul2->set_friendly_name("matmul2.0");

    auto make_result = [&](const Output<Node>& out, const std::string& name) {
        results.push_back(std::make_shared<op::v0::Result>(out));
        results.back()->set_friendly_name(name);
    };
    make_result(key_concat->output(0), "present.0.key");
    make_result(val_concat->output(0), "present.0.value");
    make_result(matmul2->output(0), "attn_out.0");

    auto model = std::make_shared<Model>(results, params, "sdpa_model_transposed_v");
    model->validate_nodes_and_infer_types();
    return model;
}

}  // namespace

// ============================================================================
// Input / output shape checks — V NOT transposed (axis=2, the default)
// Expected shapes (BATCH=1, NUM_HEADS=8, HEAD_DIM=64, QUERY_SIZE=16):
//   past_acc  [1,8,16,64]  past_max [1,8,16,1]  past_d [1,8,16,1]
//   k_tile    [1,8,16,64]  v_tile   [1,8,16,64]  (normal [B,H,tile,head_dim])
//   q         [1,8,16,64]  mask_tile [1,1,16,16]
// ============================================================================

// Fused path with mask skipping enabled — regular tile (6 inputs, no mask); v_tile in normal layout
TEST(HostFlashAttentionFromTest, Fused_RegularTileInputShapes) {
    auto model = build_sdpa_model();
    annotate_mask_rt_info(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    auto result = ov::npuw::function::HostFlashAttention::from(model, true, true);
    ASSERT_TRUE(result.has_value());
    // [past_acc, past_max, past_d, k_tile, v_tile, q]
    const std::vector<ov::Shape> expected_inputs = {
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // past_acc
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_max
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_d
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // k_tile  [B, kv_heads, tile, head_dim]
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // v_tile  [B, kv_heads, tile, head_dim] (normal)
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // q
    };
    check_input_shapes(result->_tile_model, expected_inputs, "fused regular tile");
}

// Fused path — final tile (7 inputs, with mask); v_tile in normal layout
TEST(HostFlashAttentionFromTest, Fused_FinalTileInputShapes) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true);
    ASSERT_TRUE(result.has_value());
    // [past_acc, past_max, past_d, k_tile, v_tile, q, mask_tile]
    const std::vector<ov::Shape> expected_inputs = {
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // past_acc
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_max
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_d
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // k_tile
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // v_tile (normal)
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // q
        {BATCH, 1, QUERY_SIZE, QUERY_SIZE},        // mask_tile [B, 1, seq, tile]
    };
    check_input_shapes(result->_final_tile_model, expected_inputs, "fused final tile");
}

// Non-fused path — regular tile (7 inputs, with mask); v_tile in normal layout
TEST(HostFlashAttentionFromTest, NonFused_RegularTileInputShapes) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), false);
    ASSERT_TRUE(result.has_value());
    // [past_acc, past_max, past_d, k_tile, v_tile, q, mask_tile]
    const std::vector<ov::Shape> expected_inputs = {
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // past_acc
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_max
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_d
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // k_tile
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // v_tile (normal)
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // q
        {BATCH, 1, QUERY_SIZE, QUERY_SIZE},        // mask_tile
    };
    check_input_shapes(result->_tile_model, expected_inputs, "non-fused regular tile");
}

// Regular tile outputs: acc [B,H,L,E]  maxx [B,H,L,1]  d [B,H,L,1]
TEST(HostFlashAttentionFromTest, Fused_RegularTileOutputShapes) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true);
    ASSERT_TRUE(result.has_value());
    const std::vector<ov::Shape> expected = {
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // acc
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // maxx
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // d
    };
    check_output_shapes(result->_tile_model, expected, "fused regular tile");
}

TEST(HostFlashAttentionFromTest, NonFused_RegularTileOutputShapes) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), false);
    ASSERT_TRUE(result.has_value());
    const std::vector<ov::Shape> expected = {
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // acc
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // maxx
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // d
    };
    check_output_shapes(result->_tile_model, expected, "non-fused regular tile");
}

// Final tile output: [B, QUERY_SIZE, NUM_HEADS * HEAD_DIM] after transpose + reshape
TEST(HostFlashAttentionFromTest, Fused_FinalTileOutputShape) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true);
    ASSERT_TRUE(result.has_value());
    check_output_shapes(result->_final_tile_model, {{BATCH, QUERY_SIZE, NUM_HEADS * HEAD_DIM}}, "fused final tile");
}

TEST(HostFlashAttentionFromTest, NonFused_FinalTileOutputShape) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), false);
    ASSERT_TRUE(result.has_value());
    check_output_shapes(result->_final_tile_model, {{BATCH, QUERY_SIZE, NUM_HEADS * HEAD_DIM}}, "non-fused final tile");
}

// ============================================================================
// TransposedV suite — V pre-transposed (axis=3), simulating OptimizeValueTensors.
// v_tile must be [B, H, head_dim, tile_size] (transposed storage layout).
// ============================================================================

// Sanity: the transposed-V model is parseable
TEST(HostFlashAttentionTransposedVTest, FromReturnsValue) {
    EXPECT_TRUE(ov::npuw::function::HostFlashAttention::from(build_sdpa_model_transposed_v(), true).has_value());
}

// v_seq_dim == 3 -> _v_seq_dim field stored correctly
TEST(HostFlashAttentionTransposedVTest, VSeqDimIsThree) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_transposed_v(), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_v_seq_dim, 3u);
}

// Contrast: non-transposed model has _v_seq_dim == 2
TEST(HostFlashAttentionFromTest, VSeqDimIsTwoForNormalModel) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model(), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_v_seq_dim, 2u);
}

// Fused regular tile with mask skipping enabled: v_tile in transposed layout [B, H, head_dim, tile]
TEST(HostFlashAttentionTransposedVTest, Fused_RegularTileVTileIsTransposed) {
    auto model = build_sdpa_model_transposed_v();
    annotate_mask_rt_info(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    auto result = ov::npuw::function::HostFlashAttention::from(model, true, true);
    ASSERT_TRUE(result.has_value());
    const std::vector<ov::Shape> expected = {
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // past_acc
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_max
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_d
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // k_tile
        {BATCH, NUM_HEADS, HEAD_DIM, QUERY_SIZE},  // v_tile [B,H,head_dim,tile] — pre-transposed
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // q
    };
    check_input_shapes(result->_tile_model, expected, "transposed-V fused regular tile");
}

// Fused final tile: v_tile in transposed layout [B, H, head_dim, tile]
TEST(HostFlashAttentionTransposedVTest, Fused_FinalTileVTileIsTransposed) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_transposed_v(), true);
    ASSERT_TRUE(result.has_value());
    const std::vector<ov::Shape> expected = {
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // past_acc
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_max
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},         // past_d
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // k_tile
        {BATCH, NUM_HEADS, HEAD_DIM, QUERY_SIZE},  // v_tile [B,H,head_dim,tile] — pre-transposed
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},  // q
        {BATCH, 1, QUERY_SIZE, QUERY_SIZE},        // mask_tile
    };
    check_input_shapes(result->_final_tile_model, expected, "transposed-V fused final tile");
}

// Output shapes are independent of V layout
TEST(HostFlashAttentionTransposedVTest, Fused_FinalTileOutputShape) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_transposed_v(), true);
    ASSERT_TRUE(result.has_value());
    check_output_shapes(result->_final_tile_model,
                        {{BATCH, QUERY_SIZE, NUM_HEADS * HEAD_DIM}},
                        "transposed-V fused final tile");
}

TEST(HostFlashAttentionTransposedVTest, Fused_RegularTileOutputShapes) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_transposed_v(), true);
    ASSERT_TRUE(result.has_value());
    const std::vector<ov::Shape> expected = {
        {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM},
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},
        {BATCH, NUM_HEADS, QUERY_SIZE, 1},
    };
    check_output_shapes(result->_tile_model, expected, "transposed-V fused regular tile");
}

// Context size is derived from the transposed concat (axis=3, dim=3 of output)
TEST(HostFlashAttentionTransposedVTest, ContextSizeIsCorrect) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_transposed_v(), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_context_size, QUERY_SIZE + PAST_LEN);
}

// ---------------------------------------------------------------------------
// runtime::host_flash_attention::PositionIDs::find() shape matching
// ---------------------------------------------------------------------------
namespace {

// Minimal IPlugin stub needed to construct an ICompiledModel.
class PosIdsNullPlugin final : public ov::IPlugin {
public:
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> compile_model(const std::shared_ptr<const ov::Model>&,
                                                      const ov::AnyMap&,
                                                      const ov::SoPtr<ov::IRemoteContext>&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&, const ov::AnyMap&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> import_model(std::istream&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&, const ov::AnyMap&) const override {
        return {};
    }
    std::shared_ptr<ov::ICompiledModel> import_model(const ov::Tensor&,
                                                     const ov::SoPtr<ov::IRemoteContext>&,
                                                     const ov::AnyMap&) const override {
        return {};
    }
    ov::SupportedOpsMap query_model(const std::shared_ptr<const ov::Model>&, const ov::AnyMap&) const override {
        return {};
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string&, const ov::AnyMap&) const override {
        return {};
    }
    ov::SoPtr<ov::IRemoteContext> create_context(const ov::AnyMap&) const override {
        return {};
    }
    ov::SoPtr<ov::IRemoteContext> get_default_context(const ov::AnyMap&) const override {
        return {};
    }
};

// ICompiledModel stub that just exposes the wrapped model's inputs/outputs.
class PosIdsStubCompiledModel final : public ov::ICompiledModel {
public:
    PosIdsStubCompiledModel(const std::shared_ptr<ov::Model>& model, const std::shared_ptr<const ov::IPlugin>& plugin)
        : ov::ICompiledModel(model, plugin) {}

    void export_model(std::ostream&) const override {}
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return nullptr;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string&) const override {
        return {};
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return nullptr;
    }
};

// Minimal ISyncInferRequest: the find()s only read get_inputs() and query_state(), so no tensors are needed.
class PosIdsFakeInferRequest final : public ov::ISyncInferRequest {
public:
    explicit PosIdsFakeInferRequest(const std::shared_ptr<const ov::ICompiledModel>& cm,
                                    std::vector<ov::SoPtr<ov::IVariableState>> states = {})
        : ov::ISyncInferRequest(cm),
          m_states(std::move(states)) {}

    void infer() override {}
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return m_states;
    }
    void check_tensors() const override {}

private:
    std::vector<ov::SoPtr<ov::IVariableState>> m_states;
};

// Builds a model with a single "position_ids" parameter of the given shape (plus a dummy
// output so the model is valid) and wraps it into a fake infer request usable by find().
std::shared_ptr<ov::ISyncInferRequest> make_position_ids_request(const ov::Shape& position_ids_shape) {
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, position_ids_shape);
    position_ids->set_friendly_name("position_ids");
    position_ids->output(0).get_tensor().set_names({"position_ids"});
    auto result = std::make_shared<ov::op::v0::Result>(position_ids);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{position_ids});

    auto plugin = std::make_shared<PosIdsNullPlugin>();
    auto compiled = std::make_shared<PosIdsStubCompiledModel>(model, plugin);
    return std::make_shared<PosIdsFakeInferRequest>(compiled);
}

// A request for a model with no position_ids input (like a LiteRT prefill graph), exposing the
// given variable states.
std::shared_ptr<ov::ISyncInferRequest> make_no_position_ids_request(std::vector<ov::SoPtr<ov::IVariableState>> states) {
    auto embeds = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 16, 8});
    embeds->set_friendly_name("embeddings");
    embeds->output(0).get_tensor().set_names({"embeddings"});
    auto result = std::make_shared<ov::op::v0::Result>(embeds);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{embeds});

    auto plugin = std::make_shared<PosIdsNullPlugin>();
    auto compiled = std::make_shared<PosIdsStubCompiledModel>(model, plugin);
    return std::make_shared<PosIdsFakeInferRequest>(compiled, std::move(states));
}

ov::SoPtr<ov::IVariableState> make_history_state(int64_t value) {
    auto state = std::make_shared<ov::npuw::HistorySizeState>();
    state->set(value);
    return {state, nullptr};
}

}  // namespace

TEST(HostFlashAttentionPositionIdsFindTest, Matches1D) {
    auto rq = make_position_ids_request(ov::Shape{16});
    EXPECT_NE(ov::npuw::runtime::host_flash_attention::PositionIDs::find(16, *rq), nullptr);
}

TEST(HostFlashAttentionPositionIdsFindTest, Matches2D) {
    auto rq = make_position_ids_request(ov::Shape{1, 16});
    EXPECT_NE(ov::npuw::runtime::host_flash_attention::PositionIDs::find(16, *rq), nullptr);
}

// Qwen2.5-VL mrope layout: [3, 1, seq_len].
TEST(HostFlashAttentionPositionIdsFindTest, Matches3DMropeThreeSections) {
    auto rq = make_position_ids_request(ov::Shape{3, 1, 16});
    EXPECT_NE(ov::npuw::runtime::host_flash_attention::PositionIDs::find(16, *rq), nullptr);
}

// Qwen3.5-VL mrope layout: [4, 1, seq_len].
TEST(HostFlashAttentionPositionIdsFindTest, Matches3DMropeFourSections) {
    auto rq = make_position_ids_request(ov::Shape{4, 1, 16});
    EXPECT_NE(ov::npuw::runtime::host_flash_attention::PositionIDs::find(16, *rq), nullptr);
}

TEST(HostFlashAttentionPositionIdsFindTest, RejectsNonUnitBatchDim) {
    auto rq = make_position_ids_request(ov::Shape{2, 16});
    EXPECT_EQ(ov::npuw::runtime::host_flash_attention::PositionIDs::find(16, *rq), nullptr);
}

TEST(HostFlashAttentionPositionIdsFindTest, RejectsNonUnitBatchDimIn3D) {
    auto rq = make_position_ids_request(ov::Shape{3, 2, 16});
    EXPECT_EQ(ov::npuw::runtime::host_flash_attention::PositionIDs::find(16, *rq), nullptr);
}

// ============================================================================
// int8-compressed past KV cache
// ============================================================================
// The KV cache compression leaves this in an attention function: the past key / value Parameters are int8
// and are dequantized in front of the KV Concat,
//   key  asymmetric: Multiply(Subtract(Convert(data), Convert(zero_point)), scale)
//   key  symmetric : Multiply(Convert(data), scale)
//   value          : Multiply(Convert(data), scale)         (pre-transposed layout)
// where scale / zero_point are Parameters of the function, with the sequence dimension of the data.

namespace {

std::shared_ptr<ov::Model> build_sdpa_model_int8_kv(bool key_asymmetric,
                                                    bool swap_multiply_operands = false,
                                                    bool compress_value = true,
                                                    size_t query_size = QUERY_SIZE,
                                                    size_t past_len = PAST_LEN,
                                                    size_t num_heads = NUM_HEADS,
                                                    size_t head_dim = HEAD_DIM) {
    using namespace ov;
    const Shape past_k_shape = {BATCH, num_heads, past_len, head_dim};
    const Shape new_k_shape = {BATCH, num_heads, query_size, head_dim};
    const Shape past_v_shape = {BATCH, num_heads, head_dim, past_len};
    const Shape new_v_shape = {BATCH, num_heads, head_dim, query_size};
    const Shape q_shape = {BATCH, num_heads, query_size, head_dim};
    const Shape mask_shape = {BATCH, 1, query_size, past_len + query_size};

    auto make_param = [](element::Type dtype, const Shape& shape, const std::string& name) {
        auto p = std::make_shared<op::v0::Parameter>(dtype, shape);
        p->set_friendly_name(name);
        p->output(0).get_tensor().set_names({name});
        return p;
    };

    auto query = make_param(element::f32, q_shape, "query.0");
    auto past_key = make_param(element::i8, past_k_shape, "past_key_values.0.key");
    auto key_scale =
        make_param(element::f32, {BATCH, num_heads, past_len, 1}, "DynamicQuantize/0/past_key_values/key/scale");
    auto key_zp = make_param(element::i8, {BATCH, num_heads, past_len, 1}, "DynamicQuantize/0/past_key_values/key/zp");
    auto past_val = make_param(compress_value ? element::i8 : element::f32, past_v_shape, "past_key_values.0.value");
    auto value_scale =
        make_param(element::f32, {BATCH, num_heads, 1, past_len}, "DynamicQuantize/0/past_key_values/value/scale");
    auto new_key = make_param(element::f32, new_k_shape, "new_key.0");
    auto new_val = make_param(element::f32, new_v_shape, "new_value.0");
    auto mask = make_param(element::f32, mask_shape, "mask.0");

    ParameterVector params = {query, past_key, key_scale};
    if (key_asymmetric) {
        params.push_back(key_zp);
    }
    params.push_back(past_val);
    if (compress_value) {
        params.push_back(value_scale);
    }
    params.insert(params.end(), {new_key, new_val, mask});

    auto dequantize = [&](const std::shared_ptr<Node>& data,
                          const std::shared_ptr<Node>& scale,
                          const std::shared_ptr<Node>& zero_point) {
        std::shared_ptr<Node> x = std::make_shared<op::v0::Convert>(data, element::f32);
        if (zero_point) {
            x = std::make_shared<op::v1::Subtract>(x, std::make_shared<op::v0::Convert>(zero_point, element::f32));
        }
        std::shared_ptr<Node> result = swap_multiply_operands ? std::make_shared<op::v1::Multiply>(scale, x)
                                                              : std::make_shared<op::v1::Multiply>(x, scale);
        return result;
    };

    auto dequantized_key = dequantize(past_key, key_scale, key_asymmetric ? key_zp : nullptr);
    std::shared_ptr<Node> past_value_input = past_val;
    if (compress_value) {
        past_value_input = dequantize(past_val, value_scale, nullptr);
    }

    auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{dequantized_key, new_key}, 2);
    key_concat->set_friendly_name("concat_key.0");
    auto val_concat = std::make_shared<op::v0::Concat>(OutputVector{past_value_input, new_val}, 3);
    val_concat->set_friendly_name("concat_value.0");

    auto qk = std::make_shared<op::v0::MatMul>(query, key_concat, false, true);
    qk->set_friendly_name("matmul1.0");
    auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
    add->set_friendly_name("add.0");
    auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
    softmax->set_friendly_name("softmax.0");
    auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), val_concat->output(0), false, true);
    matmul2->set_friendly_name("matmul2.0");

    ResultVector results;
    auto make_result = [&](const Output<Node>& out, const std::string& name) {
        results.push_back(std::make_shared<op::v0::Result>(out));
        results.back()->set_friendly_name(name);
    };
    make_result(key_concat->output(0), "present.0.key");
    make_result(val_concat->output(0), "present.0.value");
    make_result(matmul2->output(0), "attn_out.0");

    auto model = std::make_shared<Model>(results, params, "sdpa_model_int8_kv");
    model->validate_nodes_and_infer_types();
    return model;
}

// Two past blocks per KV Concat (block-based KV cache), of which only one is int8-compressed: this function
// cannot be handled by HFA.
std::shared_ptr<ov::Model> build_sdpa_model_mixed_kv_blocks(bool compressed_first) {
    using namespace ov;
    const size_t block_len = QUERY_SIZE;
    const Shape block_k_shape = {BATCH, NUM_HEADS, block_len, HEAD_DIM};
    const Shape block_v_shape = {BATCH, NUM_HEADS, HEAD_DIM, block_len};

    auto make_param = [](element::Type dtype, const Shape& shape, const std::string& name) {
        auto p = std::make_shared<op::v0::Parameter>(dtype, shape);
        p->set_friendly_name(name);
        p->output(0).get_tensor().set_names({name});
        return p;
    };

    auto query = make_param(element::f32, {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM}, "query.0");
    auto key_i8 = make_param(element::i8, block_k_shape, "past_key_values.0.key.block0");
    auto key_scale =
        make_param(element::f32, {BATCH, NUM_HEADS, block_len, 1}, "DynamicQuantize/0/past_key_values/key/scale");
    auto key_f32 = make_param(element::f32, block_k_shape, "past_key_values.0.key.block1");
    auto val_i8 = make_param(element::i8, block_v_shape, "past_key_values.0.value.block0");
    auto val_scale =
        make_param(element::f32, {BATCH, NUM_HEADS, 1, block_len}, "DynamicQuantize/0/past_key_values/value/scale");
    auto val_f32 = make_param(element::f32, block_v_shape, "past_key_values.0.value.block1");
    auto new_key = make_param(element::f32, {BATCH, NUM_HEADS, QUERY_SIZE, HEAD_DIM}, "new_key.0");
    auto new_val = make_param(element::f32, {BATCH, NUM_HEADS, HEAD_DIM, QUERY_SIZE}, "new_value.0");
    auto mask = make_param(element::f32, {BATCH, 1, QUERY_SIZE, 2 * block_len + QUERY_SIZE}, "mask.0");

    auto dequantize = [](const std::shared_ptr<Node>& data, const std::shared_ptr<Node>& scale) {
        return std::make_shared<op::v1::Multiply>(std::make_shared<op::v0::Convert>(data, element::f32), scale);
    };
    Output<Node> key_compressed = dequantize(key_i8, key_scale);
    Output<Node> val_compressed = dequantize(val_i8, val_scale);
    OutputVector key_inputs = compressed_first ? OutputVector{key_compressed, key_f32, new_key}
                                               : OutputVector{key_f32, key_compressed, new_key};
    OutputVector val_inputs = compressed_first ? OutputVector{val_compressed, val_f32, new_val}
                                               : OutputVector{val_f32, val_compressed, new_val};

    auto key_concat = std::make_shared<op::v0::Concat>(key_inputs, 2);
    key_concat->set_friendly_name("concat_key.0");
    auto val_concat = std::make_shared<op::v0::Concat>(val_inputs, 3);
    val_concat->set_friendly_name("concat_value.0");

    auto qk = std::make_shared<op::v0::MatMul>(query, key_concat, false, true);
    qk->set_friendly_name("matmul1.0");
    auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
    add->set_friendly_name("add.0");
    auto softmax = std::make_shared<op::v8::Softmax>(add->output(0), 3);
    softmax->set_friendly_name("softmax.0");
    auto matmul2 = std::make_shared<op::v0::MatMul>(softmax->output(0), val_concat->output(0), false, true);
    matmul2->set_friendly_name("matmul2.0");

    ResultVector results;
    auto make_result = [&](const Output<Node>& out, const std::string& name) {
        results.push_back(std::make_shared<op::v0::Result>(out));
        results.back()->set_friendly_name(name);
    };
    make_result(key_concat->output(0), "present.0.key");
    make_result(val_concat->output(0), "present.0.value");
    make_result(matmul2->output(0), "attn_out.0");

    ParameterVector params = {query, key_i8, key_scale, key_f32, val_i8, val_scale, val_f32, new_key, new_val, mask};
    auto model = std::make_shared<Model>(results, params, "sdpa_model_mixed_kv_blocks");
    model->validate_nodes_and_infer_types();
    return model;
}

// Index of the input with this tensor name, or -1
int input_index_by_name(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (size_t i = 0; i < model->inputs().size(); ++i) {
        if (model->inputs()[i].get_names().count(name) > 0) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

using ov::npuw::HFATileQuantInputId;

}  // namespace

TEST(HostFlashAttentionInt8KVTest, SymmetricKeyAndValueAreDetected) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_int8_kv(false), false);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_past_key_block_indices.size(), 1u);
    EXPECT_EQ(result->_past_key_scale_indices.size(), 1u);
    EXPECT_TRUE(result->_past_key_zp_indices.empty());
    EXPECT_EQ(result->_past_value_block_indices.size(), 1u);
    EXPECT_EQ(result->_past_value_scale_indices.size(), 1u);
    EXPECT_TRUE(result->_past_value_zp_indices.empty());
    EXPECT_EQ(result->_regular_tile_quant_index_map.count(HFATileQuantInputId::K_SCALE_TILE), 1u);
    EXPECT_EQ(result->_regular_tile_quant_index_map.count(HFATileQuantInputId::K_ZP_TILE), 0u);
    EXPECT_EQ(result->_regular_tile_quant_index_map.count(HFATileQuantInputId::V_SCALE_TILE), 1u);
    EXPECT_EQ(result->_regular_tile_quant_index_map.count(HFATileQuantInputId::V_ZP_TILE), 0u);
}

TEST(HostFlashAttentionInt8KVTest, AsymmetricKeyIsDetected) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_int8_kv(true), false);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->_past_key_scale_indices.size(), 1u);
    EXPECT_EQ(result->_past_key_zp_indices.size(), 1u);
    EXPECT_TRUE(result->_past_value_zp_indices.empty());
    EXPECT_EQ(result->_regular_tile_quant_index_map.count(HFATileQuantInputId::K_ZP_TILE), 1u);
    EXPECT_EQ(result->_regular_tile_quant_index_map.count(HFATileQuantInputId::V_ZP_TILE), 0u);
}

TEST(HostFlashAttentionInt8KVTest, MultiplyOperandOrderDoesNotMatter) {
    for (bool asymmetric : {false, true}) {
        auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_int8_kv(asymmetric, true), false);
        ASSERT_TRUE(result.has_value()) << "asymmetric=" << asymmetric;
        EXPECT_EQ(result->_past_key_scale_indices.size(), 1u);
        EXPECT_EQ(result->_past_key_zp_indices.size(), asymmetric ? 1u : 0u);
        EXPECT_EQ(result->_past_value_scale_indices.size(), 1u);
    }
}

TEST(HostFlashAttentionInt8KVTest, BlockIndicesPointAtTheQuantizedParameters) {
    auto model = build_sdpa_model_int8_kv(true);
    auto result = ov::npuw::function::HostFlashAttention::from(model, false);
    ASSERT_TRUE(result.has_value());
    auto index_of = [&](const std::string& name) {
        for (size_t i = 0; i < model->get_parameters().size(); ++i) {
            if (model->get_parameters()[i]->get_friendly_name() == name) {
                return i;
            }
        }
        return std::numeric_limits<size_t>::max();
    };
    EXPECT_EQ(result->_past_key_block_indices.at(0), index_of("past_key_values.0.key"));
    EXPECT_EQ(result->_past_key_scale_indices.at(0), index_of("DynamicQuantize/0/past_key_values/key/scale"));
    EXPECT_EQ(result->_past_key_zp_indices.at(0), index_of("DynamicQuantize/0/past_key_values/key/zp"));
    EXPECT_EQ(result->_past_value_block_indices.at(0), index_of("past_key_values.0.value"));
    EXPECT_EQ(result->_past_value_scale_indices.at(0), index_of("DynamicQuantize/0/past_key_values/value/scale"));
}

TEST(HostFlashAttentionInt8KVTest, RegularTileHasDequantizationInputsAfterTheLeadingOnes) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_int8_kv(true), false);
    ASSERT_TRUE(result.has_value());
    const auto& regular = result->_tile_model;
    const auto& final_tile = result->_final_tile_model;

    // The leading inputs stay identical in both tile models; the dequantization inputs are appended to the
    // regular one and found by name.
    ASSERT_EQ(final_tile->inputs().size(), 7u);
    ASSERT_EQ(regular->inputs().size(), 7u + 3u);
    for (size_t i = 0; i < 7; ++i) {
        EXPECT_EQ(regular->inputs()[i].get_names(), final_tile->inputs()[i].get_names()) << "input " << i;
    }
    EXPECT_EQ(input_index_by_name(final_tile, "K_SCALE_TILE"), -1);

    const int k_scale = input_index_by_name(regular, "K_SCALE_TILE");
    const int k_zp = input_index_by_name(regular, "K_ZP_TILE");
    const int v_scale = input_index_by_name(regular, "V_SCALE_TILE");
    ASSERT_GE(k_scale, 7);
    ASSERT_GE(k_zp, 7);
    ASSERT_GE(v_scale, 7);
    EXPECT_EQ(input_index_by_name(regular, "V_ZP_TILE"), -1);
    EXPECT_EQ(result->_regular_tile_quant_index_map.at(HFATileQuantInputId::K_SCALE_TILE),
              static_cast<size_t>(k_scale));

    // One past tile (QUERY_SIZE positions): scale / zero-point have the sequence dimension of the data
    EXPECT_EQ(regular->inputs()[k_scale].get_shape(), (ov::Shape{BATCH, NUM_HEADS, QUERY_SIZE, 1}));
    EXPECT_EQ(regular->inputs()[k_zp].get_shape(), (ov::Shape{BATCH, NUM_HEADS, QUERY_SIZE, 1}));
    EXPECT_EQ(regular->inputs()[v_scale].get_shape(), (ov::Shape{BATCH, NUM_HEADS, 1, QUERY_SIZE}));
    EXPECT_EQ(regular->inputs()[k_scale].get_element_type(), ov::element::f32);
    EXPECT_EQ(regular->inputs()[k_zp].get_element_type(), ov::element::i8);
}

TEST(HostFlashAttentionInt8KVTest, RegularTileKVTilesAreInt8WhileStateAndFinalTileAreNot) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_int8_kv(false), false);
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(get_input_dtype(result->_tile_model, "K_TILE"), ov::element::i8);
    EXPECT_EQ(get_input_dtype(result->_tile_model, "V_TILE"), ov::element::i8);
    // The accumulation state cannot be int8
    EXPECT_NE(get_input_dtype(result->_tile_model, "PAST_ACC"), ov::element::i8);
    EXPECT_EQ(get_input_dtype(result->_tile_model, "PAST_ACC"), get_input_dtype(result->_final_tile_model, "PAST_ACC"));
    // The final tile receives the freshly computed (not quantized) present KV
    EXPECT_EQ(get_input_dtype(result->_final_tile_model, "K_TILE"), ov::element::f32);
    EXPECT_EQ(get_input_dtype(result->_final_tile_model, "V_TILE"), ov::element::f32);
}

TEST(HostFlashAttentionInt8KVTest, FusedAttentionStillGetsDequantizedTiles) {
    // The fused FlashAttentionTile op is not touched: it only ever sees the dequantized f32 tiles.
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_int8_kv(true), true);
    ASSERT_TRUE(result.has_value());
    EXPECT_GE(input_index_by_name(result->_tile_model, "K_SCALE_TILE"), 0);
    EXPECT_EQ(input_index_by_name(result->_final_tile_model, "K_SCALE_TILE"), -1);
}

TEST(HostFlashAttentionInt8KVTest, KeyCompressedButValuePlainIsRejected) {
    auto model = build_sdpa_model_int8_kv(false, false, /*compress_value=*/false);
    EXPECT_FALSE(ov::npuw::function::HostFlashAttention::from(model, false).has_value());
}

TEST(HostFlashAttentionInt8KVTest, UncompressedModelHasNoDequantizationInputs) {
    auto result = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_transposed_v(), false);
    ASSERT_TRUE(result.has_value());
    EXPECT_TRUE(result->_past_key_scale_indices.empty());
    EXPECT_TRUE(result->_past_key_zp_indices.empty());
    EXPECT_TRUE(result->_past_value_scale_indices.empty());
    EXPECT_TRUE(result->_past_value_zp_indices.empty());
    EXPECT_TRUE(result->_regular_tile_quant_index_map.empty());
    EXPECT_EQ(result->_tile_model->inputs().size(), result->_final_tile_model->inputs().size());
}

TEST(HostFlashAttentionInt8KVTest, CompiledInfoCarriesTheDequantizationIndices) {
    auto func = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_int8_kv(true), false);
    ASSERT_TRUE(func.has_value());
    ov::npuw::compiled::HostFlashAttention compiled(*func);
    const auto& sdpa = compiled._sdpa_attention_info._sdpa_indices;
    const auto& tile = compiled._sdpa_attention_info._tile_input_indices;
    EXPECT_EQ(sdpa.past_key_scale_blocks, func->_past_key_scale_indices);
    EXPECT_EQ(sdpa.past_key_zp_blocks, func->_past_key_zp_indices);
    EXPECT_EQ(sdpa.past_value_scale_blocks, func->_past_value_scale_indices);
    EXPECT_TRUE(sdpa.past_value_zp_blocks.empty());
    constexpr auto none = ov::npuw::compiled::HostFlashAttentionInfo::kNoInput;
    EXPECT_NE(tile.k_scale, none);
    EXPECT_NE(tile.k_zp, none);
    EXPECT_NE(tile.v_scale, none);
    EXPECT_EQ(tile.v_zp, none);
    EXPECT_EQ(compiled._sdpa_attention_info.quant_input_count(), 3u);
}

TEST(HostFlashAttentionInt8KVTest, CompiledInfoOfAnUncompressedModelHasNoDequantizationInputs) {
    auto func = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_transposed_v(), false);
    ASSERT_TRUE(func.has_value());
    ov::npuw::compiled::HostFlashAttention compiled(*func);
    EXPECT_EQ(compiled._sdpa_attention_info.quant_input_count(), 0u);
    EXPECT_TRUE(compiled._sdpa_attention_info._sdpa_indices.past_key_scale_blocks.empty());
}

// SWA-shrunk past (past_len < query_size): the K/V tile has the past length, and so must the scale /
// zero-point tiles that are cut at the same positions.
TEST(HostFlashAttentionInt8KVTest, ShortPastDequantizationTilesHaveThePastLength) {
    constexpr size_t short_past_len = QUERY_SIZE / 2;
    auto model = build_sdpa_model_int8_kv(true, false, true, QUERY_SIZE, short_past_len);
    auto result = ov::npuw::function::HostFlashAttention::from(model, false);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->_past_tile_size, static_cast<int64_t>(short_past_len));
    const auto& regular = result->_tile_model;

    const int k_tile = input_index_by_name(regular, "K_TILE");
    const int v_tile = input_index_by_name(regular, "V_TILE");
    const int k_scale = input_index_by_name(regular, "K_SCALE_TILE");
    const int k_zp = input_index_by_name(regular, "K_ZP_TILE");
    const int v_scale = input_index_by_name(regular, "V_SCALE_TILE");
    ASSERT_GE(k_tile, 0);
    ASSERT_GE(v_tile, 0);
    ASSERT_GE(k_scale, 0);
    ASSERT_GE(k_zp, 0);
    ASSERT_GE(v_scale, 0);

    EXPECT_EQ(regular->inputs()[k_tile].get_shape()[2], short_past_len);
    EXPECT_EQ(regular->inputs()[v_tile].get_shape()[3], short_past_len);
    EXPECT_EQ(regular->inputs()[k_scale].get_shape(), (ov::Shape{BATCH, NUM_HEADS, short_past_len, 1}));
    EXPECT_EQ(regular->inputs()[k_zp].get_shape(), (ov::Shape{BATCH, NUM_HEADS, short_past_len, 1}));
    EXPECT_EQ(regular->inputs()[v_scale].get_shape(), (ov::Shape{BATCH, NUM_HEADS, 1, short_past_len}));
}

// One compressed and one plain past block in the same Concat: HFA would end up with no past blocks, so it
// must not be created at all and the function keeps the regular attention path.
TEST(HostFlashAttentionInt8KVTest, MixedCompressedAndPlainPastBlocksAreRejected) {
    for (bool compressed_first : {true, false}) {
        EXPECT_FALSE(
            ov::npuw::function::HostFlashAttention::from(build_sdpa_model_mixed_kv_blocks(compressed_first), false)
                .has_value())
            << "compressed_first=" << compressed_first;
    }
}

// The runtime cuts scale / zero-point tiles along the sequence dimension of the data, which only works for
// per-token parameters. A per-channel scale (sequence extent 1) must keep the regular attention path.
TEST(HostFlashAttentionInt8KVTest, PerChannelScaleIsRejected) {
    for (const bool key : {true, false}) {
        auto model = build_sdpa_model_int8_kv(true);
        const std::string scale_name =
            key ? "DynamicQuantize/0/past_key_values/key/scale" : "DynamicQuantize/0/past_key_values/value/scale";
        const ov::PartialShape per_channel =
            key ? ov::PartialShape{BATCH, NUM_HEADS, 1, HEAD_DIM} : ov::PartialShape{BATCH, NUM_HEADS, HEAD_DIM, 1};
        bool found = false;
        for (const auto& param : model->get_parameters()) {
            if (param->get_friendly_name() == scale_name) {
                param->set_partial_shape(per_channel);
                found = true;
            }
        }
        ASSERT_TRUE(found) << scale_name;
        model->validate_nodes_and_infer_types();
        EXPECT_FALSE(ov::npuw::function::HostFlashAttention::from(model, false).has_value()) << "key=" << key;
    }
}

namespace {
// initialize_mask_cache only reads the inputs of the tile models, so plain ov::Models stand in for the
// compiled ones.
struct FakeCompiledHFA {
    ov::npuw::compiled::HostFlashAttentionInfo _sdpa_attention_info;
    std::shared_ptr<ov::Model> _compiled_tile_model;
    std::shared_ptr<ov::Model> _compiled_final_tile_model;
    std::shared_ptr<ov::Model> _compiled_masked_tile_model;
    int64_t _past_tile_size = 0;
};

FakeCompiledHFA make_fake_compiled_hfa(const ov::npuw::function::HostFlashAttention& func) {
    ov::npuw::compiled::HostFlashAttention compiled(func);
    return {compiled._sdpa_attention_info,
            func._tile_model,
            func._final_tile_model,
            func._masked_tile_model,
            func._past_tile_size};
}

ov::npuw::runtime::host_flash_attention::HFARuntimeContext make_mask_cache(const FakeCompiledHFA& hfa) {
    ov::npuw::runtime::host_flash_attention::HFARuntimeContext ctx;
    ctx.initialize_mask_cache(hfa,
                              "CPU",
                              [](const ov::element::Type& type, const ov::Shape& shape, const std::string&) {
                                  return ov::get_tensor_impl(ov::Tensor(type, shape));
                              });
    EXPECT_NO_THROW(ctx.get_final_mask_tile_buffer());
    return ctx;
}

// Number of buffers initialize_mask_cache allocates for the regular tiles
size_t count_regular_mask_buffers(const FakeCompiledHFA& hfa) {
    return make_mask_cache(hfa).num_mask_tile_buffers();
}
}  // namespace

// With mask skipping the regular tile has no mask input, and the first dequantization input (K_SCALE_TILE)
// takes the index the mask has in the final tile. It must not be mistaken for a mask: only the final tile
// mask buffer is allocated.
TEST(HostFlashAttentionInt8KVTest, MaskSkippingAllocatesOnlyTheFinalMaskBuffer) {
    auto model = build_sdpa_model_int8_kv(true);
    annotate_mask_rt_info(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    auto func = ov::npuw::function::HostFlashAttention::from(model,
                                                             /*fused_flash_attention=*/true,
                                                             /*enable_mask_skipping=*/true);
    ASSERT_TRUE(func.has_value());
    const auto hfa = make_fake_compiled_hfa(*func);
    ASSERT_EQ(input_index_by_name(func->_tile_model, "MASK_TILE"), -1);
    ASSERT_EQ(input_index_by_name(func->_tile_model, "K_SCALE_TILE"),
              static_cast<int>(hfa._sdpa_attention_info._tile_input_indices.mask));
    EXPECT_EQ(count_regular_mask_buffers(hfa), 0u);
}

// The masked tile (the past tile holding the end of the history) is the regular tile with the mask input,
// inserted in front of the dequantization inputs: those are one index further, with the same type and shape.
TEST(HostFlashAttentionInt8KVTest, MaskedTileHasTheMaskInFrontOfTheDequantizationInputs) {
    auto model = build_sdpa_model_int8_kv(true);
    annotate_mask_rt_info(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    auto func = ov::npuw::function::HostFlashAttention::from(model,
                                                             /*fused_flash_attention=*/true,
                                                             /*enable_mask_skipping=*/true);
    ASSERT_TRUE(func.has_value());
    const auto& regular = func->_tile_model;
    const auto& masked = func->_masked_tile_model;
    ASSERT_TRUE(masked);
    ASSERT_EQ(masked->inputs().size(), regular->inputs().size() + 1);

    const auto hfa = make_fake_compiled_hfa(*func);
    const auto& tin = hfa._sdpa_attention_info._tile_input_indices;
    EXPECT_EQ(input_index_by_name(masked, "MASK_TILE"), static_cast<int>(tin.mask));
    for (size_t i = 0; i < tin.mask; ++i) {
        EXPECT_EQ(masked->inputs()[i].get_names(), regular->inputs()[i].get_names()) << "input " << i;
    }
    for (const char* name : {"K_SCALE_TILE", "K_ZP_TILE", "V_SCALE_TILE"}) {
        const int idx = input_index_by_name(regular, name);
        ASSERT_GE(idx, 0) << name;
        ASSERT_EQ(input_index_by_name(masked, name), idx + 1) << name;
        EXPECT_EQ(masked->inputs()[idx + 1].get_element_type(), regular->inputs()[idx].get_element_type()) << name;
        EXPECT_EQ(masked->inputs()[idx + 1].get_shape(), regular->inputs()[idx].get_shape()) << name;
    }
    EXPECT_EQ(get_input_dtype(masked, "K_TILE"), ov::element::i8);
    EXPECT_EQ(get_input_dtype(masked, "V_TILE"), ov::element::i8);

    // The masked tile gets its own mask buffer, the regular tiles none
    auto ctx = make_mask_cache(hfa);
    EXPECT_EQ(ctx.num_mask_tile_buffers(), 0u);
    EXPECT_NO_THROW(ctx.get_masked_mask_tile_buffer());
}

// Without mask skipping the regular tile keeps its mask, and one buffer per past tile is allocated.
TEST(HostFlashAttentionInt8KVTest, RegularMaskBuffersAreAllocatedWithoutMaskSkipping) {
    auto func = ov::npuw::function::HostFlashAttention::from(build_sdpa_model_int8_kv(true), false);
    ASSERT_TRUE(func.has_value());
    const auto hfa = make_fake_compiled_hfa(*func);
    ASSERT_GE(input_index_by_name(func->_tile_model, "MASK_TILE"), 0);
    EXPECT_EQ(count_regular_mask_buffers(hfa), (PAST_LEN + QUERY_SIZE + QUERY_SIZE - 1) / QUERY_SIZE);
}

// ---------------------------------------------------------------------------
// runtime::host_flash_attention::HistorySize
// ---------------------------------------------------------------------------

TEST(HostFlashAttentionHistorySizeTest, PrefillWithoutHistoryHasNoPast) {
    ov::npuw::runtime::host_flash_attention::HistorySize selector(1024);
    selector.prepare(0);
    EXPECT_EQ(selector.this_case(), ov::npuw::runtime::host_flash_attention::Selector::Case::PREFILL);
    EXPECT_EQ(selector.context_length(), 1024);
}

TEST(HostFlashAttentionHistorySizeTest, PrefillRoundsHistoryUpToWholeChunks) {
    ov::npuw::runtime::host_flash_attention::HistorySize selector(1024);
    selector.prepare(1024);
    EXPECT_EQ(selector.context_length(), 1024 + 1024);
    // A partly filled last chunk (e.g. LiteRT-LM's 1023-token first chunk) still needs its whole tile.
    selector.prepare(1023);
    EXPECT_EQ(selector.context_length(), 1024 + 1024);
    selector.prepare(2100);
    EXPECT_EQ(selector.context_length(), 3 * 1024 + 1024);
}

TEST(HostFlashAttentionHistorySizeTest, FollowsEveryPrepare) {
    ov::npuw::runtime::host_flash_attention::HistorySize selector(16);
    selector.prepare(48);
    EXPECT_EQ(selector.context_length(), 48 + 16);
    selector.prepare(0);  // a new conversation
    EXPECT_EQ(selector.context_length(), 16);
}

TEST(HostFlashAttentionHistorySizeFindTest, MatchesWhenHistoryIsSet) {
    auto rq = make_no_position_ids_request({make_history_state(0)});
    EXPECT_EQ(ov::npuw::runtime::host_flash_attention::PositionIDs::find(16, *rq), nullptr);
    auto selector = ov::npuw::runtime::host_flash_attention::HistorySize::find(16, *rq);
    ASSERT_NE(selector, nullptr);
    EXPECT_EQ(selector->this_case(), ov::npuw::runtime::host_flash_attention::Selector::Case::PREFILL);
}

// A host that never sets the history must get an error, not HFA silently running without the past.
TEST(HostFlashAttentionHistorySizeFindTest, RejectsUnsetHistory) {
    auto rq = make_no_position_ids_request({make_history_state(ov::npuw::HistorySizeState::kUnset)});
    EXPECT_EQ(ov::npuw::runtime::host_flash_attention::HistorySize::find(16, *rq), nullptr);
}

TEST(HostFlashAttentionHistorySizeFindTest, RejectsMissingHistoryState) {
    auto rq = make_no_position_ids_request({});
    EXPECT_EQ(ov::npuw::runtime::host_flash_attention::HistorySize::find(16, *rq), nullptr);
}

TEST(HostFlashAttentionHistorySizeTest, GenerateTakesHistoryAsIs) {
    ov::npuw::runtime::host_flash_attention::HistorySize selector(1);
    selector.prepare(37);
    EXPECT_EQ(selector.this_case(), ov::npuw::runtime::host_flash_attention::Selector::Case::GENERATE);
    EXPECT_EQ(selector.context_length(), 37 + 1);
}

TEST(HostFlashAttentionHistorySizeTest, PreservesExactHistory) {
    ov::npuw::runtime::host_flash_attention::HistorySize selector(16);
    for (const int64_t history : {19, 31, 32, 0}) {
        selector.prepare(history);
        EXPECT_EQ(selector.history_length(), history);
        EXPECT_EQ(selector.context_length(), 16 + ((history + 15) / 16) * 16);
    }
}

TEST(HostFlashAttentionPositionIdsFindTest, PreservesExactHistory) {
    auto rq = make_position_ids_request({1, 16});
    ov::Tensor ids(ov::element::i64, {1, 16});
    std::iota(ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size(), int64_t{19});
    rq->set_tensor(rq->get_inputs()[0], ov::get_tensor_impl(ids));
    auto selector = ov::npuw::runtime::host_flash_attention::PositionIDs::find(16, *rq);
    ASSERT_NE(selector, nullptr);
    selector->prepare(19);
    EXPECT_EQ(selector->history_length(), 19);
    EXPECT_EQ(selector->context_length(), 48);
}

TEST(HostFlashAttentionPositionIdsFindTest, PrefillZeroIdsWithoutHistoryHasNoPast) {
    auto rq = make_position_ids_request({1, QUERY_SIZE});
    ov::Tensor ids(ov::element::i64, {1, QUERY_SIZE});
    std::fill_n(ids.data<int64_t>(), ids.get_size(), int64_t{0});
    rq->set_tensor(rq->get_inputs()[0], ov::get_tensor_impl(ids));
    auto selector = ov::npuw::runtime::host_flash_attention::PositionIDs::find(QUERY_SIZE, *rq);
    ASSERT_NE(selector, nullptr);
    selector->prepare(0);
    EXPECT_EQ(selector->context_length(), QUERY_SIZE);
}

TEST(HostFlashAttentionPositionIdsFindTest, PrefillZeroIdsAfterResetHasNoStalePast) {
    auto rq = make_position_ids_request({1, QUERY_SIZE});
    ov::Tensor ids(ov::element::i64, {1, QUERY_SIZE});
    const int64_t history = 2 * QUERY_SIZE + 3;
    std::iota(ids.data<int64_t>(), ids.data<int64_t>() + ids.get_size(), history);
    rq->set_tensor(rq->get_inputs()[0], ov::get_tensor_impl(ids));
    auto selector = ov::npuw::runtime::host_flash_attention::PositionIDs::find(QUERY_SIZE, *rq);
    ASSERT_NE(selector, nullptr);
    selector->prepare(history);
    EXPECT_EQ(selector->context_length(), 4 * QUERY_SIZE);

    std::fill_n(ids.data<int64_t>(), ids.get_size(), int64_t{0});
    selector->prepare(0);
    EXPECT_EQ(selector->context_length(), QUERY_SIZE);
}

TEST(HostFlashAttentionPositionIdsFindTest, PrefillZeroIdsWithHistoryThrows) {
    auto rq = make_position_ids_request({1, QUERY_SIZE});
    ov::Tensor ids(ov::element::i64, {1, QUERY_SIZE});
    std::fill_n(ids.data<int64_t>(), ids.get_size(), int64_t{0});
    rq->set_tensor(rq->get_inputs()[0], ov::get_tensor_impl(ids));
    auto selector = ov::npuw::runtime::host_flash_attention::PositionIDs::find(QUERY_SIZE, *rq);
    ASSERT_NE(selector, nullptr);
    EXPECT_THROW(selector->prepare(19), ov::Exception);
}

TEST(HostFlashAttentionPositionIdsFindTest, GenerateZeroIdsWithoutHistoryStartsAtPositionZero) {
    auto rq = make_position_ids_request({1, 1});
    ov::Tensor ids(ov::element::i64, {1, 1});
    std::fill_n(ids.data<int64_t>(), ids.get_size(), int64_t{0});
    rq->set_tensor(rq->get_inputs()[0], ov::get_tensor_impl(ids));
    auto selector = ov::npuw::runtime::host_flash_attention::PositionIDs::find(1, *rq);
    ASSERT_NE(selector, nullptr);
    selector->prepare(0);
    EXPECT_EQ(selector->context_length(), 1);
}

namespace {

class HFACpuCompiledModel;

class HFACpuInferRequest final : public ov::ISyncInferRequest {
public:
    HFACpuInferRequest(const std::shared_ptr<const HFACpuCompiledModel>& model, ov::InferRequest request);
    void infer() override;
    void check_tensors() const override {}
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }

private:
    ov::InferRequest m_cpu;
};

class HFACpuCompiledModel final : public ov::ICompiledModel {
public:
    HFACpuCompiledModel(const std::shared_ptr<const ov::Model>& model,
                        const std::shared_ptr<const ov::IPlugin>& plugin,
                        ov::CompiledModel cpu,
                        size_t id)
        : ov::ICompiledModel(model, plugin),
          m_model(model),
          m_cpu(std::move(cpu)),
          m_id(id) {}
    void export_model(std::ostream& stream) const override {
        ov::npuw::s11n::write(stream, m_id);
        m_cpu.export_model(stream);
    }
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return m_model;
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string& name) const override {
        return m_cpu.get_property(name);
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        auto self = std::static_pointer_cast<const HFACpuCompiledModel>(shared_from_this());
        return std::make_shared<HFACpuInferRequest>(self, m_cpu.create_infer_request());
    }
    mutable std::atomic<size_t> infer_count{0};

    // The callback runs after every infer of the model, in the thread that executes it
    void set_on_infer(std::function<void()> callback) const {
        std::lock_guard<std::mutex> lock(m_on_infer_mutex);
        m_on_infer = std::move(callback);
    }
    void run_on_infer() const {
        std::function<void()> callback;
        {
            std::lock_guard<std::mutex> lock(m_on_infer_mutex);
            callback = m_on_infer;
        }
        if (callback) {
            callback();
        }
    }

private:
    mutable std::mutex m_on_infer_mutex;
    mutable std::function<void()> m_on_infer;
    std::shared_ptr<const ov::Model> m_model;
    mutable ov::CompiledModel m_cpu;
    size_t m_id;
};

HFACpuInferRequest::HFACpuInferRequest(const std::shared_ptr<const HFACpuCompiledModel>& model,
                                       ov::InferRequest request)
    : ov::ISyncInferRequest(model),
      m_cpu(std::move(request)) {
    for (const auto& port : model->inputs()) {
        set_tensor(port, ov::get_tensor_impl(ov::Tensor(port.get_element_type(), port.get_shape())));
    }
    for (const auto& port : model->outputs()) {
        set_tensor(port, ov::get_tensor_impl(ov::Tensor(port.get_element_type(), port.get_shape())));
    }
}

void HFACpuInferRequest::infer() {
    const auto model = std::static_pointer_cast<const HFACpuCompiledModel>(get_compiled_model());
    for (size_t i = 0; i < model->inputs().size(); ++i) {
        m_cpu.set_input_tensor(i, ov::make_tensor(get_tensor(model->inputs()[i])));
    }
    for (size_t i = 0; i < model->outputs().size(); ++i) {
        m_cpu.set_output_tensor(i, ov::make_tensor(get_tensor(model->outputs()[i])));
    }
    m_cpu.infer();
    ++model->infer_count;
    model->run_on_infer();
}

// int8_kv: int8 past key (asymmetric) and value (pre-transposed), dequantized in front of the KV Concat
// causal: the mask is annotated as causal, so the regular tiles may skip it
std::shared_ptr<ov::Model> build_hfa_runtime_model(size_t past_capacity = PAST_LEN,
                                                   bool transposed_v = false,
                                                   bool int8_kv = false,
                                                   bool causal = true) {
    auto sdpa = int8_kv        ? build_sdpa_model_int8_kv(true, false, true, QUERY_SIZE, past_capacity)
                : transposed_v ? build_sdpa_model_transposed_v(QUERY_SIZE, past_capacity)
                               : build_sdpa_model(QUERY_SIZE, past_capacity);
    auto attention = sdpa->get_results().back()->input_value(0);
    auto transpose =
        std::make_shared<ov::op::v1::Transpose>(attention,
                                                ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3}));
    auto reshape = std::make_shared<ov::op::v1::Reshape>(
        transpose,
        ov::op::v0::Constant::create(ov::element::i64, {3}, {BATCH, QUERY_SIZE, NUM_HEADS * HEAD_DIM}),
        false);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{reshape}, sdpa->get_parameters());
    if (causal) {
        annotate_mask_rt_info(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    }
    return model;
}

class HostFlashAttentionRuntimeTest : public ::testing::Test {
protected:
    void TearDown() override {
        if (!m_plan.empty()) {
            std::filesystem::remove(m_plan);
        }
    }

    void SetUp() override {
        m_cpu.add_extension(std::make_shared<ov::OpExtension<ov::intel_npu::op::FlashAttentionTile>>());
        m_plugin = std::make_shared<PosIdsNullPlugin>();
        m_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
        m_plugin->set_core(m_core);
        ON_CALL(*m_core, get_supported_property(testing::_, testing::_, testing::_))
            .WillByDefault([](const std::string&, const ov::AnyMap& props, bool) {
                return props;
            });
        auto property = [](const std::string& name) -> ov::Any {
            if (name == ov::available_devices.name()) {
                return std::vector<std::string>{};
            }
            if (name == ov::supported_properties.name() || name == ov::internal::supported_properties.name()) {
                return std::vector<ov::PropertyName>{};
            }
            if (name == ov::intel_npu::compiler_version.name()) {
                return int64_t{0};
            }
            if (name == ov::device::architecture.name()) {
                return std::string{};
            }
            return {};
        };
        ON_CALL(*m_core, get_property(testing::_, testing::_))
            .WillByDefault([property](const std::string&, const std::string& name) {
                return property(name);
            });
        ON_CALL(*m_core, get_property(testing::_, testing::_, testing::_))
            .WillByDefault([property](const std::string&, const std::string& name, const ov::AnyMap&) {
                return property(name);
            });
        ON_CALL(*m_core,
                compile_model(testing::Matcher<const std::shared_ptr<const ov::Model>&>(testing::_),
                              testing::Matcher<const std::string&>(testing::_),
                              testing::Matcher<const ov::AnyMap&>(testing::_)))
            .WillByDefault(
                [this](const std::shared_ptr<const ov::Model>& model, const std::string&, const ov::AnyMap&) {
                    return compile_cpu(model);
                });
        ON_CALL(*m_core,
                import_model(testing::Matcher<std::istream&>(testing::_),
                             testing::Matcher<const std::string&>(testing::_),
                             testing::Matcher<const ov::AnyMap&>(testing::_)))
            .WillByDefault([this](std::istream& stream, const std::string&, const ov::AnyMap&) {
                size_t id = 0;
                ov::npuw::s11n::read(stream, id);
                auto cpu =
                    m_cpu.import_model(stream, "CPU", {{ov::hint::inference_precision.name(), ov::element::f32}});
                return ov::SoPtr<ov::ICompiledModel>{
                    std::make_shared<HFACpuCompiledModel>(m_models.at(id), m_plugin, std::move(cpu), id)};
            });
    }

    ov::SoPtr<ov::ICompiledModel> compile_cpu(const std::shared_ptr<const ov::Model>& model) {
        const size_t id = m_models.size();
        m_models.push_back(model);
        auto cpu = m_cpu.compile_model(model, "CPU", {{ov::hint::inference_precision.name(), ov::element::f32}});
        return {std::make_shared<HFACpuCompiledModel>(model, m_plugin, std::move(cpu), id)};
    }

    // One attention group per model, folded into one function when `repeated_block` is not empty
    void write_plan(const std::vector<std::shared_ptr<ov::Model>>& models, const std::string& repeated_block) {
        if (!m_plan.empty()) {
            std::filesystem::remove(m_plan);
        }
        m_plan = std::filesystem::temp_directory_path() /
                 ("hfa_plan_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".xml");
        std::ofstream plan(m_plan);
        plan << "<ensemble gflops=\"1\"><partitioning>";
        std::vector<std::vector<std::shared_ptr<ov::Node>>> grouped_layers;
        for (const auto& model : models) {
            plan << "<group gflops=\"1\" tag=\"attn\"";
            if (!repeated_block.empty()) {
                plan << " repeated=\"" << repeated_block << "\"";
            }
            plan << ">";
            grouped_layers.emplace_back();
            for (const auto& node : model->get_ordered_ops()) {
                if (ov::is_type<ov::op::v0::Parameter>(node) || ov::is_type<ov::op::v0::Constant>(node) ||
                    ov::is_type<ov::op::v0::Result>(node)) {
                    continue;
                }
                grouped_layers.back().push_back(node);
                plan << "<layer name=\"" << node->get_friendly_name() << "\"/>";
                const auto inputs = node->input_values();
                if (std::any_of(inputs.begin(), inputs.end(), [](const auto& input) {
                        return ov::is_type<ov::op::v0::Parameter>(input.get_node());
                    })) {
                    plan << "<input name=\"" << node->get_friendly_name() << "\"/>";
                }
            }
            plan << "<output name=\"" << model->get_results()[0]->input_value(0).get_node()->get_friendly_name()
                 << "\"/></group>";
        }
        plan << "</partitioning>";
        if (!repeated_block.empty()) {
            plan << "<repeated><block id=\"" << repeated_block << "\">";
            for (size_t layer = 0; layer < grouped_layers.front().size(); ++layer) {
                plan << "<match>";
                for (const auto& layers : grouped_layers) {
                    OPENVINO_ASSERT(layers.size() == grouped_layers.front().size());
                    OPENVINO_ASSERT(layers[layer]->get_type_info() == grouped_layers.front()[layer]->get_type_info());
                    plan << "<layer name=\"" << layers[layer]->get_friendly_name() << "\"/>";
                }
                plan << "</match>";
            }
            plan << "</block></repeated>";
        }
        plan << "</ensemble>";
        OPENVINO_ASSERT(plan.good(), "Could not write the HFA partition plan");
    }

    // sparse_mask: a QSA-like layer, the mask is not causal (it is never skipped) and carries the name of the QSA state
    // that tells the runtime the layers do not share their masks
    // shared_mask: all the calls read one mask tensor (needs alternating_masks, three calls)
    std::shared_ptr<ov::npuw::CompiledModel> compile(bool fused,
                                                     bool short_tiles = false,
                                                     bool alternating_masks = false,
                                                     bool sparse_mask = false,
                                                     bool shared_mask = false,
                                                     bool host_mask = false) {
        std::vector<std::shared_ptr<ov::Model>> models;
        ov::ParameterVector parameters;
        ov::OutputVector outputs;
        for (size_t call = 0; call < (alternating_masks ? 3u : 2u); ++call) {
            auto model = build_hfa_runtime_model(PAST_LEN, !fused, m_int8_kv, !sparse_mask);
            if (sparse_mask) {
                model->get_parameters().back()->output(0).set_names({"mask.0.block_index_key"});
            }
            if (host_mask) {
                auto old_mask = model->get_parameters().back();
                auto row = ov::test::utils::make_param(ov::element::i64,
                                                       ov::Shape{1, PAST_LEN + QUERY_SIZE},
                                                       "attention_mask");
                auto mask =
                    ov::test::utils::make_param(ov::element::f32,
                                                ov::Shape{1, 1, QUERY_SIZE, PAST_LEN + QUERY_SIZE},
                                                ov::npuw::hfa_host_mask_input_name(ov::element::f32, QUERY_SIZE));
                for (const auto& node : model->get_ops()) {
                    if (node->get_friendly_name() == "add.0") {
                        node->input(1).replace_source_output(mask);
                        node->get_rt_info()[ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY] = true;
                    }
                }
                model->remove_parameter(old_mask);
                model->add_parameters({row, mask});
                model->validate_nodes_and_infer_types();
            }
            if (call != 0) {
                const auto suffix = "." + std::to_string(call);
                for (const auto& node : model->get_ops()) {
                    node->set_friendly_name(node->get_friendly_name() + suffix);
                }
                for (const auto& parameter : model->get_parameters()) {
                    parameter->output(0).set_names({parameter->output(0).get_any_name() + suffix});
                }
            }
            if (host_mask && call != 0) {
                const auto n = model->get_parameters().size();
                model->replace_parameter(n - 2, models.front()->get_parameters()[n - 2]);
                model->replace_parameter(n - 1, models.front()->get_parameters()[n - 1]);
            }
            if (shared_mask ? call != 0 : call == 2) {
                model->replace_parameter(model->get_parameters().size() - 1, models.front()->get_parameters().back());
            }
            for (const auto& parameter : model->get_parameters()) {
                if (std::find(parameters.begin(), parameters.end(), parameter) == parameters.end()) {
                    parameters.push_back(parameter);
                }
            }
            outputs.push_back(model->get_results()[0]->input_value(0));
            models.push_back(model);
        }
        m_reference_model = std::make_shared<ov::Model>(outputs, parameters);
        write_plan(models, alternating_masks ? "hfa" : "");
        auto compiled =
            std::make_shared<ov::npuw::CompiledModel>(m_reference_model->clone(),
                                                      m_plugin,
                                                      ov::AnyMap{{"NPU_USE_NPUW", "YES"},
                                                                 {"NPUW_DEVICES", "CPU"},
                                                                 {"NPUW_UNFOLD_IREQS", "NO"},
                                                                 {"NPUW_FOLD", "YES"},
                                                                 {"NPUW_FUNCALL_FOR_ALL", "YES"},
                                                                 {"NPUW_FALLBACK_EXEC", "NO"},
                                                                 {"NPUW_PLAN", m_plan.string()},
                                                                 {"NPUW_ONLINE_PIPELINE", "REP"},
                                                                 {"NPUW_ONLINE_ISOLATE", "ATTN"},
                                                                 {"NPUW_ONLINE_KEEP_BLOCKS", "1"},
                                                                 {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "1"},
                                                                 {"NPUW_ONLINE_KEEP_BLOCKS_TAGGED", "attn"},
                                                                 {"NPUW_ATTN", "HFA"},
                                                                 {"NPUW_ATTN_HFA_FUSED", fused ? "YES" : "NO"},
                                                                 {"NPUW_ATTN_HFA_HOST_MASK", host_mask ? "YES" : "NO"},
                                                                 {"NPUW_ATTN_HFA_MASK_SKIPPING", "YES"}});
        m_hfa = nullptr;
        for (size_t idx = 0; idx < compiled->m_compiled_submodels.size(); ++idx) {
            auto& desc = compiled->m_compiled_submodels[idx];
            if (desc.replaced_by.value_or(idx) != idx) {
                continue;
            }
            if (auto* hfa = ov::npuw::attn::get_compiled_hfa(desc.pipeline.context)) {
                m_hfa = hfa;
                if (short_tiles) {
                    auto short_hfa = ov::npuw::function::HostFlashAttention::from(
                        build_hfa_runtime_model(QUERY_SIZE / 2, !fused, m_int8_kv),
                        fused,
                        true);
                    OPENVINO_ASSERT(short_hfa.has_value());
                    hfa->_past_tile_size = short_hfa->_past_tile_size;
                    hfa->set_compiled_tile_model(compile_cpu(short_hfa->_tile_model));
                    if (short_hfa->_masked_tile_model) {
                        hfa->set_compiled_masked_tile_model(compile_cpu(short_hfa->_masked_tile_model));
                    }
                }
            }
        }
        OPENVINO_ASSERT(m_hfa != nullptr, "Runtime fixture must contain an HFA function");
        return compiled;
    }

    // The folded PYRAMID attention of QSA-like layers: they read one mask tensor, the position ids select the tier
    std::shared_ptr<ov::npuw::CompiledModel> compile_pyramid(size_t calls) {
        std::vector<std::shared_ptr<ov::Model>> models;
        ov::ParameterVector parameters;
        ov::OutputVector outputs;
        for (size_t call = 0; call < calls; ++call) {
            auto sdpa = build_sdpa_model(QUERY_SIZE, PAST_LEN);
            auto model = std::make_shared<ov::Model>(ov::OutputVector{sdpa->get_results().back()->input_value(0)},
                                                     sdpa->get_parameters());
            model->get_parameters().back()->output(0).set_names({"mask.0.block_index_key"});
            if (call != 0) {
                const auto suffix = "." + std::to_string(call);
                for (const auto& node : model->get_ops()) {
                    node->set_friendly_name(node->get_friendly_name() + suffix);
                }
                for (const auto& parameter : model->get_parameters()) {
                    parameter->output(0).set_names({parameter->output(0).get_any_name() + suffix});
                }
                model->replace_parameter(model->get_parameters().size() - 1, models.front()->get_parameters().back());
            }
            for (const auto& parameter : model->get_parameters()) {
                if (std::find(parameters.begin(), parameters.end(), parameter) == parameters.end()) {
                    parameters.push_back(parameter);
                }
            }
            outputs.push_back(model->get_results()[0]->input_value(0));
            models.push_back(model);
        }
        auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, QUERY_SIZE});
        position_ids->set_friendly_name("position_ids");
        position_ids->output(0).set_names({"position_ids"});
        parameters.push_back(position_ids);

        m_reference_model = std::make_shared<ov::Model>(outputs, parameters);
        write_plan(models, "pyramid");
        auto compiled = std::make_shared<ov::npuw::CompiledModel>(m_reference_model->clone(),
                                                                  m_plugin,
                                                                  ov::AnyMap{{"NPU_USE_NPUW", "YES"},
                                                                             {"NPUW_DEVICES", "CPU"},
                                                                             {"NPUW_UNFOLD_IREQS", "NO"},
                                                                             {"NPUW_FOLD", "YES"},
                                                                             {"NPUW_FUNCALL_FOR_ALL", "YES"},
                                                                             {"NPUW_FALLBACK_EXEC", "NO"},
                                                                             {"NPUW_PLAN", m_plan.string()},
                                                                             {"NPUW_ONLINE_PIPELINE", "REP"},
                                                                             {"NPUW_ONLINE_ISOLATE", "ATTN"},
                                                                             {"NPUW_ONLINE_KEEP_BLOCKS", "1"},
                                                                             {"NPUW_ONLINE_KEEP_BLOCK_SIZE", "1"},
                                                                             {"NPUW_ONLINE_KEEP_BLOCKS_TAGGED", "attn"},
                                                                             {"NPUW_ATTN", "PYRAMID"},
                                                                             {"NPUW_ATTN_DYN", "YES"}});
        m_pyramid = nullptr;
        for (size_t idx = 0; idx < compiled->m_compiled_submodels.size(); ++idx) {
            auto& desc = compiled->m_compiled_submodels[idx];
            if (desc.replaced_by.value_or(idx) != idx) {
                continue;
            }
            if (auto* pyramid = ov::npuw::attn::get_compiled_pyramid(desc.pipeline.context)) {
                m_pyramid = pyramid;
            }
        }
        OPENVINO_ASSERT(m_pyramid != nullptr, "Runtime fixture must contain a PYRAMID function");
        return compiled;
    }

    // The layers read one mask tensor that the host rewrites in place between them: the layer c hides the past
    // columns [4c, 4c + 4) of the history.
    void check_pyramid(const std::shared_ptr<ov::npuw::CompiledModel>& compiled, int64_t history) {
        ASSERT_NE(m_pyramid, nullptr);
        auto request = compiled->create_infer_request();
        for (const auto& state : request->query_state()) {
            if (state->get_name() == ov::npuw::HistorySizeState::name) {
                ov::Tensor tensor(ov::element::i64, {1});
                tensor.data<int64_t>()[0] = history;
                state->set_state(ov::get_tensor_impl(tensor));
            }
        }
        auto reference =
            m_cpu.compile_model(m_reference_model, "CPU", {{ov::hint::inference_precision.name(), ov::element::f32}})
                .create_infer_request();

        ov::Tensor mask(ov::element::f32, {BATCH, 1, QUERY_SIZE, PAST_LEN + QUERY_SIZE});
        const auto fill_mask = [&](size_t layer) {
            auto* data = mask.data<float>();
            for (size_t q = 0; q < QUERY_SIZE; ++q) {
                for (size_t k = 0; k < PAST_LEN + QUERY_SIZE; ++k) {
                    const bool visible =
                        (k < static_cast<size_t>(history) && k / 4 != layer) || (k >= PAST_LEN && k <= PAST_LEN + q);
                    data[q * (PAST_LEN + QUERY_SIZE) + k] = visible ? 0.0f : -std::numeric_limits<float>::infinity();
                }
            }
        };
        fill_mask(0);

        for (const auto& port : compiled->inputs()) {
            const auto name = port.get_any_name();
            ov::Tensor tensor(port.get_element_type(), port.get_shape());
            if (name == "position_ids") {
                for (size_t i = 0; i < QUERY_SIZE; ++i) {
                    tensor.data<int64_t>()[i] = history + static_cast<int64_t>(i);
                }
            } else if (name.find("mask.0") != std::string::npos) {
                tensor = mask;
            } else {
                const size_t layer = name.back() == '2' ? 2 : name.back() == '1' ? 1 : 0;
                for (size_t i = 0; i < tensor.get_size(); ++i) {
                    tensor.data<float>()[i] = static_cast<float>(1 + i % 7 + 3 * layer) / 32.0f;
                }
            }
            request->set_tensor(port, ov::get_tensor_impl(tensor));
            reference.set_tensor(name, tensor);
        }

        const size_t layers = compiled->outputs().size();
        size_t finished_layers = 0;
        for (const auto& tier : m_pyramid->_compiled_models) {
            std::static_pointer_cast<HFACpuCompiledModel>(tier._ptr)->set_on_infer([&] {
                if (++finished_layers < layers) {
                    fill_mask(finished_layers);
                }
            });
        }
        bool inferred = true;
        try {
            request->infer();
        } catch (const std::exception& e) {
            inferred = false;
            ADD_FAILURE() << e.what();
        }
        for (const auto& tier : m_pyramid->_compiled_models) {
            std::static_pointer_cast<HFACpuCompiledModel>(tier._ptr)->set_on_infer(nullptr);
        }
        ASSERT_TRUE(inferred);
        ASSERT_EQ(finished_layers, layers);

        for (size_t layer = 0; layer < layers; ++layer) {
            fill_mask(layer);
            ASSERT_NO_THROW(reference.infer());
            auto actual = request->get_tensor(compiled->outputs()[layer]);
            auto expected = reference.get_output_tensor(layer);
            ASSERT_EQ(actual->get_shape(), expected.get_shape());
            for (size_t i = 0; i < expected.get_size(); ++i) {
                ASSERT_NEAR(actual->data<float>()[i], expected.data<float>()[i], 1e-4f)
                    << "layer " << layer << " element " << i;
            }
        }
    }

    // sparse_mask: the past tile `call` of the call's mask is hidden from every query with -inf
    // rewrite_mask: the calls share one mask that the host rewrites in place between them: the call c hides the past
    // tile c, as QSA layers select other blocks
    void check(const std::shared_ptr<ov::npuw::CompiledModel>& compiled,
               int64_t history,
               const ov::SoPtr<ov::IAsyncInferRequest>& existing_request = {},
               bool alternating_masks = false,
               bool sparse_mask = false,
               bool rewrite_mask = false) {
        ASSERT_NE(m_hfa, nullptr);
        auto request = existing_request ? existing_request : compiled->create_infer_request();
        bool history_set = false;
        for (const auto& state : request->query_state()) {
            if (state->get_name() == ov::npuw::HistorySizeState::name) {
                ov::Tensor tensor(ov::element::i64, {1});
                tensor.data<int64_t>()[0] = history;
                state->set_state(ov::get_tensor_impl(tensor));
                history_set = true;
            }
        }
        ASSERT_TRUE(history_set);
        auto reference =
            m_cpu.compile_model(m_reference_model, "CPU", {{ov::hint::inference_precision.name(), ov::element::f32}})
                .create_infer_request();
        ov::Tensor shared_mask_tensor;
        const auto fill_hidden_tile_mask = [](ov::Tensor& mask, size_t hidden_tile) {
            auto* data = mask.data<float>();
            for (size_t q = 0; q < QUERY_SIZE; ++q) {
                for (size_t k = 0; k < PAST_LEN + QUERY_SIZE; ++k) {
                    const bool visible =
                        (k < PAST_LEN && k / QUERY_SIZE != hidden_tile) || (k >= PAST_LEN && k <= PAST_LEN + q);
                    data[q * (PAST_LEN + QUERY_SIZE) + k] = visible ? 0.0f : -std::numeric_limits<float>::infinity();
                }
            }
        };
        for (const auto& port : compiled->inputs()) {
            ov::Tensor tensor(port.get_element_type(), port.get_shape());
            const auto name = port.get_any_name();
            if (name.find("DynamicQuantize") != std::string::npos || port.get_element_type() == ov::element::i8) {
                fill_int8_kv_input(tensor, name, history);
                request->set_tensor(port, ov::get_tensor_impl(tensor));
                reference.set_tensor(name, tensor);
                continue;
            }
            auto* data = tensor.data<float>();
            const size_t call = alternating_masks ? (name.back() == '2' ? 2 : name.back() == '1' ? 1 : 0) : 0;
            for (size_t i = 0; i < tensor.get_size(); ++i) {
                data[i] = static_cast<float>(1 + i % 7 + 3 * call) / 32.0f;
            }
            if (name.find("past_key_values") != std::string::npos) {
                const bool transposed_value =
                    name.find(".value") != std::string::npos && m_hfa->_sdpa_attention_info._v_seq_dim == 3;
                for (size_t i = 0; i < tensor.get_size(); ++i) {
                    const size_t slot = (i / (transposed_value ? 1 : HEAD_DIM)) % PAST_LEN;
                    if (static_cast<int64_t>(slot) >= history) {
                        data[i] = name.find(".key") != std::string::npos ? 16.0f : 128.0f;
                    } else if (alternating_masks && slot == 1 && name.find(".value") != std::string::npos) {
                        data[i] += 2.0f + static_cast<float>(call);
                    }
                }
            } else if (rewrite_mask && name.find("mask.0") != std::string::npos) {
                fill_hidden_tile_mask(tensor, 0);
                shared_mask_tensor = tensor;
            } else if (name.find("mask.0") != std::string::npos) {
                const bool second_call_mask = alternating_masks && name.back() == '1';
                const bool excludes_slot_one = !sparse_mask && second_call_mask;
                const size_t hidden_tile = second_call_mask ? 1 : 0;
                const float masked =
                    sparse_mask ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::lowest();
                for (size_t q = 0; q < QUERY_SIZE; ++q) {
                    for (size_t k = 0; k < PAST_LEN + QUERY_SIZE; ++k) {
                        const bool hidden = sparse_mask && k < PAST_LEN && k / QUERY_SIZE == hidden_tile;
                        data[q * (PAST_LEN + QUERY_SIZE) + k] =
                            (!hidden && ((k < static_cast<size_t>(history) && !(excludes_slot_one && k == 1)) ||
                                         (k >= PAST_LEN && k <= PAST_LEN + q)))
                                ? 0.0f
                                : masked;
                    }
                }
            }
            request->set_tensor(port, ov::get_tensor_impl(tensor));
            reference.set_tensor(name, tensor);
        }
        const auto expect_output = [&](size_t output) {
            auto actual = request->get_tensor(compiled->outputs()[output]);
            auto expected = reference.get_output_tensor(output);
            ASSERT_EQ(actual->get_shape(), expected.get_shape());
            for (size_t i = 0; i < expected.get_size(); ++i) {
                ASSERT_NEAR(actual->data<float>()[i], expected.data<float>()[i], 1e-4f)
                    << "output " << output << " element " << i;
            }
        };
        if (rewrite_mask) {
            ASSERT_TRUE(shared_mask_tensor);
            const size_t calls = compiled->outputs().size();
            auto final_tile = std::static_pointer_cast<HFACpuCompiledModel>(m_hfa->_compiled_final_tile_model._ptr);
            size_t finished_calls = 0;
            final_tile->set_on_infer([&] {
                if (++finished_calls < calls) {
                    fill_hidden_tile_mask(shared_mask_tensor, finished_calls);
                }
            });
            bool inferred = true;
            try {
                request->infer();
            } catch (const std::exception& e) {
                inferred = false;
                ADD_FAILURE() << e.what();
            }
            final_tile->set_on_infer(nullptr);
            ASSERT_TRUE(inferred);
            for (size_t call = 0; call < calls; ++call) {
                fill_hidden_tile_mask(shared_mask_tensor, call);
                ASSERT_NO_THROW(reference.infer());
                expect_output(call);
            }
            return;
        }
        ASSERT_NO_THROW(request->infer());
        ASSERT_NO_THROW(reference.infer());
        for (size_t output = 0; output < compiled->outputs().size(); ++output) {
            expect_output(output);
        }
    }

    // int8 KV inputs: the int8 past key / value, their scales [.., seq, 1] / [.., 1, seq] and the key zero
    // points. The slots past the history get values far off the others, so reading them shows in the result.
    void fill_int8_kv_input(ov::Tensor& tensor, const std::string& name, int64_t history) {
        const auto slot_of = [&](size_t i) {
            const bool seq_last =
                name.find("DynamicQuantize") != std::string::npos || name.find(".value") != std::string::npos;
            return (seq_last ? i : i / HEAD_DIM) % PAST_LEN;
        };
        if (tensor.get_element_type() == ov::element::f32) {  // scale
            auto* data = tensor.data<float>();
            for (size_t i = 0; i < tensor.get_size(); ++i) {
                data[i] = static_cast<float>(1 + i % 5) / 64.0f;
            }
            return;
        }
        ASSERT_EQ(tensor.get_element_type(), ov::element::i8) << name;
        auto* data = tensor.data<int8_t>();
        const bool zero_point = name.find("/zp") != std::string::npos;
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            if (zero_point) {
                data[i] = static_cast<int8_t>(static_cast<int>(i % 3) - 1);
            } else if (static_cast<int64_t>(slot_of(i)) >= history) {
                data[i] = 127;
            } else {
                data[i] = static_cast<int8_t>(static_cast<int>(i % 13) - 6);
            }
        }
    }

    size_t count(const ov::SoPtr<ov::ICompiledModel>& model) {
        return model ? std::static_pointer_cast<HFACpuCompiledModel>(model._ptr)->infer_count.load() : 0;
    }

    ov::Tensor catalogue_mask(int64_t history, size_t padding, int64_t window = 0) {
        using namespace ov;
        namespace catalogue = ov::test::npuw::host_mask_catalogue;
        constexpr size_t context = PAST_LEN + QUERY_SIZE;
        auto row = ov::test::utils::make_param(element::i64, Shape{1, context}, "row");
        auto past = ov::test::utils::make_param(element::f32, Shape{1, NUM_HEADS, PAST_LEN, HEAD_DIM}, "past");
        auto seq = ov::test::utils::make_param(element::i64, Shape{1, QUERY_SIZE}, "seq");
        auto positions = ov::test::utils::make_param(element::i64, Shape{1, QUERY_SIZE}, "positions");
        auto mask = catalogue::make_mask(window ? catalogue::Family::F2 : catalogue::Family::F1,
                                         row,
                                         past,
                                         seq,
                                         positions,
                                         window);
        auto model = std::make_shared<Model>(OutputVector{mask.root}, ParameterVector{row, past, seq, positions});
        auto request =
            m_cpu.compile_model(model, "CPU", {ov::hint::inference_precision(element::f32)}).create_infer_request();
        Tensor row_tensor(element::i64, {1, context});
        std::fill_n(row_tensor.data<int64_t>(), context, int64_t{0});
        std::fill_n(row_tensor.data<int64_t>(), std::min(static_cast<size_t>(history), PAST_LEN), int64_t{1});
        std::fill_n(row_tensor.data<int64_t>() + PAST_LEN + padding, QUERY_SIZE - padding, int64_t{1});
        request.set_tensor("row", row_tensor);
        Tensor ids(element::i64, {1, QUERY_SIZE});
        std::iota(ids.data<int64_t>(), ids.data<int64_t>() + QUERY_SIZE, history);
        request.set_tensor("positions", ids);
        request.infer();
        return request.get_output_tensor();
    }

    void bind_host_comparison_inputs(const std::shared_ptr<ov::npuw::CompiledModel>& compiled,
                                     const ov::SoPtr<ov::IAsyncInferRequest>& request,
                                     int64_t history,
                                     size_t padding,
                                     const ov::Tensor& graph_mask) {
        bool history_set = false;
        ov::SoPtr<ov::IVariableState> history_state;
        for (const auto& state : request->query_state()) {
            if (state->get_name() == ov::npuw::HistorySizeState::name) {
                ov::Tensor tensor(ov::element::i64, {1});
                tensor.data<int64_t>()[0] = history;
                state->set_state(ov::get_tensor_impl(tensor));
                history_set = true;
                history_state = state;
            }
        }
        ASSERT_TRUE(history_set);
        for (const auto& port : compiled->inputs()) {
            if (port.get_any_name().find(ov::npuw::NPUW_HFA_HOST_MASK_INPUT) == 0) {
                continue;
            }
            const auto name = port.get_any_name();
            ov::Tensor tensor = name.find("attention_mask") == 0
                                    ? ov::make_tensor(request->get_tensor(port))
                                    : ov::Tensor(port.get_element_type(), port.get_shape());
            if (name.find("DynamicQuantize") != std::string::npos || port.get_element_type() == ov::element::i8) {
                fill_int8_kv_input(tensor, name, history);
            } else if (name.find("mask.0") != std::string::npos || name.find("attention_mask") == 0) {
                if (port.get_element_type() == ov::element::i64) {
                    std::fill_n(tensor.data<int64_t>(), tensor.get_size(), int64_t{0});
                    std::fill_n(tensor.data<int64_t>(), std::min(static_cast<size_t>(history), PAST_LEN), int64_t{1});
                    std::fill_n(tensor.data<int64_t>() + PAST_LEN + padding, QUERY_SIZE - padding, int64_t{1});
                } else {
                    std::copy_n(graph_mask.data<const float>(), tensor.get_size(), tensor.data<float>());
                }
            } else {
                auto* data = tensor.data<float>();
                for (size_t i = 0; i < tensor.get_size(); ++i)
                    data[i] = static_cast<float>(1 + i % 7) / 32.0f;
                if (name.find("past_key_values") != std::string::npos) {
                    const bool transposed_value =
                        name.find(".value") != std::string::npos && port.get_shape()[2] == HEAD_DIM;
                    for (size_t i = 0; i < tensor.get_size(); ++i) {
                        const size_t slot = (i / (transposed_value ? 1 : HEAD_DIM)) % PAST_LEN;
                        if (static_cast<int64_t>(slot) >= history)
                            data[i] = name.find(".key") != std::string::npos ? 16.0f : 128.0f;
                    }
                }
            }
            request->set_tensor(port, ov::get_tensor_impl(tensor));
        }
        for (const auto& port : compiled->inputs()) {
            const auto name = port.get_any_name();
            if (name.find(ov::npuw::NPUW_HFA_HOST_MASK_INPUT) != 0 ||
                dynamic_cast<ov::npuw::runtime::host_flash_attention::HostCausalMaskTensor*>(
                    request->get_tensor(port)._ptr.get())) {
                continue;
            }
            const auto row_name =
                std::string("attention_mask") +
                name.substr(ov::npuw::hfa_host_mask_input_name(port.get_element_type(), port.get_shape()[2]).size());
            const auto row_port = ov::npuw::util::find_port_by_name(compiled->inputs(), row_name);
            ASSERT_TRUE(row_port.has_value());
            const auto row_tensor = request->get_tensor(*row_port);
            request->set_tensor(port,
                                {std::make_shared<ov::npuw::runtime::host_flash_attention::HostCausalMaskTensor>(
                                     port.get_element_type(),
                                     port.get_shape(),
                                     QUERY_SIZE,
                                     [row_tensor]() {
                                         return row_tensor;
                                     },
                                     [history_state]() {
                                         return std::max<int64_t>(history_state->get_state()->data<int64_t>()[0], 0);
                                     }),
                                 {}});
        }
    }

    void compare_host_requests(const std::shared_ptr<ov::npuw::CompiledModel>& on,
                               const ov::SoPtr<ov::IAsyncInferRequest>& on_request,
                               const std::shared_ptr<ov::npuw::CompiledModel>& off,
                               const ov::SoPtr<ov::IAsyncInferRequest>& off_request,
                               int64_t history,
                               size_t padding = 0,
                               int64_t window = 0) {
        const auto mask = catalogue_mask(history, padding, window);
        bind_host_comparison_inputs(on, on_request, history, padding, mask);
        bind_host_comparison_inputs(off, off_request, history, padding, mask);
        ASSERT_NO_THROW(off_request->infer());
        ASSERT_NO_THROW(on_request->infer());
        ASSERT_EQ(on->outputs().size(), off->outputs().size());
        for (size_t output = 0; output < on->outputs().size(); ++output) {
            const auto actual = on_request->get_tensor(on->outputs()[output]);
            const auto expected = off_request->get_tensor(off->outputs()[output]);
            ASSERT_EQ(actual->get_shape(), expected->get_shape());
            for (size_t i = 0; i < actual->get_size(); ++i) {
                ASSERT_TRUE(std::isfinite(actual->data<float>()[i]));
                ASSERT_NEAR(actual->data<float>()[i], expected->data<float>()[i], 1e-4f)
                    << "history=" << history << " padding=" << padding << " output=" << output << " element=" << i;
            }
        }
    }

    ov::npuw::compiled::HostFlashAttention* select_hfa(const std::shared_ptr<ov::npuw::CompiledModel>& model) {
        for (auto& desc : model->m_compiled_submodels)
            if (auto* hfa = ov::npuw::attn::get_compiled_hfa(desc.pipeline.context))
                return hfa;
        return nullptr;
    }

    ov::Core m_cpu;
    std::shared_ptr<PosIdsNullPlugin> m_plugin;
    std::shared_ptr<testing::NiceMock<ov::MockICore>> m_core;
    std::vector<std::shared_ptr<const ov::Model>> m_models;
    std::shared_ptr<ov::Model> m_reference_model;
    std::filesystem::path m_plan;
    ov::npuw::compiled::HostFlashAttention* m_hfa = nullptr;
    bool m_int8_kv = false;
    ov::npuw::compiled::PyramidAttention* m_pyramid = nullptr;
};

class HFAHostMaskLLMCompiledModel final : public ov::npuw::LLMCompiledModel {
public:
    using ov::npuw::LLMCompiledModel::LLMCompiledModel;

    const std::shared_ptr<ov::npuw::ICompiledModel_v0>& prefill() const {
        return m_prefill_compiled;
    }

    static const std::shared_ptr<ov::npuw::ICompiledModel_v0>& prefill(const ov::npuw::LLMCompiledModel& model) {
        return model.*(&HFAHostMaskLLMCompiledModel::m_prefill_compiled);
    }

    static size_t chunk_length(const ov::npuw::LLMCompiledModel& model) {
        return model.*(&HFAHostMaskLLMCompiledModel::m_prefill_chunk_size);
    }
};

class HFAHostMaskBindingTest : public HostFlashAttentionRuntimeTest {
protected:
    static constexpr size_t chunk_size = 16;

    void SetUp() override {
        HostFlashAttentionRuntimeTest::SetUp();
        auto config = ov::test::npuw::make_test_model_config();
        config.num_layers = 6;
        config.num_kv_heads = 2;
        config.force_gqa_broadcast = true;
        auto model = ov::test::npuw::build_llm_test_model(config);
        const auto row = model->input("attention_mask");
        const auto sequence = model->input("input_ids");
        const auto positions = model->input("position_ids");
        ov::Output<ov::Node> mask;
        size_t attention_count = 0;
        for (const auto& node : model->get_ordered_ops()) {
            auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node);
            if (!sdpa) {
                continue;
            }
            if (!mask.get_node()) {
                auto key = sdpa->get_input_node_shared_ptr(1);
                while (!ov::is_type<ov::op::v0::Concat>(key)) {
                    key = key->get_input_node_shared_ptr(0);
                }
                mask = ov::test::npuw::host_mask_catalogue::make_mask(ov::test::npuw::host_mask_catalogue::Family::F1,
                                                                      row,
                                                                      key->input_value(0),
                                                                      sequence,
                                                                      positions)
                           .root;
            }
            sdpa->input(3).replace_source_output(mask);
            ++attention_count;
        }
        ASSERT_EQ(attention_count, config.num_layers);
        model->validate_nodes_and_infer_types();
        m_source_model = model;
        m_on = compile_llm(true);
        m_off = compile_llm(false);
        ASSERT_NO_FATAL_FAILURE(check_chunk_length(*m_on));
        ASSERT_NO_FATAL_FAILURE(check_chunk_length(*m_off));
        const auto host_name = ov::npuw::hfa_host_mask_input_name(ov::element::f32, chunk_size);
        ASSERT_TRUE(ov::npuw::util::find_port_by_name(m_on->prefill()->inputs(), host_name).has_value());
        ASSERT_FALSE(ov::npuw::util::find_port_by_name(m_off->prefill()->inputs(), host_name).has_value());
        ASSERT_TRUE(m_on->get_property("NPUW_LLM_ENABLE_CONTINUOUS_PREFILL").as<bool>());
        ASSERT_TRUE(m_off->get_property("NPUW_LLM_ENABLE_CONTINUOUS_PREFILL").as<bool>());
        m_on_request = m_on->create_infer_request();
        m_off_request = m_off->create_infer_request();
    }

    std::shared_ptr<HFAHostMaskLLMCompiledModel> compile_llm(bool host_mask, const ov::AnyMap& additional_props = {}) {
        ov::AnyMap props{{"NPUW_LLM", "YES"},
                         {"NPUW_DEVICES", "CPU"},
                         {"NPUW_LLM_MAX_PROMPT_LEN", "128"},
                         {"NPUW_LLM_MIN_RESPONSE_LEN", "64"},
                         {"NPUW_LLM_PREFILL_HINT", "DYNAMIC"},
                         {"NPUW_LLM_PREFILL_CHUNK_SIZE", std::to_string(chunk_size)},
                         {"NPUW_LLM_PREFILL_ATTENTION_HINT", "HFA"},
                         {"NPUW_ATTN_HFA_FUSED", "NO"},
                         {"NPUW_ATTN_HFA_HOST_MASK", host_mask ? "YES" : "NO"},
                         {"NPUW_FALLBACK_EXEC", "NO"}};
        props.insert(additional_props.begin(), additional_props.end());
        return std::make_shared<HFAHostMaskLLMCompiledModel>(m_source_model->clone(), m_plugin, props);
    }

    void check_chunk_length(const ov::npuw::LLMCompiledModel& model) {
        const auto length = HFAHostMaskLLMCompiledModel::chunk_length(model);
        ASSERT_EQ(length, chunk_size);
        const auto& prefill = HFAHostMaskLLMCompiledModel::prefill(model);
        const auto token_port = ov::npuw::util::find_port_by_name(prefill->inputs(), "input_ids");
        ASSERT_TRUE(token_port.has_value());
        ASSERT_EQ(token_port->get_shape()[1], length);
        const auto compiled = std::dynamic_pointer_cast<ov::npuw::CompiledModel>(prefill);
        ASSERT_NE(compiled, nullptr);
        size_t hfa_count = 0;
        for (const auto& desc : compiled->m_compiled_submodels)
            if (const auto* hfa = ov::npuw::attn::get_compiled_hfa(desc.pipeline.context)) {
                EXPECT_EQ(hfa->_sdpa_attention_info._query_size, length);
                EXPECT_EQ(hfa->_final_tile_size, length);
                ++hfa_count;
            }
        EXPECT_GT(hfa_count, 0u);
    }

    // `hidden`: absolute token positions with a zero in attention_mask
    void compare(size_t tokens, size_t history = 0, int64_t seed = 1, const std::vector<size_t>& hidden = {}) {
        compare(m_on_request, m_off_request, tokens, history, seed, hidden);
    }

    void compare(const ov::SoPtr<ov::IAsyncInferRequest>& on_request,
                 const ov::SoPtr<ov::IAsyncInferRequest>& off_request,
                 size_t tokens,
                 size_t history = 0,
                 int64_t seed = 1,
                 const std::vector<size_t>& hidden = {}) {
        ov::Tensor ids(ov::element::i64, {1, tokens});
        ov::Tensor mask(ov::element::i64, {1, history + tokens});
        ov::Tensor positions(ov::element::i64, {1, tokens});
        for (size_t i = 0; i < tokens; ++i) {
            ids.data<int64_t>()[i] = seed + static_cast<int64_t>((history + i) % 17);
        }
        std::fill_n(mask.data<int64_t>(), mask.get_size(), int64_t{1});
        for (const auto position : hidden) {
            mask.data<int64_t>()[position] = 0;
        }
        std::iota(positions.data<int64_t>(), positions.data<int64_t>() + tokens, history);
        for (const auto& request : {on_request, off_request}) {
            const auto& inputs = request->get_inputs();
            request->set_tensor(ov::npuw::util::find_port_by_name(inputs, "input_ids").value(),
                                ov::get_tensor_impl(ids));
            request->set_tensor(ov::npuw::util::find_port_by_name(inputs, "attention_mask").value(),
                                ov::get_tensor_impl(mask));
            request->set_tensor(ov::npuw::util::find_port_by_name(inputs, "position_ids").value(),
                                ov::get_tensor_impl(positions));
        }
        ASSERT_NO_THROW(off_request->infer());
        ASSERT_NO_THROW(on_request->infer());
        const auto& on_outputs = on_request->get_outputs();
        const auto& off_outputs = off_request->get_outputs();
        ASSERT_EQ(on_outputs.size(), off_outputs.size());
        for (size_t output = 0; output < on_outputs.size(); ++output) {
            const auto actual = on_request->get_tensor(on_outputs[output]);
            const auto expected = off_request->get_tensor(off_outputs[output]);
            ASSERT_EQ(actual->get_shape(), expected->get_shape());
            ASSERT_EQ(actual->get_element_type(), ov::element::f32);
            ASSERT_GT(actual->get_size(), 0u);
            for (size_t i = 0; i < actual->get_size(); ++i) {
                ASSERT_TRUE(std::isfinite(actual->data<float>()[i]));
                ASSERT_NEAR(actual->data<float>()[i], expected->data<float>()[i], 1e-4f)
                    << "history=" << history << " tokens=" << tokens << " output=" << output << " element=" << i;
            }
        }
    }

    void reset() {
        for (const auto& request : {m_on_request, m_off_request}) {
            for (const auto& state : request->query_state()) {
                state->reset();
            }
        }
    }

    void propose(size_t common, size_t expected_keep) {
        for (const auto& request : {m_on_request, m_off_request}) {
            bool found = false;
            for (const auto& state : request->query_state()) {
                if (state->get_name() == "npuw_stored_tokens_state") {
                    ov::Tensor proposal(ov::element::i64, {1});
                    proposal.data<int64_t>()[0] = common;
                    state->set_state(ov::get_tensor_impl(proposal));
                    ASSERT_EQ(state->get_state()->data<int64_t>()[0], expected_keep);
                    found = true;
                }
            }
            ASSERT_TRUE(found);
        }
    }

    std::shared_ptr<HFAHostMaskLLMCompiledModel> m_on;
    std::shared_ptr<HFAHostMaskLLMCompiledModel> m_off;
    std::shared_ptr<ov::Model> m_source_model;
    ov::SoPtr<ov::IAsyncInferRequest> m_on_request;
    ov::SoPtr<ov::IAsyncInferRequest> m_off_request;
};

TEST_F(HFAHostMaskBindingTest, BindingMultiChunkPrefillMatchesOff) {
    compare(2 * chunk_size + 3);
}

// Zeros in attention_mask hide their columns also in the stored history and inside the current chunk.
TEST_F(HFAHostMaskBindingTest, BindingZerosInAttentionMaskMatchOff) {
    compare(2 * chunk_size + 3, 0, 1, {0, 5, chunk_size + 7, 2 * chunk_size + 1});
}

#ifdef NPU_PLUGIN_DEVELOPER_BUILD
TEST_F(HFAHostMaskBindingTest, BindingWithDumpIOMatchesOff) {
    struct DumpDirectory {
        DumpDirectory() : original(std::filesystem::current_path()) {
            const auto prefix =
                "hfa_dump_io_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
            for (size_t attempt = 0;; ++attempt) {
                path = std::filesystem::temp_directory_path() / (prefix + "_" + std::to_string(attempt));
                if (std::filesystem::create_directory(path)) {
                    break;
                }
            }
            try {
                std::filesystem::current_path(path);
            } catch (...) {
                std::error_code error;
                std::filesystem::remove_all(path, error);
                throw;
            }
        }
        ~DumpDirectory() {
            std::error_code error;
            std::filesystem::current_path(original, error);
            EXPECT_FALSE(error) << error.message();
            if (!error) {
                std::filesystem::remove_all(path, error);
                EXPECT_FALSE(error) << error.message();
            }
        }
        std::filesystem::path original;
        std::filesystem::path path;
    } directory;

    auto dump_model = compile_llm(true, {{"NPUW_DUMP_IO", "YES"}});
    const auto prefill = std::dynamic_pointer_cast<ov::npuw::CompiledModel>(dump_model->prefill());
    ASSERT_NE(prefill, nullptr);
    ASSERT_EQ(prefill->get_property("NPUW_DUMP_IO").as<std::string>(), "YES");
    const auto host_name = ov::npuw::hfa_host_mask_input_name(ov::element::f32, chunk_size);
    ASSERT_TRUE(ov::npuw::util::find_port_by_name(prefill->inputs(), host_name).has_value());
    ASSERT_NO_FATAL_FAILURE(check_chunk_length(*dump_model));
    ASSERT_NO_FATAL_FAILURE(compare(dump_model->create_infer_request(), m_off_request, 2 * chunk_size + 3));

    const auto files = std::filesystem::directory_iterator(directory.path);
    ASSERT_TRUE(std::any_of(begin(files), end(files), [](const auto& file) {
        return file.path().extension() == ".bin";
    }));
    bool checked_mask = false;
    for (size_t idx = 0; idx < prefill->m_compiled_submodels.size(); ++idx) {
        const auto& desc = prefill->m_compiled_submodels[idx];
        const auto real_idx = desc.replaced_by.value_or(idx);
        const auto& real_desc = prefill->m_compiled_submodels[real_idx];
        const auto* hfa = ov::npuw::attn::get_compiled_hfa(real_desc.pipeline.context);
        if (!hfa) {
            continue;
        }
        const auto mask_idx = hfa->_sdpa_attention_info._tile_input_indices.mask;
        const auto& port = hfa->_compiled_final_tile_model->inputs().at(mask_idx);
        const auto base =
            directory.path / (prefill->m_name + "_" + ov::npuw::util::fmt(idx, prefill->m_compiled_submodels.size()) +
                              "_input_" + ov::npuw::util::fmt(mask_idx, real_desc.compiled_model->inputs().size()));
        std::ifstream meta(base.string() + ".txt");
        ASSERT_TRUE(meta.is_open());
        std::string actual_meta;
        ASSERT_TRUE(static_cast<bool>(std::getline(meta, actual_meta)));
        std::ostringstream expected_meta;
        expected_meta << port.get_element_type() << ' ' << port.get_shape();
        ASSERT_EQ(actual_meta, expected_meta.str());
        ASSERT_EQ(port.get_element_type(), ov::element::f32);
        ASSERT_EQ(port.get_shape(), (ov::Shape{1, 1, chunk_size, chunk_size}));
        std::ifstream bin(base.string() + ".bin", std::ios::binary);
        ASSERT_TRUE(bin.is_open());
        std::vector<float> values(ov::shape_size(port.get_shape()));
        ASSERT_TRUE(static_cast<bool>(bin.read(reinterpret_cast<char*>(values.data()),
                                               static_cast<std::streamsize>(values.size() * sizeof(float)))));
        ASSERT_EQ(bin.peek(), std::char_traits<char>::eof());
        EXPECT_TRUE(std::all_of(values.begin(), values.end(), [](float value) {
            return value == 0.0f || value == -65504.0f;
        }));
        checked_mask = true;
        break;
    }
    EXPECT_TRUE(checked_mask);
}
#endif  // NPU_PLUGIN_DEVELOPER_BUILD

TEST_F(HFAHostMaskBindingTest, OptionOffIgnoresUnrelatedHostMaskAlias) {
    const auto row = m_source_model->input("attention_mask");
    auto names = row.get_names();
    names.insert("npuw_hfa_host_mask_i64_aux");
    row.get_tensor().set_names(names);
    auto off = compile_llm(false);
    ov::SoPtr<ov::IAsyncInferRequest> request;
    ASSERT_NO_THROW(request = off->create_infer_request());
    compare(request, m_off_request, 2 * chunk_size + 3);
}

TEST_F(HFAHostMaskBindingTest, OptimizeVTensorsOffKeepsGraphMask) {
    auto model = compile_llm(true, {{"NPUW_LLM_OPTIMIZE_V_TENSORS", "NO"}});
    const auto host_name = ov::npuw::hfa_host_mask_input_name(ov::element::f32, chunk_size);
    ASSERT_TRUE(ov::npuw::util::find_port_by_name(m_on->prefill()->inputs(), host_name).has_value());
    EXPECT_FALSE(ov::npuw::util::find_port_by_name(model->prefill()->inputs(), host_name).has_value());
}

TEST_F(HFAHostMaskBindingTest, PrefillFoldOffKeepsGraphMaskAndMatchesOptionOff) {
    const std::vector<ov::AnyMap> configs{
        {{"NPUW_LLM_PREFILL_CONFIG", ov::AnyMap{{"NPUW_FOLD", "NO"}}}},
        {{"NPUW_LLM_PREFILL_CONFIG", ov::AnyMap{{"NPUW_FOLD", "YES"}}}, {"NPUW_FOLD", "NO"}},
        {{"NPUW_FOLD", "YES"}, {"++NPUW_LLM_PREFILL_CONFIG", ov::AnyMap{{"NPUW_FOLD", false}}}}};
    const auto host_name = ov::npuw::hfa_host_mask_input_name(ov::element::f32, chunk_size);
    for (size_t i = 0; i < configs.size(); ++i) {
        SCOPED_TRACE(i);
        std::shared_ptr<HFAHostMaskLLMCompiledModel> on;
        ASSERT_NO_THROW(on = compile_llm(true, configs[i]));
        EXPECT_FALSE(ov::npuw::util::find_port_by_name(on->prefill()->inputs(), host_name).has_value());
        EXPECT_TRUE(on->prefill()->get_property("NPUW_ONLINE_KEEP_BLOCKS_TAGGED").as<std::string>().empty());
        auto off = compile_llm(false, configs[i]);
        ov::SoPtr<ov::IAsyncInferRequest> request;
        ASSERT_NO_THROW(request = on->create_infer_request());
        ASSERT_NO_FATAL_FAILURE(compare(request, off->create_infer_request(), 2 * chunk_size + 3));
    }
}

// With the option off, a user input that has a reserved host-mask name stays a normal input.
TEST_F(HFAHostMaskBindingTest, OptionOffDoesNotBindUserInputWithGeneratedName) {
    const auto host_port =
        ov::npuw::util::find_port_by_name(m_on->prefill()->inputs(),
                                          ov::npuw::hfa_host_mask_input_name(ov::element::f32, chunk_size));
    ASSERT_TRUE(host_port.has_value());
    const auto context = host_port->get_shape()[3];
    // reshape_to_static sets the past length in axis 2 of an unknown input.
    const auto name = ov::npuw::hfa_host_mask_input_name(ov::element::f32, context - chunk_size);
    auto model = m_source_model->clone();
    auto user = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1, -1, 1});
    user->set_friendly_name(name);
    user->output(0).set_names({name});
    ov::Output<ov::Node> embeddings;
    for (const auto& input : model->input("input_ids").get_target_inputs()) {
        const auto output = input.get_node()->output(0);
        if (ov::is_type<ov::op::v8::Gather>(input.get_node()) && output.get_element_type() == ov::element::f32) {
            embeddings = output;
        }
    }
    ASSERT_NE(embeddings.get_node(), nullptr);
    const auto consumers = embeddings.get_target_inputs();
    auto sum = std::make_shared<ov::op::v1::ReduceSum>(
        user,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 2, 3}),
        false);
    auto add = std::make_shared<ov::op::v1::Add>(embeddings, sum);
    for (const auto& input : consumers) {
        input.replace_source_output(add);
    }
    model->add_parameters({user});
    model->validate_nodes_and_infer_types();
    m_source_model = model;
    auto off = compile_llm(false);
    const auto port = ov::npuw::util::find_port_by_name(off->prefill()->inputs(), name);
    ASSERT_TRUE(port.has_value());
    ASSERT_EQ(port->get_shape(), (ov::Shape{1, 1, context - chunk_size, 1}));
    ov::SoPtr<ov::IAsyncInferRequest> request;
    EXPECT_NO_THROW(request = off->create_infer_request());
}

TEST_F(HFAHostMaskBindingTest, BindingSecondConversationAfterResetMatchesOff) {
    ASSERT_NO_FATAL_FAILURE(compare(2 * chunk_size + 3));
    reset();
    compare(5, 0, 29);
}

TEST_F(HFAHostMaskBindingTest, BindingContinuedPrefillMatchesOff) {
    constexpr size_t prompt_a = 2 * chunk_size + 3;
    ASSERT_NO_FATAL_FAILURE(compare(prompt_a));
    ASSERT_NO_FATAL_FAILURE(compare(1, prompt_a));
    constexpr size_t keep = 2 * chunk_size;
    ASSERT_NO_FATAL_FAILURE(propose(prompt_a + 1, keep));
    // The grant drops the partial prompt tail and the generate token; resend them before prompt B.
    compare(prompt_a + 1 - keep + chunk_size + 3, keep);
}

TEST_F(HFAHostMaskBindingTest, BindingTwoRequestsOfOneModelAreIsolated) {
    auto on_request = m_on->create_infer_request();
    auto off_request = m_off->create_infer_request();
    ASSERT_NO_FATAL_FAILURE(compare(2 * chunk_size + 3));
    ASSERT_NO_FATAL_FAILURE(compare(on_request, off_request, chunk_size + 5, 0, 29));
    reset();
    ASSERT_NO_FATAL_FAILURE(compare(5, 0, 53));
    compare(on_request, off_request, 2 * chunk_size + 7, 0, 79);
}

TEST_F(HFAHostMaskBindingTest, BindingAfterExportImportMatchesOff) {
    // Keep tagged attention functions, but do not fold the synthetic model's other repeated blocks.
    const ov::AnyMap props{{"NPUW_FUNCALL_FOR_ALL", "NO"},
                           {"NPUW_ONLINE_KEEP_BLOCKS", "100"},
                           {"NPUW_ONLINE_KEEP_BLOCKS_TAGGED", "attn"},
                           {ov::cache_mode.name(), ov::CacheMode::OPTIMIZE_SPEED}};
    auto on = compile_llm(true, props);
    auto off = compile_llm(false, props);
    const auto host_name = ov::npuw::hfa_host_mask_input_name(ov::element::f32, chunk_size);
    ASSERT_TRUE(ov::npuw::util::find_port_by_name(on->prefill()->inputs(), host_name).has_value());
    ASSERT_FALSE(ov::npuw::util::find_port_by_name(off->prefill()->inputs(), host_name).has_value());
    std::stringstream blob;
    on->export_model(blob);
    auto imported = ov::npuw::LLMCompiledModel::import_model(blob, m_plugin, {});
    ASSERT_NO_FATAL_FAILURE(check_chunk_length(*imported));
    ASSERT_TRUE(ov::npuw::util::find_port_by_name(HFAHostMaskLLMCompiledModel::prefill(*imported)->inputs(), host_name)
                    .has_value());
    compare(imported->create_infer_request(), off->create_infer_request(), 2 * chunk_size + 3);
}

TEST_F(HostFlashAttentionRuntimeTest, FusedPartialHistory) {
    auto compiled = compile(true);
    ASSERT_NE(m_hfa, nullptr);
    ASSERT_TRUE(m_hfa->_compiled_masked_tile_model);
    EXPECT_EQ(m_hfa->_compiled_masked_tile_model->inputs().size(), m_hfa->_compiled_tile_model->inputs().size() + 1);
    check(compiled, QUERY_SIZE + 3);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), count(m_hfa->_compiled_final_tile_model));
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), count(m_hfa->_compiled_final_tile_model));
}

TEST_F(HostFlashAttentionRuntimeTest, FusedShortTilesPartialHistorySkipsUpperTile) {
    auto compiled = compile(true, true);
    check(compiled, QUERY_SIZE / 2 + 3);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), count(m_hfa->_compiled_final_tile_model));
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), count(m_hfa->_compiled_final_tile_model));
}

TEST_F(HostFlashAttentionRuntimeTest, FusedShortTilesSkipsUpperTile) {
    auto compiled = compile(true, true);
    check(compiled, 3);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), 0u);
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), count(m_hfa->_compiled_final_tile_model));
}

TEST_F(HostFlashAttentionRuntimeTest, FusedAlignedHistoryDoesNotUseMaskedTile) {
    auto compiled = compile(true);
    check(compiled, PAST_LEN);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), (PAST_LEN / QUERY_SIZE) * count(m_hfa->_compiled_final_tile_model));
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), 0u);
}

TEST_F(HostFlashAttentionRuntimeTest, FusedEmptyHistoryWithPastCapacity) {
    auto compiled = compile(true);
    auto request = compiled->create_infer_request();
    check(compiled, 0, request);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), 0u);
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), 0u);
    check(compiled, QUERY_SIZE + 3, request);
    check(compiled, 0, request);
}

TEST_F(HostFlashAttentionRuntimeTest, NonFusedEmptyHistoryWithPastCapacity) {
    auto compiled = compile(false);
    auto request = compiled->create_infer_request();
    check(compiled, 0, request);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), 0u);
    check(compiled, QUERY_SIZE + 3, request);
    check(compiled, 0, request);
}

TEST_F(HostFlashAttentionRuntimeTest, NonFusedPartialHistorySkipsUpperTile) {
    auto compiled = compile(false, true);
    check(compiled, 3);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), count(m_hfa->_compiled_final_tile_model));
    EXPECT_FALSE(m_hfa->_compiled_masked_tile_model);
}

TEST_F(HostFlashAttentionRuntimeTest, FusedFoldedCallsWithAlternatingMasks) {
    auto compiled = compile(true, false, true);
    ASSERT_EQ(compiled->outputs().size(), 3u);
    ASSERT_EQ(compiled->m_compiled_submodels.size(), 3u);
    for (const auto& desc : compiled->m_compiled_submodels) {
        ASSERT_TRUE(desc.replaced_by.has_value());
        ASSERT_EQ(*desc.replaced_by, 0u);
    }
    ASSERT_NE(m_hfa, nullptr);
    ASSERT_TRUE(m_hfa->_compiled_masked_tile_model);
    check(compiled, 3, {}, true);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), 0u);
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), 3u);
    EXPECT_EQ(count(m_hfa->_compiled_final_tile_model), 3u);
}

// A sparse (QSA) mask is not causal, so the regular tiles keep it, and it can hide a whole past tile from every query:
// the tile has to leave the running state of the others untouched.
TEST_F(HostFlashAttentionRuntimeTest, FusedSparseMaskHidesWholePastTile) {
    auto compiled = compile(true, false, false, true);
    ASSERT_NE(m_hfa, nullptr);
    EXPECT_EQ(m_hfa->_compiled_tile_model->inputs().size(), 7u);
    EXPECT_EQ(m_hfa->_compiled_final_tile_model->inputs().size(), 7u);
    check(compiled, PAST_LEN, {}, false, true);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), (PAST_LEN / QUERY_SIZE) * count(m_hfa->_compiled_final_tile_model));
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), 0u);
}

// The folded layers hide different past tiles (the first and the second one), as QSA layers select other blocks.
TEST_F(HostFlashAttentionRuntimeTest, FusedFoldedSparseMasksHideDifferentPastTiles) {
    auto compiled = compile(true, false, true, true);
    ASSERT_EQ(compiled->outputs().size(), 3u);
    ASSERT_EQ(compiled->m_compiled_submodels.size(), 3u);
    for (const auto& desc : compiled->m_compiled_submodels) {
        ASSERT_TRUE(desc.replaced_by.has_value());
        ASSERT_EQ(*desc.replaced_by, 0u);
    }
    ASSERT_NE(m_hfa, nullptr);
    check(compiled, PAST_LEN, {}, true, true);
    EXPECT_EQ(count(m_hfa->_compiled_final_tile_model), 3u);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), (PAST_LEN / QUERY_SIZE) * 3u);
}

// The folded calls read one mask tensor that is rewritten in place between them, the QSA layers select other blocks:
// no call may take the mask tiles prepared for another one.
TEST_F(HostFlashAttentionRuntimeTest, FusedFoldedSparseLayersFollowTheMaskRewrittenBetweenCalls) {
    auto compiled = compile(true, false, true, true, true);
    ASSERT_NE(m_hfa, nullptr);
    ASSERT_EQ(compiled->outputs().size(), 3u);
    check(compiled, PAST_LEN, {}, true, true, true);
    EXPECT_EQ(count(m_hfa->_compiled_final_tile_model), 3u);
}

// The PYRAMID counterpart: the folded QSA layers read one mask tensor that is rewritten in place between them, and
// each layer has to see its own mask in the tier.
TEST_F(HostFlashAttentionRuntimeTest, PyramidFoldedSparseLayersFollowTheMaskRewrittenBetweenCalls) {
    auto compiled = compile_pyramid(3);
    ASSERT_NE(m_pyramid, nullptr);
    ASSERT_EQ(compiled->outputs().size(), 3u);
    check_pyramid(compiled, QUERY_SIZE);
}

TEST_F(HostFlashAttentionRuntimeTest, MaskedTileExportImport) {
    auto compiled = compile(true);
    std::stringstream stream;
    ASSERT_NO_THROW(compiled->export_model(stream));
    auto imported = ov::npuw::CompiledModel::import_model(stream, m_plugin, {});
    m_hfa = nullptr;
    for (auto& desc : imported->m_compiled_submodels) {
        if (auto* hfa = ov::npuw::attn::get_compiled_hfa(desc.pipeline.context)) {
            m_hfa = hfa;
        }
    }
    ASSERT_NE(m_hfa, nullptr);
    ASSERT_TRUE(m_hfa->_compiled_masked_tile_model);
    check(imported, QUERY_SIZE + 3);
}

TEST_F(HostFlashAttentionRuntimeTest, HostMaskPartialHistoryUsesUsualTileModelsFusedAndNonFused) {
    for (bool fused : {false, true}) {
        SCOPED_TRACE(fused);
        auto off = compile(fused);
        auto on = compile(fused, false, false, false, false, true);
        auto* host = select_hfa(on);
        ASSERT_NE(host, nullptr);
        EXPECT_EQ(host->_compiled_masked_tile_model != nullptr, fused);
        EXPECT_EQ(host->_compiled_tile_model->inputs().size(), fused ? 6u : 7u);
        if (fused) {
            EXPECT_EQ(host->_compiled_masked_tile_model->inputs().size(), 7u);
        }
        compare_host_requests(on, on->create_infer_request(), off, off->create_infer_request(), QUERY_SIZE + 3);
        EXPECT_GT(count(host->_compiled_final_tile_model), 0u);
        EXPECT_EQ(count(host->_compiled_tile_model), (fused ? 1 : 2) * count(host->_compiled_final_tile_model));
        EXPECT_EQ(count(host->_compiled_masked_tile_model), fused ? count(host->_compiled_final_tile_model) : 0);
    }
}

TEST_F(HostFlashAttentionRuntimeTest, HostMaskSequentialHistoryAndPaddingMatchOff) {
    for (bool fused : {false, true}) {
        SCOPED_TRACE(fused);
        auto off = compile(fused);
        auto on = compile(fused, false, false, false, false, true);
        auto on_request = on->create_infer_request();
        auto off_request = off->create_infer_request();
        for (const auto& step :
             std::vector<std::pair<int64_t, size_t>>{{19, 3}, {30, 0}, {17, 7}, {32, 1}, {0, 0}, {19, 3}}) {
            SCOPED_TRACE(step.first);
            SCOPED_TRACE(step.second);
            compare_host_requests(on, on_request, off, off_request, step.first, step.second);
        }
    }
}

TEST_F(HostFlashAttentionRuntimeTest, HostMaskOnOffCompiledStateExportImport) {
    constexpr int64_t window = PAST_LEN + QUERY_SIZE + 1;
    for (bool fused : {false, true}) {
        SCOPED_TRACE(fused);
        auto off = compile(fused);
        auto on = compile(fused, false, false, false, false, true);
        std::vector<std::shared_ptr<ov::npuw::CompiledModel>> restored;
        for (const auto& model : {off, on}) {
            const auto* original = select_hfa(model);
            ASSERT_NE(original, nullptr);
            std::stringstream stream;
            ASSERT_NO_THROW(model->export_model(stream));
            auto imported = ov::npuw::CompiledModel::import_model(stream, m_plugin, {});
            const auto* hfa = select_hfa(imported);
            ASSERT_NE(hfa, nullptr);
            EXPECT_EQ(hfa->_compiled_masked_tile_model != nullptr, original->_compiled_masked_tile_model != nullptr);
            restored.push_back(imported);
        }
        auto off_request = restored[0]->create_infer_request();
        auto on_request = restored[1]->create_infer_request();
        compare_host_requests(restored[1], on_request, restored[0], off_request, QUERY_SIZE + 3, 0, window);
        compare_host_requests(restored[1], on_request, restored[0], off_request, PAST_LEN + 1, 0, window);
    }
}

// int8 KV cache: the masked tile takes the dequantization inputs one index after the regular tile (behind its
// mask). Both must read the right scale / zero point tiles to match the CPU reference.
TEST_F(HostFlashAttentionRuntimeTest, FusedInt8KVPartialHistoryUsesMaskedTile) {
    m_int8_kv = true;
    auto compiled = compile(true);
    ASSERT_TRUE(m_hfa->_compiled_masked_tile_model);
    ASSERT_NE(m_hfa->_sdpa_attention_info._tile_input_indices.k_scale,
              ov::npuw::compiled::HostFlashAttentionInfo::kNoInput);
    check(compiled, QUERY_SIZE + 3);
    EXPECT_GT(count(m_hfa->_compiled_masked_tile_model), 0u);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), count(m_hfa->_compiled_final_tile_model));
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), count(m_hfa->_compiled_final_tile_model));
}

TEST_F(HostFlashAttentionRuntimeTest, FusedInt8KVShortTilesSkipsUpperTile) {
    m_int8_kv = true;
    auto compiled = compile(true, true);
    check(compiled, 3);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), 0u);
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), count(m_hfa->_compiled_final_tile_model));
}

TEST_F(HostFlashAttentionRuntimeTest, FusedInt8KVShortTilesPartialHistory) {
    m_int8_kv = true;
    auto compiled = compile(true, true);
    check(compiled, QUERY_SIZE / 2 + 3);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), count(m_hfa->_compiled_final_tile_model));
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), count(m_hfa->_compiled_final_tile_model));
}

TEST_F(HostFlashAttentionRuntimeTest, FusedInt8KVAlignedHistoryDoesNotUseMaskedTile) {
    m_int8_kv = true;
    auto compiled = compile(true);
    check(compiled, PAST_LEN);
    EXPECT_EQ(count(m_hfa->_compiled_tile_model), (PAST_LEN / QUERY_SIZE) * count(m_hfa->_compiled_final_tile_model));
    EXPECT_EQ(count(m_hfa->_compiled_masked_tile_model), 0u);
}

TEST_F(HostFlashAttentionRuntimeTest, FusedInt8KVMaskedTileExportImport) {
    m_int8_kv = true;
    auto compiled = compile(true);
    std::stringstream stream;
    ASSERT_NO_THROW(compiled->export_model(stream));
    auto imported = ov::npuw::CompiledModel::import_model(stream, m_plugin, {});
    m_hfa = nullptr;
    for (auto& desc : imported->m_compiled_submodels) {
        if (auto* hfa = ov::npuw::attn::get_compiled_hfa(desc.pipeline.context)) {
            m_hfa = hfa;
        }
    }
    ASSERT_NE(m_hfa, nullptr);
    ASSERT_TRUE(m_hfa->_compiled_masked_tile_model);
    check(imported, QUERY_SIZE + 3);
    EXPECT_GT(count(m_hfa->_compiled_masked_tile_model), 0u);
}

class HostFlashAttentionInt8HostMaskRuntimeTest : public HostFlashAttentionRuntimeTest,
                                                  public ::testing::WithParamInterface<bool> {};

TEST_P(HostFlashAttentionInt8HostMaskRuntimeTest, HostMaskOnOffMatchWithMaskedTileAndExportImport) {
    m_cpu.set_property("CPU", {ov::hint::inference_precision(ov::element::f32)});
    m_int8_kv = true;
    const bool fused = GetParam();
    auto off = compile(fused);
    auto on = compile(fused, false, false, false, false, true);
    for (bool imported : {false, true}) {
        SCOPED_TRACE(imported);
        if (imported) {
            std::stringstream off_stream, on_stream;
            ASSERT_NO_THROW(off->export_model(off_stream));
            ASSERT_NO_THROW(on->export_model(on_stream));
            off = ov::npuw::CompiledModel::import_model(off_stream, m_plugin, {});
            on = ov::npuw::CompiledModel::import_model(on_stream, m_plugin, {});
        }
        auto* host = select_hfa(on);
        ASSERT_NE(host, nullptr);
        ASSERT_EQ(host->_compiled_masked_tile_model != nullptr, fused);
        ASSERT_EQ(host->_sdpa_attention_info.quant_input_count(), 3u);
        for (const auto& model :
             {host->_compiled_tile_model, host->_compiled_masked_tile_model, host->_compiled_final_tile_model}) {
            if (!model)
                continue;
            EXPECT_EQ(model->get_property(ov::hint::inference_precision.name()).as<ov::element::Type>(),
                      ov::element::f32);
        }
        EXPECT_EQ(host->_compiled_tile_model->inputs().size(), fused ? 9u : 10u);
        if (fused) {
            EXPECT_EQ(host->_compiled_masked_tile_model->inputs().size(), 10u);
        }
        EXPECT_EQ(host->_compiled_final_tile_model->inputs().size(), 7u);
        auto on_request = on->create_infer_request();
        auto off_request = off->create_infer_request();
        for (const auto& step : std::vector<std::pair<int64_t, size_t>>{{19, 3}, {32, 1}, {0, 0}, {19, 3}}) {
            compare_host_requests(on, on_request, off, off_request, step.first, step.second);
        }
        EXPECT_GT(count(host->_compiled_tile_model), 0u);
        if (fused)
            EXPECT_GT(count(host->_compiled_masked_tile_model), 0u);
        else
            EXPECT_EQ(count(host->_compiled_masked_tile_model), 0u);
        EXPECT_GT(count(host->_compiled_final_tile_model), 0u);
    }
}

INSTANTIATE_TEST_SUITE_P(FusedAndNonFused, HostFlashAttentionInt8HostMaskRuntimeTest, ::testing::Bool());

}  // namespace

namespace {
namespace hfa = ov::npuw::runtime::host_flash_attention;
namespace catalogue = ov::test::npuw::host_mask_catalogue;

ov::SoPtr<ov::ITensor> read_host_region(const ov::SoPtr<ov::ITensor>& mask, size_t offset, size_t length) {
    auto shape = mask->get_shape();
    shape[3] = length;
    auto tile = ov::make_tensor(mask->get_element_type(), shape);
    ov::npuw::util::make_tensor_slice(mask, 3, static_cast<uint32_t>(offset), static_cast<uint32_t>(offset + length))
        ->copy_to(tile);
    return tile;
}

ov::Tensor make_host_row(size_t context, size_t history = 0) {
    ov::Tensor row(ov::element::i64, {1, context});
    std::fill_n(row.data<int64_t>(), context, 0);
    std::fill_n(row.data<int64_t>(), history, 1);
    return row;
}

template <typename T>
void check_host_tile_reference(size_t query_size,
                               size_t real_tokens,
                               size_t physical_rows,
                               bool final,
                               size_t history = 13) {
    constexpr size_t context = 48;
    auto row = make_host_row(context, history);
    std::fill_n(row.data<int64_t>() + context - real_tokens, real_tokens, 1);
    const size_t offset = final ? context - query_size : 16;
    const size_t columns = final ? query_size : 8;
    const auto dtype = ov::element::from<T>();
    ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
        dtype,
        ov::Shape{1, 1, physical_rows, context},
        query_size,
        [&row]() {
            return ov::get_tensor_impl(row);
        },
        [history]() {
            return history;
        })};
    auto tile = read_host_region(mask, offset, columns);
    std::vector<T> reference(query_size * context);
    for (size_t r = 0; r < query_size; ++r) {
        bool row_visible = false;
        for (size_t c = 0; c < context; ++c) {
            const bool in_past = c < context - query_size;
            const bool in_present = c >= context - query_size && c - (context - query_size) <= r;
            const bool visible = row.data<int64_t>()[c] != 0 && (in_past || in_present);
            row_visible |= visible;
            reference[r * context + c] = visible ? T(0) : T(-65504.0f);
        }
        if (!row_visible) {
            for (size_t c = context - query_size; c < context; ++c) {
                reference[r * context + c] = T(0);
            }
        }
    }
    for (size_t r = 0; r < physical_rows; ++r) {
        for (size_t c = 0; c < columns; ++c) {
            const auto value = tile->data<T>()[r * columns + c];
            EXPECT_EQ(value, reference[(query_size - physical_rows + r) * context + offset + c]);
            EXPECT_TRUE(std::isfinite(static_cast<float>(value)));
        }
    }
}

std::shared_ptr<ov::op::v13::ScaledDotProductAttention> make_host_pass_model(
    std::shared_ptr<ov::Model>& model,
    int64_t annotation,
    catalogue::Family family = catalogue::Family::F1,
    catalogue::Layout layout = catalogue::Layout::Direct,
    bool inputs_embeds = false,
    catalogue::Mask* cone = nullptr) {
    using namespace ov;
    auto q = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 8, 4});
    auto past = ov::test::utils::make_param(element::f32, Shape{1, 2, 16, 4}, "past_key_values.0.key");
    auto k = std::make_shared<op::v0::Concat>(OutputVector{past, q}, 2);
    auto v = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 24, 4});
    auto row = ov::test::utils::make_param(element::i64, Shape{1, 24}, "attention_mask");
    Output<Node> sequence = std::make_shared<op::v1::Reshape>(q, catalogue::vector({1, 8, 8}), false);
    ParameterVector parameters{q, past, v, row};
    if (inputs_embeds) {
        auto embeds = ov::test::utils::make_param(element::f32, Shape{1, 8, 8}, "inputs_embeds");
        parameters.push_back(embeds);
        sequence = embeds;
    }
    Output<Node> positions = sequence;
    if (family == catalogue::Family::F2) {
        auto pos = ov::test::utils::make_param(element::i64, Shape{1, 8}, "position_ids");
        parameters.push_back(pos);
        positions = pos;
        if (layout == catalogue::Layout::Phi4) {
            sequence = pos;
        }
    }
    auto mask = catalogue::make_mask(family, row, past, sequence, positions, annotation, layout);
    if (cone) {
        *cone = mask;
    }
    Output<Node> physical_q = q;
    if (layout == catalogue::Layout::QuerySuffix) {
        physical_q = std::make_shared<op::v8::Slice>(q,
                                                     catalogue::vector({7}),
                                                     catalogue::vector({8}),
                                                     catalogue::vector({1}),
                                                     catalogue::vector({2}));
    }
    auto sdpa = std::make_shared<op::v13::ScaledDotProductAttention>(physical_q, k, v, mask.root, false);
    sdpa->get_rt_info()[npuw::NPUW_SDPA_MASK_RT_KEY] = annotation;
    model = std::make_shared<Model>(OutputVector{sdpa}, parameters);
    return sdpa;
}

std::shared_ptr<ov::op::v13::ScaledDotProductAttention> make_detected_host_pass_model(std::shared_ptr<ov::Model>& model,
                                                                                      bool image_blocks) {
    using namespace ov;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
    auto row = model->get_parameters().back();
    auto seq = ov::test::utils::make_param(element::i64, Shape{1, 8}, "input_ids");
    model->add_parameters({seq});
    const auto causal = ov::test::npuw::make_causal_bool(seq, row, "host_mask_test.");
    Output<Node> visible = causal.mask;
    if (image_blocks) {
        auto types = ov::test::utils::make_param(element::i64, Shape{1, 24}, "token_type_ids");
        model->add_parameters({types});
        auto image_columns =
            std::make_shared<op::v1::Equal>(types, op::v0::Constant::create(element::i64, Shape{}, {1}));
        visible = std::make_shared<op::v13::BitwiseOr>(visible, image_columns);
    }
    auto padding = std::make_shared<op::v0::Convert>(row, element::boolean);
    visible = std::make_shared<op::v13::BitwiseAnd>(visible, padding);
    auto mask = std::make_shared<op::v1::Select>(
        visible,
        op::v0::Constant::create(element::f32, Shape{}, {0}),
        op::v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::lowest()}));
    sdpa->input(3).replace_source_output(
        std::make_shared<op::v0::Unsqueeze>(mask, op::v0::Constant::create(element::i64, Shape{2}, {0, 1})));
    model->validate_nodes_and_infer_types();
    npuw::DetectAttentionMask().run_on_model(model);
    return sdpa;
}

void expect_host_mask_rejected(const std::shared_ptr<ov::Model>& model,
                               const std::shared_ptr<ov::op::v13::ScaledDotProductAttention>& sdpa) {
    const auto reference = model->clone();
    const auto parameters = model->get_parameters();
    const auto original = sdpa->input_values();
    const auto causal = sdpa->get_causal();
    const auto annotation = sdpa->get_rt_info().find(ov::npuw::NPUW_SDPA_MASK_RT_KEY);
    const bool annotated = annotation != sdpa->get_rt_info().end();
    const auto encoded = annotated ? annotation->second.as<int64_t>() : 0;
    EXPECT_FALSE(ov::npuw::ReplaceHFAHostMask().run_on_model(model));
    EXPECT_EQ(model->get_parameters(), parameters);
    EXPECT_EQ(sdpa->input_values(), original);
    EXPECT_EQ(sdpa->get_causal(), causal);
    EXPECT_FALSE(ov::npuw::has_hfa_host_mask(model));
    EXPECT_EQ(sdpa->get_rt_info().count(ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY), 0u);
    EXPECT_EQ(sdpa->get_rt_info().count(ov::npuw::NPUW_SDPA_MASK_RT_KEY), annotated ? 1u : 0u);
    if (annotated) {
        EXPECT_EQ(sdpa->get_rt_info().at(ov::npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), encoded);
    }
    auto comparator = FunctionsComparator::with_default();
    comparator.enable(FunctionsComparator::CONST_VALUES)
        .enable(FunctionsComparator::ATTRIBUTES)
        .enable(FunctionsComparator::RUNTIME_KEYS)
        .enable(FunctionsComparator::CONSUMERS_COUNT);
    const auto compared = comparator.compare(model->clone(), reference);
    EXPECT_TRUE(compared.valid) << compared.message;
}

void detect_catalogue_window(const std::shared_ptr<ov::Model>& model,
                             const std::shared_ptr<ov::op::v13::ScaledDotProductAttention>& sdpa,
                             const catalogue::Mask& cone,
                             const std::shared_ptr<ov::Node>& restriction = nullptr) {
    using namespace ov;
    auto visible = std::make_shared<op::v13::BitwiseAnd>(
        std::make_shared<op::v13::BitwiseAnd>(op::v0::Constant::create(element::boolean, Shape{}, {true}),
                                              cone.row_bound),
        std::make_shared<op::v1::LessEqual>(cone.columns, cone.rows));
    if (restriction) {
        visible = std::make_shared<op::v13::BitwiseAnd>(visible, restriction);
    }
    const auto patched = sdpa->input_value(3);
    sdpa->input(3).replace_source_output(std::make_shared<op::v1::Select>(
        visible,
        op::v0::Constant::create(element::f32, Shape{}, {0}),
        op::v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::lowest()})));
    sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
    npuw::DetectAttentionMask().run_on_model(model);
    sdpa->input(3).replace_source_output(patched);
}

std::shared_ptr<ov::Model> host_mask_reference(const std::shared_ptr<ov::Model>& model) {
    auto reference = model->clone();
    std::map<std::pair<ov::element::Type, ov::Shape>, std::shared_ptr<ov::op::v0::Parameter>> masks;
    for (const auto& node : reference->get_ordered_ops()) {
        if (auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node)) {
            const auto dtype = sdpa->get_input_element_type(3);
            const auto shape = sdpa->get_input_shape(3);
            auto& mask = masks[{dtype, shape}];
            if (!mask) {
                const auto name = ov::npuw::hfa_host_mask_input_name(dtype, shape[2]);
                mask = ov::test::utils::make_param(dtype, shape, name);
                mask->get_rt_info()[ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY] = true;
                reference->add_parameters({mask});
            }
            sdpa->input(3).replace_source_output(mask);
            sdpa->get_rt_info()[ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY] = true;
        }
    }
    reference->validate_nodes_and_infer_types();
    return reference;
}

void expect_host_mask_graph(const std::shared_ptr<ov::Model>& model, const std::shared_ptr<ov::Model>& reference) {
    auto comparator = FunctionsComparator::with_default();
    comparator.enable(FunctionsComparator::CONST_VALUES)
        .enable(FunctionsComparator::ATTRIBUTES)
        .enable(FunctionsComparator::RUNTIME_KEYS)
        .enable(FunctionsComparator::CONSUMERS_COUNT);
    const auto compared = comparator.compare(model->clone(), reference);
    EXPECT_TRUE(compared.valid) << compared.message;
    EXPECT_EQ(model->get_parameters().size(), reference->get_parameters().size());
}

void expect_catalogue_mask_replaced(catalogue::Family family,
                                    catalogue::Layout layout = catalogue::Layout::Direct,
                                    bool embeds = false) {
    const int64_t annotation = family == catalogue::Family::F2 ? 262144 : ov::npuw::NPUW_SDPA_MASK_CAUSAL;
    std::shared_ptr<ov::Model> model;
    auto sdpa = make_host_pass_model(model, annotation, family, layout, embeds);
    EXPECT_EQ(sdpa->input_value(3).get_shape(),
              (ov::Shape{1, 1, layout == catalogue::Layout::QuerySuffix ? 1u : 8u, 24}));
    const auto reference = host_mask_reference(model);
    EXPECT_TRUE(ov::npuw::ReplaceHFAHostMask().run_on_model(model));
    expect_host_mask_graph(model, reference);
    EXPECT_TRUE(ov::npuw::has_hfa_host_mask(model));
    EXPECT_FALSE(sdpa->get_causal());
    auto parameter = ov::as_type_ptr<ov::op::v0::Parameter>(sdpa->get_input_node_shared_ptr(3));
    ASSERT_NE(parameter, nullptr);
    EXPECT_EQ(parameter->get_shape(), (ov::Shape{1, 1, layout == catalogue::Layout::QuerySuffix ? 1u : 8u, 24}));
    EXPECT_EQ(parameter->get_element_type(), ov::element::f32);
    EXPECT_TRUE(model->get_parameters()[3]->output(0).get_target_inputs().empty());
}
}  // namespace

TEST(HFAHostMaskTest, PassRejectsSixInputSDPAWithSinks) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto original = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
    auto inputs = original->input_values();
    inputs.push_back(op::v0::Constant::create(element::f32, Shape{}, {0.5f}));
    inputs.push_back(op::v0::Constant::create(element::f32, Shape{1, 1, 1, 1}, {0.25f}));
    auto sinks = std::make_shared<op::v13::ScaledDotProductAttention>(inputs, false);
    sinks->get_rt_info() = original->get_rt_info();
    model->get_results().front()->input(0).replace_source_output(sinks);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    ASSERT_EQ(sinks->get_input_size(), 6u);
    expect_host_mask_rejected(model, sinks);
}

TEST(HFAHostMaskTest, PassRejectsInvalidMaskGeometryWithoutChangingModel) {
    for (const auto& shape : {ov::PartialShape{1, 2, 8, 24},
                              ov::PartialShape{1, 8, 24},
                              ov::PartialShape{1, 1, 8, ov::Dimension::dynamic()}}) {
        std::shared_ptr<ov::Model> model;
        auto sdpa = make_host_pass_model(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
        auto mask = ov::test::utils::make_param(ov::element::f32, shape, "invalid_mask");
        model->add_parameters({mask});
        sdpa->input(3).replace_source_output(mask);
        model->validate_nodes_and_infer_types();
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, PassRejectsExactNameParameterWithUnrelatedConsumer) {
    std::shared_ptr<ov::Model> model;
    auto sdpa = make_host_pass_model(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    auto bias = ov::test::utils::make_param(ov::element::f32,
                                            ov::Shape{1, 1, 8, 24},
                                            ov::npuw::hfa_host_mask_input_name(ov::element::f32, 8));
    model->add_parameters({bias});
    model->add_results(
        {std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Add>(sdpa->input_value(3), bias))});
    model->validate_nodes_and_infer_types();
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, PassRejectsUnusedUserParameterWithExactGeneratedName) {
    std::shared_ptr<ov::Model> model;
    auto sdpa = make_host_pass_model(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    auto user = ov::test::utils::make_param(ov::element::f32,
                                            ov::Shape{1, 1, 8, 24},
                                            ov::npuw::hfa_host_mask_input_name(ov::element::f32, 8));
    model->add_parameters({user});
    model->validate_nodes_and_infer_types();
    const auto parameters = model->get_parameters();
    const auto original_mask = sdpa->input_value(3);
    ov::npuw::ReplaceHFAHostMask pass;
    EXPECT_FALSE(pass.run_on_model(model));
    EXPECT_TRUE(pass.host_mask_inputs().empty());
    EXPECT_EQ(model->get_parameters(), parameters);
    EXPECT_EQ(sdpa->input_value(3), original_mask);
    EXPECT_TRUE(user->output(0).get_target_inputs().empty());
    EXPECT_TRUE(user->get_rt_info().empty());
    EXPECT_FALSE(ov::npuw::has_hfa_host_mask(model));
}

TEST(HFAHostMaskTest, PassSharesParametersByDtypeAndShapeAndReusesThem) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto first = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    const auto original_mask = first->input_value(3);
    auto query = std::make_shared<op::v8::Slice>(first->input_value(0),
                                                 catalogue::vector({7}),
                                                 catalogue::vector({8}),
                                                 catalogue::vector({1}),
                                                 catalogue::vector({2}));
    auto suffix = std::make_shared<op::v8::Slice>(original_mask,
                                                  catalogue::vector({7}),
                                                  catalogue::vector({8}),
                                                  catalogue::vector({1}),
                                                  catalogue::vector({2}));
    auto second = std::make_shared<op::v13::ScaledDotProductAttention>(query,
                                                                       first->input_value(1),
                                                                       first->input_value(2),
                                                                       suffix,
                                                                       false);
    second->get_rt_info() = first->get_rt_info();
    model->add_results({std::make_shared<op::v0::Result>(second)});
    const auto reference = host_mask_reference(model);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
    expect_host_mask_graph(model, reference);
    EXPECT_EQ(first->input_value(3).get_shape(), (Shape{1, 1, 8, 24}));
    EXPECT_EQ(second->input_value(3).get_shape(), (Shape{1, 1, 1, 24}));
    EXPECT_NE(first->input_value(3).get_names(), second->input_value(3).get_names());
    const auto parameters = model->get_parameters();
    const auto first_parameter = first->input_value(3);
    const auto second_parameter = second->input_value(3);
    first->input(3).replace_source_output(original_mask);
    second->input(3).replace_source_output(suffix);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
    EXPECT_EQ(model->get_parameters(), parameters);
    EXPECT_EQ(first->input_value(3), first_parameter);
    EXPECT_EQ(second->input_value(3), second_parameter);
    expect_host_mask_graph(model, reference);
}

TEST(HFAHostMaskTest, SlicedQueryFinalTileLengthMatchesTokenChunkLength) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    auto old_value = model->get_parameters()[2];
    auto past_value = ov::test::utils::make_param(element::f32, Shape{1, 2, 16, 4}, "past_key_values.0.value");
    sdpa->input(2).replace_source_output(
        std::make_shared<op::v0::Concat>(OutputVector{past_value, sdpa->input_value(0)}, 2));
    model->remove_parameter(old_value);
    model->add_parameters({past_value});
    auto tokens = ov::test::utils::make_param(element::i64, Shape{1, 8}, "input_ids");
    model->add_parameters({tokens});
    auto result = model->get_results().front();
    result->input(0).replace_source_output(std::make_shared<op::v8::Slice>(sdpa,
                                                                           catalogue::vector({7}),
                                                                           catalogue::vector({8}),
                                                                           catalogue::vector({1}),
                                                                           catalogue::vector({2})));
    model->validate_nodes_and_infer_types();
    npuw::PropagateSliceUp().run_on_model(model);
    const auto reference = host_mask_reference(model);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
    expect_host_mask_graph(model, reference);
    npuw::util::OptimizeValueTensors(true).run_on_model(model);
    ASSERT_TRUE(npuw::util::find_sdpa_pattern_nodes(model).is_valid());
    auto hfa = npuw::function::HostFlashAttention::from(model, false);
    ASSERT_TRUE(hfa);
    EXPECT_EQ(hfa->_query_size, tokens->get_shape()[1]);
    EXPECT_EQ(hfa->_final_tile_size, tokens->get_shape()[1]);
    EXPECT_EQ(hfa->_final_tile_model->input(6).get_shape(), (Shape{1, 1, 1, 8}));
}

TEST(HFAHostMaskTest, FinalTilesMatchFullReferenceF32) {
    for (size_t padding : {0u, 3u, 7u, 8u})
        for (size_t history : {0u, 13u})
            for (size_t rows : {8u, 2u, 1u})
                check_host_tile_reference<float>(8, 8 - padding, rows, true, history);
}

TEST(HFAHostMaskTest, FinalTilesMatchFullReferenceF16) {
    for (size_t padding : {0u, 3u, 7u, 8u})
        for (size_t history : {0u, 13u})
            for (size_t rows : {8u, 2u, 1u})
                check_host_tile_reference<ov::float16>(8, 8 - padding, rows, true, history);
}

TEST(HFAHostMaskTest, HiddenColumnsUseFiniteF16SentinelForEveryTileType) {
    for (const auto dtype : {ov::element::f16, ov::element::f32, ov::element::bf16, ov::element::f64}) {
        auto row = make_host_row(24, 3);
        ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
            dtype,
            ov::Shape{1, 1, 8, 24},
            8,
            [&row]() {
                return ov::get_tensor_impl(row);
            },
            []() {
                return 3;
            })};
        auto tile = read_host_region(mask, 0, 8);
        for (size_t i = 0; i < tile->get_size(); ++i) {
            const double expected = i % 8 < 3 ? 0.0 : -65504.0;
            if (dtype == ov::element::f16)
                EXPECT_EQ(tile->data<ov::float16>()[i], ov::float16(static_cast<float>(expected)));
            else if (dtype == ov::element::f32)
                EXPECT_EQ(tile->data<float>()[i], static_cast<float>(expected));
            else if (dtype == ov::element::bf16)
                EXPECT_EQ(tile->data<ov::bfloat16>()[i], ov::bfloat16(static_cast<float>(expected)));
            else
                EXPECT_EQ(tile->data<double>()[i], expected);
        }
    }
}

class HFAHostMaskPassTest : public TransformationTestsF {
protected:
    HFAHostMaskPassTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES)
            .enable(FunctionsComparator::ATTRIBUTES)
            .enable(FunctionsComparator::CONSUMERS_COUNT);
    }

    void set_catalogue_models(catalogue::Family family) {
        using namespace ov;
        const int64_t annotation = family == catalogue::Family::F2 ? 25 : npuw::NPUW_SDPA_MASK_CAUSAL;
        make_host_pass_model(model, annotation, family);
        auto q = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 8, 4});
        auto past = ov::test::utils::make_param(element::f32, Shape{1, 2, 16, 4}, "past_key_values.0.key");
        auto k = std::make_shared<op::v0::Concat>(OutputVector{past, q}, 2);
        auto v = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 2, 24, 4});
        auto row = ov::test::utils::make_param(element::i64, Shape{1, 24}, "attention_mask");
        auto mask = ov::test::utils::make_param(element::f32,
                                                Shape{1, 1, 8, 24},
                                                npuw::hfa_host_mask_input_name(element::f32, 8));
        mask->get_rt_info()[npuw::NPUW_HFA_HOST_MASK_RT_KEY] = true;
        auto sdpa = std::make_shared<op::v13::ScaledDotProductAttention>(q, k, v, mask, false);
        sdpa->get_rt_info()[npuw::NPUW_SDPA_MASK_RT_KEY] = annotation;
        sdpa->get_rt_info()[npuw::NPUW_HFA_HOST_MASK_RT_KEY] = true;
        ParameterVector params{q, past, v, row};
        if (family == catalogue::Family::F2)
            params.push_back(ov::test::utils::make_param(element::i64, Shape{1, 8}, "position_ids"));
        params.push_back(mask);
        model_ref = std::make_shared<Model>(OutputVector{sdpa}, params);
        manager.register_pass<npuw::ReplaceHFAHostMask>();
    }
};

TEST_F(HFAHostMaskPassTest, CatalogueF1ReplacementMatchesReferenceGraph) {
    set_catalogue_models(catalogue::Family::F1);
}

TEST_F(HFAHostMaskPassTest, CatalogueF2ReplacementMatchesReferenceGraph) {
    set_catalogue_models(catalogue::Family::F2);
}

TEST_F(HFAHostMaskPassTest, SlidingWindowMaskIsKept) {
    make_host_pass_model(model, 8);
    model_ref = model->clone();
    manager.register_pass<ov::npuw::ReplaceHFAHostMask>();
}

TEST(HFAHostMaskTest, SlicedQueryUsesLastRows) {
    for (size_t rows : {1u, 2u}) {
        check_host_tile_reference<float>(8, 3, rows, true);
        check_host_tile_reference<ov::float16>(8, 3, rows, true);
        check_host_tile_reference<float>(8, 1, rows, true, 0);
        check_host_tile_reference<ov::float16>(8, 1, rows, true, 0);
    }
}

TEST(HFAHostMaskTest, RegularMaskedTileFromHistory) {
    for (size_t rows : {8u, 2u}) {
        check_host_tile_reference<float>(8, 3, rows, false, 21);
        check_host_tile_reference<ov::float16>(8, 3, rows, false, 21);
    }
}

TEST(HFAHostMaskTest, PassOnReplacesCausalAndCloneKeepsAnnotation) {
    std::shared_ptr<ov::Model> original;
    auto original_sdpa = make_host_pass_model(original, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    original_sdpa->get_input_node_shared_ptr(3)->get_rt_info()[ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY] = false;
    auto model = original->clone();
    EXPECT_TRUE(ov::npuw::ReplaceHFAHostMask().run_on_model(model));
    EXPECT_TRUE(ov::npuw::has_hfa_host_mask(model));
    model = model->clone();
    EXPECT_TRUE(ov::npuw::has_hfa_host_mask(model));
    for (const auto& node : model->get_ops()) {
        EXPECT_NE(node->get_friendly_name(), "old_full_mask");
        if (auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node)) {
            EXPECT_TRUE(sdpa->get_rt_info().at(ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY).as<bool>());
            EXPECT_TRUE(
                sdpa->get_input_node_shared_ptr(3)->get_rt_info().at(ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY).as<bool>());
            EXPECT_EQ(sdpa->input_value(3).get_shape(), (ov::Shape{1, 1, 8, 24}));
        }
    }
    ov::pass::GraphRewrite rewrite;
    rewrite.add_matcher<ov::pass::ScaledDotProductAttentionDecomposition>();
    rewrite.run_on_model(model);
    EXPECT_TRUE(ov::npuw::has_hfa_host_mask(model));
    EXPECT_EQ(model->get_parameters().front()->get_rt_info().count(ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY), 0u);
    auto parameter_only = std::make_shared<ov::Model>(ov::OutputVector{model->get_parameters().back()},
                                                      ov::ParameterVector{model->get_parameters().back()});
    EXPECT_FALSE(ov::npuw::has_hfa_host_mask(parameter_only));
}

TEST(HFAHostMaskTest, PassLeavesSlidingWindowProducer) {
    std::shared_ptr<ov::Model> model;
    auto sdpa = make_host_pass_model(model, 8);
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueF1ExpandedGatherIsReplaced) {
    expect_catalogue_mask_replaced(catalogue::Family::F1);
}

TEST(HFAHostMaskTest, CatalogueGemma3nRelativeRowsAreReplaced) {
    expect_catalogue_mask_replaced(catalogue::Family::F1, catalogue::Layout::Gemma3n);
}

TEST(HFAHostMaskTest, CatalogueF2PatchedWindowIsReplaced) {
    expect_catalogue_mask_replaced(catalogue::Family::F2);
}

TEST(HFAHostMaskTest, CatalogueF3PaddedGatherIsReplaced) {
    expect_catalogue_mask_replaced(catalogue::Family::F3);
}

TEST(HFAHostMaskTest, CatalogueF4aDoubleMaskedFillIsReplaced) {
    expect_catalogue_mask_replaced(catalogue::Family::F4a);
}

TEST(HFAHostMaskTest, CatalogueF4bPhiVisionLowerBandIsReplaced) {
    expect_catalogue_mask_replaced(catalogue::Family::F4b, catalogue::Layout::Direct, true);
}

TEST(HFAHostMaskTest, CatalogueF1CompressedFp16ConstantsAreReplaced) {
    using namespace ov;
    std::shared_ptr<Model> model;
    catalogue::Mask cone;
    auto sdpa = make_host_pass_model(model,
                                     npuw::NPUW_SDPA_MASK_CAUSAL,
                                     catalogue::Family::F1,
                                     catalogue::Layout::Direct,
                                     false,
                                     &cone);
    ASSERT_NE(cone.select, nullptr);
    for (auto [port, value] : {std::pair{1, 0.f}, std::pair{2, -65504.f}}) {
        cone.select->input(port).replace_source_output(
            std::make_shared<op::v0::Convert>(op::v0::Constant::create(element::f16, Shape{}, {value}), element::f32));
    }
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    const auto reference = host_mask_reference(model);
    EXPECT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
    expect_host_mask_graph(model, reference);
    EXPECT_TRUE(npuw::has_hfa_host_mask(model));
    EXPECT_TRUE(sdpa->get_rt_info().at(npuw::NPUW_HFA_HOST_MASK_RT_KEY).as<bool>());
    auto parameter = as_type_ptr<op::v0::Parameter>(sdpa->get_input_node_shared_ptr(3));
    ASSERT_NE(parameter, nullptr);
    EXPECT_EQ(parameter->get_shape(), (Shape{1, 1, 8, 24}));
    EXPECT_EQ(parameter->get_element_type(), element::f32);
    EXPECT_EQ(parameter->get_friendly_name(), "npuw_hfa_host_mask_f32_r8");
    EXPECT_EQ(parameter->output(0).get_names().count("npuw_hfa_host_mask_f32_r8"), 1u);
}

TEST(HFAHostMaskTest, CatalogueF1SameWidthFiniteConvertKeepsGraphMask) {
    using namespace ov;
    std::shared_ptr<Model> model;
    catalogue::Mask cone;
    auto sdpa = make_host_pass_model(model,
                                     npuw::NPUW_SDPA_MASK_CAUSAL,
                                     catalogue::Family::F1,
                                     catalogue::Layout::Direct,
                                     false,
                                     &cone);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
    ASSERT_NE(cone.select, nullptr);
    auto hidden = as_type_ptr<op::v0::Constant>(cone.select->get_input_node_shared_ptr(2));
    ASSERT_NE(hidden, nullptr);
    ASSERT_EQ(hidden->get_element_type(), element::f32);
    ASSERT_TRUE(std::isfinite(hidden->cast_vector<float>()[0]));
    cone.select->input(2).replace_source_output(std::make_shared<op::v0::Convert>(hidden, element::f32));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueF4bPhiVisionWithoutUnityMultiplyIsReplaced) {
    expect_catalogue_mask_replaced(catalogue::Family::F4b, catalogue::Layout::NoUnityPadding, true);
}

TEST(HFAHostMaskTest, CatalogueF5AdditiveTriuIsReplaced) {
    expect_catalogue_mask_replaced(catalogue::Family::F5);
}

TEST(HFAHostMaskTest, CataloguePhi4BothExportsAreReplaced) {
    for (auto layout : {catalogue::Layout::Phi4, catalogue::Layout::Phi4RC2})
        expect_catalogue_mask_replaced(catalogue::Family::F2, layout);
}

TEST(HFAHostMaskTest, CatalogueContextSliceAndQuerySuffixAreReplaced) {
    for (auto layout : {catalogue::Layout::ContextSlice, catalogue::Layout::QuerySuffix})
        expect_catalogue_mask_replaced(catalogue::Family::F1, layout);
}

TEST(HFAHostMaskTest, PropagatedQuerySuffixPreservesMaskEligibility) {
    using namespace ov;
    for (int64_t kind : {npuw::NPUW_SDPA_MASK_CAUSAL, int64_t{8}, int64_t{25}}) {
        SCOPED_TRACE(kind);
        std::shared_ptr<Model> model;
        auto sdpa = make_host_pass_model(model, kind, kind < 0 ? catalogue::Family::F1 : catalogue::Family::F2);
        if (kind < 0) {
            sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
            npuw::DetectAttentionMask().run_on_model(model);
        }
        auto mask_result = std::make_shared<op::v0::Result>(sdpa->input_value(3));
        model->add_results({mask_result});
        auto result = model->get_results().front();
        result->input(0).replace_source_output(std::make_shared<op::v8::Slice>(sdpa,
                                                                               catalogue::vector({7}),
                                                                               catalogue::vector({8}),
                                                                               catalogue::vector({1}),
                                                                               catalogue::vector({2})));
        model->validate_nodes_and_infer_types();
        npuw::PropagateSliceUp().run_on_model(model);
        model->remove_result(mask_result);
        auto sliced = as_type_ptr<op::v13::ScaledDotProductAttention>(result->get_input_node_shared_ptr(0));
        ASSERT_NE(sliced, nullptr);
        ASSERT_EQ(sliced->get_input_shape(0), (Shape{1, 2, 1, 4}));
        EXPECT_EQ(npuw::find_propagated_original_query_length(sliced), std::optional<size_t>{8});
        ASSERT_TRUE(sliced->get_rt_info().count(npuw::NPUW_SDPA_MASK_RT_KEY));
        EXPECT_EQ(sliced->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), kind);
        const auto mask = sliced->input_value(3);
        EXPECT_EQ(npuw::ReplaceHFAHostMask().run_on_model(model), kind != 8);
        EXPECT_EQ(npuw::has_hfa_host_mask(model), kind != 8);
        if (kind == 8) {
            EXPECT_EQ(sliced->input_value(3), mask);
        }
    }
}

TEST(HFAHostMaskTest, HostMaskParameterSurvivesQuerySlicePropagation) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    auto reference = host_mask_reference(model);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
    const auto mask = sdpa->input_value(3);
    for (const auto& graph : {model, reference}) {
        const auto result = graph->get_results().front();
        result->input(0).replace_source_output(std::make_shared<op::v8::Slice>(result->input_value(0),
                                                                               catalogue::vector({7}),
                                                                               catalogue::vector({8}),
                                                                               catalogue::vector({1}),
                                                                               catalogue::vector({2})));
        graph->validate_nodes_and_infer_types();
        npuw::PropagateSliceUp().run_on_model(graph);
    }
    auto sliced =
        as_type_ptr<op::v13::ScaledDotProductAttention>(model->get_results().front()->get_input_node_shared_ptr(0));
    ASSERT_NE(sliced, nullptr);
    EXPECT_EQ(sliced->get_input_shape(0), (Shape{1, 2, 1, 4}));
    auto mask_slice = as_type_ptr<op::v8::Slice>(sliced->get_input_node_shared_ptr(3));
    ASSERT_NE(mask_slice, nullptr);
    EXPECT_EQ(mask_slice->input_value(0), mask);
    EXPECT_EQ(npuw::find_propagated_original_query_length(sliced), std::optional<size_t>{8});
    expect_host_mask_graph(model, reference);
}

TEST(HFAHostMaskTest, DetectedF1NestedMatrixGatherKeepsGraphMask) {
    using namespace ov;
    for (size_t kind = 0; kind < 3; ++kind) {
        SCOPED_TRACE(kind);
        std::shared_ptr<Model> model;
        catalogue::Mask cone;
        auto sdpa = make_host_pass_model(model,
                                         npuw::NPUW_SDPA_MASK_CAUSAL,
                                         catalogue::Family::F1,
                                         catalogue::Layout::Gemma3n,
                                         false,
                                         &cone);
        ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
        auto row_add = as_type_ptr<op::v1::Add>(cone.rows.get_node_shared_ptr()
                                                    ->get_input_node_shared_ptr(0)
                                                    ->get_input_node_shared_ptr(0)
                                                    ->get_input_node_shared_ptr(0));
        ASSERT_NE(row_add, nullptr);
        Output<Node> matrix;
        if (kind == 0) {
            matrix = op::v0::Constant::create(element::i64, Shape{2, 2}, {0, 16, 15, 0});
        } else if (kind == 1) {
            auto source = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 16, 15, 1});
            model->add_parameters({source});
            matrix = std::make_shared<op::v1::Reshape>(std::make_shared<op::v3::ShapeOf>(source),
                                                       catalogue::vector({2, 2}),
                                                       false);
        } else {
            auto values = catalogue::concat({catalogue::vector({0, 16}), catalogue::vector({15, 0})});
            auto expanded = std::make_shared<op::v1::Reshape>(values, catalogue::vector({1, 2, 2}), false);
            matrix = std::make_shared<op::v0::Squeeze>(expanded, catalogue::scalar(0));
        }
        auto part = std::make_shared<op::v8::Gather>(matrix, catalogue::scalar(1), catalogue::scalar(0), 0);
        auto bound = std::make_shared<op::v8::Gather>(part, catalogue::scalar(0), catalogue::scalar(0), 0);
        row_add->input(1).replace_source_output(bound);
        ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
        ASSERT_EQ(matrix.get_shape(), (Shape{2, 2}));
        ASSERT_EQ(part->get_shape(), (Shape{2}));
        ASSERT_EQ(bound->get_shape(), Shape{});
        sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
        npuw::DetectAttentionMask().run_on_model(model);
        ASSERT_EQ(sdpa->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), npuw::NPUW_SDPA_MASK_CAUSAL);
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, DetectedMatchingF1WithCausalAttributeKeepsGraphMask) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
    sdpa->set_causal(true);
    sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
    npuw::DetectAttentionMask().run_on_model(model);
    ASSERT_EQ(sdpa->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), npuw::NPUW_SDPA_MASK_CAUSAL);
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueF1NoncanonicalRangeStartAndStepKeepGraphMask) {
    using namespace ov;
    for (bool nonunit_step : {false, true}) {
        std::shared_ptr<Model> model;
        catalogue::Mask cone;
        auto sdpa = make_host_pass_model(model,
                                         npuw::NPUW_SDPA_MASK_CAUSAL,
                                         catalogue::Family::F1,
                                         catalogue::Layout::Gemma3n,
                                         false,
                                         &cone);
        ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
        auto row_add = cone.rows.get_node_shared_ptr()
                           ->get_input_node_shared_ptr(0)
                           ->get_input_node_shared_ptr(0)
                           ->get_input_node_shared_ptr(0);
        auto range = as_type_ptr<op::v4::Range>(row_add->get_input_node_shared_ptr(0));
        ASSERT_NE(range, nullptr);
        range->input(0).replace_source_output(catalogue::scalar(nonunit_step ? 0 : 1, element::i32));
        range->input(1).replace_source_output(catalogue::scalar(nonunit_step ? 16 : 9));
        range->input(2).replace_source_output(catalogue::scalar(nonunit_step ? 2 : 1, element::i32));
        ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
        ASSERT_EQ(range->get_shape(), (Shape{8}));
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, CatalogueF1SwappedRowColumnComparisonKeepsGraphMask) {
    using namespace ov;
    std::shared_ptr<Model> model;
    catalogue::Mask cone;
    auto sdpa = make_host_pass_model(model,
                                     npuw::NPUW_SDPA_MASK_CAUSAL,
                                     catalogue::Family::F1,
                                     catalogue::Layout::Direct,
                                     false,
                                     &cone);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
    auto compare =
        as_type_ptr<op::v1::LessEqual>(cone.predicates->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(1));
    ASSERT_NE(compare, nullptr);
    compare->input(0).replace_source_output(cone.rows);
    compare->input(1).replace_source_output(cone.columns);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueF1NumpyBroadcastKeepsGraphMask) {
    using namespace ov;
    std::shared_ptr<Model> model;
    catalogue::Mask cone;
    auto sdpa = make_host_pass_model(model,
                                     npuw::NPUW_SDPA_MASK_CAUSAL,
                                     catalogue::Family::F1,
                                     catalogue::Layout::Direct,
                                     false,
                                     &cone);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
    auto broadcast = as_type_ptr<op::v3::Broadcast>(cone.select->get_input_node_shared_ptr(0));
    ASSERT_NE(broadcast, nullptr);
    cone.select->input(0).replace_source_output(std::make_shared<op::v3::Broadcast>(broadcast->input_value(0),
                                                                                    broadcast->input_value(1),
                                                                                    op::BroadcastType::NUMPY));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueF1PaddingGatherAxisOneKeepsGraphMask) {
    using namespace ov;
    std::shared_ptr<Model> model;
    catalogue::Mask cone;
    auto sdpa = make_host_pass_model(model,
                                     npuw::NPUW_SDPA_MASK_CAUSAL,
                                     catalogue::Family::F1,
                                     catalogue::Layout::Direct,
                                     false,
                                     &cone);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
    auto gather = as_type_ptr<op::v8::Gather>(
        cone.predicates->get_input_node_shared_ptr(1)->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0));
    ASSERT_NE(gather, nullptr);
    auto flat = as_type_ptr<op::v1::Reshape>(gather->get_input_node_shared_ptr(0));
    ASSERT_NE(flat, nullptr);
    flat->input(1).replace_source_output(catalogue::vector({1, 24}));
    gather->input(2).replace_source_output(catalogue::scalar(1, element::i32));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    ASSERT_EQ(flat->get_shape(), (Shape{1, 24}));
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueF1NaNAndPositiveInfinityKeepGraphMask) {
    using namespace ov;
    for (float masked : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        std::shared_ptr<Model> model;
        auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
        ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
        sdpa->get_input_node_shared_ptr(3)->input(2).replace_source_output(
            op::v0::Constant::create(element::f32, Shape{}, {masked}));
        ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, DetectedCatalogueF1F16IsReplaced) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    for (size_t idx : {0u, 1u, 2u})
        model->get_parameters()[idx]->set_element_type(element::f16);
    auto select = sdpa->get_input_node_shared_ptr(3);
    select->input(1).replace_source_output(op::v0::Constant::create(element::f16, Shape{}, {0}));
    select->input(2).replace_source_output(op::v0::Constant::create(element::f16, Shape{}, {-65504}));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
    npuw::DetectAttentionMask().run_on_model(model);
    ASSERT_EQ(sdpa->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), npuw::NPUW_SDPA_MASK_CAUSAL);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
    EXPECT_EQ(sdpa->input_value(3).get_element_type(), element::f16);
    EXPECT_EQ(sdpa->input_value(3).get_shape(), (Shape{1, 1, 8, 24}));
}

TEST(HFAHostMaskTest, CatalogueF2RankThreePositionIdsKeepGraphMask) {
    using namespace ov;
    std::shared_ptr<Model> model;
    catalogue::Mask cone;
    auto sdpa = make_host_pass_model(model, 25, catalogue::Family::F2, catalogue::Layout::Direct, false, &cone);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
    auto positions = model->get_parameters().back();
    positions->set_partial_shape({1, 1, 8});
    positions->validate_and_infer_types();
    auto squeezed = std::make_shared<op::v0::Squeeze>(positions, catalogue::scalar(0));
    cone.position_bound->get_input_node_shared_ptr(1)->input(0).replace_source_output(
        catalogue::unsqueeze(catalogue::unsqueeze(squeezed, 0), 3));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueF5NegativeInfinityArithmeticKeepsGraphMask) {
    using namespace ov;
    for (bool causal_infinity : {false, true}) {
        std::shared_ptr<Model> model;
        auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL, catalogue::Family::F5);
        ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
        auto sum = sdpa->get_input_node_shared_ptr(3)->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0);
        ASSERT_TRUE(is_type<op::v1::Add>(sum));
        auto padding = as_type_ptr<op::v1::Multiply>(sum->get_input_node_shared_ptr(1));
        ASSERT_NE(padding, nullptr);
        padding->input(1).replace_source_output(
            op::v0::Constant::create(element::f32, Shape{1, 1, 1, 1}, {-std::numeric_limits<float>::infinity()}));
        if (causal_infinity) {
            auto causal = as_type_ptr<op::v1::Select>(
                sum->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0));
            ASSERT_NE(causal, nullptr);
            causal->get_input_node_shared_ptr(1)->input(0).replace_source_output(
                op::v0::Constant::create(element::f32, Shape{}, {-std::numeric_limits<float>::infinity()}));
        }
        ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, CatalogueF5OverflowConvertKeepsGraphMask) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL, catalogue::Family::F5);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
    auto sum = sdpa->get_input_node_shared_ptr(3)->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0);
    ASSERT_TRUE(is_type<op::v1::Add>(sum));
    auto padding = as_type_ptr<op::v1::Multiply>(sum->get_input_node_shared_ptr(1));
    ASSERT_NE(padding, nullptr);
    auto causal = as_type_ptr<op::v1::Select>(
        sum->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0));
    ASSERT_NE(causal, nullptr);
    auto fill = as_type_ptr<op::v3::Broadcast>(causal->get_input_node_shared_ptr(1));
    ASSERT_NE(fill, nullptr);
    for (auto input : {padding->input(1), fill->input(0)}) {
        input.replace_source_output(std::make_shared<op::v0::Convert>(
            op::v0::Constant::create(element::f64, input.get_source_output().get_shape(), {-1e100}),
            element::f32));
    }
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueImplicitAxesSliceKeepsGraphMask) {
    std::shared_ptr<ov::Model> model;
    auto sdpa = make_host_pass_model(model,
                                     ov::npuw::NPUW_SDPA_MASK_CAUSAL,
                                     catalogue::Family::F1,
                                     catalogue::Layout::QuerySuffix);
    auto suffix = sdpa->get_input_node_shared_ptr(3);
    suffix->input(0).replace_source_output(std::make_shared<ov::op::v8::Slice>(suffix->input_value(0),
                                                                               catalogue::vector({0}),
                                                                               catalogue::vector({1}),
                                                                               catalogue::vector({1})));
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueUnknownAnnotationKeepsGraphMaskAndCausalAttribute) {
    for (bool causal : {false, true}) {
        std::shared_ptr<ov::Model> model;
        auto sdpa = make_host_pass_model(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
        sdpa->get_rt_info().erase(ov::npuw::NPUW_SDPA_MASK_RT_KEY);
        sdpa->set_causal(causal);
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, CatalogueExternalizedSwaKeepsGraphMaskAndCausalAttribute) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto sdpa = make_host_pass_model(model, 8);
    auto external = ov::test::utils::make_param(element::f32, Shape{1, 1, 8, 24}, "sliding_window_attention_mask");
    model->add_parameters({external});
    sdpa->input(3).replace_source_output(external);
    sdpa->set_causal(true);
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueTokenTypeMaskKeepsGraphMaskAndCausalAttribute) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL, catalogue::Family::F5);
    auto types = ov::test::utils::make_param(element::i64, Shape{1, 24}, "token_type_ids");
    model->add_parameters({types});
    auto sequence = std::make_shared<op::v1::Reshape>(model->get_parameters()[0], catalogue::vector({1, 8, 8}), false);
    sdpa->input(3).replace_source_output(
        ov::test::npuw::make_vlm_bidirectional_modifier(sdpa->input_value(3), types, sequence, element::f32));
    sdpa->set_causal(true);
    model->validate_nodes_and_infer_types();
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CatalogueNarrowWindowKeepsGraphMaskAndCausalAttribute) {
    for (int64_t window : {1, 23}) {
        std::shared_ptr<ov::Model> model;
        auto sdpa = make_host_pass_model(model, window, catalogue::Family::F2);
        sdpa->set_causal(true);
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, CatalogueUnknownRootKeepsGraphMaskAndCausalAttribute) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    sdpa->input(3).replace_source_output(
        std::make_shared<op::v1::Maximum>(sdpa->input_value(3),
                                          op::v0::Constant::create(element::f32, Shape{}, {-65504})));
    sdpa->set_causal(true);
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CataloguePhiVisionNonredundantBandKeepsGraphMask) {
    std::shared_ptr<ov::Model> model;
    catalogue::Mask cone;
    auto sdpa = make_host_pass_model(model,
                                     ov::npuw::NPUW_SDPA_MASK_CAUSAL,
                                     catalogue::Family::F4b,
                                     catalogue::Layout::Direct,
                                     true,
                                     &cone);
    cone.lower_start->input(1).replace_source_output(catalogue::scalar(-1));
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, CataloguePhiVisionNonUnityPaddingMultiplierKeepsGraphMask) {
    std::shared_ptr<ov::Model> model;
    catalogue::Mask cone;
    auto sdpa = make_host_pass_model(model,
                                     ov::npuw::NPUW_SDPA_MASK_CAUSAL,
                                     catalogue::Family::F4b,
                                     catalogue::Layout::Direct,
                                     true,
                                     &cone);
    ASSERT_NE(cone.padding_unity, nullptr);
    cone.padding_unity->input(1).replace_source_output(
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1, 1}, {2}));
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, DetectedWindowWithUnrelatedGreaterCutoffKeepsGraphMask) {
    using namespace ov;
    for (int64_t window : {24, 25, 26}) {
        std::shared_ptr<Model> model;
        catalogue::Mask cone;
        auto sdpa = make_host_pass_model(model, window, catalogue::Family::F2, catalogue::Layout::Phi4, false, &cone);
        detect_catalogue_window(model, sdpa, cone);
        ASSERT_EQ(sdpa->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), window);
        EXPECT_EQ(npuw::ReplaceHFAHostMask().run_on_model(model->clone()), window >= 25);
        auto cutoff = std::make_shared<op::v1::Greater>(cone.columns, catalogue::scalar(5));
        cone.predicates->input(0).replace_source_output(
            std::make_shared<op::v13::BitwiseAnd>(cone.predicates->input_value(0), cutoff));
        detect_catalogue_window(model, sdpa, cone, cutoff);
        ASSERT_EQ(sdpa->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), window);
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, DetectedClampedColumnBoundsKeepGraphMask) {
    using namespace ov;
    for (bool lower : {false, true}) {
        std::shared_ptr<Model> model;
        catalogue::Mask cone;
        auto sdpa = make_host_pass_model(model,
                                         npuw::NPUW_SDPA_MASK_CAUSAL,
                                         catalogue::Family::F1,
                                         catalogue::Layout::Direct,
                                         false,
                                         &cone);
        Output<Node> restriction;
        if (lower) {
            auto bound = std::make_shared<op::v1::Maximum>(catalogue::scalar(1), catalogue::scalar(0));
            restriction = std::make_shared<op::v1::Less>(bound, cone.columns);
        } else {
            auto bound = std::make_shared<op::v1::Minimum>(catalogue::scalar(23), cone.context);
            restriction = std::make_shared<op::v1::Less>(cone.columns, bound);
        }
        cone.predicates->input(0).replace_source_output(
            std::make_shared<op::v13::BitwiseAnd>(cone.predicates->input_value(0), restriction));
        sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
        npuw::DetectAttentionMask().run_on_model(model);
        ASSERT_EQ(sdpa->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), npuw::NPUW_SDPA_MASK_CAUSAL);
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, CatalogueWindowRequiresBothSameWindowBoundsAndExactOr) {
    using namespace ov;
    for (size_t kind = 0; kind < 6; ++kind) {
        std::shared_ptr<Model> model;
        catalogue::Mask cone;
        auto sdpa = make_host_pass_model(model, 25, catalogue::Family::F2, catalogue::Layout::Phi4, false, &cone);
        ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model->clone()));
        if (kind == 0) {
            cone.position_bound->input(1).replace_source_output(
                std::make_shared<op::v1::Add>(cone.rows, catalogue::scalar(-25)));
        } else if (kind == 1) {
            cone.row_bound->get_input_node_shared_ptr(1)->input(1).replace_source_output(
                op::v0::Constant::create(element::i64, Shape{1, 1, 1, 1}, {-26}));
        } else if (kind == 2) {
            cone.window_or->input(1).replace_source_output(
                std::make_shared<op::v1::Less>(cone.columns, catalogue::scalar(24)));
        } else if (kind == 3) {
            cone.window_or->input(0).replace_source_output(op::v0::Constant::create(element::boolean, Shape{}, {true}));
        } else if (kind == 4) {
            sdpa->get_rt_info()[npuw::NPUW_SDPA_MASK_RT_KEY] = int64_t{26};
        } else {
            auto predicate = cone.predicates->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(1);
            predicate->input(1).replace_source_output(op::v0::Constant::create(element::boolean, Shape{}, {true}));
        }
        ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, CatalogueGatherRequiresWidthSplitOutput) {
    for (auto family : {catalogue::Family::F1, catalogue::Family::F3}) {
        std::shared_ptr<ov::Model> model;
        catalogue::Mask cone;
        auto sdpa = make_host_pass_model(model,
                                         ov::npuw::NPUW_SDPA_MASK_CAUSAL,
                                         family,
                                         catalogue::Layout::Direct,
                                         false,
                                         &cone);
        const auto targets = cone.index_split->output(1).get_target_inputs();
        for (const auto& input : targets)
            input.replace_source_output(cone.index_split->output(0));
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, PassReplacesWindowsCoveringContext) {
    for (int64_t window : {23, 24, 25, 26, 262144}) {
        std::shared_ptr<ov::Model> model;
        catalogue::Mask cone;
        auto sdpa = make_host_pass_model(model, window, catalogue::Family::F2, catalogue::Layout::Phi4, false, &cone);
        detect_catalogue_window(model, sdpa, cone);
        ASSERT_EQ(sdpa->get_rt_info().at(ov::npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), window);
        if (window < 25) {
            expect_host_mask_rejected(model, sdpa);
        } else {
            EXPECT_TRUE(ov::npuw::ReplaceHFAHostMask().run_on_model(model));
        }
    }
}

TEST(HFAHostMaskTest, FactoryUsesOriginalPrefillLengthForSlicedQuery) {
    for (bool fused : {false, true}) {
        auto model = build_sdpa_model();
        model->get_parameters().front()->set_partial_shape({1, NUM_HEADS, 1, HEAD_DIM});
        model->get_parameters().back()->set_partial_shape({1, 1, 1, QUERY_SIZE + PAST_LEN});
        for (const auto& node : model->get_ops())
            if (node->get_friendly_name() == "matmul2.0")
                node->get_rt_info()[ov::npuw::NPUW_ORIGINAL_QUERY_LENGTH_RT_KEY] = QUERY_SIZE;
        model->validate_nodes_and_infer_types();
        auto function = ov::npuw::function::HostFlashAttention::from(model, fused);
        ASSERT_TRUE(function);
        EXPECT_EQ(function->_query_size, QUERY_SIZE);
        EXPECT_EQ(function->_past_tile_size, QUERY_SIZE);
        EXPECT_EQ(function->_final_tile_size, QUERY_SIZE);
        EXPECT_EQ(function->_tile_model->input(0).get_shape(), (ov::Shape{1, NUM_HEADS, 1, HEAD_DIM}));
        EXPECT_EQ(function->_final_tile_model->input(6).get_shape(), (ov::Shape{1, 1, 1, QUERY_SIZE}));
    }
}

TEST(HFAHostMaskTest, FactoryFindsHostMaskParameterDirectly) {
    using namespace ov;
    auto model = build_sdpa_model();
    annotate_mask_rt_info(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    auto old = model->get_parameters().back();
    auto mask = ov::test::utils::make_param(element::f32,
                                            Shape{1, 1, QUERY_SIZE, QUERY_SIZE + PAST_LEN},
                                            npuw::hfa_host_mask_input_name(element::f32, QUERY_SIZE));
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name() == "add.0") {
            node->input(1).replace_source_output(mask);
            node->get_rt_info()[npuw::NPUW_HFA_HOST_MASK_RT_KEY] = true;
        }
    }
    model->remove_parameter(old);
    model->add_parameters({mask});
    model->validate_nodes_and_infer_types();
    auto result = npuw::function::HostFlashAttention::from(model, false);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->_attention_mask_param_idx, 5u);
    EXPECT_EQ(result->_final_tile_model->input(6).get_element_type(), element::f32);
}

TEST(HFAHostMaskTest, PassSharesRowAcrossCausalLayersAndRejectsBooleanMask) {
    std::shared_ptr<ov::Model> model;
    auto first = make_host_pass_model(model, ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    auto second = first->clone_with_new_inputs(first->input_values());
    second->get_rt_info() = first->get_rt_info();
    const auto graph_mask = second->get_input_node_shared_ptr(3);
    model->add_results({std::make_shared<ov::op::v0::Result>(second)});
    const auto reference = host_mask_reference(model);
    const auto row = model->get_parameters()[3];
    ASSERT_TRUE(ov::npuw::ReplaceHFAHostMask().run_on_model(model));
    expect_host_mask_graph(model, reference);
    EXPECT_EQ(first->input_value(3), second->input_value(3));
    auto bool_mask = std::make_shared<ov::op::v0::Convert>(row, ov::element::boolean);
    first->input(3).replace_source_output(bool_mask);
    first->get_rt_info().erase(ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY);
    second->input(3).replace_source_output(graph_mask);
    second->get_rt_info().erase(ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY);
    EXPECT_TRUE(ov::npuw::ReplaceHFAHostMask().run_on_model(model));
    EXPECT_EQ(first->get_input_node_shared_ptr(3), bool_mask);
    EXPECT_EQ(first->get_rt_info().count(ov::npuw::NPUW_HFA_HOST_MASK_RT_KEY), 0u);
    EXPECT_EQ(model->get_parameters().size(), 5u);
}

TEST(HFAHostMaskTest, PassSharesRowAcrossMixedF1F2Layers) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto first = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    auto positions = ov::test::utils::make_param(element::i64, Shape{1, 8}, "position_ids");
    model->add_parameters({positions});
    const auto& parameters = model->get_parameters();
    auto sequence = std::make_shared<op::v1::Reshape>(parameters[0], catalogue::vector({1, 8, 8}), false);
    std::vector<std::shared_ptr<op::v13::ScaledDotProductAttention>> layers{first};
    for (int64_t window : {26, 25, 24}) {
        auto mask =
            catalogue::make_mask(catalogue::Family::F2, parameters[3], parameters[1], sequence, positions, window);
        auto sdpa = std::make_shared<op::v13::ScaledDotProductAttention>(first->input_value(0),
                                                                         first->input_value(1),
                                                                         first->input_value(2),
                                                                         mask.root,
                                                                         false);
        sdpa->get_rt_info()[npuw::NPUW_SDPA_MASK_RT_KEY] = window;
        model->add_results({std::make_shared<op::v0::Result>(sdpa)});
        layers.push_back(sdpa);
    }
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    const auto rejected_mask = layers.back()->input_value(3);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
    for (size_t idx = 0; idx < 3; ++idx) {
        EXPECT_TRUE(layers[idx]->get_rt_info().at(npuw::NPUW_HFA_HOST_MASK_RT_KEY).as<bool>());
        EXPECT_EQ(layers[idx]->input_value(3), first->input_value(3));
    }
    EXPECT_EQ(layers.back()->input_value(3), rejected_mask);
    EXPECT_FALSE(layers.back()->get_causal());
    EXPECT_EQ(layers.back()->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), 24);
    EXPECT_EQ(layers.back()->get_rt_info().count(npuw::NPUW_HFA_HOST_MASK_RT_KEY), 0u);
}

TEST(HFAHostMaskTest, PassUsesSeparateParametersForTwoMaskDtypes) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto first = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    auto inputs = first->input_values();
    for (size_t i = 0; i < 3; ++i)
        inputs[i] = std::make_shared<op::v0::Convert>(inputs[i], element::f16);
    auto select = as_type_ptr<op::v1::Select>(inputs[3].get_node_shared_ptr());
    ASSERT_NE(select, nullptr);
    inputs[3] = std::make_shared<op::v1::Select>(select->input_value(0),
                                                 op::v0::Constant::create(element::f16, Shape{}, {0}),
                                                 op::v0::Constant::create(element::f16, Shape{}, {-65504}));
    auto second = std::make_shared<op::v13::ScaledDotProductAttention>(inputs, false);
    second->get_rt_info() = first->get_rt_info();
    model->add_results({std::make_shared<op::v0::Result>(second)});
    const auto reference = host_mask_reference(model);
    ASSERT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
    expect_host_mask_graph(model, reference);
    EXPECT_NE(first->input_value(3), second->input_value(3));
    EXPECT_EQ(first->input_value(3).get_element_type(), element::f32);
    EXPECT_EQ(second->input_value(3).get_element_type(), element::f16);
    EXPECT_EQ(model->get_parameters().size(), 6u);
}

namespace {
template <typename Mutate>
void reject_detected_mask_after(Mutate mutate, bool redetect = true) {
    std::shared_ptr<ov::Model> model;
    auto sdpa = make_detected_host_pass_model(model, false);
    ASSERT_EQ(sdpa->get_rt_info().at(ov::npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    mutate(model, sdpa);
    model->validate_nodes_and_infer_types();
    if (redetect) {
        sdpa->get_rt_info().erase(ov::npuw::NPUW_SDPA_MASK_RT_KEY);
        ov::npuw::DetectAttentionMask().run_on_model(model);
        ASSERT_EQ(sdpa->get_rt_info().at(ov::npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(),
                  ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    }
    expect_host_mask_rejected(model, sdpa);
}

std::shared_ptr<ov::op::v13::ScaledDotProductAttention> make_legacy_phi_host_pass_model(
    std::shared_ptr<ov::Model>& model,
    int64_t window,
    bool image_blocks = false,
    bool inputs_embeds = false) {
    using namespace ov;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
    auto row = model->get_parameters().back();
    auto seq = ov::test::utils::make_param(inputs_embeds ? element::f32 : element::i64,
                                           inputs_embeds ? Shape{1, 8, 4} : Shape{1, 8},
                                           inputs_embeds ? "inputs_embeds" : "input_ids");
    model->add_parameters({seq});
    Output<Node> mask = ov::test::npuw::make_sliding_window_mask_phi3_legacy(seq, row, element::f32, window);
    if (image_blocks) {
        auto types = ov::test::utils::make_param(element::i64, Shape{1, 24}, "token_type_ids");
        model->add_parameters({types});
        auto image_columns =
            std::make_shared<op::v1::Equal>(types, op::v0::Constant::create(element::i64, Shape{}, {1}));
        auto visible = std::make_shared<op::v1::LogicalNot>(mask.get_node_shared_ptr()->input_value(0));
        auto with_images = std::make_shared<op::v13::BitwiseOr>(visible, image_columns);
        mask = std::make_shared<op::v1::Select>(
            with_images,
            op::v0::Constant::create(element::f32, Shape{}, {0}),
            op::v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::lowest()}));
    }
    auto row_float = std::make_shared<op::v0::Convert>(row, element::f32);
    auto padding = std::make_shared<op::v1::Equal>(std::make_shared<op::v1::Add>(mask, row_float),
                                                   op::v0::Constant::create(element::f32, Shape{}, {0}));
    auto padded = std::make_shared<op::v1::Select>(
        padding,
        op::v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::lowest()}),
        mask);
    sdpa->input(3).replace_source_output(padded);
    model->validate_nodes_and_infer_types();
    npuw::DetectAttentionMask().run_on_model(model);
    return sdpa;
}
}  // namespace

TEST(HFAHostMaskTest, DetectedImageBlockMaskIsNotReplaced) {
    std::shared_ptr<ov::Model> model;
    auto sdpa = make_detected_host_pass_model(model, true);
    ASSERT_EQ(sdpa->get_rt_info().at(ov::npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), ov::npuw::NPUW_SDPA_MASK_CAUSAL);
    expect_host_mask_rejected(model, sdpa);
}

TEST(HFAHostMaskTest, DetectedCausalMaskAllowsShapeOnlyInputs) {
    for (bool embeds : {false, true}) {
        std::shared_ptr<ov::Model> model;
        auto sdpa = make_host_pass_model(model,
                                         ov::npuw::NPUW_SDPA_MASK_CAUSAL,
                                         catalogue::Family::F1,
                                         catalogue::Layout::Direct,
                                         embeds);
        sdpa->get_rt_info().erase(ov::npuw::NPUW_SDPA_MASK_RT_KEY);
        ov::npuw::DetectAttentionMask().run_on_model(model);
        ASSERT_EQ(sdpa->get_rt_info().at(ov::npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(),
                  ov::npuw::NPUW_SDPA_MASK_CAUSAL);
        EXPECT_TRUE(ov::npuw::ReplaceHFAHostMask().run_on_model(model));
        EXPECT_TRUE(ov::npuw::has_hfa_host_mask(model));
    }
}

TEST(HFAHostMaskTest, StandardCausalBooleanPaddingIsReplaced) {
    using namespace ov;
    std::shared_ptr<Model> model;
    auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
    npuw::DetectAttentionMask().run_on_model(model);
    ASSERT_EQ(sdpa->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), npuw::NPUW_SDPA_MASK_CAUSAL);
    EXPECT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
}

TEST(HFAHostMaskTest, PassRejectsOrXorEvenWithoutExtraParameters) {
    using namespace ov;
    for (size_t kind = 0; kind < 4; ++kind) {
        reject_detected_mask_after(
            [kind](const auto&, const auto& sdpa) {
                auto mask = sdpa->get_input_node_shared_ptr(3)->get_input_node_shared_ptr(0);
                auto visible = mask->input_value(0);
                auto identity = op::v0::Constant::create(element::boolean, Shape{}, {false});
                std::shared_ptr<Node> combined;
                switch (kind) {
                case 0:
                    combined = std::make_shared<op::v13::BitwiseOr>(visible, identity);
                    break;
                case 1:
                    combined = std::make_shared<op::v1::LogicalOr>(visible, identity);
                    break;
                case 2:
                    combined = std::make_shared<op::v1::LogicalXor>(visible, identity);
                    break;
                case 3:
                    combined = std::make_shared<op::v13::BitwiseXor>(visible, identity);
                    break;
                }
                mask->input(0).replace_source_output(combined);
            },
            false);
    }
}

TEST(HFAHostMaskTest, PassRejectsAdditiveValueParametersIncludingPositionIds) {
    using namespace ov;
    for (const auto& name : {"token_type_ids", "cache_position", "beam_idx", "position_ids"}) {
        reject_detected_mask_after([name](const auto& model, const auto& sdpa) {
            auto extra = ov::test::utils::make_param(element::i64, Shape{1, 24}, name);
            model->add_parameters({extra});
            sdpa->input(3).replace_source_output(
                std::make_shared<op::v1::Add>(sdpa->input_value(3),
                                              std::make_shared<op::v0::Convert>(extra, element::f32)));
        });
    }
}

TEST(HFAHostMaskTest, PassRejectsPerColumnBiasEvenWhenSharedWithPredicate) {
    using namespace ov;
    for (bool shared : {false, true}) {
        reject_detected_mask_after([shared](const auto&, const auto& sdpa) {
            std::vector<float> values(24, 0);
            values.back() = 1;
            auto bias = op::v0::Constant::create(element::f32, Shape{1, 1, 1, 24}, values);
            Output<Node> base = sdpa->input_value(3);
            if (shared) {
                auto condition =
                    std::make_shared<op::v1::Equal>(bias, op::v0::Constant::create(element::f32, Shape{}, {0}));
                base = std::make_shared<op::v1::Select>(condition, base, base);
            }
            sdpa->input(3).replace_source_output(std::make_shared<op::v1::Add>(bias, base));
        });
    }
}

TEST(HFAHostMaskTest, PassRejectsConstantColumnRestriction) {
    using namespace ov;
    reject_detected_mask_after([](const auto&, const auto& sdpa) {
        auto select = sdpa->get_input_node_shared_ptr(3)->get_input_node_shared_ptr(0);
        std::vector<char> columns(24, true);
        columns.back() = false;
        auto restriction = op::v0::Constant::create(element::boolean, Shape{1, 24}, columns);
        select->input(0).replace_source_output(
            std::make_shared<op::v13::BitwiseAnd>(select->input_value(0), restriction));
    });
}

TEST(HFAHostMaskTest, PassRejectsSelectDerivedColumnBias) {
    using namespace ov;
    reject_detected_mask_after([](const auto&, const auto& sdpa) {
        std::vector<char> columns(24, false);
        columns.back() = true;
        auto condition = op::v0::Constant::create(element::boolean, Shape{1, 24}, columns);
        auto bias = std::make_shared<op::v1::Select>(condition,
                                                     op::v0::Constant::create(element::f32, Shape{}, {1}),
                                                     op::v0::Constant::create(element::f32, Shape{}, {0}));
        sdpa->input(3).replace_source_output(std::make_shared<op::v1::Add>(sdpa->input_value(3), bias));
    });
}

TEST(HFAHostMaskTest, PassRejectsUniformFiniteBias) {
    using namespace ov;
    reject_detected_mask_after([](const auto&, const auto& sdpa) {
        sdpa->input(3).replace_source_output(
            std::make_shared<op::v1::Add>(sdpa->input_value(3),
                                          op::v0::Constant::create(element::f32, Shape{}, {0.5f})));
    });
}

TEST(HFAHostMaskTest, PassRejectsScalarColumnCutoff) {
    using namespace ov;
    reject_detected_mask_after([](const auto&, const auto& sdpa) {
        auto select = sdpa->get_input_node_shared_ptr(3)->get_input_node_shared_ptr(0);
        auto columns = std::make_shared<op::v4::Range>(catalogue::scalar(0),
                                                       catalogue::scalar(24),
                                                       catalogue::scalar(1),
                                                       element::i64);
        auto restriction = std::make_shared<op::v1::Less>(columns, catalogue::scalar(22));
        select->input(0).replace_source_output(
            std::make_shared<op::v13::BitwiseAnd>(select->input_value(0), restriction));
    });
}

TEST(HFAHostMaskTest, PassRejectsPositionIdsComparedWithConstant) {
    using namespace ov;
    reject_detected_mask_after([](const auto& model, const auto& sdpa) {
        auto positions = ov::test::utils::make_param(element::i64, Shape{1, 8}, "position_ids");
        model->add_parameters({positions});
        auto column = std::make_shared<op::v1::Reshape>(positions, catalogue::vector({8, 1}), false);
        auto nonnegative = std::make_shared<op::v1::GreaterEqual>(column, catalogue::scalar(0));
        auto select = sdpa->get_input_node_shared_ptr(3)->get_input_node_shared_ptr(0);
        select->input(0).replace_source_output(
            std::make_shared<op::v13::BitwiseAnd>(select->input_value(0), nonnegative));
    });
}

TEST(HFAHostMaskTest, PassRejectsMRopePositionIdsComparedWithConstant) {
    using namespace ov;
    reject_detected_mask_after([](const auto& model, const auto& sdpa) {
        auto positions = ov::test::utils::make_param(element::i64, Shape{3, 1, 8}, "position_ids");
        model->add_parameters({positions});
        auto section = std::make_shared<op::v8::Gather>(positions, catalogue::scalar(0), catalogue::scalar(0));
        auto column = std::make_shared<op::v1::Reshape>(section, catalogue::vector({-1, 1}), false);
        auto nonnegative = std::make_shared<op::v1::GreaterEqual>(column, catalogue::scalar(0));
        auto select = sdpa->get_input_node_shared_ptr(3)->get_input_node_shared_ptr(0);
        select->input(0).replace_source_output(
            std::make_shared<op::v13::BitwiseAnd>(select->input_value(0), nonnegative));
    });
}

TEST(HFAHostMaskTest, PassRejectsUncataloguedArithmeticPaddingValueSet) {
    using namespace ov;
    reject_detected_mask_after(
        [](const auto& model, const auto& sdpa) {
            auto row = std::make_shared<op::v0::Convert>(model->get_parameters()[3], element::f32);
            auto inverted =
                std::make_shared<op::v1::Subtract>(op::v0::Constant::create(element::f32, Shape{}, {1}), row);
            auto padding = std::make_shared<op::v1::Multiply>(
                inverted,
                op::v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::lowest()}));
            sdpa->input(3).replace_source_output(std::make_shared<op::v1::Add>(sdpa->input_value(3), padding));
        },
        false);
}

TEST(HFAHostMaskTest, PassAllowsSelectMaskValueSet) {
    using namespace ov;
    for (float masked : {std::numeric_limits<float>::lowest(), -std::numeric_limits<float>::infinity()}) {
        std::shared_ptr<Model> model;
        auto sdpa = make_host_pass_model(model, npuw::NPUW_SDPA_MASK_CAUSAL);
        sdpa->get_input_node_shared_ptr(3)->input(2).replace_source_output(
            op::v0::Constant::create(element::f32, Shape{}, {masked}));
        EXPECT_TRUE(npuw::ReplaceHFAHostMask().run_on_model(model));
        EXPECT_TRUE(npuw::has_hfa_host_mask(model));
    }
}

TEST(HFAHostMaskTest, PassRejectsUncataloguedSumOfCausalAndPaddingMasks) {
    using namespace ov;
    reject_detected_mask_after(
        [](const auto& model, const auto& sdpa) {
            auto causal =
                ov::test::npuw::make_causal_bool(model->get_parameters()[4], model->get_parameters()[3], "sum.");
            auto zero = op::v0::Constant::create(element::f32, Shape{}, {0});
            auto lowest = op::v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::lowest()});
            auto causal_mask = std::make_shared<op::v1::Select>(causal.mask, zero, lowest);
            auto row = std::make_shared<op::v0::Convert>(model->get_parameters()[3], element::boolean);
            auto padding_mask = std::make_shared<op::v1::Select>(row, zero, lowest);
            sdpa->input(3).replace_source_output(std::make_shared<op::v1::Add>(causal_mask, padding_mask));
        },
        false);
}

TEST(HFAHostMaskTest, PassRejectsUncataloguedPaddingComparedWithConstant) {
    using namespace ov;
    for (bool greater : {false, true}) {
        reject_detected_mask_after(
            [greater](const auto& model, const auto& sdpa) {
                auto row = model->get_parameters()[3];
                std::shared_ptr<Node> padding;
                if (greater)
                    padding = std::make_shared<op::v1::Greater>(row, catalogue::scalar(0));
                else
                    padding = std::make_shared<op::v1::NotEqual>(row, catalogue::scalar(0));
                auto select = sdpa->get_input_node_shared_ptr(3)->get_input_node_shared_ptr(0);
                select->input(0).replace_source_output(
                    std::make_shared<op::v13::BitwiseAnd>(select->input_value(0), padding));
            },
            false);
    }
}

TEST(HFAHostMaskTest, PassRejectsSubtractedFiniteBias) {
    using namespace ov;
    reject_detected_mask_after(
        [](const auto&, const auto& sdpa) {
            sdpa->input(3).replace_source_output(
                std::make_shared<op::v1::Subtract>(sdpa->input_value(3),
                                                   op::v0::Constant::create(element::f32, Shape{}, {0.5f})));
        },
        false);
}

TEST(HFAHostMaskTest, PassRejectsAttenuatedMask) {
    using namespace ov;
    reject_detected_mask_after(
        [](const auto&, const auto& sdpa) {
            sdpa->input(3).replace_source_output(
                std::make_shared<op::v1::Multiply>(sdpa->input_value(3),
                                                   op::v0::Constant::create(element::f32, Shape{}, {0.5f})));
        },
        false);
}

TEST(HFAHostMaskTest, PassRejectsUncataloguedPositionIdsComparedWithCoordinates) {
    using namespace ov;
    reject_detected_mask_after(
        [](const auto& model, const auto& sdpa) {
            auto positions = ov::test::utils::make_param(element::i64, Shape{8, 1}, "position_ids");
            model->add_parameters({positions});
            auto coordinates =
                ov::test::npuw::make_causal_bool(model->get_parameters()[4], model->get_parameters()[3], "positions.");
            auto causal = std::make_shared<op::v1::GreaterEqual>(positions, coordinates.kv_row);
            auto select = sdpa->get_input_node_shared_ptr(3)->get_input_node_shared_ptr(0);
            select->input(0).replace_source_output(
                std::make_shared<op::v13::BitwiseAnd>(select->input_value(0), causal));
        },
        false);
}

TEST(HFAHostMaskTest, SyntheticTriuWindowAlwaysKeepsGraphMask) {
    using namespace ov;
    for (int64_t window : {23, 24, 25}) {
        std::shared_ptr<Model> model;
        auto sdpa = make_host_pass_model(model, window);
        auto sequence =
            std::make_shared<op::v1::Reshape>(model->get_parameters()[0], catalogue::vector({1, 8, 8}), false);
        auto coordinates = ov::test::npuw::make_causal_bool(sequence, model->get_parameters()[3], "triu.");
        auto zero = op::v0::Constant::create(element::f32, Shape{}, {0});
        auto lowest = op::v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::lowest()});
        auto causal = std::make_shared<op::v1::Select>(
            std::make_shared<op::v1::GreaterEqual>(coordinates.q_col, coordinates.kv_row),
            zero,
            lowest);
        auto band = std::make_shared<op::v1::GreaterEqual>(
            std::make_shared<op::v1::Subtract>(coordinates.q_col, coordinates.kv_row),
            catalogue::scalar(window));
        auto window_mask = std::make_shared<op::v1::Select>(band, lowest, causal);
        auto row_bool = std::make_shared<op::v0::Convert>(model->get_parameters()[3], element::boolean);
        auto padding = std::make_shared<op::v1::Select>(row_bool, zero, lowest);
        sdpa->input(3).replace_source_output(
            catalogue::unsqueeze(catalogue::unsqueeze(std::make_shared<op::v1::Add>(window_mask, padding), 0), 1));
        sdpa->get_rt_info().erase(npuw::NPUW_SDPA_MASK_RT_KEY);
        npuw::DetectAttentionMask().run_on_model(model);
        ASSERT_EQ(sdpa->get_rt_info().at(npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), window);
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, LegacyPhiAddEqualWindowCoveringContextKeepsGraphMask) {
    for (int64_t window : {24, 25, 262144})
        for (bool embeds : {false, true}) {
            std::shared_ptr<ov::Model> model;
            auto sdpa = make_legacy_phi_host_pass_model(model, window, false, embeds);
            ASSERT_EQ(sdpa->get_rt_info().at(ov::npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), window);
            expect_host_mask_rejected(model, sdpa);
        }
}

TEST(HFAHostMaskTest, LegacyPhiNarrowWindowKeepsGraphMask) {
    for (int64_t window : {1, 23}) {
        std::shared_ptr<ov::Model> model;
        auto sdpa = make_legacy_phi_host_pass_model(model, window);
        ASSERT_EQ(sdpa->get_rt_info().at(ov::npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), window);
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, LegacyPhiWindowAndImageOrKeepsGraphMask) {
    for (int64_t window : {24, 262144}) {
        std::shared_ptr<ov::Model> model;
        auto sdpa = make_legacy_phi_host_pass_model(model, window, true);
        ASSERT_EQ(sdpa->get_rt_info().at(ov::npuw::NPUW_SDPA_MASK_RT_KEY).as<int64_t>(), window);
        const auto ops = model->get_ops();
        EXPECT_EQ(std::count_if(ops.begin(),
                                ops.end(),
                                [](const auto& node) {
                                    return ov::is_type<ov::op::v13::BitwiseOr>(node);
                                }),
                  2);
        expect_host_mask_rejected(model, sdpa);
    }
}

TEST(HFAHostMaskTest, FinalTileUnmasksOnlyRowsWithoutPastOrPresent) {
    constexpr size_t query = 8, context = 24;
    for (auto dtype : {ov::element::f16, ov::element::f32}) {
        const float lowest = -65504.0f;
        for (size_t n : {1u, 3u})
            for (size_t past : {0u, 16u})
                for (bool visible_past : {false, true}) {
                    const size_t history = visible_past ? past : 0;
                    auto row = make_host_row(context, history);
                    std::fill_n(row.data<int64_t>() + context - n, n, 1);
                    const bool has_past = history > 0;
                    ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
                        dtype,
                        ov::Shape{1, 1, query, context},
                        query,
                        [&row]() {
                            return ov::get_tensor_impl(row);
                        },
                        [history]() {
                            return history;
                        })};
                    auto tile = read_host_region(mask, 16, query);
                    for (size_t r = 0; r < query; ++r)
                        for (size_t c = 0; c < query; ++c) {
                            const bool allowed = (r < query - n && !has_past) || (c >= query - n && c <= r);
                            const auto i = r * query + c;
                            const float value = dtype == ov::element::f16
                                                    ? static_cast<float>(tile->data<ov::float16>()[i])
                                                    : tile->data<float>()[i];
                            EXPECT_EQ(value, allowed ? 0 : lowest);
                        }
                }
    }
}

TEST(HFAHostMaskTest, CpuFinalTileIsFiniteWithF16StateAndF32Mask) {
    using namespace ov;
    auto model = build_sdpa_model_mixed_dtype(8, 16, 2, 4);
    for (size_t idx : {3u, 4u}) {
        auto param = model->get_parameters()[idx];
        const auto targets = param->output(0).get_target_inputs();
        param->set_element_type(element::f16);
        auto convert = std::make_shared<op::v0::Convert>(param, element::f32);
        for (const auto& input : targets)
            input.replace_source_output(convert);
    }
    model->validate_nodes_and_infer_types();
    annotate_mask_rt_info(model, npuw::NPUW_SDPA_MASK_CAUSAL);
    for (const auto& node : model->get_ops())
        if (node->get_friendly_name() == "add.0")
            node->get_rt_info()[npuw::NPUW_HFA_HOST_MASK_RT_KEY] = true;
    const auto function = npuw::function::HostFlashAttention::from(model, false);
    ASSERT_TRUE(function);
    EXPECT_EQ(get_input_dtype(function->_final_tile_model, "K_TILE"), element::f16);
    EXPECT_EQ(get_input_dtype(function->_final_tile_model, "V_TILE"), element::f16);
    EXPECT_EQ(get_input_dtype(function->_final_tile_model, "PAST_ACC"), element::f16);
    EXPECT_EQ(get_input_dtype(function->_final_tile_model, "MASK_TILE"), element::f32);
    Core core;
    auto compiled =
        core.compile_model(function->_final_tile_model, "CPU", {ov::hint::inference_precision(element::f32)});
    for (size_t n : {1u, 3u}) {
        auto request = compiled.create_infer_request();
        for (const auto& input : compiled.inputs()) {
            Tensor tensor(input.get_element_type(), input.get_shape());
            std::memset(tensor.data(), 0, tensor.get_byte_size());
            if (input.get_any_name() == "PAST_MAX")
                std::fill_n(tensor.data<ov::float16>(), tensor.get_size(), std::numeric_limits<ov::float16>::lowest());
            else if (input.get_any_name() == "V_TILE")
                std::fill_n(tensor.data<ov::float16>(), tensor.get_size(), ov::float16(0.5f));
            request.set_tensor(input, tensor);
        }
        auto row = make_host_row(24);
        std::fill_n(row.data<int64_t>() + 24 - n, n, 1);
        ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
            element::f32,
            ov::Shape{1, 1, 8, 24},
            8,
            [&row]() {
                return ov::get_tensor_impl(row);
            },
            []() {
                return 0;
            })};
        auto tile = read_host_region(mask, 16, 8);
        request.set_tensor("MASK_TILE", ov::make_tensor(tile));
        request.infer();
        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_element_type(), element::f32);
        for (size_t i = 0; i < output.get_size(); ++i) {
            EXPECT_TRUE(std::isfinite(output.data<const float>()[i]));
            EXPECT_NEAR(output.data<const float>()[i], 0.5f, 1e-3);
        }
    }
}

TEST(HFAHostMaskTest, RowZerosHideOnlyTheirColumns) {
    for (size_t hole : {1u, 7u}) {
        auto row = make_host_row(64, 24);
        row.data<int64_t>()[5] = 0;
        std::fill_n(row.data<int64_t>() + 56, 8, 1);
        row.data<int64_t>()[56 + hole] = 0;
        ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
            ov::element::f32,
            ov::Shape{1, 1, 8, 64},
            8,
            [&row]() {
                return ov::get_tensor_impl(row);
            },
            []() {
                return 24;
            })};
        const auto past = read_host_region(mask, 0, 8);
        const auto present = read_host_region(mask, 56, 8);
        for (size_t r = 0; r < 8; ++r)
            for (size_t c = 0; c < 8; ++c) {
                EXPECT_EQ(past->data<float>()[r * 8 + c], c == 5 ? -65504.0f : 0.0f);
                EXPECT_EQ(present->data<float>()[r * 8 + c], c <= r && c != hole ? 0.0f : -65504.0f);
            }
    }
}

TEST(HFAHostMaskTest, PresentRowValidationRejectsNonBinaryValues) {
    for (double value : {-1.0, 0.5, 2.0, std::numeric_limits<double>::quiet_NaN()}) {
        ov::Tensor row(ov::element::f64, {1, 24});
        std::fill_n(row.data<double>(), 24, 0);
        std::fill_n(row.data<double>(), 13, 1);
        row.data<double>()[23] = value;
        ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
            ov::element::f32,
            ov::Shape{1, 1, 8, 24},
            8,
            [&row]() {
                return ov::get_tensor_impl(row);
            },
            []() {
                return 13;
            })};
        EXPECT_NO_THROW(read_host_region(mask, 0, 8));
        EXPECT_THROW(read_host_region(mask, 16, 1), ov::Exception);
    }
}

TEST(HFAHostMaskTest, CurrentRegionFollowsHistoryChange) {
    auto row = make_host_row(24);
    row.data<int64_t>()[23] = 1;
    size_t history = 0;
    ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
        ov::element::f32,
        ov::Shape{1, 1, 8, 24},
        8,
        [&row]() {
            return ov::get_tensor_impl(row);
        },
        [&history]() {
            return history;
        })};
    auto tile = read_host_region(mask, 16, 8);
    EXPECT_EQ(tile->data<float>()[0], 0);
    row.data<int64_t>()[0] = 1;
    history = 1;
    auto with_past = read_host_region(mask, 16, 8);
    EXPECT_EQ(with_past->data<float>()[0], -65504.0f);
}

template <typename T>
void check_virtual_mask_regions() {
    const auto dtype = ov::element::from<T>();
    for (size_t context : {24u, 48u})
        for (size_t query : {4u, 8u})
            for (size_t rows : {size_t{1}, query}) {
                const auto past = context - query;
                auto row = make_host_row(context);
                size_t history = 0;
                ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
                    dtype,
                    ov::Shape{1, 1, rows, context},
                    query,
                    [&row]() {
                        return ov::get_tensor_impl(row);
                    },
                    [&history]() {
                        return history;
                    })};
                for (size_t h : {size_t{0}, size_t{3}, query + 1, past, past + query})
                    for (size_t n : {size_t{0}, size_t{1}, query - 1, query}) {
                        SCOPED_TRACE(::testing::Message()
                                     << context << "/" << query << "/" << rows << "/" << h << "/" << n);
                        history = h;
                        row = make_host_row(context, std::min(h, past));
                        std::fill_n(row.data<int64_t>() + context - n, n, 1);
                        std::vector<T> reference(rows * context);
                        for (size_t r = 0; r < rows; ++r) {
                            bool row_visible = false;
                            for (size_t c = 0; c < context; ++c) {
                                const bool causal = c < past || c - past <= query - rows + r;
                                const bool visible = row.data<int64_t>()[c] != 0 && causal;
                                row_visible |= visible;
                                reference[r * context + c] = visible ? T(0) : T(-65504.0f);
                            }
                            if (!row_visible)
                                std::fill(reference.begin() + r * context + past,
                                          reference.begin() + (r + 1) * context,
                                          T(0));
                        }
                        auto full = ov::make_tensor(dtype, mask->get_shape());
                        mask->copy_to(full);
                        for (size_t i = 0; i < reference.size(); ++i)
                            EXPECT_EQ(full->template data<T>()[i], reference[i]);
                        for (size_t length : {4u, 8u})
                            for (size_t offset : {size_t{0}, size_t{8}, past - 2, past, past + 1, context - length}) {
                                if (offset + length > context)
                                    continue;
                                auto tile = read_host_region(mask, offset, length);
                                for (size_t r = 0; r < rows; ++r)
                                    for (size_t c = 0; c < length; ++c)
                                        EXPECT_EQ(tile->template data<T>()[r * length + c],
                                                  reference[r * context + offset + c]);
                            }
                        if (rows == query) {
                            auto last_row = ov::npuw::util::make_tensor_slice(mask,
                                                                              2,
                                                                              static_cast<uint32_t>(rows - 1),
                                                                              static_cast<uint32_t>(rows));
                            auto dst = ov::make_tensor(dtype, last_row->get_shape());
                            last_row->copy_to(dst);
                            for (size_t c = 0; c < context; ++c)
                                EXPECT_EQ(dst->template data<T>()[c], reference[(rows - 1) * context + c]);
                        }
                    }
            }
}

TEST(HFAHostMaskTest, VirtualTensorRegionsMatchIndependentReferenceF16) {
    check_virtual_mask_regions<ov::float16>();
}

TEST(HFAHostMaskTest, VirtualTensorRegionsMatchIndependentReferenceF32) {
    check_virtual_mask_regions<float>();
}

TEST(HFAHostMaskTest, QuerySuffixKeepsOriginalChunkPositionWithAndWithoutHistory) {
    for (auto dtype : {ov::element::f16, ov::element::f32})
        for (size_t history : {0u, 3u}) {
            auto row = make_host_row(24, history);
            std::fill_n(row.data<int64_t>() + 16, 8, 1);
            ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
                dtype,
                ov::Shape{1, 1, 1, 24},
                8,
                [&row]() {
                    return ov::get_tensor_impl(row);
                },
                [history]() {
                    return history;
                })};
            auto tile = read_host_region(mask, 16, 8);
            for (size_t c = 0; c < 8; ++c) {
                const auto actual =
                    dtype == ov::element::f16 ? float(tile->data<ov::float16>()[c]) : tile->data<float>()[c];
                EXPECT_EQ(actual, 0);
            }
        }
}

TEST(HFAHostMaskTest, VirtualTensorHasNoHostPointer) {
    auto row = make_host_row(24);
    hfa::HostCausalMaskTensor mask(
        ov::element::f32,
        {1, 1, 8, 24},
        8,
        [&row]() {
            return ov::get_tensor_impl(row);
        },
        []() {
            return 0;
        });
    EXPECT_EQ(mask.get_strides(), (ov::Strides{768, 768, 96, 4}));
    EXPECT_TRUE(mask.get_properties().empty());
    EXPECT_EQ(mask.get_device_name(), "NPUW_HOST_MASK");
    EXPECT_TRUE(mask.is_continuous());
    EXPECT_THROW(mask.data(), ov::Exception);
    EXPECT_THROW(mask.set_shape({1, 1, 8, 24}), ov::Exception);
}

TEST(HFAHostMaskTest, VirtualTensorRejectsInvalidRowShapeAndHistory) {
    auto row = ov::Tensor(ov::element::i64, {2, 12});
    int64_t history = 0;
    ov::SoPtr<ov::ITensor> mask{std::make_shared<hfa::HostCausalMaskTensor>(
        ov::element::f32,
        ov::Shape{1, 1, 8, 24},
        8,
        [&row]() {
            return ov::get_tensor_impl(row);
        },
        [&history]() {
            return history;
        })};
    EXPECT_THROW(read_host_region(mask, 16, 8), ov::Exception);
    row = make_host_row(16);
    EXPECT_THROW(read_host_region(mask, 16, 8), ov::Exception);
    history = -1;
    EXPECT_THROW(read_host_region(mask, 0, 8), ov::Exception);
}
