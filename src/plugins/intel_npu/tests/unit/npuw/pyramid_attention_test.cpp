// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pyramid_attention.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "attn/attn_subgraph.hpp"
#include "common_test_utils/node_builders/constant.hpp"
#include "npuw_transformations/convert_kvcache_to_precision.hpp"
#include "npuw_transformations/split_kvcache_into_blocks.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/openvino.hpp"
#include "serialization.hpp"
#include "util.hpp"
#include "v1/subgraph_pipeline.hpp"

namespace {

// Build a single-layer isolated attention subgraph model suitable for pyramid attention.
// This mimics the attention block after NPUW_ONLINE_ISOLATE=ATTN extraction.
//
// Graph structure:
//   query [1, num_heads, query_len, head_dim]
//   past_key [1, num_heads, past_len, head_dim]  --> Concat(axis=2) with new_key --> key_cache
//   past_value [1, num_heads, past_len, head_dim] --> Concat(axis=2) with new_value --> value_cache
//   new_key [1, num_heads, query_len, head_dim]
//   new_value [1, num_heads, query_len, head_dim]
//   mask [1, 1, query_len, context_len]
//
//   MatMul(query, key_cache^T) -> Add(mask) -> Softmax -> MatMul(value_cache) -> attn_out
//
struct AttentionModelConfig {
    size_t num_heads = 4;
    size_t head_dim = 16;
    size_t query_len = 1;
    size_t past_len = 63;
    size_t num_layers = 1;
    bool with_attention_sink = false;
    ov::element::Type sink_slice_index_type = ov::element::i64;
};

std::shared_ptr<ov::Model> build_isolated_attention_model(const AttentionModelConfig& cfg) {
    using namespace ov;

    const size_t context_len = cfg.past_len + cfg.query_len;
    const Shape past_shape = {1, cfg.num_heads, cfg.past_len, cfg.head_dim};
    const Shape new_token_shape = {1, cfg.num_heads, cfg.query_len, cfg.head_dim};
    const Shape mask_shape = {1, 1, cfg.query_len, context_len};

    ParameterVector params;
    ResultVector results;

    for (size_t n = 0; n < cfg.num_layers; ++n) {
        const std::string idx = std::to_string(n);
        auto make_param = [&](const std::string& name, const Shape& shape) {
            auto p = std::make_shared<op::v0::Parameter>(element::f32, shape);
            p->set_friendly_name(name);
            p->output(0).get_tensor().set_names({name});
            params.push_back(p);
            return p;
        };

        auto query = make_param("query." + idx, new_token_shape);
        auto past_key = make_param("past_key_values." + idx + ".key", past_shape);
        auto past_value = make_param("past_key_values." + idx + ".value", past_shape);
        auto new_key = make_param("new_key." + idx, new_token_shape);
        auto new_value = make_param("new_value." + idx, new_token_shape);
        auto mask = make_param("mask." + idx, mask_shape);
        std::shared_ptr<op::v0::Parameter> sink;
        if (cfg.with_attention_sink) {
            sink = make_param("sink." + idx, Shape{1, cfg.num_heads, 1, 1});
        }

        auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{past_key, new_key}, 2);
        key_concat->set_friendly_name("concat_key." + idx);

        auto value_concat = std::make_shared<op::v0::Concat>(OutputVector{past_value, new_value}, 2);
        value_concat->set_friendly_name("concat_value." + idx);

        auto qk = std::make_shared<op::v0::MatMul>(query, key_concat, false, true);
        qk->set_friendly_name("matmul1." + idx);

        auto add = std::make_shared<op::v1::Add>(qk->output(0), mask->output(0));
        add->set_friendly_name("add." + idx);
        std::shared_ptr<ov::Node> softmax_input = add;
        if (sink) {
            auto sink_target_shape = op::v0::Constant::create(
                element::i64,
                Shape{4},
                std::vector<int64_t>{1, static_cast<int64_t>(cfg.num_heads), static_cast<int64_t>(cfg.query_len), 1});
            auto sink_broadcast = std::make_shared<op::v1::Broadcast>(sink, sink_target_shape);
            softmax_input = std::make_shared<op::v0::Concat>(OutputVector{add, sink_broadcast}, -1);
            softmax_input->set_friendly_name("scores_with_sink." + idx);
        }
        auto softmax = std::make_shared<op::v8::Softmax>(softmax_input, 3);
        softmax->set_friendly_name("softmax." + idx);
        std::shared_ptr<ov::Node> probabilities = softmax;
        if (sink) {
            probabilities = std::make_shared<op::v8::Slice>(
                softmax,
                op::v0::Constant::create(cfg.sink_slice_index_type, Shape{1}, {0}),
                op::v0::Constant::create(cfg.sink_slice_index_type, Shape{1}, {static_cast<int64_t>(context_len)}),
                op::v0::Constant::create(cfg.sink_slice_index_type, Shape{1}, {1}),
                op::v0::Constant::create(cfg.sink_slice_index_type, Shape{1}, {-1}));
            probabilities->set_friendly_name("remove_sink_probability." + idx);
        }

        auto matmul2 = std::make_shared<op::v0::MatMul>(probabilities, value_concat->output(0));
        matmul2->set_friendly_name("matmul2." + idx);

        auto make_result = [&](const ov::Output<ov::Node>& out, const std::string& name) {
            auto r = std::make_shared<op::v0::Result>(out);
            r->set_friendly_name(name);
            r->output(0).get_tensor().set_names({name});
            results.push_back(r);
        };

        make_result(key_concat->output(0), "present." + idx + ".key");
        make_result(value_concat->output(0), "present." + idx + ".value");
        make_result(matmul2->output(0), "attn_out." + idx);
    }

    auto model = std::make_shared<Model>(results, params, "isolated_attention_model");
    model->validate_nodes_and_infer_types();
    return model;
}

std::shared_ptr<ov::Model> build_reshaped_attention_model(size_t query_len, size_t past_len, size_t head_dim) {
    using namespace ov;
    const size_t context_len = query_len + past_len;
    auto query = ov::test::utils::make_param(element::f32, Shape{1, 8, query_len, head_dim}, "query.0");
    auto past_key = ov::test::utils::make_param(element::f32, Shape{1, 2, past_len, head_dim}, "past_key_values.0.key");
    auto new_key = ov::test::utils::make_param(element::f32, Shape{1, 2, query_len, head_dim}, "new_key.0");
    auto past_value =
        ov::test::utils::make_param(element::f32, Shape{1, 2, head_dim, past_len}, "past_key_values.0.value");
    auto new_value = ov::test::utils::make_param(element::f32, Shape{1, 2, head_dim, query_len}, "new_value.0");
    auto mask = ov::test::utils::make_param(element::f32, Shape{1, 1, query_len, context_len}, "mask.0");

    auto key_concat = std::make_shared<op::v0::Concat>(OutputVector{past_key, new_key}, 2);
    auto value_concat = std::make_shared<op::v0::Concat>(OutputVector{past_value, new_value}, 3);
    auto axis = op::v0::Constant::create(element::i64, Shape{1}, {2});
    auto key_unsqueeze = std::make_shared<op::v0::Unsqueeze>(key_concat, axis);
    auto value_unsqueeze = std::make_shared<op::v0::Unsqueeze>(value_concat, axis);
    auto key_broadcast_shape = op::v0::Constant::create(
        element::i64,
        Shape{5},
        std::vector<int64_t>{1, 2, 4, static_cast<int64_t>(context_len), static_cast<int64_t>(head_dim)});
    auto value_broadcast_shape = op::v0::Constant::create(
        element::i32,
        Shape{5},
        std::vector<int32_t>{1, 2, 4, static_cast<int32_t>(head_dim), static_cast<int32_t>(context_len)});
    auto key_broadcast =
        std::make_shared<op::v3::Broadcast>(key_unsqueeze, key_broadcast_shape, op::BroadcastType::BIDIRECTIONAL);
    auto value_broadcast =
        std::make_shared<op::v3::Broadcast>(value_unsqueeze, value_broadcast_shape, op::BroadcastType::BIDIRECTIONAL);
    auto key_shape = op::v0::Constant::create(
        element::i64,
        Shape{4},
        std::vector<int64_t>{1, 8, static_cast<int64_t>(context_len), static_cast<int64_t>(head_dim)});
    auto value_shape = op::v0::Constant::create(
        element::i32,
        Shape{4},
        std::vector<int32_t>{1, 8, static_cast<int32_t>(head_dim), static_cast<int32_t>(context_len)});
    auto key_reshape = std::make_shared<op::v1::Reshape>(key_broadcast, key_shape, false);
    auto value_reshape = std::make_shared<op::v1::Reshape>(value_broadcast, value_shape, false);
    key_reshape->set_friendly_name("key_reshape");
    value_reshape->set_friendly_name("value_reshape");

    auto qk = std::make_shared<op::v0::MatMul>(query, key_reshape, false, true);
    auto add = std::make_shared<op::v1::Add>(qk, mask);
    auto softmax = std::make_shared<op::v8::Softmax>(add, 3);
    auto attention = std::make_shared<op::v0::MatMul>(softmax, value_reshape, false, true);
    auto model = std::make_shared<Model>(ResultVector{std::make_shared<op::v0::Result>(attention)},
                                         ParameterVector{query, past_key, new_key, past_value, new_value, mask});
    model->validate_nodes_and_infer_types();
    return model;
}

// Helper function to extract contiguous result from validation variant
const ov::npuw::function::PyramidValidationContiguousResult& get_contiguous_result(
    const ov::npuw::function::PyramidValidationResult& validation) {
    return std::get<ov::npuw::function::PyramidValidationContiguousResult>(validation);
}

// Helper function to extract block result from validation variant
const ov::npuw::function::PyramidValidationBlockResult& get_block_result(
    const ov::npuw::function::PyramidValidationResult& validation) {
    return std::get<ov::npuw::function::PyramidValidationBlockResult>(validation);
}
// Helper function to apply SplitKVCacheIntoBlocks transformation
std::shared_ptr<ov::Model> apply_split_kvcache_into_blocks(const std::shared_ptr<ov::Model>& model,
                                                           uint32_t block_size = 32,
                                                           bool v_transposed = false) {
    auto cloned = model->clone();
    // Most existing test models use axis 2 for both K and V; transposed-V fixtures pass true.
    ov::npuw::pass::SplitKVCacheIntoBlocks(block_size, v_transposed).run_on_model(cloned);
    return cloned;
}
// --- Tests for validate_and_setup_pyramid_attention (Contiguous KV Cache) ---

TEST(PyramidAttentionTest, ValidateSucceedsOnValidAttentionModel) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 63;
    auto model = build_isolated_attention_model(cfg);

    auto result = ov::npuw::function::validate_and_setup_pyramid_attention(model);
    ASSERT_TRUE(result.has_value());

    const auto& contiguous = get_contiguous_result(*result);
    EXPECT_TRUE(contiguous.is_valid());
    EXPECT_EQ(contiguous.query_length, 1u);
    EXPECT_EQ(contiguous.full_context_length, 64u);
    EXPECT_EQ(contiguous.past_kv_length, 63u);
    EXPECT_FALSE(contiguous.past_key_sequence_dims.empty());
    EXPECT_FALSE(contiguous.past_value_sequence_dims.empty());
}

TEST(PyramidAttentionTest, RejectsPostQKScale) {
    for (const bool with_sink : {false, true}) {
        for (const bool parameter_scale : {false, true}) {
            SCOPED_TRACE(with_sink);
            SCOPED_TRACE(parameter_scale);
            AttentionModelConfig cfg;
            cfg.with_attention_sink = with_sink;
            auto model = build_isolated_attention_model(cfg);
            const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);
            ASSERT_TRUE(pattern.is_valid());
            std::shared_ptr<ov::Node> scale;
            if (parameter_scale) {
                auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{});
                model->add_parameters({parameter});
                scale = parameter;
            } else {
                scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.5f});
            }
            auto scaled_scores = std::make_shared<ov::op::v1::Multiply>(pattern.matmul1_node, scale);
            pattern.add_node->input(0).replace_source_output(scaled_scores);
            model->validate_nodes_and_infer_types();
            EXPECT_FALSE(ov::npuw::function::PyramidAttention::from(model).has_value());
        }
    }
}

TEST(PyramidAttentionTest, RejectsExplicitKeyTranspose) {
    for (const bool with_sink : {false, true}) {
        SCOPED_TRACE(with_sink);
        AttentionModelConfig cfg;
        cfg.with_attention_sink = with_sink;
        auto model = build_isolated_attention_model(cfg);
        const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);
        ASSERT_TRUE(pattern.is_valid());
        auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
        auto key = std::make_shared<ov::op::v1::Transpose>(pattern.matmul1_node->input_value(1), order);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(pattern.matmul1_node->input_value(0), key, false, false);
        pattern.add_node->input(0).replace_source_output(matmul);
        model->validate_nodes_and_infer_types();
        EXPECT_FALSE(ov::npuw::function::PyramidAttention::from(model).has_value());
    }
}

TEST(PyramidAttentionTest, ValidateExtractsCorrectSequenceDimForSingleLayer) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 31;
    auto model = build_isolated_attention_model(cfg);

    auto result = ov::npuw::function::validate_and_setup_pyramid_attention(model);

    ASSERT_TRUE(result.has_value()) << "Validation failed for single-layer model";
    const auto& contiguous = get_contiguous_result(*result);

    // Concat axis is 2 (sequence dim)
    auto key_it = contiguous.past_key_sequence_dims.find("past_key_values.0.key");
    EXPECT_NE(key_it, contiguous.past_key_sequence_dims.end())
        << "Key 'past_key_values.0.key' not found. Map has " << contiguous.past_key_sequence_dims.size() << " entries.";
    if (key_it != contiguous.past_key_sequence_dims.end()) {
        EXPECT_EQ(key_it->second, 2u);
    }

    auto val_it = contiguous.past_value_sequence_dims.find("past_key_values.0.value");
    EXPECT_NE(val_it, contiguous.past_value_sequence_dims.end())
        << "Key 'past_key_values.0.value' not found. Map has " << contiguous.past_value_sequence_dims.size()
        << " entries.";
    if (val_it != contiguous.past_value_sequence_dims.end()) {
        EXPECT_EQ(val_it->second, 2u);
    }
}

TEST(PyramidAttentionTest, DebugRegexPatternMatching) {
    // Verify that our regex patterns match expected parameter names
    EXPECT_TRUE(ov::npuw::util::isPastKeyValuesKeyContiguous("past_key_values.0.key").has_value());
    EXPECT_EQ(ov::npuw::util::isPastKeyValuesKeyContiguous("past_key_values.0.key").value(), 0);

    EXPECT_TRUE(ov::npuw::util::isPastKeyValuesKeyContiguous("past_key_values.1.key").has_value());
    EXPECT_EQ(ov::npuw::util::isPastKeyValuesKeyContiguous("past_key_values.1.key").value(), 1);

    EXPECT_TRUE(ov::npuw::util::isPastKeyValuesValueContiguous("past_key_values.0.value").has_value());
    EXPECT_EQ(ov::npuw::util::isPastKeyValuesValueContiguous("past_key_values.0.value").value(), 0);

    EXPECT_TRUE(ov::npuw::util::isPastKeyValuesValueContiguous("past_key_values.1.value").has_value());
    EXPECT_EQ(ov::npuw::util::isPastKeyValuesValueContiguous("past_key_values.1.value").value(), 1);

    // Should NOT match
    EXPECT_FALSE(ov::npuw::util::isPastKeyValuesKeyContiguous("query.0").has_value());
    EXPECT_FALSE(ov::npuw::util::isPastKeyValuesKeyContiguous("past_key_values.0.key_block_0").has_value());
}

TEST(PyramidAttentionTest, DebugMultiLayerModelParameters) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 63;
    auto model = build_isolated_attention_model(cfg);

    EXPECT_EQ(model->get_parameters().size(), 6u);  // 1 layer * 6 params per layer

    for (const auto& param : model->get_parameters()) {
        const auto& name = param->get_friendly_name();
        SCOPED_TRACE("Parameter: " + name);
    }
}

TEST(PyramidAttentionTest, ValidateExtractsCorrectDimsForMultipleLayers) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 63;
    auto model = build_isolated_attention_model(cfg);

    auto result = ov::npuw::function::validate_and_setup_pyramid_attention(model);

    ASSERT_TRUE(result.has_value());
    const auto& contiguous = get_contiguous_result(*result);

    EXPECT_EQ(contiguous.past_key_sequence_dims.size(), 1u);
    EXPECT_EQ(contiguous.past_value_sequence_dims.size(), 1u);

    auto key_it = contiguous.past_key_sequence_dims.find("past_key_values.0.key");
    EXPECT_NE(key_it, contiguous.past_key_sequence_dims.end());
    if (key_it != contiguous.past_key_sequence_dims.end()) {
        EXPECT_EQ(key_it->second, 2u);
    }

    auto val_it = contiguous.past_value_sequence_dims.find("past_key_values.0.value");
    EXPECT_NE(val_it, contiguous.past_value_sequence_dims.end());
    if (val_it != contiguous.past_value_sequence_dims.end()) {
        EXPECT_EQ(val_it->second, 2u);
    }
}

TEST(PyramidAttentionTest, ValidateSucceedsForPrefillChunkModel) {
    AttentionModelConfig cfg;
    cfg.query_len = 128;
    cfg.past_len = 128;  // past_len = one chunk already processed
    auto model = build_isolated_attention_model(cfg);

    auto result = ov::npuw::function::validate_and_setup_pyramid_attention(model);

    ASSERT_TRUE(result.has_value());
    const auto& contiguous = get_contiguous_result(*result);
    EXPECT_EQ(contiguous.query_length, 128u);
    EXPECT_EQ(contiguous.full_context_length, 256u);
    EXPECT_EQ(contiguous.past_kv_length, 128u);
}

TEST(PyramidAttentionTest, ValidateAttentionSinkUsesPostSliceContextLength) {
    AttentionModelConfig cfg;
    cfg.query_len = 128;
    cfg.past_len = 128;
    cfg.with_attention_sink = true;
    auto model = build_isolated_attention_model(cfg);

    auto result = ov::npuw::function::validate_and_setup_pyramid_attention(model);

    ASSERT_TRUE(result.has_value());
    const auto& contiguous = get_contiguous_result(*result);
    EXPECT_EQ(contiguous.query_length, 128u);
    EXPECT_EQ(contiguous.full_context_length, 256u);
}

TEST(PyramidAttentionTest, AttentionSinkIsPreservedInPyramidVariants) {
    for (const auto& index_type : {ov::element::i32, ov::element::i64}) {
        SCOPED_TRACE(index_type.get_type_name());
        AttentionModelConfig cfg;
        cfg.query_len = 128;
        cfg.past_len = 128;
        cfg.with_attention_sink = true;
        cfg.sink_slice_index_type = index_type;
        auto model = build_isolated_attention_model(cfg);
        const auto original_pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);
        const auto original_slice = ov::as_type_ptr<ov::op::v8::Slice>(original_pattern.softmax_slice_node);
        ASSERT_TRUE(original_slice);

        auto pyramid = ov::npuw::function::PyramidAttention::from(model);

        ASSERT_TRUE(pyramid.has_value());
        std::vector<size_t> context_lengths;
        for (const auto& variant : pyramid->_models) {
            const auto inputs = variant->inputs();
            const auto sink_input = std::find_if(inputs.begin(), inputs.end(), [](const auto& input) {
                return input.get_names().count("sink.0") != 0;
            });
            EXPECT_NE(sink_input, inputs.end());
            const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(variant);
            ASSERT_TRUE(pattern.is_valid());
            const auto sink_slice = ov::as_type_ptr<ov::op::v8::Slice>(pattern.softmax_slice_node);
            ASSERT_TRUE(sink_slice);
            const auto end = ov::as_type_ptr<ov::op::v0::Constant>(sink_slice->input_value(2).get_node_shared_ptr());
            ASSERT_TRUE(end);
            EXPECT_EQ(end->get_element_type(), index_type);
            const size_t context_length = sink_slice->get_output_shape(0).back();
            const auto end_values = end->cast_vector<int64_t>();
            ASSERT_EQ(end_values.size(), 1u);
            EXPECT_TRUE(end_values.front() == -1 || end_values.front() == static_cast<int64_t>(context_length));
            context_lengths.push_back(context_length);
            EXPECT_EQ(pattern.softmax_node->get_output_shape(0).back(), context_length + 1);
            EXPECT_EQ(pattern.matmul2_node->get_input_shape(1)[2], context_length);
        }
        EXPECT_EQ(context_lengths, (std::vector<size_t>{128, 256}));
        const auto original_end =
            ov::as_type_ptr<ov::op::v0::Constant>(original_slice->input_value(2).get_node_shared_ptr());
        ASSERT_TRUE(original_end);
        EXPECT_EQ(original_end->cast_vector<int64_t>(), std::vector<int64_t>{256});
    }
}

TEST(PyramidAttentionTest, AttentionSinkPyramidNormalizesUnsignedAndFoldableSliceEnds) {
    for (const bool fold_end : {false, true}) {
        SCOPED_TRACE(fold_end);
        AttentionModelConfig cfg;
        cfg.query_len = 128;
        cfg.past_len = 128;
        cfg.with_attention_sink = true;
        auto model = build_isolated_attention_model(cfg);
        const auto pattern = ov::npuw::util::find_sdpa_pattern_nodes(model);
        const auto slice = ov::as_type_ptr<ov::op::v8::Slice>(pattern.softmax_slice_node);
        ASSERT_TRUE(slice);
        auto unsigned_end = ov::op::v0::Constant::create(ov::element::u32, ov::Shape{1}, {256});
        ov::Output<ov::Node> end = unsigned_end;
        if (fold_end) {
            end = std::make_shared<ov::op::v0::Convert>(unsigned_end, ov::element::i64);
        }
        slice->input(2).replace_source_output(end);
        model->validate_nodes_and_infer_types();

        auto pyramid = ov::npuw::function::PyramidAttention::from(model);

        ASSERT_TRUE(pyramid);
        ASSERT_EQ(pyramid->_models.size(), 2u);
        const auto smaller_pattern = ov::npuw::util::find_sdpa_pattern_nodes(pyramid->_models.front());
        ASSERT_TRUE(smaller_pattern.is_valid());
        const auto smaller_slice = ov::as_type_ptr<ov::op::v8::Slice>(smaller_pattern.softmax_slice_node);
        ASSERT_TRUE(smaller_slice);
        const auto smaller_end =
            ov::as_type_ptr<ov::op::v0::Constant>(smaller_slice->input_value(2).get_node_shared_ptr());
        ASSERT_TRUE(smaller_end);
        EXPECT_EQ(smaller_end->get_element_type(), ov::element::i64);
        EXPECT_EQ(smaller_end->cast_vector<int64_t>(), std::vector<int64_t>{-1});
        EXPECT_EQ(smaller_slice->get_output_shape(0).back(), 128u);
        EXPECT_EQ(slice->input_value(2), end);
    }
}

// --- Tests for process_pyramid_model ---

TEST(PyramidAttentionTest, ProcessPyramidModelSucceedsForGenerateCase) {
    // Generate case: query_len=1, past_len=63, context=64
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 63;
    auto model = build_isolated_attention_model(cfg);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(model);
    ASSERT_TRUE(validation.has_value());
    const auto& contiguous = get_contiguous_result(*validation);

    // Process pyramid model for model_idx=0 (smallest pyramid)
    // pyramid_step=1024 for generate, but full_context=64, so use step that fits
    const size_t pyramid_step = 32;
    const size_t model_idx = 0;

    auto result = ov::npuw::function::process_pyramid_model(model,
                                                            model_idx,
                                                            pyramid_step,
                                                            contiguous.query_length,
                                                            contiguous.past_kv_length,
                                                            contiguous.full_context_length,
                                                            contiguous.past_key_sequence_dims,
                                                            contiguous.past_value_sequence_dims);

    ASSERT_TRUE(result.has_value());
    ASSERT_TRUE(result->is_valid());
    EXPECT_NE(result->model, nullptr);

    // The cloned model should have been reshaped
    // For generate: current_context = (0+1)*32 + (64-1-63) = 32
    //              current_past = 32 - 1 = 31
    // Verify past_key parameter was reshaped to past_len=31
    for (const auto& param : result->model->get_parameters()) {
        const auto& name = param->get_friendly_name();
        if (ov::npuw::util::isPastKeyValuesKey(name) || ov::npuw::util::isPastKeyValuesValue(name)) {
            EXPECT_EQ(param->get_shape()[2], 31u) << "Parameter " << name << " sequence dim should be 31";
        }
    }
}

TEST(PyramidAttentionTest, ProcessPyramidModelSucceedsForPrefillCase) {
    // Prefill case: query_len=128, past_len=128, context=256
    AttentionModelConfig cfg;
    cfg.query_len = 128;
    cfg.past_len = 128;
    auto model = build_isolated_attention_model(cfg);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(model);
    ASSERT_TRUE(validation.has_value());
    const auto& contiguous = get_contiguous_result(*validation);

    // For prefill: pyramid_step = query_length = 128
    const size_t pyramid_step = 128;
    const size_t model_idx = 0;

    auto result = ov::npuw::function::process_pyramid_model(model,
                                                            model_idx,
                                                            pyramid_step,
                                                            contiguous.query_length,
                                                            contiguous.past_kv_length,
                                                            contiguous.full_context_length,
                                                            contiguous.past_key_sequence_dims,
                                                            contiguous.past_value_sequence_dims);

    ASSERT_TRUE(result.has_value());
    ASSERT_TRUE(result->is_valid());

    // For prefill: current_context = (0+1)*128 = 128
    //             current_past = 128 - 128 = 0
    // Past KV params should be reshaped to past_len=0
    for (const auto& param : result->model->get_parameters()) {
        const auto& name = param->get_friendly_name();
        if (ov::npuw::util::isPastKeyValuesKey(name) || ov::npuw::util::isPastKeyValuesValue(name)) {
            EXPECT_EQ(param->get_shape()[2], 0u) << "Parameter " << name << " sequence dim should be 0";
        }
    }
}

TEST(PyramidAttentionTest, PrefillSpecializesBothKVReshapeSequenceAxes) {
    for (const auto& [query_len, past_len] : {std::pair<size_t, size_t>{64, 128}, {128, 128}}) {
        const size_t full_context = query_len + past_len;
        SCOPED_TRACE("full context: " + std::to_string(full_context));
        auto model = build_reshaped_attention_model(query_len, past_len, full_context);
        auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(model);
        ASSERT_TRUE(validation.has_value());
        const auto& info = get_contiguous_result(*validation);

        auto variant = ov::npuw::function::process_pyramid_model(model,
                                                                 0,
                                                                 query_len,
                                                                 info.query_length,
                                                                 info.past_kv_length,
                                                                 info.full_context_length,
                                                                 info.past_key_sequence_dims,
                                                                 info.past_value_sequence_dims);
        ASSERT_TRUE(variant.has_value());
        EXPECT_EQ(variant->model->output(0).get_shape(), (ov::Shape{1, 8, query_len, full_context}));
        size_t patched_reshapes = 0;
        for (const auto& op : variant->model->get_ordered_ops()) {
            auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(op);
            if (!reshape) {
                continue;
            }
            if (reshape->get_friendly_name() == "key_reshape") {
                EXPECT_EQ(reshape->get_output_shape(0), (ov::Shape{1, 8, query_len, full_context}));
                ++patched_reshapes;
            } else if (reshape->get_friendly_name() == "value_reshape") {
                EXPECT_EQ(reshape->get_output_shape(0), (ov::Shape{1, 8, full_context, query_len}));
                ++patched_reshapes;
            }
        }
        EXPECT_EQ(patched_reshapes, 2u);
    }
}

TEST(PyramidAttentionTest, BlockPrefillSpecializesBothKVReshapeSequenceAxes) {
    constexpr size_t query_len = 64;
    constexpr size_t past_len = 128;
    constexpr size_t head_dim = 16;
    constexpr size_t block_size = query_len;
    constexpr size_t expected_context_length = 2 * query_len;

    auto model = build_reshaped_attention_model(query_len, past_len, head_dim);
    // V is stored as [B, H, D, S], so its sequence axis is 3 in this fixture.
    auto block_model = apply_split_kvcache_into_blocks(model, block_size, /*v_transposed=*/true);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(block_model);
    ASSERT_TRUE(validation.has_value());
    const auto& info = get_block_result(*validation);
    ASSERT_EQ(info.query_length, query_len);
    ASSERT_EQ(info.past_kv_length, past_len);
    ASSERT_EQ(info.full_context_length, query_len + past_len);

    // Variant 1 retains one 64-token past block and the 64-token present KV.
    auto variant = ov::npuw::function::process_pyramid_model(block_model,
                                                             1,
                                                             block_size,
                                                             info.query_length,
                                                             info.past_kv_length,
                                                             info.full_context_length,
                                                             {},
                                                             {},
                                                             true);
    ASSERT_TRUE(variant.has_value());
    EXPECT_EQ(variant->attention.context_len(), expected_context_length);

    size_t patched_reshapes = 0;
    for (const auto& op : variant->model->get_ordered_ops()) {
        auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(op);
        if (!reshape) {
            continue;
        }
        if (reshape->get_friendly_name() == "key_reshape") {
            EXPECT_EQ(reshape->get_output_shape(0), (ov::Shape{1, 8, expected_context_length, head_dim}));
            ++patched_reshapes;
        } else if (reshape->get_friendly_name() == "value_reshape") {
            EXPECT_EQ(reshape->get_output_shape(0), (ov::Shape{1, 8, head_dim, expected_context_length}));
            ++patched_reshapes;
        }
    }
    EXPECT_EQ(patched_reshapes, 2u);
}

TEST(PyramidAttentionTest, ProcessPyramidModelProducesCorrectAttentionInfo) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 63;
    auto model = build_isolated_attention_model(cfg);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(model);
    ASSERT_TRUE(validation.has_value());
    const auto& contiguous = get_contiguous_result(*validation);

    const size_t pyramid_step = 32;
    auto result = ov::npuw::function::process_pyramid_model(model,
                                                            0,
                                                            pyramid_step,
                                                            contiguous.query_length,
                                                            contiguous.past_kv_length,
                                                            contiguous.full_context_length,
                                                            contiguous.past_key_sequence_dims,
                                                            contiguous.past_value_sequence_dims);

    ASSERT_TRUE(result.has_value());

    // Attention should have mask and KV inputs
    EXPECT_NE(result->attention._mask, nullptr);
    EXPECT_FALSE(result->attention._inputs.empty());
    // Each layer contributes 1 key + 1 value param = 2 inputs for 1 layer
    EXPECT_EQ(result->attention._inputs.size(), 2u);

    // Mask shape should reflect new context length
    // For generate: current_context = 32 + 0 = 32
    EXPECT_EQ(result->attention._mask_shape[3], 32u);
}

TEST(PyramidAttentionTest, ProcessPyramidModelClonesAndDoesNotModifyOriginal) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 63;
    auto model = build_isolated_attention_model(cfg);

    // Record original shapes
    std::map<std::string, ov::Shape> original_shapes;
    for (const auto& param : model->get_parameters()) {
        original_shapes[param->get_friendly_name()] = param->get_shape();
    }

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(model);
    ASSERT_TRUE(validation.has_value());
    const auto& contiguous = get_contiguous_result(*validation);

    auto result = ov::npuw::function::process_pyramid_model(model,
                                                            0,
                                                            32,
                                                            contiguous.query_length,
                                                            contiguous.past_kv_length,
                                                            contiguous.full_context_length,
                                                            contiguous.past_key_sequence_dims,
                                                            contiguous.past_value_sequence_dims);

    ASSERT_TRUE(result.has_value());

    // Original model shapes must be unchanged
    for (const auto& param : model->get_parameters()) {
        EXPECT_EQ(param->get_shape(), original_shapes.at(param->get_friendly_name()))
            << "Original model parameter " << param->get_friendly_name() << " was modified";
    }
}

TEST(PyramidAttentionTest, ProcessMultiplePyramidModelsProducesGrowingContextLengths) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 127;  // context = 128, step = 32 -> 4 models
    auto model = build_isolated_attention_model(cfg);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(model);
    ASSERT_TRUE(validation.has_value());
    const auto& contiguous = get_contiguous_result(*validation);

    const size_t pyramid_step = 32;
    const size_t num_models = contiguous.full_context_length / pyramid_step;
    ASSERT_EQ(num_models, 4u);

    std::vector<size_t> context_lengths;
    for (size_t i = 0; i < num_models - 1; ++i) {
        auto result = ov::npuw::function::process_pyramid_model(model,
                                                                i,
                                                                pyramid_step,
                                                                contiguous.query_length,
                                                                contiguous.past_kv_length,
                                                                contiguous.full_context_length,
                                                                contiguous.past_key_sequence_dims,
                                                                contiguous.past_value_sequence_dims);
        ASSERT_TRUE(result.has_value()) << "Failed to process pyramid model " << i;
        context_lengths.push_back(result->attention.context_len());
    }
    // Last model uses original
    context_lengths.push_back(contiguous.full_context_length);

    // Context lengths should be strictly increasing
    for (size_t i = 1; i < context_lengths.size(); ++i) {
        EXPECT_GT(context_lengths[i], context_lengths[i - 1])
            << "Context length at index " << i << " should be greater than at " << (i - 1);
    }
}

// --- Tests for PyramidAttention::from ---

TEST(PyramidAttentionTest, FromSucceedsOnValidGenerateModel) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 2047;  // context = 2048, step = 1024 -> 2 models
    auto model = build_isolated_attention_model(cfg);

    auto pyramid = ov::npuw::function::PyramidAttention::from(model);

    ASSERT_TRUE(pyramid.has_value());
    EXPECT_TRUE(pyramid->is_valid());
    EXPECT_EQ(pyramid->_query_length, 1u);
    EXPECT_EQ(pyramid->_full_context_length, 2048u);
    EXPECT_EQ(pyramid->num_models(), 2u);
    EXPECT_EQ(pyramid->_models.size(), pyramid->_attentions.size());
}

TEST(PyramidAttentionTest, FromSucceedsOnValidPrefillModel) {
    AttentionModelConfig cfg;
    cfg.query_len = 128;
    cfg.past_len = 128;  // context = 256, step = 128 -> 2 models
    auto model = build_isolated_attention_model(cfg);

    auto pyramid = ov::npuw::function::PyramidAttention::from(model);

    ASSERT_TRUE(pyramid.has_value());
    EXPECT_TRUE(pyramid->is_valid());
    EXPECT_EQ(pyramid->_query_length, 128u);
    EXPECT_EQ(pyramid->_full_context_length, 256u);
    EXPECT_EQ(pyramid->num_models(), 2u);
}

// Regression test for num_models rounding: with a non-multiple full_context_length/pyramid_step
// (generate: 1536/1024), floor division would yield 1 model (no tiering at all), silently
// dropping the smaller intermediate tier.
TEST(PyramidAttentionTest, FromRoundsUpNumModelsForNonMultipleGenerateContext) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 1535;  // context = 1536, step = 1024 -> ceil(1536/1024) = 2 models
    auto model = build_isolated_attention_model(cfg);

    auto pyramid = ov::npuw::function::PyramidAttention::from(model);

    ASSERT_TRUE(pyramid.has_value());
    EXPECT_TRUE(pyramid->is_valid());
    EXPECT_EQ(pyramid->_full_context_length, 1536u);
    ASSERT_EQ(pyramid->num_models(), 2u);
    EXPECT_EQ(pyramid->_attentions[0].context_len(), 1024u);
    EXPECT_EQ(pyramid->_attentions[1].context_len(), 1536u);
}

// Same rounding check for prefill (pyramid_step == query_len): a past length that is not a
// multiple of query_len must still produce a rounded-up intermediate tier.
TEST(PyramidAttentionTest, FromRoundsUpNumModelsForNonMultiplePrefillContext) {
    AttentionModelConfig cfg;
    cfg.query_len = 128;
    cfg.past_len = 100;  // context = 228, step = 128 -> ceil(228/128) = 2 models
    auto model = build_isolated_attention_model(cfg);

    auto pyramid = ov::npuw::function::PyramidAttention::from(model);

    ASSERT_TRUE(pyramid.has_value());
    EXPECT_TRUE(pyramid->is_valid());
    EXPECT_EQ(pyramid->_full_context_length, 228u);
    ASSERT_EQ(pyramid->num_models(), 2u);
    EXPECT_EQ(pyramid->_attentions[0].context_len(), 128u);
    EXPECT_EQ(pyramid->_attentions[1].context_len(), 228u);
}

TEST(PyramidAttentionTest, FromReusesOriginalModelForLastPyramidModel) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 2047;
    auto model = build_isolated_attention_model(cfg);

    auto pyramid = ov::npuw::function::PyramidAttention::from(model);

    ASSERT_TRUE(pyramid.has_value());
    // The last model should be the original model pointer (optimization)
    EXPECT_EQ(pyramid->_models.back().get(), model.get());
}

// --- Tests for pyramid attention after KV cache compression (i8) ---

TEST(PyramidAttentionTest, ConvertKVCacheToI8AddsExtraParameters) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 2047;
    auto model = build_isolated_attention_model(cfg);

    const size_t params_before = model->get_parameters().size();

    ov::npuw::ConvertKVCacheToPrecision(ov::element::i8).run_on_model(model);

    // After i8 conversion, extra scale/zp parameters are added for dequantization
    EXPECT_GT(model->get_parameters().size(), params_before)
        << "ConvertKVCacheToPrecision(i8) should add dequantization parameters";

    // Verify the past_key parameter is now i8
    bool found_i8_key = false;
    for (const auto& param : model->get_parameters()) {
        if (ov::npuw::util::isPastKeyValuesKey(param->get_friendly_name())) {
            EXPECT_EQ(param->get_element_type(), ov::element::i8);
            found_i8_key = true;
        }
    }
    EXPECT_TRUE(found_i8_key);
}

TEST(PyramidAttentionTest, ValidateSucceedsAfterI8KVCacheConversion) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 2047;
    auto model = build_isolated_attention_model(cfg);

    // Apply i8 KV cache compression - inserts DQ nodes between past_kv and Concat
    ov::npuw::ConvertKVCacheToPrecision(ov::element::i8).run_on_model(model);

    // validate_and_setup_pyramid_attention should still find the SDPA pattern
    // because the Concat node is still present (DQ nodes are before Concat, not after)
    auto result = ov::npuw::function::validate_and_setup_pyramid_attention(model);

    ASSERT_TRUE(result.has_value()) << "SDPA pattern should be detectable after i8 KV cache conversion";
    const auto& contiguous = get_contiguous_result(*result);
    EXPECT_TRUE(contiguous.is_valid());
    EXPECT_EQ(contiguous.query_length, 1u);
    EXPECT_EQ(contiguous.full_context_length, 2048u);
    EXPECT_FALSE(contiguous.past_key_sequence_dims.empty());
    EXPECT_FALSE(contiguous.past_value_sequence_dims.empty());
}

TEST(PyramidAttentionTest, ProcessPyramidModelAfterI8KVCacheConversion) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 2047;
    auto model = build_isolated_attention_model(cfg);

    // Apply i8 KV cache compression
    ov::npuw::ConvertKVCacheToPrecision(ov::element::i8).run_on_model(model);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(model);
    ASSERT_TRUE(validation.has_value());
    const auto& contiguous = get_contiguous_result(*validation);

    const size_t pyramid_step = 1024;
    auto result = ov::npuw::function::process_pyramid_model(model,
                                                            0,
                                                            pyramid_step,
                                                            contiguous.query_length,
                                                            contiguous.past_kv_length,
                                                            contiguous.full_context_length,
                                                            contiguous.past_key_sequence_dims,
                                                            contiguous.past_value_sequence_dims);

    ASSERT_TRUE(result.has_value()) << "process_pyramid_model should succeed after i8 KV cache conversion";
}

TEST(PyramidAttentionTest, ProcessPyramidModelI8IncludesDQParamsInAttentionInputs) {
    struct CompressionCase {
        std::string config;
        size_t expected_key_dq_params;
        size_t expected_value_dq_params;
    };
    const std::vector<CompressionCase> compression_cases = {
        {"", 1u, 1u},
        {"KEY:ASYM:BY_TOKEN,VALUE:SYM:BY_TOKEN", 2u, 1u},
    };

    for (const auto& compression_case : compression_cases) {
        SCOPED_TRACE(compression_case.config);

        AttentionModelConfig cfg;
        cfg.query_len = 1;
        cfg.past_len = 2047;
        auto model = build_isolated_attention_model(cfg);

        ov::npuw::ConvertKVCacheToPrecision(ov::element::i8, false, compression_case.config).run_on_model(model);

        auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(model);
        ASSERT_TRUE(validation.has_value());
        const auto& contiguous = get_contiguous_result(*validation);

        const size_t pyramid_step = 1024;
        auto result = ov::npuw::function::process_pyramid_model(model,
                                                                0,
                                                                pyramid_step,
                                                                contiguous.query_length,
                                                                contiguous.past_kv_length,
                                                                contiguous.full_context_length,
                                                                contiguous.past_key_sequence_dims,
                                                                contiguous.past_value_sequence_dims);

        ASSERT_TRUE(result.has_value());
        const auto& inputs = result->attention._inputs;
        EXPECT_EQ(inputs.size(), 2u + compression_case.expected_key_dq_params + compression_case.expected_value_dq_params);

        size_t key_params = 0;
        size_t value_params = 0;
        size_t key_dq_params = 0;
        size_t value_dq_params = 0;
        for (const auto& input : inputs) {
            const auto& name = input.param->get_friendly_name();
            if (ov::npuw::util::isPastKeyValuesKeyContiguous(name).has_value()) {
                ++key_params;
            } else if (ov::npuw::util::isPastKeyValuesValueContiguous(name).has_value()) {
                ++value_params;
            } else if (ov::npuw::util::isDQScaleOrZPKey(name)) {
                ++key_dq_params;
            } else if (ov::npuw::util::isDQScaleOrZPValue(name)) {
                ++value_dq_params;
            } else {
                ADD_FAILURE() << "Unexpected attention input: " << name;
            }
            EXPECT_EQ(input.dim, 2u) << "Unexpected sequence dimension for " << name;
        }

        EXPECT_EQ(key_params, 1u);
        EXPECT_EQ(value_params, 1u);
        EXPECT_EQ(key_dq_params, compression_case.expected_key_dq_params);
        EXPECT_EQ(value_dq_params, compression_case.expected_value_dq_params);
    }
}

TEST(PyramidAttentionTest, ProcessPyramidModelI8ReshapesDQParamsCorrectly) {
    AttentionModelConfig cfg;
    cfg.query_len = 128;
    cfg.past_len = 128;
    auto model = build_isolated_attention_model(cfg);

    ov::npuw::ConvertKVCacheToPrecision(ov::element::i8).run_on_model(model);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(model);
    ASSERT_TRUE(validation.has_value());
    const auto& contiguous = get_contiguous_result(*validation);

    // Prefill pyramid_00: current_context = 128, current_past = 0
    const size_t pyramid_step = 128;
    auto result = ov::npuw::function::process_pyramid_model(model,
                                                            0,
                                                            pyramid_step,
                                                            contiguous.query_length,
                                                            contiguous.past_kv_length,
                                                            contiguous.full_context_length,
                                                            contiguous.past_key_sequence_dims,
                                                            contiguous.past_value_sequence_dims);

    ASSERT_TRUE(result.has_value());

    // Verify DQ params were reshaped to match pyramid level's past_len=0
    for (const auto& param : result->model->get_parameters()) {
        const auto& name = param->get_friendly_name();
        if (ov::npuw::util::isDQScaleOrZPKey(name)) {
            // Key DQ params: seq dim is 2 → should be 0 for first pyramid level
            EXPECT_EQ(param->get_shape()[2], 0u) << "DQ key param " << name << " seq dim should be 0";
        } else if (ov::npuw::util::isDQScaleOrZPValue(name)) {
            // Value DQ params: seq dim is 2 → should be 0 for first pyramid level
            EXPECT_EQ(param->get_shape()[2], 0u) << "DQ value param " << name << " seq dim should be 0";
        }
    }
}

TEST(PyramidAttentionTest, FromI8ModelIncludesDQParamsInCompiledAttentionInfos) {
    const auto check_compiled_info = [](const std::string& compression_config,
                                        size_t expected_key_dq_params,
                                        size_t expected_value_dq_params) {
        AttentionModelConfig cfg;
        cfg.query_len = 1;
        cfg.past_len = 2047;
        auto model = build_isolated_attention_model(cfg);

        ov::npuw::ConvertKVCacheToPrecision(ov::element::i8, false, compression_config).run_on_model(model);

        auto pyramid = ov::npuw::function::PyramidAttention::from(model);
        ASSERT_TRUE(pyramid.has_value());
        ASSERT_EQ(pyramid->num_models(), 2u);

        auto compiled_pyramid = ov::npuw::compiled::PyramidAttention::make(*pyramid);
        auto contiguous = std::dynamic_pointer_cast<ov::npuw::compiled::PyramidAttentionContiguous>(compiled_pyramid);
        ASSERT_NE(contiguous, nullptr);
        ASSERT_EQ(contiguous->_attention_infos.size(), pyramid->num_models());

        for (size_t i = 0; i < pyramid->num_models(); ++i) {
            const auto& params = pyramid->_models[i]->get_parameters();
            const auto& info = contiguous->_attention_infos[i];
            EXPECT_EQ(info.params.size(), 2u + expected_key_dq_params + expected_value_dq_params)
                << "Pyramid model " << i << " must include KV and DQ inputs";

            size_t key_params = 0;
            size_t value_params = 0;
            size_t key_dq_params = 0;
            size_t value_dq_params = 0;
            for (const auto& param_info : info.params) {
                ASSERT_LT(param_info.idx, params.size());
                const auto& name = params[param_info.idx]->get_friendly_name();
                if (ov::npuw::util::isPastKeyValuesKeyContiguous(name).has_value()) {
                    ++key_params;
                } else if (ov::npuw::util::isPastKeyValuesValueContiguous(name).has_value()) {
                    ++value_params;
                } else if (ov::npuw::util::isDQScaleOrZPKey(name)) {
                    ++key_dq_params;
                } else if (ov::npuw::util::isDQScaleOrZPValue(name)) {
                    ++value_dq_params;
                } else {
                    ADD_FAILURE() << "Unexpected compiled attention parameter: " << name;
                }
                EXPECT_EQ(param_info.dim, 2u) << "Unexpected sequence dimension for " << name;
            }

            EXPECT_EQ(key_params, 1u);
            EXPECT_EQ(value_params, 1u);
            EXPECT_EQ(key_dq_params, expected_key_dq_params);
            EXPECT_EQ(value_dq_params, expected_value_dq_params);
        }
    };

    // The default symmetric mode adds one scale per KV tensor.
    check_compiled_info("", 1u, 1u);
    // Asymmetric mode also exposes a zero-point for each KV tensor.
    check_compiled_info("KEY:ASYM:BY_TOKEN,VALUE:ASYM:BY_TOKEN", 2u, 2u);
}

// --- Tests for validate_and_setup_pyramid_attention (Block-Split KV Cache) ---
// Block-split mode uses block indices instead of contiguous sequence dimensions.
// This mode is used when KV cache is split into independent blocks.

TEST(PyramidAttentionTest, DebugBlockModeTransformation) {
    // Debug test to verify SplitKVCacheIntoBlocks transformation is applied
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 63;
    auto model = build_isolated_attention_model(cfg);

    auto block_model = apply_split_kvcache_into_blocks(model, 32);

    // Verify that block parameters exist
    bool found_block_0 = false, found_block_tail = false;
    size_t block_params = 0;
    for (const auto& param : block_model->get_parameters()) {
        const auto& name = param->get_friendly_name();
        if (name.find("_block_") != std::string::npos) {
            block_params++;
            if (name.find("_block_0") != std::string::npos)
                found_block_0 = true;
            if (name.find("_block_tail") != std::string::npos)
                found_block_tail = true;
        }
    }

    EXPECT_TRUE(found_block_0) << "Block 0 parameters not found after split";
    EXPECT_TRUE(found_block_tail) << "Block tail parameters not found after split";
    EXPECT_GE(block_params, 4u) << "Expected at least 4 block params (2 keys + 2 values), got " << block_params;

    // Verify that original contiguous parameters were removed
    for (const auto& param : block_model->get_parameters()) {
        const auto& name = param->get_friendly_name();
        EXPECT_NE(name, "past_key_values.0.key") << "Original key parameter should be removed";
        EXPECT_NE(name, "past_key_values.0.value") << "Original value parameter should be removed";
    }
}

TEST(PyramidAttentionTest, ValidateSucceedsOnBlockModeModel) {
    // Build model with block-structured KV cache
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 63;
    auto model = build_isolated_attention_model(cfg);

    // Apply SplitKVCacheIntoBlocks transformation to model
    auto block_model = apply_split_kvcache_into_blocks(model, 32);

    // After block split, model should validate and return PyramidValidationBlockResult
    auto result = ov::npuw::function::validate_and_setup_pyramid_attention(block_model);

    ASSERT_TRUE(result.has_value());
    const auto& block_result = get_block_result(*result);
    EXPECT_TRUE(block_result.is_valid());
}

TEST(PyramidAttentionTest, ValidateExtractsCorrectBlockIndicesForSingleLayer) {
    AttentionModelConfig cfg;
    cfg.query_len = 1;
    cfg.past_len = 31;
    auto model = build_isolated_attention_model(cfg);

    // Apply SplitKVCacheIntoBlocks transformation
    auto block_model = apply_split_kvcache_into_blocks(model, 32);

    auto result = ov::npuw::function::validate_and_setup_pyramid_attention(block_model);
    ASSERT_TRUE(result.has_value());
    const auto& block_result = get_block_result(*result);
    EXPECT_EQ(block_result.past_key_block_global_param_indices.size(), 1u);
    EXPECT_EQ(block_result.past_value_block_global_param_indices.size(), 1u);
}

// Regression test using real production values (query=1024, past_kv=3072, step=1024,
// 4 models): a regression to full_past_kv_length=0 would make every context length below
// wrong (too large), mis-sizing the tile models fed to the device.
TEST(PyramidAttentionTest, ProcessBlockModeMatchesReportedProductionScenario) {
    AttentionModelConfig cfg;
    cfg.query_len = 1024;
    cfg.past_len = 3072;
    auto model = build_isolated_attention_model(cfg);

    const uint32_t kv_step = 1024;
    auto block_model = apply_split_kvcache_into_blocks(model, kv_step);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(block_model);
    ASSERT_TRUE(validation.has_value());
    const auto& block_result = get_block_result(*validation);
    ASSERT_EQ(block_result.past_key_block_global_param_indices.size(), 3u);
    ASSERT_EQ(block_result.past_value_block_global_param_indices.size(), 3u);
    EXPECT_EQ(block_result.query_length, 1024u);
    EXPECT_EQ(block_result.full_context_length, 4096u);
    EXPECT_EQ(block_result.past_kv_length, 3072u);

    const size_t pyramid_step = 1024;
    const size_t num_models = block_result.full_context_length / pyramid_step;
    ASSERT_EQ(num_models, 4u);

    const std::vector<size_t> expected_context_lengths = {1024u, 2048u, 3072u};
    for (size_t model_idx = 0; model_idx < num_models - 1; ++model_idx) {
        auto result = ov::npuw::function::process_pyramid_model(block_model,
                                                                model_idx,
                                                                pyramid_step,
                                                                block_result.query_length,
                                                                block_result.past_kv_length,
                                                                block_result.full_context_length,
                                                                {},
                                                                {},
                                                                true);
        ASSERT_TRUE(result.has_value()) << "Failed to process pyramid model " << model_idx;
        EXPECT_EQ(result->attention.context_len(), expected_context_lengths[model_idx])
            << "Unexpected context length for model " << model_idx;
    }

    // End-to-end check: PyramidAttention::from() must reproduce the same context lengths.
    auto pyramid = ov::npuw::function::PyramidAttention::from(block_model);
    ASSERT_TRUE(pyramid.has_value());
    ASSERT_EQ(pyramid->num_models(), num_models);
    for (size_t model_idx = 0; model_idx < num_models - 1; ++model_idx) {
        EXPECT_EQ(pyramid->_attentions[model_idx].context_len(), expected_context_lengths[model_idx])
            << "Unexpected context length for model " << model_idx;
    }
    EXPECT_EQ(pyramid->_attentions.back().context_len(), block_result.full_context_length);
}

TEST(PyramidAttentionTest, ProcessPyramidModelSucceedsForBlockModePrefillCase) {
    AttentionModelConfig cfg;
    cfg.query_len = 128;
    cfg.past_len = 128;
    auto model = build_isolated_attention_model(cfg);

    // Apply SplitKVCacheIntoBlocks transformation
    auto block_model = apply_split_kvcache_into_blocks(model, 128);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(block_model);
    ASSERT_TRUE(validation.has_value());
    const auto& block_result = get_block_result(*validation);

    const size_t pyramid_step = 128;
    auto result = ov::npuw::function::process_pyramid_model(block_model,
                                                            0,
                                                            pyramid_step,
                                                            block_result.query_length,
                                                            0,
                                                            block_result.full_context_length,
                                                            {},
                                                            {},
                                                            true);

    ASSERT_TRUE(result.has_value());
    ASSERT_TRUE(result->is_valid());
}

TEST(PyramidAttentionTest, ProcessBlockModeModelClonesAndDoesNotModifyOriginal) {
    AttentionModelConfig cfg;
    cfg.query_len = 32;
    cfg.past_len = 64;
    auto model = build_isolated_attention_model(cfg);

    // Apply SplitKVCacheIntoBlocks transformation and record original state
    auto block_model = apply_split_kvcache_into_blocks(model, 32);
    std::vector<std::string> original_param_names;
    for (const auto& param : block_model->get_parameters()) {
        original_param_names.push_back(param->get_friendly_name());
    }

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(block_model);
    ASSERT_TRUE(validation.has_value());
    const auto& block_result = get_block_result(*validation);

    auto result = ov::npuw::function::process_pyramid_model(block_model,
                                                            0,
                                                            32,
                                                            block_result.query_length,
                                                            0,
                                                            block_result.full_context_length,
                                                            {},
                                                            {},
                                                            true);

    ASSERT_TRUE(result.has_value());
    // Original model parameters must not be modified by processing
    std::vector<std::string> current_param_names;
    for (const auto& param : block_model->get_parameters()) {
        current_param_names.push_back(param->get_friendly_name());
    }
    EXPECT_EQ(original_param_names, current_param_names);
}

TEST(PyramidAttentionTest, ProcessBlockModePyramidModelsProducesGrowingContextLengths) {
    AttentionModelConfig cfg;
    cfg.query_len = 32;
    cfg.past_len = 128;  // context = 128, step = 32 -> 4 models
    auto model = build_isolated_attention_model(cfg);

    // Apply SplitKVCacheIntoBlocks transformation
    auto block_model = apply_split_kvcache_into_blocks(model, 32);

    auto validation = ov::npuw::function::validate_and_setup_pyramid_attention(block_model);
    ASSERT_TRUE(validation.has_value());
    const auto& block_result = get_block_result(*validation);

    const size_t pyramid_step = 32;
    const size_t num_models = block_result.full_context_length / pyramid_step;
    ASSERT_EQ(num_models, 5u);  // context=160 (query_len=32 + past_len=128), step=32 -> 5 models

    std::vector<size_t> context_lengths;
    for (size_t i = 0; i < num_models - 1; ++i) {
        auto result = ov::npuw::function::process_pyramid_model(block_model,
                                                                i,
                                                                pyramid_step,
                                                                block_result.query_length,
                                                                0,
                                                                block_result.full_context_length,
                                                                {},
                                                                {},
                                                                true);
        ASSERT_TRUE(result.has_value()) << "Failed to process pyramid model " << i;
        context_lengths.push_back(result->attention.context_len());
    }
    // Last model uses original
    context_lengths.push_back(block_result.full_context_length);

    // Context lengths should be strictly increasing
    for (size_t i = 1; i < context_lengths.size(); ++i) {
        EXPECT_GT(context_lengths[i], context_lengths[i - 1])
            << "Context length at index " << i << " should be greater than at " << (i - 1);
    }
}

// --- Security regression tests: CWE-125 OOB read via attacker-controlled mask_idx ---
// Regression for: deserialized pyramid attention port indices must be validated against
// the compiled model's inputs().size() before use as vector subscripts.
//
// Each test below goes through the same production code path used in attn_subgraph.cpp:
//   export: orc::serialize(Stream::writer, PyramidAttentionContiguous)
//   import: make_pyramid_from_stream(Stream::reader, tag)  <- same call as attn_subgraph.cpp:1185
//   attach models, then call validate_port_indices() <- same call added to attn_subgraph.cpp

namespace {

// Minimal IPlugin stub needed to construct an ICompiledModel.
class NullPluginStub final : public ov::IPlugin {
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

// Minimal ICompiledModel stub that exposes the inputs of the wrapped ov::Model.
class StubCompiledModel final : public ov::ICompiledModel {
public:
    StubCompiledModel(const std::shared_ptr<ov::Model>& model, const std::shared_ptr<const ov::IPlugin>& plugin)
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

// Build a simple model with n_inputs parameters and return a compiled stub.
ov::SoPtr<ov::ICompiledModel> make_stub_model(size_t n_inputs, const std::shared_ptr<const ov::IPlugin>& plugin) {
    ov::ParameterVector params;
    for (size_t i = 0; i < n_inputs; ++i) {
        auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
        p->set_friendly_name("input_" + std::to_string(i));
        p->output(0).get_tensor().set_names({"input_" + std::to_string(i)});
        params.push_back(p);
    }
    auto result = std::make_shared<ov::op::v0::Result>(params[0]);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, params);
    return {std::make_shared<StubCompiledModel>(model, plugin), {}};
}

template <typename Pyramid>
std::shared_ptr<ov::npuw::compiled::PyramidAttention> import_pyramid_from_stream(Pyramid& src, uint8_t tag) {
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    {
        auto wstream = ov::npuw::orc::Stream::writer(ss);
        wstream & tag;
        ov::npuw::orc::serialize(wstream, src);
    }
    ss.seekg(0);
    auto rstream = ov::npuw::orc::Stream::reader(ss);
    uint8_t read_tag = 0u;
    rstream & read_tag;
    return ov::npuw::orc::make_pyramid_from_stream(rstream, read_tag);
}

void attach_compiled_models(std::shared_ptr<ov::npuw::compiled::PyramidAttention> pyramid,
                            std::initializer_list<size_t> model_input_sizes,
                            const std::shared_ptr<const ov::IPlugin>& plugin) {
    pyramid->_compiled_models.clear();
    for (const auto input_size : model_input_sizes) {
        pyramid->_compiled_models.push_back(make_stub_model(input_size, plugin));
    }
}

template <typename Pyramid>
void expect_invalid_port_indices_rejected(Pyramid& src,
                                          uint8_t tag,
                                          std::initializer_list<size_t> model_input_sizes,
                                          const std::string& case_name) {
    SCOPED_TRACE(case_name);
    auto pyramid = import_pyramid_from_stream(src, tag);
    ASSERT_NE(pyramid, nullptr);

    auto plugin = std::make_shared<NullPluginStub>();
    attach_compiled_models(pyramid, model_input_sizes, plugin);
    EXPECT_THROW(pyramid->validate_port_indices(), ov::Exception);
}

}  // namespace

TEST(PyramidAttentionTest, ValidPortIndicesPassValidation) {
    ov::npuw::compiled::PyramidAttentionContiguous src;
    src.original_query_length = 1;
    src.full_context_size = 64;
    src._context_lengths = {64};
    ov::npuw::compiled::PyramidAttentionContiguousInfo info;
    info.mask_idx_local = 2;
    info.params = {{1, 0}};
    src._attention_infos = {info};

    auto pyramid = import_pyramid_from_stream(src, 0u);
    ASSERT_NE(pyramid, nullptr);

    auto plugin = std::make_shared<NullPluginStub>();
    pyramid->_compiled_models = {make_stub_model(5, plugin)};

    EXPECT_NO_THROW(pyramid->validate_port_indices());
}

TEST(PyramidAttentionTest, MalformedSerializedPyramidStateIsRejectedOnDeserialize) {
    using ContigInfo = ov::npuw::compiled::PyramidAttentionContiguousInfo;

    auto plugin = std::make_shared<NullPluginStub>();
    auto stub_model = make_stub_model(3, plugin);

    auto src = std::make_shared<ov::npuw::compiled::PyramidAttentionContiguous>();
    src->original_query_length = 1;
    src->full_context_size = 64;
    src->_context_lengths = {64};
    ContigInfo info;
    info.mask_idx_local = 0xFF;
    src->_attention_infos = {info};
    src->_compiled_models = {stub_model};

    ov::npuw::v1::subgraphs::Context serialized_context;
    ov::npuw::attn::put_compiled_pyramid(serialized_context, src);

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    {
        auto stream = ov::npuw::s11n::Stream::writer(ss);
        ov::npuw::attn::serialize_compiled_state(serialized_context, stream, nullptr);
    }

    ss.seekg(0);
    ov::npuw::v1::subgraphs::Context restored_context;
    auto imported_model = make_stub_model(3, plugin);
    ov::npuw::s11n::SubmodelDeserializeCtx submodel_ctx(plugin, "CPU", imported_model);

    {
        auto stream = ov::npuw::s11n::Stream::reader(ss);
        EXPECT_THROW(ov::npuw::attn::serialize_compiled_state(restored_context, stream, &submodel_ctx), ov::Exception)
            << "Malformed serialized pyramid attention metadata must be rejected during deserialization";
    }
}

TEST(PyramidAttentionTest, ZeroModelPyramidStateIsRejectedOnDeserialize) {
    using ContigInfo = ov::npuw::compiled::PyramidAttentionContiguousInfo;

    // Craft a malformed serialized state directly so we test only deserialize-time
    // validation (num_models == 0 with non-empty attention metadata).
    ov::npuw::compiled::PyramidAttentionContiguous src;
    src.original_query_length = 1;
    src.full_context_size = 64;
    src._context_lengths = {64};
    ContigInfo info;
    info.mask_idx_local = 0;
    src._attention_infos = {info};

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    {
        auto stream = ov::npuw::s11n::Stream::writer(ss);

        std::optional<ov::npuw::compiled::Attention> dynamic;
        stream & dynamic;

        bool has_pyramid = true;
        stream & has_pyramid;
        uint8_t tag = 0u;
        stream & tag;
        ov::npuw::orc::serialize(stream, src);

        size_t num_models = 0;
        stream & num_models;

        std::optional<ov::npuw::compiled::HostFlashAttention> hfa;
        stream & hfa;
    }

    ss.seekg(0);
    ov::npuw::v1::subgraphs::Context restored_context;
    {
        auto stream = ov::npuw::s11n::Stream::reader(ss);
        try {
            ov::npuw::attn::serialize_compiled_state(restored_context, stream, nullptr);
            FAIL() << "Pyramid metadata with num_models == 0 must be rejected during deserialization";
        } catch (const ov::Exception& ex) {
            const std::string msg = ex.what();
            EXPECT_NE(msg.find("pyramid attention has no compiled models"), std::string::npos)
                << "Expected validate_port_indices zero-model rejection, got: " << msg;
        }
    }
}

TEST(PyramidAttentionTest, InvalidPortIndicesAreRejected) {
    using ContigInfo = ov::npuw::compiled::PyramidAttentionContiguousInfo;
    using BlockInfo = ov::npuw::compiled::PyramidAttentionBlockInfo;

    {
        ov::npuw::compiled::PyramidAttentionContiguous src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        ContigInfo info;
        info.mask_idx_local = 0xFF;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 0u, {3}, "mask_idx out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionContiguous src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        ContigInfo info;
        info.mask_idx_local = 0;
        info.params = {{0xFFFFFFFF, 0}};
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 0u, {3}, "param idx out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {0};
        src.past_value_block_global_param_indices = {0};
        BlockInfo info;
        info.mask_idx_local = 0xFF;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block mask idx out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {0, 1};
        src.past_value_block_global_param_indices = {0};
        BlockInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block global key/value length mismatch");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {7};
        src.past_value_block_global_param_indices = {0};
        BlockInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block key global idx out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {0};
        src.past_value_block_global_param_indices = {7};
        BlockInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block value global idx out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {0};
        src.past_value_block_global_param_indices = {0};
        BlockInfo info;
        info.mask_idx_local = 0;
        info.param_port_map = {{0, 0xFF}};
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block param_port_map value out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {0};
        src.past_value_block_global_param_indices = {0};
        BlockInfo info;
        info.mask_idx_local = 0;
        info.param_port_map = {{0, std::numeric_limits<size_t>::max()}};
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block param_port_map size_t::max value");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {0};
        src.past_value_block_global_param_indices = {0};
        BlockInfo info;
        info.mask_idx_local = 0;
        info.past_key_block_port_set = {0xFF};
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block key port_set element out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {0};
        src.past_value_block_global_param_indices = {0};
        BlockInfo info;
        info.mask_idx_local = 0;
        info.past_value_block_port_set = {0xFF};
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block value port_set element out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        BlockInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block empty global KV vectors");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock block;
        EXPECT_THROW(block.validate_port_indices(), ov::Exception);
        ov::npuw::compiled::PyramidAttentionContiguous contig;
        EXPECT_THROW(contig.validate_port_indices(), ov::Exception);
    }

    {
        ov::npuw::compiled::PyramidAttentionContiguous src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        ContigInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 0u, {3}, "contiguous context length count mismatch");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src.past_key_block_global_param_indices = {0};
        src.past_value_block_global_param_indices = {0};
        BlockInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block context length count mismatch");
    }

    {
        ov::npuw::compiled::PyramidAttentionContiguous src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.global_mask_idx = 0xFF;
        ContigInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 0u, {3}, "contiguous global_mask_idx out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {0};
        src.past_value_block_global_param_indices = {0};
        src.global_mask_idx = 0xFF;
        BlockInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 1u, {4}, "block global_mask_idx out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionContiguous src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        ContigInfo info;
        info.mask_idx_local = 0;
        info.params = {{0, 5}};
        src._attention_infos = {info};
        expect_invalid_port_indices_rejected(src, 0u, {3}, "contiguous param dim out of range");
    }

    {
        ov::npuw::compiled::PyramidAttentionBlock src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        src.past_key_block_global_param_indices = {0};
        src.past_value_block_global_param_indices = {0};
        BlockInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};

        auto pyramid = import_pyramid_from_stream(src, 1u);
        ASSERT_NE(pyramid, nullptr);

        // Keep model count aligned with _attention_infos, but make the main model null.
        pyramid->_compiled_models = {ov::SoPtr<ov::ICompiledModel>{}};
        EXPECT_THROW(pyramid->validate_port_indices(), ov::Exception);
    }

    {
        ov::npuw::compiled::PyramidAttentionContiguous src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        ContigInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};

        auto pyramid = import_pyramid_from_stream(src, 0u);
        ASSERT_NE(pyramid, nullptr);
        pyramid->_compiled_models = {ov::SoPtr<ov::ICompiledModel>{}};
        EXPECT_THROW(pyramid->validate_port_indices(), ov::Exception);
    }

    {
        ov::npuw::compiled::PyramidAttentionContiguous src;
        src.original_query_length = 1;
        src.full_context_size = 64;
        src._context_lengths = {64};
        ContigInfo info;
        info.mask_idx_local = 0;
        src._attention_infos = {info};
        // Model count mismatches the serialized attention info count.
        auto pyramid = import_pyramid_from_stream(src, 0u);
        ASSERT_NE(pyramid, nullptr);

        auto plugin = std::make_shared<NullPluginStub>();
        pyramid->_compiled_models = {make_stub_model(3, plugin), make_stub_model(3, plugin)};
        EXPECT_THROW(pyramid->validate_port_indices(), ov::Exception);
    }
}

// ---------------------------------------------------------------------------
// runtime::pyramid_attention::PositionIDs::find() shape matching
// ---------------------------------------------------------------------------
namespace {

// Minimal ISyncInferRequest: find() only reads get_inputs(), so no tensors are needed.
class PosIdsFakeInferRequest final : public ov::ISyncInferRequest {
public:
    explicit PosIdsFakeInferRequest(const std::shared_ptr<const ov::ICompiledModel>& cm) : ov::ISyncInferRequest(cm) {}

    void infer() override {}
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }
    void check_tensors() const override {}
};

// Builds a model with a single "position_ids" parameter of the given shape (plus a dummy
// output so the model is valid) and wraps it into a fake infer request usable by find().
std::shared_ptr<ov::ISyncInferRequest> make_position_ids_request(const ov::Shape& position_ids_shape,
                                                                 const std::shared_ptr<const ov::IPlugin>& plugin) {
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, position_ids_shape);
    position_ids->set_friendly_name("position_ids");
    position_ids->output(0).get_tensor().set_names({"position_ids"});
    auto result = std::make_shared<ov::op::v0::Result>(position_ids);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{position_ids});

    auto compiled = std::make_shared<StubCompiledModel>(model, plugin);
    return std::make_shared<PosIdsFakeInferRequest>(compiled);
}

}  // namespace

TEST(PyramidAttentionPositionIdsFindTest, Matches1D) {
    ov::npuw::compiled::PyramidAttentionContiguous d;
    d.original_query_length = 16;
    auto plugin = std::make_shared<NullPluginStub>();
    auto rq = make_position_ids_request(ov::Shape{16}, plugin);
    EXPECT_NE(ov::npuw::runtime::pyramid_attention::PositionIDs::find(d, *rq), nullptr);
}

TEST(PyramidAttentionPositionIdsFindTest, Matches2D) {
    ov::npuw::compiled::PyramidAttentionContiguous d;
    d.original_query_length = 16;
    auto plugin = std::make_shared<NullPluginStub>();
    auto rq = make_position_ids_request(ov::Shape{1, 16}, plugin);
    EXPECT_NE(ov::npuw::runtime::pyramid_attention::PositionIDs::find(d, *rq), nullptr);
}

// Qwen2.5-VL mrope layout: [3, 1, seq_len].
TEST(PyramidAttentionPositionIdsFindTest, Matches3DMropeThreeSections) {
    ov::npuw::compiled::PyramidAttentionContiguous d;
    d.original_query_length = 16;
    auto plugin = std::make_shared<NullPluginStub>();
    auto rq = make_position_ids_request(ov::Shape{3, 1, 16}, plugin);
    EXPECT_NE(ov::npuw::runtime::pyramid_attention::PositionIDs::find(d, *rq), nullptr);
}

// Qwen3.5-VL mrope layout: [4, 1, seq_len].
TEST(PyramidAttentionPositionIdsFindTest, Matches3DMropeFourSections) {
    ov::npuw::compiled::PyramidAttentionContiguous d;
    d.original_query_length = 16;
    auto plugin = std::make_shared<NullPluginStub>();
    auto rq = make_position_ids_request(ov::Shape{4, 1, 16}, plugin);
    EXPECT_NE(ov::npuw::runtime::pyramid_attention::PositionIDs::find(d, *rq), nullptr);
}

TEST(PyramidAttentionPositionIdsFindTest, RejectsNonUnitBatchDimIn3D) {
    ov::npuw::compiled::PyramidAttentionContiguous d;
    d.original_query_length = 16;
    auto plugin = std::make_shared<NullPluginStub>();
    auto rq = make_position_ids_request(ov::Shape{3, 2, 16}, plugin);
    EXPECT_EQ(ov::npuw::runtime::pyramid_attention::PositionIDs::find(d, *rq), nullptr);
}

}  // namespace
