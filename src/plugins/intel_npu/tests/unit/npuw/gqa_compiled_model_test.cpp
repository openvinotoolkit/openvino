// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gqa_compiled_model.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "gqa_compiled_model.hpp"
#include "intel_npu/config/npuw.hpp"
#include "llm_test_helpers.hpp"
#include "npuw_transformations/reshape_to_static_gqa.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/codec_xor.hpp"
#include "openvino/util/file_util.hpp"
#include "serialization.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icompiled_model.hpp"
#include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#include "util.hpp"

namespace {

using ov::test::npuw::build_llm_test_model;
using ov::test::npuw::MockSubCompiledModel;
using ov::test::npuw::NullPlugin;

template <class Op>
std::size_t count_ops(const std::shared_ptr<ov::Model>& model) {
    const auto ops = model->get_ops();
    return std::count_if(ops.begin(), ops.end(), [](const auto& op) {
        return ov::is_type<Op>(op);
    });
}

std::shared_ptr<ov::Model> build_group_query_attention_model() {
    auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 1, 16});
    auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
    auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
    auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 8, 16});
    auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 8, 16});
    auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});

    auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(
        ov::OutputVector{query, key, value, past_key, past_value, seqlens_k, total_sequence_length},
        4,
        2,
        0.0f,
        false,
        false);

    ov::ResultVector results = {std::make_shared<ov::op::v0::Result>(gqa->output(0)),
                                std::make_shared<ov::op::v0::Result>(gqa->output(1)),
                                std::make_shared<ov::op::v0::Result>(gqa->output(2))};
    ov::ParameterVector params = {query, key, value, past_key, past_value, seqlens_k, total_sequence_length};
    return std::make_shared<ov::Model>(results, params, "gqa_model");
}

// Builds a model with a well-formed GQA op plus the surrounding transformer traits
// (activation input, position_ids, named past/present KV cache Parameters/Results)
// that supports() looks for. `position_signal` picks between an explicit `position_ids`
// Parameter (V1) or a `past_seq_len`/`total_seq_len` pair with no position_ids input (V0).
enum class PositionSignal {
    PositionIds,
    SeqLenPair,
};

std::shared_ptr<ov::Model> build_full_gqa_transformer_model(
    int64_t num_heads = 4,
    int64_t kv_num_heads = 2,
    bool do_rotary = true,
    PositionSignal position_signal = PositionSignal::PositionIds,
    bool with_2bit_weights = false) {
    // Shaped {1, num_heads, 16} so it Unsqueeze's below into QUERY's {1, num_heads, 1, 16}
    // without a volume mismatch -- identify_case() requires this Parameter to be
    // data-connected to the GQA op, not just present by name.
    auto input_hidden_states =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, static_cast<size_t>(num_heads), 16});
    input_hidden_states->set_friendly_name("input_hidden_states");
    auto query_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {2});
    auto query = std::make_shared<ov::op::v0::Unsqueeze>(input_hidden_states, query_axis);

    std::shared_ptr<ov::op::v0::Parameter> position_ids;
    if (position_signal == PositionSignal::PositionIds) {
        position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 4});
        position_ids->set_friendly_name("position_ids");
    }

    auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                       ov::Shape{1, static_cast<size_t>(kv_num_heads), 1, 16});
    auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                         ov::Shape{1, static_cast<size_t>(kv_num_heads), 1, 16});
    auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                            ov::Shape{1, static_cast<size_t>(kv_num_heads), 8, 16});
    past_key->set_friendly_name("past_keys_0");
    auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                              ov::Shape{1, static_cast<size_t>(kv_num_heads), 8, 16});
    past_value->set_friendly_name("past_values_0");
    auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    if (position_signal == PositionSignal::SeqLenPair) {
        // V0 wiring: no position_ids input; seqlens_k/total_sequence_length double as the
        // "past_seq_len"/"total_seq_len" naming evidence.
        seqlens_k->set_friendly_name("past_seq_len");
        total_sequence_length->set_friendly_name("total_seq_len");
    }
    auto cos_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});
    auto sin_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});

    ov::OutputVector
        gqa_inputs{query, key, value, past_key, past_value, seqlens_k, total_sequence_length, cos_cache, sin_cache};
    if (position_ids) {
        // POSITION_IDS (index 9) -- wiring it here is what identify_case() requires as evidence.
        gqa_inputs.push_back(position_ids);
    }
    auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(gqa_inputs,
                                                                       num_heads,
                                                                       kv_num_heads,
                                                                       0.0f,
                                                                       do_rotary,
                                                                       false);

    auto present_key = std::make_shared<ov::op::v0::Result>(gqa->output(1));
    present_key->set_friendly_name("present_keys_0");
    auto present_value = std::make_shared<ov::op::v0::Result>(gqa->output(2));
    present_value->set_friendly_name("present_values_0");

    ov::ResultVector results = {std::make_shared<ov::op::v0::Result>(gqa->output(0)), present_key, present_value};
    ov::ParameterVector params = {input_hidden_states};
    if (position_ids) {
        params.push_back(position_ids);
    }
    params.insert(params.end(),
                  {key, value, past_key, past_value, seqlens_k, total_sequence_length, cos_cache, sin_cache});
    if (with_2bit_weights) {
        // V2 models ship weights as 2-bit group-quantized (u2) Parameters. The GQA op
        // doesn't need to consume this directly; has_2bit_group_quantized_weights() just
        // scans the model's Parameters.
        auto quantized_weight = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{8, 16});
        quantized_weight->set_friendly_name("quantized_weight");
        params.push_back(quantized_weight);
    }
    return std::make_shared<ov::Model>(results, params, "gqa_full_transformer_model");
}

// Leaves past_key/past_value's KV-cache dimension dynamic at `axis` (2 plain [N,H,S,E],
// 3 transpose_v [N,H,E,S]) to exercise has_dynamic_max_seq_len()/prepare().
void make_kv_cache_dynamic(const std::shared_ptr<ov::Model>& model, size_t axis) {
    for (const auto& parameter : model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (name != "past_keys_0" && name != "past_values_0") {
            continue;
        }
        auto shape = parameter->get_partial_shape();
        shape[axis] = ov::Dimension::dynamic();
        parameter->set_partial_shape(shape);
    }
    model->validate_nodes_and_infer_types();
}

// Same wiring as build_full_gqa_transformer_model(), but with the KV-cache dimension left
// dynamic at `axis` to exercise has_dynamic_max_seq_len()/prepare().
std::shared_ptr<ov::Model> build_gqa_model_with_dynamic_kv_cache(size_t axis) {
    auto model = build_full_gqa_transformer_model();
    make_kv_cache_dynamic(model, axis);
    return model;
}

// Applies --transpose_v layout on value cache only (past_keys remains BNSH at axis 2,
// while past_values and/or present_values become BNHS with dynamic capacity at axis 3).
void apply_transpose_v_layout(const std::shared_ptr<ov::Model>& model,
                              bool transpose_input = true,
                              bool transpose_output = true,
                              const std::string& past_value_name = "past_values_0",
                              const std::string& present_value_name = "present_values_0") {
    auto perm = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
    if (transpose_input) {
        for (const auto& param : model->get_parameters()) {
            if (param->get_friendly_name() == past_value_name) {
                auto ps = param->get_partial_shape();
                std::swap(ps[2], ps[3]);
                param->set_partial_shape(ps);
                const auto targets = param->output(0).get_target_inputs();
                auto trans_in = std::make_shared<ov::op::v1::Transpose>(param, perm);
                for (const auto& target : targets) {
                    target.replace_source_output(trans_in->output(0));
                }
            }
        }
    }
    if (transpose_output) {
        for (const auto& result : model->get_results()) {
            if (result->get_friendly_name() == present_value_name) {
                auto trans_out = std::make_shared<ov::op::v1::Transpose>(result->input_value(0), perm);
                result->input(0).replace_source_output(trans_out->output(0));
            }
        }
    }
    model->validate_nodes_and_infer_types();
}

// Same wiring, but with an extra `attention_mask` feeding ATTENTION_BIAS (index 10) with
// a dynamic last dimension, mirroring speculative-decode dumps. POSITION_IDS (index 9)
// is "not provided" via a zero-size Constant, matching the V0 wiring.
std::shared_ptr<ov::Model> build_gqa_model_with_dynamic_attention_bias(bool dynamic_kv_cache = false) {
    auto input_hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 16});
    input_hidden_states->set_friendly_name("input_hidden_states");

    auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 1, 16});
    auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
    auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});

    ov::PartialShape kv_shape{1, 2, 8, 16};
    if (dynamic_kv_cache) {
        kv_shape[2] = ov::Dimension::dynamic();
    }
    auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, kv_shape);
    past_key->set_friendly_name("past_keys_0");
    auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, kv_shape);
    past_value->set_friendly_name("past_values_0");

    auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    seqlens_k->set_friendly_name("past_seq_len");
    auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    total_sequence_length->set_friendly_name("total_seq_len");
    auto cos_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});
    auto sin_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});

    auto position_ids_placeholder = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{0}, {});
    auto attention_mask =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, 4, ov::Dimension::dynamic()});
    attention_mask->set_friendly_name("attention_mask");

    auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(ov::OutputVector{query,
                                                                                        key,
                                                                                        value,
                                                                                        past_key,
                                                                                        past_value,
                                                                                        seqlens_k,
                                                                                        total_sequence_length,
                                                                                        cos_cache,
                                                                                        sin_cache,
                                                                                        position_ids_placeholder,
                                                                                        attention_mask},
                                                                       4,
                                                                       2,
                                                                       0.0f,
                                                                       true,
                                                                       false);

    auto present_key = std::make_shared<ov::op::v0::Result>(gqa->output(1));
    present_key->set_friendly_name("present_keys_0");
    auto present_value = std::make_shared<ov::op::v0::Result>(gqa->output(2));
    present_value->set_friendly_name("present_values_0");

    ov::ResultVector results = {std::make_shared<ov::op::v0::Result>(gqa->output(0)), present_key, present_value};
    ov::ParameterVector params = {input_hidden_states,
                                  query,
                                  key,
                                  value,
                                  past_key,
                                  past_value,
                                  seqlens_k,
                                  total_sequence_length,
                                  cos_cache,
                                  sin_cache,
                                  attention_mask};
    auto model = std::make_shared<ov::Model>(results, params, "gqa_attention_bias_model");
    model->validate_nodes_and_infer_types();
    return model;
}

// Same wiring as build_gqa_model_with_dynamic_kv_cache(), but with sliding_window_cache=
// true -- a dynamic axis here must be pinned by ReshapeToStaticGQA to its own
// local_window_size-derived capacity, not the model-wide max_seq_len.
std::shared_ptr<ov::Model> build_gqa_model_with_sliding_window_cache(size_t axis, int64_t local_window_size = 6) {
    auto input_hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 16});
    input_hidden_states->set_friendly_name("input_hidden_states");
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 4});
    position_ids->set_friendly_name("position_ids");

    auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 1, 16});
    auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
    auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});

    ov::PartialShape kv_shape{1, 2, 8, 16};
    kv_shape[axis] = ov::Dimension::dynamic();
    auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, kv_shape);
    past_key->set_friendly_name("past_keys_0");
    auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, kv_shape);
    past_value->set_friendly_name("past_values_0");

    auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    auto cos_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});
    auto sin_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});

    auto gqa =
        std::make_shared<ov::op::internal::GroupQueryAttention>(ov::OutputVector{query,
                                                                                 key,
                                                                                 value,
                                                                                 past_key,
                                                                                 past_value,
                                                                                 seqlens_k,
                                                                                 total_sequence_length,
                                                                                 cos_cache,
                                                                                 sin_cache},
                                                                /*num_heads=*/4,
                                                                /*kv_num_heads=*/2,
                                                                /*scale=*/0.0f,
                                                                /*do_rotary=*/true,
                                                                /*rotary_interleaved=*/false,
                                                                /*kv_cache_bit_width=*/0,
                                                                ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                local_window_size,
                                                                /*sliding_window_cache=*/true);

    auto present_key = std::make_shared<ov::op::v0::Result>(gqa->output(1));
    present_key->set_friendly_name("present_keys_0");
    auto present_value = std::make_shared<ov::op::v0::Result>(gqa->output(2));
    present_value->set_friendly_name("present_values_0");

    ov::ResultVector results = {std::make_shared<ov::op::v0::Result>(gqa->output(0)), present_key, present_value};
    ov::ParameterVector params = {input_hidden_states,
                                  position_ids,
                                  query,
                                  key,
                                  value,
                                  past_key,
                                  past_value,
                                  seqlens_k,
                                  total_sequence_length,
                                  cos_cache,
                                  sin_cache};
    auto model = std::make_shared<ov::Model>(results, params, "gqa_sliding_window_cache_model");
    model->validate_nodes_and_infer_types();
    return model;
}

// Mirrors layer 30 of the Phi --transpose_v export: past_values_30 is BNHS and reaches
// PAST_VALUE through the exporter's "past_value_bnhs_to_bnsh" Transpose. `as_v2_model` adds the
// input_hidden_states activation and a u2 weight so identify_case() reports Case::V2.
std::shared_ptr<ov::Model> build_real_sliding_gqa_layer_with_transposed_value(size_t query_len,
                                                                              bool as_v2_model = false) {
    constexpr size_t num_heads = 40;
    constexpr size_t kv_num_heads = 10;
    constexpr size_t head_size = 128;
    constexpr size_t rotary_cache_len = 32768;
    constexpr int64_t local_window_size = 4095;

    ov::ParameterVector params;
    ov::Output<ov::Node> query;
    if (as_v2_model) {
        auto hidden_states =
            std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, query_len, num_heads * head_size});
        hidden_states->set_friendly_name("input_hidden_states");
        auto bshd = ov::op::v0::Constant::create(ov::element::i64,
                                                 ov::Shape{4},
                                                 std::vector<int64_t>{1,
                                                                      static_cast<int64_t>(query_len),
                                                                      static_cast<int64_t>(num_heads),
                                                                      static_cast<int64_t>(head_size)});
        auto reshaped = std::make_shared<ov::op::v1::Reshape>(hidden_states, bshd, false);
        auto bshd_to_bhsd = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        query = std::make_shared<ov::op::v1::Transpose>(reshaped, bshd_to_bhsd);
        auto quantized_weight = std::make_shared<ov::op::v0::Parameter>(ov::element::u2, ov::Shape{8, 16});
        quantized_weight->set_friendly_name("quantized_weight");
        params = {hidden_states, quantized_weight};
    } else {
        auto query_param =
            std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, num_heads, query_len, head_size});
        query_param->set_friendly_name("query_30");
        query = query_param;
        params = {query_param};
    }
    auto key =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, kv_num_heads, query_len, head_size});
    key->set_friendly_name("key_30");
    auto value =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, kv_num_heads, query_len, head_size});
    value->set_friendly_name("value_30");

    auto past_key =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                ov::PartialShape{1, kv_num_heads, ov::Dimension::dynamic(), head_size});
    past_key->set_friendly_name("past_keys_30");
    auto past_value =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                ov::PartialShape{1, kv_num_heads, head_size, ov::Dimension::dynamic()});
    past_value->set_friendly_name("past_values_30");
    auto bnhs_to_bnsh = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
    auto past_value_bnsh = std::make_shared<ov::op::v1::Transpose>(past_value, bnhs_to_bnsh);
    past_value_bnsh->set_friendly_name("/model/layers.30/self_attn/GroupQueryAttention/past_value_bnhs_to_bnsh");

    auto past_seq_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 1});
    past_seq_len->set_friendly_name("past_seq_len");
    auto total_seq_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    total_seq_len->set_friendly_name("total_seq_len");
    auto cos_cache =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{rotary_cache_len, head_size / 2});
    cos_cache->set_friendly_name("cos_cache");
    auto sin_cache =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{rotary_cache_len, head_size / 2});
    sin_cache->set_friendly_name("sin_cache");

    auto gqa =
        std::make_shared<ov::op::internal::GroupQueryAttention>(ov::OutputVector{query,
                                                                                 key,
                                                                                 value,
                                                                                 past_key,
                                                                                 past_value_bnsh,
                                                                                 past_seq_len,
                                                                                 total_seq_len,
                                                                                 cos_cache,
                                                                                 sin_cache},
                                                                static_cast<int64_t>(num_heads),
                                                                static_cast<int64_t>(kv_num_heads),
                                                                /*scale=*/0.0f,
                                                                /*do_rotary=*/true,
                                                                /*rotary_interleaved=*/false,
                                                                /*kv_cache_bit_width=*/0,
                                                                ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                local_window_size,
                                                                /*sliding_window_cache=*/true);
    gqa->set_friendly_name("present_keys_30");

    auto attention_output = std::make_shared<ov::op::v0::Result>(gqa->output(0));
    attention_output->set_friendly_name("/model/layers.30/self_attn/GroupQueryAttention_output_0");
    auto present_key = std::make_shared<ov::op::v0::Result>(gqa->output(1));
    present_key->set_friendly_name("present_keys_30");
    auto bnsh_to_bnhs = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
    auto present_value_bnhs = std::make_shared<ov::op::v1::Transpose>(gqa->output(2), bnsh_to_bnhs);
    auto present_value = std::make_shared<ov::op::v0::Result>(present_value_bnhs);
    present_value->set_friendly_name("present_values_30");

    params.insert(params.end(), {key, value, past_key, past_value, past_seq_len, total_seq_len, cos_cache, sin_cache});
    auto model = std::make_shared<ov::Model>(ov::ResultVector{attention_output, present_key, present_value},
                                             params,
                                             "gqa_real_sliding_layer_30");
    model->validate_nodes_and_infer_types();
    return model;
}

ov::PartialShape parameter_shape(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_friendly_name() == name) {
            return parameter->get_partial_shape();
        }
    }
    OPENVINO_THROW("Parameter '", name, "' not found");
}

// A single model with TWO independent GQA layers sharing the same dynamic axis: a
// "global" layer (sliding_window_cache=false, should take the model-wide max_seq_len)
// and a "sliding" layer (sliding_window_cache=true, local_window_size=6, should get its
// own small capacity). Proves the two don't bleed into each other.
std::shared_ptr<ov::Model> build_gqa_model_with_mixed_global_and_sliding_layers() {
    auto make_layer = [](const std::string& suffix, bool sliding) {
        auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 1, 16});
        auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
        auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});

        auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                                ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
        past_key->set_friendly_name("past_keys_" + suffix);
        auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                                  ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
        past_value->set_friendly_name("past_values_" + suffix);

        auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
        auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
        auto cos_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});
        auto sin_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});

        auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(
            ov::OutputVector{query,
                             key,
                             value,
                             past_key,
                             past_value,
                             seqlens_k,
                             total_sequence_length,
                             cos_cache,
                             sin_cache},
            /*num_heads=*/4,
            /*kv_num_heads=*/2,
            /*scale=*/0.0f,
            /*do_rotary=*/true,
            /*rotary_interleaved=*/false,
            /*kv_cache_bit_width=*/0,
            ov::op::internal::GroupQueryAttentionQuantType::NONE,
            ov::op::internal::GroupQueryAttentionQuantType::NONE,
            /*local_window_size=*/sliding ? 6 : -1,
            /*sliding_window_cache=*/sliding);

        auto present_key = std::make_shared<ov::op::v0::Result>(gqa->output(1));
        present_key->set_friendly_name("present_keys_" + suffix);
        auto present_value = std::make_shared<ov::op::v0::Result>(gqa->output(2));
        present_value->set_friendly_name("present_values_" + suffix);

        ov::ResultVector layer_results = {std::make_shared<ov::op::v0::Result>(gqa->output(0)),
                                          present_key,
                                          present_value};
        ov::ParameterVector layer_params =
            {query, key, value, past_key, past_value, seqlens_k, total_sequence_length, cos_cache, sin_cache};
        return std::make_pair(layer_results, layer_params);
    };

    auto [global_results, global_params] = make_layer("global", /*sliding=*/false);
    auto [sliding_results, sliding_params] = make_layer("sliding", /*sliding=*/true);

    ov::ResultVector results = global_results;
    results.insert(results.end(), sliding_results.begin(), sliding_results.end());
    ov::ParameterVector params = global_params;
    params.insert(params.end(), sliding_params.begin(), sliding_params.end());

    auto model = std::make_shared<ov::Model>(results, params, "gqa_mixed_global_and_sliding_model");
    model->validate_nodes_and_infer_types();
    return model;
}

// Same two-layer wiring as build_gqa_model_with_mixed_global_and_sliding_layers(), but
// neither GQA op sets sliding_window_cache/local_window_size; instead the model carries
// rt_info["framework"]["sliding_window_layers"/"sliding_window_size"] (mirroring ONNX
// metadata_props). The "sliding" layer's query is wired via a real data dependency on the
// "global" layer's output, so topological op order matches layer numbering (0, 1, ...) --
// the same assumption index_gqa_layers() relies on. Unconnected branches would leave
// relative order implementation-defined and make this test flaky.
std::shared_ptr<ov::Model> build_gqa_model_with_rt_info_sliding_window_layers(size_t declared_sliding_window_size) {
    auto make_layer = [](const std::string& suffix, const ov::Output<ov::Node>& prev_attention_output) {
        ov::Output<ov::Node> query_input;
        auto query_param = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 1, 16});
        if (prev_attention_output.get_node()) {
            // Previous layer's output is [1, 1, 64]; reshape to [1, 4, 1, 16] and fold
            // into this layer's query so this GQA op depends on the previous one.
            auto reshaped_prev = std::make_shared<ov::op::v1::Reshape>(
                prev_attention_output,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 4, 1, 16}),
                false);
            query_input = std::make_shared<ov::op::v1::Add>(query_param, reshaped_prev);
        } else {
            query_input = query_param;
        }

        auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
        auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});

        auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                                ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
        past_key->set_friendly_name("past_keys_" + suffix);
        auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                                  ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
        past_value->set_friendly_name("past_values_" + suffix);

        auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
        auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
        auto cos_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});
        auto sin_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});

        auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(
            ov::OutputVector{query_input,
                             key,
                             value,
                             past_key,
                             past_value,
                             seqlens_k,
                             total_sequence_length,
                             cos_cache,
                             sin_cache},
            /*num_heads=*/4,
            /*kv_num_heads=*/2,
            /*scale=*/0.0f,
            /*do_rotary=*/true,
            /*rotary_interleaved=*/false,
            /*kv_cache_bit_width=*/0,
            ov::op::internal::GroupQueryAttentionQuantType::NONE,
            ov::op::internal::GroupQueryAttentionQuantType::NONE);

        auto present_key = std::make_shared<ov::op::v0::Result>(gqa->output(1));
        present_key->set_friendly_name("present_keys_" + suffix);
        auto present_value = std::make_shared<ov::op::v0::Result>(gqa->output(2));
        present_value->set_friendly_name("present_values_" + suffix);

        ov::ResultVector layer_results = {std::make_shared<ov::op::v0::Result>(gqa->output(0)),
                                          present_key,
                                          present_value};
        ov::ParameterVector layer_params =
            {query_param, key, value, past_key, past_value, seqlens_k, total_sequence_length, cos_cache, sin_cache};
        return std::make_tuple(layer_results, layer_params, gqa->output(0));
    };

    auto [global_results, global_params, global_attention_output] = make_layer("global", ov::Output<ov::Node>());
    auto [sliding_results, sliding_params, sliding_attention_output] = make_layer("sliding", global_attention_output);

    ov::ResultVector results = global_results;
    results.insert(results.end(), sliding_results.begin(), sliding_results.end());
    ov::ParameterVector params = global_params;
    params.insert(params.end(), sliding_params.begin(), sliding_params.end());

    auto model = std::make_shared<ov::Model>(results, params, "gqa_rt_info_sliding_window_model");
    model->set_rt_info(std::string("[1]"), "framework", "sliding_window_layers");
    model->set_rt_info(std::string("[0]"), "framework", "full_attention_layers");
    model->set_rt_info(std::to_string(declared_sliding_window_size), "framework", "sliding_window_size");
    model->validate_nodes_and_infer_types();
    return model;
}

// Same two-independent-layer shape, but with neither sliding_window_cache/
// local_window_size attributes nor rt_info -- only each layer's SEQLENS_K/
// TOTAL_SEQUENCE_LENGTH Parameter name optionally hints "sliding". When `name_hint` is
// false, no hint exists and the fallback must leave every layer at max_seq_len.
// `sliding_local_window_size` additionally puts an attention window on the sliding layer
// while leaving sliding_window_cache off, as in exports whose cache is evicted by the
// application; `query_len` is the number of tokens per call (1 = generate).
std::shared_ptr<ov::Model> build_gqa_model_with_seqlens_name_hint(bool name_hint,
                                                                  int64_t sliding_local_window_size = -1,
                                                                  size_t query_len = 1) {
    auto make_layer = [&](const std::string& suffix, bool sliding) {
        auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, query_len, 16});
        auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, query_len, 16});
        auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, query_len, 16});

        auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                                ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
        past_key->set_friendly_name("past_keys_" + suffix);
        auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16,
                                                                  ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
        past_value->set_friendly_name("past_values_" + suffix);

        auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
        auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
        if (name_hint) {
            seqlens_k->set_friendly_name(sliding ? "past_seq_len_sliding" : "past_seq_len_full");
            total_sequence_length->set_friendly_name(sliding ? "total_seq_len_sliding" : "total_seq_len_full");
        }
        auto cos_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});
        auto sin_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});

        auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(
            ov::OutputVector{query,
                             key,
                             value,
                             past_key,
                             past_value,
                             seqlens_k,
                             total_sequence_length,
                             cos_cache,
                             sin_cache},
            /*num_heads=*/4,
            /*kv_num_heads=*/2,
            /*scale=*/0.0f,
            /*do_rotary=*/true,
            /*rotary_interleaved=*/false,
            /*kv_cache_bit_width=*/0,
            ov::op::internal::GroupQueryAttentionQuantType::NONE,
            ov::op::internal::GroupQueryAttentionQuantType::NONE,
            /*local_window_size=*/sliding ? sliding_local_window_size : -1,
            /*sliding_window_cache=*/false);

        auto present_key = std::make_shared<ov::op::v0::Result>(gqa->output(1));
        present_key->set_friendly_name("present_keys_" + suffix);
        auto present_value = std::make_shared<ov::op::v0::Result>(gqa->output(2));
        present_value->set_friendly_name("present_values_" + suffix);

        ov::ResultVector layer_results = {std::make_shared<ov::op::v0::Result>(gqa->output(0)),
                                          present_key,
                                          present_value};
        ov::ParameterVector layer_params =
            {query, key, value, past_key, past_value, seqlens_k, total_sequence_length, cos_cache, sin_cache};
        return std::make_pair(layer_results, layer_params);
    };

    auto [global_results, global_params] = make_layer("global", /*sliding=*/false);
    auto [sliding_results, sliding_params] = make_layer("sliding", /*sliding=*/true);

    ov::ResultVector results = global_results;
    results.insert(results.end(), sliding_results.begin(), sliding_results.end());
    ov::ParameterVector params = global_params;
    params.insert(params.end(), sliding_params.begin(), sliding_params.end());

    auto model = std::make_shared<ov::Model>(results, params, "gqa_seqlens_name_hint_model");
    model->validate_nodes_and_infer_types();
    return model;
}

std::shared_ptr<ov::Model> build_unqdq_model(const ov::element::Type& input_type = ov::element::f32) {
    auto input = std::make_shared<ov::op::v0::Parameter>(input_type, ov::Shape{1, 4});
    auto input_low = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {-1.0f});
    auto input_high = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
    auto output_low = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
    auto output_high = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {255.0f});
    auto fake_quantize =
        std::make_shared<ov::op::v0::FakeQuantize>(input, input_low, input_high, output_low, output_high, 256);
    auto quantized_convert = std::make_shared<ov::op::v0::Convert>(fake_quantize, ov::element::u16);
    auto dequantized_convert = std::make_shared<ov::op::v0::Convert>(quantized_convert, ov::element::f32);
    auto zero_point =
        std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::u16, ov::Shape{}, {128}),
                                              ov::element::f32);
    auto subtract = std::make_shared<ov::op::v1::Subtract>(dequantized_convert, zero_point);
    auto scale =
        std::make_shared<ov::op::v0::Convert>(ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {0.1f}),
                                              ov::element::f32);
    auto multiply = std::make_shared<ov::op::v1::Multiply>(subtract, scale);
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(multiply)},
                                       ov::ParameterVector{input},
                                       "gqa_unqdq_model");
}

std::shared_ptr<ov::Model> build_hidden_states_model(std::size_t tokens) {
    auto input_hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, tokens, 16});
    input_hidden_states->set_friendly_name("input_hidden_states");
    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(input_hidden_states)},
                                       ov::ParameterVector{input_hidden_states},
                                       "gqa_hidden_states_model");
}

std::shared_ptr<ov::Model> build_conv_to_matmul_model() {
    auto activation = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 8, 3});
    auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, ov::Shape{4, 3, 1, 1});
    auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{4, 1, 1, 1});

    auto transpose_in = std::make_shared<ov::op::v1::Transpose>(
        activation,
        ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{0, 3, 1, 2}));
    auto scaled_weights =
        std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32),
                                               std::make_shared<ov::op::v0::Convert>(scale, ov::element::f32));
    auto convolution = std::make_shared<ov::op::v1::Convolution>(transpose_in,
                                                                 scaled_weights,
                                                                 ov::Strides{1, 1},
                                                                 ov::CoordinateDiff{0, 0},
                                                                 ov::CoordinateDiff{0, 0},
                                                                 ov::Strides{1, 1});
    auto transpose_out = std::make_shared<ov::op::v1::Transpose>(
        convolution,
        ov::op::v0::Constant::create(ov::element::i32, ov::Shape{4}, std::vector<int32_t>{0, 2, 3, 1}));

    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(transpose_out)},
                                       ov::ParameterVector{activation, weights, scale},
                                       "gqa_conv_to_matmul_model");
}

std::shared_ptr<ov::Model> build_dumped_gqa_conv_model() {
    auto activation = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 512, 5120});
    auto weights = std::make_shared<ov::op::v0::Parameter>(ov::element::i4, ov::Shape{5120, 5120, 1, 1});
    auto scale = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{5120});

    auto converted_activation = std::make_shared<ov::op::v0::Convert>(activation, ov::element::f32);
    auto unsqueezed_activation =
        std::make_shared<ov::op::v0::Unsqueeze>(converted_activation,
                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}));
    auto transposed_activation = std::make_shared<ov::op::v1::Transpose>(
        unsqueezed_activation,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 3, 1, 2}));
    auto scaled_weights = std::make_shared<ov::op::v1::Multiply>(
        std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32),
        std::make_shared<ov::op::v1::Reshape>(
            scale,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {5120, 1, 1, 1}),
            true));
    auto convolution = std::make_shared<ov::op::v1::Convolution>(transposed_activation,
                                                                 scaled_weights,
                                                                 ov::Strides{1, 1},
                                                                 ov::CoordinateDiff{0, 0},
                                                                 ov::CoordinateDiff{0, 0},
                                                                 ov::Strides{1, 1});
    auto transpose_out = std::make_shared<ov::op::v1::Transpose>(
        convolution,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 3, 1}));

    return std::make_shared<ov::Model>(ov::ResultVector{std::make_shared<ov::op::v0::Result>(transpose_out)},
                                       ov::ParameterVector{activation, weights, scale},
                                       "dumped_gqa_conv_model");
}

std::shared_ptr<ov::Model> build_conv_to_matmul_and_unqdq_model() {
    const auto conv_model = build_conv_to_matmul_model();
    const auto unqdq_model = build_unqdq_model(ov::element::f16);

    ov::ResultVector results;
    for (const auto& result : conv_model->get_results()) {
        results.push_back(std::make_shared<ov::op::v0::Result>(result->input_value(0)));
    }
    for (const auto& result : unqdq_model->get_results()) {
        results.push_back(std::make_shared<ov::op::v0::Result>(result->input_value(0)));
    }

    ov::ParameterVector parameters = conv_model->get_parameters();
    const auto unqdq_parameters = unqdq_model->get_parameters();
    parameters.insert(parameters.end(), unqdq_parameters.begin(), unqdq_parameters.end());

    return std::make_shared<ov::Model>(results, parameters, "gqa_conv_to_matmul_and_unqdq_model");
}

struct CompileCall {
    ov::AnyMap props;
    std::shared_ptr<ov::Model> model;
};

class RecordingFactory {
public:
    ov::npuw::GQACompiledModel::CompiledModelFactory make_factory() {
        return [this](const std::shared_ptr<ov::Model>& model,
                      const std::shared_ptr<const ov::IPlugin>& plugin,
                      const ov::AnyMap& props) -> std::shared_ptr<ov::npuw::ICompiledModel> {
            m_calls.push_back({props, model});
            return std::make_shared<MockSubCompiledModel>(model, plugin, props);
        };
    }

    const CompileCall& only_call() const {
        OPENVINO_ASSERT(m_calls.size() == 1u, "Expected a single compile call");
        return m_calls.front();
    }

    size_t call_count() const {
        return m_calls.size();
    }

private:
    std::vector<CompileCall> m_calls;
};

class PropertyForwardingMockCompiledModel final : public ov::npuw::ICompiledModel {
public:
    PropertyForwardingMockCompiledModel(const std::shared_ptr<ov::Model>& model,
                                        const std::shared_ptr<const ov::IPlugin>& plugin)
        : ov::npuw::ICompiledModel(model, plugin) {}

    void export_model(std::ostream&) const override {}
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return {};
    }
    void set_property(const ov::AnyMap& properties) override {
        last_set_properties = properties;
    }
    ov::Any get_property(const std::string& name) const override {
        if (name == "NPUW_FOLD") {
            return true;
        }
        return {};
    }

private:
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return {};
    }

public:
    ov::AnyMap last_set_properties;
};

class GQACompiledModelTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_plugin = std::make_shared<NullPlugin>();
    }

    static ov::AnyMap base_props() {
        return {{"NPUW_GQA", "YES"}};
    }

    static void merge_props(ov::AnyMap& dst, const ov::AnyMap& src) {
        for (const auto& [key, value] : src) {
            dst[key] = value;
        }
    }

    void setup_mocks(const std::vector<ov::Output<const ov::Node>>& model_inputs,
                     const std::vector<ov::Output<const ov::Node>>& model_outputs,
                     const std::shared_ptr<testing::NiceMock<ov::MockICore>>& mock_core,
                     const std::shared_ptr<testing::NiceMock<ov::MockICompiledModel>>& mock_compiled_model) {
        ON_CALL(*mock_core, get_property(testing::_, testing::_, testing::_))
            .WillByDefault(testing::Return(ov::Any("")));
        ON_CALL(*mock_core, get_property(testing::_, testing::StrEq(ov::available_devices.name()), testing::_))
            .WillByDefault(testing::Return(ov::Any(std::vector<std::string>{})));
        ON_CALL(*mock_core,
                compile_model(testing::An<const std::shared_ptr<const ov::Model>&>(),
                              testing::An<const std::string&>(),
                              testing::An<const ov::AnyMap&>()))
            .WillByDefault(testing::Return(mock_compiled_model));

        ON_CALL(*mock_compiled_model, inputs())
            .WillByDefault([&model_inputs]() -> const std::vector<ov::Output<const ov::Node>>& {
                return model_inputs;
            });
        ON_CALL(*mock_compiled_model, outputs())
            .WillByDefault([&model_outputs]() -> const std::vector<ov::Output<const ov::Node>>& {
                return model_outputs;
            });
        ON_CALL(*mock_compiled_model, get_property(testing::_)).WillByDefault(testing::Return(ov::Any("")));
        ON_CALL(*mock_compiled_model, get_property(testing::StrEq(ov::execution_devices.name())))
            .WillByDefault(testing::Return(ov::Any(std::vector<std::string>{"NPU.0"})));
    }

    void make_port_asserts(const std::vector<ov::Output<const ov::Node>>& model_inputs,
                           const std::vector<ov::Output<const ov::Node>>& model_outputs,
                           const std::vector<ov::Output<const ov::Node>>& inputs,
                           const std::vector<ov::Output<const ov::Node>>& outputs) {
        ASSERT_EQ(inputs.size(), model_inputs.size());
        ASSERT_EQ(outputs.size(), model_outputs.size());
        for (size_t i = 0; i < model_inputs.size(); ++i) {
            ASSERT_EQ(model_inputs.at(i).get_partial_shape(), inputs.at(i).get_partial_shape());
            ASSERT_EQ(model_inputs.at(i).get_element_type(), inputs.at(i).get_element_type());
            ASSERT_EQ(model_inputs.at(i).get_node()->get_friendly_name(), inputs.at(i).get_node()->get_friendly_name());
            ASSERT_EQ(model_inputs.at(i).get_names(), inputs.at(i).get_names());
        }
        for (size_t j = 0; j < model_outputs.size(); ++j) {
            ASSERT_EQ(model_outputs.at(j).get_partial_shape(), outputs.at(j).get_partial_shape());
            ASSERT_EQ(model_outputs.at(j).get_element_type(), outputs.at(j).get_element_type());
            ASSERT_EQ(model_outputs.at(j).get_node()->get_friendly_name(),
                      outputs.at(j).get_node()->get_friendly_name());
            ASSERT_EQ(model_outputs.at(j).get_names(), outputs.at(j).get_names());
        }
    }

    void validate_gqa_roundtrip(const size_t axis,
                                const std::vector<ov::Output<const ov::Node>>& model_inputs,
                                const std::vector<ov::Output<const ov::Node>>& model_outputs,
                                const uint32_t max_context_len,
                                const uint32_t sliding_window_length,
                                const uint32_t sliding_window_headroom,
                                const std::shared_ptr<const ov::npuw::GQACompiledModel>& gqa_compiled_model) {
        make_port_asserts(model_inputs, model_outputs, gqa_compiled_model->inputs(), gqa_compiled_model->outputs());

        size_t matched_ports = 0;
        for (const auto& input : gqa_compiled_model->inputs()) {
            if (input.get_node()->get_friendly_name() != "past_keys_0" &&
                input.get_node()->get_friendly_name() != "past_values_0") {
                continue;
            }
            ASSERT_TRUE(input.get_partial_shape()[axis].is_dynamic());
            ++matched_ports;
        }
        ASSERT_EQ(matched_ports, 2u);

        ASSERT_EQ(gqa_compiled_model->get_property(ov::intel_npu::npuw::llm::max_context_len.name()), max_context_len);
        ASSERT_EQ(gqa_compiled_model->get_property(ov::intel_npu::npuw::llm::swa_len.name()), sliding_window_length);
        ASSERT_EQ(gqa_compiled_model->get_property(ov::intel_npu::npuw::llm::swa_headroom.name()),
                  sliding_window_headroom);
    }

    std::unique_ptr<ov::npuw::GQACompiledModel> create_compiled_model(const std::shared_ptr<ov::Model>& model,
                                                                      const ov::AnyMap& extra_props,
                                                                      RecordingFactory& recorder) const {
        auto props = base_props();
        merge_props(props, extra_props);
        return std::make_unique<ov::npuw::GQACompiledModel>(model, m_plugin, props, recorder.make_factory());
    }

    std::shared_ptr<ov::IPlugin> m_plugin;
};

TEST(GQAPresentKVTest, ResetToAutoRestoresPastShapedPresent) {
    using ov::op::internal::GroupQueryAttention;
    using ov::op::internal::GroupQueryAttentionPresentKV;
    const std::vector<GroupQueryAttentionPresentKV> modes = {GroupQueryAttentionPresentKV::GROWING,
                                                             GroupQueryAttentionPresentKV::RUNTIME};
    for (const auto mode : modes) {
        auto model = build_group_query_attention_model();
        for (const auto& op : model->get_ops()) {
            if (auto gqa = ov::as_type_ptr<GroupQueryAttention>(op)) {
                gqa->set_present_kv(mode);
            }
        }
        model->validate_nodes_and_infer_types();

        EXPECT_TRUE(ov::npuw::util::reset_gqa_present_kv_to_auto(model));
        EXPECT_EQ(model->output(1).get_partial_shape(), (ov::PartialShape{1, 2, 8, 16}));
        EXPECT_EQ(model->output(2).get_partial_shape(), (ov::PartialShape{1, 2, 8, 16}));
        EXPECT_FALSE(ov::npuw::util::reset_gqa_present_kv_to_auto(model));
    }
}

TEST_F(GQACompiledModelTest, AddsExpectedNpuwDefaultsBeforeInnerCompilation) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_test_model(), {}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_ONLINE_PIPELINE").as<std::string>(), "NONE");
    EXPECT_EQ(call.props.at("NPUW_DEVICES").as<std::string>(), "NPU");
    EXPECT_EQ(call.props.at("NPUW_ONLINE_ISOLATE").as<std::string>(), "ATTN");
    EXPECT_EQ(call.props.at("NPUW_ONLINE_KEEP_BLOCKS_TAGGED").as<std::string>(), "attn");
    EXPECT_EQ(call.props.at("NPUW_ATTN").as<std::string>(), "STATIC");
    EXPECT_EQ(call.props.at("NPUW_FOLD").as<std::string>(), "YES");
    EXPECT_EQ(call.props.at(ov::cache_mode.name()).as<ov::CacheMode>(), ov::CacheMode::OPTIMIZE_SPEED);
    EXPECT_EQ(call.props.at("NPUW_UNQDQ").as<std::string>(), "YES");
    EXPECT_EQ(call.props.count("NPUW_FUNCALL_ASYNC"), 0u);
    EXPECT_EQ(call.props.count("NPUW_UNFOLD_IREQS"), 0u);
}

TEST_F(GQACompiledModelTest, DisablesOnlinePipelineForCaseV1Models) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled =
                        create_compiled_model(build_full_gqa_transformer_model(4, 2, true, PositionSignal::PositionIds),
                                              {},
                                              recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_ONLINE_PIPELINE").as<std::string>(), "NONE");
    // V1 doesn't use online partitioning at all, so parallelizing its compilation
    // wouldn't do anything.
    EXPECT_EQ(call.props.count(std::string(::intel_npu::NPUW_PARALLEL_COMPILE::key())), 0u);
}

TEST_F(GQACompiledModelTest, DisablesOnlinePipelineForCaseV0Models) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled =
                        create_compiled_model(build_full_gqa_transformer_model(4, 2, true, PositionSignal::SeqLenPair),
                                              {},
                                              recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_ONLINE_PIPELINE").as<std::string>(), "NONE");
    // V0 doesn't use online partitioning at all, so parallelizing its compilation
    // wouldn't do anything.
    EXPECT_EQ(call.props.count(std::string(::intel_npu::NPUW_PARALLEL_COMPILE::key())), 0u);
}

TEST_F(GQACompiledModelTest, UsesRepOnlinePipelineForCaseV2PrefillModels) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_full_gqa_transformer_model(4,
                                                                                      2,
                                                                                      true,
                                                                                      PositionSignal::SeqLenPair,
                                                                                      /*with_2bit_weights=*/true),
                                                     {},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    // Unlike V0/V1, a 2-bit group-quantized (V2) model isn't forced to NONE -- its prefill
    // stage still benefits from online partitioning, so it switches to the REP
    // (repeated-block) pipeline, and compiles the resulting blocks in parallel.
    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_ONLINE_PIPELINE").as<std::string>(), "REP");
    EXPECT_EQ(call.props.at(std::string(::intel_npu::NPUW_PARALLEL_COMPILE::key())).as<std::string>(), "YES");
}

TEST_F(GQACompiledModelTest, UsesRepOnlinePipelineForCaseV2PositionIdsPrefillModels) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_full_gqa_transformer_model(4,
                                                                                      2,
                                                                                      true,
                                                                                      PositionSignal::PositionIds,
                                                                                      /*with_2bit_weights=*/true),
                                                     {},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    // u2 weights take priority over position_ids, so this must not get V1's NONE pipeline.
    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_ONLINE_PIPELINE").as<std::string>(), "REP");
    EXPECT_EQ(call.props.at(std::string(::intel_npu::NPUW_PARALLEL_COMPILE::key())).as<std::string>(), "YES");
}

TEST_F(GQACompiledModelTest, UsesParallelCompileWithDefaultPipelineForCaseV2GenerateModels) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    // num_heads == kv_num_heads == 1 so input_hidden_states' token dim is 1 -> generate stage.
    ASSERT_NO_THROW(compiled = create_compiled_model(build_full_gqa_transformer_model(1,
                                                                                      1,
                                                                                      true,
                                                                                      PositionSignal::SeqLenPair,
                                                                                      /*with_2bit_weights=*/true),
                                                     {},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    // REP is a prefill-only optimization -- the generate stage keeps the plugin-wide
    // default pipeline (REG), but still compiles in parallel like the prefill stage.
    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.count("NPUW_ONLINE_PIPELINE"), 0u);
    EXPECT_EQ(call.props.at(std::string(::intel_npu::NPUW_PARALLEL_COMPILE::key())).as<std::string>(), "YES");
}

TEST_F(GQACompiledModelTest, AppliesFoldOnlyAttnForGenerateStyleModels) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_hidden_states_model(1), {}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_ONLINE_PIPELINE").as<std::string>(), "NONE");
    EXPECT_EQ(call.props.at("NPUW_DEVICES").as<std::string>(), "NPU");
    EXPECT_EQ(call.props.at("NPUW_FOLD").as<std::string>(), "YES");
    EXPECT_EQ(call.props.at(ov::cache_mode.name()).as<ov::CacheMode>(), ov::CacheMode::OPTIMIZE_SPEED);
    EXPECT_EQ(call.props.at("NPUW_UNQDQ").as<std::string>(), "YES");
    EXPECT_EQ(call.props.at("NPUW_FUNCALL_ASYNC").as<std::string>(), "YES");
    EXPECT_EQ(call.props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "YES");
    EXPECT_EQ(call.props.at("NPUW_FOLD_ONLY").as<std::string>(), "attn");
    EXPECT_EQ(call.props.count("NPUW_ONLINE_ISOLATE"), 0u);
    EXPECT_EQ(call.props.count("NPUW_ONLINE_KEEP_BLOCKS_TAGGED"), 0u);
    EXPECT_EQ(call.props.count("NPUW_ATTN"), 0u);
}

TEST_F(GQACompiledModelTest, KeepsAttnIsolationDefaultsForPrefillStyleModels) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_hidden_states_model(8), {}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_DEVICES").as<std::string>(), "NPU");
    EXPECT_EQ(call.props.at("NPUW_ONLINE_ISOLATE").as<std::string>(), "ATTN");
    EXPECT_EQ(call.props.at("NPUW_FOLD").as<std::string>(), "YES");
    EXPECT_EQ(call.props.count("NPUW_FUNCALL_ASYNC"), 0u);
    EXPECT_EQ(call.props.count("NPUW_UNFOLD_IREQS"), 0u);
}

TEST_F(GQACompiledModelTest, KeepsUserProvidedLowLevelOverrides) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_llm_test_model(),
                                                     {{"NPUW_ONLINE_PIPELINE", "REG"},
                                                      {"NPUW_DEVICES", "CPU"},
                                                      {"NPUW_ONLINE_ISOLATE", "COMPUTE"},
                                                      {"NPUW_ATTN", "STATIC"},
                                                      {"NPUW_FOLD", "NO"},
                                                      {"NPUW_FUNCALL_ASYNC", "NO"},
                                                      {"NPUW_UNFOLD_IREQS", "NO"}},
                                                     recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_ONLINE_PIPELINE").as<std::string>(), "REG");
    EXPECT_EQ(call.props.at("NPUW_DEVICES").as<std::string>(), "CPU");
    EXPECT_EQ(call.props.at("NPUW_ONLINE_ISOLATE").as<std::string>(), "COMPUTE");
    EXPECT_EQ(call.props.at("NPUW_ATTN").as<std::string>(), "STATIC");
    EXPECT_EQ(call.props.at("NPUW_FOLD").as<std::string>(), "NO");
    EXPECT_EQ(call.props.at("NPUW_FUNCALL_ASYNC").as<std::string>(), "NO");
    EXPECT_EQ(call.props.at("NPUW_UNFOLD_IREQS").as<std::string>(), "NO");
}

TEST_F(GQACompiledModelTest, PassesGqaModelThroughWithoutDecomposition) {
    auto model = build_group_query_attention_model();
    ASSERT_GT(count_ops<ov::op::internal::GroupQueryAttention>(model), 0u);

    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(model, {}, recorder));
    ASSERT_NE(compiled, nullptr);

    // GQA model is passed through unchanged -- the online partitioner handles isolation
    // and folding of GQA blocks via the NPUW_FOLD_ONLY=attn path.
    const auto& call = recorder.only_call();
    EXPECT_GT(count_ops<ov::op::internal::GroupQueryAttention>(call.model), 0u);
}

TEST_F(GQACompiledModelTest, RunsUNQDQBeforeInnerCompilation) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled =
                        create_compiled_model(build_unqdq_model(ov::element::f16), {{"NPUW_UNQDQ", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_UNQDQ").as<std::string>(), "YES");
    EXPECT_EQ(count_ops<ov::op::v1::Multiply>(call.model), 0u);
    EXPECT_EQ(count_ops<ov::op::v1::Subtract>(call.model), 0u);
    EXPECT_EQ(count_ops<ov::op::v0::FakeQuantize>(call.model), 0u);
}

TEST_F(GQACompiledModelTest, RunsConvToMatmulBeforeInnerCompilation) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_conv_to_matmul_model(), {{"NPUW_UNQDQ", "NO"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_UNQDQ").as<std::string>(), "NO");
    EXPECT_EQ(count_ops<ov::op::v1::Convolution>(call.model), 0u);
    EXPECT_EQ(count_ops<ov::op::v0::MatMul>(call.model), 1u);
}

TEST_F(GQACompiledModelTest, RunsConvToMatmulOnDumpedGQAShapeBeforeInnerCompilation) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(compiled = create_compiled_model(build_dumped_gqa_conv_model(), {{"NPUW_UNQDQ", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_UNQDQ").as<std::string>(), "YES");
    EXPECT_EQ(count_ops<ov::op::v1::Convolution>(call.model), 0u);
    EXPECT_EQ(count_ops<ov::op::v0::MatMul>(call.model), 1u);
}

TEST_F(GQACompiledModelTest, RunsConvToMatmulAndUNQDQBeforeInnerCompilation) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;

    ASSERT_NO_THROW(
        compiled = create_compiled_model(build_conv_to_matmul_and_unqdq_model(), {{"NPUW_UNQDQ", "YES"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_EQ(call.props.at("NPUW_UNQDQ").as<std::string>(), "YES");
    EXPECT_EQ(count_ops<ov::op::v1::Convolution>(call.model), 0u);
    EXPECT_EQ(count_ops<ov::op::v0::MatMul>(call.model), 1u);
    EXPECT_EQ(count_ops<ov::op::v1::Subtract>(call.model), 0u);
    EXPECT_EQ(count_ops<ov::op::v0::FakeQuantize>(call.model), 0u);
}

TEST_F(GQACompiledModelTest, ForwardsPropertyAccessToInnerCompiledModel) {
    auto inner = std::make_shared<PropertyForwardingMockCompiledModel>(build_llm_test_model(), m_plugin);
    auto factory = [inner](const std::shared_ptr<ov::Model>&,
                           const std::shared_ptr<const ov::IPlugin>&,
                           const ov::AnyMap&) -> std::shared_ptr<ov::npuw::ICompiledModel> {
        return inner;
    };

    ov::npuw::GQACompiledModel compiled(build_llm_test_model(), m_plugin, base_props(), factory);

    compiled.set_property({{"NPUW_CWAI", "YES"}});
    EXPECT_EQ(inner->last_set_properties.at("NPUW_CWAI").as<std::string>(), "YES");
    EXPECT_TRUE(compiled.get_property("NPUW_FOLD").as<bool>());
}

TEST(GQACompiledModelSupportsTest, ReturnsTrueForWellFormedGqaTransformerModel) {
    // supports() is the auto-dispatch gate: a well-formed GQA model must also have a
    // dynamic KV-cache to be routed here (see GQACompiledModelSupportsTest.*DynamicShape*).
    auto model = build_full_gqa_transformer_model();
    make_kv_cache_dynamic(model, 2);
    EXPECT_TRUE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, ReturnsFalseForFullyStaticGqaTransformerModel) {
    // identify_case() still classifies a fully static model as a known GQA family, but
    // supports() must not route it here -- this wrapper only bridges a dynamic max_seq_len
    // to the NPU's static-shape requirement.
    auto model = build_full_gqa_transformer_model();  // no dynamic dims anywhere
    EXPECT_NE(ov::npuw::GQACompiledModel::identify_case(model), ov::npuw::GQACompiledModel::Case::Unknown);
    EXPECT_FALSE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, ReturnsFalseForBareGqaOpWithoutSurroundingModelContext) {
    // The op alone (no input_hidden_states/position_ids/KV cache naming) isn't enough
    // evidence -- avoid false positives on unrelated graphs using the op.
    EXPECT_FALSE(ov::npuw::GQACompiledModel::supports(build_group_query_attention_model()));
}

// Non-divisible Q/KV head counts are now rejected at core op construction in
// GroupQueryAttention::validate_and_infer_types() (covered in
// src/core/tests/type_prop/group_query_attention.cpp). These tests cover the remaining
// wrapper-specific supports() rejections on structurally valid GroupQueryAttention models.
TEST(GQACompiledModelSupportsTest, ReturnsFalseWhenPresentOutputsDoNotOriginateFromGqa) {
    auto model = build_full_gqa_transformer_model();
    make_kv_cache_dynamic(model, 2);

    // Replace present_keys_0/present_values_0 sources with an unrelated Add off the query,
    // keeping the expected Result names while disconnecting them from the GQA op.
    auto dummy_source = std::make_shared<ov::op::v1::Add>(model->get_parameters().at(2), model->get_parameters().at(2));
    for (const auto& result : model->get_results()) {
        const auto& name = result->get_friendly_name();
        if (name == "present_keys_0" || name == "present_values_0") {
            result->input(0).replace_source_output(dummy_source->output(0));
        }
    }
    model->validate_nodes_and_infer_types();
    EXPECT_FALSE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, ReturnsFalseWhenPastKvCacheHasMultipleDynamicDims) {
    auto model = build_full_gqa_transformer_model();
    for (const auto& parameter : model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (name == "past_keys_0" || name == "past_values_0") {
            auto shape = parameter->get_partial_shape();
            shape[0] = ov::Dimension::dynamic();
            shape[2] = ov::Dimension::dynamic();
            parameter->set_partial_shape(shape);
        }
    }
    model->validate_nodes_and_infer_types();
    EXPECT_FALSE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, ReturnsFalseForUnconnectedActivationAndPositionIds) {
    // A generic decoder reusing "input_hidden_states"/"position_ids" names for
    // unrelated, disconnected tensors must not be mistaken for a GQA model: ports must
    // actually be wired to the GQA op, not just name-matched.
    auto input_hidden_states = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 16});
    input_hidden_states->set_friendly_name("input_hidden_states");
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 4});
    position_ids->set_friendly_name("position_ids");

    auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 1, 16});
    auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
    auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
    auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 8, 16});
    past_key->set_friendly_name("past_keys_0");
    auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 8, 16});
    past_value->set_friendly_name("past_values_0");
    auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    auto cos_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});
    auto sin_cache = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{32, 8});

    auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(ov::OutputVector{query,
                                                                                        key,
                                                                                        value,
                                                                                        past_key,
                                                                                        past_value,
                                                                                        seqlens_k,
                                                                                        total_sequence_length,
                                                                                        cos_cache,
                                                                                        sin_cache},
                                                                       4,
                                                                       2,
                                                                       0.0f,
                                                                       true,
                                                                       false);

    auto present_key = std::make_shared<ov::op::v0::Result>(gqa->output(1));
    present_key->set_friendly_name("present_keys_0");
    auto present_value = std::make_shared<ov::op::v0::Result>(gqa->output(2));
    present_value->set_friendly_name("present_values_0");

    ov::ResultVector results = {std::make_shared<ov::op::v0::Result>(gqa->output(0)), present_key, present_value};
    ov::ParameterVector params = {input_hidden_states,
                                  position_ids,
                                  query,
                                  key,
                                  value,
                                  past_key,
                                  past_value,
                                  seqlens_k,
                                  total_sequence_length,
                                  cos_cache,
                                  sin_cache};
    auto model = std::make_shared<ov::Model>(results, params, "gqa_disconnected_ports");
    EXPECT_EQ(ov::npuw::GQACompiledModel::identify_case(model), ov::npuw::GQACompiledModel::Case::Unknown);
}

TEST(GQACompiledModelSupportsTest, ReturnsFalseWithoutPositionIds) {
    auto model = build_full_gqa_transformer_model();
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_friendly_name() == "position_ids") {
            parameter->set_friendly_name("position_ids_removed_for_test");
        }
    }
    EXPECT_FALSE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, ReturnsFalseWithoutPastPresentKvCacheNaming) {
    auto model = build_full_gqa_transformer_model();
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_friendly_name() == "past_keys_0") {
            parameter->set_friendly_name("layer0_prior_kv_k");
        } else if (parameter->get_friendly_name() == "past_values_0") {
            parameter->set_friendly_name("layer0_prior_kv_v");
        }
    }
    for (const auto& result : model->get_results()) {
        if (result->get_friendly_name() == "present_keys_0") {
            result->set_friendly_name("layer0_next_kv_k");
        } else if (result->get_friendly_name() == "present_values_0") {
            result->set_friendly_name("layer0_next_kv_v");
        }
    }
    EXPECT_FALSE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, IdentifiesCaseV1ForExplicitPositionIdsModel) {
    // identify_case() classifies purely from structure, regardless of shape-dynamism.
    auto model = build_full_gqa_transformer_model(4, 2, true, PositionSignal::PositionIds);
    EXPECT_EQ(ov::npuw::GQACompiledModel::identify_case(model), ov::npuw::GQACompiledModel::Case::V1);
    // supports() additionally requires a dynamic KV-cache to auto-dispatch.
    make_kv_cache_dynamic(model, 2);
    EXPECT_TRUE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, IdentifiesCaseV0ForSeqLenPairModel) {
    // Wiring: no position_ids input at all -- RoPE
    // position is implied by past_seq_len/total_seq_len instead.
    // identify_case() classifies purely from structure, regardless of shape-dynamism.
    auto model = build_full_gqa_transformer_model(4, 2, true, PositionSignal::SeqLenPair);
    EXPECT_EQ(ov::npuw::GQACompiledModel::identify_case(model), ov::npuw::GQACompiledModel::Case::V0);
    // supports() additionally requires a dynamic KV-cache to auto-dispatch.
    make_kv_cache_dynamic(model, 2);
    EXPECT_TRUE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, IdentifiesCaseV2ForSeqLenPairModelWith2BitWeights) {
    // Same seqlens_k/total_sequence_length wiring as V0, but the model also carries
    // 2-bit group-quantized (u2) weight Parameters -- the distinctive V2 trait.
    auto model = build_full_gqa_transformer_model(4,
                                                  2,
                                                  true,
                                                  PositionSignal::SeqLenPair,
                                                  /*with_2bit_weights=*/true);
    EXPECT_EQ(ov::npuw::GQACompiledModel::identify_case(model), ov::npuw::GQACompiledModel::Case::V2);
    make_kv_cache_dynamic(model, 2);
    EXPECT_TRUE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, IdentifiesCaseV2ForPositionIdsModelWith2BitWeights) {
    auto model = build_full_gqa_transformer_model(4,
                                                  2,
                                                  true,
                                                  PositionSignal::PositionIds,
                                                  /*with_2bit_weights=*/true);
    EXPECT_EQ(ov::npuw::GQACompiledModel::identify_case(model), ov::npuw::GQACompiledModel::Case::V2);
    make_kv_cache_dynamic(model, 2);
    EXPECT_TRUE(ov::npuw::GQACompiledModel::supports(model));
}

TEST(GQACompiledModelSupportsTest, IdentifiesCaseUnknownWithoutAnyPositionSignal) {
    auto model = build_full_gqa_transformer_model(4, 2, true, PositionSignal::PositionIds);
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_friendly_name() == "position_ids") {
            parameter->set_friendly_name("position_ids_removed_for_test");
        }
    }
    EXPECT_EQ(ov::npuw::GQACompiledModel::identify_case(model), ov::npuw::GQACompiledModel::Case::Unknown);
}

TEST(GQACompiledModelDynamicKvCacheTest, ReturnsFalseForFullyStaticModel) {
    auto model = build_full_gqa_transformer_model();
    EXPECT_FALSE(ov::npuw::GQACompiledModel::has_dynamic_max_seq_len(model));
}

TEST(GQACompiledModelDynamicKvCacheTest, DetectsDynamicSeqLenAtAxis2) {
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    EXPECT_TRUE(ov::npuw::GQACompiledModel::has_dynamic_max_seq_len(model));
}

TEST(GQACompiledModelDynamicKvCacheTest, DetectsDynamicSeqLenAtAxis3) {
    // Mirrors the --transpose_v layout, where the KV-cache dimension moves to the last axis.
    auto model = build_gqa_model_with_dynamic_kv_cache(3);
    EXPECT_TRUE(ov::npuw::GQACompiledModel::has_dynamic_max_seq_len(model));
}

TEST(GQACompiledModelDynamicKvCacheTest, IgnoresDynamicBatchAxis) {
    // Regression test: axis 0 (batch) is never the KV-cache capacity dimension (see
    // GroupQueryAttentionDecomposition, which reads/writes capacity at axis 2 or 3).
    auto model = build_gqa_model_with_dynamic_kv_cache(0);
    EXPECT_FALSE(ov::npuw::GQACompiledModel::has_dynamic_max_seq_len(model));
}

TEST(GQACompiledModelDynamicKvCacheTest, IgnoresDynamicKvHeadsAxis) {
    // Same as above for axis 1 (kv_heads) -- also never the capacity dimension.
    auto model = build_gqa_model_with_dynamic_kv_cache(1);
    EXPECT_FALSE(ov::npuw::GQACompiledModel::has_dynamic_max_seq_len(model));
}

TEST(GQACompiledModelDynamicKvCacheTest, DetectsDynamicAttentionBias) {
    // Speculative-decode-style wiring: the KV-cache itself is static, only the
    // attention mask/bias fed into ATTENTION_BIAS carries a dynamic max_seq_len.
    auto model = build_gqa_model_with_dynamic_attention_bias();
    EXPECT_TRUE(ov::npuw::GQACompiledModel::has_dynamic_max_seq_len(model));
}

TEST(GQACompiledModelDynamicKvCacheTest, ReturnsFalseWhenAttentionBiasIsFullyStatic) {
    auto model = build_gqa_model_with_dynamic_attention_bias();
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_friendly_name() == "attention_mask") {
            parameter->set_partial_shape(ov::PartialShape{1, 1, 4, 8});
        }
    }
    model->validate_nodes_and_infer_types();
    EXPECT_FALSE(ov::npuw::GQACompiledModel::has_dynamic_max_seq_len(model));
}

TEST_F(GQACompiledModelTest, ReshapesDynamicKvCacheToStaticCapacityAtAxis2) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;
    auto model = build_gqa_model_with_dynamic_kv_cache(2);

    ASSERT_NO_THROW(compiled = create_compiled_model(model, {}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_FALSE(call.model->is_dynamic());
    for (const auto& parameter : call.model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (name == "past_keys_0" || name == "past_values_0") {
            EXPECT_EQ(parameter->get_shape().at(2), 8192u);
        }
    }

    // The outer, user-facing model stays dynamic so the infer request still accepts
    // variable-length KV-cache input.
    EXPECT_TRUE(compiled->inputs().front().get_partial_shape().is_dynamic() ||
                std::any_of(compiled->inputs().begin(), compiled->inputs().end(), [](const auto& input) {
                    return input.get_partial_shape().is_dynamic();
                }));
}

TEST_F(GQACompiledModelTest, ReshapesDynamicKvCacheToStaticCapacityAtAxis3) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;
    auto model = build_gqa_model_with_dynamic_kv_cache(3);

    ASSERT_NO_THROW(compiled = create_compiled_model(model, {}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_FALSE(call.model->is_dynamic());
    for (const auto& parameter : call.model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (name == "past_keys_0" || name == "past_values_0") {
            EXPECT_EQ(parameter->get_shape().at(3), 8192u);
        }
    }
}

TEST_F(GQACompiledModelTest, GetPropertyReturnsEffectiveMaxContextLenInsteadOfThrowing) {
    // Regression test for review comment AlexanderKalistratov#4246978192 on PR
    // openvinotoolkit/openvino#38304: NPUW_LLM_MAX_CONTEXT_LEN is stripped before the
    // inner CompiledModel is created, so forwarding get_property() there throws. It must
    // be answered directly from the wrapper, reflecting the effective capacity used.
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;
    auto model = build_gqa_model_with_dynamic_kv_cache(2);

    ASSERT_NO_THROW(compiled = create_compiled_model(model, {{"NPUW_LLM_MAX_CONTEXT_LEN", "4096"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    ov::Any max_context_len;
    ASSERT_NO_THROW(max_context_len = compiled->get_property("NPUW_LLM_MAX_CONTEXT_LEN"));
    EXPECT_EQ(max_context_len.as<uint32_t>(), 4096u);
}

TEST_F(GQACompiledModelTest, GetPropertyReturnsEffectiveSlidingWindowCapacityInsteadOfThrowing) {
    // Same class of bug as GetPropertyReturnsEffectiveMaxContextLenInsteadOfThrowing:
    // NPUW_LLM_SWA_LEN is also a ROOT-only option stripped before the inner
    // CompiledModel is created, so it must likewise be answered directly from the
    // wrapper instead of being forwarded (and throwing).
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;
    auto model = build_gqa_model_with_dynamic_kv_cache(2);

    ASSERT_NO_THROW(
        compiled =
            create_compiled_model(model, {{"NPUW_LLM_MAX_CONTEXT_LEN", "16"}, {"NPUW_LLM_SWA_LEN", "8"}}, recorder));
    ASSERT_NE(compiled, nullptr);

    ov::Any sliding_window_len;
    ASSERT_NO_THROW(sliding_window_len = compiled->get_property("NPUW_LLM_SWA_LEN"));
    EXPECT_EQ(sliding_window_len.as<uint32_t>(), 8u);
}

TEST_F(GQACompiledModelTest, GetPropertyReturnsSlidingWindowHeadroomInsteadOfThrowing) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;
    auto model = build_gqa_model_with_dynamic_kv_cache(2);

    ASSERT_NO_THROW(compiled =
                        create_compiled_model(model,
                                              {{"NPUW_LLM_MAX_CONTEXT_LEN", "16"}, {"NPUW_LLM_SWA_HEADROOM", "512"}},
                                              recorder));
    ASSERT_NE(compiled, nullptr);
    EXPECT_EQ(recorder.only_call().props.count("NPUW_LLM_SWA_HEADROOM"), 0u);

    ov::Any headroom;
    ASSERT_NO_THROW(headroom = compiled->get_property("NPUW_LLM_SWA_HEADROOM"));
    EXPECT_EQ(headroom.as<uint32_t>(), 512u);
}

TEST_F(GQACompiledModelTest, CaseV2GenerateSlidingCapacityHonorsSwaHeadroom) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/1, /*as_v2_model=*/true);
    ASSERT_EQ(ov::npuw::GQACompiledModel::identify_case(model), ov::npuw::GQACompiledModel::Case::V2);

    ASSERT_NO_THROW(compiled =
                        create_compiled_model(model,
                                              {{"NPUW_LLM_MAX_CONTEXT_LEN", "16384"}, {"NPUW_LLM_SWA_HEADROOM", "512"}},
                                              recorder));

    const auto& call = recorder.only_call();
    EXPECT_EQ(parameter_shape(call.model, "past_keys_30"), ov::PartialShape({1, 10, 4608, 128}));
    EXPECT_EQ(parameter_shape(call.model, "past_values_30"), ov::PartialShape({1, 10, 128, 4608}));
    // LLM-only option: must not leak into the inner CompiledModel.
    EXPECT_EQ(call.props.count("NPUW_LLM_SWA_HEADROOM"), 0u);
}

TEST_F(GQACompiledModelTest, CaseV2GenerateSlidingCapacityWithoutSwaHeadroom) {
    RecordingFactory recorder;
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/1, /*as_v2_model=*/true);

    ASSERT_NO_THROW(create_compiled_model(model, {{"NPUW_LLM_MAX_CONTEXT_LEN", "16384"}}, recorder));

    // Unset option -> default 512-token headroom: align16(4095) + 512.
    EXPECT_EQ(parameter_shape(recorder.only_call().model, "past_keys_30"), ov::PartialShape({1, 10, 4608, 128}));
}

TEST_F(GQACompiledModelTest, CasePrefillSlidingCapacityCoversQueryLongerThanDefaultSwaHeadroom) {
    RecordingFactory recorder;
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/1024, /*as_v2_model=*/true);

    ASSERT_NO_THROW(create_compiled_model(model, {{"NPUW_LLM_MAX_CONTEXT_LEN", "16384"}}, recorder));

    // No configured headroom, so the static query length (1024) is used instead of the 512 default:
    // align16(4095) + 1024.
    EXPECT_EQ(parameter_shape(recorder.only_call().model, "past_keys_30"), ov::PartialShape({1, 10, 5120, 128}));
}

TEST_F(GQACompiledModelTest, NonV2SlidingCapacityHonorsSwaHeadroom) {
    RecordingFactory recorder;
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/1, /*as_v2_model=*/true);
    // Drop the u2 weight: the same graph classifies as Case::V0.
    model->remove_parameter(model->get_parameters().at(1));
    ASSERT_EQ(ov::npuw::GQACompiledModel::identify_case(model), ov::npuw::GQACompiledModel::Case::V0);

    ASSERT_NO_THROW(create_compiled_model(model,
                                          {{"NPUW_LLM_MAX_CONTEXT_LEN", "16384"}, {"NPUW_LLM_SWA_HEADROOM", "512"}},
                                          recorder));

    const auto& call = recorder.only_call();
    EXPECT_EQ(parameter_shape(call.model, "past_keys_30"), ov::PartialShape({1, 10, 4608, 128}));
    EXPECT_EQ(call.props.count("NPUW_LLM_SWA_HEADROOM"), 0u);
}

TEST_F(GQACompiledModelTest, ReshapesDynamicAttentionBiasToStaticCapacity) {
    RecordingFactory recorder;
    std::unique_ptr<ov::npuw::GQACompiledModel> compiled;
    auto model = build_gqa_model_with_dynamic_attention_bias(/*dynamic_kv_cache=*/true);

    ASSERT_NO_THROW(compiled = create_compiled_model(model, {}, recorder));
    ASSERT_NE(compiled, nullptr);

    const auto& call = recorder.only_call();
    EXPECT_FALSE(call.model->is_dynamic());
    for (const auto& parameter : call.model->get_parameters()) {
        const auto& name = parameter->get_friendly_name();
        if (name == "attention_mask") {
            EXPECT_EQ(parameter->get_shape().at(3), 8192u);
        } else if (name == "past_keys_0" || name == "past_values_0") {
            EXPECT_EQ(parameter->get_shape().at(2), 8192u);
        }
    }
}

TEST_F(GQACompiledModelTest, RejectsDynamicAttentionBiasAxisThatIsNotTheCapacityAxis) {
    // Regression test for review comment AlexanderKalistratov#4246980391 on PR
    // openvinotoolkit/openvino#38304: attention_bias's capacity dimension is always the
    // LAST axis, never query-length. A model leaving axis 2 (query length) dynamic
    // instead must be rejected, not silently pinned.
    auto model = build_gqa_model_with_dynamic_attention_bias(/*dynamic_kv_cache=*/true);
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_friendly_name() == "attention_mask") {
            // Dynamic axis moved off the last position, which is now statically 8.
            parameter->set_partial_shape(ov::PartialShape{1, 1, ov::Dimension::dynamic(), 8});
        }
    }
    model->validate_nodes_and_infer_types();

    RecordingFactory recorder;
    EXPECT_THROW(create_compiled_model(model, {}, recorder), ov::Exception);
}

namespace {
struct FakeInnerRequestState {
    std::unordered_map<std::string, ov::SoPtr<ov::ITensor>> tensors;
    std::unordered_set<std::string> allocated_ports;
};

class FakeInnerSyncInferRequest final : public ov::ISyncInferRequest {
public:
    FakeInnerSyncInferRequest(const std::shared_ptr<const ov::ICompiledModel>& compiled_model,
                              std::shared_ptr<FakeInnerRequestState> state)
        : ov::ISyncInferRequest(compiled_model),
          m_state(std::move(state)) {}
    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override {
        const auto& name = port.get_node()->get_friendly_name();
        auto& tensor = m_state->tensors[name];
        if (!tensor) {
            tensor = ov::get_tensor_impl(ov::Tensor(port.get_element_type(), port.get_shape()));
            std::fill_n(static_cast<uint8_t*>(tensor->data()), tensor->get_byte_size(), uint8_t{0});
            m_state->allocated_ports.insert(name);
        }
        return tensor;
    }
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override {
        m_state->tensors[port.get_node()->get_friendly_name()] = tensor;
    }
    void check_tensors() const override {}
    void infer() override {}
    std::vector<ov::ProfilingInfo> get_profiling_info() const override {
        return {};
    }
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override {
        return {};
    }

private:
    std::shared_ptr<FakeInnerRequestState> m_state;
};

class FakeInnerCompiledModel final : public ov::npuw::ICompiledModel {
public:
    FakeInnerCompiledModel(const std::shared_ptr<ov::Model>& model,
                           const std::shared_ptr<const ov::IPlugin>& plugin,
                           std::shared_ptr<FakeInnerRequestState> state)
        : ov::npuw::ICompiledModel(model, plugin),
          m_state(std::move(state)) {}
    void export_model(std::ostream&) const override {}
    std::shared_ptr<const ov::Model> get_runtime_model() const override {
        return {};
    }
    void set_property(const ov::AnyMap&) override {}
    ov::Any get_property(const std::string&) const override {
        return {};
    }
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override {
        return std::make_shared<FakeInnerSyncInferRequest>(shared_from_this(), m_state);
    }

private:
    std::shared_ptr<FakeInnerRequestState> m_state;
};

ov::npuw::GQACompiledModel::CompiledModelFactory fake_inner_factory(
    std::shared_ptr<FakeInnerRequestState> state = std::make_shared<FakeInnerRequestState>()) {
    return [state](const std::shared_ptr<ov::Model>& model,
                   const std::shared_ptr<const ov::IPlugin>& plugin,
                   const ov::AnyMap&) -> std::shared_ptr<ov::npuw::ICompiledModel> {
        return std::make_shared<FakeInnerCompiledModel>(model, plugin, state);
    };
}

// build_gqa_model_with_dynamic_kv_cache()'s past_key/past_value ports are f16; this
// helper fills a real f16 tensor so set_tensor()'s type-check passes.
ov::SoPtr<ov::ITensor> make_f16_kv_cache_tensor(const ov::Shape& shape, float start_val = 0.f) {
    auto tensor = ov::get_tensor_impl(ov::Tensor(ov::element::f16, shape));
    auto* data = reinterpret_cast<ov::float16*>(tensor->data());
    for (size_t i = 0; i < tensor->get_size(); ++i) {
        data[i] = ov::float16(start_val + static_cast<float>(i));
    }
    return tensor;
}
}  // namespace

namespace {
ov::SoPtr<ov::ITensor> make_kv_cache_tensor(const ov::Shape& shape, float start_val = 0.f) {
    auto tensor = ov::get_tensor_impl(ov::Tensor(ov::element::f32, shape));
    auto* data = reinterpret_cast<float*>(tensor->data());
    for (size_t i = 0; i < tensor->get_size(); ++i) {
        data[i] = start_val + static_cast<float>(i);
    }
    return tensor;
}

std::vector<float> to_vec(const ov::SoPtr<ov::ITensor>& t) {
    const auto* data = reinterpret_cast<const float*>(t->data());
    return std::vector<float>(data, data + t->get_size());
}
}  // namespace

TEST_F(GQACompiledModelTest, SharedCallerKvBuffersDoNotAllocateInnerKvTensors) {
    for (const size_t axis : {2u, 3u}) {
        auto state = std::make_shared<FakeInnerRequestState>();
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            build_gqa_model_with_dynamic_kv_cache(axis),
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory(state));
        auto request = compiled->create_infer_request();
        request->query_state();
        EXPECT_TRUE(state->tensors.empty());

        for (const auto& input : compiled->inputs()) {
            const auto& name = input.get_node()->get_friendly_name();
            if (name != "past_keys_0" && name != "past_values_0") {
                continue;
            }
            auto empty = request->get_tensor(input);
            EXPECT_EQ(empty->get_shape().at(axis), 0u);
            EXPECT_EQ(state->tensors.count(name), 0u);
            auto shape = empty->get_shape();
            shape.at(axis) = 16;
            auto tensor = make_f16_kv_cache_tensor(shape, 1.f);
            request->set_tensor(input, tensor);
            const auto output_name = name == "past_keys_0" ? "present_keys_0" : "present_values_0";
            const auto output =
                std::find_if(compiled->outputs().begin(), compiled->outputs().end(), [&](const auto& port) {
                    return port.get_node()->get_friendly_name() == output_name;
                });
            ASSERT_NE(output, compiled->outputs().end());
            request->set_tensor(*output, tensor);
            EXPECT_EQ(state->tensors.at(name)._ptr, tensor._ptr);
            EXPECT_EQ(state->tensors.at(output_name)._ptr, tensor._ptr);
        }
        EXPECT_TRUE(state->allocated_ports.empty());
        ASSERT_NO_THROW(request->infer());
        for (const auto* name : {"past_keys_0", "past_values_0", "present_keys_0", "present_values_0"}) {
            EXPECT_EQ(state->allocated_ports.count(name), 0u);
        }
    }
}

TEST_F(GQACompiledModelTest, PaddingBufferIsLazyZeroedAndReleasedWhenReplaced) {
    for (const size_t axis : {2u, 3u}) {
        auto state = std::make_shared<FakeInnerRequestState>();
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            build_gqa_model_with_dynamic_kv_cache(axis),
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory(state));
        auto request = compiled->create_infer_request();
        const auto input = std::find_if(compiled->inputs().begin(), compiled->inputs().end(), [](const auto& port) {
            return port.get_node()->get_friendly_name() == "past_keys_0";
        });
        ASSERT_NE(input, compiled->inputs().end());
        auto shape = request->get_tensor(*input)->get_shape();
        shape.at(axis) = 4;
        auto short_tensor = make_f16_kv_cache_tensor(shape, 1.f);
        request->set_tensor(*input, short_tensor);
        EXPECT_TRUE(state->tensors.empty());
        ASSERT_NO_THROW(request->infer());
        const auto& padded = state->tensors.at("past_keys_0");
        EXPECT_EQ(padded->get_shape().at(axis), 16u);
        const auto* data = static_cast<const ov::float16*>(padded->data());
        const auto* source_data = static_cast<const ov::float16*>(short_tensor->data());
        const auto row_size = padded->get_shape().back();
        for (size_t index = 0; index < padded->get_size(); ++index) {
            const auto sequence_index = axis == 2 ? (index / row_size) % 16 : index % 16;
            if (sequence_index >= 4) {
                EXPECT_FLOAT_EQ(static_cast<float>(data[index]), 0.f);
            } else {
                const auto source_index = axis == 2 ? (index / (16 * row_size)) * 4 * row_size + index % (16 * row_size)
                                                    : (index / 16) * 4 + index % 16;
                EXPECT_FLOAT_EQ(static_cast<float>(data[index]), static_cast<float>(source_data[source_index]));
            }
        }
        const auto& untouched = state->tensors.at("past_values_0");
        const auto* untouched_data = static_cast<const ov::float16*>(untouched->data());
        for (size_t index = 0; index < untouched->get_size(); ++index) {
            EXPECT_FLOAT_EQ(static_cast<float>(untouched_data[index]), 0.f);
        }
        std::weak_ptr<ov::ITensor> old_padding = padded._ptr;
        shape.at(axis) = 16;
        request->set_tensor(*input, make_f16_kv_cache_tensor(shape));
        EXPECT_TRUE(old_padding.expired());
    }
}

TEST_F(GQACompiledModelTest, SetTensorDoesNotCorruptStaleFullCapacityCallerTensorAfterShortTensor) {
    // Regression test: after a port's inner request got aliased onto a full-capacity
    // caller tensor, a later set_tensor() with a *shorter* tensor left the inner request
    // pointing at the stale, orphaned full tensor; the subsequent sync then wrote the
    // new data straight into it, silently corrupting memory the caller might still hold.
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        fake_inner_factory());
    ASSERT_NE(compiled, nullptr);

    const uint32_t capacity = 16;
    const size_t num_heads = 2, head_size = 16;
    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);

    ov::Output<const ov::Node> past_key_port;
    for (const auto& input : compiled->inputs()) {
        if (input.get_node()->get_friendly_name() == "past_keys_0") {
            past_key_port = input;
        }
    }
    ASSERT_TRUE(past_key_port.get_node());

    // 1) Full-capacity caller tensor -- exercises the "exact capacity" aliasing branch.
    auto full_tensor = make_f16_kv_cache_tensor({1, num_heads, capacity, head_size}, /*start_val=*/0.f);
    request->set_tensor(past_key_port, full_tensor);
    // Poison every element so we can detect any stray writes into this (now stale) tensor.
    auto* full_data = reinterpret_cast<ov::float16*>(full_tensor->data());
    for (size_t i = 0; i < full_tensor->get_size(); ++i) {
        full_data[i] = ov::float16(-1.0f);
    }

    // 2) Short caller tensor for the same port -- used to leave the inner request
    // pointing at `full_tensor` while bookkeeping moved on to the short one.
    const size_t short_len = 4;
    auto short_tensor = make_f16_kv_cache_tensor({1, num_heads, short_len, head_size}, /*start_val=*/0.f);
    request->set_tensor(past_key_port, short_tensor);

    ASSERT_NO_THROW(request->infer());

    // The stale full-capacity caller tensor must be left untouched: it's no longer part
    // of the live request, and the caller may still hold a reference to it.
    for (size_t i = 0; i < full_tensor->get_size(); ++i) {
        EXPECT_FLOAT_EQ(static_cast<float>(full_data[i]), -1.0f)
            << "stale full-capacity caller tensor was corrupted at index " << i;
    }

    // 3) Going back to a full-capacity tensor afterwards must still work (re-alias path).
    auto full_tensor_2 = make_f16_kv_cache_tensor({1, num_heads, capacity, head_size}, /*start_val=*/100.f);
    ASSERT_NO_THROW(request->set_tensor(past_key_port, full_tensor_2));
    ASSERT_NO_THROW(request->infer());
}

TEST_F(GQACompiledModelTest, SetTensorOnDynamicPresentOutputIsHonoredByGetTensorAfterInfer) {
    // Regression test: present_* outputs (not tracked by m_dynamic_kv_cache_axes, which
    // only covers inputs) fell through to the generic "forward as-is" branch, but
    // refresh_present_tensors_locked() still republished its own separately-copied
    // tensor under the same name once past_len < capacity -- diverging from the exact
    // tensor object the caller set.
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        fake_inner_factory());
    ASSERT_NE(compiled, nullptr);

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);

    ov::Output<const ov::Node> past_key_port, present_key_port;
    for (const auto& input : compiled->inputs()) {
        if (input.get_node()->get_friendly_name() == "past_keys_0") {
            past_key_port = input;
        }
    }
    for (const auto& output : compiled->outputs()) {
        if (output.get_node()->get_friendly_name() == "present_keys_0") {
            present_key_port = output;
        }
    }
    ASSERT_TRUE(past_key_port.get_node());
    ASSERT_TRUE(present_key_port.get_node());

    // A short past tensor (4 of 16 capacity) normally makes
    // refresh_present_tensors_locked() copy the valid prefix of the present output into a
    // fresh buffer.
    auto short_past = make_f16_kv_cache_tensor({1, 2, 4, 16}, /*start_val=*/0.f);
    request->set_tensor(past_key_port, short_past);

    // The caller IO-binds the present output to its own full-capacity buffer, as real
    // apps do.
    auto caller_present = make_f16_kv_cache_tensor({1, 2, 16, 16}, /*start_val=*/0.f);
    ASSERT_NO_THROW(request->set_tensor(present_key_port, caller_present));

    ASSERT_NO_THROW(request->infer());

    // get_tensor() must keep returning the exact same tensor object the caller set --
    // not a separate, internally-copied prefix.
    auto returned = request->get_tensor(present_key_port);
    EXPECT_EQ(returned._ptr.get(), caller_present._ptr.get());
}

namespace {
// True if rank-4 `prefix` equals the leading part of `full` along `axis`.
bool is_kv_cache_prefix_of(const ov::SoPtr<ov::ITensor>& prefix, const ov::SoPtr<ov::ITensor>& full, size_t axis) {
    const auto& ps = prefix->get_shape();
    const auto& fs = full->get_shape();
    for (size_t i = 0; i < 4; ++i) {
        if (i != axis && ps[i] != fs[i]) {
            return false;
        }
    }
    const auto* p = static_cast<const ov::float16*>(prefix->data());
    const auto* f = static_cast<const ov::float16*>(full->data());
    for (size_t a = 0; a < ps[0]; ++a) {
        for (size_t b = 0; b < ps[1]; ++b) {
            for (size_t c = 0; c < ps[2]; ++c) {
                for (size_t d = 0; d < ps[3]; ++d) {
                    const auto pi = ((a * ps[1] + b) * ps[2] + c) * ps[3] + d;
                    const auto fi = ((a * fs[1] + b) * fs[2] + c) * fs[3] + d;
                    if (static_cast<float>(p[pi]) != static_cast<float>(f[fi])) {
                        return false;
                    }
                }
            }
        }
    }
    return true;
}
}  // namespace

TEST_F(GQACompiledModelTest, ShortCallerBoundPresentOutputIsFilledFromTheStaticBuffer) {
    // Regression test: a caller that IO-binds a present output shorter than the compiled
    // capacity (its KV buffers are smaller than what NPUW reshaped the layer to) used to
    // be rejected in set_tensor() with "does not match the compiled static shape".
    for (const size_t axis : {2u, 3u}) {
        auto state = std::make_shared<FakeInnerRequestState>();
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            build_gqa_model_with_dynamic_kv_cache(axis),
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory(state));
        auto request = compiled->create_infer_request();

        ov::Output<const ov::Node> past_key_port, present_key_port, present_value_port;
        for (const auto& input : compiled->inputs()) {
            if (input.get_node()->get_friendly_name() == "past_keys_0") {
                past_key_port = input;
            }
        }
        for (const auto& output : compiled->outputs()) {
            if (output.get_node()->get_friendly_name() == "present_keys_0") {
                present_key_port = output;
            } else if (output.get_node()->get_friendly_name() == "present_values_0") {
                present_value_port = output;
            }
        }
        ASSERT_TRUE(past_key_port.get_node());
        ASSERT_TRUE(present_key_port.get_node());
        ASSERT_TRUE(present_value_port.get_node());

        auto short_shape = request->get_tensor(past_key_port)->get_shape();
        short_shape.at(axis) = 4;
        auto full_shape = short_shape;
        full_shape.at(axis) = 16;

        // What the static inner model "produced": the fake request never writes, so plant
        // recognizable content in its present buffers.
        auto inner_present_key = make_f16_kv_cache_tensor(full_shape, 1000.f);
        auto inner_present_value = make_f16_kv_cache_tensor(full_shape, 3000.f);
        state->tensors["present_keys_0"] = inner_present_key;
        state->tensors["present_values_0"] = inner_present_value;

        request->set_tensor(past_key_port, make_f16_kv_cache_tensor(short_shape, 1.f));

        // 1) Bound at the past's length: accepted, filled, same object and shape handed back.
        auto short_present = make_f16_kv_cache_tensor(short_shape, 500.f);
        ASSERT_NO_THROW(request->set_tensor(present_key_port, short_present));
        ASSERT_NO_THROW(request->infer());
        EXPECT_EQ(state->tensors.at("present_keys_0")._ptr, inner_present_key._ptr);
        EXPECT_EQ(request->get_tensor(present_key_port)._ptr, short_present._ptr);
        EXPECT_EQ(short_present->get_shape(), short_shape);
        EXPECT_TRUE(is_kv_cache_prefix_of(short_present, inner_present_key, axis));

        // 2) Bound longer than the result: takes the result's shape, like any dynamic output.
        auto long_shape = short_shape;
        long_shape.at(axis) = 8;
        auto long_present = make_f16_kv_cache_tensor(long_shape, 500.f);
        request->set_tensor(present_key_port, long_present);
        ASSERT_NO_THROW(request->infer());
        EXPECT_EQ(request->get_tensor(present_key_port)._ptr, long_present._ptr);
        EXPECT_EQ(long_present->get_shape(), short_shape);
        EXPECT_TRUE(is_kv_cache_prefix_of(long_present, inner_present_key, axis));

        // 3) The paired past input was never touched: the bound length is kept as is.
        auto value_present = make_f16_kv_cache_tensor(long_shape, 500.f);
        request->set_tensor(present_value_port, value_present);
        ASSERT_NO_THROW(request->infer());
        EXPECT_EQ(value_present->get_shape(), long_shape);
        EXPECT_TRUE(is_kv_cache_prefix_of(value_present, inner_present_value, axis));

        // 4) Caller memory too small for the result can't be grown: a clear error.
        auto tiny_shape = short_shape;
        tiny_shape.at(axis) = 2;
        std::vector<ov::float16> tiny_storage(ov::shape_size(tiny_shape));
        request->set_tensor(present_key_port,
                            ov::get_tensor_impl(ov::Tensor(ov::element::f16, tiny_shape, tiny_storage.data())));
        EXPECT_THROW(request->infer(), ov::Exception);
        request->set_tensor(present_key_port, short_present);

        // 5) Longer than the capacity is still rejected up front.
        auto too_long_shape = short_shape;
        too_long_shape.at(axis) = 17;
        EXPECT_THROW(request->set_tensor(present_key_port, make_f16_kv_cache_tensor(too_long_shape)), ov::Exception);

        // 6) Going back to a full-capacity tensor still binds it directly to the inner request.
        auto full_present = make_f16_kv_cache_tensor(full_shape, 7.f);
        request->set_tensor(present_key_port, full_present);
        ASSERT_NO_THROW(request->infer());
        EXPECT_EQ(state->tensors.at("present_keys_0")._ptr, full_present._ptr);
        EXPECT_EQ(request->get_tensor(present_key_port)._ptr, full_present._ptr);

        // A short rebind must detach the old caller's full-size buffer before inference.
        request->set_tensor(present_key_port, short_present);
        const auto replacement = state->tensors.at("present_keys_0");
        ASSERT_NE(replacement._ptr, full_present._ptr);
        ASSERT_EQ(replacement->get_shape(), full_shape);
        std::fill_n(static_cast<ov::float16*>(replacement->data()), replacement->get_size(), ov::float16{42.f});
        ASSERT_NO_THROW(request->infer());
        EXPECT_EQ(request->get_tensor(present_key_port)._ptr, short_present._ptr);
        EXPECT_TRUE(is_kv_cache_prefix_of(short_present, replacement, axis));
        const auto* old_data = static_cast<const ov::float16*>(full_present->data());
        for (size_t i = 0; i < full_present->get_size(); ++i) {
            EXPECT_EQ(old_data[i], ov::float16(7.f + static_cast<float>(i)));
        }
    }
}

TEST_F(GQACompiledModelTest, GetTensorBeforeSetTensorReturnsZeroSizedDynamicAxisNotFullCapacity) {
    // Regression test: get_tensor() on a dynamic-axis input, called before set_tensor(),
    // used to allocate a fallback tensor at full static capacity -- indistinguishable
    // from "fully populated". Other OV plugins instead zero the dynamic dim, giving an
    // unambiguous "nothing written yet" signal.
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        fake_inner_factory());
    ASSERT_NE(compiled, nullptr);

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);

    ov::Output<const ov::Node> past_key_port;
    for (const auto& input : compiled->inputs()) {
        if (input.get_node()->get_friendly_name() == "past_keys_0") {
            past_key_port = input;
        }
    }
    ASSERT_TRUE(past_key_port.get_node());

    auto tensor = request->get_tensor(past_key_port);
    ASSERT_NE(tensor, nullptr);
    const auto shape = tensor->get_shape();
    ASSERT_EQ(shape.size(), 4u);
    EXPECT_EQ(shape[0], 1u);   // N: static
    EXPECT_EQ(shape[1], 2u);   // H: static
    EXPECT_EQ(shape[2], 0u);   // S: dynamic KV-cache axis -- must be 0, not 16
    EXPECT_EQ(shape[3], 16u);  // E: static
}

TEST_F(GQACompiledModelTest, PresentOutputLenReflectsTotalSeqLenEvenWhenPastInputNeverTouched) {
    // Regression test: refresh_present_tensors_locked() only consulted
    // total_sequence_length once a past_key/value tensor had already been looked up
    // (set_tensor()'d or get_tensor()'d by the caller). A caller that queries every
    // output tensor without ever touching the past_key/value input at all (e.g.
    // up-front IO-binding discovery) got back the full, un-copied capacity instead --
    // the same "ambiguous full tensor" ambiguity already fixed for inputs.
    auto model = build_full_gqa_transformer_model(4, 2, /*do_rotary=*/true, PositionSignal::SeqLenPair);
    make_kv_cache_dynamic(model, /*axis=*/2);
    auto state = std::make_shared<FakeInnerRequestState>();
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        fake_inner_factory(state));
    ASSERT_NE(compiled, nullptr);

    auto request = compiled->create_infer_request();
    ASSERT_NE(request, nullptr);

    ov::Output<const ov::Node> total_seq_len_port, present_key_port;
    for (const auto& input : compiled->inputs()) {
        if (input.get_node()->get_friendly_name() == "total_seq_len") {
            total_seq_len_port = input;
        }
    }
    for (const auto& output : compiled->outputs()) {
        if (output.get_node()->get_friendly_name() == "present_keys_0") {
            present_key_port = output;
        }
    }
    ASSERT_TRUE(total_seq_len_port.get_node());
    ASSERT_TRUE(present_key_port.get_node());

    auto total_seq_len_tensor = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
    *reinterpret_cast<int32_t*>(total_seq_len_tensor->data()) = 5;
    request->set_tensor(total_seq_len_port, total_seq_len_tensor);

    // past_keys_0/past_values_0 are deliberately never touched here.
    ASSERT_NO_THROW(request->infer());

    auto present_tensor = request->get_tensor(present_key_port);
    ASSERT_NE(present_tensor, nullptr);
    EXPECT_EQ(present_tensor->get_shape().at(2), 5u);  // total_seq_len, not the 16-capacity

    *static_cast<int32_t*>(total_seq_len_tensor->data()) = 7;
    ASSERT_NO_THROW(request->infer());
    EXPECT_EQ(request->get_tensor(present_key_port)._ptr, present_tensor._ptr);
    EXPECT_EQ(present_tensor->get_shape().at(2), 7u);

    *static_cast<int32_t*>(total_seq_len_tensor->data()) = 16;
    ASSERT_NO_THROW(request->infer());
    const auto full_result = request->get_tensor(present_key_port);
    EXPECT_EQ(full_result._ptr, state->tensors.at("present_keys_0")._ptr);
    EXPECT_EQ(full_result->get_shape().at(2), 16u);
}

TEST_F(GQACompiledModelTest, RejectsForeignDynamicPortsWithMatchingNames) {
    const ov::AnyMap props{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}};
    const auto compile = [&] {
        return std::make_shared<ov::npuw::GQACompiledModel>(build_gqa_model_with_dynamic_kv_cache(2),
                                                            m_plugin,
                                                            props,
                                                            fake_inner_factory());
    };
    const auto compiled = compile();
    const auto foreign = compile();
    ov::npuw::GQAInferRequest request(compiled);
    for (const auto& name : {"past_keys_0", "present_keys_0"}) {
        const auto& ports = std::string{name} == "past_keys_0" ? foreign->inputs() : foreign->outputs();
        const auto port = std::find_if(ports.begin(), ports.end(), [&](const auto& p) {
            return p.get_node()->get_friendly_name() == name;
        });
        ASSERT_NE(port, ports.end());
        auto shape = port->get_partial_shape();
        shape[2] = 1;
        auto tensor = make_f16_kv_cache_tensor(shape.to_shape());
        EXPECT_THROW(request.get_tensor(*port), ov::Exception);
        EXPECT_THROW(request.set_tensor(*port, tensor), ov::Exception);
    }
}

TEST(GQACompiledModelCopyKvCachePrefixTest, CopiesPrefixAlongAxis2LeftAligned) {
    // [N=1, H=2, S, E=3]: src has S1=2, dst has capacity S2=4.
    auto src = make_kv_cache_tensor({1, 2, 2, 3}, 0.f);
    auto dst = make_kv_cache_tensor({1, 2, 4, 3}, 100.f);

    ASSERT_NO_THROW(ov::npuw::GQAInferRequest::copy_kv_cache_prefix(src, dst, /*axis=*/2));

    const auto dst_values = to_vec(dst);
    // Head 0: src rows [0..5] copied into dst's first 2 (of 4) rows; head 1 likewise.
    EXPECT_EQ(std::vector<float>(dst_values.begin(), dst_values.begin() + 6), (std::vector<float>{0, 1, 2, 3, 4, 5}));
    EXPECT_EQ(std::vector<float>(dst_values.begin() + 12, dst_values.begin() + 18),
              (std::vector<float>{6, 7, 8, 9, 10, 11}));
}

TEST(GQACompiledModelCopyKvCachePrefixTest, CopiesPrefixAlongAxis3LeftAligned) {
    // [N=1, H=1, E=2, S] (transpose_v layout): src has S1=2, dst has capacity S2=4.
    auto src = make_kv_cache_tensor({1, 1, 2, 2}, 0.f);
    auto dst = make_kv_cache_tensor({1, 1, 2, 4}, 100.f);

    ASSERT_NO_THROW(ov::npuw::GQAInferRequest::copy_kv_cache_prefix(src, dst, /*axis=*/3));

    const auto dst_values = to_vec(dst);
    // Row 0 (e=0): src[0,1] into dst's first 2 (of 4) slots; row 1 (e=1) likewise.
    EXPECT_EQ(std::vector<float>(dst_values.begin(), dst_values.begin() + 2), (std::vector<float>{0, 1}));
    EXPECT_EQ(std::vector<float>(dst_values.begin() + 4, dst_values.begin() + 6), (std::vector<float>{2, 3}));
}

TEST(GQACompiledModelCopyKvCachePrefixTest, CopiesMultiBatchPrefixAlongAxes2And3AndHandlesEmptyPrefix) {
    // Axis 2: [B=3, H=2, S, E=3], copy S=2 into capacity S=4.
    {
        auto src = make_kv_cache_tensor({3, 2, 2, 3}, 1.f);
        auto dst = make_kv_cache_tensor({3, 2, 4, 3}, 500.f);
        ASSERT_NO_THROW(ov::npuw::GQAInferRequest::copy_kv_cache_prefix(src, dst, /*axis=*/2));
        const auto src_v = to_vec(src);
        const auto dst_v = to_vec(dst);
        for (size_t b = 0; b < 3; ++b) {
            for (size_t h = 0; h < 2; ++h) {
                for (size_t s = 0; s < 4; ++s) {
                    for (size_t e = 0; e < 3; ++e) {
                        const size_t dst_idx = ((b * 2 + h) * 4 + s) * 3 + e;
                        if (s < 2) {
                            const size_t src_idx = ((b * 2 + h) * 2 + s) * 3 + e;
                            EXPECT_FLOAT_EQ(dst_v[dst_idx], src_v[src_idx]);
                        } else {
                            EXPECT_FLOAT_EQ(dst_v[dst_idx], 500.f + static_cast<float>(dst_idx));
                        }
                    }
                }
            }
        }
    }

    // Axis 3: [B=3, H=2, E=3, S], copy S=2 into capacity S=4.
    {
        auto src = make_kv_cache_tensor({3, 2, 3, 2}, 1.f);
        auto dst = make_kv_cache_tensor({3, 2, 3, 4}, 500.f);
        ASSERT_NO_THROW(ov::npuw::GQAInferRequest::copy_kv_cache_prefix(src, dst, /*axis=*/3));
        const auto src_v = to_vec(src);
        const auto dst_v = to_vec(dst);
        for (size_t b = 0; b < 3; ++b) {
            for (size_t h = 0; h < 2; ++h) {
                for (size_t e = 0; e < 3; ++e) {
                    for (size_t s = 0; s < 4; ++s) {
                        const size_t dst_idx = ((b * 2 + h) * 3 + e) * 4 + s;
                        if (s < 2) {
                            const size_t src_idx = ((b * 2 + h) * 3 + e) * 2 + s;
                            EXPECT_FLOAT_EQ(dst_v[dst_idx], src_v[src_idx]);
                        } else {
                            EXPECT_FLOAT_EQ(dst_v[dst_idx], 500.f + static_cast<float>(dst_idx));
                        }
                    }
                }
            }
        }
    }

    // Empty prefix (src_len == 0 or dst_len == 0) is a validated no-op for multi-batch tensors.
    for (const size_t axis : {size_t{2}, size_t{3}}) {
        const ov::Shape empty_shape = axis == 2 ? ov::Shape{2, 2, 0, 3} : ov::Shape{2, 2, 3, 0};
        const ov::Shape full_shape = axis == 2 ? ov::Shape{2, 2, 4, 3} : ov::Shape{2, 2, 3, 4};
        auto empty = ov::get_tensor_impl(ov::Tensor(ov::element::f32, empty_shape));
        auto dst = make_kv_cache_tensor(full_shape, 42.f);
        const auto before = to_vec(dst);
        ASSERT_NO_THROW(ov::npuw::GQAInferRequest::copy_kv_cache_prefix(empty, dst, axis));
        EXPECT_EQ(to_vec(dst), before);
        ASSERT_NO_THROW(ov::npuw::GQAInferRequest::copy_kv_cache_prefix(dst, empty, axis));
    }
}

// Exercises the wire-format round trip that export_model()/import_model() rely on: outer
// ports and the dynamic-axis map must survive a write/read cycle through the same
// ov::npuw::orc::Stream machinery without losing data.
TEST(GQACompiledModelSerializationTest, RoundTripsOuterModelPortsAndDynamicAxisMap) {
    auto model = build_gqa_model_with_dynamic_kv_cache(2);

    std::vector<ov::Output<const ov::Node>> outer_inputs;
    for (const auto& p : model->get_parameters()) {
        outer_inputs.push_back(p->output(0));
    }
    std::vector<ov::Output<const ov::Node>> outer_outputs;
    for (const auto& r : model->get_results()) {
        outer_outputs.push_back(r->output(0));
    }
    const std::unordered_map<std::string, size_t> axis_map{{"past_keys_0", 2u}, {"past_values_0", 2u}};

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = ov::npuw::orc::Stream::writer(buffer);
    ov::npuw::GQACompiledModel::write_port_list(writer, outer_inputs);
    ov::npuw::GQACompiledModel::write_port_list(writer, outer_outputs);
    writer & axis_map;

    auto reader = ov::npuw::orc::Stream::reader(buffer);
    ov::ParameterVector read_parameters = ov::npuw::GQACompiledModel::read_input_port_list(reader);
    ov::NodeVector read_results = ov::npuw::GQACompiledModel::read_output_port_list(reader);
    std::unordered_map<std::string, size_t> read_axis_map;
    reader & read_axis_map;

    ASSERT_EQ(read_parameters.size(), outer_inputs.size());
    ASSERT_EQ(read_results.size(), outer_outputs.size());
    EXPECT_EQ(read_axis_map, axis_map);

    // Positional correspondence matters: map_port_locked() assumes outer_inputs/outputs
    // line up index-by-index with what's read back, with names/types/shapes preserved.
    for (size_t i = 0; i < outer_inputs.size(); ++i) {
        EXPECT_EQ(read_parameters[i]->get_friendly_name(), outer_inputs[i].get_node()->get_friendly_name());
        EXPECT_EQ(read_parameters[i]->get_element_type(), outer_inputs[i].get_element_type());
        EXPECT_EQ(read_parameters[i]->get_partial_shape(), outer_inputs[i].get_partial_shape());
    }
    for (size_t i = 0; i < outer_outputs.size(); ++i) {
        EXPECT_EQ(read_results[i]->get_friendly_name(), outer_outputs[i].get_node()->get_friendly_name());
        EXPECT_EQ(read_results[i]->get_output_element_type(0), outer_outputs[i].get_element_type());
        EXPECT_EQ(read_results[i]->get_output_partial_shape(0), outer_outputs[i].get_partial_shape());
    }

    // The reconstructed vectors must form a valid ov::Model preserving input/output order.
    auto rebuilt_model =
        std::make_shared<ov::Model>(ov::as_output_vector(read_results), read_parameters, "gqa_outer_model");
    ASSERT_EQ(rebuilt_model->inputs().size(), outer_inputs.size());
    for (size_t i = 0; i < outer_inputs.size(); ++i) {
        EXPECT_EQ(rebuilt_model->input(i).get_node()->get_friendly_name(),
                  outer_inputs[i].get_node()->get_friendly_name());
    }

    bool found_dynamic_past_key = false;
    for (const auto& p : read_parameters) {
        if (p->get_friendly_name() == "past_keys_0") {
            found_dynamic_past_key = true;
            EXPECT_TRUE(p->get_partial_shape().is_dynamic());
            ASSERT_GT(p->get_partial_shape().rank().get_length(), 2);
            EXPECT_TRUE(p->get_partial_shape()[2].is_dynamic());
        }
    }
    EXPECT_TRUE(found_dynamic_past_key);
}

// Regression test: ORT/OVEP matches ports via tensor names (Output::get_names()), not
// friendly name. A reconstructed port with dropped tensor names passes friendly-name
// assertions but still breaks ORT-side lookup -- crashed with ACCESS_VIOLATION before.
TEST(GQACompiledModelSerializationTest, RoundTripsTensorNamesSeparatelyFromFriendlyName) {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, -1, 64});
    param->set_friendly_name("past_keys_0");
    param->output(0).get_tensor().set_names({"past_key_values.0.key"});
    std::vector<ov::Output<const ov::Node>> ports{param->output(0)};

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = ov::npuw::orc::Stream::writer(buffer);
    ov::npuw::GQACompiledModel::write_port_list(writer, ports);
    auto reader = ov::npuw::orc::Stream::reader(buffer);
    auto read_back = ov::npuw::GQACompiledModel::read_input_port_list(reader);

    ASSERT_EQ(read_back.size(), 1u);
    EXPECT_EQ(read_back[0]->get_friendly_name(), "past_keys_0");
    EXPECT_EQ(read_back[0]->output(0).get_names(), std::unordered_set<std::string>{"past_key_values.0.key"});
}

// Regression test: import_model()'s outer_model is a dummy carcass with no real
// GroupQueryAttention ops, so find_total_sequence_length_param_name()/
// find_present_to_past_param_names() can't be re-run on it after a cache hit -- they'd
// silently find nothing, and refresh_present_tensors_locked() would then fall back to
// full capacity (returning uncopied/stale KV-cache content to the caller, which crashed
// an ORT consumer expecting the real valid length). export_model() must therefore write
// these two fields out directly, and import_model() must read them back instead of
// recomputing.
TEST(GQACompiledModelSerializationTest, RoundTripsTotalSeqLenParamNameAndPresentToPastMap) {
    const std::optional<std::string> total_seq_len_param_name{"total_seq_len"};
    const std::unordered_map<std::string, std::string> present_to_past{
        {"present_keys_0/sink_port_0", "past_keys_0"},
        {"present_values_0/sink_port_0", "past_values_0"},
    };

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    {
        auto writer = ov::npuw::orc::Stream::writer(buffer);
        auto mutable_name = total_seq_len_param_name;
        auto mutable_map = present_to_past;
        writer & mutable_name;
        writer & mutable_map;
    }

    std::optional<std::string> read_name;
    std::unordered_map<std::string, std::string> read_map;
    {
        auto reader = ov::npuw::orc::Stream::reader(buffer);
        reader & read_name;
        reader & read_map;
    }

    EXPECT_EQ(read_name, total_seq_len_param_name);
    EXPECT_EQ(read_map, present_to_past);
}

TEST_F(GQACompiledModelTest, BindsStaticInputWhenInnerPresentShapeIsDynamic) {
    using ov::op::internal::GroupQueryAttention;
    using ov::op::internal::GroupQueryAttentionInputs;
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    auto gqa = ov::as_type_ptr<GroupQueryAttention>(model->get_results().front()->input_value(0).get_node_shared_ptr());
    ASSERT_TRUE(gqa);
    auto args = gqa->input_values();
    args.resize(static_cast<size_t>(GroupQueryAttentionInputs::QUERY_SEQLENS),
                ov::op::v0::Constant::create(ov::element::dynamic, ov::Shape{0}, {}));
    args.push_back(ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {1}));
    gqa->set_arguments(args);
    model->validate_nodes_and_infer_types();

    auto factory = [&](const auto& inner, const auto& plugin, const auto& props) {
        EXPECT_TRUE(inner->output(1).get_partial_shape().is_dynamic());
        return fake_inner_factory()(inner, plugin, props);
    };
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        factory);
    ov::npuw::GQAInferRequest request(compiled);
    const auto& port = compiled->inputs().front();
    const auto tensor = make_f16_kv_cache_tensor(port.get_shape());
    ASSERT_NO_THROW(request.set_tensor(port, tensor));
    EXPECT_EQ(request.get_tensor(port)._ptr, tensor._ptr);
}

// Guards the string-based shape/type round trip for a *bounded* dynamic dimension
// (e.g. "1..8192") and a non-f32 element type, both common for real attention-mask/
// KV-cache ports.
TEST(GQACompiledModelSerializationTest, RoundTripsBoundedDynamicDimensionAndNonF32Type) {
    const ov::PartialShape shape{1, 32, ov::Dimension(1, 8192), 64};
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, shape);
    param->set_friendly_name("attention_bias");
    std::vector<ov::Output<const ov::Node>> ports{param->output(0)};

    std::stringstream buffer(std::ios::in | std::ios::out | std::ios::binary);
    auto writer = ov::npuw::orc::Stream::writer(buffer);
    ov::npuw::GQACompiledModel::write_port_list(writer, ports);
    auto reader = ov::npuw::orc::Stream::reader(buffer);
    auto read_back = ov::npuw::GQACompiledModel::read_input_port_list(reader);

    ASSERT_EQ(read_back.size(), 1u);
    EXPECT_EQ(read_back[0]->get_friendly_name(), "attention_bias");
    EXPECT_EQ(read_back[0]->get_element_type(), ov::element::f16);
    ASSERT_EQ(read_back[0]->get_partial_shape().rank().get_length(), 4);
    EXPECT_EQ(read_back[0]->get_partial_shape()[2], ov::Dimension(1, 8192));
    EXPECT_EQ(read_back[0]->get_partial_shape(), shape);
}

TEST(ReshapeToStaticGQATest, ConfiguredSlidingWindowSizeOverridesOpLocalWindowSize) {
    // The op declares local_window_size=6, but the configured sliding_window_size must win.
    auto model = build_gqa_model_with_sliding_window_cache(/*axis=*/2, /*local_window_size=*/6);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/8192, /*sliding_window_size=*/64);
    ASSERT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    // align16(64) + 512 default headroom = 576
    EXPECT_EQ(parameter_shape(model, "past_keys_0"), ov::PartialShape({1, 2, 576, 16}));
    EXPECT_EQ(parameter_shape(model, "past_values_0"), ov::PartialShape({1, 2, 576, 16}));
}

TEST(ReshapeToStaticGQATest, SWALayerGenerateGetsWindowPlusOneBlockForKeyAndTransposedValue) {
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/1);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/16384);
    ASSERT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    // query_len=1 means the generate stage, so the query length is not used as headroom and
    // it goes straight to the 512 default: align16(4095) + align16(512) = 4608
    EXPECT_EQ(parameter_shape(model, "past_keys_30"), ov::PartialShape({1, 10, 4608, 128}));
    EXPECT_EQ(parameter_shape(model, "past_values_30"), ov::PartialShape({1, 10, 128, 4608}));
    EXPECT_FALSE(model->is_dynamic());
}

TEST(ReshapeToStaticGQATest, SWALayerPrefillHeadroomCoversWholeQueryChunk) {
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/512);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/16384);
    ASSERT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    // align16(4095) + align16(512) = 4608, matching the app's sliding_window + prompt_seq_len buffer.
    EXPECT_EQ(parameter_shape(model, "past_keys_30"), ov::PartialShape({1, 10, 4608, 128}));
    EXPECT_EQ(parameter_shape(model, "past_values_30"), ov::PartialShape({1, 10, 128, 4608}));
    EXPECT_FALSE(model->is_dynamic());
}

TEST(ReshapeToStaticGQATest, SWALayerGenerateHeadroomCoversConfiguredSwaHeadroom) {
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/1);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/16384,
                                                       /*sliding_window_size=*/std::nullopt,
                                                       /*sliding_window_headroom=*/512);
    ASSERT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    // Configured headroom is used for the generate stage too: align16(4095) + align16(512) = 4608.
    EXPECT_EQ(parameter_shape(model, "past_keys_30"), ov::PartialShape({1, 10, 4608, 128}));
    EXPECT_EQ(parameter_shape(model, "past_values_30"), ov::PartialShape({1, 10, 128, 4608}));
}

TEST(ReshapeToStaticGQATest, SWALayerConfiguredHeadroomTakesPriorityOverStaticQueryLength) {
    // A configured headroom is user-defined and wins even when it is smaller than the query chunk.
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/1024);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/16384,
                                                       /*sliding_window_size=*/std::nullopt,
                                                       /*sliding_window_headroom=*/512);
    ASSERT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    // The configured 512 is used, not the 1024 query length: align16(4095) + align16(512) = 4608
    EXPECT_EQ(parameter_shape(model, "past_keys_30"), ov::PartialShape({1, 10, 4608, 128}));
    EXPECT_EQ(parameter_shape(model, "past_values_30"), ov::PartialShape({1, 10, 128, 4608}));
}

TEST(ReshapeToStaticGQATest, SWALayerDynamicQueryLengthWithoutHeadroomUsesConcreteFallback) {
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/1);
    for (const auto& name : {"query_30", "key_30", "value_30"}) {
        auto it = std::find_if(model->get_parameters().begin(), model->get_parameters().end(), [&](const auto& p) {
            return p->get_friendly_name() == name;
        });
        ASSERT_NE(it, model->get_parameters().end());
        auto shape = (*it)->get_partial_shape();
        shape[2] = ov::Dimension::dynamic();
        (*it)->set_partial_shape(shape);
    }
    model->validate_nodes_and_infer_types();

    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/16384,
                                                       /*sliding_window_size=*/std::nullopt,
                                                       /*sliding_window_headroom=*/std::nullopt);
    ASSERT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    // No configured headroom and no static query length: align16(4095) + 512 default.
    EXPECT_EQ(parameter_shape(model, "past_keys_30"), ov::PartialShape({1, 10, 4608, 128}));
}

TEST(ReshapeToStaticGQATest, SWALayerUnalignedQueryChunkIsRoundedUpTo16) {
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/100);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/16384);
    ASSERT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    // align16(4095) + align16(100) = 4096 + 112
    EXPECT_EQ(parameter_shape(model, "past_keys_30"), ov::PartialShape({1, 10, 4208, 128}));
    EXPECT_EQ(parameter_shape(model, "past_values_30"), ov::PartialShape({1, 10, 128, 4208}));
}

TEST(ReshapeToStaticGQATest, MixedGlobalAndSlidingLayersKeepDistinctCapacities) {
    // The sliding layer's small capacity must not leak onto the global layer's, and vice
    // versa -- both layers share the same model-wide max_seq_len argument, but only the
    // global layer should actually end up pinned to it.
    auto model = build_gqa_model_with_mixed_global_and_sliding_layers();
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/8192);
    EXPECT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    const auto& params = model->get_parameters();
    auto shape_of = [&](const std::string& name) {
        auto it = std::find_if(params.begin(), params.end(), [&](const auto& parameter) {
            return parameter->get_friendly_name() == name;
        });
        OPENVINO_ASSERT(it != params.end(), "parameter '", name, "' not found");
        return (*it)->get_partial_shape();
    };

    EXPECT_EQ(shape_of("past_keys_global"), ov::PartialShape({1, 2, 8192, 16}));
    EXPECT_EQ(shape_of("past_values_global"), ov::PartialShape({1, 2, 8192, 16}));
    // align16(6) + 512 default headroom = 528
    EXPECT_EQ(shape_of("past_keys_sliding"), ov::PartialShape({1, 2, 528, 16}));
    EXPECT_EQ(shape_of("past_values_sliding"), ov::PartialShape({1, 2, 528, 16}));
}

TEST(ReshapeToStaticGQATest, UsesRtInfoSlidingWindowLayersAsExactCapacityNotMaxSeqLen) {
    // Models declare windowing via rt_info["framework"]["sliding_window_layers"/
    // "sliding_window_size"] instead of op attributes. The declared size (2048) must be
    // used VERBATIM (exact contract with host eviction logic), while max_seq_len (8192)
    // still applies to the layer not listed in sliding_window_layers.
    auto model = build_gqa_model_with_rt_info_sliding_window_layers(/*declared_sliding_window_size=*/2048);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/8192);
    EXPECT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    const auto& params = model->get_parameters();
    auto shape_of = [&](const std::string& name) {
        auto it = std::find_if(params.begin(), params.end(), [&](const auto& parameter) {
            return parameter->get_friendly_name() == name;
        });
        OPENVINO_ASSERT(it != params.end(), "parameter '", name, "' not found");
        return (*it)->get_partial_shape();
    };

    EXPECT_EQ(shape_of("past_keys_global"), ov::PartialShape({1, 2, 8192, 16}));
    EXPECT_EQ(shape_of("past_values_global"), ov::PartialShape({1, 2, 8192, 16}));
    EXPECT_EQ(shape_of("past_keys_sliding"), ov::PartialShape({1, 2, 2048, 16}));
    EXPECT_EQ(shape_of("past_values_sliding"), ov::PartialShape({1, 2, 2048, 16}));
}

TEST(ReshapeToStaticGQATest, RtInfoSlidingWindowSizeIsCappedByMaxSeqLen) {
    // A declared sliding_window_size larger than the configured max_seq_len must not
    // blow past the model-wide context budget -- cap it instead of pinning it verbatim.
    auto model = build_gqa_model_with_rt_info_sliding_window_layers(/*declared_sliding_window_size=*/4096);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/1024);
    EXPECT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    const auto& params = model->get_parameters();
    auto it = std::find_if(params.begin(), params.end(), [](const auto& parameter) {
        return parameter->get_friendly_name() == "past_keys_sliding";
    });
    ASSERT_NE(it, params.end());
    EXPECT_EQ((*it)->get_partial_shape(), ov::PartialShape({1, 2, 1024, 16}));
}

TEST(ReshapeToStaticGQATest, SeqlensNameHintFallbackAppliesConfiguredDefaultCapacity) {
    // Last-resort case: no rt_info, no op attribute -- only a shared SEQLENS_K/
    // TOTAL_SEQUENCE_LENGTH name hinting "sliding" plus a caller-configured default.
    // The sliding layer gets the configured default; the full layer keeps max_seq_len.
    auto model = build_gqa_model_with_seqlens_name_hint(/*name_hint=*/true);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/8192, /*sliding_window_size=*/2048);
    EXPECT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    const auto& params = model->get_parameters();
    auto shape_of = [&](const std::string& name) {
        auto it = std::find_if(params.begin(), params.end(), [&](const auto& parameter) {
            return parameter->get_friendly_name() == name;
        });
        OPENVINO_ASSERT(it != params.end(), "parameter '", name, "' not found");
        return (*it)->get_partial_shape();
    };

    EXPECT_EQ(shape_of("past_keys_global"), ov::PartialShape({1, 2, 8192, 16}));
    EXPECT_EQ(shape_of("past_values_global"), ov::PartialShape({1, 2, 8192, 16}));
    EXPECT_EQ(shape_of("past_keys_sliding"), ov::PartialShape({1, 2, 2048, 16}));
    EXPECT_EQ(shape_of("past_values_sliding"), ov::PartialShape({1, 2, 2048, 16}));
}

TEST(ReshapeToStaticGQATest, SeqlensNameHintFallbackIsOptInOnly) {
    // The fallback must do nothing unless the caller configured a default -- never
    // guessed implicitly, to avoid silently reshaping a model that wasn't asked for.
    auto model = build_gqa_model_with_seqlens_name_hint(/*name_hint=*/true);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/8192);
    EXPECT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    const auto& params = model->get_parameters();
    auto it = std::find_if(params.begin(), params.end(), [](const auto& parameter) {
        return parameter->get_friendly_name() == "past_keys_sliding";
    });
    ASSERT_NE(it, params.end());
    EXPECT_EQ((*it)->get_partial_shape(), ov::PartialShape({1, 2, 8192, 16}));
}

TEST(ReshapeToStaticGQATest, SeqlensNameHintFallbackDoesNothingWithoutNameHint) {
    // No rt_info, no op attribute, no "sliding" name hint -- no signal to act on, so a
    // configured default must not affect either layer.
    auto model = build_gqa_model_with_seqlens_name_hint(/*name_hint=*/false);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/8192, /*sliding_window_size=*/2048);
    EXPECT_NO_THROW(reshape_to_static_gqa.run_on_model(model));

    const auto& params = model->get_parameters();
    auto shape_of = [&](const std::string& name) {
        auto it = std::find_if(params.begin(), params.end(), [&](const auto& parameter) {
            return parameter->get_friendly_name() == name;
        });
        OPENVINO_ASSERT(it != params.end(), "parameter '", name, "' not found");
        return (*it)->get_partial_shape();
    };

    EXPECT_EQ(shape_of("past_keys_global"), ov::PartialShape({1, 2, 8192, 16}));
    EXPECT_EQ(shape_of("past_keys_sliding"), ov::PartialShape({1, 2, 8192, 16}));
}

namespace {
ov::PartialShape reshaped_parameter_shape(const std::shared_ptr<ov::Model>& model,
                                          const std::string& name,
                                          size_t max_seq_len,
                                          std::optional<size_t> sliding_window_size = std::nullopt,
                                          std::optional<size_t> sliding_window_headroom = std::nullopt) {
    ov::npuw::ReshapeToStaticGQA(max_seq_len, sliding_window_size, sliding_window_headroom).run_on_model(model);
    return parameter_shape(model, name);
}
}  // namespace

TEST(ReshapeToStaticGQATest, AppManagedSlidingLayerGetsWindowPlusHeadroom) {
    // Regression test: exports whose sliding cache is evicted by the application keep
    // sliding_window_cache off, so the op-attribute rule skipped them and every sliding
    // layer was pinned to the model-wide max_seq_len -- far larger than the buffers the
    // application binds. They carry the same window, so they get the same rule.

    // Generate (one token per call): the window plus the default 512-token headroom.
    auto generate = build_gqa_model_with_seqlens_name_hint(/*name_hint=*/true, /*sliding_local_window_size=*/512);
    EXPECT_EQ(reshaped_parameter_shape(generate, "past_keys_sliding", 32768), ov::PartialShape({1, 2, 1024, 16}));
    EXPECT_EQ(parameter_shape(generate, "past_values_sliding"), ov::PartialShape({1, 2, 1024, 16}));
    EXPECT_EQ(parameter_shape(generate, "past_keys_global"), ov::PartialShape({1, 2, 32768, 16}));

    // Generate sharing buffers with a 1024-token prefill: the headroom has to be given.
    generate = build_gqa_model_with_seqlens_name_hint(true, 512);
    EXPECT_EQ(reshaped_parameter_shape(generate, "past_keys_sliding", 32768, std::nullopt, 1024),
              ov::PartialShape({1, 2, 1536, 16}));

    // Prefill: the headroom is the chunk the model takes per call.
    auto prefill = build_gqa_model_with_seqlens_name_hint(true, 512, /*query_len=*/1024);
    EXPECT_EQ(reshaped_parameter_shape(prefill, "past_keys_sliding", 32768), ov::PartialShape({1, 2, 1536, 16}));
    EXPECT_EQ(parameter_shape(prefill, "past_keys_global"), ov::PartialShape({1, 2, 32768, 16}));
}

TEST(ReshapeToStaticGQATest, ConfiguredSlidingCapacityStillWinsForAppManagedSlidingLayer) {
    auto model = build_gqa_model_with_seqlens_name_hint(/*name_hint=*/true, /*sliding_local_window_size=*/512);
    EXPECT_EQ(reshaped_parameter_shape(model, "past_keys_sliding", 32768, /*sliding_window_size=*/1536),
              ov::PartialShape({1, 2, 1536, 16}));
}

TEST(ReshapeToStaticGQATest, WindowedAttentionWithoutSlidingSeqlensKeepsFullCapacity) {
    // local_window_size alone only limits attention; without the "sliding" sequence-length
    // inputs nothing says the cache itself is window-sized.
    auto model = build_gqa_model_with_seqlens_name_hint(/*name_hint=*/false, /*sliding_local_window_size=*/512);
    EXPECT_EQ(reshaped_parameter_shape(model, "past_keys_sliding", 32768), ov::PartialShape({1, 2, 32768, 16}));
}

TEST(ReshapeToStaticGQATest, AllowsOrdinaryDynamicKvCacheWithoutSlidingWindowCache) {
    // Sanity check: ordinary (sliding_window_cache=false) dynamic KV-cache models must
    // keep reshaping successfully -- the new check must not become overly broad.
    auto model = build_gqa_model_with_dynamic_kv_cache(/*axis=*/2);
    ov::npuw::ReshapeToStaticGQA reshape_to_static_gqa(/*max_seq_len=*/16);
    EXPECT_NO_THROW(reshape_to_static_gqa.run_on_model(model));
}

TEST(GQACompiledModelPresentAxisTest, FindsDynamicPresentOutputsAtAxis2) {
    // past_keys_0/past_values_0's dynamic axis propagates (present = past + current) to
    // present_keys_0/present_values_0 becoming dynamic too.
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    std::vector<ov::Output<const ov::Node>> outputs;
    for (const auto& result : model->get_results()) {
        std::shared_ptr<const ov::Node> node = result;
        outputs.emplace_back(node, 0);
    }
    auto axes = ov::npuw::GQACompiledModel::find_dynamic_kv_cache_output_axes(outputs);
    ASSERT_EQ(axes.count("present_keys_0"), 1u);
    ASSERT_EQ(axes.count("present_values_0"), 1u);
    EXPECT_EQ(axes.at("present_keys_0"), 2u);
    EXPECT_EQ(axes.at("present_values_0"), 2u);
}

TEST(GQACompiledModelPresentAxisTest, IgnoresFullyStaticPresentOutputs) {
    auto model = build_full_gqa_transformer_model();  // no dynamic dims anywhere
    std::vector<ov::Output<const ov::Node>> outputs;
    for (const auto& result : model->get_results()) {
        std::shared_ptr<const ov::Node> node = result;
        outputs.emplace_back(node, 0);
    }
    auto axes = ov::npuw::GQACompiledModel::find_dynamic_kv_cache_output_axes(outputs);
    EXPECT_TRUE(axes.empty());
}

TEST(GQACompiledModelPresentAxisTest, MatchesSinkPortSuffixedFriendlyName) {
    // Mirrors the ONNX frontend's Result-node convention: appends "/sink_port_0" to the
    // friendly name while the tensor name stays clean.
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    for (const auto& result : model->get_results()) {
        if (result->get_friendly_name() == "present_keys_0") {
            result->set_friendly_name("present_keys_0/sink_port_0");
        }
    }
    std::vector<ov::Output<const ov::Node>> outputs;
    for (const auto& result : model->get_results()) {
        std::shared_ptr<const ov::Node> node = result;
        outputs.emplace_back(node, 0);
    }
    auto axes = ov::npuw::GQACompiledModel::find_dynamic_kv_cache_output_axes(outputs);
    ASSERT_EQ(axes.count("present_keys_0/sink_port_0"), 1u);
    EXPECT_EQ(axes.at("present_keys_0/sink_port_0"), 2u);
}

TEST(GQACompiledModelPresentAxisTest, MatchesDotStylePresentNamingScheme) {
    // Regression test: identify_case() accepts dot-style present naming (e.g.
    // "present.0.key"), but find_dynamic_kv_cache_output_axes() used to only match
    // "present_key"/"present_value" -- leaving dot-style present outputs uncopied and
    // get_tensor() returning the full static inner tensor.
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    for (const auto& result : model->get_results()) {
        if (result->get_friendly_name() == "present_keys_0") {
            result->set_friendly_name("present.0.key");
        } else if (result->get_friendly_name() == "present_values_0") {
            result->set_friendly_name("present.0.value");
        }
    }
    std::vector<ov::Output<const ov::Node>> outputs;
    for (const auto& result : model->get_results()) {
        std::shared_ptr<const ov::Node> node = result;
        outputs.emplace_back(node, 0);
    }
    auto axes = ov::npuw::GQACompiledModel::find_dynamic_kv_cache_output_axes(outputs);
    ASSERT_EQ(axes.count("present.0.key"), 1u);
    ASSERT_EQ(axes.count("present.0.value"), 1u);
    EXPECT_EQ(axes.at("present.0.key"), 2u);
    EXPECT_EQ(axes.at("present.0.value"), 2u);
}

// find_present_to_past_param_names() derives the present->past mapping from the GQA
// op's own graph connections, not string name-rewriting -- so it works regardless of
// the model's actual naming convention.
TEST(GQACompiledModelPresentToPastParamNamesTest, MapsUnderscoreStyleNames) {
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    auto map = ov::npuw::GQACompiledModel::find_present_to_past_param_names(model);
    ASSERT_EQ(map.count("present_keys_0"), 1u);
    ASSERT_EQ(map.count("present_values_0"), 1u);
    EXPECT_EQ(map.at("present_keys_0"), "past_keys_0");
    EXPECT_EQ(map.at("present_values_0"), "past_values_0");
}

// Regression test: onnxruntime-genai dot-style naming has present outputs
// "present.0.key"/"present.0.value" but past inputs "past_key_values.0.key"/
// "past_key_values.0.value" -- a naive substring swap would wrongly produce "past.0.key",
// matching no real Parameter and silently defeating the present->past length lookup.
TEST(GQACompiledModelPresentToPastParamNamesTest, MapsDotStyleNamesNotMatchingSubstringSwap) {
    auto model = build_gqa_model_with_dynamic_kv_cache(2);
    for (const auto& parameter : model->get_parameters()) {
        if (parameter->get_friendly_name() == "past_keys_0") {
            parameter->set_friendly_name("past_key_values.0.key");
        } else if (parameter->get_friendly_name() == "past_values_0") {
            parameter->set_friendly_name("past_key_values.0.value");
        }
    }
    for (const auto& result : model->get_results()) {
        if (result->get_friendly_name() == "present_keys_0") {
            result->set_friendly_name("present.0.key");
        } else if (result->get_friendly_name() == "present_values_0") {
            result->set_friendly_name("present.0.value");
        }
    }
    auto map = ov::npuw::GQACompiledModel::find_present_to_past_param_names(model);
    ASSERT_EQ(map.count("present.0.key"), 1u);
    ASSERT_EQ(map.count("present.0.value"), 1u);
    EXPECT_EQ(map.at("present.0.key"), "past_key_values.0.key");
    EXPECT_EQ(map.at("present.0.value"), "past_key_values.0.value");
}

TEST(GQACompiledModelPresentToPastParamNamesTest, MapsTransposedValueNames) {
    // --transpose_v inserts Transpose(2 inputs: data + perm) on past_values and present_values.
    auto model = build_real_sliding_gqa_layer_with_transposed_value(/*query_len=*/1);
    auto map = ov::npuw::GQACompiledModel::find_present_to_past_param_names(model);
    ASSERT_EQ(map.count("present_keys_30"), 1u);
    ASSERT_EQ(map.count("present_values_30"), 1u);
    EXPECT_EQ(map.at("present_keys_30"), "past_keys_30");
    EXPECT_EQ(map.at("present_values_30"), "past_values_30");
}

TEST_F(GQACompiledModelTest, ShortCallerBoundPresentOutputWorksWithTransposedValue) {
    auto model = build_gqa_model_with_dynamic_kv_cache(/*axis=*/2);
    apply_transpose_v_layout(model);

    auto state = std::make_shared<FakeInnerRequestState>();
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        fake_inner_factory(state));
    auto request = compiled->create_infer_request();

    ov::Output<const ov::Node> past_value_port, present_value_port;
    for (const auto& input : compiled->inputs()) {
        if (input.get_node()->get_friendly_name() == "past_values_0") {
            past_value_port = input;
        }
    }
    for (const auto& output : compiled->outputs()) {
        if (output.get_node()->get_friendly_name() == "present_values_0") {
            present_value_port = output;
        }
    }
    ASSERT_TRUE(past_value_port.get_node());
    ASSERT_TRUE(present_value_port.get_node());
    ASSERT_EQ(past_value_port.get_partial_shape(), (ov::PartialShape{1, 2, 16, ov::Dimension::dynamic()}));

    const ov::Shape short_shape{1, 2, 16, 4};
    const ov::Shape bound_shape{1, 2, 16, 8};
    const ov::Shape full_shape{1, 2, 16, 16};
    auto inner_present_value = make_f16_kv_cache_tensor(full_shape, 2000.f);
    state->tensors["present_values_0"] = inner_present_value;

    request->set_tensor(past_value_port, make_f16_kv_cache_tensor(short_shape, 1.f));
    auto caller_present = make_f16_kv_cache_tensor(bound_shape, 500.f);
    ASSERT_NO_THROW(request->set_tensor(present_value_port, caller_present));
    ASSERT_NO_THROW(request->infer());
    EXPECT_EQ(request->get_tensor(present_value_port)._ptr, caller_present._ptr);
    EXPECT_EQ(caller_present->get_shape(), short_shape);
    EXPECT_TRUE(is_kv_cache_prefix_of(caller_present, inner_present_value, /*axis=*/3));
}

TEST_F(GQACompiledModelTest, InputOnlyAndOutputOnlyTransposedValueUsesPastAxis) {
    for (const auto& [transpose_input, transpose_output] : {std::pair{true, false}, std::pair{false, true}}) {
        auto model = build_gqa_model_with_dynamic_kv_cache(/*axis=*/2);
        apply_transpose_v_layout(model, transpose_input, transpose_output);

        auto state = std::make_shared<FakeInnerRequestState>();
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model,
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory(state));
        auto request = compiled->create_infer_request();

        ov::Output<const ov::Node> past_value_port, present_value_port;
        for (const auto& input : compiled->inputs()) {
            if (input.get_node()->get_friendly_name() == "past_values_0") {
                past_value_port = input;
            }
        }
        for (const auto& output : compiled->outputs()) {
            if (output.get_node()->get_friendly_name() == "present_values_0") {
                present_value_port = output;
            }
        }
        ASSERT_TRUE(past_value_port.get_node());
        ASSERT_TRUE(present_value_port.get_node());

        const ov::Shape past_shape = transpose_input ? ov::Shape{1, 2, 16, 4} : ov::Shape{1, 2, 4, 16};
        const ov::Shape expected_present_shape = transpose_output ? ov::Shape{1, 2, 16, 4} : ov::Shape{1, 2, 4, 16};
        const ov::Shape inner_present_shape{1, 2, 16, 16};
        const size_t output_axis = transpose_output ? 3 : 2;
        auto inner_present_value = make_f16_kv_cache_tensor(inner_present_shape, 3000.f);
        state->tensors["present_values_0"] = inner_present_value;

        request->set_tensor(past_value_port, make_f16_kv_cache_tensor(past_shape, 1.f));
        ASSERT_NO_THROW(request->infer());
        auto out = request->get_tensor(present_value_port);
        EXPECT_EQ(out->get_shape(), expected_present_shape);
        EXPECT_TRUE(is_kv_cache_prefix_of(out, inner_present_value, output_axis));
    }
}

TEST_F(GQACompiledModelTest, ShrinkingDynamicInputClearsStaleTailInPrivateBuffer) {
    auto state = std::make_shared<FakeInnerRequestState>();
    auto model = build_gqa_model_with_dynamic_attention_bias(/*dynamic_kv_cache=*/true);
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        fake_inner_factory(state));
    auto request = compiled->create_infer_request();

    ov::Output<const ov::Node> bias_port;
    for (const auto& input : compiled->inputs()) {
        if (input.get_node()->get_friendly_name() == "attention_mask") {
            bias_port = input;
            break;
        }
    }
    ASSERT_TRUE(bias_port.get_node());

    auto long_bias = make_f16_kv_cache_tensor({1, 1, 4, 8}, /*start_val=*/-10.f);
    request->set_tensor(bias_port, long_bias);
    ASSERT_NO_THROW(request->infer());

    auto short_bias = make_f16_kv_cache_tensor({1, 1, 4, 3}, /*start_val=*/1.f);
    request->set_tensor(bias_port, short_bias);
    ASSERT_NO_THROW(request->infer());

    const auto& padded = state->tensors.at("attention_mask");
    ASSERT_EQ(padded->get_shape(), (ov::Shape{1, 1, 4, 16}));
    const auto* data = static_cast<const ov::float16*>(padded->data());
    for (size_t row = 0; row < 4; ++row) {
        for (size_t col = 3; col < 16; ++col) {
            EXPECT_FLOAT_EQ(static_cast<float>(data[row * 16 + col]), 0.f)
                << "stale attention_mask tail at row=" << row << " col=" << col;
        }
    }
}

TEST_F(GQACompiledModelTest, PrivateBufferRangeZerosStaleTailWhenInputLengthShrinks) {
    for (const size_t axis : {size_t{2}, size_t{3}}) {
        auto state = std::make_shared<FakeInnerRequestState>();
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            build_gqa_model_with_dynamic_kv_cache(axis),
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory(state));
        auto request = compiled->create_infer_request();

        const auto input = std::find_if(compiled->inputs().begin(), compiled->inputs().end(), [](const auto& port) {
            return port.get_node()->get_friendly_name() == "past_keys_0";
        });
        ASSERT_NE(input, compiled->inputs().end());
        auto shape = request->get_tensor(*input)->get_shape();

        auto seq_idx_of = [&](size_t flat_idx, size_t row_size) {
            return axis == 2 ? (flat_idx / row_size) % 16 : flat_idx % 16;
        };

        // 1) Populate [0, 8) in the private buffer.
        shape.at(axis) = 8;
        auto long_tensor = make_f16_kv_cache_tensor(shape, 10.f);
        request->set_tensor(*input, long_tensor);
        ASSERT_NO_THROW(request->infer());

        // Plant a sentinel at slot 12 (>= dirty_len=8): range-only zeroing must clear
        // [3, 8) on shrink without touching slots beyond dirty_len.
        const auto& padded = state->tensors.at("past_keys_0");
        ASSERT_EQ(padded->get_shape().at(axis), 16u);
        auto* data = static_cast<ov::float16*>(padded->data());
        const size_t row_size = padded->get_shape().back();
        for (size_t i = 0; i < padded->get_size(); ++i) {
            if (seq_idx_of(i, row_size) == 12) {
                data[i] = ov::float16(7.5f);
            }
        }

        // 2) Shrink to 3: [0, 3) copied, [3, 8) zeroed, slot 12 untouched.
        shape.at(axis) = 3;
        auto short_tensor = make_f16_kv_cache_tensor(shape, 200.f);
        request->set_tensor(*input, short_tensor);
        ASSERT_NO_THROW(request->infer());
        const auto* short_data = static_cast<const ov::float16*>(short_tensor->data());
        for (size_t i = 0; i < padded->get_size(); ++i) {
            const size_t seq_idx = seq_idx_of(i, row_size);
            if (seq_idx < 3) {
                const size_t src_idx =
                    axis == 2 ? (i / (16 * row_size)) * 3 * row_size + i % (16 * row_size) : (i / 16) * 3 + i % 16;
                EXPECT_FLOAT_EQ(static_cast<float>(data[i]), static_cast<float>(short_data[src_idx]));
            } else if (seq_idx == 12) {
                EXPECT_FLOAT_EQ(static_cast<float>(data[i]), 7.5f) << "range zeroing unexpectedly touched slot 12";
            } else {
                EXPECT_FLOAT_EQ(static_cast<float>(data[i]), 0.f) << "axis=" << axis << " stale slot=" << seq_idx;
            }
        }

        // 3) Shrink to 0: [0, 3) zeroed as well.
        shape.at(axis) = 0;
        request->set_tensor(*input, ov::get_tensor_impl(ov::Tensor(ov::element::f16, shape)));
        ASSERT_NO_THROW(request->infer());
        for (size_t i = 0; i < padded->get_size(); ++i) {
            const size_t seq_idx = seq_idx_of(i, row_size);
            if (seq_idx != 12) {
                EXPECT_FLOAT_EQ(static_cast<float>(data[i]), 0.f) << "axis=" << axis << " non-zero slot=" << seq_idx;
            }
        }
    }
}

TEST_F(GQACompiledModelTest, MixedLayersUsePerPresentTotalSeqLenAndOrcV1RoundTrip) {
    auto model = build_gqa_model_with_seqlens_name_hint(/*name_hint=*/true);
    auto present_to_total = ov::npuw::GQACompiledModel::find_present_to_total_seq_len_param_names(model);
    ASSERT_EQ(present_to_total.size(), 4u);
    EXPECT_EQ(present_to_total.at("present_keys_global"), "total_seq_len_full");
    EXPECT_EQ(present_to_total.at("present_values_global"), "total_seq_len_full");
    EXPECT_EQ(present_to_total.at("present_keys_sliding"), "total_seq_len_sliding");
    EXPECT_EQ(present_to_total.at("present_values_sliding"), "total_seq_len_sliding");

    // 1) Runtime per-present refresh + per-output capacity checks via fake inner request.
    {
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model->clone(),
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "64"}, {"NPUW_LLM_SWA_LEN", "32"}},
            fake_inner_factory());
        auto req = compiled->create_infer_request();
        auto find_in = [&](const char* name) {
            for (const auto& p : compiled->inputs()) {
                if (p.get_node()->get_friendly_name() == name) {
                    return p;
                }
            }
            return ov::Output<const ov::Node>{};
        };
        auto find_out = [&](const char* name) {
            for (const auto& p : compiled->outputs()) {
                if (p.get_node()->get_friendly_name() == name) {
                    return p;
                }
            }
            return ov::Output<const ov::Node>{};
        };
        auto set_i32 = [&](const char* name, int32_t v) {
            auto t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
            *reinterpret_cast<int32_t*>(t->data()) = v;
            req->set_tensor(find_in(name), t);
        };

        set_i32("total_seq_len_sliding", 5);
        set_i32("total_seq_len_full", 12);
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(find_out("present_keys_sliding"))->get_shape().at(2), 5u);
        EXPECT_EQ(req->get_tensor(find_out("present_values_sliding"))->get_shape().at(2), 5u);
        EXPECT_EQ(req->get_tensor(find_out("present_keys_global"))->get_shape().at(2), 12u);
        EXPECT_EQ(req->get_tensor(find_out("present_values_global"))->get_shape().at(2), 12u);

        // Non-rolling app-managed sliding layer (capacity 32) rejects total > 32.
        set_i32("total_seq_len_sliding", 33);
        set_i32("total_seq_len_full", 12);
        OV_EXPECT_THROW_HAS_SUBSTRING(req->infer(), ov::Exception, "exceeds compiled KV-cache capacity");

        // Global layer (capacity 64) rejects total > 64.
        set_i32("total_seq_len_sliding", 5);
        set_i32("total_seq_len_full", 65);
        OV_EXPECT_THROW_HAS_SUBSTRING(req->infer(), ov::Exception, "exceeds compiled KV-cache capacity");
    }

    // 2) ORC v1 export/import round-trip preserves per-present total_seq_len mappings.
    auto static_model = model->clone();
    ov::npuw::ReshapeToStaticGQA(/*max_seq_len=*/64, /*sliding_window_size=*/32).run_on_model(static_model);
    const auto& static_inputs = std::const_pointer_cast<const ov::Model>(static_model)->inputs();
    const auto& static_outputs = std::const_pointer_cast<const ov::Model>(static_model)->outputs();

    auto test_props = base_props();
    merge_props(test_props,
                ov::AnyMap{ov::intel_npu::npuw::llm::max_context_len(64u), ov::intel_npu::npuw::llm::swa_len(32u)});

    auto mock_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    auto mock_compiled_model = std::make_shared<testing::NiceMock<ov::MockICompiledModel>>(static_model, m_plugin);
    m_plugin->set_core(mock_core);
    setup_mocks(static_inputs, static_outputs, mock_core, mock_compiled_model);

    auto compiled = std::make_unique<ov::npuw::GQACompiledModel>(model, m_plugin, test_props);
    std::stringstream stream;
    ASSERT_NO_THROW(compiled->export_model(stream));
    {
        const auto saved_pos = stream.tellg();
        const auto header = ov::npuw::orc::read_file_header(stream);
        EXPECT_EQ(header.schema_uuid, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
        ov::npuw::orc::ScopedReadSection root(stream);
        EXPECT_EQ(root.header().version, 1u);
        stream.clear();
        stream.seekg(saved_pos);
    }

    EXPECT_CALL(
        *mock_core,
        import_model(testing::An<std::istream&>(), testing::An<const std::string&>(), testing::An<const ov::AnyMap&>()))
        .Times(testing::AtLeast(1))
        .WillRepeatedly(testing::Return(mock_compiled_model));
    std::shared_ptr<ov::npuw::GQACompiledModel> imported;
    ASSERT_NO_THROW(imported = std::dynamic_pointer_cast<ov::npuw::GQACompiledModel>(
                        ov::npuw::ICompiledModel::import_model(stream, m_plugin, {})));
    ASSERT_NE(imported, nullptr);
    EXPECT_EQ(stream.peek(), EOF);
    EXPECT_EQ(imported->present_to_total_seq_len_param_names(), present_to_total);
    EXPECT_TRUE(imported->rolling_kv_cache_output_names().empty());
}

TEST_F(GQACompiledModelTest, SingleTotalSeqLenWritesOrcV0AndImportsCleanly) {
    auto model = build_full_gqa_transformer_model(4, 2, /*do_rotary=*/true, PositionSignal::SeqLenPair);
    make_kv_cache_dynamic(model, /*axis=*/2);

    // 1) Runtime capacity enforcement on single-total non-rolling model.
    {
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model->clone(),
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory());
        auto req = compiled->create_infer_request();
        ov::Output<const ov::Node> total_port;
        for (const auto& p : compiled->inputs()) {
            if (p.get_node()->get_friendly_name() == "total_seq_len") {
                total_port = p;
            }
        }
        ASSERT_TRUE(total_port.get_node());
        auto set_total = [&](int32_t v) {
            auto t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
            *reinterpret_cast<int32_t*>(t->data()) = v;
            req->set_tensor(total_port, t);
        };
        set_total(16);
        ASSERT_NO_THROW(req->infer());
        set_total(17);
        OV_EXPECT_THROW_HAS_SUBSTRING(req->infer(), ov::Exception, "exceeds compiled KV-cache capacity");
    }

    // 2) Single non-rolling total_seq_len emits ORC v0 for backward compatibility.
    auto static_model = model->clone();
    ov::npuw::ReshapeToStaticGQA(/*max_seq_len=*/16).run_on_model(static_model);
    const auto& static_inputs = std::const_pointer_cast<const ov::Model>(static_model)->inputs();
    const auto& static_outputs = std::const_pointer_cast<const ov::Model>(static_model)->outputs();

    auto test_props = base_props();
    merge_props(test_props, ov::AnyMap{ov::intel_npu::npuw::llm::max_context_len(16u)});

    auto mock_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    auto mock_compiled_model = std::make_shared<testing::NiceMock<ov::MockICompiledModel>>(static_model, m_plugin);
    m_plugin->set_core(mock_core);
    setup_mocks(static_inputs, static_outputs, mock_core, mock_compiled_model);

    auto compiled = std::make_unique<ov::npuw::GQACompiledModel>(model, m_plugin, test_props);
    std::stringstream stream;
    ASSERT_NO_THROW(compiled->export_model(stream));

    {
        const auto saved_pos = stream.tellg();
        const auto header = ov::npuw::orc::read_file_header(stream);
        EXPECT_EQ(header.schema_uuid, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
        ov::npuw::orc::ScopedReadSection root(stream);
        EXPECT_EQ(root.header().version, 0u);
        ov::npuw::orc::ScopedReadSection meta(stream);
        EXPECT_EQ(meta.header().version, 1u);
        stream.clear();
        stream.seekg(saved_pos);
    }

    EXPECT_CALL(
        *mock_core,
        import_model(testing::An<std::istream&>(), testing::An<const std::string&>(), testing::An<const ov::AnyMap&>()))
        .Times(testing::AtLeast(1))
        .WillRepeatedly(testing::Return(mock_compiled_model));
    std::shared_ptr<ov::npuw::GQACompiledModel> imported;
    ASSERT_NO_THROW(imported = std::dynamic_pointer_cast<ov::npuw::GQACompiledModel>(
                        ov::npuw::ICompiledModel::import_model(stream, m_plugin, {})));
    ASSERT_NE(imported, nullptr);
    EXPECT_EQ(stream.peek(), EOF);
    EXPECT_EQ(imported->present_to_total_seq_len_param_names().at("present_keys_0"), "total_seq_len");
    EXPECT_EQ(imported->present_to_total_seq_len_param_names().at("present_values_0"), "total_seq_len");
    EXPECT_EQ(imported->total_seq_len_max_capacities().at("total_seq_len"), 16u);
    EXPECT_TRUE(imported->rolling_kv_cache_output_names().empty());
    EXPECT_EQ(imported->get_property(ov::intel_npu::npuw::llm::max_context_len.name()).as<uint32_t>(), 16u);
}

TEST_F(GQACompiledModelTest, RuntimeTotalSeqLenCapacityChecksDistinguishRollingAndNonRolling) {
    // 1) Rolling sliding-only model where physical ring capacity == max_context_len == 32:
    // cumulative logical total_sequence_length > 32 is legitimate, while physical past
    // tensor > 32 is still rejected, and ORC v1 round-trip preserves rolling metadata.
    {
        auto model = build_gqa_model_with_sliding_window_cache(/*axis=*/2, /*local_window_size=*/6);
        auto compiled_fake = std::make_shared<ov::npuw::GQACompiledModel>(
            model->clone(),
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "32"}, {"NPUW_LLM_SWA_HEADROOM", "16"}},
            fake_inner_factory());
        EXPECT_EQ(compiled_fake->rolling_kv_cache_output_names().count("present_keys_0"), 1u);
        EXPECT_EQ(compiled_fake->rolling_kv_cache_output_names().count("present_values_0"), 1u);

        std::string total_param_name;
        for (const auto& [present, param] : compiled_fake->present_to_total_seq_len_param_names()) {
            (void)present;
            total_param_name = param;
            break;
        }
        ASSERT_FALSE(total_param_name.empty());

        auto req = compiled_fake->create_infer_request();
        ov::Output<const ov::Node> total_port, past_port, present_port;
        for (const auto& p : compiled_fake->inputs()) {
            if (p.get_node()->get_friendly_name() == total_param_name) {
                total_port = p;
            } else if (p.get_node()->get_friendly_name() == "past_keys_0") {
                past_port = p;
            }
        }
        for (const auto& p : compiled_fake->outputs()) {
            if (p.get_node()->get_friendly_name() == "present_keys_0") {
                present_port = p;
            }
        }
        ASSERT_TRUE(total_port.get_node());
        ASSERT_TRUE(past_port.get_node());
        ASSERT_TRUE(present_port.get_node());

        auto total_t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
        *reinterpret_cast<int32_t*>(total_t->data()) = 40;
        req->set_tensor(total_port, total_t);
        ASSERT_NO_THROW(req->infer());
        // Valid output length is clamped to physical ring capacity (32), never 40.
        EXPECT_EQ(req->get_tensor(present_port)->get_shape().at(2), 32u);

        // Physical input tensor exceeding ring capacity 32 is still rejected.
        OV_EXPECT_THROW_HAS_SUBSTRING(req->set_tensor(past_port, make_f16_kv_cache_tensor({1, 2, 33, 16})),
                                      ov::Exception,
                                      "exceeds the static capacity");

        // ORC v1 export/import preserves rolling_kv_cache_output_names().
        auto static_model = model->clone();
        ov::npuw::ReshapeToStaticGQA(/*max_seq_len=*/32, std::nullopt, /*sliding_window_headroom=*/16)
            .run_on_model(static_model);
        ASSERT_EQ(parameter_shape(static_model, "past_keys_0"), ov::PartialShape({1, 2, 32, 16}));
        const auto& static_inputs = std::const_pointer_cast<const ov::Model>(static_model)->inputs();
        const auto& static_outputs = std::const_pointer_cast<const ov::Model>(static_model)->outputs();

        auto test_props = base_props();
        merge_props(
            test_props,
            ov::AnyMap{ov::intel_npu::npuw::llm::max_context_len(32u), ov::intel_npu::npuw::llm::swa_headroom(16u)});
        auto mock_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
        auto mock_compiled_model = std::make_shared<testing::NiceMock<ov::MockICompiledModel>>(static_model, m_plugin);
        m_plugin->set_core(mock_core);
        setup_mocks(static_inputs, static_outputs, mock_core, mock_compiled_model);

        auto compiled = std::make_unique<ov::npuw::GQACompiledModel>(model, m_plugin, test_props);
        std::stringstream stream;
        ASSERT_NO_THROW(compiled->export_model(stream));
        {
            const auto saved_pos = stream.tellg();
            (void)ov::npuw::orc::read_file_header(stream);
            ov::npuw::orc::ScopedReadSection root(stream);
            EXPECT_EQ(root.header().version, 1u);
            stream.clear();
            stream.seekg(saved_pos);
        }

        EXPECT_CALL(*mock_core,
                    import_model(testing::An<std::istream&>(),
                                 testing::An<const std::string&>(),
                                 testing::An<const ov::AnyMap&>()))
            .Times(testing::AtLeast(1))
            .WillRepeatedly(testing::Return(mock_compiled_model));
        std::shared_ptr<ov::npuw::GQACompiledModel> imported;
        ASSERT_NO_THROW(imported = std::dynamic_pointer_cast<ov::npuw::GQACompiledModel>(
                            ov::npuw::ICompiledModel::import_model(stream, m_plugin, {})));
        ASSERT_NE(imported, nullptr);
        EXPECT_EQ(imported->rolling_kv_cache_output_names(), compiled->rolling_kv_cache_output_names());
    }

    // 2) Mixed rolling (capacity 32) + global (capacity 64): rolling total 40 + global total 40
    // succeeds, while global total 65 > 64 is rejected.
    {
        auto model = build_gqa_model_with_mixed_global_and_sliding_layers();
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model,
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "64"}, {"NPUW_LLM_SWA_HEADROOM", "16"}},
            fake_inner_factory());
        auto req = compiled->create_infer_request();
        const auto& p2t = compiled->present_to_total_seq_len_param_names();
        const auto& sliding_total_name = p2t.at("present_keys_sliding");
        const auto& global_total_name = p2t.at("present_keys_global");
        auto set_i32 = [&](const std::string& name, int32_t v) {
            for (const auto& p : compiled->inputs()) {
                if (p.get_node()->get_friendly_name() == name) {
                    auto t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
                    *reinterpret_cast<int32_t*>(t->data()) = v;
                    req->set_tensor(p, t);
                    return;
                }
            }
            FAIL() << "Input not found: " << name;
        };

        set_i32(sliding_total_name, 40);
        set_i32(global_total_name, 40);
        ASSERT_NO_THROW(req->infer());

        set_i32(sliding_total_name, 40);
        set_i32(global_total_name, 65);
        OV_EXPECT_THROW_HAS_SUBSTRING(req->infer(), ov::Exception, "exceeds compiled KV-cache capacity");
    }
}

TEST_F(GQACompiledModelTest, RollingCacheRejectsMismatchedRingLengthBeforeInference) {
    auto model = build_gqa_model_with_sliding_window_cache(/*axis=*/2, /*local_window_size=*/6);
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        model,
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "64"}, {"NPUW_LLM_SWA_HEADROOM", "16"}},
        fake_inner_factory());
    ASSERT_EQ(compiled->rolling_kv_cache_input_names().count("past_keys_0"), 1u);
    ASSERT_EQ(compiled->rolling_kv_cache_output_names().count("present_keys_0"), 1u);

    auto req = compiled->create_infer_request();
    ov::Output<const ov::Node> past_port, present_port, total_port;
    const auto& total_name = compiled->present_to_total_seq_len_param_names().at("present_keys_0");
    for (const auto& p : compiled->inputs()) {
        if (p.get_node()->get_friendly_name() == "past_keys_0") {
            past_port = p;
        } else if (p.get_node()->get_friendly_name() == total_name) {
            total_port = p;
        }
    }
    for (const auto& p : compiled->outputs()) {
        if (p.get_node()->get_friendly_name() == "present_keys_0") {
            present_port = p;
        }
    }
    ASSERT_TRUE(past_port.get_node());
    ASSERT_TRUE(present_port.get_node());
    ASSERT_TRUE(total_port.get_node());

    // Compiled ring capacity is align16(6) + align16(16) = 32; caller ring=8 must be rejected,
    // not silently padded to 32.
    OV_EXPECT_THROW_HAS_SUBSTRING(req->set_tensor(past_port, make_f16_kv_cache_tensor({1, 2, 8, 16})),
                                  ov::Exception,
                                  "does not match compiled ring capacity");
    OV_EXPECT_THROW_HAS_SUBSTRING(req->set_tensor(present_port, make_f16_kv_cache_tensor({1, 2, 8, 16})),
                                  ov::Exception,
                                  "does not match compiled ring capacity");

    // Reshaping a get_tensor() handle to ring=8 and calling infer() with total=9 is also rejected.
    auto past_handle = req->get_tensor(past_port);
    past_handle->set_shape({1, 2, 8, 16});
    auto total_t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
    *reinterpret_cast<int32_t*>(total_t->data()) = 9;
    req->set_tensor(total_port, total_t);
    OV_EXPECT_THROW_HAS_SUBSTRING(req->infer(), ov::Exception, "does not match compiled ring capacity");

    // Exact compiled ring length (32) with total=40 succeeds and keeps 32 rows.
    req->set_tensor(past_port, make_f16_kv_cache_tensor({1, 2, 32, 16}));
    *reinterpret_cast<int32_t*>(total_t->data()) = 40;
    req->set_tensor(total_port, total_t);
    ASSERT_NO_THROW(req->infer());
    EXPECT_EQ(req->get_tensor(present_port)->get_shape().at(2), 32u);
}

TEST_F(GQACompiledModelTest, TotalSeqLenTracingRejectsShapeOfAndAvoidsCrossLayerSubstitution) {
    // 1) TOTAL_SEQUENCE_LENGTH = ShapeOf(ids) (1-input op) must NOT trace to `ids` or misread ids[0]=1000.
    {
        auto model = build_gqa_model_with_dynamic_kv_cache(/*axis=*/2);
        auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
        ids->set_friendly_name("token_ids_for_shape");
        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(ids, ov::element::i32);
        std::shared_ptr<ov::op::v0::Parameter> old_total;
        for (const auto& node : model->get_ordered_ops()) {
            if (auto gqa = ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
                const auto idx =
                    static_cast<size_t>(ov::op::internal::GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
                old_total = ov::as_type_ptr<ov::op::v0::Parameter>(gqa->input_value(idx).get_node_shared_ptr());
                gqa->input(idx).replace_source_output(shape_of->output(0));
            }
        }
        ASSERT_NE(old_total, nullptr);
        model->add_parameters({ids});
        model->remove_parameter(old_total);
        model->validate_nodes_and_infer_types();

        EXPECT_TRUE(ov::npuw::GQACompiledModel::find_present_to_total_seq_len_param_names(model).empty());
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model,
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory());
        EXPECT_TRUE(compiled->total_seq_len_max_capacities().empty());
        auto req = compiled->create_infer_request();
        for (const auto& p : compiled->inputs()) {
            if (p.get_node()->get_friendly_name() == "token_ids_for_shape") {
                auto t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
                *reinterpret_cast<int32_t*>(t->data()) = 1000;
                req->set_tensor(p, t);
            }
        }
        ASSERT_NO_THROW(req->infer());
    }

    // 2) Same-sign non-narrowing Convert(Squeeze(Parameter(i32, {1})), i64) DOES resolve and enforce capacity,
    // whereas narrowing (i64->i32) and sign-changing (u32->i32) Converts are declined like ShapeOf.
    {
        auto model = build_gqa_model_with_dynamic_kv_cache(/*axis=*/2);
        auto scalar_i32 = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
        scalar_i32->set_friendly_name("total_seq_len_i32_widened");
        auto squeezed = std::make_shared<ov::op::v15::Squeeze>(scalar_i32);
        auto converted = std::make_shared<ov::op::v0::Convert>(squeezed, ov::element::i64);
        std::shared_ptr<ov::op::v0::Parameter> old_total;
        for (const auto& node : model->get_ordered_ops()) {
            if (auto gqa = ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
                const auto idx =
                    static_cast<size_t>(ov::op::internal::GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
                old_total = ov::as_type_ptr<ov::op::v0::Parameter>(gqa->input_value(idx).get_node_shared_ptr());
                gqa->input(idx).replace_source_output(converted->output(0));
            }
        }
        ASSERT_NE(old_total, nullptr);
        model->add_parameters({scalar_i32});
        model->remove_parameter(old_total);
        model->validate_nodes_and_infer_types();

        auto p2t = ov::npuw::GQACompiledModel::find_present_to_total_seq_len_param_names(model);
        ASSERT_EQ(p2t.at("present_keys_0"), "total_seq_len_i32_widened");
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model,
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory());
        auto req = compiled->create_infer_request();
        for (const auto& p : compiled->inputs()) {
            if (p.get_node()->get_friendly_name() == "total_seq_len_i32_widened") {
                auto t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
                *reinterpret_cast<int32_t*>(t->data()) = 17;
                req->set_tensor(p, t);
            }
        }
        OV_EXPECT_THROW_HAS_SUBSTRING(req->infer(), ov::Exception, "exceeds compiled KV-cache capacity");
    }
    for (const auto unsafe_type : {ov::element::i64, ov::element::u32}) {
        auto model = build_gqa_model_with_dynamic_kv_cache(/*axis=*/2);
        auto unsafe_param = std::make_shared<ov::op::v0::Parameter>(unsafe_type, ov::Shape{1});
        unsafe_param->set_friendly_name("unsafe_total_param");
        auto converted = std::make_shared<ov::op::v0::Convert>(unsafe_param, ov::element::i32);
        std::shared_ptr<ov::op::v0::Parameter> old_total;
        for (const auto& node : model->get_ordered_ops()) {
            if (auto gqa = ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
                const auto idx =
                    static_cast<size_t>(ov::op::internal::GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
                old_total = ov::as_type_ptr<ov::op::v0::Parameter>(gqa->input_value(idx).get_node_shared_ptr());
                gqa->input(idx).replace_source_output(converted->output(0));
            }
        }
        ASSERT_NE(old_total, nullptr);
        model->add_parameters({unsafe_param});
        model->remove_parameter(old_total);
        model->validate_nodes_and_infer_types();

        EXPECT_TRUE(ov::npuw::GQACompiledModel::find_present_to_total_seq_len_param_names(model).empty());
    }

    // 3) Mixed model where layer 0 has resolved total=5 and layer 1 has unresolved ShapeOf total:
    // layer 1 must NOT substitute layer 0's total.
    {
        auto model = build_gqa_model_with_seqlens_name_hint(/*name_hint=*/true);
        auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{5});
        ids->set_friendly_name("layer1_ids");
        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(ids, ov::element::i32);
        std::shared_ptr<ov::op::v0::Parameter> old_sliding_total;
        for (const auto& node : model->get_ordered_ops()) {
            if (auto gqa = ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
                const auto idx =
                    static_cast<size_t>(ov::op::internal::GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH);
                auto param = ov::as_type_ptr<ov::op::v0::Parameter>(gqa->input_value(idx).get_node_shared_ptr());
                if (param && param->get_friendly_name() == "total_seq_len_sliding") {
                    old_sliding_total = param;
                    gqa->input(idx).replace_source_output(shape_of->output(0));
                }
            }
        }
        ASSERT_NE(old_sliding_total, nullptr);
        model->add_parameters({ids});
        model->remove_parameter(old_sliding_total);
        model->validate_nodes_and_infer_types();

        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model,
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "32"}},
            fake_inner_factory());
        EXPECT_EQ(compiled->present_to_total_seq_len_param_names().count("present_keys_global"), 1u);
        EXPECT_EQ(compiled->present_to_total_seq_len_param_names().count("present_keys_sliding"), 0u);

        auto req = compiled->create_infer_request();
        ov::Output<const ov::Node> global_total_port, present_global_port, present_sliding_port;
        for (const auto& p : compiled->inputs()) {
            if (p.get_node()->get_friendly_name() == "total_seq_len_full") {
                global_total_port = p;
            }
        }
        for (const auto& p : compiled->outputs()) {
            if (p.get_node()->get_friendly_name() == "present_keys_global") {
                present_global_port = p;
            } else if (p.get_node()->get_friendly_name() == "present_keys_sliding") {
                present_sliding_port = p;
            }
        }
        auto t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
        *reinterpret_cast<int32_t*>(t->data()) = 5;
        req->set_tensor(global_total_port, t);
        ASSERT_NO_THROW(req->infer());
        EXPECT_EQ(req->get_tensor(present_global_port)->get_shape().at(2), 5u);
        // Unresolved layer 1 stays at capacity 32 (not substituted with layer 0's 5).
        EXPECT_EQ(req->get_tensor(present_sliding_port)->get_shape().at(2), 32u);
    }
}

TEST_F(GQACompiledModelTest, PerLayerDiscoveryHandlesSideShapeOfFixedGlobalAndDeclinesBadGeometry) {
    // 1) Rolling present output with a side ShapeOf consumer keeps its rolling/past/total mappings.
    {
        auto model = build_gqa_model_with_sliding_window_cache(/*axis=*/2, /*local_window_size=*/6);
        std::shared_ptr<ov::op::internal::GroupQueryAttention> gqa_node;
        for (const auto& node : model->get_ordered_ops()) {
            if (auto gqa = ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
                gqa_node = gqa;
                break;
            }
        }
        ASSERT_NE(gqa_node, nullptr);
        auto side_shape = std::make_shared<ov::op::v3::ShapeOf>(gqa_node->output(1));
        auto side_result = std::make_shared<ov::op::v0::Result>(side_shape);
        side_result->set_friendly_name("present_keys_0_shape");
        model->add_results({side_result});
        model->validate_nodes_and_infer_types();

        auto rolling = ov::npuw::GQACompiledModel::find_rolling_kv_cache_output_names(model);
        EXPECT_EQ(rolling.count("present_keys_0"), 1u);
        EXPECT_EQ(rolling.count("present_keys_0_shape"), 0u);
        auto p2past = ov::npuw::GQACompiledModel::find_present_to_past_param_names(model);
        EXPECT_EQ(p2past.at("present_keys_0"), "past_keys_0");
        auto p2total = ov::npuw::GQACompiledModel::find_present_to_total_seq_len_param_names(model);
        ASSERT_EQ(p2total.count("present_keys_0"), 1u);

        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model,
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "32"}, {"NPUW_LLM_SWA_HEADROOM", "16"}},
            fake_inner_factory());
        EXPECT_TRUE(compiled->total_seq_len_max_capacities().empty());
        auto req = compiled->create_infer_request();
        for (const auto& p : compiled->inputs()) {
            if (p.get_node()->get_friendly_name() == p2total.at("present_keys_0")) {
                auto t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
                *reinterpret_cast<int32_t*>(t->data()) = 40;
                req->set_tensor(p, t);
            }
        }
        ASSERT_NO_THROW(req->infer());
    }

    // 2) Fixed static global KV cache (past/present static 8, NOT in output_axes) with dynamic
    // attention_mask reshaped to 16 still enforces capacity=8 directly from the GQA op.
    {
        auto model = build_gqa_model_with_dynamic_attention_bias(/*dynamic_kv_cache=*/false);
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            model,
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory());
        ASSERT_EQ(compiled->total_seq_len_max_capacities().count("total_seq_len"), 1u);
        EXPECT_EQ(compiled->total_seq_len_max_capacities().at("total_seq_len"), 8u);
        auto req = compiled->create_infer_request();
        ov::Output<const ov::Node> total_port;
        for (const auto& p : compiled->inputs()) {
            if (p.get_node()->get_friendly_name() == "total_seq_len") {
                total_port = p;
            }
        }
        ASSERT_TRUE(total_port.get_node());
        auto set_total = [&](int32_t v) {
            auto t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
            *reinterpret_cast<int32_t*>(t->data()) = v;
            req->set_tensor(total_port, t);
        };
        set_total(8);
        ASSERT_NO_THROW(req->infer());
        set_total(9);
        OV_EXPECT_THROW_HAS_SUBSTRING(req->infer(), ov::Exception, "exceeds compiled KV-cache capacity (8)");
    }

    // 3) Unsupported dynamic KV geometry (dynamic past_key not reshaped by ReshapeToStaticGQA)
    // is declined by supports() and rejected before inner compilation.
    {
        auto model = build_gqa_model_with_dynamic_attention_bias(/*dynamic_kv_cache=*/true);
        for (const auto& p : model->get_parameters()) {
            if (p->get_friendly_name() == "past_keys_0") {
                p->set_friendly_name("untracked_kv_k");
            }
        }
        EXPECT_FALSE(ov::npuw::GQACompiledModel::supports(model));
        RecordingFactory recorder;
        OV_EXPECT_THROW_HAS_SUBSTRING(create_compiled_model(model, {{"NPUW_LLM_MAX_CONTEXT_LEN", "16"}}, recorder),
                                      ov::Exception,
                                      "unsupported KV geometry");
        EXPECT_EQ(recorder.call_count(), 0u);
    }
}

TEST_F(GQACompiledModelTest, CallerBoundShortPresentSizesToAuthoritativeTotalWithoutBoundPast) {
    auto state = std::make_shared<FakeInnerRequestState>();
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        build_gqa_model_with_dynamic_kv_cache(/*axis=*/2),
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        fake_inner_factory(state));
    auto req = compiled->create_infer_request();

    ov::Output<const ov::Node> total_port, present_key_port;
    const auto& total_name = compiled->present_to_total_seq_len_param_names().at("present_keys_0");
    for (const auto& p : compiled->inputs()) {
        if (p.get_node()->get_friendly_name() == total_name) {
            total_port = p;
        }
    }
    for (const auto& p : compiled->outputs()) {
        if (p.get_node()->get_friendly_name() == "present_keys_0") {
            present_key_port = p;
        }
    }
    ASSERT_TRUE(total_port.get_node());
    ASSERT_TRUE(present_key_port.get_node());

    auto inner_present = make_f16_kv_cache_tensor({1, 2, 16, 16}, 100.f);
    state->tensors["present_keys_0"] = inner_present;

    auto total_t = ov::get_tensor_impl(ov::Tensor(ov::element::i32, ov::Shape{1}));
    *reinterpret_cast<int32_t*>(total_t->data()) = 5;
    req->set_tensor(total_port, total_t);

    // 1) No bound past + first prefill total=5 + caller-bound 1-row OV-owned present:
    // must grow to 5 rows and copy all 5 rows, not stay at 1 row.
    auto growable_present = make_f16_kv_cache_tensor({1, 2, 1, 16}, 0.f);
    ASSERT_NO_THROW(req->set_tensor(present_key_port, growable_present));
    ASSERT_NO_THROW(req->infer());
    EXPECT_EQ(growable_present->get_shape(), (ov::Shape{1, 2, 5, 16}));
    EXPECT_TRUE(is_kv_cache_prefix_of(growable_present, inner_present, /*axis=*/2));

    // 2) Non-growable 1-row external buffer must fail cleanly rather than silently copying 1 row.
    std::vector<ov::float16> external_buf(ov::shape_size(ov::Shape{1, 2, 1, 16}));
    auto fixed_present = ov::get_tensor_impl(ov::Tensor(ov::element::f16, ov::Shape{1, 2, 1, 16}, external_buf.data()));
    ASSERT_NO_THROW(req->set_tensor(present_key_port, fixed_present));
    OV_EXPECT_THROW_HAS_SUBSTRING(req->infer(), ov::Exception, "can't take the result shape");
}

TEST(ReshapeToStaticGQATest, SharedAttentionBiasAcrossMixedLayersUsesMaxCapacity) {
    // Shared attention_mask feeding sliding layer 0 and global layer 1 must be sized to
    // the global max_seq_len (8192), not under-sized to layer 0's sliding window.
    auto model = build_gqa_model_with_mixed_global_and_sliding_layers();
    auto shared_bias =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, 1, ov::Dimension::dynamic()});
    shared_bias->set_friendly_name("attention_mask");
    auto bias_f16_convert = std::make_shared<ov::op::v0::Convert>(shared_bias, ov::element::f16);
    auto empty_pos = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{0}, {});

    std::shared_ptr<ov::op::internal::GroupQueryAttention> sliding_src, global_src;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto gqa = ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
            if (gqa->get_sliding_window_cache()) {
                sliding_src = gqa;
            } else {
                global_src = gqa;
            }
        }
    }
    ASSERT_NE(sliding_src, nullptr);
    ASSERT_NE(global_src, nullptr);

    ov::ParameterVector params = model->get_parameters();
    params.push_back(shared_bias);
    ov::OutputVector sliding_inputs = sliding_src->input_values();
    sliding_inputs.push_back(empty_pos);
    sliding_inputs.push_back(bias_f16_convert);
    auto sliding_gqa_first =
        std::make_shared<ov::op::internal::GroupQueryAttention>(sliding_inputs,
                                                                sliding_src->get_num_heads(),
                                                                sliding_src->get_kv_num_heads(),
                                                                sliding_src->get_scale(),
                                                                sliding_src->get_do_rotary(),
                                                                sliding_src->get_rotary_interleaved(),
                                                                0,
                                                                ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                ov::op::internal::GroupQueryAttentionQuantType::NONE,
                                                                sliding_src->get_local_window_size(),
                                                                true);

    ov::OutputVector global_inputs = global_src->input_values();
    global_inputs.push_back(empty_pos);
    global_inputs.push_back(bias_f16_convert);
    auto global_gqa_second =
        std::make_shared<ov::op::internal::GroupQueryAttention>(global_inputs,
                                                                global_src->get_num_heads(),
                                                                global_src->get_kv_num_heads(),
                                                                global_src->get_scale(),
                                                                global_src->get_do_rotary(),
                                                                global_src->get_rotary_interleaved());

    ov::ResultVector results = {std::make_shared<ov::op::v0::Result>(sliding_gqa_first->output(0)),
                                std::make_shared<ov::op::v0::Result>(global_gqa_second->output(0))};
    auto shared_bias_model = std::make_shared<ov::Model>(results, params, "shared_bias_mixed_model");
    shared_bias_model->validate_nodes_and_infer_types();

    ov::npuw::ReshapeToStaticGQA reshape(/*max_seq_len=*/8192);
    ASSERT_NO_THROW(reshape.run_on_model(shared_bias_model));
    EXPECT_EQ(parameter_shape(shared_bias_model, "past_keys_sliding"), ov::PartialShape({1, 2, 528, 16}));
    EXPECT_EQ(parameter_shape(shared_bias_model, "past_keys_global"), ov::PartialShape({1, 2, 8192, 16}));
    EXPECT_EQ(parameter_shape(shared_bias_model, "attention_mask"), ov::PartialShape({1, 1, 1, 8192}));
}

TEST(ReshapeToStaticGQATest, RejectsSharedKvParameterAcrossIncompatibleRollingAndGlobalLayers) {
    auto model = build_gqa_model_with_mixed_global_and_sliding_layers();
    std::shared_ptr<ov::op::internal::GroupQueryAttention> sliding_gqa, global_gqa;
    for (const auto& node : model->get_ordered_ops()) {
        if (auto gqa = ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
            if (gqa->get_sliding_window_cache()) {
                sliding_gqa = gqa;
            } else {
                global_gqa = gqa;
            }
        }
    }
    ASSERT_NE(sliding_gqa, nullptr);
    ASSERT_NE(global_gqa, nullptr);
    const auto pk_idx = static_cast<size_t>(ov::op::internal::GroupQueryAttentionInputs::PAST_KEY);
    // Point global GQA at sliding GQA's past_keys_sliding Parameter.
    global_gqa->input(pk_idx).replace_source_output(sliding_gqa->input_value(pk_idx));
    model->validate_nodes_and_infer_types();

    ov::npuw::ReshapeToStaticGQA reshape(/*max_seq_len=*/8192);
    OV_EXPECT_THROW_HAS_SUBSTRING(reshape.run_on_model(model),
                                  ov::Exception,
                                  "has incompatible resolved capacities across consuming GQA ops");
}

TEST_F(GQACompiledModelTest, ImportRejectsNonORCGQACompiledModelWithPrettyMessage) {
    std::stringstream stream;
    ov::npuw::s11n::write(stream, NPUW_SERIALIZATION_INDICATOR);
    ov::npuw::s11n::write(stream, NPUW_GQA_COMPILED_MODEL_INDICATOR);
    ov::npuw::s11n::write(stream, OPENVINO_VERSION_MAJOR);
    ov::npuw::s11n::write(stream, OPENVINO_VERSION_MINOR);
    ov::npuw::s11n::write(stream, OPENVINO_VERSION_PATCH);
    ov::npuw::s11n::write(stream, std::string(NPUW_SERIALIZATION_VERSION));

    OV_EXPECT_THROW_HAS_SUBSTRING(
        ov::npuw::ICompiledModel::import_model(stream, m_plugin, {}),
        ov::Exception,
        "Legacy flat NPUW GQACompiledModel blobs are no longer supported. Re-export the model with "
        "the current ORC serializer.");
}

TEST_F(GQACompiledModelTest, ImportRejectsNonGQAORCSchema) {
    std::stringstream stream;
    ov::npuw::orc::write_file_header(stream, ov::npuw::orc::schema_npuw::NPUW_ORC_PARTITIONED_SCHEMA);
    ov::npuw::orc::with_section(stream,
                                ov::npuw::GQACompiledModel::kOrcType,
                                ov::npuw::GQACompiledModel::kOrcVersion,
                                0u,
                                [&] {});

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::GQACompiledModel::import_model(stream, m_plugin, {}),
                                  ov::Exception,
                                  "Unsupported ORC schema for NPUW GQACompiledModel");
}

TEST_F(GQACompiledModelTest, ImportRejectsNewerORCGQAVersion) {
    constexpr ov::npuw::orc::Version newer_gqa_version = ov::npuw::GQACompiledModel::kOrcVersion + 1;

    std::stringstream stream;
    ov::npuw::orc::write_file_header(stream, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
    ov::npuw::orc::with_section(stream, ov::npuw::GQACompiledModel::kOrcType, newer_gqa_version, 0u, [&] {});

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::GQACompiledModel::import_model(stream, m_plugin, {}),
                                  ov::Exception,
                                  "GQA blob was produced by a newer NPUW");
}

TEST_F(GQACompiledModelTest, ImportRejectsOutOfRangeGQACacheAxis) {
    namespace orc = ov::npuw::orc;
    using GQA = ov::npuw::GQACompiledModel;
    std::stringstream stream;
    orc::write_file_header(stream, orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
    orc::with_section(stream, GQA::kOrcType, 0u, 0u, [&] {
        orc::with_leaf_section(stream, orc::META_SECTION_TYPE, 0u, [&] {
            auto meta = orc::Stream::writer(stream);
            meta& uint64_t{1} & std::string{"past_keys_0"} & std::string{"f16"} & std::string{"[1,2,?,4]"} &
                std::unordered_set<std::string>{"past_keys_0"};
            meta& uint64_t{0} & std::unordered_map<std::string, size_t>{{"past_keys_0", 4}};
            meta& uint32_t{16} & uint32_t{0} & uint32_t{0} & std::optional<std::string>{} &
                std::unordered_map<std::string, std::string>{};
        });
    });
    OV_EXPECT_THROW_HAS_SUBSTRING(GQA::import_model(stream, m_plugin, {}),
                                  ov::Exception,
                                  "Invalid GQA cache axis for input 'past_keys_0'");
}

TEST_F(GQACompiledModelTest, ImportRejectsORCGQAMetaMissingOrNonLeafSection) {
    const std::vector<std::function<void(std::ostream&)>> test_section_lambdas = {
        [](std::ostream& stream) {
            // It is expected for GQACompiledModel to have an inner ov::npuw::CompiledModel
            // section, but not before META section
            ov::npuw::orc::with_section(stream,
                                        ov::npuw::CompiledModel::kOrcType,
                                        ov::npuw::CompiledModel::kOrcVersion,
                                        0u,
                                        [] {});
        },
        [](std::ostream& stream) {
            // Even if it is a nested section of META type, import still rejects it because it is not a LEAF section
            ov::npuw::orc::with_section(stream, ov::npuw::orc::META_SECTION_TYPE, 0u, 0u, [] {});
        }};
    for (const auto& test_lambda_case : test_section_lambdas) {
        std::stringstream stream;
        ov::npuw::orc::write_file_header(stream, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
        ov::npuw::orc::with_section(stream,
                                    ov::npuw::GQACompiledModel::kOrcType,
                                    ov::npuw::GQACompiledModel::kOrcVersion,
                                    0u,
                                    [&] {
                                        test_lambda_case(stream);
                                    });

        OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::GQACompiledModel::import_model(stream, m_plugin, {}),
                                      ov::Exception,
                                      "Expected ORC NPUW metadata section, got type");
    }
}

TEST_F(GQACompiledModelTest, ImportRejectsORCGQARootOverrunningStream) {
    std::stringstream stream;
    std::streampos pos;
    ov::npuw::orc::write_file_header(stream, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
    pos = stream.tellp();
    ov::npuw::orc::with_section(stream,
                                ov::npuw::GQACompiledModel::kOrcType,
                                ov::npuw::GQACompiledModel::kOrcVersion,
                                0u,
                                [] {});
    uint64_t total_wrote_bytes = stream.tellp();
    stream.seekp(pos + static_cast<std::stringstream::pos_type>(sizeof(ov::npuw::orc::TypeId)) +
                     static_cast<std::stringstream::pos_type>(sizeof(ov::npuw::orc::Version)) +
                     static_cast<std::stringstream::pos_type>(sizeof(ov::npuw::orc::SectionFlags)),
                 std::ios::beg);
    uint64_t altered_meta_size = total_wrote_bytes + static_cast<std::stringstream::pos_type>(1);
    stream.write(reinterpret_cast<const char*>(&altered_meta_size), sizeof(altered_meta_size));

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::GQACompiledModel::import_model(stream, m_plugin, {}),
                                  ov::Exception,
                                  "ORC section size exceeds available stream data");
}

TEST_F(GQACompiledModelTest, ImportRejectsORCGQAMetaOverrunningRoot) {
    std::stringstream stream;
    std::streampos pos;
    ov::npuw::orc::write_file_header(stream, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
    ov::npuw::orc::with_section(stream,
                                ov::npuw::GQACompiledModel::kOrcType,
                                ov::npuw::GQACompiledModel::kOrcVersion,
                                0u,
                                [&] {
                                    pos = stream.tellp();
                                    ov::npuw::orc::with_leaf_section(stream, ov::npuw::orc::META_SECTION_TYPE, 0u, [&] {
                                        std::fill_n(std::ostreambuf_iterator<char>(stream), 10, 0);
                                    });
                                });
    stream.put('\0');
    stream.seekp(pos + static_cast<std::stringstream::pos_type>(sizeof(ov::npuw::orc::TypeId)) +
                     static_cast<std::stringstream::pos_type>(sizeof(ov::npuw::orc::Version)) +
                     static_cast<std::stringstream::pos_type>(sizeof(ov::npuw::orc::SectionFlags)),
                 std::ios::beg);
    uint64_t altered_meta_size = 11u;
    stream.write(reinterpret_cast<const char*>(&altered_meta_size), sizeof(altered_meta_size));

    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::GQACompiledModel::import_model(stream, m_plugin, {}),
                                  ov::Exception,
                                  "GQA META section exceeds GQA root section");
}

TEST_F(GQACompiledModelTest, GQAExportImportRoundTrip) {
    const size_t axis = 2;
    auto model = build_gqa_model_with_dynamic_kv_cache(axis);
    const auto& model_inputs = std::const_pointer_cast<const ov::Model>(model)->inputs();
    const auto& model_outputs = std::const_pointer_cast<const ov::Model>(model)->outputs();

    const uint32_t max_context_len = 4096u;
    const uint32_t sliding_window_length = 8u;
    const uint32_t sliding_window_headroom = 512u;
    auto test_props = base_props();
    merge_props(test_props,
                ov::AnyMap{ov::intel_npu::npuw::llm::max_context_len(max_context_len),
                           ov::intel_npu::npuw::llm::swa_len(sliding_window_length),
                           ov::intel_npu::npuw::llm::swa_headroom(sliding_window_headroom)});

    auto mock_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    auto mock_compiled_model = std::make_shared<testing::NiceMock<ov::MockICompiledModel>>(model, m_plugin);
    m_plugin->set_core(mock_core);
    setup_mocks(model_inputs, model_outputs, mock_core, mock_compiled_model);

    auto compiled = std::make_unique<ov::npuw::GQACompiledModel>(model, m_plugin, test_props);
    std::stringstream stream;
    ASSERT_NO_THROW(compiled->export_model(stream));

    std::shared_ptr<ov::npuw::GQACompiledModel> imported;
    EXPECT_CALL(
        *mock_core,
        import_model(testing::An<std::istream&>(), testing::An<const std::string&>(), testing::An<const ov::AnyMap&>()))
        .Times(testing::AtLeast(1))
        .WillRepeatedly(testing::Return(mock_compiled_model));
    ASSERT_NO_THROW(imported = std::dynamic_pointer_cast<ov::npuw::GQACompiledModel>(
                        ov::npuw::ICompiledModel::import_model(stream, m_plugin, {})));
    ASSERT_NE(imported, nullptr);
    ASSERT_EQ(stream.peek(), EOF);
    ASSERT_NO_FATAL_FAILURE(validate_gqa_roundtrip(axis,
                                                   model_inputs,
                                                   model_outputs,
                                                   max_context_len,
                                                   sliding_window_length,
                                                   sliding_window_headroom,
                                                   imported));
}

TEST_F(GQACompiledModelTest, GQAExportImportRoundTripWithEncryption) {
    const size_t axis = 2;
    auto model = build_gqa_model_with_dynamic_kv_cache(axis);
    const auto& model_inputs = std::const_pointer_cast<const ov::Model>(model)->inputs();
    const auto& model_outputs = std::const_pointer_cast<const ov::Model>(model)->outputs();

    const uint32_t max_context_len = 4096u;
    const uint32_t sliding_window_length = 8u;
    const uint32_t sliding_window_headroom = 512u;
    auto test_props = base_props();
    merge_props(
        test_props,
        ov::AnyMap{ov::intel_npu::npuw::llm::max_context_len(max_context_len),
                   ov::intel_npu::npuw::llm::swa_len(sliding_window_length),
                   ov::intel_npu::npuw::llm::swa_headroom(sliding_window_headroom),
                   ov::cache_encryption_callbacks(ov::EncryptionCallbacks{ov::util::codec_xor, ov::util::codec_xor})});

    auto mock_core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    auto mock_compiled_model = std::make_shared<testing::NiceMock<ov::MockICompiledModel>>(model, m_plugin);
    m_plugin->set_core(mock_core);
    setup_mocks(model_inputs, model_outputs, mock_core, mock_compiled_model);

    auto compiled = std::make_unique<ov::npuw::GQACompiledModel>(model, m_plugin, test_props);
    std::stringstream stream;
    ASSERT_NO_THROW(compiled->export_model(stream));

    std::shared_ptr<ov::npuw::GQACompiledModel> imported;
    OV_EXPECT_THROW_HAS_SUBSTRING(ov::npuw::GQACompiledModel::import_model(stream, m_plugin, {}),
                                  ov::Exception,
                                  "Blob is encrypted, but no decryption callback was provided");
    stream.clear();
    stream.seekg(0);
    EXPECT_CALL(
        *mock_core,
        import_model(testing::An<std::istream&>(), testing::An<const std::string&>(), testing::An<const ov::AnyMap&>()))
        .Times(testing::AtLeast(1))
        .WillRepeatedly(testing::Return(mock_compiled_model));
    ASSERT_NO_THROW(imported = std::dynamic_pointer_cast<ov::npuw::GQACompiledModel>(
                        ov::npuw::ICompiledModel::import_model(stream, m_plugin, test_props)));
    ASSERT_NE(imported, nullptr);
    ASSERT_EQ(stream.peek(), EOF);
    ASSERT_NO_FATAL_FAILURE(validate_gqa_roundtrip(axis,
                                                   model_inputs,
                                                   model_outputs,
                                                   max_context_len,
                                                   sliding_window_length,
                                                   sliding_window_headroom,
                                                   imported));
}

namespace {

ov::Tensor make_f16_pattern_tensor(const ov::Shape& shape, float scale = 0.05f, float offset = -0.3f) {
    ov::Tensor tensor(ov::element::f16, shape);
    auto* data = tensor.data<ov::float16>();
    for (size_t i = 0; i < tensor.get_size(); ++i) {
        data[i] = ov::float16(offset + scale * static_cast<float>(static_cast<int>(i % 17) - 8));
    }
    return tensor;
}

ov::Tensor make_i32_scalar_tensor(int32_t value) {
    ov::Tensor tensor(ov::element::i32, ov::Shape{1});
    tensor.data<int32_t>()[0] = value;
    return tensor;
}

void set_named_qkv_and_rotary_inputs(ov::InferRequest& req,
                                     const ov::Tensor& hidden,
                                     const ov::Tensor& key,
                                     const ov::Tensor& value,
                                     const ov::Tensor& cos_t,
                                     const ov::Tensor& sin_t,
                                     int32_t seqlens_k,
                                     int32_t total_seq_len,
                                     int64_t pos_id) {
    req.set_tensor("input_hidden_states", hidden);
    req.set_tensor("position_ids", ov::test::utils::create_tensor<int64_t>(ov::element::i64, {1, 1}, {pos_id}));
    req.set_tensor("key", key);
    req.set_tensor("value", value);
    req.set_tensor("seqlens_k", make_i32_scalar_tensor(seqlens_k));
    req.set_tensor("total_seq_len", make_i32_scalar_tensor(total_seq_len));
    req.set_tensor("cos_cache", cos_t);
    req.set_tensor("sin_cache", sin_t);
}

void name_direct_qkv_ports(const std::shared_ptr<ov::Model>& model) {
    for (size_t i = 0; i < model->get_parameters().size(); ++i) {
        auto& p = model->get_parameters()[i];
        auto& name = p->get_friendly_name();
        if (p->output(0).get_names().empty()) {
            p->output(0).set_names({name});
        }
    }
    for (const auto& r : model->get_results()) {
        if (r->output(0).get_names().empty()) {
            r->output(0).set_names({r->get_friendly_name()});
        }
    }
    for (const auto& node : model->get_ordered_ops()) {
        if (auto gqa = ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
            for (const auto& [idx, label] : {std::pair{size_t{1}, "key"},
                                             std::pair{size_t{2}, "value"},
                                             std::pair{size_t{5}, "seqlens_k"},
                                             std::pair{size_t{6}, "total_seq_len"},
                                             std::pair{size_t{7}, "cos_cache"},
                                             std::pair{size_t{8}, "sin_cache"}}) {
                auto p = ov::as_type_ptr<ov::op::v0::Parameter>(gqa->input_value(idx).get_node_shared_ptr());
                if (p) {
                    p->set_friendly_name(label);
                    p->output(0).set_names({label});
                }
            }
            auto out0_node = gqa->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
            if (auto out0 = ov::as_type_ptr<ov::op::v0::Result>(out0_node)) {
                out0->set_friendly_name("attn_out");
                out0->output(0).set_names({"attn_out"});
            }
        }
    }
}

void expect_tensors_close(const ov::Tensor& expected, const ov::Tensor& actual) {
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    ASSERT_EQ(actual.get_element_type(), expected.get_element_type());
    ASSERT_NO_THROW(ov::test::utils::compare(expected, actual, ov::element::f16, 1e-2, 1e-2));
}

}  // namespace

class GQAEndToEndParityTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto ov_lib_dir = ov::util::get_ov_lib_path();
        const auto cpu_lib =
            ov::util::make_plugin_library_name(ov_lib_dir, std::string("openvino_intel_cpu_plugin") + OV_BUILD_POSTFIX);
        const auto npu_lib =
            ov::util::make_plugin_library_name(ov_lib_dir, std::string("openvino_intel_npu_plugin") + OV_BUILD_POSTFIX);
        if (!std::filesystem::exists(cpu_lib) || !std::filesystem::exists(npu_lib)) {
            GTEST_SKIP() << "CPU or NPU plugin library not present in " << ov_lib_dir;
        }
        auto register_if_needed = [&](const std::filesystem::path& lib_path, const char* device_name) {
            try {
                core.register_plugin(lib_path, device_name);
            } catch (const ov::Exception& ex) {
                if (std::string_view(ex.what()).find("already registered") == std::string_view::npos) {
                    throw;
                }
            }
        };
        register_if_needed(cpu_lib, "CPU");
        register_if_needed(npu_lib, "NPU");
    }

    static ov::AnyMap npuw_cpu_props(uint32_t max_context_len, ov::AnyMap extra = {}) {
        ov::AnyMap props = {{"NPU_USE_NPUW", "YES"},
                            {"NPUW_DEVICES", "CPU"},
                            {"NPUW_LLM_MAX_CONTEXT_LEN", std::to_string(max_context_len)}};
        for (auto& [k, v] : extra) {
            props[k] = v;
        }
        return props;
    }

    ov::Core core;
};

TEST_F(GQAEndToEndParityTest, TransposeVAxis3ValidPrefixCallerSizedAndImportMatchesCPU) {
    constexpr uint32_t kCapacity = 16;
    auto model = build_full_gqa_transformer_model(/*num_heads=*/4, /*kv_num_heads=*/2, /*do_rotary=*/true);
    make_kv_cache_dynamic(model, /*axis=*/2);
    for (const auto& param : model->get_parameters()) {
        if (param->get_friendly_name() == "position_ids") {
            param->set_partial_shape(ov::PartialShape{1, 1});
        }
    }
    apply_transpose_v_layout(model);
    name_direct_qkv_ports(model);
    ASSERT_TRUE(ov::npuw::GQACompiledModel::supports(model));

    auto cpu_compiled = core.compile_model(model, "CPU");
    auto npuw_compiled = core.compile_model(model, "NPU", npuw_cpu_props(kCapacity));

    std::stringstream blob;
    npuw_compiled.export_model(blob);
    auto imported_compiled = core.import_model(blob, "NPU", {{"NPUW_DEVICES", "CPU"}});

    auto cpu_req = cpu_compiled.create_infer_request();
    auto npuw_req = imported_compiled.create_infer_request();

    const auto hidden = make_f16_pattern_tensor({1, 4, 16});
    const auto key = make_f16_pattern_tensor({1, 2, 1, 16}, 0.03f, 0.1f);
    const auto value = make_f16_pattern_tensor({1, 2, 1, 16}, 0.04f, -0.2f);
    const auto cos_t = make_f16_pattern_tensor({32, 8}, 0.02f, 0.1f);
    const auto sin_t = make_f16_pattern_tensor({32, 8}, 0.02f, -0.1f);

    // 1) Empty past (0-length) -> valid prefix len 1 < capacity 16.
    const ov::Tensor empty_k(ov::element::f16, ov::Shape{1, 2, 0, 16});
    const ov::Tensor empty_v(ov::element::f16, ov::Shape{1, 2, 16, 0});
    for (auto* req : {&cpu_req, &npuw_req}) {
        set_named_qkv_and_rotary_inputs(*req, hidden, key, value, cos_t, sin_t, 0, 1, 0);
        req->set_tensor("past_keys_0", empty_k);
        req->set_tensor("past_values_0", empty_v);
        req->infer();
    }
    for (const char* out_name : {"attn_out", "present_keys_0", "present_values_0"}) {
        expect_tensors_close(cpu_req.get_tensor(out_name), npuw_req.get_tensor(out_name));
    }

    // 2) Short past (len 4) + caller-bound present buffers (len 8) -> shrink to valid prefix len 5.
    const auto past_k = make_f16_pattern_tensor({1, 2, 4, 16}, 0.02f, -0.1f);
    const auto past_v = make_f16_pattern_tensor({1, 2, 16, 4}, 0.02f, 0.2f);
    ov::Tensor caller_present_k(ov::element::f16, ov::Shape{1, 2, 8, 16});
    ov::Tensor caller_present_v(ov::element::f16, ov::Shape{1, 2, 16, 8});
    npuw_req.set_tensor("present_keys_0", caller_present_k);
    npuw_req.set_tensor("present_values_0", caller_present_v);
    for (auto* req : {&cpu_req, &npuw_req}) {
        set_named_qkv_and_rotary_inputs(*req, hidden, key, value, cos_t, sin_t, 4, 5, 4);
        req->set_tensor("past_keys_0", past_k);
        req->set_tensor("past_values_0", past_v);
        req->infer();
    }
    EXPECT_EQ(npuw_req.get_tensor("present_keys_0").get_shape(), (ov::Shape{1, 2, 5, 16}));
    EXPECT_EQ(npuw_req.get_tensor("present_values_0").get_shape(), (ov::Shape{1, 2, 16, 5}));
    for (const char* out_name : {"attn_out", "present_keys_0", "present_values_0"}) {
        expect_tensors_close(cpu_req.get_tensor(out_name), npuw_req.get_tensor(out_name));
    }

    // 3) Full capacity (len 16) direct-alias path.
    auto npuw_alias_req = npuw_compiled.create_infer_request();
    const auto full_k = make_f16_pattern_tensor({1, 2, kCapacity, 16}, 0.01f, -0.1f);
    const auto full_v = make_f16_pattern_tensor({1, 2, 16, kCapacity}, 0.01f, 0.1f);
    for (auto* req : {&cpu_req, &npuw_alias_req}) {
        set_named_qkv_and_rotary_inputs(*req, hidden, key, value, cos_t, sin_t, 15, 16, 15);
        req->set_tensor("past_keys_0", full_k);
        req->set_tensor("past_values_0", full_v);
        req->infer();
    }
    for (const char* out_name : {"attn_out", "present_keys_0", "present_values_0"}) {
        expect_tensors_close(cpu_req.get_tensor(out_name), npuw_alias_req.get_tensor(out_name));
    }
}

TEST_F(GQAEndToEndParityTest, AsymmetricTransposeVInputAndOutputOnlyAfterImportMatchesCPU) {
    constexpr uint32_t kCapacity = 16;
    const auto hidden = make_f16_pattern_tensor({1, 4, 16});
    const auto key = make_f16_pattern_tensor({1, 2, 1, 16}, 0.03f, 0.1f);
    const auto value = make_f16_pattern_tensor({1, 2, 1, 16}, 0.04f, -0.2f);
    const auto cos_t = make_f16_pattern_tensor({32, 8}, 0.02f, 0.1f);
    const auto sin_t = make_f16_pattern_tensor({32, 8}, 0.02f, -0.1f);

    for (const auto& [transpose_input, transpose_output] : {std::pair{true, false}, std::pair{false, true}}) {
        auto model = build_full_gqa_transformer_model(/*num_heads=*/4, /*kv_num_heads=*/2, /*do_rotary=*/true);
        make_kv_cache_dynamic(model, /*axis=*/2);
        for (const auto& param : model->get_parameters()) {
            if (param->get_friendly_name() == "position_ids") {
                param->set_partial_shape(ov::PartialShape{1, 1});
            }
        }
        apply_transpose_v_layout(model, transpose_input, transpose_output);
        name_direct_qkv_ports(model);
        ASSERT_TRUE(ov::npuw::GQACompiledModel::supports(model));

        auto cpu_compiled = core.compile_model(model, "CPU");
        auto npuw_compiled = core.compile_model(model, "NPU", npuw_cpu_props(kCapacity));

        std::stringstream blob;
        npuw_compiled.export_model(blob);
        auto imported_compiled = core.import_model(blob, "NPU", {{"NPUW_DEVICES", "CPU"}});

        auto cpu_req = cpu_compiled.create_infer_request();
        auto npuw_req = imported_compiled.create_infer_request();

        const auto past_k = make_f16_pattern_tensor({1, 2, 4, 16}, 0.02f, -0.1f);
        const auto past_v =
            make_f16_pattern_tensor(transpose_input ? ov::Shape{1, 2, 16, 4} : ov::Shape{1, 2, 4, 16}, 0.02f, 0.2f);
        for (auto* req : {&cpu_req, &npuw_req}) {
            set_named_qkv_and_rotary_inputs(*req, hidden, key, value, cos_t, sin_t, 4, 5, 4);
            req->set_tensor("past_keys_0", past_k);
            req->set_tensor("past_values_0", past_v);
            req->infer();
        }
        const ov::Shape expected_pv_shape = transpose_output ? ov::Shape{1, 2, 16, 5} : ov::Shape{1, 2, 5, 16};
        EXPECT_EQ(npuw_req.get_tensor("present_values_0").get_shape(), expected_pv_shape);
        for (const char* out_name : {"attn_out", "present_keys_0", "present_values_0"}) {
            expect_tensors_close(cpu_req.get_tensor(out_name), npuw_req.get_tensor(out_name));
        }
    }
}

TEST_F(GQAEndToEndParityTest, SharedAttentionBiasMixedLayersAndShrinkingBiasMatchesCPU) {
    constexpr uint32_t kCapacity = 64;
    // Build a 2-layer mixed model (layer 0 sliding_window_cache=true, layer 1 global) sharing
    // one Convert-wrapped attention_mask Parameter and V1 supports() traits.
    auto base = build_gqa_model_with_mixed_global_and_sliding_layers();
    std::shared_ptr<ov::op::internal::GroupQueryAttention> sliding, global;
    for (const auto& node : base->get_ordered_ops()) {
        if (auto gqa = ov::as_type_ptr<ov::op::internal::GroupQueryAttention>(node)) {
            if (gqa->get_sliding_window_cache()) {
                sliding = gqa;
            } else {
                global = gqa;
            }
        }
    }
    ASSERT_NE(sliding, nullptr);
    ASSERT_NE(global, nullptr);

    auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 16});
    hidden->set_friendly_name("input_hidden_states");
    hidden->output(0).set_names({"input_hidden_states"});
    auto pos_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
    pos_ids->set_friendly_name("position_ids");
    pos_ids->output(0).set_names({"position_ids"});
    auto q_unsq =
        std::make_shared<ov::op::v0::Unsqueeze>(hidden, ov::op::v0::Constant::create(ov::element::i64, {}, {2}));

    auto attention_mask =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 1, 1, ov::Dimension::dynamic()});
    attention_mask->set_friendly_name("attention_mask");
    attention_mask->output(0).set_names({"attention_mask"});
    auto bias_cvt = std::make_shared<ov::op::v0::Convert>(attention_mask, ov::element::f16);

    ov::ParameterVector params = {hidden, pos_ids, attention_mask};
    auto append_params_of = [&](const std::shared_ptr<ov::op::internal::GroupQueryAttention>& op) {
        for (size_t i = 1; i < op->get_input_size(); ++i) {
            auto p = ov::as_type_ptr<ov::op::v0::Parameter>(op->input_value(i).get_node_shared_ptr());
            if (p) {
                if (p->output(0).get_names().empty()) {
                    p->output(0).set_names({p->get_friendly_name()});
                }
                params.push_back(p);
            }
        }
    };
    append_params_of(sliding);
    append_params_of(global);

    auto make_gqa_with_bias = [&](const std::shared_ptr<ov::op::internal::GroupQueryAttention>& src, bool is_sliding) {
        ov::OutputVector ins = src->input_values();
        ins[0] = q_unsq->output(0);
        ins.push_back(pos_ids);
        ins.push_back(bias_cvt);
        return std::make_shared<ov::op::internal::GroupQueryAttention>(
            ins,
            src->get_num_heads(),
            src->get_kv_num_heads(),
            src->get_scale(),
            src->get_do_rotary(),
            src->get_rotary_interleaved(),
            0,
            ov::op::internal::GroupQueryAttentionQuantType::NONE,
            ov::op::internal::GroupQueryAttentionQuantType::NONE,
            is_sliding ? 2 : -1,
            is_sliding);
    };

    auto gqa_sliding = make_gqa_with_bias(sliding, true);
    auto gqa_global = make_gqa_with_bias(global, false);
    auto out_sliding = std::make_shared<ov::op::v0::Result>(gqa_sliding->output(0));
    out_sliding->set_friendly_name("out_sliding");
    out_sliding->output(0).set_names({"out_sliding"});
    auto pk_sliding = std::make_shared<ov::op::v0::Result>(gqa_sliding->output(1));
    pk_sliding->set_friendly_name("present_keys_sliding");
    pk_sliding->output(0).set_names({"present_keys_sliding"});
    auto pv_sliding = std::make_shared<ov::op::v0::Result>(gqa_sliding->output(2));
    pv_sliding->set_friendly_name("present_values_sliding");
    pv_sliding->output(0).set_names({"present_values_sliding"});
    auto out_global = std::make_shared<ov::op::v0::Result>(gqa_global->output(0));
    out_global->set_friendly_name("out_global");
    out_global->output(0).set_names({"out_global"});
    auto pk_global = std::make_shared<ov::op::v0::Result>(gqa_global->output(1));
    pk_global->set_friendly_name("present_keys_global");
    pk_global->output(0).set_names({"present_keys_global"});
    auto pv_global = std::make_shared<ov::op::v0::Result>(gqa_global->output(2));
    pv_global->set_friendly_name("present_values_global");
    pv_global->output(0).set_names({"present_values_global"});

    auto model = std::make_shared<ov::Model>(
        ov::ResultVector{out_sliding, pk_sliding, pv_sliding, out_global, pk_global, pv_global},
        params,
        "e2e_shared_bias_mixed");
    model->validate_nodes_and_infer_types();
    ASSERT_TRUE(ov::npuw::GQACompiledModel::supports(model));

    auto cpu_compiled = core.compile_model(model, "CPU");
    auto npuw_compiled = core.compile_model(model, "NPU", npuw_cpu_props(kCapacity, {{"NPUW_LLM_SWA_HEADROOM", "16"}}));
    auto cpu_req = cpu_compiled.create_infer_request();
    auto npuw_req = npuw_compiled.create_infer_request();

    // Rolling layer capacity = align16(local_window_size=2) + align16(headroom=16) = 32.
    const auto kv_sliding = make_f16_pattern_tensor({1, 2, 32, 16}, 0.02f, -0.1f);
    const auto set_common_inputs = [&](ov::InferRequest& req,
                                       int32_t seqlen_k,
                                       int32_t total_len,
                                       const ov::Tensor& kv_global,
                                       const ov::Tensor& bias) {
        for (const auto& input : model->inputs()) {
            const auto& pname = input.get_node()->get_friendly_name();
            const auto& tname = input.get_any_name();
            if (pname == "input_hidden_states") {
                req.set_tensor(tname, make_f16_pattern_tensor({1, 4, 16}));
            } else if (pname == "position_ids") {
                req.set_tensor(tname, ov::test::utils::create_tensor<int64_t>(ov::element::i64, {1, 1}, {seqlen_k}));
            } else if (pname == "attention_mask") {
                req.set_tensor(tname, bias);
            } else if (pname == "past_keys_sliding" || pname == "past_values_sliding") {
                req.set_tensor(tname, kv_sliding);
            } else if (pname == "past_keys_global" || pname == "past_values_global") {
                req.set_tensor(tname, kv_global);
            } else if (input.get_shape() == ov::Shape{1, 2, 1, 16}) {
                req.set_tensor(tname, make_f16_pattern_tensor({1, 2, 1, 16}, 0.03f, 0.1f));
            } else if (input.get_shape() == ov::Shape{32, 8}) {
                req.set_tensor(tname, make_f16_pattern_tensor({32, 8}, 0.02f, 0.05f));
            }
        }
        for (const auto& op : {gqa_sliding, gqa_global}) {
            req.set_tensor(op->input_value(5).get_node()->get_friendly_name(), make_i32_scalar_tensor(seqlen_k));
            req.set_tensor(op->input_value(6).get_node()->get_friendly_name(), make_i32_scalar_tensor(total_len));
        }
    };

    // Call 1: longer bias (len 8) with negative tail values.
    ov::Tensor long_bias(ov::element::f16, ov::Shape{1, 1, 1, 8});
    for (size_t i = 0; i < 8; ++i) {
        long_bias.data<ov::float16>()[i] = ov::float16(i >= 4 ? -100.0f : -0.1f * static_cast<float>(i));
    }
    const auto kv_7 = make_f16_pattern_tensor({1, 2, 7, 16}, 0.02f, -0.1f);
    for (auto* req : {&cpu_req, &npuw_req}) {
        set_common_inputs(*req, 7, 8, kv_7, long_bias);
        req->infer();
    }
    for (const char* out_name : {"out_sliding",
                                 "present_keys_sliding",
                                 "present_values_sliding",
                                 "out_global",
                                 "present_keys_global",
                                 "present_values_global"}) {
        expect_tensors_close(cpu_req.get_tensor(out_name), npuw_req.get_tensor(out_name));
    }

    // Call 2: shrink bias and global past KV (len 4 / 3); private buffer tail must be cleared.
    ov::Tensor short_bias(ov::element::f16, ov::Shape{1, 1, 1, 4});
    for (size_t i = 0; i < 4; ++i) {
        short_bias.data<ov::float16>()[i] = ov::float16(-0.05f * static_cast<float>(i));
    }
    const auto kv_3 = make_f16_pattern_tensor({1, 2, 3, 16}, 0.02f, -0.1f);
    for (auto* req : {&cpu_req, &npuw_req}) {
        set_common_inputs(*req, 3, 4, kv_3, short_bias);
        req->infer();
    }
    for (const char* out_name : {"out_sliding",
                                 "present_keys_sliding",
                                 "present_values_sliding",
                                 "out_global",
                                 "present_keys_global",
                                 "present_values_global"}) {
        expect_tensors_close(cpu_req.get_tensor(out_name), npuw_req.get_tensor(out_name));
    }
}

TEST_F(GQAEndToEndParityTest, MixedRollingExceedingRingCapacityAndDistinctTotalsMatchesCPU) {
    constexpr uint32_t kGlobalCapacity = 64;
    constexpr uint32_t kSlidingCapacity = 32;

    auto build_mixed_v1_model = [](bool rolling_sliding) {
        auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 16});
        hidden->set_friendly_name("input_hidden_states");
        hidden->output(0).set_names({"input_hidden_states"});
        auto pos_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
        pos_ids->set_friendly_name("position_ids");
        pos_ids->output(0).set_names({"position_ids"});
        auto q_unsq =
            std::make_shared<ov::op::v0::Unsqueeze>(hidden, ov::op::v0::Constant::create(ov::element::i64, {}, {2}));

        ov::ParameterVector params = {hidden, pos_ids};
        ov::ResultVector results;
        auto add_layer = [&](const std::string& suffix, bool is_sliding) {
            auto make_param = [&](const std::string& name, const ov::element::Type& et, const ov::PartialShape& ps) {
                auto p = std::make_shared<ov::op::v0::Parameter>(et, ps);
                p->set_friendly_name(name);
                p->output(0).set_names({name});
                params.push_back(p);
                return p;
            };
            auto key = make_param("key_" + suffix, ov::element::f16, ov::Shape{1, 2, 1, 16});
            auto value = make_param("value_" + suffix, ov::element::f16, ov::Shape{1, 2, 1, 16});
            auto past_k = make_param("past_keys_" + suffix,
                                     ov::element::f16,
                                     ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
            auto past_v = make_param("past_values_" + suffix,
                                     ov::element::f16,
                                     ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
            auto seqlens_k = make_param("past_seq_len_" + suffix, ov::element::i32, ov::Shape{1});
            auto total_len = make_param("total_seq_len_" + suffix, ov::element::i32, ov::Shape{1});
            auto cos_c = make_param("cos_" + suffix, ov::element::f16, ov::Shape{64, 8});
            auto sin_c = make_param("sin_" + suffix, ov::element::f16, ov::Shape{64, 8});

            auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(
                ov::OutputVector{q_unsq, key, value, past_k, past_v, seqlens_k, total_len, cos_c, sin_c, pos_ids},
                4,
                2,
                0.0f,
                true,
                false,
                0,
                ov::op::internal::GroupQueryAttentionQuantType::NONE,
                ov::op::internal::GroupQueryAttentionQuantType::NONE,
                (is_sliding && rolling_sliding) ? 2 : -1,
                is_sliding && rolling_sliding);

            auto add_result = [&](const ov::Output<ov::Node>& out, const std::string& name) {
                auto r = std::make_shared<ov::op::v0::Result>(out);
                r->set_friendly_name(name);
                r->output(0).set_names({name});
                results.push_back(r);
            };
            add_result(gqa->output(0), "out_" + suffix);
            add_result(gqa->output(1), "present_keys_" + suffix);
            add_result(gqa->output(2), "present_values_" + suffix);
        };

        add_layer("sliding", /*is_sliding=*/true);
        add_layer("global", /*is_sliding=*/false);
        auto model = std::make_shared<ov::Model>(results, params, "e2e_mixed_rolling_and_distinct_totals");
        model->validate_nodes_and_infer_types();
        return model;
    };

    const auto hidden_t = make_f16_pattern_tensor({1, 4, 16});
    const auto key_t = make_f16_pattern_tensor({1, 2, 1, 16}, 0.03f, 0.1f);
    const auto val_t = make_f16_pattern_tensor({1, 2, 1, 16}, 0.04f, -0.2f);
    const auto cos_t = make_f16_pattern_tensor({64, 8}, 0.02f, 0.05f);
    const auto sin_t = make_f16_pattern_tensor({64, 8}, 0.02f, -0.05f);

    auto set_mixed_inputs = [&](ov::InferRequest& req,
                                int32_t seq_sliding,
                                int32_t total_sliding,
                                const ov::Tensor& kv_sliding,
                                int32_t seq_global,
                                int32_t total_global,
                                const ov::Tensor& kv_global,
                                int64_t pos_id) {
        req.set_tensor("input_hidden_states", hidden_t);
        req.set_tensor("position_ids", ov::test::utils::create_tensor<int64_t>(ov::element::i64, {1, 1}, {pos_id}));
        for (const char* suffix : {"sliding", "global"}) {
            const std::string s(suffix);
            req.set_tensor("key_" + s, key_t);
            req.set_tensor("value_" + s, val_t);
            req.set_tensor("cos_" + s, cos_t);
            req.set_tensor("sin_" + s, sin_t);
        }
        req.set_tensor("past_keys_sliding", kv_sliding);
        req.set_tensor("past_values_sliding", kv_sliding);
        req.set_tensor("past_seq_len_sliding", make_i32_scalar_tensor(seq_sliding));
        req.set_tensor("total_seq_len_sliding", make_i32_scalar_tensor(total_sliding));
        req.set_tensor("past_keys_global", kv_global);
        req.set_tensor("past_values_global", kv_global);
        req.set_tensor("past_seq_len_global", make_i32_scalar_tensor(seq_global));
        req.set_tensor("total_seq_len_global", make_i32_scalar_tensor(total_global));
    };

    // 1) Rolling sliding layer (ring capacity 32) + global layer (capacity 64):
    // after ORC v1 export/import, sliding total=40 (> physical ring capacity 32) wraps
    // identically to CPU, while global total=65 (> 64) is rejected.
    {
        auto model = build_mixed_v1_model(/*rolling_sliding=*/true);
        ASSERT_TRUE(ov::npuw::GQACompiledModel::supports(model));

        auto cpu_compiled = core.compile_model(model, "CPU");
        auto npuw_compiled =
            core.compile_model(model, "NPU", npuw_cpu_props(kGlobalCapacity, {{"NPUW_LLM_SWA_HEADROOM", "16"}}));
        std::stringstream blob;
        npuw_compiled.export_model(blob);
        auto imported = core.import_model(blob, "NPU", {{"NPUW_DEVICES", "CPU"}});

        auto cpu_req = cpu_compiled.create_infer_request();
        auto npuw_req = imported.create_infer_request();

        const auto kv_ring = make_f16_pattern_tensor({1, 2, kSlidingCapacity, 16}, 0.02f, -0.1f);
        const auto kv_global = make_f16_pattern_tensor({1, 2, 39, 16}, 0.02f, 0.1f);
        for (auto* req : {&cpu_req, &npuw_req}) {
            set_mixed_inputs(*req, 39, 40, kv_ring, 39, 40, kv_global, 39);
            req->infer();
        }
        EXPECT_EQ(npuw_req.get_tensor("present_keys_sliding").get_shape(), (ov::Shape{1, 2, kSlidingCapacity, 16}));
        EXPECT_EQ(npuw_req.get_tensor("present_keys_global").get_shape(), (ov::Shape{1, 2, 40, 16}));
        for (const char* out_name : {"out_sliding",
                                     "present_keys_sliding",
                                     "present_values_sliding",
                                     "out_global",
                                     "present_keys_global",
                                     "present_values_global"}) {
            expect_tensors_close(cpu_req.get_tensor(out_name), npuw_req.get_tensor(out_name));
        }

        // Global total > compiled global capacity 64 is rejected at runtime.
        npuw_req.set_tensor("total_seq_len_global", make_i32_scalar_tensor(65));
        OV_EXPECT_THROW_HAS_SUBSTRING(npuw_req.infer(), ov::Exception, "exceeds compiled KV-cache capacity");
    }

    // 2) App-managed sliding layer (capacity 32) + global layer (capacity 64) with distinct
    // sliding/global totals (5 vs 12): after ORC v1 export/import, each present output
    // takes its own layer's valid length and matches CPU; sliding total=33 (> 32) is rejected.
    {
        auto model = build_mixed_v1_model(/*rolling_sliding=*/false);
        ASSERT_TRUE(ov::npuw::GQACompiledModel::supports(model));

        auto cpu_compiled = core.compile_model(model, "CPU");
        auto npuw_compiled = core.compile_model(
            model,
            "NPU",
            npuw_cpu_props(kGlobalCapacity, {{"NPUW_LLM_SWA_LEN", std::to_string(kSlidingCapacity)}}));
        std::stringstream blob;
        npuw_compiled.export_model(blob);
        auto imported = core.import_model(blob, "NPU", {{"NPUW_DEVICES", "CPU"}});

        auto cpu_req = cpu_compiled.create_infer_request();
        auto npuw_req = imported.create_infer_request();

        const auto kv_sliding = make_f16_pattern_tensor({1, 2, 4, 16}, 0.02f, -0.1f);
        const auto kv_global = make_f16_pattern_tensor({1, 2, 11, 16}, 0.02f, 0.1f);
        for (auto* req : {&cpu_req, &npuw_req}) {
            set_mixed_inputs(*req, 4, 5, kv_sliding, 11, 12, kv_global, 11);
            req->infer();
        }
        EXPECT_EQ(npuw_req.get_tensor("present_keys_sliding").get_shape(), (ov::Shape{1, 2, 5, 16}));
        EXPECT_EQ(npuw_req.get_tensor("present_values_sliding").get_shape(), (ov::Shape{1, 2, 5, 16}));
        EXPECT_EQ(npuw_req.get_tensor("present_keys_global").get_shape(), (ov::Shape{1, 2, 12, 16}));
        EXPECT_EQ(npuw_req.get_tensor("present_values_global").get_shape(), (ov::Shape{1, 2, 12, 16}));
        for (const char* out_name : {"out_sliding",
                                     "present_keys_sliding",
                                     "present_values_sliding",
                                     "out_global",
                                     "present_keys_global",
                                     "present_values_global"}) {
            expect_tensors_close(cpu_req.get_tensor(out_name), npuw_req.get_tensor(out_name));
        }

        // Non-rolling sliding total > compiled sliding capacity 32 is rejected at runtime.
        npuw_req.set_tensor("total_seq_len_sliding", make_i32_scalar_tensor(33));
        OV_EXPECT_THROW_HAS_SUBSTRING(npuw_req.infer(), ov::Exception, "exceeds compiled KV-cache capacity");
    }
}

TEST_F(GQAEndToEndParityTest, NonDefaultSingleTotalUsesOrcV1AndLegacyV0RollingPreservesAmbiguity) {
    auto build_single_layer_v1_model = [](bool rolling_sliding) {
        auto hidden = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 16});
        hidden->set_friendly_name("input_hidden_states");
        hidden->output(0).set_names({"input_hidden_states"});
        auto pos_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 1});
        pos_ids->set_friendly_name("position_ids");
        pos_ids->output(0).set_names({"position_ids"});
        auto q_unsq =
            std::make_shared<ov::op::v0::Unsqueeze>(hidden, ov::op::v0::Constant::create(ov::element::i64, {}, {2}));

        ov::ParameterVector params = {hidden, pos_ids};
        auto make_param = [&](const std::string& name, const ov::element::Type& et, const ov::PartialShape& ps) {
            auto p = std::make_shared<ov::op::v0::Parameter>(et, ps);
            p->set_friendly_name(name);
            p->output(0).set_names({name});
            params.push_back(p);
            return p;
        };
        auto key = make_param("key", ov::element::f16, ov::Shape{1, 2, 1, 16});
        auto value = make_param("value", ov::element::f16, ov::Shape{1, 2, 1, 16});
        auto past_k = make_param("past_keys_0", ov::element::f16, ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
        auto past_v =
            make_param("past_values_0", ov::element::f16, ov::PartialShape{1, 2, ov::Dimension::dynamic(), 16});
        auto seqlens_k = make_param("past_seq_len_sliding", ov::element::i32, ov::Shape{1});
        auto total_len = make_param("total_seq_len_sliding", ov::element::i32, ov::Shape{1});
        auto cos_c = make_param("cos_cache", ov::element::f16, ov::Shape{64, 8});
        auto sin_c = make_param("sin_cache", ov::element::f16, ov::Shape{64, 8});

        auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(
            ov::OutputVector{q_unsq, key, value, past_k, past_v, seqlens_k, total_len, cos_c, sin_c, pos_ids},
            4,
            2,
            0.0f,
            true,
            false,
            0,
            ov::op::internal::GroupQueryAttentionQuantType::NONE,
            ov::op::internal::GroupQueryAttentionQuantType::NONE,
            rolling_sliding ? 2 : -1,
            rolling_sliding);

        ov::ResultVector results;
        auto add_result = [&](const ov::Output<ov::Node>& out, const std::string& name) {
            auto r = std::make_shared<ov::op::v0::Result>(out);
            r->set_friendly_name(name);
            r->output(0).set_names({name});
            results.push_back(r);
        };
        add_result(gqa->output(0), "attn_out");
        add_result(gqa->output(1), "present_keys_0");
        add_result(gqa->output(2), "present_values_0");
        auto model = std::make_shared<ov::Model>(results, params, "e2e_single_layer_v1");
        model->validate_nodes_and_infer_types();
        return model;
    };

    const auto hidden_t = make_f16_pattern_tensor({1, 4, 16});
    const auto key_t = make_f16_pattern_tensor({1, 2, 1, 16}, 0.03f, 0.1f);
    const auto val_t = make_f16_pattern_tensor({1, 2, 1, 16}, 0.04f, -0.2f);
    const auto cos_t = make_f16_pattern_tensor({64, 8}, 0.02f, 0.05f);
    const auto sin_t = make_f16_pattern_tensor({64, 8}, 0.02f, -0.05f);

    auto set_inputs =
        [&](ov::InferRequest& req, int32_t seq_k, int32_t total_len, const ov::Tensor& kv, int64_t pos_id) {
            req.set_tensor("input_hidden_states", hidden_t);
            req.set_tensor("position_ids", ov::test::utils::create_tensor<int64_t>(ov::element::i64, {1, 1}, {pos_id}));
            req.set_tensor("key", key_t);
            req.set_tensor("value", val_t);
            req.set_tensor("past_keys_0", kv);
            req.set_tensor("past_values_0", kv);
            req.set_tensor("past_seq_len_sliding", make_i32_scalar_tensor(seq_k));
            req.set_tensor("total_seq_len_sliding", make_i32_scalar_tensor(total_len));
            req.set_tensor("cos_cache", cos_t);
            req.set_tensor("sin_cache", sin_t);
        };

    // 1) Non-rolling single-total app-managed model (capacity=32, max_context_len=64):
    // must export ORC v1 so reload retains per-port capacity=32 check.
    {
        auto model = build_single_layer_v1_model(/*rolling_sliding=*/false);
        ASSERT_TRUE(ov::npuw::GQACompiledModel::supports(model));

        auto cpu_compiled = core.compile_model(model, "CPU");
        auto npuw_compiled =
            core.compile_model(model, "NPU", npuw_cpu_props(/*max_context_len=*/64, {{"NPUW_LLM_SWA_LEN", "32"}}));
        std::stringstream blob;
        npuw_compiled.export_model(blob);
        {
            const auto saved_pos = blob.tellg();
            (void)ov::npuw::orc::read_file_header(blob);
            ov::npuw::orc::ScopedReadSection root(blob);
            EXPECT_EQ(root.header().version, 1u);
            blob.clear();
            blob.seekg(saved_pos);
        }

        auto imported = core.import_model(blob, "NPU", {{"NPUW_DEVICES", "CPU"}});
        auto cpu_req = cpu_compiled.create_infer_request();
        auto npuw_req = imported.create_infer_request();

        const auto kv_31 = make_f16_pattern_tensor({1, 2, 31, 16}, 0.02f, -0.1f);
        for (auto* req : {&cpu_req, &npuw_req}) {
            set_inputs(*req, 31, 32, kv_31, 31);
            req->infer();
        }
        for (const char* out_name : {"attn_out", "present_keys_0", "present_values_0"}) {
            expect_tensors_close(cpu_req.get_tensor(out_name), npuw_req.get_tensor(out_name));
        }

        npuw_req.set_tensor("total_seq_len_sliding", make_i32_scalar_tensor(33));
        OV_EXPECT_THROW_HAS_SUBSTRING(npuw_req.infer(), ov::Exception, "exceeds compiled KV-cache capacity (32)");
    }

    // 2) Genuine legacy ORC v0 blob of a rolling model with ring == max == 32:
    // reloading as v0 must NOT guess and wrongly reject legitimate rolling total=40.
    {
        auto model = build_single_layer_v1_model(/*rolling_sliding=*/true);
        ASSERT_TRUE(ov::npuw::GQACompiledModel::supports(model));

        auto cpu_compiled = core.compile_model(model, "CPU");
        auto npuw_compiled =
            core.compile_model(model, "NPU", npuw_cpu_props(/*max_context_len=*/32, {{"NPUW_LLM_SWA_HEADROOM", "16"}}));
        std::stringstream v1_blob;
        npuw_compiled.export_model(v1_blob);

        // Downgrade outer GQA section from v1 to legacy v0 (8 v0 META fields + verbatim inner section).
        std::stringstream v0_blob;
        {
            (void)ov::npuw::orc::read_file_header(v1_blob);
            ov::npuw::orc::ScopedReadSection root(v1_blob);
            ASSERT_EQ(root.header().version, 1u);
            ov::npuw::orc::ScopedReadSection meta(v1_blob);
            const std::string meta_bytes = meta.read_remaining_blob();
            meta.expect_end();
            const std::string inner_bytes = root.read_remaining_blob();
            root.expect_end();

            auto reader = ov::npuw::orc::Stream::memory_reader(meta_bytes.data(), meta_bytes.size());
            auto outer_params = ov::npuw::GQACompiledModel::read_input_port_list(reader);
            auto outer_results = ov::npuw::GQACompiledModel::read_output_port_list(reader);
            std::unordered_map<std::string, size_t> dynamic_axes;
            uint32_t eff_max = 0, eff_swa = 0, eff_headroom = 0;
            std::optional<std::string> total_name;
            std::unordered_map<std::string, std::string> p2past;
            reader & dynamic_axes & eff_max & eff_swa & eff_headroom & total_name & p2past;

            auto outer_model =
                std::make_shared<ov::Model>(ov::as_output_vector(outer_results), outer_params, "v0_outer");
            ov::npuw::orc::write_file_header(v0_blob, ov::npuw::orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
            ov::npuw::orc::with_section(v0_blob, ov::npuw::GQACompiledModel::kOrcType, 0u, 0u, [&] {
                ov::npuw::orc::with_leaf_section(v0_blob, ov::npuw::orc::META_SECTION_TYPE, 0u, [&] {
                    auto writer = ov::npuw::orc::Stream::writer(v0_blob);
                    ov::npuw::GQACompiledModel::write_port_list(
                        writer,
                        std::const_pointer_cast<const ov::Model>(outer_model)->inputs());
                    ov::npuw::GQACompiledModel::write_port_list(
                        writer,
                        std::const_pointer_cast<const ov::Model>(outer_model)->outputs());
                    writer & dynamic_axes & eff_max & eff_swa & eff_headroom & total_name & p2past;
                });
                v0_blob.write(inner_bytes.data(), static_cast<std::streamsize>(inner_bytes.size()));
            });
        }

        auto imported_v0 = core.import_model(v0_blob, "NPU", {{"NPUW_DEVICES", "CPU"}});
        auto cpu_req = cpu_compiled.create_infer_request();
        auto npuw_req = imported_v0.create_infer_request();

        const auto kv_ring = make_f16_pattern_tensor({1, 2, 32, 16}, 0.02f, -0.1f);
        for (auto* req : {&cpu_req, &npuw_req}) {
            set_inputs(*req, 39, 40, kv_ring, 39);
            req->infer();
        }
        for (const char* out_name : {"attn_out", "present_keys_0", "present_values_0"}) {
            expect_tensors_close(cpu_req.get_tensor(out_name), npuw_req.get_tensor(out_name));
        }
    }

    // 3) Plain single-total global model (capacity == max == 16): emits root v0 / META v1
    // (old-v0 compatible 8 fields) and still rejects total > 16 both fresh and after reload.
    {
        auto model = build_single_layer_v1_model(/*rolling_sliding=*/false);
        ASSERT_TRUE(ov::npuw::GQACompiledModel::supports(model));

        auto cpu_compiled = core.compile_model(model, "CPU");
        auto npuw_compiled = core.compile_model(model, "NPU", npuw_cpu_props(/*max_context_len=*/16));

        std::stringstream blob;
        npuw_compiled.export_model(blob);
        {
            const auto saved_pos = blob.tellg();
            (void)ov::npuw::orc::read_file_header(blob);
            ov::npuw::orc::ScopedReadSection root(blob);
            EXPECT_EQ(root.header().version, 0u);
            ov::npuw::orc::ScopedReadSection meta(blob);
            EXPECT_EQ(meta.header().version, 1u);
            blob.clear();
            blob.seekg(saved_pos);
        }

        auto imported = core.import_model(blob, "NPU", {{"NPUW_DEVICES", "CPU"}});
        auto cpu_req = cpu_compiled.create_infer_request();
        const auto kv_15 = make_f16_pattern_tensor({1, 2, 15, 16}, 0.02f, -0.1f);
        set_inputs(cpu_req, 15, 16, kv_15, 15);
        cpu_req.infer();

        for (auto* cm : {&npuw_compiled, &imported}) {
            auto req = cm->create_infer_request();
            set_inputs(req, 15, 16, kv_15, 15);
            ASSERT_NO_THROW(req.infer());
            for (const char* out_name : {"attn_out", "present_keys_0", "present_values_0"}) {
                expect_tensors_close(cpu_req.get_tensor(out_name), req.get_tensor(out_name));
            }
            req.set_tensor("total_seq_len_sliding", make_i32_scalar_tensor(17));
            OV_EXPECT_THROW_HAS_SUBSTRING(req.infer(), ov::Exception, "exceeds compiled KV-cache capacity (16)");
        }
    }
}

}  // namespace
