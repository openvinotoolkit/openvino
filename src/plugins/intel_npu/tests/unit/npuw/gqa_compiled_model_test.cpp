// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gqa_compiled_model.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/util/codec_xor.hpp"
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

TEST(GQACompiledModelSupportsTest, ReturnsFalseWhenHeadCountsAreInconsistent) {
    // num_heads not evenly divisible by kv_num_heads: not a valid GQA grouping.
    EXPECT_FALSE(ov::npuw::GQACompiledModel::supports(build_full_gqa_transformer_model(5, 2)));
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
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}, {"NPUW_GQA_INPLACE_KV", "NO"}},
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

namespace {
ov::Output<const ov::Node> find_port(const std::vector<ov::Output<const ov::Node>>& ports, const std::string& name) {
    const auto it = std::find_if(ports.begin(), ports.end(), [&](const auto& port) {
        return port.get_node()->get_friendly_name() == name;
    });
    OPENVINO_ASSERT(it != ports.end(), "No port ", name);
    return *it;
}

std::vector<uint8_t> bytes_of(const ov::SoPtr<ov::ITensor>& tensor) {
    const auto* data = static_cast<const uint8_t*>(tensor->data());
    return std::vector<uint8_t>(data, data + tensor->get_byte_size());
}
}  // namespace

TEST_F(GQACompiledModelTest, ShortPastAndPresentShareOneStaticBuffer) {
    for (const size_t axis : {2u, 3u}) {
        auto state = std::make_shared<FakeInnerRequestState>();
        auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
            build_gqa_model_with_dynamic_kv_cache(axis),
            m_plugin,
            ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
            fake_inner_factory(state));
        auto request = compiled->create_infer_request();
        const auto past_key_port = find_port(compiled->inputs(), "past_keys_0");

        auto shape = request->get_tensor(past_key_port)->get_shape();
        shape.at(axis) = 4;
        auto short_tensor = make_f16_kv_cache_tensor(shape, 1.f);
        request->set_tensor(past_key_port, short_tensor);
        ASSERT_NO_THROW(request->infer());

        // One capacity-sized buffer serves both ends, and it is the only one allocated.
        const auto shared = state->tensors.at("past_keys_0");
        EXPECT_EQ(shared._ptr, state->tensors.at("present_keys_0")._ptr);
        EXPECT_EQ(state->tensors.at("past_values_0")._ptr, state->tensors.at("present_values_0")._ptr);
        EXPECT_EQ(state->allocated_ports.count("past_keys_0"), 0u);
        EXPECT_EQ(state->allocated_ports.count("past_values_0"), 0u);
        EXPECT_EQ(shared->get_shape().at(axis), 16u);

        // The caller's prefix is in place and the rest is zero.
        const auto* data = static_cast<const ov::float16*>(shared->data());
        const auto* source_data = static_cast<const ov::float16*>(short_tensor->data());
        const auto row_size = shared->get_shape().back();
        for (size_t index = 0; index < shared->get_size(); ++index) {
            const auto sequence_index = axis == 2 ? (index / row_size) % 16 : index % 16;
            if (sequence_index >= 4) {
                EXPECT_FLOAT_EQ(static_cast<float>(data[index]), 0.f);
            } else {
                const auto source_index = axis == 2 ? (index / (16 * row_size)) * 4 * row_size + index % (16 * row_size)
                                                    : (index / 16) * 4 + index % 16;
                EXPECT_FLOAT_EQ(static_cast<float>(data[index]), static_cast<float>(source_data[source_index]));
            }
        }

        // A full-capacity caller tensor is bound directly; the shared buffer stays the output.
        shape.at(axis) = 16;
        auto full_tensor = make_f16_kv_cache_tensor(shape, 7.f);
        const auto full_copy = bytes_of(full_tensor);
        request->set_tensor(past_key_port, full_tensor);
        ASSERT_NO_THROW(request->infer());
        EXPECT_EQ(state->tensors.at("past_keys_0")._ptr, full_tensor._ptr);
        EXPECT_EQ(state->tensors.at("present_keys_0")._ptr, shared._ptr);

        // Back to a short tensor: the same buffer is shared again, the stale caller tensor is left alone.
        request->set_tensor(past_key_port, short_tensor);
        ASSERT_NO_THROW(request->infer());
        EXPECT_EQ(state->tensors.at("past_keys_0")._ptr, shared._ptr);
        EXPECT_EQ(state->tensors.at("present_keys_0")._ptr, shared._ptr);
        EXPECT_EQ(bytes_of(full_tensor), full_copy);
    }
}

TEST_F(GQACompiledModelTest, SharedBufferReturnsToTheInnerOutputWhenCallerStopsOwningIt) {
    auto state = std::make_shared<FakeInnerRequestState>();
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        build_gqa_model_with_dynamic_kv_cache(2),
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        fake_inner_factory(state));
    auto request = compiled->create_infer_request();
    const auto past_key_port = find_port(compiled->inputs(), "past_keys_0");
    const auto present_key_port = find_port(compiled->outputs(), "present_keys_0");

    request->set_tensor(past_key_port, make_f16_kv_cache_tensor({1, 2, 4, 16}, 1.f));
    ASSERT_NO_THROW(request->infer());
    const auto shared = state->tensors.at("present_keys_0");
    ASSERT_EQ(state->tensors.at("past_keys_0")._ptr, shared._ptr);

    // While the caller owns the inner output, the shared buffer still backs the past input
    // and nothing is written into the caller's tensor.
    auto full_present = make_f16_kv_cache_tensor({1, 2, 16, 16}, 100.f);
    const auto full_copy = bytes_of(full_present);
    request->set_tensor(present_key_port, full_present);
    ASSERT_NO_THROW(request->infer());
    EXPECT_EQ(state->tensors.at("present_keys_0")._ptr, full_present._ptr);
    EXPECT_EQ(state->tensors.at("past_keys_0")._ptr, shared._ptr);
    EXPECT_EQ(bytes_of(full_present), full_copy);

    // A shorter present tensor puts the same buffer back on the inner output at once.
    request->set_tensor(present_key_port, make_f16_kv_cache_tensor({1, 2, 4, 16}, 500.f));
    EXPECT_EQ(state->tensors.at("present_keys_0")._ptr, shared._ptr);
    ASSERT_NO_THROW(request->infer());
    EXPECT_EQ(state->tensors.at("past_keys_0")._ptr, shared._ptr);
    EXPECT_EQ(bytes_of(full_present), full_copy);
}

TEST_F(GQACompiledModelTest, PastViewOverTheInnerPresentBufferSurvivesBecomingTheSharedBuffer) {
    auto state = std::make_shared<FakeInnerRequestState>();
    auto compiled = std::make_shared<ov::npuw::GQACompiledModel>(
        build_gqa_model_with_dynamic_kv_cache(2),
        m_plugin,
        ov::AnyMap{{"NPUW_GQA", "YES"}, {"NPUW_LLM_MAX_CONTEXT_LEN", "16"}},
        fake_inner_factory(state));
    auto request = compiled->create_infer_request();
    const auto past_key_port = find_port(compiled->inputs(), "past_keys_0");
    const auto present_key_port = find_port(compiled->outputs(), "present_keys_0");

    // A full-capacity past: nothing shared yet, and the whole inner present buffer is the result.
    request->set_tensor(past_key_port, make_f16_kv_cache_tensor({1, 2, 16, 16}, 1.f));
    ASSERT_NO_THROW(request->infer());
    const auto inner_present = request->get_tensor(present_key_port);
    ASSERT_EQ(inner_present._ptr, state->tensors.at("present_keys_0")._ptr);
    auto* data = static_cast<ov::float16*>(inner_present->data());
    for (size_t i = 0; i < inner_present->get_size(); ++i) {
        data[i] = ov::float16(static_cast<float>(i % 97 + 1));
    }

    // The caller feeds back the first 4 rows of that very buffer as a view.
    auto past_view = ov::SoPtr<ov::ITensor>(
        ov::make_tensor(inner_present._ptr, ov::Coordinate{0, 0, 0, 0}, ov::Coordinate{1, 2, 4, 16}));
    request->set_tensor(past_key_port, past_view);
    ASSERT_NO_THROW(request->infer());

    ASSERT_EQ(state->tensors.at("past_keys_0")._ptr, inner_present._ptr);
    for (size_t i = 0; i < inner_present->get_size(); ++i) {
        const auto row = (i / 16) % 16;
        const float expected = row < 4 ? static_cast<float>(i % 97 + 1) : 0.f;
        ASSERT_FLOAT_EQ(static_cast<float>(data[i]), expected) << "at index " << i;
    }
}

TEST_F(GQACompiledModelTest, InplaceKvKeepsSeparateBuffersWhenDisabledOrPresentIsCallerOwned) {
    for (const bool enabled : {false, true}) {
        auto state = std::make_shared<FakeInnerRequestState>();
        auto compiled =
            std::make_shared<ov::npuw::GQACompiledModel>(build_gqa_model_with_dynamic_kv_cache(2),
                                                         m_plugin,
                                                         ov::AnyMap{{"NPUW_GQA", "YES"},
                                                                    {"NPUW_LLM_MAX_CONTEXT_LEN", "16"},
                                                                    {"NPUW_GQA_INPLACE_KV", enabled ? "YES" : "NO"}},
                                                         fake_inner_factory(state));
        auto request = compiled->create_infer_request();
        auto full_present = make_f16_kv_cache_tensor({1, 2, 16, 16}, 100.f);
        const auto full_copy = bytes_of(full_present);
        if (enabled) {
            // Bound before anything was shared: never adopted as the past's storage.
            request->set_tensor(find_port(compiled->outputs(), "present_keys_0"), full_present);
        }
        request->set_tensor(find_port(compiled->inputs(), "past_keys_0"), make_f16_kv_cache_tensor({1, 2, 4, 16}, 1.f));
        ASSERT_NO_THROW(request->infer());
        EXPECT_NE(state->tensors.at("past_keys_0")._ptr, state->tensors.at("present_keys_0")._ptr);
        EXPECT_EQ(bytes_of(full_present), full_copy);
        EXPECT_EQ(state->tensors.at("past_values_0")._ptr == state->tensors.at("present_values_0")._ptr, enabled);
    }
}

namespace {
// One non-sliding GQA layer whose value cache is fed and returned through Transposes;
// `present_order` is the permutation applied on the way out.
std::shared_ptr<ov::Model> build_static_gqa_layer_with_transposed_value(const std::vector<int64_t>& present_order) {
    auto query = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 4, 1, 16});
    auto key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
    auto value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 1, 16});
    auto past_key = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 8, 16});
    past_key->set_friendly_name("past_keys_0");
    auto past_value = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, 2, 16, 8});
    past_value->set_friendly_name("past_values_0");
    auto bnhs_to_bnsh = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 1, 3, 2});
    auto past_value_bnsh = std::make_shared<ov::op::v1::Transpose>(past_value, bnhs_to_bnsh);
    auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
    auto total_sequence_length = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});

    auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(
        ov::OutputVector{query, key, value, past_key, past_value_bnsh, seqlens_k, total_sequence_length},
        4,
        2,
        0.0f,
        false,
        false);

    auto present_key = std::make_shared<ov::op::v0::Result>(gqa->output(1));
    present_key->set_friendly_name("present_keys_0");
    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, present_order);
    auto present_value =
        std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::v1::Transpose>(gqa->output(2), order));
    present_value->set_friendly_name("present_values_0");

    ov::ResultVector results = {std::make_shared<ov::op::v0::Result>(gqa->output(0)), present_key, present_value};
    ov::ParameterVector params = {query, key, value, past_key, past_value, seqlens_k, total_sequence_length};
    return std::make_shared<ov::Model>(results, params, "gqa_static_transposed_value_layer");
}
}  // namespace

TEST(GQACompiledModelInplaceKvCacheTest, StaticFullLengthCacheIsInplaceSafe) {
    const auto outputs = ov::npuw::GQACompiledModel::find_inplace_kv_cache_outputs(build_full_gqa_transformer_model());
    EXPECT_EQ(outputs, (std::unordered_set<std::string>{"present_keys_0", "present_values_0"}));
}

TEST(GQACompiledModelInplaceKvCacheTest, SlidingWindowCacheIsNotInplaceSafe) {
    // A sliding-window cache moves rows inside the buffer, so in and out must stay apart.
    auto model = build_gqa_model_with_sliding_window_cache(2);
    ov::npuw::ReshapeToStaticGQA(16, std::nullopt, std::nullopt).run_on_model(model);
    EXPECT_TRUE(ov::npuw::GQACompiledModel::find_inplace_kv_cache_outputs(model).empty());
}

TEST(GQACompiledModelInplaceKvCacheTest, DynamicCapacityIsNotInplaceSafe) {
    EXPECT_TRUE(
        ov::npuw::GQACompiledModel::find_inplace_kv_cache_outputs(build_gqa_model_with_dynamic_kv_cache(2)).empty());
}

TEST(GQACompiledModelInplaceKvCacheTest, TransposedValueNeedsTheInverseTransposeOnTheWayOut) {
    // The value pair must be mapped at all before it can share a buffer.
    EXPECT_EQ(ov::npuw::GQACompiledModel::find_present_to_past_param_names(
                  build_static_gqa_layer_with_transposed_value({0, 1, 3, 2})),
              (std::unordered_map<std::string, std::string>{{"present_keys_0", "past_keys_0"},
                                                            {"present_values_0", "past_values_0"}}));
    EXPECT_EQ(ov::npuw::GQACompiledModel::find_inplace_kv_cache_outputs(
                  build_static_gqa_layer_with_transposed_value({0, 1, 3, 2})),
              (std::unordered_set<std::string>{"present_keys_0", "present_values_0"}));
    // Not undone on the way out: the value pair keeps two buffers.
    EXPECT_EQ(ov::npuw::GQACompiledModel::find_inplace_kv_cache_outputs(
                  build_static_gqa_layer_with_transposed_value({0, 1, 2, 3})),
              (std::unordered_set<std::string>{"present_keys_0"}));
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

TEST_F(GQACompiledModelTest, ImportReadsV0MetaWithoutInplaceKvOutputs) {
    namespace orc = ov::npuw::orc;
    using GQA = ov::npuw::GQACompiledModel;
    std::stringstream stream;
    orc::write_file_header(stream, orc::schema_npuw::NPUW_ORC_GQA_SCHEMA);
    orc::with_section(stream, GQA::kOrcType, 0u, 0u, [&] {
        orc::with_leaf_section(stream, orc::META_SECTION_TYPE, 0u, [&] {
            auto meta = orc::Stream::writer(stream);
            meta& uint64_t{1} & std::string{"past_keys_0"} & std::string{"f16"} & std::string{"[1,2,?,4]"} &
                std::unordered_set<std::string>{"past_keys_0"};
            meta& uint64_t{0} & std::unordered_map<std::string, size_t>{{"past_keys_0", 2}};
            meta& uint32_t{16} & uint32_t{0} & uint32_t{0} & std::optional<std::string>{} &
                std::unordered_map<std::string, std::string>{};
        });
    });
    // The whole v0 META is consumed; import only stops at the (here absent) inner model.
    OV_EXPECT_THROW_HAS_SUBSTRING(GQA::import_model(stream, m_plugin, {}),
                                  ov::Exception,
                                  "missing inner CompiledModel section after META");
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

}  // namespace
