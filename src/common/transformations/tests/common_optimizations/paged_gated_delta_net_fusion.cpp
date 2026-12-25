// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/paged_attention/paged_gated_delta_net_fusion.hpp"

#include <gtest/gtest.h>

#include <cstdlib>
#include <string>
#include <unordered_set>

#include "common_test_utils/node_builders/constant.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "openvino/runtime/core.hpp"

namespace {

using namespace ov;
namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;
namespace internal = ov::op::internal;

std::shared_ptr<ov::Model> build_fusable_model(const Dimension& length) {
    auto query = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4, 8}, "query");
    auto key = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4, 8}, "key");
    auto value = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4, 6}, "value");

    auto recurrent_state = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "past_recurrent_state");
    recurrent_state->get_output_tensor(0).set_names({"cache_params.past.recurrent_state.0"});
    auto read_value = std::make_shared<ov::op::v3::ReadValue>(recurrent_state->output(0), "cache_param_0");

    auto gate = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4}, "gate");
    auto beta = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4}, "beta");

    auto gdn = std::make_shared<internal::GatedDeltaNet>(query, key, value, read_value, gate, beta);

    auto out = std::make_shared<v0::Result>(gdn->output(0));
    auto present_state = std::make_shared<v0::Result>(gdn->output(1));
    present_state->get_output_tensor(0).set_names({"cache_params.present.recurrent_state.0"});

    ParameterVector params{query, key, value, recurrent_state, gate, beta};

    return std::make_shared<ov::Model>(ResultVector{out, present_state}, params);
}

std::shared_ptr<ov::Model> build_non_fusable_model() {
    auto query = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 8}, "query");
    auto key = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 8}, "key");
    auto value = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 6}, "value");

    auto recurrent_state = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "past_recurrent_state");
    recurrent_state->get_output_tensor(0).set_names({"cache_params.past.recurrent_state.0"});
    auto read_value = std::make_shared<ov::op::v3::ReadValue>(recurrent_state->output(0), "cache_param_0");

    auto gate = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "gate");
    auto beta = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "beta");

    auto gdn = std::make_shared<internal::GatedDeltaNet>(query, key, value, read_value, gate, beta);
    auto add_rhs = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "state_add_rhs");
    auto state_add = std::make_shared<v1::Add>(gdn->output(1), add_rhs);

    auto out = std::make_shared<v0::Result>(gdn->output(0));
    auto present_state = std::make_shared<v0::Result>(state_add);
    present_state->get_output_tensor(0).set_names({"cache_params.present.recurrent_state.0"});

    ParameterVector params{query, key, value, recurrent_state, gate, beta, add_rhs};
    return std::make_shared<ov::Model>(ResultVector{out, present_state}, params);
}

std::shared_ptr<ov::Model> build_fusable_model_with_gathered_state() {
    auto query = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 8}, "query");
    auto key = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 8}, "key");
    auto value = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 6}, "value");

    auto recurrent_state = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "past_recurrent_state");
    recurrent_state->get_output_tensor(0).set_names({"cache_params.past.recurrent_state.0"});
    auto read_value = std::make_shared<ov::op::v3::ReadValue>(recurrent_state->output(0), "cache_param_0");
    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{-1}, "beam_idx");
    auto gather_axis = v0::Constant::create(element::i64, Shape{}, {0});
    auto gathered_state = std::make_shared<ov::op::v8::Gather>(read_value, beam_idx, gather_axis);

    auto gate = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "gate");
    auto beta = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "beta");

    auto gdn = std::make_shared<internal::GatedDeltaNet>(query, key, value, gathered_state, gate, beta);

    auto out = std::make_shared<v0::Result>(gdn->output(0));
    auto present_state = std::make_shared<v0::Result>(gdn->output(1));
    present_state->get_output_tensor(0).set_names({"cache_params.present.recurrent_state.0"});

    ParameterVector params{query, key, value, recurrent_state, beam_idx, gate, beta};
    return std::make_shared<ov::Model>(ResultVector{out, present_state}, params);
}

// Mirrors flatten_batch_length(input, {2, 3}) from paged_gated_delta_net_fusion.cpp.
ov::Output<ov::Node> ref_flatten_blhd_to_thd(const ov::Output<ov::Node>& input) {
    const auto shape_of = std::make_shared<v3::ShapeOf>(input, element::i64);
    const auto idx_hd = v0::Constant::create(element::i64, Shape{2}, {2, 3});
    const auto axis_0 = v0::Constant::create(element::i64, Shape{}, {0});
    const auto dims_hd = std::make_shared<v8::Gather>(shape_of, idx_hd, axis_0);
    const auto flat_dim = v0::Constant::create(element::i64, Shape{1}, {-1});
    const auto flat_shape = std::make_shared<v0::Concat>(OutputVector{flat_dim, dims_hd}, 0);
    return std::make_shared<v1::Reshape>(input, flat_shape, false);
}

// Mirrors flatten_batch_length(input, {2}) from paged_gated_delta_net_fusion.cpp.
ov::Output<ov::Node> ref_flatten_blh_to_th(const ov::Output<ov::Node>& input) {
    const auto shape_of = std::make_shared<v3::ShapeOf>(input, element::i64);
    const auto idx_h = v0::Constant::create(element::i64, Shape{1}, {2});
    const auto axis_0 = v0::Constant::create(element::i64, Shape{}, {0});
    const auto dim_h = std::make_shared<v8::Gather>(shape_of, idx_h, axis_0);
    const auto flat_dim = v0::Constant::create(element::i64, Shape{1}, {-1});
    const auto flat_shape = std::make_shared<v0::Concat>(OutputVector{flat_dim, dim_h}, 0);
    return std::make_shared<v1::Reshape>(input, flat_shape, false);
}

// Mirrors tokens_to_updates() from paged_gated_delta_net_fusion.cpp.
ov::Output<ov::Node> ref_tokens_to_updates(const std::shared_ptr<v0::Parameter>& token_counts,
                                           const Dimension& length) {
    if (length.is_dynamic() || length.get_length() == 1) {
        return token_counts->output(0);
    }
    const auto updates_per_token = v0::Constant::create(element::i32, Shape{}, {length.get_length()});
    return std::make_shared<v1::Multiply>(token_counts, updates_per_token);
}

// Builds the PagedGDN block + output reshape that replaces GDN in the fused graph.
// Returns {paged_gdn_out, paged_gdn} where paged_gdn_out is the final reshaped output.
ov::Output<ov::Node> build_paged_gdn_block(const std::shared_ptr<v0::Parameter>& query,
                                           const std::shared_ptr<v0::Parameter>& key,
                                           const std::shared_ptr<v0::Parameter>& value,
                                           const std::shared_ptr<v0::Parameter>& gate,
                                           const std::shared_ptr<v0::Parameter>& beta,
                                           const std::shared_ptr<v0::Parameter>& state_table,
                                           const std::shared_ptr<v0::Parameter>& subseq_begins,
                                           const std::shared_ptr<v0::Parameter>& block_indices,
                                           const std::shared_ptr<v0::Parameter>& block_indices_begins,
                                           const std::shared_ptr<v0::Parameter>& past_lens,
                                           const std::shared_ptr<v0::Parameter>& cache_interval,
                                           const std::string& gdn_friendly_name) {
    const auto query_flat = ref_flatten_blhd_to_thd(query);
    const auto key_flat = ref_flatten_blhd_to_thd(key);
    const auto value_flat = ref_flatten_blhd_to_thd(value);
    const auto gate_flat = ref_flatten_blh_to_th(gate);
    const auto beta_flat = ref_flatten_blh_to_th(beta);
    const auto length = query->get_partial_shape()[1];

    auto paged_gdn = std::make_shared<internal::PagedGatedDeltaNet>(query_flat,
                                                                    key_flat,
                                                                    value_flat,
                                                                    state_table->output(0),
                                                                    gate_flat,
                                                                    beta_flat,
                                                                    ref_tokens_to_updates(subseq_begins, length),
                                                                    block_indices->output(0),
                                                                    block_indices_begins->output(0),
                                                                    ref_tokens_to_updates(past_lens, length),
                                                                    ref_tokens_to_updates(cache_interval, length));
    paged_gdn->set_friendly_name(gdn_friendly_name + "/PagedGatedDeltaNet");

    const auto v_shape = std::make_shared<v3::ShapeOf>(value, element::i64);
    auto paged_gdn_out = std::make_shared<v1::Reshape>(paged_gdn, v_shape, false);
    paged_gdn_out->set_friendly_name(gdn_friendly_name);
    return paged_gdn_out->output(0);
}

// Reference graph for build_fusable_model() after PagedGatedDeltaNetFusion.
// GDN is replaced by PagedGDN; state Result reconnected to ReadValue.
std::shared_ptr<ov::Model> build_reference_fused_model(const Dimension& length) {
    auto query = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4, 8}, "query");
    auto key = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4, 8}, "key");
    auto value = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4, 6}, "value");
    auto recurrent_state = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "past_recurrent_state");
    recurrent_state->get_output_tensor(0).set_names({"cache_params.past.recurrent_state.0"});
    auto gate = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4}, "gate");
    auto beta = ov::test::utils::make_param(element::f32, PartialShape{2, length, 4}, "beta");

    // ReadValue remains as the reconnected source for the state Result (dead branch).
    const auto read_value = std::make_shared<v3::ReadValue>(recurrent_state->output(0), "cache_param_0");

    // New PA params added by the pass (in creation order).
    // State input shape [2,4,8,6] = [B,H,D_k,D_v] → table shape [?,H,D_v,D_k] = [?,4,6,8].
    auto subseq_begins = ov::test::utils::make_param(element::i32, PartialShape{-1}, "subsequence_begins");
    auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.block_indices");
    auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.block_indices_begins");
    auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.past_lens");
    auto cache_interval = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.cache_interval");
    auto state_table = ov::test::utils::make_param(element::f32,
                                                   PartialShape{Dimension::dynamic(), 4, 6, 8},
                                                   "gated_delta_state_table.0");

    const auto paged_gdn_out = build_paged_gdn_block(query,
                                                     key,
                                                     value,
                                                     gate,
                                                     beta,
                                                     state_table,
                                                     subseq_begins,
                                                     block_indices,
                                                     block_indices_begins,
                                                     past_lens,
                                                     cache_interval,
                                                     "GatedDeltaNet");

    auto out = std::make_shared<v0::Result>(paged_gdn_out);
    auto present_state = std::make_shared<v0::Result>(read_value->output(0));
    present_state->get_output_tensor(0).set_names({"cache_params.present.recurrent_state.0"});

    ParameterVector params{query,
                           key,
                           value,
                           recurrent_state,
                           gate,
                           beta,
                           subseq_begins,
                           block_indices,
                           block_indices_begins,
                           past_lens,
                           cache_interval,
                           state_table};
    return std::make_shared<ov::Model>(ResultVector{out, present_state}, params);
}

// Reference graph for build_non_fusable_model() after PagedGatedDeltaNetFusion.
// GDN is replaced by PagedGDN; the Add consumer of the state output is reconnected to ReadValue.
std::shared_ptr<ov::Model> build_reference_fused_non_fusable_model() {
    auto query = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 8}, "query");
    auto key = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 8}, "key");
    auto value = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 6}, "value");
    auto recurrent_state = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "past_recurrent_state");
    recurrent_state->get_output_tensor(0).set_names({"cache_params.past.recurrent_state.0"});
    auto gate = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "gate");
    auto beta = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "beta");
    auto add_rhs = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "state_add_rhs");

    const auto read_value = std::make_shared<v3::ReadValue>(recurrent_state->output(0), "cache_param_0");

    auto subseq_begins = ov::test::utils::make_param(element::i32, PartialShape{-1}, "subsequence_begins");
    auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.block_indices");
    auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.block_indices_begins");
    auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.past_lens");
    auto cache_interval = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.cache_interval");
    auto state_table = ov::test::utils::make_param(element::dynamic,
                                                   PartialShape{Dimension::dynamic(), 4, 6, 8},
                                                   "gated_delta_state_table.0");

    const auto paged_gdn_out = build_paged_gdn_block(query,
                                                     key,
                                                     value,
                                                     gate,
                                                     beta,
                                                     state_table,
                                                     subseq_begins,
                                                     block_indices,
                                                     block_indices_begins,
                                                     past_lens,
                                                     cache_interval,
                                                     "GatedDeltaNet");

    // The Add consumer of GDN state output is reconnected to ReadValue.
    const auto state_add = std::make_shared<v1::Add>(read_value->output(0), add_rhs);
    auto out = std::make_shared<v0::Result>(paged_gdn_out);
    auto present_state = std::make_shared<v0::Result>(state_add);
    present_state->get_output_tensor(0).set_names({"cache_params.present.recurrent_state.0"});

    ParameterVector params{query,
                           key,
                           value,
                           recurrent_state,
                           gate,
                           beta,
                           add_rhs,
                           subseq_begins,
                           block_indices,
                           block_indices_begins,
                           past_lens,
                           cache_interval,
                           state_table};
    return std::make_shared<ov::Model>(ResultVector{out, present_state}, params);
}

// Reference graph for build_fusable_model_with_gathered_state() after PagedGatedDeltaNetFusion.
// GDN is replaced by PagedGDN; state Result reconnected to Gather(ReadValue, beam_idx, axis).
std::shared_ptr<ov::Model> build_reference_fused_model_with_gathered_state() {
    auto query = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 8}, "query");
    auto key = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 8}, "key");
    auto value = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 6}, "value");
    auto recurrent_state = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "past_recurrent_state");
    recurrent_state->get_output_tensor(0).set_names({"cache_params.past.recurrent_state.0"});
    auto beam_idx = ov::test::utils::make_param(element::i32, PartialShape{-1}, "beam_idx");
    auto gate = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "gate");
    auto beta = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "beta");

    const auto read_value = std::make_shared<v3::ReadValue>(recurrent_state->output(0), "cache_param_0");
    const auto gather_axis = v0::Constant::create(element::i64, Shape{}, {0});
    const auto gathered_state = std::make_shared<v8::Gather>(read_value, beam_idx, gather_axis);

    auto subseq_begins = ov::test::utils::make_param(element::i32, PartialShape{-1}, "subsequence_begins");
    auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.block_indices");
    auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.block_indices_begins");
    auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.past_lens");
    auto cache_interval = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.cache_interval");
    // The pattern matches on read_value (not gathered_state), so state shape comes from ReadValue output: [2,4,8,6].
    auto state_table = ov::test::utils::make_param(element::dynamic,
                                                   PartialShape{Dimension::dynamic(), 4, 6, 8},
                                                   "gated_delta_state_table.0");

    const auto paged_gdn_out = build_paged_gdn_block(query,
                                                     key,
                                                     value,
                                                     gate,
                                                     beta,
                                                     state_table,
                                                     subseq_begins,
                                                     block_indices,
                                                     block_indices_begins,
                                                     past_lens,
                                                     cache_interval,
                                                     "GatedDeltaNet");

    auto out = std::make_shared<v0::Result>(paged_gdn_out);
    // State Result reconnected to gathered_state (gdn_node->input_value(3)).
    auto present_state = std::make_shared<v0::Result>(gathered_state->output(0));
    present_state->get_output_tensor(0).set_names({"cache_params.present.recurrent_state.0"});

    ParameterVector params{query,
                           key,
                           value,
                           recurrent_state,
                           beam_idx,
                           gate,
                           beta,
                           subseq_begins,
                           block_indices,
                           block_indices_begins,
                           past_lens,
                           cache_interval,
                           state_table};
    return std::make_shared<ov::Model>(ResultVector{out, present_state}, params);
}

// Grouped-query variant: 2 query/key heads shared by 4 value heads.
std::shared_ptr<ov::Model> build_fusable_gqa_model() {
    auto query = ov::test::utils::make_param(element::f32, Shape{2, 3, 2, 8}, "query");
    auto key = ov::test::utils::make_param(element::f32, Shape{2, 3, 2, 8}, "key");
    auto value = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 6}, "value");

    auto recurrent_state = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "past_recurrent_state");
    recurrent_state->get_output_tensor(0).set_names({"cache_params.past.recurrent_state.0"});
    auto read_value = std::make_shared<v3::ReadValue>(recurrent_state->output(0), "cache_param_0");

    auto gate = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "gate");
    auto beta = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "beta");

    auto gdn = std::make_shared<internal::GatedDeltaNet>(query, key, value, read_value, gate, beta);

    auto out = std::make_shared<v0::Result>(gdn->output(0));
    auto present_state = std::make_shared<v0::Result>(gdn->output(1));
    present_state->get_output_tensor(0).set_names({"cache_params.present.recurrent_state.0"});

    ParameterVector params{query, key, value, recurrent_state, gate, beta};
    return std::make_shared<ov::Model>(ResultVector{out, present_state}, params);
}

// Reference graph for build_fusable_gqa_model(): the restored output keeps the value head count.
std::shared_ptr<ov::Model> build_reference_fused_gqa_model() {
    auto query = ov::test::utils::make_param(element::f32, Shape{2, 3, 2, 8}, "query");
    auto key = ov::test::utils::make_param(element::f32, Shape{2, 3, 2, 8}, "key");
    auto value = ov::test::utils::make_param(element::f32, Shape{2, 3, 4, 6}, "value");
    auto recurrent_state = ov::test::utils::make_param(element::f32, Shape{2, 4, 8, 6}, "past_recurrent_state");
    recurrent_state->get_output_tensor(0).set_names({"cache_params.past.recurrent_state.0"});
    auto gate = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "gate");
    auto beta = ov::test::utils::make_param(element::f32, Shape{2, 3, 4}, "beta");

    const auto read_value = std::make_shared<v3::ReadValue>(recurrent_state->output(0), "cache_param_0");

    auto subseq_begins = ov::test::utils::make_param(element::i32, PartialShape{-1}, "subsequence_begins");
    auto block_indices = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.block_indices");
    auto block_indices_begins = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.block_indices_begins");
    auto past_lens = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.past_lens");
    auto cache_interval = ov::test::utils::make_param(element::i32, PartialShape{-1}, "la.cache_interval");
    auto state_table = ov::test::utils::make_param(element::dynamic,
                                                   PartialShape{Dimension::dynamic(), 4, 6, 8},
                                                   "gated_delta_state_table.0");

    const auto paged_gdn_out = build_paged_gdn_block(query,
                                                     key,
                                                     value,
                                                     gate,
                                                     beta,
                                                     state_table,
                                                     subseq_begins,
                                                     block_indices,
                                                     block_indices_begins,
                                                     past_lens,
                                                     cache_interval,
                                                     "GatedDeltaNet");

    auto out = std::make_shared<v0::Result>(paged_gdn_out);
    auto present_state = std::make_shared<v0::Result>(read_value->output(0));
    present_state->get_output_tensor(0).set_names({"cache_params.present.recurrent_state.0"});

    ParameterVector params{query,
                           key,
                           value,
                           recurrent_state,
                           gate,
                           beta,
                           subseq_begins,
                           block_indices,
                           block_indices_begins,
                           past_lens,
                           cache_interval,
                           state_table};
    return std::make_shared<ov::Model>(ResultVector{out, present_state}, params);
}

}  // namespace

class PagedGatedDeltaNetFusionTest : public ::TransformationTestsF {};
void run_paged_gated_delta_net_fusion(const std::shared_ptr<ov::Model>& model) {
    ov::pass::paged_attention::PaParams pa_params{model->get_parameters()};
    std::unordered_set<std::string> var_ids_to_remove;

    ov::pass::Manager manager;
    manager.set_per_pass_validation(false);
    manager.register_pass<ov::pass::PagedGatedDeltaNetFusion>(pa_params, var_ids_to_remove);
    manager.run_passes(model);
    model->add_parameters(pa_params.items());
    model->validate_nodes_and_infer_types();
}

class PagedGatedDeltaNetFusionLengthTest : public TransformationTestsF, public testing::WithParamInterface<Dimension> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<Dimension>& info) {
        return info.param.is_dynamic() ? "LengthDynamic" : "Length" + std::to_string(info.param.get_length());
    }
};

// The token counts are multiplied by a static length other than 1.
TEST_P(PagedGatedDeltaNetFusionLengthTest, FusesWhenStateOutputIsOnlyResultConsumer) {
    model = build_fusable_model(GetParam());
    model_ref = build_reference_fused_model(GetParam());
    disable_rt_info_check();
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.disable(FunctionsComparator::PRECISIONS);
    comparator.disable(FunctionsComparator::TENSOR_NAMES);

    run_paged_gated_delta_net_fusion(model);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         PagedGatedDeltaNetFusionLengthTest,
                         testing::Values(Dimension(1), Dimension(3), Dimension::dynamic()),
                         PagedGatedDeltaNetFusionLengthTest::get_test_case_name);

TEST_F(PagedGatedDeltaNetFusionTest, FusesWhenStateOutputHasNonResultConsumer) {
    model = build_non_fusable_model();
    model_ref = build_reference_fused_non_fusable_model();

    run_paged_gated_delta_net_fusion(model);
}

TEST_F(PagedGatedDeltaNetFusionTest, FusesWhenStateInputIsGatherFromReadValue) {
    model = build_fusable_model_with_gathered_state();
    model_ref = build_reference_fused_model_with_gathered_state();
    run_paged_gated_delta_net_fusion(model);
}

TEST_F(PagedGatedDeltaNetFusionTest, RestoredOutputKeepsValueHeadsForGroupedQueryAttention) {
    model = build_fusable_gqa_model();
    model_ref = build_reference_fused_gqa_model();
    run_paged_gated_delta_net_fusion(model);

    for (const auto& result : model->get_results()) {
        if (result->get_output_tensor(0).get_names().count("cache_params.present.recurrent_state.0") == 0) {
            EXPECT_EQ(result->get_input_partial_shape(0), (PartialShape{2, 3, 4, 6}));
        }
    }
}
