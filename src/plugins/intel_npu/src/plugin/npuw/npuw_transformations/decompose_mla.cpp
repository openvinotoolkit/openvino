// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "decompose_mla.hpp"

#include <algorithm>
#include <limits>

#include "../util.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/select.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;

namespace ov::npuw {

std::optional<MLANodePlan> analyze_mla_node(const std::shared_ptr<ov::op::internal::MultiHeadLatentAttention>& mla,
                                            std::optional<size_t> explicit_max_context_len,
                                            size_t default_max_context_len) {
    using Inputs = ov::op::internal::MultiHeadLatentAttentionInputs;
    if (!mla) {
        return std::nullopt;
    }

    const auto& query_ps = mla->get_input_partial_shape(static_cast<size_t>(Inputs::QUERY));
    if (query_ps.rank().is_dynamic() || query_ps.size() != 3 || !query_ps[0].is_static() || !query_ps[1].is_static() ||
        query_ps[0].get_length() <= 0 || query_ps[1].get_length() <= 0) {
        return std::nullopt;
    }

    // Internal consumers of present_kv (e.g. ShapeOf(present)[2]) must see logical rows, not
    // padded capacity; only specialize when present_kv is unused or feeds Result sinks only.
    if (mla->get_output_size() > 1) {
        for (const auto& target : mla->output(1).get_target_inputs()) {
            if (!ov::is_type<v0::Result>(target.get_node())) {
                return std::nullopt;
            }
        }
    }

    MLANodePlan plan;
    plan.op_name = mla->get_friendly_name();
    plan.batch_size = static_cast<size_t>(query_ps[0].get_length());
    plan.seq_len = static_cast<size_t>(query_ps[1].get_length());

    const auto seqlens_out = mla->input_value(static_cast<size_t>(Inputs::SEQLENS_K));
    if (auto seqlens_const = ov::util::get_constant_from_source(seqlens_out)) {
        plan.const_seqlens_k = seqlens_const->cast_vector<int64_t>();
        if (plan.const_seqlens_k->size() != plan.batch_size) {
            return std::nullopt;
        }
    } else if (auto seqlens_param = util::trace_back_length_parameter(seqlens_out.get_node_shared_ptr(),
                                                                      static_cast<int64_t>(plan.batch_size))) {
        plan.seqlens_k_param_name = seqlens_param->get_friendly_name();
    } else {
        return std::nullopt;
    }

    const auto total_out = mla->input_value(static_cast<size_t>(Inputs::TOTAL_SEQUENCE_LENGTH));
    if (auto total_const = ov::util::get_constant_from_source(total_out)) {
        const auto vals = total_const->cast_vector<int64_t>();
        if (vals.size() != 1 || vals.front() < static_cast<int64_t>(plan.seq_len)) {
            return std::nullopt;
        }
        plan.const_total_seq_len = vals.front();
    } else if (auto total_param = util::trace_back_length_parameter(total_out.get_node_shared_ptr(), 1)) {
        plan.total_seq_len_param_name = total_param->get_friendly_name();
    } else {
        return std::nullopt;
    }

    if (!mla->has_past()) {
        if (plan.const_total_seq_len && *plan.const_total_seq_len != static_cast<int64_t>(plan.seq_len)) {
            return std::nullopt;
        }
        plan.has_past = false;
        plan.target_capacity = plan.seq_len;
        return plan;
    }

    // Require direct, exclusive past_kv Parameter so reshaping/padding cannot affect other consumers
    // or bypass value/layout-changing intermediate ops.
    const auto past_node = mla->input_value(static_cast<size_t>(Inputs::PAST_KV)).get_node_shared_ptr();
    auto past_param = ov::as_type_ptr<v0::Parameter>(past_node);
    if (!past_param || past_param->output(0).get_target_inputs().size() != 1) {
        return std::nullopt;
    }
    const auto& past_ps = past_param->get_partial_shape();
    if (past_ps.rank().is_dynamic() || past_ps.size() != 4) {
        return std::nullopt;
    }

    if (past_ps[2].is_static() && past_ps[2].get_length() == 0) {
        if (plan.const_total_seq_len && *plan.const_total_seq_len != static_cast<int64_t>(plan.seq_len)) {
            return std::nullopt;
        }
        plan.has_past = false;
        plan.target_capacity = plan.seq_len;
        return plan;
    }

    plan.has_past = true;
    plan.past_kv_param_name = past_param->get_friendly_name();

    if (past_ps[2].is_dynamic()) {
        const auto dyn_axis = util::find_single_dynamic_axis(past_ps);
        if (!dyn_axis || *dyn_axis != 2) {
            return std::nullopt;
        }
        const size_t target = explicit_max_context_len.value_or(default_max_context_len);
        if (target < plan.seq_len) {
            return std::nullopt;
        }
        if (plan.const_total_seq_len && static_cast<size_t>(*plan.const_total_seq_len) > target) {
            return std::nullopt;
        }
        plan.past_is_dynamic = true;
        plan.needs_past_reshape = true;
        plan.target_capacity = target;
        return plan;
    }

    // Static outer past_kv [B, 1, L, D]: allow valid ORT growth L -> L + S unless an explicit
    // lower MAX_CONTEXT_LEN ceiling caps the capacity at [L, L + S).
    const int64_t L_i64 = past_ps[2].get_length();
    if (L_i64 <= 0) {
        return std::nullopt;
    }
    const size_t L = static_cast<size_t>(L_i64);
    if (plan.seq_len > std::numeric_limits<size_t>::max() - L) {
        return std::nullopt;
    }

    size_t needed = L + plan.seq_len;
    if (plan.const_total_seq_len.has_value()) {
        const size_t ct = static_cast<size_t>(*plan.const_total_seq_len);
        if (ct > L && ct != L + plan.seq_len) {
            return std::nullopt;
        }
        needed = std::max(L, ct);
    }

    size_t target = needed;
    if (explicit_max_context_len.has_value()) {
        const size_t user_cap = *explicit_max_context_len;
        if (user_cap >= needed) {
            target = needed;
        } else if (!plan.const_total_seq_len.has_value() && user_cap >= L) {
            target = user_cap;
        } else {
            return std::nullopt;
        }
    }
    if (target < plan.seq_len) {
        return std::nullopt;
    }

    plan.outer_past_len = L;
    plan.past_is_dynamic = false;
    plan.needs_past_reshape = (target > L);
    plan.target_capacity = target;
    return plan;
}

MultiHeadLatentAttentionDecomposition::KVCacheOutputs MultiHeadLatentAttentionDecomposition::construct_kvcache(
    const ov::Output<ov::Node>& past,
    const ov::Output<ov::Node>& key,
    const ov::Output<ov::Node>& past_rows,
    const ov::Output<ov::Node>& total,
    const ov::Output<ov::Node>& total_rows,
    bool single_batch) {
    const auto& key_ps = key.get_partial_shape();
    const bool has_static_past = past.get_node() != nullptr && past.get_partial_shape().rank().is_static() &&
                                 past.get_partial_shape().size() == 4 && past.get_partial_shape()[2].is_static() &&
                                 past.get_partial_shape()[2].get_length() > 0;
    const bool has_static_no_past = past.get_node() == nullptr && key_ps.rank().is_static() && key_ps.size() == 4 &&
                                    key_ps[2].is_static() && key_ps[2].get_length() > 0;

    if (!has_static_past && !has_static_no_past) {
        return ov::pass::MultiHeadLatentAttentionDecomposition::construct_kvcache(past,
                                                                                  key,
                                                                                  past_rows,
                                                                                  total,
                                                                                  total_rows,
                                                                                  single_batch);
    }

    const int64_t static_len = has_static_past ? past.get_partial_shape()[2].get_length() : key_ps[2].get_length();
    if (has_static_past && key_ps.rank().is_static() && key_ps.size() == 4 && key_ps[2].is_static()) {
        OPENVINO_ASSERT(key_ps[2].get_length() <= static_len,
                        "MultiHeadLatentAttention query sequence length (",
                        key_ps[2].get_length(),
                        ") exceeds fixed KV-cache capacity (",
                        static_len,
                        ")");
    }

    // Constant total == static_len makes base write_kvcache omit the dynamic Concat tail.
    const auto static_total = register_new_node(v0::Constant::create(ov::element::i64, ov::Shape{1}, {static_len}));
    const auto present = has_static_past ? write_kvcache(past, key, past_rows, static_total, single_batch) : key;

    // Split sdpa_kv from present_kv: zero rows >= total_rows[b] instead of slicing dynamically
    // so NaN/stale values in unwritten capacity or right-padded keys cannot reach SDPA.
    const auto zero_scalar = register_new_node(v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    const auto one_scalar = register_new_node(v0::Constant::create(ov::element::i64, ov::Shape{}, {1}));
    const auto len_scalar = register_new_node(v0::Constant::create(ov::element::i64, ov::Shape{}, {static_len}));
    const auto row_pos = register_new_node<v4::Range>(zero_scalar, len_scalar, one_scalar, ov::element::i64);
    const auto row_pos_4d = register_new_node<v1::Reshape>(
        row_pos,
        register_new_node(v0::Constant::create<int64_t>(ov::element::i64, ov::Shape{4}, {1, 1, static_len, 1})),
        false);
    const auto total_rows_4d = register_new_node<v1::Reshape>(
        total_rows,
        register_new_node(v0::Constant::create(ov::element::i64, ov::Shape{4}, {-1, 1, 1, 1})),
        false);
    const auto valid_rows = register_new_node<v1::Less>(row_pos_4d, total_rows_4d);
    const auto sdpa_kv = register_new_node<v1::Select>(
        valid_rows,
        present,
        register_new_node(v0::Constant::create(present.get_element_type(), ov::Shape{}, {0})));

    return {present, sdpa_kv};
}

}  // namespace ov::npuw
