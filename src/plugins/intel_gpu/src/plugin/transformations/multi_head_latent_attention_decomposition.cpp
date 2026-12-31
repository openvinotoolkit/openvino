// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "multi_head_latent_attention_decomposition.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "intel_gpu/op/sdpa.hpp"
#include "intel_gpu/op/stateless_kv.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_gpu {
namespace {
using Input = ov::op::internal::MultiHeadLatentAttentionInputs;
namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;

std::optional<int64_t> scalar(const ov::Output<ov::Node>& value) {
    const auto c = ov::util::get_constant_from_source(value);
    if (!c || ov::shape_size(c->get_shape()) != 1 || c->get_element_type() == ov::element::u64) {
        return std::nullopt;
    }
    return c->cast_vector<int64_t>().front();
}

bool fits_cache(const ov::Output<ov::Node>& total, const ov::Output<ov::Node>& past) {
    const auto min_capacity = past.get_partial_shape()[2].get_min_length();
    const auto is_capacity_bound = [&](const ov::Output<ov::Node>& bound) {
        if (const auto n = scalar(bound)) {
            return *n <= min_capacity;
        }
        // A runtime cap from the same cache remains valid even when L is dynamic.
        const auto* gather = ov::as_type<const ov::op::util::GatherBase>(bound.get_node());
        if (gather == nullptr || gather->get_batch_dims() != 0 || scalar(gather->input_value(1)) != 2 || scalar(gather->input_value(2)) != 0) {
            return false;
        }
        const auto* shape = gather->get_input_node_ptr(0);
        return (ov::is_type<v0::ShapeOf>(shape) || ov::is_type<ov::op::v3::ShapeOf>(shape)) && shape->input_value(0) == past;
    };
    if (const auto* min = ov::as_type<const v1::Minimum>(total.get_node())) {
        return is_capacity_bound(min->input_value(0)) || is_capacity_bound(min->input_value(1));
    }
    if (const auto* clamp = ov::as_type<const v0::Clamp>(total.get_node()); clamp && total.get_element_type() == ov::element::i32) {
        return std::floor(clamp->get_max()) <= std::min<int64_t>(min_capacity, std::numeric_limits<int32_t>::max());
    }
    return is_capacity_bound(total);
}

bool can_use_lower_right(const std::shared_ptr<ov::Node>& mla, bool single_batch) {
    if (!mla || !single_batch) {
        return false;
    }
    const auto& query = mla->get_input_partial_shape(static_cast<size_t>(Input::QUERY));
    if (query[1].is_dynamic()) {
        return false;
    }
    const auto seq = query[1].get_length();
    if (seq <= 0) {
        return false;
    }
    if (seq == 1) {
        return true;
    }
    // On a right-padded first prompt the final queries still attend to the whole valid prefix;
    // lower-right causality is equivalent to the ORT mask only when the prefix is at least S.
    const auto total = mla->input_value(static_cast<size_t>(Input::TOTAL_SEQUENCE_LENGTH));
    if (const auto n = scalar(total); n && *n > seq) {
        return true;
    }
    if (const auto* clamp = ov::as_type<const v0::Clamp>(total.get_node()); clamp && total.get_element_type() == ov::element::i32) {
        if (seq < std::numeric_limits<int32_t>::max() && clamp->get_min() > seq) {
            return true;
        }
    }
    const auto last_row = scalar(mla->input_value(static_cast<size_t>(Input::SEQLENS_K)));
    return last_row && *last_row >= seq - 1;
}
}  // namespace

MultiHeadLatentAttentionDecomposition::KVCacheOutputs MultiHeadLatentAttentionDecomposition::construct_kvcache(const ov::Output<ov::Node>& past,
                                                                                                               const ov::Output<ov::Node>& key,
                                                                                                               const ov::Output<ov::Node>& past_rows,
                                                                                                               const ov::Output<ov::Node>& total,
                                                                                                               const ov::Output<ov::Node>& total_rows,
                                                                                                               bool single_batch) {
    const auto mla = get_matcher()->get_match_root();
    if (m_enable_sdpa_optimization && past.get_node() && can_use_lower_right(mla, single_batch) &&
        (past.get_element_type() == ov::element::f16 || past.get_element_type() == ov::element::f32)) {
        const auto& ps = past.get_partial_shape();
        const auto consumers = mla->output(1).get_target_inputs();
        if (ps.rank() == 4 && ps[0] == 1 && ps[1] == 1 && consumers.size() == 1 && ov::is_type<v0::Result>(consumers.begin()->get_node())) {
            const auto one = register_new_node(v0::Constant::create(ov::element::i64, {1}, {1}));
            auto valid = register_new_node<v1::Reshape>(total_rows, one, false);
            const auto raw_total = mla->input_value(static_cast<size_t>(Input::TOTAL_SEQUENCE_LENGTH));
            const auto& raw_total_ps = raw_total.get_partial_shape();
            const auto& raw_total_dt = raw_total.get_element_type();
            const auto total_seq_len = (raw_total_dt.is_integral_number() && raw_total_dt != ov::element::u64 && raw_total_ps.is_static() &&
                                        ov::shape_size(raw_total_ps.to_shape()) == 1)
                                           ? raw_total
                                           : total;
            const bool fixed_capacity = fits_cache(raw_total, past) && ps[2].is_static() && ps[2].get_length() > 0;
            // Keep physical present_kv sized to max(L, total) while SDPA attends only to total_rows.
            auto kv = register_new_node<op::StatelessKV>(past,
                                                         key,
                                                         valid,
                                                         2,
                                                         true,
                                                         total_seq_len,
                                                         -1,
                                                         false,
                                                         true,
                                                         fixed_capacity ? op::StatelessKV::GrowthBehavior::FIXED : op::StatelessKV::GrowthBehavior::ONNX);
            return {kv->output(0), kv->output(1)};
        }
    }
    return ov::pass::MultiHeadLatentAttentionDecomposition::construct_kvcache(past, key, past_rows, total, total_rows, single_batch);
}

ov::Output<ov::Node> MultiHeadLatentAttentionDecomposition::make_attention_mask(const ov::Output<ov::Node>& key_pos,
                                                                                const ov::Output<ov::Node>& seq_len,
                                                                                const ov::Output<ov::Node>& past_rows,
                                                                                const ov::Output<ov::Node>& total_rows,
                                                                                const ov::element::Type& type,
                                                                                bool single_batch) {
    if (m_enable_sdpa_optimization && can_use_lower_right(get_matcher()->get_match_root(), single_batch)) {
        return {};
    }
    return ov::pass::MultiHeadLatentAttentionDecomposition::make_attention_mask(key_pos, seq_len, past_rows, total_rows, type, single_batch);
}

ov::Output<ov::Node> MultiHeadLatentAttentionDecomposition::create_sdpa(const ov::OutputVector& inputs, bool causal) {
    if (!m_enable_sdpa_optimization) {
        OPENVINO_ASSERT(!causal, "Explicit MLA SDPA fallback requires an explicit attention mask");
        const auto orig_type = inputs.at(0).get_element_type();
        // Accumulate explicit MatMul/Softmax attention scores in f32 for f16/bf16 to avoid score overflow.
        const bool widen_to_f32 = orig_type == ov::element::f16 || orig_type == ov::element::bf16;
        ov::OutputVector sdpa_inputs = inputs;
        if (widen_to_f32) {
            for (auto& in : sdpa_inputs) {
                in = register_new_node(ov::op::util::make_try_fold<v0::Convert>(in, ov::element::f32));
            }
        }
        const auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(sdpa_inputs, false);
        ov::pass::ScaledDotProductAttentionDecomposition sdpa_decomp;
        const auto decomposed = sdpa_decomp.decompose(sdpa);
        for (const auto& new_node : sdpa_decomp.get_new_nodes()) {
            register_new_node(new_node);
        }
        return widen_to_f32 ? register_new_node<v0::Convert>(decomposed, orig_type)->output(0) : decomposed->output(0);
    }
    if (!causal) {
        return ov::pass::MultiHeadLatentAttentionDecomposition::create_sdpa(inputs, false);
    }
    const auto order = op::SDPA::default_order(4);
    return register_new_node<op::SDPA>(inputs, true, order, order, order, order, ov::element::dynamic, op::SDPA::CausalMaskAlignment::LOWER_RIGHT);
}
}  // namespace ov::intel_gpu
