// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/multi_head_latent_attention_decomposition.hpp"

#include <cmath>
#include <limits>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

using ov::pass::pattern::Matcher;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v4 = ov::op::v4;
namespace v8 = ov::op::v8;
namespace v13 = ov::op::v13;
namespace v15 = ov::op::v15;
using MLAInputs = ov::op::internal::MultiHeadLatentAttentionInputs;

namespace {
namespace mla {
std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

std::shared_ptr<v0::Constant> i64_scalar(int64_t value) {
    return v0::Constant::create(ov::element::i64, ov::Shape{}, {value});
}
}  // namespace mla
}  // namespace

ov::pass::MultiHeadLatentAttentionDecomposition::MultiHeadLatentAttentionDecomposition() {
    MATCHER_SCOPE(MultiHeadLatentAttentionDecomposition);
    auto pattern_node = ov::pass::pattern::wrap_type<ov::op::internal::MultiHeadLatentAttention>();

    matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto node = ov::as_type_ptr<ov::op::internal::MultiHeadLatentAttention>(
            m.get_pattern_value_map().at(pattern_node).get_node_shared_ptr());
        OPENVINO_ASSERT(node, "MultiHeadLatentAttentionDecomposition: matched node is expected to be MLA");
        // Constants and Converts need a concrete activation type; defer until shape/type inference resolves it.
        if (transformation_callback(node) || node->get_output_element_type(0).is_dynamic()) {
            return false;
        }
        auto outputs = decompose(node);
        ov::copy_runtime_info(node, get_new_nodes());
        for (size_t i = 0; i < outputs.size(); ++i) {
            outputs[i].get_node_shared_ptr()->set_friendly_name(
                i == 0 ? node->get_friendly_name() : node->get_friendly_name() + "." + std::to_string(i));
        }
        ov::replace_node(node, outputs);
        return true;
    };

    auto m = std::make_shared<Matcher>(pattern_node, matcher_name);
    register_matcher(m, callback);
}

ov::OutputVector ov::pass::MultiHeadLatentAttentionDecomposition::decompose(
    const std::shared_ptr<ov::op::internal::MultiHeadLatentAttention>& node) {
    const auto input = [&](MLAInputs idx) {
        return node->input_value(static_cast<size_t>(idx));
    };
    const auto num_heads = node->get_num_heads();
    const auto v_offset = node->get_v_offset();
    const auto v_head_size = node->get_v_head_size();

    const auto query = input(MLAInputs::QUERY);
    const auto key = input(MLAInputs::KEY);
    // The merged data type: the query type alone may stay dynamic when key/past resolve it.
    const auto q_type = node->get_output_element_type(0);
    const auto& q_ps = query.get_partial_shape();
    const bool single_batch = q_ps.rank().is_static() && q_ps[0].is_static() && q_ps[0].get_length() == 1;

    const auto zero = register_new_node(mla::i64_const({0}));
    const auto one = register_new_node(mla::i64_const({1}));

    // ORT row bookkeeping: total_rows = seqlens_k + 1; a first prompt (S == total) starts at row 0 even when
    // right-padded, otherwise the S new rows are the last ones: past_rows = total_rows - S.
    const auto seq_len = sequence_length(query, 1, /*scalar=*/false);
    const auto total_cvt = std::make_shared<v0::Convert>(input(MLAInputs::TOTAL_SEQUENCE_LENGTH), ov::element::i64);
    const auto total_op = std::make_shared<v1::Reshape>(total_cvt, one, false);
    ov::Output<ov::Node> total;
    if (const auto folded = ov::util::get_constant_from_source(total_op)) {
        total = register_new_node(folded);
    } else {
        register_new_node(total_cvt);
        total = register_new_node(total_op);
    }
    const auto seqlens_cvt = std::make_shared<v0::Convert>(input(MLAInputs::SEQLENS_K), ov::element::i64);
    const auto reported_op = std::make_shared<v1::Add>(seqlens_cvt, one);
    ov::Output<ov::Node> reported_rows;
    if (const auto folded = ov::util::get_constant_from_source(reported_op)) {
        reported_rows = register_new_node(folded);
    } else {
        register_new_node(seqlens_cvt);
        reported_rows = register_new_node(reported_op);
    }
    const auto first_prompt = register_new_node(ov::op::util::make_try_fold<v1::Equal>(seq_len, total));
    const auto past_sub = std::make_shared<v1::Subtract>(reported_rows, seq_len);
    const auto past_sel = std::make_shared<v1::Select>(first_prompt, zero, past_sub);
    ov::Output<ov::Node> past_rows;
    if (const auto folded = ov::util::get_constant_from_source(past_sel)) {
        past_rows = register_new_node(folded);
    } else {
        register_new_node(past_sub);
        past_rows = register_new_node(past_sel);
    }

    // [B, S, D] -> [B, 1, S, D]: one latent row per token, shared by every head.
    const auto key_4d = register_new_node<v0::Unsqueeze>(key, one);
    const auto past = input(MLAInputs::PAST_KV);
    const auto& past_ps = past.get_partial_shape();
    const bool empty_past =
        !node->has_past() || (past_ps.rank().is_static() && past_ps[2].is_static() && past_ps[2].get_length() == 0);
    // On a first prompt, ORT accepts indices into a preallocated past but only writes and attends to the new S rows.
    ov::Output<ov::Node> total_rows = reported_rows;
    const auto fixed_total = ov::util::get_constant_from_source(input(MLAInputs::TOTAL_SEQUENCE_LENGTH));
    if (!empty_past && !(fixed_total && past_ps.rank().is_static() &&
                         past_ps[2].get_interval().get_max_val() <= fixed_total->cast_vector<int64_t>().front())) {
        const auto min_rows = std::make_shared<v1::Minimum>(reported_rows, total);
        const auto sel_rows = std::make_shared<v1::Select>(first_prompt, min_rows, reported_rows);
        if (const auto folded = ov::util::get_constant_from_source(sel_rows)) {
            total_rows = register_new_node(folded);
        } else {
            register_new_node(min_rows);
            total_rows = register_new_node(sel_rows);
        }
    }
    const auto kv = construct_kvcache(empty_past ? ov::Output<ov::Node>() : past,
                                      key_4d,
                                      past_rows,
                                      total,
                                      total_rows,
                                      single_batch);
    const auto& cache = kv.sdpa_kv;
    const auto kv_len = sequence_length(cache, 2, /*scalar=*/true);
    const auto key_pos = register_new_node<v4::Range>(register_new_node(mla::i64_scalar(0)),
                                                      kv_len,
                                                      register_new_node(mla::i64_scalar(1)),
                                                      ov::element::i64);
    const auto& cache_ps = cache.get_partial_shape();
    ov::Output<ov::Node> value = cache;
    if (v_offset != 0 || cache_ps.rank().is_dynamic() || cache_ps[3] != v_head_size) {
        value = register_new_node<v8::Slice>(cache,
                                             register_new_node(mla::i64_const({v_offset})),
                                             register_new_node(mla::i64_const({v_offset + v_head_size})),
                                             one,
                                             register_new_node(mla::i64_const({3})));
    }
    const auto mask = make_attention_mask(key_pos, seq_len, past_rows, total_rows, q_type, single_batch);

    // [B, S, N * D] -> [B, N, S, D]
    const auto perm = register_new_node(mla::i64_const({0, 2, 1, 3}));
    const auto q_4d = register_new_node<v1::Transpose>(
        register_new_node<v1::Reshape>(query, mla::i64_const({0, 0, num_heads, -1}), true),
        perm);
    const auto attn = make_sdpa(q_4d, cache, value, mask, node->get_scale());
    // [B, N, S, Dv] -> [B, S, N * Dv]
    const auto output = register_new_node<v1::Reshape>(register_new_node<v1::Transpose>(attn, perm),
                                                       mla::i64_const({0, 0, num_heads * v_head_size}),
                                                       true);
    return {output, kv.present_kv};
}

ov::Output<ov::Node> ov::pass::MultiHeadLatentAttentionDecomposition::sequence_length(
    const ov::Output<ov::Node>& tensor,
    int64_t axis,
    bool scalar) {
    const auto constant = [&](int64_t n) {
        return register_new_node(scalar ? mla::i64_scalar(n) : mla::i64_const({n}));
    };
    const auto& ps = tensor.get_partial_shape();
    if (ps.rank().is_static() && ps[axis].is_static()) {
        return constant(ps[axis].get_length());
    }
    return register_new_node<v8::Gather>(register_new_node<v3::ShapeOf>(tensor),
                                         constant(axis),
                                         register_new_node(mla::i64_scalar(0)));
}

ov::Output<ov::Node> ov::pass::MultiHeadLatentAttentionDecomposition::write_kvcache(
    const ov::Output<ov::Node>& past,
    const ov::Output<ov::Node>& key,
    const ov::Output<ov::Node>& past_rows,
    const ov::Output<ov::Node>& total,
    bool single_batch) {
    const auto zero = register_new_node(mla::i64_const({0}));
    const auto two = register_new_node(mla::i64_const({2}));

    // present rows = max(total, L): unchanged for a preallocated buffer, + S for a growing cache.
    ov::Output<ov::Node> buffer = past;
    const auto& past_ps = past.get_partial_shape();
    const auto total_const = ov::util::get_constant_from_source(total);
    const bool fits = total_const && past_ps.rank().is_static() &&
                      total_const->cast_vector<int64_t>().at(0) <= past_ps[2].get_min_length();
    if (!fits) {
        // Zero tail of max(total, L) - L rows (empty for a preallocated buffer). total is not a constant here, so the
        // buffer cannot be proven large enough; when past is a graph input the Concat copies it into the output.
        // Concat rather than Pad: Pad copied the whole cache even for a zero-row pad, Concat leaves plugins free to
        // place its inputs in the output in place.
        const auto past_shape = register_new_node<v3::ShapeOf>(past);
        const auto past_len = register_new_node<v8::Gather>(past_shape, two, zero);
        const auto extra = register_new_node<v1::Subtract>(register_new_node<v1::Maximum>(total, past_len), past_len);
        const auto tail_shape = register_new_node<v0::Concat>(
            ov::OutputVector{register_new_node<v8::Gather>(past_shape, register_new_node(mla::i64_const({0, 1})), zero),
                             extra,
                             register_new_node<v8::Gather>(past_shape, register_new_node(mla::i64_const({3})), zero)},
            0);
        const auto tail = register_new_node<v3::Broadcast>(
            register_new_node(v0::Constant::create(past.get_element_type(), ov::Shape{}, {0})),
            tail_shape);
        buffer = register_new_node<v0::Concat>(ov::OutputVector{past, tail}, 2);
    }

    const auto seq_len = sequence_length(key, 2, /*scalar=*/true);
    const auto steps = register_new_node<v4::Range>(register_new_node(mla::i64_scalar(0)),
                                                    seq_len,
                                                    register_new_node(mla::i64_scalar(1)),
                                                    ov::element::i64);  // [S]
    if (single_batch) {
        // Rows [past_rows, past_rows + S) along axis 2: the DMA-friendly in-place write plugins expect.
        const auto rows = register_new_node<v1::Add>(steps, past_rows);
        return register_new_node<v3::ScatterUpdate>(buffer, rows, key, two);
    }

    // Per-batch rows: indices [B, S, 3] = (b, 0, past_rows[b] + s), updates [B, S, D].
    const auto batch = sequence_length(key, 0, /*scalar=*/true);
    const auto rows =
        register_new_node<v1::Add>(register_new_node<v0::Unsqueeze>(past_rows, register_new_node(mla::i64_const({1}))),
                                   steps);  // [B, S]
    const auto rows_shape = register_new_node<v3::ShapeOf>(rows);
    const auto batch_idx = register_new_node<v3::Broadcast>(
        register_new_node<v0::Unsqueeze>(register_new_node<v4::Range>(register_new_node(mla::i64_scalar(0)),
                                                                      batch,
                                                                      register_new_node(mla::i64_scalar(1)),
                                                                      ov::element::i64),
                                         register_new_node(mla::i64_const({1}))),
        rows_shape);
    const auto head_idx = register_new_node<v3::Broadcast>(register_new_node(mla::i64_scalar(0)), rows_shape);
    const auto last = register_new_node(mla::i64_const({-1}));
    const auto indices =
        register_new_node<v0::Concat>(ov::OutputVector{register_new_node<v0::Unsqueeze>(batch_idx, last),
                                                       register_new_node<v0::Unsqueeze>(head_idx, last),
                                                       register_new_node<v0::Unsqueeze>(rows, last)},
                                      -1);
    const auto updates = register_new_node<v15::Squeeze>(key, register_new_node(mla::i64_const({1})));
    return register_new_node<v15::ScatterNDUpdate>(buffer, indices, updates);
}

ov::pass::MultiHeadLatentAttentionDecomposition::KVCacheOutputs
ov::pass::MultiHeadLatentAttentionDecomposition::construct_kvcache(const ov::Output<ov::Node>& past,
                                                                   const ov::Output<ov::Node>& key,
                                                                   const ov::Output<ov::Node>& past_rows,
                                                                   const ov::Output<ov::Node>& total,
                                                                   const ov::Output<ov::Node>& total_rows,
                                                                   bool single_batch) {
    const auto zero = register_new_node(mla::i64_const({0}));
    const auto one = register_new_node(mla::i64_const({1}));
    const auto two = register_new_node(mla::i64_const({2}));

    const auto present = past.get_node() ? write_kvcache(past, key, past_rows, total, single_batch) : key;
    // The total sizes the output allocation, not the attention: a preallocated buffer may be mostly empty.
    ov::Output<ov::Node> cache = present;
    if (past.get_node() || single_batch) {
        ov::Output<ov::Node> end = total_rows;
        if (!single_batch) {
            // Include zero as the identity when the batch is empty.
            const auto lengths = std::make_shared<v0::Concat>(ov::OutputVector{total_rows, zero}, 0);
            const auto max_len = std::make_shared<v1::ReduceMax>(lengths, zero, true);
            if (const auto folded = ov::util::get_constant_from_source(max_len)) {
                end = register_new_node(folded);
            } else {
                register_new_node(lengths);
                end = register_new_node(max_len);
            }
        }
        cache = register_new_node<v8::Slice>(present, zero, end, one, two);
    }
    if (!single_batch) {
        // Rows at or beyond a batch entry's total_rows are unwritten capacity: zero them so a NaN there cannot reach
        // the attention through the masked (not skipped) scores. present_kv keeps its own copy untouched.
        const auto rows = sequence_length(cache, 2, /*scalar=*/true);
        const auto row_pos = register_new_node<v4::Range>(register_new_node(mla::i64_scalar(0)),
                                                          rows,
                                                          register_new_node(mla::i64_scalar(1)),
                                                          ov::element::i64);
        const auto valid_rows = register_new_node<v1::Less>(
            register_new_node<v1::Reshape>(row_pos, mla::i64_const({1, 1, -1, 1}), false),
            register_new_node<v1::Reshape>(total_rows, mla::i64_const({-1, 1, 1, 1}), false));
        cache = register_new_node<v1::Select>(
            valid_rows,
            cache,
            register_new_node(v0::Constant::create(cache.get_element_type(), ov::Shape{}, {0})));
    }
    return {present, cache};
}

ov::Output<ov::Node> ov::pass::MultiHeadLatentAttentionDecomposition::make_attention_mask(
    const ov::Output<ov::Node>& key_pos,
    const ov::Output<ov::Node>& seq_len,
    const ov::Output<ov::Node>& past_rows,
    const ov::Output<ov::Node>& total_rows,
    const ov::element::Type& type,
    bool single_batch) {
    const auto one = register_new_node(mla::i64_const({1}));
    // -inf so a masked key is excluded outright (a finite fill can lose to large f16 logits). Valid seqlens_k >= 0
    // leave every row at least one key.
    const auto squeeze_axis = mla::i64_const({0});
    const auto seq_len_squeeze = std::make_shared<v15::Squeeze>(seq_len, squeeze_axis);
    ov::Output<ov::Node> seq_len_scalar;
    if (const auto folded = ov::util::get_constant_from_source(seq_len_squeeze)) {
        seq_len_scalar = register_new_node(folded);
    } else {
        register_new_node(squeeze_axis);
        seq_len_scalar = register_new_node(seq_len_squeeze);
    }
    const auto query_pos =
        register_new_node<v0::Unsqueeze>(register_new_node<v4::Range>(register_new_node(mla::i64_scalar(0)),
                                                                      seq_len_scalar,
                                                                      register_new_node(mla::i64_scalar(1)),
                                                                      ov::element::i64),
                                         one);  // [S, 1]
    const auto per_batch = [&](const ov::Output<ov::Node>& lengths) -> ov::Output<ov::Node> {
        return single_batch ? lengths
                            : register_new_node<v1::Reshape>(lengths, mla::i64_const({-1, 1, 1, 1}), false)->output(0);
    };
    const auto limit = register_new_node<v1::Minimum>(
        register_new_node<v1::Add>(register_new_node<v1::Add>(query_pos, per_batch(past_rows)), one),
        per_batch(total_rows));
    ov::Output<ov::Node> masked = register_new_node<v1::GreaterEqual>(key_pos, limit);
    if (single_batch) {
        masked = register_new_node<v0::Unsqueeze>(masked, mla::i64_const({0, 1}));
    }
    return register_new_node<v1::Select>(
        masked,
        // Constant::create range-checks narrow types, so -inf is converted from f32 and folded here.
        register_new_node(ov::op::util::make_try_fold<v0::Convert>(
            v0::Constant::create(ov::element::f32, ov::Shape{}, {-std::numeric_limits<float>::infinity()}),
            type)),
        register_new_node(v0::Constant::create(type, ov::Shape{}, {0})));
}

ov::Output<ov::Node> ov::pass::MultiHeadLatentAttentionDecomposition::make_sdpa(const ov::Output<ov::Node>& query,
                                                                                const ov::Output<ov::Node>& key,
                                                                                const ov::Output<ov::Node>& value,
                                                                                const ov::Output<ov::Node>& mask,
                                                                                float scale) {
    const auto q_type = mask.get_node() ? mask.get_element_type()
                                        : (query.get_element_type().is_dynamic() ? key : query).get_element_type();
    // A scale that does not survive the narrow type (overflow, or flush to zero) is applied in f32 instead.
    const auto narrow_ok = [&](float rounded, float min_normal) {
        return std::isfinite(rounded) && std::abs(rounded) >= min_normal;
    };
    const bool wide = (q_type == ov::element::f16 &&
                       !narrow_ok(static_cast<float>(ov::float16(scale)), std::numeric_limits<ov::float16>::min())) ||
                      (q_type == ov::element::bf16 &&
                       !narrow_ok(static_cast<float>(ov::bfloat16(scale)), std::numeric_limits<float>::min()));
    const auto widen = [&](const ov::Output<ov::Node>& x) -> ov::Output<ov::Node> {
        return wide ? register_new_node<v0::Convert>(x, ov::element::f32)->output(0) : x;
    };
    // Converted from f32: Constant::create range-checks narrow types and would reject a scale that rounds to the
    // maximum.
    const auto scale_f32 = v0::Constant::create(ov::element::f32, ov::Shape{}, {scale});
    const auto scale_node = wide ? register_new_node(scale_f32)
                                 : register_new_node(ov::op::util::make_try_fold<v0::Convert>(scale_f32, q_type));
    const bool causal = !mask.get_node();
    const auto sdpa_mask =
        causal ? register_new_node(v0::Constant::create(scale_node->get_element_type(), {}, {0}))->output(0)
               : widen(mask);
    const auto attn = create_sdpa({widen(query), widen(key), widen(value), sdpa_mask, scale_node}, causal);
    return wide ? register_new_node<v0::Convert>(attn, q_type)->output(0) : attn;
}

ov::Output<ov::Node> ov::pass::MultiHeadLatentAttentionDecomposition::create_sdpa(const ov::OutputVector& inputs,
                                                                                  bool causal) {
    return register_new_node<v13::ScaledDotProductAttention>(inputs, causal);
}
