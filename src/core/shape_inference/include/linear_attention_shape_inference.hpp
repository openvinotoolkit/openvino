// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <limits>
#include <utility>

#include "openvino/op/linear_attention.hpp"
#include "utils.hpp"

namespace ov::op::internal {

template <class T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const LinearAttention* op, const std::vector<T>& input_shapes) {
    using TDim = typename TRShape::value_type;
    using Inputs = LinearAttentionInputs;
    NODE_VALIDATION_CHECK(op, input_shapes.size() == 6);

    const auto& q_ps = input_shapes[static_cast<size_t>(Inputs::QUERY)];
    const auto& k_ps = input_shapes[static_cast<size_t>(Inputs::KEY)];
    const auto& v_ps = input_shapes[static_cast<size_t>(Inputs::VALUE)];
    const auto& past_ps = input_shapes[static_cast<size_t>(Inputs::PAST_STATE)];
    const auto& decay_ps = input_shapes[static_cast<size_t>(Inputs::DECAY)];
    const auto& beta_ps = input_shapes[static_cast<size_t>(Inputs::BETA)];

    const auto q_heads = op->get_q_num_heads();
    const auto kv_heads = op->get_kv_num_heads();

    // Splits a static packed hidden size into heads; the head size must be positive.
    const auto head_size = [&](const TDim& hidden, int64_t heads, const char* name) {
        if (hidden.is_dynamic()) {
            return TDim();
        }
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               hidden.get_length() > 0 && hidden.get_length() % heads == 0,
                               "`",
                               name,
                               "` hidden size (",
                               hidden,
                               ") must be a positive multiple of ",
                               heads);
        return TDim(hidden.get_length() / heads);
    };

    TDim batch, seq_len, dk, dv;
    for (const auto& [ps, name] : {std::pair{&q_ps, "query"}, std::pair{&k_ps, "key"}, std::pair{&v_ps, "value"}}) {
        NODE_SHAPE_INFER_CHECK(op, input_shapes, ps->rank().compatible(3), "`", name, "` must be rank 3");
        if (ps->rank().is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   TDim::merge(batch, batch, (*ps)[0]) && TDim::merge(seq_len, seq_len, (*ps)[1]),
                                   "`",
                                   name,
                                   "` batch and sequence dimensions must match `query`; got ",
                                   *ps);
        }
    }
    if (q_ps.rank().is_static()) {
        dk = head_size(q_ps[2], q_heads, "query");
    }
    if (v_ps.rank().is_static()) {
        dv = head_size(v_ps[2], kv_heads, "value");
    }
    // Merged before the dk-dependent key and decay checks: dk may come from past_state alone.
    if (op->has_past_state()) {
        NODE_SHAPE_INFER_CHECK(op, input_shapes, past_ps.rank().compatible(4), "`past_state` must be rank 4");
        if (past_ps.rank().is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   TDim::merge(batch, batch, past_ps[0]) && past_ps[1].compatible(kv_heads) &&
                                       TDim::merge(dk, dk, past_ps[2]) && TDim::merge(dv, dv, past_ps[3]),
                                   "`past_state` shape ",
                                   past_ps,
                                   " must be [batch, kv_num_heads, dk, dv]");
            // With dynamic query/value hidden sizes the head sizes come from past_state alone.
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   dk.get_max_length() != 0 && dv.get_max_length() != 0,
                                   "`past_state` head sizes must be positive, got ",
                                   past_ps);
        }
    }

    if (k_ps.rank().is_static() && k_ps[2].is_static() && dk.is_static()) {
        const auto k_hidden = k_ps[2].get_length();
        const auto k_heads = k_hidden / dk.get_length();
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               k_hidden > 0 && k_hidden % dk.get_length() == 0 && kv_heads % k_heads == 0,
                               "`key` hidden size (",
                               k_hidden,
                               ") must hold a number of key heads dividing kv_num_heads (",
                               kv_heads,
                               ") with head size ",
                               dk);
    }

    // A dynamic allowed size is compatible with anything, so the per-key-dimension decay is checked once dk is known.
    const auto check_gate = [&](const TRShape& ps, const char* name, const TDim& per_dim, const TDim& per_head) {
        NODE_SHAPE_INFER_CHECK(op, input_shapes, ps.rank().compatible(3), "`", name, "` must be rank 3");
        if (ps.rank().is_dynamic()) {
            return;
        }
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               TDim::merge(batch, batch, ps[0]) && TDim::merge(seq_len, seq_len, ps[1]),
                               "`",
                               name,
                               "` batch and sequence dimensions must match `query`; got ",
                               ps);
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               ps[2].compatible(per_dim) || ps[2].compatible(per_head),
                               "`",
                               name,
                               "` last dimension must be ",
                               per_dim,
                               " or ",
                               per_head,
                               "; got ",
                               ps[2]);
    };
    if (op->has_decay()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               dk.is_dynamic() || kv_heads <= std::numeric_limits<int64_t>::max() / dk.get_length(),
                               "kv_num_heads * dk must fit in int64");
        check_gate(decay_ps, "decay", dk.is_static() ? TDim(kv_heads * dk.get_length()) : TDim(), TDim(kv_heads));
    }
    if (op->has_beta()) {
        check_gate(beta_ps, "beta", TDim(kv_heads), TDim(1));
    }

    const auto out_heads = std::max(q_heads, kv_heads);
    TDim out_hidden;
    if (dv.is_static()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               out_heads <= std::numeric_limits<int64_t>::max() / dv.get_length(),
                               "Output hidden size must fit in int64");
        out_hidden = TDim(out_heads * dv.get_length());
    }
    return {TRShape{batch, seq_len, out_hidden}, TRShape{batch, TDim(kv_heads), dk, dv}};
}
}  // namespace ov::op::internal
