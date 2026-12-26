// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <utility>

#include "openvino/op/linear_attention.hpp"
#include "utils.hpp"

namespace ov::op::v17 {

// input_shapes holds the connected inputs; absent ones (not connected or a Constant of Shape{0}) are not read.
template <class T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const LinearAttention* op, const std::vector<T>& input_shapes) {
    using TDim = typename TRShape::value_type;
    using Inputs = LinearAttention::Inputs;
    NODE_VALIDATION_CHECK(op, input_shapes.size() >= 3 && input_shapes.size() <= 6);

    // [B, T, H, D] inputs share B and T; a positive head size is merged into `head_size`.
    TDim batch, seq_len, dk, dv, hq, hk, hv;
    const auto check_qkv = [&](Inputs input, const char* name, TDim& heads, TDim& head_size) {
        const auto& ps = input_shapes[static_cast<size_t>(input)];
        NODE_SHAPE_INFER_CHECK(op, input_shapes, ps.rank().compatible(4), "`", name, "` must be rank 4");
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
        heads = ps[2];
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               TDim::merge(head_size, head_size, ps[3]),
                               "`",
                               name,
                               "` head size ",
                               ps[3],
                               " does not match ",
                               head_size);
    };
    check_qkv(Inputs::QUERY, "query", hq, dk);
    check_qkv(Inputs::KEY, "key", hk, dk);
    check_qkv(Inputs::VALUE, "value", hv, dv);

    if (const auto pos = static_cast<size_t>(Inputs::PAST_STATE);
        op->is_present(Inputs::PAST_STATE) && pos < input_shapes.size()) {
        const auto& ps = input_shapes[pos];
        NODE_SHAPE_INFER_CHECK(op, input_shapes, ps.rank().compatible(4), "`past_state` must be rank 4");
        if (ps.rank().is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   TDim::merge(batch, batch, ps[0]) && TDim::merge(hv, hv, ps[1]) &&
                                       TDim::merge(dk, dk, ps[2]) && TDim::merge(dv, dv, ps[3]),
                                   "`past_state` shape ",
                                   ps,
                                   " must be [batch, value heads, dk, dv]");
        }
    }

    // Per-head [B, T, Hv] or per-element [B, T, Hv, last] gates; `last` is dk for decay, beta has no rank-4 form.
    const auto check_gate = [&](Inputs input, const char* name, bool allow_shared_head, const TDim* last) {
        const auto pos = static_cast<size_t>(input);
        NODE_VALIDATION_CHECK(op, pos < input_shapes.size(), "`", name, "` is required by the update rule");
        const auto& ps = input_shapes[pos];
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               ps.rank().compatible(3) || (last && ps.rank().compatible(4)),
                               "`",
                               name,
                               last ? "` must be rank 3 or 4" : "` must be rank 3");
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
        // beta may hold one rate shared by all heads, so a head dimension that can be 1 is not merged into Hv.
        const bool maybe_shared = allow_shared_head && ps[2].compatible(TDim(1));
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               maybe_shared || TDim::merge(hv, hv, ps[2]),
                               "`",
                               name,
                               "` head dimension ",
                               ps[2],
                               " must match the value heads ",
                               hv,
                               allow_shared_head ? " or be 1" : "");
        if (ps.size() == 4) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   ps[3].compatible(*last),
                                   "`",
                                   name,
                                   "` last dimension ",
                                   ps[3],
                                   " must match dk ",
                                   *last);
        }
    };
    if (op->uses_decay()) {
        check_gate(Inputs::DECAY, "decay", false, &dk);
    }
    if (op->uses_beta()) {
        check_gate(Inputs::BETA, "beta", true, nullptr);
    }

    for (const auto& [dim, name] : {std::pair{&dk, "dk"}, std::pair{&dv, "dv"}}) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               dim->get_max_length() != 0,
                               "Head size ",
                               name,
                               " must be positive; got ",
                               *dim);
    }

    // Key heads are shared by adjacent value heads; query and value heads are shared in adjacent groups.
    const auto divides = [](const TDim& small, const TDim& big) {
        return small.is_dynamic() || big.is_dynamic() ||
               (small.get_length() > 0 && big.get_length() % small.get_length() == 0);
    };
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           divides(hk, hv),
                           "Value heads (",
                           hv,
                           ") must be a positive multiple of key heads (",
                           hk,
                           ")");
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           divides(hq, hv) || divides(hv, hq),
                           "Query heads (",
                           hq,
                           ") and value heads (",
                           hv,
                           ") must divide one another");
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           hq.get_max_length() != 0 && hk.get_max_length() != 0 && hv.get_max_length() != 0,
                           "Head counts must be positive");

    TDim out_heads;
    if (hq.is_static() && hv.is_static()) {
        out_heads = TDim(std::max(hq.get_length(), hv.get_length()));
    }
    return {TRShape{batch, seq_len, out_heads, dv}, TRShape{batch, hv, dk, dv}, TRShape{batch, seq_len, hv, dk, dv}};
}
}  // namespace ov::op::v17
