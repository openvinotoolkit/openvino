// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <utility>

#include "dimension_util.hpp"
#include "openvino/op/multi_head_latent_attention.hpp"
#include "utils.hpp"

namespace ov::op::internal {
using MlaInputs = MultiHeadLatentAttentionInputs;

template <class T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const MultiHeadLatentAttention* op,
                                 const std::vector<T>& input_shapes,
                                 const ITensorAccessor& ta = make_tensor_accessor()) {
    using TDim = typename TRShape::value_type;
    NODE_VALIDATION_CHECK(op, input_shapes.size() == 5);

    const auto& q_ps = input_shapes[static_cast<size_t>(MlaInputs::QUERY)];
    const auto& k_ps = input_shapes[static_cast<size_t>(MlaInputs::KEY)];
    const auto& past_ps = input_shapes[static_cast<size_t>(MlaInputs::PAST_KV)];
    const auto& seqlens_ps = input_shapes[static_cast<size_t>(MlaInputs::SEQLENS_K)];
    const auto& total_ps = input_shapes[static_cast<size_t>(MlaInputs::TOTAL_SEQUENCE_LENGTH)];

    const auto num_heads = op->get_num_heads();
    const auto v_head_size = op->get_v_head_size();
    const auto v_offset = op->get_v_offset();

    NODE_SHAPE_INFER_CHECK(op, input_shapes, q_ps.rank().compatible(3), "`query` must be rank 3; got ", q_ps.rank());
    NODE_SHAPE_INFER_CHECK(op, input_shapes, k_ps.rank().compatible(3), "`key` must be rank 3; got ", k_ps.rank());
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           seqlens_ps.rank().compatible(1),
                           "`seqlens_k` must be rank 1; got ",
                           seqlens_ps.rank());
    NODE_SHAPE_INFER_CHECK(
        op,
        input_shapes,
        total_ps.rank().compatible(0) || (total_ps.rank().compatible(1) && total_ps[0].compatible(1)),
        "`total_sequence_length` must be a scalar or hold one element; got shape ",
        total_ps);

    TDim batch, seq_len, head_size;
    if (q_ps.rank().is_static()) {
        batch = q_ps[0];
        seq_len = q_ps[1];
        if (q_ps[2].is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   q_ps[2].get_length() % num_heads == 0,
                                   "`query` hidden size (",
                                   q_ps[2],
                                   ") must be divisible by num_heads (",
                                   num_heads,
                                   ")");
            head_size = q_ps[2].get_length() / num_heads;
        }
    }
    if (k_ps.rank().is_static()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               TDim::merge(batch, batch, k_ps[0]) && TDim::merge(seq_len, seq_len, k_ps[1]) &&
                                   TDim::merge(head_size, head_size, k_ps[2]),
                               "`key` shape ",
                               k_ps,
                               " must be [batch, sequence_length, head_size] of `query` ",
                               q_ps);
    }
    if (seqlens_ps.rank().is_static()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               TDim::merge(batch, batch, seqlens_ps[0]),
                               "`seqlens_k` shape ",
                               seqlens_ps,
                               " must hold one length per batch entry of `query` ",
                               q_ps);
    }

    TDim past_len = 0;
    if (op->has_past()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               past_ps.rank().compatible(4),
                               "`past_kv` must be rank 4; got ",
                               past_ps.rank());
        past_len = TDim();
        if (past_ps.rank().is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   TDim::merge(batch, batch, past_ps[0]) && past_ps[1].compatible(1) &&
                                       TDim::merge(head_size, head_size, past_ps[3]),
                                   "`past_kv` shape ",
                                   past_ps,
                                   " must be [batch, 1, past_sequence_length, head_size]");
            past_len = past_ps[2];
        }
    }

    if (head_size.is_static()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               v_offset + v_head_size <= head_size.get_length(),
                               "v_offset + v_head_size (",
                               v_offset + v_head_size,
                               ") must not exceed head_size (",
                               head_size,
                               ")");
    }

    // present length is max(total_sequence_length, past length); a growing cache grows by exactly S.
    TDim present_len;
    // The total is optional for shape inference: an empty cache always produces exactly S rows.
    const auto total_data =
        get_input_const_data_as<PartialShape, int64_t>(op, static_cast<size_t>(MlaInputs::TOTAL_SEQUENCE_LENGTH), ta);
    if (total_data && !total_data->empty()) {
        const auto total = total_data->front();
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               total > 0 && std::cmp_greater_equal(total, seq_len.get_min_length()),
                               "total_sequence_length must be positive and at least sequence_length");
        const auto upper = past_len.get_max_length();
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               ov::util::dim::is_inf_bound(upper) || std::cmp_less_equal(total, upper) ||
                                   (past_len + seq_len).compatible(TDim(total)),
                               "total_sequence_length (",
                               total,
                               ") must equal past_sequence_length + sequence_length when it exceeds the cache");
        if (past_len.is_static()) {
            present_len = std::cmp_less_equal(total, past_len.get_length()) ? past_len : TDim(total);
        } else if constexpr (std::is_same_v<TRShape, PartialShape>) {
            present_len = TDim(std::max(total, past_len.get_min_length()), upper < 0 ? -1 : std::max(total, upper));
        }
    } else if (past_len.is_static() && past_len.get_length() == 0) {
        present_len = seq_len;
    } else if constexpr (std::is_same_v<TRShape, PartialShape>) {
        present_len = TDim(past_len.get_min_length(), (past_len + seq_len).get_max_length());
    } else {
        NODE_SHAPE_INFER_CHECK(op, input_shapes, false, "Static present_kv shape requires total_sequence_length");
    }

    return {TRShape{batch, seq_len, TDim(num_heads * v_head_size)}, TRShape{batch, TDim(1), present_len, head_size}};
}
}  // namespace ov::op::internal
