// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "dimension_util.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "utils.hpp"

namespace ov::op::internal {

template <class T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer_replay(const GatedDeltaNet* op, const std::vector<T>& shapes) {
    NODE_VALIDATION_CHECK(op, shapes.size() == 12);
    const auto& q = shapes[0];
    const auto& k = shapes[1];
    const auto& v = shapes[2];
    const auto& state = shapes[3];
    const auto& gate = shapes[4];
    const auto& beta = shapes[5];
    const auto& pending_k = shapes[6];
    const auto& batch = v[0];
    const auto& tokens = v[1];
    const auto& heads = v[2];
    const auto& dk = k[3];
    const auto& dv = v[3];
    const auto& pending = pending_k[1];

    NODE_SHAPE_INFER_CHECK(
        op,
        shapes,
        q.compatible(TRShape{batch, tokens, k[2], dk}) && k.compatible(TRShape{batch, tokens, q[2], q[3]}),
        "GatedDeltaNet replay Q, K and V must agree on batch and token dimensions. Q and K must have the same head "
        "shape.");
    NODE_SHAPE_INFER_CHECK(
        op,
        shapes,
        q[2].is_dynamic() || (q[2].get_length() > 0 && ov::util::dim::is_divisible(heads, q[2].get_length())),
        "GatedDeltaNet replay value heads must be a multiple of Q/K heads.");
    NODE_SHAPE_INFER_CHECK(op,
                           shapes,
                           state.compatible(TRShape{batch, heads, dv, dk}),
                           "GatedDeltaNet replay state must have layout [B,Hv,Dv,Dk].");
    NODE_SHAPE_INFER_CHECK(op,
                           shapes,
                           gate.compatible(TRShape{batch, tokens, heads, gate[3]}) &&
                               (gate[3].compatible(1) || gate[3].compatible(dk)) &&
                               beta.compatible(TRShape{batch, tokens, heads, 1}),
                           "GatedDeltaNet replay gate and beta dimensions do not match the live input.");
    NODE_SHAPE_INFER_CHECK(op,
                           shapes,
                           pending_k.compatible(TRShape{batch, pending, k[2], dk}) &&
                               shapes[7].compatible(TRShape{batch, pending, heads, dv}) &&
                               shapes[8].compatible(TRShape{batch, pending, heads, gate[3]}) &&
                               shapes[9].compatible(TRShape{batch, pending, heads, 1}),
                           "GatedDeltaNet replay pending tensors must share a capacity and match the live input.");
    NODE_SHAPE_INFER_CHECK(op,
                           shapes,
                           shapes[10][0].compatible(batch),
                           "GatedDeltaNet replay requires one count per sequence.");
    return {v, state};
}

template <class T, class TRShape = result_shape_t<T>>
std::vector<TRShape> shape_infer(const GatedDeltaNet* op, const std::vector<T>& input_shapes) {
    NODE_VALIDATION_CHECK(op, input_shapes.size() == 6);

    // batch, seq_len, head_num, head_size
    const auto& query_ps = input_shapes[0];
    const auto& key_ps = input_shapes[1];
    const auto& value_ps = input_shapes[2];
    const auto& state_ps = input_shapes[3];
    const auto& gate_ps = input_shapes[4];
    const auto& beta_ps = input_shapes[5];

    const auto& q_head_num = query_ps[2];
    const auto& k_head_num = key_ps[2];
    const auto& v_head_num = value_ps[2];

    const auto& k_head_size = key_ps[3];
    const auto& q_head_size = query_ps[3];
    const auto& v_head_size = value_ps[3];
    std::vector<TRShape> output_shapes{value_ps, state_ps};
    auto& out_shape = output_shapes[0];

    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           q_head_num.compatible(k_head_num),
                           "The number of heads in query and key should be the same, but got ",
                           q_head_num,
                           " and ",
                           k_head_num);

    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           k_head_size.compatible(q_head_size),
                           "The head size in key and query should be the same, but got ",
                           k_head_size,
                           " and ",
                           q_head_size);

    NODE_SHAPE_INFER_CHECK(
        op,
        input_shapes,
        q_head_num.is_dynamic() || ov::util::dim::is_divisible(out_shape[2], q_head_num.get_length()),
        "The number of value heads must be a multiple of query/key heads (GQA), but got v_H=",
        v_head_num,
        " and qk_H=",
        q_head_num);

    const auto& gate_head_num = gate_ps[2];
    const auto& beta_head_num = beta_ps[2];

    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           gate_head_num.compatible(beta_head_num) && gate_head_num.compatible(v_head_num),
                           "The number of heads in gate, beta, and value should be the same, but got ",
                           gate_head_num,
                           " and ",
                           beta_head_num);

    // [batch, v_head_nums, k_head_size, v_head_size]
    const auto& state_head_num = state_ps[1];
    const auto& state_hidden_size_0 = state_ps[2];
    const auto& state_hidden_size_1 = state_ps[3];
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           state_head_num.compatible(v_head_num),
                           "The number of heads in recurrent_state and value should be the same, but got ",
                           state_head_num,
                           " and ",
                           v_head_num);
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           state_hidden_size_0.compatible(k_head_size),
                           "The dim at shape[-2] of recurrent_state and head size of key should be the same, but got ",
                           state_hidden_size_0,
                           " and ",
                           k_head_size);
    NODE_SHAPE_INFER_CHECK(
        op,
        input_shapes,
        state_hidden_size_1.compatible(v_head_size),
        "The dim at shape[-1] of recurrent_state and head size of value should be the same, but got ",
        state_hidden_size_1,
        " and ",
        v_head_size);
    // output has the same shape and type as input value, output state has the same shape and type as input
    // recurrent_state
    return output_shapes;
}
}  // namespace ov::op::internal
