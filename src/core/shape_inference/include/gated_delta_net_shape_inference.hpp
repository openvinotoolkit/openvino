// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "dimension_util.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "utils.hpp"

namespace ov::op::internal {

inline std::vector<PartialShape> shape_infer_replay(const GatedDeltaNet* op, const std::vector<PartialShape>& shapes) {
    NODE_VALIDATION_CHECK(op, shapes.size() == 12);
    for (size_t i = 0; i < 10; ++i) {
        NODE_SHAPE_INFER_CHECK(op,
                               shapes,
                               shapes[i].rank() == 4,
                               "GatedDeltaNet replay input ",
                               i,
                               " must have rank 4.");
    }
    NODE_SHAPE_INFER_CHECK(op, shapes, shapes[10].rank() == 1, "GatedDeltaNet replay counts must have rank 1.");
    NODE_SHAPE_INFER_CHECK(op, shapes, shapes[11].rank() == 0, "GatedDeltaNet replay commit_live must be a scalar.");

    const auto& q = shapes[0];
    const auto& k = shapes[1];
    const auto& v = shapes[2];
    const auto& state = shapes[3];
    const auto& gate = shapes[4];
    const auto& beta = shapes[5];
    const auto& pk = shapes[6];
    const auto& pv = shapes[7];
    const auto& pg = shapes[8];
    const auto& pb = shapes[9];
    const auto merge = [&](const char* name, std::initializer_list<Dimension> dimensions) {
        Dimension merged;
        for (const auto& dim : dimensions) {
            NODE_SHAPE_INFER_CHECK(op,
                                   shapes,
                                   Dimension::merge(merged, merged, dim),
                                   "GatedDeltaNet replay has incompatible dimensions for ",
                                   name,
                                   ".");
        }
        return merged;
    };

    const auto batch =
        merge("batch", {q[0], k[0], v[0], state[0], gate[0], beta[0], pk[0], pv[0], pg[0], pb[0], shapes[10][0]});
    const auto tokens = merge("live tokens (T >= 1)", {q[1], k[1], v[1], gate[1], beta[1], Dimension{1, -1}});
    const auto qk_heads = merge("query/key heads", {q[2], k[2], pk[2]});
    const auto heads = merge("value heads", {v[2], state[1], gate[2], beta[2], pv[2], pg[2], pb[2]});
    auto dk = merge("Dk (state layout [B,Hv,Dv,Dk])", {q[3], k[3], pk[3], state[3], Dimension{1, -1}});
    const auto dv = merge("Dv (state layout [B,Hv,Dv,Dk])", {v[3], pv[3], state[2]});
    merge("pending capacity", {pk[1], pv[1], pg[1], pb[1]});
    merge("beta width (1)", {beta[3], pb[3], 1});

    const auto gate_width = merge("gate width", {gate[3], pg[3]});
    if (!gate_width.compatible(1)) {
        dk = merge("gate width (1 or Dk)", {gate_width, dk});
    }
    NODE_SHAPE_INFER_CHECK(op,
                           shapes,
                           qk_heads.is_dynamic() ||
                               (qk_heads.get_length() > 0 && ov::util::dim::is_divisible(heads, qk_heads.get_length())),
                           "GatedDeltaNet replay value heads must be a multiple of Q/K heads.");
    return {PartialShape{batch, tokens, heads, dv}, PartialShape{batch, heads, dv, dk}};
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
