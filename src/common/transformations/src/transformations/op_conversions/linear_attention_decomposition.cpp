// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/linear_attention_decomposition.hpp"

#include <cmath>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

using ov::pass::pattern::Matcher;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v5 = ov::op::v5;
namespace v8 = ov::op::v8;
namespace v15 = ov::op::v15;
using LAInputs = ov::op::internal::LinearAttentionInputs;

namespace {
namespace la {
std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

// The per-token Loop body parameter: the outer tensor with axis 1 sliced to one token.
std::shared_ptr<v0::Parameter> token_param(const ov::Output<ov::Node>& outer) {
    auto shape = outer.get_partial_shape();
    shape[1] = 1;
    return std::make_shared<v0::Parameter>(outer.get_element_type(), shape);
}
}  // namespace la
}  // namespace

ov::pass::LinearAttentionDecomposition::LinearAttentionDecomposition() {
    MATCHER_SCOPE(LinearAttentionDecomposition);
    // Constants need a concrete type and the head reshapes need static hidden sizes (the decay and beta layouts are
    // told apart by theirs).
    const auto decomposable = [](const ov::Output<ov::Node>& output) {
        const auto node = ov::as_type<const ov::op::internal::LinearAttention>(output.get_node());
        const auto static_hidden = [&](LAInputs input) {
            const auto& ps = node->get_input_partial_shape(static_cast<size_t>(input));
            return ps.rank().is_static() && ps[2].is_static();
        };
        return node && node->get_output_element_type(0).is_static() && node->get_output_element_type(1).is_static() &&
               static_hidden(LAInputs::QUERY) && static_hidden(LAInputs::KEY) && static_hidden(LAInputs::VALUE) &&
               (!node->uses_decay() || static_hidden(LAInputs::DECAY)) &&
               (!node->uses_beta() || static_hidden(LAInputs::BETA));
    };
    auto pattern_node = ov::pass::pattern::wrap_type<ov::op::internal::LinearAttention>(decomposable);

    matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto node = ov::as_type_ptr<ov::op::internal::LinearAttention>(
            m.get_pattern_value_map().at(pattern_node).get_node_shared_ptr());
        if (!node || transformation_callback(node)) {
            return false;
        }
        auto outputs = decompose(node);
        ov::copy_runtime_info(node, get_new_nodes());
        for (const auto& new_node : get_new_nodes()) {
            if (const auto loop = ov::as_type_ptr<v5::Loop>(new_node)) {
                ov::copy_runtime_info(node, loop->get_function()->get_ops());
            }
        }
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

ov::OutputVector ov::pass::LinearAttentionDecomposition::decompose(
    const std::shared_ptr<ov::op::internal::LinearAttention>& node) {
    const auto f32 = ov::element::f32;
    const auto input = [&](LAInputs idx) {
        return node->input_value(static_cast<size_t>(idx));
    };
    const auto to_f32 = [&](const ov::Output<ov::Node>& x) -> ov::Output<ov::Node> {
        return x.get_element_type() == f32 ? x : register_new_node<v0::Convert>(x, f32)->output(0);
    };
    const auto reshape = [&](const ov::Output<ov::Node>& x, const std::vector<int64_t>& dims) {
        return register_new_node<v1::Reshape>(x, la::i64_const(dims), true)->output(0);
    };
    // Repeats heads along axis 2 of [B, T, H, D] by gathering head index h * from / to.
    const auto expand_heads = [&](const ov::Output<ov::Node>& x, int64_t from, int64_t to) {
        std::vector<int64_t> idx(static_cast<size_t>(to));
        for (int64_t h = 0; h < to; ++h) {
            idx[static_cast<size_t>(h)] = h * from / to;
        }
        return register_new_node<v8::Gather>(x, la::i64_const(idx), la::i64_const({2}))->output(0);
    };

    const auto q_heads = node->get_q_num_heads();
    const auto kv_heads = node->get_kv_num_heads();
    const auto hidden = [&](LAInputs idx) {
        return node->get_input_partial_shape(static_cast<size_t>(idx))[2].get_length();
    };
    const auto q_hidden = hidden(LAInputs::QUERY);
    const auto k_hidden = hidden(LAInputs::KEY);
    const auto v_hidden = hidden(LAInputs::VALUE);
    const auto dk = q_hidden / q_heads;
    const auto dv = v_hidden / kv_heads;
    const auto k_heads = k_hidden / dk;
    const auto group = q_heads >= kv_heads ? q_heads / kv_heads : 1;

    const auto scale = node->get_scale() == 0.0f ? 1.0f / std::sqrt(static_cast<float>(dk)) : node->get_scale();
    // The scale multiplies the completed readout, not the query, so a large scale cannot overflow the query.
    ov::Output<ov::Node> query = to_f32(input(LAInputs::QUERY));
    if (q_heads < kv_heads) {
        query = expand_heads(reshape(query, {0, 0, q_heads, dk}), q_heads, kv_heads);
    }
    query = reshape(query, {0, 0, kv_heads, group, dk});

    ov::Output<ov::Node> key = to_f32(input(LAInputs::KEY));
    if (k_heads < kv_heads) {
        key = expand_heads(reshape(key, {0, 0, k_heads, dk}), k_heads, kv_heads);
    }
    key = reshape(key, {0, 0, kv_heads, dk, 1});
    const auto value = reshape(to_f32(input(LAInputs::VALUE)), {0, 0, kv_heads, 1, dv});

    ov::Output<ov::Node> gate, beta;
    if (node->uses_decay()) {
        const auto decay = register_new_node<v0::Exp>(to_f32(input(LAInputs::DECAY)));
        // Per-key-dimension wins when both layouts have the same size, as in ONNX Runtime.
        const auto gate_dim = hidden(LAInputs::DECAY) == kv_heads * dk ? dk : 1;
        gate = reshape(decay, {0, 0, kv_heads, gate_dim, 1});
    }
    if (node->uses_beta()) {
        beta = reshape(to_f32(input(LAInputs::BETA)), {0, 0, hidden(LAInputs::BETA), 1, 1});
    }

    ov::Output<ov::Node> state;
    if (node->has_past_state()) {
        state = register_new_node<v0::Unsqueeze>(to_f32(input(LAInputs::PAST_STATE)), la::i64_const({1}));
    } else {
        const auto batch = register_new_node<v8::Gather>(register_new_node<v3::ShapeOf>(query),
                                                         la::i64_const({0}),
                                                         la::i64_const({0}));
        const auto state_shape =
            register_new_node<v0::Concat>(ov::OutputVector{batch, la::i64_const({1, kv_heads, dk, dv})}, 0);
        state = register_new_node<v3::Broadcast>(v0::Constant::create(f32, ov::Shape{}, {0.0f}), state_shape);
    }

    // A statically empty sequence has no recurrence: the output is empty and the state passes through.
    const auto& seq_dim = node->get_input_partial_shape(static_cast<size_t>(LAInputs::QUERY))[1];
    ov::OutputVector recurrence;
    if (seq_dim.is_static() && seq_dim.get_length() == 0) {
        const auto batch = register_new_node<v8::Gather>(register_new_node<v3::ShapeOf>(query),
                                                         la::i64_const({0}),
                                                         la::i64_const({0}));
        const auto shape =
            register_new_node<v0::Concat>(ov::OutputVector{batch, la::i64_const({0, kv_heads, group, dv})}, 0);
        recurrence = {register_new_node<v3::Broadcast>(v0::Constant::create(f32, ov::Shape{}, {0.0f}), shape), state};
    } else {
        recurrence = make_recurrence(query, key, value, state, gate, beta);
    }

    const auto out_heads = std::max(q_heads, kv_heads);
    ov::Output<ov::Node> output = recurrence[0];
    if (scale != 1.0f) {
        output = register_new_node<v1::Multiply>(output, v0::Constant::create(f32, ov::Shape{}, {scale}));
    }
    output = reshape(output, {0, 0, out_heads * dv});
    ov::Output<ov::Node> present = register_new_node<v15::Squeeze>(recurrence[1], la::i64_const({1}));
    const auto out_type = node->get_output_element_type(0);
    const auto state_type = node->get_output_element_type(1);
    if (out_type != f32) {
        output = register_new_node<v0::Convert>(output, out_type);
    }
    if (state_type != f32) {
        present = register_new_node<v0::Convert>(present, state_type);
    }
    return {output, present};
}

ov::OutputVector ov::pass::LinearAttentionDecomposition::make_recurrence(const ov::Output<ov::Node>& query,
                                                                         const ov::Output<ov::Node>& key,
                                                                         const ov::Output<ov::Node>& value,
                                                                         const ov::Output<ov::Node>& state,
                                                                         const ov::Output<ov::Node>& gate,
                                                                         const ov::Output<ov::Node>& beta) {
    const auto q_t = la::token_param(query);
    const auto k_t = la::token_param(key);
    const auto v_t = la::token_param(value);
    const auto s_in = std::make_shared<v0::Parameter>(state.get_element_type(), state.get_partial_shape());
    ov::ParameterVector params{q_t, k_t, v_t, s_in};

    ov::Output<ov::Node> s = s_in;
    std::shared_ptr<v0::Parameter> g_t, b_t;
    if (gate.get_node()) {
        g_t = la::token_param(gate);
        params.push_back(g_t);
        s = std::make_shared<v1::Multiply>(s, g_t);
    }
    ov::Output<ov::Node> update = v_t;
    if (beta.get_node()) {
        b_t = la::token_param(beta);
        params.push_back(b_t);
        // k^T S: [.., dk, 1]^T x [.., dk, dv] -> [.., 1, dv]
        const auto retrieved = std::make_shared<v0::MatMul>(k_t, s, true, false);
        update = std::make_shared<v1::Multiply>(b_t, std::make_shared<v1::Subtract>(v_t, retrieved));
    }
    s = std::make_shared<v1::Add>(s, std::make_shared<v1::Multiply>(k_t, update));
    const auto o_t = std::make_shared<v0::MatMul>(q_t, s);

    const auto cond = std::make_shared<v0::Result>(v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true}));
    const auto s_out = std::make_shared<v0::Result>(s);
    const auto o_out = std::make_shared<v0::Result>(o_t);
    const auto body = std::make_shared<ov::Model>(ov::ResultVector{cond, s_out, o_out}, params);

    const auto seq_len =
        register_new_node<v8::Gather>(register_new_node<v3::ShapeOf>(query), la::i64_const({1}), la::i64_const({0}));
    const auto loop =
        register_new_node<v5::Loop>(seq_len, v0::Constant::create(ov::element::boolean, ov::Shape{1}, {true}));
    loop->set_function(body);
    loop->set_special_body_ports({-1, 0});
    loop->set_sliced_input(q_t, query, 0, 1, 1, -1, 1);
    loop->set_sliced_input(k_t, key, 0, 1, 1, -1, 1);
    loop->set_sliced_input(v_t, value, 0, 1, 1, -1, 1);
    if (g_t) {
        loop->set_sliced_input(g_t, gate, 0, 1, 1, -1, 1);
    }
    if (b_t) {
        loop->set_sliced_input(b_t, beta, 0, 1, 1, -1, 1);
    }
    loop->set_merged_input(s_in, state, s_out);
    const auto output = loop->get_concatenated_slices(o_out, 0, 1, 1, -1, 1);
    const auto final_state = loop->get_iter_value(s_out, -1);
    loop->validate_and_infer_types();
    return {output, final_state};
}
