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
using LA = ov::op::v17::LinearAttention;

namespace {
using LAIn = ov::op::v17::LinearAttention::Inputs;
using LAOut = ov::op::v17::LinearAttention::Outputs;

constexpr size_t idx(LAIn input) {
    return static_cast<size_t>(input);
}

constexpr size_t idx(LAOut output) {
    return static_cast<size_t>(output);
}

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

// Head counts, head sizes and the gate layouts must be static to build the head reshapes.
bool static_heads(const ov::Output<ov::Node>& output) {
    const auto node = ov::as_type<const LA>(output.get_node());
    if (!node || node->get_output_element_type(idx(LAOut::OUTPUT)).is_dynamic() ||
        node->get_output_element_type(idx(LAOut::PRESENT_STATE)).is_dynamic()) {
        return false;
    }
    const auto static_dims = [&](size_t input, size_t from) {
        const auto& ps = node->get_input_partial_shape(input);
        if (ps.rank().is_dynamic()) {
            return false;
        }
        for (size_t i = from; i < ps.size(); ++i) {
            if (ps[i].is_dynamic()) {
                return false;
            }
        }
        return true;
    };
    return static_dims(idx(LAIn::QUERY), 2) && static_dims(idx(LAIn::KEY), 2) && static_dims(idx(LAIn::VALUE), 2) &&
           (!node->uses_decay() || static_dims(idx(LAIn::DECAY), 2)) &&
           (!node->uses_beta() || static_dims(idx(LAIn::BETA), 2));
}
}  // namespace la
}  // namespace

ov::pass::LinearAttentionDecomposition::LinearAttentionDecomposition() {
    MATCHER_SCOPE(LinearAttentionDecomposition);
    auto pattern_node = ov::pass::pattern::wrap_type<LA>(la::static_heads);

    matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto node = ov::as_type_ptr<LA>(m.get_pattern_value_map().at(pattern_node).get_node_shared_ptr());
        if (!node || transformation_callback(node)) {
            return false;
        }
        const auto outputs = decompose(node);
        ov::copy_runtime_info(node, get_new_nodes());
        for (const auto& new_node : get_new_nodes()) {
            if (const auto loop = ov::as_type_ptr<v5::Loop>(new_node)) {
                ov::copy_runtime_info(node, loop->get_function()->get_ops());
            }
        }
        // An unused `states` output is not built (empty Output); it has no consumers to move.
        for (size_t i = 0; i < outputs.size(); ++i) {
            if (!outputs[i].get_node()) {
                continue;
            }
            outputs[i].get_node_shared_ptr()->set_friendly_name(
                i == 0 ? node->get_friendly_name() : node->get_friendly_name() + "." + std::to_string(i));
            node->output(i).replace(outputs[i]);
        }
        return true;
    };

    auto m = std::make_shared<Matcher>(pattern_node, matcher_name);
    register_matcher(m, callback);
}

ov::OutputVector ov::pass::LinearAttentionDecomposition::decompose(const std::shared_ptr<LA>& node) {
    const auto f32 = ov::element::f32;
    const auto to_f32 = [&](const ov::Output<ov::Node>& x) -> ov::Output<ov::Node> {
        return x.get_element_type() == f32 ? x : register_new_node<v0::Convert>(x, f32)->output(0);
    };
    const auto reshape = [&](const ov::Output<ov::Node>& x, const std::vector<int64_t>& dims) {
        return register_new_node<v1::Reshape>(x, la::i64_const(dims), true)->output(0);
    };
    // Repeats heads along axis 2 of [B, T, H, D] by gathering head index h * from / to (adjacent heads share).
    const auto expand_heads = [&](const ov::Output<ov::Node>& x, int64_t from, int64_t to) {
        std::vector<int64_t> idx(static_cast<size_t>(to));
        for (int64_t h = 0; h < to; ++h) {
            idx[static_cast<size_t>(h)] = h * from / to;
        }
        return register_new_node<v8::Gather>(x, la::i64_const(idx), la::i64_const({2}))->output(0);
    };
    const auto dim = [&](size_t input, size_t axis) {
        return node->get_input_partial_shape(input)[axis].get_length();
    };

    const auto q_heads = dim(idx(LAIn::QUERY), 2);
    const auto k_heads = dim(idx(LAIn::KEY), 2);
    const auto v_heads = dim(idx(LAIn::VALUE), 2);
    const auto dk = dim(idx(LAIn::QUERY), 3);
    const auto dv = dim(idx(LAIn::VALUE), 3);
    const auto group = q_heads >= v_heads ? q_heads / v_heads : 1;
    const bool with_states = !node->output(idx(LAOut::STATES)).get_target_inputs().empty();

    const auto scale = node->get_scale() == 0.0f ? 1.0f / std::sqrt(static_cast<float>(dk)) : node->get_scale();
    // The scale multiplies the completed readout, not the query, so a large scale cannot overflow the query.
    ov::Output<ov::Node> query = to_f32(node->input_value(idx(LAIn::QUERY)));
    if (q_heads < v_heads) {
        query = expand_heads(query, q_heads, v_heads);
    }
    query = reshape(query, {0, 0, v_heads, group, dk});

    ov::Output<ov::Node> key = to_f32(node->input_value(idx(LAIn::KEY)));
    if (k_heads < v_heads) {
        key = expand_heads(key, k_heads, v_heads);
    }
    key = reshape(key, {0, 0, v_heads, dk, 1});
    const auto value = reshape(to_f32(node->input_value(idx(LAIn::VALUE))), {0, 0, v_heads, 1, dv});

    ov::Output<ov::Node> gate, beta;
    if (node->uses_decay()) {
        const auto decay = register_new_node<v0::Exp>(to_f32(node->input_value(idx(LAIn::DECAY))));
        // Rank 4 is the per-key-dimension decay [B, T, Hv, dk], rank 3 the per-head decay [B, T, Hv].
        const auto gate_dim = node->get_input_partial_shape(idx(LAIn::DECAY)).size() == 4 ? dk : 1;
        gate = reshape(decay, {0, 0, v_heads, gate_dim, 1});
    }
    if (node->uses_beta()) {
        beta = reshape(to_f32(node->input_value(idx(LAIn::BETA))), {0, 0, dim(idx(LAIn::BETA), 2), 1, 1});
    }

    const auto batch =
        register_new_node<v8::Gather>(register_new_node<v3::ShapeOf>(query), la::i64_const({0}), la::i64_const({0}));
    const auto zeros = [&](const std::vector<int64_t>& tail) {
        const auto shape = register_new_node<v0::Concat>(ov::OutputVector{batch, la::i64_const(tail)}, 0);
        return register_new_node<v3::Broadcast>(v0::Constant::create(f32, ov::Shape{}, {0.0f}), shape)->output(0);
    };
    // State layout [B, 1, Hv, dk, dv]: axis 1 is the token axis of the Loop slices.
    ov::Output<ov::Node> state;
    if (node->is_present(LAIn::PAST_STATE)) {
        state = register_new_node<v0::Unsqueeze>(to_f32(node->input_value(idx(LAIn::PAST_STATE))), la::i64_const({1}));
    } else {
        state = zeros({1, v_heads, dk, dv});
    }

    // A statically empty sequence has no recurrence: the outputs are empty and the state passes through.
    const auto& seq_dim = node->get_input_partial_shape(idx(LAIn::QUERY))[1];
    ov::OutputVector recurrence;
    if (seq_dim.is_static() && seq_dim.get_length() == 0) {
        recurrence = {zeros({0, v_heads, group, dv}), state};
        if (with_states) {
            recurrence.push_back(zeros({0, v_heads, dk, dv}));
        }
    } else {
        recurrence = make_recurrence(query, key, value, state, gate, beta, with_states);
    }

    const auto out_heads = std::max(q_heads, v_heads);
    ov::Output<ov::Node> output = recurrence[0];
    if (scale != 1.0f) {
        output = register_new_node<v1::Multiply>(output, v0::Constant::create(f32, ov::Shape{}, {scale}));
    }
    output = reshape(output, {0, 0, out_heads, dv});
    ov::Output<ov::Node> present = register_new_node<v15::Squeeze>(recurrence[1], la::i64_const({1}));
    ov::Output<ov::Node> states = with_states ? recurrence[2] : ov::Output<ov::Node>{};

    const auto out_type = node->get_output_element_type(idx(LAOut::OUTPUT));
    const auto state_type = node->get_output_element_type(idx(LAOut::PRESENT_STATE));
    if (out_type != f32) {
        output = register_new_node<v0::Convert>(output, out_type);
    }
    if (state_type != f32) {
        present = register_new_node<v0::Convert>(present, state_type);
        if (with_states) {
            states = register_new_node<v0::Convert>(states, state_type);
        }
    }
    return {output, present, states};
}

ov::OutputVector ov::pass::LinearAttentionDecomposition::make_recurrence(const ov::Output<ov::Node>& query,
                                                                         const ov::Output<ov::Node>& key,
                                                                         const ov::Output<ov::Node>& value,
                                                                         const ov::Output<ov::Node>& state,
                                                                         const ov::Output<ov::Node>& gate,
                                                                         const ov::Output<ov::Node>& beta,
                                                                         bool with_states) {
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
    ov::OutputVector result{loop->get_concatenated_slices(o_out, 0, 1, 1, -1, 1), loop->get_iter_value(s_out, -1)};
    if (with_states) {
        // The per-token [B, 1, Hv, dk, dv] states concatenated on axis 1 are the [B, T, Hv, dk, dv] trajectory.
        result.push_back(loop->get_concatenated_slices(s_out, 0, 1, 1, -1, 1));
    }
    loop->validate_and_infer_types();
    return result;
}
