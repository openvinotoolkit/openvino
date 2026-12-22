// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/linear_attention.hpp"

#include <string>

#include "exceptions.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/linear_attention.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "utils/common.hpp"

namespace ov::frontend::onnx::linear_attention {
namespace {
using LA = ov::op::v17::LinearAttention;
using LAIn = ov::op::v17::LinearAttention::Inputs;
using LAOut = ov::op::v17::LinearAttention::Outputs;

constexpr size_t idx(LAIn input) {
    return static_cast<size_t>(input);
}

constexpr size_t idx(LAOut output) {
    return static_cast<size_t>(output);
}

std::shared_ptr<ov::op::v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

ov::Output<ov::Node> reshape(const ov::Output<ov::Node>& x, const ov::Output<ov::Node>& target) {
    return std::make_shared<ov::op::v1::Reshape>(x, target, true);
}

LA::UpdateRule parse_update_rule(const ov::frontend::onnx::Node& node) {
    const auto rule = node.get_attribute_value<std::string>("update_rule", "gated_delta");
    if (rule == "linear") {
        return LA::UpdateRule::LINEAR;
    }
    if (rule == "gated") {
        return LA::UpdateRule::GATED;
    }
    if (rule == "delta") {
        return LA::UpdateRule::DELTA;
    }
    CHECK_VALID_NODE(node, rule == "gated_delta", "LinearAttention update_rule '", rule, "' is not supported");
    return LA::UpdateRule::GATED_DELTA;
}
}  // namespace

void check_common(const ov::frontend::onnx::Node& node) {
    common::default_op_checks(node, 3, 6);
    for (const auto* name : {"q_num_heads", "kv_num_heads"}) {
        CHECK_VALID_NODE(node, node.has_attribute(name), "LinearAttention requires the '", name, "' attribute");
    }
}

ov::OutputVector make_linear_attention(const ov::frontend::onnx::Node& node,
                                       int64_t q_heads,
                                       int64_t v_heads,
                                       bool with_states) {
    const auto onnx_inputs = node.get_ov_inputs();
    const auto present = [&](size_t input) {
        return common::is_input_valid(onnx_inputs, input);
    };
    for (const auto input : {idx(LAIn::QUERY), idx(LAIn::KEY), idx(LAIn::VALUE)}) {
        CHECK_VALID_NODE(node, present(input), "LinearAttention input ", input, " is required");
    }
    CHECK_VALID_NODE(node,
                     q_heads > 0 && v_heads > 0,
                     "LinearAttention head counts must be positive; got ",
                     q_heads,
                     " query and ",
                     v_heads,
                     " value heads");

    const auto rule = parse_update_rule(node);
    const auto scale = node.get_attribute_value<float>("scale", 0.0f);
    const bool gated = rule == LA::UpdateRule::GATED || rule == LA::UpdateRule::GATED_DELTA;
    const bool delta = rule == LA::UpdateRule::DELTA || rule == LA::UpdateRule::GATED_DELTA;
    CHECK_VALID_NODE(node,
                     !gated || present(idx(LAIn::DECAY)),
                     "LinearAttention requires `decay` for this update_rule");
    CHECK_VALID_NODE(node, !delta || present(idx(LAIn::BETA)), "LinearAttention requires `beta` for this update_rule");

    // [B, T, H * D] -> [B, T, H, D]. The key has heads of the query head size; dk is a constant when it is static.
    const auto& query = onnx_inputs[idx(LAIn::QUERY)];
    const auto q4 = reshape(query, i64_const({0, 0, q_heads, -1}));
    ov::Output<ov::Node> dk;
    if (const auto& q_ps = query.get_partial_shape(); q_ps.rank().is_static() && q_ps[2].is_static()) {
        CHECK_VALID_NODE(node,
                         q_ps[2].get_length() % q_heads == 0,
                         "LinearAttention query hidden size ",
                         q_ps[2],
                         " is not a multiple of q_num_heads ",
                         q_heads);
        dk = i64_const({q_ps[2].get_length() / q_heads});
    } else {
        dk = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(q4),
                                                  i64_const({3}),
                                                  i64_const({0}));
    }
    const auto k4 = reshape(onnx_inputs[idx(LAIn::KEY)],
                            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{i64_const({0, 0, -1}), dk}, 0));
    const auto v4 = reshape(onnx_inputs[idx(LAIn::VALUE)], i64_const({0, 0, v_heads, -1}));

    // Typed Shape{0} Constants mark absent inputs; decay and beta are dropped for rules that ignore them, as in ORT.
    const auto absent = ov::op::v0::Constant::create(query.get_element_type(), ov::Shape{0}, {});
    ov::OutputVector inputs{q4, k4, v4, absent, absent, absent};
    if (present(idx(LAIn::PAST_STATE))) {
        inputs[idx(LAIn::PAST_STATE)] = onnx_inputs[idx(LAIn::PAST_STATE)];
    }
    if (gated) {
        // Per-head decay [B, T, Hv] stays rank 3; per-key-dimension decay [B, T, Hv * dk] becomes [B, T, Hv, dk].
        const auto& decay = onnx_inputs[idx(LAIn::DECAY)];
        const auto& decay_ps = decay.get_partial_shape();
        CHECK_VALID_NODE(node, decay_ps.rank().compatible(3), "LinearAttention `decay` must be rank 3; got ", decay_ps);
        if (decay_ps.rank().is_static() && decay_ps[2].is_static()) {
            inputs[idx(LAIn::DECAY)] =
                decay_ps[2].get_length() == v_heads ? decay : reshape(decay, i64_const({0, 0, v_heads, -1}));
        } else {
            // The width is only known at runtime: [B, T, Hv or Hv * dk] -> [B, T, Hv, 1 or dk] -> [B, T, Hv, dk].
            // Batch and sequence come from decay, so LinearAttention still rejects a mismatch with the query.
            const auto bt = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(decay),
                                                                 i64_const({0, 1}),
                                                                 i64_const({0}));
            const auto target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{bt, i64_const({v_heads}), dk}, 0);
            inputs[idx(LAIn::DECAY)] =
                std::make_shared<ov::op::v3::Broadcast>(reshape(decay, i64_const({0, 0, v_heads, -1})), target);
        }
    }
    if (delta) {
        const auto& beta = onnx_inputs[idx(LAIn::BETA)];
        const auto& beta_ps = beta.get_partial_shape();
        if (beta_ps.rank().is_static() && !beta_ps[2].is_static()) {
            // Runtime width 1 or Hv: [B, T, 1 or Hv] -> [B, T, Hv], keeping beta's own batch and sequence.
            const auto bt = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(beta),
                                                                 i64_const({0, 1}),
                                                                 i64_const({0}));
            const auto target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{bt, i64_const({v_heads})}, 0);
            inputs[idx(LAIn::BETA)] = std::make_shared<ov::op::v3::Broadcast>(beta, target);
        } else {
            inputs[idx(LAIn::BETA)] = beta;
        }
    }

    const auto la = std::make_shared<LA>(inputs, rule, scale);
    // [B, T, Ho, dv] -> [B, T, Ho * dv]; the state outputs already have the ONNX layouts.
    const auto output = reshape(la->output(idx(LAOut::OUTPUT)), i64_const({0, 0, -1}));
    ov::OutputVector outputs{output, la->output(idx(LAOut::PRESENT_STATE))};
    if (with_states) {
        outputs.push_back(la->output(idx(LAOut::STATES)));
    }
    return outputs;
}

}  // namespace ov::frontend::onnx::linear_attention
