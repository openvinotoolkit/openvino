// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_linear_attention_to_gated_delta_net.hpp"

#include <cmath>

#include "itt.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/linear_attention.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

using ov::pass::pattern::Matcher;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;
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

std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}

// Static dimension `axis` of an input, or -1.
int64_t static_dim(const ov::Node* node, size_t input, size_t axis) {
    const auto& ps = node->get_input_partial_shape(input);
    return ps.rank().is_static() && axis < ps.size() && ps[axis].is_static() ? ps[axis].get_length() : -1;
}
}  // namespace

ov::pass::ConvertLinearAttentionToGatedDeltaNet::ConvertLinearAttentionToGatedDeltaNet() {
    MATCHER_SCOPE(ConvertLinearAttentionToGatedDeltaNet);
    // GatedDeltaNet scales by 1 / sqrt(dk). The query only reads the state, so any other scale is applied to the
    // f32 output (f16 keeps the decomposition, whose f32 readout is scaled before narrowing).
    const auto scale_factor = [](const LA* node, int64_t dk) {
        const auto default_scale = 1.0f / std::sqrt(static_cast<float>(dk));
        return node->get_scale() == 0.0f ? 1.0f : node->get_scale() / default_scale;
    };
    const auto expressible = [=](const ov::Output<ov::Node>& output) {
        const auto node = ov::as_type<const LA>(output.get_node());
        if (!node || node->get_update_rule() != LA::UpdateRule::GATED_DELTA) {
            return false;
        }
        // GatedDeltaNet has no per-token state output.
        if (!node->output(idx(LAOut::STATES)).get_target_inputs().empty()) {
            return false;
        }
        // GatedDeltaNet carries the state in the query type; a wider state keeps the f32 decomposition.
        const auto type = node->get_output_element_type(idx(LAOut::OUTPUT));
        if ((type != ov::element::f32 && type != ov::element::f16) ||
            node->get_output_element_type(idx(LAOut::PRESENT_STATE)) != type) {
            return false;
        }
        // GatedDeltaNet has one key head per query head, groups value heads over them and decays per head.
        const auto q_heads = static_dim(node, idx(LAIn::QUERY), 2);
        const auto v_heads = static_dim(node, idx(LAIn::VALUE), 2);
        const auto dk = static_dim(node, idx(LAIn::QUERY), 3);
        const auto dv = static_dim(node, idx(LAIn::VALUE), 3);
        const auto& decay_shape = node->get_input_partial_shape(idx(LAIn::DECAY));
        if (q_heads <= 0 || v_heads <= 0 || dk <= 0 || dv <= 0 || static_dim(node, idx(LAIn::KEY), 2) != q_heads ||
            v_heads % q_heads != 0 || decay_shape.rank() != 3 || static_dim(node, idx(LAIn::BETA), 2) < 0) {
            return false;
        }
        // A statically empty sequence keeps the decomposition's pass-through lowering: the fused kernel is not run.
        if (static_dim(node, idx(LAIn::QUERY), 1) == 0) {
            return false;
        }
        // The factor must be a usable multiplier, and an f16 output is already narrowed before it applies, so a
        // non-default scale stays on the f32 decomposition, which scales the f32 readout.
        const auto factor = scale_factor(node, dk);
        return std::isfinite(factor) && factor != 0.0f && (factor == 1.0f || type == ov::element::f32);
    };
    auto pattern_node = ov::pass::pattern::wrap_type<LA>(expressible);

    matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto node = ov::as_type_ptr<LA>(m.get_pattern_value_map().at(pattern_node).get_node_shared_ptr());
        if (!node || transformation_callback(node)) {
            return false;
        }
        const auto type = node->get_output_element_type(idx(LAOut::OUTPUT));
        const auto v_heads = static_dim(node.get(), idx(LAIn::VALUE), 2);
        const auto dk = static_dim(node.get(), idx(LAIn::QUERY), 3);
        const auto dv = static_dim(node.get(), idx(LAIn::VALUE), 3);

        const auto query = node->input_value(idx(LAIn::QUERY));
        const auto decay = node->input_value(idx(LAIn::DECAY));
        ov::Output<ov::Node> beta = node->input_value(idx(LAIn::BETA));
        if (static_dim(node.get(), idx(LAIn::BETA), 2) != v_heads) {
            beta = register_new_node<v3::Broadcast>(beta, register_new_node<v3::ShapeOf>(decay));
        }

        ov::Output<ov::Node> state;
        if (node->is_present(LAIn::PAST_STATE)) {
            state = node->input_value(idx(LAIn::PAST_STATE));
        } else {
            const auto batch =
                register_new_node<v8::Gather>(register_new_node<v3::ShapeOf>(query), i64_const({0}), i64_const({0}));
            const auto shape = register_new_node<v0::Concat>(ov::OutputVector{batch, i64_const({v_heads, dk, dv})}, 0);
            state = register_new_node<v3::Broadcast>(v0::Constant::create(type, ov::Shape{}, {0.0f}), shape);
        }

        const auto gdn = register_new_node<ov::op::internal::GatedDeltaNet>(query,
                                                                            node->input_value(idx(LAIn::KEY)),
                                                                            node->input_value(idx(LAIn::VALUE)),
                                                                            state,
                                                                            decay,
                                                                            beta);
        ov::Output<ov::Node> output = gdn->output(0);
        if (const auto factor = scale_factor(node.get(), dk); factor != 1.0f) {
            gdn->set_friendly_name(node->get_friendly_name() + "/GatedDeltaNet");
            output = register_new_node<v1::Multiply>(output, v0::Constant::create(type, ov::Shape{}, {factor}));
        }
        output.get_node_shared_ptr()->set_friendly_name(node->get_friendly_name());
        ov::copy_runtime_info(node, get_new_nodes());
        // `states` has no consumers here (checked by the pattern).
        node->output(idx(LAOut::OUTPUT)).replace(output);
        node->output(idx(LAOut::PRESENT_STATE)).replace(gdn->output(1));
        return true;
    };

    auto m = std::make_shared<Matcher>(pattern_node, matcher_name);
    register_matcher(m, callback);
}
