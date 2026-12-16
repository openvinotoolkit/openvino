// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_linear_attention_to_gated_delta_net.hpp"

#include <cmath>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/linear_attention.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

using ov::pass::pattern::Matcher;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;
using LAInputs = ov::op::internal::LinearAttentionInputs;
using LARule = ov::op::internal::LinearAttentionUpdateRule;

namespace {
std::shared_ptr<v0::Constant> i64_const(const std::vector<int64_t>& values) {
    return v0::Constant::create(ov::element::i64, ov::Shape{values.size()}, values);
}
}  // namespace

ov::pass::ConvertLinearAttentionToGatedDeltaNet::ConvertLinearAttentionToGatedDeltaNet() {
    MATCHER_SCOPE(ConvertLinearAttentionToGatedDeltaNet);
    const auto hidden = [](const ov::Node* node, LAInputs idx) -> int64_t {
        const auto& ps = node->get_input_partial_shape(static_cast<size_t>(idx));
        return ps.rank().is_static() && ps[2].is_static() ? ps[2].get_length() : -1;
    };
    // GatedDeltaNet scales by 1 / sqrt(dk). The query only reads the state, so any other scale is applied to the
    // f32 output (f16 keeps the decomposition, whose f32 readout is scaled before narrowing).
    const auto scale_factor = [](const ov::op::internal::LinearAttention* node, int64_t dk) {
        const auto default_scale = 1.0f / std::sqrt(static_cast<float>(dk));
        return node->get_scale() == 0.0f ? 1.0f : node->get_scale() / default_scale;
    };
    const auto expressible = [=](const ov::Output<ov::Node>& output) {
        const auto node = ov::as_type<const ov::op::internal::LinearAttention>(output.get_node());
        if (!node || node->get_update_rule() != LARule::GATED_DELTA) {
            return false;
        }
        // GatedDeltaNet carries the state in the query type; a wider state keeps the f32 decomposition.
        const auto type = node->get_output_element_type(0);
        if ((type != ov::element::f32 && type != ov::element::f16) || node->get_output_element_type(1) != type) {
            return false;
        }
        const auto q_heads = node->get_q_num_heads();
        const auto v_heads = node->get_kv_num_heads();
        const auto q_hidden = hidden(node, LAInputs::QUERY);
        // GatedDeltaNet has one key head per query head, groups value heads over them and decays per head.
        if (q_hidden < 0 || hidden(node, LAInputs::VALUE) < 0 || hidden(node, LAInputs::BETA) < 0 ||
            hidden(node, LAInputs::KEY) != q_hidden || v_heads % q_heads != 0 ||
            hidden(node, LAInputs::DECAY) != v_heads) {
            return false;
        }
        // A statically empty sequence keeps the decomposition's pass-through lowering: the fused kernel is not run.
        const auto& seq = node->get_input_partial_shape(static_cast<size_t>(LAInputs::QUERY))[1];
        if (seq.is_static() && seq.get_length() == 0) {
            return false;
        }
        // The factor must be a usable multiplier, and an f16 output is already narrowed before it applies, so a
        // non-default scale stays on the f32 decomposition, which scales the f32 readout.
        const auto factor = scale_factor(node, q_hidden / q_heads);
        return std::isfinite(factor) && factor != 0.0f && (factor == 1.0f || type == ov::element::f32);
    };
    auto pattern_node = ov::pass::pattern::wrap_type<ov::op::internal::LinearAttention>(expressible);

    matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto node = ov::as_type_ptr<ov::op::internal::LinearAttention>(
            m.get_pattern_value_map().at(pattern_node).get_node_shared_ptr());
        if (!node || transformation_callback(node)) {
            return false;
        }
        const auto type = node->get_output_element_type(0);
        const auto q_heads = node->get_q_num_heads();
        const auto v_heads = node->get_kv_num_heads();
        const auto dk = hidden(node.get(), LAInputs::QUERY) / q_heads;
        const auto dv = hidden(node.get(), LAInputs::VALUE) / v_heads;
        const auto beta_hidden = hidden(node.get(), LAInputs::BETA);

        const auto input = [&](LAInputs idx) {
            return node->input_value(static_cast<size_t>(idx));
        };
        const auto reshape = [&](const ov::Output<ov::Node>& x, const std::vector<int64_t>& dims) {
            return register_new_node<v1::Reshape>(x, i64_const(dims), true)->output(0);
        };

        const auto query = reshape(input(LAInputs::QUERY), {0, 0, q_heads, dk});
        const auto key = reshape(input(LAInputs::KEY), {0, 0, q_heads, dk});
        const auto value = reshape(input(LAInputs::VALUE), {0, 0, v_heads, dv});
        const auto decay = input(LAInputs::DECAY);
        ov::Output<ov::Node> beta = input(LAInputs::BETA);
        if (beta_hidden != v_heads) {
            beta = register_new_node<v3::Broadcast>(beta, register_new_node<v3::ShapeOf>(decay));
        }

        ov::Output<ov::Node> state;
        if (node->has_past_state()) {
            state = input(LAInputs::PAST_STATE);
        } else {
            const auto batch =
                register_new_node<v8::Gather>(register_new_node<v3::ShapeOf>(query), i64_const({0}), i64_const({0}));
            const auto shape = register_new_node<v0::Concat>(ov::OutputVector{batch, i64_const({v_heads, dk, dv})}, 0);
            state = register_new_node<v3::Broadcast>(v0::Constant::create(type, ov::Shape{}, {0.0f}), shape);
        }

        const auto gdn = register_new_node<ov::op::internal::GatedDeltaNet>(query, key, value, state, decay, beta);
        gdn->set_friendly_name(node->get_friendly_name() + "/GatedDeltaNet");
        ov::Output<ov::Node> output = gdn->output(0);
        if (const auto factor = scale_factor(node.get(), dk); factor != 1.0f) {
            output = register_new_node<v1::Multiply>(output, v0::Constant::create(type, ov::Shape{}, {factor}));
        }
        output = reshape(output, {0, 0, v_heads * dv});
        output.get_node_shared_ptr()->set_friendly_name(node->get_friendly_name());
        ov::copy_runtime_info(node, get_new_nodes());
        ov::replace_node(node, {output, gdn->output(1)});
        return true;
    };

    auto m = std::make_shared<Matcher>(pattern_node, matcher_name);
    register_matcher(m, callback);
}
