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
    auto pattern_node = ov::pass::pattern::wrap_type<ov::op::internal::LinearAttention>();

    matcher_pass_callback callback = [=, this](Matcher& m) {
        const auto node = ov::as_type_ptr<ov::op::internal::LinearAttention>(
            m.get_pattern_value_map().at(pattern_node).get_node_shared_ptr());
        OPENVINO_ASSERT(node, "ConvertLinearAttentionToGatedDeltaNet: matched node is expected to be LinearAttention");
        if (transformation_callback(node) || node->get_update_rule() != LARule::GATED_DELTA) {
            return false;
        }
        // GatedDeltaNet carries the state in the query type; a wider state keeps the f32 decomposition.
        const auto type = node->get_output_element_type(0);
        if ((type != ov::element::f32 && type != ov::element::f16) || node->get_output_element_type(1) != type) {
            return false;
        }
        const auto hidden = [&](LAInputs idx) -> int64_t {
            const auto& ps = node->get_input_partial_shape(static_cast<size_t>(idx));
            return ps.rank().is_static() && ps[2].is_static() ? ps[2].get_length() : -1;
        };
        const auto q_heads = node->get_q_num_heads();
        const auto v_heads = node->get_kv_num_heads();
        const auto q_hidden = hidden(LAInputs::QUERY);
        const auto k_hidden = hidden(LAInputs::KEY);
        const auto v_hidden = hidden(LAInputs::VALUE);
        const auto beta_hidden = hidden(LAInputs::BETA);
        // GatedDeltaNet has one key head per query head, groups value heads over them and decays per head.
        if (q_hidden < 0 || v_hidden < 0 || beta_hidden < 0 || k_hidden != q_hidden || v_heads % q_heads != 0 ||
            hidden(LAInputs::DECAY) != v_heads) {
            return false;
        }
        const auto dk = q_hidden / q_heads;
        const auto dv = v_hidden / v_heads;

        const auto input = [&](LAInputs idx) {
            return node->input_value(static_cast<size_t>(idx));
        };
        const auto reshape = [&](const ov::Output<ov::Node>& x, const std::vector<int64_t>& dims) {
            return register_new_node<v1::Reshape>(x, i64_const(dims), true)->output(0);
        };

        ov::Output<ov::Node> query = reshape(input(LAInputs::QUERY), {0, 0, q_heads, dk});
        // GatedDeltaNet always scales by 1 / sqrt(dk); fold any other scale into the query.
        const auto default_scale = 1.0f / std::sqrt(static_cast<float>(dk));
        const auto scale = node->get_scale();
        if (scale != 0.0f && scale != default_scale) {
            query = register_new_node<v1::Multiply>(query,
                                                    v0::Constant::create(type, ov::Shape{}, {scale / default_scale}));
        }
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
        const auto output = reshape(gdn->output(0), {0, 0, v_heads * dv});
        output.get_node_shared_ptr()->set_friendly_name(node->get_friendly_name());
        ov::copy_runtime_info(node, get_new_nodes());
        ov::replace_node(node, {output, gdn->output(1)});
        return true;
    };

    auto m = std::make_shared<Matcher>(pattern_node, matcher_name);
    register_matcher(m, callback);
}
