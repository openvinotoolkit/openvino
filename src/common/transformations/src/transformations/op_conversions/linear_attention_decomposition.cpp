// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/linear_attention_decomposition.hpp"

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/decompositions/linear_attention.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

using ov::pass::pattern::Matcher;

namespace v5 = ov::op::v5;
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
        ov::pass::NodeRegistry reg;
        const auto outputs = ov::decomposition::linear_attention(reg, node);
        ov::copy_runtime_info(node, reg.get());
        for (const auto& new_node : reg.get()) {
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
