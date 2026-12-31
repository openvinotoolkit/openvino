// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gated_delta_net_replay_fusion.hpp"

#include <limits>
#include <unordered_set>

#include "intel_gpu/op/gated_delta_net_replay.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace ov::intel_gpu {
namespace {

using ov::op::internal::GatedDeltaNet;
using namespace ov::op;

bool has_indices(const Output<Node>& value, const std::vector<int64_t>& indices) {
    const auto constant = as_type_ptr<v0::Constant>(value.get_node_shared_ptr());
    return constant && constant->get_element_type().is_integral_number() && constant->cast_vector<int64_t>() == indices;
}

bool is_state_transpose(const std::shared_ptr<v1::Transpose>& node) {
    return node && has_indices(node->input_value(1), {0, 1, 3, 2});
}

Output<Node> unsqueeze_input(const Output<Node>& value, const std::vector<int64_t>& axes) {
    const auto op = as_type_ptr<v0::Unsqueeze>(value.get_node_shared_ptr());
    return op && has_indices(op->input_value(1), axes) ? op->input_value(0) : Output<Node>{};
}

Output<Node> squeeze_input(const Output<Node>& value) {
    const auto op = as_type_ptr<v0::Squeeze>(value.get_node_shared_ptr());
    return op && op->get_input_size() == 2 && has_indices(op->input_value(1), {3}) ? op->input_value(0) : Output<Node>{};
}

bool only_consumer(const Output<Node>& value, const std::shared_ptr<Node>& node, size_t index) {
    const auto consumers = value.get_target_inputs();
    return consumers.size() == 1 && consumers.contains(node->input(index));
}

// Check that the mask covers exactly [0, P), with one replay count per state row.
Output<Node> get_counts(const Output<Node>& mask, const Output<Node>& state, int64_t capacity) {
    const auto condition = unsqueeze_input(mask, {2, 3});
    if (!condition.get_node()) {
        return {};
    }
    const auto less = as_type_ptr<v1::Less>(condition.get_node_shared_ptr());
    if (!less || less->get_autob() != AutoBroadcastType::NUMPY) {
        return {};
    }
    const auto positions = as_type_ptr<v0::Constant>(less->get_input_node_shared_ptr(0));
    if (capacity > std::numeric_limits<int32_t>::max() || !positions || positions->get_element_type() != element::i32 ||
        positions->get_shape() != Shape{1, static_cast<size_t>(capacity)}) {
        return {};
    }
    const auto* prefix = positions->get_data_ptr<int32_t>();
    for (int64_t i = 0; i < capacity; ++i) {
        if (prefix[i] != i) {
            return {};
        }
    }

    const auto counts = unsqueeze_input(less->input_value(1), {1});
    if (!counts.get_node() || counts.get_element_type() != element::i32) {
        return {};
    }
    const auto reshape = as_type_ptr<v1::Reshape>(counts.get_node_shared_ptr());
    if (!reshape || reshape->get_special_zero()) {
        return {};
    }
    const auto batch = as_type_ptr<v8::Gather>(reshape->get_input_node_shared_ptr(1));
    if (!batch || batch->get_batch_dims() != 0 || batch->get_input_shape(1) != Shape{1} || !has_indices(batch->input_value(1), {0}) ||
        !has_indices(batch->input_value(2), {0})) {
        return {};
    }
    const auto shape = as_type_ptr<v3::ShapeOf>(batch->get_input_node_shared_ptr(0));
    return shape && shape->input_value(0) == state ? counts : Output<Node>{};
}

Output<Node> unmask(const Output<Node>& value, Output<Node>& mask) {
    if (!value.get_node()) {
        return {};
    }
    const auto select = as_type_ptr<v1::Select>(value.get_node_shared_ptr());
    if (!select || select->get_auto_broadcast() != AutoBroadcastType::NUMPY) {
        return {};
    }
    const auto zero = as_type_ptr<v0::Constant>(select->get_input_node_shared_ptr(2));
    if (!zero || zero->get_element_type() != element::f32 || !zero->get_shape().empty() || zero->get_data_ptr<float>()[0] != 0.F) {
        return {};
    }
    const auto broadcast = as_type_ptr<v3::Broadcast>(select->get_input_node_shared_ptr(0));
    if (!broadcast || broadcast->get_broadcast_spec().m_type != BroadcastType::NUMPY) {
        return {};
    }
    const auto data = select->input_value(1);
    const auto shape = as_type_ptr<v3::ShapeOf>(broadcast->get_input_node_shared_ptr(1));
    if (!shape || shape->input_value(0) != data || (mask.get_node() != nullptr && mask != broadcast->input_value(0))) {
        return {};
    }
    mask = broadcast->input_value(0);
    return data;
}

// GGML expands heads with Gather(h % Hq). To recover the original tensors, verify every index.
Output<Node> compact_heads(const Output<Node>& value, int64_t heads) {
    const auto gather = as_type_ptr<v8::Gather>(value.get_node_shared_ptr());
    if (!gather || gather->get_batch_dims() != 0 || !has_indices(gather->input_value(2), {2})) {
        return value;
    }
    const auto& shape = gather->get_input_partial_shape(0);
    if (shape.rank() != 4 || shape[2].is_dynamic()) {
        return value;
    }
    const auto compact = shape[2].get_length();
    if (compact <= 0 || compact >= heads || heads % compact != 0) {
        return value;
    }
    std::vector<int64_t> indices(heads);
    for (int64_t head = 0; head < heads; ++head) {
        indices[head] = head % compact;
    }
    return has_indices(gather->input_value(1), indices) ? gather->input_value(0) : value;
}

bool has_dimensions(const Output<Node>& input, const Dimension& time, const Dimension& heads, const Dimension& width) {
    if (!input.get_node() || input.get_element_type() != element::f32) {
        return false;
    }
    const auto& shape = input.get_partial_shape();
    return shape.rank() == 4 && shape[1].compatible(time) && shape[2] == heads && shape[3] == width;
}

}  // namespace

GatedDeltaNetReplayFusion::GatedDeltaNetReplayFusion() {
    auto state_out = pass::pattern::wrap_type<v1::Transpose>({pass::pattern::wrap_type<v1::Select>(), pass::pattern::any_input()});
    auto callback = [this](pass::pattern::Matcher& matcher) {
        const auto root = as_type_ptr<v1::Transpose>(matcher.get_match_root());
        if (!is_state_transpose(root) || transformation_callback(root)) {
            return false;
        }
        const auto select = as_type_ptr<v1::Select>(root->get_input_node_shared_ptr(0));
        const auto condition = as_type_ptr<v1::NotEqual>(select->get_input_node_shared_ptr(0));
        if (select->get_auto_broadcast() != AutoBroadcastType::NUMPY || !condition || condition->get_autob() != AutoBroadcastType::NUMPY ||
            !only_consumer(select->output(0), root, 0)) {
            return false;
        }
        const auto commit = condition->input_value(0);
        if (commit.get_element_type() != element::i32 || commit.get_partial_shape().rank() != 0 || condition->get_input_partial_shape(1).rank() != 0 ||
            !has_indices(condition->input_value(1), {0}) || (!is_type<v0::Parameter>(commit.get_node()) && !is_type<v0::Constant>(commit.get_node()))) {
            return false;
        }

        const auto live = as_type_ptr<GatedDeltaNet>(select->get_input_node_shared_ptr(1));
        const auto replay = as_type_ptr<GatedDeltaNet>(select->get_input_node_shared_ptr(2));
        if (!live || !replay || live->get_input_size() != 6 || replay->get_input_size() != 6 || live->get_fuse_qk_l2norm() || replay->get_fuse_qk_l2norm() ||
            select->input_value(1) != live->output(1) || select->input_value(2) != replay->output(1) || live->input_value(3) != replay->output(1) ||
            !only_consumer(live->output(1), select, 1) || !replay->output(0).get_target_inputs().empty()) {
            return false;
        }
        const auto state_users = replay->output(1).get_target_inputs();
        if (state_users.size() != 2 || !state_users.contains(live->input(3)) || !state_users.contains(select->input(2))) {
            return false;
        }

        const auto state_in = as_type_ptr<v1::Transpose>(replay->get_input_node_shared_ptr(3));
        const auto v = live->input_value(2);
        const auto& v_shape = v.get_partial_shape();
        if (!is_state_transpose(state_in) || replay->input_value(0) != replay->input_value(1) || v_shape.rank() != 4 || v_shape[2].is_dynamic() ||
            v_shape[3].is_dynamic() || !v_shape[0].compatible(Dimension(1, -1)) || !v_shape[1].compatible(Dimension(1, -1)) || v_shape[2].get_length() <= 0 ||
            v_shape[3].get_length() <= 0) {
            return false;
        }
        const auto state = state_in->input_value(0);
        const auto hv = v_shape[2].get_length();
        const auto q = compact_heads(live->input_value(0), hv);
        const auto k = compact_heads(live->input_value(1), hv);
        const auto pending_key = compact_heads(replay->input_value(1), hv);
        Output<Node> mask;
        const auto pk = unmask(pending_key, mask);
        const auto pv = unmask(replay->input_value(2), mask);
        const auto pg = unmask(squeeze_input(replay->input_value(4)), mask);
        const auto pb = unmask(squeeze_input(replay->input_value(5)), mask);
        const auto g = squeeze_input(live->input_value(4));
        const auto beta = squeeze_input(live->input_value(5));

        const auto& k_shape = k.get_partial_shape();
        if (pk.get_node() == nullptr || k_shape.rank() != 4 || k_shape[2].is_dynamic() || k_shape[3].is_dynamic() || k_shape[2].get_length() <= 0 ||
            k_shape[3].get_length() <= 0 || hv % k_shape[2].get_length() != 0) {
            return false;
        }
        const auto& pk_shape = pk.get_partial_shape();
        if (pk_shape.rank() != 4 || pk_shape[1].is_dynamic() || pk_shape[1].get_length() <= 0) {
            return false;
        }
        const auto& t = v_shape[1];
        const auto& p = pk_shape[1];
        const auto& hk = k_shape[2];
        const auto& dk = k_shape[3];
        const auto& dv = v_shape[3];
        if (v.get_element_type() != element::f32 || !has_dimensions(q, t, hk, dk) || !has_dimensions(k, t, hk, dk) || !has_dimensions(state, hv, dv, dk) ||
            !has_dimensions(g, t, hv, 1) || !has_dimensions(beta, t, hv, 1) || !has_dimensions(pk, p, hk, dk) || !has_dimensions(pv, p, hv, dv) ||
            !has_dimensions(pg, p, hv, 1) || !has_dimensions(pb, p, hv, 1) || pv.get_partial_shape()[1] != p || pg.get_partial_shape()[1] != p ||
            pb.get_partial_shape()[1] != p) {
            return false;
        }
        const bool interleaved = k != live->input_value(1);
        if (interleaved != (q != live->input_value(0)) || interleaved != (pending_key != replay->input_value(1))) {
            return false;
        }
        const auto counts = get_counts(mask, state, p.get_length());
        if (!counts.get_node()) {
            return false;
        }

        const OutputVector inputs{q, k, v, state, g, beta, pk, pv, pg, pb, counts, commit};
        std::unordered_set<const Node*> visited;
        for (const auto& input : inputs) {
            visited.insert(input.get_node());
        }
        NodeVector matched_nodes;
        NodeVector producers{root};
        while (!producers.empty()) {
            const auto node = producers.back();
            producers.pop_back();
            if (!visited.insert(node.get()).second) {
                continue;
            }
            if (!node->get_control_dependencies().empty() || !node->get_control_dependents().empty()) {
                return false;
            }
            matched_nodes.push_back(node);
            for (const auto& input : node->input_values()) {
                producers.push_back(input.get_node_shared_ptr());
            }
        }

        auto fused = std::make_shared<op::GatedDeltaNetReplay>(inputs, !interleaved);
        if (!fused->get_output_partial_shape(1).compatible(root->get_output_partial_shape(0))) {
            return false;
        }
        fused->set_friendly_name(live->get_friendly_name());
        copy_runtime_info(matched_nodes, fused);
        // Preserve FP32 recurrent state between inferences, including under an FP16 inference hint.
        ov::disable_conversion(fused, element::f16);
        live->output(0).replace(fused->output(0));
        root->output(0).replace(fused->output(1));
        return true;
    };
    register_matcher(std::make_shared<pass::pattern::Matcher>(state_out, "GatedDeltaNetReplayFusion"), callback);
}

}  // namespace ov::intel_gpu
