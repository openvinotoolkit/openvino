// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <optional>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/select.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
void merge_tier(const NodeContext& context,
                std::optional<Output<Node>>& target,
                const Output<Node>& candidate,
                bool candidate_is_scalar = false) {
    if (!target.has_value()) {
        target = candidate;
    } else {
        const bool preserve_dyn_rank = !candidate_is_scalar &&
                                       (target->get_partial_shape().rank().is_dynamic() ||
                                        candidate.get_partial_shape().rank().is_dynamic());
        Output<Node> tmp_rhs = candidate;
        align_eltwise_input_types(context, *target, tmp_rhs, false, candidate_is_scalar);
        if (preserve_dyn_rank) {
            // Preserve the broadcasted rank across dynamic-rank merges so a later 0-D operand
            // cannot treat a merged (0-D, >=1-D) pair as 0-D.
            auto pick_lhs = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));
            target = context.mark_node(std::make_shared<v1::Select>(pick_lhs, *target, tmp_rhs));
        }
    }
}

Output<Node> resolve_joint_clamp_target(const NodeContext& context) {
    // Match PyTorch's 3-tier ResultTypeState (dim tensors > 0-D tensors > Python scalars):
    // resolve the joint dtype across x, min, and max before converting any operand.
    std::optional<Output<Node>> dim_target;
    std::optional<Output<Node>> dyn_target;
    std::optional<Output<Node>> zero_target;
    std::optional<Output<Node>> scalar_target;

    const size_t num_inputs = std::min<size_t>(context.get_input_size(), 3);
    for (size_t i = 0; i < num_inputs; ++i) {
        if (context.input_is_none(i)) {
            continue;
        }
        const auto val = context.get_input(static_cast<int>(i));
        if (is_python_scalar_input(context, i)) {
            merge_tier(context, scalar_target, val);
        } else {
            const auto rank = val.get_partial_shape().rank();
            if (rank.is_dynamic()) {
                merge_tier(context, dyn_target, val);
            } else if (rank.get_length() == 0) {
                merge_tier(context, zero_target, val);
            } else {
                merge_tier(context, dim_target, val);
            }
        }
    }

    std::optional<Output<Node>> joint = dim_target;
    if (dyn_target.has_value()) {
        merge_tier(context, joint, *dyn_target);
    }
    if (zero_target.has_value()) {
        merge_tier(context, joint, *zero_target);
    }
    if (scalar_target.has_value()) {
        merge_tier(context, joint, *scalar_target, joint.has_value());
    }
    FRONT_END_OP_CONVERSION_CHECK(joint.has_value(), "Clamp operation requires at least one non-None input.");
    return *joint;
}

Output<Node> convert_to_target(const NodeContext& context, const Output<Node>& operand, const Output<Node>& target) {
    const auto dst_type = target.get_element_type();
    if (dst_type.is_dynamic()) {
        return context.mark_node(std::make_shared<v1::ConvertLike>(operand, target));
    }
    if (operand.get_element_type() != dst_type) {
        return context.mark_node(std::make_shared<v0::Convert>(operand, dst_type));
    }
    return operand;
}
}  // namespace

OutputVector translate_clamp(const NodeContext& context) {
    num_inputs_check(context, 1, 3);
    auto x = context.get_input(0);
    if (context.input_is_none(1) && context.input_is_none(2)) {
        return {std::move(x)};
    }

    const auto op_type = normalize_op_type(context.get_op_type());
    const bool inplace = op_type == "aten::clamp_" || op_type == "aten::clip_";

    std::optional<Output<Node>> joint_target;
    if (!inplace) {
        joint_target = resolve_joint_clamp_target(context);
        x = convert_to_target(context, x, *joint_target);
    }

    auto apply_bound = [&](size_t idx, auto make_op) {
        if (context.input_is_none(idx)) {
            return;
        }
        auto bound = context.get_input(static_cast<int>(idx));
        if (inplace) {
            // In-place ops must preserve x's dtype.
            bound = context.mark_node(std::make_shared<v1::ConvertLike>(bound, x));
        } else {
            bound = convert_to_target(context, bound, *joint_target);
        }
        x = context.mark_node(make_op(x, bound));
    };

    apply_bound(1, [](const Output<Node>& a, const Output<Node>& b) {
        return std::make_shared<v1::Maximum>(a, b);
    });
    apply_bound(2, [](const Output<Node>& a, const Output<Node>& b) {
        return std::make_shared<v1::Minimum>(a, b);
    });

    OutputVector res{std::move(x)};
    if (!inplace) {
        align_output_types(context, res);
    }
    return res;
};

}  // namespace ov::frontend::pytorch::op