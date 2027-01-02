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
                bool candidate_is_scalar = false,
                bool preserve_dyn_rank = false) {
    if (!target.has_value()) {
        target = candidate;
    } else {
        Output<Node> tmp_rhs = candidate;
        align_eltwise_input_types(context, *target, tmp_rhs, false, candidate_is_scalar);
        if (preserve_dyn_rank) {
            // Preserve the broadcasted rank across multiple unknown-rank inputs.
            auto pick_lhs = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));
            target = context.mark_node(std::make_shared<v1::Select>(pick_lhs, *target, tmp_rhs));
        }
    }
}

Output<Node> resolve_tier_group(const NodeContext& context, const OutputVector& inputs) {
    std::optional<Output<Node>> dim_target;
    std::optional<Output<Node>> zero_target;
    OutputVector dyn_inputs;

    for (const auto& val : inputs) {
        const auto rank = val.get_partial_shape().rank();
        if (rank.is_dynamic()) {
            dyn_inputs.push_back(val);
        } else if (rank.get_length() == 0) {
            merge_tier(context, zero_target, val);
        } else {
            merge_tier(context, dim_target, val);
        }
    }

    // Fold static 0-D tensors first, then unknown-rank tensors (preserving a single
    // unknown-rank input's own rank before merging with static >=1-D tensors), then
    // static >=1-D tensors.
    std::optional<Output<Node>> joint = zero_target;
    for (size_t i = 0; i < dyn_inputs.size(); ++i) {
        auto lhs = dyn_inputs[i];
        if (!joint.has_value()) {
            joint = lhs;
        } else if (i == 0) {
            Output<Node> rhs = *joint;
            align_eltwise_input_types(context, lhs, rhs, false, false);
            joint = lhs;
        } else {
            merge_tier(context, joint, lhs, false, true);
        }
    }
    if (dim_target.has_value()) {
        if (!joint.has_value()) {
            joint = dim_target;
        } else {
            auto lhs = *dim_target;
            Output<Node> rhs = *joint;
            align_eltwise_input_types(context, lhs, rhs, false, false);
            joint = lhs;
        }
    }
    return *joint;
}

Output<Node> resolve_joint_clamp_target(const NodeContext& context) {
    // Match PyTorch's ResultTypeState (dim tensors > 0-D tensors > Python scalars, with
    // higher numeric categories winning regardless of rank). Grouping tensor operands by
    // numeric category before resolving unknown-rank tiers prevents a higher-rank lower-category
    // tensor (e.g. rank-1 int32) from leaking rank onto an unknown-rank floating tensor.
    OutputVector real_inputs;
    OutputVector int_inputs;
    OutputVector bool_inputs;
    OutputVector dyn_type_inputs;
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
            const auto& et = val.get_element_type();
            if (et.is_dynamic()) {
                dyn_type_inputs.push_back(val);
            } else if (et.is_real()) {
                real_inputs.push_back(val);
            } else if (et == element::boolean) {
                bool_inputs.push_back(val);
            } else {
                int_inputs.push_back(val);
            }
        }
    }

    const OutputVector* best_known = nullptr;
    for (const auto* group : {&real_inputs, &int_inputs, &bool_inputs}) {
        if (!group->empty()) {
            best_known = group;
            break;
        }
    }

    const auto is_dyn_rank = [](const Output<Node>& v) {
        return v.get_partial_shape().rank().is_dynamic();
    };
    const auto is_static_dim = [](const Output<Node>& v) {
        const auto rank = v.get_partial_shape().rank();
        return rank.is_static() && rank.get_length() > 0;
    };
    const bool has_dyn_rank = (best_known && std::any_of(best_known->begin(), best_known->end(), is_dyn_rank)) ||
                              std::any_of(dyn_type_inputs.begin(), dyn_type_inputs.end(), is_dyn_rank);
    const size_t dyn_type_dyn_rank_count = std::count_if(dyn_type_inputs.begin(), dyn_type_inputs.end(), is_dyn_rank);
    const bool has_static_dim = (best_known && std::any_of(best_known->begin(), best_known->end(), is_static_dim)) ||
                                std::any_of(dyn_type_inputs.begin(), dyn_type_inputs.end(), is_static_dim);
    // Real tensors already have the highest non-complex category, so unknown-type operands
    // cannot outrank them by category when no static >=1-D operand can mix with a dynamic-rank
    // unknown-type operand.
    const bool combine_real = best_known == &real_inputs &&
                              (dyn_type_dyn_rank_count == 0 || (dyn_type_dyn_rank_count == 1 && !has_static_dim));

    std::optional<Output<Node>> joint;
    if (!has_dyn_rank || combine_real) {
        // When safe from cross-category rank leaks, resolve known-category and unknown-type
        // inputs together in one tier group.
        OutputVector combined = best_known ? *best_known : OutputVector{};
        combined.insert(combined.end(), dyn_type_inputs.begin(), dyn_type_inputs.end());
        if (!combined.empty()) {
            joint = resolve_tier_group(context, combined);
        }
    } else {
        // Otherwise keep known-category and unknown-type groups separate so a lower-category
        // tensor cannot leak its rank onto a higher-category unknown tensor. Note: cases with
        // >=2 unknown-type operands and a dynamic-rank operand outside the combine_real subset
        // cannot be represented exactly with binary ConvertPromoteTypes ops alone.
        if (best_known) {
            joint = resolve_tier_group(context, *best_known);
        }
        if (!dyn_type_inputs.empty()) {
            merge_tier(context, joint, resolve_tier_group(context, dyn_type_inputs));
        }
    }
    if (scalar_target.has_value() && real_inputs.empty()) {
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
