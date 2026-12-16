// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <vector>

#include "activation_inst.h"
#include "data_inst.h"
#include "eltwise_inst.h"
#include "mutable_data_inst.h"
#include "paged_causal_conv1d_inst.h"
#include "pass_manager.h"
#include "program_helpers.h"
#include "reduce_inst.h"
#include "reshape_inst.h"
#include "strided_slice_inst.h"

using namespace cldnn;

void prepare_primitive_fusing_through::run(program& p) {
    GPU_DEBUG_IF(p.get_config().get_disable_post_ops_fusions() != 0)
    return;

    auto try_fuse_through = [&](program_node& node, bool allow_rank_change_for_conv1d) -> std::vector<program_node*> {
        // This function tries to fuse peer_node to first non reorder or reshape previous primitive.
        // It returns chain of primitives (reshapes and reorders) including potential fused_node (e.g. Conv, FC, etc)
        // at the end of vector.
        // There are some limitations:
        // 1. As for now we can fuse only through chain of reorders and reshapes primitives
        // 2. There are three types of supported primitives:
        //    - Quantize with per-tensor parameters
        //    - Eltwise with single scale value in constant buffer
        //    - Activation w/o additional buffers
        // 3. Paddings are not allowed for fused node
        bool changed_rank = false;
        auto can_raise_up_through = [&](program_node* node) {
            if (!node->is_type<reshape>() && !node->is_type<reorder>()) {
                return false;
            }

            if (node->get_dependencies().empty()) {
                return false;
            }

            if (node->get_users().size() > 1) {
                return false;
            }

            if (node->is_type<reorder>() && node->get_output_layout().data_type != node->get_input_layout(0).data_type) {
                return false;
            }

            // Not to fuse reshape after Reduce changing the order of un-reduced
            // axes. It is expected to be optimized out.
            if (node->is_type<reshape>() && node->get_dependencies().front().first->is_type<reduce>()) {
                return false;
            }

            // Not to raise up target node through reshape or reorder where the
            // size of dimension is changed (e.g. Unsqueeze or Squeeze)
            if (node->get_output_pshape().size() != node->get_input_pshape(0).size()) {
                if (allow_rank_change_for_conv1d && node->is_type<reshape>()) {
                    changed_rank = true;
                    return true;
                }
                return false;
            }
            return true;
        };

        std::vector<program_node*> pass_through;
        program_node* fuse_through = &node;
        pass_through.push_back(fuse_through);

        bool can_raise_up = can_raise_up_through(fuse_through);
        while (can_raise_up) {
            fuse_through = &fuse_through->get_dependency(0);
            can_raise_up = can_raise_up_through(fuse_through);
            pass_through.push_back(fuse_through);
        }

        if (changed_rank) {
            if (pass_through.empty()) {
                return {&node};
            }
            auto* target = pass_through.back();
            if (!target->is_type<paged_causal_conv1d>() || target->as<paged_causal_conv1d>().get_primitive()->dilation != 1 ||
                target->has_fused_primitives() || target->get_output_layout(0).format != format::bfyx ||
                !one_of(target->get_output_layout(0).data_type, {data_types::f16, data_types::f32})) {
                return {&node};
            }
        }

        return pass_through;
    };

    auto node_itr = p.get_processing_order().begin();
    while (node_itr != p.get_processing_order().end()) {
        auto* node = (*node_itr++);
        cldnn::program_node* input_node;

        if (node->is_output() || node->is_constant()) {
            continue;
        }

        bool allow_rank_change_for_conv1d = false;
        if (node->is_type<activation>()) {
            if (node->get_dependencies().size() > 1) {
                continue;
            }

            input_node = &node->get_dependency(0);
            allow_rank_change_for_conv1d = !node->as<activation>().get_primitive()->additional_params_input.is_valid() &&
                                           !node->has_fused_primitives() &&
                                           node->get_output_layout().data_type == input_node->get_output_layout().data_type;
        } else if (node->is_type<quantize>()) {
            auto& quantize_node = node->as<quantize>();

            if (!quantize_node.has_per_tensor_values() && !quantize_node.get_scale_shift_opt()) {
                continue;
            }

            input_node = &node->get_dependency(0);
        } else if (node->is_type<eltwise>()) {
            if (node->get_dependencies().size() != 2) {
                continue;
            }

            size_t second_input_idx = 0;
            bool has_constant_input = false;
            for (size_t i = 0; i < node->get_dependencies().size(); i++) {
                auto& dep = node->get_dependency(i);
                auto dep_layout = dep.get_output_layout();
                if (dep.is_constant() && dep_layout.is_static() && dep_layout.get_tensor() == cldnn::tensor(1)) {
                    second_input_idx = i ^ 1;
                    has_constant_input = true;
                    break;
                }
            }

            if (!has_constant_input) {
                continue;
            }

            input_node = &node->get_dependency(second_input_idx);
        } else {
            continue;
        }

        auto fuse_through_order = try_fuse_through(*input_node, allow_rank_change_for_conv1d);
        bool use_fuse_through = fuse_through_order.size() > 1;
        if (!use_fuse_through) {
            continue;
        }

        bool fused_node_has_multiple_users = fuse_through_order.back()->get_users().size() > 1;
        if (fused_node_has_multiple_users) {
            continue;
        }

        if (static_cast<bool>(node->get_output_layout().data_padding)) {
            continue;
        }

        auto* new_prev = fuse_through_order[fuse_through_order.size() - 1];
        auto* new_next = fuse_through_order[fuse_through_order.size() - 2];

        // For per-channel quantize, allow only when the fused target's output shape
        // matches the quantize's current input shape. This ensures per-channel
        // parameters remain correctly broadcast-aligned at the new position.
        if (node->is_type<quantize>() && !node->as<quantize>().has_per_tensor_values()) {
            auto target_shape = new_prev->get_output_layout().get_partial_shape();
            auto current_input_shape = node->get_input_layout(0).get_partial_shape();
            if ((target_shape != current_input_shape) || target_shape.is_dynamic() || current_input_shape.is_dynamic()) {
                continue;
            }
        }

        // Check broadcastable for fused eltwise's output
        if (node->is_type<eltwise>()) {
            auto out_shape = new_prev->get_output_layout().get_partial_shape();  // new_prev's layout became node's new layout after fusing
            auto in_shape = node->get_dependency(1).get_output_layout().get_partial_shape();
            if (!broadcastable(in_shape, out_shape, true, true)) {
                continue;
            }
        }

        if (new_prev->is_type<input_layout>() || new_prev->is_type<mutable_data>() || new_prev->is_type<quantize>()) {
            continue;
        }

        std::vector<cldnn::program_node*> dependencies;
        for (const auto& dep : node->get_dependencies()) {
            if (dep.first == input_node) {
                continue;
            }
            dependencies.push_back(dep.first);
        }

        for (auto* dep : dependencies) {
            program::remove_connection(*dep, *node);
        }

        p.move_node(*node, *new_prev, *new_next);

        for (auto* dep : dependencies) {
            program::add_connection(*dep, *node);
        }

        // Update node's layout and keep original data type
        auto target_dt = node->get_output_layout().data_type;
        layout new_node_layout = new_prev->get_output_layout();
        new_node_layout.data_type = target_dt;
        node->set_output_layout(new_node_layout, false);

        // Update intermediate nodes
        auto node_itr = std::next(fuse_through_order.rbegin());
        while (node_itr != fuse_through_order.rend()) {
            auto* itermediate_node = *node_itr++;

            if (itermediate_node->is_type<reorder>()) {
                // We can't modify reorder's output type directly, so replace old node with new one
                auto reorder_layout = itermediate_node->get_output_layout();
                reorder_layout.data_type = target_dt;
                auto r_prim = std::make_shared<reorder>(itermediate_node->id() + "_reorder_to_req_dt", itermediate_node->id(), reorder_layout);
                auto& new_reorder = p.get_or_create(r_prim);

                p.add_intermediate(new_reorder, *itermediate_node->get_users().front(), *itermediate_node);
                new_reorder.recalc_output_layout(false);

                p.add_optimized_primitive_info(itermediate_node->id());
                p.extract_and_remove(*itermediate_node);
            } else {
                itermediate_node->recalc_output_layout(false);
            }
        }
    }
}
