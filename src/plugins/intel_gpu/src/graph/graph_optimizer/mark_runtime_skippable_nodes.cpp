// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <unordered_set>

#include "assign_inst.h"
#include "broadcast_inst.h"
#include "concatenation_inst.h"
#include "condition_inst.h"
#include "crop_inst.h"
#include "data_inst.h"
#include "dynamic_quantize_inst.h"
#include "gather_inst.h"
#include "gemm_inst.h"
#include "input_layout_inst.h"
#include "kv_cache_inst.h"
#include "loop_inst.h"
#include "lora_inst.h"
#include "mutable_data_inst.h"
#include "non_max_suppression_inst.h"
#include "non_zero_inst.h"
#include "pass_manager.h"
#include "permute_inst.h"
#include "program_helpers.h"
#include "read_value_inst.h"
#include "reorder_inst.h"
#include "resample_inst.h"
#include "reshape_inst.h"
#include "scatter_elements_update_inst.h"
#include "scatter_nd_update_inst.h"
#include "scatter_update_inst.h"
#include "shape_of_inst.h"
#include "stateless_kv_inst.h"
#include "strided_slice_inst.h"
#include "unique_inst.hpp"

using namespace cldnn;

void mark_runtime_skippable_nodes::run(program& p) {
    auto itr = p.get_processing_order().begin();

    while (itr != p.get_processing_order().end()) {
        const auto& node = *itr++;
        // Set gathers that might be skipped at runtime as can_be_optimized.
        // If not set, memory dependency will not work for the nodes that are skipped at runtime
        if (node->is_type<data>() || node->is_constant()) {
            continue;
        }

        std::function<bool(const program_node& node)> all_users_are_shape_of = [&](const program_node& node) {
            if (node.is_input() || node.is_output()) {
                return false;
            }
            const auto& users = node.get_users();
            return std::all_of(users.begin(), users.end(), [](const auto& u) {
                return u->template is_type<shape_of>();
            });
        };

        if (all_users_are_shape_of(*node) &&
            // primitives that should be executed to know output shapes
            !node->is_type<gather_nonzero>() && !node->is_type<unique_gather>() && !node->is_type<non_max_suppression_gather>()) {
            // always to skip, no runtime execution
            node->can_be_optimized(true);
            GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node->id() << " has only shape_of as users. Set can_be_optimized always"
                                   << std::endl;
            continue;
        }

        program_helpers::do_for_types<gather>(*node, [](gather_node& node) {
            // Check pattern
            auto impl_params = node.get_kernel_impl_params();
            if (node.has_fused_primitives() || (impl_params->get_input_layout(0).data_type != impl_params->get_output_layout().data_type) ||
                node.get_dependency(1).is_constant() || node.get_dependency(1).is_type<data>()) {
                return;
            }
            auto idx_rank = impl_params->get_input_layout(1).get_partial_shape().size();

            if (idx_rank != 1) {
                return;
            }
            if (node.is_dynamic()) {
                auto axis = impl_params->typed_desc<gather>()->axis;
                if (impl_params->get_input_layout(0).get_partial_shape()[axis] == -1 || impl_params->get_input_layout(1).get_partial_shape()[0] == -1 ||
                    impl_params->get_input_layout(0).get_partial_shape()[axis] == impl_params->get_input_layout(1).get_partial_shape()[0]) {
                    // May be skipped
                    node.can_be_optimized(true);
                    // Set runtime skippable only when the node is set as can_be_optimized finally.
                    node.set_runtime_skippable(true);
                    GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
                }
            }
        });

        program_helpers::do_for_types<permute>(*node, [](permute_node& node) {
            // if node is already optimized at compilation time, do not handle at runtime
            if (node.can_be_optimized()) {
                return;
            }
            auto impl_params = node.get_kernel_impl_params();
            if (node.is_output() || node.has_fused_primitives() || (impl_params->get_input_layout(0).data_type != impl_params->get_output_layout().data_type) ||
                impl_params->get_input_layout(0).data_padding.is_dynamic()) {
                return;
            }

            // TODO: For now, all permutes with dynamic shape are applied.
            //       A more detailed pattern will need to be applied later
            if (node.is_dynamic()) {
                if (node.get_dependency(0).is_type<kv_cache>()) {
                    return;
                }
                // If the user is concatenation, priority should be given to in place concat optimization at runtime
                if (node.have_user_with_type<concatenation>() && node.get_users().size() == 1) {
                    return;
                }
                node.can_be_optimized(true);
                // Set runtime skippable only when the node is set as can_be_optimized finally.
                node.set_runtime_skippable(true);
                GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
            }
        });

        program_helpers::do_for_types<strided_slice>(*node, [](strided_slice_node& node) {
            auto impl_params = node.get_kernel_impl_params();
            if (node.is_output() || node.has_fused_primitives() || (impl_params->get_input_layout(0).format != impl_params->get_output_layout().format) ||
                (impl_params->get_input_layout(0).data_type != impl_params->get_output_layout().data_type)) {
                return;
            }

            // If the user is an in-place concatenation, priority should be given to the in place concat optimization.
            // Concat in-place is decided earlier and already counts on strided_slice writing into the concat buffer.
            if (!node.is_dynamic()) {
                for (const auto* user : node.get_users()) {
                    if (user->is_type<concatenation>() && user->can_be_optimized()) {
                        return;
                    }
                }
            }

            auto prim = impl_params->typed_desc<strided_slice>();
            auto begin = prim->begin;
            auto strides = prim->strides;
            // Runtime strides may reverse the input without changing its shape.
            if (strides.empty()) {
                return;
            }
            auto begin_mask = prim->begin_mask;
            if (prim->end_mask.empty() || !prim->new_axis_mask.empty() || !prim->shrink_axis_mask.empty() || !prim->ellipsis_mask.empty() ||
                (!all_zeroes(begin) && !all_ones(begin_mask)) || !all_ones(strides)) {
                return;
            }

            auto end = prim->end;
            auto end_mask = prim->end_mask;
            auto in_ps = impl_params->get_input_layout(0).get_partial_shape();
            bool is_valid = false;
            bool is_equal_size = (end.size() == end_mask.size());
            for (size_t i = 0; i < end.size(); i++) {
                if ((is_equal_size && end_mask[i] == 1) || (in_ps[i].is_static() && end[i] == in_ps[i].get_length())) {
                    is_valid = true;
                } else {
                    is_valid = false;
                    break;
                }
            }
            if (!end.empty() && !is_valid) {
                return;
            }
            node.can_be_optimized(true);
            // Set runtime skippable only when the node is set as can_be_optimized finally.
            node.set_runtime_skippable(true);
            GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
        });

        program_helpers::do_for_types<broadcast>(*node, [](broadcast_node& node) {
            auto impl_params = node.get_kernel_impl_params();
            if (node.is_output() || node.has_fused_primitives() || (impl_params->get_input_layout(0).format != impl_params->get_output_layout().format) ||
                (impl_params->get_input_layout(0).data_type != impl_params->get_output_layout().data_type)) {
                return;
            }

            if (node.is_dynamic()) {
                // If the user is reorder, it could be fused to broadcast in the remove_redundant_reorders pass.
                // In this case, broadcast can not be optimized due to different input and output shapes.
                if (node.have_user_with_type<reorder>() && node.get_users().size() == 1) {
                    return;
                }

                // Check if the size of rank is different, or if one of static dimensions has different size
                auto input_pshape = impl_params->get_input_layout(0).get_partial_shape();
                auto output_pshape = impl_params->get_output_layout().get_partial_shape();

                if (input_pshape.rank().is_static() && output_pshape.rank().is_static()) {
                    if (input_pshape.size() != output_pshape.size()) {
                        return;
                    }

                    auto input_pdim = input_pshape.begin();
                    auto output_pdim = output_pshape.begin();
                    while (input_pdim != input_pshape.end()) {
                        if (input_pdim->is_static() && output_pdim->is_static()) {
                            if (input_pdim->get_max_length() != output_pdim->get_max_length()) {
                                return;
                            }
                        }

                        input_pdim++;
                        output_pdim++;
                    }
                }

                node.can_be_optimized(true);
                // Set runtime skippable only when the node is set as can_be_optimized finally.
                node.set_runtime_skippable(true);
                GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
            }
        });

        program_helpers::do_for_types<reorder>(*node, [](reorder_node& node) {
            auto impl_params = node.get_kernel_impl_params();

            if ((node.is_output() && node.get_dependency(0).is_input()) || node.has_fused_primitives() ||
                (impl_params->get_input_layout(0).format != impl_params->get_output_layout().format) ||
                (impl_params->get_input_layout(0).data_type != impl_params->get_output_layout().data_type) ||
                (impl_params->get_input_layout(0).data_padding != impl_params->get_output_layout().data_padding)) {
                return;
            }

            if (node.is_dynamic()) {
                if (!node.is_output() && node.get_users().size() != 1) {
                    return;
                }

                // If the user is concatenation with 1 user and the concat is optimized, priority should be given to in place concat optimization at runtime
                if (node.have_user_with_type<concatenation>() && node.get_users().front()->can_be_optimized()) {
                    return;
                }

                node.can_be_optimized(true);
                // Set runtime skippable only when the node is set as can_be_optimized finally.
                node.set_runtime_skippable(true);
                GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
            }
        });

        program_helpers::do_for_types<scatter_elements_update>(*node, [](scatter_elements_update_node& node) {
            auto impl_params = node.get_kernel_impl_params();

            if ((node.is_output() && node.get_dependency(0).is_input()) || node.has_fused_primitives() ||
                (impl_params->get_input_layout(0).format != impl_params->get_output_layout().format) ||
                (impl_params->get_input_layout(0).data_type != impl_params->get_output_layout().data_type)) {
                return;
            }

            if (node.is_dynamic()) {
                node.can_be_optimized(true);
                // Set runtime skippable only when the node is set as can_be_optimized finally.
                node.set_runtime_skippable(true);
                GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
            }
        });

        program_helpers::do_for_types<scatter_update>(*node, [](scatter_update_node& node) {
            auto impl_params = node.get_kernel_impl_params();

            if ((node.is_output() && node.get_dependency(0).is_input()) || node.has_fused_primitives() ||
                (impl_params->get_input_layout(0).format != impl_params->get_output_layout().format) ||
                (impl_params->get_input_layout(0).data_type != impl_params->get_output_layout().data_type)) {
                return;
            }

            if (node.is_dynamic()) {
                node.can_be_optimized(true);
                // Set runtime skippable only when the node is set as can_be_optimized finally.
                node.set_runtime_skippable(true);
                GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
            }
        });

        program_helpers::do_for_types<scatter_nd_update>(*node, [](scatter_nd_update_node& node) {
            auto impl_params = node.get_kernel_impl_params();

            if ((node.is_output() && node.get_dependency(0).is_input()) || node.has_fused_primitives() ||
                (impl_params->get_input_layout(0).format != impl_params->get_output_layout().format) ||
                (impl_params->get_input_layout(0).data_type != impl_params->get_output_layout().data_type)) {
                return;
            }

            if (node.is_dynamic()) {
                node.can_be_optimized(true);
                // Set runtime skippable only when the node is set as can_be_optimized finally.
                node.set_runtime_skippable(true);
                GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
            }
        });

        program_helpers::do_for_types<dynamic_quantize>(*node, [](dynamic_quantize_node& node) {
            auto impl_params = node.get_kernel_impl_params();

            if ((node.is_output() && node.get_dependency(0).is_input()) || node.has_fused_primitives() ||
                (impl_params->get_input_layout(0).format != impl_params->get_output_layout().format)) {
                return;
            }

            if (node.is_dynamic()) {
                node.can_be_optimized(true);
                // Set runtime skippable only when the node is set as can_be_optimized finally.
                node.set_runtime_skippable(true);
                GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
            }
        });

        program_helpers::do_for_types<lora>(*node, [](lora_node& node) {
            // Dynamic LoRA can always potentially be with empty adapters
            if (node.is_dynamic() && !node.has_fused_primitives()) {
                node.can_be_optimized(true);
                node.set_runtime_skippable(true);
                GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
            }
        });

        program_helpers::do_for_types<resample>(*node, [](resample_node& node) {
            // F8: an output must own its buffer, as for the other skippable types.
            // resample_inst::update_output_memory re-aliases _outputs[0] to the input on every execution, which discards
            // a buffer bound via set_output_memory (plugin host outputs are rescued by the copy-back in sync_infer_request;
            // remote outputs and direct set_output_memory callers are not).
            if (node.is_output()) {
                return;
            }
            // F8 (as F3): a static in-place concat predecessor writes into the concat buffer; skipping it would leave
            // the slot unwritten.
            if (!node.is_dynamic()) {
                for (const auto* user : node.get_users()) {
                    if (user->is_type<concatenation>() && user->can_be_optimized()) {
                        return;
                    }
                }
            }
            // try to skip resample when inpu/ouput are same
            auto impl_params = node.get_kernel_impl_params();
            auto prim = impl_params->typed_desc<resample>();
            bool can_be_optimized = all_zeroes(prim->pads_begin) && all_zeroes(prim->pads_end);
            // for dynamic case, postpone the judgement to runtime
            // for static case, judge if input/output are same here.
            if (!node.is_dynamic()) {
                can_be_optimized = node.get_input_layout(0) == node.get_output_layout(false);
            }
            if (!node.has_fused_primitives() && can_be_optimized) {
                node.can_be_optimized(true);
                node.set_runtime_skippable(true);
                GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id() << " can_be_optimized" << std::endl;
            }
        });
    }

    // Mark eligible unoptimized dynamic Split/VariadicSplit crops for runtime zero-copy contiguous USM subbuffer
    // bypass (e.g. Decode T == 1 where all outer dims before crop_axis have extent 1). Run after the loop above so
    // all upstream/downstream is_runtime_skippable() flags are already finalized.
    GPU_DEBUG_IF(p.get_config().get_disable_runtime_buffer_fusing()) {
        return;
    }
    if (!p.is_body_program() && p.get_engine().supports_allocation(allocation_type::usm_device) &&
        p.get_engine().use_unified_shared_memory()) {
        for (auto* node_ptr : p.get_processing_order()) {
            if (!node_ptr->is_type<crop>()) {
                continue;
            }
            auto& node = node_ptr->as<crop>();
            if (!node.is_dynamic() || node.is_runtime_skippable() || node.is_output() ||
                node.is_input() || node.is_constant() || node.is_in_shape_of_subgraph() ||
                node.get_primitive()->is_shape_of_subgraph_root || node.has_fused_primitives() ||
                node.get_dependencies().empty() || node.get_users().empty()) {
                continue;
            }

            const auto prim = node.get_primitive();
            if (prim->op_mode != crop_ngraph_op_mode::split && prim->op_mode != crop_ngraph_op_mode::variadic_split) {
                continue;
            }
            if (prim->axis < 0 || (node.get_dependencies().size() > 1 && !node.get_dependency(1).is_constant())) {
                continue;
            }
            if (prim->op_mode == crop_ngraph_op_mode::variadic_split &&
                (node.get_dependencies().size() <= 2 || !node.get_dependency(2).is_constant())) {
                continue;
            }

            const layout in_lay = node.get_input_layout(0);
            const layout out_lay = node.get_output_layout(false, 0);
            const bool has_zero_dynamic_output_padding =
                !out_lay.data_padding && out_lay.data_padding.is_dynamic();
            if (in_lay.format != format::bfyx || out_lay.format != format::bfyx ||
                in_lay.data_type != out_lay.data_type ||
                !cldnn::one_of(in_lay.data_type,
                               {data_types::f16, data_types::bf16, data_types::f32, data_types::i8, data_types::u8, data_types::i32}) ||
                in_lay.data_padding || in_lay.data_padding.is_dynamic() ||
                (out_lay.data_padding || (out_lay.data_padding.is_dynamic() && !has_zero_dynamic_output_padding))) {
                continue;
            }

            const auto& in_ps = in_lay.get_partial_shape();
            const auto& out_ps = out_lay.get_partial_shape();
            if (!in_ps.rank().is_static() || !out_ps.rank().is_static() ||
                in_ps.size() != out_ps.size() || in_ps.size() < 2 || in_ps.size() > 4) {
                continue;
            }
            const int64_t rank = static_cast<int64_t>(in_ps.size());
            if (prim->axis >= rank) {
                continue;
            }

            bool outer_can_be_unit = true;
            for (int64_t d = 0; d < prim->axis; ++d) {
                if (in_ps[d].is_static() && in_ps[d].get_length() != 1) {
                    outer_can_be_unit = false;
                    break;
                }
            }
            if (!outer_can_be_unit || !out_ps[prim->axis].is_static() || out_ps[prim->axis].get_length() <= 0) {
                continue;
            }

            size_t slice_elems = static_cast<size_t>(out_ps[prim->axis].get_length());
            bool inner_static_match = true;
            for (int64_t d = prim->axis + 1; d < rank; ++d) {
                if (!in_ps[d].is_static() || !out_ps[d].is_static() ||
                    in_ps[d].get_length() != out_ps[d].get_length() || out_ps[d].get_length() <= 0) {
                    inner_static_match = false;
                    break;
                }
                slice_elems *= static_cast<size_t>(out_ps[d].get_length());
            }
            if (!inner_static_match) {
                continue;
            }

            const size_t slice_bytes = slice_elems * data_type_traits::size_of(out_lay.data_type);
            if (slice_bytes == 0 || (slice_bytes % 16) != 0) {
                continue;
            }

            const program_node* root_dep = &node.get_dependency(0);
            bool valid_reshape_chain = true;
            while (root_dep->is_type<reshape>() && root_dep->can_be_optimized() &&
                   !root_dep->is_output() && root_dep->get_dependencies().size() >= 1) {
                const auto& rl = root_dep->get_input_layout(0);
                if (rl.format != format::bfyx || rl.data_type != in_lay.data_type ||
                    rl.data_padding || rl.data_padding.is_dynamic()) {
                    valid_reshape_chain = false;
                    break;
                }
                root_dep = &root_dep->get_dependency(0);
            }
            if (!valid_reshape_chain) {
                continue;
            }

            if (root_dep->is_input() || root_dep->is_output() || root_dep->is_constant() || root_dep->is_in_shape_of_subgraph() ||
                root_dep->can_be_optimized() || root_dep->is_runtime_skippable() ||
                root_dep->is_type<input_layout>() || root_dep->is_type<data>() || root_dep->is_type<mutable_data>() ||
                root_dep->is_type<read_value>() || root_dep->is_type<assign>() || root_dep->is_type<kv_cache>() ||
                root_dep->is_type<stateless_kv>() || root_dep->is_type<loop>() || root_dep->is_type<condition>() ||
                (root_dep->is_type<concatenation>() && (root_dep->can_be_optimized() || root_dep->is_runtime_skippable())) ||
                root_dep->is_type<crop>()) {
                continue;
            }

            std::unordered_set<const program_node*> visited_users;
            std::function<bool(const program_node&)> check_consumers = [&](const program_node& cur) -> bool {
                if (cur.get_users().empty()) {
                    return false;
                }
                for (const auto* u : cur.get_users()) {
                    if (u->is_output() || u->is_in_shape_of_subgraph() || u->is_shape_infer_dep() ||
                        u->get_primitive()->is_shape_of_subgraph_root ||
                        u->get_preferred_impl_type() == impl_types::cpu ||
                        u->is_type<kv_cache>() || u->is_type<stateless_kv>() || u->is_type<assign>() ||
                        u->is_type<read_value>() || u->is_type<mutable_data>() || u->is_type<loop>() ||
                        u->is_type<condition>() || u->is_type<lora>() || u->is_type<crop>() ||
                        u->is_type<scatter_update>() || u->is_type<scatter_nd_update>() ||
                        u->is_type<scatter_elements_update>() ||
                        (u->is_type<concatenation>() && (u->can_be_optimized() || u->is_runtime_skippable()))) {
                        return false;
                    }
                    if (!u->is_dynamic() && u->get_preferred_impl_type() == impl_types::onednn) {
                        const auto reused_idx = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*u);
                        if (reused_idx >= 0 && static_cast<size_t>(reused_idx) < u->get_dependencies().size() &&
                            &u->get_dependency(static_cast<size_t>(reused_idx)) == &cur) {
                            return false;
                        }
                    }
                    const bool is_identity_reorder =
                        u->is_type<reorder>() && !u->get_dependencies().empty() && u->is_valid_output_layout(0) &&
                        u->get_input_layout(0).data_type == u->get_output_layout(0).data_type &&
                        u->get_input_layout(0).format == u->get_output_layout(0).format;
                    if (u->can_be_optimized() || u->is_runtime_skippable() || is_identity_reorder) {
                        if (visited_users.insert(u).second && !check_consumers(*u)) {
                            return false;
                        }
                    }
                }
                return true;
            };
            if (!check_consumers(node)) {
                continue;
            }

            if (has_zero_dynamic_output_padding) {
                auto unpadded_layout = out_lay;
                unpadded_layout.data_padding = padding();
                node.set_output_layout(unpadded_layout, false);
            }
            node.can_be_optimized(false);
            node.set_runtime_skippable(false);
            node.set_runtime_contiguous_subbuffer(true);
            GPU_DEBUG_TRACE_DETAIL << "[mark_runtime_skippable_nodes] : " << node.id()
                                   << " can_runtime_contiguous_subbuffer" << std::endl;
        }
    }
}
