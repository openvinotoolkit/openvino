// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "lora_inst.h"
#include "inplace_proposal_guard.h"
#include "primitive_type_base.h"
#include "program_helpers.h"
#include "shape_of_inst.h"
#include "json_object.h"

namespace cldnn {
template <>
void primitive_type_base<lora>::propose_inplace_bindings(program_node& node) const {
    if (node.is_output() || node.get_dependencies().empty()) {
        return;
    }
    if (!node.has_fused_primitives()) {
        if (!node.is_dynamic()) {
            inplace_proposal_guard::propose_view(node, 0, 0, binding_certainty::may_alias, offset_mode::zero, 0, exec_mode::run_kernel);
        }
        return;
    }
    if (node.get_program().get_config().get_queue_type() != QueueTypes::in_order) {
        return;
    }
    if (node.get_dependency_with_port(0).second != 0) {
        return;
    }
    const auto* dep0 = &node.get_dependency(0);
    size_t reads_of_dep0 = 0;
    for (const auto& d : node.get_dependencies()) {
        if (d.first == dep0) {
            ++reads_of_dep0;
        }
    }
    if (reads_of_dep0 != 1) {
        return;
    }
    inplace_proposal_guard::propose_overwrite(node,
                                              0,
                                              0,
                                              binding_certainty::may_alias,
                                              alias_relation::overwrite_optional,
                                              exec_mode::run_kernel);
}
GPU_DEFINE_PRIMITIVE_TYPE_ID(lora);

namespace {
bool can_empty_lora_with_fused_ops_alias_input0(const lora_node& node, const kernel_impl_params& params) {
    if (node.get_program().get_config().get_queue_type() != QueueTypes::in_order) {
        return false;
    }
    if (params.get_input_layout(0) != params.get_output_layout(0)) {
        return false;
    }
    if (node.get_dependencies().empty() || node.get_dependency_with_port(0).second != 0) {
        return false;
    }
    if (onednn_eltwise_fusing_helpers::forward_view_chain_is_visible_or_concat_slot(node)) {
        return false;
    }
    const auto* dep0 = &node.get_dependency(0);
    size_t reads_of_dep0 = 0;
    for (const auto& d : node.get_dependencies()) {
        if (d.first == dep0) {
            ++reads_of_dep0;
        }
    }
    if (reads_of_dep0 != 1) {
        return false;
    }
    const program_node* cur = dep0;
    while (true) {
        if (program_helpers::is_or_becomes_output(*cur) || program_helpers::is_external_buffer_root(*cur) ||
            program_helpers::in_place_concat_holder_of(*cur) != nullptr || cur->is_in_shape_of_subgraph()) {
            return false;
        }
        const bool cur_is_cpu = cur->get_selected_impl() ? cur->get_selected_impl()->is_cpu()
                                                         : cur->get_preferred_impl_type() == impl_types::cpu;
        if (cur_is_cpu) {
            return false;
        }
        size_t non_shape_of_users = 0;
        for (const auto* u : cur->get_users()) {
            if (!u->is_type<shape_of>()) {
                ++non_shape_of_users;
            }
        }
        if (non_shape_of_users != 1) {
            return false;
        }
        if (!program_helpers::is_buffer_view_of_input0(*cur, program_helpers::view_resolution::settled_only)) {
            break;
        }
        if (cur->get_dependencies().empty() || cur->get_dependency_with_port(0).second != 0) {
            return false;
        }
        cur = &cur->get_dependency(0);
    }
    return true;
}
}  // namespace

std::string lora_inst::to_string(const lora_node& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    json_composite lora_info;
    lora_info.add("main_input", node.input().id());
    lora_info.add("lora_input", node.input(1).id());
    lora_info.add("state_a", node.input(2).id());
    lora_info.add("state_alpha", node.input(3).id());
    lora_info.add("state_b", node.input(4).id());
    lora_info.add("lora_count", (node.get_inputs_count() - 2ul) / 3ul);

    node_info->add("lora_info", lora_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

void lora_inst::on_execute() {
    update_output_memory();
}

void lora_inst::update_output_memory() {
    if (is_output()) {
        return;
    }

    const size_t lora_inputs_end = std::min(_impl_params->desc->input_size(), _impl_params->input_layouts.size());
    bool is_empty_lora = lora_inputs_end > 2;
    for (size_t i = 2; i < lora_inputs_end; ++i) {
        is_empty_lora &= _impl_params->get_input_layout(i).count() == 0;
    }

    if (_node != nullptr) {
        build_deps();
    }

    bool can_alias_input = is_empty_lora && input_memory_ptr() != nullptr;
    if (can_alias_input && _node != nullptr && get_node().has_fused_primitives()) {
        const auto& spec = get_node().get_port_binding(0);
        if (spec.relation == alias_relation::overwrite_optional) {
            can_alias_input = _impl_params->get_input_layout(0) == _impl_params->get_output_layout(0);
        } else {
            // If vetoed by resolve_all_inplace_conflicts (spec reset to own_storage), forbid in-place overwrite.
            // Fallback to local structural check only on unoptimized hand-built test graphs that never ran propose_inplace_bindings.
            const bool compiled_pipeline = get_node().get_program().get_inplace_conflict_report() != nullptr ||
                                           get_node().get_program().is_loaded_from_cache();
            can_alias_input = !compiled_pipeline && can_empty_lora_with_fused_ops_alias_input0(get_node(), *_impl_params);
        }
    }

    if (!can_alias_input) {
        if (static_cast<bool>(_outputs[0]) && input_memory_ptr() != nullptr &&
            _network.get_engine().is_the_same_buffer(output_memory(), input_memory())) {
            _mem_allocated = false;
            clear_output_memory();
            _outputs = allocate_outputs(nullptr, false, is_dynamic());
            _mem_allocated = true;
            set_flag(ExecutionFlags::MEMORY_CHANGED);
            set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
            set_arguments();
        }
        return;
    }

    if (static_cast<bool>(_outputs[0]) && _network.get_engine().is_the_same_buffer(output_memory(), input_memory()) &&
        output_memory().get_layout().identical(_impl_params->get_output_layout())) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << id() << " : update_output_memory with mem of input " << get_node().get_dependency(0).id()
                           << " : " << input_memory_ptr()->buffer_ptr() << std::endl;

    // Can_be_optimized nodes are allocating from memory_pool too. In this case,
    // we need release the legacy output memory from memory pool explicitly.
    if (_mem_allocated && static_cast<bool>(_outputs[0]) &&
        _node->get_program().get_config().get_enable_memory_pool()) {
        _network.get_memory_pool().release_memory(_outputs[0].get(), _node->get_unique_id(), _node->id(), _network.get_id());
    }

    _outputs[0] = _network.get_engine().reinterpret_buffer(*input_memory_ptr(), _impl_params->get_output_layout());
    _mem_allocated = false;
    set_flag(ExecutionFlags::MEMORY_CHANGED);
    set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
    if (!can_be_optimized()) {
        set_arguments();
    }
}

lora_inst::typed_primitive_inst(network& network, const lora_node& node) : parent(network, node) {}

}  // namespace cldnn
