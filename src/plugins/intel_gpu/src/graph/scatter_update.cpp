// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "scatter_update_inst.h"

#include "primitive_type_base.h"
#include "json_object.h"
#include "inplace_proposal_guard.h"
#include "program_node.h"
#include <string>

namespace cldnn {

namespace scatter_nocopy {
bool enabled(const program_node& node) {
    const auto& prog = node.get_program();
    const auto& cfg = prog.get_config();
    return cfg.get_enable_scatter_inplace_nocopy() && cfg.get_enable_inplace_conflict_resolution() && cfg.get_queue_type() == QueueTypes::in_order &&
           !prog.is_body_program() && !prog.is_internal_program();
}

bool spec_active(const program_node& node) {
    if (!enabled(node) || node.is_output() || node.get_outputs_count() != 1) {
        return false;
    }
    const auto& spec = node.get_port_binding(0);
    return spec.relation == alias_relation::overwrite_optional && spec.certainty != binding_certainty::own_storage &&
           spec.anchor == provider_anchor::input_dep && spec.edge_idx == 0;
}

bool wanted(const primitive_inst& inst) {
    const auto& node = inst.get_node();
    if (!spec_active(node)) {
        return false;
    }
    const auto* params = inst.get_impl_params();
    if (params == nullptr || params->has_fused_primitives() || params->input_layouts.empty() || params->output_layouts.empty()) {
        return false;
    }
    if (inst.get_impl() == nullptr || inst.get_impl()->is_cpu()) {
        return false;
    }
    if (!params->get_input_layout(0).is_static() || !params->get_output_layout(0).is_static() ||
        !(params->get_input_layout(0) == params->get_output_layout(0))) {
        return false;
    }
    // the queue the instance really runs on (enabled() only sees the configured type; an external out-of-order queue can be passed in)
    if (inst.get_network().get_stream().get_queue_type() != QueueTypes::in_order) {
        return false;
    }
    return inst.dep_memory_ptr(0) != nullptr;
}

bool skip_copy(const primitive_inst& inst) {
    if (!wanted(inst) || inst.outputs_memory_count() == 0) {
        return false;
    }
    const auto out = inst.output_memory_ptr(0);
    const auto dep = inst.dep_memory_ptr(0);
    return out != nullptr && dep != nullptr && inst.get_network().get_engine().is_the_same_buffer(*out, *dep);
}

bool propose(program_node& node, bool reduction_is_none) {
    if (!reduction_is_none || !enabled(node) || !node.is_dynamic() || !node.is_runtime_skippable() || node.is_output() || node.has_fused_primitives() ||
        node.get_dependencies().size() < 3 || node.get_outputs_count() != 1 || node.get_dependency_with_port(0).second != 0) {
        return false;
    }
    // only on top of the conditional-skip view that mark_runtime_skippable_nodes proposed (same format/dtype, no padding, not an output)
    const auto& cur = node.get_port_binding(0);
    if (cur.certainty != binding_certainty::may_alias || cur.relation != alias_relation::view || cur.anchor != provider_anchor::input_dep ||
        cur.edge_idx != 0 || cur.off_mode != offset_mode::zero) {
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
    // keep the conditional-skip execution mode (the empty-update round stays a view); allow_empty_noop_view restores the view when war_safe vetoes
    return inplace_proposal_guard::propose_overwrite(node, 0, 0, binding_certainty::may_alias, alias_relation::overwrite_optional,
                                                     exec_mode::conditional_skip, true);
}
}  // namespace scatter_nocopy

template <>
void primitive_type_base<scatter_update>::propose_inplace_bindings(program_node& node) const {
    scatter_nocopy::propose(node, true);
}
GPU_DEFINE_PRIMITIVE_TYPE_ID(scatter_update)

layout scatter_update_inst::calc_output_layout(scatter_update_node const& node, kernel_impl_params const& impl_param) {
    auto desc = impl_param.typed_desc<scatter_update>();

    auto input_layout = impl_param.get_input_layout();

    auto output_shape = input_layout.get_tensor();
    auto input_format = input_layout.format;
    auto output_type = input_layout.data_type;

    if (impl_param.has_fused_primitives()) {
        output_type = impl_param.get_output_element_type();
    }

    return layout{output_type, input_format, output_shape};
}

std::string scatter_update_inst::to_string(scatter_update_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();
    auto& input = node.input();

    std::stringstream primitive_description;

    json_composite scatter_update_info;
    scatter_update_info.add("input id", input.id());
    scatter_update_info.add("axis", desc->axis);

    node_info->add("scatter_update info", scatter_update_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

scatter_update_inst::typed_primitive_inst(network& network, scatter_update_node const& node) : parent(network, node) {
    update_output_memory();
}

void scatter_update_inst::on_execute() {
    update_output_memory();
}

void scatter_update_inst::update_output_memory() {
    if (!can_be_optimized()) {
        // UIA-2b-scatter: no-op unless enable_scatter_inplace_nocopy is on and the compiled contract of port 0 is overwrite_optional
        scatter_nocopy_update_output_memory(*this);
        return;
    }
    if (is_output() || _impl_params->is_dynamic()) {
        return;
    }

    if (!_outputs.empty() && static_cast<bool>(_outputs[0])
        && _network.get_engine().is_the_same_buffer(output_memory(), input_memory())
        && output_memory().get_layout().identical(_impl_params->get_output_layout())) {
        return;
    }

    if (_node != nullptr) {
        build_deps();
    }

    if (input_memory_ptr() == nullptr) {
        return;
    }

    if (_outputs.empty())
        _outputs.resize(1);
    bind_output_alias_of_input(0, 0, _impl_params->get_output_layout());
    _mem_allocated = false;
}
}  // namespace cldnn
