// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "assign_inst.h"
#include "inplace_proposal_guard.h"
#include "primitive_type_base.h"
#include <sstream>
#include <json_object.h>

namespace cldnn {
template <>
void primitive_type_base<assign>::propose_inplace_bindings(program_node& node) const {
    if (!node.get_dependencies().empty()) {
        inplace_proposal_guard::propose_view(node, 0, 0, binding_certainty::must_alias, offset_mode::zero, 0, exec_mode::run_kernel);
    }
}

template <>
std::vector<input_write_effect> primitive_type_base<assign>::get_input_write_effects(const program_node& node) const {
    if (!node.get_dependencies().empty()) {
        return {{0u, write_effect_kind::persistent_var_write, false}};
    }
    return {};
}
GPU_DEFINE_PRIMITIVE_TYPE_ID(assign)

assign_inst::typed_primitive_inst(network& network, const assign_node& node) :
    parent{network, node, false},
    memory_state::variable{node.get_primitive()->variable_id, node.get_primitive()->user_specified_type} {
}

layout assign_inst::calc_output_layout(const assign_node& node, kernel_impl_params const& impl_param) {
    return impl_param.typed_desc<assign>()->output_layout;
}

std::string assign_inst::to_string(const assign_node& node) {
    auto node_info = node.desc_to_json();
    json_composite assign_info;
    assign_info.add("input id", node.input().id());
    assign_info.add("variable id", node.get_primitive()->variable_id);
    node_info->add("assign info", assign_info);
    std::stringstream primitive_description;
    node_info->dump(primitive_description);
    return primitive_description.str();
}

void assign_inst::on_execute() {
    _outputs[0] = input_memory_ptr(0);
    note_output_state(0, port_mem_state::aliased_borrowed, dependencies().front().first, static_cast<size_t>(dependencies().front().second));
}
} // namespace cldnn
