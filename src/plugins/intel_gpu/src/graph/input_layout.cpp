// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "input_layout_inst.h"
#include "program_helpers.h"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "primitive_type_base.h"
#include "intel_gpu/runtime/memory.hpp"
#include "json_object.h"
#include <string>
#include <memory>
#include <algorithm>

namespace {

bool requires_eager_input_allocation(const cldnn::input_layout_node& node) {
    if (node.is_dynamic()) {
        return false;
    }

    const auto& out_layout = node.get_output_layout();

    // Scalars assume input memory is always materialized. Blocked inputs still have
    // initialization paths that depend on an eager placeholder allocation.
    return out_layout.count() <= 1 || cldnn::format::is_blocked(out_layout.format);
}
}  // namespace

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(input_layout)

input_layout_node::typed_program_node(const std::shared_ptr<input_layout> dprim, program& prog) : parent(dprim, prog) {
    can_share_buffer(false);
}

input_layout_inst::typed_primitive_inst(network& network, const input_layout_node& node)
    : parent(network, node, /*allocate_mem*/ requires_eager_input_allocation(node)) {
    _has_valid_input = false;                          // by default input for 'input_layout' is invalid as long as user doesn't call set_data
}

event::ptr input_layout_inst::set_data(memory::ptr mem, bool need_to_check_memory_to_set) {
    auto ol = get_node_output_layout();

    bool empty_mem = mem->size() == 0 && (ol.is_dynamic() || ol.count() == 0);
    if (!empty_mem && need_to_check_memory_to_set) {
        check_memory_compatibility(*mem, ol);
    }

    event::ptr ev = nullptr;
    auto& engine = get_network().get_engine();
    auto& stream = get_network().get_stream();

    // Allow to set dummy simple_attached_memory empty tensor as network input
    if (mem->is_allocated_by(engine) || mem->get_layout().count() == 0) {
        if (_outputs.empty()) {
            _outputs.resize(1);
        }
        if (_max_output_layout_count.empty()) {
            _max_output_layout_count.resize(1);
        }

        // Do not use set_output_memory() for externally-owned memory here.
        // The same device buffer can be rebound with a different logical layout,
        // and primitive_inst::set_output_memory() short-circuits on buffer identity.
        // That keeps a stale memory object/layout on input_layout and breaks
        // dynamic stateful flows that feed previous outputs back as inputs.
        _outputs[0] = mem;
        _max_output_layout_count[0] = mem->get_layout().get_linear_size();
    } else {
        if (_outputs.empty()) {
            _outputs.resize(1);
        }
        // Only allocate if needed and not already large enough
        if (!_outputs[0] || _outputs[0]->size() < mem->size()) {
            set_output_memory(engine.allocate_memory(mem->get_layout(), engine.get_preferred_memory_allocation_type(), false), false);
        }
        mem_lock<uint8_t> src(mem, stream);
        ev = _outputs[0]->copy_from(stream, src.data(), false);
    }
    // A static oneDNN fused destination can still alias the input's build-time
    // placeholder. Refresh it after set_data binds the actual input allocation.
    if (!get_node().is_dynamic() && !_outputs.empty() && _outputs[0]) {
        for (const auto* user : get_node().get_users()) {
            if (user->is_dynamic()) {
                continue;
            }
            auto reused_idx = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*user);
            if (reused_idx < 0 || &user->get_dependency(reused_idx) != &get_node()) {
                continue;
            }
            auto instance = get_network().get_primitive(user->id());
            auto alias = engine.reinterpret_buffer(*_outputs[0], user->get_output_layout());
            instance->set_output_memory(alias, /*check*/ false);
        }
    }
    _has_valid_input = true;
    return ev;
}

void input_layout_inst::update_shape() {
    OPENVINO_ASSERT(!_outputs.empty() && _outputs[0] != nullptr, "[GPU] input memory is not set");
    auto mem_layout = _outputs[0]->get_layout();
    // Set SHAPE_CHANGED flag if the actual data layout has changed, or if the node is included
    // into shape_of subgraph to trigger proper shape_of subgraph shape recalculation
    if (_impl_params->get_output_layout() != mem_layout || get_node().is_in_shape_of_subgraph()) {
        set_flag(ExecutionFlags::SHAPE_CHANGED);
    }
    _impl_params->output_layouts[0] = mem_layout;
}

std::string input_layout_inst::to_string(const input_layout_node& node) {
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    node_info->dump(primitive_description);

    return primitive_description.str();
}

}  // namespace cldnn
