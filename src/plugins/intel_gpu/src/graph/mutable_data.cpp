// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include <algorithm>
#include <memory>
#include <string>

#include "intel_gpu/runtime/memory.hpp"
#include "arg_max_min_inst.h"
#include "experimental_detectron_roi_feature_extractor_inst.hpp"
#include "inplace_proposal_guard.h"
#include "json_object.h"
#include "mutable_data_inst.h"
#include "primitive_type_base.h"
#include "program_helpers.h"

namespace cldnn {
template <>
void primitive_type_base<mutable_data>::propose_inplace_bindings(program_node& node) const {
    auto& md_node = node.as<mutable_data>();
    const auto attached_ptr = md_node.get_attached_memory_ptr();

    // 1. Shared mutable_data pair (md_r -> md_w sharing the same attached memory, network.cpp:configure_primitives_second_output):
    //    md_r has dependency W, while md_w has no dependencies and feeds W.
    bool is_shared_reader_md = false;
    if (!node.get_dependencies().empty() && attached_ptr != nullptr) {
        for (const auto* other : node.get_program().get_processing_order()) {
            if (other == nullptr || other == &node || !other->is_type<mutable_data>()) {
                continue;
            }
            if (other->as<mutable_data>().get_attached_memory_ptr() != attached_ptr) {
                continue;
            }
            bool other_is_input_md = false;
            for (const auto* u : other->get_users()) {
                if (u == nullptr) {
                    continue;
                }
                for (const auto* nu : u->get_users()) {
                    if (nu == &node) {
                        other_is_input_md = true;
                        break;
                    }
                }
                if (other_is_input_md) {
                    break;
                }
            }
            if (other_is_input_md) {
                port_binding_spec spec;
                spec.certainty = binding_certainty::must_alias;
                spec.relation = alias_relation::view;
                spec.off_mode = offset_mode::zero;
                spec.anchor = provider_anchor::downstream_holder;
                spec.holder_uid = static_cast<uint32_t>(other->get_unique_id());
                spec.transient_holder = other;
                spec.provider_port = 0;
                node.set_port_binding(0, spec);
                is_shared_reader_md = true;
                break;
            }
        }
    }

    // 2. Single-user static producer -> mutable_data output fusion (primitive_inst.cpp:3366-3370):
    if (!is_shared_reader_md && node.get_dependencies().size() == 1) {
        const auto dep0 = node.get_dependency_with_port(0);
        auto* prod = dep0.first;
        if (prod != nullptr && dep0.second == 0 && !prod->is_dynamic() && !prod->is_constant() && !prod->is_input() &&
            !prod->can_be_optimized() && prod->get_users().size() == 1 && !prod->is_type<arg_max_min>() &&
            !prod->is_type<experimental_detectron_roi_feature_extractor>() && !program_helpers::is_external_buffer_root(*prod) &&
            prod->get_port_binding(0).is_own_storage()) {
            port_binding_spec pspec;
            pspec.certainty = binding_certainty::must_alias;
            pspec.relation = alias_relation::slice_write;
            pspec.off_mode = offset_mode::zero;
            pspec.anchor = provider_anchor::downstream_holder;
            pspec.holder_uid = static_cast<uint32_t>(node.get_unique_id());
            pspec.transient_holder = &node;
            pspec.provider_port = 0;
            prod->set_port_binding(0, pspec);
        }
    }
}
GPU_DEFINE_PRIMITIVE_TYPE_ID(mutable_data)

namespace {
memory::ptr attach_or_copy_data(network& network, memory::ptr mem, bool reuse) {
    auto& engine = network.get_engine();
    auto& stream = network.get_stream();

    if (mem->is_allocated_by(engine) && reuse) {
        return mem;
    }

    memory::ptr result = engine.allocate_memory(mem->get_layout(), false);
    mem_lock<char, mem_lock_type::read> src(mem, stream);
    mem_lock<char, mem_lock_type::write> dst(result, stream);
    std::copy(src.begin(), src.end(), dst.begin());

    return result;
}
}  // namespace

mutable_data_node::typed_program_node(const std::shared_ptr<mutable_data> dprim, program& prog) : parent(dprim, prog), mem(dprim->mem) {
    recalc_output_layout(false);
    can_share_buffer(false);
}

void mutable_data_node::attach_memory(memory::ptr new_mem, bool invalidate_users_if_changed) {
    mem = std::move(new_mem);
    recalc_output_layout(invalidate_users_if_changed);
}

void mutable_data_node::replace_memory(memory::ptr new_mem, bool invalidate_users_if_changed) {
    mem = new_mem;
    recalc_output_layout(invalidate_users_if_changed);
}

std::string mutable_data_inst::to_string(const mutable_data_node& node) {
    auto node_info = node.desc_to_json();

    std::stringstream primitive_description;

    node_info->dump(primitive_description);
    return primitive_description.str();
}

event::ptr mutable_data_inst::set_output_memory(memory::ptr mem_new, bool check, size_t idx) {
    event::ptr input_ev = nullptr;
    if (has_node()) {
        auto& eng = _network.get_engine();
        auto& mem_node = const_cast<program_node*>(_node)->as<mutable_data>();
        auto& mem_attached = mem_node.get_attached_memory();
        const auto& mem_orig = *_outputs[idx];
        if (!eng.is_the_same_buffer(*mem_new, mem_attached)) {
            if (_node->is_input()) {
                input_ev = mem_new->copy_from(_network.get_stream(), *_outputs[idx], false);
            }

            // re-attach mutable_data internal memory if necessary
            if (eng.is_the_same_buffer(mem_orig, mem_attached)) {
                mem_node.attach_memory(eng.reinterpret_buffer(*mem_new, mem_attached.get_layout()));
            }
        }
    }
    auto ev = primitive_inst::set_output_memory(mem_new, check);
    if (input_ev == nullptr) {
        return ev;
    }
    return _network.get_stream().group_events({ev, input_ev});
}

mutable_data_inst::typed_primitive_inst(network& network, const mutable_data_node& node)
    : parent(network, node, attach_or_copy_data(network, node.get_attached_memory_ptr(), network.is_primary_stream())) {
    const auto& users = get_users();
    for (const auto& usr : users) {
        _user_ids.emplace_back(usr->id());
    }
}

}  // namespace cldnn
