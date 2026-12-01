// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "inplace_proposal_guard.h"

#include <algorithm>
#include <set>
#include <utility>
#include <vector>

#include "concatenation_inst.h"
#include "assign_inst.h"
#include "data_inst.h"
#include "input_layout_inst.h"
#include "kv_cache_inst.h"
#include "mutable_data_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "program_helpers.h"
#include "program_node.h"
#include "read_value_inst.h"

namespace cldnn {

namespace {

using node_port_t = std::pair<const program_node*, uint16_t>;

const program_node* find_holder_node(const program& prog, const port_binding_spec& spec) {
    if (spec.transient_holder != nullptr) {
        return spec.transient_holder;
    }
    if (spec.holder_uid != 0) {
        for (const auto* n : prog.get_processing_order()) {
            if (n->get_unique_id() == spec.holder_uid) {
                return n;
            }
        }
    }
    return nullptr;
}

bool same_provider_edge(const program_node& node,
                        const port_binding_spec& cur,
                        provider_anchor anchor,
                        int32_t edge_idx,
                        const program_node* holder,
                        uint16_t provider_port) {
    if (cur.anchor != anchor || cur.provider_port != provider_port) {
        return false;
    }
    switch (anchor) {
    case provider_anchor::none:
        return true;
    case provider_anchor::input_dep:
        return cur.edge_idx == edge_idx && edge_idx >= 0 && static_cast<size_t>(edge_idx) < node.get_dependencies().size();
    case provider_anchor::downstream_holder: {
        const auto* cur_h = find_holder_node(node.get_program(), cur);
        return cur_h != nullptr && cur_h == holder;
    }
    case provider_anchor::self_output:
        return true;
    }
    return false;
}

bool reaches_target_via_providers(const program_node& start_node,
                                  uint16_t start_port,
                                  const program_node& target_node,
                                  uint16_t target_port) {
    std::set<node_port_t> visited;
    std::vector<node_port_t> stack{{&start_node, start_port}};
    while (!stack.empty()) {
        const auto cur = stack.back();
        stack.pop_back();
        if (cur.first == &target_node && cur.second == target_port) {
            return true;
        }
        if (!visited.insert(cur).second || cur.first == nullptr) {
            continue;
        }
        const auto& spec = cur.first->get_port_binding(cur.second);
        if (spec.is_own_storage()) {
            continue;
        }
        if (spec.anchor == provider_anchor::input_dep && spec.edge_idx >= 0 &&
            static_cast<size_t>(spec.edge_idx) < cur.first->get_dependencies().size()) {
            const auto dep = cur.first->get_dependency_with_port(static_cast<size_t>(spec.edge_idx));
            stack.emplace_back(dep.first, static_cast<uint16_t>(std::max(0, dep.second)));
        } else if (spec.anchor == provider_anchor::downstream_holder) {
            if (const auto* h = find_holder_node(cur.first->get_program(), spec)) {
                stack.emplace_back(h, spec.provider_port);
            }
        } else if (spec.anchor == provider_anchor::self_output) {
            stack.emplace_back(cur.first, spec.provider_port);
        }
    }
    return false;
}

bool has_downstream_slot_on_view_chain(const program_node& cur, uint16_t port, std::set<node_port_t>& seen) {
    if (!seen.insert({&cur, port}).second) {
        return false;
    }
    const auto& spec = cur.get_port_binding(port);
    if (spec.anchor == provider_anchor::downstream_holder && spec.relation == alias_relation::slice_write) {
        return true;
    }
    for (const auto* u : cur.get_users()) {
        if (u == nullptr) {
            continue;
        }
        if (u->is_type<concatenation>() && (u->can_be_optimized() || u->is_runtime_skippable())) {
            for (const auto& d : u->get_dependencies()) {
                if (d.first == &cur && static_cast<uint16_t>(std::max(0, d.second)) == port) {
                    return true;
                }
            }
        }
        const auto& deps = u->get_dependencies();
        for (size_t di = 0; di < deps.size(); ++di) {
            if (deps[di].first == &cur && static_cast<uint16_t>(std::max(0, deps[di].second)) == port) {
                for (size_t up = 0; up < std::max<size_t>(1, u->get_outputs_count()); ++up) {
                    const auto& us = u->get_port_binding(up);
                    const bool is_view = (!us.is_own_storage() && us.relation == alias_relation::view &&
                                          us.anchor == provider_anchor::input_dep && us.edge_idx == static_cast<int32_t>(di)) ||
                                         (program_helpers::view_source_of_port(*u, static_cast<int32_t>(up),
                                                                               program_helpers::view_resolution::settled_only) ==
                                          static_cast<int32_t>(di));
                    if (is_view && has_downstream_slot_on_view_chain(*u, static_cast<uint16_t>(up), seen)) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

void recompile_node_if_compiled(program_node& n) {
    if (n.get_selected_impl() == nullptr) {
        return;
    }
    auto new_impl = n.type()->create_impl(n);
    n.set_selected_impl(std::move(new_impl));
    if (auto* impl = n.get_selected_impl()) {
        auto new_params = n.get_kernel_impl_params();
        n.get_program().get_kernels_cache().add_kernels_source(*new_params, impl->get_kernels_source());
    }
}

}  // namespace

bool inplace_proposal_guard::can_propose_alias(const program_node& node,
                                               uint16_t port,
                                               const program_node& provider,
                                               uint16_t provider_port,
                                               alias_relation relation,
                                               offset_mode off,
                                               bool allow_output_chain_view) {
    if (relation == alias_relation::none) {
        return false;
    }
    if (&node == &provider && port == provider_port) {
        return false;
    }

    const auto& cur = node.get_port_binding(port);

    // G-R1: A port that is already a downstream_holder slice_write slot (e.g. Concat predecessor slot or producer->mutable_data)
    // must NEVER also become a view or an overwrite_* writer (unless it is a cascaded static Concat becoming a slot of an outer Concat).
    if (cur.anchor == provider_anchor::downstream_holder && cur.relation == alias_relation::slice_write) {
        if (relation != alias_relation::slice_write || !node.is_type<concatenation>()) {
            GPU_DEBUG_LOG << "[inplace_proposal_guard] G-R1 rejected on " << node.id() << " port " << port
                          << ": already a downstream_holder slice_write slot" << std::endl;
            return false;
        }
    }
    // Also check settled concat-holder relationship in case concat was marked before spec migration finished.
    if (relation != alias_relation::slice_write && program_helpers::in_place_concat_holder_of(node, static_cast<int32_t>(port)) != nullptr) {
        GPU_DEBUG_LOG << "[inplace_proposal_guard] G-R1 rejected on " << node.id() << " port " << port
                      << ": port is an in-place concat slot" << std::endl;
        return false;
    }

    // For overwrite_* proposals, also ensure (node, port) and its forward view chain do not feed a concat slot.
    if (relation == alias_relation::overwrite_mandatory || relation == alias_relation::overwrite_optional) {
        std::set<node_port_t> seen;
        if (has_downstream_slot_on_view_chain(node, port, seen)) {
            GPU_DEBUG_LOG << "[inplace_proposal_guard] G-R1 rejected overwrite on " << node.id() << " port " << port
                          << ": forward view chain feeds a concat slot" << std::endl;
            return false;
        }
    }

    // G-R2: Cycle prevention: provider must not already depend on (node, port) in the alias forest.
    if (reaches_target_via_providers(provider, provider_port, node, port)) {
        GPU_DEBUG_LOG << "[inplace_proposal_guard] G-R2 rejected cycle on " << node.id() << " port " << port << std::endl;
        return false;
    }

    // G-R3: Refined network output port protection.
    // port-level mask; the fallback keeps nodes whose mask was never populated (node-level flag only) protected on port 0
    const bool is_net_out_port = node.is_output_port(port) || (port == 0 && node.is_output() && node.get_output_ports_mask().empty());
    if (is_net_out_port) {
        if (relation == alias_relation::slice_write || relation == alias_relation::overwrite_mandatory) {
            return false;
        }
        if (relation == alias_relation::view) {
            if (!allow_output_chain_view || off != offset_mode::zero) {
                return false;
            }
        } else if (relation == alias_relation::overwrite_optional) {
            if (!allow_output_chain_view) {
                return false;
            }
        }
    }

    return true;
}

bool inplace_proposal_guard::propose_view(program_node& node,
                                          uint16_t port,
                                          int32_t dep_idx,
                                          binding_certainty certainty,
                                          offset_mode off,
                                          int64_t static_byte_offset,
                                          exec_mode mode) {
    if (certainty == binding_certainty::own_storage) {
        return false;
    }

    // Special case: read_value zero-copy aliases VariableState (dep_idx < 0).
    if (dep_idx < 0 && node.is_type<read_value>()) {
        if (node.is_output()) {
            return false;
        }
        const auto& cur = node.get_port_binding(port);
        if (!cur.is_own_storage() && !(cur.relation == alias_relation::view && cur.anchor == provider_anchor::none)) {
            return false;
        }
        port_binding_spec spec;
        spec.certainty = certainty;
        spec.relation = alias_relation::view;
        spec.off_mode = off;
        spec.anchor = provider_anchor::none;
        spec.edge_idx = -1;
        spec.static_byte_offset = static_byte_offset;
        node.set_port_binding(port, spec);
        node.set_exec_mode(mode);
        return true;
    }

    if (dep_idx < 0 || static_cast<size_t>(dep_idx) >= node.get_dependencies().size()) {
        return false;
    }

    const auto dep = node.get_dependency_with_port(static_cast<size_t>(dep_idx));
    const auto* provider = dep.first;
    const uint16_t provider_port = static_cast<uint16_t>(std::max(0, dep.second));
    if (provider == nullptr) {
        return false;
    }

    const bool allow_output_view = node.is_type<reorder>() || node.is_type<assign>();
    if (!can_propose_alias(node, port, *provider, provider_port, alias_relation::view, off, allow_output_view)) {
        return false;
    }

    const auto& cur = node.get_port_binding(port);
    if (!cur.is_own_storage() &&
        !same_provider_edge(node, cur, provider_anchor::input_dep, dep_idx, nullptr, provider_port)) {
        GPU_DEBUG_LOG << "[inplace_proposal_guard] G-R2 rejected second provider on " << node.id() << " port " << port << std::endl;
        return false;
    }

    port_binding_spec spec;
    spec.certainty = certainty;
    spec.relation = alias_relation::view;
    spec.off_mode = off;
    spec.anchor = provider_anchor::input_dep;
    spec.edge_idx = dep_idx;
    spec.provider_port = provider_port;
    spec.static_byte_offset = static_byte_offset;
    node.set_port_binding(port, spec);
    node.set_exec_mode(mode);
    return true;
}

bool inplace_proposal_guard::propose_concat_slots(program_node& concat, binding_certainty certainty) {
    if (!concat.is_type<concatenation>() || certainty == binding_certainty::own_storage) {
        return false;
    }

    // Pre-validate every non-data dependency before mutating any predecessor spec.
    for (const auto& dep : concat.get_dependencies()) {
        auto* pred = dep.first;
        if (pred == nullptr || pred->is_type<data>()) {
            continue;
        }
        const uint16_t pred_port = static_cast<uint16_t>(std::max(0, dep.second));
        const auto& cur = pred->get_port_binding(pred_port);
        if (!cur.is_own_storage()) {
            // Re-optimization of cascaded concat is legal: pred is already a slot of this concat (or pred is an inner concat whose own port 0 was own_storage).
            const bool already_this_concat = cur.anchor == provider_anchor::downstream_holder &&
                                             cur.relation == alias_relation::slice_write &&
                                             same_provider_edge(*pred, cur, provider_anchor::downstream_holder, -1, &concat, 0);
            if (!already_this_concat) {
                GPU_DEBUG_LOG << "[inplace_proposal_guard] G-R1/G-R2 rejected concat slot on pred " << pred->id()
                              << " port " << pred_port << " for concat " << concat.id() << std::endl;
                return false;
            }
        }
        if (!can_propose_alias(*pred, pred_port, concat, 0, alias_relation::slice_write, offset_mode::layout_padding, false)) {
            return false;
        }
    }

    const offset_mode off = (certainty == binding_certainty::may_alias || concat.is_dynamic()) ? offset_mode::runtime_dynamic
                                                                                               : offset_mode::layout_padding;
    for (const auto& dep : concat.get_dependencies()) {
        auto* pred = dep.first;
        if (pred == nullptr || pred->is_type<data>()) {
            continue;
        }
        const uint16_t pred_port = static_cast<uint16_t>(std::max(0, dep.second));
        if (!pred->has_orig_share_buffer_snapshot()) {
            pred->set_orig_share_buffer(pred->can_share_buffer());
            pred->set_has_orig_share_buffer_snapshot(true);
        }
        pred->can_share_buffer(false);

        port_binding_spec spec;
        spec.certainty = certainty;
        spec.relation = alias_relation::slice_write;
        spec.off_mode = off;
        spec.anchor = provider_anchor::downstream_holder;
        spec.edge_idx = -1;
        spec.holder_uid = static_cast<uint32_t>(concat.get_unique_id());
        spec.transient_holder = &concat;
        spec.provider_port = 0;
        pred->set_port_binding(pred_port, spec);
    }

    concat.set_exec_mode(concat.is_dynamic() ? exec_mode::conditional_skip : exec_mode::noop_skip);
    return true;
}

void inplace_proposal_guard::revoke_concat_inplace(program_node& concat, revoke_share_policy policy) {
    if (!concat.is_type<concatenation>()) {
        concat.can_be_optimized(false);
        return;
    }

    const auto concat_axis = concat.as<concatenation>().get_primitive()->axis;
    for (const auto& dep : concat.get_dependencies()) {
        auto* pred = dep.first;
        if (pred == nullptr || pred->is_type<data>()) {
            continue;
        }
        const uint16_t pred_port = static_cast<uint16_t>(std::max(0, dep.second));
        const auto& cur = pred->get_port_binding(pred_port);
        const bool points_to_concat = cur.anchor == provider_anchor::downstream_holder &&
                                      cur.relation == alias_relation::slice_write &&
                                      (cur.transient_holder == &concat ||
                                       (concat.get_unique_id() != 0 && cur.holder_uid == static_cast<uint32_t>(concat.get_unique_id())));
        if (points_to_concat) {
            pred->set_port_binding(pred_port, port_binding_spec{});
        }

        if (policy == revoke_share_policy::restore_original) {
            if (pred->has_orig_share_buffer_snapshot()) {
                // Only undo the `false` this guard introduced. Types whose share_buffer(false) is also set by an independent rule
                // (constants, state/kv nodes) keep their current value.
                const bool false_set_elsewhere = pred->is_type<data>() || pred->is_type<mutable_data>() || pred->is_type<input_layout>() ||
                                                 pred->is_type<kv_cache>() || pred->is_type<read_value>() || pred->is_type<assign>();
                if (!false_set_elsewhere && !pred->can_share_buffer() && pred->get_orig_share_buffer()) {
                    pred->can_share_buffer(true);
                }
                pred->set_has_orig_share_buffer_snapshot(false);
            }
            if (pred->is_valid_output_layout(pred_port)) {
                auto pred_layout = pred->get_output_layout(false, pred_port);
                if (concat_axis >= 0 && static_cast<size_t>(concat_axis) < pred_layout.data_padding._dynamic_dims_mask.size() &&
                    pred_layout.data_padding._dynamic_dims_mask[concat_axis]) {
                    pred_layout.data_padding._dynamic_dims_mask[concat_axis] = false;
                    pred->set_output_layout(pred_layout, false, pred_port);
                    recompile_node_if_compiled(*pred);
                    for (auto* u : pred->get_users()) {
                        if (u != nullptr && u != &concat) {
                            recompile_node_if_compiled(*u);
                        }
                    }
                }
            }
        }
    }

    // Now that all predecessors have been detached from concat, reset concat's own _exec_mode. Its own outgoing slot spec
    // ({downstream_holder, slice_write} into an outer holder of a cascade) is NOT cleared: the revoked concat still runs its kernel but
    // stays a slot of the outer holder (P1-A); only the other ports are reset.
    concat.set_exec_mode(exec_mode::run_kernel);
    for (auto& own_spec : concat.get_port_binding_specs()) {
        const bool is_outer_slot = own_spec.anchor == provider_anchor::downstream_holder && own_spec.relation == alias_relation::slice_write;
        if (!is_outer_slot) {
            own_spec.reset_to_own_storage(false);
        }
    }
    if (policy == revoke_share_policy::restore_original) {
        recompile_node_if_compiled(concat);
    }
}

bool inplace_proposal_guard::propose_conditional_skip_view(program_node& node, uint16_t port, int32_t dep_idx) {
    offset_mode off = offset_mode::zero;
    if (node.is_valid_output_layout(port)) {
        const auto& out_l = node.get_output_layout(false, port);
        if (out_l.data_padding || out_l.data_padding.is_dynamic()) {
            off = offset_mode::runtime_dynamic;
        }
    }
    return propose_view(node, port, dep_idx, binding_certainty::may_alias, off, 0, exec_mode::conditional_skip);
}

bool inplace_proposal_guard::propose_overwrite(program_node& node,
                                               uint16_t port,
                                               int32_t dep_idx,
                                               binding_certainty certainty,
                                               alias_relation relation,
                                               exec_mode mode,
                                               bool allow_empty_noop_view) {
    if (certainty == binding_certainty::own_storage) {
        return false;
    }
    if (relation != alias_relation::overwrite_mandatory && relation != alias_relation::overwrite_optional &&
        relation != alias_relation::slice_write) {
        return false;
    }
    if (dep_idx < 0 || static_cast<size_t>(dep_idx) >= node.get_dependencies().size()) {
        return false;
    }

    const auto dep = node.get_dependency_with_port(static_cast<size_t>(dep_idx));
    const auto* provider = dep.first;
    const uint16_t provider_port = static_cast<uint16_t>(std::max(0, dep.second));
    if (provider == nullptr) {
        return false;
    }

    if (!can_propose_alias(node, port, *provider, provider_port, relation, offset_mode::zero, false)) {
        return false;
    }

    const auto& cur = node.get_port_binding(port);
    if (!cur.is_own_storage()) {
        const bool upgrading_empty_view = cur.relation == alias_relation::view &&
                                          same_provider_edge(node, cur, provider_anchor::input_dep, dep_idx, nullptr, provider_port);
        const bool idempotent = same_provider_edge(node, cur, provider_anchor::input_dep, dep_idx, nullptr, provider_port) &&
                                cur.relation == relation;
        if (!upgrading_empty_view && !idempotent) {
            GPU_DEBUG_LOG << "[inplace_proposal_guard] G-R2 rejected overwrite on " << node.id() << " port " << port << std::endl;
            return false;
        }
    }

    port_binding_spec spec;
    spec.certainty = certainty;
    spec.relation = relation;
    spec.off_mode = offset_mode::zero;
    spec.anchor = provider_anchor::input_dep;
    spec.edge_idx = dep_idx;
    spec.provider_port = provider_port;
    spec.static_byte_offset = 0;
    spec.allow_empty_noop_view = allow_empty_noop_view || cur.allow_empty_noop_view;
    node.set_port_binding(port, spec);
    node.set_exec_mode(mode);
    return true;
}

}  // namespace cldnn
