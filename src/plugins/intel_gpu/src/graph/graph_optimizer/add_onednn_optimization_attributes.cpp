// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "pass_manager.h"
#include "program_node.h"
#include "program_helpers.h"
#include "primitive_type.h"
#include "primitive_inst.h"
#include "alias_analysis.h"
#include "alias_validation.h"
#include "exec_axis.h"
#include "inplace_proposal_guard.h"
#include "shape_of_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "registry/implementation_manager.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <impls/onednn/utils.hpp>
#include "intel_gpu/graph/serialization/weights_reorder_params.hpp"
#endif

using namespace cldnn;

// F5 Debug assertions D1/D2 (zero Release cost). Temporarily define F5_DEBUG_CHECKS to 1 to exercise them in an NDEBUG build.
// Phase 1a Debug assertion I-1a-4 (zero Release cost); D6 lives in program.cpp under the same macro.
#ifndef INPLACE_CONFLICT_DEBUG_CHECKS
#    ifndef NDEBUG
#        define INPLACE_CONFLICT_DEBUG_CHECKS 1
#    endif
#endif

#ifndef F5_DEBUG_CHECKS
#    ifndef NDEBUG
#        define F5_DEBUG_CHECKS 1
#    endif
#endif

void add_onednn_optimization_attributes::run(program& p) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    for (const auto& node : p.get_processing_order()) {
        if (node->get_preferred_impl_type() != impl_types::onednn) {
            continue;
        }
        if (node->is_dynamic()) {
            program_helpers::default_propose_inplace_bindings(*node);
            continue;
        }
        node->init_onednn_primitive_attributes();

        // UIA-2a §3.3: Register frozen oneDNN sum / binary_mul_inplace proposals via inplace_proposal_guard.
        // If G-R1..G-R3 rejects (e.g. Concat slot x sum/mul_inplace), downgrade the frozen entry immediately before compile_graph.
        std::vector<std::pair<size_t, bool>> frozen_inplace;
        for (const auto& e : node->get_fused_primitives_onednn()) {
            if (e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum) {
                frozen_inplace.emplace_back(e.mem_dep, true);
            } else if (e.op_type == onednn_post_op_type::binary_mul_inplace) {
                frozen_inplace.emplace_back(e.mem_dep, false);
            }
        }
#ifdef F5_DEBUG_CHECKS
        // UIA-2b-sum: a node a pre-freeze query rejected (reachability predicate S) is never upgraded to a sum at the freeze
        for (const auto& fi : frozen_inplace) {
            OPENVINO_ASSERT(!(fi.second && node->is_onednn_sum_early_rejected()),
                            "[GPU] UIA-2b-sum: early-rejected node ", node->id(), " froze an in-place sum");
        }
#endif
        for (const auto& [mem_dep, is_sum] : frozen_inplace) {
            const bool accepted = inplace_proposal_guard::propose_overwrite(
                *node,
                0,
                static_cast<int32_t>(mem_dep),
                is_sum ? binding_certainty::must_alias : binding_certainty::may_alias,
                is_sum ? alias_relation::overwrite_mandatory : alias_relation::overwrite_optional,
                exec_mode::run_kernel);
            if (!accepted) {
                if (is_sum) {
                    node->downgrade_onednn_sum_to_binary_add(mem_dep);
                } else {
                    node->downgrade_onednn_mul_inplace_to_binary_mul(mem_dep);
                }
            }
        }
    }
#else
    (void)p;
#endif // ENABLE_ONEDNN_FOR_GPU
}

#ifdef ENABLE_ONEDNN_FOR_GPU
namespace {
// The weights md the oneDNN impl expects: empty if it needs no weights reorder.
std::shared_ptr<dnnl::memory::desc> expected_weights_md(const primitive_impl& impl) {
    auto params = impl.get_weights_reorder_params();
    if (!params) {
        return nullptr;
    }
    auto onednn_params = std::dynamic_pointer_cast<onednn::WeightsReorderParamsOneDNN>(params);
    OPENVINO_ASSERT(onednn_params != nullptr, "[GPU] F5: a oneDNN impl carries non-oneDNN weights reorder params");
    return onednn_params->_out_desc;
}

// Re-creates the oneDNN impl of `node` from the patched attributes. `what` only feeds the error messages (e.g. "downgrading the in-place sum
// to binary_add"). Same impl type only (C4); fails loudly when the new impl expects a
// weights layout other than the one the weights dependency was already reordered to (C2: no reorder insertion at this stage, it runs
// after propagate_constants, so a freshly inserted constant reorder would be neither folded nor given an impl).
void rebuild_onednn_impl(program& p, program_node& node, const char* what) {
    const auto* old_impl = node.get_selected_impl();
    OPENVINO_ASSERT(old_impl != nullptr && old_impl->is_onednn());
    const auto old_manager = old_impl->m_manager;
    const auto old_weights_md = expected_weights_md(*old_impl);

    auto params = node.get_kernel_impl_params();
    std::unique_ptr<primitive_impl> new_impl;
    if (old_manager != nullptr) {
        try {
            new_impl = old_manager->create(node, *params);
        } catch (const std::exception& e) {
            GPU_DEBUG_LOG << "[F5] re-creating the impl of " << node.id() << " with its manager failed: " << e.what() << std::endl;
        }
    }
    if (!new_impl) {
        try {
            new_impl = node.type()->create_impl(node);
        } catch (const std::exception& e) {
            OPENVINO_THROW("[GPU] F5: cannot re-create the oneDNN impl of ", node.id(), " after ", what, ": ", e.what());
        }
    }
    OPENVINO_ASSERT(new_impl && new_impl->is_onednn(),
                    "[GPU] F5: re-creating the impl of ", node.id(), " after ", what, " did not give a oneDNN impl");

    if (!p.is_internal_program()) {
        const auto new_weights_md = expected_weights_md(*new_impl);
        const bool same = (!old_weights_md && !new_weights_md) || (old_weights_md && new_weights_md && *old_weights_md == *new_weights_md);
        OPENVINO_ASSERT(same,
                        "[GPU] F5: ", what, " (node ", node.id(), ")",
                        " changes the weights layout the oneDNN impl expects; the weights dependency was reordered for the old impl");
    }

    node.set_selected_impl(std::move(new_impl));
    auto* impl = node.get_selected_impl();
    auto new_params = node.get_kernel_impl_params();
    p.get_kernels_cache().add_kernels_source(*new_params, impl->get_kernels_source());
}

}  // namespace
#endif  // ENABLE_ONEDNN_FOR_GPU

void refreeze_onednn_inplace_post_ops::apply_inplace_conflict_plan(program& p, const inplace_conflict_plan& plan, inplace_conflict_report& rep) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    std::vector<program_node*> rebuild;
    for (const auto& a : plan.actions) {
        if (a.why == war_downgrade_reason::none) {
            ++rep.kept;
            continue;
        }
        auto& n = p.get_node(a.writer->id());
        const bool onednn = n.get_selected_impl() != nullptr && n.get_selected_impl()->is_onednn();
        const bool is_mul = a.origin == edge_origin::onednn_mul;
        // origin onednn_sum (hypothetical edges only exist in tests, where they are never applied) or onednn_mul. A non-oneDNN impl (OCL can
        // carry a frozen mul_inplace, F17 G-impl) only gets its label changed: no md / attrs / impl.
        bool changed = false;
        if (is_mul) {
            changed = onednn ? n.downgrade_onednn_mul_inplace_to_binary_mul(static_cast<size_t>(a.mem_dep))
                             : n.relabel_frozen_mul_inplace_as_binary_mul(static_cast<size_t>(a.mem_dep));
        } else {
            changed = onednn ? n.downgrade_onednn_sum_to_binary_add(static_cast<size_t>(a.mem_dep))
                             : n.relabel_frozen_sum_as_binary_add(static_cast<size_t>(a.mem_dep));
        }
        // The planner and the frozen list must agree (every action comes from a frozen entry): fail loudly in Release too.
        OPENVINO_ASSERT(changed, "[GPU] 1a: no frozen in-place entry to downgrade for ", n.id(), " dep ", a.mem_dep, " origin ", to_string(a.origin));
        GPU_DEBUG_LOG << "[1a] downgrade " << n.id() << " dep " << a.mem_dep << " origin " << to_string(a.origin) << " why " << to_string(a.why)
                      << " reasons " << a.r.reasons << std::endl;
        if (changed) {
            if (onednn && std::find(rebuild.begin(), rebuild.end(), &n) == rebuild.end()) {
                rebuild.push_back(&n);
            }
            // P-1 diagnostic (read-only, from the existing witnesses): every witness reader is itself a can_be_optimized node
            if (!a.r.witnesses.empty() &&
                std::all_of(a.r.witnesses.begin(), a.r.witnesses.end(), [](const war_witness& w) { return w.reader != nullptr && w.reader->can_be_optimized(); })) {
                ++rep.unsafe_all_witnesses_cbo;
            }
            inplace_conflict_report::entry e;
            e.writer_id = n.id();
            e.mem_dep = a.mem_dep;
            e.origin = a.origin;
            e.why = a.why;
            e.reasons = a.r.reasons;
            rep.entries.push_back(std::move(e));
            for (uint32_t bit = 1; bit != 0 && bit <= wr_no_other_reader; bit <<= 1) {
                if (a.r.reasons & bit) {
                    ++rep.downgrade_bits[bit];
                }
            }
        }
    }
    rep.via_upstream_after_downgrade = plan.via_upstream_after_downgrade;
    // one rebuild per node (a node holds at most one in-place post-op, design H8, so F5 and 1a never both rebuild the same node)
    for (auto* n : rebuild) {
        rebuild_onednn_impl(p, *n, "downgrading the in-place post-op (sum to binary_add / binary_mul_inplace to binary_mul, Phase 1a)");
    }
#    ifdef INPLACE_CONFLICT_DEBUG_CHECKS
    // I-1a-4: the downgraded nodes are consistent again: compiled chain matches the list, and no sum slot remains at the downgraded dependency.
    for (const auto* n : rebuild) {
        const auto* impl = n->get_selected_impl();
        OPENVINO_ASSERT(impl != nullptr && impl->post_op_structure_matches(get_compiled_post_op_slots(n->get_fused_primitives_onednn(), 0, {}).kinds),
                        "[GPU] 1a I-1a-4: the rebuilt impl of ", n->id(), " does not match its frozen post-op list");
    }
    for (const auto& a : plan.actions) {
        if (a.why == war_downgrade_reason::none) {
            continue;
        }
        const auto& n = p.get_node(a.writer->id());
        for (const auto& e : n.get_fused_primitives_onednn()) {
            const bool still_sum = (e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum);
            const bool still_mul = e.op_type == onednn_post_op_type::binary_mul_inplace;
            OPENVINO_ASSERT(!((a.origin == edge_origin::onednn_mul ? still_mul : still_sum) && e.mem_dep == static_cast<size_t>(a.mem_dep)),
                            "[GPU] 1a I-1a-4: ", n.id(), " still holds a frozen in-place post-op at the downgraded dependency ", a.mem_dep);
        }
        if (a.origin == edge_origin::onednn_mul && n.get_selected_impl() != nullptr && n.get_selected_impl()->is_onednn()) {
            // the compiled slot of the vetoed mul is a plain binary_mul now
            const auto slots = get_compiled_post_op_slots(n.get_fused_primitives_onednn(), static_cast<size_t>(a.mem_dep), {onednn_post_op_type::binary_mul});
            OPENVINO_ASSERT(!slots.slot || !n.get_selected_impl()->is_binary_mul_inplace_post_op(slots.kinds, *slots.slot),
                            "[GPU] 1a I-1a-4: the rebuilt impl of ", n.id(), " still compiles a binary_mul_inplace at the vetoed slot");
        }
    }
#    endif
#else
    (void)p;
    (void)plan;
    (void)rep;
#endif  // ENABLE_ONEDNN_FOR_GPU
}

void refreeze_onednn_inplace_post_ops::run(program& p) {
    // Holder uids were backfilled by program::assign_missing_unique_ids() right before this pass: drop the raw transient holder pointers
    // so a later node removal cannot leave a dangling pointer behind (lookups fall back to holder_uid).
    for (const auto& node_ptr : p.get_processing_order()) {
        for (auto& spec : node_ptr->get_port_binding_specs()) {
            if (spec.transient_holder != nullptr && spec.holder_uid != 0) {
                spec.transient_holder = nullptr;
            }
        }
    }

    size_t pre_counted_no_edge = 0;

#ifdef ENABLE_ONEDNN_FOR_GPU
    for (const auto& node_ptr : p.get_processing_order()) {
        auto& node = *node_ptr;
        if (node.is_dynamic() || node.get_fused_primitives_onednn().empty()) {
            continue;
        }
        std::vector<size_t> frozen_sum_deps;
        for (const auto& e : node.get_fused_primitives_onednn()) {
            if (e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum) {
                frozen_sum_deps.push_back(e.mem_dep);
            }
        }
        bool downgraded = false;
        const bool is_onednn_impl = node.get_selected_impl() && node.get_selected_impl()->is_onednn();
        for (const auto mem_dep : frozen_sum_deps) {
            const auto reason = onednn_eltwise_fusing_helpers::frozen_sum_downgrade_reason(node, static_cast<int32_t>(mem_dep));
            if (reason == onednn_eltwise_fusing_helpers::sum_downgrade_reason::none) {
                continue;
            }
            GPU_DEBUG_LOG << "[F5] downgrade in-place sum of " << node.id() << " (dep " << mem_dep << ") to binary_add, reason "
                          << static_cast<int>(reason) << std::endl;
            if (is_onednn_impl) {
                downgraded |= node.downgrade_onednn_sum_to_binary_add(mem_dep);
            } else {
                // B1: non-oneDNN node, the list is a label only; do not build an md / attrs / impl.
                node.relabel_frozen_sum_as_binary_add(mem_dep);
            }
            const auto& cur_spec = node.get_port_binding(0);
            if (!cur_spec.is_own_storage() && cur_spec.relation == alias_relation::overwrite_mandatory) {
                node.set_port_binding(0, port_binding_spec{});
            }
        }
        if (downgraded && is_onednn_impl) {
            rebuild_onednn_impl(p, node, "downgrading the in-place sum to binary_add");
        }

        // Sync port_binding_spec with surviving frozen post-ops (covers post_input_reorder dep index shifts and F3a live divergence).
        const int32_t live_reused = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(node);
        std::vector<std::pair<size_t, bool>> surviving;
        for (const auto& e : node.get_fused_primitives_onednn()) {
            if (e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum) {
                surviving.emplace_back(e.mem_dep, true);
            } else if (e.op_type == onednn_post_op_type::binary_mul_inplace) {
                surviving.emplace_back(e.mem_dep, false);
            }
        }
        for (const auto& [mem_dep, is_sum] : surviving) {
            if (live_reused == static_cast<int32_t>(mem_dep)) {
                const bool ok = inplace_proposal_guard::propose_overwrite(
                    node,
                    0,
                    static_cast<int32_t>(mem_dep),
                    is_sum ? binding_certainty::must_alias : binding_certainty::may_alias,
                    is_sum ? alias_relation::overwrite_mandatory : alias_relation::overwrite_optional,
                    exec_mode::run_kernel);
                if (!ok) {
                    node.set_port_binding(0, port_binding_spec{});
                    if (is_sum) {
                        if (is_onednn_impl && node.downgrade_onednn_sum_to_binary_add(mem_dep)) {
                            rebuild_onednn_impl(p, node, "downgrading guard-rejected sum to binary_add");
                        } else if (!is_onednn_impl) {
                            node.relabel_frozen_sum_as_binary_add(mem_dep);
                        }
                    } else {
                        if (is_onednn_impl && node.downgrade_onednn_mul_inplace_to_binary_mul(mem_dep)) {
                            rebuild_onednn_impl(p, node, "downgrading guard-rejected mul_inplace to binary_mul");
                        } else if (!is_onednn_impl) {
                            node.relabel_frozen_mul_inplace_as_binary_mul(mem_dep);
                        }
                    }
                }
            } else {
                // F3a: frozen in-place post-op rejected by the live structural predicate (no live engine edge).
                node.set_port_binding(0, port_binding_spec{});
                ++pre_counted_no_edge;
                GPU_DEBUG_LOG << "[UIA-2a] no live in-place edge for candidate " << node.id() << " dep " << mem_dep << std::endl;
            }
        }
    }
#endif  // ENABLE_ONEDNN_FOR_GPU

    // UIA-2a §3.4.1: Single build of exec_axis, mutable_alias_graph, two-pass conflict resolution, and storage_graph freeze.
    p.assign_missing_unique_ids();
    p.set_exec_axis(std::make_unique<exec_axis>(exec_axis::build(p)));
    auto mag = mutable_alias_graph::build(p);
    resolve_all_inplace_conflicts(p, mag, *p.get_exec_axis(), pre_counted_no_edge);
    p.mark_resolved_inplace_conflicts();

#ifdef ENABLE_ONEDNN_FOR_GPU
    // Upgrade G-impl-confirmed static oneDNN binary_mul_inplace to must_alias; clear non-confirmed (e.g. OCL) static mul specs.
    for (const auto& node_ptr : p.get_processing_order()) {
        auto& node = *node_ptr;
        if (node.is_dynamic()) {
            continue;
        }
        auto spec0 = node.get_port_binding(0);
        if (spec0.is_own_storage() || spec0.relation != alias_relation::overwrite_optional ||
            node.get_preferred_impl_type() != impl_types::onednn) {
            continue;
        }
        const auto* impl = node.get_selected_impl();
        bool confirmed = false;
        if (impl != nullptr && impl->is_onednn() && spec0.edge_idx >= 0) {
            const auto slots = get_compiled_post_op_slots(node.get_fused_primitives_onednn(),
                                                          static_cast<size_t>(spec0.edge_idx),
                                                          {onednn_post_op_type::binary_mul_inplace});
            confirmed = slots.slot.has_value() && impl->is_binary_mul_inplace_post_op(slots.kinds, *slots.slot);
        }
        if (confirmed) {
            spec0.certainty = binding_certainty::must_alias;
            node.set_port_binding(0, spec0);
        } else {
            node.set_port_binding(0, port_binding_spec{});
            mag.remove_edge(node, 0, spec0.edge_idx);
        }
    }
    // Rebuild mag once if any static mul_inplace certainty was upgraded to must_alias so storage_graph reflects MUST_INPLACE.
    mag = mutable_alias_graph::build(p);
#endif

    p.set_storage_graph(std::make_unique<storage_graph>(storage_graph::build(p, mag, *p.get_exec_axis())));

#ifndef NDEBUG
    // UIA-2a §3.2 C2 Debug assertion: port_binding_spec and _exec_mode must agree on every node
    // (`noop_skip && relation == none` is permitted ONLY on all_users_are_shape_of nodes).
    for (const auto* node_ptr : p.get_processing_order()) {
        const auto& node = *node_ptr;
        if (node.get_exec_mode() != exec_mode::noop_skip) {
            continue;
        }
        bool any_alias_port = false;
        for (const auto& sp : node.get_port_binding_specs()) {
            if (sp.relation != alias_relation::none) {
                any_alias_port = true;
                break;
            }
        }
        // Concat holder has slice_write specs on its predecessors rather than on concat's own port 0.
        if (!any_alias_port && node.is_type<concatenation>()) {
            any_alias_port = true;
        }
        if (!any_alias_port) {
            const auto& users = node.get_users();
            const bool all_shape_of = !users.empty() && std::all_of(users.begin(), users.end(), [](const program_node* u) {
                return u != nullptr && u->is_type<shape_of>();
            });
            OPENVINO_ASSERT(all_shape_of,
                            "[GPU] UIA-2a C2 invariant: node ",
                            node.id(),
                            " has exec_mode::noop_skip with no alias port_binding_spec, and is not an all_users_are_shape_of node");
        }
    }
#endif

#if defined(ENABLE_ONEDNN_FOR_GPU) && defined(INPLACE_CONFLICT_DEBUG_CHECKS)
    if (const auto* rep = p.get_inplace_conflict_report()) {
        for (const auto& e : rep->entries) {
            if (!p.has_node(e.writer_id) || e.mem_dep < 0) {
                continue;
            }
            const auto& n = p.get_node(e.writer_id);
            if (n.is_dynamic()) {
                continue;
            }
            if (const auto* impl = n.get_selected_impl(); impl != nullptr && impl->is_onednn()) {
                OPENVINO_ASSERT(impl->post_op_structure_matches(get_compiled_post_op_slots(n.get_fused_primitives_onednn(), 0, {}).kinds),
                                "[GPU] 1a I-1a-4: the rebuilt impl of ",
                                n.id(),
                                " does not match its frozen post-op list");
            }
            for (const auto& fe : n.get_fused_primitives_onednn()) {
                const bool still_sum = (fe.op_type == onednn_post_op_type::sum || fe.op_type == onednn_post_op_type::optimized_sum);
                const bool still_mul = (fe.op_type == onednn_post_op_type::binary_mul_inplace);
                OPENVINO_ASSERT(!((e.origin == edge_origin::onednn_mul ? still_mul : still_sum) && fe.mem_dep == static_cast<size_t>(e.mem_dep)),
                                "[GPU] 1a I-1a-4: ",
                                n.id(),
                                " still holds a frozen in-place post-op at the downgraded dependency ",
                                e.mem_dep);
            }
        }
    }
#endif

#if defined(ENABLE_ONEDNN_FOR_GPU) && defined(F5_DEBUG_CHECKS)
    // D1: I-F5-1 holds for every static node: a frozen sum survives only on a oneDNN impl and only if the decision function agrees.
    for (const auto& node_ptr : p.get_processing_order()) {
        const auto& node = *node_ptr;
        if (node.is_dynamic()) {
            continue;
        }
        for (const auto& e : node.get_fused_primitives_onednn()) {
            if (e.op_type != onednn_post_op_type::sum && e.op_type != onednn_post_op_type::optimized_sum) {
                continue;
            }
            const auto reason = onednn_eltwise_fusing_helpers::frozen_sum_downgrade_reason(node, static_cast<int32_t>(e.mem_dep));
            OPENVINO_ASSERT(reason == onednn_eltwise_fusing_helpers::sum_downgrade_reason::none,
                            "[GPU] F5 D1: node ", node.id(), " keeps a frozen sum on dep ", e.mem_dep, " but the decision function says reason ",
                            static_cast<int>(reason));
        }
    }
#endif  // F5_DEBUG_CHECKS
}
