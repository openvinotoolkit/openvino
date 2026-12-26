// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "alias_analysis.h"
#include "alias_validation.h"
#include "exec_axis.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "pass_manager.h"
#include "primitive_inst.h"
#include "primitive_type.h"
#include "program_helpers.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

#ifdef ENABLE_ONEDNN_FOR_GPU
#    include <impls/onednn/utils.hpp>

#    include "intel_gpu/graph/serialization/weights_reorder_params.hpp"
#endif

using namespace cldnn;

// Debug assertion of the in-place conflict resolution (zero Release cost); the matching check of the final graph lives in program.cpp under the same macro.
#ifndef INPLACE_CONFLICT_DEBUG_CHECKS
#    ifndef NDEBUG
#        define INPLACE_CONFLICT_DEBUG_CHECKS 1
#    endif
#endif

// Debug assertions of the sum re-freeze (zero Release cost). Temporarily define ONEDNN_SUM_REFREEZE_DEBUG_CHECKS to 1 to exercise them in an NDEBUG build.
#ifndef ONEDNN_SUM_REFREEZE_DEBUG_CHECKS
#    ifndef NDEBUG
#        define ONEDNN_SUM_REFREEZE_DEBUG_CHECKS 1
#    endif
#endif

void add_onednn_optimization_attributes::run(program& p) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    for (const auto& node : p.get_processing_order()) {
        if (node->get_preferred_impl_type() == impl_types::onednn
            && !node->is_dynamic()) {
            node->init_onednn_primitive_attributes();
        }
    }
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
    OPENVINO_ASSERT(onednn_params != nullptr, "[GPU] a oneDNN impl carries non-oneDNN weights reorder params");
    return onednn_params->_out_desc;
}

// Re-creates the oneDNN impl of `node` from the patched attributes. `what` only feeds the error messages (e.g. "downgrading the in-place sum
// to binary_add"). Same impl type only; fails loudly when the new impl expects a
// weights layout other than the one the weights dependency was already reordered to (no reorder insertion at this stage, it runs
// after propagate_constants, so a freshly inserted constant reorder would be neither folded nor given an impl).
void rebuild_onednn_impl(program& p, program_node& node, const char* what) {
    const auto* old_impl = node.get_selected_impl();
    OPENVINO_ASSERT(old_impl != nullptr && old_impl->is_onednn());
    const auto* const old_manager = old_impl->m_manager;
    const auto old_weights_md = expected_weights_md(*old_impl);

    auto params = node.get_kernel_impl_params();
    std::unique_ptr<primitive_impl> new_impl;
    try {
        // Fall back to the type's default creation only when the old impl has no manager; a failure of the manager is not masked.
        new_impl = old_manager != nullptr ? old_manager->create(node, *params) : node.type()->create_impl(node);
    } catch (const std::exception& e) {
        OPENVINO_THROW("[GPU] cannot re-create the oneDNN impl of ", node.id(), " after ", what, ": ", e.what());
    }
    OPENVINO_ASSERT(new_impl && new_impl->is_onednn(),
                    "[GPU] frozen in-place check: re-creating the impl of ", node.id(), " after ", what, " did not give a oneDNN impl");

    if (!p.is_internal_program()) {
        const auto new_weights_md = expected_weights_md(*new_impl);
        const bool same = (!old_weights_md && !new_weights_md) || (old_weights_md && new_weights_md && *old_weights_md == *new_weights_md);
        OPENVINO_ASSERT(same,
                        "[GPU] frozen in-place check: ", what, " (node ", node.id(), ")",
                        " changes the weights layout the oneDNN impl expects; the weights dependency was reordered for the old impl");
    }

    node.set_selected_impl(std::move(new_impl));
    auto* impl = node.get_selected_impl();
    auto new_params = node.get_kernel_impl_params();
    p.get_kernels_cache().add_kernels_source(*new_params, impl->get_kernels_source());
}

// A frozen in-place oneDNN post-op of a static node (sum or binary_mul_inplace) that survived the structural downgrade of the frozen check.
struct inplace_candidate {
    program_node* node = nullptr;
    int32_t mem_dep = -1;
    edge_origin origin = edge_origin::onednn_sum;
};

// Builds a plan that downgrades every candidate (no analysis involved): used when the program has no usable exec axis.
// Downgrading is always the safe direction.
inplace_conflict_plan downgrade_all(const std::vector<inplace_candidate>& cand, war_downgrade_reason why) {
    inplace_conflict_plan plan;
    for (const auto& c : cand) {
        inplace_conflict_action a;
        a.writer = c.node;
        a.mem_dep = c.mem_dep;
        a.origin = c.origin;
        a.why = why;
        plan.actions.push_back(std::move(a));
    }
    return plan;
}

// The memory mode and the program-level gates. Returns the reason the pass is skipped for the whole program (none = run).
program_skip_reason program_level_skip_reason(const program& p, const std::vector<inplace_candidate>& cand) {
    if (!memory_mode_unified(p)) {
        return program_skip_reason::legacy_mode;   // memory_optimization_mode=legacy: the in-place sum / mul decisions stay exactly those of the frozen check
    }
    if (cand.empty()) {
        return program_skip_reason::no_candidates;
    }
    if (p.is_internal_program()) {
        return program_skip_reason::internal;   // internal programs (propagate_constants, unfused subgraphs) have no usable network-level time axis
    }
    if (p.is_body_program()) {
        return program_skip_reason::body;       // body networks have their own order and back edges
    }
    if (p.get_config().get_queue_type() != QueueTypes::in_order) {
        return program_skip_reason::oooq;       // unreachable with oneDNN (execution_config forces in_order), kept as the same guard war_safe has
    }
    return program_skip_reason::none;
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
        // carry a frozen mul_inplace that its impl binding rejects) only gets its label changed: no md / attrs / impl.
        bool changed = false;
        if (is_mul) {
            changed = onednn ? n.downgrade_onednn_mul_inplace_to_binary_mul(static_cast<size_t>(a.mem_dep))
                             : n.relabel_frozen_mul_inplace_as_binary_mul(static_cast<size_t>(a.mem_dep));
        } else {
            changed = onednn ? n.downgrade_onednn_sum_to_binary_add(static_cast<size_t>(a.mem_dep))
                             : n.relabel_frozen_sum_as_binary_add(static_cast<size_t>(a.mem_dep));
        }
        // The planner and the frozen list must agree (every action comes from a frozen entry): fail loudly in Release too.
        OPENVINO_ASSERT(changed, "[GPU] in-place conflict resolution: no frozen in-place entry to downgrade for ", n.id(), " dep ", a.mem_dep, " origin ", to_string(a.origin));
        GPU_DEBUG_LOG << "[inplace_conflict] downgrade " << n.id() << " dep " << a.mem_dep << " origin " << to_string(a.origin) << " why " << to_string(a.why)
                      << " reasons " << a.r.reasons << std::endl;
        if (changed) {
            if (onednn && std::find(rebuild.begin(), rebuild.end(), &n) == rebuild.end()) {
                rebuild.push_back(&n);
            }
            // Diagnostic (read-only, from the existing witnesses): every witness reader is itself a can_be_optimized node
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
    // one rebuild per node (a node holds at most one in-place post-op, so the frozen check and the conflict resolution never both rebuild the same node)
    for (auto* n : rebuild) {
        rebuild_onednn_impl(p, *n, "downgrading the in-place post-op (sum to binary_add / binary_mul_inplace to binary_mul)");
    }
#    ifdef INPLACE_CONFLICT_DEBUG_CHECKS
    // the downgraded nodes are consistent again: compiled chain matches the list, and no sum slot remains at the downgraded dependency.
    for (const auto* n : rebuild) {
        const auto* impl = n->get_selected_impl();
        OPENVINO_ASSERT(impl != nullptr && impl->post_op_structure_matches(get_compiled_post_op_slots(n->get_fused_primitives_onednn(), 0, {}).kinds),
                        "[GPU] in-place conflict resolution: the rebuilt impl of ", n->id(), " does not match its frozen post-op list");
    }
    for (const auto& a : plan.actions) {
        if (a.why == war_downgrade_reason::none) {
            continue;
        }
        const auto& n = p.get_node(a.writer->id());
        for (const auto& e : n.get_fused_primitives_onednn()) {
            const bool still_sum = (e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum);
            const bool still_mul = e.op_type == onednn_post_op_type::binary_mul_inplace;
            const bool still_frozen = a.origin == edge_origin::onednn_mul ? still_mul : still_sum;
            OPENVINO_ASSERT(!still_frozen || e.mem_dep != static_cast<size_t>(a.mem_dep),
                            "[GPU] in-place conflict resolution: ", n.id(), " still holds a frozen in-place post-op at the downgraded dependency ", a.mem_dep);
        }
        if (a.origin == edge_origin::onednn_mul && n.get_selected_impl() != nullptr && n.get_selected_impl()->is_onednn()) {
            // the compiled slot of the vetoed mul is a plain binary_mul now
            const auto slots = get_compiled_post_op_slots(n.get_fused_primitives_onednn(), static_cast<size_t>(a.mem_dep), {onednn_post_op_type::binary_mul});
            OPENVINO_ASSERT(!slots.slot || !n.get_selected_impl()->is_binary_mul_inplace_post_op(slots.kinds, *slots.slot),
                            "[GPU] in-place conflict resolution: the rebuilt impl of ", n.id(), " still compiles a binary_mul_inplace at the vetoed slot");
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
#ifdef ENABLE_ONEDNN_FOR_GPU
    std::vector<inplace_candidate> candidates;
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
        const bool is_onednn_impl = node.get_selected_impl() != nullptr && node.get_selected_impl()->is_onednn();
        for (const auto mem_dep : frozen_sum_deps) {
            const auto reason = onednn_eltwise_fusing_helpers::frozen_sum_downgrade_reason(node, static_cast<int32_t>(mem_dep));
            if (reason == onednn_eltwise_fusing_helpers::sum_downgrade_reason::none) {
                continue;
            }
            GPU_DEBUG_LOG << "[sum re-freeze] downgrade in-place sum of " << node.id() << " (dep " << mem_dep << ") to binary_add, reason "
                          << static_cast<int>(reason) << std::endl;
            if (is_onednn_impl) {
                downgraded |= node.downgrade_onednn_sum_to_binary_add(mem_dep);
            } else {
                // Non-oneDNN node: the list is a label only; do not build an md / attrs / impl.
                node.relabel_frozen_sum_as_binary_add(mem_dep);
            }
        }
        if (downgraded && is_onednn_impl) {
            rebuild_onednn_impl(p, node, "downgrading the in-place sum to binary_add");
        }
        // What is still in place after the frozen check is the candidate set of the in-place conflict resolution (same traversal, no extra pass)
        for (const auto& e : node.get_fused_primitives_onednn()) {
            if (e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum) {
                candidates.push_back({&node, static_cast<int32_t>(e.mem_dep), edge_origin::onednn_sum});
            } else if (e.op_type == onednn_post_op_type::binary_mul_inplace) {
                candidates.push_back({&node, static_cast<int32_t>(e.mem_dep), edge_origin::onednn_mul});
            }
        }
    }

    // In-place conflict resolution: the single write-after-read detection point. Pure plan over war_safe, then one downgrade + rebuild
    // per node. Only downgrades; never inserts a copy.
    auto report = std::make_unique<inplace_conflict_report>();
    report->candidates = candidates.size();
    report->skipped_reason = program_level_skip_reason(p, candidates);
    if (report->skipped_reason != program_skip_reason::none) {
        if (report->skipped_reason == program_skip_reason::internal || report->skipped_reason == program_skip_reason::body ||
            report->skipped_reason == program_skip_reason::oooq) {
            report->program_level_skipped = candidates.size();
        }
    } else {
        inplace_conflict_plan plan;
        const auto aa = alias_analysis::build(p);   // MAY envelope of the compiled graph, no hypothetical edges
        const auto axis = exec_axis::build(p);
        if (!axis.valid()) {
            // Debug builds treat a missing execution axis as a bug. Release builds fall back to the safe direction: every candidate is
            // downgraded (only ever downgraded, never kept or upgraded) and recorded as a downgrade entry with reason no_axis in the conflict report.
            OPENVINO_DEBUG_ASSERT(false, "[GPU] in-place conflict resolution: in_order program without a normalized exec axis");
            plan = downgrade_all(candidates, war_downgrade_reason::no_axis);
        } else {
            plan = plan_inplace_conflict_resolution(aa, axis);
            // a candidate without a live in-place edge is not planned (frozen list and live graph disagree, e.g. a frozen mul_inplace that
            // the live predicate rejects: only the impl binding keeps it from aliasing): count and log it instead of skipping silently
            for (const auto& c : candidates) {
                const bool planned = std::any_of(plan.actions.begin(), plan.actions.end(),
                                                 [&](const inplace_conflict_action& a) { return a.writer == c.node && a.mem_dep == c.mem_dep; });
                if (!planned) {
                    ++report->no_edge;
                    GPU_DEBUG_LOG << "[inplace_conflict] no live in-place edge for candidate " << c.node->id() << " dep " << c.mem_dep
                                  << " origin " << to_string(c.origin) << std::endl;
                }
            }
        }
        apply_inplace_conflict_plan(p, plan, *report);
    }
    GPU_DEBUG_LOG << report->summary() << std::endl;
    p._inplace_conflict_report = std::move(report);

#    ifdef ONEDNN_SUM_REFREEZE_DEBUG_CHECKS
    // The consistency invariant holds for every static node: a frozen sum survives only on a oneDNN impl and only if the decision function agrees.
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
                            "[GPU] node ",
                            node.id(),
                            " keeps a frozen sum on dep ",
                            e.mem_dep,
                            " but the decision function says reason ",
                            static_cast<int>(reason));
        }
    }
#    endif  // ONEDNN_SUM_REFREEZE_DEBUG_CHECKS
#else
    (void)p;
#endif  // ENABLE_ONEDNN_FOR_GPU
}
