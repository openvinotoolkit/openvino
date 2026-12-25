// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pass_manager.h"
#include "program_node.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "program_helpers.h"
#include "alias_analysis.h"
#include "class_level_memory_dependencies.h"
#include "stateless_kv_inst.h"
#include "intel_gpu/runtime/itt.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include <algorithm>
#include <set>
#include <vector>

using namespace cldnn;

namespace {
// Nodes whose buffer the output may expose as its own at runtime: an optimized-out output is a view of the buffer of
// its input, and a condition may pass the buffer of an input through (see condition_node::get_inputs_forwarded_to_outputs()).
// Unlike the buffer of the output itself, those buffers may come from the memory pool.
std::vector<program_node*> get_output_aliases(program_node& output) {
    std::vector<program_node*> aliases;
    auto* node = &output;
    while (true) {
        if (node->is_type<condition>()) {
            const auto forwarded = node->as<condition>().get_inputs_forwarded_to_outputs();
            aliases.insert(aliases.end(), forwarded.begin(), forwarded.end());
        }
        if ((!node->can_be_optimized() && !node->is_runtime_skippable()) || node->get_dependencies().empty()) {
            break;
        }
        node = &node->get_dependency(0);
        aliases.push_back(node);
    }
    return aliases;
}
}  // namespace

// Debug assertion of the sum re-freeze (zero Release cost). Temporarily define ONEDNN_SUM_REFREEZE_DEBUG_CHECKS to 1 to exercise it in an NDEBUG build.
#ifndef ONEDNN_SUM_REFREEZE_DEBUG_CHECKS
#    ifndef NDEBUG
#        define ONEDNN_SUM_REFREEZE_DEBUG_CHECKS 1
#    endif
#endif

// Debug assertion of the sum owner marking (zero Release cost). Temporarily define ALIAS_OWNER_DEBUG_CHECKS to 1 to exercise it in an NDEBUG build.
#ifndef ALIAS_OWNER_DEBUG_CHECKS
#    ifndef NDEBUG
#        define ALIAS_OWNER_DEBUG_CHECKS 1
#    endif
#endif

void basic_memory_dependencies::run(program& p) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, "pass::BasicMemoryDependencies");
    auto itr = p.get_processing_order().begin();
    std::vector<size_t> past_outputs;
    size_t owner_diff_count = 0;
    // The owner marking of sum chains only matters for the class-level pool admission of unified_pool; the legacy mode keeps the exact base marking.
    // Intentionally gated by the memory mode, not by the program kind.
    const bool mark_sum_owner = memory_mode_unified(p);
    // unified_pool with the sum root pool active: only the sum WRITERS are marked here. The chain roots / owners are marked by the backfill of
    // class_level_memory_dependencies (every one of them except the promoted sum roots), computed from the same helper. The predicate reads the
    // in-place conflict report, the config and the queue type only: it cannot change between this pass and class_level_memory_dependencies.
    const bool defer_root_marks = class_level::sum_root_pool_active(p);
    std::set<const program_node*> deferred_local;  // bookkeeping for the debug check only (what the marking would already have written)
#ifdef ALIAS_OWNER_DEBUG_CHECKS
    // Nodes marked only by the owner resolution (and not by the legacy chain walk), with their can_share_buffer before the mark.
    struct owner_only_mark {
        program_node* node;
        bool was_non_shareable;
    };
    std::vector<owner_only_mark> owner_only_marks;
    std::set<const program_node*> legacy_marked;  // nodes the legacy sum walk marked (anywhere in the pass)
#endif
    // Nodes whose buffer one of past_outputs may expose, see get_output_aliases()
    std::vector<program_node*> past_output_aliases;
    while (itr != p.get_processing_order().end()) {
        const auto& node = *itr;
        itr++;

        // data primitive can't be reused
        if (node->is_type<data>()) {
            continue;
        }

        // stateless_kv may update input 0 (`past`) in place.
        const bool inplace_kv = node->is_type<stateless_kv>();

        // add my dependencies to restriction list (can't share input.output buffers)
        const auto& deps = node->get_dependencies();
        for (size_t i = 0; i < deps.size(); ++i) {
            if (inplace_kv && i == 0) {
                continue;
            }
            add_memory_dependency(node, deps[i].first);
            add_memory_dependency(deps[i].first, node);
        }

        if (inplace_kv) {
            // The KV cache is written in place into its past buffer: keep both ends of the alias out of pool sharing.
            node->can_share_buffer(false);
            auto* root = &node->get_dependency(0);
            while (root->can_be_optimized() && !root->get_dependencies().empty()) {
                root = &root->get_dependency(0);
            }
            root->can_share_buffer(false);
        }

        // LoRA can reuse the memory of the previous node, but not be optimized
        // So memory dependencies need to be expanded with LoRA dependencies
        if (node->have_user_with_type<lora>()) {
            for (const auto& it : node->get_users().front()->get_dependencies()) {
                add_memory_dependency(node, it.first);
                add_memory_dependency(it.first, node);
            }
        }

        if (node->get_preferred_impl_type() == impl_types::onednn) {
            // Runs after the single re-freeze point, so the answer is "frozen AND live" (the frozen post-op type check in get_reused_eltwmem_idx) and agrees
            // with the dst bindings of the network. Only the in-place sum is handled here; an in-place mul is bound as a restriction
            // carry-over in pass_manager.h (add_memory_dependency chain) and is not a pool-exempt writer.
            // The writer / root / owner resolution lives in onednn_eltwise_fusing_helpers::sum_writer_root_marks (shared with the class-level sum census).
            if (const auto marks = onednn_eltwise_fusing_helpers::sum_writer_root_marks(*node, mark_sum_owner)) {
                auto& eltw_node = *marks->eltw_dep;
                node->can_share_buffer(false);
                // Walk up the in-place chain to mark the root buffer owner as non-shareable. An eltw_node that owns
                // its buffer stays in the pool: add_memory_dependency extends its restrictions through this node.
                auto* root = marks->legacy_root;
                if (root != &eltw_node) {
                    if (defer_root_marks) {
                        deferred_local.insert(root);
                    } else {
                        root->can_share_buffer(false);
                    }
#ifdef ALIAS_OWNER_DEBUG_CHECKS
                    legacy_marked.insert(root);
#endif
                }

                // Concat in the chain: the walk above steps to dep(0) of an in-place concat, i.e. to its first predecessor
                // instead of the holder. The owner by edge direction (slot step first) is the real allocator; mark it as well. The old
                // marking is kept so that no node becomes poolable (neutral transition; unified_pool only). When the dependency is itself the holder of an
                // in-place concat, the owner is that dependency: it is a static can_be_optimized node, i.e. already outside the pool in the legacy mode.
                program_node* owner = mark_sum_owner ? marks->owner : root;
                if (owner != root) {
                    ++owner_diff_count;
#ifdef ALIAS_OWNER_DEBUG_CHECKS
                    owner_only_marks.push_back({owner, !owner->can_share_buffer() || deferred_local.count(owner) != 0});
#endif
                    if (defer_root_marks) {
                        deferred_local.insert(owner);
                    } else {
                        owner->can_share_buffer(false);
                    }
                }

                for (const auto& user : node->get_users()) {
                    add_memory_dependency(user, &eltw_node);
                    add_memory_dependency(user, node);
                }
            }
        }

        // Note we iterate over processing order, it means if primitve has processing num greater than any of outputs,
        // this output has to land on the primitve restriction list. Otherwise memory reuse can corrupt final results.
        // The same holds for the buffers an output may expose. They may come from the pool, which only checks the
        // restrictions of the requesting node, and static memory is allocated in size order, so restrict both ways.
        for (auto* alias : past_output_aliases) {
            add_memory_dependency(node, alias);
            add_memory_dependency(alias, node);
        }
        node->add_memory_dependency(past_outputs);
        // if current node is an output add it to the outputs list after restriction.
        if (node->is_output()) {
            past_outputs.push_back(node->get_unique_id());
            for (auto* alias : get_output_aliases(*node)) {
                if (std::find(past_output_aliases.begin(), past_output_aliases.end(), alias) == past_output_aliases.end()) {
                    past_output_aliases.push_back(alias);
                }
            }
            if (node->is_type<mutable_data>()) {
                // if output is mutable data, then propagate output flag to its dependencies
                for (const auto& dep : node->get_dependencies()) {
                    dep.first->set_output(true);
                }
            }
        }
    }

    if (owner_diff_count != 0) {
        GPU_DEBUG_LOG << "[alias_analysis] sum owner differs from the legacy chain root " << owner_diff_count << " time(s)" << std::endl;
    }

#ifdef ALIAS_OWNER_DEBUG_CHECKS
    // Judged after the main loop (mutable_data propagates the output flag inside it). A node marked only by the owner resolution
    // must already be outside the pool, otherwise this transition would have changed an allocation.
    for (const auto& m : owner_only_marks) {
        const program_node& n = *m.node;
        if (legacy_marked.count(&n) != 0) {
            continue;  // also marked by the legacy walk of another sum: not owner-only
        }
        // a static cbo node that is not runtime skippable bypasses the pool for certain
        OPENVINO_ASSERT(m.was_non_shareable || (n.can_be_optimized() && !n.is_dynamic() && !n.is_runtime_skippable()) || n.is_output() || p.is_internal_program(),
                        "[GPU] alias_analysis: node ", n.id(), " is newly marked non-shareable by the sum owner resolution but was poolable");
    }
#endif  // ALIAS_OWNER_DEBUG_CHECKS

#if defined(ONEDNN_SUM_REFREEZE_DEBUG_CHECKS) && defined(ENABLE_ONEDNN_FOR_GPU)
    // Every static node still carrying a frozen sum (the re-freeze left only consistent ones) is the pool-exempt writer this pass just
    // marked, and get_reused_eltwmem_idx names the same dependency.
    for (const auto& node : p.get_processing_order()) {
        if (node->is_dynamic()) {
            continue;
        }
        for (const auto& e : node->get_fused_primitives_onednn()) {
            if (e.op_type != onednn_post_op_type::sum && e.op_type != onednn_post_op_type::optimized_sum) {
                continue;
            }
            OPENVINO_ASSERT(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*node) == static_cast<int32_t>(e.mem_dep) &&
                                !node->can_share_buffer(),
                            "[GPU] node ", node->id(), " has a frozen sum on dep ", e.mem_dep,
                            " but basic_memory_dependencies did not mark it as the in-place writer");
        }
    }
#endif  // ONEDNN_SUM_REFREEZE_DEBUG_CHECKS
}
