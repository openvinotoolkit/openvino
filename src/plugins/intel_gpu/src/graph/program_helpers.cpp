// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "program_helpers.h"
#include <atomic>
#include "intel_gpu/graph/program.hpp"
#include "adaptive_pooling_inst.h"
#include "arg_max_min_inst.h"
#include "ctc_greedy_decoder_inst.h"
#include "data_inst.h"
#include "experimental_detectron_detection_output_inst.hpp"
#include "experimental_detectron_generate_proposals_single_image_inst.hpp"
#include "experimental_detectron_roi_feature_extractor_inst.hpp"
#include "generate_proposals_inst.h"
#include "inplace_proposal_guard.h"
#include "matrix_nms_inst.h"
#include "multiclass_nms_inst.h"
#include "pooling_inst.h"
#include "proposal_inst.h"
#include "fully_connected_inst.h"
#include "resample_inst.h"
#include "strided_slice_inst.h"
#include "reorder_inst.h"
#include "concatenation_inst.h"
#include "read_value_inst.h"
#include "assign_inst.h"
#include "kv_cache_inst.h"
#include "stateless_kv_inst.h"
#include "condition_inst.h"
#include "loop_inst.h"
#include "input_layout_inst.h"
#include "lora_inst.h"
#include "non_max_suppression_inst.h"
#include "moe_mask_gen_inst.h"
#include "mutable_data_inst.h"
#include "shape_of_inst.h"
#include "transformations/symbolic_transformations/utils.hpp"
#ifdef ENABLE_ONEDNN_FOR_GPU
#include "intel_gpu/graph/serialization/weights_reorder_params.hpp"
#include <impls/onednn/utils.hpp>
#endif
#include <algorithm>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>
#include <sstream>

namespace cldnn {
void program_helpers::reshape_deconvolution_weights(const std::vector<float> &deconv_weights,
    const int channels,
    const int kernel_width,
    const int kernel_height,
    const int scale_factor,
    std::vector<std::vector<std::vector<float> > >& subpixel_weights) {

    std::vector<std::vector<float> > weights(channels);

    int pad_zero_x = kernel_width % 2 == 0 ? 0 : 1;
    int pad_zero_y = kernel_height % 2 == 0 ? 0 : 1;

    // reshape 9x9 deconv weights, for example 32 9x9 deconv weights to 32 10x10 conv weights
    for (int f = 0; f < channels; ++f) {
        for (int kernel_y = 0; kernel_y < kernel_height; ++kernel_y) {
            for (int kernel_x = 0; kernel_x < kernel_width; ++kernel_x) {
                int index = f * kernel_width * kernel_height + kernel_y * kernel_width + kernel_x;
                weights[f].push_back(deconv_weights[index]);
            }
            if (pad_zero_x == 1) {    // pad with zero on x axis
                weights[f].push_back(0.f);
            }
        }
        if (pad_zero_y == 1) {    // pad a line on y axis with zero
            for (int kernel_x = 0; kernel_x < kernel_width + pad_zero_x; ++kernel_x) {
                weights[f].push_back(0.f);
            }
        }
    }

    // reshape 32 10x10 weights to 4 32 5x5 weights
    for (int s = 0; s < scale_factor*scale_factor; ++s) {
        subpixel_weights[s].resize(channels);
    }

    const int kernel_sz = kernel_width + pad_zero_x;

    auto get_row_index = [](int index, const int kernel_sz)->int {
        bool isRowEven = (index / (kernel_sz)) % 2 == 0;
        bool isColEven = (index % 2) == 0;
        int kernel_num = isRowEven ? (isColEven ? 0 : 1) : isColEven ? 2 : 3;
        return kernel_num;
    };

    int feature_num = static_cast<int>(weights.size());
    for (int f = 0; f < feature_num; ++f) {
        for (int i = 0; i < static_cast<int>(weights[f].size()); ++i) {
            int row = get_row_index(i, kernel_sz);
            subpixel_weights[row][f].push_back(weights[f][i]);
        }
    }

    // dump the weights for the shuffled kernel
    int subpixel_conv_num = static_cast<int>(subpixel_weights.size());
    for (int s = 0; s < subpixel_conv_num; ++s) {
        for (int row = 0; row < static_cast<int>(subpixel_weights[s].size()); ++row) {
            std::reverse(std::begin(subpixel_weights[s][row]), std::end(subpixel_weights[s][row]));
        }
    }
}

static bool is_full_tensor(const layout& l) {
    return l.spatial(0) > 1 || l.spatial(1) > 1 || (l.get_spatial_rank() == 3 && l.spatial(2) > 1)
        || l.batch() > 1;
}

void onednn_eltwise_fusing_helpers::for_eltwise(
    const program_node& node, eltwise_mode mode,
    std::function<void(const program_node& p_node,
                    const fused_primitive_desc& desc)> func) {
    for (const auto& fo : node.get_fused_primitives()) {
        if (fo.is_type<eltwise>() && fo.typed_desc<eltwise>()->mode == mode) {
            func(node, fo);
        }
    }
}

static bool is_direct_ancestor(const program_node& child, const program_node& target) {
    // is_direct_ancestor function is added to detect pattern like below from get_add_fusing_type.
    // It is necessary to use onednn sum post operation in such case for better performance.
    // In such case, 'A' can have two connections.
    //   ┌───────┐
    //   │   A   │
    //   └──┬──┬─┘
    //      │  └────────────┐
    //      │           ┌───┴───┐
    //      │post_op    │   B   │
    //      │           └───┬───┘
    //      │  ┌────────────┘
    //   ┌──┴──┴─┐
    //   │   C   │
    //   └───────┘
    if (target.get_users().size() != 2)
        return false;

    // The walk follows dependency(0) only, so this bounds the length of the single-input chain
    // between the two nodes; the equality test precedes the hop, so a bound of N reaches a target
    // at most N - 1 hops away.
    //
    // An attention residual sits 6 hops up. Walking dependency(0) from the projection that carries
    // the post-op, on a graph dump of a multi-head attention block:
    //
    //     0  the output projection            <- carries the fused eltwise sum
    //     1  reshape                          <- heads folded back into the feature axis
    //     2  the attention op
    //     3  reshape                          <- feature axis split into heads
    //     4  the QKV matmul
    //     5  the norm
    //     6  the block input                  <- the residual root, two users
    //
    // 7 is therefore the smallest bound that reaches it, and the bound is kept at that minimum
    // deliberately. Note the two reshapes: it is easy to count this chain as 4 hops from the
    // operator list alone and conclude a bound of 5 or 6 is enough, and both leave every
    // attention residual demoted.
    //
    // Raising it beyond the minimum is not a compile-time cost -- the walk is a bounded pointer
    // chase. It is a trade. What the result decides is add_fusing_type::sum versus binary_add, and
    // both are post-ops on the same onednn primitive: sum lets onednn accumulate into the added
    // tensor's buffer, at the price of disabling implicit concat on that predecessor
    // (prepare_buffer_fusing), inhibiting reorder elimination in two passes (layout_optimizer and
    // remove_redundant_reorders) and blocking buffer sharing (basic_memory_dependencies). So a
    // longer chain should only be admitted against a workload that is measured to want it.
    static constexpr int max_ancestor_walk_depth = 7;

    const auto* iter = &child;
    for (int i = 0; i < max_ancestor_walk_depth; i++) {
        if (iter == &target)
            return true;
        if (iter->get_dependencies().empty())
            break;
        iter = &iter->get_dependency(0);
    }
    return false;
}

bool program_helpers::is_buffer_view_of_input0(const program_node& n, view_resolution mode) {
    if (n.get_dependencies().empty()) {
        return false;
    }
    // owners or stop points of the walk
    if (n.is_type<concatenation>() || n.is_type<read_value>() || n.is_type<input_layout>() || n.is_type<data>() ||
        n.is_type<mutable_data>()) {
        return false;
    }
    // Nodes marked `can_be_optimized` solely because all of their users are `shape_of` never execute or alias `dep(0)`.
    if (!n.is_input() && !n.is_output() && !n.get_users().empty() &&
        !n.is_type<non_max_suppression_gather>() &&
        std::all_of(n.get_users().begin(), n.get_users().end(), [](const program_node* u) { return u->is_type<shape_of>(); })) {
        return false;
    }
    if (n.can_be_optimized() || n.is_runtime_skippable()) {
        return true;
    }
    if (mode == view_resolution::settled_only) {
        return false;
    }
    // Candidates that become views only AFTER the oneDNN attribute freeze (they mirror the passes that run after
    // add_onednn_optimization_attributes: mark_runtime_skippable_nodes and the post-phase remove_redundant_reorders).
    if (n.is_dynamic() || n.has_fused_primitives()) {
        return false;
    }
    if (n.is_type<resample>()) {
        return n.get_input_layout(0) == n.get_output_layout();
    }
    if (n.is_type<strided_slice>()) {
        const auto& in = n.get_input_layout(0);
        const auto& out = n.get_output_layout();
        return in.format == out.format && in.data_type == out.data_type;
    }
    if (n.is_type<reorder>()) {
        // The post-freeze remove_redundant_reorders rewrites reorders freely (chain shrinking, padding merges,
        // duplicate merges), so any plain single-input reorder may end up as a view of its input.
        return n.get_dependencies().size() == 1 && !n.as<reorder>().get_primitive()->has_surface_input();
    }
    return false;
}

int32_t program_helpers::view_source_of_port(const program_node& n, int32_t port, view_resolution mode) {
    if (port < 0 || !is_buffer_view_of_input0(n, mode)) {
        return -1;
    }
    // Runtime sources of output ports of a view node:
    //  - non_max_suppression_gather aliases output k to input k (non_max_suppression_gather_inst::update_output_memory);
    //  - moe_mask_gen_reshape (always can_be_optimized) re-points _outputs[k] to input_memory(k) for k = 0..3 (moe_mask_gen.cpp);
    //  - every other view (crop, reorder, runtime-skippable nodes, e.g. dynamic_quantize which re-points only output 0)
    //    aliases only output 0 to input 0.
    if (n.is_type<non_max_suppression_gather>() || n.is_type<moe_mask_gen_reshape>()) {
        return static_cast<size_t>(port) < n.get_dependencies().size() ? port : -1;
    }
    return port == 0 ? 0 : -1;
}

const program_node* program_helpers::in_place_concat_holder_of(const program_node& n, int32_t port) {
    for (const auto* u : n.get_users()) {
        if (!u->is_type<concatenation>() || !u->can_be_optimized()) {
            continue;
        }
        for (const auto& d : u->get_dependencies()) {
            if (d.first == &n && d.second == port) {
                return u;
            }
        }
    }
    return nullptr;
}

const program_node* program_helpers::in_place_concat_holder_of(const program_node& n) {
    for (const auto* u : n.get_users()) {
        if (u->is_type<concatenation>() && u->can_be_optimized()) {
            return u;
        }
    }
    return nullptr;
}

bool program_helpers::is_or_becomes_output(const program_node& n) {
    if (n.is_output()) {
        return true;
    }
    for (const auto* u : n.get_users()) {
        if (u->is_type<mutable_data>() && is_or_becomes_output(*u)) {
            return true;
        }
    }
    return false;
}

bool program_helpers::is_external_buffer_root(const program_node& n) {
    // The list also covers condition and loop: they re-point their output buffers on every execution (condition
    // postprocess_output_memory, loop back-edge rebinding), so a writer dst bound at construction time goes stale.
    return n.is_type<condition>() || n.is_type<loop>() || n.is_type<input_layout>() || n.is_type<data>() ||
           n.is_type<mutable_data>() || n.is_type<read_value>() || n.is_type<assign>() || n.is_type<kv_cache>() ||
           n.is_type<stateless_kv>() || n.is_constant();
}

program_helpers::buffer_owner program_helpers::resolve_buffer_owner(const program_node& n, view_resolution mode, bool collect_path, int32_t start_port) {
    buffer_owner res;
    // Backward view steps followed by forward slot steps; concat is never a view and settled views cannot be concat
    // predecessors, so the walk is finite. The bound is a safety net only.
    const size_t bound = n.get_program().get_processing_order().size();
    size_t steps = 0;
    const program_node* cur = &n;
    int32_t cur_port = start_port;
    if (collect_path) {
        res.path.push_back(cur);
    }
    res.path_has_output = is_or_becomes_output(*cur);
    // summary of "a multi-output node on the walk is a concat slot on any port" (the runtime ignores ports for concat slots)
    auto note_multi_output_slot = [&](const program_node& x) {
        res.path_has_multi_output_slot = res.path_has_multi_output_slot || (x.get_outputs_count() > 1 && in_place_concat_holder_of(x) != nullptr);
    };
    note_multi_output_slot(*cur);
    while (true) {
        if (const auto* holder = in_place_concat_holder_of(*cur, cur_port)) {
            cur = holder;  // slot step takes precedence
            cur_port = 0;
        } else if (const int32_t src = view_source_of_port(*cur, cur_port, mode); src >= 0) {
            const auto dep = cur->get_dependency_with_port(static_cast<size_t>(src));
            cur = dep.first;
            cur_port = dep.second;
        } else {
            break;
        }
        OPENVINO_ASSERT(++steps <= bound, "[GPU] buffer owner walk does not terminate from node ", n.id());
        if (collect_path) {
            res.path.push_back(cur);
        }
        res.path_has_output = res.path_has_output || is_or_becomes_output(*cur);
        note_multi_output_slot(*cur);
    }
    res.owner = cur;
    res.owner_port = cur_port;
    return res;
}

namespace {
// F10 helper (allocation-free, recursive over concat cascades): true if any predecessor slot of the in-place concat
// `holder` has a reader other than the holder (or is a network output), or is itself a concat holding such slots.
bool concat_slots_have_other_readers(const program_node& holder) {
    for (const auto& d : holder.get_dependencies()) {
        const auto* s = d.first;
        if (s->is_output()) {
            return true;
        }
        for (const auto* u : s->get_users()) {
            if (u != &holder) {
                return true;
            }
        }
        if (s->is_type<concatenation>() && s->can_be_optimized() && concat_slots_have_other_readers(*s)) {
            return true;
        }
    }
    return false;
}

// UIA-2b-sum predicate S: "every reader of the storage class of dep_node other than p_node is an ancestor of p_node".
// Reads only data reachability (no processing order). The storage class is the buffer owner of dep_node plus the forward
// closure of views of it. Returns unmodeled when the bounded HEAD predicate must decide instead: a concat is involved
// (F10 and the slot rules own that case), or any reader is a shape_of / CPU / stateful node.
enum class sum_chain_verdict { unmodeled, no, yes };

bool reader_is_unmodeled(const program_node& u) {
    if (u.is_type<shape_of>() || u.is_in_shape_of_subgraph() || u.is_type<read_value>() || u.is_type<assign>() || u.is_type<kv_cache>() ||
        u.is_type<stateless_kv>() || u.is_type<condition>() || u.is_type<loop>() || u.get_preferred_impl_type() == impl_types::cpu) {
        return true;
    }
    return u.get_selected_impl() != nullptr && u.get_selected_impl()->is_cpu();
}

#ifndef NDEBUG
std::atomic<uint64_t> g_reachability_sum_verdict_calls{0};
std::atomic<bool> g_post_freeze_disabled_for_test{false};
#endif

sum_chain_verdict reachability_sum_verdict(const program_node& p_node, const program_node& dep_node, int32_t dep_port,
                                           program_helpers::view_resolution mode) {
#ifndef NDEBUG
    g_reachability_sum_verdict_calls.fetch_add(1, std::memory_order_relaxed);
#endif
    if (p_node.is_in_shape_of_subgraph() || dep_node.is_in_shape_of_subgraph()) {
        return sum_chain_verdict::unmodeled;
    }
    const auto owner = program_helpers::resolve_buffer_owner(dep_node, mode, /*collect_path=*/true, dep_port);
    if (owner.owner->is_type<concatenation>() || owner.owner_port != 0) {
        return sum_chain_verdict::unmodeled;
    }
    for (const auto* n : owner.path) {
        if (n->is_type<concatenation>() || n->get_outputs_count() > 1) {
            return sum_chain_verdict::unmodeled;
        }
    }
    // readers of the storage class: non-view users of every member of the forward view closure of the owner
    std::vector<const program_node*> members{owner.owner};
    std::vector<const program_node*> readers;
    for (size_t i = 0; i < members.size(); i++) {
        const auto* m = members[i];
        for (const auto* u : m->get_users()) {
            bool is_view_of_m = false;
            for (size_t d = 0; d < u->get_dependencies().size() && !is_view_of_m; d++) {
                const auto dep = u->get_dependency_with_port(d);
                if (dep.first != m) {
                    continue;
                }
                const int32_t src = program_helpers::view_source_of_port(*u, 0, mode);
                is_view_of_m = (src == static_cast<int32_t>(d) && dep.second == 0);
            }
            if (is_view_of_m) {
                if (std::find(members.begin(), members.end(), u) == members.end()) {
                    members.push_back(u);
                }
            } else {
                readers.push_back(u);
            }
        }
    }
    std::vector<const program_node*> to_check;
    for (const auto* r : readers) {
        if (r == &p_node) {
            continue;
        }
        if (reader_is_unmodeled(*r)) {
            return sum_chain_verdict::unmodeled;
        }
        to_check.push_back(r);
    }
    if (to_check.empty()) {
        return sum_chain_verdict::yes;
    }
    // ancestors of p_node (reverse BFS over data dependencies)
    std::unordered_set<const program_node*> anc;
    std::vector<const program_node*> stack{&p_node};
    while (!stack.empty()) {
        const auto* n = stack.back();
        stack.pop_back();
        for (const auto& d : n->get_dependencies()) {
            if (anc.insert(d.first).second) {
                stack.push_back(d.first);
            }
        }
    }
    for (const auto* r : to_check) {
        if (anc.count(r) == 0) {
            return sum_chain_verdict::no;
        }
    }
    return sum_chain_verdict::yes;
}

bool unbounded_sum_chain_enabled(const program_node& p_node) {
    const auto& prog = p_node.get_program();
    const auto& cfg = prog.get_config();
    return cfg.get_enable_unbounded_onednn_sum_chain() && cfg.get_enable_inplace_conflict_resolution() &&
           cfg.get_queue_type() == QueueTypes::in_order && !prog.is_body_program();
}
}  // namespace

add_fusing_type onednn_eltwise_fusing_helpers::get_add_fusing_type(
    const program_node& p_node, const fused_primitive_desc& desc, add_fusing_query q) {
    if (!desc.is_type<eltwise>()) {
        return add_fusing_type::not_supported;
    }
    if (desc.typed_desc<eltwise>()->mode != eltwise_mode::sum) {
        return add_fusing_type::not_supported;
    }
    if (!desc.has_outer_dep()) {
        return add_fusing_type::not_supported;
    }
    // prepare_primitive_fusing only fuses a two-input eltwise with p_node as one input, so exactly one
    // dependency arrives here and the single index below is enough.
    OPENVINO_ASSERT(desc.deps.size() == 1,
                    "[GPU] A fused eltwise sum must bring exactly one dependency, got ",
                    desc.deps.size(),
                    " on node ",
                    p_node.id());
    auto& dep_node = p_node.get_dependency(desc.outer_dep_start_idx);
    auto p_layout = p_node.get_output_layout();
    auto d_layout = dep_node.get_output_layout();

    if (p_node.is_dynamic() || dep_node.is_dynamic()) {
        return add_fusing_type::not_supported;
    }

    // dep_node's buffer owner, resolved at most once and only when a clause needs it; the F11, F10 and F6 clauses below
    // share it. Exact queries can run per inference (static can_be_optimized resample users re-bind their sum dst via
    // rebind_onednn_reuse_optimized_dst_if_needed -> get_reused_eltwmem_idx), so the walk is allocation-free:
    // collect_path stays false and F6 reads the path_has_output summary instead of the path itself.
    std::optional<program_helpers::buffer_owner> dep_owner_cache;
    auto dep_owner = [&]() -> const program_helpers::buffer_owner& {
        if (!dep_owner_cache) {
            dep_owner_cache = program_helpers::resolve_buffer_owner(
                dep_node, program_helpers::view_resolution::include_post_freeze_candidates, /*collect_path=*/false,
                /*start_port=*/p_node.get_dependency_with_port(static_cast<size_t>(desc.outer_dep_start_idx)).second);
        }
        return *dep_owner_cache;
    };

    // onednn accumulates a sum post-op into dep_node's buffer, so p_node must not also read it;
    // is_direct_ancestor answers yes for an own input too
    auto p_node_consumes_dep_node = [&]() {
        // has_outer_dep() above rejects a negative index.
        const auto outer_dep_start_idx = static_cast<size_t>(desc.outer_dep_start_idx);
        for (size_t i = 0; i < outer_dep_start_idx; i++) {
            const auto& in = p_node.get_dependency(i);
            if (&in == &dep_node)
                return true;
            // F11: p_node must not read dep_node's buffer through a view on its own inputs either. Views that only
            // appear after the freeze (static no-op resample/strided_slice, reorders) are included, so the freeze
            // and the post-freeze callers resolve identically.
            if (q == add_fusing_query::exact) {
                if (program_helpers::resolve_buffer_owner(in,
                                                          program_helpers::view_resolution::include_post_freeze_candidates,
                                                          /*collect_path=*/false,
                                                          /*start_port=*/p_node.get_dependency_with_port(i).second)
                        .owner == dep_owner().owner)
                    return true;
            }
        }
        return false;
    };

    // F10: the dst would overwrite in-place concat slots that have readers other than the concat. Conservative
    // Pre-0 placeholder for the Phase 1a war_safe rule (it also rejects readers that run before p_node); any
    // relaxation must be applied to this predicate at the freeze, because F5 can only downgrade later.
    // NOTE: until F5, the frozen value and this live value can still diverge for reasons outside F10/F11
    // (users count, padding, the identity test after reorder removal).
    auto overwrites_shared_concat_slot = [&]() {
        if (q != add_fusing_query::exact) {
            return false;
        }
        const auto* owner = dep_owner().owner;
        if (owner->is_type<concatenation>() && owner->can_be_optimized() && concat_slots_have_other_readers(*owner)) {
            return true;
        }
        // The port-aware owner walk resolves (M, a) to M even when a different port b of the multi-output node M is an in-place
        // concat slot. The runtime ignores ports for concat slots (concatenation.cpp replaces all predecessor outputs with the
        // concat's vector, primitive_inst.cpp binds port 0), so the dst could overlap the concat buffer. Stay conservative: reject
        // when any node on the dependency walk is a multi-output slot of an optimized concat on ANY port.
        return dep_owner().path_has_multi_output_slot;
    };

    // F6/F13: the dst of the sum is dep_node's buffer, so it must be neither an externally owned buffer (input_layout is
    // replaced by set_data without notifying the writer; data, mutable_data and variable buffers are not ours to
    // overwrite) nor a buffer that is or becomes user-visible. Exact only: guard_superset stays a superset of exact.
    auto writes_external_or_visible_buffer = [&]() {
        if (q != add_fusing_query::exact) {
            return false;
        }
        if (program_helpers::is_or_becomes_output(p_node)) {
            return true;
        }
        const auto& bo = dep_owner();
        if (program_helpers::is_external_buffer_root(*bo.owner)) {
            return true;
        }
        // any node from dep to owner (concat holders and view steps included) is or becomes a network output
        return bo.path_has_output;
    };

    // The reader condition of the sum. HEAD: dep has one user, or p sits <= 6 dep(0) hops below dep (bounded walk). UIA-2b-sum (sub-switch
    // enable_unbounded_onednn_sum_chain, in_order, non-body): predicate S, with the HEAD predicate as the fallback for cases S does not model.
    // A pre-freeze query that S rejects marks p, and the freeze never upgrades a marked p (exact result stays binary).
    auto chain_ok = [&]() {
        const bool head = dep_node.get_users().size() == 1 || is_direct_ancestor(p_node, dep_node);
        if (!unbounded_sum_chain_enabled(p_node)) {
            return head;
        }
        if (p_node.is_onednn_sum_early_rejected()) {
            return false;
        }
        const auto mode = q == add_fusing_query::exact ? program_helpers::view_resolution::include_post_freeze_candidates
                                                       : program_helpers::view_resolution::settled_only;
        const auto verdict = reachability_sum_verdict(
            p_node, dep_node, p_node.get_dependency_with_port(static_cast<size_t>(desc.outer_dep_start_idx)).second, mode);
        if (verdict == sum_chain_verdict::unmodeled) {
            return head;
        }
        if (verdict == sum_chain_verdict::no && q == add_fusing_query::guard_superset) {
            p_node.mark_onednn_sum_early_rejected();
        }
        return verdict == sum_chain_verdict::yes;
    };

    if (is_full_tensor(p_layout) && is_full_tensor(d_layout)) {
        if (data_type_traits::size_of(p_layout.data_type) == data_type_traits::size_of(d_layout.data_type)
            && p_layout.format == d_layout.format && p_layout.get_tensor() == d_layout.get_tensor()
            && p_layout.data_padding == d_layout.data_padding
            && chain_ok()
            && !dep_node.is_constant()
            && !p_node.is_type<pooling>()
            && !p_node.is_output()
            // Only matters for guard_superset: in exact mode any input_layout owner is rejected by F6 below.
            && (!dep_node.is_type<input_layout>() || dep_node.get_users().size() <= 1)
            && !p_node_consumes_dep_node()
            && !overwrites_shared_concat_slot()
            && !writes_external_or_visible_buffer()) {
            return add_fusing_type::sum;
        }
        if (p_layout.get_tensor() == d_layout.get_tensor()) {
            return add_fusing_type::binary_per_tensor;
        }
    }

    return add_fusing_type::binary_per_oc;
}

// F17 M3b/M3c helper (allocation-free, recursion only over the forward view chain of `cur`): true if the buffer of `cur` is, or is
// viewed by, a network output (M3b), or is a slot of a concat that is or may become in-place (M3c). The walk advances ONLY to users
// that are settled views of input 0 of exactly `cur` (C3): other users own their buffers and do not share dst.
bool onednn_eltwise_fusing_helpers::forward_view_chain_is_visible_or_concat_slot(const program_node& cur) {
    if (program_helpers::is_or_becomes_output(cur)) {
        return true;
    }
    for (const auto* u : cur.get_users()) {
        if (u->is_type<concatenation>() && (u->can_be_optimized() || u->is_runtime_skippable())) {
            return true;
        }
    }
    for (const auto* u : cur.get_users()) {
        if (!u->get_dependencies().empty() && &u->get_dependency(0) == &cur &&
            program_helpers::is_buffer_view_of_input0(*u, program_helpers::view_resolution::settled_only) &&
            forward_view_chain_is_visible_or_concat_slot(*u)) {
            return true;
        }
    }
    return false;
}

// F17 M8 / F5: the type recorded at the oneDNN attribute freeze (and possibly downgraded by the F5 re-freeze) for the fused op whose
// outer dependency is `outer_dep_idx`. Keyed by mem_dep, not by position (the list is reordered/pruned by post-op optimization).
bool onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(const program_node& node, int32_t outer_dep_idx, eltwise_mode mode) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    for (const auto& e : node.get_fused_primitives_onednn()) {
        if (e.mem_dep != static_cast<size_t>(outer_dep_idx)) {
            continue;
        }
        if (mode == eltwise_mode::sum) {
            if (e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum)
                return true;
        } else if (e.op_type == onednn_post_op_type::binary_mul_inplace) {
            return true;
        }
    }
#else
    (void)node;
    (void)outer_dep_idx;
    (void)mode;
#endif
    return false;
}

onednn_eltwise_fusing_helpers::sum_downgrade_reason onednn_eltwise_fusing_helpers::frozen_sum_downgrade_reason(const program_node& n,
                                                                                                             int32_t mem_dep) {
    // The single decision function of F5: the re-freeze pass, the cache-import check and the debug assertions all call it.
    if (n.get_preferred_impl_type() != impl_types::onednn) {
        return sum_downgrade_reason::preferred_not_onednn;
    }
    if (n.is_in_shape_of_subgraph()) {
        return sum_downgrade_reason::in_shape_of_subgraph;
    }
    if (!n.get_selected_impl() || !n.get_selected_impl()->is_onednn()) {
        return sum_downgrade_reason::impl_not_onednn;
    }
    if (mem_dep < 0 || static_cast<size_t>(mem_dep) >= n.get_dependencies().size() || n.get_dependency_with_port(mem_dep).second != 0) {
        return sum_downgrade_reason::dep_port_not_zero;
    }
    // the same predicate the unbound dst binding uses: the writer (or a view chain starting at it) must not be a concat slot
    if (forward_view_chain_is_visible_or_concat_slot(n)) {
        return sum_downgrade_reason::writer_is_concat_slot_or_visible;
    }
    const fused_primitive_desc* sum_op = nullptr;
    for (const auto& fused_op : n.get_fused_primitives()) {
        if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1 && fused_op.has_outer_dep() && fused_op.outer_dep_start_idx == mem_dep &&
            fused_op.typed_desc<eltwise>()->mode == eltwise_mode::sum) {
            sum_op = &fused_op;
            break;
        }
    }
    if (!sum_op || get_add_fusing_type(n, *sum_op) != add_fusing_type::sum) {
        return sum_downgrade_reason::live_not_sum;
    }
    return sum_downgrade_reason::none;
}

// binary_mul_inplace: oneDNN matmul post-op whose src1 may alias dst. Unlike sum the alias is
// optional (plain binary_mul otherwise), so this only checks the buffers are interchangeable:
// FC only, dynamic via ov::Symbol, exact layout match, single user.
bool onednn_eltwise_fusing_helpers::can_use_mul_inplace(const program_node& p_node, const fused_primitive_desc& desc) {
    if (!desc.is_type<eltwise>() || desc.typed_desc<eltwise>()->mode != eltwise_mode::prod || !desc.has_outer_dep()
        || !p_node.is_type<fully_connected>()) {
        return false;
    }

    auto& dep_node = p_node.get_dependency(desc.outer_dep_start_idx);
    auto p_layout = p_node.get_output_layout();
    auto d_layout = dep_node.get_output_layout();

    if (p_layout.is_dynamic() || d_layout.is_dynamic()) {
        if (p_layout.data_type != d_layout.data_type || p_layout.format != d_layout.format
            || p_layout.data_padding != d_layout.data_padding) {
            return false;
        }
        const auto& p_pshape = p_layout.get_partial_shape();
        const auto& d_pshape = d_layout.get_partial_shape();
        if (p_pshape.rank().is_dynamic() || d_pshape.rank().is_dynamic() || p_pshape.size() != d_pshape.size()) {
            return false;
        }
        for (size_t i = 0; i < p_pshape.size(); ++i) {
            if (!ov::symbol::util::dims_are_equal(p_pshape[i], d_pshape[i])) {
                return false;
            }
        }
    } else if (p_layout != d_layout || !is_full_tensor(p_layout)) {
        return false;
    }

    // M0 (pre-F17 conditions)
    if (dep_node.get_users().size() != 1 || dep_node.is_constant() || p_node.is_output()) {
        return false;
    }

    // F17. The alias is only safe if dep's buffer is exclusively dep's own, read by p_node alone through this one input, and
    // invisible outside the network. Every rule below is a pure structural query: it runs at the freeze, at get_reused_eltwmem_idx
    // callers (also per inference) and must give the same answer to all of them.
    // M6: dst is bound to output port 0 of the dependency
    if (p_node.get_dependency_with_port(desc.outer_dep_start_idx).second != 0) {
        return false;
    }
    // M5: p_node reads dep through another input as well (users == 1 means that is the only way it can read it twice)
    size_t reads_of_dep = 0;
    for (const auto& d : p_node.get_dependencies()) {
        if (d.first == &dep_node) {
            reads_of_dep++;
        }
    }
    if (reads_of_dep != 1) {
        return false;
    }
    // M1: dep must own its buffer. settled_only on purpose: for a mul, "accepted at the freeze, rejected live" is a harmless
    // downgrade and the reverse is stopped by M8; callers all run after the graph passes, when the flags are stable.
    if (program_helpers::is_buffer_view_of_input0(dep_node, program_helpers::view_resolution::settled_only) ||
        program_helpers::in_place_concat_holder_of(dep_node) != nullptr || dep_node.is_type<lora>()) {
        return false;
    }
    // M2: input_layout (replaced by set_data), data, mutable_data, variables, condition, loop
    if (program_helpers::is_external_buffer_root(dep_node)) {
        return false;
    }
    // M3: neither dep nor p_node may be or become user-visible (past_outputs bypasses the restriction carry-over for the latter)
    if (program_helpers::is_or_becomes_output(dep_node) || program_helpers::is_or_becomes_output(p_node)) {
        return false;
    }
    // M3b/M3c: p_node itself, or a view chain starting at it, is visible or a concat slot (dst would write the concat's buffer)
    if (onednn_eltwise_fusing_helpers::forward_view_chain_is_visible_or_concat_slot(p_node)) {
        return false;
    }
    // M4: dep is a concat that is or may become in-place
    if (dep_node.is_type<concatenation>() && (dep_node.can_be_optimized() || dep_node.is_runtime_skippable())) {
        return false;
    }
    // M7: shape_of subgraphs and CPU impls (dynamic nodes that may land on CPU are a Phase 0.5 gap)
    if (dep_node.is_in_shape_of_subgraph() ||
        (dep_node.get_selected_impl() ? dep_node.get_selected_impl()->is_cpu() : dep_node.get_preferred_impl_type() == impl_types::cpu)) {
        return false;
    }
    return true;
}

int32_t onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(const program_node& node) {
    if (node.get_preferred_impl_type() == impl_types::onednn) {
        const auto& spec0 = node.get_port_binding(0);
        if (spec0.anchor == provider_anchor::downstream_holder && spec0.relation == alias_relation::slice_write) {
            return -1;  // G-R1: Concat/mutable_data slot must never alias an eltwise input
        }
        const bool check_spec = node.get_program().has_resolved_inplace_conflicts() || node.get_program().is_loaded_from_cache();
        for (const auto& fused_op : node.get_fused_primitives()) {
            if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1) {
                auto mode = fused_op.typed_desc<eltwise>()->mode;
                bool reuse_eligible = (mode == eltwise_mode::sum && get_add_fusing_type(node, fused_op) == add_fusing_type::sum) ||
                                      (mode == eltwise_mode::prod && can_use_mul_inplace(node, fused_op));
                if (!reuse_eligible)
                    continue;
                if (!fused_op.has_outer_dep())
                    continue;
                if (check_spec) {
                    const alias_relation want_rel = (mode == eltwise_mode::sum) ? alias_relation::overwrite_mandatory
                                                                                : alias_relation::overwrite_optional;
                    if (spec0.is_own_storage() || spec0.relation != want_rel || spec0.anchor != provider_anchor::input_dep ||
                        spec0.edge_idx != fused_op.outer_dep_start_idx) {
                        continue;
                    }
                }
#ifdef ENABLE_ONEDNN_FOR_GPU
                // F17 M8: only ever downgrade. A static node's attrs were frozen once; a live "eligible" answer that disagrees with the
                // frozen post-op type of THIS fused op (e.g. frozen binary_mul / binary_add) must not alias dst, because oneDNN was not
                // told that src1 and dst coincide. Dynamic nodes rebuild their attrs from the same live predicate in update_impl; the
                // impl actually used is checked at the binding points (primitive_inst::reused_eltw_alias_allowed).
                if (!node.is_dynamic() && !is_frozen_inplace_post_op(node, fused_op.outer_dep_start_idx, mode))
                    continue;
#endif
                return fused_op.outer_dep_start_idx;
            }
        }
    }
    return -1;   // if -1, no reused input memory
}

#ifndef NDEBUG
uint64_t onednn_eltwise_fusing_helpers::debug_reachability_sum_verdict_calls() {
    return g_reachability_sum_verdict_calls.load(std::memory_order_relaxed);
}
void onednn_eltwise_fusing_helpers::debug_set_post_freeze_disabled(bool disabled) {
    g_post_freeze_disabled_for_test.store(disabled, std::memory_order_relaxed);
}
#endif

// C5: the same query as get_reused_eltwmem_idx for callers that run after the F5 re-freeze (refreeze_onednn_inplace_post_ops is the last
// graph mutation before prepare_memory_dependencies). For a static node the live result is "frozen AND live" (M8), and a frozen sum implies a
// live exact sum (asserted by F5 D1 in Debug, enforced by I-F5-3 in Release), so the sum clause reads the frozen entry instead of re-running
// the (unbounded) reachability walk for every (node, dependency) pair. Dynamic nodes and every case where the freeze is not authoritative
// keep the live query.
int32_t onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx_post_freeze(const program_node& node) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    const auto& prog = node.get_program();
#ifndef NDEBUG
    const bool disabled_for_test = g_post_freeze_disabled_for_test.load(std::memory_order_relaxed);
#else
    const bool disabled_for_test = false;
#endif
    if (disabled_for_test || !unbounded_sum_chain_enabled(node) || !prog.has_resolved_inplace_conflicts() || prog.is_loaded_from_cache()) {
        return get_reused_eltwmem_idx(node);
    }
    if (node.get_preferred_impl_type() != impl_types::onednn) {
        return -1;
    }
    const auto& spec0 = node.get_port_binding(0);
    if (spec0.anchor == provider_anchor::downstream_holder && spec0.relation == alias_relation::slice_write) {
        return -1;  // G-R1
    }
    for (const auto& fused_op : node.get_fused_primitives()) {
        if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1) {
            const auto mode = fused_op.typed_desc<eltwise>()->mode;
            bool reuse_eligible = false;
            if (mode == eltwise_mode::sum) {
                reuse_eligible = node.is_dynamic() ? get_add_fusing_type(node, fused_op) == add_fusing_type::sum
                                                   : is_frozen_inplace_post_op(node, fused_op.outer_dep_start_idx, eltwise_mode::sum);
            } else if (mode == eltwise_mode::prod) {
                reuse_eligible = can_use_mul_inplace(node, fused_op);
            }
            if (!reuse_eligible || !fused_op.has_outer_dep())
                continue;
            const alias_relation want_rel = (mode == eltwise_mode::sum) ? alias_relation::overwrite_mandatory : alias_relation::overwrite_optional;
            if (spec0.is_own_storage() || spec0.relation != want_rel || spec0.anchor != provider_anchor::input_dep ||
                spec0.edge_idx != fused_op.outer_dep_start_idx) {
                continue;
            }
            if (!node.is_dynamic() && !is_frozen_inplace_post_op(node, fused_op.outer_dep_start_idx, mode))
                continue;
            return fused_op.outer_dep_start_idx;
        }
    }
    return -1;
#else
    return get_reused_eltwmem_idx(node);
#endif
}

void program_helpers::default_propose_inplace_bindings(program_node& node) {
    if (node.is_dynamic() && node.get_preferred_impl_type() == impl_types::onednn) {
        for (const auto& fused_op : node.get_fused_primitives()) {
            if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1 && fused_op.has_outer_dep() &&
                fused_op.typed_desc<eltwise>()->mode == eltwise_mode::prod &&
                onednn_eltwise_fusing_helpers::can_use_mul_inplace(node, fused_op)) {
                inplace_proposal_guard::propose_overwrite(node,
                                                          0,
                                                          fused_op.outer_dep_start_idx,
                                                          binding_certainty::may_alias,
                                                          alias_relation::overwrite_optional,
                                                          exec_mode::run_kernel);
                break;
            }
        }
    }
}

void program_helpers::default_on_inplace_veto(program& p, program_node& node, uint16_t port, int32_t dep_idx) {
    if (node.is_type<read_value>()) {
        node.can_be_optimized(false);
        return;
    }
    if (port != 0 || dep_idx < 0 || node.is_dynamic()) {
        return;
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    if (node.get_fused_primitives_onednn().empty()) {
        return;
    }
    const bool onednn = node.get_selected_impl() != nullptr && node.get_selected_impl()->is_onednn();
    bool is_sum = false;
    bool is_mul = false;
    for (const auto& e : node.get_fused_primitives_onednn()) {
        if (e.mem_dep == static_cast<size_t>(dep_idx)) {
            if (e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum) {
                is_sum = true;
                break;
            }
            if (e.op_type == onednn_post_op_type::binary_mul_inplace) {
                is_mul = true;
                break;
            }
        }
    }
    if (!is_sum && !is_mul) {
        return;
    }
    bool changed = false;
    if (is_mul) {
        changed = onednn ? node.downgrade_onednn_mul_inplace_to_binary_mul(static_cast<size_t>(dep_idx))
                         : node.relabel_frozen_mul_inplace_as_binary_mul(static_cast<size_t>(dep_idx));
    } else {
        changed = onednn ? node.downgrade_onednn_sum_to_binary_add(static_cast<size_t>(dep_idx))
                         : node.relabel_frozen_sum_as_binary_add(static_cast<size_t>(dep_idx));
    }
    OPENVINO_ASSERT(changed, "[GPU] on_inplace_veto: no frozen in-place entry to downgrade for ", node.id(), " dep ", dep_idx);
    if (changed && onednn) {
        const auto* old_impl = node.get_selected_impl();
        const auto old_manager = old_impl->m_manager;
        auto expected_w_md = [](const primitive_impl& impl) -> std::shared_ptr<dnnl::memory::desc> {
            auto params = impl.get_weights_reorder_params();
            if (!params) {
                return nullptr;
            }
            auto onednn_params = std::dynamic_pointer_cast<onednn::WeightsReorderParamsOneDNN>(params);
            OPENVINO_ASSERT(onednn_params != nullptr, "[GPU] F5: a oneDNN impl carries non-oneDNN weights reorder params");
            return onednn_params->_out_desc;
        };
        const auto old_weights_md = expected_w_md(*old_impl);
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
                OPENVINO_THROW("[GPU] F5: cannot re-create the oneDNN impl of ", node.id(), " after on_inplace_veto: ", e.what());
            }
        }
        OPENVINO_ASSERT(new_impl && new_impl->is_onednn(),
                        "[GPU] F5: re-creating the impl of ", node.id(), " after on_inplace_veto did not give a oneDNN impl");
        if (!p.is_internal_program()) {
            const auto new_weights_md = expected_w_md(*new_impl);
            const bool same = (!old_weights_md && !new_weights_md) || (old_weights_md && new_weights_md && *old_weights_md == *new_weights_md);
            OPENVINO_ASSERT(same,
                            "[GPU] F5: on_inplace_veto (node ", node.id(),
                            ") changes the weights layout the oneDNN impl expects; the weights dependency was reordered for the old impl");
        }
        node.set_selected_impl(std::move(new_impl));
        auto* impl = node.get_selected_impl();
        auto new_params = node.get_kernel_impl_params();
        p.get_kernels_cache().add_kernels_source(*new_params, impl->get_kernels_source());
    }
#else
    (void)p;
#endif
}

std::vector<input_write_effect> program_helpers::get_default_input_write_effects(const program_node& node) {
    const bool is_aux_md_writer = node.is_type<adaptive_pooling>() || node.is_type<arg_max_min>() ||
                                  node.is_type<ctc_greedy_decoder>() || node.is_type<experimental_detectron_detection_output>() ||
                                  node.is_type<experimental_detectron_generate_proposals_single_image>() ||
                                  node.is_type<experimental_detectron_roi_feature_extractor>() || node.is_type<generate_proposals>() ||
                                  node.is_type<matrix_nms>() || node.is_type<multiclass_nms>() || node.is_type<non_max_suppression>() ||
                                  node.is_type<pooling>() || node.is_type<proposal>();
    if (!is_aux_md_writer) {
        return {};
    }
    std::vector<input_write_effect> effects;
    const auto& deps = node.get_dependencies();
    for (size_t d = 1; d < deps.size(); ++d) {
        if (deps[d].first != nullptr && deps[d].first->is_type<mutable_data>() && deps[d].first->get_dependencies().empty()) {
            effects.push_back({d, write_effect_kind::aux_mutable_data_out, false});
        }
    }
    return effects;
}

std::optional<sum_writer_marks> onednn_eltwise_fusing_helpers::sum_writer_root_marks(program_node& node) {
    if (node.get_preferred_impl_type() != impl_types::onednn) {
        return std::nullopt;
    }
    const int32_t reused_idx = get_reused_eltwmem_idx(node);
    if (reused_idx == -1) {
        return std::nullopt;
    }
    bool reused_is_sum = false;
    for (const auto& fused_op : node.get_fused_primitives()) {
        if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1 && fused_op.has_outer_dep() &&
            fused_op.outer_dep_start_idx == reused_idx && fused_op.typed_desc<eltwise>()->mode == eltwise_mode::sum) {
            reused_is_sum = true;
            break;
        }
    }
    if (!reused_is_sum) {
        return std::nullopt;
    }
    sum_writer_marks m;
    m.reused_idx = reused_idx;
    m.eltw_dep = &node.get_dependency(static_cast<size_t>(reused_idx));
    // Walk up the in-place chain to find the root buffer owner (legacy walk: steps to dep(0) of an in-place concat, defect B).
    auto* root = m.eltw_dep;
    while (root->can_be_optimized() && !root->get_dependencies().empty()) {
        root = &root->get_dependency(0);
    }
    m.legacy_root = root;
    m.owner = const_cast<program_node*>(
        program_helpers::resolve_buffer_owner(*m.eltw_dep,
                                             program_helpers::view_resolution::settled_only,
                                             /*collect_path=*/false,
                                             /*start_port=*/node.get_dependency_with_port(static_cast<size_t>(reused_idx)).second)
            .owner);
    return m;
}
}  // namespace cldnn
