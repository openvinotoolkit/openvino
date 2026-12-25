// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "program_helpers.h"

#include "assign_inst.h"
#include "kv_cache_inst.h"
#include "stateless_kv_inst.h"
#include "condition_inst.h"
#include "loop_inst.h"
#include "lora_inst.h"
#include "alias_analysis.h"
#include "non_max_suppression_inst.h"
#include "moe_mask_gen_inst.h"
#include <algorithm>
#include <sstream>
#include <optional>
#include <utility>
#include <vector>

#include "data_inst.h"
#include "fully_connected_inst.h"
#include "gemm_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "pooling_inst.h"
#include "read_value_inst.h"
#include "reshape_inst.h"
#include "resample_inst.h"
#include "reorder_inst.h"
#include "strided_slice_inst.h"
#include "concatenation_inst.h"
#include "input_layout_inst.h"
#include "mutable_data_inst.h"
#include "transformations/symbolic_transformations/utils.hpp"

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
                weights[f].push_back(0.F);
            }
        }
        if (pad_zero_y == 1) {    // pad a line on y axis with zero
            for (int kernel_x = 0; kernel_x < kernel_width + pad_zero_x; ++kernel_x) {
                weights[f].push_back(0.F);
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
        return (isRowEven ? 0 : 2) + (isColEven ? 0 : 1);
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
    if (target.get_users().size() != 2) {
        return false;
    }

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
        if (iter == &target) {
            return true;
        }
        if (iter->get_dependencies().empty()) {
            break;
        }
        iter = &iter->get_dependency(0);
    }
    return false;
}

// An in-place post-op (sum or binary_mul_inplace) writes into dep_node's buffer, or into the
// buffer of the first node above it that is not an in-place view. A network input (input_layout)
// or variable state (read_value) has no material buffer at build time, and at runtime
// input_layout::set_data replaces its buffer without rebinding static users (while dynamic
// in-place binding would overwrite caller or state memory). Include is_type<reshape>() alongside
// can_be_optimized() so calls before handle_reshape or prepare_buffer_fusing still walk reshapes.
static bool dep_is_network_input_or_state(const program_node& dep_node) {
    const program_node* owner = &dep_node;
    while ((owner->can_be_optimized() || owner->is_type<reshape>()) && !owner->is_type<read_value>() && !owner->get_dependencies().empty()) {
        owner = &owner->get_dependency(0);
    }
    return owner->is_type<input_layout>() || owner->is_type<read_value>();
}

// oneDNN runs fully_connected and gemm as a matmul, which turns a sum post-op into GEMM beta = 1 and
// accumulates the product into the addend's buffer. With an f32 destination the GEMM may then split K
// between work-groups that add their partial sums to dst with float atomics, so the summation order, and
// with it the f32 result, changes from run to run. A binary add is applied once to the finished product,
// which keeps f32 results reproducible and rounded the same way as an unfused Add.
static bool is_f32_matmul_destination(const program_node& p_node, const layout& p_layout) {
    return p_layout.data_type == data_types::f32 && (p_node.is_type<fully_connected>() || p_node.is_type<gemm>());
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
        // duplicate merges), but it only ever turns a reorder into a view when layout::compatible() holds or in the
        // fsv16 -> bfyx spatial-1 case, and both require identical data types. A reorder that converts the data type
        // always computes, so it is never a candidate (treating it as a view would reject safe sums).
        return n.get_dependencies().size() == 1 && !n.as<reorder>().get_primitive()->has_surface_input() &&
               n.get_input_layout(0).data_type == n.get_output_layout().data_type;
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
    return std::ranges::any_of(n.get_users(), [](const program_node* u) {
        return u->is_type<mutable_data>() && is_or_becomes_output(*u);
    });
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
    // Port-aware walking (multi-output views, concat slots per port) is part of unified_pool. legacy keeps the port-agnostic walk of the base so
    // that its sum eligibility and buffer decisions stay byte-identical. Intentionally gated by the memory mode, not by the program kind.
    const bool port_aware = memory_mode_unified(n.get_program());
    int32_t cur_port = start_port;
    if (collect_path) {
        res.path.push_back(cur);
    }
    res.path_has_output = is_or_becomes_output(*cur);
    // summary of "a multi-output node on the walk is a concat slot on any port" (the runtime ignores ports for concat slots)
    auto note_multi_output_slot = [&](const program_node& x) {
        res.path_has_multi_output_slot = res.path_has_multi_output_slot || (port_aware && x.get_outputs_count() > 1 && in_place_concat_holder_of(x) != nullptr);
    };
    note_multi_output_slot(*cur);
    const auto view_source = [&](const program_node& node, int32_t port) -> int32_t {
        if (port_aware) {
            return view_source_of_port(node, port, mode);
        }
        return is_buffer_view_of_input0(node, mode) ? 0 : -1;
    };
    while (true) {
        if (const auto* holder = port_aware ? in_place_concat_holder_of(*cur, cur_port) : in_place_concat_holder_of(*cur)) {
            cur = holder;  // slot step takes precedence
            cur_port = 0;
        } else if (const int32_t src = view_source(*cur, cur_port); src >= 0) {
            const auto dep = cur->get_dependency_with_port(static_cast<size_t>(src));
            cur = dep.first;
            cur_port = dep.second;
        } else {
            break;
        }
        OPENVINO_ASSERT(++steps <= bound, "[GPU] buffer owner walk does not terminate from node ", n.id());
        res.path_has_output = res.path_has_output || is_or_becomes_output(*cur);
        note_multi_output_slot(*cur);
    }
    res.owner = cur;
    res.owner_port = cur_port;
    return res;
}

namespace {
// Helper for the in-place concat slot rule (allocation-free, recursive over concat cascades): true if any predecessor slot of the in-place concat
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

// True if a view chain that starts at `cur` (views settled now or that may still be created after the oneDNN attribute freeze) reaches
// a node that is or becomes a network output. Such a view shares the sum destination, so network::build_output_chain puts the writer
// into the output chain and set_output_memory re-points the destination to the caller's buffer.
bool sum_dst_reaches_output_through_views(const program_node& cur, const program_node& writer) {
    for (const auto* u : cur.get_users()) {
        if (u->get_dependencies().empty() || &u->get_dependency(0) != &cur ||
            !program_helpers::is_buffer_view_of_input0(*u, program_helpers::view_resolution::include_post_freeze_candidates)) {
            continue;
        }
        // remove_redundant_reorders keeps an output reorder whose input may fuse a sum (guard_superset), so it owns its buffer
        if (&cur == &writer && u->is_type<reorder>() && !u->can_be_optimized() && u->is_output()) {
            continue;
        }
        if (program_helpers::is_or_becomes_output(*u) || sum_dst_reaches_output_through_views(*u, writer)) {
            return true;
        }
    }
    return false;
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

    // dep_node's buffer owner, resolved at most once and only when a clause needs it; the view-read, concat-slot and
    // visible-buffer clauses below share it. Exact queries can run per inference (static can_be_optimized resample users re-bind their sum dst via
    // rebind_onednn_reuse_optimized_dst_if_needed -> get_reused_eltwmem_idx), so the walk is allocation-free:
    // the sum-into-visible-buffer check reads the path_has_output summary.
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
            if (&in == &dep_node) {
                return true;
            }
            // The sum writer must not read dep_node's buffer through a view on its own inputs either (it must not read its
            // destination through a view). Views that only
            // appear after the freeze (static no-op resample/strided_slice, reorders) are included, so the freeze
            // and the post-freeze callers resolve identically.
            if (q == add_fusing_query::exact) {
                if (program_helpers::resolve_buffer_owner(in,
                                                          program_helpers::view_resolution::include_post_freeze_candidates,
                                                          /*collect_path=*/false,
                                                          /*start_port=*/p_node.get_dependency_with_port(i).second)
                        .owner == dep_owner().owner) {
                    return true;
                }
            }
        }
        return false;
    };

    // Sum must not overwrite in-place concat slots that have other readers: the dst would overwrite slots that have readers other than
    // the concat. Conservative placeholder for a proper write-after-read rule: it does not compare execution order, because the
    // readers that matter are the later readers of the holder and of its slots (not only the slot readers it inspects), and
    // processing order is the device order only for static in-order networks. Replacing it needs an exec-order based
    // write-after-read analysis planned for a follow-up PR; any relaxation must be applied to this predicate at the freeze, because
    // the later re-validation can only downgrade.
    // NOTE: until the frozen post-ops are re-validated, the frozen value and this live value can still diverge for reasons outside
    // the concat-slot and view-read rules (users count, padding, the identity test after reorder removal).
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

    // Sum must not write into an external or user-visible buffer: the dst of the sum is dep_node's buffer, so it must be neither an externally owned buffer
    // (input_layout is replaced by set_data without notifying the writer; data, mutable_data and variable buffers are not ours to overwrite) nor a buffer that
    // is or becomes user-visible. Exact only: guard_superset stays a superset of exact.
    auto writes_external_or_visible_buffer = [&]() {
        if (q != add_fusing_query::exact) {
            return false;
        }
        if (program_helpers::is_or_becomes_output(p_node)) {
            return true;
        }
        if (sum_dst_reaches_output_through_views(p_node, p_node)) {
            return true;
        }
        const auto& bo = dep_owner();
        if (program_helpers::is_external_buffer_root(*bo.owner)) {
            return true;
        }
        // any node from dep to owner (concat holders and view steps included) is or becomes a network output
        return bo.path_has_output;
    };

    // The sum destination is bound to output port 0 of the dependency (primitive_inst constructor, rebind_reused_eltw_output), so a
    // dependency read from another port of a multi-output producer would be accumulated into the wrong buffer. Same rule as the output port 0 rule of
    // binary_mul_inplace. Unlike the other clauses it is a plain rejection: the node still falls through to a binary post-op.
    const bool dep_on_output_port0 = p_node.get_dependency_with_port(desc.outer_dep_start_idx).second == 0;

    if (is_full_tensor(p_layout) && is_full_tensor(d_layout)) {
        if (data_type_traits::size_of(p_layout.data_type) == data_type_traits::size_of(d_layout.data_type) && p_layout.format == d_layout.format &&
            p_layout.get_tensor() == d_layout.get_tensor() && p_layout.data_padding == d_layout.data_padding &&
            (dep_node.get_users().size() == 1 || is_direct_ancestor(p_node, dep_node)) && !dep_node.is_constant() && !p_node.is_type<pooling>() &&
            !p_node.is_output() && !p_node_consumes_dep_node() && !dep_is_network_input_or_state(dep_node) && !is_f32_matmul_destination(p_node, p_layout) &&
            dep_on_output_port0 && !overwrites_shared_concat_slot() &&
            !writes_external_or_visible_buffer()) {
            return add_fusing_type::sum;
        }
        if (p_layout.get_tensor() == d_layout.get_tensor()) {
            return add_fusing_type::binary_per_tensor;
        }
    }

    return add_fusing_type::binary_per_oc;
}

// Helper for the binary_mul_inplace visibility rules (allocation-free, recursion only over the forward view chain of `cur`): true if the buffer of `cur` is, or
// is viewed by, a network output, or is a slot of a concat that is or may become in-place. The walk advances ONLY to users that are settled views of input 0 of
// exactly `cur` (walk only through views of input 0 of exactly this node): other users own their buffers and do not share dst.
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

// The type recorded at the oneDNN attribute freeze (and possibly downgraded by the re-freeze) for the fused op whose
// outer dependency is `outer_dep_idx`. Keyed by mem_dep, not by position (the list is reordered/pruned by post-op optimization).
bool onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(const program_node& node, int32_t outer_dep_idx, eltwise_mode mode) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    return std::ranges::any_of(node.get_fused_primitives_onednn(), [&](const auto& e) {
        if (e.mem_dep != static_cast<size_t>(outer_dep_idx)) {
            return false;
        }
        if (mode == eltwise_mode::sum) {
            return e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum;
        }
        return e.op_type == onednn_post_op_type::binary_mul_inplace;
    });
#else
    (void)node;
    (void)outer_dep_idx;
    (void)mode;
    return false;
#endif
}

onednn_eltwise_fusing_helpers::sum_downgrade_reason onednn_eltwise_fusing_helpers::frozen_sum_downgrade_reason(const program_node& n,
                                                                                                             int32_t mem_dep) {
    // The single decision function of the sum downgrade: the re-freeze pass, the cache-import check and the debug assertions all call it.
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

    // Basic conditions
    if (dep_node.get_users().size() != 1 || dep_node.is_constant() || p_node.is_output()) {
        return false;
    }

    // The alias is only safe if dep's buffer is exclusively dep's own, read by p_node alone through this one input, and
    // invisible outside the network. Every rule below is a pure structural query: it runs at the freeze, at get_reused_eltwmem_idx
    // callers (also per inference) and must give the same answer to all of them.
    // The destination is bound to output port 0 of the dependency
    if (p_node.get_dependency_with_port(desc.outer_dep_start_idx).second != 0) {
        return false;
    }
    // Single read: p_node must not read dep through another input as well (users == 1 means that is the only way it can read it twice)
    size_t reads_of_dep = 0;
    for (const auto& d : p_node.get_dependencies()) {
        if (d.first == &dep_node) {
            reads_of_dep++;
        }
    }
    if (reads_of_dep != 1) {
        return false;
    }
    // The dependency must own its buffer. settled_only on purpose: for a mul, "accepted at the freeze, rejected live" is a harmless
    // downgrade and the reverse is stopped by the frozen post-op type check; callers all run after the graph passes, when the flags are stable.
    if (program_helpers::is_buffer_view_of_input0(dep_node, program_helpers::view_resolution::settled_only) ||
        program_helpers::in_place_concat_holder_of(dep_node) != nullptr || dep_node.is_type<lora>()) {
        return false;
    }
    // External buffers: input_layout (replaced by set_data), data, mutable_data, variables, condition, loop. A condition or loop output may be a
    // forwarded outer buffer (a skipped or identity body returns its input) whose other readers the body cannot see, so a mul
    // writing into it could corrupt them or the user's input tensor. Upstream #39820 only extends the memory dependencies of
    // forwarded buffers; it does not make such an alias safe, so aliasing through a condition is rejected on purpose.
    if (program_helpers::is_external_buffer_root(dep_node)) {
        return false;
    }
    // Visibility: neither dep nor p_node may be or become user-visible (past_outputs bypasses the restriction carry-over for the latter)
    if (program_helpers::is_or_becomes_output(dep_node) || program_helpers::is_or_becomes_output(p_node)) {
        return false;
    }
    // Forward view chain: p_node itself, or a view chain starting at it, is visible or a concat slot (dst would write the concat's buffer)
    if (onednn_eltwise_fusing_helpers::forward_view_chain_is_visible_or_concat_slot(p_node)) {
        return false;
    }
    // In-place concat: dep is a concat that is or may become in-place
    if (dep_node.is_type<concatenation>() && (dep_node.can_be_optimized() || dep_node.is_runtime_skippable())) {
        return false;
    }
    // Placement: shape_of subgraphs and CPU impls (dynamic nodes that may land on CPU are not covered yet)
    const bool may_be_cpu = dep_node.get_selected_impl() ? dep_node.get_selected_impl()->is_cpu()
                                                          : dep_node.get_preferred_impl_type() == impl_types::cpu;
    return !dep_node.is_in_shape_of_subgraph() && !may_be_cpu;
}

int32_t onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(const program_node& node) {
    if (node.get_preferred_impl_type() == impl_types::onednn) {
        for (const auto& fused_op : node.get_fused_primitives()) {
            if (fused_op.is_type<eltwise>() && fused_op.deps.size() == 1) {
                auto mode = fused_op.typed_desc<eltwise>()->mode;
                bool reuse_eligible = (mode == eltwise_mode::sum && get_add_fusing_type(node, fused_op) == add_fusing_type::sum) ||
                                      (mode == eltwise_mode::prod && can_use_mul_inplace(node, fused_op));
                if (!reuse_eligible) {
                    continue;
                }
                if (!fused_op.has_outer_dep()) {
                    continue;
                }
#ifdef ENABLE_ONEDNN_FOR_GPU
                // Frozen post-op type check: only ever downgrade. A static node's attrs were frozen once; a live "eligible" answer that disagrees with the
                // frozen post-op type of THIS fused op (e.g. frozen binary_mul / binary_add) must not alias dst, because oneDNN was not
                // told that src1 and dst coincide. Dynamic nodes rebuild their attrs from the same live predicate in update_impl; the
                // impl actually used is checked at the binding points (primitive_inst::reused_eltw_alias_allowed).
                if (!node.is_dynamic() && !is_frozen_inplace_post_op(node, fused_op.outer_dep_start_idx, mode)) {
                    continue;
                }
#endif
                return fused_op.outer_dep_start_idx;
            }
        }
    }
    return -1;   // if -1, no reused input memory
}

std::optional<sum_writer_marks> onednn_eltwise_fusing_helpers::sum_writer_root_marks(program_node& node, bool resolve_owner) {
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
    // Walk up the in-place chain to find the root buffer owner (legacy walk: steps to dep(0) of an in-place concat).
    auto* root = m.eltw_dep;
    while (root->can_be_optimized() && !root->get_dependencies().empty()) {
        root = &root->get_dependency(0);
    }
    m.legacy_root = root;
    if (!resolve_owner) {
        return m;
    }
    m.owner = const_cast<program_node*>(
        program_helpers::resolve_buffer_owner(*m.eltw_dep,
                                             program_helpers::view_resolution::settled_only,
                                             /*collect_path=*/false,
                                             /*start_port=*/node.get_dependency_with_port(static_cast<size_t>(reused_idx)).second)
            .owner);
    return m;
}
}  // namespace cldnn
