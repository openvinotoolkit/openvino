// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

#include "activation_inst.h"
#include "assign_inst.h"
#include "data_inst.h"
#include "eltwise_inst.h"
#include "gather_inst.h"
#include "input_layout_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "mutable_data_inst.h"
#include "pass_manager.h"
#include "program_node.h"
#include "read_value_inst.h"
#include "reduce_inst.h"
#include "reorder_inst.h"
#include "reshape_inst.h"

using namespace cldnn;

namespace {

// Element count of the node's first output. A dynamic dimension is counted as kDynamicDimGuess: the pass only needs a relative
// "this tensor is much bigger than what it is computed from" judgement, not exact sizes.
constexpr int64_t kDynamicDimGuess = 1024;
constexpr int64_t kMinExpandedElements = int64_t{1} << 20;
constexpr int64_t kMinExpansionRatio = 8;

int64_t approx_elements(const program_node& node) {
    const auto& pshape = node.get_output_layout().get_partial_shape();
    if (pshape.rank().is_dynamic()) {
        return 0;
    }
    int64_t count = 1;
    for (const auto& dim : pshape) {
        count *= dim.is_static() ? dim.get_length() : kDynamicDimGuess;
    }
    return count;
}

bool is_candidate_kind(const program_node& node) {
    if (node.is_output() || node.is_in_shape_of_subgraph() || node.get_users().empty() || node.get_outputs_count() != 1) {
        return false;
    }
    return !node.is_type<data>() && !node.is_type<input_layout>() && !node.is_type<mutable_data>() && !node.is_type<read_value>() && !node.is_type<assign>();
}

}  // namespace

// In_order only. A tensor-expanding producer (e.g. the AdaLN Gather: a few KB of indices/params -> a hidden-sized tensor) that does not
// depend on the main data path has no reason to be scheduled early, but nothing in a topological order pulls it towards its consumer, and
// the processing order produced by BFS/DFS/graph rewrites places it far ahead. All such outputs then stay alive simultaneously and the memory
// pool cannot reuse them (Pattern A sibling branches with really overlapping lifetimes).
// This pass moves every such producer, and the cheap view/eltwise nodes that only depend on it, to right before its first user. Moving a node
// later never violates its own dependencies and the users do not move, so the order stays topological (verified with is_correct()).
void sink_expanding_producers::run(program& p) {
    if (p.get_config().get_queue_type() != QueueTypes::in_order) {
        return;
    }
    auto& po = p.get_processing_order();

    std::vector<program_node*> order(po.begin(), po.end());
    std::unordered_set<const program_node*> sinkable;
    std::vector<program_node*> sink_list;  // in the original processing order

    for (auto* node : order) {
        if (!is_candidate_kind(*node)) {
            continue;
        }
        const int64_t out_elems = approx_elements(*node);

        bool is_seed = false;
        bool is_follower = false;
        if (node->is_type<gather>()) {
            // A seed: a tensor-expanding gather whose output is big enough to matter.
            int64_t max_in = 0;
            for (const auto& dep : node->get_dependencies()) {
                max_in = std::max(max_in, approx_elements(*dep.first));
            }
            is_seed = out_elems >= kMinExpandedElements && max_in > 0 && out_elems >= kMinExpansionRatio * max_in;
        } else if (node->is_type<eltwise>() || node->is_type<reshape>() || node->is_type<reorder>() || node->is_type<reduce>() || node->is_type<activation>()) {
            // A follower: at least one input is already sinkable and every other input is a constant, sinkable, or (for a node whose
            // output is big) small compared with the output. Such a node only consumes chain-independent tensors, so moving it later is free.
            bool any_sinkable = false;
            bool ok = true;
            for (const auto& dep : node->get_dependencies()) {
                const auto* d = dep.first;
                if (sinkable.count(d) != 0) {
                    any_sinkable = true;
                } else if (d->is_type<data>()) {
                    continue;
                } else if (out_elems < kMinExpandedElements || approx_elements(*d) * kMinExpansionRatio > out_elems) {
                    ok = false;
                    break;
                }
            }
            is_follower = any_sinkable && ok;
        }

        if (is_seed || is_follower) {
            sinkable.insert(node);
            sink_list.push_back(node);
        }
    }

    if (sink_list.empty()) {
        return;
    }

    // Latest node first: when a node is moved all of its users are already in their final positions.
    size_t moved = 0;
    for (auto it = sink_list.rbegin(); it != sink_list.rend(); ++it) {
        program_node* node = *it;
        program_node* first_user = nullptr;
        int32_t first_pos = INT32_MAX;
        for (const auto* user : node->get_users()) {
            const int32_t pos = po.get_processing_number(const_cast<program_node*>(user));
            if (pos < first_pos) {
                first_pos = pos;
                first_user = const_cast<program_node*>(user);
            }
        }
        if (first_user == nullptr || first_pos <= po.get_processing_number(node) + 1) {
            continue;  // already right before its first user
        }
        po.erase(node);
        po.insert(first_user, node);
        ++moved;
    }

    GPU_DEBUG_LOG << "sink_expanding_producers: " << sink_list.size() << " sinkable nodes, " << moved << " moved" << std::endl;
    OPENVINO_ASSERT(po.is_correct(), "[GPU] sink_expanding_producers broke the processing order");
}
