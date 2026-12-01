// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-4: fallback boundary of the interval pool (design 20 3.5.2 item 4).
//
// With unified_active(p) the memory pool judges the lifetime overlap of eligible tensors itself (pool_request intervals). The restrictions of the
// oooq closure are only kept for the rows of the ineligible nodes (V_inelig): CPU / maybe-CPU nodes and nodes read by them, shape_of subgraph
// values, persistent (kv / variable) and external classes, control flow readers, lora / opaque classes, classes whose interval is not known, and
// every LEGACY class. The oooq pass runs with the filter below: an insertion (x, y) is skipped iff BOTH nodes are eligible and have no output class in
// common (same-class pairs keep the oooq entry). Everything the filter lets through is exactly oooq restricted to the V_inelig rows
// ("fallback_boundary >= oooq" holds by construction because the entries are produced by oooq itself).
//
// Deviation from the design text: the compile-time closure is still computed over the whole graph (O(N^2) worst case); only the entries between
// eligible nodes are not materialized. A linear boundary pass can replace this later without touching the pool.
#include <memory>

#include "alias_analysis.h"
#include "intel_gpu/graph/program.hpp"
#include "pass_manager.h"
#include "program_node.h"

namespace cldnn {

namespace {

#ifndef NDEBUG
unified_leaf_filter_override g_filter_override = nullptr;  // test hook, Debug builds only
#endif

class unified_leaf_filter final : public inorder_leaf_filter {
public:
    explicit unified_leaf_filter(const storage_graph& sg) : m_sg(sg) {}

    bool skip_insert(const program_node& x, const program_node& y) const override {
#ifndef NDEBUG
        if (g_filter_override != nullptr) {
            return g_filter_override(x, y);
        }
#endif
        if (!eligible(x) || !eligible(y)) {
            return false;
        }
        // same-class pairs keep the oooq entry (the pool also refuses them by class root)
        for (const auto* kx : classes_of(x)) {
            for (const auto* ky : classes_of(y)) {
                if (kx == ky) {
                    return false;
                }
            }
        }
        return true;
    }

private:
    bool eligible(const program_node& n) const {
        return m_sg.interval_eligible(n);
    }
    const std::vector<const storage_class*>& classes_of(const program_node& n) const {
        return m_sg.node_classes(n);
    }

    const storage_graph& m_sg;
};

}  // namespace

#ifndef NDEBUG
void set_unified_leaf_filter_override_for_test(unified_leaf_filter_override fn) {
    g_filter_override = fn;
}
#endif

void verify_fallback_boundary_superset(const storage_graph& sg, const recording_leaf_filter& recorded) {
    for (const auto& pr : recorded.pairs()) {
        const program_node& x = *pr.first;
        const program_node& y = *pr.second;
        if (x.has_memory_dependency(static_cast<uint32_t>(y.get_unique_id()))) {
            continue;
        }
        bool droppable = sg.interval_eligible(x) && sg.interval_eligible(y);
        if (droppable) {
            for (const auto* kx : sg.node_classes(x)) {
                for (const auto* ky : sg.node_classes(y)) {
                    droppable = droppable && kx != ky;
                }
            }
        }
        OPENVINO_ASSERT(droppable,
                        "[GPU] UIA-4 A2: fallback_boundary does not contain the oooq entry (",
                        x.id(),
                        ", ",
                        y.id(),
                        "): the pair is dropped although a node is ineligible or both share a storage class");
    }
}

std::unique_ptr<inorder_leaf_filter> make_unified_leaf_filter([[maybe_unused]] const program& p, const storage_graph& sg) {
    return std::make_unique<unified_leaf_filter>(sg);
}

}  // namespace cldnn
