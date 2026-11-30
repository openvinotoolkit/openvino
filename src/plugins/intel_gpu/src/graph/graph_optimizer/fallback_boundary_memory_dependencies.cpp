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
#include <unordered_map>
#include <unordered_set>

#include "alias_analysis.h"
#include "intel_gpu/graph/program.hpp"
#include "pass_manager.h"
#include "program_node.h"
#include "selective_ssm_inst.h"

namespace cldnn {

namespace {

class unified_leaf_filter final : public inorder_leaf_filter {
public:
    unified_leaf_filter(const program& p, const storage_graph& sg) : m_sg(sg) {
        // F27 / li_unmodeled_alias: selective_ssm re-points an output to input 5 without an alias edge: its output classes and the whole class of
        // input 5 are ineligible.
        for (const auto* n : p.get_processing_order()) {
            if (!n->is_type<selective_ssm>()) {
                continue;
            }
            for (size_t port = 0; port < n->get_outputs_count(); ++port) {
                if (const auto* k = sg.class_of(*n, static_cast<int32_t>(port))) {
                    m_unmodeled.insert(k);
                }
            }
            if (n->get_dependencies().size() > 5) {
                const auto dep = n->get_dependency_with_port(5);
                if (const auto* k = sg.class_of(*dep.first, dep.second)) {
                    m_unmodeled.insert(k);
                }
            }
        }
    }

    bool skip_insert(const program_node& x, const program_node& y) const override {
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
    struct info {
        bool eligible = false;
        std::vector<const storage_class*> classes;
    };

    const info& get(const program_node& n) const {
        auto it = m_cache.find(&n);
        if (it != m_cache.end()) {
            return it->second;
        }
        info r;
        bool ok = m_sg.axis().position(n).has_value();
        const size_t ports = std::max<size_t>(1, n.get_outputs_count());
        for (size_t port = 0; port < ports && ok; ++port) {
            const auto* k = m_sg.class_of(n, static_cast<int32_t>(port));
            if (k == nullptr || k->has_fallback() || (k->domain & (dm_external_root | dm_persistent)) != 0 || !k->class_iv.valid ||
                m_unmodeled.count(k) != 0) {
                ok = false;
                break;
            }
            r.classes.push_back(k);
        }
        r.eligible = ok;
        return m_cache.emplace(&n, std::move(r)).first->second;
    }
    bool eligible(const program_node& n) const {
        return get(n).eligible;
    }
    const std::vector<const storage_class*>& classes_of(const program_node& n) const {
        return get(n).classes;
    }

    const storage_graph& m_sg;
    std::unordered_set<const storage_class*> m_unmodeled;
    mutable std::unordered_map<const program_node*, info> m_cache;
};

}  // namespace

std::unique_ptr<inorder_leaf_filter> make_unified_leaf_filter(const program& p, const storage_graph& sg) {
    return std::make_unique<unified_leaf_filter>(p, sg);
}

}  // namespace cldnn
