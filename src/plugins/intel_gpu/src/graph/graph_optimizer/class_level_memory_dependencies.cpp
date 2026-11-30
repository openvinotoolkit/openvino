// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "class_level_memory_dependencies.h"

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "alias_validation.h"
#include "concatenation_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "primitive_inst.h"
#include "reshape_inst.h"
#include "program_helpers.h"
#include "program_node.h"
#include "shape_of_inst.h"

namespace cldnn {

// P1-B-S Debug assertions (zero Release cost). Temporarily define P1B_DEBUG_CHECKS to 1 to exercise them in an NDEBUG build.
#ifndef P1B_DEBUG_CHECKS
#    ifndef NDEBUG
#        define P1B_DEBUG_CHECKS 1
#    endif
#endif

namespace class_level {

namespace {

bool contains_sorted(const std::vector<uint32_t>& v, uint32_t id) {
    return std::binary_search(v.begin(), v.end(), id);
}

}  // namespace

void simple_restriction_store::insert(size_t node, uint32_t id) {
    auto& v = sets[node];
    auto it = std::lower_bound(v.begin(), v.end(), id);
    if (it == v.end() || *it != id) {
        v.insert(it, id);
    }
}

bool simple_restriction_store::contains(size_t node, uint32_t id) const {
    return contains_sorted(sets[node], id);
}

std::string to_string(uint32_t m) {
    static const std::pair<uint32_t, const char*> names[] = {
        {rj_program_level, "program_level"},
        {rj_placement, "placement"},
        {rj_root_kind, "root_kind"},
        {rj_root_not_shareable, "root_not_shareable"},
        {rj_member_kind, "member_kind"},
        {rj_dynamic, "dynamic_or_skippable"},
        {rj_no_mempool, "no_mempool_member"},
        {rj_multi_output, "multi_output"},
        {rj_reused_eltw, "reused_eltw"},
        {rj_ambiguous_uid, "ambiguous_uid"},
        {rj_external_root, "external_root"},
        {rj_shape_of_reader, "shape_of_reader"},
        {rj_duplicate_root_dep, "duplicate_root_dep"},
        {rj_holder_padding, "holder_padding_or_blocked"},
        {rj_mixed_dynamic, "mixed_dynamic"},
        {rj_sum_provenance, "sum_provenance"},
        {rj_sum_writer, "sum_writer"},
        {rj_sum_root_padded, "sum_root_padded"},
        {rj_needs_interval_protection, "needs_interval_protection"},
        {rj_storage_class, "storage_class"},
    };
    std::string s;
    for (const auto& n : names) {
        if (m & n.first) {
            s += s.empty() ? "" : "|";
            s += n.second;
        }
    }
    return s.empty() ? "admitted" : s;
}

bool unified_pool_mode(const ExecutionConfig& cfg) {
    return cfg.get_memory_optimization_mode() == ov::intel_gpu::MemoryOptMode::unified_pool;
}
bool concat_pool_enabled(const ExecutionConfig& cfg) {
    return cfg.get_enable_concat_holder_pool() || unified_pool_mode(cfg);
}
bool dynamic_concat_pool_enabled(const ExecutionConfig& cfg) {
    return cfg.get_enable_dynamic_concat_holder_pool() || unified_pool_mode(cfg);
}
bool sum_pool_enabled(const ExecutionConfig& cfg) {
    return cfg.get_enable_sum_root_pool() || unified_pool_mode(cfg);
}

bool output_domain_promotable(const program& p, placement pl, uint32_t fallback, const program_node* root, uint16_t root_port) {
    const auto* sg = p.get_storage_graph();
    if (sg == nullptr || !sg->unified_active() || root == nullptr || root_port != 0) {
        return false;
    }
    if (pl != placement::OUTPUT_DOMAIN || fallback != 0) {
        return false;
    }
    // 3: a pure in-place concat holder class (no sum / mul edge); the root itself must not be (or become) an output
    if (!root->is_type<concatenation>() || !root->can_be_optimized() || root->is_dynamic() || program_helpers::is_or_becomes_output(*root)) {
        return false;
    }
    const auto* c = sg->class_of(*root, root_port);
    if (c == nullptr || c->get_placement() != placement::OUTPUT_DOMAIN || c->fallback != 0 || c->root_node != root) {
        return false;
    }
    // 6: the interval pool must receive the infinite death point
    if (!c->class_iv.valid || !c->class_iv.death_inf) {
        return false;
    }
    // 5: every member and every reader is static and not runtime skippable (I-A1-3 holds for static outputs only)
    for (const auto& m : c->members) {
        if (m.node == nullptr || m.node->is_dynamic() || m.node->is_runtime_skippable()) {
            return false;
        }
        if (m.kind == alias_kind::MUST_INPLACE || m.kind == alias_kind::MAY_INPLACE) {
            return false;
        }
    }
    for (const auto* rd : c->readers) {
        if (rd == nullptr || rd->is_dynamic() || rd->is_runtime_skippable()) {
            return false;
        }
    }
    // R2-1: a user visible member must be reachable from the root over view edges only (a concat slot predecessor that carries the output mark,
    // OC-3, is rebound alone by the plugin and the concat would read stale data)
    const size_t limit = c->members.size() + 1;
    for (const auto& m : c->members) {
        if (m.node == nullptr || !is_user_visible_tensor(*m.node, m.id.index)) {
            continue;
        }
        const program_node* cur = m.node;
        uint16_t cur_port = m.id.index;
        size_t steps = 0;
        while (!(cur == root && cur_port == 0)) {
            const auto& edges = sg->edges_from(*cur, cur_port);
            if (edges.size() != 1 || ++steps > limit) {
                return false;
            }
            const auto& e = sg->edges()[edges[0]];
            if (e.origin != edge_origin::view) {
                return false;
            }
            cur = e.provider_node;
            cur_port = e.provider_port;
            if (cur == nullptr) {
                return false;
            }
        }
    }
    return true;
}

uint32_t unified_storage_gate(const program& p, const program_node* root, uint16_t root_port) {
    if (!unified_pool_mode(p.get_config())) {
        return 0;
    }
    const auto* sg = p.get_storage_graph();
    if (sg == nullptr || root == nullptr) {
        return rj_storage_class;
    }
    const auto* c = sg->class_of(*root, root_port);
    if (c == nullptr) {
        return rj_storage_class;
    }
    if (c->fallback & fb_needs_interval_protection) {
        return rj_needs_interval_protection;
    }
    return (c->get_placement() == placement::POOL || output_domain_promotable(p, c->get_placement(), c->fallback, root, root_port)) ? 0u : rj_storage_class;
}

uint32_t pool_admission_reject_mask(const alias_class& k, const program& p, const std::function<bool(uint32_t)>& uid_is_ambiguous,
                                    const std::unordered_set<const program_node*>* deferred_sum_marks) {
    uint32_t m = 0;
    const auto& cfg = p.get_config();
    // UIA-3b: storage_graph admission (C11 + placement), only in unified_pool
    m |= unified_storage_gate(p, k.root_node, k.root.index);
    // L1-0
    if (!concat_pool_enabled(cfg) || cfg.get_queue_type() != QueueTypes::in_order || p.is_internal_program() || p.is_body_program() ||
        !cfg.get_enable_memory_pool()) {
        m |= rj_program_level;
    }
    // L1-1 (covers CPU / shape_of / role conflicts / persistent / output / external root / non-zero root port)
    if (k.get_placement() != placement::POOL && !output_domain_promotable(p, k.get_placement(), k.fallback, k.root_node, k.root.index)) {
        m |= rj_placement;
    }
    const program_node* root = k.root_node;
    // P1-B-D: a dynamic holder class is only admitted by the sub-switch (the main switch was checked by L1-0)
    const bool dyn_root = root != nullptr && root->is_dynamic();
    const bool dyn_ok = dyn_root && dynamic_concat_pool_enabled(cfg);
    // L1-2
    if (root == nullptr || !root->is_type<concatenation>() || !root->can_be_optimized() || k.root.index != 0) {
        m |= rj_root_kind;
    }
    // L1-2 (dynamic): the holder is decided per round; only a runtime skippable concat can fall back to a non-fused execution
    if (dyn_ok && !root->is_runtime_skippable()) {
        m |= rj_root_kind;
    }
    // L1-3: the holder must be a poolable node (defect B owner marking and outputs keep it off the pool). P1-C-1: a node whose sum mark is deferred
    // (basic_memory_dependencies did not write it) is non-shareable exactly like with the switch off.
    if (root == nullptr || !root->can_share_buffer() || (deferred_sum_marks != nullptr && deferred_sum_marks->count(root) != 0) || root->is_output()) {
        m |= rj_root_not_shareable;
    }
    // L1-12: the same producer must not occupy two slots of the holder tree. Leaves are collected through cascaded in-place concats (their
    // dependencies are slots of the holder as well) and through settled views walked backwards (a producer and its own view in two slots).
    if (root != nullptr) {
        std::unordered_set<const program_node*> leaves;
        std::unordered_set<const program_node*> visited_concats;
        std::function<void(const program_node&)> collect = [&](const program_node& concat) {
            if (!visited_concats.insert(&concat).second) {
                m |= rj_duplicate_root_dep;  // the same inner concat reached twice
                return;
            }
            for (const auto& d : concat.get_dependencies()) {
                const program_node* cur = d.first;
                while (!(cur->is_type<concatenation>() && cur->can_be_optimized()) &&
                       program_helpers::is_buffer_view_of_input0(*cur, program_helpers::view_resolution::settled_only)) {
                    cur = cur->get_dependency_with_port(0).first;
                }
                if (cur->is_type<concatenation>() && cur->can_be_optimized()) {
                    collect(*cur);
                } else if (!leaves.insert(cur).second) {
                    m |= rj_duplicate_root_dep;
                }
            }
        };
        collect(*root);
    }
    std::unordered_set<const program_node*> member_nodes;
    for (const auto& mem : k.members) {
        member_nodes.insert(mem.node);
    }
    for (const auto& mem : k.members) {
        const program_node& n = *mem.node;
        // L1-4
        bool kind_ok = (mem.kind == alias_kind::NONE && &n == root) || mem.kind == alias_kind::MUST_SUBREGION || mem.kind == alias_kind::MUST_VIEW;
        if (dyn_ok) {
            // P1-B-D: the envelope degrades the slot edges of a dynamic holder to MAY_SUBREGION and the views of runtime skippable readers to
            // MAY_VIEW (output members are rejected by L1-1 through the placement)
            kind_ok = (mem.kind == alias_kind::NONE && &n == root) ||
                      (mem.kind == alias_kind::MAY_SUBREGION && program_helpers::in_place_concat_holder_of(n) == root) || mem.kind == alias_kind::MAY_VIEW;
        }
        if (!kind_ok) {
            m |= rj_member_kind;
        }
        // L1-5
        if (dyn_ok) {
            if (!n.is_dynamic()) {
                m |= rj_mixed_dynamic;  // runtime skippable members are allowed in a dynamic class
            }
            // L1-13: every byte read from the fused block must be written by a slot this round: no padding, no blocked format
            if ((&n == root || mem.kind == alias_kind::MAY_SUBREGION) && !primitive_inst::holder_layout_is_plain(n.get_output_layout(0))) {
                m |= rj_holder_padding;
            }
        } else if (n.is_dynamic() || n.is_runtime_skippable()) {
            m |= rj_dynamic;
        }
        // L1-6
        if (!n.may_use_mempool()) {
            m |= rj_no_mempool;
        }
        // L1-7
        if (n.get_outputs_count() != 1 || mem.id.index != 0) {
            m |= rj_multi_output;
        }
        // L1-8 (member is a writer)
        if (onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(n) != -1) {
            m |= rj_reused_eltw;
        }
        // L1-9
        if (uid_is_ambiguous(mem.id.uid)) {
            m |= rj_ambiguous_uid;
        }
        // L1-10
        if (program_helpers::is_external_buffer_root(n)) {
            m |= rj_external_root;
        }
    }
    for (const auto* r : k.readers) {
        // L1-5: a dynamic reader may re-decide at runtime (admitted only by the P1-B-D sub-switch in a dynamic class)
        if (dyn_ok) {
            if (!r->is_dynamic()) {
                m |= rj_mixed_dynamic;
            }
        } else if (r->is_dynamic()) {
            m |= rj_dynamic;
        }
        // L1-11
        if (r->is_in_shape_of_subgraph()) {
            m |= rj_shape_of_reader;
        }
        // L1-8: a writer whose reused dependency is a class tensor
        if (const int32_t reused = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*r); reused != -1) {
            if (member_nodes.count(r->get_dependency_with_port(static_cast<size_t>(reused)).first) != 0) {
                m |= rj_reused_eltw;
            }
        }
    }
#ifdef P1B_DEBUG_CHECKS
    {
        // S-B4-1: the merged function, forced to the holder kind, must reproduce this mask bit for bit
        const admission_context ctx{p, p.get_alias_analysis(), nullptr, deferred_sum_marks, uid_is_ambiguous};
        const uint32_t merged_mask = class_admission_reject_mask(k, ctx, admission_view::holder);
        OPENVINO_ASSERT(merged_mask == m, "[GPU] S-B4 equivalence: holder mask ", to_string(m), " != merged(holder) ", to_string(merged_mask));
    }
#endif
    return m;
}

std::vector<std::vector<uint32_t>> snapshot_restrictions(const restriction_store& store) {
    std::vector<std::vector<uint32_t>> res(store.size());
    for (size_t i = 0; i < store.size(); ++i) {
        res[i] = store.values(i);
    }
    return res;
}

size_t materialize_class_restrictions(restriction_store& store, const std::vector<promoted_class>& classes, const view_owner_fn* view_owners) {
    if (classes.empty()) {
        return 0;
    }
    const size_t n = store.size();
    std::unordered_map<uint32_t, std::vector<size_t>> nodes_of_uid;
    for (size_t i = 0; i < n; ++i) {
        nodes_of_uid[store.uid(i)].push_back(i);
    }
    // member uid (the root's own uid included) -> index of the root node
    std::unordered_map<uint32_t, size_t> member_root;
    for (const auto& c : classes) {
        member_root[store.uid(c.root)] = c.root;
        for (size_t m : c.members) {
            member_root[store.uid(m)] = c.root;
        }
    }
    // (2) R(root) |= union of R0(m). Only roots are written, members are read: the order of the classes does not matter.
    for (const auto& c : classes) {
        for (size_t m : c.members) {
            if (m == c.root) {
                continue;
            }
            const std::vector<uint32_t> vals = store.values(m);
            for (uint32_t u : vals) {
                store.insert(c.root, u);
            }
        }
    }
    // (3') every node that is restricted against a member (R1, after all classes finished (2)) is restricted against the class root in
    // both directions. Collected first and applied afterwards, so the scan is not influenced by the insertions.
    std::set<std::pair<size_t, size_t>> pending;  // (node X, root index)
    for (size_t x = 0; x < n; ++x) {
        for (uint32_t u : store.values(x)) {
            auto it = member_root.find(u);
            if (it != member_root.end()) {
                pending.emplace(x, it->second);
            }
        }
    }
    for (const auto& pr : pending) {
        store.insert(pr.first, store.uid(pr.second));
        store.insert(pr.second, store.uid(pr.first));
    }
    // (4) symmetrise: whatever the root is restricted against is restricted against the root, for every node carrying that uid
    for (const auto& c : classes) {
        const uint32_t ruid = store.uid(c.root);
        const std::vector<uint32_t> vals = store.values(c.root);
        for (uint32_t u : vals) {
            auto it = nodes_of_uid.find(u);
            if (it == nodes_of_uid.end()) {
                continue;
            }
            for (size_t j : it->second) {
                store.insert(j, ruid);
            }
        }
    }
    // (5) L3-V: the view owner closure (design 18 section 3.6). A view in R(root) whose fold to its owner was skipped (direct insertion by past_outputs /
    // lora, early return of add_memory_dependency) leaves the owner out of R(root): add it, in both directions. Single pass, no cascade (lemma V).
    size_t closures = 0;
    if (view_owners != nullptr) {
        std::vector<uint32_t> owners;
        for (const auto& c : classes) {
            const uint32_t ruid = store.uid(c.root);
            const std::vector<uint32_t> snapshot = store.values(c.root);
            for (uint32_t u : snapshot) {
                owners.clear();
                (*view_owners)(u, owners);
                for (uint32_t o : owners) {
                    const auto own = member_root.find(o);
                    if (own != member_root.end() && own->second == c.root) {
                        continue;   // o belongs to the class of r itself: covered
                    }
                    bool added = !contains_sorted(store.values(c.root), o);
                    store.insert(c.root, o);
                    const auto it = nodes_of_uid.find(o);
                    if (it != nodes_of_uid.end()) {
                        for (size_t j : it->second) {
                            added = added || !contains_sorted(store.values(j), ruid);
                            store.insert(j, ruid);
                        }
                    }
                    closures += added ? 1 : 0;
                }
            }
        }
    }
    return closures;
}

std::string check_view_owner_closure(const restriction_store& after, const std::vector<promoted_class>& classes, const view_owner_fn& view_owners) {
    std::ostringstream err;
    std::unordered_map<uint32_t, std::vector<size_t>> by_uid;
    for (size_t i = 0; i < after.size(); ++i) {
        by_uid[after.uid(i)].push_back(i);
    }
    std::unordered_map<uint32_t, size_t> member_root;
    for (const auto& c : classes) {
        member_root[after.uid(c.root)] = c.root;
        for (size_t m : c.members) {
            member_root[after.uid(m)] = c.root;
        }
    }
    std::vector<uint32_t> owners;
    for (const auto& c : classes) {
        const uint32_t ruid = after.uid(c.root);
        for (uint32_t u : after.values(c.root)) {
            owners.clear();
            view_owners(u, owners);
            for (uint32_t o : owners) {
                const auto own = member_root.find(o);
                if (own != member_root.end() && own->second == c.root) {
                    continue;
                }
                if (!contains_sorted(after.values(c.root), o)) {
                    err << "I-B1-V: owner uid " << o << " of view uid " << u << " is not in R(root uid " << ruid << "); ";
                }
                const auto it = by_uid.find(o);
                if (it == by_uid.end()) {
                    continue;
                }
                for (size_t j : it->second) {
                    if (!contains_sorted(after.values(j), ruid)) {
                        err << "I-B1-V: owner uid " << o << " of view uid " << u << " does not carry root uid " << ruid << "; ";
                    }
                }
            }
        }
    }
    return err.str();
}

view_owner_fn make_program_view_owner_fn(const std::vector<program_node*>& nodes) {
    struct state {
        std::vector<const program_node*> nodes;
        std::unordered_map<uint32_t, std::vector<size_t>> nodes_of_uid;
        std::unordered_map<uint32_t, std::vector<uint32_t>> cache;
    };
    auto st = std::make_shared<state>();
    for (size_t i = 0; i < nodes.size(); ++i) {
        st->nodes.push_back(nodes[i]);
        st->nodes_of_uid[static_cast<uint32_t>(nodes[i]->get_unique_id())].push_back(i);
    }
    return [st](uint32_t u, std::vector<uint32_t>& out) {
        auto c = st->cache.find(u);
        if (c == st->cache.end()) {
            std::vector<uint32_t> res;
            const auto it = st->nodes_of_uid.find(u);
            if (it != st->nodes_of_uid.end()) {
                for (size_t ni : it->second) {
                    const program_node& node = *st->nodes[ni];
                    const size_t ports = std::max<size_t>(1, node.get_outputs_count());
                    for (size_t k = 0; k < ports; ++k) {
                        const program_node* own =
                            program_helpers::resolve_buffer_owner(node, program_helpers::view_resolution::settled_only, false, static_cast<int32_t>(k)).owner;
                        if (own != &node) {
                            const uint32_t ou = static_cast<uint32_t>(own->get_unique_id());
                            if (std::find(res.begin(), res.end(), ou) == res.end()) {
                                res.push_back(ou);
                            }
                        }
                    }
                }
            }
            c = st->cache.emplace(u, std::move(res)).first;
        }
        out.insert(out.end(), c->second.begin(), c->second.end());
    };
}

std::string check_class_invariants(const restriction_store& after, const std::vector<std::vector<uint32_t>>& r0, const std::vector<promoted_class>& classes) {
    std::ostringstream err;
    const size_t n = after.size();
    std::unordered_set<uint32_t> roots;
    std::unordered_map<uint32_t, std::vector<size_t>> by_uid;
    for (const auto& c : classes) {
        roots.insert(after.uid(c.root));
    }
    for (size_t i = 0; i < n; ++i) {
        by_uid[after.uid(i)].push_back(i);
    }
    std::unordered_set<size_t> root_idx;
    for (const auto& c : classes) {
        root_idx.insert(c.root);
    }
    for (const auto& c : classes) {
        const uint32_t ruid = after.uid(c.root);
        // I-B1
        for (size_t m : c.members) {
            const uint32_t muid = after.uid(m);
            for (size_t x = 0; x < n; ++x) {
                const bool related = contains_sorted(r0[m], after.uid(x)) || contains_sorted(r0[x], muid);
                if (!related) {
                    continue;
                }
                if (!contains_sorted(after.values(x), ruid)) {
                    err << "I-B1: node uid " << after.uid(x) << " is related to member uid " << muid << " but root uid " << ruid << " is not in R(X); ";
                }
                if (!contains_sorted(after.values(c.root), after.uid(x))) {
                    err << "I-B1: node uid " << after.uid(x) << " is related to member uid " << muid << " but is not in R(root uid " << ruid << "); ";
                }
            }
        }
        // I-B1-sym
        for (uint32_t u : after.values(c.root)) {
            auto it = by_uid.find(u);
            if (it == by_uid.end()) {
                continue;
            }
            for (size_t j : it->second) {
                if (!contains_sorted(after.values(j), ruid)) {
                    err << "I-B1-sym: uid " << u << " is in R(root uid " << ruid << ") but root uid is not in R(" << u << "); ";
                }
            }
        }
        for (size_t x = 0; x < n; ++x) {
            if (contains_sorted(after.values(x), ruid) && by_uid[after.uid(x)].size() == 1 && !contains_sorted(after.values(c.root), after.uid(x))) {
                err << "I-B1-sym: root uid " << ruid << " is in R(uid " << after.uid(x) << ") but uid " << after.uid(x) << " is not in R(root); ";
            }
        }
    }
    // I-B3: only the root uids may be added to a non-root node; a root only grows
    for (size_t i = 0; i < n; ++i) {
        std::vector<uint32_t> a, b;
        for (uint32_t u : after.values(i)) {
            if (!roots.count(u)) {
                a.push_back(u);
            }
        }
        for (uint32_t u : r0[i]) {
            if (!roots.count(u)) {
                b.push_back(u);
            }
        }
        if (root_idx.count(i)) {
            for (uint32_t u : r0[i]) {
                if (!contains_sorted(after.values(i), u)) {
                    err << "I-B3: root uid " << after.uid(i) << " lost restriction " << u << "; ";
                }
            }
        } else if (a != b) {
            err << "I-B3: non-root uid " << after.uid(i) << " changed beyond root uids; ";
        }
    }
    return err.str();
}

}  // namespace class_level

namespace {

class program_restriction_store : public class_level::restriction_store {
public:
    explicit program_restriction_store(const std::vector<program_node*>& nodes) : m_nodes(nodes) {}
    size_t size() const override {
        return m_nodes.size();
    }
    uint32_t uid(size_t i) const override {
        return static_cast<uint32_t>(m_nodes[i]->get_unique_id());
    }
    const std::vector<uint32_t>& values(size_t i) const override {
        return m_nodes[i]->get_memory_dependencies();
    }
    void insert(size_t i, uint32_t id) override {
        // Deliberately the UNGATED overload: add_memory_dependency(const program_node&) silently skips nodes that do not use the pool.
        if (!m_nodes[i]->has_memory_dependency(id)) {
            m_nodes[i]->add_memory_dependency(std::vector<size_t>{id});
        }
    }

private:
    const std::vector<program_node*>& m_nodes;
};

// zero allocation slot: a plain slot predecessor whose users other than the holder neither view nor may skip its buffer
// (r5-1: alias_analysis builds view edges for input 0 only, a cbo multi-input user may re-bind input_memory(k) at construction).
bool is_zero_alloc_member(const alias_member& m) {
    if (m.kind != alias_kind::MUST_SUBREGION) {
        return false;
    }
    const program_node& n = *m.node;
    // M1: a type whose constructor allocates its own output after the base constructor ran (reshape: `_outputs = allocate_outputs()`).
    // Only reshape does this in src/graph (grep of ctor-level `_outputs =` / `allocate_outputs()`); reorder/permute pass allocate_memory through
    // the base constructor, where the zero-allocation decision applies.
    if (n.is_type<reshape>()) {
        return false;
    }
    const program_node* holder = program_helpers::in_place_concat_holder_of(n);
    for (const auto* u : n.get_users()) {
        if (u == holder) {
            continue;
        }
        if (u->can_be_optimized() || u->is_runtime_skippable()) {
            return false;
        }
    }
    return true;
}

}  // namespace

namespace class_level {

std::string check_b4_prime(const program& p) {
    std::ostringstream err;
    const auto* aa = p.get_alias_analysis();
    // the writer itself, and for anything but its own promoted sum root the dependency and owner, never carry a class route
    auto not_class_route = [&](const program_node& n, const char* what, const program_node& w, bool sum_root_allowed) {
        const auto r = primitive_inst::allocation_route(n, 0, n.can_be_optimized());
        if (r == primitive_inst::alloc_route::ZERO_ALLOC_MEMBER) {
            err << "B4': " << what << " " << n.id() << " of in-place writer " << w.id() << " has a class route; ";
        } else if (r == primitive_inst::alloc_route::POOL_AS_ROOT) {
            bool ok = false;
            if (sum_root_allowed && aa != nullptr) {
                const auto* kw = aa->class_of(w);
                // S-B4: the promoted root of the writer's own class, whatever its node kind (the holder of a mixed class is a concat)
                ok = kw != nullptr && kw->root_node == &n && n.is_pool_class_root() && n.has_alias_pool_root() &&
                     n.get_alias_pool_root_uid() == static_cast<uint32_t>(n.get_unique_id());
            }
            if (!ok) {
                err << "B4': " << what << " " << n.id() << " of in-place writer " << w.id() << " has a class route; ";
            }
        }
    };
    for (auto* w : p.get_processing_order()) {
        const int32_t r = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*w);
        if (r == -1) {
            continue;
        }
        const program_node& d = w->get_dependency(static_cast<size_t>(r));
        const program_node& o = *program_helpers::resolve_buffer_owner(d, program_helpers::view_resolution::settled_only).owner;
        // P1-C-1: only a sum writer may have the promoted root of its own sum class as dependency / owner (I-C1: the writer itself never routes)
        const bool is_sum_writer = onednn_eltwise_fusing_helpers::sum_writer_root_marks(*w).has_value();
        not_class_route(*w, "writer", *w, false);
        not_class_route(d, "dependency", *w, is_sum_writer);
        not_class_route(o, "owner", *w, is_sum_writer);
    }
    if (aa != nullptr) {
        for (const auto& c : aa->classes()) {
            if (c.root_node == nullptr || !c.root_node->is_pool_class_root()) {
                continue;
            }
            if (!c.root_node->can_share_buffer()) {
                err << "B4': promoted root " << c.root_node->id() << " is not shareable; ";
            }
            for (const auto& m : c.members) {
                bool bad = m.kind == alias_kind::MAY_INPLACE;
                if (m.kind == alias_kind::MUST_INPLACE) {
                    // S-B4: a MUST_INPLACE member is allowed in a promoted class when it is written by an onednn_sum edge (sum or mixed class)
                    bool by_sum = false;
                    for (size_t ei : aa->edges_from(*m.node, m.id.index)) {
                        by_sum = by_sum || aa->edges()[ei].origin == edge_origin::onednn_sum;
                    }
                    bad = !by_sum;
                }
                if (bad) {
                    err << "B4': promoted class of " << c.root_node->id() << " has in-place member " << m.node->id() << "; ";
                }
            }
        }
    }
    return err.str();
}

// =================================================================================================================================
// P1-C-0: sum class census (read-only, design 18 sections 3.3, 3.5, 3.8)
// =================================================================================================================================
namespace {

bool is_sum_origin(edge_origin o, bool include_hypothetical) {
    return o == edge_origin::onednn_sum || (include_hypothetical && o == edge_origin::hypothetical);
}

// the writer edge (in-place edge with a sum origin) of member m, nullptr if m has none
const alias_edge* sum_edge_of(const alias_analysis& aa, const alias_member& m, bool include_hypothetical) {
    for (size_t ei : aa.edges_from(*m.node, m.id.index)) {
        const auto& e = aa.edges()[ei];
        if (is_sum_origin(e.origin, include_hypothetical)) {
            return &e;
        }
    }
    return nullptr;
}

}  // namespace

bool sum_root_pool_active(const program& p, std::string* why) {
    const auto& cfg = p.get_config();
    auto fail = [&](const std::string& r) {
        if (why != nullptr) {
            *why = r;
        }
        return false;
    };
    if (!sum_pool_enabled(cfg)) {
        return fail("switch_off");
    }
    if (!cfg.get_enable_inplace_conflict_resolution()) {
        return fail("1a_off");
    }
    if (!cfg.get_enable_memory_pool()) {
        return fail("memory_pool_off");
    }
    if (cfg.get_queue_type() != QueueTypes::in_order) {
        return fail("oooq");
    }
    if (p.is_internal_program()) {
        return fail("internal");
    }
    if (p.is_body_program()) {
        return fail("body");
    }
    const auto* report = p.get_inplace_conflict_report();
    if (report == nullptr) {
        return fail("no_report");
    }
    if (!report->skipped_reason.empty() && report->skipped_reason != "no_candidates") {
        return fail("1a_skipped:" + report->skipped_reason);
    }
    return true;
}

sum_root_marks_index collect_sum_root_marks(const program& p, std::vector<program_node*>* marked_nodes) {
    sum_root_marks_index idx;
    std::unordered_set<const program_node*> seen;
    for (auto* node : p.get_processing_order()) {
        const auto m = onednn_eltwise_fusing_helpers::sum_writer_root_marks(*node);
        if (!m) {
            continue;
        }
        idx.of_writer[node] = {m->legacy_root, m->owner};
        idx.writers_marking[m->legacy_root].push_back(node);
        if (m->owner != m->legacy_root) {
            idx.writers_marking[m->owner].push_back(node);
        }
        if (marked_nodes != nullptr) {
            if (seen.insert(m->legacy_root).second) {
                marked_nodes->push_back(m->legacy_root);
            }
            if (seen.insert(m->owner).second) {
                marked_nodes->push_back(m->owner);
            }
        }
    }
    return idx;
}

void sum_root_backfill::apply() {
    if (applied) {
        return;
    }
    applied = true;
    for (auto* n : marked) {
        if (n != nullptr && promoted.count(n) == 0) {
            n->can_share_buffer(false);
        }
    }
}

bool is_sum_candidate_class(const alias_class& k, const alias_analysis& aa, bool include_hypothetical) {
    for (const auto& m : k.members) {
        if (sum_edge_of(aa, m, include_hypothetical) != nullptr) {
            return true;
        }
    }
    return false;
}

uint32_t sum_class_reject_mask(const alias_class& k, const alias_analysis& aa, const program& p, const sum_root_marks_index& marks,
                               const std::function<bool(uint32_t)>& uid_is_ambiguous, bool include_hypothetical, bool admit_padded_root) {
    uint32_t m = 0;
    const program_node* root = k.root_node;
    m |= unified_storage_gate(p, root, k.root.index);   // UIA-3b (C11 + storage placement), unified_pool only
    // L1S-0
    if (!sum_root_pool_active(p)) {
        m |= rj_program_level;
    }
    // L1S-1
    if (k.get_placement() != placement::POOL && !output_domain_promotable(p, k.get_placement(), k.fallback, k.root_node, k.root.index)) {
        m |= rj_placement;
    }
    // L1S-2
    if (root == nullptr || k.root.index != 0 || root->can_be_optimized() || root->is_runtime_skippable() || root->is_dynamic() ||
        root->is_type<concatenation>() || onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*root) != -1) {
        m |= rj_root_kind;
    }
    // L1S-3 (P1-C-1, exact): evaluated in the deferred state, where a non-shareable root is non-shareable for a non-sum reason
    if (root == nullptr || !root->can_share_buffer() || root->is_output()) {
        m |= rj_root_not_shareable;
    }
    std::unordered_set<const program_node*> member_nodes;
    std::unordered_set<const program_node*> writer_nodes;   // K members with a sum edge
    for (const auto& mem : k.members) {
        member_nodes.insert(mem.node);
        if (sum_edge_of(aa, mem, include_hypothetical) != nullptr) {
            writer_nodes.insert(mem.node);
        }
    }
    // L1S-3p
    for (const auto* w : writer_nodes) {
        const auto it = marks.of_writer.find(w);
        if (it == marks.of_writer.end()) {
            m |= rj_sum_provenance;   // (0) basic never marked this writer
            continue;
        }
        const program_node* l = it->second.first;
        const program_node* o = it->second.second;
        if (l != o) {
            m |= rj_sum_provenance;   // (a) defect B / port difference
        }
        if (member_nodes.count(l) == 0 || !(l == root || writer_nodes.count(l) != 0)) {
            m |= rj_sum_provenance;   // (b)
        }
    }
    if (root != nullptr) {
        const auto it = marks.writers_marking.find(root);
        if (it != marks.writers_marking.end()) {
            for (const auto* w : it->second) {
                if (writer_nodes.count(w) == 0) {
                    m |= rj_sum_provenance;   // (c) the root is also the chain root of a writer outside the class
                    break;
                }
            }
        }
    }
    for (const auto& mem : k.members) {
        const program_node& n = *mem.node;
        // L1S-4
        if (&n != root) {
            const bool by_sum = writer_nodes.count(&n) != 0;
            bool kind_ok = false;
            if (mem.edge_count == 1) {
                const auto& e = aa.edges()[static_cast<size_t>(mem.first_edge)];
                if (mem.kind == alias_kind::MUST_INPLACE) {
                    kind_ok = by_sum && is_sum_origin(e.origin, include_hypothetical);
                } else if (mem.kind == alias_kind::MUST_VIEW) {
                    kind_ok = e.origin == edge_origin::view;
                }
            }
            if (!kind_ok) {
                m |= rj_member_kind;
            }
        }
        // L1S-5
        if (n.is_dynamic() || n.is_runtime_skippable()) {
            m |= rj_dynamic;
        }
        // L1S-6
        if (!n.may_use_mempool()) {
            m |= rj_no_mempool;
        }
        // L1S-7
        if (n.get_outputs_count() != 1 || mem.id.index != 0) {
            m |= rj_multi_output;
        }
        // L1S-9
        if (uid_is_ambiguous(mem.id.uid)) {
            m |= rj_ambiguous_uid;
        }
        // L1S-10
        if (program_helpers::is_external_buffer_root(n)) {
            m |= rj_external_root;
        }
    }
    // L1S-8 (per writer)
    for (const auto* w : writer_nodes) {
        const alias_edge* e = nullptr;
        for (const auto& mem : k.members) {
            if (mem.node == w) {
                e = sum_edge_of(aa, mem, include_hypothetical);
                break;
            }
        }
        bool bad = w->is_dynamic() || w->can_share_buffer() || w->is_pool_class_root() || w->has_alias_pool_root();
        if (e != nullptr && e->provider_node != nullptr) {
            bad = bad || (w->get_output_layout(0) != e->provider_node->get_output_layout(e->provider_port));
            if (!include_hypothetical && e->dep_index >= 0) {
                bad = bad || !onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(*w, e->dep_index, eltwise_mode::sum);
            }
        } else {
            bad = true;
        }
        if (bad) {
            m |= rj_sum_writer;
        }
    }
    for (const auto* r : k.readers) {
        // L1S-5
        if (r->is_dynamic() || r->is_runtime_skippable()) {
            m |= rj_dynamic;
        }
        // L1S-11
        if (r->is_in_shape_of_subgraph()) {
            m |= rj_shape_of_reader;
        }
        // L1S-8: a reader that is itself an in-place writer into a class tensor
        if (const int32_t reused = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*r); reused != -1) {
            if (member_nodes.count(r->get_dependency_with_port(static_cast<size_t>(reused)).first) != 0) {
                m |= rj_reused_eltw;
            }
        }
    }
    // L1S-12
    if (root != nullptr && !admit_padded_root && static_cast<bool>(root->get_output_layout(0).data_padding)) {
        m |= rj_sum_root_padded;
    }
#ifdef P1B_DEBUG_CHECKS
    {
        // S-B4-1: the merged function, forced to the sum kind, must reproduce this mask bit for bit
        const admission_context ctx{p, &aa, &marks, nullptr, uid_is_ambiguous, include_hypothetical, admit_padded_root};
        const uint32_t merged_mask = class_admission_reject_mask(k, ctx, admission_view::sum);
        OPENVINO_ASSERT(merged_mask == m, "[GPU] S-B4 equivalence: sum mask ", to_string(m), " != merged(sum) ", to_string(merged_mask));
    }
#endif
    return m;
}

// =================================================================================================================================
// UIA-3b-rem S-B4 (design 25 r2 section 4.3): the merged admission function. Every rule of the two functions above exists exactly once; a rule
// that only one of them has is guarded by the kind flag (H = holder rules, S = sum rules). With H xor S the result equals the old function of that
// kind bit for bit; H and S together (a mixed class) take the union, except where the design names a mixed-class rule (R3, R3p, R4, R5, R8).
// =================================================================================================================================
uint32_t class_admission_reject_mask(const alias_class& k, const admission_context& ctx, admission_view view) {
    const program& p = ctx.p;
    const auto& cfg = p.get_config();
    const program_node* root = k.root_node;
    const alias_analysis* aa = ctx.aa;
    bool H = false;
    bool S = false;
    switch (view) {
    case admission_view::holder:
        H = true;
        break;
    case admission_view::sum:
        S = true;
        break;
    case admission_view::merged:
        H = root != nullptr && root->is_type<concatenation>() && root->can_be_optimized();
        S = aa != nullptr && is_sum_candidate_class(k, *aa, ctx.include_hypothetical);
        break;
    }
    if (!H && !S) {
        return rj_root_kind;   // not a candidate: never admitted
    }
    if (S) {
        OPENVINO_ASSERT(aa != nullptr && ctx.marks != nullptr, "[GPU] class_admission_reject_mask: the sum rules need alias_analysis and the sum marks");
    }
    const bool mixed = H && S;
    const auto* sg = p.get_storage_graph();
    const bool unified_active = sg != nullptr && sg->unified_active();
    const auto& amb = ctx.uid_is_ambiguous;

    uint32_t m = 0;
    // UIA-3b: storage_graph admission (C11 + placement), only in unified_pool
    m |= unified_storage_gate(p, root, k.root.index);
    // R0: program level (L1-0 / L1S-0). A mixed class outside unified_active stays rejected (the pre-merge behaviour: both old functions refused it)
    if (H && (!concat_pool_enabled(cfg) || cfg.get_queue_type() != QueueTypes::in_order || p.is_internal_program() || p.is_body_program() ||
              !cfg.get_enable_memory_pool())) {
        m |= rj_program_level;
    }
    if (S && !sum_root_pool_active(p)) {
        m |= rj_program_level;
    }
    if (mixed && !unified_active) {
        m |= rj_root_kind | rj_member_kind;
    }
    // R1 (L1-1 / L1S-1)
    if (k.get_placement() != placement::POOL && !output_domain_promotable(p, k.get_placement(), k.fallback, k.root_node, k.root.index)) {
        m |= rj_placement;
    }
    // A dynamic holder class is admitted by the sub-switch only (pure holder class); a mixed class is static (its dynamic root is refused by R5)
    const bool dyn_root = root != nullptr && root->is_dynamic();
    const bool dyn_ok = H && !S && dyn_root && dynamic_concat_pool_enabled(cfg);
    // R2 (L1-2 / L1S-2)
    if (H) {
        if (root == nullptr || !root->is_type<concatenation>() || !root->can_be_optimized() || k.root.index != 0) {
            m |= rj_root_kind;
        }
        if (dyn_ok && !root->is_runtime_skippable()) {
            m |= rj_root_kind;   // L1-2 (dynamic): only a runtime skippable concat can fall back to a non-fused execution
        }
        if (S && root != nullptr && (root->is_runtime_skippable() || root->is_dynamic() || onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*root) != -1)) {
            m |= rj_root_kind;
        }
    } else if (root == nullptr || k.root.index != 0 || root->can_be_optimized() || root->is_runtime_skippable() || root->is_dynamic() ||
               root->is_type<concatenation>() || onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*root) != -1) {
        m |= rj_root_kind;
    }
    // R3 (L1-3 / L1S-3). A pure holder class also refuses a root whose sum mark was deferred; the sum rule is exact (evaluated in the deferred
    // state) and a mixed class takes it: the writers that mark the root are judged by L1S-3p (c).
    if (root == nullptr || !root->can_share_buffer() || root->is_output() ||
        (!S && ctx.deferred != nullptr && ctx.deferred->count(root) != 0)) {
        m |= rj_root_not_shareable;
    }
    // L1-12: the same producer must not occupy two slots of the holder tree
    if (H && root != nullptr) {
        std::unordered_set<const program_node*> leaves;
        std::unordered_set<const program_node*> visited_concats;
        std::function<void(const program_node&)> collect = [&](const program_node& concat) {
            if (!visited_concats.insert(&concat).second) {
                m |= rj_duplicate_root_dep;  // the same inner concat reached twice
                return;
            }
            for (const auto& d : concat.get_dependencies()) {
                const program_node* cur = d.first;
                while (!(cur->is_type<concatenation>() && cur->can_be_optimized()) &&
                       program_helpers::is_buffer_view_of_input0(*cur, program_helpers::view_resolution::settled_only)) {
                    cur = cur->get_dependency_with_port(0).first;
                }
                if (cur->is_type<concatenation>() && cur->can_be_optimized()) {
                    collect(*cur);
                } else if (!leaves.insert(cur).second) {
                    m |= rj_duplicate_root_dep;
                }
            }
        };
        collect(*root);
    }
    std::unordered_set<const program_node*> member_nodes;
    std::unordered_set<const program_node*> writer_nodes;   // members with a sum edge (only with S)
    for (const auto& mem : k.members) {
        member_nodes.insert(mem.node);
        if (S && sum_edge_of(*aa, mem, ctx.include_hypothetical) != nullptr) {
            writer_nodes.insert(mem.node);
        }
    }
    // R3p (L1S-3p): the marks of the writers must form a single owner chain rooted at the class root
    if (S) {
        // defect B relaxation (mixed class in a unified_active program only): the legacy root l of the writer is a concat SLOT predecessor and the
        // owner o is the class root (the holder). The slot predecessors were set non-shareable by the proposal guard, so the backfill of l is a no-op.
        // l must be a MUST_SUBREGION member that reaches the root over the slot edges at ANY depth (cascaded in-place concats).
        const auto slot_chain_reaches_root = [&](const program_node* l) {
            bool is_slot_member = false;
            for (const auto& mem : k.members) {
                if (mem.node == l && mem.kind == alias_kind::MUST_SUBREGION) {
                    is_slot_member = true;
                    break;
                }
            }
            if (!is_slot_member) {
                return false;
            }
            const program_node* cur = l;
            for (size_t guard = 0; guard <= k.members.size(); ++guard) {
                const program_node* h = program_helpers::in_place_concat_holder_of(*cur);
                if (h == nullptr) {
                    return false;
                }
                if (h == root) {
                    return true;
                }
                cur = h;
            }
            return false;
        };
        for (const auto* w : writer_nodes) {
            const auto it = ctx.marks->of_writer.find(w);
            if (it == ctx.marks->of_writer.end()) {
                m |= rj_sum_provenance;   // (0) basic never marked this writer
                continue;
            }
            const program_node* l = it->second.first;
            const program_node* o = it->second.second;
            if (mixed && unified_active && l != o && o == root && slot_chain_reaches_root(l)) {
                continue;   // (a) and (b) do not fire for the slot predecessor
            }
            if (l != o) {
                m |= rj_sum_provenance;   // (a) defect B / port difference
            }
            if (member_nodes.count(l) == 0 || !(l == root || writer_nodes.count(l) != 0)) {
                m |= rj_sum_provenance;   // (b)
            }
        }
        if (root != nullptr) {
            const auto it = ctx.marks->writers_marking.find(root);
            if (it != ctx.marks->writers_marking.end()) {
                for (const auto* w : it->second) {
                    if (writer_nodes.count(w) == 0) {
                        m |= rj_sum_provenance;   // (c) the root is also the chain root of a writer outside the class
                        break;
                    }
                }
            }
        }
    }
    for (const auto& mem : k.members) {
        const program_node& n = *mem.node;
        const bool is_root = &n == root;
        const bool by_sum = writer_nodes.count(&n) != 0;
        // R4 (L1-4 / L1S-4): member kinds
        bool kind_ok = false;
        const auto sum_kind_ok = [&]() {   // the L1S-4 rule of a non-root member
            if (mem.edge_count != 1) {
                return false;
            }
            const auto& e = aa->edges()[static_cast<size_t>(mem.first_edge)];
            if (mem.kind == alias_kind::MUST_INPLACE) {
                return by_sum && is_sum_origin(e.origin, ctx.include_hypothetical);
            }
            if (mem.kind == alias_kind::MUST_VIEW) {
                return e.origin == edge_origin::view;
            }
            return false;
        };
        if (mixed) {
            kind_ok = is_root ? mem.kind == alias_kind::NONE : (mem.kind == alias_kind::MUST_SUBREGION || sum_kind_ok());
        } else if (H) {
            kind_ok = (mem.kind == alias_kind::NONE && is_root) || mem.kind == alias_kind::MUST_SUBREGION || mem.kind == alias_kind::MUST_VIEW;
            if (dyn_ok) {
                // P1-B-D: the envelope degrades the slot edges of a dynamic holder to MAY_SUBREGION and the views of runtime skippable readers to
                // MAY_VIEW (output members are rejected by L1-1 through the placement)
                kind_ok = (mem.kind == alias_kind::NONE && is_root) ||
                          (mem.kind == alias_kind::MAY_SUBREGION && program_helpers::in_place_concat_holder_of(n) == root) || mem.kind == alias_kind::MAY_VIEW;
            }
        } else {
            kind_ok = is_root || sum_kind_ok();
        }
        if (!kind_ok) {
            m |= rj_member_kind;
        }
        // R5 (L1-5 / L1S-5): members
        if (dyn_ok) {
            if (!n.is_dynamic()) {
                m |= rj_mixed_dynamic;  // runtime skippable members are allowed in a dynamic class
            }
            // L1-13: every byte read from the fused block must be written by a slot this round: no padding, no blocked format
            if ((is_root || mem.kind == alias_kind::MAY_SUBREGION) && !primitive_inst::holder_layout_is_plain(n.get_output_layout(0))) {
                m |= rj_holder_padding;
            }
        } else if (n.is_dynamic() || n.is_runtime_skippable()) {
            m |= rj_dynamic;
        }
        // R6, R7, R9, R10
        if (!n.may_use_mempool()) {
            m |= rj_no_mempool;
        }
        if (n.get_outputs_count() != 1 || mem.id.index != 0) {
            m |= rj_multi_output;
        }
        if (amb(mem.id.uid)) {
            m |= rj_ambiguous_uid;
        }
        if (program_helpers::is_external_buffer_root(n)) {
            m |= rj_external_root;
        }
        // R8 (L1-8, member is a writer): a pure holder class refuses every in-place writer; with S the sum writers are judged by L1S-8 below and any
        // other member writer (mul edge, no edge) is refused here
        if ((!S || (mixed && !by_sum)) && onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(n) != -1) {
            m |= rj_reused_eltw;
        }
    }
    // R8 (L1S-8, per writer)
    for (const auto* w : writer_nodes) {
        const alias_edge* e = nullptr;
        for (const auto& mem : k.members) {
            if (mem.node == w) {
                e = sum_edge_of(*aa, mem, ctx.include_hypothetical);
                break;
            }
        }
        bool bad = w->is_dynamic() || w->can_share_buffer() || w->is_pool_class_root() || w->has_alias_pool_root();
        if (e != nullptr && e->provider_node != nullptr) {
            bad = bad || (w->get_output_layout(0) != e->provider_node->get_output_layout(e->provider_port));
            if (!ctx.include_hypothetical && e->dep_index >= 0) {
                bad = bad || !onednn_eltwise_fusing_helpers::is_frozen_inplace_post_op(*w, e->dep_index, eltwise_mode::sum);
            }
        } else {
            bad = true;
        }
        if (bad) {
            m |= rj_sum_writer;
        }
    }
    for (const auto* r : k.readers) {
        // R5 (L1-5 / L1S-5): readers. A pure holder class looks at is_dynamic() only, a sum class (and so a mixed class) at is_dynamic() || rs
        if (dyn_ok) {
            if (!r->is_dynamic()) {
                m |= rj_mixed_dynamic;
            }
        } else if (r->is_dynamic() || (S && r->is_runtime_skippable())) {
            m |= rj_dynamic;
        }
        // R11
        if (r->is_in_shape_of_subgraph()) {
            m |= rj_shape_of_reader;
        }
        // R8: a writer reader whose reused dependency is a class tensor
        if (const int32_t reused = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*r); reused != -1) {
            if (member_nodes.count(r->get_dependency_with_port(static_cast<size_t>(reused)).first) != 0) {
                m |= rj_reused_eltw;
            }
        }
    }
    // R14 (L1S-12)
    if (S && root != nullptr && !ctx.admit_padded_root && static_cast<bool>(root->get_output_layout(0).data_padding)) {
        m |= rj_sum_root_padded;
    }
    return m;
}

std::string sum_census::summary() const {
    std::ostringstream os;
    os << "sum classes: candidates=" << candidates << " promoted=" << promoted << " would_promote=" << would_promote << " rejected=" << rejected
       << " would_promote_root_bytes=" << would_promote_root_bytes << " downgraded_roots=" << downgraded_roots << " mixed_concat=" << mixed_concat
       << " padded_roots=" << padded_roots << " no_edge_sum=" << no_edge_sum << " view_owner_closures=" << view_owner_closures
       << " reasons={";
    bool first = true;
    for (const auto& kv : reasons) {
        os << (first ? "" : ",") << to_string(kv.first) << ":" << kv.second;
        first = false;
    }
    os << "} us=" << us;
    return os.str();
}

sum_census run_sum_census(const program& p, const sum_root_marks_index* precomputed_marks) {
    sum_census c;
    const alias_analysis* aa = p.get_alias_analysis();
    if (aa == nullptr) {
        return c;
    }
    const auto t0 = std::chrono::steady_clock::now();
    sum_root_marks_index own_marks;
    if (precomputed_marks == nullptr) {
        own_marks = collect_sum_root_marks(p);
    }
    const auto& marks = precomputed_marks != nullptr ? *precomputed_marks : own_marks;
    const auto amb = [&](uint32_t uid) {
        return aa->uid_is_ambiguous(uid);
    };
    const auto* report = p.get_inplace_conflict_report();
    for (const auto& k : aa->classes()) {
        if (!is_sum_candidate_class(k, *aa)) {
            // a class whose root is a downgraded writer feeding a sum is a candidate through its writer members: nothing else to report here
            continue;
        }
        ++c.candidates;
        sum_class_info info;
        info.cls = &k;
        info.root_id = k.root_node != nullptr ? k.root_node->id() : std::string("?");
        info.members = k.members.size();
        info.readers = k.readers.size();
        for (const auto& m : k.members) {
            if (sum_edge_of(*aa, m, false) != nullptr) {
                ++info.writers;
            }
            if (m.kind == alias_kind::MUST_VIEW) {
                ++info.views;
            }
            if (m.kind == alias_kind::MUST_SUBREGION) {
                info.mixed_concat = true;
            }
        }
        if (k.root_node != nullptr) {
            const auto l = k.root_node->get_output_layout(0);
            info.root_bytes = l.is_static() ? l.bytes_count() : 0;
            info.root_padded = static_cast<bool>(l.data_padding);
            if (report != nullptr) {
                for (const auto& e : report->entries) {
                    if (e.writer_id == k.root_node->id() && e.origin == edge_origin::onednn_sum) {
                        info.downgraded_by_1a = true;
                    }
                }
            }
        }
        // S-B4-1: the merged function (a pure sum class gives exactly the sum_class_reject_mask result; a mixed class is judged by the union rules)
        info.mask = class_admission_reject_mask(k, admission_context{p, aa, &marks, nullptr, amb});
        if (info.mask == 0) {
            ++c.would_promote;
            c.would_promote_root_bytes += info.root_bytes;
        } else {
            ++c.rejected;
            for (uint32_t bit = 1; bit != 0 && bit <= rj_storage_class; bit <<= 1) {
                if (info.mask & bit) {
                    ++c.reasons[bit];
                }
            }
        }
        c.downgraded_roots += info.downgraded_by_1a ? 1 : 0;
        c.mixed_concat += info.mixed_concat ? 1 : 0;
        c.padded_roots += info.root_padded ? 1 : 0;
        c.classes.push_back(std::move(info));
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    // no_edge_sum: a static node whose frozen list holds a sum on some dependency, while the engine has no onednn_sum edge for it there
    for (auto* node : p.get_processing_order()) {
        if (node->is_dynamic()) {
            continue;
        }
        for (const auto& e : node->get_fused_primitives_onednn()) {
            if (e.op_type != onednn_post_op_type::sum && e.op_type != onednn_post_op_type::optimized_sum) {
                continue;
            }
            bool found = false;
            for (size_t ei : aa->edges_from(*node, 0)) {
                const auto& ed = aa->edges()[ei];
                if (ed.origin == edge_origin::onednn_sum && ed.dep_index == static_cast<int32_t>(e.mem_dep)) {
                    found = true;
                    break;
                }
            }
            c.no_edge_sum += found ? 0 : 1;
        }
    }
#endif
    c.us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    return c;
}

}  // namespace class_level

void class_level_memory_dependencies::run(program& p) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, "pass::ClassLevelMemoryDependencies");
    const auto& cfg = p.get_config();
    // P1-C-1 (design 18 section 3.4, 3.7): with the sum root pool active basic_memory_dependencies marked only the sum writers. The backfill below writes
    // can_share_buffer(false) on the chain roots / owners it deferred, for every node except the promoted sum roots, on EVERY exit of this function
    // (early returns and exceptions included): the flags of a rejected class are then the ones of the switch off (theorem F).
    bool sum_on = false;
    if (class_level::sum_pool_enabled(cfg)) {
        std::string why;
        sum_on = class_level::sum_root_pool_active(p, &why);
        if (!sum_on) {
            GPU_DEBUG_LOG << "[class_level_memory_dependencies] enable_sum_root_pool ignored: " << why << std::endl;
        }
    }
    std::optional<class_level::sum_root_backfill> bf;
    class_level::sum_root_marks_index marks;
    if (sum_on) {
        bf.emplace();
        marks = class_level::collect_sum_root_marks(p, &bf->marked);
    }
    bool concat_on = class_level::concat_pool_enabled(cfg);
    if (!concat_on) {
        GPU_DEBUG_IF(class_level::dynamic_concat_pool_enabled(cfg)) {
            GPU_DEBUG_LOG << "[class_level_memory_dependencies] enable_dynamic_concat_holder_pool ignored: enable_concat_holder_pool is off" << std::endl;
        }
    } else if (cfg.get_queue_type() != QueueTypes::in_order) {
        GPU_DEBUG_LOG << "[class_level_memory_dependencies] enable_concat_holder_pool ignored: out_of_order queue keeps the LEGACY path" << std::endl;
        concat_on = false;
    } else if (p.is_internal_program() || p.is_body_program() || !cfg.get_enable_memory_pool()) {
        concat_on = false;
    }
    if (!concat_on && !sum_on) {
        return;
    }
    const alias_analysis* aa = p.get_alias_analysis();
    if (aa == nullptr) {
        return;
    }
    [[maybe_unused]] const auto t0 = std::chrono::steady_clock::now();

    std::vector<program_node*> nodes;
    std::unordered_map<const program_node*, size_t> idx_of;
    for (auto* n : p.get_processing_order()) {
        idx_of.emplace(n, nodes.size());
        nodes.push_back(n);
    }

    const auto amb = [&](uint32_t uid) {
        return aa->uid_is_ambiguous(uid);
    };
    std::unordered_set<const program_node*> deferred;
    if (sum_on) {
        deferred.insert(bf->marked.begin(), bf->marked.end());
    }
    std::vector<class_level::promoted_class> promoted;
    std::vector<const alias_class*> promoted_src;
    std::vector<bool> promoted_has_sum;   // the class has an in-place sum writer (pure sum class or mixed class)
    [[maybe_unused]] size_t rejected = 0;
    class_level::sum_census census;
    std::unordered_map<const alias_class*, uint32_t> sum_masks;   // census masks of the sum candidate classes (merged function)
    if (sum_on) {
        // The census runs in the deferred state (root flags are the non-sum ones): a class with mask 0 is promoted. In Release a failing census only
        // means "promote nothing"; the backfill then restores the switch-off flags.
        try {
            census = class_level::run_sum_census(p, &marks);
        } catch (...) {
#ifndef NDEBUG
            throw;
#else
            census = class_level::sum_census{};
            GPU_DEBUG_LOG << "[class_level_memory_dependencies] sum census failed: no sum class is promoted" << std::endl;
#endif
        }
        for (const auto& ci : census.classes) {
            GPU_DEBUG_LOG << "[class_level_memory_dependencies] sum class of " << ci.root_id << " members=" << ci.members << " writers=" << ci.writers
                          << " views=" << ci.views << " readers=" << ci.readers << " root_bytes=" << ci.root_bytes
                          << " root_padded=" << (ci.root_padded ? 1 : 0) << " origin=" << (ci.downgraded_by_1a ? "downgraded_by_1a" : "natural")
                          << " mask=" << class_level::to_string(ci.mask) << std::endl;
            if (ci.cls != nullptr) {
                sum_masks.emplace(ci.cls, ci.mask);
            }
        }
    }
    const class_level::admission_context actx{p, aa, sum_on ? &marks : nullptr, sum_on ? &deferred : nullptr, amb};
    const auto* sg = p.get_storage_graph();
    [[maybe_unused]] const bool unified_active = sg != nullptr && sg->unified_active();
    // S-B4: one loop over the alias classes. A holder class (pure or mixed) is judged here by the merged function; a pure sum class takes the census
    // mask (the same function). A mixed class is admitted only in a unified_active program (R0), so with the old switches the promotion set is
    // the one of the two separate loops.
    for (const auto& c : aa->classes()) {
        const bool has_holder = c.root_node != nullptr && c.root_node->is_type<concatenation>() && c.root_node->can_be_optimized();
        const auto sit = sum_masks.find(&c);
        uint32_t mask = 0;
        bool has_sum = false;
        if (has_holder) {
            if (!concat_on) {
                continue;
            }
            has_sum = class_level::is_sum_candidate_class(c, *aa);
            if (has_sum && !sum_on) {
                ++rejected;   // a mixed class needs the sum root pool (R0); the pre-merge holder function refused it as well
                GPU_DEBUG_LOG << "[class_level_memory_dependencies] class of " << c.root_node->id() << " rejected: mixed class without the sum root pool" << std::endl;
                continue;
            }
            mask = class_level::class_admission_reject_mask(c, actx);
            if (mask != 0) {
                ++rejected;
                GPU_DEBUG_LOG << "[class_level_memory_dependencies] class of " << c.root_node->id() << " rejected: " << class_level::to_string(mask) << std::endl;
            }
        } else if (sit != sum_masks.end()) {
            has_sum = true;
            mask = sit->second;
        } else {
            continue;
        }
#ifdef P1B_DEBUG_CHECKS
        // S-B4-1 equivalence on the pure classes: the pre-merge functions give the same mask; a mixed class is refused without unified_active
        if (has_holder && !has_sum) {
            const uint32_t old_mask = class_level::pool_admission_reject_mask(c, p, amb, sum_on ? &deferred : nullptr);
            OPENVINO_ASSERT(old_mask == mask, "[GPU] S-B4 equivalence: pure holder class of ", c.root_node->id(), " old mask ", class_level::to_string(old_mask),
                            " != merged ", class_level::to_string(mask));
        } else if (!has_holder && has_sum) {
            const uint32_t old_mask = class_level::sum_class_reject_mask(c, *aa, p, marks, amb);
            OPENVINO_ASSERT(old_mask == mask, "[GPU] S-B4 equivalence: pure sum class of ", c.root_node->id(), " old mask ", class_level::to_string(old_mask),
                            " != merged ", class_level::to_string(mask));
        } else if (has_holder && has_sum && !unified_active) {
            OPENVINO_ASSERT(mask != 0, "[GPU] S-B4: a mixed class of ", c.root_node->id(), " is admitted outside unified_active");
        }
#endif
        if (mask != 0) {
            continue;
        }
        class_level::promoted_class pc;
        pc.root = idx_of.at(c.root_node);
        for (const auto& m : c.members) {
            pc.members.push_back(idx_of.at(m.node));
        }
        promoted.push_back(std::move(pc));
        promoted_src.push_back(&c);
        promoted_has_sum.push_back(has_sum);
        if (has_sum) {
            ++census.promoted;
        }
    }

    if (!promoted.empty()) {
        program_restriction_store store(nodes);
        // L3 step (5): owners of the views of R(root), memoised per uid (the settled flags do not change inside this pass)
        const class_level::view_owner_fn view_owners = class_level::make_program_view_owner_fn(nodes);
#ifdef P1B_DEBUG_CHECKS
        const auto r0 = class_level::snapshot_restrictions(store);
#endif
        census.view_owner_closures = class_level::materialize_class_restrictions(store, promoted, &view_owners);
#ifdef P1B_DEBUG_CHECKS
        {
            // S-B4 lemma O (the result does not depend on the order of `promoted`): replay L3 on a copy of R0 with the classes reversed
            class_level::simple_restriction_store replay;
            for (size_t i = 0; i < nodes.size(); ++i) {
                replay.uids.push_back(static_cast<uint32_t>(nodes[i]->get_unique_id()));
                replay.sets.push_back(r0[i]);
            }
            std::vector<class_level::promoted_class> reversed(promoted.rbegin(), promoted.rend());
            class_level::materialize_class_restrictions(replay, reversed, &view_owners);
            const auto fwd = class_level::snapshot_restrictions(store);
            OPENVINO_ASSERT(fwd == class_level::snapshot_restrictions(replay), "[GPU] S-B4 lemma O violated: the class restrictions depend on the promotion order");
        }
        const auto err = class_level::check_class_invariants(store, r0, promoted);
        OPENVINO_ASSERT(err.empty(), "[GPU] P1-B-S class restriction invariants violated: ", err);
        const auto err_v = class_level::check_view_owner_closure(store, promoted, view_owners);
        OPENVINO_ASSERT(err_v.empty(), "[GPU] P1-C I-B1-V violated: ", err_v);
#endif
        for (size_t i = 0; i < promoted.size(); ++i) {
            program_node& root = *nodes[promoted[i].root];
            const uint32_t ruid = static_cast<uint32_t>(root.get_unique_id());
            root.set_pool_class_root(true);
            root.set_alias_pool_root_uid(ruid);
            if (promoted_has_sum[i]) {
                // C1/I-C1: no sum writer / view of the class carries a class flag (the writers keep can_share_buffer(false) and route DIRECT; only the
                // root routes through the pool). The root of a mixed class is the holder: its slot predecessors still get the root uid below.
                bf->promoted.insert(&root);
            }
            for (const auto& m : promoted_src[i]->members) {
                if (m.node != &root && is_zero_alloc_member(m)) {
                    nodes[idx_of.at(m.node)]->set_alias_pool_root_uid(ruid);
                }
            }
        }
        if (bf) {
            bf->apply();   // the flags are final from here on (Debug checks and the 0.5b shadow validation see them)
        }
        // Release-cheap I-C1/I-C2: a sum root is shareable and not a writer; a sum writer never carries a class flag
        for (size_t i = 0; i < promoted.size(); ++i) {
            if (!promoted_has_sum[i]) {
                continue;
            }
            const program_node& root = *nodes[promoted[i].root];
            OPENVINO_ASSERT(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(root) == -1 && root.can_share_buffer() && !root.is_output() &&
                                primitive_inst::allocation_route(root, 0, root.can_be_optimized()) == primitive_inst::alloc_route::POOL_AS_ROOT,
                            "[GPU] P1-C I-C2: sum root ", root.id(), " is not a plain pool root");
            for (const auto& m : promoted_src[i]->members) {
                if (m.node != &root && onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*m.node) != -1) {
                    OPENVINO_ASSERT(!m.node->can_share_buffer() && !m.node->is_pool_class_root() && !m.node->has_alias_pool_root(),
                                    "[GPU] P1-C I-C1: sum writer ", m.node->id(), " of class ", root.id(), " carries a class flag or is shareable");
                }
            }
        }
#ifdef P1B_DEBUG_CHECKS
        const auto b4 = class_level::check_b4_prime(p);
        OPENVINO_ASSERT(b4.empty(), "[GPU] P1-B-S B4' violated: ", b4);
        for (size_t i = 0; i < promoted.size(); ++i) {
            for (const auto& m : promoted_src[i]->members) {
                const auto route = primitive_inst::allocation_route(*m.node, 0, m.node->can_be_optimized());
                if (m.node == promoted_src[i]->root_node) {
                    OPENVINO_ASSERT(route == primitive_inst::alloc_route::POOL_AS_ROOT, "[GPU] P1-B-S I-B2: root ", m.node->id(), " is not routed as pool root");
                } else if (!promoted_src[i]->root_node->is_dynamic() || promoted_has_sum[i]) {
                    // S-B4 route truth table (static classes: pure concat, pure sum, mixed). The root is POOL_AS_ROOT (above); no member is ever LEGACY_POOL.
                    //   MUST_SUBREGION slot   -> ZERO_ALLOC_MEMBER if is_zero_alloc_member(m), else DIRECT
                    //   MUST_INPLACE writer   -> DIRECT, not shareable, no class flag (I-C1)
                    //   MUST_VIEW             -> DIRECT only (is_zero_alloc_member is false for a view, so a view never carries the root uid)
                    if (m.kind == alias_kind::MUST_SUBREGION) {
                        OPENVINO_ASSERT(route == (is_zero_alloc_member(m) ? primitive_inst::alloc_route::ZERO_ALLOC_MEMBER : primitive_inst::alloc_route::DIRECT),
                                        "[GPU] S-B4 route table: slot ", m.node->id(), " of class ", promoted_src[i]->root_node->id(), " has an unexpected route");
                    } else {
                        OPENVINO_ASSERT(route == primitive_inst::alloc_route::DIRECT, "[GPU] S-B4 route table: member ", m.node->id(), " (kind ",
                                        static_cast<int>(m.kind), ") of class ", promoted_src[i]->root_node->id(), " is not DIRECT");
                    }
                } else {
                    // P1-B-D I-B2 (dynamic class): slot predecessors are DIRECT (can_share_buffer(false)); MAY_VIEW members may allocate at runtime
                    // under their own uid (LEGACY_POOL, class restrictions keep their uid and gain the root uid) but never as root / zero-alloc member.
                    // This only covers the compile-time state; the runtime state is covered by the dynamic holder tests.
                    if (m.kind == alias_kind::MAY_SUBREGION) {
                        OPENVINO_ASSERT(route == primitive_inst::alloc_route::DIRECT,
                                        "[GPU] P1-B-D I-B2: slot predecessor ", m.node->id(), " of class ", promoted_src[i]->root_node->id(), " is not DIRECT");
                    }
                    OPENVINO_ASSERT(route != primitive_inst::alloc_route::POOL_AS_ROOT && route != primitive_inst::alloc_route::ZERO_ALLOC_MEMBER,
                                    "[GPU] P1-B-D I-B2: member ", m.node->id(), " of class ", promoted_src[i]->root_node->id(), " has a class route");
                }
            }
        }
        // I-C3: after the backfill every deferred node except the promoted sum roots is non-shareable
        if (bf) {
            for (const auto* n : bf->marked) {
                OPENVINO_ASSERT(bf->promoted.count(n) != 0 || !n->can_share_buffer(), "[GPU] P1-C I-C3: deferred node ", n->id(), " is shareable after the backfill");
            }
        }
#endif
    }
    if (bf) {
        bf->apply();   // no class was promoted: every deferred node is written non-shareable now
#ifdef P1B_DEBUG_CHECKS
        for (const auto* n : bf->marked) {
            OPENVINO_ASSERT(bf->promoted.count(n) != 0 || !n->can_share_buffer(), "[GPU] P1-C I-C3: deferred node ", n->id(), " is shareable after the backfill");
        }
#endif
    }
    if (sum_on) {
        GPU_DEBUG_INFO << "[class_level_memory_dependencies] " << census.summary() << std::endl;   // final state: promoted and view_owner_closures filled
    }
    [[maybe_unused]] const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    GPU_DEBUG_INFO << "[class_level_memory_dependencies] promoted " << promoted.size() << " class(es) (sum " << census.promoted << "), rejected " << rejected
                   << ", view_owner_closures " << census.view_owner_closures << ", " << elapsed_us << " us" << std::endl;
}

}  // namespace cldnn
