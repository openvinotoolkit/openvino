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

// Debug assertions (zero Release cost). Temporarily define CLASS_LEVEL_DEBUG_CHECKS to 1 to exercise them in an NDEBUG build.
#ifndef CLASS_LEVEL_DEBUG_CHECKS
#    ifndef NDEBUG
#        define CLASS_LEVEL_DEBUG_CHECKS 1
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

uint32_t pool_admission_reject_mask(const alias_class& k, const program& p, const std::function<bool(uint32_t)>& uid_is_ambiguous,
                                    const std::unordered_set<const program_node*>* deferred_sum_marks) {
    uint32_t m = 0;
    const auto& cfg = p.get_config();
    // program level: unified mode, in_order main program, memory pool enabled
    if (!unified_program_active(p) || !cfg.get_enable_memory_pool()) {
        m |= rj_program_level;
    }
    // class placement (covers CPU / shape_of / role conflicts / persistent / output / external root / non-zero root port)
    if (k.get_placement() != placement::POOL) {
        m |= rj_placement;
    }
    const program_node* root = k.root_node;
    // a dynamic holder class is decided per round
    const bool dyn_root = root != nullptr && root->is_dynamic();
    // root must be an in-place concat holder on port 0
    if (root == nullptr || !root->is_type<concatenation>() || !root->can_be_optimized() || k.root.index != 0) {
        m |= rj_root_kind;
    }
    // dynamic holder: the holder is decided per round; only a runtime skippable concat can fall back to a non-fused execution
    if (dyn_root && !root->is_runtime_skippable()) {
        m |= rj_root_kind;
    }
    // the holder must be a poolable node (the owner marking of sum chains and outputs keep it off the pool). A node whose sum mark is deferred
    // (basic_memory_dependencies did not write it) is non-shareable exactly like in the legacy mode.
    if (root == nullptr || !root->can_share_buffer() || (deferred_sum_marks != nullptr && deferred_sum_marks->count(root) != 0) || root->is_output()) {
        m |= rj_root_not_shareable;
    }
    // the same producer must not occupy two slots of the holder tree. Leaves are collected through cascaded in-place concats (their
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
        // members must be plain slots / views of the class
        bool kind_ok = (mem.kind == alias_kind::NONE && &n == root) || mem.kind == alias_kind::MUST_SUBREGION || mem.kind == alias_kind::MUST_VIEW;
        if (dyn_root) {
            // the envelope degrades the slot edges of a dynamic holder to MAY_SUBREGION and the views of runtime skippable readers to
            // MAY_VIEW (output members are rejected through the placement)
            kind_ok = (mem.kind == alias_kind::NONE && &n == root) ||
                      (mem.kind == alias_kind::MAY_SUBREGION && program_helpers::in_place_concat_holder_of(n) == root) || mem.kind == alias_kind::MAY_VIEW;
        }
        if (!kind_ok) {
            m |= rj_member_kind;
        }
        // dynamic and runtime skippable members
        if (dyn_root) {
            if (!n.is_dynamic()) {
                m |= rj_mixed_dynamic;  // runtime skippable members are allowed in a dynamic class
            }
            // every byte read from the fused block must be written by a slot this round: no padding, no blocked format
            if ((&n == root || mem.kind == alias_kind::MAY_SUBREGION) && !primitive_inst::holder_layout_is_plain(n.get_output_layout(0))) {
                m |= rj_holder_padding;
            }
        } else if (n.is_dynamic() || n.is_runtime_skippable()) {
            m |= rj_dynamic;
        }
        // members must use the memory pool
        if (!n.may_use_mempool()) {
            m |= rj_no_mempool;
        }
        // multi-output members and members on a port other than 0
        if (n.get_outputs_count() != 1 || mem.id.index != 0) {
            m |= rj_multi_output;
        }
        // the member is an in-place writer
        if (onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(n) != -1) {
            m |= rj_reused_eltw;
        }
        // uid shared by several nodes
        if (uid_is_ambiguous(mem.id.uid)) {
            m |= rj_ambiguous_uid;
        }
        // member is an external buffer root
        if (program_helpers::is_external_buffer_root(n)) {
            m |= rj_external_root;
        }
    }
    for (const auto* r : k.readers) {
        // a dynamic reader may re-decide at runtime (admitted only in a dynamic class)
        if (dyn_root) {
            if (!r->is_dynamic()) {
                m |= rj_mixed_dynamic;
            }
        } else if (r->is_dynamic()) {
            m |= rj_dynamic;
        }
        // reader in a shape_of subgraph
        if (r->is_in_shape_of_subgraph()) {
            m |= rj_shape_of_reader;
        }
        // a writer whose reused dependency is a class tensor
        if (const int32_t reused = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*r); reused != -1) {
            if (member_nodes.count(r->get_dependency_with_port(static_cast<size_t>(reused)).first) != 0) {
                m |= rj_reused_eltw;
            }
        }
    }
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
    // Union step: the restriction set of the root gains the union of the original restriction sets of its members. Only roots are written, members are read: the order of the classes does not matter.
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
    // Member symmetrisation step: every node that is restricted against a member (after all classes finished the union step) is restricted against the class root in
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
    // Root symmetrisation step: whatever the root is restricted against is restricted against the root, for every node carrying that uid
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
    // View-owner closure step. A view in the restriction set of the root whose fold to its owner was skipped (direct insertion by past_outputs /
    // lora, early return of add_memory_dependency) leaves the owner out of that set: add it, in both directions. Single pass, no cascade.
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
                    err << "view owner closure: owner uid " << o << " of view uid " << u << " is not in R(root uid " << ruid << "); ";
                }
                const auto it = by_uid.find(o);
                if (it == by_uid.end()) {
                    continue;
                }
                for (size_t j : it->second) {
                    if (!contains_sorted(after.values(j), ruid)) {
                        err << "view owner closure: owner uid " << o << " of view uid " << u << " does not carry root uid " << ruid << "; ";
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
        // every node related to a member is related to the root, both directions
        for (size_t m : c.members) {
            const uint32_t muid = after.uid(m);
            for (size_t x = 0; x < n; ++x) {
                const bool related = contains_sorted(r0[m], after.uid(x)) || contains_sorted(r0[x], muid);
                if (!related) {
                    continue;
                }
                if (!contains_sorted(after.values(x), ruid)) {
                    err << "class restriction: node uid " << after.uid(x) << " is related to member uid " << muid << " but root uid " << ruid << " is not in R(X); ";
                }
                if (!contains_sorted(after.values(c.root), after.uid(x))) {
                    err << "class restriction: node uid " << after.uid(x) << " is related to member uid " << muid << " but is not in R(root uid " << ruid << "); ";
                }
            }
        }
        // symmetry of the root restriction
        for (uint32_t u : after.values(c.root)) {
            auto it = by_uid.find(u);
            if (it == by_uid.end()) {
                continue;
            }
            for (size_t j : it->second) {
                if (!contains_sorted(after.values(j), ruid)) {
                    err << "restriction symmetry: uid " << u << " is in R(root uid " << ruid << ") but root uid is not in R(" << u << "); ";
                }
            }
        }
        for (size_t x = 0; x < n; ++x) {
            if (contains_sorted(after.values(x), ruid) && by_uid[after.uid(x)].size() == 1 && !contains_sorted(after.values(c.root), after.uid(x))) {
                err << "restriction symmetry: root uid " << ruid << " is in R(uid " << after.uid(x) << ") but uid " << after.uid(x) << " is not in R(root); ";
            }
        }
    }
    // only the root uids may be added to a non-root node; a root only grows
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
                    err << "class restriction growth: root uid " << after.uid(i) << " lost restriction " << u << "; ";
                }
            }
        } else if (a != b) {
            err << "class restriction growth: non-root uid " << after.uid(i) << " changed beyond root uids; ";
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
    // A type whose constructor allocates its own output after the base constructor ran (reshape: `_outputs = allocate_outputs()`).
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

std::string check_promoted_class_state(const program& p) {
    std::ostringstream err;
    const auto* aa = p.get_alias_analysis();
    // the writer itself, and for anything but its own promoted sum root the dependency and owner, never carry a class route
    auto not_class_route = [&](const program_node& n, const char* what, const program_node& w, bool sum_root_allowed) {
        const auto r = primitive_inst::allocation_route(n, 0, n.can_be_optimized());
        if (r == primitive_inst::alloc_route::ZERO_ALLOC_MEMBER) {
            err << "in-place writer routes: " << what << " " << n.id() << " of in-place writer " << w.id() << " has a class route; ";
        } else if (r == primitive_inst::alloc_route::POOL_AS_ROOT) {
            bool ok = false;
            if (sum_root_allowed && aa != nullptr) {
                const auto* kw = aa->class_of(w);
                ok = kw != nullptr && kw->root_node == &n && n.is_pool_class_root() && !n.is_type<concatenation>() && n.has_alias_pool_root() &&
                     n.get_alias_pool_root_uid() == static_cast<uint32_t>(n.get_unique_id());
            }
            if (!ok) {
                err << "in-place writer routes: " << what << " " << n.id() << " of in-place writer " << w.id() << " has a class route; ";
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
        // only a sum writer may have the promoted root of its own sum class as dependency / owner (the writer itself never routes)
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
                err << "in-place writer routes: promoted root " << c.root_node->id() << " is not shareable; ";
            }
            const bool sum_class = !c.root_node->is_type<concatenation>();
            for (const auto& m : c.members) {
                bool bad = m.kind == alias_kind::MAY_INPLACE;
                if (m.kind == alias_kind::MUST_INPLACE) {
                    bool by_sum = false;
                    if (sum_class) {
                        for (size_t ei : aa->edges_from(*m.node, m.id.index)) {
                            by_sum = by_sum || aa->edges()[ei].origin == edge_origin::onednn_sum;
                        }
                    }
                    bad = !by_sum;
                }
                if (bad) {
                    err << "in-place writer routes: promoted class of " << c.root_node->id() << " has in-place member " << m.node->id() << "; ";
                }
            }
        }
    }
    return err.str();
}

// =================================================================================================================================
// Sum class census (read-only)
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
    if (!memory_mode_unified(p)) {
        return fail("legacy_mode");
    }
    if (!cfg.get_enable_memory_pool()) {
        return fail("memory_pool_off");
    }
    if (!unified_program_active(p)) {
        return fail(cfg.get_queue_type() != QueueTypes::in_order ? "oooq" : (p.is_internal_program() ? "internal" : "body"));
    }
    const auto* report = p.get_inplace_conflict_report();
    if (report == nullptr) {
        return fail("no_report");
    }
    if (report->skipped_reason != program_skip_reason::none && report->skipped_reason != program_skip_reason::no_candidates) {
        return fail(std::string("conflict_resolution_skipped:") + to_string(report->skipped_reason));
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
            // exactly the nodes basic_memory_dependencies marks non-shareable: an eltw dependency that owns its buffer stays in the pool (it is its own
            // chain root); the owner is marked when it differs from the root
            if (m->legacy_root != m->eltw_dep && seen.insert(m->legacy_root).second) {
                marked_nodes->push_back(m->legacy_root);
            }
            if (m->owner != m->legacy_root && seen.insert(m->owner).second) {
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
                               const std::function<bool(uint32_t)>& uid_is_ambiguous, bool include_hypothetical) {
    uint32_t m = 0;
    const program_node* root = k.root_node;
    // program level: sum root pool active
    if (!sum_root_pool_active(p)) {
        m |= rj_program_level;
    }
    // class placement must be POOL
    if (k.get_placement() != placement::POOL) {
        m |= rj_placement;
    }
    // root must be a plain static computation node
    if (root == nullptr || k.root.index != 0 || root->can_be_optimized() || root->is_runtime_skippable() || root->is_dynamic() ||
        root->is_type<concatenation>() || onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*root) != -1) {
        m |= rj_root_kind;
    }
    // evaluated in the deferred state, where a non-shareable root is non-shareable for a non-sum reason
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
    // the marks written by basic_memory_dependencies must form one owner chain rooted at the class root
    for (const auto* w : writer_nodes) {
        const auto it = marks.of_writer.find(w);
        if (it == marks.of_writer.end()) {
            m |= rj_sum_provenance;   // basic_memory_dependencies never marked this writer
            continue;
        }
        const program_node* l = it->second.first;
        const program_node* o = it->second.second;
        if (l != o) {
            m |= rj_sum_provenance;   // (a) the legacy chain root differs from the buffer owner (a concat in the chain or a port difference)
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
        // members must be sum writers or plain views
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
        // dynamic and runtime skippable members
        if (n.is_dynamic() || n.is_runtime_skippable()) {
            m |= rj_dynamic;
        }
        // members must use the memory pool
        if (!n.may_use_mempool()) {
            m |= rj_no_mempool;
        }
        // multi-output members and members on a port other than 0
        if (n.get_outputs_count() != 1 || mem.id.index != 0) {
            m |= rj_multi_output;
        }
        // uid shared by several nodes
        if (uid_is_ambiguous(mem.id.uid)) {
            m |= rj_ambiguous_uid;
        }
        // member is an external buffer root
        if (program_helpers::is_external_buffer_root(n)) {
            m |= rj_external_root;
        }
    }
    // every writer must be a plain static frozen in-place sum writer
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
        // dynamic and runtime skippable members
        if (r->is_dynamic() || r->is_runtime_skippable()) {
            m |= rj_dynamic;
        }
        // reader in a shape_of subgraph
        if (r->is_in_shape_of_subgraph()) {
            m |= rj_shape_of_reader;
        }
        // a reader that is itself an in-place writer into a class tensor
        if (const int32_t reused = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*r); reused != -1) {
            if (member_nodes.count(r->get_dependency_with_port(static_cast<size_t>(reused)).first) != 0) {
                m |= rj_reused_eltw;
            }
        }
    }
    // a root with padding is rejected
    if (root != nullptr && static_cast<bool>(root->get_output_layout(0).data_padding)) {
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
                        info.downgraded_by_conflict_resolution = true;
                    }
                }
            }
        }
        info.mask = sum_class_reject_mask(k, *aa, p, marks, amb);
        if (info.mask == 0) {
            ++c.would_promote;
            c.would_promote_root_bytes += info.root_bytes;
        } else {
            ++c.rejected;
            for (uint32_t bit = 1; bit != 0 && bit <= rj_sum_root_padded; bit <<= 1) {
                if (info.mask & bit) {
                    ++c.reasons[bit];
                }
            }
        }
        c.downgraded_roots += info.downgraded_by_conflict_resolution ? 1 : 0;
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
    // With the sum root pool active basic_memory_dependencies marked only the sum writers. The backfill below writes
    // can_share_buffer(false) on the chain roots / owners it deferred, for every node except the promoted sum roots, on EVERY exit of this function
    // (early returns and exceptions included): the flags of a rejected class are then the ones of the legacy mode.
    bool sum_on = false;
    if (memory_mode_unified(p)) {
        std::string why;
        sum_on = class_level::sum_root_pool_active(p, &why);
        if (!sum_on) {
            GPU_DEBUG_LOG << "[class_level_memory_dependencies] memory_optimization_mode=unified_pool: sum root pool inactive: " << why << std::endl;
        }
    }
    std::optional<class_level::sum_root_backfill> bf;
    class_level::sum_root_marks_index marks;
    if (sum_on) {
        bf.emplace();
        marks = class_level::collect_sum_root_marks(p, &bf->marked);
    }
    const bool concat_on = unified_program_active(p) && cfg.get_enable_memory_pool();
    if (memory_mode_unified(p) && cfg.get_queue_type() != QueueTypes::in_order) {
        GPU_DEBUG_LOG << "[class_level_memory_dependencies] unified_pool ignored: out_of_order queue keeps the legacy path" << std::endl;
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
    std::vector<bool> promoted_is_sum;
    [[maybe_unused]] size_t rejected = 0;
    if (concat_on) {
        for (const auto& c : aa->classes()) {
            if (c.root_node == nullptr || !c.root_node->is_type<concatenation>() || !c.root_node->can_be_optimized()) {
                continue;  // not a holder class: nothing to report either
            }
            const uint32_t mask = class_level::pool_admission_reject_mask(c, p, amb, sum_on ? &deferred : nullptr);
            if (mask != 0) {
                ++rejected;
                GPU_DEBUG_LOG << "[class_level_memory_dependencies] class of " << c.root_node->id() << " rejected: " << class_level::to_string(mask) << std::endl;
                continue;
            }
            class_level::promoted_class pc;
            pc.root = idx_of.at(c.root_node);
            for (const auto& m : c.members) {
                pc.members.push_back(idx_of.at(m.node));
            }
            promoted.push_back(std::move(pc));
            promoted_src.push_back(&c);
            promoted_is_sum.push_back(false);
        }
    }
    class_level::sum_census census;
    if (sum_on) {
        // The census runs in the deferred state (root flags are the non-sum ones): a class whose reject mask is 0 is promoted.
        census = class_level::run_sum_census(p, &marks);
        for (const auto& ci : census.classes) {
            GPU_DEBUG_LOG << "[class_level_memory_dependencies] sum class of " << ci.root_id << " members=" << ci.members << " writers=" << ci.writers
                          << " views=" << ci.views << " readers=" << ci.readers << " root_bytes=" << ci.root_bytes
                          << " root_padded=" << (ci.root_padded ? 1 : 0) << " origin=" << (ci.downgraded_by_conflict_resolution ? "downgraded_by_conflict_resolution" : "natural")
                          << " mask=" << class_level::to_string(ci.mask) << std::endl;
            if (ci.mask != 0 || ci.cls == nullptr || std::find(promoted_src.begin(), promoted_src.end(), ci.cls) != promoted_src.end()) {
                continue;
            }
            class_level::promoted_class pc;
            pc.root = idx_of.at(ci.cls->root_node);
            for (const auto& m : ci.cls->members) {
                pc.members.push_back(idx_of.at(m.node));
            }
            promoted.push_back(std::move(pc));
            promoted_src.push_back(ci.cls);
            promoted_is_sum.push_back(true);
            ++census.promoted;
        }
    }

    if (!promoted.empty()) {
        program_restriction_store store(nodes);
        // View-owner closure step: owners of the views in the restriction set of the root, memoised per uid (the settled flags do not change inside this pass)
        const class_level::view_owner_fn view_owners = class_level::make_program_view_owner_fn(nodes);
#ifdef CLASS_LEVEL_DEBUG_CHECKS
        const auto r0 = class_level::snapshot_restrictions(store);
#endif
        census.view_owner_closures = class_level::materialize_class_restrictions(store, promoted, &view_owners);
#ifdef CLASS_LEVEL_DEBUG_CHECKS
        const auto err = class_level::check_class_invariants(store, r0, promoted);
        OPENVINO_ASSERT(err.empty(), "[GPU] class restriction invariants violated: ", err);
        const auto err_v = class_level::check_view_owner_closure(store, promoted, view_owners);
        OPENVINO_ASSERT(err_v.empty(), "[GPU] view owner closure violated: ", err_v);
#endif
        for (size_t i = 0; i < promoted.size(); ++i) {
            program_node& root = *nodes[promoted[i].root];
            const uint32_t ruid = static_cast<uint32_t>(root.get_unique_id());
            root.set_pool_class_root(true);
            root.set_alias_pool_root_uid(ruid);
            if (promoted_is_sum[i]) {
                // no member of a sum class carries a class flag (the writers keep can_share_buffer(false) and route DIRECT; only the root
                // routes through the pool). Nothing else is written here.
                bf->promoted.insert(&root);
                continue;
            }
            for (const auto& m : promoted_src[i]->members) {
                if (m.node != &root && is_zero_alloc_member(m)) {
                    nodes[idx_of.at(m.node)]->set_alias_pool_root_uid(ruid);
                }
            }
        }
        if (bf) {
            bf->apply();   // the flags are final from here on (the Debug checks and the shadow validation see them)
        }
        // a sum root is shareable and not a writer; a sum writer never carries a class flag
        for (size_t i = 0; i < promoted.size(); ++i) {
            if (!promoted_is_sum[i]) {
                continue;
            }
            const program_node& root = *nodes[promoted[i].root];
            OPENVINO_ASSERT(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(root) == -1 && root.can_share_buffer() && !root.is_output() &&
                                primitive_inst::allocation_route(root, 0, root.can_be_optimized()) == primitive_inst::alloc_route::POOL_AS_ROOT,
                            "[GPU] sum root ", root.id(), " is not a plain pool root");
            for (const auto& m : promoted_src[i]->members) {
                if (m.node != &root && onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*m.node) != -1) {
                    OPENVINO_ASSERT(!m.node->can_share_buffer() && !m.node->is_pool_class_root() && !m.node->has_alias_pool_root(),
                                    "[GPU] sum writer ", m.node->id(), " of class ", root.id(), " carries a class flag or is shareable");
                }
            }
        }
#ifdef CLASS_LEVEL_DEBUG_CHECKS
        const auto b4 = class_level::check_promoted_class_state(p);
        OPENVINO_ASSERT(b4.empty(), "[GPU] in-place writer routes violated: ", b4);
        for (size_t i = 0; i < promoted.size(); ++i) {
            for (const auto& m : promoted_src[i]->members) {
                const auto route = primitive_inst::allocation_route(*m.node, 0, m.node->can_be_optimized());
                if (m.node == promoted_src[i]->root_node) {
                    OPENVINO_ASSERT(route == primitive_inst::alloc_route::POOL_AS_ROOT, "[GPU] static holder class: root ", m.node->id(), " is not routed as pool root");
                } else if (promoted_is_sum[i]) {
                    // every non-root member of a sum class (writers, views) is DIRECT
                    OPENVINO_ASSERT(route == primitive_inst::alloc_route::DIRECT, "[GPU] member ", m.node->id(), " of sum class ",
                                    promoted_src[i]->root_node->id(), " is not DIRECT");
                } else if (promoted_src[i]->root_node->is_dynamic()) {
                    // dynamic class: slot predecessors are DIRECT (can_share_buffer(false)); MAY_VIEW members may allocate at runtime
                    // under their own uid (LEGACY_POOL, class restrictions keep their uid and gain the root uid) but never as root / zero-alloc member.
                    // This only covers the compile-time state; the runtime state is covered by the dynamic holder tests.
                    if (m.kind == alias_kind::MAY_SUBREGION) {
                        OPENVINO_ASSERT(route == primitive_inst::alloc_route::DIRECT,
                                        "[GPU] dynamic holder class: slot predecessor ", m.node->id(), " of class ", promoted_src[i]->root_node->id(), " is not DIRECT");
                    }
                    OPENVINO_ASSERT(route != primitive_inst::alloc_route::POOL_AS_ROOT && route != primitive_inst::alloc_route::ZERO_ALLOC_MEMBER,
                                    "[GPU] dynamic holder class: member ", m.node->id(), " of class ", promoted_src[i]->root_node->id(), " has a class route");
                } else {
                    OPENVINO_ASSERT(route != primitive_inst::alloc_route::POOL_AS_ROOT && route != primitive_inst::alloc_route::LEGACY_POOL,
                                    "[GPU] static holder class: member ", m.node->id(), " of class ", promoted_src[i]->root_node->id(), " may call the pool");
                }
            }
        }
        // after the backfill every deferred node except the promoted sum roots is non-shareable
        if (bf) {
            for (const auto* n : bf->marked) {
                OPENVINO_ASSERT(bf->promoted.count(n) != 0 || !n->can_share_buffer(), "[GPU] deferred node ", n->id(), " is shareable after the backfill");
            }
        }
#endif
    }
    if (bf) {
        bf->apply();   // no class was promoted: every deferred node is written non-shareable now
#ifdef CLASS_LEVEL_DEBUG_CHECKS
        for (const auto* n : bf->marked) {
            OPENVINO_ASSERT(bf->promoted.count(n) != 0 || !n->can_share_buffer(), "[GPU] deferred node ", n->id(), " is shareable after the backfill");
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
