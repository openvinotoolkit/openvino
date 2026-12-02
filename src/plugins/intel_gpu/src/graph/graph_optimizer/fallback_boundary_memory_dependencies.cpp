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
#include <algorithm>
#include <functional>
#include <memory>
#include <unordered_map>
#include <unordered_set>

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

// dev3 (design 29): the pair pruner of the oooq enumeration. See pass_manager.h (oooq_pair_pruner) for the contract.
//
// X(n) (the expansion closure) is a superset of every node that can appear in a recorded leaf (x, y) of a top level call add_memory_dependency(n, .)
// on the n side: n itself, the dependencies of a can_be_optimized member, the reused eltwise dependency of a oneDNN in-place member, and the dependencies
// of a direct predecessor of a cbo + runtime-skippable concat. A pair (A, B) can only produce a leaf that survives the unified filter when X(A) or X(B)
// contains a mempool node that is not interval eligible (the set T), or when an eligible mempool member of X(A) and one of X(B) share a storage
// class (the sets M(K)). Everything else is not visited.
class unified_oooq_pair_pruner final : public oooq_pair_pruner {
public:
    explicit unified_oooq_pair_pruner(const storage_graph& sg) : m_sg(sg) {}

    bool prepare(const program& p, const std::vector<program_node*>& order, std::string& why) override {
        (void)p;
#ifndef NDEBUG
        if (g_filter_override != nullptr) {
            why = "filter override hook is set";
            return false;
        }
#endif
        const size_t n = order.size();
        m_n = n;
        m_order = order;
        std::unordered_map<const program_node*, unsigned> idx;
        idx.reserve(n * 2);
        for (size_t i = 0; i < n; ++i) {
            idx.emplace(order[i], static_cast<unsigned>(i));
        }
        std::vector<char> mempool(n), elig(n);
        std::vector<char> pred_of_skippable_concat(n, 0);
        m_inelig_cnt = 0;
        for (size_t i = 0; i < n; ++i) {
            const program_node& nd = *order[i];
            if (nd.is_type<lora>()) {
                why = "program contains lora (lossy memoization, design 29 lemma E)";
                return false;
            }
            mempool[i] = nd.may_use_mempool();
            elig[i] = m_sg.interval_eligible(nd);
            if (mempool[i] && !elig[i]) {
                ++m_inelig_cnt;
            }
            if (nd.is_type<concatenation>() && nd.can_be_optimized() && nd.is_runtime_skippable()) {
                for (const auto& d : nd.get_dependencies()) {
                    auto it = idx.find(d.first);
                    if (it != idx.end()) {
                        pred_of_skippable_concat[it->second] = 1;
                    }
                }
            }
        }
        // expansion edges
        std::vector<std::vector<unsigned>> exp(n), rev(n);
        auto add_edge = [&](size_t from, const program_node* to) {
            auto it = idx.find(to);
            if (it != idx.end() && it->second != from) {
                exp[from].push_back(it->second);
                rev[it->second].push_back(static_cast<unsigned>(from));
            }
        };
        for (size_t i = 0; i < n; ++i) {
            const program_node& nd = *order[i];
            if (nd.can_be_optimized() || pred_of_skippable_concat[i]) {
                for (const auto& d : nd.get_dependencies()) {
                    add_edge(i, d.first);
                }
            }
            const auto reused = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx_post_freeze(nd);
            if (reused != -1) {
                add_edge(i, &nd.get_dependency(static_cast<size_t>(reused)));
            }
        }
        // T: reverse reachability from I over the expansion edges (BFS on rev)
        m_tainted.assign(n, 0);
        std::vector<unsigned> queue;
        for (size_t i = 0; i < n; ++i) {
            if (mempool[i] && !elig[i]) {
                m_tainted[i] = 1;
                queue.push_back(static_cast<unsigned>(i));
            }
        }
        for (size_t qi = 0; qi < queue.size(); ++qi) {
            for (unsigned u : rev[queue[qi]]) {
                if (!m_tainted[u]) {
                    m_tainted[u] = 1;
                    queue.push_back(u);
                }
            }
        }
        m_t_list.clear();
        for (size_t i = 0; i < n; ++i) {
            if (m_tainted[i]) {
                m_t_list.push_back(static_cast<unsigned>(i));
            }
        }
        // M(K): reverse reachability from the eligible mempool members of K
        std::unordered_map<const storage_class*, std::vector<unsigned>> members;
        for (size_t i = 0; i < n; ++i) {
            if (mempool[i] && elig[i]) {
                for (const auto* k : m_sg.node_classes(*order[i])) {
                    auto& v = members[k];
                    if (v.empty() || v.back() != i) {
                        v.push_back(static_cast<unsigned>(i));
                    }
                }
            }
        }
        m_m.clear();
        m_c.assign(n, {});
        m_sum_m = 0;
        m_sum_m2 = 0;
        std::vector<unsigned> stamp(n, 0xFFFFFFFFu);
        // deterministic class numbering: by the first member position
        std::vector<std::pair<unsigned, const storage_class*>> ks;
        ks.reserve(members.size());
        for (const auto& kv : members) {
            ks.emplace_back(kv.second.front(), kv.first);
        }
        std::sort(ks.begin(), ks.end(), [](const auto& l, const auto& r) {
            return l.first < r.first;
        });
        const size_t cap = 64 * std::max<size_t>(n, 1);
        for (const auto& kk : ks) {
            const unsigned kid = static_cast<unsigned>(m_m.size());
            std::vector<unsigned> mk;
            for (unsigned x : members[kk.second]) {
                if (stamp[x] != kid) {
                    stamp[x] = kid;
                    mk.push_back(x);
                }
            }
            for (size_t qi = 0; qi < mk.size(); ++qi) {
                for (unsigned u : rev[mk[qi]]) {
                    if (stamp[u] != kid) {
                        stamp[u] = kid;
                        mk.push_back(u);
                    }
                }
            }
            m_sum_m += mk.size();
            m_sum_m2 += mk.size() * mk.size();
            if (m_sum_m > cap) {
                why = "sum of |M(K)| exceeds 64 * N";
                return false;
            }
            std::sort(mk.begin(), mk.end());
            for (unsigned x : mk) {
                m_c[x].push_back(kid);
            }
            m_m.push_back(std::move(mk));
        }
        m_mark.assign(n, 0xFFFFFFFFu);
        return true;
    }

    bool tainted(unsigned a) const override {
        return m_tainted[a] != 0;
    }

    bool keep(unsigned x, unsigned y) const override {
        if (m_tainted[x] || m_tainted[y]) {
            return true;
        }
        const auto& cx = m_c[x];
        const auto& cy = m_c[y];
        size_t i = 0, j = 0;
        while (i < cx.size() && j < cy.size()) {
            if (cx[i] == cy[j]) {
                return true;
            }
            (cx[i] < cy[j]) ? ++i : ++j;
        }
        return false;
    }

    void partners_after(unsigned a, std::vector<unsigned>& out) const override {
        out.clear();
        auto take = [&](unsigned b) {
            if (m_mark[b] != a) {
                m_mark[b] = a;
                out.push_back(b);
            }
        };
        for (auto it = std::upper_bound(m_t_list.begin(), m_t_list.end(), a); it != m_t_list.end(); ++it) {
            take(*it);
        }
        for (unsigned kid : m_c[a]) {
            const auto& mk = m_m[kid];
            for (auto it = std::upper_bound(mk.begin(), mk.end(), a); it != mk.end(); ++it) {
                take(*it);
            }
        }
        std::sort(out.begin(), out.end());
    }

    size_t count_kept_pairs() const override {
        size_t kept = 0;
        std::vector<unsigned> buf;
        for (size_t a = 1; a < m_n; ++a) {
            if (m_tainted[a]) {
                kept += m_n - a - 1;
            } else {
                partners_after(static_cast<unsigned>(a), buf);
                kept += buf.size();
            }
        }
        return kept;
    }

    void fill_census(oooq_prune_stats& st) const override {
        st.nodes = m_n;
        st.inelig = m_inelig_cnt;
        st.tainted = m_t_list.size();
        st.sum_m = m_sum_m;
        st.sum_m2 = m_sum_m2;
        // census detail: primitive type histogram of the ineligible nodes (I) and of the tainted nodes (T), top 8 each
        auto hist = [&](const std::function<bool(size_t)>& pick) {
            std::unordered_map<std::string, size_t> h;
            for (size_t i = 0; i < m_n; ++i) {
                if (pick(i)) {
                    ++h[m_order[i]->get_primitive()->type_string()];
                }
            }
            std::vector<std::pair<std::string, size_t>> v(h.begin(), h.end());
            std::sort(v.begin(), v.end(), [](const auto& l, const auto& r) {
                return l.second != r.second ? l.second > r.second : l.first < r.first;
            });
            std::string out;
            for (size_t i = 0; i < v.size() && i < 8; ++i) {
                out += v[i].first + "=" + std::to_string(v[i].second) + " ";
            }
            return out;
        };
        st.detail = "I types: " + hist([&](size_t i) {
                        return m_order[i]->may_use_mempool() && !m_sg.interval_eligible(*m_order[i]);
                    }) + "| T types: " + hist([&](size_t i) {
                        return m_tainted[i] != 0;
                    });
    }

private:
    const storage_graph& m_sg;
    size_t m_n = 0;
    std::vector<program_node*> m_order;
    size_t m_inelig_cnt = 0;
    size_t m_sum_m = 0;
    size_t m_sum_m2 = 0;
    std::vector<char> m_tainted;
    std::vector<unsigned> m_t_list;
    std::vector<std::vector<unsigned>> m_m;  // M(K), ascending positions
    std::vector<std::vector<unsigned>> m_c;  // C(n): ascending class ids
    mutable std::vector<unsigned> m_mark;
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
        // dev3 (A2 fix): add_memory_dependency never writes an entry unless both nodes may use the pool (program_node::add_memory_dependency), so a
        // recorded pair with a non-pool end (e.g. a not-folded constant) is not an entry an unfiltered oooq pass would have produced
        if (!(x.may_use_mempool() && y.may_use_mempool())) {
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

std::unique_ptr<oooq_pair_pruner> make_unified_oooq_pair_pruner(const storage_graph& sg) {
    return std::make_unique<unified_oooq_pair_pruner>(sg);
}

std::unique_ptr<inorder_leaf_filter> make_unified_leaf_filter([[maybe_unused]] const program& p, const storage_graph& sg) {
    return std::make_unique<unified_leaf_filter>(sg);
}

}  // namespace cldnn
