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
#include <chrono>
#if defined(_MSC_VER)
#    include <intrin.h>
#endif
#include <functional>
#include <memory>
#include <unordered_map>
#include <unordered_set>

#include "alias_analysis.h"
#include "intel_gpu/graph/program.hpp"
#include "pass_manager.h"
#include "program_node.h"
#include "data_inst.h"
#include "shape_of_inst.h"

namespace cldnn {

namespace bitops {
#if defined(_MSC_VER)
inline unsigned highest_bit(uint64_t v) {
    unsigned long r = 0;
    _BitScanReverse64(&r, v);
    return static_cast<unsigned>(r);
}
inline unsigned lowest_bit(uint64_t v) {
    unsigned long r = 0;
    _BitScanForward64(&r, v);
    return static_cast<unsigned>(r);
}
inline size_t popcount(uint64_t v) {
    return static_cast<size_t>(__popcnt64(v));
}
#else
inline unsigned highest_bit(uint64_t v) {
    return 63U - static_cast<unsigned>(__builtin_clzll(v));
}
inline unsigned lowest_bit(uint64_t v) {
    return static_cast<unsigned>(__builtin_ctzll(v));
}
inline size_t popcount(uint64_t v) {
    return static_cast<size_t>(__builtin_popcountll(v));
}
#endif
}  // namespace bitops

namespace oooq_fixpoint {

namespace {

inline uint64_t bit_of(unsigned i) {
    return 1ULL << (i & 63U);
}

inline unsigned highest_bit(uint64_t v) {
    return bitops::highest_bit(v);
}

}  // namespace

namespace {
// S1' review I-3: ancestor bitmap + G of the solver may not grow without bound (about 43 MB at N=15113, N^2 / 6 bytes); above this the full
// enumeration (equal by the Debug equality check) is used instead of risking bad_alloc.
constexpr size_t kSolverMemoryBudgetBytes = size_t{256} << 20;
size_t g_solver_budget_override = 0;  // test hook (Debug only writers); 0 = default
}  // namespace

size_t solver_matrix_bytes(size_t n) {
    const size_t words = n / 64 + 1;
    size_t g_words = 0;
    for (size_t m = 0; m < n; ++m) {
        g_words += (m + 63) / 64;
    }
    return (n * words + g_words) * sizeof(uint64_t);
}

bool solver_exceeds_budget(size_t n, size_t budget_bytes) {
    return solver_matrix_bytes(n) > budget_bytes;
}

size_t solver_budget_bytes() {
    return g_solver_budget_override != 0 ? g_solver_budget_override : kSolverMemoryBudgetBytes;
}

#ifndef NDEBUG
void set_solver_budget_for_test(size_t budget_bytes) {
    g_solver_budget_override = budget_bytes;
}
#endif

bool solve(const graph& g, const blocked_fn& blocked, solution& sol, solve_stats& st, std::string& why) {
    using clock = std::chrono::steady_clock;
    const size_t n = g.n;
    const size_t W = g.words;
    if (n < 2) {
        sol.n = n;
        sol.off.assign(n + 1, 0);
        sol.bits.clear();
        return true;
    }
    for (size_t i = 0; i < n; ++i) {
        for (unsigned d : g.deps[i]) {
            if (d >= i) {
                why = "dependency order is not topological";
                return false;
            }
        }
        for (unsigned u : g.closure_users[i]) {
            if (u <= i) {
                why = "closure user order is not topological";
                return false;
            }
        }
    }
    auto t0 = clock::now();
    auto us_since = [](clock::time_point a) {
        return static_cast<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - a).count());
    };

    // G: lower triangle, row m holds the bits of the nodes l < m
    sol.n = n;
    sol.off.assign(n + 1, 0);
    for (size_t m = 0; m < n; ++m) {
        sol.off[m + 1] = sol.off[m] + (m + 63) / 64;
    }
    sol.bits.assign(sol.off[n], 0);
    auto setp = [&](unsigned a, unsigned b) {
        if (a == b) {
            return;
        }
        const unsigned hi = std::max(a, b);
        const unsigned lo = std::min(a, b);
        sol.bits[sol.off[hi] + (lo >> 6)] |= bit_of(lo);
    };

    // ancestors: anc[u] bit a <=> a reaches u over the closure edges (transposed bitmap)
    std::vector<uint64_t> anc(n * W, 0);
    for (size_t p = 0; p < n; ++p) {
        const uint64_t* ap = &anc[p * W];
        for (unsigned u : g.closure_users[p]) {
            uint64_t* au = &anc[static_cast<size_t>(u) * W];
            for (size_t w = 0; w < W; ++w) {
                au[w] |= ap[w];
            }
            au[p >> 6] |= bit_of(static_cast<unsigned>(p));
        }
    }
    st.us_anc = us_since(t0);
    t0 = clock::now();

    // initial G: the pairs the loops of the pass call add_memory_dependency for
    // (a) main loop, not connected: pairs (a, b), 1 <= a < b, a does not reach b
    for (size_t b = 2; b < n; ++b) {
        uint64_t* row = &sol.bits[sol.off[b]];
        const uint64_t* ab = &anc[b * W];
        const size_t nw = (b + 63) / 64;
        for (size_t w = 0; w < nw; ++w) {
            uint64_t v = ~ab[w];
            if (w == 0) {
                v &= ~1ULL;  // a == 0 is not a loop index of the main loop
            }
            if (w + 1 == nw && (b & 63U) != 0) {
                v &= (1ULL << (b & 63U)) - 1;
            }
            row[w] |= v;
        }
    }
    // (a') main loop, connected (a reaches b): called when a user u != b of a is unrelated to b
    {
        std::vector<uint64_t> acc(W);
        for (size_t a = 1; a < n; ++a) {
            if (g.users[a].empty()) {
                continue;
            }
            const uint64_t* da = g.desc[a];
            const size_t w0 = a >> 6;
            std::fill(acc.begin() + static_cast<std::ptrdiff_t>(w0), acc.end(), 0ULL);
            for (unsigned u : g.users[a]) {
                const uint64_t* du = g.desc[u];
                const uint64_t* au = &anc[static_cast<size_t>(u) * W];
                for (size_t w = w0; w < W; ++w) {
                    uint64_t t = ~(du[w] | au[w]);
                    if (w == (u >> 6)) {
                        t &= ~bit_of(u);
                    }
                    acc[w] |= t;
                }
            }
            for (size_t w = w0; w < W; ++w) {
                uint64_t v = da[w] & acc[w];
                while (v != 0) {
                    const unsigned bit = highest_bit(v);
                    v &= ~(1ULL << bit);
                    setp(static_cast<unsigned>(a), static_cast<unsigned>(w * 64 + bit));
                }
            }
        }
    }
    // (b) suspect segment: for every node with several non-constant dependencies, a dependency that reaches a later one restricts the users of the later one
    for (size_t a = 0; a < n; ++a) {
        if (!g.suspect[a]) {
            continue;
        }
        std::vector<unsigned> d = g.deps[a];
        std::sort(d.begin(), d.end());
        for (size_t i = 0; i < d.size(); ++i) {
            for (size_t j = i + 1; j < d.size(); ++j) {
                if ((g.desc[d[i]][d[j] >> 6] & bit_of(d[j])) != 0) {
                    for (unsigned w : g.users[d[j]]) {
                        setp(d[i], w);
                    }
                }
            }
        }
    }
    st.us_init = us_since(t0);
    t0 = clock::now();

    // fixpoint over ordered pairs (design 30, appendix A P0-1). The expansion of (x, y) adds {x, s} for the children s of y; it only runs for the
    // direction (x, y) that is not blocked by P0. Children are smaller than y, so rows are visited from the largest node down and, inside a row, from
    // the largest partner down: every pair that is added lies behind the current position.
    std::vector<uint64_t> qmask(W, 0);  // y has an expansion for some x: can_be_optimized or a reused eltwise dependency
    std::vector<uint8_t> qy(n, 0);
    for (size_t y = 0; y < n; ++y) {
        const bool has_expansion = (g.cbo[y] != 0U) || g.reused[y] >= 0;
        qy[y] = static_cast<uint8_t>(has_expansion);
        if (has_expansion) {
            qmask[y >> 6] |= bit_of(static_cast<unsigned>(y));
        }
    }
    std::vector<std::vector<unsigned>> kdeps(n);  // sorted direct dependencies of the cbo + runtime skippable concats
    for (size_t x = 0; x < n; ++x) {
        if (g.concat_cbo_rs[x]) {
            kdeps[x] = g.deps[x];
            std::sort(kdeps[x].begin(), kdeps[x].end());
        }
    }
    auto cond1 = [&](unsigned x, unsigned y) {
        return ((g.cbo[y] == 0U) || (g.rs[y] == 0U)) && (((g.cbo[x] != 0U) && (g.rs[x] == 0U)) || (g.cbo[y] == 0U));
    };
    auto apply = [&](unsigned x, unsigned y) {
        const bool all = ((g.concat_cbo_rs[x] != 0U) && std::binary_search(kdeps[x].begin(), kdeps[x].end(), y)) || !cond1(x, y);
        const int32_t ru = g.reused[y];
        if (!all && ru < 0) {
            return;
        }
        if (blocked(x, y)) {
            return;
        }
        ++st.applied;
        if (all) {
            for (unsigned s : g.deps[y]) {
                setp(x, s);
            }
        }
        if (ru >= 0) {
            setp(x, static_cast<unsigned>(ru));
        }
    };
    std::vector<uint64_t> kbits;
    for (size_t mm = n - 1; mm >= 1; --mm) {
        const unsigned m = static_cast<unsigned>(mm);
        const size_t nw = (mm + 63) / 64;
        const bool qm = qy[m] != 0;
        const bool km = g.concat_cbo_rs[m] != 0;
        if (km) {
            kbits.assign(nw, 0);
            for (unsigned d : kdeps[m]) {
                kbits[d >> 6] |= bit_of(d);
            }
        }
        for (size_t w = nw; w-- > 0;) {
            uint64_t done = 0;
            const uint64_t imask = qm ? ~0ULL : (qmask[w] | (km ? kbits[w] : 0ULL));
            for (;;) {
                uint64_t cur = sol.bits[sol.off[mm] + w] & ~done & imask;
                if (cur == 0) {
                    break;
                }
                const unsigned bit = highest_bit(cur);
                done |= 1ULL << bit;
                const unsigned l = static_cast<unsigned>(w * 64 + bit);
                apply(m, l);            // (x = m, y = l): children of l join m
                if (qm) {
                    apply(l, m);        // (x = l, y = m): children of m join l
                }
            }
        }
    }
    st.us_prop = us_since(t0);
    return true;
}

}  // namespace oooq_fixpoint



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
        // same-class pairs keep the oooq entry. The pool refuses same-class pairs by class root only when the class root is itself a pool user
        // (make_output_request); for classes with a data/constant, persistent or shape_of root (all interval-ineligible) this oooq entry is the only
        // class-level protection, so it must stay (the S1' extraction and verify_fallback_boundary_superset enforce it).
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
            mempool[i] = static_cast<char>(nd.may_use_mempool());
            elig[i] = static_cast<char>(m_sg.interval_eligible(nd));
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
            const auto reused = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(nd);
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
        std::vector<unsigned> stamp(n, 0xFFFFFFFFU);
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
        m_mark.assign(n, 0xFFFFFFFFU);
        return true;
    }

    bool solve(program& p,
               const std::vector<program_node*>& order,
               const std::vector<const uint64_t*>& desc,
               size_t words,
               const std::vector<uint8_t>& suspect,
               oooq_prune_stats& st,
               std::string& why) override {
        (void)p;
#ifndef NDEBUG
        m_dbg_valid = false;
        if (g_filter_override != nullptr) {
            why = "filter override hook is set";
            return false;
        }
        if (oooq_force_full_path_for_test()) {
            why = "full path forced (test hook)";
            return false;
        }
#endif
        using clock = std::chrono::steady_clock;
        const size_t n = order.size();
        if (oooq_fixpoint::solver_exceeds_budget(n, oooq_fixpoint::solver_budget_bytes())) {
            // reported through oooq_prune_stats::why_not (census) and the verbose log; Release has no warning macro
            why = "solver memory budget exceeded: N=" + std::to_string(n) + " needs " + std::to_string(oooq_fixpoint::solver_matrix_bytes(n)) +
                  " bytes, budget " + std::to_string(oooq_fixpoint::solver_budget_bytes());
            return false;
        }
        std::unordered_map<const program_node*, unsigned> idx;
        idx.reserve(n * 2);
        for (size_t i = 0; i < n; ++i) {
            idx.emplace(order[i], static_cast<unsigned>(i));
        }
        oooq_fixpoint::graph g;
        g.n = n;
        g.words = words;
        g.desc = desc;
        g.suspect = suspect;
        g.cbo.assign(n, 0);
        g.rs.assign(n, 0);
        g.concat_cbo_rs.assign(n, 0);
        g.reused.assign(n, -1);
        g.deps.resize(n);
        g.users.resize(n);
        g.closure_users.resize(n);
        std::vector<uint8_t> mp(n), el(n);
        for (size_t i = 0; i < n; ++i) {
            const program_node& nd = *order[i];
            if (nd.is_type<lora>()) {
                why = "program contains lora (lossy memoization, design 29 lemma E)";
                return false;
            }
            g.cbo[i] = static_cast<uint8_t>(nd.can_be_optimized());
            g.rs[i] = static_cast<uint8_t>(nd.is_runtime_skippable());
            g.concat_cbo_rs[i] = static_cast<uint8_t>(nd.is_type<concatenation>() && (g.cbo[i] != 0U) && (g.rs[i] != 0U));
            for (const auto& d : nd.get_dependencies()) {
                if (d.first->is_type<data>()) {
                    continue;  // data nodes cannot use the pool: no pair with them is ever written
                }
                auto it = idx.find(d.first);
                if (it == idx.end()) {
                    why = "a dependency is outside the processing order";
                    return false;
                }
                g.deps[i].push_back(it->second);
            }
            for (const auto* u : nd.get_users()) {
                auto it = idx.find(u);
                if (it == idx.end()) {
                    why = "a user is outside the processing order";
                    return false;
                }
                g.users[i].push_back(it->second);
                if (!u->is_type<shape_of>()) {
                    g.closure_users[i].push_back(it->second);
                }
            }
            const auto r = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(nd);
            if (r != -1) {
                const auto& rd = nd.get_dependency(static_cast<size_t>(r));
                if (!rd.is_type<data>()) {
                    auto it = idx.find(&rd);
                    if (it == idx.end()) {
                        why = "the reused dependency is outside the processing order";
                        return false;
                    }
                    g.reused[i] = static_cast<int32_t>(it->second);
                }
            }
            mp[i] = static_cast<uint8_t>(nd.may_use_mempool());
            el[i] = static_cast<uint8_t>(m_sg.interval_eligible(nd));
        }
        // P0: the restrictions before this pass. Nothing is written until solve() has finished.
        auto blocked = [&](unsigned x, unsigned y) {
            return order[x]->has_memory_dependency(static_cast<uint32_t>(order[y]->get_unique_id()));
        };
        oooq_fixpoint::solution sol;
        oooq_fixpoint::solve_stats ss;
        if (!oooq_fixpoint::solve(g, blocked, sol, ss, why)) {
            return false;
        }
        st.solver_applied = ss.applied;
        st.us_anc = ss.us_anc;
        st.us_init = ss.us_init;
        st.us_prop = ss.us_prop;
        {
            size_t cnt = 0;
            for (uint64_t w : sol.bits) {
                cnt += bitops::popcount(w);
            }
            st.solver_g_pairs = cnt;
        }
#ifndef NDEBUG
        // ordered V (before any write): (x, y) with {x, y} in G that is not blocked
        m_dbg_n = n;
        m_dbg_words = words;
        m_dbg_idx = idx;
        m_dbg_mp = mp;
        m_dbg_v.assign(n * words, 0);
        for (size_t m = 1; m < n; ++m) {
            const uint64_t* row = sol.row(m);
            for (size_t w = 0; w < oooq_fixpoint::solution::row_words(m); ++w) {
                uint64_t v = row[w];
                while (v != 0) {
                    const unsigned bit = bitops::lowest_bit(v);
                    v &= v - 1;
                    const unsigned l = static_cast<unsigned>(w * 64 + bit);
                    if (!blocked(static_cast<unsigned>(m), l)) {
                        m_dbg_v[m * words + (l >> 6)] |= 1ULL << (l & 63U);
                    }
                    if (!blocked(l, static_cast<unsigned>(m))) {
                        m_dbg_v[static_cast<size_t>(l) * words + (m >> 6)] |= 1ULL << (m & 63U);
                    }
                }
            }
        }
        m_dbg_valid = true;
#endif
        // extraction: R_after = P0 + {(x, y) in V : both can use the pool and the unified leaf filter does not skip the pair}. A pair is not skipped when a
        // node is ineligible or both nodes share a storage class. Blocked pairs are already in P0 (re-inserting is a no-op), so G is enough here.
        const auto t0 = clock::now();
        size_t written = 0;
        auto write = [&](unsigned x, unsigned y) {
            if (mp[x] && mp[y]) {
                order[x]->add_memory_dependency(*order[y]);
                ++written;
            }
        };
        for (size_t i = 0; i < n; ++i) {
            if (!mp[i] || el[i]) {
                continue;
            }
            const unsigned iu = static_cast<unsigned>(i);
            const uint64_t* row = sol.row(i);
            for (size_t w = 0; w < oooq_fixpoint::solution::row_words(i); ++w) {
                uint64_t v = row[w];
                while (v != 0) {
                    const unsigned bit = bitops::lowest_bit(v);
                    v &= v - 1;
                    const unsigned j = static_cast<unsigned>(w * 64 + bit);
                    write(iu, j);
                    write(j, iu);
                }
            }
            for (size_t m = i + 1; m < n; ++m) {
                if ((sol.row(m)[i >> 6] >> (i & 63U)) & 1ULL) {
                    write(iu, static_cast<unsigned>(m));
                    write(static_cast<unsigned>(m), iu);
                }
            }
        }
        std::unordered_map<const storage_class*, std::vector<unsigned>> members;
        for (size_t i = 0; i < n; ++i) {
            if (mp[i] && el[i]) {
                for (const auto* k : m_sg.node_classes(*order[i])) {
                    auto& v = members[k];
                    if (v.empty() || v.back() != i) {
                        v.push_back(static_cast<unsigned>(i));
                    }
                }
            }
        }
        for (const auto& kv : members) {
            const auto& v = kv.second;
            for (size_t a = 0; a < v.size(); ++a) {
                for (size_t b = a + 1; b < v.size(); ++b) {
                    if (sol.has(v[a], v[b])) {
                        write(v[a], v[b]);
                        write(v[b], v[a]);
                    }
                }
            }
        }
        st.solver_written = written;
        st.us_extract = static_cast<int64_t>(std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - t0).count());
        return true;
    }

#ifndef NDEBUG
    void verify_recorded(const std::vector<std::pair<const program_node*, const program_node*>>& recorded) const override {
        if (!m_dbg_valid) {
            return;
        }
        const size_t n = m_dbg_n;
        const size_t words = m_dbg_words;
        std::vector<uint64_t> seen(n * words, 0);
        size_t distinct = 0;
        for (const auto& pr : recorded) {
            if (!(pr.first->may_use_mempool() && pr.second->may_use_mempool())) {
                continue;  // never written by add_memory_dependency; data nodes are not part of the solver graph
            }
            const auto ix = m_dbg_idx.find(pr.first);
            const auto iy = m_dbg_idx.find(pr.second);
            OPENVINO_ASSERT(ix != m_dbg_idx.end() && iy != m_dbg_idx.end(), "[dev3] fixpoint check: a recorded pool user is outside the solver graph");
            const unsigned x = ix->second;
            const unsigned y = iy->second;
            OPENVINO_ASSERT((m_dbg_v[static_cast<size_t>(x) * words + (y >> 6)] >> (y & 63U)) & 1ULL,
                            "[dev3] fixpoint check: the full enumeration calls add_memory_dependency(",
                            pr.first->id(),
                            ", ",
                            pr.second->id(),
                            ") but the fixpoint does not contain the pair");
            uint64_t& sw = seen[static_cast<size_t>(x) * words + (y >> 6)];
            if (((sw >> (y & 63U)) & 1ULL) == 0) {
                sw |= 1ULL << (y & 63U);
                ++distinct;
            }
        }
        size_t vcount = 0;
        for (size_t x = 0; x < n; ++x) {
            if (!m_dbg_mp[x]) {
                continue;
            }
            for (size_t y = 0; y < n; ++y) {
                if (m_dbg_mp[y] && ((m_dbg_v[x * words + (y >> 6)] >> (y & 63U)) & 1ULL)) {
                    ++vcount;
                }
            }
        }
        OPENVINO_ASSERT(distinct == vcount,
                        "[dev3] fixpoint check: the fixpoint has ",
                        vcount,
                        " pool pairs, the full enumeration called ",
                        distinct,
                        " distinct ones");
    }
#endif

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
#ifndef NDEBUG
    bool m_dbg_valid = false;
    size_t m_dbg_n = 0;
    size_t m_dbg_words = 0;
    std::unordered_map<const program_node*, unsigned> m_dbg_idx;
    std::vector<uint8_t> m_dbg_mp;
    std::vector<uint64_t> m_dbg_v;  // ordered V, n x words bits
#endif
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
        if (!x.may_use_mempool() || !y.may_use_mempool()) {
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
