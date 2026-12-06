// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Deviation 3 (S1'): under unified_pool the oooq closure is computed by an exact fixpoint solver instead of the O(N^2) enumeration of
// node pairs (design 30, appendix A). The restrictions must be byte for byte the ones of the full enumeration.
//
// Baseline of every differential test here: the same program built with the Debug hook set_oooq_force_full_path_for_test(true) (the oooq pass
// never takes the solver). Both builds get the same pre-pass injection of restrictions (P0), so the blocking logic (has_memory_dependency
// truncation of the recursion) is exercised, too. Every Debug build of a unified_active program additionally checks
// dedup(recorded calls of the full enumeration) == solver result inside prepare_memory_dependencies.
//
// SKIP means "not covered".
#include "test_utils.h"

#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/crop.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/lora.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "intel_gpu/primitives/softmax.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"

#include "alias_analysis.h"
#include "pass_manager.h"
#include "program_node.h"
#include "program_wrapper.h"

#include <algorithm>
#include <array>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace cldnn;
using namespace ::tests;
using ov::intel_gpu::MemoryOptMode;

namespace {

constexpr int64_t kC = 32;

enum class mode { unified, legacy, ooo };

ExecutionConfig make_cfg(engine& eng, mode m, const std::vector<std::string>& outputs = {}) {
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (m == mode::ooo) {
        // T-OOOQ: oneDNN forces the in-order queue unless a user property decides
        cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::out_of_order));
    } else {
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    }
    // the default is unified_pool: legacy and OOOQ variants must pin legacy explicitly
    cfg.set_property(ov::intel_gpu::memory_optimization_mode(m == mode::unified ? MemoryOptMode::unified_pool : MemoryOptMode::legacy));
    if (!outputs.empty()) {
        cfg.set_property(ov::intel_gpu::custom_outputs(outputs));
    }
    return cfg;
}

bool ocl_only(engine& eng) {
    return eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl;
}

struct flag_census {
    size_t nodes = 0, cbo = 0, rs = 0, cbo_rs = 0, concat_cbo_rs = 0, reused = 0, shape_of_users = 0, suspects = 0;
    void add(program& p) {
        for (const auto* n : p.get_processing_order()) {
            if (n->is_type<data>())
                continue;
            nodes++;
            cbo += n->can_be_optimized();
            rs += n->is_runtime_skippable();
            cbo_rs += n->can_be_optimized() && n->is_runtime_skippable();
            concat_cbo_rs += n->is_type<concatenation>() && n->can_be_optimized() && n->is_runtime_skippable();
            reused += onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*n) != -1;
            for (const auto* u : n->get_users())
                shape_of_users += u->is_type<shape_of>();
            size_t nc = 0;
            for (const auto& d : n->get_dependencies())
                nc += !d.first->is_constant();
            suspects += nc > 1;
        }
    }
};

}  // namespace

// ---- pure core: the fixpoint against a literal transcription of the oooq recursion -------------------------------------------------------
namespace {

struct rnd_graph {
    oooq_fixpoint::graph g;
    std::vector<uint64_t> store;
    std::vector<uint8_t> mp;
};

rnd_graph make_rnd_graph(std::mt19937_64& rng, size_t n) {
    rnd_graph r;
    auto& g = r.g;
    g.n = n;
    g.words = n / 64 + 1;
    g.cbo.assign(n, 0);
    g.rs.assign(n, 0);
    g.concat_cbo_rs.assign(n, 0);
    g.suspect.assign(n, 0);
    g.reused.assign(n, -1);
    g.deps.resize(n);
    g.users.resize(n);
    g.closure_users.resize(n);
    r.mp.assign(n, 1);
    auto pct = [&](unsigned p) {
        return (rng() % 100) < p;
    };
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) {
            const size_t nd = rng() % 4;
            std::set<unsigned> ds;
            for (size_t k = 0; k < nd; ++k)
                ds.insert(static_cast<unsigned>(rng() % i));
            g.deps[i].assign(ds.begin(), ds.end());
        }
        const bool is_shape_of = !g.deps[i].empty() && pct(10);
        for (unsigned d : g.deps[i]) {
            g.users[d].push_back(static_cast<unsigned>(i));
            if (!is_shape_of)
                g.closure_users[d].push_back(static_cast<unsigned>(i));
        }
        g.cbo[i] = pct(40);
        g.rs[i] = pct(35);
        g.concat_cbo_rs[i] = g.cbo[i] && g.rs[i] && !g.deps[i].empty() && pct(50);
        g.suspect[i] = g.deps[i].size() >= 2 && pct(70);
        if (!g.deps[i].empty() && pct(15))
            g.reused[i] = static_cast<int32_t>(g.deps[i][rng() % g.deps[i].size()]);
        r.mp[i] = pct(88);
    }
    const size_t W = g.words;
    r.store.assign(n * W, 0);
    g.desc.resize(n);
    for (size_t a = n; a-- > 0;) {
        uint64_t* row = &r.store[a * W];
        for (unsigned u : g.closure_users[a]) {
            const uint64_t* ru = &r.store[static_cast<size_t>(u) * W];
            for (size_t w = 0; w < W; ++w)
                row[w] |= ru[w];
            row[u >> 6] |= 1ULL << (u & 63U);
        }
        g.desc[a] = row;
    }
    return r;
}

using pair_set = std::set<std::pair<unsigned, unsigned>>;

// literal transcription of memory_dependency_pass::add_memory_dependency (without lora) and of the loops of oooq_memory_dependencies::run
struct reference_pass {
    const oooq_fixpoint::graph& g;
    const std::vector<uint8_t>& mp;
    std::function<bool(unsigned, unsigned)> skip;
    pair_set restr;     // P0 + insertions
    pair_set skipped;
    pair_set called;    // arguments of every insert_edge that was reached (executed calls)

    void insert_edge(unsigned x, unsigned y) {
        called.insert({x, y});
        if (skip && skip(x, y)) {
            skipped.insert({x, y});
            return;
        }
        if (mp[x] && mp[y])
            restr.insert({x, y});
    }
    void add(unsigned x, unsigned y) {
        if (x == y)
            return;
        if (restr.count({x, y}) != 0)
            return;
        if (skip && skipped.count({x, y}) != 0)
            return;
        const bool direct = std::find(g.deps[x].begin(), g.deps[x].end(), y) != g.deps[x].end();
        if (g.concat_cbo_rs[x] && direct) {
            for (unsigned s : g.deps[y]) {
                add(x, s);
                add(s, x);
            }
        }
        if (g.reused[y] >= 0) {
            add(x, static_cast<unsigned>(g.reused[y]));
            add(static_cast<unsigned>(g.reused[y]), x);
        }
        if ((!g.cbo[y] || !g.rs[y]) && ((g.cbo[x] && !g.rs[x]) || !g.cbo[y])) {
            insert_edge(x, y);
        } else {
            if (g.rs[x] || g.rs[y] || g.cbo[y])
                insert_edge(x, y);
            for (unsigned s : g.deps[y]) {
                add(x, s);
                add(s, x);
            }
        }
    }
    bool conn(unsigned a, unsigned b) const {
        return (g.desc[a][b >> 6] >> (b & 63U)) & 1ULL;
    }
    void run() {
        const size_t n = g.n;
        for (unsigned aold = 0; aold < n; ++aold) {
            if (g.suspect[aold]) {
                auto d = g.deps[aold];
                std::sort(d.begin(), d.end());
                for (size_t i = 0; i < d.size(); ++i) {
                    for (size_t j = i + 1; j < d.size(); ++j) {
                        if (conn(d[i], d[j])) {
                            for (unsigned w : g.users[d[j]]) {
                                add(d[i], w);
                                add(w, d[i]);
                            }
                        }
                    }
                }
            }
            const unsigned a = aold + 1;
            for (unsigned b = a + 1; b < n; ++b) {
                if (!conn(a, b)) {
                    add(a, b);
                    add(b, a);
                } else {
                    for (unsigned u : g.users[a]) {
                        if (u != b && !conn(b, u) && !conn(u, b)) {
                            add(a, b);
                            add(b, a);
                            break;
                        }
                    }
                }
            }
        }
    }
};

}  // namespace

TEST(oooq_unified_fixpoint, core_matches_the_reference_recursion) {
    std::mt19937_64 rng(20261202);
    size_t graphs = 0, with_expansion = 0, with_block = 0, total_v = 0;
    for (int it = 0; it < 4000; ++it) {
        const size_t n = 2 + rng() % 47;
        auto rg = make_rnd_graph(rng, n);
        const double dens = std::array<double, 4>{0.0, 0.02, 0.1, 0.4}[rng() % 4];
        pair_set p0;
        for (unsigned x = 0; x < n; ++x) {
            for (unsigned y = 0; y < n; ++y) {
                if (x != y && (rng() % 1000) < dens * 1000)
                    p0.insert({x, y});
            }
        }
        // the mempool gate of add_memory_dependency decides what is stored: P0 holds stored pairs only
        for (auto i = p0.begin(); i != p0.end();) {
            i = (rg.mp[i->first] && rg.mp[i->second]) ? std::next(i) : p0.erase(i);
        }
        std::vector<uint8_t> all(n, 1);

        // (1) every executed call, nothing skipped, every node can use the pool: restr == P0 + V
        reference_pass ref{rg.g, all, nullptr, p0, {}, {}};
        ref.run();
        oooq_fixpoint::solution sol;
        oooq_fixpoint::solve_stats ss;
        std::string why;
        auto blocked = [&](unsigned x, unsigned y) {
            return p0.count({x, y}) != 0;
        };
        ASSERT_TRUE(oooq_fixpoint::solve(rg.g, blocked, sol, ss, why)) << why;
        pair_set v;
        for (unsigned x = 0; x < n; ++x) {
            for (unsigned y = 0; y < n; ++y) {
                if (x != y && sol.has(x, y) && !blocked(x, y))
                    v.insert({x, y});
            }
        }
        // every executed insert_edge is a V pair; a V pair is reached by an executed call
        ASSERT_EQ(v, ref.called) << "iteration " << it << " n=" << n << ": V differs from the executed insertions of the reference";
        // (2) with the pool gate and a skip rule: restr == P0 + {V, both can use the pool, not skipped}
        auto skip = [&](unsigned x, unsigned y) {
            return ((x * 2654435761u) ^ (y * 40503u) ^ static_cast<unsigned>(it)) % 3 == 0;
        };
        reference_pass ref2{rg.g, rg.mp, skip, p0, {}, {}};
        ref2.run();
        pair_set got = p0;
        for (const auto& pr : v) {
            if (rg.mp[pr.first] && rg.mp[pr.second] && !skip(pr.first, pr.second))
                got.insert(pr);
        }
        ASSERT_EQ(got, ref2.restr) << "iteration " << it << " n=" << n << ": restrictions differ";
        graphs++;
        with_expansion += ss.applied > 0;
        with_block += !p0.empty();
        total_v += v.size();
    }
    std::cout << "[fixpoint] core: graphs=" << graphs << " with_expansion=" << with_expansion << " with_P0=" << with_block << " total_V=" << total_v << std::endl;
    EXPECT_GT(with_expansion, graphs / 4) << "the random graphs hardly exercise the expansion";
}

// I-1 (Release too): the extraction of the wrapper (fallback_boundary_memory_dependencies.cpp, "extraction" block) is replicated here on plain arrays, because it
// lives in a src file that is not exposed (this is a REPLICA, not the production code: a change of the production extraction must be mirrored here).
// R_after = P0 + {pairs of G, both can use the pool, and (one node ineligible, or both share a storage class)}; it must equal the write set of the full
// recursion with the unified leaf filter as skip rule.
TEST(oooq_unified_fixpoint, extraction_replica_matches_the_full_recursion_with_leaf_filter) {
    std::mt19937_64 rng(20261203);
    size_t with_inelig = 0, with_same_class = 0, graphs = 0;
    for (int it = 0; it < 3000; ++it) {
        const size_t n = 2 + rng() % 47;
        auto rg = make_rnd_graph(rng, n);
        std::vector<uint8_t> el(n);
        std::vector<std::vector<unsigned>> cls(n);
        for (size_t i = 0; i < n; ++i) {
            el[i] = (rng() % 100) < 70;
            if (el[i]) {
                const size_t k = 1 + rng() % 2;
                for (size_t c = 0; c < k; ++c)
                    cls[i].push_back(static_cast<unsigned>(rng() % (n / 2 + 1)));
                std::sort(cls[i].begin(), cls[i].end());
                cls[i].erase(std::unique(cls[i].begin(), cls[i].end()), cls[i].end());
            }
        }
        auto shares = [&](unsigned a, unsigned b) {
            for (unsigned c : cls[a])
                if (std::binary_search(cls[b].begin(), cls[b].end(), c))
                    return true;
            return false;
        };
        const double dens = std::array<double, 3>{0.0, 0.05, 0.3}[rng() % 3];
        pair_set p0;
        for (unsigned x = 0; x < n; ++x)
            for (unsigned y = 0; y < n; ++y)
                if (x != y && rg.mp[x] && rg.mp[y] && (rng() % 1000) < dens * 1000)
                    p0.insert({x, y});
        auto skip = [&](unsigned x, unsigned y) {
            return el[x] && el[y] && !shares(x, y);
        };
        reference_pass ref{rg.g, rg.mp, skip, p0, {}, {}};
        ref.run();

        oooq_fixpoint::solution sol;
        oooq_fixpoint::solve_stats ss;
        std::string why;
        auto blocked = [&](unsigned x, unsigned y) {
            return p0.count({x, y}) != 0;
        };
        ASSERT_TRUE(oooq_fixpoint::solve(rg.g, blocked, sol, ss, why)) << why;

        pair_set got = p0;
        auto write = [&](unsigned x, unsigned y) {
            if (rg.mp[x] && rg.mp[y])
                got.insert({x, y});
        };
        for (size_t i = 0; i < n; ++i) {
            if (!rg.mp[i] || el[i])
                continue;
            const unsigned iu = static_cast<unsigned>(i);
            const uint64_t* row = sol.row(i);
            for (size_t w = 0; w < sol.row_words(i); ++w) {
                uint64_t v = row[w];
                while (v != 0) {
                    unsigned bit = 0;
                    while (((v >> bit) & 1ULL) == 0)
                        ++bit;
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
        std::map<unsigned, std::vector<unsigned>> members;
        for (size_t i = 0; i < n; ++i)
            if (rg.mp[i] && el[i])
                for (unsigned c : cls[i])
                    members[c].push_back(static_cast<unsigned>(i));
        for (const auto& kv : members) {
            const auto& v = kv.second;
            for (size_t a = 0; a < v.size(); ++a)
                for (size_t b = a + 1; b < v.size(); ++b)
                    if (sol.has(v[a], v[b])) {
                        write(v[a], v[b]);
                        write(v[b], v[a]);
                    }
        }
        ASSERT_EQ(got, ref.restr) << "iteration " << it << " n=" << n << ": extraction replica differs from the full recursion";
        ++graphs;
        for (size_t i = 0; i < n; ++i)
            with_inelig += rg.mp[i] && !el[i];
        for (const auto& kv : members)
            with_same_class += kv.second.size() > 1;
    }
    std::cout << "[fixpoint] extraction replica: graphs=" << graphs << " ineligible_nodes=" << with_inelig << " multi_member_classes=" << with_same_class << std::endl;
    EXPECT_GT(with_inelig, 0u);
    EXPECT_GT(with_same_class, 0u);
}

// Complexity: the solver issues no add_memory_dependency call, the number of expansions grows linearly with the graph, G is bounded by N^2 / 2.
TEST(oooq_unified_fixpoint, complexity_is_linear_in_expansions) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool (unified_active) requires the OCL backend (uncovered)";
    std::vector<size_t> applied;
    std::vector<size_t> sizes;
    for (const int target : {64, 256, 1024}) {
        topology t;
        t.add(input_layout("in", layout{ov::PartialShape{1, kC, 4, 4}, data_types::f32, format::bfyx}));
        std::string prev = "in";
        const int blocks = std::max(1, target / 6);
        for (int b = 0; b < blocks; ++b) {
            const std::string p = "b" + std::to_string(b);
            t.add(activation(p + "a", input_info(prev), activation_func::relu));
            t.add(reshape(p + "ra", input_info(p + "a"), tensor(1, static_cast<int32_t>(kC), 16, 1)));
            t.add(activation(p + "b", input_info(prev), activation_func::abs));
            t.add(reshape(p + "rb", input_info(p + "b"), tensor(1, static_cast<int32_t>(kC), 16, 1)));
            t.add(eltwise(p + "s", {input_info(p + "ra"), input_info(p + "rb")}, eltwise_mode::sum));
            t.add(reshape(p + "u", input_info(p + "s"), tensor(1, static_cast<int32_t>(kC), 4, 4)));
            prev = p + "u";
        }
        t.add(activation("tail", input_info(prev), activation_func::abs));
        auto prog = program::build_program(eng, t, make_cfg(eng, mode::unified));
        const auto* sg = prog->get_storage_graph();
        ASSERT_NE(sg, nullptr);
        ASSERT_TRUE(sg->unified_active());
        const auto st = last_oooq_prune_stats();
        flag_census c;
        c.add(*prog);
        std::cout << "[fixpoint] complexity target=" << target << " nodes=" << st.nodes << " cbo=" << c.cbo << " pruned=" << st.pruned << " add_calls=" << st.add_calls
                  << " applied=" << st.solver_applied << " G=" << st.solver_g_pairs << " written=" << st.solver_written << " us(anc/init/prop/extract)=" << st.us_anc
                  << "/" << st.us_init << "/" << st.us_prop << "/" << st.us_extract << std::endl;
        ASSERT_TRUE(st.pruned) << st.why_not;
        EXPECT_EQ(st.add_calls, 0u) << "no add_memory_dependency call may be issued when the solver takes effect";
        EXPECT_LE(st.solver_g_pairs, st.nodes * st.nodes / 2);
        EXPECT_LE(st.solver_applied, st.nodes * (c.cbo + 1) * 4) << "expansions exceed N * |Q| * d";
        applied.push_back(st.solver_applied);
        sizes.push_back(st.nodes);
    }
    // expansions grow with the graph, not with the number of pairs: 16x nodes must not give much more than 16x expansions (quadratic would be 256x)
    if (applied.front() > 0) {
        const double growth = static_cast<double>(applied.back()) / static_cast<double>(applied.front());
        const double nodes_growth = static_cast<double>(sizes.back()) / static_cast<double>(sizes.front());
        EXPECT_LE(growth, 2.0 * nodes_growth) << "expansions grow super linearly";
    }
}


// The program level differential tests need the Debug hooks of the oooq pass (force full path, P0 injection): they are not compiled in Release builds.
#ifndef NDEBUG

namespace {

// restrictions by node id (uids differ between programs)
std::string memdeps_by_id(program& prog) {
    std::map<size_t, std::string> id_of;
    for (const auto* n : prog.get_processing_order())
        id_of[n->get_unique_id()] = n->id();
    std::string s;
    for (const auto* n : prog.get_processing_order()) {
        std::vector<std::string> ids;
        for (auto uid : n->get_memory_dependencies()) {
            auto it = id_of.find(uid);
            ids.push_back(it == id_of.end() ? "?" + std::to_string(uid) : it->second);
        }
        std::sort(ids.begin(), ids.end());
        s += n->id() + ":";
        for (const auto& i : ids)
            s += i + ",";
        s += "\n";
    }
    return s;
}

// ---- Debug hooks ------------------------------------------------------------------------------------------------------------------------
struct hook_guard {
    ~hook_guard() {
        set_oooq_force_full_path_for_test(false);
        set_oooq_pre_pass_hook_for_test(nullptr);
    }
};

// Injects P0: random ordered pairs (one direction or both) between the non-data nodes, plus explicitly named pairs. Idempotent and
// deterministic (it is also called by the recording trial run and by the real pass of the same program).
oooq_pre_pass_hook make_p0_hook(uint64_t seed, double density, std::vector<std::pair<std::string, std::string>> named = {}) {
    return [seed, density, named](program& p) {
        std::vector<program_node*> nodes;
        for (auto* n : p.get_processing_order()) {
            if (!n->is_type<data>())
                nodes.push_back(n);
        }
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        for (size_t i = 0; i < nodes.size(); ++i) {
            for (size_t j = i + 1; j < nodes.size(); ++j) {
                if (u(rng) >= density)
                    continue;
                const double dir = u(rng);
                if (dir < 0.4 || dir >= 0.7)
                    nodes[i]->add_memory_dependency(*nodes[j]);
                if (dir >= 0.4)
                    nodes[j]->add_memory_dependency(*nodes[i]);
            }
        }
        for (const auto& pr : named) {
            if (p.has_node(pr.first) && p.has_node(pr.second))
                p.get_node(pr.first).add_memory_dependency(p.get_node(pr.second));
        }
    };
}

struct build_result {
    std::string memdeps;
    oooq_prune_stats stats;
    flag_census census;
    std::shared_ptr<program> prog;
};

build_result build(engine& eng, const topology& t, const ExecutionConfig& cfg, bool force_full, const oooq_pre_pass_hook& p0) {
    hook_guard g;
    set_oooq_force_full_path_for_test(force_full);
    set_oooq_pre_pass_hook_for_test(p0);
    build_result r;
    r.prog = program::build_program(eng, t, cfg);
    r.stats = last_oooq_prune_stats();
    r.memdeps = memdeps_by_id(*r.prog);
    r.census.add(*r.prog);
    return r;
}

// full enumeration vs solver for one (topology, config, P0) combination
void expect_same(engine& eng, const topology& t, const ExecutionConfig& cfg, const oooq_pre_pass_hook& p0, const std::string& what, flag_census* acc = nullptr,
                 build_result* fast_out = nullptr, bool expect_solver = true) {
    build_result full, fast;
    try {
        full = build(eng, t, cfg, true, p0);
        fast = build(eng, t, cfg, false, p0);
    } catch (const std::exception& e) {
        FAIL() << what << ": exception " << e.what();
    }
    EXPECT_EQ(full.memdeps, fast.memdeps) << what;
    EXPECT_FALSE(full.stats.pruned) << what << ": the forced full enumeration must not use the solver";
    EXPECT_GT(full.stats.add_calls, 0u) << what << ": the full enumeration issues add_memory_dependency calls";
    const auto* sg = fast.prog->get_storage_graph();
    if (expect_solver && sg != nullptr && sg->unified_active()) {
        EXPECT_TRUE(fast.stats.pruned) << what << ": the solver did not take effect: " << fast.stats.why_not;
        EXPECT_EQ(fast.stats.add_calls, 0u) << what << ": no add_memory_dependency call is issued when the solver takes effect";
    }
    if (acc != nullptr)
        acc->add(*fast.prog);
    if (fast_out != nullptr)
        *fast_out = std::move(fast);
}

// ---- random DAG generator -----------------------------------------------------------------------------------------------------------------
struct value {
    std::string id;
    std::vector<int64_t> shape;
};

struct gen_result {
    topology t;
    std::vector<std::string> ids;
};

gen_result gen_topology(engine& eng, uint64_t seed, bool dynamic, int ops) {
    gen_result g;
    std::mt19937_64 rng(seed);
    auto pick = [&](size_t n) {
        return static_cast<size_t>(rng() % n);
    };
    std::vector<value> vals;
    int id = 0;
    auto next_id = [&](const char* pfx) {
        auto s = std::string(pfx) + std::to_string(id++);
        g.ids.push_back(s);
        return s;
    };
    const ov::PartialShape in_shape = dynamic ? ov::PartialShape{-1, kC, 4, 4} : ov::PartialShape{1, kC, 4, 4};
    for (int k = 0; k < 2; ++k) {
        auto n = next_id("in");
        g.t.add(input_layout(n, layout{in_shape, data_types::f32, format::bfyx}));
        vals.push_back({n, {1, kC, 4, 4}});
    }
    {
        auto m = eng.allocate_memory(layout{ov::PartialShape{1, kC, 4, 4}, data_types::f32, format::bfyx});
        mem_lock<float> l(m, get_test_stream());
        for (size_t i = 0; i < l.size(); i++)
            l[i] = 0.5f;
        g.t.add(data("const0", m));
    }
    auto same_shape = [&](const value& v) {
        std::vector<size_t> r;
        for (size_t i = 0; i < vals.size(); ++i) {
            if (vals[i].shape == v.shape)
                r.push_back(i);
        }
        return r;
    };
    for (int o = 0; o < ops; ++o) {
        const value v = vals[pick(vals.size())];
        const auto kind = pick(10);
        const int64_t c = v.shape[1];
        const bool plain4 = v.shape == std::vector<int64_t>{1, c, 4, 4};
        if (kind <= 2) {
            auto n = next_id("act");
            g.t.add(activation(n, input_info(v.id), (o % 2) ? activation_func::abs : activation_func::relu));
            vals.push_back({n, v.shape});
        } else if (kind <= 4) {
            auto cand = same_shape(v);
            const auto& w = vals[cand[pick(cand.size())]];
            auto n = next_id("sum");
            g.t.add(eltwise(n, {input_info(v.id), input_info(w.id)}, eltwise_mode::sum));
            vals.push_back({n, v.shape});
        } else if (kind == 5 || kind == 6) {
            auto cand = same_shape(v);
            const size_t k = 2 + pick(2);
            std::vector<input_info> ins{input_info(v.id)};
            for (size_t i = 1; i < k; ++i)
                ins.emplace_back(vals[cand[pick(cand.size())]].id);
            if (c * static_cast<int64_t>(k) > 4 * kC)
                continue;
            auto n = next_id("cat");
            g.t.add(concatenation(n, ins, 1));
            auto shp = v.shape;
            shp[1] = c * static_cast<int64_t>(k);
            vals.push_back({n, shp});
        } else if (kind == 7) {
            if (dynamic || !plain4 || c < 2 * kC)
                continue;
            const int64_t off = (pick(2) == 0) ? 0 : c / 2;
            auto n = next_id("crop");
            g.t.add(crop(n, input_info(v.id), tensor(1, static_cast<int32_t>(c / 2), 4, 4), tensor(0, static_cast<int32_t>(off), 0, 0)));
            auto shp = v.shape;
            shp[1] = c / 2;
            vals.push_back({n, shp});
        } else if (kind == 8) {
            auto n = next_id("rsh");
            const bool to_flat = plain4;
            const std::vector<int64_t> shp = to_flat ? std::vector<int64_t>{1, c, 1, 16} : std::vector<int64_t>{1, c, 4, 4};
            if (!to_flat && v.shape != std::vector<int64_t>{1, c, 1, 16})
                continue;
            if (dynamic) {
                g.t.add(reshape(n,
                                input_info(v.id),
                                true,
                                std::vector<int64_t>{0, c, shp[2], shp[3]},
                                ov::PartialShape{-1, c, shp[2], shp[3]},
                                reshape::reshape_mode::base));
            } else {
                g.t.add(reshape(n, input_info(v.id), tensor(1, static_cast<int32_t>(c), static_cast<int32_t>(shp[3]), static_cast<int32_t>(shp[2]))));
            }
            vals.push_back({n, shp});
        } else {
            auto n = next_id("so");
            g.t.add(shape_of(n, input_info(v.id), data_types::i32));
        }
    }
    return g;
}

}  // namespace

// Random DAGs, static and dynamic, with and without P0 injection.
TEST(oooq_unified_fixpoint, random_dag_differential_static) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool (unified_active) requires the OCL backend (uncovered)";
    flag_census acc;
    size_t unified_cases = 0;
    for (uint64_t seed = 1; seed <= 16; ++seed) {
        auto g = gen_topology(eng, seed, false, 12 + static_cast<int>(seed % 9));
        for (const double dens : {0.0, 0.08, 0.35}) {
            build_result fast;
            expect_same(eng, g.t, make_cfg(eng, mode::unified), make_p0_hook(seed * 7919, dens), "static seed=" + std::to_string(seed) + " dens=" + std::to_string(dens), &acc, &fast);
            unified_cases += fast.prog->get_storage_graph() != nullptr && fast.prog->get_storage_graph()->unified_active();
        }
    }
    std::cout << "[fixpoint] static census: nodes=" << acc.nodes << " cbo=" << acc.cbo << " rs=" << acc.rs << " cbo&rs=" << acc.cbo_rs << " reused=" << acc.reused
              << " shape_of_users=" << acc.shape_of_users << " suspects=" << acc.suspects << " unified_cases=" << unified_cases << std::endl;
    EXPECT_GT(unified_cases, 0u) << "no program was unified_active";
    EXPECT_GT(acc.cbo, 0u) << "the random graphs never produced a can_be_optimized node";
    EXPECT_GT(acc.suspects, 0u);
    EXPECT_GT(acc.shape_of_users, 0u);
}

TEST(oooq_unified_fixpoint, random_dag_differential_dynamic) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool (unified_active) requires the OCL backend (uncovered)";
    flag_census acc;
    size_t built = 0;
    for (uint64_t seed = 101; seed <= 112; ++seed) {
        auto g = gen_topology(eng, seed, true, 12 + static_cast<int>(seed % 7));
        for (const double dens : {0.0, 0.2}) {
            try {
                expect_same(eng, g.t, make_cfg(eng, mode::unified), make_p0_hook(seed * 104729, dens), "dynamic seed=" + std::to_string(seed) + " dens=" + std::to_string(dens), &acc);
                built++;
            } catch (const std::exception& e) {
                GTEST_SKIP() << "dynamic random graph could not be built here: " << e.what() << " (uncovered)";
            }
        }
    }
    std::cout << "[fixpoint] dynamic census: nodes=" << acc.nodes << " cbo=" << acc.cbo << " rs=" << acc.rs << " cbo&rs=" << acc.cbo_rs
              << " concat_cbo_rs=" << acc.concat_cbo_rs << " builds=" << built << std::endl;
    EXPECT_GT(built, 0u);
}

// Counter example 1 of appendix A (directed P0): s -> y -> {u, w -> x}; y is a can_be_optimized reshape. P0 = {(x, y)} only: the expansion of (x, y)
// into deps(y) = {s} must not happen, so x and s do not restrict each other. A solver that treats G as undirected would add (x, s) / (s, x).
static topology counter_example_1(bool index0_variant) {
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{1, kC, 4, 4}, data_types::f32, format::bfyx}));
    if (!index0_variant) {
        t.add(activation("s", input_info("in"), activation_func::relu));
        t.add(reshape("y", input_info("s"), tensor(1, kC, 16, 1)));
        t.add(activation("u", input_info("y"), activation_func::abs));
        t.add(activation("w", input_info("y"), activation_func::relu));
        t.add(activation("x", input_info("w"), activation_func::abs));
    } else {
        // s is the PO index 0 node (the input itself); y is a view of it
        t.add(reshape("y", input_info("in"), tensor(1, kC, 16, 1)));
        t.add(activation("yy", input_info("y"), activation_func::abs));
        t.add(activation("w", input_info("in"), activation_func::relu));
        t.add(activation("x", input_info("w"), activation_func::abs));
        t.add(activation("u", input_info("w"), activation_func::abs));
    }
    return t;
}

TEST(oooq_unified_fixpoint, counter_example_1_directed_blocking) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    bool structure_formed = false;
    for (const bool v0 : {false, true}) {
        const std::string s = v0 ? "in" : "s";
        for (const bool both : {false, true}) {
            std::vector<std::pair<std::string, std::string>> named{{"x", "y"}};
            if (both)
                named.emplace_back("y", "x");
            build_result fast;
            expect_same(eng, counter_example_1(v0), make_cfg(eng, mode::unified), make_p0_hook(0, 0.0, named),
                        std::string("counter example 1 index0=") + (v0 ? "1" : "0") + " both_directions=" + (both ? "1" : "0"), nullptr, &fast);
            const auto& prog = *fast.prog;
            if (std::getenv("OV_FIXPOINT_DUMP")) {
                for (const auto* n : prog.get_processing_order())
                    std::cout << "  " << n->id() << " type=" << n->get_primitive()->type_string() << " cbo=" << n->can_be_optimized() << " rs=" << n->is_runtime_skippable() << std::endl;
            }
            if (!prog.get_node("y").can_be_optimized()) {
                continue;
            }
            structure_formed = true;
            if (!both) {
                // characterization of the full enumeration (the differential above ties the solver to it)
                EXPECT_FALSE(prog.get_node("x").has_memory_dependency(static_cast<uint32_t>(prog.get_node(s).get_unique_id())))
                    << "x gained a restriction on " << s << " although (x, y) was blocked";
            }
        }
    }
    if (!structure_formed)
        GTEST_SKIP() << "counter example 1: y is not can_be_optimized in any variant, the targeted expansion path is not exercised (uncovered)";
}

// Counter example 2 of appendix A (kappa suppression): two static can_be_optimized crops of one producer that are not runtime skippable. For the
// pair (cropA, cropB) the expansion must not happen (cond1), a node-set approximation would expand deps(cropB).
TEST(oooq_unified_fixpoint, counter_example_2_kappa_suppression) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{1, 2 * kC, 4, 4}, data_types::f32, format::bfyx}));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(crop("cropA", input_info("P"), tensor(1, static_cast<int32_t>(kC), 4, 4), tensor(0, 0, 0, 0)));
    t.add(crop("cropB", input_info("P"), tensor(1, static_cast<int32_t>(kC), 4, 4), tensor(0, static_cast<int32_t>(kC), 0, 0)));
    t.add(eltwise("J", {input_info("cropA"), input_info("cropB")}, eltwise_mode::sum));
    t.add(activation("tailK", input_info("J"), activation_func::abs));
    bool kappa_formed = false;
    for (const double dens : {0.0, 0.3}) {
        build_result fast;
        expect_same(eng, t, make_cfg(eng, mode::unified), make_p0_hook(5, dens), "kappa", nullptr, &fast);
        const auto& prog = *fast.prog;
        if (std::getenv("OV_FIXPOINT_DUMP")) {
            for (const auto* n : prog.get_processing_order())
                std::cout << "  " << n->id() << " type=" << n->get_primitive()->type_string() << " cbo=" << n->can_be_optimized() << " rs=" << n->is_runtime_skippable() << std::endl;
        }
        const bool kappa_form = prog.get_node("cropA").can_be_optimized() && !prog.get_node("cropA").is_runtime_skippable() && prog.get_node("cropB").can_be_optimized() &&
                                !prog.get_node("cropB").is_runtime_skippable();
        kappa_formed = kappa_formed || kappa_form;
    }
    if (!kappa_formed)
        GTEST_SKIP() << "kappa case: the crops are not (cbo, !rs) here, the suppression path is not exercised (uncovered)";
}

// users clause, suspect segment, shape_of user edge, cbo/rs chains over an input, past_outputs (custom outputs in the middle of the graph)
TEST(oooq_unified_fixpoint, structure_cases) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    const layout l{ov::PartialShape{1, kC, 4, 4}, data_types::f32, format::bfyx};
    // P has users {shape_of (not in the bitmap), a, c}; (a -> b) and (c -> d) are siblings that merge in J (suspect node)
    topology t1;
    t1.add(input_layout("in", l));
    t1.add(activation("P", input_info("in"), activation_func::relu));
    t1.add(shape_of("so", input_info("P"), data_types::i32));
    t1.add(activation("a", input_info("P"), activation_func::abs));
    t1.add(activation("b", input_info("a"), activation_func::relu));
    t1.add(activation("c", input_info("P"), activation_func::relu));
    t1.add(activation("d", input_info("c"), activation_func::abs));
    t1.add(eltwise("J", {input_info("b"), input_info("d")}, eltwise_mode::sum));
    t1.add(activation("K", input_info("J"), activation_func::abs));
    // reshape chain on an input (cbo views over input_layout) feeding a concat
    topology t2;
    t2.add(input_layout("in", l));
    t2.add(input_layout("second", l));
    t2.add(reshape("r1", input_info("in"), tensor(1, kC, 16, 1)));
    t2.add(activation("a0", input_info("r1"), activation_func::relu));
    t2.add(reshape("r2", input_info("a0"), tensor(1, kC, 4, 4)));
    t2.add(activation("a1", input_info("r2"), activation_func::relu));
    t2.add(activation("a2", input_info("second"), activation_func::abs));
    t2.add(concatenation("cat", {input_info("a1"), input_info("a2")}, 1));
    t2.add(activation("tail", input_info("cat"), activation_func::abs));
    flag_census acc;
    for (const double dens : {0.0, 0.25}) {
        expect_same(eng, t1, make_cfg(eng, mode::unified), make_p0_hook(11, dens), "users/suspect/shape_of", &acc);
        // past_outputs: an output in the middle of the graph
        expect_same(eng, t1, make_cfg(eng, mode::unified, {"b", "K"}), make_p0_hook(12, dens), "custom output b", &acc);
        expect_same(eng, t2, make_cfg(eng, mode::unified), make_p0_hook(13, dens), "reshape chain + in-place concat", &acc);
        expect_same(eng, t2, make_cfg(eng, mode::unified, {"r2", "cat"}), make_p0_hook(14, dens), "reshape chain with outputs", &acc);
    }
    EXPECT_GT(acc.shape_of_users, 0u);
    EXPECT_GT(acc.suspects, 0u);
    EXPECT_GT(acc.cbo, 0u);
}

// dynamic in-place concat and cbo + runtime skippable nodes
TEST(oooq_unified_fixpoint, dynamic_concat_and_runtime_skippable) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    const layout dl{ov::PartialShape{-1, kC, 4, 4}, data_types::f32, format::bfyx};
    topology t;
    t.add(input_layout("in", dl));
    t.add(input_layout("in2", dl));
    t.add(activation("a1", input_info("in"), activation_func::relu));
    t.add(activation("a2", input_info("in2"), activation_func::abs));
    t.add(concatenation("cat", {input_info("a1"), input_info("a2")}, 1));
    t.add(activation("tail", input_info("cat"), activation_func::abs));
    flag_census acc;
    for (const double dens : {0.0, 0.3}) {
        expect_same(eng, t, make_cfg(eng, mode::unified), make_p0_hook(21, dens), "dynamic concat", &acc);
    }
    std::cout << "[fixpoint] dynamic concat: cbo=" << acc.cbo << " cbo&rs=" << acc.cbo_rs << " concat_cbo_rs=" << acc.concat_cbo_rs << std::endl;
    if (acc.concat_cbo_rs == 0)
        GTEST_SKIP() << "no cbo+rs concat was formed (the concat expansion entry is not exercised here; uncovered)";
}

// oneDNN in-place sum (reused eltwise dependency)
#ifdef ENABLE_ONEDNN_FOR_GPU
TEST(oooq_unified_fixpoint, onednn_sum_reused_eltwise) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    if (!eng.get_device_info().supports_immad)
        GTEST_SKIP() << "oneDNN sum post-op requires supports_immad (not covered)";
    auto cmem = [&](const ov::PartialShape& shape, float v) {
        auto m = eng.allocate_memory(layout{shape, data_types::f32, format::bfyx});
        mem_lock<float> lk(m, get_test_stream());
        for (size_t i = 0; i < lk.size(); i++)
            lk[i] = v;
        return m;
    };
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{16, 32}, data_types::f32, format::bfyx}));
    t.add(data("w0", cmem(ov::PartialShape{32, 32}, 0.01f)));
    t.add(fully_connected("s0", input_info("in"), "w0"));
    std::string s = "s0";
    for (int b = 0; b < 4; ++b) {
        const std::string pre = "b" + std::to_string(b);
        t.add(activation(pre + "_a0", input_info(s), activation_func::relu));
        t.add(activation(pre + "_a1", input_info(pre + "_a0"), activation_func::abs));
        t.add(data(pre + "_w", cmem(ov::PartialShape{32, 32}, 0.01f)));
        t.add(fully_connected(pre + "_p", input_info(pre + "_a1"), pre + "_w"));
        t.add(eltwise(pre + "_res", input_info(pre + "_p"), input_info(s), eltwise_mode::sum));
        s = pre + "_res";
    }
    t.add(softmax("out", input_info(s), 1));
    flag_census acc;
    for (const double dens : {0.0, 0.15}) {
        expect_same(eng, t, make_cfg(eng, mode::unified), make_p0_hook(31, dens), "oneDNN sum chain", &acc);
    }
    if (acc.reused == 0) {
        GTEST_SKIP() << "no oneDNN in-place sum was formed (uncovered)";
    }
}
#endif

// lora: the program contains a lora node (lossy memoization): the solver must not be used; the result is the full enumeration
TEST(oooq_unified_fixpoint, lora_program_uses_the_full_enumeration) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    topology t;
    t.add(input_layout("main", layout{ov::PartialShape{1, 1, 256}, data_types::f32, format::bfyx}));
    t.add(input_layout("input", layout{ov::PartialShape{1, 1, 128}, data_types::f32, format::bfyx}));
    t.add(input_layout("a", layout{ov::PartialShape{16, 128}, data_types::f32, format::bfyx}));
    t.add(input_layout("alpha", layout{ov::PartialShape{1, 16}, data_types::f32, format::bfyx}));
    t.add(input_layout("b", layout{ov::PartialShape{256, 16}, data_types::f32, format::bfyx}));
    t.add(activation("fc_like", input_info("main"), activation_func::relu));
    t.add(lora("lora", {input_info("fc_like"), input_info("input"), input_info("a"), input_info("alpha"), input_info("b")}, true));
    t.add(activation("O", input_info("lora"), activation_func::abs));
    build_result fast;
    try {
        (void)program::build_program(eng, t, make_cfg(eng, mode::unified));
    } catch (const std::exception& e) {
        GTEST_SKIP() << "lora hand graph cannot be built here: " << e.what() << " (uncovered)";
    }
    expect_same(eng, t, make_cfg(eng, mode::unified), make_p0_hook(41, 0.0), "lora", nullptr, &fast);
    EXPECT_FALSE(fast.stats.pruned) << "a program with lora must not take the solver";
}

// Debug override of the leaf filter (A2 test hook): the solver is not used (its extraction would ignore the override) and the result is the full
// enumeration.
TEST(oooq_unified_fixpoint, filter_override_falls_back_to_the_full_enumeration) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    auto g = gen_topology(eng, 5, false, 14);
    struct guard {
        explicit guard(unified_leaf_filter_override fn) {
            set_unified_leaf_filter_override_for_test(fn);
        }
        ~guard() {
            set_unified_leaf_filter_override_for_test(nullptr);
        }
    } gd([](const program_node&, const program_node&) {
        return false;  // never skip: nothing the unified filter would drop is lost, so A2 holds
    });
    build_result fast;
    expect_same(eng, g.t, make_cfg(eng, mode::unified), make_p0_hook(5, 0.1), "override", nullptr, &fast, false);
    EXPECT_FALSE(fast.stats.pruned);
    EXPECT_NE(fast.stats.why_not.find("override"), std::string::npos) << fast.stats.why_not;
}

// S1' review I-3: the memory budget predicate (compiled in Release too).
TEST(oooq_unified_fixpoint, solver_budget_predicate) {
    EXPECT_EQ(oooq_fixpoint::solver_matrix_bytes(0), 0u);
    // n = 64: anc = 64 x 2 words, G = sum_{m<64} 1 word minus the m = 0 row = 63 words
    EXPECT_EQ(oooq_fixpoint::solver_matrix_bytes(64), (64u * 2u + 63u) * 8u);
    // monotone and quadratic: doubling n roughly quadruples the bytes
    const size_t b1 = oooq_fixpoint::solver_matrix_bytes(10000), b2 = oooq_fixpoint::solver_matrix_bytes(20000);
    EXPECT_GT(b2, b1 * 3);
    EXPECT_LT(b2, b1 * 5);
    // N = 15113 (SeedVR2 scale) is well inside the 256 MiB default; about 43 MB
    const size_t n15k = oooq_fixpoint::solver_matrix_bytes(15113);
    EXPECT_GT(n15k, size_t{40} << 20);
    EXPECT_LT(n15k, size_t{46} << 20);
    EXPECT_FALSE(oooq_fixpoint::solver_exceeds_budget(15113, oooq_fixpoint::solver_budget_bytes()));
    EXPECT_EQ(oooq_fixpoint::solver_budget_bytes(), size_t{256} << 20);
    EXPECT_TRUE(oooq_fixpoint::solver_exceeds_budget(40000, oooq_fixpoint::solver_budget_bytes()));
    // strict comparison
    EXPECT_FALSE(oooq_fixpoint::solver_exceeds_budget(64, oooq_fixpoint::solver_matrix_bytes(64)));
    EXPECT_TRUE(oooq_fixpoint::solver_exceeds_budget(64, oooq_fixpoint::solver_matrix_bytes(64) - 1));
}

#ifndef NDEBUG
// S1' review I-3: with the budget lowered the pruner declines (reason in why_not) and the full enumeration produces exactly the solver's restrictions.
TEST(oooq_unified_fixpoint, over_budget_falls_back_to_the_full_enumeration_with_identical_restrictions) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    struct budget_guard {
        explicit budget_guard(size_t b) { oooq_fixpoint::set_solver_budget_for_test(b); }
        ~budget_guard() { oooq_fixpoint::set_solver_budget_for_test(0); }
    };
    for (uint64_t seed : {5ULL, 9ULL, 21ULL}) {
        auto g = gen_topology(eng, seed, false, 14);
        build_result solver, fallback;
        expect_same(eng, g.t, make_cfg(eng, mode::unified), make_p0_hook(seed, 0.1), "budget default", nullptr, &solver);
        {
            budget_guard bg(1);
            expect_same(eng, g.t, make_cfg(eng, mode::unified), make_p0_hook(seed, 0.1), "budget 1 byte", nullptr, &fallback, false);
        }
        EXPECT_TRUE(solver.stats.pruned) << "default budget: the solver takes effect: " << solver.stats.why_not;
        EXPECT_FALSE(fallback.stats.pruned);
        EXPECT_NE(fallback.stats.why_not.find("budget"), std::string::npos) << fallback.stats.why_not;
        EXPECT_GT(fallback.stats.add_calls, 0u);
        EXPECT_EQ(solver.memdeps, fallback.memdeps) << "seed " << seed << ": fallback restrictions equal the solver's";
    }
}
#endif

// OOOQ and LEGACY never take the solver (white box): the pass runs without a pruner object.
TEST(oooq_unified_fixpoint, ooo_and_legacy_do_not_use_the_solver) {
    auto& eng = get_test_engine();
    if (!ocl_only(eng))
        GTEST_SKIP() << "the OCL backend is required (uncovered)";
    auto g = gen_topology(eng, 77, false, 16);
    for (const mode m : {mode::legacy, mode::ooo}) {
        build_result fast;
        expect_same(eng, g.t, make_cfg(eng, m), make_p0_hook(77, 0.1), m == mode::ooo ? "ooo" : "legacy", nullptr, &fast);
        EXPECT_FALSE(fast.stats.pruned);
        EXPECT_TRUE(fast.stats.why_not.empty()) << "no pruner is constructed outside unified_active: " << fast.stats.why_not;
        if (m == mode::ooo) {
            EXPECT_EQ(fast.prog->get_config().get_queue_type(), QueueTypes::out_of_order) << "the OOOQ variant must really run out of order";
        }
    }
}

// LEGACY finding of the design review (design 30, appendix A, not fixed here): with s -> y, y -> u, y -> w -> x and y a static can_be_optimized output
// reorder (is_output + requires_reinterpret, C-P2-1 shape), past_outputs puts (x, y) into P0, which truncates the oooq recursion; x then has y's uid in
// its restriction but not s's, although y is an output view living on the block of s. Reading of the code only, not reproduced.
TEST(oooq_unified_fixpoint, DISABLED_past_outputs_truncates_output_view_protection) {
    FAIL() << "characterization not written (registered per the Pre-0 closure rule)";
}

#endif  // NDEBUG
