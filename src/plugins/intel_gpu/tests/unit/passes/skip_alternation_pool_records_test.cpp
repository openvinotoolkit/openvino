// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Pool user records of a dynamic runtime-skippable node r while rounds alternate between skip and execute.
// Invariants (clean code): skip round -> r owns 0 records and its output aliases P's output; exec round -> r owns exactly 1 record
// (single output port) on a block distinct from P's; no record count grows with the number of alternations; outputs equal a pool-off reference.

#include <cstdint>
#include <functional>
#include <algorithm>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/crop.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/dynamic_quantize.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/moe_mask_gen.hpp"
#include "intel_gpu/primitives/non_max_suppression.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/gather.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/permute.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/strided_slice.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "primitive_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

struct kind_case {
    std::string name;
    std::function<topology()> make;
    std::function<void(engine&, network&, int round, bool skip)> feed;
};

memory::ptr f32_mem(engine& e, const ov::PartialShape& ps, int seed) {
    auto m = e.allocate_memory(layout{ps, data_types::f32, format::bfyx});
    std::vector<float> v(m->get_layout().count());
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(static_cast<int>((i * 7 + seed * 13) % 23) - 11);
    }
    set_values(m, v);
    return m;
}

void feed_z(engine& e, network& n, int round) {
    n.set_input_data("zin", f32_mem(e, ov::PartialShape{1, 4 + (round % 3), 8}, 100 + round));
}

topology tail(topology t) {
    t.add(activation("U", input_info("r"), activation_func::abs));
    t.add(activation("U2", input_info("r"), activation_func::relu));  // two users: U is not fused into r
    t.add(eltwise("out", {input_info("U"), input_info("U2")}, eltwise_mode::sum));
    t.add(input_layout("zin", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
    t.add(activation("Z", input_info("zin"), activation_func::abs));
    t.add(activation("zout", input_info("Z"), activation_func::abs));
    return t;
}

kind_case gather_case() {
    kind_case c;
    c.name = "gather";
    c.make = [] {
        topology t;
        t.add(input_layout("in1", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
        t.add(input_layout("idx", layout{ov::PartialShape::dynamic(2), data_types::i32, format::bfyx}));
        t.add(activation("P", input_info("in1"), activation_func::relu));
        t.add(reshape("idxs", input_info("idx"), false, {-1}, {-1}, reshape::reshape_mode::base));
        t.add(gather("r", input_info("P"), input_info("idxs"), 1, 3, ov::Shape{}, 0, true));
        return tail(t);
    };
    c.feed = [](engine& e, network& n, int round, bool skip) {
        const int64_t len = skip ? 1 : 11, idx_len = skip ? 1 : 6;
        n.set_input_data("in1", f32_mem(e, ov::PartialShape{1, len, 8}, 1 + round));
        auto idx = e.allocate_memory(layout{ov::PartialShape{1, idx_len}, data_types::i32, format::bfyx});
        std::vector<int32_t> v(static_cast<size_t>(idx_len));
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<int32_t>(i);
        }
        set_values(idx, v);
        n.set_input_data("idx", idx);
        feed_z(e, n, round);
    };
    return c;
}

kind_case permute_case() {
    kind_case c;
    c.name = "permute";
    c.make = [] {
        topology t;
        t.add(input_layout("in1", layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}));
        t.add(activation("P", input_info("in1"), activation_func::relu));
        t.add(permute("r", input_info("P"), std::vector<uint16_t>{0, 2, 1, 3}));
        return tail(t);
    };
    c.feed = [](engine& e, network& n, int round, bool skip) {
        n.set_input_data("in1", f32_mem(e, skip ? ov::PartialShape{2, 1, 4, 5} : ov::PartialShape{2, 3, 4, 5}, 1 + round));
        n.set_input_data("zin", f32_mem(e, ov::PartialShape{1, 4 + (round % 3), 8}, 100 + round));
    };
    // permute case: zin is 3D, in1 is 4D; U/out follow r. Fine since the chains are independent.
    return c;
}

kind_case strided_slice_case() {
    kind_case c;
    c.name = "strided_slice";
    c.make = [] {
        topology t;
        t.add(input_layout("in1", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
        t.add(input_layout("sb", layout{ov::PartialShape{3}, data_types::i32, format::bfyx}));
        t.add(input_layout("se", layout{ov::PartialShape{3}, data_types::i32, format::bfyx}));
        t.add(input_layout("ss", layout{ov::PartialShape{3}, data_types::i32, format::bfyx}));
        t.add(activation("P", input_info("in1"), activation_func::relu));
        t.add(strided_slice("r", input_info("P"), input_info("sb"), input_info("se"), input_info("ss"),
                            {0, 0, 0}, {1, 0, 1}, {}, {}, {}, ov::Shape{}));
        return tail(t);
    };
    c.feed = [](engine& e, network& n, int round, bool skip) {
        const int64_t len = skip ? 4 : 9;
        n.set_input_data("in1", f32_mem(e, ov::PartialShape{1, len, 8}, 1 + round));
        auto mk = [&](const std::vector<int32_t>& v) {
            auto m = e.allocate_memory(layout{ov::PartialShape{3}, data_types::i32, format::bfyx});
            set_values(m, v);
            return m;
        };
        n.set_input_data("sb", mk({0, 0, 0}));
        n.set_input_data("se", mk({1, 6, 8}));  // axis 1 end = 6: len 4 -> no-op (skip), len 9 -> real slice
        n.set_input_data("ss", mk({1, 1, 1}));
        feed_z(e, n, round);
    };
    return c;
}

struct snap {
    size_t r_records = 0, total = 0, bytes = 0;
    bool skipped = false, aliased = false, r_has_mem = false;
    std::vector<float> out, zout;
};

std::vector<float> read_out(network& n, const std::map<primitive_id, network_output>& outs, const char* id) {
    auto m = outs.at(id).get_memory();
    const size_t cnt = n.get_output_layout(id).count();
    std::vector<float> r(cnt);
    mem_lock<float> l(m, get_test_stream());
    for (size_t i = 0; i < cnt; ++i) {
        r[i] = l[i];
    }
    return r;
}

// pattern: true = skip round
void run_kind(const kind_case& kc, const std::vector<bool>& pattern) {
    auto& eng = get_test_engine();
    auto cfg = [&](bool pool) {
        ExecutionConfig c = get_test_default_config(eng);
        c.set_property(ov::intel_gpu::optimize_data(true));
        c.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        c.set_property(ov::intel_gpu::enable_memory_pool(pool));
        return c;
    };
    auto t1 = kc.make();
    auto t2 = kc.make();
    auto net = get_network(eng, t1, cfg(true), get_test_stream_ptr(), false);
    auto ref = get_network(eng, t2, cfg(false), get_test_stream_ptr(), false);
    auto r = net->get_primitive("r");
    if (!r->get_node().is_runtime_skippable()) {
        GTEST_SKIP() << kc.name << ": node r is not runtime skippable in this pipeline (uncovered)";
    }
    const auto uid = r->get_node().get_unique_id();
    std::vector<snap> snaps;
    std::ostringstream tbl;
    tbl << "[skip_alt] " << kc.name << " round: skip_expected skipped aliased r_records total_records pool_bytes\n";
    for (size_t i = 0; i < pattern.size(); ++i) {
        const bool skip = pattern[i];
        kc.feed(eng, *net, static_cast<int>(i), skip);
        kc.feed(eng, *ref, static_cast<int>(i), skip);
        auto o = net->execute();
        auto ro = ref->execute();
        snap s;
        auto& pool = net->get_memory_pool();
        s.r_records = pool.count_records_with_user(uid, net->get_id());
        s.total = pool.get_non_padded_pool_size();
        for (auto at : {allocation_type::usm_device, allocation_type::usm_host, allocation_type::usm_shared, allocation_type::cl_mem}) {
            s.bytes += pool.get_total_mem_pool_size(at);
        }
        s.skipped = r->can_be_optimized();
        auto mr = r->output_memory_ptr();
        auto mp = net->get_primitive("P")->output_memory_ptr();
        s.r_has_mem = mr != nullptr;
        s.aliased = mr && mp && mr->buffer_ptr() == mp->buffer_ptr();
        s.out = read_out(*net, o, "out");
        s.zout = read_out(*net, o, "zout");
        EXPECT_EQ(s.out, read_out(*ref, ro, "out")) << kc.name << " round " << i << ": out differs from the pool-off reference";
        EXPECT_EQ(s.zout, read_out(*ref, ro, "zout")) << kc.name << " round " << i << ": zout differs from the pool-off reference";
        tbl << "[skip_alt]   " << i << ": " << skip << " " << s.skipped << " " << s.aliased << " " << s.r_records << " " << s.total << " " << s.bytes << "\n";
        snaps.push_back(s);
    }
    std::cout << tbl.str();
    size_t max_total = 0, first_total = snaps.front().total;
    for (size_t i = 0; i < snaps.size(); ++i) {
        const auto& s = snaps[i];
        EXPECT_EQ(s.skipped, static_cast<bool>(pattern[i])) << kc.name << " round " << i << ": runtime skip decision is not the intended one (test graph problem)";
        if (s.skipped) {
            EXPECT_EQ(s.r_records, 0u) << kc.name << " round " << i << ": stale pool record(s) of r in a skip round";
            EXPECT_TRUE(s.aliased) << kc.name << " round " << i << ": r's output must alias P's output in a skip round";
        } else {
            EXPECT_EQ(s.r_records, 1u) << kc.name << " round " << i << ": r must own exactly one record in an exec round";
            EXPECT_FALSE(s.aliased) << kc.name << " round " << i << ": r must have its own block in an exec round";
        }
        max_total = std::max(max_total, s.total);
    }
    EXPECT_LE(snaps.back().total, std::max(first_total, max_total)) << kc.name << ": record count grows across alternations";
    // no monotonic growth: the last exec round must not hold more records than the first exec round
    size_t first_exec = SIZE_MAX, last_exec = 0;
    for (size_t i = 0; i < snaps.size(); ++i) {
        if (!snaps[i].skipped) {
            first_exec = std::min(first_exec, i);
            last_exec = i;
        }
    }
    if (first_exec != SIZE_MAX) {
        EXPECT_LE(snaps[last_exec].total, snaps[first_exec].total) << kc.name << ": total records grew between the first and the last exec round";
    }
}

const std::vector<bool> kSkipFirst = {true, false, true, false, false, true};
const std::vector<bool> kExecFirst = {false, true, false, true, true, false};

}  // namespace

TEST(skip_alternation_pool_records, gather_skip_first) { run_kind(gather_case(), kSkipFirst); }
TEST(skip_alternation_pool_records, gather_exec_first) { run_kind(gather_case(), kExecFirst); }
TEST(skip_alternation_pool_records, permute_skip_first) { run_kind(permute_case(), kSkipFirst); }
TEST(skip_alternation_pool_records, permute_exec_first) { run_kind(permute_case(), kExecFirst); }
TEST(skip_alternation_pool_records, strided_slice_skip_first) { run_kind(strided_slice_case(), kSkipFirst); }
TEST(skip_alternation_pool_records, strided_slice_exec_first) { run_kind(strided_slice_case(), kExecFirst); }

TEST(skip_alternation_pool_records, gather_long_alternation_no_growth) {
    std::vector<bool> p;
    for (int i = 0; i < 24; ++i) {
        p.push_back(i % 3 != 1);
    }
    run_kind(gather_case(), p);
}

// ---------------------------------------------------------------------------------------------------------------------
// Skip-then-grow variants: runtime-skipped rounds with growing shapes, followed by an execute round.
// ---------------------------------------------------------------------------------------------------------------------
namespace {

kind_case gather_grow_case() {
    kind_case c = gather_case();
    c.name = "gather_grow";
    static const std::vector<int64_t> lens = {1, 3, 5, 8, 11};
    c.feed = [](engine& e, network& n, int round, bool skip) {
        const int64_t len = lens[static_cast<size_t>(round)], idx_len = skip ? len : 6;
        n.set_input_data("in1", f32_mem(e, ov::PartialShape{1, len, 8}, 1 + round));
        auto idx = e.allocate_memory(layout{ov::PartialShape{1, idx_len}, data_types::i32, format::bfyx});
        std::vector<int32_t> v(static_cast<size_t>(idx_len));
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<int32_t>(i);
        }
        set_values(idx, v);
        n.set_input_data("idx", idx);
        feed_z(e, n, round);
    };
    return c;
}

kind_case strided_slice_grow_case() {
    kind_case c = strided_slice_case();
    c.name = "strided_slice_grow";
    static const std::vector<int64_t> lens = {2, 3, 4, 5, 6, 9};
    c.feed = [](engine& e, network& n, int round, bool) {
        n.set_input_data("in1", f32_mem(e, ov::PartialShape{1, lens[static_cast<size_t>(round)], 8}, 1 + round));
        auto mk = [&](const std::vector<int32_t>& v) {
            auto m = e.allocate_memory(layout{ov::PartialShape{3}, data_types::i32, format::bfyx});
            set_values(m, v);
            return m;
        };
        n.set_input_data("sb", mk({0, 0, 0}));
        n.set_input_data("se", mk({1, 6, 8}));
        n.set_input_data("ss", mk({1, 1, 1}));
        feed_z(e, n, round);
    };
    return c;
}

}  // namespace

TEST(skip_alternation_pool_records, gather_skip_then_grow) { run_kind(gather_grow_case(), {true, true, true, true, false}); }
TEST(skip_alternation_pool_records, strided_slice_skip_then_grow) { run_kind(strided_slice_grow_case(), {true, true, true, true, true, false}); }

// ---------------------------------------------------------------------------------------------------------------------
// Ghost-record probe for a node whose aliasing is decided at runtime on (possibly) several output ports:
//   crop in-place (decided by do_runtime_in_place_crop on the producer), nms_gather / moe_mask_gen_reshape (port k aliases input k),
//   dynamic_quantize (only port 0 re-points to the input).
// Per round and per node under test: runtime cbo flag, per port (has memory / aliases its source / from_memory_pool),
// pool records owned by the node uid, total records and total user entries (GPU_DEBUG_CONFIG builds only).
// Invariant (clean code): records(uid) <= number of non-aliased ports holding memory (0 when every port aliases its source);
// total records does not grow monotonically across alternations; outputs equal the pool-off reference.
// Note: all ports of a node use the same uid, so records(uid) counts BLOCKS the uid is a user of, not ports.
// ---------------------------------------------------------------------------------------------------------------------
namespace {

struct port_src {
    std::string id;  // producer whose output [port] this node port may alias (empty: never aliases)
    size_t port = 0;
};

struct node_probe {
    std::string id;
    std::vector<port_src> srcs;  // one entry per output port
};

struct probe_spec {
    std::string name;
    std::function<topology()> make;
    std::function<void(engine&, network&, int round)> feed;
    std::vector<node_probe> nodes;
    std::vector<std::string> out_ids;
    int rounds = 0;
    std::function<ExecutionConfig(engine&, bool pool)> cfg = nullptr;
};

std::vector<float> read_out_any(network& n, const std::map<primitive_id, network_output>& outs, const std::string& id) {
    auto m = outs.at(id).get_memory();
    const size_t cnt = n.get_output_layout(id).count();
    std::vector<float> r(cnt);
    if (cnt == 0) {
        return r;
    }
    const auto dt = m->get_layout().data_type;
    if (dt == data_types::i32) {
        mem_lock<int32_t> l(m, get_test_stream());
        for (size_t i = 0; i < cnt; ++i) {
            r[i] = static_cast<float>(l[i]);
        }
    } else if (dt == data_types::f16) {
        mem_lock<ov::float16> l(m, get_test_stream());
        for (size_t i = 0; i < cnt; ++i) {
            r[i] = static_cast<float>(l[i]);
        }
    } else {
        mem_lock<float> l(m, get_test_stream());
        for (size_t i = 0; i < cnt; ++i) {
            r[i] = l[i];
        }
    }
    return r;
}

struct node_snap {
    bool cbo = false;
    size_t records = 0, expected = 0, aliased_ports = 0, own_pool_ports = 0, ports_with_mem = 0;
    std::string ports;
};

struct round_snap {
    std::vector<node_snap> nodes;
    size_t total = 0, user_entries = 0;
};

// Returns false (and sets skip reason) when the graph cannot be built / is not dynamic in the intended way.
void run_probe(const probe_spec& ps, const std::vector<std::string>& expect_dynamic = {}) {
    auto& eng = get_test_engine();
    auto mkcfg = [&](bool pool) {
        if (ps.cfg) {
            return ps.cfg(eng, pool);
        }
        ExecutionConfig c = get_test_default_config(eng);
        c.set_property(ov::intel_gpu::optimize_data(true));
        c.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        c.set_property(ov::intel_gpu::enable_memory_pool(pool));
        return c;
    };
    auto t1 = ps.make();
    auto t2 = ps.make();
    auto net = get_network(eng, t1, mkcfg(true), get_test_stream_ptr(), false);
    auto ref = get_network(eng, t2, mkcfg(false), get_test_stream_ptr(), false);
    for (const auto& id : expect_dynamic) {
        if (!net->get_primitive(id)->get_node().is_dynamic()) {
            GTEST_SKIP() << ps.name << ": node " << id << " is not dynamic in this pipeline (uncovered)";
        }
    }
    std::vector<size_t> uids;
    for (const auto& n : ps.nodes) {
        uids.push_back(net->get_primitive(n.id)->get_node().get_unique_id());
    }
    std::vector<round_snap> snaps;
    std::ostringstream tbl;
    tbl << "[ghost_probe] " << ps.name << "\n";
    for (int r = 0; r < ps.rounds; ++r) {
        ps.feed(eng, *net, r);
        ps.feed(eng, *ref, r);
        auto o = net->execute();
        auto ro = ref->execute();
        round_snap rs;
        auto& pool = net->get_memory_pool();
        rs.total = pool.get_non_padded_pool_size();
#ifdef GPU_DEBUG_CONFIG
        rs.user_entries = pool.get_all_user_uids(net->get_id()).size();
#endif
        for (size_t k = 0; k < ps.nodes.size(); ++k) {
            const auto& np = ps.nodes[k];
            auto inst = net->get_primitive(np.id);
            node_snap ns;
            ns.cbo = inst->can_be_optimized();
            ns.records = pool.count_records_with_user(uids[k], net->get_id());
            std::ostringstream pp;
            for (size_t p = 0; p < np.srcs.size(); ++p) {
                memory::ptr m = p < inst->outputs_memory_count() ? inst->output_memory_ptr(p) : nullptr;
                bool aliased = false;
                if (m && !np.srcs[p].id.empty()) {
                    auto sm = net->get_primitive(np.srcs[p].id)->output_memory_ptr(np.srcs[p].port);
                    aliased = sm && m->buffer_ptr() == sm->buffer_ptr();
                }
                const bool pooled = m && m->from_memory_pool;
                ns.ports_with_mem += m ? 1 : 0;
                ns.aliased_ports += aliased ? 1 : 0;
                if (m && !aliased) {
                    ns.own_pool_ports++;  // memory_pool.cpp does not set from_memory_pool on a freshly allocated block, so "pool=" is informational only
                }
                pp << " p" << p << "[mem=" << (m ? 1 : 0) << ",alias=" << aliased << ",pool=" << pooled << "]";
            }
            ns.expected = ns.own_pool_ports;
            ns.ports = pp.str();
            rs.nodes.push_back(ns);
        }
        for (const auto& id : ps.out_ids) {
            EXPECT_EQ(read_out_any(*net, o, id), read_out_any(*ref, ro, id)) << ps.name << " round " << r << ": " << id << " differs from the pool-off reference";
        }
        tbl << "[ghost_probe]   round " << r << ": total_records=" << rs.total << " user_entries=" << rs.user_entries;
        for (size_t k = 0; k < ps.nodes.size(); ++k) {
            const auto& ns = rs.nodes[k];
            tbl << " | " << ps.nodes[k].id << " cbo=" << ns.cbo << " records=" << ns.records << " expected=" << ns.expected << ns.ports;
        }
        tbl << "\n";
        snaps.push_back(rs);
    }
    std::cout << tbl.str();
    for (size_t r = 0; r < snaps.size(); ++r) {
        for (size_t k = 0; k < ps.nodes.size(); ++k) {
            const auto& ns = snaps[r].nodes[k];
            // Upper bound: a non-aliased port may legitimately bypass the pool (static cbo flag -> direct allocation), but an aliased port must not
            // leave a record behind, and a uid never owns more blocks than ports holding their own memory.
            EXPECT_LE(ns.records, ns.expected) << ps.name << " round " << r << " node " << ps.nodes[k].id << ": pool records owned by the uid ("
                                               << ns.records << ") exceed the number of non-aliased ports holding memory (" << ns.expected << ")";
        }
    }
    // no monotonic growth: the last round must not hold more records than the maximum over the first half
    size_t first_half_max = 0;
    for (size_t r = 0; r < (snaps.size() + 1) / 2; ++r) {
        first_half_max = std::max(first_half_max, snaps[r].total);
    }
    EXPECT_LE(snaps.back().total, first_half_max) << ps.name << ": total pool records grew across the alternation";
}

// ---- crop in-place -------------------------------------------------------------------------------------------------
// P (dynamic) is split along the feature axis into c1/c2 (dynamic crops, in place on P when possible); two consumers per crop; unrelated chain Z.
probe_spec crop_spec() {
    probe_spec ps;
    ps.name = "crop_inplace";
    ps.make = [] {
        topology t;
        auto axis_mem = get_test_engine().allocate_memory(layout{ov::PartialShape{}, data_types::i64, format::bfyx});
        set_values<int64_t>(axis_mem, {1});
        t.add(input_layout("in1", layout{ov::PartialShape{-1, 4, -1, 1}, data_types::f32, format::bfyx}));
        t.add(data("axis", axis_mem));
        t.add(activation("P", input_info("in1"), activation_func::relu));
        t.add(crop("c1", {input_info("P"), input_info("axis")}, tensor(batch(1), spatial(1, 1), feature(2)), {tensor(feature(0), spatial(0, 0), batch(0))},
                   cldnn::crop_ngraph_op_mode::split, 0, 1, 2));
        t.add(crop("c2", {input_info("P"), input_info("axis")}, tensor(batch(1), spatial(1, 1), feature(2)), {tensor(feature(2), spatial(0, 0), batch(0))},
                   cldnn::crop_ngraph_op_mode::split, 1, 1, 2));
        for (const char* c : {"c1", "c2"}) {
            const std::string s = c;
            t.add(activation(s + "_a", input_info(s), activation_func::abs));
            t.add(activation(s + "_b", input_info(s), activation_func::relu));
            t.add(eltwise(s + "_out", {input_info(s + "_a"), input_info(s + "_b")}, eltwise_mode::sum));
        }
        t.add(input_layout("zin", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
        t.add(activation("Z", input_info("zin"), activation_func::abs));
        t.add(activation("zout", input_info("Z"), activation_func::abs));
        return t;
    };
    // (batch, y) per round: alternate batch 1 / >1 and growing y, then back
    static const std::vector<std::pair<int, int>> shapes = {{1, 3}, {2, 3}, {1, 3}, {3, 5}, {1, 5}, {2, 7}, {1, 2}, {1, 2}};
    ps.rounds = static_cast<int>(shapes.size());
    ps.feed = [](engine& e, network& n, int r) {
        const auto s = shapes[static_cast<size_t>(r)];
        n.set_input_data("in1", f32_mem(e, ov::PartialShape{s.first, 4, s.second, 1}, 1 + r));
        feed_z(e, n, r);
    };
    ps.nodes = {{"c1", {{"P", 0}}}, {"c2", {{"P", 0}}}};
    ps.out_ids = {"c1_out", "c2_out", "zout"};
    return ps;
}

// Variant: the producer is the dynamic input_layout itself; rounds alternate between an unpadded input and an input padded along y
// (is_optimizable_padding_for_crop rejects input padding on axes 0/2/3 at runtime), so the crop's in-place decision flips per round.
probe_spec crop_padding_flip_spec(bool padded_first = false) {
    probe_spec ps = crop_spec();
    ps.name = padded_first ? "crop_inplace_padding_flip_padded_first" : "crop_inplace_padding_flip";
    auto base_make = ps.make;
    ps.make = [] {
        topology t;
        auto axis_mem = get_test_engine().allocate_memory(layout{ov::PartialShape{}, data_types::i64, format::bfyx});
        set_values<int64_t>(axis_mem, {1});
        layout dyn{ov::PartialShape{-1, 4, -1, 1}, data_types::f32, format::bfyx};
        dyn.data_padding._dynamic_dims_mask[2] = 1;
        t.add(input_layout("in1", dyn));
        t.add(data("axis", axis_mem));
        t.add(crop("c1", {input_info("in1"), input_info("axis")}, tensor(batch(1), spatial(1, 1), feature(2)), {tensor(feature(0), spatial(0, 0), batch(0))},
                   cldnn::crop_ngraph_op_mode::split, 0, 1, 2));
        t.add(crop("c2", {input_info("in1"), input_info("axis")}, tensor(batch(1), spatial(1, 1), feature(2)), {tensor(feature(2), spatial(0, 0), batch(0))},
                   cldnn::crop_ngraph_op_mode::split, 1, 1, 2));
        for (const char* c : {"c1", "c2"}) {
            const std::string s = c;
            t.add(activation(s + "_a", input_info(s), activation_func::abs));
            t.add(activation(s + "_b", input_info(s), activation_func::relu));
            t.add(eltwise(s + "_out", {input_info(s + "_a"), input_info(s + "_b")}, eltwise_mode::sum));
        }
        t.add(input_layout("zin", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
        t.add(activation("Z", input_info("zin"), activation_func::abs));
        t.add(activation("zout", input_info("Z"), activation_func::abs));
        return t;
    };
    (void)base_make;
    // (y, padded)
    static const std::vector<std::pair<int, bool>> rounds_a = {{3, false}, {3, true}, {4, false}, {5, true}, {5, false}, {6, true}, {2, false}, {2, false}};
    static const std::vector<std::pair<int, bool>> rounds_b = {{3, true}, {3, false}, {4, true}, {5, false}, {5, true}, {6, false}, {2, true}, {2, true}};
    const auto* rounds_ptr = padded_first ? &rounds_b : &rounds_a;
    ps.rounds = static_cast<int>(rounds_ptr->size());
    ps.feed = [rounds_ptr](engine& e, network& n, int r) {
        const auto s = (*rounds_ptr)[static_cast<size_t>(r)];
        layout l{ov::PartialShape{2, 4, s.first, 1}, data_types::f32, format::bfyx};
        if (s.second) {
            l.data_padding._lower_size[2] = 2;
            l.data_padding._upper_size[2] = 1;
        }
        auto m = e.allocate_memory(l);
        std::vector<float> v(m->get_layout().get_linear_size());
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<float>(static_cast<int>((i * 7 + r * 13) % 23) - 11);
        }
        set_values(m, v);
        n.set_input_data("in1", m);
        feed_z(e, n, r);
    };
    ps.nodes = {{"c1", {{"in1", 0}}}, {"c2", {{"in1", 0}}}};
    return ps;
}

// ---- nms_gather (port k aliases input k at runtime; the node is always can_be_optimized) ------------------------------
// Rounds vary the number of boxes and alternate between an empty and a non-empty selection.
probe_spec nms_gather_spec() {
    probe_spec ps;
    ps.name = "nms_gather";
    ps.make = [] {
        auto& eng = get_test_engine();
        auto mk1 = [&](float v) {
            auto m = eng.allocate_memory(layout(data_types::f32, format::bfyx, tensor(batch(1))));
            set_values(m, {v});
            return m;
        };
        topology t;
        t.add(input_layout("boxes", layout{ov::PartialShape{1, -1, 4}, data_types::f32, format::bfyx}));
        t.add(input_layout("scores", layout{ov::PartialShape{1, 2, -1}, data_types::f32, format::bfyx}));
        t.add(data("num_per_class", mk1(3.f)));
        t.add(data("iou_threshold", mk1(0.4f)));
        t.add(data("score_threshold", mk1(0.4f)));
        t.add(reorder("reformat_boxes", input_info("boxes"), format::bfyx, data_types::f32));
        t.add(reorder("reformat_scores", input_info("scores"), format::bfyx, data_types::f32));
        auto nms = non_max_suppression("nms", input_info("reformat_boxes"), input_info("reformat_scores"), 40, false, true, "num_per_class", "iou_threshold",
                                       "score_threshold", "", "", "", 3);
        nms.output_data_types = {optional_data_type{}, optional_data_type{data_types::f32}, optional_data_type{}};
        nms.output_paddings = {padding(), padding(), padding()};
        t.add(nms);
        t.add(non_max_suppression_gather("nms_gather", {input_info("nms", 0), input_info("nms", 1), input_info("nms", 2)}, 3));
        const data_types dts[3] = {data_types::i32, data_types::f32, data_types::i32};
        for (size_t k = 0; k < 3; ++k) {
            const std::string s = "g" + std::to_string(k);
            t.add(reorder(s + "_a", input_info("nms_gather", static_cast<int>(k)), format::bfyx, data_types::f32));
            t.add(reorder(s + "_b", input_info("nms_gather", static_cast<int>(k)), format::bfyx, dts[k]));
        }
        t.add(input_layout("zin", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
        t.add(activation("Z", input_info("zin"), activation_func::abs));
        t.add(activation("zout", input_info("Z"), activation_func::abs));
        return t;
    };
    // (boxes, empty selection?)
    static const std::vector<std::pair<int, bool>> rounds = {{6, false}, {6, true}, {10, false}, {10, true}, {10, false}, {4, true}, {8, false}, {8, false}};
    ps.rounds = static_cast<int>(rounds.size());
    ps.feed = [](engine& e, network& n, int r) {
        const auto s = rounds[static_cast<size_t>(r)];
        const int N = s.first;
        auto boxes = e.allocate_memory(layout{ov::PartialShape{1, N, 4}, data_types::f32, format::bfyx});
        std::vector<float> bv;
        for (int i = 0; i < N; ++i) {
            const float o = 0.9f * static_cast<float>(i);
            bv.insert(bv.end(), {o, o, o + 0.5f, o + 0.5f});
        }
        set_values(boxes, bv);
        auto scores = e.allocate_memory(layout{ov::PartialShape{1, 2, N}, data_types::f32, format::bfyx});
        std::vector<float> sv;
        for (int c = 0; c < 2; ++c) {
            for (int i = 0; i < N; ++i) {
                sv.push_back(s.second ? 0.1f : 0.95f - 0.05f * static_cast<float>(i + c));
            }
        }
        set_values(scores, sv);
        n.set_input_data("boxes", boxes);
        n.set_input_data("scores", scores);
        feed_z(e, n, r);
    };
    ps.nodes = {{"nms_gather", {{"nms", 0}, {"nms", 1}, {"nms", 2}}}};
    ps.out_ids = {"g0_a", "g0_b", "g1_a", "g1_b", "g2_a", "g2_b", "zout"};
    return ps;
}

// ---- moe_mask_gen_reshape (ports 0..3 alias moe_mask_gen ports 0..3 once the input layout is static) ----------------------
probe_spec moe_reshape_spec() {
    probe_spec ps;
    ps.name = "moe_mask_gen_reshape";
    ps.make = [] {
        topology t;
        t.add(input_layout("input_topk", layout{ov::PartialShape{-1, 2}, data_types::i32, format::bfyx}));
        t.add(moe_mask_gen("moe_mask_gen", input_info("input_topk"), 32, 2, true));
        t.add(moe_mask_gen_reshape("moe_mask_gen_reshape", input_info("moe_mask_gen", 0), input_info("moe_mask_gen", 1), input_info("moe_mask_gen", 2),
                                   input_info("moe_mask_gen", 3), input_info("moe_mask_gen", 4)));
        for (size_t k = 0; k < 4; ++k) {
            const std::string s = "m" + std::to_string(k);
            t.add(reorder(s + "_a", input_info("moe_mask_gen_reshape", static_cast<int>(k)), format::bfyx, data_types::f32));
            t.add(reorder(s + "_b", input_info("moe_mask_gen_reshape", static_cast<int>(k)), format::bfyx, data_types::f16));
        }
        t.add(reorder("n_used", input_info("moe_mask_gen", 4), format::bfyx, data_types::f32));
        t.add(input_layout("zin", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
        t.add(activation("Z", input_info("zin"), activation_func::abs));
        t.add(activation("zout", input_info("Z"), activation_func::abs));
        return t;
    };
    static const std::vector<int> tokens = {30, 14, 30, 7, 30, 14, 30, 30};
    ps.rounds = static_cast<int>(tokens.size());
    ps.feed = [](engine& e, network& n, int r) {
        const int nt = tokens[static_cast<size_t>(r)];
        auto m = e.allocate_memory(layout{ov::PartialShape{nt, 2}, data_types::i32, format::bfyx});
        std::vector<int32_t> v;
        for (int i = 0; i < nt; ++i) {
            v.push_back(4 + (r % 3));
            v.push_back(8 + (r % 2));
        }
        set_values(m, v);
        n.set_input_data("input_topk", m);
        feed_z(e, n, r);
    };
    ps.nodes = {{"moe_mask_gen_reshape", {{"moe_mask_gen", 0}, {"moe_mask_gen", 1}, {"moe_mask_gen", 2}, {"moe_mask_gen", 3}}}};
    ps.out_ids = {"m0_a", "m0_b", "m1_a", "m1_b", "m2_a", "m2_b", "m3_a", "m3_b", "n_used", "zout"};
    return ps;
}

// ---- dynamic_quantize (only output 0 re-points to the input; skipped when batch <= dynamic_quantization_threshold, FC-only users) ----
[[maybe_unused]] probe_spec dyn_quan_spec() {
    probe_spec ps;
    ps.name = "dynamic_quantize";
    ps.make = [] {
        auto& eng = get_test_engine();
        auto w = eng.allocate_memory(layout{ov::PartialShape{128, 128}, data_types::u8, format::oiyx});
        std::vector<uint8_t> wv(128 * 128);
        for (size_t i = 0; i < wv.size(); ++i) {
            wv[i] = static_cast<uint8_t>((i * 5 + 3) % 17);
        }
        set_values(w, wv);
        auto sc = eng.allocate_memory(layout{ov::PartialShape{128}, data_types::f16, format::bfyx});
        std::vector<ov::float16> sv(128, ov::float16(0.05f));
        set_values(sc, sv);
        dynamic_quantize::Attributes attrs;
        attrs.group_sizes = {1, 128};
        attrs.quantization_dt = data_types::i8;
        attrs.scale_dt = data_types::f16;
        topology t;
        t.add(input_layout("in1", layout{ov::PartialShape{-1, 128}, data_types::f16, format::bfyx}));
        t.add(data("weights", w));
        t.add(data("scale", sc));
        t.add(activation("P", input_info("in1"), activation_func::relu));
        t.add(dynamic_quantize("dq", input_info("P"), attrs, 2, 128));
        for (const char* nm : {"fc1", "fc2"}) {
            auto fc = fully_connected(nm, input_info("dq", 0), "weights", "", "scale", "", input_info("dq", 1), input_info(""), input_info(""), data_types::f16, 2, 2);
            fc.decompression_zero_point_scalar = 8.0f;
            t.add(fc);
            t.add(reorder(std::string(nm) + "_out", input_info(nm), format::bfyx, data_types::f32));
        }
        t.add(input_layout("zin", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
        t.add(activation("Z", input_info("zin"), activation_func::abs));
        t.add(activation("zout", input_info("Z"), activation_func::abs));
        return t;
    };
    ps.cfg = [](engine& e, bool pool) {
        ExecutionConfig c = get_test_default_config(e);
        c.set_property(ov::intel_gpu::optimize_data(true));
        c.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        c.set_property(ov::intel_gpu::enable_memory_pool(pool));
        ov::intel_gpu::ImplementationDesc d = {format::bfyx, "", impl_types::onednn};
        c.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"fc1", d}, {"fc2", d}}));
        return c;
    };
    // batch <= 64: skipped (port 0 aliases P); > 64: executed
    static const std::vector<int> batches = {8, 97, 16, 128, 64, 65, 8, 8};
    ps.rounds = static_cast<int>(batches.size());
    ps.feed = [](engine& e, network& n, int r) {
        auto m = e.allocate_memory(layout{ov::PartialShape{batches[static_cast<size_t>(r)], 128}, data_types::f16, format::bfyx});
        std::vector<ov::float16> v(m->get_layout().count());
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = ov::float16(static_cast<float>(static_cast<int>((i * 7 + r * 13) % 23) - 11) * 0.1f);
        }
        set_values(m, v);
        n.set_input_data("in1", m);
        feed_z(e, n, r);
    };
    ps.nodes = {{"dq", {{"P", 0}, {"", 0}}}};
    ps.out_ids = {"fc1_out", "fc2_out", "zout"};
    return ps;
}

}  // namespace

TEST(skip_alternation_pool_records, crop_inplace_ghost_records_stable) { run_probe(crop_spec(), {"c1"}); }
TEST(skip_alternation_pool_records, crop_inplace_ghost_records_padding_flip) { run_probe(crop_padding_flip_spec(false), {"c1"}); }
TEST(skip_alternation_pool_records, crop_inplace_ghost_records_padding_flip_padded_first) { run_probe(crop_padding_flip_spec(true), {"c1"}); }

TEST(skip_alternation_pool_records, nms_gather_ghost_records) { run_probe(nms_gather_spec(), {"nms_gather"}); }
TEST(skip_alternation_pool_records, moe_mask_gen_reshape_ghost_records) { run_probe(moe_reshape_spec(), {"moe_mask_gen_reshape"}); }
TEST(skip_alternation_pool_records, dynamic_quantize_ghost_records) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    if (!get_test_engine().get_device_info().supports_immad) {
        GTEST_SKIP() << "dynamic_quantize + FC requires oneDNN on an immad device (uncovered)";
    }
    run_probe(dyn_quan_spec(), {"dq"});
#else
    GTEST_SKIP() << "built without oneDNN for GPU (uncovered)";
#endif
}
