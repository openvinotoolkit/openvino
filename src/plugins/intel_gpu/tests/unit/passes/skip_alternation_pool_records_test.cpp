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
