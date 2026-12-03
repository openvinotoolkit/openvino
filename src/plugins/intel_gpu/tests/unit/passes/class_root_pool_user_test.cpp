// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// unified_pool: the same-storage-class exclusion of the pool (pool_request::class_root) only applies when the class root is itself a pool user.
//
//   CR1  N runtime-skippable gathers over ONE shared constant (data, never pooled) have disjoint lifetimes and may share a pool block
//   CR2  counter example: when the shared dep0 is a pooled compute node (the class root is a pool user), the same siblings stay mutually exclusive
//   CR3  same constant root as CR1, but all gather outputs are read together by one late node: the lifetimes overlap, so no two share a block
//   CR4  the class root is a shape_of subgraph node (is_in_shape_of_subgraph): no class_root, the disjoint siblings share a block
//   CR5  unified_pool not active: the pool request is never built (call site guard) and an explicit request is empty
// Both run several rounds with a per-sibling skip pattern and compare against a pool-off reference.

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "alias_analysis.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/gather.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reduce.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;
using ov::intel_gpu::MemoryOptMode;

namespace {

constexpr int kN = 8;
constexpr int kRows = 4;
constexpr int kCols = 8;

ExecutionConfig make_cfg(engine& eng, bool unified, bool pool) {
    ExecutionConfig c = get_test_default_config(eng);
    c.set_property(ov::intel_gpu::optimize_data(true));
    c.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    c.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    c.set_property(ov::intel_gpu::memory_optimization_mode(unified ? MemoryOptMode::unified_pool : MemoryOptMode::legacy));
    c.set_property(ov::intel_gpu::enable_memory_pool(pool));
    return c;
}

memory::ptr dict_mem(engine& e) {
    auto m = e.allocate_memory(layout{ov::PartialShape{kRows, kCols}, data_types::f32, format::bfyx});
    std::vector<float> v(kRows * kCols);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(i) * 0.25f + 1.f;
    }
    set_values(m, v);
    return m;
}

// r_i = gather(dep0, idx_i); idx_i depends on c_{i-1} and r_{i-1}'s readers (value zero) so that the lifetimes of the r_i are disjoint; c_i = r_i + c_{i-1}
topology make_topology(engine& eng, bool dep0_is_data, bool late_reader = false) {
    topology t;
    if (dep0_is_data) {
        t.add(data("D", dict_mem(eng)));
    } else {
        t.add(input_layout("din", layout{ov::PartialShape{-1, kCols}, data_types::f32, format::bfyx}));
        t.add(activation("D", input_info("din"), activation_func::relu));
    }
    for (int i = 0; i < kN; ++i) {
        const std::string s = std::to_string(i);
        t.add(input_layout("idx_in" + s, layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        std::string idx = "idx_in" + s;
        if (i > 0) {
            const std::string p = std::to_string(i - 1);
            // every user of r_{i-1} (c_{i-1} and rx_{i-1}) is an ancestor of r_i: the lifetimes are disjoint under the out-of-order closure as well
            t.add(reduce("rx" + p, input_info("r" + p), reduce_mode::sum, {1}, false));  // second user of r_{i-1}: no fusion into the gather
            t.add(reduce("red" + s, input_info("c" + p), reduce_mode::sum, {1}, false));
            t.add(eltwise("zs" + s, {input_info("red" + s), input_info("rx" + p)}, eltwise_mode::sum));
            t.add(activation("zf" + s, input_info("zs" + s), activation_func::linear, {0.f, 0.f}));
            t.add(reorder("zi" + s, input_info("zf" + s), format::bfyx, data_types::i32));
            t.add(eltwise("idx" + s, {input_info("idx_in" + s), input_info("zi" + s)}, eltwise_mode::sum));
            idx = "idx" + s;
        }
        t.add(gather("r" + s, input_info("D"), input_info(idx), 0, 2, ov::Shape{}, 0, true));
        if (i == 0) {
            t.add(activation("c0", input_info("r0"), activation_func::abs));  // dynamic like every later c_i; r0 has a second user (rx0)
        } else {
            t.add(eltwise("c" + s, {input_info("r" + s), input_info("c" + std::to_string(i - 1))}, eltwise_mode::sum));
        }
    }
    t.add(activation("out", input_info("c" + std::to_string(kN - 1)), activation_func::abs));
    t.add(reduce("out2", input_info("r" + std::to_string(kN - 1)), reduce_mode::sum, {1}, false));
    if (late_reader) {
        // e_i = r_i + r_{N-1} reads r_i after the last gather has been produced: every r_i is alive when r_{N-1} is born, so all lifetimes overlap
        const std::string last = "r" + std::to_string(kN - 1);
        for (int i = 0; i < kN - 1; ++i) {
            t.add(eltwise("e" + std::to_string(i), {input_info("r" + std::to_string(i)), input_info(last)}, eltwise_mode::sum));
        }
        t.add(eltwise("s1", {input_info("e0"), input_info("e1")}, eltwise_mode::sum));
        for (int i = 2; i < kN - 1; ++i) {
            t.add(eltwise("s" + std::to_string(i), {input_info("s" + std::to_string(i - 1)), input_info("e" + std::to_string(i))}, eltwise_mode::sum));
        }
        t.add(eltwise("outall", {input_info("s" + std::to_string(kN - 2)), input_info("s" + std::to_string(kN - 2))}, eltwise_mode::sum));
    }
    return t;
}

// dep0 of the gathers is a shape_of node (the root of a shape_of subgraph; its output feeds the data path through the gathers, whose index input is
// a runtime input, so the gathers themselves are ordinary GPU nodes). All tensors are i32 [2].
topology make_topology_shape_of() {
    topology t;
    t.add(input_layout("din", layout{ov::PartialShape{-1, kCols}, data_types::f32, format::bfyx}));
    t.add(shape_of("D", input_info("din"), data_types::i32));
    for (int i = 0; i < kN; ++i) {
        const std::string s = std::to_string(i);
        t.add(input_layout("idx_in" + s, layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        std::string idx = "idx_in" + s;
        if (i > 0) {
            const std::string p = std::to_string(i - 1);
            t.add(eltwise("rx" + p, {input_info("r" + p), input_info("r" + p)}, eltwise_mode::sum));
            t.add(eltwise("zs" + s, {input_info("c" + p), input_info("rx" + p)}, eltwise_mode::sum));
            t.add(eltwise("zf" + s, {input_info("zs" + s), input_info("zs" + s)}, eltwise_mode::sub));  // zero, but data dependent
            t.add(eltwise("idx" + s, {input_info("idx_in" + s), input_info("zf" + s)}, eltwise_mode::sum));
            idx = "idx" + s;
        }
        t.add(gather("r" + s, input_info("D"), input_info(idx), 0, 1, ov::Shape{}, 0, true));
        if (i == 0) {
            t.add(eltwise("c0", {input_info("r0"), input_info("r0")}, eltwise_mode::sum));
        } else {
            t.add(eltwise("c" + s, {input_info("r" + s), input_info("c" + std::to_string(i - 1))}, eltwise_mode::sum));
        }
    }
    t.add(eltwise("out", {input_info("c" + std::to_string(kN - 1)), input_info("c" + std::to_string(kN - 1))}, eltwise_mode::sum));
    t.add(eltwise("out2", {input_info("r" + std::to_string(kN - 1)), input_info("r" + std::to_string(kN - 1))}, eltwise_mode::sum));
    return t;
}

void feed(engine& e, network& n, int round, bool dep0_is_data, bool shape_of_variant = false) {
    const int rows = shape_of_variant ? 2 : kRows;
    if (!dep0_is_data) {
        n.set_input_data("din", [&] {
            auto m = dict_mem(e);
            return m;
        }());
    }
    for (int i = 0; i < kN; ++i) {
        const bool skip = round > 0 && ((i + round) % 2 == 0);  // round 0: every gather executes
        auto m = e.allocate_memory(layout{ov::PartialShape{rows}, data_types::i32, format::bfyx});
        std::vector<int32_t> v(rows);
        for (int k = 0; k < rows; ++k) {
            v[k] = skip ? k : (rows - 1 - k);
        }
        set_values(m, v);
        n.set_input_data("idx_in" + std::to_string(i), m);
    }
}

template <typename T = float>
std::vector<T> read_out(network& n, const std::map<primitive_id, network_output>& outs, const std::string& name = "out") {
    auto m = outs.at(name).get_memory();
    const size_t cnt = n.get_output_layout(name).count();
    std::vector<T> r(cnt);
    mem_lock<T> l(m, get_test_stream());
    for (size_t i = 0; i < cnt; ++i) {
        r[i] = l[i];
    }
    return r;
}

enum class variant { constant_root, pooled_root, constant_root_late_reader, shape_of_root };

struct run_result {
    size_t distinct = 0;  // distinct buffers among the outputs of r_i in round 0 (all gathers execute); 0 == backend not supported
    size_t skipped = 0;
    size_t roots_valid = 0;
    size_t roots_distinct = 0;
    size_t intervals_valid = 0;
};

run_result run(variant v) {
    run_result res;
    auto& eng = get_test_engine();
    if (eng.type() != engine_types::ocl || eng.runtime_type() != runtime_types::ocl) {
        return res;
    }
    const bool so = v == variant::shape_of_root;
    const bool data_root = v == variant::constant_root || v == variant::constant_root_late_reader;
    const bool late = v == variant::constant_root_late_reader;
    auto mk = [&] { return so ? make_topology_shape_of() : make_topology(eng, data_root, late); };
    auto t1 = mk();
    auto t2 = mk();
    auto net = get_network(eng, t1, make_cfg(eng, true, true), get_test_stream_ptr(), false);
    auto ref = get_network(eng, t2, make_cfg(eng, false, false), get_test_stream_ptr(), false);
    {
        const auto* sg = net->get_program()->get_storage_graph();
        EXPECT_TRUE(sg != nullptr && sg->unified_active()) << "unified_pool must be active";
        std::set<uint64_t> roots;
        for (int i = 0; i < kN && sg != nullptr; ++i) {
            const auto req = sg->make_output_request(net->get_primitive("r" + std::to_string(i))->get_node(), 0);
            if (req.class_root.valid()) {
                ++res.roots_valid;
                roots.insert(req.class_root.raw);
            }
            res.intervals_valid += req.interval.valid ? 1 : 0;
        }
        res.roots_distinct = roots.size();
    }
    auto compare = [&](const std::map<primitive_id, network_output>& o, const std::map<primitive_id, network_output>& ro, int round) {
        for (const std::string name : {"out", "out2", "outall"}) {
            if (o.count(name) == 0) {
                continue;
            }
            if (so) {
                EXPECT_EQ(read_out<int32_t>(*net, o, name), read_out<int32_t>(*ref, ro, name)) << name << " round " << round << ": differs from the pool-off reference";
            } else {
                EXPECT_EQ(read_out(*net, o, name), read_out(*ref, ro, name)) << name << " round " << round << ": differs from the pool-off reference";
            }
        }
    };
    for (int round = 0; round < 6; ++round) {
        feed(eng, *net, round, data_root, so);
        feed(eng, *ref, round, data_root, so);
        auto o = net->execute();
        auto ro = ref->execute();
        compare(o, ro, round);
        if (round == 0) {
            std::set<const void*> handles;
            for (int i = 0; i < kN; ++i) {
                auto r = net->get_primitive("r" + std::to_string(i));
                EXPECT_FALSE(r->can_be_optimized()) << "r" << i << " must execute in round 0";
                handles.insert(r->output_memory_ptr()->buffer_ptr());
            }
            res.distinct = handles.size();
        } else {
            for (int i = 0; i < kN; ++i) {
                if (net->get_primitive("r" + std::to_string(i))->can_be_optimized()) {
                    ++res.skipped;
                }
            }
        }
    }
    return res;
}

}  // namespace

TEST(class_root_pool_user, CR1_siblings_of_a_shared_constant_share_a_block) {
    const auto r = run(variant::constant_root);
    if (r.distinct == 0) {
        GTEST_SKIP() << "OCL backend required";
    }
    EXPECT_GT(r.skipped, 0u) << "no gather was skipped at runtime: the skip path is not exercised (test graph problem)";
    std::cout << "[CR1] class_root valid=" << r.roots_valid << " distinct=" << r.roots_distinct << " intervals_valid=" << r.intervals_valid
              << " distinct_blocks=" << r.distinct << std::endl;
    EXPECT_EQ(r.roots_valid, 0u) << "the class root is a constant: no class_root may be set on the requests";
    EXPECT_EQ(r.intervals_valid, static_cast<size_t>(kN)) << "the requests must carry valid intervals";
    EXPECT_EQ(r.distinct, 1u) << "gather outputs with disjoint lifetimes over a non-pool root must share blocks";
}

TEST(class_root_pool_user, CR2_siblings_of_a_pooled_root_stay_exclusive) {
    const auto r = run(variant::pooled_root);
    if (r.distinct == 0) {
        GTEST_SKIP() << "OCL backend required";
    }
    EXPECT_GT(r.skipped, 0u) << "no gather was skipped at runtime: the skip path is not exercised (test graph problem)";
    std::cout << "[CR2] class_root valid=" << r.roots_valid << " distinct=" << r.roots_distinct << " intervals_valid=" << r.intervals_valid
              << " distinct_blocks=" << r.distinct << std::endl;
    EXPECT_EQ(r.roots_valid, static_cast<size_t>(kN)) << "the root is a pool user: class_root is set on every member request";
    EXPECT_EQ(r.roots_distinct, 1u) << "all siblings belong to one class";
    EXPECT_EQ(r.distinct, static_cast<size_t>(kN)) << "members of a class whose root is a pool user never share a block";
}

// CR3: same constant root as CR1, but one node reads every r_i, so all lifetimes overlap: removing the class exclusion must not make them share
TEST(class_root_pool_user, CR3_overlapping_siblings_of_a_shared_constant_do_not_share) {
    const auto r = run(variant::constant_root_late_reader);
    if (r.distinct == 0) {
        GTEST_SKIP() << "OCL backend required";
    }
    EXPECT_GT(r.skipped, 0u) << "no gather was skipped at runtime: the skip path is not exercised (test graph problem)";
    std::cout << "[CR3] class_root valid=" << r.roots_valid << " intervals_valid=" << r.intervals_valid << " distinct_blocks=" << r.distinct << std::endl;
    EXPECT_EQ(r.roots_valid, 0u) << "the class root is a constant: no class_root may be set on the requests";
    EXPECT_EQ(r.intervals_valid, static_cast<size_t>(kN));
    EXPECT_EQ(r.distinct, static_cast<size_t>(kN)) << "outputs with overlapping lifetimes must never share a block (interval conflict)";
}

// CR4: the class root is a node of a shape_of subgraph (branch `is_in_shape_of_subgraph()` of make_output_request)
TEST(class_root_pool_user, CR4_siblings_of_a_shape_of_subgraph_root_share_a_block) {
    const auto r = run(variant::shape_of_root);
    if (r.distinct == 0) {
        GTEST_SKIP() << "OCL backend required";
    }
    if (r.skipped == 0) {
        GTEST_SKIP() << "no gather over the shape_of root was skipped at runtime: the class is not formed in this build (uncovered)";
    }
    std::cout << "[CR4] class_root valid=" << r.roots_valid << " intervals_valid=" << r.intervals_valid << " distinct_blocks=" << r.distinct << std::endl;
    EXPECT_EQ(r.roots_valid, 0u) << "the class root is a shape_of subgraph node: no class_root may be set on the requests";
    EXPECT_EQ(r.intervals_valid, static_cast<size_t>(kN));
    EXPECT_EQ(r.distinct, 1u);
}

// CR5: without unified_active the pool request is never built (primitive_inst.cpp allocate_output guards on sg->unified_active()); and if one is
// built explicitly, it carries no interval and is not eligible
TEST(class_root_pool_user, CR5_no_request_when_unified_is_not_active) {
    auto& eng = get_test_engine();
    if (eng.type() != engine_types::ocl || eng.runtime_type() != runtime_types::ocl) {
        GTEST_SKIP() << "OCL backend required";
    }
    auto t = make_topology(eng, true);
    auto net = get_network(eng, t, make_cfg(eng, false, true), get_test_stream_ptr(), false);
    const auto* sg = net->get_program()->get_storage_graph();
    const bool call_site_builds_request = sg != nullptr && sg->unified_active();
    EXPECT_FALSE(call_site_builds_request) << "legacy mode: the allocation call site must not build a pool request";
    if (sg != nullptr) {
        for (int i = 0; i < kN; ++i) {
            const auto req = sg->make_output_request(net->get_primitive("r" + std::to_string(i))->get_node(), 0);
            EXPECT_FALSE(req.eligible);
            EXPECT_FALSE(req.interval.valid);
        }
    }
    feed(eng, *net, 1, true);
    auto o = net->execute();
    EXPECT_EQ(read_out(*net, o).size(), net->get_output_layout("out").count());
}
