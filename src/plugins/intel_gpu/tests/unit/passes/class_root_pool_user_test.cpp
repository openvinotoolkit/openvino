// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// unified_pool: the same-storage-class exclusion of the pool (pool_request::class_root) only applies when the class root is itself a pool user.
//
//   CR1  N runtime-skippable gathers over ONE shared constant (data, never pooled) have disjoint lifetimes and may share a pool block
//   CR2  counter example: when the shared dep0 is a pooled compute node (the class root is a pool user), the same siblings stay mutually exclusive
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
topology make_topology(engine& eng, bool dep0_is_data) {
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
    return t;
}

void feed(engine& e, network& n, int round, bool dep0_is_data) {
    if (!dep0_is_data) {
        n.set_input_data("din", [&] {
            auto m = dict_mem(e);
            return m;
        }());
    }
    for (int i = 0; i < kN; ++i) {
        const bool skip = round > 0 && ((i + round) % 2 == 0);  // round 0: every gather executes
        auto m = e.allocate_memory(layout{ov::PartialShape{kRows}, data_types::i32, format::bfyx});
        std::vector<int32_t> v(kRows);
        for (int k = 0; k < kRows; ++k) {
            v[k] = skip ? k : (kRows - 1 - k);
        }
        set_values(m, v);
        n.set_input_data("idx_in" + std::to_string(i), m);
    }
}

std::vector<float> read_out(network& n, const std::map<primitive_id, network_output>& outs) {
    auto m = outs.at("out").get_memory();
    const size_t cnt = n.get_output_layout("out").count();
    std::vector<float> r(cnt);
    mem_lock<float> l(m, get_test_stream());
    for (size_t i = 0; i < cnt; ++i) {
        r[i] = l[i];
    }
    return r;
}

// returns the number of distinct buffers among the outputs of r_i in round 0 (all gathers execute)
size_t run(bool dep0_is_data, size_t* skipped_seen, size_t* roots_valid = nullptr, size_t* roots_distinct = nullptr, size_t* intervals_valid = nullptr) {
    auto& eng = get_test_engine();
    if (eng.type() != engine_types::ocl || eng.runtime_type() != runtime_types::ocl) {
        return 0;
    }
    auto t1 = make_topology(eng, dep0_is_data);
    auto t2 = make_topology(eng, dep0_is_data);
    auto net = get_network(eng, t1, make_cfg(eng, true, true), get_test_stream_ptr(), false);
    auto ref = get_network(eng, t2, make_cfg(eng, false, false), get_test_stream_ptr(), false);
    size_t distinct = 0;
    *skipped_seen = 0;
    {
        const auto* sg = net->get_program()->get_storage_graph();
        EXPECT_TRUE(sg != nullptr && sg->unified_active()) << "unified_pool must be active";
        std::set<uint64_t> roots;
        size_t valid = 0, iv_valid = 0;
        for (int i = 0; i < kN && sg != nullptr; ++i) {
            const auto req = sg->make_output_request(net->get_primitive("r" + std::to_string(i))->get_node(), 0);
            if (req.class_root.valid()) {
                ++valid;
                roots.insert(req.class_root.raw);
            }
            iv_valid += req.interval.valid ? 1 : 0;
        }
        if (roots_valid) *roots_valid = valid;
        if (roots_distinct) *roots_distinct = roots.size();
        if (intervals_valid) *intervals_valid = iv_valid;
    }
    for (int round = 0; round < 6; ++round) {
        feed(eng, *net, round, dep0_is_data);
        feed(eng, *ref, round, dep0_is_data);
        auto o = net->execute();
        auto ro = ref->execute();
        EXPECT_EQ(read_out(*net, o), read_out(*ref, ro)) << "round " << round << ": output differs from the pool-off reference";
        if (round == 0) {
            std::set<const void*> handles;
            for (int i = 0; i < kN; ++i) {
                auto r = net->get_primitive("r" + std::to_string(i));
                EXPECT_FALSE(r->can_be_optimized()) << "r" << i << " must execute in round 0";
                handles.insert(r->output_memory_ptr()->buffer_ptr());
            }
            distinct = handles.size();
        } else {
            for (int i = 0; i < kN; ++i) {
                if (net->get_primitive("r" + std::to_string(i))->can_be_optimized()) {
                    ++*skipped_seen;
                }
            }
        }
    }
    return distinct;
}

}  // namespace

TEST(class_root_pool_user, CR1_siblings_of_a_shared_constant_share_a_block) {
    size_t skipped = 0, rv = 0, rd = 0, iv = 0;
    const size_t distinct = run(true, &skipped, &rv, &rd, &iv);
    if (distinct == 0) {
        GTEST_SKIP() << "OCL backend required";
    }
    EXPECT_GT(skipped, 0u) << "no gather was skipped at runtime: the skip path is not exercised (test graph problem)";
    std::cout << "[CR1] class_root valid=" << rv << " distinct=" << rd << " intervals_valid=" << iv << " distinct_blocks=" << distinct << std::endl;
    EXPECT_EQ(rv, 0u) << "the class root is a constant: no class_root may be set on the requests";
    EXPECT_EQ(iv, static_cast<size_t>(kN)) << "the requests must carry valid intervals";
    EXPECT_LE(distinct, static_cast<size_t>(kN / 2)) << "gather outputs with disjoint lifetimes over a non-pool root must share blocks";
}

TEST(class_root_pool_user, CR2_siblings_of_a_pooled_root_stay_exclusive) {
    size_t skipped = 0, rv = 0, rd = 0, iv = 0;
    const size_t distinct = run(false, &skipped, &rv, &rd, &iv);
    if (distinct == 0) {
        GTEST_SKIP() << "OCL backend required";
    }
    EXPECT_GT(skipped, 0u) << "no gather was skipped at runtime: the skip path is not exercised (test graph problem)";
    std::cout << "[CR2] class_root valid=" << rv << " distinct=" << rd << " intervals_valid=" << iv << " distinct_blocks=" << distinct << std::endl;
    EXPECT_EQ(rv, static_cast<size_t>(kN)) << "the root is a pool user: class_root is set on every member request";
    EXPECT_EQ(rd, 1u) << "all siblings belong to one class";
    EXPECT_EQ(distinct, static_cast<size_t>(kN)) << "members of a class whose root is a pool user never share a block";
}
