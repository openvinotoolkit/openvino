// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// AdaLN-style "Pattern A" whose lifetimes are decided by the scheduler, not by data dependencies.
//
// N gathers read the SAME small tables / indices (global inputs only, no edge to the main data path); gather i is consumed by block i of a chain:
//
//        D (data), idx (input) --> g_0 ... g_{N-1}                    (nothing orders them against the chain)
//        g_i --> r_i = reduce(g_i)
//        x --> softmax --> e_0 = . + r_0 --> softmax --> e_1 = . + r_1 --> ... --> out
//
// A topological order is free to place every g_i before the chain (the BFS processing order does exactly that), so all outputs are alive at
// once and the memory pool cannot reuse them. sink_expanding_producers (in_order only) moves each g_i right before its consumer.
//
//   SG1  in_order: every g_i is scheduled right before its consumer e_i, the processing order stays topological
//   SG2  in_order + unified_pool: the g_i outputs, which are no longer simultaneously alive, share pool blocks
//   SG3  the results are identical to the pool-off / legacy reference
//   SG4  out_of_order: the pass does not run, the BFS order is kept (the gathers stay far from their consumers)
//
// class_root_pool_user_test (CR1..CR4) covers siblings whose disjoint / overlapping lifetimes are forced by data dependencies; this file
// covers the case where only the schedule decides.

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "alias_analysis.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/gather.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reduce.hpp"
#include "intel_gpu/primitives/softmax.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"
#include "program_node.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;
using ov::intel_gpu::MemoryOptMode;

namespace {

constexpr int kBlocks = 12;
constexpr int kDictRows = 8;
constexpr int kRows = 1024;  // gather output = kRows x kCols f32 = 8 MiB: far above the pass' size threshold and >> the gather inputs
constexpr int kCols = 2048;

ExecutionConfig make_cfg(engine& eng, QueueTypes q, bool unified) {
    ExecutionConfig c = get_test_default_config(eng);
    c.set_property(ov::intel_gpu::optimize_data(true));
    c.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    c.set_property(ov::intel_gpu::queue_type(q));
    c.set_property(ov::intel_gpu::memory_optimization_mode(unified ? MemoryOptMode::unified_pool : MemoryOptMode::legacy));
    c.set_property(ov::intel_gpu::enable_memory_pool(true));
    return c;
}

memory::ptr make_dict(engine& e) {
    auto m = e.allocate_memory(layout{ov::PartialShape{kDictRows, kCols}, data_types::f32, format::bfyx});
    std::vector<float> v(static_cast<size_t>(kDictRows) * kCols);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(i % 97) * 0.125f;
    }
    set_values(m, v);
    return m;
}

topology make_topology(engine& eng) {
    topology t;
    t.add(data("D", make_dict(eng)));
    t.add(input_layout("idx", layout{ov::PartialShape{kRows}, data_types::i32, format::bfyx}));
    t.add(input_layout("x", layout{ov::PartialShape{kRows, kCols}, data_types::f32, format::bfyx}));
    std::string h = "x";
    for (int i = 0; i < kBlocks; ++i) {
        const std::string s = std::to_string(i);
        // the gather only depends on global inputs
        t.add(gather("g" + s, input_info("D"), input_info("idx"), 0, 2, ov::Shape{}, 0, true));
        // The block consumes the gather through a reduce: an eltwise consumer would be fused into the gather kernel, which would put the gather
        // on the main chain. (The real model: the consumers are fused into fully_connected / rms / add instead and the gather stays independent.)
        t.add(reduce("r" + s, input_info("g" + s), reduce_mode::sum, {1}, true));
        // the main chain: a softmax (not fusable into its neighbours, so the chain stays a chain), then the block adds the reduced gather
        t.add(softmax("s" + s, input_info(h), 1));
        t.add(eltwise("e" + s, {input_info("s" + s), input_info("r" + s)}, eltwise_mode::sum));
        h = "e" + s;
    }
    t.add(activation("out", input_info(h), activation_func::abs));
    return t;
}

void feed(engine& e, network& n) {
    auto idx = e.allocate_memory(layout{ov::PartialShape{kRows}, data_types::i32, format::bfyx});
    std::vector<int32_t> iv(kRows);
    for (int k = 0; k < kRows; ++k) {
        iv[k] = (k * 3) % kDictRows;
    }
    set_values(idx, iv);
    n.set_input_data("idx", idx);

    auto x = e.allocate_memory(layout{ov::PartialShape{kRows, kCols}, data_types::f32, format::bfyx});
    std::vector<float> xv(static_cast<size_t>(kRows) * kCols);
    for (size_t i = 0; i < xv.size(); ++i) {
        xv[i] = static_cast<float>(i % 13) * 0.0625f - 0.3f;
    }
    set_values(x, xv);
    n.set_input_data("x", x);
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

// processing-order distance between gather g_i and the main-chain node that finally consumes it, i.e. the first user of r_i = reduce(g_i)
// (the eltwise e_i itself may be fused into another primitive and disappear from the program)
std::vector<int32_t> gather_to_consumer_distance(network& net) {
    auto& po = net.get_program()->get_processing_order();
    std::vector<int32_t> d;
    for (int i = 0; i < kBlocks; ++i) {
        auto& g = const_cast<program_node&>(net.get_primitive("g" + std::to_string(i))->get_node());
        auto& r = const_cast<program_node&>(net.get_primitive("r" + std::to_string(i))->get_node());
        int32_t first_user = INT32_MAX;
        for (const auto* u : r.get_users()) {
            first_user = std::min(first_user, po.get_processing_number(const_cast<program_node*>(u)));
        }
        d.push_back(first_user - po.get_processing_number(&g));
    }
    return d;
}

bool ocl_available() {
    auto& eng = get_test_engine();
    return eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl;
}

}  // namespace

TEST(sink_expanding_producers, SG1_gathers_are_scheduled_right_before_their_consumer) {
    if (!ocl_available()) {
        GTEST_SKIP() << "OCL backend required";
    }
    auto& eng = get_test_engine();
    auto t1 = make_topology(eng);
    auto net = get_network(eng, t1, make_cfg(eng, QueueTypes::in_order, true), get_test_stream_ptr(), false);
    EXPECT_TRUE(net->get_program()->get_processing_order().is_correct());
    const auto dist = gather_to_consumer_distance(*net);
    for (int i = 0; i < kBlocks; ++i) {
        EXPECT_LE(dist[i], 3) << "g" << i << " must be scheduled next to its consumer (g, r, e), distance=" << dist[i];
    }
}

TEST(sink_expanding_producers, SG2_sunk_gather_outputs_share_pool_blocks) {
    if (!ocl_available()) {
        GTEST_SKIP() << "OCL backend required";
    }
    auto& eng = get_test_engine();
    auto t1 = make_topology(eng);
    auto net = get_network(eng, t1, make_cfg(eng, QueueTypes::in_order, true), get_test_stream_ptr(), false);
    {
        const auto* sg = net->get_program()->get_storage_graph();
        ASSERT_TRUE(sg != nullptr && sg->unified_active()) << "unified_pool must be active";
    }
    feed(eng, *net);
    net->execute();
    std::set<const void*> handles;
    for (int i = 0; i < kBlocks; ++i) {
        auto g = net->get_primitive("g" + std::to_string(i));
        ASSERT_FALSE(g->can_be_optimized()) << "g" << i << " must execute";
        handles.insert(g->output_memory_ptr()->buffer_ptr());
    }
    std::cout << "[SG2] distinct gather output buffers: " << handles.size() << " of " << kBlocks << std::endl;
    // each g_i dies at its consumer e_i, right before g_{i+1} is born: one or two blocks serve all of them (N blocks without the pass)
    EXPECT_LE(handles.size(), 2u);
}

TEST(sink_expanding_producers, SG3_results_match_the_legacy_reference) {
    if (!ocl_available()) {
        GTEST_SKIP() << "OCL backend required";
    }
    auto& eng = get_test_engine();
    auto t1 = make_topology(eng);
    auto net = get_network(eng, t1, make_cfg(eng, QueueTypes::in_order, true), get_test_stream_ptr(), false);
    auto t2 = make_topology(eng);
    auto ref = get_network(eng, t2, make_cfg(eng, QueueTypes::out_of_order, false), get_test_stream_ptr(), false);
    for (int round = 0; round < 3; ++round) {
        feed(eng, *net);
        feed(eng, *ref);
        auto o = net->execute();
        auto ro = ref->execute();
        EXPECT_EQ(read_out(*net, o), read_out(*ref, ro)) << "round " << round;
    }
}

TEST(sink_expanding_producers, SG4_out_of_order_queue_keeps_the_bfs_order) {
    if (!ocl_available()) {
        GTEST_SKIP() << "OCL backend required";
    }
    auto& eng = get_test_engine();
    auto t1 = make_topology(eng);
    auto net = get_network(eng, t1, make_cfg(eng, QueueTypes::out_of_order, false), get_test_stream_ptr(), false);
    std::cout << "[SG4] effective queue type: " << (net->get_program()->get_config().get_queue_type() == QueueTypes::in_order ? "in_order" : "out_of_order")
              << std::endl;
    if (net->get_program()->get_config().get_queue_type() != QueueTypes::out_of_order) {
        GTEST_SKIP() << "the device forces an in-order queue (e.g. oneDNN is used): an out-of-order program cannot be built here";
    }
    EXPECT_TRUE(net->get_program()->get_processing_order().is_correct());
    const auto dist = gather_to_consumer_distance(*net);
    // BFS layering puts every depth-1 gather ahead of the chain: at least the later blocks' gathers are far from their consumers
    EXPECT_GT(*std::max_element(dist.begin(), dist.end()), 2) << "the pass must not run for an out-of-order queue";
}
