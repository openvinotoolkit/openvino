// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// C5: with enable_unbounded_onednn_sum_chain on, memory_dependency_pass::add_memory_dependency used to call get_reused_eltwmem_idx (and with it
// the unbounded reachability walk of get_add_fusing_type) for every (node, dependency) pair the oooq closure produces. After the F5 re-freeze the
// sum clause reads the frozen entry (get_reused_eltwmem_idx_post_freeze). These tests pin
//   (a) the number of reachability walks during prepare_memory_dependencies is O(sum candidates), independent of the graph size (Debug counter),
//   (b) post_freeze == live for every node,
//   (c) the restrictions are identical to those produced with the new call disabled (Debug test hook),
//   (d) the same for a graph whose sum dependency is a concat holder (reachability verdict "unmodeled").
// oneDNN is required (GTEST_SKIP otherwise; SKIP means "not covered").

#include "test_utils.h"

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/softmax.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"

#include "program_node.h"
#include "program_helpers.h"
#include "fully_connected_inst.h"
#include "concatenation_inst.h"
#include "pass_manager.h"
#include "program_wrapper.h"

#include <algorithm>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace cldnn;
using namespace ::tests;

#ifdef ENABLE_ONEDNN_FOR_GPU

namespace {

using fusing = onednn_eltwise_fusing_helpers;

ExecutionConfig make_cfg(engine& eng) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::enable_unbounded_onednn_sum_chain(true));
    return config;
}

memory::ptr const_mem(engine& eng, const ov::PartialShape& shape, float v) {
    auto m = eng.allocate_memory(layout{shape, data_types::f32, format::bfyx});
    mem_lock<float> l(m, get_test_stream());
    for (size_t i = 0; i < l.size(); i++)
        l[i] = v;
    return m;
}

void add_fc(topology& t, engine& eng, const std::string& id, const std::string& in, int64_t ofm, int64_t ifm) {
    t.add(data(id + "_w", const_mem(eng, ov::PartialShape{ofm, ifm}, 0.01f)));
    t.add(fully_connected(id, input_info(in), id + "_w"));
}

// returns the id of the last activation
std::string add_act_chain(topology& t, const std::string& prefix, const std::string& src, int depth) {
    std::string cur = src;
    for (int i = 0; i < depth; i++) {
        const std::string id = prefix + "_a" + std::to_string(i);
        t.add(activation(id, input_info(cur), (i % 2) ? activation_func::abs : activation_func::relu));
        cur = id;
    }
    return cur;
}

// B residual blocks; block b: S_b (2 users: the first chain activation and the fused sum) -> D activations -> FC p_b, res_b = p_b + S_b.
// S_{b+1} = res_b. Sum candidates: B.
topology make_plain_topology(engine& eng, int blocks, int depth) {
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{16, 32}, data_types::f32, format::bfyx}));
    add_fc(t, eng, "s0", "in", 32, 32);
    std::string s = "s0";
    for (int b = 0; b < blocks; b++) {
        const std::string pre = "b" + std::to_string(b);
        const auto last = add_act_chain(t, pre, s, depth);
        add_fc(t, eng, pre + "_p", last, 32, 32);
        t.add(eltwise(pre + "_res", input_info(pre + "_p"), input_info(s), eltwise_mode::sum));
        s = pre + "_res";
    }
    t.add(softmax("out", input_info(s), 1));
    return t;
}

// Negative variant: the sum dependency is a concat holder. S_b = concat(act(prev), act(prev)); res_b = p_b + S_b; prev_{b+1} = FC(res_b) (2k -> k).
[[maybe_unused]] topology make_concat_topology(engine& eng, int blocks, int depth) {
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{16, 32}, data_types::f32, format::bfyx}));
    std::string prev = "in";
    for (int b = 0; b < blocks; b++) {
        const std::string pre = "c" + std::to_string(b);
        t.add(activation(pre + "_ta", input_info(prev), activation_func::relu));
        t.add(activation(pre + "_tb", input_info(prev), activation_func::abs));
        t.add(concatenation(pre + "_S", {input_info(pre + "_ta"), input_info(pre + "_tb")}, 1));
        const auto last = add_act_chain(t, pre, pre + "_S", depth);
        add_fc(t, eng, pre + "_p", last, 64, 64);
        t.add(eltwise(pre + "_res", input_info(pre + "_p"), input_info(pre + "_S"), eltwise_mode::sum));
        add_fc(t, eng, pre + "_sq", pre + "_res", 32, 64);
        prev = pre + "_sq";
    }
    t.add(softmax("out", input_info(prev), 1));
    return t;
}

size_t count_frozen_sums(program& prog) {
    size_t n = 0;
    for (const auto* node : prog.get_processing_order()) {
        for (const auto& e : node->get_fused_primitives_onednn()) {
            if (e.op_type == onednn_post_op_type::sum || e.op_type == onednn_post_op_type::optimized_sum) {
                n++;
                break;
            }
        }
    }
    return n;
}

// Restrictions by node id (uids differ between programs): same content as program::get_memory_dependencies_string() with uids mapped to ids.
[[maybe_unused]] std::string memdeps_by_id(program& prog) {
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

#define SKIP_IF_NO_IMMAD()                                                              \
    if (!get_test_engine().get_device_info().supports_immad)                            \
        GTEST_SKIP() << "oneDNN sum post-op requires supports_immad (not covered)";

}  // namespace

struct complexity_param {
    int blocks;
    int depth;
};

class sum_chain_compile_complexity : public ::testing::TestWithParam<complexity_param> {};

// (b) in every build
TEST_P(sum_chain_compile_complexity, post_freeze_equals_live) {
    SKIP_IF_NO_IMMAD();
    auto& eng = get_test_engine();
    const auto prm = GetParam();
    auto prog = program::build_program(eng, make_plain_topology(eng, prm.blocks, prm.depth), make_cfg(eng), false, false);
    ASSERT_NE(prog, nullptr);
    ASSERT_EQ(count_frozen_sums(*prog), static_cast<size_t>(prm.blocks)) << "every block must keep its frozen in-place sum";
    for (const auto* node : prog->get_processing_order()) {
        EXPECT_EQ(fusing::get_reused_eltwmem_idx_post_freeze(*node), fusing::get_reused_eltwmem_idx(*node)) << node->id();
    }
}

#ifndef NDEBUG
// (a) + (c)
TEST_P(sum_chain_compile_complexity, walks_are_linear_in_candidates_and_restrictions_unchanged) {
    SKIP_IF_NO_IMMAD();
    auto& eng = get_test_engine();
    const auto prm = GetParam();

    std::string with_new, with_live;
    uint64_t calls_new = 0, calls_live = 0;
    size_t sums = 0;
    for (const bool disable_new : {false, true}) {
        fusing::debug_set_post_freeze_disabled(disable_new);
        auto prog = program::build_program(eng, make_plain_topology(eng, prm.blocks, prm.depth), make_cfg(eng), false, false);
        ASSERT_NE(prog, nullptr);
        sums = count_frozen_sums(*prog);
        ASSERT_EQ(sums, static_cast<size_t>(prm.blocks));
        const uint64_t before = fusing::debug_reachability_sum_verdict_calls();
        program_wrapper::prepare_memory_dependencies(*prog);
        const uint64_t calls = fusing::debug_reachability_sum_verdict_calls() - before;
        (disable_new ? with_live : with_new) = memdeps_by_id(*prog);
        (disable_new ? calls_live : calls_new) = calls;
    }
    fusing::debug_set_post_freeze_disabled(false);

    std::cout << "[C5] B=" << prm.blocks << " D=" << prm.depth << " nodes~" << prm.blocks * (prm.depth + 3) << " sum_candidates=" << sums
              << " walks(post_freeze)=" << calls_new << " walks(live)=" << calls_live << std::endl;
    // measured: 5 walks per candidate (basic_memory_dependencies, class census), independent of B and D; c = 6 leaves headroom but is far
    // from the live count, which grows with the number of (node, sum writer) pairs of the oooq closure (92 at B=8, 752 at B=32) and each walk
    // costs O(D).
    EXPECT_LE(calls_new, 6 * sums);
    // the test discriminates: the live path walks more than twice as often
    EXPECT_GT(calls_live, 2 * calls_new);
    EXPECT_EQ(with_new, with_live) << "restrictions differ between post_freeze and live";
}

// (d) concat holder as the sum dependency: verdict unmodeled, restrictions still identical
class sum_chain_compile_complexity_concat : public ::testing::TestWithParam<int> {};

TEST_P(sum_chain_compile_complexity_concat, concat_owner_restrictions_unchanged) {
    SKIP_IF_NO_IMMAD();
    auto& eng = get_test_engine();
    const complexity_param prm{4, GetParam()};
    const int blocks = prm.blocks;
    std::string with_new, with_live;
    for (const bool disable_new : {false, true}) {
        fusing::debug_set_post_freeze_disabled(disable_new);
        auto prog = program::build_program(eng, make_concat_topology(eng, blocks, prm.depth), make_cfg(eng), false, false);
        ASSERT_NE(prog, nullptr);
        auto& holder = prog->get_node("c0_S");
        ASSERT_TRUE(holder.is_type<concatenation>());
        std::cout << "[C5-concat] B=" << blocks << " D=" << prm.depth << " holder_cbo=" << holder.can_be_optimized()
                  << " frozen_sums=" << count_frozen_sums(*prog) << std::endl;
        for (const auto* node : prog->get_processing_order()) {
            EXPECT_EQ(fusing::get_reused_eltwmem_idx_post_freeze(*node), fusing::get_reused_eltwmem_idx(*node)) << node->id();
        }
        (disable_new ? with_live : with_new) = memdeps_by_id(*prog);
    }
    fusing::debug_set_post_freeze_disabled(false);
    EXPECT_EQ(with_new, with_live);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         sum_chain_compile_complexity_concat,
                         ::testing::Values(25, 64, 256),
                         [](const ::testing::TestParamInfo<int>& info) {
                             return "D" + std::to_string(info.param);
                         });
#endif  // NDEBUG

INSTANTIATE_TEST_SUITE_P(smoke,
                         sum_chain_compile_complexity,
                         ::testing::Values(complexity_param{8, 25},
                                           complexity_param{8, 64},
                                           complexity_param{8, 256},
                                           complexity_param{32, 25},
                                           complexity_param{32, 64},
                                           complexity_param{32, 256}),
                         [](const ::testing::TestParamInfo<complexity_param>& info) {
                             return "B" + std::to_string(info.param.blocks) + "_D" + std::to_string(info.param.depth);
                         });

#endif  // ENABLE_ONEDNN_FOR_GPU
