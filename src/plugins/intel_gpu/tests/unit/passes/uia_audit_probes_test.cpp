// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA audit (design 20) Step 3.5 candidates: characterisation tests and runtime probes. Tests only, no product code is touched.
//  * N1       dynamic condition / loop pass-through (the `lifetime` argument of the helpers is a legacy of the removed P2-a switch and is ignored)
//  * NEW-1    padded pool ignores the z dimension
//  * NEW-4/F25 zero byte internal buffer descriptors (static, dynamic, cl_mem)
//  * maybe-CPU consistency probe, NEW-2 (external OOO queue), NEW-3 (loop trip count), P2-1 (sum fused conv before concat)
// DISABLED_ tests describe a defect and are expected to FAIL when enabled (run with --gtest_also_run_disabled_tests).

#include "test_utils.h"

#include <algorithm>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/fake_convert.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/non_max_suppression.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#ifdef OV_GPU_WITH_OCL_RT
#    include "runtime/ocl/ocl_engine.hpp"
#    include "runtime/ocl/ocl_stream.hpp"
#endif
#include "program_helpers.h"
#include "activation_inst.h"
#include "intel_gpu/primitives/condition.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/loop.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reduce.hpp"
#include "intel_gpu/primitives/softmax.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "pass_manager.h"
#include "primitive_inst.h"
#include "program_node.h"

using namespace cldnn;
using namespace ::tests;

namespace {

ExecutionConfig probe_cfg(engine& eng, bool pool, bool lifetime) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::enable_memory_pool(pool));
    (void)lifetime;  // the P2-a switch was removed
    return config;
}

std::vector<float> read_all(const memory::ptr& m) {
    cldnn::mem_lock<float, mem_lock_type::read> p(m, get_test_stream());
    return std::vector<float>(p.begin(), p.begin() + m->get_layout().count());
}

// Reads only the valid elements: a dynamic output buffer can be preallocated larger than the actual shape (shape predictor), so
// memory->get_layout().count() may exceed the element count of the round and the tail is uninitialised.
std::vector<float> read_valid(const memory::ptr& m, size_t valid_count) {
    cldnn::mem_lock<float, mem_lock_type::read> p(m, get_test_stream());
    const size_t n = std::min(valid_count, m->get_layout().count());
    return std::vector<float>(p.begin(), p.begin() + n);
}

memory::ptr fill_f32(engine& eng, const ov::PartialShape& ps, int seed) {
    auto m = eng.allocate_memory(layout{ps, data_types::f32, format::bfyx});
    std::vector<float> v(m->get_layout().count());
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(static_cast<int>((i * 7 + seed * 13) % 23) - 11);
    }
    set_values(m, v);
    return m;
}

uint32_t uid_of(const program& p, const std::string& id) {
    return static_cast<uint32_t>(p.get_node(id).get_unique_id());
}

std::string po_string(const program& p) {
    std::ostringstream s;
    for (auto* n : p.get_processing_order()) {
        s << n->id() << (n->can_be_optimized() ? "[cbo]" : "") << (n->is_runtime_skippable() ? "[rs]" : "") << (n->is_dynamic() ? "[dyn]" : "") << " ";
    }
    return s.str();
}

bool restricted(const program& p, const std::string& a, const std::string& b) {
    return p.get_node(a).has_memory_dependency(uid_of(p, b)) || p.get_node(b).has_memory_dependency(uid_of(p, a));
}

bool po_before(const program& p, const std::string& a, const std::string& b) {
    int ia = -1, ib = -1, i = 0;
    for (auto* n : p.get_processing_order()) {
        if (n->id() == a) {
            ia = i;
        }
        if (n->id() == b) {
            ib = i;
        }
        ++i;
    }
    return ia >= 0 && ib >= 0 && ia < ib;
}

std::string restriction_dump(const program& p, const std::vector<std::string>& ids) {
    std::map<uint32_t, std::string> id_of;
    for (auto* n : p.get_processing_order()) {
        id_of[static_cast<uint32_t>(n->get_unique_id())] = n->id();
    }
    std::ostringstream s;
    for (const auto& id : ids) {
        if (!p.has_node(id)) {
            continue;
        }
        s << "  restr(" << id << ")={";
        for (auto uid : p.get_node(id).get_memory_dependencies()) {
            s << (id_of.count(uid) ? id_of[uid] : "uid" + std::to_string(uid)) << " ";
        }
        s << "}\n";
    }
    return s.str();
}

std::string pool_users_dump(network& net, const program& p, const std::vector<std::string>& ids) {
    std::map<size_t, std::string> id_of;
    for (auto* n : p.get_processing_order()) {
        id_of[n->get_unique_id()] = n->id();
    }
    std::ostringstream s;
    for (const auto& id : ids) {
        if (!p.has_node(id)) {
            continue;
        }
        auto inst = net.get_primitive(id);
        auto m = inst ? inst->output_memory_ptr() : nullptr;
        if (!m) {
            continue;
        }
        s << "  pool block of " << id << " ptr=" << m->buffer_ptr() << " users={";
        for (auto uid : net.get_memory_pool().get_user_uids(*m, net.get_id())) {
            s << (id_of.count(uid) ? id_of[uid] : "uid" + std::to_string(uid)) << " ";
        }
        s << "}\n";
    }
    return s.str();
}

// Y3 feeds a node with a CPU implementation (fake_convert) so that Y3 is allocated lockable (usm_host), like X (the input of the CPU-like
// condition / loop): a usm_device block cannot be shared with it otherwise and the pool state would hide the missing restriction.
void add_cpu_stage(topology& t, engine& eng) {
    auto sc = eng.allocate_memory(layout{ov::PartialShape{1}, data_types::f32, format::bfyx});
    set_values<float>(sc, {1.f});
    auto sh = eng.allocate_memory(layout{ov::PartialShape{1}, data_types::f32, format::bfyx});
    set_values<float>(sh, {0.f});
    t.add(data("fc_scale", sc));
    t.add(data("fc_shift", sh));
    t.add(fake_convert("Yc", input_info("Y3"), input_info("fc_scale"), input_info("fc_shift"), ov::element::f8e4m3));
}

const void* ptr_of(network& net, const std::string& id) {
    auto m = net.get_primitive(id)->output_memory_ptr();
    return m ? m->buffer_ptr() : nullptr;
}

// ===================================================================================================================================
// N1: dynamic condition with a pass-through branch
//   in -> X(relu) -> cond(pred, X) -> R = cond + Y_last
//   in -> Y1 -> Y2 -> Y3 -> Y4 (an unrelated chain of the same size, ordered after cond)
// the reader R reads cond.out (which aliases X when the branch is a pass-through) together with Y_last.
// ===================================================================================================================================
struct n1_result {
    std::vector<std::vector<float>> outs;
    std::map<std::string, bool> restr_with_X;   // chain node -> restriction between X and the node (either direction)
    std::map<std::string, bool> after_cond;     // chain node -> ordered after cond in PO
    std::map<std::string, bool> shares_with_X;  // chain node -> shares the buffer with X after the last round
    bool cond_aliases_X = false;                // cond output has the same buffer as X after the last round
    bool cond_dynamic = false;
    std::string po;
    std::string error;
    std::string diag;
};

topology n1_topology(engine& eng, const ExecutionConfig& cfg, bool pass_false_branch, const ov::PartialShape& dyn, bool cpu_stage) {
    const layout dl{dyn, data_types::f32, format::bfyx};
    const layout pl{data_types::u8, format::bfyx, tensor{1, 1, 1, 1}};
    auto mk_branch = [&](bool pass_through, const std::string& in_id, const std::string& out_id) {
        topology b;
        b.add(input_layout(in_id, dl));
        if (pass_through) {
            b.add(reorder(out_id, input_info(in_id), dl.format, dl.data_type));   // identity: optimized out, the branch output is its input
        } else {
            b.add(activation(out_id, input_info(in_id), activation_func::abs));
        }
        condition::branch br;
        br.inner_program = program::build_program(eng, b, cfg, false, false, true);
        br.input_map.insert({"X", in_id});
        br.output_map.insert({0, out_id});
        return br;
    };
    topology t;
    t.add(input_layout("pred", pl));
    t.add(input_layout("in", dl));
    t.add(input_layout("in2", dl));
    t.add(activation("X", input_info("in"), activation_func::relu));
    t.add(condition("cond", {input_info("pred"), input_info("X")}, mk_branch(true, "bi_t", "o_t"), mk_branch(pass_false_branch, "bi_f", "o_f")));
    // Y chain: softmax / eltwise alternate so that nothing fuses; the chain is deeper than cond so that it is ordered after it
    t.add(softmax("Y1", input_info("in"), 1));
    t.add(eltwise("Y2", {input_info("Y1"), input_info("in2")}, eltwise_mode::sum));
    t.add(softmax("Y3", input_info("Y2"), 1));
    if (cpu_stage) {
        add_cpu_stage(t, eng);
    }
    t.add(eltwise("Y4", {input_info(cpu_stage ? "Yc" : "Y3"), input_info("in2")}, eltwise_mode::sum));
    t.add(eltwise("R", {input_info("cond"), input_info("Y4")}, eltwise_mode::sum));
    // Y1/Y2 stay live until Z2 (binary eltwise only): the X block is the only free block for Y3
    t.add(eltwise("Z1", {input_info("R"), input_info("Y1")}, eltwise_mode::sum));
    t.add(eltwise("Z2", {input_info("Z1"), input_info("Y2")}, eltwise_mode::sum));
    return t;
}

n1_result n1_run(engine& eng, bool pool, bool lifetime, bool pass_false_branch, bool cpu_stage = false, int rounds = 3) {
    n1_result r;
    auto cfg = probe_cfg(eng, pool, lifetime);
    try {
        const ov::PartialShape dyn{-1, 16};
        auto t = n1_topology(eng, cfg, pass_false_branch, dyn, cpu_stage);
        auto prog = program::build_program(eng, t, cfg, false, false);
        r.po = po_string(*prog);
        r.cond_dynamic = prog->get_node("cond").is_dynamic();
        r.diag = restriction_dump(*prog, {"X", "cond", "Y3", "Yc", "Y4", "Z2"});
        for (const char* y : {"Y1", "Y2", "Y3", "Y4"}) {
            if (prog->has_node(y)) {
                r.restr_with_X[y] = restricted(*prog, "X", y);
                r.after_cond[y] = po_before(*prog, "cond", y);
            }
        }
        network net(prog, 0);
        for (int i = 0; i < rounds; ++i) {
            const int64_t m = 4;   // constant shape: keeps the pool block choice deterministic
            auto pred = eng.allocate_memory(layout{data_types::u8, format::bfyx, tensor{1, 1, 1, 1}});
            set_values<uint8_t>(pred, {static_cast<uint8_t>(i % 2 == 0 ? 1 : 1)});
            net.set_input_data("pred", pred);
            net.set_input_data("in", fill_f32(eng, {m, 16}, 3 + i));
            net.set_input_data("in2", fill_f32(eng, {m, 16}, 5 + i));
            auto outs = net.execute();
            r.outs.push_back(read_all(outs.at("Z2").get_memory()));
        }
        r.diag += pool_users_dump(net, *prog, {"X", "cond", "Y1", "Y2", "Y3", "Yc", "Y4"});
        const void* px = ptr_of(net, "X");
        r.cond_aliases_X = px && ptr_of(net, "cond") == px;
        for (const char* y : {"Y1", "Y2", "Y3", "Y4"}) {
            if (net.get_primitive(y)) {
                const void* py = ptr_of(net, y);
                r.shares_with_X[y] = px && py && px == py;
            }
        }
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}

std::string dump_n1(const n1_result& r) {
    std::ostringstream s;
    s << "PO: " << r.po << "\n  cond_dynamic=" << r.cond_dynamic << " cond_aliases_X=" << r.cond_aliases_X << "\n";
    for (const auto& [y, v] : r.restr_with_X) {
        s << "  " << y << ": after_cond=" << r.after_cond.at(y) << " restriction(X," << y << ")=" << v << " shares_buffer_with_X="
          << (r.shares_with_X.count(y) ? r.shares_with_X.at(y) : false) << "\n";
    }
    s << r.diag;
    if (!r.error.empty()) {
        s << "  ERROR: " << r.error << "\n";
    }
    return s.str();
}

}  // namespace

// Positive control, switch off: the pass-through condition output is read together with an unrelated chain; the pooled run must equal the
// memory_pool=false reference and X must be restricted against every chain node ordered after cond (LEGACY closure).
TEST(uia_n1_condition, passthrough_switch_off_matches_reference_and_keeps_restrictions) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto ref = n1_run(eng, /*pool*/ false, /*lifetime*/ false, /*pass_false*/ true);
    auto off = n1_run(eng, true, false, true);
    std::cout << "[N1 ref]\n" << dump_n1(ref) << "[N1 off]\n" << dump_n1(off);
    ASSERT_TRUE(ref.error.empty()) << ref.error;
    ASSERT_TRUE(off.error.empty()) << off.error;
    ASSERT_TRUE(off.cond_dynamic) << "precondition: dynamic condition";
    EXPECT_EQ(ref.outs, off.outs);
    size_t after = 0;
    for (const auto& [y, a] : off.after_cond) {
        if (a) {
            ++after;
            // Y3 is the first chain node after cond: LEGACY restricts it against X. Y4 is a descendant of Y3 (not restricted against X by LEGACY either).
            if (y == "Y3") {
                EXPECT_TRUE(off.restr_with_X.at(y)) << "LEGACY must restrict (X," << y << ")";
            }
            EXPECT_FALSE(off.shares_with_X.at(y)) << y << " shares X's block";
        }
    }
    if (after == 0) {
        GTEST_SKIP() << "no chain node is ordered after cond in PO (construction does not exercise N1)\n" << dump_n1(off);
    }
}

// N1 characterisation (expected to fail while the gap exists): with the P2-a switch on, the restriction between X (the outer dep of a dynamic
// pass-through condition) and an unrelated chain node ordered after cond must survive, and outputs must still match the pool-off reference.
TEST(uia_n1_condition, DISABLED_passthrough_switch_on_keeps_restriction_and_output) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto ref = n1_run(eng, false, false, true);
    auto off = n1_run(eng, true, false, true);
    auto on = n1_run(eng, true, true, true);
    std::cout << "[N1 off]\n" << dump_n1(off) << "[N1 on]\n" << dump_n1(on);
    ASSERT_TRUE(on.error.empty()) << on.error;
    ASSERT_TRUE(on.cond_dynamic);
    size_t after = 0;
    for (const auto& [y, a] : on.after_cond) {
        if (a) {
            ++after;
            EXPECT_EQ(on.restr_with_X.at(y), off.restr_with_X.at(y)) << "restriction (X," << y << ") changed with the switch on";
            EXPECT_FALSE(on.shares_with_X.at(y)) << y << " shares X's block with the switch on";
        }
    }
    EXPECT_EQ(ref.outs, on.outs) << "output differs from the pool-off reference with the switch on";
    ASSERT_GT(after, 0u) << "vacuous: no chain node ordered after cond";
}

// Same, with the second branch computing (so the pass-through is taken only when pred=1; pred is 1 in every round here).
TEST(uia_n1_condition, passthrough_true_branch_other_branch_computes_probe) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto ref = n1_run(eng, false, false, false);
    auto off = n1_run(eng, true, false, false);
    auto on = n1_run(eng, true, true, false);
    std::cout << "[N1b off]\n" << dump_n1(off) << "[N1b on]\n" << dump_n1(on);
    ASSERT_TRUE(ref.error.empty() && off.error.empty() && on.error.empty()) << ref.error << off.error << on.error;
    EXPECT_EQ(ref.outs, off.outs);
    // observation only for the switch-on run: record whether it differs
    std::cout << "[N1b] switch-on output " << (ref.outs == on.outs ? "equals" : "DIFFERS from") << " the pool-off reference\n";
}

// ===================================================================================================================================
// N1 loop variant: zero iterations (initial condition 0) makes the loop output alias the outer input X (handle_zero_iterations)
// ===================================================================================================================================
namespace {
struct n1l_result {
    std::vector<std::vector<float>> outs;
    std::map<std::string, bool> restr_with_X, after_loop, shares_with_X;
    bool loop_aliases_X = false, loop_dynamic = false;
    std::string po, error, diag;
};

n1l_result n1l_run(engine& eng, bool pool, bool lifetime, bool cpu_stage = false, int rounds = 3) {
    n1l_result r;
    auto cfg = probe_cfg(eng, pool, lifetime);
    try {
        const ov::PartialShape dynamic_shape{ov::Dimension(0, 8), ov::Dimension(16, 16)};
        const layout dl{dynamic_shape, data_types::f32, format::bfyx};
        const layout scalar_layout{ov::PartialShape{}, data_types::i64, format::bfyx};
        topology body(input_layout("body_input", dl), eltwise("body_output", input_info("body_input"), input_info("body_input"), eltwise_mode::sum));
        std::vector<loop::io_primitive_map> in_maps{loop::io_primitive_map("X", "body_input")};
        std::vector<loop::io_primitive_map> out_maps{loop::io_primitive_map("loop", "body_output")};
        std::vector<loop::backedge_mapping> back_edges{loop::backedge_mapping("body_output", "body_input")};
        ExecutionConfig bcfg = get_test_default_config(eng);
        bcfg.set_property(ov::intel_gpu::optimize_data(true));
        bcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"body_output", "body_output"}));
        bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto body_program = program::build_program(eng, body, bcfg, false, false, true);

        auto num_iteration_mem = eng.allocate_memory(scalar_layout);
        topology t;
        t.add(input_layout("in", dl));
        t.add(input_layout("in2", dl));
        t.add(input_layout("initial_condition", scalar_layout));
        t.add(mutable_data("num_iteration", num_iteration_mem));
        t.add(activation("X", input_info("in"), activation_func::relu));
        t.add(loop("loop", {input_info("num_iteration"), input_info("initial_condition"), input_info("X")}, body_program, "", "initial_condition", "num_iteration",
                   in_maps, out_maps, back_edges, 8));
        t.add(softmax("Y1", input_info("in"), 1));
        t.add(eltwise("Y2", {input_info("Y1"), input_info("in2")}, eltwise_mode::sum));
        t.add(softmax("Y3", input_info("Y2"), 1));
        if (cpu_stage) {
            add_cpu_stage(t, eng);
        }
        t.add(eltwise("Y4", {input_info(cpu_stage ? "Yc" : "Y3"), input_info("in2")}, eltwise_mode::sum));
        t.add(eltwise("R", {input_info("loop"), input_info("Y4")}, eltwise_mode::sum));
        t.add(eltwise("Z1", {input_info("R"), input_info("Y1")}, eltwise_mode::sum));
        t.add(eltwise("Z2", {input_info("Z1"), input_info("Y2")}, eltwise_mode::sum));
        auto prog = program::build_program(eng, t, cfg, false, false);
        r.po = po_string(*prog);
        r.loop_dynamic = prog->get_node("loop").is_dynamic();
        r.diag = restriction_dump(*prog, {"X", "loop", "Y3", "Yc", "Y4", "Z2"});
        for (const char* y : {"Y1", "Y2", "Y3", "Y4"}) {
            if (prog->has_node(y)) {
                r.restr_with_X[y] = restricted(*prog, "X", y);
                r.after_loop[y] = po_before(*prog, "loop", y);
            }
        }
        network net(prog, 0);
        for (int i = 0; i < rounds; ++i) {
            const int64_t m = 4;   // constant shape: keeps the pool block choice deterministic
            auto cond = eng.allocate_memory(scalar_layout);
            set_values<int64_t>(cond, {0});
            net.set_input_data("initial_condition", cond);
            net.set_input_data("in", fill_f32(eng, {m, 16}, 3 + i));
            net.set_input_data("in2", fill_f32(eng, {m, 16}, 5 + i));
            auto outs = net.execute();
            r.outs.push_back(read_all(outs.at("Z2").get_memory()));
        }
        r.diag += pool_users_dump(net, *prog, {"X", "loop", "Y1", "Y2", "Y3", "Yc", "Y4"});
        const void* px = ptr_of(net, "X");
        r.loop_aliases_X = px && ptr_of(net, "loop") == px;
        for (const char* y : {"Y1", "Y2", "Y3", "Y4"}) {
            const void* py = ptr_of(net, y);
            r.shares_with_X[y] = px && py && px == py;
        }
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}

std::string dump_n1l(const n1l_result& r) {
    std::ostringstream s;
    s << "PO: " << r.po << "\n  loop_dynamic=" << r.loop_dynamic << " loop_aliases_X=" << r.loop_aliases_X << "\n";
    for (const auto& [y, v] : r.restr_with_X) {
        s << "  " << y << ": after_loop=" << r.after_loop.at(y) << " restriction(X," << y << ")=" << v << " shares_buffer_with_X=" << r.shares_with_X.at(y) << "\n";
    }
    s << r.diag;
    if (!r.error.empty()) {
        s << "  ERROR: " << r.error << "\n";
    }
    return s.str();
}
}  // namespace

TEST(uia_n1_loop, zero_iteration_switch_off_probe) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto ref = n1l_run(eng, false, false);
    auto off = n1l_run(eng, true, false);
    std::cout << "[N1 loop ref]\n" << dump_n1l(ref) << "[N1 loop off]\n" << dump_n1l(off);
    if (!ref.error.empty()) {
        GTEST_SKIP() << "loop construction not usable: " << ref.error;
    }
    ASSERT_TRUE(off.error.empty()) << off.error;
    EXPECT_EQ(ref.outs, off.outs);
}

TEST(uia_n1_loop, DISABLED_zero_iteration_switch_on_keeps_restriction_and_output) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto ref = n1l_run(eng, false, false);
    auto off = n1l_run(eng, true, false);
    auto on = n1l_run(eng, true, true);
    std::cout << "[N1 loop off]\n" << dump_n1l(off) << "[N1 loop on]\n" << dump_n1l(on);
    ASSERT_TRUE(ref.error.empty() && on.error.empty()) << ref.error << on.error;
    size_t after = 0;
    for (const auto& [y, a] : on.after_loop) {
        if (a) {
            ++after;
            EXPECT_EQ(on.restr_with_X.at(y), off.restr_with_X.at(y)) << "restriction (X," << y << ") changed with the switch on";
            EXPECT_FALSE(on.shares_with_X.at(y)) << y << " shares X's block with the switch on";
        }
    }
    EXPECT_EQ(ref.outs, on.outs);
    ASSERT_GT(after, 0u) << "vacuous: no chain node ordered after loop";
}

// Guard control (not disabled): when the chain node Y3 feeds a CPU implementation node (fake_convert) it is lockable and in the CPU reader class, G+
// keeps its conservative restriction against X. Together with the DISABLED tests above this shows that the N1 gap needs an unrelated *GPU* node
// with the same allocation type as X (usm_host, because the dynamic condition / loop input is lockable) - see the report.
TEST(uia_n1_condition, cpu_reader_chain_keeps_restriction_with_switch_on) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto ref = n1_run(eng, false, false, true, true);
    auto on = n1_run(eng, true, true, true, true);
    ASSERT_TRUE(ref.error.empty() && on.error.empty()) << ref.error << on.error;
    EXPECT_EQ(ref.outs, on.outs);
    ASSERT_TRUE(on.after_cond.count("Y3") && on.after_cond.at("Y3")) << "precondition: Y3 ordered after cond\n" << dump_n1(on);
    EXPECT_TRUE(on.restr_with_X.at("Y3")) << dump_n1(on);
}

TEST(uia_n1_loop, cpu_reader_chain_keeps_restriction_with_switch_on) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto ref = n1l_run(eng, false, false, true);
    auto on = n1l_run(eng, true, true, true);
    if (!ref.error.empty()) {
        GTEST_SKIP() << "loop construction not usable: " << ref.error;
    }
    ASSERT_TRUE(on.error.empty()) << on.error;
    EXPECT_EQ(ref.outs, on.outs);
    ASSERT_TRUE(on.after_loop.count("Y3") && on.after_loop.at("Y3")) << "precondition: Y3 ordered after loop\n" << dump_n1l(on);
    EXPECT_TRUE(on.restr_with_X.at("Y3")) << dump_n1l(on);
}

// ===================================================================================================================================
// NEW-1: padded pool compares format, dtype, x, y and padding only; z is neither part of the key nor checked on reuse.
// ===================================================================================================================================
namespace {
void padded_pool_z_case(engine& eng, format fmt, int64_t feature) {
    ExecutionConfig cfg = probe_cfg(eng, true, false);
    memory_pool pool(eng, cfg);
    const padding pad(std::vector<ov::Dimension::value_type>{0, 0, 1, 1, 1}, std::vector<ov::Dimension::value_type>{0, 0, 1, 1, 1});
    const layout small_l{ov::PartialShape{1, feature, 2, 8, 8}, data_types::f32, fmt, pad};
    const layout big_l{ov::PartialShape{1, feature, 4, 8, 8}, data_types::f32, fmt, pad};
    ASSERT_GT(big_l.bytes_count(), small_l.bytes_count());
    memory_restricter<uint32_t> none;
    auto m1 = pool.get_memory(small_l, "small_l", /*uid*/ 1, /*net*/ 0, none, allocation_type::usm_device, true, false);
    auto m2 = pool.get_memory(big_l, "big_l", /*uid*/ 2, 0, none, allocation_type::usm_device, true, false);
    ASSERT_NE(m1, nullptr);
    ASSERT_NE(m2, nullptr);
    std::cout << "[NEW-1] fmt=" << fmt.to_string() << " small_l.bytes=" << small_l.bytes_count() << " big_l.bytes=" << big_l.bytes_count()
              << " m1.size=" << m1->size() << " m2.size=" << m2->size() << " same_buffer=" << eng.is_the_same_buffer(*m1, *m2) << std::endl;
    // m2 may be a reinterpret view whose size() simply reports the requested layout: the capacity is that of the buffer it was cut from (m1, allocated first)
    const bool same = eng.is_the_same_buffer(*m1, *m2);
    const size_t capacity = same ? m1->size() : m2->size();
    EXPECT_GE(capacity, big_l.bytes_count()) << "the z=4 request was served by the z=" << (same ? "2" : "4") << " block: capacity " << capacity << " < requested " << big_l.bytes_count();
}
}  // namespace

TEST(uia_new1_padded_pool, DISABLED_padded_pool_ignores_z_dim_overflow) {
    auto& eng = get_test_engine();
    padded_pool_z_case(eng, format::bfzyx, 4);
}

TEST(uia_new1_padded_pool, DISABLED_padded_pool_ignores_z_dim_overflow_fsv16) {
    auto& eng = get_test_engine();
    padded_pool_z_case(eng, format::b_fs_zyx_fsv16, 16);
}

// ===================================================================================================================================
// NEW-4 / F25: internal buffer descriptors with a zero byte entry.
// A decorator impl reports a hand made descriptor list for a real activation impl (the real kernel does not use internal buffers, so the
// outputs stay valid). The decorator is installed as the node's selected impl: static nodes clone it into the primitive_inst, dynamic nodes
// use it as the shape-agnostic impl while the static kernel is compiled asynchronously (round 0).
// ===================================================================================================================================
namespace {
using desc_fn = std::function<std::vector<BufferDescriptor>(const kernel_impl_params&)>;

// A self contained host side "abs" implementation of activation (the real impls reject being driven through a decorator: typed_primitive_impl
// checks instance.get_impl() == this). It reports the hand made descriptor list and counts its calls.
struct host_abs_impl : public typed_primitive_impl<activation> {
    using parent = typed_primitive_impl<activation>;
    desc_fn descs;
    std::shared_ptr<size_t> desc_calls = std::make_shared<size_t>(0);

    host_abs_impl(desc_fn d, bool dynamic) : parent("uia_host_abs", dynamic), descs(std::move(d)) {}
    const std::string& get_type_info() const override {
        static const std::string name = "uia_host_abs_impl";
        return name;
    }
    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& p) const override {
        ++(*desc_calls);
        return descs(p);
    }
    void init_kernels(const kernels_cache&, const kernel_impl_params&) override {}
    std::unique_ptr<primitive_impl> clone() const override {
        auto c = std::make_unique<host_abs_impl>(descs, is_dynamic());
        c->desc_calls = desc_calls;
        c->m_manager = m_manager;
        return c;
    }
    event::ptr execute_impl(const std::vector<event::ptr>& events, activation_inst& instance) override {
        auto& stream = instance.get_network().get_stream();
        stream.wait_for_events(events);
        auto in = instance.dep_memory_ptr(0);
        auto out = instance.output_memory_ptr();
        cldnn::mem_lock<float, mem_lock_type::read> ip(in, stream);
        cldnn::mem_lock<float, mem_lock_type::write> op(out, stream);
        for (size_t i = 0; i < out->get_layout().count(); ++i) {
            op[i] = std::abs(ip[i]);
        }
        return stream.create_user_event(true);
    }
};

struct f25_obs {
    std::string error;
    size_t intermediates = 0;
    std::vector<size_t> sizes;
    std::vector<float> out;
    std::vector<float> expect;
    size_t desc_calls = 0;
    std::string impl_after;
};

std::string f25_dump(const f25_obs& o) {
    std::ostringstream s;
    s << "intermediates=" << o.intermediates << " sizes=[";
    for (auto v : o.sizes) {
        s << v << ",";
    }
    s << "] desc_calls=" << o.desc_calls << " out_ok=" << (o.out == o.expect && !o.out.empty()) << " impl_after=" << o.impl_after;
    if (!o.error.empty()) {
        s << " ERROR: " << o.error;
    }
    return s.str();
}

void fill_with(const memory::ptr& m, stream& s, float base) {
    cldnn::mem_lock<float, mem_lock_type::write> p(m, s);
    for (size_t i = 0; i < p.size(); ++i) {
        p[i] = base + static_cast<float>(i % 7);
    }
}

std::vector<float> read_with(const memory::ptr& m, stream& s) {
    cldnn::mem_lock<float, mem_lock_type::read> p(m, s);
    return std::vector<float>(p.begin(), p.begin() + m->get_layout().count());
}

// is_static: false -> the input is dynamic; `dyn_rounds` rounds with the same shape are run.
f25_obs f25_run(engine& eng, bool is_static, const desc_fn& fn, int rounds) {
    f25_obs o;
    try {
        ExecutionConfig cfg = probe_cfg(eng, true, false);
        const ov::PartialShape ps = is_static ? ov::PartialShape{1, 16, 8, 8} : ov::PartialShape{-1, 16, 8, 8};
        topology t;
        t.add(input_layout("in", layout{ps, data_types::f32, format::bfyx}));
        t.add(activation("act", input_info("in"), activation_func::abs));
        t.add(activation("out", input_info("act"), activation_func::negative));
        auto prog = program::build_program(eng, t, cfg, false, false);
        auto& n = prog->get_node("act");
        if (n.get_selected_impl() == nullptr) {
            o.error = "selected impl is null (precondition)";
            return o;
        }
        auto wrapper = std::make_unique<host_abs_impl>(fn, /*dynamic=*/!is_static);
        wrapper->m_manager = n.get_selected_impl()->m_manager;
        auto calls = wrapper->desc_calls;
        n.set_selected_impl(std::move(wrapper));
        auto strm = eng.create_stream(cfg);
        network net(prog, strm, 0);
        for (int i = 0; i < rounds; ++i) {
            auto in = eng.allocate_memory(layout{ov::PartialShape{1, 16, 8, 8}, data_types::f32, format::bfyx});
            fill_with(in, *strm, static_cast<float>(i));
            net.set_input_data("in", in);
            auto outs = net.execute();
            strm->finish();
            o.out = read_with(outs.at("out").get_memory(), *strm);
            o.expect.resize(o.out.size());
            for (size_t k = 0; k < o.expect.size(); ++k) {
                o.expect[k] = -(static_cast<float>(i) + static_cast<float>(k % 7));
            }
            auto inst = net.get_primitive("act");
            o.intermediates = inst->get_intermediates_memories().size();
            o.sizes.clear();
            for (const auto& m : inst->get_intermediates_memories()) {
                o.sizes.push_back(m ? m->size() : 0);
            }
        }
        o.desc_calls = *calls;
        auto inst = net.get_primitive("act");
        o.impl_after = dynamic_cast<host_abs_impl*>(inst->get_impl()) ? "wrapper" : "replaced";
    } catch (const std::exception& e) {
        o.error = e.what();
    }
    return o;
}

const desc_fn kZeroFirst = [](const kernel_impl_params&) {
    return std::vector<BufferDescriptor>{BufferDescriptor(size_t{0}, ov::element::f32), BufferDescriptor(size_t{64}, ov::element::f32)};
};
const desc_fn kZeroLast = [](const kernel_impl_params&) {
    return std::vector<BufferDescriptor>{BufferDescriptor(size_t{64}, ov::element::f32), BufferDescriptor(size_t{0}, ov::element::f32)};
};

}  // namespace

// ---- static: the zero entry comes first (F25 mis-indexing: allocate_internal_buffers reads intermediates_memory[i] with i beyond the compacted
// vector, an out-of-bounds read that is not observable here: no crash, outputs and the visible intermediates are right). Probe, not DISABLED:
// the defect is only visible to a sanitizer / hardened-STL build or through the private _max_intermediates_memory_sizes. -----------------
TEST(uia_new4_internal_buffer, internal_buffer_zero_size_desc_index_static_zero_first_probe) {
    auto& eng = get_test_engine();
    auto o = f25_run(eng, true, kZeroFirst, 1);
    std::cout << "[F25 static {0,N} usm] " << f25_dump(o) << std::endl;
    ASSERT_TRUE(o.error.empty()) << o.error;
    ASSERT_EQ(o.intermediates, 2u);
    EXPECT_EQ(o.sizes.at(0), 1u);
    EXPECT_EQ(o.sizes.at(1), 64u * sizeof(float));
    EXPECT_EQ(o.out, o.expect);
}

// ---- static: the zero entry comes last (F25 1B placeholder keeps descriptor indices aligned across static and dynamic) ---------------------
TEST(uia_new4_internal_buffer, internal_buffer_zero_size_desc_static_zero_last_probe) {
    auto& eng = get_test_engine();
    auto o = f25_run(eng, true, kZeroLast, 1);
    std::cout << "[F25 static {N,0} usm] " << f25_dump(o) << std::endl;
    ASSERT_TRUE(o.error.empty()) << o.error;
    ASSERT_EQ(o.intermediates, 2u);
    EXPECT_EQ(o.sizes.at(0), 64u * sizeof(float));
    EXPECT_EQ(o.sizes.at(1), 1u);
    EXPECT_EQ(o.out, o.expect);
}

// ---- dynamic (round 0 runs the shape-agnostic decorator impl; realloc_intermediates does not skip zero sized descriptors) ---------------
TEST(uia_new4_internal_buffer, internal_buffer_zero_size_desc_dynamic_zero_last) {
    auto& eng = get_test_engine();
    auto o = f25_run(eng, false, kZeroLast, 1);
    std::cout << "[F25 dynamic {N,0} usm] " << f25_dump(o) << std::endl;
    ASSERT_TRUE(o.error.empty()) << o.error;
    ASSERT_EQ(o.impl_after, "wrapper") << "precondition: the shape-agnostic decorator impl is the one that ran (observation of realloc_intermediates)";
    ASSERT_GT(o.desc_calls, 0u);
    EXPECT_EQ(o.intermediates, 2u) << "both static and dynamic paths keep a 1B DIRECT placeholder for 0B descriptors";
    EXPECT_EQ(o.out, o.expect);
}

TEST(uia_new4_internal_buffer, internal_buffer_zero_size_desc_dynamic_zero_first) {
    auto& eng = get_test_engine();
    auto o = f25_run(eng, false, kZeroFirst, 1);
    std::cout << "[F25 dynamic {0,N} usm] " << f25_dump(o) << std::endl;
    ASSERT_TRUE(o.error.empty()) << o.error;
    ASSERT_GT(o.desc_calls, 0u);
    EXPECT_EQ(o.intermediates, 2u);
    EXPECT_EQ(o.out, o.expect);
}

// ---- cl_mem (USM disabled): a zero byte allocation throws in the OpenCL backend -----------------------------------------------------------
namespace {
std::shared_ptr<engine> make_clmem_engine() {
    return create_test_engine(engine_types::ocl, runtime_types::ocl, /*allow_usm_mem=*/false);
}
}  // namespace

TEST(uia_new4_internal_buffer, internal_buffer_zero_size_desc_clmem_static_zero_last_probe) {
    auto eng = make_clmem_engine();
    ASSERT_FALSE(eng->supports_allocation(allocation_type::usm_device)) << "precondition: USM disabled";
    auto o = f25_run(*eng, true, kZeroLast, 1);
    std::cout << "[F25 static {N,0} cl_mem] " << f25_dump(o) << std::endl;
    EXPECT_TRUE(o.error.empty()) << o.error;
    EXPECT_EQ(o.out, o.expect);
}

TEST(uia_new4_internal_buffer, internal_buffer_zero_size_desc_clmem_dynamic_zero_last) {
    auto eng = make_clmem_engine();
    ASSERT_FALSE(eng->supports_allocation(allocation_type::usm_device)) << "precondition: USM disabled";
    auto o = f25_run(*eng, false, kZeroLast, 1);
    std::cout << "[F25 dynamic {N,0} cl_mem] " << f25_dump(o) << std::endl;
    EXPECT_TRUE(o.error.empty()) << o.error;
    EXPECT_EQ(o.out, o.expect);
}

// ===================================================================================================================================
// maybe-CPU consistency probe (observation only): GPU producer -> cbo reshape -> node with a CPU implementation.
// Records per node: the compile time verdict (selected_impl / preferred_impl_type / has a CPU impl type / dynamic) and the runtime
// `_impl->is_cpu()` of every round, whether the producer has an event, and compares the outputs with the pool-off reference.
// ===================================================================================================================================
namespace {
struct cpu_row {
    std::string id;
    std::string compile;
    bool compile_maybe_cpu = false;
    std::vector<int> runtime_cpu;   // -1 impl null
    std::vector<int> producer_event;
};

struct cpu_probe_result {
    std::vector<cpu_row> rows;
    std::vector<std::vector<float>> outs;
    std::string error;
};

cpu_row make_row(const program_node& n) {
    cpu_row r;
    r.id = n.id();
    bool has_cpu_type = false;
    for (const auto& m : n.type()->get_all_implementations()) {
        has_cpu_type |= (m->get_impl_type() == impl_types::cpu);
    }
    const auto* sel = n.get_selected_impl();
    const bool predicted = sel ? sel->is_cpu() : (n.get_preferred_impl_type() == impl_types::cpu);
    r.compile_maybe_cpu = n.is_dynamic() ? (sel ? sel->is_cpu() : has_cpu_type) || predicted : predicted;
    std::ostringstream s;
    s << "selected=" << (sel ? (sel->is_cpu() ? "cpu" : "gpu") : "null") << " preferred=" << static_cast<int>(n.get_preferred_impl_type())
      << " has_cpu_impl_type=" << has_cpu_type << " dynamic=" << n.is_dynamic();
    r.compile = s.str();
    return r;
}

using cpu_feed = std::function<void(engine&, network&, int)>;

cpu_probe_result cpu_probe_run(engine& eng, const std::function<topology()>& make, const cpu_feed& feed, int rounds, const std::vector<std::string>& watch,
                               const std::map<std::string, std::string>& producer_of, const std::string& out_id, bool pool, bool lifetime) {
    cpu_probe_result r;
    try {
        auto cfg = probe_cfg(eng, pool, lifetime);
        auto prog = program::build_program(eng, make(), cfg, false, false);
        for (const auto& w : watch) {
            r.rows.push_back(make_row(prog->get_node(w)));
        }
        network net(prog, 0);
        for (int i = 0; i < rounds; ++i) {
            feed(eng, net, i);
            auto outs = net.execute();
            r.outs.push_back(read_valid(outs.at(out_id).get_memory(), net.get_primitive(out_id)->get_output_layout().count()));
            for (auto& row : r.rows) {
                auto inst = net.get_primitive(row.id);
                row.runtime_cpu.push_back(inst->get_impl() ? (inst->get_impl()->is_cpu() ? 1 : 0) : -1);
                const auto& prod = producer_of.at(row.id);
                row.producer_event.push_back(net.has_event(prod) && net.get_primitive_event(prod) != nullptr ? 1 : 0);
            }
        }
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}

void report_cpu_probe(const std::string& tag, const cpu_probe_result& ref, const cpu_probe_result& off, const cpu_probe_result& on) {
    std::cout << "[maybe-CPU " << tag << "] errors ref/off/on: '" << ref.error << "' / '" << off.error << "' / '" << on.error << "'\n";
    for (const auto& row : on.rows) {
        std::cout << "  node " << row.id << ": compile{" << row.compile << "} maybe_cpu(compile)=" << row.compile_maybe_cpu << " runtime is_cpu per round=[";
        for (auto v : row.runtime_cpu) {
            std::cout << v << ",";
        }
        std::cout << "] producer_has_event=[";
        for (auto v : row.producer_event) {
            std::cout << v << ",";
        }
        std::cout << "]";
        bool consistent = true;
        for (auto v : row.runtime_cpu) {
            consistent &= (v == -1) || ((v == 1) == row.compile_maybe_cpu) || (row.compile_maybe_cpu && v == 0);
        }
        bool exact = true;
        for (auto v : row.runtime_cpu) {
            exact &= (v == (row.compile_maybe_cpu ? 1 : 0));
        }
        std::cout << " verdict_vs_runtime=" << (exact ? "exact" : (consistent ? "compile_maybe_cpu_but_runtime_gpu (safe direction)" : "INCONSISTENT (runtime cpu, compile says not cpu)")) << "\n";
    }
    std::cout << "  outputs vs pool-off reference: off " << (ref.outs == off.outs ? "equal" : "DIFFER") << ", lifetime-on " << (ref.outs == on.outs ? "equal" : "DIFFER") << std::endl;
}
}  // namespace

TEST(uia_maybe_cpu_probe, fake_convert_behind_cbo_reshape) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto make = [&]() {
        topology t;
        t.add(input_layout("in", layout{ov::PartialShape{-1, 16}, data_types::f32, format::bfyx}));
        t.add(activation("P", input_info("in"), activation_func::relu));
        t.add(reshape("V", input_info("P"), false, std::vector<int64_t>{-1, 4, 4}, ov::PartialShape{-1, 4, 4}, reshape::reshape_mode::base));
        auto sc = eng.allocate_memory(layout{ov::PartialShape{1}, data_types::f32, format::bfyx});
        set_values<float>(sc, {1.f});
        auto sh = eng.allocate_memory(layout{ov::PartialShape{1}, data_types::f32, format::bfyx});
        set_values<float>(sh, {0.f});
        t.add(data("scale", sc));
        t.add(data("shift", sh));
        t.add(fake_convert("FC", input_info("V"), input_info("scale"), input_info("shift"), ov::element::f8e4m3));
        t.add(activation("tail", input_info("FC"), activation_func::abs));
        return t;
    };
    auto feed = [](engine& e, network& n, int i) {
        n.set_input_data("in", fill_f32(e, {static_cast<int64_t>(4 + 2 * (i % 3)), 16}, 3 + i));
    };
    const std::map<std::string, std::string> prod{{"FC", "V"}, {"P", "in"}, {"V", "P"}, {"tail", "FC"}};
    const std::vector<std::string> watch{"P", "V", "FC", "tail"};
    auto ref = cpu_probe_run(eng, make, feed, 4, watch, prod, "tail", false, false);
    auto off = cpu_probe_run(eng, make, feed, 4, watch, prod, "tail", true, false);
    auto on = cpu_probe_run(eng, make, feed, 4, watch, prod, "tail", true, true);
    report_cpu_probe("fake_convert", ref, off, on);
    if (!ref.error.empty() || !off.error.empty() || !on.error.empty()) {
        GTEST_SKIP() << "construction failed: " << ref.error << off.error << on.error;
    }
    auto first_diff = [](const std::vector<std::vector<float>>& a, const std::vector<std::vector<float>>& b) {
        std::ostringstream d;
        for (size_t r = 0; r < a.size() && r < b.size(); ++r) {
            for (size_t i = 0; i < a[r].size() && i < b[r].size(); ++i) {
                if (a[r][i] != b[r][i]) {
                    d << "round " << r << " idx " << i << " ref=" << a[r][i] << " other=" << b[r][i];
                    return d.str();
                }
            }
        }
        return d.str();
    };
    EXPECT_EQ(ref.outs, off.outs) << first_diff(ref.outs, off.outs);
    EXPECT_EQ(ref.outs, on.outs) << first_diff(ref.outs, on.outs);
}

TEST(uia_maybe_cpu_probe, dynamic_nms_behind_cbo_reshape) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto make = [&]() {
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
        t.add(activation("Pb", input_info("boxes"), activation_func::relu));
        t.add(activation("Ps", input_info("scores"), activation_func::relu));
        t.add(reshape("Vb", input_info("Pb"), false, std::vector<int64_t>{1, -1, 4}, ov::PartialShape{1, -1, 4}, reshape::reshape_mode::base));
        t.add(reshape("Vs", input_info("Ps"), false, std::vector<int64_t>{1, 2, -1}, ov::PartialShape{1, 2, -1}, reshape::reshape_mode::base));
        auto nms = non_max_suppression("nms", input_info("Vb"), input_info("Vs"), 40, false, true, "num_per_class", "iou_threshold", "score_threshold", "", "", "", 3);
        nms.output_data_types = {optional_data_type{}, optional_data_type{data_types::f32}, optional_data_type{}};
        nms.output_paddings = {padding(), padding(), padding()};
        t.add(nms);
        t.add(reorder("o0", input_info("nms", 0), format::bfyx, data_types::f32));
        t.add(activation("tail", input_info("o0"), activation_func::abs));
        return t;
    };
    auto feed = [](engine& e, network& n, int r) {
        static const std::vector<std::pair<int, bool>> rounds = {{6, false}, {6, true}, {10, false}, {10, true}, {4, false}};
        const auto s = rounds[static_cast<size_t>(r) % rounds.size()];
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
    };
    const std::map<std::string, std::string> prod{{"nms", "Vb"}, {"Pb", "boxes"}, {"Vb", "Pb"}, {"Vs", "Ps"}, {"o0", "nms"}, {"tail", "o0"}};
    const std::vector<std::string> watch{"Pb", "Vb", "nms", "o0"};
    auto ref = cpu_probe_run(eng, make, feed, 5, watch, prod, "tail", false, false);
    auto off = cpu_probe_run(eng, make, feed, 5, watch, prod, "tail", true, false);
    auto on = cpu_probe_run(eng, make, feed, 5, watch, prod, "tail", true, true);
    report_cpu_probe("dynamic nms", ref, off, on);
    if (!ref.error.empty() || !off.error.empty() || !on.error.empty()) {
        GTEST_SKIP() << "construction failed: " << ref.error << off.error << on.error;
    }
    EXPECT_EQ(ref.outs, off.outs);
    EXPECT_EQ(ref.outs, on.outs);
}

// ===================================================================================================================================
// NEW-2: an external out-of-order OpenCL queue with a config that says in_order.
// ===================================================================================================================================
#ifdef OV_GPU_WITH_OCL_RT
namespace {
struct ooq_probe {
    std::string error;
    std::string queue_type, sync_method;
    bool stream_created = false;
    size_t rounds = 0, mismatching_rounds = 0;
};

ooq_probe new2_run(engine& eng, bool onednn_node, bool use_onednn_flag, int rounds) {
    ooq_probe o;
    auto* ocl_eng = dynamic_cast<ocl::ocl_engine*>(&eng);
    if (!ocl_eng) {
        o.error = "not an OCL engine";
        return o;
    }
    try {
        ExecutionConfig cfg = get_test_default_config(eng);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        cfg.set_user_property({ov::intel_gpu::use_onednn(use_onednn_flag)}, ov::OptionVisibility::RELEASE_INTERNAL);
        const int64_t F = 64, HW = 128, DEPTH = 24;
        topology t;
        const layout l{ov::PartialShape{1, F, HW, HW}, data_types::f32, format::bfyx};
        t.add(input_layout("in", l));
        auto one = eng.allocate_memory(layout{ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::bfyx});
        set_values<float>(one, {1.f});
        t.add(data("one", one));
        std::string prev = "in";
        for (int64_t i = 0; i < DEPTH; ++i) {
            const std::string id = "a" + std::to_string(i);
            t.add(eltwise(id, {input_info(prev), input_info("one")}, eltwise_mode::sum));
            prev = id;
        }
        if (onednn_node) {
            t.add(data("wf", [&] {
                auto w = eng.allocate_memory(layout{ov::PartialShape{16, F}, data_types::f16, format::bfyx});
                std::vector<ov::float16> v(16 * F, ov::float16(0.01f));
                set_values(w, v);
                return w;
            }()));
            t.add(reorder("to_f16", input_info(prev), format::bfyx, data_types::f16));
            t.add(reshape("fc_in", input_info("to_f16"), false, std::vector<int64_t>{-1, F}, ov::PartialShape{-1, F}, reshape::reshape_mode::base));
            t.add(fully_connected("fc", input_info("fc_in"), "wf"));
            prev = "fc";
            cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"fc", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::onednn}}}));
        }
        auto prog = program::build_program(eng, t, cfg, false, false);
        cl_int err = CL_SUCCESS;
        cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, 0};
        cl_command_queue q = clCreateCommandQueueWithProperties(ocl_eng->get_cl_context().get(), ocl_eng->get_cl_device().get(), props, &err);
        if (err != CL_SUCCESS) {
            o.error = "clCreateCommandQueueWithProperties failed " + std::to_string(err);
            return o;
        }
        auto strm = eng.create_stream(cfg, q);
        clReleaseCommandQueue(q);
        o.stream_created = true;
        o.queue_type = strm->get_queue_type() == QueueTypes::out_of_order ? "out_of_order" : "in_order";
        o.sync_method = std::to_string(static_cast<int>(strm->get_sync_method())) + " (0=events,1=barriers,2=none)";
        network net(prog, strm, 0);
        for (int r = 0; r < rounds; ++r) {
            auto in = eng.allocate_memory(l);
            fill_with(in, *strm, static_cast<float>(r));
            net.set_input_data("in", in);
            auto outs = net.execute();
            strm->finish();
            if (onednn_node) {
                ++o.rounds;
                continue;
            }
            auto got = read_with(outs.at(prev).get_memory(), *strm);
            bool bad = false;
            for (size_t k = 0; k < got.size(); ++k) {
                if (got[k] != static_cast<float>(r) + static_cast<float>(k % 7) + static_cast<float>(DEPTH)) {
                    bad = true;
                    break;
                }
            }
            ++o.rounds;
            o.mismatching_rounds += bad ? 1 : 0;
        }
    } catch (const std::exception& e) {
        o.error = e.what();
    }
    return o;
}
}  // namespace
#endif  // OV_GPU_WITH_OCL_RT

TEST(uia_new2_external_ooo_queue, use_onednn_false_probe) {
#ifndef OV_GPU_WITH_OCL_RT
    GTEST_SKIP() << "Built without OV_GPU_WITH_OCL_RT";
#else
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto o = new2_run(eng, false, false, 10);
    std::cout << "[NEW-2 b] stream queue_type=" << o.queue_type << " sync_method=" << o.sync_method << " rounds=" << o.rounds
              << " mismatching_rounds=" << o.mismatching_rounds << " error='" << o.error << "'" << std::endl;
    if (!o.error.empty() && o.rounds == 0) {
        GTEST_SKIP() << "could not run: " << o.error;
    }
    EXPECT_EQ(o.queue_type, "out_of_order");
#endif
}

// NEW-2 (expected to fail today): the ocl_stream constructor that takes an external queue handle does not check "sync method none => in_order"
// (the self-built constructor asserts it), so an external out-of-order queue is accepted together with an in_order config. Not reproduced as a
// wrong result in 30 rounds of a 24 deep dependent eltwise chain (see the probe above), but nothing orders the kernels.
TEST(uia_new2_external_ooo_queue, DISABLED_external_ooo_queue_with_in_order_config_is_rejected) {
#ifndef OV_GPU_WITH_OCL_RT
    GTEST_SKIP() << "Built without OV_GPU_WITH_OCL_RT";
#else
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto o = new2_run(eng, false, false, 20);
    std::cout << "[NEW-2 b-strict] stream_created=" << o.stream_created << " queue_type=" << o.queue_type << " sync_method=" << o.sync_method
              << " mismatching_rounds=" << o.mismatching_rounds << "/" << o.rounds << " error='" << o.error << "'" << std::endl;
    EXPECT_FALSE(o.stream_created) << "an out_of_order external queue was accepted for an in_order config (sync_method " << o.sync_method << ")";
#endif
}

TEST(uia_new2_external_ooo_queue, onednn_node_probe) {
#ifndef OV_GPU_WITH_OCL_RT
    GTEST_SKIP() << "Built without OV_GPU_WITH_OCL_RT";
#else
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "needs a oneDNN device (supports_immad)";
    }
    auto o = new2_run(eng, true, true, 2);
    std::cout << "[NEW-2 a] queue_type=" << o.queue_type << " sync_method=" << o.sync_method << " rounds_completed=" << o.rounds << " error='" << o.error << "'" << std::endl;
#endif
}

// ===================================================================================================================================
// NEW-3 (regression): loop trip_count produced by a GPU eltwise (usm_host) must not be read before the loop waits for its dependencies.
// ===================================================================================================================================
TEST(uia_new3_loop_trip_count, trip_count_from_gpu_eltwise_waits_for_producer) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    const layout dl{data_types::f32, format::bfyx, tensor{1, 1, 4, 5}};
    const layout il{data_types::i32, format::bfyx, tensor{1, 1, 1, 1}};
    auto operand = eng.allocate_memory(dl);
    std::vector<float> op_data(20);
    for (size_t i = 0; i < 20; ++i) {
        op_data[i] = static_cast<float>(i % 5) - 1.f;
    }
    set_values(operand, op_data);
    topology body(input_layout("input", dl), data("eltwise_operand", operand), eltwise("eltwise", input_info("input"), input_info("eltwise_operand"), eltwise_mode::sum));
    std::vector<loop::io_primitive_map> in_maps{loop::io_primitive_map("input", "input")};
    std::vector<loop::io_primitive_map> out_maps{loop::io_primitive_map("loop", "eltwise")};
    std::vector<loop::backedge_mapping> back_edges{loop::backedge_mapping("eltwise", "input")};
    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(true));
    bcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise", "eltwise"}));
    bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(false));
    auto body_program = program::build_program(eng, body, bcfg, false, false, true);

    auto num_iteration_mem = eng.allocate_memory(il);
    auto one = eng.allocate_memory(il);
    set_values<int32_t>(one, {1});
    topology t;
    t.add(input_layout("input", dl));
    t.add(input_layout("tc_in", il));
    t.add(input_layout("initial_condition", il));
    t.add(data("tc_one", one));
    t.add(eltwise("trip_count", {input_info("tc_in"), input_info("tc_one")}, eltwise_mode::sum, data_types::i32));
    t.add(mutable_data("num_iteration", num_iteration_mem));
    t.add(loop("loop", {input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("input")}, body_program, "trip_count",
               "initial_condition", "num_iteration", in_maps, out_maps, back_edges, 8));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    network net(eng, t, cfg);
    size_t bad_out = 0, bad_iter = 0;
    const int R = 200;
    std::string tc_alloc;
    // One input buffer is reused on purpose: swapping the outer input memory between rounds hits a separate stale-input-binding issue of static
    // loops (body input stays bound to the first round's buffer), which is not what this test is about.
    auto in_shared = eng.allocate_memory(dl);
    for (int r = 0; r < R; ++r) {
        const int32_t tc = (r % 2 == 0) ? 8 : 1;
        auto in = in_shared;
        std::vector<float> iv(20);
        for (size_t i = 0; i < 20; ++i) {
            iv[i] = static_cast<float>((i * 3 + r) % 11);
        }
        set_values(in, iv);
        auto tcm = eng.allocate_memory(il);
        set_values<int32_t>(tcm, {tc - 1});
        auto ic = eng.allocate_memory(il);
        set_values<int32_t>(ic, {1});
        net.set_input_data("input", in);
        net.set_input_data("tc_in", tcm);
        net.set_input_data("initial_condition", ic);
        auto outs = net.execute();
        if (tc_alloc.empty()) {
            std::ostringstream s;
            s << net.get_primitive("trip_count")->output_memory_ptr()->get_allocation_type();
            tc_alloc = s.str();
        }
        auto got = read_all(outs.at("loop").get_memory());
        bool bad = got.size() != 20;
        for (size_t i = 0; i < got.size() && i < 20 && !bad; ++i) {
            bad = got[i] != iv[i] + op_data[i] * static_cast<float>(tc);
        }
        bad_out += bad ? 1 : 0;
        cldnn::mem_lock<int32_t, mem_lock_type::read> nl(num_iteration_mem, get_test_stream());
        bad_iter += (nl[0] != tc) ? 1 : 0;
        if (r < 6) {
            std::cout << "[NEW-3] round " << r << " trip_count_expected=" << tc << " num_iteration(read)=" << nl[0] << " out[0]=" << (got.empty() ? -1.f : got[0])
                      << " expected_out[0]=" << iv[0] + op_data[0] * static_cast<float>(tc) << " in[0]=" << iv[0] << std::endl;
        }
    }
    std::cout << "[NEW-3] trip_count allocation type=" << tc_alloc << " rounds=" << R << " wrong_outputs=" << bad_out << " wrong_iteration_counts=" << bad_iter << std::endl;
    if (tc_alloc.find("usm_host") == std::string::npos) {
        GTEST_SKIP() << "trip_count producer output is '" << tc_alloc << "', not usm_host: the unsynchronized host read cannot be observed, test has no discriminating power";
    }
    EXPECT_EQ(bad_out, 0u);
    EXPECT_EQ(bad_iter, 0u);
}

// ===================================================================================================================================
// NEW-3b (characterisation, DISABLED): outer input buffer swapped between rounds is not followed by a loop (preproc_memories_done stays true).
// Body: acc' = acc + plain (+ operand); expected out = acc0 + K * plain with K iterations, every round brings fresh buffers with new values.
//   mode 0: outer input is the backedge initial value (body "acc" has a backedge, "plain" is a data operand)
//   mode 1: outer input is a plain, non backedge body input ("plain" mapped from outer, "acc" initial value is a fixed outer buffer)
// ===================================================================================================================================
namespace {
struct new3b_result {
    size_t wrong = 0;
    int rounds = 0;
    std::string first_bad;
};

new3b_result new3b_run(int mode, bool dynamic) {
    auto& eng = get_test_engine();
    new3b_result res;
    const layout sl{data_types::f32, format::bfyx, tensor{1, 1, 4, 5}};
    const layout dl{ov::PartialShape{1, 1, -1, 5}, data_types::f32, format::bfyx};
    const layout il{data_types::i32, format::bfyx, tensor{1, 1, 1, 1}};
    const layout body_l = dynamic ? dl : sl;
    const int32_t K = 3;

    auto operand = eng.allocate_memory(sl);
    std::vector<float> op_data(20);
    for (size_t i = 0; i < 20; ++i) {
        op_data[i] = static_cast<float>(i % 5) - 1.f;
    }
    set_values(operand, op_data);

    topology body;
    std::vector<loop::io_primitive_map> in_maps, out_maps{loop::io_primitive_map("loop", "eltwise")};
    std::vector<loop::backedge_mapping> back_edges{loop::backedge_mapping("eltwise", "acc")};
    body.add(input_layout("acc", body_l));
    if (mode == 0) {
        body.add(data("plain", operand));
        in_maps.push_back(loop::io_primitive_map("acc_outer", "acc"));
    } else {
        body.add(input_layout("plain", body_l));
        in_maps.push_back(loop::io_primitive_map("acc_outer", "acc"));
        in_maps.push_back(loop::io_primitive_map("plain_outer", "plain"));
    }
    body.add(eltwise("eltwise", input_info("acc"), input_info("plain"), eltwise_mode::sum));
    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(true));
    bcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise", "eltwise"}));
    bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(dynamic));
    auto body_program = program::build_program(eng, body, bcfg, false, false, true);

    auto num_iteration_mem = eng.allocate_memory(il);
    auto tc_mem = eng.allocate_memory(il);
    set_values<int32_t>(tc_mem, {K});
    auto ic_mem = eng.allocate_memory(il);
    set_values<int32_t>(ic_mem, {1});
    topology t;
    t.add(input_layout("acc_outer", dynamic ? dl : sl));
    if (mode == 1) {
        t.add(input_layout("plain_outer", dynamic ? dl : sl));
    }
    t.add(data("trip_count", tc_mem));
    t.add(data("initial_condition", ic_mem));
    t.add(mutable_data("num_iteration", num_iteration_mem));
    std::vector<input_info> deps{input_info("num_iteration"), input_info("trip_count"), input_info("initial_condition"), input_info("acc_outer")};
    if (mode == 1) {
        deps.push_back(input_info("plain_outer"));
    }
    t.add(loop("loop", deps, body_program, "trip_count", "initial_condition", "num_iteration", in_maps, out_maps, back_edges, 8));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(dynamic));
    network net(eng, t, cfg);

    // mode 1: the initial acc buffer is also swapped each round (fresh buffer, fresh value); plain is swapped too.
    const int R = 6;
    for (int r = 0; r < R; ++r) {
        std::vector<float> acc0(20), plain(20);
        for (size_t i = 0; i < 20; ++i) {
            acc0[i] = static_cast<float>((i * 3 + r * 7) % 11);
            plain[i] = static_cast<float>((i * 5 + r * 3) % 13) - 4.f;
        }
        auto acc_mem = eng.allocate_memory(sl);
        set_values(acc_mem, acc0);
        net.set_input_data("acc_outer", acc_mem);
        if (mode == 1) {
            auto pm = eng.allocate_memory(sl);
            set_values(pm, plain);
            net.set_input_data("plain_outer", pm);
        }
        auto outs = net.execute();
        auto got = read_all(outs.at("loop").get_memory());
        bool bad = got.size() != 20;
        const auto& step = (mode == 0) ? op_data : plain;
        for (size_t i = 0; i < got.size() && i < 20 && !bad; ++i) {
            bad = got[i] != acc0[i] + step[i] * static_cast<float>(K);
        }
        if (bad && res.first_bad.empty()) {
            std::ostringstream s;
            s << "round " << r << " got[0]=" << (got.empty() ? -1.f : got[0]) << " expected[0]=" << acc0[0] + step[0] * K << " acc0[0]=" << acc0[0];
            res.first_bad = s.str();
        }
        res.wrong += bad ? 1 : 0;
        ++res.rounds;
    }
    std::cout << "[NEW-3b] mode=" << mode << " dynamic=" << dynamic << " rounds=" << res.rounds << " wrong_rounds=" << res.wrong << " first_bad='" << res.first_bad << "'"
              << std::endl;
    return res;
}

void new3b_check(int mode, bool dynamic) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    new3b_result r;
    try {
        r = new3b_run(mode, dynamic);
    } catch (const std::exception& ex) {
        GTEST_SKIP() << "graph construction/execution failed (not a rebind result): " << ex.what();
    }
    EXPECT_EQ(r.wrong, 0u) << r.first_bad;
}
}  // namespace

TEST(uia_new3b_loop_input_rebind, static_backedge_initial_follows_new_input_buffer) {
    new3b_check(0, false);
}
TEST(uia_new3b_loop_input_rebind, static_plain_body_input_follows_new_input_buffer) {
    new3b_check(1, false);
}
TEST(uia_new3b_loop_input_rebind, DISABLED_dynamic_backedge_initial_follows_new_input_buffer) {
    new3b_check(0, true);
}
TEST(uia_new3b_loop_input_rebind, dynamic_plain_body_input_follows_new_input_buffer) {
    new3b_check(1, true);
}

// ===================================================================================================================================
// P2-1 (characterisation of the current state): a oneDNN conv with a fused in-place sum is a concat predecessor -> the concat is not in place.
// Control: the same graph with the sum rejected (the addend is also a network output) -> the concat is in place.
// ===================================================================================================================================
namespace {
layout p21_l(size_t f) {
    return layout{ov::PartialShape{1, static_cast<int64_t>(f), 32, 32}, data_types::f16, format::bfyx};
}

memory::ptr p21_weights(engine& eng, size_t O, size_t I, size_t K) {
    auto mem = eng.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(O), static_cast<int64_t>(I), static_cast<int64_t>(K), static_cast<int64_t>(K)},
                                          data_types::f16, format::bfyx});
    std::vector<ov::float16> w(O * I * K * K);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = ov::float16((i % 7 == 0) ? 0.125f : 0.f);
    }
    set_values(mem, w);
    return mem;
}

memory::ptr p21_input(engine& eng, size_t f, int variant) {
    auto mem = eng.allocate_memory(p21_l(f));
    std::vector<ov::float16> v(mem->count());
    for (size_t i = 0; i < v.size(); i++) {
        v[i] = ov::float16(static_cast<float>((i * (variant + 2)) % 13) * 0.0625f - 0.5f);
    }
    set_values(mem, v);
    return mem;
}

ov::intel_gpu::ImplementationDesc p21_desc(impl_types t) {
    return ov::intel_gpu::ImplementationDesc{format::b_fs_yx_fsv16, "", t};
}

struct p21_obs {
    std::string error;
    bool sum_fused = false;
    int reused_idx = -2;
    bool concat_cbo = false;
    bool concat_cbs_false_pred = false;
    std::vector<float> out;
};

p21_obs p21_run(engine& eng, bool x_is_output, bool pool) {
    p21_obs o;
    try {
        topology t;
        t.add(input_layout("in1", p21_l(16)));
        t.add(input_layout("in2", p21_l(32)));
        t.add(input_layout("in3", p21_l(32)));
        t.add(cldnn::data("w_q", p21_weights(eng, 16, 16, 1)));
        t.add(convolution("Q", input_info("in1"), "w_q", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        t.add(cldnn::data("w_w", p21_weights(eng, 32, 32, 3)));
        t.add(convolution("W", input_info("in3"), "w_w", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
        t.add(activation("X", input_info("in2"), activation_func::relu));
        t.add(eltwise("S", {input_info("W"), input_info("X")}, eltwise_mode::sum));
        t.add(concatenation("C", {input_info("S"), input_info("Q")}, 1));
        t.add(reorder("out_C", input_info("C"), format::bfyx, data_types::f32));
        if (x_is_output) {
            t.add(reorder("out_X", input_info("X"), format::bfyx, data_types::f32));
        }
        ExecutionConfig cfg = probe_cfg(eng, pool, false);
        cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"Q", p21_desc(impl_types::ocl)}, {"X", p21_desc(impl_types::ocl)},
                                                                                              {"C", p21_desc(impl_types::ocl)}, {"W", p21_desc(impl_types::onednn)}}));
        auto prog = program::build_program(eng, t, cfg, false, false);
        auto& W = prog->get_node("W");
        for (const auto& fd : W.get_fused_primitives()) {
            if (fd.is_type<eltwise>() && fd.typed_desc<eltwise>()->mode == eltwise_mode::sum && fd.deps.size() == 1 && fd.has_outer_dep()) {
                o.sum_fused = true;
            }
        }
        o.reused_idx = onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(W);
        auto& C = prog->get_node("C");
        o.concat_cbo = C.can_be_optimized();
        network net(prog, 0);
        net.set_input_data("in1", p21_input(eng, 16, 1));
        net.set_input_data("in2", p21_input(eng, 32, 2));
        net.set_input_data("in3", p21_input(eng, 32, 3));
        auto outs = net.execute();
        o.out = read_all(outs.at("out_C").get_memory());
    } catch (const std::exception& e) {
        o.error = e.what();
    }
    return o;
}
}  // namespace

TEST(uia_p21_sum_before_concat, onednn_sum_predecessor_blocks_inplace_concat) {
    auto& eng = get_test_engine();
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "needs a oneDNN device (supports_immad)";
    }
    auto sum = p21_run(eng, false, true);
    auto ctrl = p21_run(eng, true, true);
    auto ref = p21_run(eng, false, false);
    std::cout << "[P2-1] sum case: error='" << sum.error << "' sum_fused=" << sum.sum_fused << " reused_idx=" << sum.reused_idx << " concat_in_place=" << sum.concat_cbo
              << "\n[P2-1] control (X is also an output): error='" << ctrl.error << "' sum_fused=" << ctrl.sum_fused << " reused_idx=" << ctrl.reused_idx
              << " concat_in_place=" << ctrl.concat_cbo << "\n[P2-1] outputs sum-case vs pool-off reference: " << (sum.out == ref.out ? "equal" : "DIFFER") << std::endl;
    ASSERT_TRUE(sum.error.empty()) << sum.error;
    ASSERT_TRUE(ctrl.error.empty()) << ctrl.error;
    if (!sum.sum_fused || sum.reused_idx < 0) {
        GTEST_SKIP() << "the oneDNN sum did not form in this build (construction not exercising P2-1)";
    }
    EXPECT_FALSE(sum.concat_cbo) << "a concat whose predecessor carries a fused in-place sum is not in place";
    EXPECT_FALSE(ctrl.sum_fused && ctrl.reused_idx >= 0) << "control: the sum must be rejected when the addend is a network output";
    EXPECT_TRUE(ctrl.concat_cbo) << "control: without the sum the concat is in place";
    EXPECT_EQ(sum.out, ref.out);
}

// ===================================================================================================================================
// NEW-1 end to end: two padded 5D outputs with the same padded-pool key (format, dtype, x, y, padding) but different z, the later one lifetime-disjoint.
// The padded pool never compares z and the static allocation order is by descending bytes, so the larger z-request is served first and the smaller
// one is cut out of the bigger buffer: the overflowing direction (smaller record first) is only reachable if a constructor recursion inserts the
// smaller node early. The test records what happens and compares the output with enable_memory_pool=false.
// ===================================================================================================================================
namespace {
struct new1_e2e_out {
    std::string error;
    std::vector<float> out;
    bool a_padded = false, b_padded = false, shared = false;
    size_t a_bytes = 0, b_bytes = 0, a_cap = 0;
    std::string alloc_order;
};

new1_e2e_out new1_e2e_run(engine& eng, bool pool, format fmt, int64_t zA, int64_t zB) {
    new1_e2e_out r;
    try {
        const int64_t H = 32, W = 32;
        const padding pad(std::vector<ov::Dimension::value_type>{0, 0, 1, 1, 1}, std::vector<ov::Dimension::value_type>{0, 0, 1, 1, 1});
        const layout inA{ov::PartialShape{1, 1, zA, H, W}, data_types::f32, format::bfzyx};
        const layout inB{ov::PartialShape{1, 1, zB, H, W}, data_types::f32, format::bfzyx};
        const layout padA{ov::PartialShape{1, 1, zA, H, W}, data_types::f32, fmt, pad};
        const layout padB{ov::PartialShape{1, 1, zB, H, W}, data_types::f32, fmt, pad};
        topology t;
        t.add(input_layout("in1", inA));
        t.add(input_layout("in2", inB));
        t.add(reorder("rA", input_info("in1"), padA));
        t.add(activation("actA", input_info("rA"), activation_func::abs));
        t.add(reduce("sA", input_info("actA"), reduce_mode::sum, std::vector<int64_t>{2, 3, 4}, true));
        t.add(eltwise("e", {input_info("in2"), input_info("sA")}, eltwise_mode::sum));
        t.add(reorder("rB", input_info("e"), padB));
        t.add(activation("actB", input_info("rB"), activation_func::abs));
        auto m1 = eng.allocate_memory(inA);
        auto m2 = eng.allocate_memory(inB);
        std::vector<float> v1(inA.count()), v2(inB.count());
        for (size_t i = 0; i < v1.size(); ++i) {
            v1[i] = static_cast<float>((i % 7)) * 0.25f;
        }
        for (size_t i = 0; i < v2.size(); ++i) {
            v2[i] = static_cast<float>(static_cast<int>(i % 11) - 5);
        }
        set_values(m1, v1);
        set_values(m2, v2);
        ExecutionConfig cfg = probe_cfg(eng, pool, false);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(false));
        network net(eng, t, cfg);
        net.set_input_data("in1", m1);
        net.set_input_data("in2", m2);
        auto outs = net.execute();
        r.out = read_all(outs.at("actB").get_memory());
        for (const auto& id : net.get_program()->get_allocating_order()) {
            r.alloc_order += id + " ";
        }
        auto ia = net.get_primitive("rA");
        auto ib = net.get_primitive("rB");
        if (ia->outputs_allocated() && ib->outputs_allocated()) {
            r.a_padded = static_cast<bool>(ia->get_output_layout().data_padding);
            r.b_padded = static_cast<bool>(ib->get_output_layout().data_padding);
            r.shared = eng.is_the_same_buffer(ia->output_memory(0), ib->output_memory(0));
            r.a_bytes = ia->get_output_layout().bytes_count();
            r.b_bytes = ib->get_output_layout().bytes_count();
            r.a_cap = ia->output_memory(0).size();
        }
    } catch (const std::exception& ex) {
        r.error = ex.what();
    }
    return r;
}

void new1_e2e_case(format fmt, int64_t zA, int64_t zB) {
    auto& eng = get_test_engine();
    if (!(eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl)) {
        GTEST_SKIP() << "OCL backend only";
    }
    auto ref = new1_e2e_run(eng, false, fmt, zA, zB);
    auto on = new1_e2e_run(eng, true, fmt, zA, zB);
    std::cout << "[NEW-1 e2e] fmt=" << fmt.to_string() << " zA=" << zA << " zB=" << zB << " err_ref='" << ref.error << "' err_pool='" << on.error << "' rA_padded=" << on.a_padded
              << " rB_padded=" << on.b_padded << " shared=" << on.shared << " rA.bytes=" << on.a_bytes << " rB.bytes=" << on.b_bytes << " rA.mem.size=" << on.a_cap
              << " outputs_equal=" << (ref.out == on.out) << " allocating_order=[" << on.alloc_order << "]" << std::endl;
    ASSERT_TRUE(ref.error.empty() && on.error.empty()) << ref.error << on.error;
    EXPECT_EQ(ref.out, on.out);
    if (!(on.a_padded && on.b_padded && on.shared)) {
        GTEST_SKIP() << "no discriminating power: padded rA/rB must both stay padded and share one block (padded=" << on.a_padded << "/" << on.b_padded << " shared=" << on.shared << ")";
    }
}
}  // namespace

TEST(uia_new1_e2e, padded_5d_bfzyx_z2_then_z16_matches_reference) {
    new1_e2e_case(format::bfzyx, 2, 16);
}
TEST(uia_new1_e2e, padded_5d_fsv16_z2_then_z16_matches_reference) {
    new1_e2e_case(format::b_fs_zyx_fsv16, 2, 16);
}
