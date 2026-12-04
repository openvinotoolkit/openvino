// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// P2-a S4: in-order lifetime restrictions (G+), design 19 r2 section 8 (L1-L17, L22, L23, L26, L28-L30, L32).
// Two kinds of cases:
//  * pipeline cases (real optimizer, real network): three runs per case (reference with enable_memory_pool=false and the switch off, switch off,
//    switch on); outputs are compared elementwise against the reference (C13), the B0/D0 trace gives held pool bytes, off-pool bytes and the
//    number of allocations, the V2b oracle must report no defect with the switch on.
//  * white-box cases (hand graphs with flags set by the test, program-level restrictions): the check functions return a bool, so that L32 can
//    run the very same check under a mutation hook and demand that it FAILS.
// Nothing here depends on oneDNN except L14, which skips without immad.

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

#include "alias_analysis.h"
#include "alias_oracle.h"
#include "class_lifetime.h"
#include "exec_axis.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/arg_max_min.hpp"
#include "intel_gpu/primitives/assign.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/crop.hpp"
#include "intel_gpu/primitives/dynamic_quantize.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/gather.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/lora.hpp"
#include "intel_gpu/primitives/permute.hpp"
#include "intel_gpu/primitives/read_value.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/selective_ssm.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "pass_manager.h"
#include "program_helpers.h"
#include "program_node.h"
#include "program_wrapper.h"

using namespace cldnn;
using namespace ::tests;

namespace {

// ===================================================================================================================================
// pipeline cases
// ===================================================================================================================================
struct run_opts {
    bool lifetime = false;
    bool pool = true;
    bool optimize = true;
    bool concat_pool = false;
    bool dyn_concat_pool = false;
    bool sum_root = false;
    std::function<void(inorder_lifetime_mutations&)> mutate;   // P2-a.1 test hooks (compile time only)
    std::function<void(network&, int)> after_round;            // called after every execute() with the round index
    std::vector<std::string> custom_outputs;
    ov::intel_gpu::ImplForcingMap forced;
};

struct run_result {
    std::vector<std::vector<float>> outs;
    uint64_t pooled_bytes = 0, offpool_bytes = 0;
    size_t allocs = 0;
    std::set<std::pair<std::string, std::string>> edges;   // restriction pairs by node id
    size_t v2b_defects = 0;
    size_t v2b_reads = 0;
    bool oracle_ran = false;
};

ExecutionConfig make_cfg(engine& eng, const run_opts& o) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(o.optimize));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::enable_memory_pool(o.pool));
    config.set_property(ov::intel_gpu::memory_optimization_mode(ov::intel_gpu::MemoryOptMode::legacy));  // pins the legacy P1/P2-a behaviour; the default is unified_pool, which forces these switches off
    config.set_property(ov::intel_gpu::enable_inorder_lifetime_restrictions(o.lifetime));
    config.set_property(ov::intel_gpu::enable_concat_holder_pool(o.concat_pool));
    config.set_property(ov::intel_gpu::enable_dynamic_concat_holder_pool(o.dyn_concat_pool));
    config.set_property(ov::intel_gpu::enable_sum_root_pool(o.sum_root));
    config.set_property(ov::intel_gpu::enable_alias_shadow_validation(true));
    if (!o.custom_outputs.empty()) {
        config.set_property(ov::intel_gpu::custom_outputs(o.custom_outputs));
    }
    if (!o.forced.empty()) {
        config.set_property(ov::intel_gpu::force_implementations(o.forced));
    }
#ifdef GPU_DEBUG_CONFIG
    config.set_user_property({ov::intel_gpu::dump_alloc_trace(1)});
#endif
    return config;
}

memory::ptr filled(engine& eng, const layout& l, float seed) {
    auto m = eng.allocate_memory(l);
    std::vector<float> v(l.count());
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = seed + static_cast<float>(i % 17) * 0.125f - 1.f;
    }
    if (l.data_type == data_types::f32) {
        set_values(m, v);
    }
    return m;
}

memory::ptr filled_f16(engine& eng, const layout& l, float seed) {
    auto m = eng.allocate_memory(l);
    std::vector<ov::float16> v(l.count());
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = ov::float16(seed * 0.01f + static_cast<float>(i % 17) * 0.0125f);
    }
    set_values(m, v);
    return m;
}

std::vector<float> read_f32(const network_output& o) {
    auto m = o.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> p(m, get_test_stream());
    return std::vector<float>(p.begin(), p.begin() + std::min<size_t>(p.size(), o.get_layout().count()));
}

using feed_fn = std::function<void(engine&, network&, int)>;

run_result run_pipeline(engine& eng, const topology& topo, const feed_fn& feed, int rounds, const std::vector<std::string>& outputs, const run_opts& o,
                        const std::function<void(program&)>& inspect = nullptr) {
    run_result r;
    inorder_lifetime_mutations hook;
    if (o.mutate) {
        o.mutate(hook);
    }
    std::unique_ptr<scoped_inorder_lifetime_mutations> guard;
    if (o.mutate) {
        guard = std::make_unique<scoped_inorder_lifetime_mutations>(hook);
    }
    auto prog = program::build_program(eng, topo, make_cfg(eng, o), false, false);
    guard.reset();
    if (inspect) {
        inspect(*prog);
    }
    std::map<uint32_t, std::string> id_of;
    for (auto* n : prog->get_processing_order()) {
        id_of[static_cast<uint32_t>(n->get_unique_id())] = n->id();
    }
    for (auto* n : prog->get_processing_order()) {
        for (auto uid : n->get_memory_dependencies()) {
            r.edges.emplace(n->id(), id_of.count(uid) ? id_of[uid] : "uid" + std::to_string(uid));
        }
    }
    network net(prog, 0);
    for (int i = 0; i < rounds; ++i) {
        feed(eng, net, i);
        auto outs = net.execute();
        for (const auto& id : outputs) {
            r.outs.push_back(read_f32(outs.at(id)));
        }
        if (o.after_round) {
            o.after_round(net, i);
        }
    }
#ifdef GPU_DEBUG_CONFIG
    const auto snap = net.get_held_bytes_snapshot();
    r.pooled_bytes = snap.pooled.bytes;
    r.offpool_bytes = snap.off_pool_bytes();
    r.allocs = net.get_alloc_trace_summary().total_count;
#endif
    if (const auto* rep = net.get_alias_oracle_report()) {
        r.oracle_ran = rep->ran;
        r.v2b_defects = rep->v2b_defect_count();
        r.v2b_reads = rep->v2b_reads_checked;
    }
    return r;
}

struct case_result {
    run_result ref, off, on;
};

// reference (pool off), switch off, switch on; outputs of the three must be identical
case_result compare_case(const std::string& tag, engine& eng, const std::function<topology()>& make, const feed_fn& feed, int rounds,
                         const std::vector<std::string>& outputs, run_opts base = {}) {
    case_result c;
    auto ref_o = base;
    ref_o.pool = false;
    ref_o.lifetime = false;
    auto off_o = base;
    off_o.lifetime = false;
    auto on_o = base;
    on_o.lifetime = true;
    c.ref = run_pipeline(eng, make(), feed, rounds, outputs, ref_o);
    c.off = run_pipeline(eng, make(), feed, rounds, outputs, off_o);
    c.on = run_pipeline(eng, make(), feed, rounds, outputs, on_o);
    EXPECT_EQ(c.ref.outs, c.off.outs) << tag << ": switch off differs from the memory_pool=false reference";
    EXPECT_EQ(c.ref.outs, c.on.outs) << tag << ": switch on differs from the memory_pool=false reference";
    EXPECT_EQ(c.on.v2b_defects, 0u) << tag << ": V2b reported a lifetime violation with the switch on";
    EXPECT_EQ(c.off.v2b_defects, 0u) << tag << ": V2b reported a lifetime violation with the switch off";
    size_t only_on = 0, only_off = 0;
    for (const auto& e : c.on.edges) {
        only_on += c.off.edges.count(e) ? 0 : 1;
    }
    for (const auto& e : c.off.edges) {
        only_off += c.on.edges.count(e) ? 0 : 1;
    }
    std::cout << "[ G+ A/B ] " << tag << ": pooled_bytes off/on " << c.off.pooled_bytes << "/" << c.on.pooled_bytes << ", offpool_bytes " << c.off.offpool_bytes
              << "/" << c.on.offpool_bytes << ", allocs " << c.off.allocs << "/" << c.on.allocs << ", restriction pairs off/on " << c.off.edges.size() << "/"
              << c.on.edges.size() << " (only on " << only_on << ", only off " << only_off << "), v2b reads checked " << c.on.v2b_reads << std::endl;
#ifdef GPU_DEBUG_CONFIG
    EXPECT_LE(c.on.pooled_bytes + c.on.offpool_bytes, c.off.pooled_bytes + c.off.offpool_bytes) << tag << ": held bytes grew with the switch on";
    EXPECT_LE(c.on.allocs, c.off.allocs) << tag << ": allocation count grew with the switch on";
#endif
    return c;
}

layout lay(int64_t c = 16, int64_t hw = 16) {
    return layout{ov::PartialShape{1, c, hw, hw}, data_types::f32, format::bfyx};
}

bool is_ocl(engine& eng) {
    return eng.type() == engine_types::ocl && eng.runtime_type() == runtime_types::ocl;
}

#define REQUIRE_OCL(eng)                                                                                                    \
    if (!is_ocl(eng)) {                                                                                                     \
        GTEST_SKIP() << "G+ gate requires the OCL backend (uncovered on this engine)";                                    \
    }

// ===================================================================================================================================
// white-box cases
// ===================================================================================================================================
program::ptr hand(engine& eng, const topology& t, const std::vector<std::string>& outs, bool lifetime, const std::vector<primitive_id>& order = {},
                  bool unique_ids = true) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(false));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::memory_optimization_mode(ov::intel_gpu::MemoryOptMode::legacy));  // pins the legacy P1/P2-a behaviour; the default is unified_pool, which forces these switches off
    config.set_property(ov::intel_gpu::enable_inorder_lifetime_restrictions(lifetime));
    if (!outs.empty()) {
        config.set_property(ov::intel_gpu::custom_outputs(outs));
    }
    auto prog = program::build_program(eng, t, config, false, /*no_optimizations=*/true);
    if (unique_ids) {
        for (auto* n : prog->get_processing_order()) {
            n->get_output_layouts(false);
            n->set_unique_id();
        }
    } else {
        for (auto* n : prog->get_processing_order()) {
            n->get_output_layouts(false);
        }
    }
    if (!order.empty()) {
        auto& po = prog->get_processing_order();
        for (size_t i = order.size() - 1; i-- > 0;) {
            auto& node = prog->get_node(order[i]);
            auto& next = prog->get_node(order[i + 1]);
            po.erase(&node);
            po.insert(&next, &node);
        }
    }
    return prog;
}

using graph_prep = std::function<void(program&)>;
struct hand_case {
    std::function<topology()> make;
    std::vector<std::string> outs;
    std::vector<primitive_id> order;
    graph_prep prep;
};

program::ptr build_and_run(engine& eng, const hand_case& c, bool lifetime) {
    auto prog = hand(eng, c.make(), c.outs, lifetime, c.order);
    if (c.prep) {
        c.prep(*prog);
    }
    program_wrapper::prepare_memory_dependencies(*prog);
    return prog;
}

bool has(program& p, const std::string& a, const std::string& b) {
    return p.get_node(a).has_memory_dependency(static_cast<uint32_t>(p.get_node(b).get_unique_id()));
}
bool both(program& p, const std::string& a, const std::string& b) {
    return has(p, a, b) && has(p, b, a);
}

// ---- graphs ----
topology pattern_a_topology() {
    topology t;
    t.add(input_layout("in", lay(4, 8)));
    t.add(activation("P", input_info("in"), activation_func::relu));
    for (int k = 0; k < 3; ++k) {
        t.add(activation("X" + std::to_string(k), input_info("P"), activation_func::relu));
        t.add(activation("Y" + std::to_string(k), input_info("X" + std::to_string(k)), activation_func::abs));
    }
    t.add(eltwise("J1", {input_info("Y0"), input_info("Y1")}, eltwise_mode::sum));
    t.add(eltwise("J", {input_info("J1"), input_info("Y2")}, eltwise_mode::sum));
    t.add(activation("O", input_info("J"), activation_func::abs));
    return t;
}
const std::vector<primitive_id> pattern_a_order = {"in", "P", "X0", "Y0", "X1", "Y1", "J1", "X2", "Y2", "J", "O"};

// output view class (T9b): P -> OUTV (cbo output view); a later independent chain B1 -> B2 -> O2
topology output_view_topology() {
    topology t;
    t.add(input_layout("in", lay(4, 8)));
    t.add(input_layout("in2", lay(4, 8)));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(reorder("OUTV", input_info("P"), format::bfyx, data_types::f32));
    t.add(activation("B1", input_info("in2"), activation_func::relu));
    t.add(activation("B2", input_info("B1"), activation_func::abs));
    t.add(activation("O2", input_info("B2"), activation_func::abs));
    return t;
}
const std::vector<primitive_id> output_view_order = {"in", "P", "OUTV", "in2", "B1", "B2", "O2"};

// view with a user (P1C-V1 positive variant): P -> OUTV(view, output) -> U ; later chain
topology output_view_user_topology() {
    topology t;
    t.add(input_layout("in", lay(4, 8)));
    t.add(input_layout("in2", lay(4, 8)));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(reorder("OUTV", input_info("P"), format::bfyx, data_types::f32));
    t.add(activation("U", input_info("OUTV"), activation_func::abs));
    t.add(activation("B1", input_info("in2"), activation_func::relu));
    t.add(activation("B2", input_info("B1"), activation_func::abs));
    t.add(activation("O2", input_info("B2"), activation_func::abs));
    return t;
}
const std::vector<primitive_id> output_view_user_order = {"in", "P", "OUTV", "U", "in2", "B1", "B2", "O2"};

// concat predecessors with a long lived foreign class around them: M (view K with a late reader R) spans P1 / P2 / C
topology concat_point_topology() {
    topology t;
    t.add(input_layout("in", lay(4, 8)));
    t.add(input_layout("in1", lay(4, 8)));
    t.add(input_layout("in2", lay(4, 8)));
    t.add(activation("M", input_info("in"), activation_func::relu));
    t.add(crop("K", input_info("M"), tensor(1, 4, 8, 8), tensor(0, 0, 0, 0)));
    t.add(activation("E", input_info("M"), activation_func::abs));
    t.add(activation("P1", input_info("in1"), activation_func::relu));
    t.add(activation("P2", input_info("in2"), activation_func::abs));
    t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1, data_types::f32));
    t.add(activation("Q", input_info("C"), activation_func::abs));
    t.add(activation("R", input_info("K"), activation_func::abs));
    t.add(eltwise("S1", {input_info("E"), input_info("R")}, eltwise_mode::sum));
    t.add(concatenation("S1c", {input_info("S1"), input_info("S1")}, 1, data_types::f32));
    t.add(reorder("S2", input_info("Q"), format::bfyx, data_types::f32));
    t.add(eltwise("O", {input_info("S1c"), input_info("S2")}, eltwise_mode::sum));
    return t;
}
const std::vector<primitive_id> concat_point_order = {"in", "in1", "in2", "M", "K", "E", "P1", "P2", "C", "Q", "R", "S1", "S1c", "S2", "O"};
void prep_concat_point(program& p) {
    p.get_node("K").can_be_optimized(true);
    p.get_node("C").can_be_optimized(true);
    p.get_node("P1").can_share_buffer(false);
    p.get_node("P2").can_share_buffer(false);
}

// point sweep graph: the output view class of P lives to infinity; the concat predecessors P1 / P2 (zero-alloc members, with their own internal buffers) execute
// inside that interval and are covered by the class x node sweep only (their oooq entries are filtered, class x class gives (P, C))
topology inf_point_topology() {
    topology t;
    t.add(input_layout("in", lay(4, 8)));
    t.add(input_layout("in1", lay(4, 8)));
    t.add(input_layout("in2", lay(4, 8)));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(reorder("OUTV", input_info("P"), format::bfyx, data_types::f32));
    t.add(activation("P1", input_info("in1"), activation_func::relu));
    t.add(activation("P2", input_info("in2"), activation_func::abs));
    t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1, data_types::f32));
    t.add(activation("Q", input_info("C"), activation_func::abs));
    return t;
}
const std::vector<primitive_id> inf_point_order = {"in", "in1", "in2", "P", "OUTV", "P1", "P2", "C", "Q"};
void prep_inf_point(program& p) {
    p.get_node("OUTV").can_be_optimized(true);
    p.get_node("C").can_be_optimized(true);
    p.get_node("P1").can_share_buffer(false);
    p.get_node("P2").can_share_buffer(false);
}

// C1 counterexample (L28): P -> r1(rs) -> v(rs, output view); sibling r2(rs) of the same class after v
topology c1_topology() {
    topology t;
    t.add(input_layout("in", lay(4, 8)));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(reorder("r1", input_info("P"), format::bfyx, data_types::f32));
    t.add(reorder("v", input_info("r1"), format::bfyx, data_types::f32));
    t.add(reorder("r2", input_info("P"), format::bfyx, data_types::f32));
    t.add(activation("O2", input_info("r2"), activation_func::abs));
    return t;
}
const std::vector<primitive_id> c1_order = {"in", "P", "r1", "v", "r2", "O2"};
void prep_c1(program& p) {
    for (const auto* id : {"r1", "v", "r2"}) {
        p.get_node(id).set_runtime_skippable(true);
    }
}

// ---- the checks (true = the G+ mechanism worked) ----
bool chk_infinity(engine& eng) {   // L4 / L5 / L6
    hand_case c{output_view_topology, {"OUTV", "O2"}, output_view_order, [](program& p) { p.get_node("OUTV").can_be_optimized(true); }};
    auto on = build_and_run(eng, c, true);
    return both(*on, "P", "B1") && both(*on, "P", "B2");
}
bool chk_infinity_with_user(engine& eng) {   // L5 (P1C-V1 positive variant)
    hand_case c{output_view_user_topology, {"OUTV", "O2"}, output_view_user_order, [](program& p) { p.get_node("OUTV").can_be_optimized(true); }};
    auto on = build_and_run(eng, c, true);
    return both(*on, "P", "B1") && both(*on, "P", "B2");
}
bool chk_infinity_propagated(engine& eng) {   // L6: the output mark arrives on the view later (mutable_data style propagation), not through custom_outputs
    hand_case c{output_view_topology, {"O2"}, output_view_order, [](program& p) {
                    p.get_node("OUTV").can_be_optimized(true);
                    p.get_node("OUTV").set_output(true);
                }};
    auto on = build_and_run(eng, c, true);
    return both(*on, "P", "B1") && both(*on, "P", "B2");
}
bool chk_point_sweep(engine& eng) {   // L16
    hand_case c{inf_point_topology, {"OUTV", "Q"}, inf_point_order, prep_inf_point};
    auto on = build_and_run(eng, c, true);
    return both(*on, "P", "P1") && both(*on, "P", "P2");
}
bool chk_cpu_writer(engine& eng) {   // L7: a (maybe) CPU node keeps its oooq entries
    hand_case c{pattern_a_topology, {"O"}, pattern_a_order, [](program& p) { p.get_node("X1").set_preferred_impl_type(impl_types::cpu); }};
    auto off = build_and_run(eng, c, false);
    auto on = build_and_run(eng, c, true);
    return has(*off, "X0", "X1") && both(*on, "X0", "X1");
}
bool chk_cpu_reader(engine& eng) {   // L7b
    hand_case c{pattern_a_topology, {"O"}, pattern_a_order, [](program& p) { p.get_node("Y1").set_preferred_impl_type(impl_types::cpu); }};
    auto off = build_and_run(eng, c, false);
    auto on = build_and_run(eng, c, true);
    return has(*off, "X1", "X0") && both(*on, "X1", "X0");
}
bool chk_unmodeled(engine& eng) {   // L12: the F27 classes are ineligible
    const int64_t heads = 2, groups = 1, head_dim = 4, state_size = 8;
    topology t;
    t.add(input_layout("A", layout{ov::PartialShape{heads}, data_types::f32, format::bfyx}));
    t.add(input_layout("dt", layout{ov::PartialShape{-1, -1, heads}, data_types::f32, format::bfyx}));
    t.add(input_layout("B", layout{ov::PartialShape{-1, -1, groups, state_size}, data_types::f32, format::bfyx}));
    t.add(input_layout("x", layout{ov::PartialShape{-1, -1, heads, head_dim}, data_types::f32, format::bfyx}));
    t.add(input_layout("C", layout{ov::PartialShape{-1, -1, groups, state_size}, data_types::f32, format::bfyx}));
    t.add(input_layout("state_in", layout{ov::PartialShape{-1, heads, head_dim, state_size}, data_types::f32, format::bfyx}));
    t.add(activation("state", input_info("state_in"), activation_func::relu));
    t.add(selective_ssm("selective_ssm", {input_info("A"), input_info("dt"), input_info("B"), input_info("x"), input_info("C"), input_info("state")}));
    t.add(reorder("output", input_info("selective_ssm", 0), format::bfyx, data_types::f32));
    t.add(reorder("state_output", input_info("selective_ssm", 1), format::bfyx, data_types::f32));
    auto prog = hand(eng, t, {"output", "state_output"}, true);
    auto aa = alias_analysis::build(*prog);
    const auto axis = exec_axis::build(*prog);
    const auto lt = class_lifetimes::build(*prog, aa, axis);
    return !lt.eligible(prog->get_node("selective_ssm")) && !lt.eligible(prog->get_node("state"));
}
bool chk_same_class(engine& eng) {   // L28
    hand_case c{c1_topology, {"v", "O2"}, c1_order, prep_c1};
    auto off = build_and_run(eng, c, false);
    auto on = build_and_run(eng, c, true);
    return has(*off, "r1", "r2") && both(*on, "r1", "r2");
}

std::set<std::pair<std::string, std::string>> edges_of(program& p) {
    std::set<std::pair<std::string, std::string>> e;
    std::map<uint32_t, std::string> id_of;
    for (auto* n : p.get_processing_order()) {
        id_of[static_cast<uint32_t>(n->get_unique_id())] = n->id();
    }
    for (auto* n : p.get_processing_order()) {
        for (auto uid : n->get_memory_dependencies()) {
            e.emplace(n->id(), id_of.count(uid) ? id_of[uid] : "uid" + std::to_string(uid));
        }
    }
    return e;
}

}  // namespace

// ===================================================================================================================================
// pipeline cases
// ===================================================================================================================================

// L1. Pattern A, N = 4 sibling branches.
TEST(inorder_lifetime_gplus, L1_pattern_a_four_siblings) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        topology t;
        t.add(input_layout("in", lay(16, 32)));
        t.add(activation("P", input_info("in"), activation_func::relu));
        for (int k = 0; k < 4; ++k) {
            t.add(activation("X" + std::to_string(k), input_info("P"), activation_func::relu));
            t.add(activation("Y" + std::to_string(k), input_info("X" + std::to_string(k)), activation_func::abs));
        }
        t.add(eltwise("J1", {input_info("Y0"), input_info("Y1")}, eltwise_mode::sum));
        t.add(eltwise("J2", {input_info("J1"), input_info("Y2")}, eltwise_mode::sum));
        t.add(eltwise("J3", {input_info("J2"), input_info("Y3")}, eltwise_mode::sum));
        t.add(activation("O", input_info("J3"), activation_func::abs));
        return t;
    };
    auto feed = [](engine& e, network& n, int r) { n.set_input_data("in", filled(e, lay(16, 32), 1.f + r)); };
    const auto c = compare_case("L1 pattern A N=4", eng, make, feed, 1, {"O"}, run_opts{false, true, false});
    size_t only_off = 0;
    for (const auto& e : c.off.edges) {
        only_off += c.on.edges.count(e) ? 0 : 1;
    }
    EXPECT_GT(only_off, 0u) << "the switch relaxed no restriction on a Pattern A graph";
#ifdef GPU_DEBUG_CONFIG
    EXPECT_LT(c.on.pooled_bytes, c.off.pooled_bytes) << "Pattern A siblings must share blocks with the switch on (B0/D0 pool statistics)";
#else
    std::cout << "[ G+ ] L1: the pool byte assertion is compiled out without GPU_DEBUG_CONFIG (uncovered)" << std::endl;
#endif
}

// L2. Multi input join A -> X -> B, A -> u, B -> u.
TEST(inorder_lifetime_gplus, L2_multi_input_join) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        topology t;
        t.add(input_layout("in", lay(16, 32)));
        t.add(activation("A", input_info("in"), activation_func::relu));
        t.add(activation("X", input_info("A"), activation_func::relu));
        t.add(activation("B", input_info("X"), activation_func::abs));
        t.add(eltwise("u", {input_info("A"), input_info("B")}, eltwise_mode::sum));
        t.add(activation("O", input_info("u"), activation_func::abs));
        return t;
    };
    auto feed = [](engine& e, network& n, int r) { n.set_input_data("in", filled(e, lay(16, 32), 2.f + r)); };
    compare_case("L2 diamond", eng, make, feed, 1, {"O"}, run_opts{false, true, false});
}

// L3. cbo view whose reader is late.
TEST(inorder_lifetime_gplus, L3_view_with_a_late_reader) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        topology t;
        t.add(input_layout("in", lay(16, 16)));
        t.add(activation("P", input_info("in"), activation_func::relu));
        t.add(crop("K", input_info("P"), tensor(1, 8, 16, 16), tensor(0, 0, 0, 0)));
        t.add(activation("E", input_info("P"), activation_func::abs));
        t.add(activation("M", input_info("E"), activation_func::abs));
        t.add(activation("M2", input_info("M"), activation_func::abs));
        t.add(activation("R", input_info("K"), activation_func::abs));
        t.add(reorder("Mr", input_info("M2"), format::bfyx, data_types::f32));
        t.add(eltwise("O", {input_info("Mr"), input_info("R")}, eltwise_mode::sum));
        return t;
    };
    (void)make;
    // channel counts differ (16 vs 8): sum the cropped branch into a matching shape instead
    auto make2 = [] {
        topology t;
        t.add(input_layout("in", lay(16, 16)));
        t.add(activation("P", input_info("in"), activation_func::relu));
        t.add(crop("K", input_info("P"), tensor(1, 8, 16, 16), tensor(0, 0, 0, 0)));
        t.add(activation("E", input_info("P"), activation_func::abs));
        t.add(activation("M", input_info("E"), activation_func::abs));
        t.add(activation("M2", input_info("M"), activation_func::abs));
        t.add(activation("R", input_info("K"), activation_func::abs));
        t.add(crop("Mc", input_info("M2"), tensor(1, 8, 16, 16), tensor(0, 0, 0, 0)));
        t.add(eltwise("O", {input_info("Mc"), input_info("R")}, eltwise_mode::sum));
        return t;
    };
    auto feed = [](engine& e, network& n, int r) { n.set_input_data("in", filled(e, lay(16, 16), 1.f + r)); };
    compare_case("L3 view late reader", eng, make2, feed, 1, {"O"}, run_opts{false, true, true});
}

// L13. Static in-place concat (P1-B-S switch on in both runs; P1-B-D variant on the dynamic graph in L17).
TEST(inorder_lifetime_gplus, L13_static_inplace_concat_with_the_holder_pool) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        topology t;
        t.add(input_layout("in1", lay()));
        t.add(input_layout("in2", lay()));
        t.add(reorder("P1", input_info("in1"), format::bfyx, data_types::f16));
        t.add(reorder("P2", input_info("in2"), format::bfyx, data_types::f16));
        t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
        t.add(activation("Q", input_info("C"), activation_func::abs));
        t.add(reorder("out", input_info("Q"), format::bfyx, data_types::f32));
        t.add(input_layout("in3", lay()));
        t.add(activation("B1", input_info("in3"), activation_func::relu));
        t.add(crop("K", input_info("B1"), tensor(1, 8, 16, 16), tensor(0, 0, 0, 0)));
        t.add(activation("outK", input_info("K"), activation_func::abs));
        return t;
    };
    auto feed = [](engine& e, network& n, int r) {
        n.set_input_data("in1", filled(e, lay(), 1.f + r));
        n.set_input_data("in2", filled(e, lay(), 2.f + r));
        n.set_input_data("in3", filled(e, lay(), 3.f + r));
    };
    run_opts o;
    o.concat_pool = true;
    compare_case("L13 concat in place (holder pool on)", eng, make, feed, 1, {"out", "outK"}, o);
    o.concat_pool = false;
    compare_case("L13 concat in place (holder pool off)", eng, make, feed, 1, {"out", "outK"}, o);
}

// L14. oneDNN residual sum chain with the P1-C switch: x_proj -> f1 -> f2 -> p (oneDNN FC) ; res = sum(p, x_proj). The case asserts that the pipeline
// really formed an in-place oneDNN sum (otherwise it skips).
TEST(inorder_lifetime_gplus, L14_sum_chain_with_the_sum_root_pool) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN post-ops need supports_immad (uncovered)";
    }
    const layout in_l{ov::PartialShape{32, 16}, data_types::f16, format::bfyx};
    auto weights = [&](int variant) {
        layout l{ov::PartialShape{16, 16}, data_types::f16, format::bfyx};
        auto mem = eng.allocate_memory(l);
        std::vector<ov::float16> v(l.count());
        for (size_t k = 0; k < v.size(); k++) {
            v[k] = ov::float16(static_cast<float>((k * (5 + variant)) % 7) * 0.03125f - 0.0625f);
        }
        set_values(mem, v);
        return mem;
    };
    ov::intel_gpu::ImplForcingMap forced;
    auto make = [&] {
        topology t;
        t.add(input_layout("in", in_l));
        auto add_fc = [&](const std::string& id, const std::string& in, int variant, impl_types it) {
            t.add(data(id + "_w", weights(variant)));
            t.add(fully_connected(id, input_info(in), id + "_w"));
            forced[id] = ov::intel_gpu::ImplementationDesc{format::bfyx, "", it};
        };
        add_fc("x_proj", "in", 1, impl_types::ocl);
        add_fc("f1", "x_proj", 2, impl_types::ocl);
        add_fc("f2", "f1", 3, impl_types::ocl);
        add_fc("p", "f2", 0, impl_types::onednn);
        t.add(eltwise("res", {input_info("p"), input_info("x_proj")}, eltwise_mode::sum));
        add_fc("Z", "res", 9, impl_types::ocl);
        t.add(reorder("out_Z", input_info("Z"), format::bfyx, data_types::f32));
        return t;
    };
    (void)make();   // fills `forced`
    run_opts o;
    o.sum_root = true;
    o.forced = forced;
    bool sum_formed = false;
    {
        auto prog = program::build_program(eng, make(), make_cfg(eng, o), false, false);
        for (auto* n : prog->get_processing_order()) {
            sum_formed = sum_formed || onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*n) != -1;
        }
    }
    if (!sum_formed) {
        GTEST_SKIP() << "no oneDNN in-place sum was formed by the pipeline for this graph (uncovered, the case would pass vacuously)";
    }
    auto feed = [&](engine& e, network& n, int r) { n.set_input_data("in", filled_f16(e, in_l, 1.f + r)); };
    compare_case("L14 residual chain (sum_root_pool on)", eng, make, feed, 1, {"out_Z"}, o);
}

// L15. mul_inplace needs the gated-MLP pattern with the oneDNN post-op: not constructible without a matching fused pipeline.
TEST(inorder_lifetime_gplus, L15_mul_inplace_pair) {
    GTEST_SKIP() << "binary_mul_inplace needs a fully connected + eltwise(mul) oneDNN pipeline that forms the fused post-op (uncovered)";
}

// L17. Dynamic in-order graph with F9 (runtime concat predecessors moved), several shapes.
TEST(inorder_lifetime_gplus, L17_dynamic_in_order_multi_round) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        auto dyn = [] { return layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}; };
        topology t;
        t.add(input_layout("in1", dyn()));
        t.add(input_layout("in2", dyn()));
        t.add(eltwise("D", {input_info("in1"), input_info("in1")}, eltwise_mode::sum));
        t.add(eltwise("Z", {input_info("in2"), input_info("in2")}, eltwise_mode::sum));
        t.add(reorder("P0", input_info("D"), format::bfyx, data_types::f16));
        t.add(reorder("P1", input_info("Z"), format::bfyx, data_types::f16));
        t.add(concatenation("C", {input_info("P0"), input_info("P1")}, 1));
        t.add(reorder("output", input_info("C"), format::bfyx, data_types::f32));
        return t;
    };
    auto feed = [](engine& e, network& n, int r) {
        const int64_t c = 4 + 4 * r;
        n.set_input_data("in1", filled(e, lay(c, 8), 1.f + r));
        n.set_input_data("in2", filled(e, lay(c, 8), 2.f + r));
    };
    run_opts o;
    compare_case("L17 dynamic concat", eng, make, feed, 3, {"output"}, o);
    o.concat_pool = true;
    o.dyn_concat_pool = true;
    compare_case("L17 dynamic concat (P1-B-S + P1-B-D on)", eng, make, feed, 3, {"output"}, o);
}

// ===================================================================================================================================
// white-box cases
// ===================================================================================================================================
TEST(inorder_lifetime_gplus, L4_output_view_class_is_infinite) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    EXPECT_TRUE(chk_infinity(eng));
}
TEST(inorder_lifetime_gplus, L5_output_view_with_a_user_p1c_v1_positive) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    EXPECT_TRUE(chk_infinity_with_user(eng));
}
TEST(inorder_lifetime_gplus, L6_propagated_output_mark_is_infinite) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    EXPECT_TRUE(chk_infinity_propagated(eng));
}
TEST(inorder_lifetime_gplus, L7_cpu_writer_keeps_the_oooq_entry) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    EXPECT_TRUE(chk_cpu_writer(eng));
}
TEST(inorder_lifetime_gplus, L7b_cpu_reader_keeps_the_oooq_entry) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    EXPECT_TRUE(chk_cpu_reader(eng));
}

// L8 / L9 / L10 / L11: reason masks
TEST(inorder_lifetime_gplus, L8_maybe_cpu_dynamic_node_is_ineligible) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}));
    t.add(shape_of("E", input_info("in"), data_types::i32));
    t.add(reorder("O", input_info("E"), format::bfyx, data_types::f16));
    auto prog = hand(eng, t, {"O"}, true);
    auto aa = alias_analysis::build(*prog);
    const auto lt = class_lifetimes::build(*prog, aa, exec_axis::build(*prog));
    EXPECT_NE(lt.node_ineligible_mask(prog->get_node("E")) & li_fallback, 0u);
}
TEST(inorder_lifetime_gplus, L9_shape_of_reader_makes_the_class_ineligible) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", lay(4, 8)));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(shape_of("S", input_info("P"), data_types::i32));
    t.add(activation("R", input_info("P"), activation_func::abs));
    t.add(activation("O", input_info("R"), activation_func::abs));
    auto prog = hand(eng, t, {"O"}, true, {"in", "P", "S", "R", "O"});
    prog->get_node("R").can_be_optimized(true);
    auto aa = alias_analysis::build(*prog);
    const auto lt = class_lifetimes::build(*prog, aa, exec_axis::build(*prog));
    const auto mask = lt.node_ineligible_mask(prog->get_node("P"));
    EXPECT_NE(mask & li_shape_of_reader, 0u);
    EXPECT_NE(mask & li_fallback, 0u);
}
TEST(inorder_lifetime_gplus, L10_state_classes_are_ineligible) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", lay(4, 8)));
    t.add(read_value{"rv", {input_info("in")}, "v0", {lay(4, 8)}});
    t.add(activation("X", input_info("rv"), activation_func::abs));
    t.add(assign("as", {input_info("X")}, "v0", lay(4, 8)));
    auto prog = hand(eng, t, {"as"}, true);
    auto aa = alias_analysis::build(*prog);
    const auto lt = class_lifetimes::build(*prog, aa, exec_axis::build(*prog));
    EXPECT_NE(lt.node_ineligible_mask(prog->get_node("rv")) & li_persistent, 0u);
    EXPECT_NE(lt.node_ineligible_mask(prog->get_node("as")) & li_persistent, 0u);
    // the entries of the state nodes are untouched by the switch
    auto off = hand(eng, t, {"as"}, false);
    program_wrapper::prepare_memory_dependencies(*off);
    program_wrapper::prepare_memory_dependencies(*prog);
    EXPECT_EQ(edges_of(*off), edges_of(*prog));
}
TEST(inorder_lifetime_gplus, L11_lora_is_ineligible) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("main", layout{ov::PartialShape{1, 1, 256}, data_types::f32, format::bfyx}));
    t.add(input_layout("input", layout{ov::PartialShape{1, 1, 128}, data_types::f32, format::bfyx}));
    t.add(input_layout("a", layout{ov::PartialShape{16, 128}, data_types::f32, format::bfyx}));
    t.add(input_layout("alpha", layout{ov::PartialShape{1, 16}, data_types::f32, format::bfyx}));
    t.add(input_layout("b", layout{ov::PartialShape{256, 16}, data_types::f32, format::bfyx}));
    t.add(activation("fc_like", input_info("main"), activation_func::relu));
    t.add(lora("lora", {input_info("fc_like"), input_info("input"), input_info("a"), input_info("alpha"), input_info("b")}, true));
    t.add(activation("O", input_info("lora"), activation_func::abs));
    program::ptr prog;
    try {
        prog = hand(eng, t, {"O"}, true);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "lora hand graph cannot be built here: " << e.what();
    }
    auto aa = alias_analysis::build(*prog);
    const auto lt = class_lifetimes::build(*prog, aa, exec_axis::build(*prog));
    EXPECT_NE(lt.node_ineligible_mask(prog->get_node("lora")) & li_fallback, 0u);
    EXPECT_NE(lt.node_ineligible_mask(prog->get_node("fc_like")) & li_fallback, 0u);
}

TEST(inorder_lifetime_gplus, L12_unmodeled_selective_ssm_alias_is_ineligible) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    EXPECT_TRUE(chk_unmodeled(eng));
}

// L16. Point sweep: the internal buffer of a concat predecessor executes inside the interval of a foreign class.
TEST(inorder_lifetime_gplus, L16_point_sweep_covers_members_that_do_not_allocate) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    EXPECT_TRUE(chk_point_sweep(eng));
    // HEAD (switch off) restricts the same pairs through oooq: nothing is lost
    hand_case c{inf_point_topology, {"OUTV", "Q"}, inf_point_order, prep_inf_point};
    auto off = build_and_run(eng, c, false);
    EXPECT_TRUE(has(*off, "P", "P1"));
}

// L22. K5: the first non-data node (B) of the processing order; its last reader U sits before the independent chain of P.
TEST(inorder_lifetime_gplus, L22_first_node_gap) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    topology t;
    t.add(input_layout("in", lay(4, 8)));
    t.add(input_layout("in2", lay(4, 8)));
    t.add(activation("B", input_info("in"), activation_func::relu));
    t.add(activation("U", input_info("B"), activation_func::abs));
    t.add(activation("OU", input_info("U"), activation_func::abs));
    t.add(activation("P", input_info("in2"), activation_func::relu));
    t.add(activation("OP", input_info("P"), activation_func::abs));
    const std::vector<primitive_id> order = {"in", "in2", "B", "U", "OU", "P", "OP"};
    auto off = hand(eng, t, {"OU", "OP"}, false, order);
    program_wrapper::prepare_memory_dependencies(*off);
    auto on = hand(eng, t, {"OU", "OP"}, true, order);
    program_wrapper::prepare_memory_dependencies(*on);
    std::cout << "[ G+ ] L22 first node: off (B,P) " << has(*off, "B", "P") << has(*off, "P", "B") << " on " << has(*on, "B", "P") << has(*on, "P", "B") << std::endl;
    EXPECT_FALSE(has(*on, "P", "B")) << "B is dead before P is born: no restriction expected";
    EXPECT_FALSE(has(*on, "B", "P"));
}

// L23. A uid shared by two nodes makes both ineligible, their oooq entries are retained.
TEST(inorder_lifetime_gplus, L23_ambiguous_uid_is_ineligible_and_retained) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto prog = hand(eng, pattern_a_topology(), {"O"}, true, pattern_a_order, /*unique_ids=*/false);
    // no unique ids assigned at all: every node has uid 0
    auto aa = alias_analysis::build(*prog);
    const auto lt = class_lifetimes::build(*prog, aa, exec_axis::build(*prog));
    for (auto* n : prog->get_processing_order()) {
        EXPECT_NE(lt.node_ineligible_mask(*n) & li_ambiguous_uid, 0u) << n->id();
    }
}

// L26. added_beyond_g: every pair present with the switch on and absent with it off is two eligible nodes with overlapping class intervals.
TEST(inorder_lifetime_gplus, L26_added_pairs_are_explained_by_intervals) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    const std::vector<hand_case> cases = {
        {pattern_a_topology, {"O"}, pattern_a_order, nullptr},
        {output_view_topology, {"OUTV", "O2"}, output_view_order, [](program& p) { p.get_node("OUTV").can_be_optimized(true); }},
        {concat_point_topology, {"O"}, concat_point_order, prep_concat_point},
        {inf_point_topology, {"OUTV", "Q"}, inf_point_order, prep_inf_point},
    };
    size_t total_added = 0;
    for (const auto& c : cases) {
        auto off = build_and_run(eng, c, false);
        auto on = build_and_run(eng, c, true);
        auto aa = alias_analysis::build(*on);
        const auto axis = exec_axis::build(*on);
        const auto lt = class_lifetimes::build(*on, aa, axis);
        const auto eo = edges_of(*off);
        for (const auto& e : edges_of(*on)) {
            if (eo.count(e)) {
                continue;
            }
            ++total_added;
            std::cout << "[ G+ ] added_beyond_g " << e.first << " -> " << e.second << std::endl;
            const auto& a = on->get_node(e.first);
            const auto& b = on->get_node(e.second);
            EXPECT_TRUE(lt.eligible(a) && lt.eligible(b)) << e.first << "," << e.second;
            // some class of a and some class of b (or the position of b) overlap
            bool explained = false;
            for (size_t pa = 0; pa < std::max<size_t>(1, a.get_outputs_count()); ++pa) {
                const auto* ca = aa.class_of(a, static_cast<int32_t>(pa));
                if (ca == nullptr) {
                    continue;
                }
                const auto& ia = lt.interval_of(*ca);
                for (size_t pb = 0; pb < std::max<size_t>(1, b.get_outputs_count()); ++pb) {
                    const auto* cb = aa.class_of(b, static_cast<int32_t>(pb));
                    if (cb == nullptr) {
                        continue;
                    }
                    const auto& ib = lt.interval_of(*cb);
                    const uint64_t ad = ia.death_inf ? UINT64_MAX : ia.death, bd = ib.death_inf ? UINT64_MAX : ib.death;
                    explained = explained || (ia.birth <= bd && ib.birth <= ad);
                }
                const auto pb_pos = lt.position(b);
                const uint64_t ad = ia.death_inf ? UINT64_MAX : ia.death;
                explained = explained || (pb_pos && ia.birth <= *pb_pos && *pb_pos <= ad);
            }
            EXPECT_TRUE(explained) << e.first << "," << e.second << " has no overlapping interval";
        }
    }
    std::cout << "[ G+ ] L26 total added_beyond_g over the hand graphs: " << total_added << std::endl;
}

// L28 (C1 counterexample).
TEST(inorder_lifetime_gplus, L28_same_class_siblings_keep_oooq) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    EXPECT_TRUE(chk_same_class(eng));
}

// L29 (C2 white-box, PO-4). Entries with an ineligible endpoint are identical with the switch on and off; for node-level same-class pairs
// (both eligible, !classes_disjoint) the switch-on entry set is a SUPERSET of the switch-off set (the sweep only adds).
TEST(inorder_lifetime_gplus, L29_ineligible_endpoint_entries_unchanged_same_class_pairs_superset) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto rs_view_topology = [] {
        // R is a runtime-skippable view of the input layout in2; W reads R: (W, in2) can only come from folding through R
        topology t;
        t.add(input_layout("in1", lay(4, 8)));
        t.add(input_layout("in2", lay(4, 8)));
        t.add(activation("T", input_info("in1"), activation_func::relu));
        t.add(reorder("R", input_info("in2"), format::bfyx, data_types::f32));
        t.add(activation("W", input_info("R"), activation_func::abs));
        t.add(eltwise("O", {input_info("T"), input_info("W")}, eltwise_mode::sum));
        return t;
    };
    const std::vector<hand_case> cases = {
        {pattern_a_topology, {"O"}, pattern_a_order, nullptr},
        {pattern_a_topology, {"O"}, pattern_a_order, [](program& p) { p.get_node("X1").set_preferred_impl_type(impl_types::cpu); }},
        {output_view_topology, {"OUTV", "O2"}, output_view_order, [](program& p) { p.get_node("OUTV").can_be_optimized(true); }},
        {concat_point_topology, {"O"}, concat_point_order, prep_concat_point},
        {inf_point_topology, {"OUTV", "Q"}, inf_point_order, prep_inf_point},
        {c1_topology, {"v", "O2"}, c1_order, prep_c1},
        {rs_view_topology, {"O"}, {"in1", "in2", "T", "R", "W", "O"}, [](program& p) {
             p.get_node("R").set_runtime_skippable(true);
             p.get_node("R").can_be_optimized(true);
         }},
    };
    size_t checked = 0;
    size_t folded_entries = 0;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        auto off = build_and_run(eng, cases[ci], false);
        auto on = build_and_run(eng, cases[ci], true);
        auto aa = alias_analysis::build(*on);
        const auto lt = class_lifetimes::build(*on, aa, exec_axis::build(*on));
        for (auto* x : on->get_processing_order()) {
            for (auto* y : on->get_processing_order()) {
                if (x == y) {
                    continue;
                }
                const bool inelig = !lt.eligible(*x) || !lt.eligible(*y);
                const bool same_class = !inelig && !lt.classes_disjoint(*x, *y);
                if (!inelig && !same_class) {
                    continue;
                }
                ++checked;
                if (inelig) {
                    EXPECT_EQ(has(*off, x->id(), y->id()), has(*on, x->id(), y->id()))
                        << "case " << ci << ": entry (" << x->id() << ", " << y->id() << ") with an ineligible endpoint changed";
                } else if (has(*off, x->id(), y->id())) {
                    EXPECT_TRUE(has(*on, x->id(), y->id()))
                        << "case " << ci << ": same-class entry (" << x->id() << ", " << y->id() << ") present with the switch off is missing with it on";
                }
            }
        }
        if (ci == cases.size() - 1) {
            folded_entries = has(*off, "W", "in2") ? 1 : 0;
            EXPECT_TRUE(has(*off, "W", "in2")) << "the construction must produce the folded entry (W, in2) at HEAD";
            EXPECT_EQ(has(*off, "W", "in2"), has(*on, "W", "in2"));
        }
    }
    EXPECT_GT(checked, 0u);
    std::cout << "[ G+ ] L29 compared " << checked << " ordered pairs; (W,in2) fold entry present with the switch off: " << folded_entries << std::endl;
}

// L32. Each mutation switches ONE mechanism off; the check of the paired case must then fail (otherwise that case passes by accident).
TEST(inorder_lifetime_gplus, L32_mutations_are_detected) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    ASSERT_TRUE(chk_infinity(eng));
    ASSERT_TRUE(chk_infinity_with_user(eng));
    ASSERT_TRUE(chk_point_sweep(eng));
    ASSERT_TRUE(chk_unmodeled(eng));
    ASSERT_TRUE(chk_cpu_writer(eng));
    ASSERT_TRUE(chk_cpu_reader(eng));
    ASSERT_TRUE(chk_same_class(eng));
    {
        inorder_lifetime_mutations m;
        m.no_infinity = true;
        scoped_inorder_lifetime_mutations g(m);
        EXPECT_FALSE(chk_infinity(eng)) << "L4 does not depend on the infinite death of output classes";
        EXPECT_FALSE(chk_infinity_with_user(eng)) << "L5 does not depend on the infinite death of output classes";
    }
    {
        inorder_lifetime_mutations m;
        m.no_point_sweep = true;
        scoped_inorder_lifetime_mutations g(m);
        EXPECT_FALSE(chk_point_sweep(eng)) << "L16 does not depend on the class x node point sweep";
    }
    {
        inorder_lifetime_mutations m;
        m.no_unmodeled_alias = true;
        scoped_inorder_lifetime_mutations g(m);
        EXPECT_FALSE(chk_unmodeled(eng)) << "L12 does not depend on li_unmodeled_alias";
    }
    {
        inorder_lifetime_mutations m;
        m.no_cpu_exclusion = true;
        scoped_inorder_lifetime_mutations g(m);
        EXPECT_FALSE(chk_cpu_writer(eng)) << "L7 does not depend on the CPU exclusion";
        EXPECT_FALSE(chk_cpu_reader(eng)) << "L7b does not depend on the CPU exclusion";
    }
    {
        inorder_lifetime_mutations m;
        m.no_same_class_retention = true;
        scoped_inorder_lifetime_mutations g(m);
        EXPECT_FALSE(chk_same_class(eng)) << "L28 does not depend on the same-class retention";
    }
    // the guard restored the defaults
    EXPECT_TRUE(chk_infinity(eng));
}


// L30 (WEAK CHECK: the count is also 0 with the switch off on this graph, i.e. it does not prove that G+ closes a gap). With G+ on, the L3 step (5) closure of the promoted (eligible) classes adds nothing: G+ already closed the view owners. The count is only
// available in the class-level pass's log line, so the log is captured (the pass cannot be changed by this stage).
TEST(inorder_lifetime_gplus, L30_WEAK_closure_count_is_zero_but_also_zero_without_the_switch) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        topology t;
        t.add(input_layout("in1", lay()));
        t.add(input_layout("in2", lay()));
        t.add(reorder("P1", input_info("in1"), format::bfyx, data_types::f16));
        t.add(reorder("P2", input_info("in2"), format::bfyx, data_types::f16));
        t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
        t.add(activation("Q", input_info("C"), activation_func::abs));
        t.add(reorder("out", input_info("Q"), format::bfyx, data_types::f32));
        t.add(input_layout("in3", lay()));
        t.add(activation("B1", input_info("in3"), activation_func::relu));
        t.add(crop("K", input_info("B1"), tensor(1, 8, 16, 16), tensor(0, 0, 0, 0)));
        t.add(activation("outK", input_info("K"), activation_func::abs));
        return t;
    };
    auto closures_of = [&](bool lifetime, size_t& promoted) -> int {
        run_opts o;
        o.lifetime = lifetime;
        o.concat_pool = true;
        testing::internal::CaptureStdout();
        testing::internal::CaptureStderr();
        try {
            auto cfg = make_cfg(eng, o);
#ifdef GPU_DEBUG_CONFIG
            cfg.set_property(ov::intel_gpu::verbose(4));
#endif
            auto prog = program::build_program(eng, make(), cfg, false, false);
        } catch (...) {
        }
        const std::string out = testing::internal::GetCapturedStdout() + testing::internal::GetCapturedStderr();
        const std::string key = "view_owner_closures ";
        const auto pos = out.rfind(key);
        const auto ppos = out.rfind("promoted ");
        promoted = ppos == std::string::npos ? 0 : static_cast<size_t>(std::atoi(out.c_str() + ppos + 9));
        return pos == std::string::npos ? -1 : std::atoi(out.c_str() + pos + key.size());
    };
    size_t promoted_on = 0, promoted_off = 0;
    const int on = closures_of(true, promoted_on);
    const int off = closures_of(false, promoted_off);
    std::cout << "[ G+ ] L30 closures off/on " << off << "/" << on << ", promoted classes off/on " << promoted_off << "/" << promoted_on << std::endl;
    if (on < 0) {
        GTEST_SKIP() << "class-level log line not captured (debug logging unavailable): uncovered";
    }
    EXPECT_GT(promoted_on, 0u) << "no class was promoted: the case is vacuous";
    EXPECT_EQ(on, 0);
}

// PO-4. A multi-output node whose port 1 class is eligible but whose port 2 class is not (shape_of reader) is not eligible as a NODE. The oooq filter
// retains its entries, so the class x class sweep must not add anything for it either. Fault injection: after the compile the entries (dq, Z) and
// (X, Z) are erased and the sweep is re-run on its own: the entry of the eligible control pair (X, Z) comes back, the one of the multi-output node (dq, Z) must not.
TEST(inorder_lifetime_gplus, PO4_multi_output_node_with_an_ineligible_port_gets_no_sweep_entries) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    dynamic_quantize::Attributes cfg;
    cfg.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
    cfg.quantization_dt = data_types::i8;
    cfg.scale_dt = data_types::f16;
    cfg.zp_dt = data_types::f16;
    cfg.group_sizes = {1, 1, 32};
    cfg.scales_zp_output_order = {0, 1, 2};
    cfg.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    const ov::PartialShape in_ps{-1, 4, 32};
    const ov::PartialShape sc_ps{-1, 4, 1};
    topology t;
    t.add(input_layout("input", layout{in_ps, data_types::f32, format::bfyx}));
    t.add(reorder("reorder_1", input_info("input"), layout{in_ps, data_types::f16, format::bfyx}));
    t.add(dynamic_quantize("dq", input_info("reorder_1"), cfg));
    t.add(reorder("reorder_data", input_info("dq", 0), layout{in_ps, data_types::f16, format::bfyx}));
    t.add(reorder("reorder_scale", input_info("dq", 1), layout{sc_ps, data_types::f16, format::bfyx}));
    t.add(reorder("reorder_zp", input_info("dq", 2), layout{sc_ps, data_types::f16, format::bfyx}));
    t.add(shape_of("S", input_info("dq", 2), data_types::i32));
    t.add(input_layout("in2", layout{ov::PartialShape{-1, 4, 32}, data_types::f32, format::bfyx}));
    t.add(activation("X", input_info("in2"), activation_func::relu));
    t.add(activation("Z", input_info("X"), activation_func::abs));
    t.add(activation("OZ", input_info("Z"), activation_func::abs));
    const std::vector<primitive_id> order = {"input", "reorder_1", "dq", "reorder_data", "reorder_scale", "reorder_zp", "S", "in2", "X", "Z", "OZ"};
    auto prog = hand(eng, t, {"reorder_data", "reorder_scale", "reorder_zp", "OZ"}, true, order);
    for (const char* id : {"reorder_1", "reorder_data", "reorder_scale", "reorder_zp"}) {
        prog->get_node(id).can_be_optimized(true);
    }
    program_wrapper::prepare_memory_dependencies(*prog);

    ASSERT_NE(prog->get_alias_analysis(), nullptr);
    const auto& aa = *prog->get_alias_analysis();   // the pass walks the program's own analysis: the engine must be built from the same object
    const auto axis = exec_axis::build(*prog);
    ASSERT_TRUE(axis.valid());
    const auto lt = class_lifetimes::build(*prog, aa, axis);
    auto& dq = prog->get_node("dq");
    ASSERT_GE(dq.get_outputs_count(), 3u);
    const auto* c0 = aa.class_of(dq, 0);
    const auto* c1 = aa.class_of(dq, 1);
    ASSERT_NE(c0, nullptr);
    ASSERT_NE(c1, nullptr);
    ASSERT_EQ(lt.class_ineligible_mask(*c0), 0u) << "precondition: the port 0 class is eligible, mask " << lt.class_ineligible_mask(*c0) << " fallback " << c0->fallback;
    ASSERT_NE(lt.class_ineligible_mask(*c1), 0u) << "precondition: a class rooted at port 1 is ineligible (fb_nonzero_port_root)";
    ASSERT_FALSE(lt.eligible(dq)) << "precondition: the node is not eligible";
    bool allocates_port0 = false;
    for (const auto* a : lt.pool_allocators(*c0)) {
        allocates_port0 = allocates_port0 || a == &dq;
    }
    ASSERT_TRUE(allocates_port0) << "precondition: dq is a pool allocator of the eligible port 0 class";
    ASSERT_TRUE(lt.eligible(prog->get_node("Z")));
    ASSERT_TRUE(lt.eligible(prog->get_node("X")));
    ASSERT_TRUE(has(*prog, "dq", "Z"));
    const auto erase = [&](const std::string& a, const std::string& b) {
        for (const auto& pr : {std::make_pair(a, b), std::make_pair(b, a)}) {
            auto& v = const_cast<std::vector<uint32_t>&>(prog->get_node(pr.first).get_memory_dependencies());
            v.erase(std::remove(v.begin(), v.end(), static_cast<uint32_t>(prog->get_node(pr.second).get_unique_id())), v.end());
        }
    };
    // control pair: X and Z are both eligible, their classes differ, and X's class (read by Z) intersects Z's class at Z's position.
    ASSERT_NE(aa.class_of(prog->get_node("X"), 0), aa.class_of(prog->get_node("Z"), 0)) << "precondition: control classes differ";
    ASSERT_TRUE(has(*prog, "X", "Z")) << "precondition: the compile produced the control entry";
    erase("dq", "Z");
    erase("X", "Z");
    ASSERT_FALSE(has(*prog, "dq", "Z"));
    ASSERT_FALSE(has(*prog, "X", "Z"));
    size_t added = 0;
    inorder_lifetime_memory_dependencies(lt, &added).run(*prog);
    EXPECT_TRUE(has(*prog, "X", "Z")) << "the sweep must restore the entry of the eligible control pair (positive control)";
    EXPECT_TRUE(has(*prog, "Z", "X"));
    EXPECT_GT(added, 0u) << "the sweep added nothing: the control is vacuous";
    EXPECT_FALSE(has(*prog, "dq", "Z")) << "the sweep added an entry for a node that is not eligible (PO-4)";
    EXPECT_FALSE(has(*prog, "Z", "dq"));
}

// PO-4b (CE-1, restriction level only: the network is never executed, MO-i makes this configuration unsafe at runtime). x is a static multi-output node:
// port 0 is the allocator of its own class K0 (last read by Q, before h), port 1 is a slot of the in-place concat h (x is a member of K_h). The only
// producer of (x, h) is item x item (K_h's interval against K0's), a node level classes_disjoint guard in link would lose it.
// Fault injection: erase (x,h) and (h,x), re-run only the sweep, both directions must come back.
TEST(inorder_lifetime_gplus, PO4b_sweep_links_cross_class_buffers_of_same_class_nodes) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto input_mem = eng.allocate_memory({data_types::f32, format::bfyx, {2, 4, 2, 2}});
    auto top_k_input = eng.allocate_memory({data_types::f32, format::bfyx, {1, 1, 1, 1}});
    topology t;
    t.add(input_layout("in", input_mem->get_layout()));
    t.add(input_layout("in2", input_mem->get_layout()));
    t.add(cldnn::data("const", {top_k_input}));
    auto arg = arg_max_min("x", {input_info("in"), input_info("const")}, ov::op::TopKMode::MAX, 2, 0, ov::op::TopKSortType::SORT_VALUES, false, false,
                           data_types::f32, 2);
    arg.output_paddings = {padding(), padding()};
    arg.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
    t.add(arg);
    t.add(activation("Q", input_info("x", 0), activation_func::abs));
    t.add(activation("O1", input_info("Q"), activation_func::relu));
    t.add(activation("p2", input_info("in2"), activation_func::abs));
    t.add(concatenation("h", {input_info("x", 1), input_info("p2")}, 0, data_types::f32));
    t.add(activation("O", input_info("h"), activation_func::abs));
    const std::vector<primitive_id> order = {"in", "in2", "const", "x", "Q", "O1", "p2", "h", "O"};
    auto prog = hand(eng, t, {"O1", "O"}, true, order);
    ASSERT_EQ(prog->get_node("x").get_outputs_count(), 2u);
    prog->get_node("h").can_be_optimized(true);
    prog->get_node("p2").can_share_buffer(false);
    program_wrapper::prepare_memory_dependencies(*prog);

    ASSERT_NE(prog->get_alias_analysis(), nullptr);
    const auto& aa = *prog->get_alias_analysis();
    const auto axis = exec_axis::build(*prog);
    ASSERT_TRUE(axis.valid());
    const auto lt = class_lifetimes::build(*prog, aa, axis);
    auto& x = prog->get_node("x");
    auto& h = prog->get_node("h");
    const auto* k0 = aa.class_of(x, 0);
    const auto* k1 = aa.class_of(x, 1);
    ASSERT_NE(k0, nullptr);
    ASSERT_NE(k1, nullptr);
    ASSERT_NE(k0, k1) << "precondition: x has two distinct port classes";
    ASSERT_EQ(k1, aa.class_of(h, 0)) << "precondition: port 1 of x is a slot of the concat h (x is in K_h)";
    ASSERT_TRUE(lt.eligible(x)) << "precondition: x is eligible";
    ASSERT_TRUE(lt.eligible(h)) << "precondition: h is eligible";
    ASSERT_FALSE(lt.classes_disjoint(x, h)) << "precondition: x and h share a class";
    ASSERT_TRUE(has(*prog, "x", "h")) << "precondition: the compile produced (x, h) with the switch on";

    const auto erase = [&](const std::string& a, const std::string& b) {
        for (const auto& pr : {std::make_pair(a, b), std::make_pair(b, a)}) {
            auto& v = const_cast<std::vector<uint32_t>&>(prog->get_node(pr.first).get_memory_dependencies());
            v.erase(std::remove(v.begin(), v.end(), static_cast<uint32_t>(prog->get_node(pr.second).get_unique_id())), v.end());
        }
    };
    erase("x", "h");
    ASSERT_FALSE(has(*prog, "x", "h"));
    ASSERT_FALSE(has(*prog, "h", "x"));
    size_t added = 0;
    inorder_lifetime_memory_dependencies(lt, &added).run(*prog);
    EXPECT_TRUE(has(*prog, "x", "h")) << "the sweep must link the K0 buffer of x with the class K_h although x is a member of K_h";
    EXPECT_TRUE(has(*prog, "h", "x"));
    EXPECT_GT(added, 0u);
}

// ===================================================================================================================================
// fix round: B (hardening) and E2 / E3 (experiments)
// ===================================================================================================================================

// L2 white-box: A -> X -> B, A -> u, B -> u. Every restriction a diamond needs is present in both directions with the switch on.
TEST(inorder_lifetime_gplus, L2b_diamond_entries_are_present_in_both_directions) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        topology t;
        t.add(input_layout("in", lay(4, 8)));
        t.add(activation("A", input_info("in"), activation_func::relu));
        t.add(activation("X", input_info("A"), activation_func::relu));
        t.add(activation("B", input_info("X"), activation_func::abs));
        t.add(eltwise("u", {input_info("A"), input_info("B")}, eltwise_mode::sum));
        t.add(activation("O", input_info("u"), activation_func::abs));
        return t;
    };
    hand_case c{make, {"O"}, {"in", "A", "X", "B", "u", "O"}, nullptr};
    auto on = build_and_run(eng, c, true);
    EXPECT_TRUE(both(*on, "A", "X")) << "A must outlive X (read by u)";
    EXPECT_TRUE(both(*on, "A", "B")) << "A is read by u together with B";
}

// L10 (may_alias): the answers of network::may_alias for every (output, input) pair are identical with the switch off and on.
TEST(inorder_lifetime_gplus, L10b_may_alias_answers_are_unchanged) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        topology t;
        t.add(input_layout("in1", lay(4, 8)));
        t.add(input_layout("in2", lay(4, 8)));
        t.add(activation("A", input_info("in1"), activation_func::relu));
        t.add(eltwise("O1", {input_info("A"), input_info("in1")}, eltwise_mode::sum));   // writer that reads its own input
        t.add(activation("B", input_info("in2"), activation_func::abs));
        t.add(activation("O2", input_info("B"), activation_func::abs));
        return t;
    };
    std::map<std::string, bool> answers[2];
    for (int sw = 0; sw < 2; ++sw) {
        run_opts o;
        o.lifetime = sw == 1;
        o.optimize = false;
        auto prog = program::build_program(eng, make(), make_cfg(eng, o), false, false);
        network net(prog, 0);
        for (const auto* out : {"O1", "O2"}) {
            for (const auto* in : {"in1", "in2"}) {
                answers[sw][std::string(out) + "<-" + in] = net.may_alias(out, in);
            }
        }
    }
    EXPECT_EQ(answers[0], answers[1]);
    size_t trues = 0;
    for (const auto& kv : answers[0]) {
        trues += kv.second ? 1 : 0;
    }
    std::cout << "[ G+ ] L10b may_alias: " << answers[0].size() << " pairs compared, " << trues << " answer true" << std::endl;
}

// C2 deep view chain (depth 4) plus a runtime-skippable sibling: entries with an ineligible endpoint, and same-class pairs, are identical to the
// switch-off run. Pairs with both endpoints eligible in different classes may differ (reported).
TEST(inorder_lifetime_gplus, C2_deep_view_chain_leaf_filter_changes_only_eligible_pairs) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        topology t;
        t.add(input_layout("in", lay(4, 8)));
        t.add(input_layout("in2", lay(4, 8)));
        t.add(activation("P", input_info("in"), activation_func::relu));
        t.add(reorder("v1", input_info("P"), format::bfyx, data_types::f32));
        t.add(reorder("v2", input_info("v1"), format::bfyx, data_types::f32));
        t.add(reorder("v3", input_info("v2"), format::bfyx, data_types::f32));
        t.add(reorder("v4", input_info("v3"), format::bfyx, data_types::f32));
        t.add(activation("E", input_info("v4"), activation_func::abs));
        t.add(activation("B1", input_info("in2"), activation_func::relu));
        t.add(activation("B2", input_info("B1"), activation_func::abs));
        t.add(eltwise("O", {input_info("E"), input_info("B2")}, eltwise_mode::sum));
        return t;
    };
    hand_case c{make, {"O"}, {"in", "in2", "P", "v1", "v2", "v3", "v4", "B1", "E", "B2", "O"}, [](program& p) {
                    for (const auto* id : {"v1", "v2", "v3", "v4"}) {
                        p.get_node(id).can_be_optimized(true);
                    }
                    p.get_node("v3").set_runtime_skippable(true);
                }};
    auto off = build_and_run(eng, c, false);
    auto on = build_and_run(eng, c, true);
    auto aa = alias_analysis::build(*on);
    const auto lt = class_lifetimes::build(*on, aa, exec_axis::build(*on));
    size_t checked = 0, relaxed = 0;
    for (auto* x : on->get_processing_order()) {
        for (auto* y : on->get_processing_order()) {
            if (x == y) {
                continue;
            }
            const bool free_pair = lt.eligible(*x) && lt.eligible(*y) && lt.classes_disjoint(*x, *y);
            if (free_pair) {
                relaxed += has(*off, x->id(), y->id()) != has(*on, x->id(), y->id()) ? 1 : 0;
                continue;
            }
            ++checked;
            EXPECT_EQ(has(*off, x->id(), y->id()), has(*on, x->id(), y->id())) << "(" << x->id() << ", " << y->id() << ")";
        }
    }
    EXPECT_GT(checked, 0u);
    std::cout << "[ G+ ] C2 deep chain: " << checked << " constrained pairs identical, " << relaxed << " free pairs differ" << std::endl;
}

// E2 / L26 (non-vacuous). The root P has a runtime-skippable gather r (aliases P when it skips) and a LATE reader Lr (a concat with Qb). A class Q
// (Qa -> Qb) executes inside the interval of P's class but after the last reader of r. With the class wide interval the sweep restricts (r, Qa)
// although HEAD does not (G+ r2 added it). P2-a.1: by default r is swept with its own member interval and the entry is absent; the mutation
// may_members_use_class_interval (P2-a r2 behaviour) adds it. Rounds alternate skip / executed.
namespace {
topology gather_topology() {
    topology t;
    t.add(input_layout("in1", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
    t.add(input_layout("idx", layout{ov::PartialShape::dynamic(2), data_types::i32, format::bfyx}));
    t.add(activation("P", input_info("in1"), activation_func::relu));
    t.add(reshape("idxs", input_info("idx"), false, {-1}, {-1}, reshape::reshape_mode::base));
    t.add(gather("r", input_info("P"), input_info("idxs"), 1, 3, ov::Shape{}, 0, true));
    t.add(activation("Ur", input_info("r"), activation_func::abs));
    t.add(activation("Qa", input_info("Ur"), activation_func::relu));
    t.add(activation("Qb", input_info("Qa"), activation_func::abs));
    t.add(concatenation("Lr", {input_info("P"), input_info("Qb")}, 1));
    t.add(activation("out", input_info("Lr"), activation_func::abs));
    return t;
}
void gather_feed(engine& e, network& n, int round) {
    const bool skip_round = round % 2 == 0;
    const int64_t len = skip_round ? 1 : 11, idx_len = skip_round ? 1 : 6;
    n.set_input_data("in1", filled(e, layout{ov::PartialShape{1, len, 8}, data_types::f32, format::bfyx}, 1.f + round));
    auto idx = e.allocate_memory(layout{ov::PartialShape{1, idx_len}, data_types::i32, format::bfyx});
    std::vector<int32_t> v(static_cast<size_t>(idx_len));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<int32_t>(i);
    }
    set_values(idx, v);
    n.set_input_data("idx", idx);
}
}  // namespace

TEST(inorder_lifetime_gplus, E2_may_member_swept_by_its_own_interval_adds_no_entry_the_class_interval_mode_adds) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    std::map<std::string, size_t> pos;
    auto inspect = [&](program& p) {
        const auto axis = exec_axis::build(p);
        for (const auto* id : {"P", "r", "Ur", "Qa", "Qb", "Lr", "out"}) {
            try {
                if (auto q = axis.position(p.get_node(id))) {
                    pos[id] = *q;
                }
            } catch (...) {
            }
        }
    };
    run_opts base;
    base.optimize = false;
    auto ref_o = base;
    ref_o.pool = false;
    const int rounds = 4;
    const auto ref = run_pipeline(eng, gather_topology(), gather_feed, rounds, {"out"}, ref_o);
    const auto off = run_pipeline(eng, gather_topology(), gather_feed, rounds, {"out"}, base);
    auto on_o = base;
    on_o.lifetime = true;
    const auto on = run_pipeline(eng, gather_topology(), gather_feed, rounds, {"out"}, on_o, inspect);
    auto hook_o = on_o;
    hook_o.mutate = [](inorder_lifetime_mutations& m) { m.may_members_use_class_interval = true; };
    const auto hook = run_pipeline(eng, gather_topology(), gather_feed, rounds, {"out"}, hook_o);
    std::string have;
    for (const auto& kv : pos) {
        have += kv.first + "=" + std::to_string(kv.second) + " ";
    }
    ASSERT_TRUE(pos.count("r") && pos.count("Qa") && pos.count("Lr")) << "the optimizer did not keep r / Qa / Lr under these names; have: " << have;
    EXPECT_LT(pos["P"], pos["r"]);
    EXPECT_LT(pos["Ur"], pos["Qa"]) << "Q must execute after the last reader of r";
    EXPECT_LT(pos["Qb"], pos["Lr"]) << "Lr (late reader of P) must execute after Q";
    const auto e = [](const run_result& r, const char* a, const char* b) { return r.edges.count({a, b}) != 0; };
    std::cout << "[ G+ ] E2 (r,Qa) restricted: off " << e(off, "r", "Qa") << " on " << e(on, "r", "Qa") << " on+hook " << e(hook, "r", "Qa") << "; entries off/on/hook "
              << off.edges.size() << "/" << on.edges.size() << "/" << hook.edges.size() << std::endl;
    EXPECT_FALSE(e(off, "r", "Qa")) << "HEAD does not restrict (r, Qa): r is dead before Qa starts";
    EXPECT_FALSE(e(on, "r", "Qa") || e(on, "Qa", "r")) << "P2-a.1: r is swept with its own member interval, the over-approximating entry is gone";
    EXPECT_TRUE(e(hook, "r", "Qa") && e(hook, "Qa", "r")) << "the mutation (class wide interval, P2-a r2) restricts (r, Qa): discriminates the member interval";
    // I-2: entry set of the default mode is a subset of the class-interval mode
    for (const auto& pr : on.edges) {
        EXPECT_TRUE(hook.edges.count(pr)) << "I-2 violated: (" << pr.first << ", " << pr.second << ") only in the member-interval mode";
    }
    // the owner P of the class stays restricted against Q in all variants that matter: P itself is swept with the class interval
    EXPECT_TRUE(e(on, "P", "Qa")) << "P is swept with the class interval";
    // independent check of the added entry (L26): P's class is {P, r}; its readers are r, Lr and Ur; Qa lives from its own position to its reader Qb.
    // The manual intervals use positions and user lists only, no class_lifetimes
    EXPECT_LE(pos["P"], pos["Qa"]);
    EXPECT_GE(pos["Lr"], pos["Qb"]);   // [P, Lr] contains [Qa, Qb]: the class wide interval overlaps Q ...
    EXPECT_LT(pos["Ur"], pos["Qa"]);   // ... while r's own interval [r, Ur] does not: the added entry is over-approximation, not a HEAD gap
    // correctness: all variants equal the memory_pool=false reference on every round (r skips in even rounds, executes in odd rounds), V2b clean
    EXPECT_EQ(ref.outs, off.outs);
    EXPECT_EQ(ref.outs, on.outs);
    EXPECT_EQ(ref.outs, hook.outs);
    EXPECT_EQ(on.v2b_defects, 0u);
    EXPECT_EQ(hook.v2b_defects, 0u);
#ifdef GPU_DEBUG_CONFIG
    // not asserted as a bound: with fewer entries the pool may hold more or less; both numbers are reported below (E2 r2 reported 1312 -> 1504 bytes)
#endif
    std::cout << "[ G+ ] E2 pooled bytes off/on/hook " << off.pooled_bytes << "/" << on.pooled_bytes << "/" << hook.pooled_bytes << ", v2b reads on/hook " << on.v2b_reads
              << "/" << hook.v2b_reads << std::endl;
}

// E3. P1C-V1 end to end: the output view Y of P has a user U, and a later chain is reachable from P through U. HEAD's restriction folding stops at
// the output view; with the switch on the class of P lives to infinity.
TEST(inorder_lifetime_gplus, E3_output_view_with_a_user_end_to_end) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto make = [] {
        topology t;
        t.add(input_layout("in", lay(16, 16)));
        t.add(activation("P", input_info("in"), activation_func::relu));
        t.add(reshape("Y", input_info("P"), false, {1, 16, 256}, ov::PartialShape{1, 16, 256}, reshape::reshape_mode::base));
        t.add(activation("U", input_info("Y"), activation_func::abs));
        t.add(activation("B1", input_info("U"), activation_func::relu));
        t.add(activation("B2", input_info("B1"), activation_func::abs));
        t.add(activation("B3", input_info("B2"), activation_func::relu));
        t.add(activation("O2", input_info("B3"), activation_func::abs));
        return t;
    };
    auto feed = [](engine& e, network& n, int r) { n.set_input_data("in", filled(e, lay(16, 16), 1.f + r)); };
    // outputs: Y (the view) and O2 ; compare outputs of Y against the reference by name
    case_result c;
    run_opts base;
    base.optimize = true;
    base.custom_outputs = {"Y", "O2"};
    auto ref_o = base;
    ref_o.pool = false;
    auto on_o = base;
    on_o.lifetime = true;
    c.ref = run_pipeline(eng, make(), feed, 1, {"Y", "O2"}, ref_o);
    c.off = run_pipeline(eng, make(), feed, 1, {"Y", "O2"}, base);
    c.on = run_pipeline(eng, make(), feed, 1, {"Y", "O2"}, on_o);
    std::cout << "[ G+ ] E3 switch off: outputs equal reference " << (c.off.outs == c.ref.outs) << ", v2b defects " << c.off.v2b_defects << "; switch on: outputs equal reference "
              << (c.on.outs == c.ref.outs) << ", v2b defects " << c.on.v2b_defects << std::endl;
    EXPECT_EQ(c.on.outs, c.ref.outs);
    EXPECT_EQ(c.on.v2b_defects, 0u);
    if (c.off.outs == c.ref.outs && c.off.v2b_defects == 0) {
        std::cout << "[ G+ ] E3: the construction is CLEAN with the switch off (no P1C-V1 corruption reproduced here)" << std::endl;
    }
}

// ===================================================================================================================================
// G1: all-build consistency check between network::_exec_order and the execution axis
// ===================================================================================================================================
namespace {
program::ptr g1_program(engine& eng, bool lifetime) {
    topology t;
    t.add(input_layout("in", lay(16, 32)));
    t.add(activation("A", input_info("in"), activation_func::relu));
    t.add(activation("B", input_info("A"), activation_func::abs));
    t.add(activation("O", input_info("B"), activation_func::relu));
    run_opts o;
    o.lifetime = lifetime;
    o.optimize = false;
    return program::build_program(eng, t, make_cfg(eng, o), false, false);
}
}  // namespace

TEST(inorder_lifetime_gplus, G1_1_network_builds_when_exec_order_equals_axis) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    auto prog = g1_program(eng, true);
    ASSERT_TRUE(evaluate_inorder_lifetime_gate(*prog, exec_axis::build(*prog)).open);
    std::shared_ptr<network> net;
    ASSERT_NO_THROW(net = std::make_shared<network>(prog, 0));
    net->set_input_data("in", filled(eng, lay(16, 32), 1.f));
    ASSERT_NO_THROW(net->execute());
}

TEST(inorder_lifetime_gplus, G1_2_switch_off_never_checks) {
    auto& eng = get_test_engine();
    auto prog = g1_program(eng, false);
    ASSERT_NO_THROW(network(prog, 0));
}

TEST(inorder_lifetime_gplus, G1_3_verify_order_detects_each_kind_of_mismatch) {
    auto& eng = get_test_engine();
    auto prog = g1_program(eng, true);
    const auto axis = exec_axis::build(*prog);
    if (!axis.valid()) {
        GTEST_SKIP() << "axis not valid on this engine (queue forced to out_of_order); uncovered";
    }
    std::vector<const program_node*> order;
    for (auto* n : prog->get_processing_order()) {
        if (!n->is_type<data>()) {
            order.push_back(n);
        }
    }
    ASSERT_EQ(order.size(), axis.size());
    EXPECT_TRUE(axis.verify_order(order).empty());
    ASSERT_GE(order.size(), 3u);
    auto swapped = order;
    std::swap(swapped[1], swapped[2]);
    EXPECT_FALSE(axis.verify_order(swapped).empty()) << "swapped neighbours not detected";
    auto shorter = order;
    shorter.pop_back();
    EXPECT_FALSE(axis.verify_order(shorter).empty()) << "missing node not detected";
    auto foreign = order;
    foreign.back() = nullptr;
    // a node that is not on the axis: use a node of another program
    auto other = g1_program(eng, true);
    foreign.back() = &other->get_node("O");
    EXPECT_FALSE(axis.verify_order(foreign).empty()) << "foreign node not detected";
    // the same check with a shifted injected axis (for_test): position mismatch
    std::unordered_map<const program_node*, uint32_t> shifted;
    uint32_t i = 1;
    for (auto* n : order) {
        shifted.emplace(n, i++);
    }
    const auto bad_axis = exec_axis::for_test(exec_axis::status::ok, shifted);
    EXPECT_FALSE(bad_axis.verify_order(order).empty());
    // invalid axis: not applicable
    EXPECT_TRUE(exec_axis::for_test(exec_axis::status::not_in_order, {}).verify_order(order).empty());
}

// ===================================================================================================================================
// P2-a.1: MAY members of eligible classes are swept with their own member interval (allocator_interval)
// ===================================================================================================================================
namespace {
using mut_fn = std::function<void(inorder_lifetime_mutations&)>;

struct item_row {
    std::string id;
    uint16_t port;
    alias_role role;
    sweep_interval iv;
};

// The items of the sweep, recomputed from the compiled program with the same engine (allocator_interval) under an optional mutation.
std::vector<item_row> sweep_rows(program& p, const mut_fn& mutate = nullptr) {
    std::unique_ptr<scoped_inorder_lifetime_mutations> guard;
    if (mutate) {
        inorder_lifetime_mutations m;
        mutate(m);
        guard = std::make_unique<scoped_inorder_lifetime_mutations>(m);
    }
    std::unique_ptr<alias_analysis> own;
    const alias_analysis* aa = p.get_alias_analysis();
    if (aa == nullptr) {
        own = std::make_unique<alias_analysis>(alias_analysis::build(p));
        aa = own.get();
    }
    std::vector<item_row> rows;
    const auto axis = exec_axis::build(p);
    if (!axis.valid()) {
        return rows;
    }
    const auto lt = class_lifetimes::build(p, *aa, axis);
    for (const auto& k : aa->classes()) {
        if (lt.class_ineligible_mask(k) != 0 || lt.pool_allocators(k).empty() || !lt.interval_of(k).known) {
            continue;
        }
        for (const auto& m : k.members) {
            if ((m.role != alias_role::allocator && m.role != alias_role::may_allocate_member) || !m.node->may_use_mempool() || !lt.eligible(*m.node)) {
                continue;
            }
            rows.push_back({m.node->id(), m.id.index, m.role, lt.allocator_interval(k, m)});
        }
    }
    return rows;
}

size_t count_src(const std::vector<item_row>& rows, sweep_interval_source s) {
    return static_cast<size_t>(std::count_if(rows.begin(), rows.end(), [&](const item_row& r) { return r.iv.src == s; }));
}
const item_row* row_of(const std::vector<item_row>& rows, const std::string& id, uint16_t port = 0) {
    for (const auto& r : rows) {
        if (r.id == id && r.port == port) {
            return &r;
        }
    }
    return nullptr;
}

struct containment_result {
    size_t checked = 0, violations = 0;
};
using interval_provider = std::function<class_interval(const class_lifetimes&, const program_node&, uint16_t, const class_interval& cls)>;
// I-1: for every MAY non-root member of every eligible class, member_interval is inside the class interval (or the class lives to infinity)
containment_result check_containment(program& p, const interval_provider& provider = nullptr) {
    containment_result res;
    std::unique_ptr<alias_analysis> own;
    const alias_analysis* aa = p.get_alias_analysis();
    if (aa == nullptr) {
        own = std::make_unique<alias_analysis>(alias_analysis::build(p));
        aa = own.get();
    }
    const auto axis = exec_axis::build(p);
    if (!axis.valid()) {
        return res;
    }
    const auto lt = class_lifetimes::build(p, *aa, axis);
    for (const auto& k : aa->classes()) {
        if (lt.class_ineligible_mask(k) != 0 || !lt.interval_of(k).known) {
            continue;
        }
        const auto& civ = lt.interval_of(k);
        for (const auto& m : k.members) {
            if (m.role != alias_role::may_allocate_member || (k.root_node == m.node && k.root.index == m.id.index)) {
                continue;
            }
            const auto mi = provider ? provider(lt, *m.node, m.id.index, civ) : lt.member_interval(*m.node, m.id.index);
            if (!mi.known) {
                continue;
            }
            ++res.checked;
            const bool ok = civ.death_inf || (!mi.death_inf && mi.birth >= civ.birth && mi.death <= civ.death);
            res.violations += ok ? 0 : 1;
        }
    }
    return res;
}

// ---- topologies shared by the P2-a.1 cases ----
// gather_topology() (E2) extended: Ur = r + Z1 so that a node Z1 overlaps r's own interval. r (runtime skippable gather) is a MAY member of P's class.
topology t2_topology() {
    topology t;
    t.add(input_layout("in1", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
    t.add(input_layout("idx", layout{ov::PartialShape::dynamic(2), data_types::i32, format::bfyx}));
    t.add(input_layout("zin", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
    t.add(activation("P", input_info("in1"), activation_func::relu));
    t.add(reshape("idxs", input_info("idx"), false, {-1}, {-1}, reshape::reshape_mode::base));
    t.add(gather("r", input_info("P"), input_info("idxs"), 1, 3, ov::Shape{}, 0, true));
    t.add(activation("Z1", input_info("zin"), activation_func::abs));
    t.add(eltwise("Ur", {input_info("r"), input_info("Z1")}, eltwise_mode::sum));
    // Qa also reads Z1: Z1 stays alive until Qa, so Qa cannot take Z1's block and r's block is the only one it can share
    t.add(eltwise("Qa", {input_info("Ur"), input_info("Z1")}, eltwise_mode::sum));
    t.add(activation("Qb", input_info("Qa"), activation_func::abs));
    t.add(concatenation("Lr", {input_info("P"), input_info("Qb")}, 1));
    t.add(activation("out", input_info("Lr"), activation_func::abs));
    return t;
}
// rounds: skip, execute, execute, skip, execute (the first round MUST be a skip round: r then has no block of its own yet)
void t2_feed(engine& e, network& n, int round) {
    static const bool skip_pat[] = {true, false, false, true, false};
    const bool skip = skip_pat[round % 5];
    const int64_t len = skip ? 1 : (round == 1 ? 11 : 9), idx_len = skip ? 1 : (round == 1 ? 6 : 5);
    n.set_input_data("in1", filled(e, layout{ov::PartialShape{1, len, 8}, data_types::f32, format::bfyx}, 1.f + round));
    n.set_input_data("zin", filled(e, layout{ov::PartialShape{1, idx_len, 8}, data_types::f32, format::bfyx}, 3.f + round));
    auto idx = e.allocate_memory(layout{ov::PartialShape{1, idx_len}, data_types::i32, format::bfyx});
    std::vector<int32_t> v(static_cast<size_t>(idx_len));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<int32_t>(i);
    }
    set_values(idx, v);
    n.set_input_data("idx", idx);
}

// view chain P -> r1 (gather) -> r2 (gather) with a LATE reader Lr of r2 (a concat with Qb, which lives between)
topology t7_topology() {
    topology t;
    t.add(input_layout("in1", layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
    t.add(input_layout("idx1", layout{ov::PartialShape::dynamic(2), data_types::i32, format::bfyx}));
    t.add(input_layout("idx2", layout{ov::PartialShape::dynamic(2), data_types::i32, format::bfyx}));
    t.add(activation("P", input_info("in1"), activation_func::relu));
    t.add(reshape("idxs1", input_info("idx1"), false, {-1}, {-1}, reshape::reshape_mode::base));
    t.add(reshape("idxs2", input_info("idx2"), false, {-1}, {-1}, reshape::reshape_mode::base));
    t.add(gather("r1", input_info("P"), input_info("idxs1"), 1, 3, ov::Shape{}, 0, true));
    t.add(gather("r2", input_info("r1"), input_info("idxs2"), 1, 3, ov::Shape{}, 0, true));
    t.add(activation("U2", input_info("r2"), activation_func::abs));
    t.add(activation("Qa", input_info("U2"), activation_func::relu));
    t.add(activation("Qb", input_info("Qa"), activation_func::abs));
    t.add(concatenation("Lr", {input_info("r2"), input_info("Qb")}, 1));
    t.add(activation("out", input_info("Lr"), activation_func::abs));
    return t;
}
// rounds: (r1 exec, r2 skip), (both exec), (r1 skip, r2 exec), (both skip); P has 6 rows
void t7_feed(engine& e, network& n, int round) {
    static const int64_t l1[] = {3, 3, 6, 6}, l2[] = {3, 2, 3, 6};
    const int64_t a = l1[round % 4], b = l2[round % 4];
    n.set_input_data("in1", filled(e, layout{ov::PartialShape{1, 6, 8}, data_types::f32, format::bfyx}, 1.f + round));
    auto mk = [&](int64_t len) {
        auto idx = e.allocate_memory(layout{ov::PartialShape{1, len}, data_types::i32, format::bfyx});
        std::vector<int32_t> v(static_cast<size_t>(len));
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<int32_t>(i);
        }
        set_values(idx, v);
        return idx;
    };
    n.set_input_data("idx1", mk(a));
    n.set_input_data("idx2", mk(b));
}

// MiniMax-like dynamic Pattern B: four predecessors (plain compute nodes) -> axis-1 Concat; four dynamic permute views (the runtime-skippable MAY_VIEW
// readers of tda1) read the holder, each with its own reader
topology t8_topology() {
    auto dyn = [] { return layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}; };
    topology t;
    for (int i = 0; i < 4; ++i) {
        t.add(input_layout("in" + std::to_string(i), dyn()));
        t.add(activation("P" + std::to_string(i), input_info("in" + std::to_string(i)), i % 2 ? activation_func::abs : activation_func::relu));
    }
    t.add(concatenation("C", {input_info("P0"), input_info("P1"), input_info("P2"), input_info("P3")}, 1));
    for (int i = 0; i < 4; ++i) {
        t.add(permute("V" + std::to_string(i), input_info("C"), {0, 1, 3, 2}));
        t.add(activation("O" + std::to_string(i), input_info("V" + std::to_string(i)), activation_func::relu));
    }
    return t;
}
// rounds: all non-empty with h,w > 1 (views run); a zero-length predecessor; h = 1 (views skip); mixed; larger
void t8_feed(engine& e, network& n, int round) {
    struct shp {
        int64_t c[4];
        int64_t h, w;
    };
    static const shp rounds[] = {{{2, 3, 2, 3}, 4, 3}, {{2, 0, 2, 3}, 4, 3}, {{3, 2, 4, 1}, 1, 5}, {{0, 2, 0, 2}, 3, 4}, {{4, 4, 4, 4}, 6, 5}};
    const auto& r = rounds[round % 5];
    for (int i = 0; i < 4; ++i) {
        auto m = e.allocate_memory(layout{ov::PartialShape{1, r.c[i], r.h, r.w}, data_types::f32, format::bfyx});
        if (m->count() != 0) {
            std::vector<float> v(m->count());
            for (size_t k = 0; k < v.size(); ++k) {
                v[k] = static_cast<float>((static_cast<int>(k) * 5 + (i + round) * 11) % 13) - 6.f;
            }
            set_values(m, v);
        }
        n.set_input_data("in" + std::to_string(i), m);
    }
}

struct pipe_case {
    std::string name;
    std::function<topology()> make;
    feed_fn feed;
    int rounds;
    std::vector<std::string> outputs;
    run_opts base;
};

std::vector<pipe_case> pipe_cases() {
    std::vector<pipe_case> v;
    {   // L1
        pipe_case c;
        c.name = "L1";
        c.make = [] {
            topology t;
            t.add(input_layout("in", lay(16, 32)));
            t.add(activation("P", input_info("in"), activation_func::relu));
            for (int k = 0; k < 4; ++k) {
                t.add(activation("X" + std::to_string(k), input_info("P"), activation_func::relu));
                t.add(activation("Y" + std::to_string(k), input_info("X" + std::to_string(k)), activation_func::abs));
            }
            t.add(eltwise("J1", {input_info("Y0"), input_info("Y1")}, eltwise_mode::sum));
            t.add(eltwise("J2", {input_info("J1"), input_info("Y2")}, eltwise_mode::sum));
            t.add(eltwise("J3", {input_info("J2"), input_info("Y3")}, eltwise_mode::sum));
            t.add(activation("O", input_info("J3"), activation_func::abs));
            return t;
        };
        c.feed = [](engine& e, network& n, int r) { n.set_input_data("in", filled(e, lay(16, 32), 1.f + r)); };
        c.rounds = 1;
        c.outputs = {"O"};
        c.base.optimize = false;
        v.push_back(c);
    }
    {   // L2
        pipe_case c;
        c.name = "L2";
        c.make = [] {
            topology t;
            t.add(input_layout("in", lay(16, 32)));
            t.add(activation("A", input_info("in"), activation_func::relu));
            t.add(activation("X", input_info("A"), activation_func::relu));
            t.add(activation("B", input_info("X"), activation_func::abs));
            t.add(eltwise("u", {input_info("A"), input_info("B")}, eltwise_mode::sum));
            t.add(activation("O", input_info("u"), activation_func::abs));
            return t;
        };
        c.feed = [](engine& e, network& n, int r) { n.set_input_data("in", filled(e, lay(16, 32), 2.f + r)); };
        c.rounds = 1;
        c.outputs = {"O"};
        c.base.optimize = false;
        v.push_back(c);
    }
    {   // L3
        pipe_case c;
        c.name = "L3";
        c.make = [] {
            topology t;
            t.add(input_layout("in", lay(16, 16)));
            t.add(activation("P", input_info("in"), activation_func::relu));
            t.add(crop("K", input_info("P"), tensor(1, 8, 16, 16), tensor(0, 0, 0, 0)));
            t.add(activation("E", input_info("P"), activation_func::abs));
            t.add(activation("M", input_info("E"), activation_func::abs));
            t.add(activation("M2", input_info("M"), activation_func::abs));
            t.add(activation("R", input_info("K"), activation_func::abs));
            t.add(crop("Mc", input_info("M2"), tensor(1, 8, 16, 16), tensor(0, 0, 0, 0)));
            t.add(eltwise("O", {input_info("Mc"), input_info("R")}, eltwise_mode::sum));
            return t;
        };
        c.feed = [](engine& e, network& n, int r) { n.set_input_data("in", filled(e, lay(16, 16), 1.f + r)); };
        c.rounds = 1;
        c.outputs = {"O"};
        v.push_back(c);
    }
    {   // L13 (static in-place concat with the holder pool)
        pipe_case c;
        c.name = "L13";
        c.make = [] {
            topology t;
            t.add(input_layout("in1", lay()));
            t.add(input_layout("in2", lay()));
            t.add(reorder("P1", input_info("in1"), format::bfyx, data_types::f16));
            t.add(reorder("P2", input_info("in2"), format::bfyx, data_types::f16));
            t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
            t.add(activation("Q", input_info("C"), activation_func::abs));
            t.add(reorder("out", input_info("Q"), format::bfyx, data_types::f32));
            t.add(input_layout("in3", lay()));
            t.add(activation("B1", input_info("in3"), activation_func::relu));
            t.add(crop("K", input_info("B1"), tensor(1, 8, 16, 16), tensor(0, 0, 0, 0)));
            t.add(activation("outK", input_info("K"), activation_func::abs));
            return t;
        };
        c.feed = [](engine& e, network& n, int r) {
            n.set_input_data("in1", filled(e, lay(), 1.f + r));
            n.set_input_data("in2", filled(e, lay(), 2.f + r));
            n.set_input_data("in3", filled(e, lay(), 3.f + r));
        };
        c.rounds = 1;
        c.outputs = {"out", "outK"};
        c.base.concat_pool = true;
        v.push_back(c);
    }
    {   // L17 (dynamic concat, both holder switches)
        pipe_case c;
        c.name = "L17";
        c.make = [] {
            auto dyn = [] { return layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}; };
            topology t;
            t.add(input_layout("in1", dyn()));
            t.add(input_layout("in2", dyn()));
            t.add(eltwise("D", {input_info("in1"), input_info("in1")}, eltwise_mode::sum));
            t.add(eltwise("Z", {input_info("in2"), input_info("in2")}, eltwise_mode::sum));
            t.add(reorder("P0", input_info("D"), format::bfyx, data_types::f16));
            t.add(reorder("P1", input_info("Z"), format::bfyx, data_types::f16));
            t.add(concatenation("C", {input_info("P0"), input_info("P1")}, 1));
            t.add(reorder("output", input_info("C"), format::bfyx, data_types::f32));
            return t;
        };
        c.feed = [](engine& e, network& n, int r) {
            const int64_t cc = 4 + 4 * r;
            n.set_input_data("in1", filled(e, lay(cc, 8), 1.f + r));
            n.set_input_data("in2", filled(e, lay(cc, 8), 2.f + r));
        };
        c.rounds = 3;
        c.outputs = {"output"};
        c.base.concat_pool = true;
        c.base.dyn_concat_pool = true;
        v.push_back(c);
    }
    {   // E2 / T1 gather topology
        pipe_case c;
        c.name = "E2_gather";
        c.make = gather_topology;
        c.feed = gather_feed;
        c.rounds = 4;
        c.outputs = {"out"};
        c.base.optimize = false;
        v.push_back(c);
    }
    {   // T2
        pipe_case c;
        c.name = "T2";
        c.make = t2_topology;
        c.feed = t2_feed;
        c.rounds = 5;
        c.outputs = {"out"};
        c.base.optimize = false;
        v.push_back(c);
    }
    {   // T7
        pipe_case c;
        c.name = "T7";
        c.make = t7_topology;
        c.feed = t7_feed;
        c.rounds = 4;
        c.outputs = {"out"};
        c.base.optimize = false;
        v.push_back(c);
    }
    {   // T8
        pipe_case c;
        c.name = "T8";
        c.make = t8_topology;
        c.feed = t8_feed;
        c.rounds = 5;
        c.outputs = {"O0", "O1", "O2", "O3"};
        c.base.concat_pool = true;
        c.base.dyn_concat_pool = true;
        v.push_back(c);
    }
    return v;
}

std::vector<std::pair<std::string, hand_case>> hand_cases() {
    return {
        {"pattern_a", hand_case{pattern_a_topology, {"O"}, pattern_a_order, nullptr}},
        {"output_view", hand_case{output_view_topology, {"OUTV", "O2"}, output_view_order, [](program& p) { p.get_node("OUTV").can_be_optimized(true); }}},
        {"output_view_user", hand_case{output_view_user_topology, {"OUTV", "O2"}, output_view_user_order, [](program& p) { p.get_node("OUTV").can_be_optimized(true); }}},
        {"concat_point", hand_case{concat_point_topology, {"O"}, concat_point_order, prep_concat_point}},
        {"inf_point", hand_case{inf_point_topology, {"OUTV", "Q"}, inf_point_order, prep_inf_point}},
        {"c1", hand_case{c1_topology, {"v", "O2"}, c1_order, prep_c1}},
    };
}

program::ptr build_and_run_mut(engine& eng, const hand_case& c, bool lifetime, const mut_fn& mutate) {
    std::unique_ptr<scoped_inorder_lifetime_mutations> guard;
    if (mutate) {
        inorder_lifetime_mutations m;
        mutate(m);
        guard = std::make_unique<scoped_inorder_lifetime_mutations>(m);
    }
    return build_and_run(eng, c, lifetime);
}

const mut_fn class_mode = [](inorder_lifetime_mutations& m) { m.may_members_use_class_interval = true; };
}  // namespace

// T1. A MAY member whose member interval is unknown is swept with the class interval; it is never dropped. Z (= Qa) is not a neighbour of r and sits inside
// the class interval of P (but after r's last reader), so only the fallback can produce the entries (r, Qa) / (Qa, r). The same check under the old behaviour
// (drop_unknown_member_intervals) must FAIL.
TEST(inorder_lifetime_gplus, T1_unknown_member_interval_falls_back_to_the_class_interval) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    const auto force_r = [](inorder_lifetime_mutations& m) {
        m.force_unknown_member_interval = [](const program_node& n) { return n.id() == "r"; };
    };
    const auto force_and_drop = [&](inorder_lifetime_mutations& m) {
        force_r(m);
        m.drop_unknown_member_intervals = true;
    };
    struct outcome {
        std::map<std::string, size_t> pos;
        std::vector<item_row> rows;
        run_result res;
        bool neighbours = false;
    };
    auto go = [&](const mut_fn& mutate) {
        outcome o;
        run_opts opts;
        opts.optimize = false;
        opts.lifetime = true;
        opts.mutate = mutate;
        o.res = run_pipeline(eng, t2_topology(), t2_feed, 5, {"out"}, opts, [&](program& p) {
            const auto axis = exec_axis::build(p);
            for (const auto* id : {"P", "r", "Z1", "Ur", "Qa", "Qb", "Lr"}) {
                if (auto q = axis.position(p.get_node(id))) {
                    o.pos[id] = *q;
                }
            }
            o.rows = sweep_rows(p, mutate);
            for (const auto& d : p.get_node("Qa").get_dependencies()) {
                o.neighbours = o.neighbours || d.first->id() == "r";
            }
            for (const auto* u : p.get_node("r").get_users()) {
                o.neighbours = o.neighbours || u->id() == "Qa";
            }
        });
        return o;
    };
    const auto e = [](const run_result& r, const char* a, const char* b) { return r.edges.count({a, b}) != 0; };
    // the check: r's item took the fallback source and the cross-class node Qa is restricted against r in both directions
    const auto check = [&](const outcome& o, sweep_interval_source expect) {
        const auto* row = row_of(o.rows, "r");
        return row != nullptr && row->iv.src == expect && e(o.res, "r", "Qa") && e(o.res, "Qa", "r");
    };
    run_opts ref_o;
    ref_o.optimize = false;
    ref_o.pool = false;
    const auto ref = run_pipeline(eng, t2_topology(), t2_feed, 5, {"out"}, ref_o);
    const auto fb = go(force_r);
    ASSERT_TRUE(fb.pos.count("r") && fb.pos.count("Qa") && fb.pos.count("Lr") && fb.pos.count("Ur"));
    EXPECT_FALSE(fb.neighbours) << "Qa must not be a direct dependency or user of r (basic dependencies would mask the fallback)";
    EXPECT_LT(fb.pos.at("Ur"), fb.pos.at("Qa")) << "Qa executes after the last reader of r: outside r's own interval";
    EXPECT_LT(fb.pos.at("Qb"), fb.pos.at("Lr")) << "inside the class interval of P (late reader Lr)";
    EXPECT_TRUE(check(fb, sweep_interval_source::fb_unknown)) << "fallback source / entries (r,Qa) missing";
    EXPECT_EQ(fb.res.outs, ref.outs) << "outputs differ from the memory_pool=false reference";
    EXPECT_EQ(fb.res.v2b_defects, 0u);
    const auto dropped = go(force_and_drop);
    EXPECT_FALSE(check(dropped, sweep_interval_source::fb_unknown)) << "old behaviour (drop): the same check must fail";
    const auto* drow = row_of(dropped.rows, "r");
    ASSERT_NE(drow, nullptr);
    EXPECT_EQ(drow->iv.src, sweep_interval_source::dropped_by_mutation);
    EXPECT_FALSE(e(dropped.res, "r", "Qa") || e(dropped.res, "Qa", "r")) << "a dropped member leaves Qa unrestricted against r (the bug this test discriminates)";
    // without any hook r is swept by its own interval
    const auto plain = go(nullptr);
    ASSERT_NE(row_of(plain.rows, "r"), nullptr);
    EXPECT_EQ(row_of(plain.rows, "r")->iv.src, sweep_interval_source::member_own);
}

// T2. Multi round dynamic graph, first round is a skip round, later rounds execute / skip again. Z1 overlaps r's own interval: bidirectional entries.
// Z2 (= Qa) overlaps only the class interval: no entry, and r and Qa really share a block in an executed round (positive proof from the buffers).
// With may_members_use_class_interval the entry is back and the sharing never happens.
TEST(inorder_lifetime_gplus, T2_multi_round_late_self_allocation_shares_a_block_with_a_later_node) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    struct outcome {
        run_result res;
        std::vector<int> r_exec, shared;
        std::map<std::string, size_t> pos;
    };
    auto go = [&](const mut_fn& mutate) {
        outcome o;
        run_opts opts;
        opts.optimize = false;
        opts.lifetime = true;
        opts.mutate = mutate;
        opts.after_round = [&](network& net, int) {
            auto mr = net.get_primitive("r")->output_memory_ptr();
            auto mq = net.get_primitive("Qa")->output_memory_ptr();
            o.r_exec.push_back(net.get_primitive("r")->can_be_optimized() ? 0 : 1);
            o.shared.push_back(mr && mq && mr->buffer_ptr() == mq->buffer_ptr() ? 1 : 0);
        };
        o.res = run_pipeline(eng, t2_topology(), t2_feed, 5, {"out"}, opts, [&](program& p) {
            const auto axis = exec_axis::build(p);
            for (const auto* id : {"P", "r", "Z1", "Ur", "Qa", "Qb", "Lr"}) {
                if (auto q = axis.position(p.get_node(id))) {
                    o.pos[id] = *q;
                }
            }
        });
        return o;
    };
    run_opts ref_o;
    ref_o.optimize = false;
    ref_o.pool = false;
    const auto ref = run_pipeline(eng, t2_topology(), t2_feed, 5, {"out"}, ref_o);
    const auto on = go(nullptr);
    const auto cls = go(class_mode);
    const auto e = [](const run_result& r, const char* a, const char* b) { return r.edges.count({a, b}) != 0; };
    ASSERT_TRUE(on.pos.count("r") && on.pos.count("Z1") && on.pos.count("Qa") && on.pos.count("Ur"));
    ASSERT_EQ(on.r_exec.size(), 5u);
    EXPECT_EQ(on.r_exec[0], 0) << "round 1 must be a skip round";
    EXPECT_EQ(on.r_exec[1], 1);
    EXPECT_EQ(on.r_exec[3], 0);
    EXPECT_EQ(on.r_exec[4], 1);
    EXPECT_LT(on.pos.at("Z1"), on.pos.at("Ur"));
    EXPECT_LT(on.pos.at("Ur"), on.pos.at("Qa"));
    // Z1
    EXPECT_TRUE(e(on.res, "r", "Z1") && e(on.res, "Z1", "r")) << "Z1 overlaps r's own interval: bidirectional entries";
    // Z2
    EXPECT_FALSE(e(on.res, "r", "Qa") || e(on.res, "Qa", "r")) << "Qa overlaps only the class interval";
    EXPECT_TRUE(e(cls.res, "r", "Qa") && e(cls.res, "Qa", "r")) << "class-interval mode restricts it";
    bool shared_when_executed = false, cls_shared = false;
    for (size_t i = 0; i < on.shared.size(); ++i) {
        shared_when_executed = shared_when_executed || (on.r_exec[i] == 1 && on.shared[i] == 1);
        cls_shared = cls_shared || (cls.r_exec[i] == 1 && cls.shared[i] == 1);
    }
    std::string trace;
    for (size_t i = 0; i < on.shared.size(); ++i) {
        trace += "(exec " + std::to_string(on.r_exec[i]) + " shared " + std::to_string(on.shared[i]) + "/" + std::to_string(cls.shared[i]) + ") ";
    }
    std::cout << "[ G+ ] T2 rounds (on shared / class-mode shared): " << trace << std::endl;
    EXPECT_TRUE(shared_when_executed) << "r and Qa never share a block in an executed round (positive proof missing): " << trace;
    EXPECT_FALSE(cls_shared) << "class-interval mode must never share: " << trace;
    EXPECT_EQ(on.res.outs, ref.outs);
    EXPECT_EQ(cls.res.outs, ref.outs);
    EXPECT_EQ(on.res.v2b_defects, 0u);
}

// T3. I-2 / I-3 / I-4 over every topology of this file (pipeline and hand graphs).
TEST(inorder_lifetime_gplus, T3_member_interval_entry_set_is_a_subset_of_the_class_interval_mode) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    size_t strict_subsets = 0, with_may = 0, without_may = 0, bidir_checked = 0;
    const auto compare = [&](const std::string& name, const std::set<std::pair<std::string, std::string>>& off, const std::set<std::pair<std::string, std::string>>& on,
                             const std::set<std::pair<std::string, std::string>>& cls, size_t member_own) {
        for (const auto& pr : on) {
            EXPECT_TRUE(cls.count(pr)) << name << " I-2: (" << pr.first << ", " << pr.second << ") is only in the member-interval mode";
        }
        // I-4: entries that G+ adds relative to the switch-off compile are bidirectional, in the member-interval mode and in the class-interval mode (the
        // member-interval mode alone adds nothing beyond HEAD on these graphs, so the class-interval mode supplies the non-vacuous cases)
        for (const auto* mode : {&on, &cls}) {
            for (const auto& pr : *mode) {
                if (!off.count(pr)) {
                    ++bidir_checked;
                    EXPECT_TRUE(mode->count({pr.second, pr.first})) << name << " I-4: new entry (" << pr.first << ", " << pr.second << ") is not bidirectional";
                }
            }
        }
        if (member_own == 0) {
            ++without_may;
            EXPECT_EQ(on, cls) << name << " I-3: no MAY member swept by its own interval, the modes must be identical";
        } else {
            ++with_may;
        }
        strict_subsets += (on.size() < cls.size()) ? 1 : 0;
        std::cout << "[ G+ ] T3 " << name << ": entries off/on/class-mode " << off.size() << "/" << on.size() << "/" << cls.size() << ", member_own items " << member_own << std::endl;
    };
    for (const auto& c : pipe_cases()) {
        auto o_off = c.base;
        o_off.lifetime = false;
        auto o_on = c.base;
        o_on.lifetime = true;
        auto o_cls = o_on;
        o_cls.mutate = class_mode;
        size_t member_own = 0;
        const auto off = run_pipeline(eng, c.make(), c.feed, c.rounds, c.outputs, o_off);
        const auto on = run_pipeline(eng, c.make(), c.feed, c.rounds, c.outputs, o_on, [&](program& p) { member_own = count_src(sweep_rows(p), sweep_interval_source::member_own); });
        const auto cls = run_pipeline(eng, c.make(), c.feed, c.rounds, c.outputs, o_cls);
        compare(c.name, off.edges, on.edges, cls.edges, member_own);
    }
    for (const auto& hc : hand_cases()) {
        auto off = build_and_run(eng, hc.second, false);
        auto on = build_and_run(eng, hc.second, true);
        auto cls = build_and_run_mut(eng, hc.second, true, class_mode);
        compare("hand " + hc.first, edges_of(*off), edges_of(*on), edges_of(*cls), count_src(sweep_rows(*on), sweep_interval_source::member_own));
    }
    EXPECT_GT(with_may, 0u) << "no topology has a MAY member swept by its own interval: I-2 would be vacuous";
    EXPECT_GT(without_may, 0u) << "no topology without MAY members: I-3 would be vacuous";
    EXPECT_GT(strict_subsets, 0u) << "the member interval never removed an entry: the case set cannot show the effect";
    EXPECT_GT(bidir_checked, 0u);
}

// T4. Cascaded dynamic concat: H1 (inner holder, MAY member of H2's class, holder of P1/P2). member_interval(H1).birth is the minimum position over its
// closure {H1, P1, P2}, which is before H1 itself. Restriction level only: an inner holder is DIRECT, no pool benefit is claimed.
namespace {
bool chk_cascade_birth(engine& eng, const mut_fn& mutate, std::string* why = nullptr) {
    // F9 cancels a CASCADE of runtime (dynamic) concats (runtime_concat_order::must_cancel_runtime_concat), so the inner holder H1 is static (in-place with its
    // static predecessors P1 / P2) and the outer holder H2 is dynamic: H1 is a MAY member of H2's class and the provider of P1 / P2
    auto dyn = [] { return layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}; };
    topology t;
    t.add(input_layout("in1", lay(4, 8)));
    t.add(input_layout("in2", lay(4, 8)));
    t.add(input_layout("in3", dyn()));
    t.add(activation("P1", input_info("in1"), activation_func::abs));
    t.add(activation("P2", input_info("in2"), activation_func::relu));
    t.add(concatenation("H1", {input_info("P1"), input_info("P2")}, 1));
    t.add(activation("P3", input_info("in3"), activation_func::relu));
    t.add(concatenation("H2", {input_info("H1"), input_info("P3")}, 1));
    t.add(activation("O", input_info("H2"), activation_func::abs));
    const std::vector<primitive_id> order = {"in1", "in2", "in3", "P1", "P2", "H1", "P3", "H2", "O"};
    hand_case c{[&] { return t; }, {"O"}, order, [](program& p) {
                    p.get_node("H1").can_be_optimized(true);
                    p.get_node("H2").can_be_optimized(true);
                    p.get_node("H2").set_runtime_skippable(true);
                    for (const auto* id : {"P1", "P2", "H1", "P3"}) {
                        p.get_node(id).can_share_buffer(false);
                    }
                }};
    auto prog = build_and_run(eng, c, true);
    std::unique_ptr<scoped_inorder_lifetime_mutations> guard;
    if (mutate) {
        inorder_lifetime_mutations m;
        mutate(m);
        guard = std::make_unique<scoped_inorder_lifetime_mutations>(m);
    }
    const auto& aa = *prog->get_alias_analysis();
    const auto axis = exec_axis::build(*prog);
    const auto lt = class_lifetimes::build(*prog, aa, axis);
    const auto& h1 = prog->get_node("H1");
    const auto& p1 = prog->get_node("P1");
    const auto& p2 = prog->get_node("P2");
    // the precondition of the case: the edges of the cascade exist (H1's buffer holds P1 and P2)
    if (aa.edges_into(h1, 0).size() != 2) {
        if (why) {
            *why = "precondition: H1 is not the provider of two members (" + std::to_string(aa.edges_into(h1, 0).size()) + ")";
        }
        return false;
    }
    const auto mi = lt.member_interval(h1, 0);
    const uint32_t expect_birth = std::min(*axis.position(p1), *axis.position(p2));
    if (why) {
        *why = "known=" + std::to_string(mi.known) + " birth=" + std::to_string(mi.birth) + " expected=" + std::to_string(expect_birth) + " pos(H1)=" + std::to_string(*axis.position(h1));
    }
    return mi.known && mi.birth == expect_birth && mi.birth < *axis.position(h1);
}
}  // namespace

TEST(inorder_lifetime_gplus, T4_cascaded_dynamic_concat_member_interval_birth_is_the_closure_minimum) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    std::string why;
    EXPECT_TRUE(chk_cascade_birth(eng, nullptr, &why)) << why;
    std::string why_mut;
    EXPECT_FALSE(chk_cascade_birth(eng, [](inorder_lifetime_mutations& m) { m.member_birth_at_own_position = true; }, &why_mut))
        << "the old birth (own position) must be caught: " << why_mut;
}

// T5. I-1 containment over all MAY members of all topologies; fb_not_contained never occurs. Negative control: a deliberately wide interval is flagged.
TEST(inorder_lifetime_gplus, T5_member_interval_is_contained_in_the_class_interval) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    containment_result total, control;
    size_t not_contained = 0, member_own = 0;
    const auto visit = [&](program& p) {
        const auto r = check_containment(p);
        total.checked += r.checked;
        total.violations += r.violations;
        const auto w = check_containment(p, [](const class_lifetimes&, const program_node&, uint16_t, const class_interval& cls) {
            class_interval wide = cls;   // one past the class interval
            wide.death += 1;
            wide.known = true;
            return wide;
        });
        control.checked += w.checked;
        control.violations += w.violations;
        const auto rows = sweep_rows(p);
        not_contained += count_src(rows, sweep_interval_source::fb_not_contained);
        member_own += count_src(rows, sweep_interval_source::member_own);
    };
    for (const auto& c : pipe_cases()) {
        auto o = c.base;
        o.lifetime = true;
        run_pipeline(eng, c.make(), c.feed, 0, c.outputs, o, visit);
    }
    for (const auto& hc : hand_cases()) {
        visit(*build_and_run(eng, hc.second, true));
    }
    std::cout << "[ G+ ] T5 MAY members checked " << total.checked << ", violations " << total.violations << ", fb_not_contained " << not_contained << ", member_own items " << member_own
              << " (control: " << control.violations << " of " << control.checked << " flagged)" << std::endl;
    EXPECT_GT(total.checked, 0u) << "no MAY member was checked";
    EXPECT_EQ(total.violations, 0u);
    EXPECT_EQ(not_contained, 0u);
    EXPECT_GT(member_own, 0u);
    EXPECT_GT(control.violations, 0u) << "the checker did not flag deliberately wide intervals: it cannot detect a violation";
}

// T6. Output classes: runtime-skippable views r1 / r2 in a class with a user visible output member are swept with the class interval and death = infinity
// (fb_user_output). Variant (b): the output mark arrives after compile-time custom_outputs (mutable_data style propagation). A node B1..B3 that executes after
// the whole class is restricted against r1 / r2 only by that rule; the mutation no_infinity must make the check fail.
namespace {
topology c1b_topology() {
    topology t = c1_topology();
    t.add(input_layout("in2", lay(4, 8)));
    t.add(activation("B1", input_info("in2"), activation_func::relu));
    t.add(activation("B2", input_info("B1"), activation_func::abs));
    t.add(activation("B3", input_info("B2"), activation_func::relu));
    return t;
}
const std::vector<primitive_id> c1b_order = {"in", "P", "r1", "v", "r2", "O2", "in2", "B1", "B2", "B3"};

bool chk_output_class(engine& eng, bool propagated, const mut_fn& mutate, std::string* why) {
    hand_case c{c1b_topology, propagated ? std::vector<std::string>{"O2", "B3"} : std::vector<std::string>{"v", "O2", "B3"}, c1b_order, [propagated](program& p) {
                    prep_c1(p);
                    if (propagated) {
                        p.get_node("v").set_output(true);
                    }
                }};
    auto prog = build_and_run_mut(eng, c, true, mutate);
    const auto rows = sweep_rows(*prog);
    bool ok = true;
    std::string w;
    for (const char* id : {"r1", "r2"}) {
        const auto* row = row_of(rows, id);
        if (row == nullptr || row->iv.src != sweep_interval_source::fb_user_output || !row->iv.death_inf) {
            ok = false;
            w += std::string(" ") + id + ": no fb_user_output/death_inf row;";
        }
        for (const char* z : {"B1", "B3"}) {
            if (!both(*prog, id, z)) {
                ok = false;
                w += std::string(" no bidirectional entry (") + id + ", " + z + ");";
            }
        }
    }
    if (why) {
        *why = w;
    }
    return ok;
}
}  // namespace

TEST(inorder_lifetime_gplus, T6_output_class_members_use_the_class_interval_with_infinite_death) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    for (const bool propagated : {false, true}) {
        std::string why;
        EXPECT_TRUE(chk_output_class(eng, propagated, nullptr, &why)) << (propagated ? "propagated output: " : "custom output: ") << why;
        std::string why_mut;
        EXPECT_FALSE(chk_output_class(eng, propagated, [](inorder_lifetime_mutations& m) { m.no_infinity = true; }, &why_mut))
            << (propagated ? "propagated output: " : "custom output: ") << "the no_infinity mutation must be detected";
    }
}

// T7. View chain P -> r1 (rs) -> r2 (rs) with a late reader Lr of r2. member_interval(r1) covers r2's reader (closure {r1, r2}); the four round kinds
// (r1 exec / r2 skip, both exec, r1 skip / r2 exec, both skip) really occur and every output equals the memory_pool=false reference.
TEST(inorder_lifetime_gplus, T7_view_chain_member_interval_covers_the_late_reader_of_the_next_view) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    std::vector<std::pair<int, int>> skips;   // (r1 skipped, r2 skipped) per round
    std::map<std::string, size_t> pos;
    class_interval mi1, mi2;
    bool own1 = false, own2 = false, bidir = false;
    run_opts o;
    o.optimize = false;
    o.lifetime = true;
    o.after_round = [&](network& net, int) {
        skips.emplace_back(net.get_primitive("r1")->can_be_optimized() ? 1 : 0, net.get_primitive("r2")->can_be_optimized() ? 1 : 0);
    };
    const auto on = run_pipeline(eng, t7_topology(), t7_feed, 4, {"out"}, o, [&](program& p) {
        const auto* aa = p.get_alias_analysis();
        ASSERT_NE(aa, nullptr);
        const auto axis = exec_axis::build(p);
        const auto lt = class_lifetimes::build(p, *aa, axis);
        for (const auto* id : {"P", "r1", "r2", "U2", "Qa", "Qb", "Lr"}) {
            if (auto q = axis.position(p.get_node(id))) {
                pos[id] = *q;
            }
        }
        mi1 = lt.member_interval(p.get_node("r1"), 0);
        mi2 = lt.member_interval(p.get_node("r2"), 0);
        const auto rows = sweep_rows(p);
        own1 = row_of(rows, "r1") != nullptr && row_of(rows, "r1")->iv.src == sweep_interval_source::member_own;
        own2 = row_of(rows, "r2") != nullptr && row_of(rows, "r2")->iv.src == sweep_interval_source::member_own;
        bidir = has(p, "r1", "Qa") && has(p, "Qa", "r1");
    });
    run_opts ref_o;
    ref_o.optimize = false;
    ref_o.pool = false;
    const auto ref = run_pipeline(eng, t7_topology(), t7_feed, 4, {"out"}, ref_o);
    ASSERT_TRUE(pos.count("r1") && pos.count("r2") && pos.count("Lr") && pos.count("Qa"));
    EXPECT_LT(pos["r1"], pos["r2"]);
    EXPECT_LT(pos["Qb"], pos["Lr"]);
    ASSERT_TRUE(mi1.known && mi2.known);
    EXPECT_EQ(mi1.birth, pos["r1"]);
    EXPECT_EQ(mi1.death, pos["Lr"]) << "the interval of r1 must reach the late reader of r2 (closure of r1 contains r2)";
    EXPECT_EQ(mi2.death, pos["Lr"]);
    EXPECT_GE(mi1.death, mi2.death);
    EXPECT_TRUE(own1 && own2) << "both views are MAY members swept by their own interval";
    EXPECT_TRUE(bidir) << "Qa executes inside r1's interval: bidirectional entry (r1, Qa)";
    const std::vector<std::pair<int, int>> expected = {{0, 1}, {0, 0}, {1, 0}, {1, 1}};
    EXPECT_EQ(skips, expected) << "the round kinds did not occur as planned";
    EXPECT_EQ(on.outs, ref.outs);
    EXPECT_EQ(on.v2b_defects, 0u);
}

// T8. MiniMax-like dynamic Pattern B with both holder switches: four predecessors (DIRECT, never in the pool), four dynamic permute views of the holder.
// Rounds: fused, zero-length predecessor, views skipped (h == 1), mixed, larger. The views are MAY members swept by their own member interval.
// NOT covered: the "rejected" round (needs the oneDNN 64B alignment rule).
TEST(inorder_lifetime_gplus, T8_minimax_like_dynamic_pattern_b) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    std::vector<int> v_skipped;
    std::vector<std::string> notes;
    run_opts o;
    o.concat_pool = true;
    o.dyn_concat_pool = true;
    o.lifetime = true;
    o.after_round = [&](network& net, int) { v_skipped.push_back(net.get_primitive("V0")->can_be_optimized() ? 1 : 0); };
    bool c_cbo = false;
    std::vector<size_t> own_views;
    bool preds_direct = true;
    size_t own_views_under_class_mode = 0;
    const auto on = run_pipeline(eng, t8_topology(), t8_feed, 5, {"O0", "O1", "O2", "O3"}, o, [&](program& p) {
        c_cbo = p.get_node("C").can_be_optimized();
        for (const auto* id : {"P0", "P1", "P2", "P3"}) {
            preds_direct = preds_direct && !p.get_node(id).can_share_buffer();
        }
        const auto rows = sweep_rows(p);
        for (const auto* id : {"V0", "V1", "V2", "V3"}) {
            const auto* r = row_of(rows, id);
            own_views.push_back(r != nullptr && r->iv.src == sweep_interval_source::member_own ? 1 : 0);
        }
        // discrimination: under may_members_use_class_interval the same check must NOT see member_own for the views
        const auto mrows = sweep_rows(p, class_mode);
        for (const auto* id : {"V0", "V1", "V2", "V3"}) {
            const auto* r = row_of(mrows, id);
            own_views_under_class_mode += r != nullptr && r->iv.src == sweep_interval_source::member_own ? 1 : 0;
        }
    });
    EXPECT_EQ(own_views_under_class_mode, 0u) << "the member_own check cannot fail: it also passes under the class-interval mutation";
    run_opts ref_o;
    ref_o.pool = false;
    const auto ref = run_pipeline(eng, t8_topology(), t8_feed, 5, {"O0", "O1", "O2", "O3"}, ref_o);
    EXPECT_TRUE(c_cbo) << "precondition: the concat is an in-place holder";
    EXPECT_TRUE(preds_direct) << "slot predecessors must stay DIRECT (can_share_buffer false)";
    EXPECT_EQ(own_views, (std::vector<size_t>{1, 1, 1, 1})) << "the views must be swept by their own member interval";
    EXPECT_NE(std::count(v_skipped.begin(), v_skipped.end(), 1), 0) << "a round with skipped views is needed";
    EXPECT_NE(std::count(v_skipped.begin(), v_skipped.end(), 0), 0) << "a round with executed views is needed";
    EXPECT_EQ(on.outs, ref.outs);
    EXPECT_EQ(on.v2b_defects, 0u) << "V2b reported a lifetime violation";
    EXPECT_TRUE(on.oracle_ran) << "the V2b oracle did not run (uncovered)";
}

// T9. mul_inplace (oneDNN): a W item (the FC that writes into the dying operand) is a MAY member swept by its own interval; with a late reader of the operand
// the mul is vetoed and W is a class root of its own. Skips (uncovered) unless the pipeline forms binary_mul_inplace.
TEST(inorder_lifetime_gplus, T9_mul_inplace_writer_is_member_own_and_a_vetoed_one_is_a_root) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN post-ops need supports_immad (uncovered)";
    }
    const layout in_l{ov::PartialShape{32, 16}, data_types::f16, format::bfyx};
    auto weights = [&](int variant) {
        layout l{ov::PartialShape{16, 16}, data_types::f16, format::bfyx};
        auto mem = eng.allocate_memory(l);
        std::vector<ov::float16> v(l.count());
        for (size_t k = 0; k < v.size(); k++) {
            v[k] = ov::float16(static_cast<float>((k * (5 + variant)) % 7) * 0.03125f - 0.0625f);
        }
        set_values(mem, v);
        return mem;
    };
    ov::intel_gpu::ImplForcingMap forced;
    auto make = [&](bool late_reader) {
        topology t;
        t.add(input_layout("in", in_l));
        auto add_fc = [&](const std::string& id, const std::string& in, int variant, impl_types it) {
            t.add(data(id + "_w", weights(variant)));
            t.add(fully_connected(id, input_info(in), id + "_w"));
            forced[id] = ov::intel_gpu::ImplementationDesc{format::bfyx, "", it};
        };
        add_fc("g", "in", 1, impl_types::ocl);
        add_fc("u", "in", 2, impl_types::onednn);
        t.add(eltwise("m", {input_info("u"), input_info("g")}, eltwise_mode::prod));   // W = u (oneDNN FC) first, the dying operand g second
        add_fc("Z", "m", 3, impl_types::ocl);
        t.add(reorder("out_m", input_info("Z"), format::bfyx, data_types::f32));
        if (late_reader) {
            t.add(activation("late", input_info("g"), activation_func::abs));
            t.add(reorder("out_late", input_info("late"), format::bfyx, data_types::f32));
        }
        return t;
    };
    struct res {
        bool formed = false;
        std::string writer;
        std::vector<item_row> rows, rows_cls;
        run_result r;
    };
    auto go = [&](bool late_reader) {
        res x;
        run_opts o;
        o.lifetime = true;
        o.forced = forced;
        std::vector<std::string> outs = {"out_m"};
        if (late_reader) {
            outs.push_back("out_late");
        }
        auto feed = [&](engine& e, network& n, int r) { n.set_input_data("in", filled_f16(e, in_l, 1.f + r)); };
        o.custom_outputs = outs;
        x.r = run_pipeline(eng, make(late_reader), feed, 1, outs, o, [&](program& p) {
            for (auto* n : p.get_processing_order()) {
                if (onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*n) != -1) {
                    for (const auto& fd : n->get_fused_primitives()) {
                        if (fd.is_type<eltwise>() && fd.typed_desc<eltwise>()->mode == eltwise_mode::prod) {
                            x.formed = true;
                            x.writer = n->id();
                        }
                    }
                }
            }
            x.rows = sweep_rows(p);
            x.rows_cls = sweep_rows(p, class_mode);
        });
        return x;
    };
    (void)make(false);   // fills `forced`
    const auto keep = go(false);
    if (!keep.formed) {
        GTEST_SKIP() << "the pipeline did not form binary_mul_inplace for this graph (uncovered)";
    }
    const auto* wrow = row_of(keep.rows, keep.writer);
    ASSERT_NE(wrow, nullptr) << "the writer " << keep.writer << " is not an item";
    EXPECT_EQ(wrow->iv.src, sweep_interval_source::member_own);
    const auto* wrow_cls = row_of(keep.rows_cls, keep.writer);
    ASSERT_NE(wrow_cls, nullptr);
    EXPECT_NE(wrow_cls->iv.src, sweep_interval_source::member_own) << "discrimination: the check must fail under the class-interval mutation";
    const auto veto = go(true);
    if (!veto.formed) {
        const auto* vrow = row_of(veto.rows, keep.writer);
        ASSERT_NE(vrow, nullptr);
        EXPECT_EQ(vrow->iv.src, sweep_interval_source::class_root) << "a vetoed mul writer is the root of its own class";
    } else {
        GTEST_SKIP() << "the late reader did not veto the mul in this pipeline (uncovered)";
    }
    run_opts ref_o;
    ref_o.pool = false;
    ref_o.forced = forced;
    ref_o.custom_outputs = {"out_m"};
    auto feed = [&](engine& e, network& n, int r) { n.set_input_data("in", filled_f16(e, in_l, 1.f + r)); };
    const auto ref = run_pipeline(eng, make(false), feed, 1, {"out_m"}, ref_o);
    EXPECT_EQ(keep.r.outs, ref.outs);
}

// T10. Multi-port dynamic_quantize: port 0 is a MAY view member of its input class (member_own); ports 1 / 2 are roots of their own classes (class_root).
// DEVIATION from the plan: in this tree the classes rooted at ports 1 / 2 are ineligible (fb_nonzero_port_root), so dq is not an eligible NODE and has no
// item in the sweep (see PO4): the node level union cannot be exercised, only the per-port decision of allocator_interval.
TEST(inorder_lifetime_gplus, T10_multi_port_dynamic_quantize_per_port_decisions) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    dynamic_quantize::Attributes cfg;
    cfg.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
    cfg.quantization_dt = data_types::i8;
    cfg.scale_dt = data_types::f16;
    cfg.zp_dt = data_types::f16;
    cfg.group_sizes = {1, 1, 32};
    cfg.scales_zp_output_order = {0, 1, 2};
    cfg.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    const ov::PartialShape in_ps{-1, 4, 32};
    const ov::PartialShape sc_ps{-1, 4, 1};
    topology t;
    t.add(input_layout("input", layout{in_ps, data_types::f32, format::bfyx}));
    t.add(reorder("reorder_1", input_info("input"), layout{in_ps, data_types::f16, format::bfyx}));
    t.add(dynamic_quantize("dq", input_info("reorder_1"), cfg));
    t.add(reorder("reorder_data", input_info("dq", 0), layout{in_ps, data_types::f16, format::bfyx}));
    t.add(reorder("reorder_scale", input_info("dq", 1), layout{sc_ps, data_types::f16, format::bfyx}));
    t.add(reorder("reorder_zp", input_info("dq", 2), layout{sc_ps, data_types::f16, format::bfyx}));
    t.add(activation("act_data", input_info("reorder_data"), activation_func::abs));   // the port-0 class has a reader instead of an output member
    const std::vector<primitive_id> order = {"input", "reorder_1", "dq", "reorder_data", "act_data", "reorder_scale", "reorder_zp"};
    auto prog = hand(eng, t, {"act_data", "reorder_scale", "reorder_zp"}, true, order);
    for (const char* id : {"reorder_1", "reorder_data", "reorder_scale", "reorder_zp"}) {
        prog->get_node(id).can_be_optimized(true);
    }
    prog->get_node("dq").set_runtime_skippable(true);
    program_wrapper::prepare_memory_dependencies(*prog);
    ASSERT_NE(prog->get_alias_analysis(), nullptr);
    const auto& aa = *prog->get_alias_analysis();
    const auto axis = exec_axis::build(*prog);
    ASSERT_TRUE(axis.valid());
    const auto lt = class_lifetimes::build(*prog, aa, axis);
    auto& dq = prog->get_node("dq");
    ASSERT_GE(dq.get_outputs_count(), 3u);
    const auto member_of = [&](uint16_t port) -> std::pair<const alias_class*, const alias_member*> {
        const auto* c = aa.class_of(dq, port);
        if (c == nullptr) {
            return {nullptr, nullptr};
        }
        for (const auto& m : c->members) {
            if (m.node == &dq && m.id.index == port) {
                return {c, &m};
            }
        }
        return {c, nullptr};
    };
    for (uint16_t port = 0; port < 3; ++port) {
        const auto cm = member_of(port);
        ASSERT_NE(cm.first, nullptr) << "port " << port;
        ASSERT_NE(cm.second, nullptr) << "port " << port;
        ASSERT_TRUE(lt.interval_of(*cm.first).known) << "port " << port;
        const auto iv = lt.allocator_interval(*cm.first, *cm.second);
        if (port == 0) {
            EXPECT_EQ(cm.second->role, alias_role::may_allocate_member);
            EXPECT_EQ(iv.src, sweep_interval_source::member_own) << "port 0 (MAY view of the input)";
        } else {
            EXPECT_EQ(cm.second->role, alias_role::allocator) << "port " << port;
            EXPECT_EQ(iv.src, sweep_interval_source::class_root) << "port " << port;
        }
    }
    {   // discrimination: under the class-interval mutation port 0 is not member_own
        inorder_lifetime_mutations m;
        m.may_members_use_class_interval = true;
        scoped_inorder_lifetime_mutations guard(m);
        const auto cm = member_of(0);
        EXPECT_EQ(lt.allocator_interval(*cm.first, *cm.second).src, sweep_interval_source::fb_mutation);
    }
    EXPECT_FALSE(lt.eligible(dq)) << "dq is not an eligible node here (ports 1 / 2 classes are ineligible): no item in the sweep";
    EXPECT_EQ(row_of(sweep_rows(*prog), "dq"), nullptr);
}

// ===================================================================================================================================
// CE-2 HEAD probe (design 19 14.9): the restriction set of the switch-OFF pipeline for a graph with a multi-output node dq whose port 0 is a MAY view member
// of the class of P and whose port 1 is the root of an output carrying class; M writes into P (binary_mul_inplace). Facts are printed per source.
// ===================================================================================================================================
namespace {
struct ce2_sets {
    std::set<std::pair<std::string, std::string>> basic, skipped, oooq;
};

void ce2_clear(program& p) {
    for (auto* n : p.get_processing_order()) {
        const_cast<std::vector<uint32_t>&>(n->get_memory_dependencies()).clear();
    }
}
std::set<std::pair<std::string, std::string>> ce2_edges(program& p) {
    std::map<uint32_t, std::string> id_of;
    for (auto* n : p.get_processing_order()) {
        id_of[static_cast<uint32_t>(n->get_unique_id())] = n->id();
    }
    std::set<std::pair<std::string, std::string>> r;
    for (auto* n : p.get_processing_order()) {
        for (auto uid : n->get_memory_dependencies()) {
            r.emplace(n->id(), id_of.count(uid) ? id_of[uid] : "uid" + std::to_string(uid));
        }
    }
    return r;
}
// per source (additive): the pass sequence is re-run on the cleared graph, the differences are the entries each pass added.
ce2_sets ce2_by_source(program& p) {
    ce2_sets s;
    ce2_clear(p);
    for (auto* n : p.get_processing_order()) {
        n->add_memory_dependency(*n);
    }
    program_wrapper::apply_opt_pass<basic_memory_dependencies>(p);
    s.basic = ce2_edges(p);
    program_wrapper::apply_opt_pass<skipped_branch_memory_dependencies>(p);
    auto after_sk = ce2_edges(p);
    for (const auto& e : after_sk) {
        if (!s.basic.count(e)) {
            s.skipped.insert(e);
        }
    }
    program_wrapper::apply_opt_pass<oooq_memory_dependencies>(p, static_cast<const inorder_leaf_filter*>(nullptr));
    auto after_oq = ce2_edges(p);
    for (const auto& e : after_oq) {
        if (!after_sk.count(e)) {
            s.oooq.insert(e);
        }
    }
    return s;
}
void ce2_report(program& p, const std::string& tag, const std::vector<std::pair<std::string, std::string>>& pairs) {
    std::cout << "[CE2 " << tag << "] processing order:";
    for (auto* n : p.get_processing_order()) {
        std::cout << " " << n->id() << (n->is_output() ? "(out)" : "") << (n->can_be_optimized() ? "(cbo)" : "") << (n->is_runtime_skippable() ? "(rs)" : "")
                  << (n->can_share_buffer() ? "" : "(nosh)");
    }
    std::cout << std::endl;
    if (p.get_alias_analysis() != nullptr) {
        const auto& aa = *p.get_alias_analysis();
        std::set<const alias_class*> seen;
        for (auto* n : p.get_processing_order()) {
            for (uint16_t port = 0; port < n->get_outputs_count(); ++port) {
                const auto* c = aa.class_of(*n, port);
                if (c == nullptr || !seen.insert(c).second) {
                    continue;
                }
                std::cout << "[CE2 " << tag << "] class root " << (c->root_node ? c->root_node->id() : "?") << "." << c->root.index << " fallback " << c->fallback
                          << " domain " << c->domain << " members:";
                for (const auto& m : c->members) {
                    std::cout << " " << m.node->id() << "." << m.id.index << "/kind" << static_cast<int>(m.kind) << "/role" << static_cast<int>(m.role);
                }
                std::cout << " readers:";
                for (const auto* r : c->readers) {
                    std::cout << " " << r->id();
                }
                std::cout << std::endl;
            }
        }
    }
    const auto s = ce2_by_source(p);
    const auto tot = ce2_edges(p);
    const auto show = [&](const char* src, const std::set<std::pair<std::string, std::string>>& e, const std::string& a, const std::string& b) {
        std::cout << "[CE2 " << tag << "]   (" << a << "," << b << ") in " << src << ": " << (e.count({a, b}) ? "yes" : "no") << std::endl;
    };
    for (const auto& pr : pairs) {
        for (const auto& d : {pr, std::make_pair(pr.second, pr.first)}) {
            show("basic", s.basic, d.first, d.second);
            show("skipped_branch(added)", s.skipped, d.first, d.second);
            show("oooq(added)", s.oooq, d.first, d.second);
            show("total(HEAD)", tot, d.first, d.second);
        }
    }
    std::cout << "[CE2 " << tag << "] entries basic/skipped/oooq(added) " << s.basic.size() << "/" << s.skipped.size() << "/" << s.oooq.size() << std::endl;
}
}  // namespace

TEST(inorder_lifetime_gplus, CE2_probe_head_restrictions_for_cross_class_pair) {
    auto& eng = get_test_engine();
    REQUIRE_OCL(eng);
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN post-ops need supports_immad (uncovered)";
    }
    dynamic_quantize::Attributes cfg;
    cfg.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
    cfg.quantization_dt = data_types::i8;
    cfg.scale_dt = data_types::f16;
    cfg.zp_dt = data_types::f16;
    cfg.group_sizes = {1, 1, 32};
    cfg.scales_zp_output_order = {0, 1, 2};
    cfg.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    const layout l16{ov::PartialShape{32, 32}, data_types::f16, format::bfyx};
    const layout l3{ov::PartialShape{8, 4, 32}, data_types::f16, format::bfyx};
    layout wl{ov::PartialShape{32, 32}, data_types::f16, format::bfyx};
    auto wmem = eng.allocate_memory(wl);
    {
        std::vector<ov::float16> v(wl.count());
        for (size_t k = 0; k < v.size(); k++) {
            v[k] = ov::float16(static_cast<float>(k % 7) * 0.03125f - 0.0625f);
        }
        set_values(wmem, v);
    }
    for (const bool dq_reads_p : {true, false}) {
    const std::string tag = dq_reads_p ? "A dq reads P" : "B dq reads P2";
    ov::intel_gpu::ImplForcingMap forced;
    topology t;
    t.add(input_layout("in", l16));
    t.add(activation("P", input_info("in"), activation_func::relu));
    if (!dq_reads_p) {
        t.add(input_layout("in2", l16));
        t.add(activation("P2", input_info("in2"), activation_func::relu));
    }
    t.add(reshape("P3", input_info(dq_reads_p ? "P" : "P2"), false, std::vector<int64_t>{8, 4, 32}, ov::PartialShape{8, 4, 32}, reshape::reshape_mode::base));
    t.add(dynamic_quantize("dq", input_info("P3"), cfg));
    t.add(reorder("v", input_info("dq", 1), layout{ov::PartialShape{8, 4, 1}, data_types::f16, format::bfyx}));
    t.add(reorder("vz", input_info("dq", 2), layout{ov::PartialShape{8, 4, 1}, data_types::f16, format::bfyx}));
    t.add(reorder("Q", input_info("dq", 0), l3));
    t.add(reshape("Q2", input_info("Q"), false, std::vector<int64_t>{32, 32}, ov::PartialShape{32, 32}, reshape::reshape_mode::base));
    t.add(reshape("v2", input_info("v"), false, std::vector<int64_t>{32, 1}, ov::PartialShape{32, 1}, reshape::reshape_mode::base));
    t.add(eltwise("F", {input_info("v2"), input_info("Q2")}, eltwise_mode::prod));
    t.add(data("M_w", wmem));
    t.add(fully_connected("M", input_info("F"), "M_w"));
    forced["M"] = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::onednn};
    t.add(eltwise("MP", {input_info("M"), input_info("P")}, eltwise_mode::prod));
    t.add(data("Z_w", wmem));
    t.add(fully_connected("Z", input_info("MP"), "Z_w"));
    forced["Z"] = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl};
    t.add(reorder("O", input_info("Z"), format::bfyx, data_types::f32));
    run_opts o;
    o.lifetime = false;
    o.forced = forced;
    o.custom_outputs = {"O", "v", "vz"};
    program::ptr prog;
    try {
        prog = program::build_program(eng, t, make_cfg(eng, o), false, false);
    } catch (const std::exception& e) {
        GTEST_SKIP() << "pipeline build failed: " << e.what();
    }
    ce2_report(*prog, tag, {{"dq", "M"}, {"dq", "Q"}, {"v", "M"}, {"P", "M"}, {"MP", "dq"}});
    for (auto* n : prog->get_processing_order()) {
        std::cout << "[CE2 " << tag << "] node " << n->id() << " type " << n->get_primitive()->type_string() << " reused_idx "
                  << onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(*n) << " fused " << n->get_fused_primitives().size() << std::endl;
    }
    auto& Pn = prog->get_node("P");
    auto& Mn = prog->get_node("M");
    std::cout << "[CE2 " << tag << "] P users " << Pn.get_users().size() << " M reused_idx " << onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(Mn) << std::endl;
    if (dq_reads_p) {
        EXPECT_EQ(Pn.get_users().size(), 2u) << "P is read by the dq chain and by M";
        EXPECT_EQ(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(Mn), -1) << "binary_mul_inplace is rejected (M0: the operand has more than one user)";
    } else {
        EXPECT_NE(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(Mn), -1) << "mul_inplace forms when P has M as its only user";
        const auto& aa = *prog->get_alias_analysis();
        EXPECT_EQ(aa.class_of(Mn, 0), aa.class_of(Pn, 0)) << "M is a member of the class of P";
        EXPECT_NE(aa.class_of(prog->get_node("dq"), 0), aa.class_of(Pn, 0)) << "dq port 0 is NOT in the class of P (dq does not read P)";
        const auto src = ce2_by_source(*prog);
        // UIA-3a-i (MO-a): the Results v / vz sit behind single-reader ports 1 / 2 of dq, so the port-aware guard now removes those reorders and dq itself
        // becomes a network output (never a pool user: no restriction against M is needed). Before, the node-level guard kept the reorders and the pair
        // came from the oooq pass in both directions.
        if (prog->get_node("dq").is_output()) {
            EXPECT_TRUE(prog->get_node("dq").is_output_port(1) && prog->get_node("dq").is_output_port(2));
        } else {
            EXPECT_TRUE(src.oooq.count({"dq", "M"}) && src.oooq.count({"M", "dq"})) << "with the switch off (dq, M) comes from the oooq pass, both directions";
        }
    }
    }
}
