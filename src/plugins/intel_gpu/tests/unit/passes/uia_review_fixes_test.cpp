// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA review fixes:
//   C1 (F2): G-R3 protects only the output ports that really are network outputs (per-port mask).
//   C3 (F8): import of a unified_pool blob throws when the rebuilt storage graph is not unified_active (guard in plugin/graph.cpp; the valid
//            import path is covered by unified_inplace_uia4.N20_*; the failing path cannot be forced from a unit test: not covered).
//   C4 (F1) / C5 (F4): DISABLED characterisation tests (no fix in src).

#include "test_utils.h"

#include <cmath>
#include <iostream>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/arg_max_min.hpp"
#include "intel_gpu/primitives/condition.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/loop.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/primitives/pooling.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/scatter_elements_update.hpp"
#include "intel_gpu/primitives/scatter_nd_update.hpp"
#include "intel_gpu/primitives/scatter_update.hpp"
#include "intel_gpu/primitives/selective_ssm.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "inplace_proposal_guard.h"
#include "primitive_inst.h"
#include "program_node.h"
#ifdef OV_GPU_WITH_OCL_RT
#    include "runtime/ocl/ocl_engine.hpp"
#    include "runtime/ocl/ocl_stream.hpp"
#endif

#include "openvino/op/topk.hpp"

using namespace cldnn;
using namespace ::tests;

namespace {

// ---------------------------------------------------------------------------------------------------------------------------------
// C1
// ---------------------------------------------------------------------------------------------------------------------------------
ExecutionConfig mo_cfg(engine& eng) {
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    return cfg;
}

memory::ptr alloc_filled(engine& eng, stream& s, const layout& l, const std::vector<float>& v) {
    auto m = eng.allocate_memory(l);
    mem_lock<float> lock(m, s);
    for (size_t i = 0; i < v.size(); ++i) {
        lock[i] = v[i];
    }
    return m;
}

std::vector<float> read_all(memory::ptr m, stream& s) {
    mem_lock<float, mem_lock_type::read> l(m, s);
    return std::vector<float>(l.begin(), l.end());
}

layout dyn_l(std::initializer_list<int64_t> d, data_types dt = data_types::f32) {
    return layout{ov::PartialShape(std::vector<ov::Dimension>(d.begin(), d.end())), dt, format::bfyx};
}

topology arg_max_port1_result_topology(engine& eng) {
    auto top_k_input = eng.allocate_memory({data_types::f32, format::bfyx, {1, 1, 1, 1}});
    topology t;
    t.add(input_layout("input", {data_types::f32, format::bfyx, {2, 4, 2, 2}}));
    t.add(cldnn::data("const", {top_k_input}));
    auto arg = arg_max_min("arg_max", {input_info("input"), input_info("const")}, ov::op::TopKMode::MAX, 2, 0, ov::op::TopKSortType::SORT_VALUES, false, false,
                           data_types::f32, 2);
    arg.output_paddings = {padding(), padding()};
    arg.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
    t.add(arg);
    t.add(reorder("R1", input_info("arg_max", 1), format::bfyx, data_types::f32));
    return t;
}

}  // namespace

// G-R3 must protect the output PORT, not port 0 of any node that has an output port. Only port 1 of arg_max is a Result.
TEST(uia_review_c1_f2, GR3_protects_only_the_output_port) {
    auto& eng = get_test_engine();
    network net(eng, arg_max_port1_result_topology(eng), mo_cfg(eng));
    auto prog = net.get_program();
    const auto& am = prog->get_node("arg_max");
    const auto& in = prog->get_node("input");
    ASSERT_TRUE(am.is_output());
    ASSERT_FALSE(am.is_output_port(0));
    ASSERT_TRUE(am.is_output_port(1));

    using P = inplace_proposal_guard;
    // port 0 is not a network output: the output-port rules do not apply (before the fix every port 0 of an output node was rejected here)
    EXPECT_TRUE(P::can_propose_alias(am, 0, in, 0, alias_relation::slice_write));
    EXPECT_TRUE(P::can_propose_alias(am, 0, in, 0, alias_relation::overwrite_mandatory));
    EXPECT_TRUE(P::can_propose_alias(am, 0, in, 0, alias_relation::view));
    // port 1 is the Result: a writer or a non-zero-offset / un-chained view is rejected
    EXPECT_FALSE(P::can_propose_alias(am, 1, in, 0, alias_relation::slice_write));
    EXPECT_FALSE(P::can_propose_alias(am, 1, in, 0, alias_relation::overwrite_mandatory));
    EXPECT_FALSE(P::can_propose_alias(am, 1, in, 0, alias_relation::view));
    EXPECT_FALSE(P::can_propose_alias(am, 1, in, 0, alias_relation::overwrite_optional));
}

// single-output output node (mask populated through set_output): port 0 stays protected
TEST(uia_review_c1_f2, GR3_single_output_node_port0_is_protected) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("input", {data_types::f32, format::bfyx, {1, 2, 2, 2}}));
    t.add(activation("a", input_info("input"), activation_func::relu));
    t.add(activation("res", input_info("a"), activation_func::abs));
    network net(eng, t, mo_cfg(eng));
    auto prog = net.get_program();
    const auto& res = prog->get_node("res");
    ASSERT_TRUE(res.is_output());
    EXPECT_TRUE(res.is_output_port(0));
    EXPECT_FALSE(inplace_proposal_guard::can_propose_alias(res, 0, prog->get_node("a"), 0, alias_relation::slice_write));
    EXPECT_FALSE(inplace_proposal_guard::can_propose_alias(res, 0, prog->get_node("a"), 0, alias_relation::overwrite_mandatory));
}

// (The C2 / F1(a) scatter tests were removed together with the enable_scatter_inplace_nocopy sub-switch: the whole nocopy path is gone.)

namespace {
std::vector<float> loop_expected(const std::vector<float>& iv, const std::vector<float>& op, int tc) {
    std::vector<float> e(iv.size());
    for (size_t i = 0; i < iv.size(); ++i) {
        e[i] = iv[i] + op[i] * static_cast<float>(tc);
    }
    return e;
}
}  // namespace

// loop as network output with a user-bound output buffer
TEST(uia_review_f1, DISABLED_uia_review_f1_loop_output_user_buffer) {
    auto& eng = get_test_engine();
    auto& s = get_test_stream();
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
    auto tcm = eng.allocate_memory(il);
    set_values<int32_t>(tcm, {3});
    auto ic = eng.allocate_memory(il);
    set_values<int32_t>(ic, {1});
    topology t;
    t.add(input_layout("input", dl));
    t.add(input_layout("tc", il));
    t.add(input_layout("initial_condition", il));
    t.add(mutable_data("num_iteration", num_iteration_mem));
    t.add(loop("loop", {input_info("num_iteration"), input_info("tc"), input_info("initial_condition"), input_info("input")}, body_program, "tc", "initial_condition",
               "num_iteration", in_maps, out_maps, back_edges, 8));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    network net(eng, t, cfg);
    auto in_shared = eng.allocate_memory(dl);
    for (int r = 0; r < 4; ++r) {
        std::vector<float> iv(20);
        for (size_t i = 0; i < 20; ++i) {
            iv[i] = static_cast<float>((i * 3 + r) % 11);
        }
        set_values(in_shared, iv);
        net.set_input_data("input", in_shared);
        net.set_input_data("tc", tcm);
        net.set_input_data("initial_condition", ic);
        auto user = eng.allocate_memory(dl);
        {
            mem_lock<float> l(user, s);
            for (size_t i = 0; i < l.size(); ++i) {
                l[i] = -777.f;
            }
        }
        net.set_output_memory("loop", user, false);
        auto outs = net.execute();
        s.finish();
        const auto exp = loop_expected(iv, op_data, 3);
        EXPECT_EQ(read_all(user, s), exp) << "round " << r << ": user bound loop output";
        EXPECT_EQ(read_all(outs.at("loop").get_memory(), s), exp) << "round " << r << ": returned loop output";
    }
}

// condition as network output with a user-bound output buffer
TEST(uia_review_f1, DISABLED_uia_review_f1_condition_output_user_buffer) {
    auto& eng = get_test_engine();
    auto& s = get_test_stream();
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto branch = [&](bool tr) {
        topology b;
        b.add(input_layout("branch_input", layout{data_types::f32, format::bfyx, {1, 1, 4, 1}}));
        b.add(pooling(tr ? "condi_when_true" : "condi_when_false", input_info("branch_input"), tr ? pooling_mode::max : pooling_mode::average, {1, 2}, {1, 2}));
        return b;
    };
    condition::branch bt, bf;
    bt.inner_program = program::build_program(eng, branch(true), config, false, false, true);
    bt.input_map.insert({"input", "branch_input"});
    bt.output_map.insert({0, "condi_when_true"});
    bf.inner_program = program::build_program(eng, branch(false), config, false, false, true);
    bf.input_map.insert({"input", "branch_input"});
    bf.output_map.insert({0, "condi_when_false"});
    topology t;
    t.add(input_layout("input", layout{data_types::f32, format::bfyx, {1, 1, 4, 1}}));
    t.add(input_layout("predicate", layout{data_types::u8, format::bfyx, {1, 1, 1, 1}}));
    t.add(condition("condi", {input_info("predicate"), input_info("input")}, bt, bf));
    network net(eng, t, config);
    auto in = eng.allocate_memory(layout{data_types::f32, format::bfyx, {1, 1, 4, 1}});
    set_values<float>(in, {1, 2, 3, 4});
    net.set_input_data("input", in);
    auto pred = eng.allocate_memory(layout{data_types::u8, format::bfyx, {1, 1, 1, 1}});
    // reference: run without a user buffer
    std::vector<std::vector<float>> refs;
    layout out_l = layout{data_types::f32, format::bfyx, {1, 1, 1, 1}};
    for (int p : {1, 0, 1, 0}) {
        set_values<uint8_t>(pred, {static_cast<uint8_t>(p)});
        net.set_input_data("predicate", pred);
        auto outs = net.execute();
        s.finish();
        out_l = outs.at("condi").get_memory()->get_layout();
        refs.push_back(read_all(outs.at("condi").get_memory(), s));
    }
    for (size_t r = 0; r < 4; ++r) {
        const int p = (r % 2 == 0) ? 1 : 0;
        set_values<uint8_t>(pred, {static_cast<uint8_t>(p)});
        net.set_input_data("predicate", pred);
        auto user = eng.allocate_memory(out_l);
        {
            mem_lock<float> l(user, s);
            for (size_t i = 0; i < l.size(); ++i) {
                l[i] = -777.f;
            }
        }
        net.set_output_memory("condi", user, false);
        auto outs = net.execute();
        s.finish();
        EXPECT_EQ(read_all(user, s), refs[r]) << "round " << r << ": user bound condition output";
        EXPECT_EQ(read_all(outs.at("condi").get_memory(), s), refs[r]) << "round " << r << ": returned condition output";
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// C5 (F4) characterisation, DISABLED: selective_ssm empty-sequence round aliases output 1 to the state input; the next non-empty round has the same
// shape as the last non-empty round before it.
// ---------------------------------------------------------------------------------------------------------------------------------
namespace {
struct SsmRound {
    int64_t seq;
    int seed;
};

void ssm_reference(const std::vector<float>& A, const std::vector<float>& dt, const std::vector<float>& B, const std::vector<float>& x, const std::vector<float>& C,
                   std::vector<float> state, int64_t batch, int64_t seq, int64_t heads, int64_t groups, int64_t hd, int64_t ss, std::vector<float>& out,
                   std::vector<float>& state_out) {
    const int64_t hpg = heads / groups;
    out.assign(static_cast<size_t>(batch * seq * heads * hd), 0.f);
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t h = 0; h < heads; h++) {
            const int64_t g = h / hpg;
            for (int64_t t = 0; t < seq; t++) {
                const float dtv = dt[static_cast<size_t>((b * seq + t) * heads + h)];
                const float dA = std::exp(A[static_cast<size_t>(h)] * dtv);
                for (int64_t p = 0; p < hd; p++) {
                    const float xv = x[static_cast<size_t>(((b * seq + t) * heads + h) * hd + p)];
                    float acc = 0.f;
                    for (int64_t n = 0; n < ss; n++) {
                        auto& st = state[static_cast<size_t>(((b * heads + h) * hd + p) * ss + n)];
                        st = st * dA + xv * dtv * B[static_cast<size_t>(((b * seq + t) * groups + g) * ss + n)];
                        acc += st * C[static_cast<size_t>(((b * seq + t) * groups + g) * ss + n)];
                    }
                    out[static_cast<size_t>(((b * seq + t) * heads + h) * hd + p)] = acc;
                }
            }
        }
    }
    state_out = state;
}

std::vector<float> vals(size_t n, float scale, float shift, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>((static_cast<int32_t>((i + seed) % 11) - 5)) * scale + shift;
    }
    return v;
}
}  // namespace

TEST(uia_review_f4, DISABLED_uia_review_f4_selective_ssm_empty_then_nonempty_same_shape) {
    auto& eng = get_test_engine();
    auto& s = get_test_stream();
    const int64_t batch = 1, heads = 2, groups = 1, hd = 2, ss = 4;
    topology topo;
    topo.add(input_layout("A", layout{ov::PartialShape{heads}, data_types::f32, format::bfyx}));
    topo.add(input_layout("dt", dyn_l({-1, -1, heads})));
    topo.add(input_layout("B", dyn_l({-1, -1, groups, ss})));
    topo.add(input_layout("x", dyn_l({-1, -1, heads, hd})));
    topo.add(input_layout("C", dyn_l({-1, -1, groups, ss})));
    topo.add(input_layout("state", dyn_l({-1, heads, hd, ss})));
    topo.add(selective_ssm("ssm", {input_info("A"), input_info("dt"), input_info("B"), input_info("x"), input_info("C"), input_info("state")}));
    topo.add(reorder("output", input_info("ssm", 0), format::bfyx, data_types::f32));
    topo.add(reorder("state_output", input_info("ssm", 1), format::bfyx, data_types::f32));
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    auto net_ptr = get_network(eng, topo, cfg, get_test_stream_ptr(), false);
    auto& net = *net_ptr;
    std::cout << "[F4] state_output cbo=" << net.get_program()->get_node("state_output").can_be_optimized()
              << " rs=" << net.get_program()->get_node("state_output").is_runtime_skippable() << std::endl;

    const std::vector<SsmRound> rounds = {{2, 1}, {0, 2}, {2, 3}, {0, 4}, {0, 5}, {2, 6}};
    for (size_t r = 0; r < rounds.size(); ++r) {
        const int64_t seq = rounds[r].seq;
        const int seed = rounds[r].seed;
        const auto A = vals(heads, -0.03f, -0.25f, seed);
        const auto dt = vals(static_cast<size_t>(batch * seq * heads), 0.007f, 0.08f, seed);
        const auto B = vals(static_cast<size_t>(batch * seq * groups * ss), 0.01f, 0.f, seed);
        const auto x = vals(static_cast<size_t>(batch * seq * heads * hd), 0.015f, 0.f, seed);
        const auto C = vals(static_cast<size_t>(batch * seq * groups * ss), 0.012f, 0.f, seed);
        const auto st = vals(static_cast<size_t>(batch * heads * hd * ss), 0.008f, 0.f, seed);
        std::vector<float> ref_out, ref_state;
        ssm_reference(A, dt, B, x, C, st, batch, seq, heads, groups, hd, ss, ref_out, ref_state);

        auto mk = [&](const layout& l, const std::vector<float>& v) {
            if (l.count() == 0) {
                auto dummy = eng.allocate_memory(layout{{1}, data_types::u8, format::bfyx});
                return eng.reinterpret_buffer(*dummy, l);
            }
            return alloc_filled(eng, s, l, v);
        };
        net.set_input_data("A", mk(layout{ov::PartialShape{heads}, data_types::f32, format::bfyx}, A));
        net.set_input_data("dt", mk(layout{ov::PartialShape{batch, seq, heads}, data_types::f32, format::bfyx}, dt));
        net.set_input_data("B", mk(layout{ov::PartialShape{batch, seq, groups, ss}, data_types::f32, format::bfyx}, B));
        net.set_input_data("x", mk(layout{ov::PartialShape{batch, seq, heads, hd}, data_types::f32, format::bfyx}, x));
        net.set_input_data("C", mk(layout{ov::PartialShape{batch, seq, groups, ss}, data_types::f32, format::bfyx}, C));
        net.set_input_data("state", mk(layout{ov::PartialShape{batch, heads, hd, ss}, data_types::f32, format::bfyx}, st));
        auto outs = net.execute();
        s.finish();
        const auto got_state = read_all(outs.at("state_output").get_memory(), s);
        if (seq != 0) {  // the memory of an empty output keeps the previous round's buffer and layout (zero-sized outputs are not reallocated)
            const auto got_out = read_all(outs.at("output").get_memory(), s);
            ASSERT_EQ(got_out.size(), ref_out.size()) << "round " << r;
            for (size_t i = 0; i < ref_out.size(); ++i) {
                EXPECT_NEAR(got_out[i], ref_out[i], 1e-4f) << "round " << r << " output @" << i;
            }
        }
        ASSERT_EQ(got_state.size(), ref_state.size()) << "round " << r;
        for (size_t i = 0; i < ref_state.size(); ++i) {
            EXPECT_NEAR(got_state[i], ref_state[i], 1e-4f) << "round " << r << " (seq=" << seq << ") state_output @" << i;
        }
    }
}
