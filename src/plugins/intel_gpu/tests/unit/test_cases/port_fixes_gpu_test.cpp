// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Reproducers for small port / stage-flag / reclaim-boundary defects of the legacy memory path.

#include "test_utils.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/plugin/multi_tensor_variable_state.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/arg_max_min.hpp"
#include "intel_gpu/primitives/condition.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/read_value.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"
#include "program_node.h"

using namespace cldnn;
using namespace ::tests;

namespace {

std::vector<float> read_f32_mem(const memory::ptr& mem) {
    cldnn::mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
    return std::vector<float>(lock.begin(), lock.begin() + mem->get_layout().count());
}

}  // namespace

// CPU read_value copies zp_state to output port 2 (not clobbering scale at port 1)
TEST(port_fixes_gpu, read_value_cpu_zp_copied_to_port2) {
    auto& eng = get_test_engine();
    const layout kv_l{ov::PartialShape{1, 2, 4, 4}, data_types::i8, format::bfyx};
    const layout sc_l{ov::PartialShape{1, 2, 4, 1}, data_types::f32, format::bfyx};
    const layout zp_l{ov::PartialShape{1, 2, 4, 1}, data_types::f32, format::bfyx};
    const std::vector<layout> rv_layouts{kv_l, sc_l, zp_l};

    topology t;
    auto rv = read_value("rv", std::vector<input_info>{}, "v_comp", rv_layouts);
    rv.num_outputs = 3;
    rv.output_paddings = {padding(), padding(), padding()};
    rv.output_data_types = {optional_data_type{data_types::i8}, optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
    t.add(rv);
    // Multiple consumers + output reorders ensure read_value is NOT can_be_optimized(), exercising cpu read_value copy_from!
    t.add(reorder("out_kv", input_info("rv", 0), format::bfyx, data_types::f32));
    t.add(activation("out_sc", input_info("rv", 1), activation_func::linear, {1.0f, 0.0f}));
    t.add(activation("out_sc2", input_info("rv", 1), activation_func::abs));
    t.add(activation("out_zp", input_info("rv", 2), activation_func::linear, {1.0f, 0.0f}));

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"out_kv", "out_sc", "out_sc2", "out_zp"}));

    auto prog = program::build_program(eng, t, cfg, false, false);
    // Force read_value non-optimized so impls/cpu/read_value.cpp copy path runs
    prog->get_node("rv").can_be_optimized(false);
    network net(prog, 0);

    auto ctx = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{eng.get_device()});
    ov::intel_gpu::VariableStateInfo info{"v_comp", kv_l};
    auto var = std::make_shared<ov::intel_gpu::VariableStateIndirectKVCacheCompressed>(
        info, ctx, net.get_shape_predictor(), rv_layouts, /*beam_idx=*/0, /*concat_idx=*/2, /*has_zp_state=*/true);

    std::vector<int8_t> kv_vals(kv_l.count(), 3);
    std::vector<float> sc_vals(sc_l.count(), 2.5f);
    std::vector<float> zp_vals(zp_l.count(), -7.0f);
    set_values(var->get_memory(), kv_vals);
    var->set();
    set_values(var->get_compression_scale_state()->get_memory(), sc_vals);
    var->get_compression_scale_state()->set();
    set_values(var->get_compression_zp_state()->get_memory(), zp_vals);
    var->get_compression_zp_state()->set();

    net.set_variable("v_comp", var);
    auto outs = net.execute();

    EXPECT_EQ(read_f32_mem(outs.at("out_sc").get_memory()), sc_vals) << "scale output (port 1) was overwritten by zp!";
    EXPECT_EQ(read_f32_mem(outs.at("out_zp").get_memory()), zp_vals) << "zp output (port 2) did not receive zp_state!";
}


// condition multi-output passthrough
TEST(port_fixes_gpu, condition_multi_output_ports_and_nonzero_dep_port) {
    auto& eng = get_test_engine();
    const layout in_l{ov::PartialShape{1, 4, 2, 1}, data_types::f32, format::bfyx};
    const layout topk_val_l{ov::PartialShape{1, 2, 2, 1}, data_types::f32, format::bfyx};
    const layout topk_idx_l{ov::PartialShape{1, 2, 2, 1}, data_types::i32, format::bfyx};
    const layout pred_l{ov::PartialShape{1, 1, 1, 1}, data_types::u8, format::bfyx};

    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(true));
    bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    bcfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"bo0", "bo1"}));

    auto make_branch = [&](bool passthrough) {
        topology bt;
        bt.add(input_layout("bi0", topk_val_l));
        bt.add(input_layout("bi1", topk_idx_l));
        if (passthrough) {
            bt.add(reorder("bo0", input_info("bi0"), format::bfyx, data_types::f32));
            bt.add(reorder("bo1", input_info("bi1"), format::bfyx, data_types::i32));
        } else {
            bt.add(activation("bo0", input_info("bi0"), activation_func::abs));
            bt.add(activation("bo1", input_info("bi1"), activation_func::abs));
        }
        condition::branch br;
        br.inner_program = program::build_program(eng, bt, bcfg, false, false, true);
        br.input_map.insert({"vals_prod", "bi0"});
        br.input_map.insert({"topk", "bi1"});
        br.output_map.insert({0, "bo0"});
        br.output_map.insert({1, "bo1"});
        return br;
    };

    auto k_mem = eng.allocate_memory(layout{ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::bfyx});
    set_values<float>(k_mem, {2.0f});

    topology t;
    t.add(input_layout("pred", pred_l));
    t.add(input_layout("in", in_l));
    t.add(data("k_const", k_mem));
    auto topk = arg_max_min("topk", {input_info("in"), input_info("k_const")}, ov::op::TopKMode::MAX, 2, 1,
                            ov::op::TopKSortType::SORT_VALUES, true, false, data_types::i32, 2);
    topk.output_paddings = {padding(), padding()};
    topk.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::i32}};
    t.add(topk);
    t.add(activation("vals_prod", input_info("topk", 0), activation_func::negative));

    auto cond = condition("cond",
                          {input_info("pred"), input_info("vals_prod", 0), input_info("topk", 1)},
                          make_branch(true),
                          make_branch(false));
    cond.num_outputs = 2;
    cond.output_paddings = {padding(), padding()};
    cond.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::i32}};
    t.add(cond);
    t.add(activation("out0", input_info("cond", 0), activation_func::linear, {1.0f, 0.0f}));
    t.add(reorder("out1", input_info("cond", 1), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"out0", "out1"}));

    network net(eng, t, cfg);
    auto in_mem = eng.allocate_memory(in_l);
    // shape [1, 4, 2, 1]: feature 0..3 for y=0: {10, 40, 20, 30}, for y=1: {5, 15, 35, 25}
    // Top-2 along axis 1 (SORT_VALUES, MAX):
    //   y=0: values = {40, 30}, indices = {1, 3}
    //   y=1: values = {35, 25}, indices = {2, 3}
    // In [1, 2, 2, 1] bfyx layout: f=0 has {y0, y1}, f=1 has {y0, y1} -> vals={40, 35, 30, 25}, idxs={1, 2, 3, 3}
    set_values<float>(in_mem, {10.f, 5.f, 40.f, 15.f, 20.f, 35.f, 30.f, 25.f});

    auto pred_mem = eng.allocate_memory(pred_l);
    set_values<uint8_t>(pred_mem, {1});  // true branch: skipped passthrough!
    net.set_input_data("pred", pred_mem);
    net.set_input_data("in", in_mem);
    auto outs = net.execute();

    auto got0 = read_f32_mem(outs.at("out0").get_memory());
    auto got1 = read_f32_mem(outs.at("out1").get_memory());
    const std::vector<float> exp0{-40.f, -35.f, -30.f, -25.f};
    const std::vector<float> exp1{1.f, 2.f, 3.f, 3.f};
    // the layout of a passed-through output comes from the producing port (port 1 of topk is i32), not from port 0 (f32)
    auto cond_inst = net.get_primitive("cond");
    EXPECT_EQ(cond_inst->get_output_layout(0).data_type, data_types::f32);
    EXPECT_EQ(cond_inst->get_output_layout(1).data_type, data_types::i32) << "condition output 1 took the layout of the producer's port 0";
    EXPECT_EQ(got0, exp0) << "condition port 0 was overwritten or wrong on skipped passthrough";
    EXPECT_EQ(got1, exp1) << "condition port 1 (mapped to topk port 1) was not properly set";
}

// ocl_v2 update_stages_flags must keep pending args/dispatch updates of a stage that was skipped in a previous round
namespace {
struct DummyOclV2Impl : public ov::intel_gpu::ocl::PrimitiveImplOCL {
    ov::intel_gpu::ocl::Stage::Ptr s0;
    ov::intel_gpu::ocl::Stage::Ptr s1;
    DummyOclV2Impl() : PrimitiveImplOCL("port_fixes_dummy_v2") {
        s0 = std::make_unique<ov::intel_gpu::ocl::Stage>(nullptr);
        s1 = std::make_unique<ov::intel_gpu::ocl::Stage>(nullptr);
        _stages.push_back(s0.get());
        _stages.push_back(s1.get());
    }
    const std::string& get_type_info() const override {
        static const std::string ti = "port_fixes_dummy_v2";
        return ti;
    }
    std::unique_ptr<primitive_impl> clone() const override {
        return nullptr;
    }
};
}  // namespace

TEST(port_fixes_gpu, ocl_v2_update_stages_flags_sticky_until_executed) {
    auto& eng = get_test_engine();
    const layout l{ov::PartialShape{1, 4, 4, 4}, data_types::f32, format::bfyx};
    topology t;
    t.add(input_layout("in", l));
    t.add(activation("act", input_info("in"), activation_func::relu));
    ExecutionConfig cfg = get_test_default_config(eng);
    network net(eng, t, cfg);
    auto inst = net.get_primitive("act");

    DummyOclV2Impl impl;
    // Round 0: SHAPE_CHANGED + ARG_UPDATE_REQUIRED fire, setting need_args_update & need_dispatch_data_update on both stages
    inst->reset_flags();
    inst->set_flag(ExecutionFlags::SHAPE_CHANGED);
    inst->set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
    impl.update_stages_flags(*inst);
    ASSERT_TRUE(impl._stages[0]->kd.need_args_update);
    ASSERT_TRUE(impl._stages[0]->kd.need_dispatch_data_update);
    // Suppose stage 0 was skipped in round 0, while stage 1 executed (clearing stage 1's flags only)
    impl._stages[1]->kd.need_args_update = false;
    impl._stages[1]->kd.need_dispatch_data_update = false;

    // Round 1: same shape, no flags set on the instance; the unconsumed flags of stage 0 must not be wiped out
    inst->reset_flags();
    impl.update_stages_flags(*inst);
    EXPECT_TRUE(impl._stages[0]->kd.need_args_update) << "Stage 0 lost pending need_args_update before executing";
    EXPECT_TRUE(impl._stages[0]->kd.need_dispatch_data_update) << "Stage 0 lost pending need_dispatch_data_update before executing";
    EXPECT_FALSE(impl._stages[1]->kd.need_args_update);
    EXPECT_FALSE(impl._stages[1]->kd.need_dispatch_data_update);
}

// A dynamic output buffer of exactly output_reclaim_min_size bytes must be reclaimed when the shape shrinks by more than 10x
// (the boundary used to be "<=", which kept such a buffer forever).
TEST(port_fixes_gpu, output_reclaim_boundary_is_strictly_below_min_size) {
    auto& eng = get_test_engine();
    const size_t big_bytes = 80 * 32 * sizeof(float);
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::output_reclaim_min_size(big_bytes));
    auto f32l = [](const ov::PartialShape& s) {
        return layout{s, data_types::f32, format::bfyx};
    };
    auto patterned = [&](const layout& l, int seed) {
        auto m = eng.allocate_memory(l);
        std::vector<float> v(m->count());
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<float>((static_cast<int>(i) * 7 + seed * 13) % 17) - 8.f;
        }
        set_values(m, v);
        return m;
    };
    topology t;
    t.add(input_layout("in", f32l({-1, 32})));
    t.add(activation("A", input_info("in"), activation_func::relu));
    t.add(activation("B", input_info("A"), activation_func::abs));
    auto net = network::build_network(eng, t, cfg);
    auto held = [&] {
        return net->get_primitive("A")->output_memory_ptr()->get_mem_tracker()->size();
    };
    net->set_input_data("in", patterned(f32l({80, 32}), 1));
    net->execute();
    EXPECT_EQ(held(), big_bytes);
    net->set_input_data("in", patterned(f32l({4, 32}), 2));
    auto out = net->execute();
    EXPECT_LT(held(), big_bytes) << "shrunk by 20x with max_output_bytes == reclaim_min_size: the buffer must be reclaimed";
    mem_lock<float, mem_lock_type::read> lock(out.at("B").get_memory(), get_test_stream());
    EXPECT_EQ(lock.size(), 4u * 32u);
}
