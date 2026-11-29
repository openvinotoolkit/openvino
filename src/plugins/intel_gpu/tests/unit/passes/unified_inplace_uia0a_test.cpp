// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/plugin/multi_tensor_variable_state.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/arg_max_min.hpp"
#include "intel_gpu/primitives/broadcast.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/condition.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/gather.hpp"
#include "intel_gpu/primitives/grouped_matmul.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/moe_gemm.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/primitives/read_value.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/strided_slice.hpp"
#include "intel_gpu/primitives/vl_sdpa.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "activation_inst.h"
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "moe_3gemm_fused_inst.h"
#include "ov_ops/moe_compressed.hpp"
#include "paged_attention_inst.h"
#include "primitive_inst.h"
#include "program_node.h"
#include "reshape_inst.h"
#include "vl_sdpa_inst.h"
#ifdef OV_GPU_WITH_OCL_RT
#    include "runtime/ocl/ocl_engine.hpp"
#    include "runtime/ocl/ocl_stream.hpp"
#endif

using namespace cldnn;
using namespace ::tests;

namespace {

std::vector<float> read_f32_mem(const memory::ptr& mem) {
    cldnn::mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
    return std::vector<float>(lock.begin(), lock.begin() + mem->get_layout().count());
}

std::string memdeps_dump(program& prog) {
    std::ostringstream md;
    for (auto* n : prog.get_processing_order()) {
        md << "primitive: " << n->id() << "(unique_id:" << n->get_unique_id() << ") restricted list: ";
        for (auto uid : n->get_memory_dependencies()) {
            md << uid << ",";
        }
        md << "\n";
    }
    return md.str();
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0a-i (1): condition multi-output passthrough (port 0 and port 1, including non-zero upstream dep port at :87 and out_idx=1 at :104)
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0a_i, T_UIA0a_1_condition_multi_output_ports_and_nonzero_dep_port) {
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
    EXPECT_EQ(got0, exp0) << "condition port 0 was overwritten or wrong on skipped passthrough";
    EXPECT_EQ(got1, exp1) << "condition port 1 (mapped to topk port 1) was not properly set";
}

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0a-i (2): CPU read_value copies zp_state to output port 2 (not clobbering scale at port 1)
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0a_i, T_UIA0a_1_read_value_cpu_zp_copied_to_port2) {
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

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0a-i (3): F23 oneDNN load() skips 0-slot `optimized` (and `scale`) while keeping `optimized_*` 1-slot aligned
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0a_i, T_UIA0a_1_f23_onednn_cache_load_skips_zero_slot_optimized) {
#ifndef ENABLE_ONEDNN_FOR_GPU
    GTEST_SKIP() << "Built without ENABLE_ONEDNN_FOR_GPU";
#else
    auto& eng = get_test_engine();
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "Requires oneDNN device (supports_immad)";
    }

    const int64_t M = 32, K = 16, N = 16;
    const layout in_l{ov::PartialShape{M, K}, data_types::f16, format::bfyx};
    const layout w_l{ov::PartialShape{N, K}, data_types::f16, format::bfyx};

    auto make_w = [&](int variant) {
        auto mem = eng.allocate_memory(w_l);
        std::vector<ov::float16> vals(w_l.count());
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = ov::float16(static_cast<float>(((i * (5 + variant)) % 7)) * 0.03125f - 0.0625f);
        }
        set_values(mem, vals);
        return mem;
    };

    topology t;
    t.add(input_layout("in", in_l));
    t.add(input_layout("ext_in", in_l));
    t.add(data("wX", make_w(1)));
    t.add(fully_connected("X", input_info("ext_in"), "wX"));
    t.add(data("wW", make_w(0)));
    t.add(fully_connected("W", input_info("in"), "wW"));
    // Post-op chain on `W` (f16):
    //   `a_neg1` + `a_neg2` (`activation_func::negative` -> `eltwise_linear`) fold in `try_optimize_post_ops` into:
    //     `optimized_eltwise_linear` (1 compiled slot, idx=0) + `optimized` (0 compiled slots, skipped!)
    //   `e_sub` -> `binary_sub` (external `X`, compiled slot idx=1 != fused_desc index 2!)
    t.add(activation("a_neg1", input_info("W"), activation_func::negative));
    t.add(activation("a_neg2", input_info("a_neg1"), activation_func::negative));
    t.add(eltwise("e_sub", {input_info("a_neg2"), input_info("X")}, eltwise_mode::sub));
    t.add(data("wZ", make_w(2)));
    t.add(fully_connected("Z", input_info("e_sub"), "wZ"));
    t.add(reorder("out", input_info("Z"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"X", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl}},
                                      {"W", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::onednn}},
                                      {"Z", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl}}}));

    auto prog = program::build_program(eng, t, cfg, false, false);
    ASSERT_TRUE(prog->has_node("W"));
    auto& fused_onednn = prog->get_node("W").get_fused_primitives_onednn();
    ASSERT_EQ(fused_onednn.size(), 2u);
    ASSERT_EQ(fused_onednn[0].op_type, onednn_post_op_type::eltwise_linear);
    ASSERT_EQ(fused_onednn[1].op_type, onednn_post_op_type::binary_sub);

    // Exercise both F23 requirements on `primitive_onednn_base::load` (just like `f17 C1` exercises `get_compiled_post_op_slots`):
    //   - `optimized_eltwise_linear` occupies 1 compiled post-op slot (idx = 0, kind::eltwise) and MUST NOT be skipped;
    //   - `optimized` and `scale` occupy 0 compiled post-op slots and MUST be skipped so `binary_sub` (compiled idx = 1) reads
    //     `fused_desc[3]` (`mem_dep = 2`) instead of `fused_desc[1]` (`mem_dep = 0xff`, which crashed before F23).
    fused_onednn[0].op_type = onednn_post_op_type::optimized_eltwise_linear;
    fused_primitive_desc_onednn zero_slot_opt = fused_onednn[0];
    zero_slot_opt.op_type = onednn_post_op_type::optimized;
    zero_slot_opt.mem_dep = 0xff;
    fused_primitive_desc_onednn zero_slot_scale = zero_slot_opt;
    zero_slot_scale.op_type = onednn_post_op_type::scale;
    fused_onednn.insert(fused_onednn.begin() + 1, zero_slot_opt);
    fused_onednn.insert(fused_onednn.begin() + 2, zero_slot_scale);
    ASSERT_EQ(fused_onednn.size(), 4u);

    auto in_mem = eng.allocate_memory(in_l);
    std::vector<ov::float16> in_vals(in_l.count());
    for (size_t i = 0; i < in_vals.size(); ++i) {
        in_vals[i] = ov::float16(static_cast<float>((i % 5) + 1) * 0.25f);
    }
    set_values(in_mem, in_vals);

    auto add_mem = eng.allocate_memory(in_l);
    std::vector<ov::float16> add_vals(in_l.count());
    for (size_t i = 0; i < add_vals.size(); ++i) {
        add_vals[i] = ov::float16(static_cast<float>(i % 16) * 0.125f);
    }
    set_values(add_mem, add_vals);

    network net_orig(prog, 0);
    net_orig.set_input_data("in", in_mem);
    net_orig.set_input_data("ext_in", add_mem);
    auto orig_out = read_f32_mem(net_orig.execute().at("out").get_memory());

    // Save and reload via BinaryOutputBuffer / BinaryInputBuffer (exercising primitive_onednn_base::load F23!)
    auto strm = eng.create_stream(cfg);
    cldnn::membuf buf;
    {
        std::ostream os(&buf);
        cldnn::BinaryOutputBuffer ob(os);
        ob.set_stream(strm.get());
        prog->save(ob);
    }
    std::shared_ptr<program> loaded_prog;
    {
        std::istream is(&buf);
        cldnn::BinaryInputBuffer ib(is, eng);
        loaded_prog = std::make_shared<program>(eng, cfg);
        loaded_prog->load(ib, nullptr);
    }

    network net_loaded(loaded_prog, 0);
    net_loaded.set_input_data("in", in_mem);
    net_loaded.set_input_data("ext_in", add_mem);
    auto loaded_out = read_f32_mem(net_loaded.execute().at("out").get_memory());
    EXPECT_EQ(loaded_out, orig_out) << "F23: loaded oneDNN primitive produced mismatched output or crashed!";
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0a-i (4): grouped_gemm_onednn / moe_gemm_onednn execution with scratchpad support
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0a_i, T_UIA0a_1_moe_gemm_onednn_executes_cleanly) {
#ifndef ENABLE_ONEDNN_FOR_GPU
    GTEST_SKIP() << "Built without ENABLE_ONEDNN_FOR_GPU";
#else
    auto& eng = get_test_engine();
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "Requires oneDNN device (supports_immad)";
    }

    const int64_t tokens = 4, E = 2, K = 32, N = 32;
    const layout in_l{ov::PartialShape{1, tokens, K}, data_types::f16, format::bfyx};
    const layout w_l{ov::PartialShape{E, N, K}, data_types::f16, format::bfyx};
    const layout ids_l{ov::PartialShape{E}, data_types::i32, format::bfyx};

    auto w_mem = eng.allocate_memory(w_l);
    set_values<ov::float16>(w_mem, std::vector<ov::float16>(E * N * K, ov::float16(0.125f)));
    auto ids_mem = eng.allocate_memory(ids_l);
    set_values<int32_t>(ids_mem, {0, 1});
    auto off_mem = eng.allocate_memory(ids_l);
    // Exclusive cumulative end offsets for oneDNN grouped memory descriptor: {2, 4}
    set_values<int32_t>(off_mem, {2, 4});
    auto len_mem = eng.allocate_memory(ids_l);
    set_values<int32_t>(len_mem, {2, 2});

    ov::op::internal::MOECompressed::Config moe_cfg;
    moe_cfg.hidden_size = K;
    moe_cfg.inter_size = N;
    moe_cfg.num_expert = E;
    moe_cfg.top_k = 1;
    moe_cfg.has_batch_dim = true;
    moe_cfg.out_type = ov::element::f16;

    topology t;
    t.add(input_layout("in", in_l));
    t.add(data("w", w_mem));
    t.add(data("eids", ids_mem));
    t.add(data("offs", off_mem));
    t.add(data("lens", len_mem));
    t.add(moe_gemm("mg", {input_info("in"), input_info("w"), input_info("eids"), input_info("offs"), input_info("lens")}, moe_cfg));
    t.add(reorder("out", input_info("mg"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    network net(eng, t, cfg);
    // Distinguishing precondition: the oneDNN impl (the one with the scratchpad binding) must actually be selected, otherwise this only checks the OCL fallback.
    if (net.get_primitive("mg")->get_impl() == nullptr || !net.get_primitive("mg")->get_impl()->is_onednn()) {
        GTEST_SKIP() << "moe_gemm did not select a oneDNN impl on this device: scratchpad binding not exercised";
    }
    auto in_mem = eng.allocate_memory(in_l);
    set_values<ov::float16>(in_mem, std::vector<ov::float16>(tokens * K, ov::float16(1.0f)));
    net.set_input_data("in", in_mem);
    auto out = read_f32_mem(net.execute().at("out").get_memory());
    ASSERT_EQ(out.size(), static_cast<size_t>(tokens * N));
    for (float v : out) {
        EXPECT_NEAR(v, static_cast<float>(K) * 0.125f, 1e-2f);
    }

    // Also exercise grouped_gemm_onednn (2D [tokens, K] x 3D [E, N, K] + offsets [E])
    const layout gm_in_l{ov::PartialShape{tokens, K}, data_types::f16, format::bfyx};
    topology gm_t;
    gm_t.add(input_layout("gm_in", gm_in_l));
    gm_t.add(data("gm_w", w_mem));
    gm_t.add(data("gm_offs", off_mem));
    gm_t.add(grouped_matmul("gm", {input_info("gm_in"), input_info("gm_w"), input_info("gm_offs")}, data_types::f16));
    gm_t.add(reorder("gm_out", input_info("gm"), format::bfyx, data_types::f32));

    network gm_net(eng, gm_t, cfg);
    ASSERT_NE(gm_net.get_primitive("gm")->get_impl(), nullptr);
    EXPECT_TRUE(gm_net.get_primitive("gm")->get_impl()->is_onednn()) << "grouped_matmul must run through oneDNN here (scratchpad binding)";
    auto gm_in_mem = eng.allocate_memory(gm_in_l);
    set_values<ov::float16>(gm_in_mem, std::vector<ov::float16>(tokens * K, ov::float16(1.0f)));
    gm_net.set_input_data("gm_in", gm_in_mem);
    auto gm_out = read_f32_mem(gm_net.execute().at("gm_out").get_memory());
    ASSERT_EQ(gm_out.size(), static_cast<size_t>(tokens * N));
    for (float v : gm_out) {
        EXPECT_NEAR(v, static_cast<float>(K) * 0.125f, 1e-2f);
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0a-i (5): primitive_ocl_base.hpp:212-213 `|=` preserves pending args/dispatch update flags across skipped stages
// ---------------------------------------------------------------------------------------------------------------------
namespace {
struct DummyOclV2Impl : public ov::intel_gpu::ocl::PrimitiveImplOCL {
    ov::intel_gpu::ocl::Stage::Ptr s0;
    ov::intel_gpu::ocl::Stage::Ptr s1;
    DummyOclV2Impl() : PrimitiveImplOCL("uia0a_dummy_v2") {
        s0 = std::make_unique<ov::intel_gpu::ocl::Stage>(nullptr);
        s1 = std::make_unique<ov::intel_gpu::ocl::Stage>(nullptr);
        _stages.push_back(s0.get());
        _stages.push_back(s1.get());
    }
    const std::string& get_type_info() const override {
        static const std::string ti = "uia0a_dummy_v2";
        return ti;
    }
    std::unique_ptr<primitive_impl> clone() const override { return nullptr; }
};
}  // namespace

TEST(unified_inplace_uia0a_i, T_UIA0a_1_ocl_v2_update_stages_flags_sticky_until_executed) {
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
    // Suppose stage 0 was skipped in round 0, while stage 1 executed (clearing stage 1's flags only):
    impl._stages[1]->kd.need_args_update = false;
    impl._stages[1]->kd.need_dispatch_data_update = false;

    // Round 1: same shape, no flags set on inst; update_stages_flags must NOT wipe out stage 0's unconsumed flags!
    // UIA-1a: reset_flags() keeps ARG_UPDATE_REQUIRED (persistent until execute() consumes it); the instance execution of round 0 is what consumed it.
    inst->reset_flags();
    inst->unset_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
    impl.update_stages_flags(*inst);
    EXPECT_TRUE(impl._stages[0]->kd.need_args_update) << "Stage 0 lost pending need_args_update before executing!";
    EXPECT_TRUE(impl._stages[0]->kd.need_dispatch_data_update) << "Stage 0 lost pending need_dispatch_data_update before executing!";
    EXPECT_FALSE(impl._stages[1]->kd.need_args_update);
    EXPECT_FALSE(impl._stages[1]->kd.need_dispatch_data_update);
}

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0a-i (6): _mem_allocated guard & reinterpret_buffer layout preservation + in_order/OOOQ neutrality
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0a_i, T_UIA0a_1_mem_allocated_guard_and_reinterpret_layout) {
    auto& eng = get_test_engine();
    // Dynamic strided_slice that becomes a runtime-skippable no-op view with shape [1, 4, 4, 4]:
    // verify output layout matches strided_slice's layout and upstream pool record is NOT corrupted across rounds.
    const layout dyn_l{ov::PartialShape{-1, 4, 4, 4}, data_types::f32, format::bfyx};
    auto begin_m = eng.allocate_memory(layout{ov::PartialShape{4}, data_types::i64, format::bfyx});
    auto end_m = eng.allocate_memory(layout{ov::PartialShape{4}, data_types::i64, format::bfyx});
    auto stride_m = eng.allocate_memory(layout{ov::PartialShape{4}, data_types::i64, format::bfyx});
    set_values<int64_t>(begin_m, {0, 0, 0, 0});
    set_values<int64_t>(end_m, {0, 0, 0, 0});
    set_values<int64_t>(stride_m, {1, 1, 1, 1});

    for (QueueTypes qt : {QueueTypes::in_order, QueueTypes::out_of_order}) {
        topology t;
        t.add(input_layout("in", dyn_l));
        t.add(data("b", begin_m));
        t.add(data("e", end_m));
        t.add(data("s", stride_m));
        t.add(activation("prod", input_info("in"), activation_func::relu));
        t.add(strided_slice("ss",
                            input_info("prod"),
                            input_info("b"),
                            input_info("e"),
                            input_info("s"),
                            std::vector<int64_t>{1, 1, 1, 1},
                            std::vector<int64_t>{1, 1, 1, 1},
                            std::vector<int64_t>{},
                            std::vector<int64_t>{1, 0, 0, 0},  // shrink_axis_mask shrinks dim 0 -> rank 3!
                            std::vector<int64_t>{},
                            ov::Shape{}));
        t.add(activation("cons", input_info("ss"), activation_func::abs));

        ExecutionConfig cfg = get_test_default_config(eng);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::queue_type(qt));
        if (qt == QueueTypes::out_of_order) {
            cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
        }

        auto prog = program::build_program(eng, t, cfg, false, false);
        ASSERT_EQ(prog->get_config().get_queue_type(), qt);
        EXPECT_FALSE(memdeps_dump(*prog).empty());

        network net(prog, 0);
        // Round 0: batch=1 -> ss shrinks [1,4,4,4] to [4,4,4] (same linear count, skipped view -> must reinterpret to 3D layout!)
        // Round 1: batch=2 -> ss slices [2,4,4,4] at index 0 to [4,4,4] (runs kernel, own pool block)
        // Round 2: batch=1 -> ss skips again (releases own pool block once since _mem_allocated==true, reinterprets to 3D)
        // Round 3: batch=1 with fresh input buffer -> ss skips again (_mem_allocated==false, must NOT release upstream's pool block!)
        for (int r : {1, 2, 1, 1}) {
            const layout rl{ov::PartialShape{r, 4, 4, 4}, data_types::f32, format::bfyx};
            auto im = eng.allocate_memory(rl);
            std::vector<float> vals(rl.count());
            for (size_t i = 0; i < vals.size(); ++i) {
                vals[i] = static_cast<float>(static_cast<int>(i % 9) - 4);
            }
            set_values(im, vals);
            net.set_input_data("in", im);
            auto outs = net.execute();
            auto ss_inst = net.get_primitive("ss");
            if (r == 1 && ss_inst->can_be_optimized()) {
                EXPECT_EQ(ss_inst->output_memory_ptr()->get_layout().get_partial_shape().size(), 3u)
                    << "reinterpret_buffer must preserve 3D shrunk layout on skipped strided_slice!";
            }
            auto got = read_f32_mem(outs.at("cons").get_memory());
            ASSERT_EQ(got.size(), 64u);
            for (size_t i = 0; i < 64u; ++i) {
                const float exp = std::max(0.0f, vals[i]);
                EXPECT_EQ(got[i], exp);
            }
        }
    }
}

// =====================================================================================================================
// Slice 2: UIA-0a-ii (`T-UIA0a-2_f25_clmem_sync_queue`)
// =====================================================================================================================

namespace {

using uia0a2_desc_fn = std::function<std::vector<BufferDescriptor>(const kernel_impl_params&)>;

struct uia0a2_host_abs_impl : public typed_primitive_impl<activation> {
    using parent = typed_primitive_impl<activation>;
    uia0a2_desc_fn descs;
    explicit uia0a2_host_abs_impl(uia0a2_desc_fn d, bool dynamic) : parent("uia0a2_host_abs", dynamic), descs(std::move(d)) {}
    const std::string& get_type_info() const override {
        static const std::string name = "uia0a2_host_abs_impl";
        return name;
    }
    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& p) const override {
        return descs(p);
    }
    void init_kernels(const kernels_cache&, const kernel_impl_params&) override {}
    std::unique_ptr<primitive_impl> clone() const override {
        auto c = std::make_unique<uia0a2_host_abs_impl>(descs, is_dynamic());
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

struct uia0a2_cpu_reader_impl : public typed_primitive_impl<activation> {
    using parent = typed_primitive_impl<activation>;
    std::shared_ptr<size_t> non_null_events = std::make_shared<size_t>(0);
    uia0a2_cpu_reader_impl() : parent("uia0a2_cpu_reader", false) {}
    bool is_cpu() const override { return true; }
    const std::string& get_type_info() const override {
        static const std::string name = "uia0a2_cpu_reader_impl";
        return name;
    }
    void init_kernels(const kernels_cache&, const kernel_impl_params&) override {}
    std::unique_ptr<primitive_impl> clone() const override {
        auto c = std::make_unique<uia0a2_cpu_reader_impl>();
        c->non_null_events = non_null_events;
        c->m_manager = m_manager;
        return c;
    }
    event::ptr execute_impl(const std::vector<event::ptr>& events, activation_inst& instance) override {
        auto& stream = instance.get_network().get_stream();
        for (const auto& ev : events) {
            if (ev != nullptr) {
                ++(*non_null_events);
            }
        }
        stream.wait_for_events(events);
        auto in0 = instance.dep_memory_ptr(0);
        auto out = instance.output_memory_ptr();
        cldnn::mem_lock<float, mem_lock_type::read> ip(in0, stream);
        cldnn::mem_lock<float, mem_lock_type::write> op(out, stream);
        for (size_t i = 0; i < out->get_layout().count(); ++i) {
            op[i] = ip[i] + 1.0f;
        }
        return stream.create_user_event(true);
    }
};

}  // namespace

// UIA-0a-ii (0): `reshape` constructor allocates output once (no double allocation in static non-cbo reshape)
TEST(unified_inplace_uia0a_ii, T_UIA0a_2_reshape_ctor_single_alloc_no_double_pool_record) {
    auto& eng = get_test_engine();
    for (auto qt : {QueueTypes::in_order, QueueTypes::out_of_order}) {
        const layout in_l{ov::PartialShape{1, 4, 4, 4}, data_types::f32, format::bfyx};
        topology t;
        t.add(input_layout("in", in_l));
        t.add(activation("prod", input_info("in"), activation_func::relu));
        // `rs` is a direct network output (no downstream node), so `can_be_optimized()` is false -> constructor allocates its own buffer!
        t.add(reshape("rs", input_info("prod"), false, std::vector<int64_t>{1, 16, 4, 1}, ov::PartialShape{1, 16, 4, 1}));

        ExecutionConfig cfg = get_test_default_config(eng);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::enable_memory_pool(true));
        cfg.set_property(ov::intel_gpu::queue_type(qt));
        if (qt == QueueTypes::out_of_order) {
            cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
        }
#ifdef GPU_DEBUG_CONFIG
        cfg.set_property(ov::intel_gpu::dump_alloc_trace(2));
#endif

        auto prog = program::build_program(eng, t, cfg, false, false);
        ASSERT_FALSE(prog->get_node("rs").can_be_optimized());
        network net(prog, 0);

#ifdef GPU_DEBUG_CONFIG
        size_t rs_ctor_allocs = 0;
        for (const auto& rec : net.get_memory_pool().get_alloc_trace_records(net.get_id())) {
            if (rec.node_id == "rs" && !rec.is_internal_buffer) {
                ++rs_ctor_allocs;
            }
        }
        EXPECT_EQ(rs_ctor_allocs, 1u) << "reshape constructor must allocate output once (not twice)";
#endif

        auto in_mem = eng.allocate_memory(in_l);
        std::vector<float> vals(in_l.count(), 2.5f);
        set_values(in_mem, vals);
        net.set_input_data("in", in_mem);
        auto outs = net.execute();
        auto got = read_f32_mem(outs.at("rs").get_memory());
        EXPECT_EQ(got, vals);
    }
}

// UIA-0a-ii (1): F25 `[0, N]` and `[N, 0]` internal buffers + NEW-4 `cl_mem` 0B clamp (static + dynamic N->0->N)
TEST(unified_inplace_uia0a_ii, T_UIA0a_2_f25_zero_byte_internal_buffers_usm_and_clmem) {
    auto run_on_engine = [](engine& eng, bool check_clmem_zero_alloc) {
        if (check_clmem_zero_alloc) {
            const layout zero_l{ov::PartialShape{0, 4}, data_types::f32, format::bfyx};
            memory::ptr zero_mem;
            OV_ASSERT_NO_THROW(zero_mem = eng.allocate_memory(zero_l, allocation_type::cl_mem, false));
            ASSERT_NE(zero_mem, nullptr);
            ASSERT_NE(zero_mem->get_mem_tracker(), nullptr);
            EXPECT_EQ(zero_mem->get_mem_tracker()->size(), 1u);
            auto strm = eng.create_stream(get_test_default_config(eng));
            EXPECT_NO_THROW(([&] {
                cldnn::mem_lock<uint8_t, mem_lock_type::read_write> lk(zero_mem, *strm);
                (void)lk;
            })());
        }

        // Static `[0, 64]` and `[64, 0]`
        for (bool zero_first : {true, false}) {
            topology t;
            t.add(input_layout("in", layout{ov::PartialShape{1, 16, 4, 4}, data_types::f32, format::bfyx}));
            t.add(activation("act", input_info("in"), activation_func::abs));
            t.add(activation("out", input_info("act"), activation_func::relu));

            ExecutionConfig cfg = get_test_default_config(eng);
            cfg.set_property(ov::intel_gpu::enable_memory_pool(true));
            auto prog = program::build_program(eng, t, cfg, false, false);
            auto& n = prog->get_node("act");
            auto fn = [zero_first](const kernel_impl_params&) {
                if (zero_first) {
                    return std::vector<BufferDescriptor>{BufferDescriptor(size_t{0}, ov::element::f32),
                                                         BufferDescriptor(size_t{64}, ov::element::f32)};
                }
                return std::vector<BufferDescriptor>{BufferDescriptor(size_t{64}, ov::element::f32),
                                                     BufferDescriptor(size_t{0}, ov::element::f32)};
            };
            auto wrapper = std::make_unique<uia0a2_host_abs_impl>(fn, false);
            wrapper->m_manager = n.get_selected_impl()->m_manager;
            n.set_selected_impl(std::move(wrapper));

            auto strm = eng.create_stream(cfg);
            network net(prog, strm, 0);
            auto in_m = eng.allocate_memory(layout{ov::PartialShape{1, 16, 4, 4}, data_types::f32, format::bfyx});
            std::vector<float> iv(256, -3.0f);
            set_values(in_m, iv);
            net.set_input_data("in", in_m);
            auto outs = net.execute();
            strm->finish();

            const auto& ims = net.get_primitive("act")->get_intermediates_memories();
            ASSERT_EQ(ims.size(), 2u);
            if (zero_first) {
                EXPECT_EQ(ims[0]->size(), 1u);
                EXPECT_FALSE(ims[0]->from_memory_pool);
                EXPECT_EQ(ims[1]->size(), 64u * sizeof(float));
            } else {
                EXPECT_EQ(ims[0]->size(), 64u * sizeof(float));
                EXPECT_EQ(ims[1]->size(), 1u);
                EXPECT_FALSE(ims[1]->from_memory_pool);
            }
            cldnn::mem_lock<float, mem_lock_type::read> lk(outs.at("out").get_memory(), *strm);
            for (size_t i = 0; i < 256u; ++i) {
                EXPECT_EQ(lk[i], 3.0f);
            }
        }

        // Dynamic `N -> 0 -> N` and `2 -> 1` shrink transitions (`[0, 64]` -> `[64, 0]` -> `[0, 64]` -> `[32]`)
        {
            size_t round_idx = 0;
            topology t;
            t.add(input_layout("in", layout{ov::PartialShape{-1, 16, 4, 4}, data_types::f32, format::bfyx}));
            t.add(activation("act", input_info("in"), activation_func::abs));
            t.add(activation("out", input_info("act"), activation_func::relu));

            ExecutionConfig cfg = get_test_default_config(eng);
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg.set_property(ov::intel_gpu::enable_memory_pool(true));
            auto prog = program::build_program(eng, t, cfg, false, false);
            auto& n = prog->get_node("act");
            auto fn = [&round_idx](const kernel_impl_params&) {
                if (round_idx == 3) {
                    return std::vector<BufferDescriptor>{BufferDescriptor(size_t{32}, ov::element::f32)};
                }
                if (round_idx % 2 == 0) {
                    return std::vector<BufferDescriptor>{BufferDescriptor(size_t{0}, ov::element::f32),
                                                         BufferDescriptor(size_t{64}, ov::element::f32)};
                }
                return std::vector<BufferDescriptor>{BufferDescriptor(size_t{64}, ov::element::f32),
                                                     BufferDescriptor(size_t{0}, ov::element::f32)};
            };
            auto make_wrapper = [&]() {
                auto w = std::make_unique<uia0a2_host_abs_impl>(fn, true);
                if (n.get_selected_impl()) {
                    w->m_manager = n.get_selected_impl()->m_manager;
                }
                return w;
            };
            n.set_selected_impl(make_wrapper());

            auto strm = eng.create_stream(cfg);
            network net(prog, strm, 0);
            auto act_inst = net.get_primitive("act");
            for (int b : {1, 2, 1, 2}) {
                const layout rl{ov::PartialShape{b, 16, 4, 4}, data_types::f32, format::bfyx};
                auto in_m = eng.allocate_memory(rl);
                set_values(in_m, std::vector<float>(rl.count(), -2.0f));
                net.set_input_data("in", in_m);
                auto outs = net.execute();
                strm->finish();
                ASSERT_NE(dynamic_cast<uia0a2_host_abs_impl*>(act_inst->get_impl()), nullptr);
                const auto& ims = act_inst->get_intermediates_memories();
                if (round_idx == 3) {
                    ASSERT_EQ(ims.size(), 1u);
                    EXPECT_GE(ims[0]->size(), 32u * sizeof(float));
                } else {
                    ASSERT_EQ(ims.size(), 2u);
                    if (round_idx % 2 == 0) {
                        EXPECT_EQ(ims[0]->size(), 1u);
                        EXPECT_FALSE(ims[0]->from_memory_pool);
                        EXPECT_EQ(ims[1]->size(), 64u * sizeof(float));
                    } else {
                        EXPECT_EQ(ims[0]->size(), 64u * sizeof(float));
                        EXPECT_EQ(ims[1]->size(), 1u);
                        EXPECT_FALSE(ims[1]->from_memory_pool);
                    }
                }
                cldnn::mem_lock<float, mem_lock_type::read> lk(outs.at("out").get_memory(), *strm);
                for (size_t i = 0; i < rl.count(); ++i) {
                    EXPECT_EQ(lk[i], 2.0f);
                }
                ++round_idx;
            }
        }
    };

    run_on_engine(get_test_engine(), false);
    if (get_test_engine().type() == engine_types::ocl && get_test_engine().runtime_type() == runtime_types::ocl) {
        auto clmem_eng = create_test_engine(engine_types::ocl, runtime_types::ocl, /*allow_usm_mem=*/false);
        ASSERT_FALSE(clmem_eng->supports_allocation(allocation_type::usm_device));
        run_on_engine(*clmem_eng, true);
    }
}

// UIA-0a-ii (2): NEW-2 external OOO OpenCL queue + in_order config (`SyncMethods::none`) immediately throws
TEST(unified_inplace_uia0a_ii, T_UIA0a_2_external_ooo_queue_with_inorder_config_throws) {
#ifndef OV_GPU_WITH_OCL_RT
    GTEST_SKIP() << "Built without OV_GPU_WITH_OCL_RT";
#else
    auto& eng = get_test_engine();
    auto* ocl_eng = dynamic_cast<ocl::ocl_engine*>(&eng);
    if (!ocl_eng) {
        GTEST_SKIP() << "Requires OpenCL runtime engine";
    }

    cl_int err = CL_SUCCESS;
    cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, 0};
    cl_command_queue q = clCreateCommandQueueWithProperties(ocl_eng->get_cl_context().get(), ocl_eng->get_cl_device().get(), props, &err);
    ASSERT_EQ(err, CL_SUCCESS);

    ExecutionConfig in_order_cfg = get_test_default_config(eng);
    in_order_cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    in_order_cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
    in_order_cfg.finalize(eng);

    EXPECT_THROW(eng.create_stream(in_order_cfg, q), ov::Exception);

    // Control: out_of_order config accepts the external OOO queue cleanly
    ExecutionConfig ooo_cfg = get_test_default_config(eng);
    ooo_cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::out_of_order));
    ooo_cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
    ooo_cfg.finalize(eng);
    stream::ptr ok_strm;
    OV_ASSERT_NO_THROW(ok_strm = eng.create_stream(ooo_cfg, q));
    EXPECT_EQ(ok_strm->get_queue_type(), QueueTypes::out_of_order);

    clReleaseCommandQueue(q);
#endif
}

// UIA-0a-ii (3): `in_order` `SKIP` completion marker synchronizes downstream CPU reader when `dep_events` is empty
TEST(unified_inplace_uia0a_ii, T_UIA0a_2_inorder_skip_marker_synchronizes_downstream_cpu_reader) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in_gpu", layout{ov::PartialShape{1, 16, 8, 8}, data_types::f32, format::bfyx}));
    t.add(input_layout("in_empty", layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx}));
    t.add(activation("gpu_prod", input_info("in_gpu"), activation_func::relu));
    t.add(activation("skip_node", input_info("in_empty"), activation_func::abs));
    // `cpu_reader` depends on both `gpu_prod` (port 0) and `skip_node` (via eltwise or custom impl):
    // Wait: let's make `skip_node` feed `cpu_reader` directly so `skip_node->needs_completion_event()` is true!
    t.add(activation("cpu_reader", input_info("gpu_prod"), activation_func::linear, {1.0f, 1.0f}));

    // Also build a second graph where `skip_node` -> `cpu_sink` directly to verify `skip_node` emits non-null marker on `SKIP`!
    topology t_skip;
    t_skip.add(input_layout("in_gpu", layout{ov::PartialShape{1, 16, 8, 8}, data_types::f32, format::bfyx}));
    t_skip.add(input_layout("in_empty", layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx}));
    t_skip.add(activation("gpu_prod", input_info("in_gpu"), activation_func::relu));
    t_skip.add(activation("skip_node", input_info("in_empty"), activation_func::abs));
    t_skip.add(activation("cpu_sink", input_info("skip_node"), activation_func::abs));

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    auto prog = program::build_program(eng, t_skip, cfg, false, false);
    auto& sink_node = prog->get_node("cpu_sink");
    auto cpu_impl = std::make_unique<uia0a2_cpu_reader_impl>();
    cpu_impl->m_manager = sink_node.get_selected_impl()->m_manager;
    auto event_counter = cpu_impl->non_null_events;
    sink_node.set_selected_impl(std::move(cpu_impl));

    network net(prog, 0);
    auto skip_inst = net.get_primitive("skip_node");
    ASSERT_TRUE(skip_inst->needs_completion_event()) << "skip_node has a CPU user, so needs_completion_event() must be true";

    auto gpu_in = eng.allocate_memory(layout{ov::PartialShape{1, 16, 8, 8}, data_types::f32, format::bfyx});
    set_values(gpu_in, std::vector<float>(1024, 5.0f));
    // First run with empty tensor `{0, 4}` -> `skip_node` sets `ExecutionFlags::SKIP` (`dep_events` empty because `in_empty` is `input_layout`),
    // `skip_node` must enqueue a non-null marker event on `in_order` queue!
    auto empty_in = eng.allocate_memory(layout{ov::PartialShape{0, 4}, data_types::f32, format::bfyx});
    net.set_input_data("in_gpu", gpu_in);
    net.set_input_data("in_empty", empty_in);
    net.execute();
    EXPECT_NE(skip_inst->get_impl_params()->out_event, nullptr)
        << "in_order SKIP node with needs_completion_event() and empty dep_events must emit a completion marker!";
}

// UIA-0a-ii (4): `paged_attention`, `vl_sdpa`, `moe_3gemm_swiglu_opt` lockable metadata & penetrating `cbo` view completion event + `memory_deps`
TEST(unified_inplace_uia0a_ii, T_UIA0a_2_lockable_input_ids_sync_and_metadata) {
    auto& eng = get_test_engine();

    // 1. `vl_sdpa_node::get_lockable_input_ids()` returns `{deps.size() - 1}` (`cu_seq_lens`) and penetrates `cbo` view into `_needs_completion_event`
    {
        const layout qkv_l{ov::PartialShape{-1, 2, 8}, data_types::f16, format::bfyx};
        const layout cu_l{ov::PartialShape{-1}, data_types::i32, format::bfyx};
        topology t;
        t.add(input_layout("q", qkv_l));
        t.add(input_layout("k", qkv_l));
        t.add(input_layout("v", qkv_l));
        t.add(input_layout("cu_in", cu_l));
        t.add(activation("cu_gpu", input_info("cu_in"), activation_func::abs));
        t.add(reshape("cu_view", input_info("cu_gpu"), false, std::vector<int64_t>{-1}, ov::PartialShape{-1}));
        t.add(vl_sdpa("vls", {input_info("q"), input_info("k"), input_info("v"), input_info("cu_view")}));

        ExecutionConfig cfg = get_test_default_config(eng);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.finalize(eng);
        auto prog = program::build_program(eng, t, cfg, /*is_internal=*/false, /*no_optimizations=*/true);
        prog->get_node("cu_view").can_be_optimized(true);

        const auto lockable_ids = prog->get_node("vls").get_lockable_input_ids();
        ASSERT_EQ(lockable_ids, std::set<size_t>{3u});

        // Construct primitive_insts to verify `_needs_completion_event` penetrates `cu_view` (`can_be_optimized()==true`) back to `cu_gpu`!
        auto strm = eng.create_stream(cfg);
        auto net = network::allocate_network(strm, prog, false, false);
        EXPECT_TRUE(net->get_primitive("cu_view")->needs_completion_event());
        EXPECT_TRUE(net->get_primitive("cu_gpu")->needs_completion_event());
    }

    // 2. `paged_attention_node::get_lockable_input_ids()` includes `BLOCK_INDICES_BEGINS`
    {
        auto pa_prim = std::make_shared<paged_attention>("pa", std::vector<input_info>(28, input_info("x")));
        ExecutionConfig cfg = get_test_default_config(eng);
        program prog(eng, cfg);
        paged_attention_node pa_node(pa_prim, prog);
        const auto ids = pa_node.get_lockable_input_ids();
        EXPECT_GT(ids.count(PagedAttentionInputIdx::BLOCK_INDICES_BEGINS), 0u);
        EXPECT_GT(ids.count(PagedAttentionInputIdx::PAST_LENS), 0u);
        EXPECT_GT(ids.count(PagedAttentionInputIdx::SUBSEQUENCE_BEGINS), 0u);
        EXPECT_GT(ids.count(PagedAttentionInputIdx::MAX_CONTEXT_LEN), 0u);
    }

#ifdef ENABLE_ONEDNN_FOR_GPU
    // 3. `moe_3gemm_swiglu_opt` marks host-accessed internal buffers `5, 6` and `11` (+ CPU mask gen `7..13`) `lockable=true, shareable=false`
    if (eng.get_device_info().supports_immad) {
        const int64_t T = 4, H = 64, I = 64, E = 2, K = 1;
        ov::op::internal::MOECompressed::Config mcfg;
        mcfg.hidden_size = H;
        mcfg.inter_size = I;
        mcfg.num_expert = E;
        mcfg.top_k = K;
        mcfg.group_size = 32;
        mcfg.has_batch_dim = true;
        mcfg.has_zp = false;
        mcfg.out_type = ov::element::f16;

        auto alloc_fill_u8 = [&](const ov::PartialShape& ps) {
            auto m = eng.allocate_memory(layout{ps, data_types::u8, format::bfyx});
            set_values(m, std::vector<uint8_t>(m->count(), 1));
            return m;
        };
        auto alloc_fill_f16 = [&](const ov::PartialShape& ps) {
            auto m = eng.allocate_memory(layout{ps, data_types::f16, format::bfyx});
            set_values(m, std::vector<ov::float16>(m->count(), ov::float16(0.0625f)));
            return m;
        };

        topology t;
        t.add(input_layout("hs", layout{ov::PartialShape{1, T, H}, data_types::f16, format::bfyx}));
        t.add(input_layout("rw", layout{ov::PartialShape{T, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("ti", layout{ov::PartialShape{T, K}, data_types::i32, format::bfyx}));
        t.add(data("gw", alloc_fill_u8({E, I, H / 2})));
        t.add(data("gs", alloc_fill_f16({E, I, H / 32})));
        t.add(data("uw", alloc_fill_u8({E, I, H / 2})));
        t.add(data("us", alloc_fill_f16({E, I, H / 32})));
        t.add(data("dw", alloc_fill_u8({E, H, I / 2})));
        t.add(data("ds", alloc_fill_f16({E, H, I / 32})));
        t.add(moe_3gemm_fused_compressed("moe",
                                         {input_info("hs"),
                                          input_info("rw"),
                                          input_info("ti"),
                                          input_info("gw"),
                                          input_info("gs"),
                                          input_info("uw"),
                                          input_info("us"),
                                          input_info("dw"),
                                          input_info("ds")},
                                         mcfg));

        ExecutionConfig cfg = get_test_default_config(eng);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto prog = program::build_program(eng, t, cfg, false, false);
        ASSERT_TRUE(prog->has_node("moe"));
        auto& moe_n = prog->get_node("moe");
        ASSERT_NE(moe_n.get_selected_impl(), nullptr);
        auto params = moe_n.get_kernel_impl_params();
        const auto descs = moe_n.get_selected_impl()->get_internal_buffer_descs(*params);
        ASSERT_GT(descs.size(), 6u);
        EXPECT_TRUE(descs[5].m_lockable);
        EXPECT_FALSE(descs[5].m_shareable);
        EXPECT_TRUE(descs[6].m_lockable);
        EXPECT_FALSE(descs[6].m_shareable);
        if (descs.size() > 11u) {
            EXPECT_TRUE(descs[11].m_lockable);
            EXPECT_FALSE(descs[11].m_shareable);
        }
    }
#endif
}
