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
