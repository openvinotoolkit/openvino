// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// primitive_onednn_base::load used the index of the compiled post-op slot to look up fused_desc, but the fused descriptor list can keep
// `optimized` entries that occupy no compiled slot. A binary post-op after such an entry was rebuilt from the wrong entry.

#include "test_utils.h"

#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "program_node.h"

using namespace cldnn;
using namespace ::tests;

#ifdef ENABLE_ONEDNN_FOR_GPU
namespace {
std::vector<float> read_f32_mem(const memory::ptr& mem) {
    cldnn::mem_lock<float, mem_lock_type::read> lock(mem, get_test_stream());
    return std::vector<float>(lock.begin(), lock.begin() + mem->get_layout().count());
}
}  // namespace
#endif  // ENABLE_ONEDNN_FOR_GPU

// ---------------------------------------------------------------------------------------------------------------------
TEST(onednn_post_ops_cache_load, zero_slot_optimized_entries_do_not_shift_binary_slots) {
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

    // Make the descriptor list look like one that kept an `optimized` entry that occupies no compiled slot:
    //   - `optimized_eltwise_linear` occupies 1 compiled post-op slot (idx = 0) and must not be skipped;
    //   - `optimized` occupies 0 compiled slots and must be skipped, so that `binary_sub` (compiled idx = 1) is rebuilt from fused_desc[2] and not from fused_desc[1] (the `optimized` entry, mem_dep = 0xff).
    fused_onednn[0].op_type = onednn_post_op_type::optimized_eltwise_linear;
    fused_primitive_desc_onednn zero_slot_opt = fused_onednn[0];
    zero_slot_opt.op_type = onednn_post_op_type::optimized;
    zero_slot_opt.mem_dep = 0xff;
    fused_onednn.insert(fused_onednn.begin() + 1, zero_slot_opt);
    ASSERT_EQ(fused_onednn.size(), 3u);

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
    EXPECT_EQ(loaded_out, orig_out) << "loaded oneDNN primitive produced mismatched output or crashed!";
#endif
}
