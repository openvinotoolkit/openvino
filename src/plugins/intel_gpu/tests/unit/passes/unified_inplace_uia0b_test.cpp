// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Slice 3 (`UIA-0b`) unit tests (`T-UIA0b-1_guard_uid_and_oooq_diff`):
//   1. `all_users_are_shape_of` fake view does not pollute upstream alias class;
//   2. `is_output()` guards on `gather`, `scatter_update`, `scatter_elements_update`, `scatter_nd_update`, `dynamic_quantize`, `lora`;
//   3. Empty adapter `lora + has_fused_primitives()` WAR check (`copy_from` before `FUSED_OPS` when non-aliased) + `hf_lora` empty states;
//   4. Static `binary_mul_inplace` F19 view rebind recording & construction-time / multi-round execution;
//   5. Monotonic per-`program` `_next_unique_id = 1` (no `uid == 0`, no `propagate_constants` + RRR collision), `load()` `_next_unique_id`
//      reconstruction, and legacy v3 blob containing a `uid == 0` node import + inference (`P3-5`).

#include "test_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "alias_analysis.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/plugin/compiled_model.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/broadcast.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/dynamic_quantize.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/gather.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/lora.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/scatter_elements_update.hpp"
#include "intel_gpu/primitives/scatter_nd_update.hpp"
#include "intel_gpu/primitives/scatter_update.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "intel_gpu/primitives/strided_slice.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "pass_manager.h"
#include "primitive_inst.h"
#include "program_helpers.h"
#include "program_node.h"
#include "program_wrapper.h"

using namespace cldnn;
using namespace ::tests;

namespace {

std::vector<float> read_as_f32(const memory::ptr& mem, stream& strm) {
    std::vector<float> out;
    const size_t cnt = mem->get_layout().count();
    out.reserve(cnt);
    if (mem->get_layout().data_type == data_types::f16) {
        cldnn::mem_lock<ov::float16, mem_lock_type::read> lk(mem, strm);
        for (size_t i = 0; i < cnt; ++i) {
            out.push_back(static_cast<float>(lk[i]));
        }
    } else if (mem->get_layout().data_type == data_types::f32) {
        cldnn::mem_lock<float, mem_lock_type::read> lk(mem, strm);
        for (size_t i = 0; i < cnt; ++i) {
            out.push_back(lk[i]);
        }
    } else if (mem->get_layout().data_type == data_types::i32) {
        cldnn::mem_lock<int32_t, mem_lock_type::read> lk(mem, strm);
        for (size_t i = 0; i < cnt; ++i) {
            out.push_back(static_cast<float>(lk[i]));
        }
    } else if (mem->get_layout().data_type == data_types::i64) {
        cldnn::mem_lock<int64_t, mem_lock_type::read> lk(mem, strm);
        for (size_t i = 0; i < cnt; ++i) {
            out.push_back(static_cast<float>(lk[i]));
        }
    } else {
        OPENVINO_THROW("Unsupported dtype in read_as_f32");
    }
    return out;
}

memory::ptr alloc_f16(engine& eng, const ov::PartialShape& ps, float base, float step = 0.0625f) {
    layout l{ps, data_types::f16, format::bfyx};
    auto m = eng.allocate_memory(l);
    std::vector<ov::float16> vals(l.count());
    for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = ov::float16(base + static_cast<float>((i * 5) % 11) * step);
    }
    set_values(m, vals);
    return m;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0b (1): `all_users_are_shape_of` does not manufacture a fake view edge or pollute upstream `alias_class`
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0b, T_UIA0b_1_all_users_are_shape_of_does_not_pollute_upstream_class) {
    auto& eng = get_test_engine();
    const layout in_l{ov::PartialShape{1, 4, 8, 8}, data_types::f16, format::bfyx};

    topology t;
    t.add(input_layout("in", in_l));
    t.add(activation("X", input_info("in"), activation_func::relu));
    // `E` broadcasts `X` to 2x larger shape `[2, 4, 8, 8]`, and its ONLY user is `S(shape_of)`:
    // `mark_runtime_skippable_nodes` marks `E.can_be_optimized(true)` to skip execution.
    // If `E` were treated as `is_buffer_view_of_input0`, it would join `class(X)` and mark `class(X)` `fb_role_conflict` (member larger than root)!
    t.add(broadcast("E", input_info("X"), ov::Shape{2, 4, 8, 8}, ov::AxisSet{}, ov::op::BroadcastType::NUMPY));
    t.add(shape_of("S", input_info("E"), data_types::i64));
    t.add(activation("Z", input_info("X"), activation_func::abs));
    t.add(reorder("out_Z", input_info("Z"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"out_Z", "S"}));

    auto prog = program::build_program(eng, t, cfg);
    ASSERT_TRUE(prog->has_node("E"));
    ASSERT_TRUE(prog->get_node("E").can_be_optimized()) << "precondition: E must be marked can_be_optimized by all_users_are_shape_of";
    EXPECT_FALSE(program_helpers::is_buffer_view_of_input0(prog->get_node("E"), program_helpers::view_resolution::settled_only));
    EXPECT_FALSE(program_helpers::is_buffer_view_of_input0(prog->get_node("E"), program_helpers::view_resolution::include_post_freeze_candidates));

    ASSERT_NE(prog->get_alias_analysis(), nullptr);
    const auto& aa = *prog->get_alias_analysis();
    const auto* cx = aa.class_of(prog->get_node("X"));
    const auto* ce = aa.class_of(prog->get_node("E"));
    ASSERT_NE(cx, nullptr);
    ASSERT_NE(ce, nullptr);
    EXPECT_NE(cx, ce) << "shape_of-only helper E must not merge into upstream class(X)";
    EXPECT_EQ(cx->fallback & fb_role_conflict, 0u);
    EXPECT_EQ(cx->get_placement(), placement::POOL);

    network net(prog, 0);
    auto in_m = alloc_f16(eng, {1, 4, 8, 8}, -0.25f);
    net.set_input_data("in", in_m);
    auto outs = net.execute();

    ExecutionConfig ref_cfg = get_test_default_config(eng);
    ref_cfg.set_property(ov::intel_gpu::optimize_data(false));
    ref_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ref_cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"out_Z", "S"}));
    network net_ref(eng, t, ref_cfg);
    net_ref.set_input_data("in", in_m);
    auto ref_outs = net_ref.execute();

    EXPECT_EQ(read_as_f32(outs.at("out_Z").get_memory(), net.get_stream()),
              read_as_f32(ref_outs.at("out_Z").get_memory(), net_ref.get_stream()));
    EXPECT_EQ(read_as_f32(outs.at("S").get_memory(), net.get_stream()),
              (std::vector<float>{2.f, 4.f, 8.f, 8.f}));
}

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0b (2): `is_output()` guards on `gather`, `scatter_update`, `scatter_elements_update`, `scatter_nd_update`,
//             `dynamic_quantize`, and `lora` preserve externally bound output memory
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0b, T_UIA0b_1_output_guards_preserve_external_output_memory) {
    auto& eng = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    // 2a. Dynamic `gather` as network output (`dep(0)` is internal `activation`, indices = `[0, 1, 2, 3]` identity)
    {
        topology t;
        t.add(input_layout("in", layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx}));
        t.add(input_layout("idx", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        t.add(activation("prod", input_info("in"), activation_func::relu));
        t.add(gather("g_out", input_info("prod"), input_info("idx"), 0, 4, ov::Shape{}));

        auto prog = program::build_program(eng, t, cfg);
        EXPECT_FALSE(prog->get_node("g_out").can_be_optimized());
        EXPECT_FALSE(prog->get_node("g_out").is_runtime_skippable());

        network net(prog, 0);
        const layout concrete_l{ov::PartialShape{4, 4}, data_types::f32, format::bfyx};
        auto in_m = eng.allocate_memory(concrete_l);
        set_values<float>(in_m, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
        auto idx_m = eng.allocate_memory(layout{ov::PartialShape{4}, data_types::i32, format::bfyx});
        set_values<int32_t>(idx_m, {0, 1, 2, 3});
        auto ext_out = eng.allocate_memory(concrete_l);
        set_values<float>(ext_out, std::vector<float>(16, -999.f));

        net.set_input_data("in", in_m);
        net.set_input_data("idx", idx_m);
        net.set_output_memory("g_out", ext_out);
        auto outs = net.execute();
        (void)outs.at("g_out").get_memory();

        EXPECT_FALSE(net.get_primitive("g_out")->can_be_optimized());
        EXPECT_TRUE(eng.is_the_same_buffer(*net.get_primitive("g_out")->output_memory_ptr(), *ext_out));
        EXPECT_EQ(read_as_f32(ext_out, net.get_stream()),
                  (std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}));
    }

    // 2b. Dynamic `scatter_update`, `scatter_elements_update`, `scatter_nd_update` as network output:
    //     empty indices/updates must NOT re-alias `_outputs[0]` away from `ext_out`, and subsequent non-empty round writes `ext_out`!
    for (int kind = 0; kind < 3; ++kind) {
        topology t;
        t.add(input_layout("in", layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx}));
        t.add(activation("prod", input_info("in"), activation_func::relu));
        if (kind == 0) {
            t.add(input_layout("idx", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
            t.add(input_layout("upd", layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx}));
            t.add(scatter_update("s_out", input_info("prod"), input_info("idx"), input_info("upd"), 0));
        } else if (kind == 1) {
            t.add(input_layout("idx", layout{ov::PartialShape{-1, 4}, data_types::i32, format::bfyx}));
            t.add(input_layout("upd", layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx}));
            t.add(scatter_elements_update("s_out", input_info("prod"), input_info("idx"), input_info("upd"), 0));
        } else {
            t.add(input_layout("idx", layout{ov::PartialShape{-1, 1}, data_types::i32, format::bfyx}));
            t.add(input_layout("upd", layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx}));
            t.add(scatter_nd_update("s_out", input_info("prod"), input_info("idx"), input_info("upd"), 2));
        }

        auto prog = program::build_program(eng, t, cfg);
        EXPECT_FALSE(prog->get_node("s_out").can_be_optimized()) << "kind=" << kind;
        EXPECT_FALSE(prog->get_node("s_out").is_runtime_skippable()) << "kind=" << kind;

        network net(prog, 0);
        const layout concrete_l{ov::PartialShape{2, 4}, data_types::f32, format::bfyx};
        auto in_m = eng.allocate_memory(concrete_l);
        const std::vector<float> expected{2, 4, 6, 8, 10, 12, 14, 16};
        set_values<float>(in_m, expected);
        auto idx_m = eng.allocate_memory(
            layout{kind == 0 ? ov::PartialShape{0} : (kind == 1 ? ov::PartialShape{0, 4} : ov::PartialShape{0, 1}),
                   data_types::i32,
                   format::bfyx});
        auto upd_m = eng.allocate_memory(layout{ov::PartialShape{0, 4}, data_types::f32, format::bfyx});
        auto ext_out = eng.allocate_memory(concrete_l);
        set_values<float>(ext_out, std::vector<float>(8, -777.f));

        net.set_input_data("in", in_m);
        net.set_input_data("idx", idx_m);
        net.set_input_data("upd", upd_m);
        net.set_output_memory("s_out", ext_out);
        auto outs0 = net.execute();
        (void)outs0.at("s_out").get_memory();

        EXPECT_FALSE(net.get_primitive("s_out")->can_be_optimized()) << "kind=" << kind;
        EXPECT_TRUE(eng.is_the_same_buffer(*net.get_primitive("s_out")->output_memory_ptr(), *ext_out)) << "kind=" << kind;
        if (kind == 2) {
            EXPECT_EQ(read_as_f32(ext_out, net.get_stream()), expected) << "kind=" << kind;
        }

        // Round 2: non-empty update writes directly into the preserved external output buffer `ext_out`
        auto idx1_m = eng.allocate_memory(
            layout{kind == 0 ? ov::PartialShape{1} : (kind == 1 ? ov::PartialShape{1, 4} : ov::PartialShape{1, 1}),
                   data_types::i32,
                   format::bfyx});
        if (kind == 1) {
            set_values<int32_t>(idx1_m, {0, 0, 0, 0});
        } else {
            set_values<int32_t>(idx1_m, {0});
        }
        auto upd1_m = eng.allocate_memory(layout{ov::PartialShape{1, 4}, data_types::f32, format::bfyx});
        set_values<float>(upd1_m, {100, 102, 104, 106});
        net.set_input_data("idx", idx1_m);
        net.set_input_data("upd", upd1_m);
        auto outs1 = net.execute();
        (void)outs1.at("s_out").get_memory();
        EXPECT_TRUE(eng.is_the_same_buffer(*net.get_primitive("s_out")->output_memory_ptr(), *ext_out)) << "kind=" << kind;
        EXPECT_EQ(read_as_f32(ext_out, net.get_stream()),
                  (std::vector<float>{100, 102, 104, 106, 10, 12, 14, 16}))
            << "kind=" << kind;
    }

    // 2c. Dynamic `dynamic_quantize` (`f16` output) and dynamic empty `lora` as network output
    {
        ov::op::internal::DynamicQuantize::Attributes dq_attrs;
        dq_attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
        dq_attrs.quantization_dt = data_types::f16;
        dq_attrs.scale_dt = data_types::f16;
        dq_attrs.group_sizes = {1, 32};

        topology t;
        t.add(input_layout("in", layout{ov::PartialShape{-1, 32}, data_types::f16, format::bfyx}));
        t.add(activation("prod", input_info("in"), activation_func::relu));
        t.add(dynamic_quantize("dq_out", input_info("prod"), dq_attrs));

        auto prog = program::build_program(eng, t, cfg);
        EXPECT_FALSE(prog->get_node("dq_out").can_be_optimized());
        EXPECT_FALSE(prog->get_node("dq_out").is_runtime_skippable());

        // Also test empty `lora` directly as network output with externally bound buffer
        topology tl;
        tl.add(input_layout("main_in", layout{ov::PartialShape{-1, 1, 16}, data_types::f16, format::bfyx}));
        tl.add(input_layout("lora_in", layout{ov::PartialShape{-1, 1, 16}, data_types::f16, format::bfyx}));
        tl.add(input_layout("sa", layout{ov::PartialShape{-1, 16}, data_types::f16, format::bfyx}));
        tl.add(input_layout("salpha", layout{ov::PartialShape{1, -1}, data_types::f16, format::bfyx}));
        tl.add(input_layout("sb", layout{ov::PartialShape{16, -1}, data_types::f16, format::bfyx}));
        tl.add(activation("prod", input_info("main_in"), activation_func::relu));
        tl.add(lora("lora_out", {input_info("prod"), input_info("lora_in"), input_info("sa"), input_info("salpha"), input_info("sb")}, false));

        auto lprog = program::build_program(eng, tl, cfg);
        EXPECT_FALSE(lprog->get_node("lora_out").can_be_optimized());
        network lnet(lprog, 0);
        const layout ml{ov::PartialShape{2, 1, 16}, data_types::f16, format::bfyx};
        auto main_m = alloc_f16(eng, {2, 1, 16}, 0.5f);
        auto lora_m = alloc_f16(eng, {2, 1, 16}, 0.25f);
        auto sa_m = eng.allocate_memory(layout{ov::PartialShape{0, 16}, data_types::f16, format::bfyx});
        auto salpha_m = eng.allocate_memory(layout{ov::PartialShape{1, 0}, data_types::f16, format::bfyx});
        auto sb_m = eng.allocate_memory(layout{ov::PartialShape{16, 0}, data_types::f16, format::bfyx});
        auto ext_out = eng.allocate_memory(ml);
        set_values<ov::float16>(ext_out, std::vector<ov::float16>(32, ov::float16(-100.f)));

        lnet.set_input_data("main_in", main_m);
        lnet.set_input_data("lora_in", lora_m);
        lnet.set_input_data("sa", sa_m);
        lnet.set_input_data("salpha", salpha_m);
        lnet.set_input_data("sb", sb_m);
        lnet.set_output_memory("lora_out", ext_out);
        auto louts = lnet.execute();
        (void)louts.at("lora_out").get_memory();

        EXPECT_TRUE(eng.is_the_same_buffer(*lnet.get_primitive("lora_out")->output_memory_ptr(), *ext_out));
        EXPECT_EQ(read_as_f32(ext_out, lnet.get_stream()), read_as_f32(main_m, lnet.get_stream()));
    }
}

// Pre-existing kernel_selector defect characterized per Handoff §2.5 (do not fix in UIA-0b):
// Even on unmodified HEAD (`ff49118821`), when `scatter_update` or `scatter_elements_update` is non-skippable
// (e.g. `input_layout -> scatter_update(output)`), `KernelData::SkipKernelExecution` returns true for ALL sub-kernels
// (including kernel 0, the `input0 -> output` copy stage) whenever `indices` has `LogicalSize() == 0`.
TEST(unified_inplace_uia0b, DISABLED_scatter_update_empty_indices_non_skippable_skips_copy_kernel) {
    auto& eng = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx}));
    t.add(input_layout("idx", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
    t.add(input_layout("upd", layout{ov::PartialShape{-1, 4}, data_types::f32, format::bfyx}));
    t.add(scatter_update("s_out", input_info("in"), input_info("idx"), input_info("upd"), 0));

    network net(eng, t, cfg);
    auto in_m = eng.allocate_memory(layout{ov::PartialShape{2, 4}, data_types::f32, format::bfyx});
    const std::vector<float> expected{2, 4, 6, 8, 10, 12, 14, 16};
    set_values<float>(in_m, expected);
    net.set_input_data("in", in_m);
    net.set_input_data("idx", eng.allocate_memory(layout{ov::PartialShape{0}, data_types::i32, format::bfyx}));
    net.set_input_data("upd", eng.allocate_memory(layout{ov::PartialShape{0, 4}, data_types::f32, format::bfyx}));
    auto outs = net.execute();
    EXPECT_EQ(read_as_f32(outs.at("s_out").get_memory(), net.get_stream()), expected);
}

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0b (3): Empty adapter `lora + has_fused_primitives()` WAR check (`copy_from` before `FUSED_OPS`) + `hf_lora`
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0b, T_UIA0b_1_empty_lora_with_fused_ops_war_and_hf_lora) {
    auto& eng = get_test_engine();

    // 3a. Single LoRA + fused op when `dep(0)` (`X`) is a single-user view (`reshape`) of `O`, and `O` has a late reader `R`:
    //     `prepare_primitive_fusing` fuses `L_act` into `L` (`X.users == 1`), while `UIA-0b` walks `X -> O` and sees `O` has 2 users,
    //     so `L` must NOT overwrite `X`/`O`; it must `copy_from(X)` into its own buffer and then run `FUSED_OPS`!
    for (QueueTypes qt : {QueueTypes::in_order, QueueTypes::out_of_order}) {
        const int64_t K = 16;
        topology t;
        t.add(input_layout("main_in", layout{ov::PartialShape{-1, 1, 1, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("lora_in", layout{ov::PartialShape{-1, 1, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("sa", layout{ov::PartialShape{-1, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("salpha", layout{ov::PartialShape{1, -1}, data_types::f16, format::bfyx}));
        t.add(input_layout("sb", layout{ov::PartialShape{K, -1}, data_types::f16, format::bfyx}));
        t.add(activation("O", input_info("main_in"), activation_func::abs));
        t.add(reshape("X", input_info("O"), false, std::vector<int64_t>{-1, 1, K}, ov::PartialShape{-1, 1, K}));
        t.add(lora("L", {input_info("X"), input_info("lora_in"), input_info("sa"), input_info("salpha"), input_info("sb")}, false));
        // `L_act` fuses into `L` (`X.users == 1` -> `has_fused_primitives() == true`, transforms output by `x -> 2*x + 3`)
        t.add(activation("L_act", input_info("L"), activation_func::linear, {2.0f, 3.0f}));
        t.add(reshape("O_3d", input_info("O"), false, std::vector<int64_t>{-1, 1, K}, ov::PartialShape{-1, 1, K}));
        // `R` reads `L_act` and `O_3d`, so `O`'s buffer is live across `L` (`O.users == 2`)!
        t.add(eltwise("R", {input_info("L_act"), input_info("O_3d")}, eltwise_mode::sum));
        t.add(reorder("out_R", input_info("R"), format::bfyx, data_types::f32));

        ExecutionConfig cfg = get_test_default_config(eng);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::queue_type(qt));
        if (qt == QueueTypes::out_of_order) {
            cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
        }

        auto prog = program::build_program(eng, t, cfg);
        ASSERT_TRUE(prog->has_node("L"));
        ASSERT_TRUE(prog->get_node("L").has_fused_primitives()) << "precondition: L_act must fuse into L";
        ASSERT_EQ(prog->get_config().get_queue_type(), qt);

        network net(prog, 0);
        auto main_m = alloc_f16(eng, {2, 1, 1, K}, 1.0f, 0.25f);
        auto lora_m = alloc_f16(eng, {2, 1, K}, 0.5f, 0.125f);
        auto sa_empty = eng.allocate_memory(layout{ov::PartialShape{0, K}, data_types::f16, format::bfyx});
        auto salpha_empty = eng.allocate_memory(layout{ov::PartialShape{1, 0}, data_types::f16, format::bfyx});
        auto sb_empty = eng.allocate_memory(layout{ov::PartialShape{K, 0}, data_types::f16, format::bfyx});

        net.set_input_data("main_in", main_m);
        net.set_input_data("lora_in", lora_m);
        net.set_input_data("sa", sa_empty);
        net.set_input_data("salpha", salpha_empty);
        net.set_input_data("sb", sb_empty);
        auto outs = net.execute();
        const auto got = read_as_f32(outs.at("out_R").get_memory(), net.get_stream());

        auto o_inst = net.get_primitive("O");
        auto l_inst = net.get_primitive("L");
        EXPECT_FALSE(eng.is_the_same_buffer(*l_inst->output_memory_ptr(), *o_inst->output_memory_ptr()))
            << "L+fused_ops must NOT overwrite O when O has a late reader";

        const auto in_vals = read_as_f32(main_m, net.get_stream());
        ASSERT_EQ(got.size(), in_vals.size());
        for (size_t i = 0; i < got.size(); ++i) {
            const float x = std::abs(in_vals[i]);
            const float expected = (2.0f * x + 3.0f) + x;
            EXPECT_NEAR(got[i], expected, 2e-2f) << "idx=" << i << " qt=" << static_cast<int>(qt);
        }
    }

    // 3b. Single LoRA + fused op when `X` has NO other reader on `in_order` (safe to alias `X`), followed by non-empty round!
    {
        const int64_t K = 16, rank = 16;
        topology t;
        t.add(input_layout("main_in", layout{ov::PartialShape{-1, 1, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("lora_in", layout{ov::PartialShape{-1, 1, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("sa", layout{ov::PartialShape{-1, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("salpha", layout{ov::PartialShape{1, -1}, data_types::f16, format::bfyx}));
        t.add(input_layout("sb", layout{ov::PartialShape{K, -1}, data_types::f16, format::bfyx}));
        t.add(activation("X", input_info("main_in"), activation_func::abs));
        t.add(lora("L", {input_info("X"), input_info("lora_in"), input_info("sa"), input_info("salpha"), input_info("sb")}, false));
        t.add(activation("L_act", input_info("L"), activation_func::linear, {2.0f, 1.0f}));
        t.add(activation("Z", input_info("L_act"), activation_func::relu));
        t.add(reorder("out_Z", input_info("Z"), format::bfyx, data_types::f32));

        ExecutionConfig cfg = get_test_default_config(eng);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        auto prog = program::build_program(eng, t, cfg);
        ASSERT_TRUE(prog->get_node("L").has_fused_primitives());

        network net(prog, 0);
        auto main_m = alloc_f16(eng, {2, 1, K}, 1.0f, 0.25f);
        auto lora_m = alloc_f16(eng, {2, 1, K}, 0.5f, 0.125f);

        // Round 0: empty adapter -> safe in-place alias onto X
        net.set_input_data("main_in", main_m);
        net.set_input_data("lora_in", lora_m);
        net.set_input_data("sa", eng.allocate_memory(layout{ov::PartialShape{0, K}, data_types::f16, format::bfyx}));
        net.set_input_data("salpha", eng.allocate_memory(layout{ov::PartialShape{1, 0}, data_types::f16, format::bfyx}));
        net.set_input_data("sb", eng.allocate_memory(layout{ov::PartialShape{K, 0}, data_types::f16, format::bfyx}));
        auto outs0 = net.execute();
        EXPECT_TRUE(eng.is_the_same_buffer(*net.get_primitive("L")->output_memory_ptr(), *net.get_primitive("X")->output_memory_ptr()));
        const auto in_vals = read_as_f32(main_m, net.get_stream());
        const auto got0 = read_as_f32(outs0.at("out_Z").get_memory(), net.get_stream());
        for (size_t i = 0; i < got0.size(); ++i) {
            EXPECT_NEAR(got0[i], 2.0f * std::abs(in_vals[i]) + 1.0f, 2e-2f);
        }

        // Round 1: non-empty adapter (`rank = 16`, `alpha = 0` so numerical output is still `2 * |main_in| + 1`, while detaching from X!)
        auto sa_full = alloc_f16(eng, {rank, K}, 0.125f, 0.0f);
        auto salpha_zero = alloc_f16(eng, {1, rank}, 0.0f, 0.0f);
        auto sb_full = alloc_f16(eng, {K, rank}, 0.125f, 0.0f);
        net.set_input_data("sa", sa_full);
        net.set_input_data("salpha", salpha_zero);
        net.set_input_data("sb", sb_full);
        auto outs1 = net.execute();
        EXPECT_FALSE(eng.is_the_same_buffer(*net.get_primitive("L")->output_memory_ptr(), *net.get_primitive("X")->output_memory_ptr()));
        const auto got1 = read_as_f32(outs1.at("out_Z").get_memory(), net.get_stream());
        for (size_t i = 0; i < got1.size(); ++i) {
            EXPECT_NEAR(got1[i], 2.0f * std::abs(in_vals[i]) + 1.0f, 2e-2f);
        }
    }

    // 3c. Horizontal-fused `hf_lora` (`lora_count == 2`, 8 inputs): `prepare_primitive_fusing` does not fuse post-ops into
    //     `lora_count > 1`, so verify `hf_lora` empty-state passthrough (`is_empty_lora_states` checks all `lora_count` adapters)
    //     both as internal skippable view and as network output (`copy_from` into `ext_out`)!
    {
        const int64_t K = 16, N2 = 32;
        topology t;
        t.add(input_layout("main_in", layout{ov::PartialShape{-1, 1, N2}, data_types::f16, format::bfyx}));
        t.add(input_layout("lora_in", layout{ov::PartialShape{-1, 1, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("sa0", layout{ov::PartialShape{-1, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("salpha0", layout{ov::PartialShape{1, -1}, data_types::f16, format::bfyx}));
        t.add(input_layout("sb0", layout{ov::PartialShape{K, -1}, data_types::f16, format::bfyx}));
        t.add(input_layout("sa1", layout{ov::PartialShape{-1, K}, data_types::f16, format::bfyx}));
        t.add(input_layout("salpha1", layout{ov::PartialShape{1, -1}, data_types::f16, format::bfyx}));
        t.add(input_layout("sb1", layout{ov::PartialShape{K, -1}, data_types::f16, format::bfyx}));
        t.add(activation("X", input_info("main_in"), activation_func::abs));
        t.add(lora("HFL",
                   {input_info("X"),
                    input_info("lora_in"),
                    input_info("sa0"),
                    input_info("salpha0"),
                    input_info("sb0"),
                    input_info("sa1"),
                    input_info("salpha1"),
                    input_info("sb1")},
                   false));
        t.add(activation("HFL_act", input_info("HFL"), activation_func::linear, {3.0f, -1.0f}));
        t.add(eltwise("R", {input_info("HFL_act"), input_info("X")}, eltwise_mode::sum));
        t.add(reorder("out_R", input_info("R"), format::bfyx, data_types::f32));

        ExecutionConfig cfg = get_test_default_config(eng);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto prog = program::build_program(eng, t, cfg);
        ASSERT_TRUE(prog->has_node("HFL"));

        network net(prog, 0);
        auto main_m = alloc_f16(eng, {2, 1, N2}, 0.75f, 0.125f);
        auto lora_m = alloc_f16(eng, {2, 1, K}, 0.25f, 0.125f);
        auto sa_e = eng.allocate_memory(layout{ov::PartialShape{0, K}, data_types::f16, format::bfyx});
        auto salpha_e = eng.allocate_memory(layout{ov::PartialShape{1, 0}, data_types::f16, format::bfyx});
        auto sb_e = eng.allocate_memory(layout{ov::PartialShape{K, 0}, data_types::f16, format::bfyx});

        net.set_input_data("main_in", main_m);
        net.set_input_data("lora_in", lora_m);
        net.set_input_data("sa0", sa_e);
        net.set_input_data("salpha0", salpha_e);
        net.set_input_data("sb0", sb_e);
        net.set_input_data("sa1", sa_e);
        net.set_input_data("salpha1", salpha_e);
        net.set_input_data("sb1", sb_e);
        auto outs = net.execute();
        const auto got = read_as_f32(outs.at("out_R").get_memory(), net.get_stream());

        EXPECT_TRUE(net.get_primitive("HFL")->can_be_optimized());
        EXPECT_TRUE(eng.is_the_same_buffer(*net.get_primitive("HFL")->output_memory_ptr(), *net.get_primitive("X")->output_memory_ptr()));
        const auto in_vals = read_as_f32(main_m, net.get_stream());
        ASSERT_EQ(got.size(), in_vals.size());
        for (size_t i = 0; i < got.size(); ++i) {
            const float x = std::abs(in_vals[i]);
            EXPECT_NEAR(got[i], (3.0f * x - 1.0f) + x, 2e-2f);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0b (4): Static `binary_mul_inplace` records F19 `_reused_eltw_dep_idx` and rebinds cleanly + multi-round `set_input_data`
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0b, T_UIA0b_1_static_mul_inplace_f19_rebind_and_input_swap) {
#ifndef ENABLE_ONEDNN_FOR_GPU
    GTEST_SKIP() << "Built without ENABLE_ONEDNN_FOR_GPU";
#else
    auto& eng = get_test_engine();
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN binary_mul_inplace requires supports_immad";
    }

    const ov::PartialShape shape{32, 16};
    auto make_w = [&](int seed) {
        auto m = eng.allocate_memory(layout{ov::PartialShape{16, 16}, data_types::f16, format::bfyx});
        std::vector<ov::float16> v(256);
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = ov::float16(static_cast<float>((i * (3 + seed)) % 7) * 0.03125f - 0.0625f);
        }
        set_values(m, v);
        return m;
    };

    // Genuine F19 view-chain cascade:
    //   O (ocl FC) -> V (static no-op strided_slice view: allocates temp buffer in ctor, re-aliases to O in PO loop)
    //              -> W1 (static oneDNN sum writer, dep = V)
    //              -> W2 (static oneDNN binary_mul_inplace writer, dep = W1)
    // Without UIA-0b recording _reused_eltw_dep_idx on static prod writers, W2 keeps V's temporary ctor buffer after W1 rebinds to O!
    topology t;
    t.add(input_layout("in_o", layout{shape, data_types::f16, format::bfyx}));
    t.add(input_layout("in_w1", layout{shape, data_types::f16, format::bfyx}));
    t.add(input_layout("in_w2", layout{ov::PartialShape{1, 32, 16}, data_types::f16, format::bfyx}));
    t.add(reshape("rs_w2", input_info("in_w2"), false, std::vector<int64_t>{32, 16}, shape));
    t.add(data("wO", make_w(1)));
    t.add(fully_connected("O", input_info("in_o"), "wO"));
    auto ss_begin_m = eng.allocate_memory(layout{ov::PartialShape{2}, data_types::i64, format::bfyx});
    auto ss_end_m = eng.allocate_memory(layout{ov::PartialShape{2}, data_types::i64, format::bfyx});
    auto ss_stride_m = eng.allocate_memory(layout{ov::PartialShape{2}, data_types::i64, format::bfyx});
    set_values<int64_t>(ss_begin_m, {0, 0});
    set_values<int64_t>(ss_end_m, {32, 16});
    set_values<int64_t>(ss_stride_m, {1, 1});
    t.add(data("ss_begin", ss_begin_m));
    t.add(data("ss_end", ss_end_m));
    t.add(data("ss_stride", ss_stride_m));
    t.add(strided_slice("V",
                        input_info("O"),
                        input_info("ss_begin"),
                        input_info("ss_end"),
                        input_info("ss_stride"),
                        {1, 1},
                        {1, 1},
                        {},
                        {},
                        {},
                        {32, 16}));
    t.add(data("wW1", make_w(2)));
    t.add(fully_connected("W1", input_info("in_w1"), "wW1"));
    t.add(eltwise("S1", {input_info("W1"), input_info("V")}, eltwise_mode::sum));
    t.add(data("wW2", make_w(3)));
    t.add(fully_connected("W2", input_info("rs_w2"), "wW2"));
    t.add(eltwise("P2", {input_info("W2"), input_info("S1")}, eltwise_mode::prod));
    t.add(data("wZ", make_w(4)));
    t.add(fully_connected("Z", input_info("P2"), "wZ"));
    t.add(reorder("out_Z", input_info("Z"), format::bfyx, data_types::f32));

    ov::intel_gpu::ImplForcingMap forced{
        {"O", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl}},
        {"W1", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::onednn}},
        {"W2", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::onednn}},
        {"Z", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl}},
    };

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::force_implementations(forced));

    auto prog = program::build_program(eng, t, cfg);
    ASSERT_TRUE(prog->get_node("V").can_be_optimized()) << "precondition: V must be a static no-op strided_slice view";
    ASSERT_NE(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(prog->get_node("W1")), -1)
        << "precondition: W1 must take static sum inplace";
    ASSERT_NE(onednn_eltwise_fusing_helpers::get_reused_eltwmem_idx(prog->get_node("W2")), -1)
        << "precondition: W2 must take static binary_mul_inplace";

    network net(prog, 0);
    auto o_inst = net.get_primitive("O");
    auto v_inst = net.get_primitive("V");
    auto w1_inst = net.get_primitive("W1");
    auto w2_inst = net.get_primitive("W2");
    EXPECT_GE(w1_inst->get_reused_eltw_dep_idx(), 0);
    EXPECT_GE(w2_inst->get_reused_eltw_dep_idx(), 0)
        << "UIA-0b F19 fix must record _reused_eltw_dep_idx for static binary_mul_inplace writers too!";
    EXPECT_TRUE(eng.is_the_same_buffer(*v_inst->output_memory_ptr(), *o_inst->output_memory_ptr()));
    EXPECT_TRUE(eng.is_the_same_buffer(*w1_inst->output_memory_ptr(), *o_inst->output_memory_ptr()));
    EXPECT_TRUE(eng.is_the_same_buffer(*w2_inst->output_memory_ptr(), *o_inst->output_memory_ptr()))
        << "W2 dst must be rebound to O's buffer after V->W1->W2 F19 cascade!";

    ExecutionConfig ref_cfg = get_test_default_config(eng);
    ref_cfg.set_property(ov::intel_gpu::optimize_data(false));
    ref_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net_ref(eng, t, ref_cfg);

    // Run two rounds swapping `set_input_data` buffers on all inputs
    for (int r = 0; r < 2; ++r) {
        auto m_o = alloc_f16(eng, shape, 0.25f * (r + 1));
        auto m_w1 = alloc_f16(eng, shape, -0.125f * (r + 1));
        auto m_w2 = alloc_f16(eng, {1, 32, 16}, 0.5f * (r + 1));
        net.set_input_data("in_o", m_o);
        net.set_input_data("in_w1", m_w1);
        net.set_input_data("in_w2", m_w2);
        auto got = read_as_f32(net.execute().at("out_Z").get_memory(), net.get_stream());

        net_ref.set_input_data("in_o", m_o);
        net_ref.set_input_data("in_w1", m_w1);
        net_ref.set_input_data("in_w2", m_w2);
        auto ref = read_as_f32(net_ref.execute().at("out_Z").get_memory(), net_ref.get_stream());

        ASSERT_EQ(got.size(), ref.size());
        for (size_t i = 0; i < got.size(); ++i) {
            EXPECT_NEAR(got[i], ref[i], 0.02f + 0.01f * std::fabs(ref[i])) << "round=" << r << " idx=" << i;
        }
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// UIA-0b (5): Monotonic `program::_next_unique_id = 1`, zero UID collisions across `propagate_constants` + RRR +
//             `post_optimize_weights`, `program::load()` `_next_unique_id` reconstruction, and v3 `uid == 0` blob import (`P3-5`)
// ---------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia0b, T_UIA0b_1_monotonic_uid_and_v3_uid0_blob_import) {
    auto& eng = get_test_engine();

    // 5a. Topology exercising `post_optimize_weights` + `propagate_constants` (builds an internal `program` mid-compilation!)
    //     + `remove_redundant_reorders(false, true, true)`:
    const layout in_l{ov::PartialShape{1, 16, 8, 8}, data_types::f16, format::bfyx};
    auto w_mem = alloc_f16(eng, {16, 16, 1, 1}, 0.0625f, 0.03125f);
    auto c1_mem = alloc_f16(eng, {1, 16, 1, 1}, 0.5f, 0.0f);
    auto c2_mem = alloc_f16(eng, {1, 16, 1, 1}, 0.25f, 0.0f);

    topology t;
    t.add(input_layout("in", in_l));
    t.add(data("w", w_mem));
    t.add(data("c1", c1_mem));
    t.add(data("c2", c2_mem));
    // Constant subgraph `c1 + c2 -> c_sum` triggers `propagate_constants` inner `program` construction!
    t.add(eltwise("c_sum", {input_info("c1"), input_info("c2")}, eltwise_mode::sum));
    t.add(convolution("conv", input_info("in"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    t.add(eltwise("add", {input_info("conv"), input_info("c_sum")}, eltwise_mode::sum));
    t.add(reorder("out", input_info("add"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    EXPECT_GE(ov::intel_gpu::CompiledModel::runtime_requirements_version, 3u)
        << "UIA-0b keeps runtime_requirements_version >= 3 without requiring a separate bump";

    auto prog = program::build_program(eng, t, cfg);
    std::set<size_t> seen_uids;
    size_t max_uid = 0;
    for (auto* n : prog->get_processing_order()) {
        EXPECT_GT(n->get_unique_id(), 0u) << "Node " << n->id() << " kept unallocated uid == 0!";
        EXPECT_TRUE(seen_uids.insert(n->get_unique_id()).second)
            << "Duplicate uid " << n->get_unique_id() << " on node " << n->id();
        max_uid = std::max(max_uid, n->get_unique_id());
    }
    ASSERT_NE(prog->get_alias_analysis(), nullptr);
    EXPECT_EQ(prog->get_alias_analysis()->duplicate_uid_count(), 0u);
    EXPECT_EQ(prog->get_alias_analysis()->ambiguous_uid_count(), 0u);

    // Verify `program::load()` reconstructs `_next_unique_id = max_uid + 1` without changing binary format:
    auto strm = eng.create_stream(cfg);
    cldnn::membuf mem_buf;
    {
        std::ostream out_mem(&mem_buf);
        cldnn::BinaryOutputBuffer ob(out_mem);
        ob.set_stream(strm.get());
        prog->save(ob);
    }
    auto loaded_prog = std::make_shared<cldnn::program>(eng, cfg);
    {
        std::istream in_mem(&mem_buf);
        cldnn::BinaryInputBuffer ib(in_mem, eng);
        loaded_prog->load(ib);
    }
    EXPECT_EQ(loaded_prog->allocate_unique_id(), static_cast<uint32_t>(max_uid + 1));

    // 5b. P3-5: Legacy v3 blob containing a `uid == 0` node must remain importable and produce identical inference output!
    auto legacy_prog = program::build_program(eng, t, cfg, false, true);
    program_wrapper::pre_optimize_graph(*legacy_prog, false);
    program_wrapper::run_graph_compilation(*legacy_prog);
    program_wrapper::post_optimize_graph(*legacy_prog, false);
    program_node* first_node = *legacy_prog->get_processing_order().begin();
    first_node->set_unique_id(0);
    program_wrapper::prepare_memory_dependencies(*legacy_prog);
    program_wrapper::apply_opt_pass<build_implementations>(*legacy_prog);
    program_wrapper::transfer_memory_to_device(*legacy_prog);
    ASSERT_EQ(first_node->get_unique_id(), 0u);

    cldnn::membuf legacy_buf;
    {
        std::ostream out_mem(&legacy_buf);
        cldnn::BinaryOutputBuffer ob(out_mem);
        ob.set_stream(strm.get());
        legacy_prog->save(ob);
    }
    auto imported_v3 = std::make_shared<cldnn::program>(eng, cfg);
    {
        std::istream in_mem(&legacy_buf);
        cldnn::BinaryInputBuffer ib(in_mem, eng);
        OV_ASSERT_NO_THROW(imported_v3->load(ib));
    }
    EXPECT_EQ(imported_v3->get_node(first_node->id()).get_unique_id(), 0u)
        << "P3-5: program::load() must NOT rewrite uid == 0 nodes from legacy v3 blobs!";

    network net_fresh(prog, 0);
    network net_imported(imported_v3, 0);
    auto in_m = alloc_f16(eng, {1, 16, 8, 8}, 0.125f);
    net_fresh.set_input_data("in", in_m);
    net_imported.set_input_data("in", in_m);
    EXPECT_EQ(read_as_f32(net_fresh.execute().at("out").get_memory(), net_fresh.get_stream()),
              read_as_f32(net_imported.execute().at("out").get_memory(), net_imported.get_stream()));
}
