// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Slice 4 (`UIA-2a`) unit tests (`T-UIA2a-1_contract_veto_and_ctrl_flow`):
//   1. C1 `_exec_mode` shim truth table (4 setters x 3 modes) & `primitive_inst.cpp:3141` initial cbo lock;
//   2. C2 guarded write points (`convolution_onednn` permute `propose_view`, `:56` cascade concat `revoke_concat_inplace`
//      with `keep_preds_off_pool` on both static and dynamic concat V1 / K-2a-1 / N-15, raw `concat.can_be_optimized(false)` Debug assert);
//   3. `reshape` without fake `rs` (non-inplace `run_kernel`, static inplace `MUST_VIEW` without `rj_dynamic`, dynamic `conditional_skip` zero churn);
//   4. `Concat slot x mul_inplace / sum` intercepted at `inplace_proposal_guard` (`I-U1`);
//   5. `dyn_mul` late reader veto, `read_value` late-reader vs `assign` veto, `assign` `variable_id` keep-alive, `selective_ssm` empty-seq spec;
//   6. `input_write_effect` 3-way: `kv_scatter_in0` `Unknown` + `kv_scatter_unknown == 1` + `DISABLED_kv_cache_scatter_update_late_reader_of_past`,
//      `paged_cache_update` (`pa_kv_reorder -> paged_attention`) 0 extra PO restrictions, `aux_mutable_data_out` legal RAW vs unreachable late assert;
//   7. Multi-port view bounds (`nms_gather` 0..2, `moe_mask_gen_reshape` 0..3, `dynamic_quantize` port 0 only);
//   8. `Condition` & `Loop` unidirectional `borrow_sources` + Reverse-PO closure (`wr_ctrl_flow_reader` sum downgrade, dual-branch `X1`/`X2` in
//      `V_inelig` & `I-U1`, `OUTPUT_DOMAIN` propagation, `Loop` 0-trip, dynamic `Condition`/`Loop` `N1`);
//   9. `P1-12` S1 per-program fault injection (Debug rethrow + `force_release_fallback`, Release `inplace_analysis_exception_count == 1`, parallel isolation);
//  10. Blob v3 rejected by v4 (`runtime_requirements_version == 4`) and v4 roundtrip deterministic `_exec_axis` + `_storage_graph` rebuild.

#include "test_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "alias_analysis.h"
#include "alias_validation.h"
#include "class_lifetime.h"
#include "exec_axis.h"
#include "inplace_contract.h"
#include "inplace_proposal_guard.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/graph/serialization/binary_buffer.hpp"
#include "intel_gpu/plugin/compiled_model.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/assign.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/condition.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/crop.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/dynamic_quantize.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/kv_cache.hpp"
#include "intel_gpu/primitives/loop.hpp"
#include "intel_gpu/primitives/moe_mask_gen.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/primitives/non_max_suppression.hpp"
#include "intel_gpu/primitives/pa_kv_reorder.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/primitives/permute.hpp"
#include "intel_gpu/primitives/pooling.hpp"
#include "intel_gpu/primitives/read_value.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/selective_ssm.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "intel_gpu/primitives/strided_slice.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"
#include "pass_manager.h"
#include "primitive_inst.h"
#include "program_helpers.h"
#include "program_node.h"
#include "program_wrapper.h"

using namespace cldnn;
using namespace ::tests;

namespace {

std::vector<float> read_f32_values(const memory::ptr& mem, stream& strm) {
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
    } else {
        OPENVINO_THROW("Unsupported dtype in read_f32_values");
    }
    return out;
}

memory::ptr make_f32_mem(engine& eng, const layout& l, float start = 1.0f, float step = 0.125f) {
    auto m = eng.allocate_memory(l);
    {
        cldnn::mem_lock<float, mem_lock_type::write> lk(m, get_test_stream());
        for (size_t i = 0; i < l.count(); ++i) {
            lk[i] = start + static_cast<float>((i % 13)) * step;
        }
    }
    get_test_stream().finish();
    return m;
}

memory::ptr make_f16_mem(engine& eng, const layout& l, float start = 0.5f, float step = 0.0625f) {
    auto m = eng.allocate_memory(l);
    {
        cldnn::mem_lock<ov::float16, mem_lock_type::write> lk(m, get_test_stream());
        for (size_t i = 0; i < l.count(); ++i) {
            lk[i] = ov::float16(start + static_cast<float>((i % 11)) * step);
        }
    }
    get_test_stream().finish();
    return m;
}

}  // namespace

// ==============================================================================================================================
// 1. C1: Setter/getter truth table across all 3 exec_modes + primitive_inst.cpp:3141 initial cbo lock
// ==============================================================================================================================
TEST(unified_inplace_uia2a, T_UIA2a_1_c1_exec_mode_shim_truth_table_and_inst_init) {
    auto& engine = get_test_engine();
    const layout in_l{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx};

    topology topo;
    topo.add(input_layout("in", in_l));
    topo.add(activation("act", input_info("in"), activation_func::relu));
    topo.add(reshape("r_static", input_info("act"), tensor(1, 2, 2, 4)));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topo, cfg, false, true);
    auto& n = prog->get_node("act");

    auto check_getters = [&](exec_mode expected_mode, bool expected_cbo, bool expected_rs) {
        EXPECT_EQ(n.get_exec_mode(), expected_mode);
        EXPECT_EQ(n.can_be_optimized(), expected_cbo);
        EXPECT_EQ(n.is_runtime_skippable(), expected_rs);
    };

    // Row 1: can_be_optimized(true)
    n.set_exec_mode(exec_mode::run_kernel);
    n.can_be_optimized(true);
    check_getters(exec_mode::noop_skip, true, false);

    n.set_exec_mode(exec_mode::noop_skip);
    n.can_be_optimized(true);
    check_getters(exec_mode::noop_skip, true, false);

    n.set_exec_mode(exec_mode::conditional_skip);
    n.can_be_optimized(true);
    check_getters(exec_mode::conditional_skip, true, true);  // preserves rs!

    // Row 2: can_be_optimized(false) (resets port_binding_spec to own_storage unless already run_kernel, where it is a no-op)
    port_binding_spec dummy_spec;
    dummy_spec.certainty = binding_certainty::must_alias;
    dummy_spec.relation = alias_relation::view;
    dummy_spec.anchor = provider_anchor::input_dep;
    dummy_spec.edge_idx = 0;

    for (auto start_mode : {exec_mode::run_kernel, exec_mode::noop_skip, exec_mode::conditional_skip}) {
        n.set_exec_mode(start_mode);
        n.set_port_binding(0, dummy_spec);
        n.can_be_optimized(false);
        check_getters(exec_mode::run_kernel, false, false);
        if (start_mode == exec_mode::run_kernel) {
            // §3.2 table: can_be_optimized(false) is a no-op under run_kernel and must not clear specs (UIA-2a-fix, P1-A).
            EXPECT_FALSE(n.get_port_binding(0).is_own_storage());
            EXPECT_EQ(n.get_port_binding(0).relation, alias_relation::view);
        } else {
            EXPECT_TRUE(n.get_port_binding(0).is_own_storage());
            EXPECT_EQ(n.get_port_binding(0).relation, alias_relation::none);
        }
    }

    // Row 3: set_runtime_skippable(true)
    for (auto start_mode : {exec_mode::run_kernel, exec_mode::noop_skip, exec_mode::conditional_skip}) {
        n.set_exec_mode(start_mode);
        n.set_runtime_skippable(true);
        check_getters(exec_mode::conditional_skip, true, true);
    }

    // Row 4: set_runtime_skippable(false)
    n.set_exec_mode(exec_mode::run_kernel);
    n.set_runtime_skippable(false);
    check_getters(exec_mode::run_kernel, false, false);

    n.set_exec_mode(exec_mode::noop_skip);
    n.set_runtime_skippable(false);
    check_getters(exec_mode::noop_skip, true, false);

    n.set_exec_mode(exec_mode::conditional_skip);
    n.set_runtime_skippable(false);
    check_getters(exec_mode::noop_skip, true, false);  // keeps cbo!

    // Lock primitive_inst.cpp:3141 initial inst.can_be_optimized() == node.can_be_optimized()
    {
        ExecutionConfig net_cfg = get_test_default_config(engine);
        net_cfg.set_property(ov::intel_gpu::optimize_data(true));
        net_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        topology dyn_topo;
        dyn_topo.add(input_layout("din", layout{ov::PartialShape{-1, 4, 2, 2}, data_types::f32, format::bfyx}));
        dyn_topo.add(activation("dact", input_info("din"), activation_func::relu));
        dyn_topo.add(reshape("dresh",
                             input_info("dact"),
                             false,
                             std::vector<int64_t>{0, 16},
                             ov::PartialShape{-1, 16}));
        dyn_topo.add(activation("dout", input_info("dresh"), activation_func::abs));

        auto dprog = program::build_program(engine, dyn_topo, net_cfg);
        EXPECT_EQ(dprog->get_node("dact").get_exec_mode(), exec_mode::run_kernel);
        EXPECT_EQ(dprog->get_node("dresh").get_exec_mode(), exec_mode::conditional_skip);

        network net(dprog, 0);
        EXPECT_FALSE(net.get_primitive("dact")->can_be_optimized());
        EXPECT_TRUE(net.get_primitive("dresh")->can_be_optimized());
    }
}

// ==============================================================================================================================
// 2. C2 & V1: convolution_onednn permute propose_view, `:56` cascade concat revoke neutrality (static & dynamic), raw cbo(false) assert
// ==============================================================================================================================
TEST(unified_inplace_uia2a, T_UIA2a_1_c2_onednn_conv_permute_propose_view) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Not covered: requires oneDNN / supports_immad device";
    }
#ifndef ENABLE_ONEDNN_FOR_GPU
    GTEST_SKIP() << "Not covered: ENABLE_ONEDNN_FOR_GPU is disabled";
#else
    const layout in_l{ov::PartialShape{1, 8, 8, 16}, data_types::f16, format::bfyx};
    const layout w_l{ov::PartialShape{16, 16, 1, 1}, data_types::f16, format::oiyx};
    auto w_mem = make_f16_mem(engine, w_l, 0.125f, 0.03125f);

    topology topo;
    topo.add(input_layout("in", in_l));
    topo.add(data("w", w_mem));
    topo.add(permute("perm", input_info("in"), {0, 3, 1, 2}));
    topo.add(convolution("conv", input_info("perm"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topo.add(reorder("out", input_info("conv"), format::bfyx, data_types::f32));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    auto prog = program::build_program(engine, topo, cfg);

    if (prog->has_node("perm") && prog->get_node("perm").can_be_optimized()) {
        const auto& spec = prog->get_node("perm").get_port_binding(0);
        EXPECT_EQ(prog->get_node("perm").get_exec_mode(), exec_mode::noop_skip);
        EXPECT_EQ(spec.certainty, binding_certainty::must_alias);
        EXPECT_EQ(spec.relation, alias_relation::view);
        EXPECT_EQ(spec.anchor, provider_anchor::input_dep);
        EXPECT_EQ(spec.edge_idx, 0);
    }

    ExecutionConfig ref_cfg = get_test_default_config(engine);
    ref_cfg.set_property(ov::intel_gpu::optimize_data(false));
    network net_opt(engine, topo, cfg);
    network net_ref(engine, topo, ref_cfg);
    auto in_mem = make_f16_mem(engine, in_l, 0.25f, 0.0625f);
    net_opt.set_input_data("in", in_mem);
    net_ref.set_input_data("in", in_mem);
    auto out_opt = net_opt.execute();
    auto out_ref = net_ref.execute();
    auto v_opt = read_f32_values(out_opt.at("out").get_memory(), net_opt.get_stream());
    auto v_ref = read_f32_values(out_ref.at("out").get_memory(), net_ref.get_stream());
    ASSERT_EQ(v_opt.size(), v_ref.size());
    for (size_t i = 0; i < v_opt.size(); ++i) {
        EXPECT_NEAR(v_opt[i], v_ref[i], 2e-2f) << "idx=" << i;
    }
#endif
}

TEST(unified_inplace_uia2a, T_UIA2a_1_c2_v1_cascade_concat_revoke_keep_preds_off_pool_and_debug_assert) {
    auto& engine = get_test_engine();

    // Part A: Static & dynamic `:56` revoke_concat_inplace(..., keep_preds_off_pool) preserves pred share_buffer==false,
    // padding, and _dynamic_dims_mask, resets pred spec to own_storage, clears concat rs, and produces exact outputs.
    for (bool is_dyn : {false, true}) {
        for (auto qtype : {QueueTypes::in_order, QueueTypes::out_of_order}) {
            ExecutionConfig cfg = get_test_default_config(engine);
            cfg.set_property(ov::intel_gpu::optimize_data(true));
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg.set_property(ov::intel_gpu::queue_type(qtype));
            cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);

            const layout l_in = is_dyn ? layout{ov::PartialShape{-1, 4, 2, 2}, data_types::f32, format::bfyx}
                                       : layout{ov::PartialShape{2, 4, 2, 2}, data_types::f32, format::bfyx};

            topology topo;
            topo.add(input_layout("in0", l_in));
            topo.add(input_layout("in1", l_in));
            topo.add(activation("p0", input_info("in0"), activation_func::relu));
            topo.add(activation("p1", input_info("in1"), activation_func::abs));
            topo.add(concatenation("cat", {input_info("p0"), input_info("p1")}, 1));
            topo.add(activation("out", input_info("cat"), activation_func::linear, {1.0f, 0.5f}));

            auto prog = program::build_program(engine, topo, cfg, false, true);
            program_wrapper::apply_opt_pass<prepare_padding>(*prog, true);
            program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*prog);

            auto& cat = prog->get_node("cat");
            auto& p0 = prog->get_node("p0");
            auto& p1 = prog->get_node("p1");
            ASSERT_TRUE(cat.can_be_optimized());
            ASSERT_FALSE(p0.can_share_buffer());
            ASSERT_FALSE(p1.can_share_buffer());
            ASSERT_EQ(p0.get_port_binding(0).relation, alias_relation::slice_write);
            ASSERT_EQ(p1.get_port_binding(0).relation, alias_relation::slice_write);

            const auto p0_pad_before = p0.get_output_layout().data_padding;
            const auto p1_pad_before = p1.get_output_layout().data_padding;

#ifndef NDEBUG
            // Raw concat.can_be_optimized(false) while predecessors still point to concat MUST trigger G-R4 Debug assert!
            EXPECT_ANY_THROW(cat.can_be_optimized(false));
            // Restore cat exec_mode to test proper revoke_concat_inplace below.
            cat.set_exec_mode(is_dyn ? exec_mode::conditional_skip : exec_mode::noop_skip);
#endif

            // Simulate prepare_buffer_fusing.h:56 cascade adjustment failure -> revoke_concat_inplace(..., keep_preds_off_pool)
            inplace_proposal_guard::revoke_concat_inplace(cat, inplace_proposal_guard::revoke_share_policy::keep_preds_off_pool);

            EXPECT_EQ(cat.get_exec_mode(), exec_mode::run_kernel);
            EXPECT_FALSE(cat.can_be_optimized());
            EXPECT_FALSE(cat.is_runtime_skippable());
            EXPECT_TRUE(p0.get_port_binding(0).is_own_storage());
            EXPECT_TRUE(p1.get_port_binding(0).is_own_storage());
            // N-15 / K-2a-1: pred share_buffer stays false, padding & dynamic mask stay unchanged!
            EXPECT_FALSE(p0.can_share_buffer());
            EXPECT_FALSE(p1.can_share_buffer());
            EXPECT_EQ(p0.get_output_layout().data_padding, p0_pad_before);
            EXPECT_EQ(p1.get_output_layout().data_padding, p1_pad_before);

            // Compile & execute revoked graph and compare element-by-element against unoptimized reference
            prog->assign_missing_unique_ids();
            program_wrapper::apply_opt_pass<compile_graph>(*prog);
            program_wrapper::apply_opt_pass<refreeze_onednn_inplace_post_ops>(*prog);
            program_wrapper::prepare_memory_dependencies(*prog);
            program_wrapper::apply_opt_pass<build_implementations>(*prog);

            ExecutionConfig ref_cfg = cfg;
            ref_cfg.set_property(ov::intel_gpu::optimize_data(false));
            network net_revoked(prog, 0);
            network net_ref(engine, topo, ref_cfg);

            const layout concrete_l{ov::PartialShape{2, 4, 2, 2}, data_types::f32, format::bfyx};
            auto m0 = make_f32_mem(engine, concrete_l, 1.0f, 0.25f);
            auto m1 = make_f32_mem(engine, concrete_l, -0.5f, 0.5f);
            net_revoked.set_input_data("in0", m0);
            net_revoked.set_input_data("in1", m1);
            net_ref.set_input_data("in0", m0);
            net_ref.set_input_data("in1", m1);

            auto o_rev = read_f32_values(net_revoked.execute().at("out").get_memory(), net_revoked.get_stream());
            auto o_ref = read_f32_values(net_ref.execute().at("out").get_memory(), net_ref.get_stream());
            EXPECT_EQ(o_rev, o_ref);
        }
    }
}

// P1-A: a revoked cascade concat keeps its OWN outgoing slot spec (slice_write into the outer holder); only its predecessors and non-slot
// ports are reset. A concat whose re-match fails in prepare_buffer_fusing.h:57 is simulated by calling the same guard entry point on the inner
// concat of a real two-level cascade (the genuine trigger needs the oneDNN 64-byte alignment rule, which is not constructible on every device).
TEST(unified_inplace_uia2a, T_UIA2a_1_p1a_revoked_inner_concat_keeps_outer_slot_spec) {
    auto& engine = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);

    const layout l_in{ov::PartialShape{2, 4, 2, 2}, data_types::f32, format::bfyx};
    topology topo;
    topo.add(input_layout("in0", l_in));
    topo.add(input_layout("in1", l_in));
    topo.add(input_layout("in2", l_in));
    topo.add(activation("p0", input_info("in0"), activation_func::relu));
    topo.add(activation("p1", input_info("in1"), activation_func::abs));
    topo.add(activation("p2", input_info("in2"), activation_func::relu));
    topo.add(concatenation("inner", {input_info("p0"), input_info("p1")}, 1));
    topo.add(concatenation("outer", {input_info("inner"), input_info("p2")}, 1));
    topo.add(activation("out", input_info("outer"), activation_func::linear, {1.0f, 0.5f}));

    auto prog = program::build_program(engine, topo, cfg, false, true);
    program_wrapper::apply_opt_pass<prepare_padding>(*prog, true);
    program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*prog);

    auto& inner = prog->get_node("inner");
    auto& outer = prog->get_node("outer");
    auto& p0 = prog->get_node("p0");
    ASSERT_TRUE(outer.can_be_optimized());
    ASSERT_TRUE(inner.can_be_optimized());
    const auto slot_to_outer = [&](const port_binding_spec& sp) {
        return sp.anchor == provider_anchor::downstream_holder && sp.relation == alias_relation::slice_write &&
               (sp.transient_holder == &outer || (outer.get_unique_id() != 0 && sp.holder_uid == static_cast<uint32_t>(outer.get_unique_id())));
    };
    ASSERT_TRUE(slot_to_outer(inner.get_port_binding(0))) << "inner must be a slot of outer before the revoke";
    ASSERT_TRUE(slot_to_outer(p0.get_port_binding(0)) == false) << "p0 is a slot of inner, not of outer";

    inplace_proposal_guard::revoke_concat_inplace(inner, inplace_proposal_guard::revoke_share_policy::keep_preds_off_pool);

    EXPECT_EQ(inner.get_exec_mode(), exec_mode::run_kernel);
    EXPECT_TRUE(p0.get_port_binding(0).is_own_storage());
    EXPECT_TRUE(prog->get_node("p1").get_port_binding(0).is_own_storage());
    EXPECT_FALSE(p0.can_share_buffer());
    EXPECT_TRUE(slot_to_outer(inner.get_port_binding(0))) << "P1-A: the revoked inner concat must stay a slot of the outer holder";

    // A raw no-op can_be_optimized(false) on a run_kernel node must not clear its specs.
    inner.can_be_optimized(false);
    EXPECT_TRUE(slot_to_outer(inner.get_port_binding(0)));

    prog->assign_missing_unique_ids();
    program_wrapper::apply_opt_pass<compile_graph>(*prog);
    program_wrapper::apply_opt_pass<refreeze_onednn_inplace_post_ops>(*prog);
    // after the re-freeze the raw transient holder pointers are gone and the uid carries the link
    EXPECT_EQ(inner.get_port_binding(0).transient_holder, nullptr);
    EXPECT_TRUE(slot_to_outer(inner.get_port_binding(0)));
    ASSERT_NE(prog->get_storage_graph(), nullptr);
    const auto* c_inner = prog->get_storage_graph()->class_of(inner, 0);
    const auto* c_outer = prog->get_storage_graph()->class_of(outer, 0);
    ASSERT_NE(c_inner, nullptr);
    ASSERT_NE(c_outer, nullptr);
    EXPECT_EQ(c_inner, c_outer) << "inner and outer must stay in one alias class";

    program_wrapper::prepare_memory_dependencies(*prog);
    program_wrapper::apply_opt_pass<build_implementations>(*prog);
    ExecutionConfig ref_cfg = cfg;
    ref_cfg.set_property(ov::intel_gpu::optimize_data(false));
    network net_revoked(prog, 0);
    network net_ref(engine, topo, ref_cfg);
    auto m0 = make_f32_mem(engine, l_in, 1.0f, 0.25f);
    auto m1 = make_f32_mem(engine, l_in, -0.5f, 0.5f);
    auto m2 = make_f32_mem(engine, l_in, 0.75f, -0.125f);
    for (auto* n : {&net_revoked, &net_ref}) {
        n->set_input_data("in0", m0);
        n->set_input_data("in1", m1);
        n->set_input_data("in2", m2);
    }
    auto o_rev = read_f32_values(net_revoked.execute().at("out").get_memory(), net_revoked.get_stream());
    auto o_ref = read_f32_values(net_ref.execute().at("out").get_memory(), net_ref.get_stream());
    EXPECT_EQ(o_rev, o_ref);
}

// ==============================================================================================================================
// 3. `reshape` without fake `rs` + `Concat slot x mul_inplace / sum` intercepted at inplace_proposal_guard (I-U1)
// ==============================================================================================================================
TEST(unified_inplace_uia2a, T_UIA2a_1_reshape_no_fake_rs_and_concat_slot_guard_iu1) {
    auto& engine = get_test_engine();

    // Static in-place reshape feeding Concat: reshape itself is a slot OR upstream of reshape is MUST_VIEW (not MAY_VIEW!)
    {
        const layout in_l{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx};
        topology topo;
        topo.add(input_layout("in", in_l));
        topo.add(activation("prod", input_info("in"), activation_func::relu));
        topo.add(reshape("view_r", input_info("prod"), tensor(1, 2, 2, 4)));
        topo.add(activation("cons", input_info("view_r"), activation_func::abs));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        auto prog = program::build_program(engine, topo, cfg);

        const auto& rnode = prog->get_node("view_r");
        EXPECT_EQ(rnode.get_exec_mode(), exec_mode::noop_skip);
        EXPECT_TRUE(rnode.can_be_optimized());
        EXPECT_FALSE(rnode.is_runtime_skippable());  // Fake rs eliminated!
        EXPECT_EQ(rnode.get_port_binding(0).certainty, binding_certainty::must_alias);
        EXPECT_EQ(rnode.get_port_binding(0).relation, alias_relation::view);

        ASSERT_NE(prog->get_storage_graph(), nullptr);
        const auto* sg_cls = prog->get_storage_graph()->class_of(rnode, 0);
        ASSERT_NE(sg_cls, nullptr);
        EXPECT_EQ(sg_cls->root_node, &prog->get_node("prod"));
        for (const auto& m : sg_cls->members) {
            if (m.node == &rnode) {
                EXPECT_EQ(m.kind, alias_kind::MUST_VIEW);
                EXPECT_EQ(m.role, alias_role::zero_alloc_member);
            }
        }
    }

    // G-R1: A node whose port 0 is already a Concat predecessor slot rejects propose_overwrite (Concat slot x sum/mul_inplace)
    {
        const layout in_l{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx};
        topology topo;
        topo.add(input_layout("in0", in_l));
        topo.add(input_layout("in1", in_l));
        topo.add(activation("slot0", input_info("in0"), activation_func::relu));
        topo.add(activation("slot1", input_info("in1"), activation_func::abs));
        topo.add(concatenation("cat", {input_info("slot0"), input_info("slot1")}, 1));
        topo.add(activation("out", input_info("cat"), activation_func::relu));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        auto prog = program::build_program(engine, topo, cfg);

        auto& slot0 = prog->get_node("slot0");
        ASSERT_EQ(slot0.get_port_binding(0).anchor, provider_anchor::downstream_holder);
        ASSERT_EQ(slot0.get_port_binding(0).relation, alias_relation::slice_write);

        // Attempt to attach overwrite_mandatory (sum) and overwrite_optional (mul) onto slot0 -> MUST be rejected by G-R1!
        EXPECT_FALSE(inplace_proposal_guard::propose_overwrite(
            slot0, 0, 0, binding_certainty::must_alias, alias_relation::overwrite_mandatory));
        EXPECT_FALSE(inplace_proposal_guard::propose_overwrite(
            slot0, 0, 0, binding_certainty::may_alias, alias_relation::overwrite_optional));
        EXPECT_EQ(slot0.get_port_binding(0).anchor, provider_anchor::downstream_holder);
        EXPECT_EQ(slot0.get_port_binding(0).relation, alias_relation::slice_write);
    }
}

// ==============================================================================================================================
// 4. `dyn_mul` late reader veto, `read_value` vs `assign` WAR veto & keep-alive, `selective_ssm` port 1 spec
// ==============================================================================================================================
TEST(unified_inplace_uia2a, T_UIA2a_1_state_read_value_assign_war_and_keep_alive) {
    auto& engine = get_test_engine();
    const layout state_l{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx};

    // Graph: rv = read_value("v0") -> V(reshape) -> V2(reshape) -> V3(reshape);
    //        new_v = linear(in); A = assign(new_v, "v0"); late = eltwise(new_v, V3)
    // With custom_outputs({"A", "late"}) and deeper chain on V3, `pos(A) < pos(late)`, so `late` reads `rv` AFTER `A` writes `v0`!
    topology topo;
    topo.add(input_layout("in", state_l));
    topo.add(read_value("rv", {}, "v0", {state_l}));
    topo.add(reshape("V", input_info("rv"), tensor(1, 2, 2, 4)));
    topo.add(reshape("V2", input_info("V"), tensor(1, 4, 4, 1)));
    topo.add(reshape("V3", input_info("V2"), tensor(1, 4, 2, 2)));
    topo.add(activation("new_v", input_info("in"), activation_func::linear, {2.0f, 1.0f}));
    topo.add(assign("A", {input_info("new_v")}, "v0", state_l));
    topo.add(eltwise("late", {input_info("new_v"), input_info("V3")}, eltwise_mode::sum));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"A", "late"}));
    auto prog = program::build_program(engine, topo, cfg);

    ASSERT_NE(prog->get_exec_axis(), nullptr);
    ASSERT_LT(*prog->get_exec_axis()->position(prog->get_node("A")),
              *prog->get_exec_axis()->position(prog->get_node("late")));

    // Assign port 0 must alias dep[0] with run_kernel!
    const auto& a_node = prog->get_node("A");
    EXPECT_EQ(a_node.get_exec_mode(), exec_mode::run_kernel);
    EXPECT_EQ(a_node.get_port_binding(0).certainty, binding_certainty::must_alias);
    EXPECT_EQ(a_node.get_port_binding(0).relation, alias_relation::view);
    EXPECT_EQ(a_node.get_port_binding(0).anchor, provider_anchor::input_dep);

    // Because `late` reads `rv` (via `V`) AFTER `A` writes `v0`, `rv` MUST be vetoed (`can_be_optimized() == false`)!
    const auto& rv_node = prog->get_node("rv");
    EXPECT_FALSE(rv_node.can_be_optimized());
    EXPECT_TRUE(rv_node.get_port_binding(0).is_own_storage());
    ASSERT_NE(prog->get_inplace_conflict_report(), nullptr);
    EXPECT_GE(prog->get_inplace_conflict_report()->downgrade_bits.count(wr_state_writer_war), 1u);

    // Execute and verify `late` observed OLD `v0` (10.0) + `new_v` (2*3 + 1 = 7.0) == 17.0, NOT 7.0 + 7.0 == 14.0!
    network net(prog, 0);
    auto ctx = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    ov::intel_gpu::VariableStateInfo vinfo("v0", state_l);
    auto var_state = std::make_shared<ov::intel_gpu::VariableState>(vinfo, ctx, net.get_shape_predictor());
    {
        cldnn::mem_lock<float, mem_lock_type::write> lk(var_state->get_memory(), net.get_stream());
        for (size_t i = 0; i < state_l.count(); ++i) {
            lk[i] = 10.0f;
        }
    }
    var_state->set();
    net.set_variable("v0", var_state);

    auto in_mem = engine.allocate_memory(state_l);
    {
        cldnn::mem_lock<float, mem_lock_type::write> lk(in_mem, net.get_stream());
        for (size_t i = 0; i < state_l.count(); ++i) {
            lk[i] = 3.0f;
        }
    }
    net.set_input_data("in", in_mem);
    auto outs = net.execute();
    auto got = read_f32_values(outs.at("late").get_memory(), net.get_stream());
    for (float v : got) {
        EXPECT_FLOAT_EQ(v, 17.0f);
    }

    // Safe case (`assign` runs AFTER all readers of `rv`): `rv` stays zero-copy and `A` is in `class(rv).effect_writers`!
    ExecutionConfig safe_cfg = get_test_default_config(engine);
    safe_cfg.set_property(ov::intel_gpu::optimize_data(true));
    safe_cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    topology safe_topo;
    safe_topo.add(input_layout("in", state_l));
    safe_topo.add(read_value("rv", {}, "v0", {state_l}));
    safe_topo.add(eltwise("early_sum", {input_info("rv"), input_info("in")}, eltwise_mode::sum));
    safe_topo.add(assign("A", {input_info("early_sum")}, "v0", state_l));
    auto safe_prog = program::build_program(engine, safe_topo, safe_cfg);
    EXPECT_TRUE(safe_prog->get_node("rv").can_be_optimized());
    const auto* rv_cls = safe_prog->get_storage_graph()->class_of(safe_prog->get_node("rv"), 0);
    ASSERT_NE(rv_cls, nullptr);
    EXPECT_NE(std::find(rv_cls->effect_writers.begin(), rv_cls->effect_writers.end(), &safe_prog->get_node("A")),
              rv_cls->effect_writers.end());
    const auto a_pos = safe_prog->get_exec_axis()->position(safe_prog->get_node("A"));
    ASSERT_TRUE(a_pos.has_value());
    EXPECT_GE(rv_cls->class_iv.death, *a_pos);
}

TEST(unified_inplace_uia2a, T_UIA2a_1_dyn_mul_late_reader_veto_and_selective_ssm_spec) {
    auto& engine = get_test_engine();

    // Part A: selective_ssm port 1 -> dep[5] spec, port 0 -> own_storage
    {
        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        topology ssm_topo;
        ssm_topo.add(input_layout("A", layout{ov::PartialShape{8}, data_types::f32, format::bfyx}));
        ssm_topo.add(input_layout("dt", layout{ov::PartialShape{-1, -1, 8}, data_types::f32, format::bfyx}));
        ssm_topo.add(input_layout("B", layout{ov::PartialShape{-1, -1, 1, 4}, data_types::f32, format::bfyx}));
        ssm_topo.add(input_layout("x", layout{ov::PartialShape{-1, -1, 8, 4}, data_types::f32, format::bfyx}));
        ssm_topo.add(input_layout("C", layout{ov::PartialShape{-1, -1, 1, 4}, data_types::f32, format::bfyx}));
        ssm_topo.add(input_layout("init_state", layout{ov::PartialShape{-1, 8, 4, 4}, data_types::f32, format::bfyx}));
        ssm_topo.add(selective_ssm("ssm",
                                   {input_info("A"),
                                    input_info("dt"),
                                    input_info("B"),
                                    input_info("x"),
                                    input_info("C"),
                                    input_info("init_state")}));
        ssm_topo.add(activation("out0", input_info("ssm", 0), activation_func::relu));
        ssm_topo.add(activation("out1", input_info("ssm", 1), activation_func::abs));

        auto prog = program::build_program(engine, ssm_topo, cfg, false, true);
        program_wrapper::apply_opt_pass<mark_runtime_skippable_nodes>(*prog);

        const auto& ssm_node = prog->get_node("ssm");
        EXPECT_TRUE(ssm_node.get_port_binding(0).is_own_storage());
        EXPECT_EQ(ssm_node.get_port_binding(1).certainty, binding_certainty::may_alias);
        EXPECT_EQ(ssm_node.get_port_binding(1).relation, alias_relation::view);
        EXPECT_EQ(ssm_node.get_port_binding(1).anchor, provider_anchor::input_dep);
        EXPECT_EQ(ssm_node.get_port_binding(1).edge_idx, 5);
    }

    // Part B: Dynamic FC binary_mul_inplace late-reader veto (via view of dep)
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Not covered: dyn_mul part requires oneDNN / supports_immad device";
    }
#ifdef ENABLE_ONEDNN_FOR_GPU
    {
        auto b_dim = std::make_shared<ov::Symbol>();
        ov::PartialShape dyn_sh{ov::Dimension(-1), ov::Dimension(16)};
        dyn_sh[0].set_symbol(b_dim);
        const layout dyn_l{dyn_sh, data_types::f16, format::bfyx};
        const layout w_l{ov::PartialShape{16, 16}, data_types::f16, format::bfyx};
        auto w_mem = make_f16_mem(engine, w_l, 0.125f, 0.03125f);

        // O = relu(ia); V = reshape(O); W = FC_onednn(in1) * V; late = sum(W, O) -> late reads O after W!
        // Note: O has 2 users if late reads O directly, so can_use_mul_inplace(V) sees V.users()==1 while O has late reader!
        topology topo;
        topo.add(input_layout("in1", dyn_l));
        topo.add(input_layout("ia", dyn_l));
        topo.add(data("w", w_mem));
        topo.add(activation("O", input_info("ia"), activation_func::relu));
        topo.add(reshape("V", input_info("O"), false, std::vector<int64_t>{0, 16}, dyn_sh));
        // Make V non-view before can_use_mul_inplace? Actually can_use_mul_inplace checks M1 settled_only:
        // Let's test dynamic overwrite_optional directly through propose_overwrite + resolve_all_inplace_conflicts!
        auto fc_prim = fully_connected("W", input_info("in1"), "w");
        topo.add(fc_prim);
        topo.add(eltwise("M", {input_info("W"), input_info("O")}, eltwise_mode::prod));
        topo.add(eltwise("late", {input_info("M"), input_info("O")}, eltwise_mode::sum));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        ov::intel_gpu::ImplementationDesc onednn_fc = {format::bfyx, "", impl_types::onednn};
        cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"W", onednn_fc}}));

        auto prog = program::build_program(engine, topo, cfg, false, true);
        program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
        if (prog->has_node("W") && prog->has_node("O")) {
            auto& w_node = prog->get_node("W");
            int32_t o_dep = -1;
            for (size_t di = 0; di < w_node.get_dependencies().size(); ++di) {
                if (w_node.get_dependencies()[di].first == &prog->get_node("O")) {
                    o_dep = static_cast<int32_t>(di);
                    break;
                }
            }
            if (o_dep >= 0) {
                ASSERT_TRUE(inplace_proposal_guard::propose_overwrite(
                    w_node, 0, o_dep, binding_certainty::may_alias, alias_relation::overwrite_optional));
                prog->assign_missing_unique_ids();
                auto ax = exec_axis::build(*prog);
                auto mag = mutable_alias_graph::build(*prog);
                resolve_all_inplace_conflicts(*prog, mag, ax);
                EXPECT_TRUE(w_node.get_port_binding(0).is_own_storage());
                ASSERT_NE(prog->get_inplace_conflict_report(), nullptr);
                EXPECT_EQ(prog->get_inplace_conflict_report()->entries.size(), 1u);
            }
        }
    }
#endif
}

// ==============================================================================================================================
// 5. `input_write_effect` 3-way: `kv_scatter_in0` Unknown + E-KV1 DISABLED test, `paged_cache_update` 0 PO restrictions, `aux_mutable_data_out`
// ==============================================================================================================================
TEST(unified_inplace_uia2a, T_UIA2a_1_input_write_effect_three_way) {
    auto& engine = get_test_engine();

    // (1) kv_scatter_in0 with un-downgradable late reader -> Unknown + kv_scatter_unknown == 1 + NO throw!
    {
        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

        const ov::PartialShape kv_ps{-1, 2, -1, 4};
        ov::op::util::VariableInfo var_info{kv_ps, ov::element::f32, "kv_v0"};

        topology topo;
        topo.add(read_value("rv", {}, "kv_v0", {layout{kv_ps, data_types::f32, format::bfyx}}));
        topo.add(input_layout("new_tok", layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx}));
        topo.add(input_layout("beam_idx", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        topo.add(input_layout(" trim_len", layout{ov::PartialShape{1}, data_types::i32, format::bfyx}));
        topo.add(input_layout("dst_idx", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        {
    auto kvp = kv_cache("kv",  {input_info("rv"), input_info("new_tok"), input_info("beam_idx"), input_info("dst_idx"), input_info(" trim_len")}, var_info, 2, 0, true, true, true);
    kvp.num_outputs = 2;  // indirect kv_cache has the beam table as 2nd output (the plugin converter sets it); the impl reads output_layouts[1]
    topo.add(kvp);
}
        // Direct late reader of `rv` scheduled AFTER `kv` (depends on `kv` and `rv`)
        topo.add(eltwise("late_r", {input_info("kv", 0), input_info("rv")}, eltwise_mode::sum));

        program::ptr prog;
        ASSERT_NO_THROW(prog = program::build_program(engine, topo, cfg));
        ASSERT_NE(prog->get_inplace_conflict_report(), nullptr);
        EXPECT_EQ(prog->get_inplace_conflict_report()->kv_scatter_unknown, 1u)
            << prog->get_inplace_conflict_report()->summary();
    }

    // (2) paged_cache_update (`pa_kv_reorder` -> consumer): locks cache root EXTERNAL, records effect_writers, adds 0 extra PO restrictions
    {
        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

        topology topo;
        topo.add(input_layout("k_cache", layout{ov::PartialShape{-1, 2, 16, 8}, data_types::f16, format::bfyx}));
        topo.add(input_layout("v_cache", layout{ov::PartialShape{-1, 2, 16, 8}, data_types::f16, format::bfyx}));
        topo.add(input_layout("blk_idx", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        topo.add(input_layout("blk_beg", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        topo.add(input_layout("upd_idx", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        topo.add(input_layout("upd_beg", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        auto pkr = pa_kv_reorder("pkr",
                                 {input_info("k_cache"),
                                  input_info("v_cache"),
                                  input_info("blk_idx"),
                                  input_info("blk_beg"),
                                  input_info("upd_idx"),
                                  input_info("upd_beg")});
        pkr.kv_heads_num = 2;
        pkr.adjusted_k_head_size = 8;
        pkr.adjusted_v_head_size = 8;
        pkr.adjusted_paged_attention_block_size = 16;
        topo.add(pkr);
        // Legal downstream RAW reader of k_cache after pkr
        topo.add(activation("raw_after_pkr", input_info("k_cache"), activation_func::abs));
        topo.add(activation("pkr_out", input_info("pkr"), activation_func::relu));

        program::ptr prog;
        ASSERT_NO_THROW(prog = program::build_program(engine, topo, cfg, false, true));
        prog->assign_missing_unique_ids();
        program_wrapper::apply_opt_pass<refreeze_onednn_inplace_post_ops>(*prog);

        const auto* sg = prog->get_storage_graph();
        ASSERT_NE(sg, nullptr);
        const auto* kc_cls = sg->class_of(prog->get_node("k_cache"), 0);
        ASSERT_NE(kc_cls, nullptr);
        EXPECT_NE(kc_cls->domain & dm_external_root, 0u);
        EXPECT_NE(std::find(kc_cls->effect_writers.begin(), kc_cls->effect_writers.end(), &prog->get_node("pkr")),
                  kc_cls->effect_writers.end());
    }

    // (3) aux_mutable_data_out: legal RAW (`md_w -> pooling -> md_r -> consumer`) succeeds; unreachable late side-branch asserts!
    {
        const layout in_l{ov::PartialShape{1, 2, 4, 4}, data_types::f32, format::bfyx};
        const layout idx_l{ov::PartialShape{1, 2, 2, 2}, data_types::i32, format::bfyx};
        auto shared_idx_mem = engine.allocate_memory(idx_l);

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

        // Legal RAW: md_w -> pool -> md_r -> idx_consumer
        topology legal_topo;
        legal_topo.add(input_layout("in", in_l));
        legal_topo.add(mutable_data("md_w", shared_idx_mem));
        legal_topo.add(pooling("pool",
                               input_info("in"),
                               input_info("md_w"),
                               ov::Shape{2, 2},
                               ov::Strides{2, 2},
                               ov::Strides{1, 1},
                               ov::Shape{0, 0},
                               ov::Shape{0, 0},
                               ov::op::PadType::EXPLICIT,
                               ov::op::RoundingType::FLOOR,
                               0,
                               data_types::i32,
                               tensor(1, 2, 2, 2),
                               data_types::f32));
        legal_topo.add(mutable_data("md_r", {input_info("pool")}, shared_idx_mem));
        legal_topo.add(reorder("idx_out", input_info("md_r"), format::bfyx, data_types::f32));
        legal_topo.add(activation("val_out", input_info("pool"), activation_func::relu));

        program::ptr legal_prog;
        ASSERT_NO_THROW(legal_prog = program::build_program(engine, legal_topo, cfg));
        const auto* md_cls = legal_prog->get_storage_graph()->class_of(legal_prog->get_node("md_w"), 0);
        ASSERT_NE(md_cls, nullptr);
        EXPECT_NE(md_cls->domain & dm_external_root, 0u);
        EXPECT_EQ(legal_prog->get_node("md_r").get_port_binding(0).relation, alias_relation::view);

        // Illegal unreachable late side-branch reading md_w directly at pos >= pos(pool) MUST trigger OPENVINO_ASSERT!
        auto shared_idx_mem2 = engine.allocate_memory(idx_l);
        topology illegal_topo;
        illegal_topo.add(input_layout("in", in_l));
        illegal_topo.add(mutable_data("md_w", shared_idx_mem2));
        illegal_topo.add(pooling("pool",
                                 input_info("in"),
                                 input_info("md_w"),
                                 ov::Shape{2, 2},
                                 ov::Strides{2, 2},
                                 ov::Strides{1, 1},
                                 ov::Shape{0, 0},
                                 ov::Shape{0, 0},
                                 ov::op::PadType::EXPLICIT,
                                 ov::op::RoundingType::FLOOR,
                                 0,
                                 data_types::i32,
                                 tensor(1, 2, 2, 2),
                                 data_types::f32));
        illegal_topo.add(reorder("rogue_late", input_info("md_w"), format::bfyx, data_types::f32));
        illegal_topo.add(activation("val_out", input_info("pool"), activation_func::relu));

        auto ill_prog = program::build_program(engine, illegal_topo, cfg, false, true);
        // Ensure rogue_late is ordered after pool on processing_order
        auto& po = ill_prog->get_processing_order();
        auto& pool_n = ill_prog->get_node("pool");
        auto& rogue_n = ill_prog->get_node("rogue_late");
        if (po.get_processing_number(&rogue_n) < po.get_processing_number(&pool_n)) {
            po.erase(&rogue_n);
            po.insert_next(&pool_n, &rogue_n);
        }
        EXPECT_THROW(program_wrapper::apply_opt_pass<refreeze_onednn_inplace_post_ops>(*ill_prog), ov::Exception);
    }
}

// Characterization test for pre-existing defect E-KV1 (Spec §3.4.2 / §7.1):
// `kv_cache::scatter_update` writes `instance.input_memory_ptr(0)` (`past`) in place without a copy stage,
// so a late reader of `past` observes the overwritten data. Recorded as DISABLED_ per spec.
TEST(unified_inplace_uia2a, DISABLED_kv_cache_scatter_update_late_reader_of_past) {
    auto& engine = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    const ov::PartialShape kv_ps{-1, 1, -1, 4};
    ov::op::util::VariableInfo var_info{kv_ps, ov::element::f32, "kv_e_kv1"};
    topology topo;
    topo.add(read_value("rv", {}, "kv_e_kv1", {layout{kv_ps, data_types::f32, format::bfyx}}));
    topo.add(input_layout("new_tok", layout{ov::PartialShape{-1, 1, -1, 4}, data_types::f32, format::bfyx}));
    topo.add(input_layout("beam_idx", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
    topo.add(input_layout("dst_idx", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
    topo.add(input_layout("trim_len", layout{ov::PartialShape{1}, data_types::i32, format::bfyx}));
    {
    auto kvp = kv_cache("kv",  {input_info("rv"), input_info("new_tok"), input_info("beam_idx"), input_info("dst_idx"), input_info("trim_len")}, var_info, 2, 0, true, true, true);
    kvp.num_outputs = 2;  // indirect kv_cache has the beam table as 2nd output (the plugin converter sets it); the impl reads output_layouts[1]
    topo.add(kvp);
}
    topo.add(eltwise("late_r", {input_info("kv", 0), input_info("rv")}, eltwise_mode::sub));

    auto prog = program::build_program(engine, topo, cfg);
    EXPECT_EQ(prog->get_inplace_conflict_report()->kv_scatter_unknown, 1u);
}

// ==============================================================================================================================
// 6. Multi-port parallel view bounds: `non_max_suppression_gather` (0..2), `moe_mask_gen_reshape` (0..3), `dynamic_quantize` (0 only)
// ==============================================================================================================================
TEST(unified_inplace_uia2a, T_UIA2a_1_multi_port_view_bounds) {
    auto& engine = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    // (a) non_max_suppression_gather: ports 0..2 -> dep[0..2] may_alias view
    {
        topology topo;
        topo.add(input_layout("i0", layout{ov::PartialShape{-1, 3}, data_types::i32, format::bfyx}));
        topo.add(input_layout("i1", layout{ov::PartialShape{-1, 3}, data_types::f32, format::bfyx}));
        topo.add(input_layout("i2", layout{ov::PartialShape{1}, data_types::i32, format::bfyx}));
        topo.add(non_max_suppression_gather("nmsg", {input_info("i0"), input_info("i1"), input_info("i2")}, 3));
        topo.add(activation("u0", input_info("nmsg", 0), activation_func::abs));
        topo.add(activation("u1", input_info("nmsg", 1), activation_func::relu));
        topo.add(activation("u2", input_info("nmsg", 2), activation_func::abs));

        auto prog = program::build_program(engine, topo, cfg, false, true);
        program_wrapper::apply_opt_pass<mark_runtime_skippable_nodes>(*prog);
        const auto& n = prog->get_node("nmsg");
        EXPECT_EQ(n.get_exec_mode(), exec_mode::conditional_skip);
        for (uint16_t k = 0; k < 3; ++k) {
            const auto& sp = n.get_port_binding(k);
            EXPECT_EQ(sp.certainty, binding_certainty::may_alias);
            EXPECT_EQ(sp.relation, alias_relation::view);
            EXPECT_EQ(sp.anchor, provider_anchor::input_dep);
            EXPECT_EQ(sp.edge_idx, static_cast<int32_t>(k));
        }
    }

    // (b) moe_mask_gen_reshape: ports 0..3 -> dep[0..3] must_alias view
    {
        topology topo;
        topo.add(input_layout("m0", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        topo.add(input_layout("m1", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        topo.add(input_layout("m2", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        topo.add(input_layout("m3", layout{ov::PartialShape{-1}, data_types::i32, format::bfyx}));
        topo.add(input_layout("m4", layout{ov::PartialShape{1}, data_types::i32, format::bfyx}));
        topo.add(moe_mask_gen_reshape("mmgr",
                                      input_info("m0"),
                                      input_info("m1"),
                                      input_info("m2"),
                                      input_info("m3"),
                                      input_info("m4")));
        for (int k = 0; k < 4; ++k) {
            topo.add(activation("mu" + std::to_string(k), input_info("mmgr", k), activation_func::abs));
        }

        auto prog = program::build_program(engine, topo, cfg, false, true);
        program_wrapper::apply_opt_pass<mark_runtime_skippable_nodes>(*prog);
        const auto& n = prog->get_node("mmgr");
        EXPECT_EQ(n.get_exec_mode(), exec_mode::noop_skip);
        for (uint16_t k = 0; k < 4; ++k) {
            const auto& sp = n.get_port_binding(k);
            EXPECT_EQ(sp.certainty, binding_certainty::must_alias);
            EXPECT_EQ(sp.relation, alias_relation::view);
            EXPECT_EQ(sp.anchor, provider_anchor::input_dep);
            EXPECT_EQ(sp.edge_idx, static_cast<int32_t>(k));
        }
    }

    // (c) dynamic_quantize: ONLY port 0 may_alias view, ports 1..2 MUST remain own_storage!
    {
        dynamic_quantize::Attributes dq_attrs;
        dq_attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric;
        dq_attrs.quantization_dt = data_types::i8;
        dq_attrs.scale_dt = data_types::f16;
        dq_attrs.zp_dt = data_types::i8;
        dq_attrs.scales_zp_output_order = {0, 1, 2};
        dq_attrs.group_sizes = {1, 1, 32};
        dq_attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;

        topology topo;
        topo.add(input_layout("dq_in", layout{ov::PartialShape{-1, 4, 32}, data_types::f16, format::bfyx}));
        topo.add(dynamic_quantize("dq", input_info("dq_in"), dq_attrs));
        topo.add(reorder("u0", input_info("dq", 0), format::bfyx, data_types::f32));
        topo.add(reorder("u1", input_info("dq", 1), format::bfyx, data_types::f32));
        topo.add(reorder("u2", input_info("dq", 2), format::bfyx, data_types::f32));

        auto prog = program::build_program(engine, topo, cfg);
        const auto& n = prog->get_node("dq");
        EXPECT_EQ(n.get_port_binding(0).certainty, binding_certainty::may_alias);
        EXPECT_EQ(n.get_port_binding(0).relation, alias_relation::view);
        EXPECT_EQ(n.get_port_binding(0).edge_idx, 0);
        EXPECT_TRUE(n.get_port_binding(1).is_own_storage());
        EXPECT_EQ(n.get_port_binding(1).relation, alias_relation::none);
        EXPECT_TRUE(n.get_port_binding(2).is_own_storage());
        EXPECT_EQ(n.get_port_binding(2).relation, alias_relation::none);
    }
}

// ==============================================================================================================================
// 7. `Condition` & `Loop` unidirectional `borrow_sources` + Reverse-PO closure + `wr_ctrl_flow_reader` sum downgrade
// ==============================================================================================================================
namespace {

condition::branch make_identity_branch(engine& eng, const layout& l, const std::string& outer_in_id) {
    ExecutionConfig bcfg = get_test_default_config(eng);
    bcfg.set_property(ov::intel_gpu::optimize_data(true));
    if (l.is_dynamic()) {
        bcfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    }
    topology btopo;
    btopo.add(input_layout("b_in", l));
    btopo.add(reorder("b_out", input_info("b_in"), l.format, l.data_type));
    condition::branch br;
    br.inner_program = program::build_program(eng, btopo, bcfg, false, false, true /*is_body_program*/);
    br.input_map = {{outer_in_id, "b_in"}};
    br.output_map = {{0, "b_out"}};
    return br;
}

}  // namespace

TEST(unified_inplace_uia2a, T_UIA2a_1_condition_dual_branch_borrow_sources_iu1_output_domain_and_loop_0trip) {
    auto& engine = get_test_engine();
    const layout val_l{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx};
    const layout pred_l{ov::PartialShape{1}, data_types::i8, format::bfyx};

    // Dual identity branches passing through distinct outer tensors X1 and X2 + downstream view chain + network output
    {
        auto br_t = make_identity_branch(engine, val_l, "X1");
        auto br_f = make_identity_branch(engine, val_l, "X2");
        ASSERT_TRUE(br_t.inner_program->can_be_optimized());
        ASSERT_TRUE(br_f.inner_program->can_be_optimized());

        topology topo;
        topo.add(input_layout("pred", pred_l));
        topo.add(input_layout("i1", val_l));
        topo.add(input_layout("i2", val_l));
        topo.add(activation("X1", input_info("i1"), activation_func::relu));
        topo.add(activation("X2", input_info("i2"), activation_func::abs));
        topo.add(condition("cond", {input_info("pred"), input_info("X1"), input_info("X2")}, br_t, br_f));
        topo.add(reshape("V1", input_info("cond"), tensor(1, 2, 2, 4)));
        topo.add(activation("R_after", input_info("V1"), activation_func::relu));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        auto prog = program::build_program(engine, topo, cfg);

        const auto* sg = prog->get_storage_graph();
        ASSERT_NE(sg, nullptr);
        const auto* c_x1 = sg->class_of(prog->get_node("X1"), 0);
        const auto* c_x2 = sg->class_of(prog->get_node("X2"), 0);
        const auto* c_cf = sg->class_of(prog->get_node("cond"), 0);
        ASSERT_NE(c_x1, nullptr);
        ASSERT_NE(c_x2, nullptr);
        ASSERT_NE(c_cf, nullptr);

        // I-U1: X1, X2, and C_cf are NOT symmetrically merged! Each has its own single allocator root!
        EXPECT_NE(c_x1, c_x2);
        EXPECT_NE(c_x1, c_cf);
        EXPECT_NE(c_x2, c_cf);
        EXPECT_EQ(c_x1->root_node, &prog->get_node("X1"));
        EXPECT_EQ(c_x2->root_node, &prog->get_node("X2"));
        EXPECT_EQ(c_cf->root_node, &prog->get_node("cond"));

        // P0-7: X1 and X2 have cond (CPU impl) reader -> rigorously in V_inelig (fallback != 0, NOT POOL), and NOT EXTERNAL!
        EXPECT_NE(c_x1->fallback & fb_cpu_impl, 0u);
        EXPECT_NE(c_x2->fallback & fb_cpu_impl, 0u);
        EXPECT_EQ(c_x1->domain & dm_external_root, 0u);
        EXPECT_EQ(c_x2->domain & dm_external_root, 0u);

        // Reverse-PO propagation: R_after (reader of V1 in C_cf) is propagated into BOTH class(X1).readers and class(X2).readers!
        const auto* r_after = &prog->get_node("R_after");
        EXPECT_NE(std::find(c_x1->readers.begin(), c_x1->readers.end(), r_after), c_x1->readers.end());
        EXPECT_NE(std::find(c_x2->readers.begin(), c_x2->readers.end(), r_after), c_x2->readers.end());
    }

    // Condition passthrough as network output propagates dm_user_output (death_inf = true) WITHOUT dm_external_root!
    {
        auto br_t = make_identity_branch(engine, val_l, "X1");
        auto br_f = make_identity_branch(engine, val_l, "X2");

        topology out_topo;
        out_topo.add(input_layout("pred", pred_l));
        out_topo.add(input_layout("i1", val_l));
        out_topo.add(input_layout("i2", val_l));
        out_topo.add(activation("X1", input_info("i1"), activation_func::relu));
        out_topo.add(activation("X2", input_info("i2"), activation_func::abs));
        out_topo.add(condition("cond_out", {input_info("pred"), input_info("X1"), input_info("X2")}, br_t, br_f));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        auto prog = program::build_program(engine, out_topo, cfg);

        const auto* sg = prog->get_storage_graph();
        ASSERT_NE(sg, nullptr);
        const auto* c_x1 = sg->class_of(prog->get_node("X1"), 0);
        const auto* c_x2 = sg->class_of(prog->get_node("X2"), 0);
        ASSERT_NE(c_x1, nullptr);
        ASSERT_NE(c_x2, nullptr);
        EXPECT_NE(c_x1->domain & dm_user_output, 0u);
        EXPECT_NE(c_x2->domain & dm_user_output, 0u);
        EXPECT_EQ(c_x1->domain & dm_external_root, 0u);
        EXPECT_EQ(c_x2->domain & dm_external_root, 0u);
        EXPECT_TRUE(c_x1->class_iv.death_inf);
        EXPECT_TRUE(c_x2->class_iv.death_inf);
    }

    // Dynamic Condition passthrough N1: outputs identical with enable_inorder_lifetime_restrictions on and off
    {
        const layout dyn_val_l{ov::PartialShape{-1, 4, 2, 2}, data_types::f32, format::bfyx};
        for (bool lt_on : {false, true}) {
            auto br_t = make_identity_branch(engine, dyn_val_l, "X1");
            auto br_f = make_identity_branch(engine, dyn_val_l, "X2");

            topology dtopo;
            dtopo.add(input_layout("pred", pred_l));
            dtopo.add(input_layout("i1", dyn_val_l));
            dtopo.add(input_layout("i2", dyn_val_l));
            dtopo.add(activation("X1", input_info("i1"), activation_func::relu));
            dtopo.add(activation("X2", input_info("i2"), activation_func::abs));
            dtopo.add(condition("cond", {input_info("pred"), input_info("X1"), input_info("X2")}, br_t, br_f));
            dtopo.add(activation("after", input_info("cond"), activation_func::linear, {2.0f, 0.0f}));

            ExecutionConfig cfg = get_test_default_config(engine);
            cfg.set_property(ov::intel_gpu::optimize_data(true));
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
            cfg.set_property(ov::intel_gpu::enable_inorder_lifetime_restrictions(lt_on));

            network net(engine, dtopo, cfg);
            const layout c_l{ov::PartialShape{2, 4, 2, 2}, data_types::f32, format::bfyx};
            auto p_mem = engine.allocate_memory(pred_l);
            {
                cldnn::mem_lock<int8_t, mem_lock_type::write> lk(p_mem, net.get_stream());
                lk[0] = 1;
            }
            auto m1 = make_f32_mem(engine, c_l, 3.0f, 0.0f);
            auto m2 = make_f32_mem(engine, c_l, -5.0f, 0.0f);
            net.set_input_data("pred", p_mem);
            net.set_input_data("i1", m1);
            net.set_input_data("i2", m2);
            auto res = read_f32_values(net.execute().at("after").get_memory(), net.get_stream());
            for (float v : res) {
                EXPECT_FLOAT_EQ(v, 6.0f);
            }
        }
    }

    // Loop 0-trip backedge passthrough borrow_sources & Reverse-PO reader propagation
    {
        ExecutionConfig bcfg = get_test_default_config(engine);
        bcfg.set_property(ov::intel_gpu::optimize_data(true));
        topology body_topo;
        body_topo.add(input_layout("b_carry", val_l));
        body_topo.add(activation("b_next", input_info("b_carry"), activation_func::linear, {1.0f, 1.0f}));
        auto body_prog = program::build_program(engine, body_topo, bcfg, false, false, true);

        const layout scalar_i64{ov::PartialShape{1}, data_types::i64, format::bfyx};
        auto num_iter_mem = engine.allocate_memory(scalar_i64);

        topology ltopo;
        ltopo.add(mutable_data("num_iter", num_iter_mem));
        ltopo.add(input_layout("trip", scalar_i64));
        ltopo.add(input_layout("init_cond", pred_l));
        ltopo.add(input_layout("init_in", val_l));
        ltopo.add(activation("X_init", input_info("init_in"), activation_func::relu));
        std::vector<loop::io_primitive_map> in_maps{{input_info("X_init"), input_info("b_carry")}};
        std::vector<loop::io_primitive_map> out_maps{{input_info("lp"), input_info("b_next")}};
        std::vector<loop::backedge_mapping> back_edges{{"b_next", "b_carry"}};
        ltopo.add(loop("lp",
                       {input_info("num_iter"), input_info("trip"), input_info("init_cond"), input_info("X_init")},
                       body_prog,
                       "trip",
                       "init_cond",
                       "num_iter",
                       in_maps,
                       out_maps,
                       back_edges,
                       -1));
        ltopo.add(activation("after_lp", input_info("lp"), activation_func::abs));

        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
        auto prog = program::build_program(engine, ltopo, cfg);

        const auto& lp_node = prog->get_node("lp");
        const auto bsrcs = lp_node.type()->get_port_borrow_sources(lp_node, 0);
        EXPECT_FALSE(bsrcs.empty());

        const auto* sg = prog->get_storage_graph();
        ASSERT_NE(sg, nullptr);
        const auto* c_xinit = sg->class_of(prog->get_node("X_init"), 0);
        ASSERT_NE(c_xinit, nullptr);
        EXPECT_NE(std::find(c_xinit->readers.begin(), c_xinit->readers.end(), &prog->get_node("after_lp")),
                  c_xinit->readers.end());
    }
}

TEST(unified_inplace_uia2a, T_UIA2a_1_condition_identity_branch_downgrades_sum_with_wr_ctrl_flow_reader) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Not covered: requires oneDNN / supports_immad device";
    }
#ifndef ENABLE_ONEDNN_FOR_GPU
    GTEST_SKIP() << "Not covered: ENABLE_ONEDNN_FOR_GPU is disabled";
#else
    const layout f16_l{ov::PartialShape{32, 16}, data_types::f16, format::bfyx};
    const layout w_l{ov::PartialShape{16, 16}, data_types::f16, format::bfyx};
    const layout pred_l{ov::PartialShape{1}, data_types::i8, format::bfyx};
    auto build_cond_sum_topo = [&]() {
        auto br_t = make_identity_branch(engine, f16_l, "O");
        auto br_f = make_identity_branch(engine, f16_l, "in_else");
        auto w_o = make_f16_mem(engine, w_l, 0.03125f, 0.015625f);
        auto w_w = make_f16_mem(engine, w_l, 0.0625f, 0.015625f);
        auto w_zb = make_f16_mem(engine, w_l, 0.046875f, 0.015625f);
        auto w_z = make_f16_mem(engine, w_l, 0.03125f, 0.03125f);

        topology t;
        t.add(input_layout("pred", pred_l));
        t.add(input_layout("ix", f16_l));
        t.add(input_layout("in_else", f16_l));
        t.add(input_layout("in_fc", f16_l));
        t.add(data("w_o", w_o));
        t.add(data("w_w", w_w));
        t.add(data("w_zb", w_zb));
        t.add(data("w_z", w_z));
        t.add(fully_connected("O", input_info("ix"), "w_o"));
        t.add(strided_slice("V", input_info("O"), {0, 0}, {32, 16}, {1, 1}, {1, 1}, {1, 1}, {}, {}, {}, ov::Shape{32, 16}));
        t.add(condition("cond", {input_info("pred"), input_info("O"), input_info("in_else")}, br_t, br_f));
        t.add(activation("R", input_info("cond"), activation_func::abs));
        t.add(fully_connected("W", input_info("in_fc"), "w_w"));
        t.add(eltwise("S", {input_info("W"), input_info("V")}, eltwise_mode::sum));
        t.add(fully_connected("Zb", input_info("S"), "w_zb"));
        t.add(reorder("out_Zb", input_info("Zb"), format::bfyx, data_types::f32));
        t.add(eltwise("final", {input_info("S"), input_info("R")}, eltwise_mode::sum));
        t.add(fully_connected("Z", input_info("final"), "w_z"));
        t.add(reorder("out", input_info("Z"), format::bfyx, data_types::f32));
        return t;
    };

    ov::intel_gpu::ImplForcingMap forced{
        {"O", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl}},
        {"W", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::onednn}},
        {"Zb", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl}},
        {"Z", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::ocl}},
    };

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::force_implementations(forced));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    auto prog = program::build_program(engine, build_cond_sum_topo(), cfg);
    const auto* rep = prog->get_inplace_conflict_report();
    ASSERT_NE(rep, nullptr);
    ASSERT_GE(rep->candidates, 1u) << rep->summary();
    ASSERT_EQ(rep->entries.size(), 1u) << rep->summary();
    EXPECT_EQ(rep->entries[0].writer_id, "W");
    EXPECT_EQ(rep->entries[0].why, war_downgrade_reason::node_unknown);
    EXPECT_NE(rep->entries[0].reasons & wr_ctrl_flow_reader, 0u) << rep->summary();
    EXPECT_TRUE(prog->get_node("W").get_port_binding(0).is_own_storage());

    // Verify numerical output matches pool-disabled reference topology (with conflict resolution off / sum disabled)
    ExecutionConfig ref_cfg = get_test_default_config(engine);
    ref_cfg.set_property(ov::intel_gpu::optimize_data(true));
    ref_cfg.set_property(ov::intel_gpu::enable_memory_pool(false));
    ref_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ref_cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    ref_cfg.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
    network net_opt(prog, 0);
    network net_ref(engine, build_cond_sum_topo(), ref_cfg);

    auto p_mem = engine.allocate_memory(pred_l, allocation_type::usm_host);
    {
        cldnn::mem_lock<int8_t, mem_lock_type::write> lk(p_mem, get_test_stream());
        lk[0] = 1;
    }
    get_test_stream().finish();
    auto m_ix = make_f16_mem(engine, f16_l, 1.0f, 0.0625f);
    auto m_else = make_f16_mem(engine, f16_l, -2.0f, 0.0f);
    auto m_fc = make_f16_mem(engine, f16_l, 0.5f, 0.0625f);
    for (auto* net_ptr : {&net_opt, &net_ref}) {
        net_ptr->set_input_data("pred", p_mem);
        net_ptr->set_input_data("ix", m_ix);
        net_ptr->set_input_data("in_else", m_else);
        net_ptr->set_input_data("in_fc", m_fc);
    }
    auto v_opt = read_f32_values(net_opt.execute().at("out").get_memory(), net_opt.get_stream());
    auto v_ref = read_f32_values(net_ref.execute().at("out").get_memory(), net_ref.get_stream());
    ASSERT_EQ(v_opt.size(), v_ref.size());
    for (size_t i = 0; i < v_opt.size(); ++i) {
        EXPECT_NEAR(v_opt[i], v_ref[i], 5e-2f) << "idx=" << i;
    }
#endif
}

// ==============================================================================================================================
// 8. P1-12 S1 per-program fault injection, Release observability property, parallel isolation, and blob v4 roundtrip / v3 reject
// ==============================================================================================================================
TEST(unified_inplace_uia2a, T_UIA2a_1_p1_12_fault_injection_per_program_isolation_and_property) {
    auto& engine = get_test_engine();
    const layout state_l{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx};

    auto make_state_topo = []() {
        topology t;
        t.add(input_layout("in", layout{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx}));
        t.add(read_value("rv", {}, "v_fault", {layout{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx}}));
        t.add(eltwise("s", {input_info("rv"), input_info("in")}, eltwise_mode::sum));
        t.add(assign("A", {input_info("s")}, "v_fault", layout{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx}));
        return t;
    };

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));

    // (a) Per-program fault injection: parallel compilation of p1 (fault injected) and p2 (clean) NEVER cross-consumes!
    auto p1 = program::build_program(engine, make_state_topo(), cfg, false, true);
    auto p2 = program::build_program(engine, make_state_topo(), cfg, false, true);
    for (auto* pr : {p1.get(), p2.get()}) {
        program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*pr);
        program_wrapper::apply_opt_pass<compile_graph>(*pr);
    }

#ifndef NDEBUG
    // In Debug: native fault injection MUST rethrow!
    p1->set_inplace_conflict_fault_for_test(true, /*force_release_fallback=*/false);
    EXPECT_THROW(program_wrapper::apply_opt_pass<refreeze_onednn_inplace_post_ops>(*p1), ov::Exception);

    // Re-create fresh p1 and test `force_release_fallback=true` concurrently with clean p2
    p1 = program::build_program(engine, make_state_topo(), cfg, false, true);
    program_wrapper::apply_opt_pass<prepare_buffer_fusing>(*p1);
    program_wrapper::apply_opt_pass<compile_graph>(*p1);
    p1->set_inplace_conflict_fault_for_test(true, /*force_release_fallback=*/true);
#else
    // In Release: native fault injection catches, logs once to std::cerr, downgrades all, and increments exception count!
    p1->set_inplace_conflict_fault_for_test(true, /*force_release_fallback=*/false);
#endif

    auto f1 = std::async(std::launch::async, [&]() {
        program_wrapper::apply_opt_pass<refreeze_onednn_inplace_post_ops>(*p1);
    });
    auto f2 = std::async(std::launch::async, [&]() {
        program_wrapper::apply_opt_pass<refreeze_onednn_inplace_post_ops>(*p2);
    });
    ASSERT_NO_THROW(f1.get());
    ASSERT_NO_THROW(f2.get());

    EXPECT_EQ(p1->get_inplace_analysis_exception_count(), 1u);
    ASSERT_NE(p1->get_inplace_conflict_report(), nullptr);
    EXPECT_EQ(p1->get_inplace_conflict_report()->analysis_exception, 1u);
    EXPECT_FALSE(p1->get_node("rv").can_be_optimized());  // downgraded by fallback!

    // p2 was completely unaffected by p1's per-program fault hook!
    EXPECT_EQ(p2->get_inplace_analysis_exception_count(), 0u);
    ASSERT_NE(p2->get_inplace_conflict_report(), nullptr);
    EXPECT_EQ(p2->get_inplace_conflict_report()->analysis_exception, 0u);
    EXPECT_TRUE(p2->get_node("rv").can_be_optimized());

    // (b) Verify ov::intel_gpu::inplace_analysis_exception_count RO property on ov::CompiledModel (works without debug caps!)
    {
        auto p0 = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto relu = std::make_shared<ov::op::v0::Relu>(p0);
        auto res = std::make_shared<ov::op::v0::Result>(relu);
        auto model = std::make_shared<ov::Model>(ov::ResultVector{res}, ov::ParameterVector{p0});

        ov::Core core;
        auto compiled = core.compile_model(model, "GPU");
        uint64_t exc_cnt = 999;
        ASSERT_NO_THROW(exc_cnt = compiled.get_property(ov::intel_gpu::inplace_analysis_exception_count));
        EXPECT_EQ(exc_cnt, 0u);
    }
}

TEST(unified_inplace_uia2a, T_UIA2a_1_blob_v3_rejected_and_v4_roundtrip_rebuilds_storage_graph) {
    EXPECT_GE(ov::intel_gpu::CompiledModel::runtime_requirements_version, 4u);  // UIA-3a-i raised it to 5; the v5 gate lives in unified_inplace_uia3a

    auto& engine = get_test_engine();
    const layout in_l{ov::PartialShape{1, 4, 2, 2}, data_types::f32, format::bfyx};

    topology topo;
    topo.add(input_layout("in0", in_l));
    topo.add(input_layout("in1", in_l));
    topo.add(activation("p0", input_info("in0"), activation_func::relu));
    topo.add(activation("p1", input_info("in1"), activation_func::abs));
    topo.add(concatenation("cat", {input_info("p0"), input_info("p1")}, 1));
    topo.add(reshape("view_r", input_info("cat"), tensor(1, 8, 4, 1)));
    topo.add(activation("out", input_info("view_r"), activation_func::relu));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    auto prog = program::build_program(engine, topo, cfg);

    // Export v4 program and reload -> verify _exec_mode, port_binding_specs, _exec_axis, and _storage_graph are rebuilt!
    membuf mem_buf;
    {
        std::ostream out_s(&mem_buf);
        BinaryOutputBuffer ob(out_s);
        ob.set_stream(&prog->get_stream());
        prog->save(ob);
    }
    auto loaded = std::make_shared<program>(engine, cfg);
    {
        std::istream in_s(&mem_buf);
        BinaryInputBuffer ib(in_s, engine);
        loaded->load(ib);
    }

    ASSERT_NE(loaded->get_exec_axis(), nullptr);
    EXPECT_TRUE(loaded->get_exec_axis()->valid());
    ASSERT_NE(loaded->get_storage_graph(), nullptr);

    const auto& l_p0 = loaded->get_node("p0");
    const auto& l_cat = loaded->get_node("cat");
    const auto& l_vr = loaded->get_node("view_r");
    EXPECT_EQ(l_cat.get_exec_mode(), exec_mode::noop_skip);
    EXPECT_EQ(l_vr.get_exec_mode(), exec_mode::noop_skip);
    EXPECT_EQ(l_p0.get_port_binding(0).anchor, provider_anchor::downstream_holder);
    EXPECT_EQ(l_p0.get_port_binding(0).holder_uid, static_cast<uint32_t>(l_cat.get_unique_id()));
    EXPECT_EQ(l_vr.get_port_binding(0).relation, alias_relation::view);

    const auto* cls_cat = loaded->get_storage_graph()->class_of(l_cat, 0);
    ASSERT_NE(cls_cat, nullptr);
    EXPECT_EQ(loaded->get_storage_graph()->class_of(l_p0, 0), cls_cat);
    EXPECT_EQ(loaded->get_storage_graph()->class_of(l_vr, 0), cls_cat);

    // Verify plugin v3 blob is rejected by v4 runtime_requirements_version check and recompiled cleanly
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 8});
    auto relu = std::make_shared<ov::op::v0::Relu>(param);
    auto res = std::make_shared<ov::op::v0::Result>(relu);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{res}, ov::ParameterVector{param});

    ov::Core core;
    auto compiled = core.compile_model(model, "GPU");
    std::stringstream blob_ss;
    compiled.export_model(blob_ss);
    std::string blob_bytes = blob_ss.str();

    // Locate serialized runtime_requirements_version == 4u in header and patch it to 3u -> import_model MUST reject!
    // Search first 4096 bytes for uint32_t(4) preceded/followed by runtime_requirements header fields:
    // Better yet, test via cache_dir where a corrupted/v3 header causes cache miss & clean recompile, OR test import_model with tampered version!
    bool found_and_rejected = false;
    for (size_t off = 0; off + sizeof(uint32_t) <= std::min<size_t>(blob_bytes.size(), 512); ++off) {
        uint32_t val = 0;
        std::memcpy(&val, blob_bytes.data() + off, sizeof(uint32_t));
        if (val == ov::intel_gpu::CompiledModel::runtime_requirements_version) {
            std::string patched = blob_bytes;
            const uint32_t v3 = ov::intel_gpu::CompiledModel::runtime_requirements_version - 1;  // an older descriptor (v4 after UIA-3a-i)
            std::memcpy(patched.data() + off, &v3, sizeof(uint32_t));
            std::stringstream in_ss(patched);
            try {
                auto imp = core.import_model(in_ss, "GPU");
                (void)imp;
            } catch (const std::exception& e) {
                if (std::string(e.what()).find("incompatible") != std::string::npos ||
                    std::string(e.what()).find("version") != std::string::npos) {
                    found_and_rejected = true;
                    break;
                }
            }
        }
    }
    EXPECT_TRUE(found_and_rejected) << "Expected v3 blob header to be rejected as incompatible with runtime_requirements_version == 4";
}
