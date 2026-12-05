// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-1a: runtime state machine consolidation, narrow slice (spec 20 r3.opus.3, sections 3.2, 3.6.1, 3.6.3, 3.6.4, I-U7, 7.1).
//
// Locked behaviours: the instance level cbo state, kernel_impl_params::_can_be_optimized (derived copy), flags / marker resets and the cross-round
// _allocation_done_by_other flag behave exactly like HEAD (82c23372d7). K15 prints a per-round trace (printed lines start with "[K15 ") and compares it
// with the golden strings captured on HEAD.
//
// Tests that need oneDNN GTEST_SKIP when it is not available (SKIP == uncovered).

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/variable_state.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/dynamic_quantize.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/kv_cache.hpp"
#include "intel_gpu/primitives/non_max_suppression.hpp"
#include "intel_gpu/primitives/permute.hpp"
#include "intel_gpu/primitives/read_value.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"
#include "primitive_inst_test_helper.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

// Golden traces captured on HEAD 82c23372d7 (before UIA-1a) by this test file.
#define UIA1A_GOLDEN_NMS "r0: nms=0/0 nms_gather=1/1 g0_a=0/0 g1_a=1/1 g2_a=0/0; r1: nms=0/0 nms_gather=1/1 g0_a=0/0 g1_a=1/1 g2_a=0/0; r2: nms=0/0 nms_gather=1/1 g0_a=0/0 g1_a=1/1 g2_a=0/0; r3: nms=0/0 nms_gather=1/1 g0_a=0/0 g1_a=1/1 g2_a=0/0; r4: nms=0/0 nms_gather=1/1 g0_a=0/0 g1_a=1/1 g2_a=0/0; r5: nms=0/0 nms_gather=1/1 g0_a=0/0 g1_a=1/1 g2_a=0/0; r6: nms=0/0 nms_gather=1/1 g0_a=0/0 g1_a=1/1 g2_a=0/0; r7: nms=0/0 nms_gather=1/1 g0_a=0/0 g1_a=1/1 g2_a=0/0; "
#define UIA1A_GOLDEN_RESHAPE "r0: P=0/0 r=1/1 U=0/0; r1: P=0/0 r=1/1 U=0/0; r2: P=0/0 r=1/1 U=0/0; r3: P=0/0 r=1/1 U=0/0; r4: P=0/0 r=1/1 U=0/0; r5: P=0/0 r=1/1 U=0/0; r6: P=0/0 r=1/1 U=0/0; "
#define UIA1A_GOLDEN_DQ "r0: P=0/0 dq=1/1 fc1_out=0/0 fc2_out=0/0; r1: P=0/0 dq=1/1 fc1_out=0/0 fc2_out=0/0; r2: P=0/0 dq=0/0 fc1_out=0/0 fc2_out=0/0; r3: P=0/0 dq=0/0 fc1_out=0/0 fc2_out=0/0; r4: P=0/0 dq=1/1 fc1_out=0/0 fc2_out=0/0; r5: P=0/0 dq=0/0 fc1_out=0/0 fc2_out=0/0; r6: P=0/0 dq=0/0 fc1_out=0/0 fc2_out=0/0; r7: P=0/0 dq=0/0 fc1_out=0/0 fc2_out=0/0; r8: P=0/0 dq=1/1 fc1_out=0/0 fc2_out=0/0; r9: P=0/0 dq=0/0 fc1_out=0/0 fc2_out=0/0; r10: P=0/0 dq=1/1 fc1_out=0/0 fc2_out=0/0; r11: P=0/0 dq=1/1 fc1_out=0/0 fc2_out=0/0; "
#define UIA1A_GOLDEN_KV "r0: concat=0/1; r1: concat=0/1; r2: concat=0/1; r3: concat=0/1; r4: concat=0/1; r5: concat=0/1; "
#define UIA1A_GOLDEN_KV_INPLACE "r0: concat=0/1; r1: concat=0/1; r2: concat=0/1; r3: concat=0/1; r4: concat=0/1; r5: concat=0/1; "
#define UIA1A_GOLDEN_K14 "r0 P.cbo=0 R.cbo=1 P.alloc=2; r1 P.cbo=1 R.cbo=1 P.alloc=2; r2 P.cbo=0 R.cbo=1 P.alloc=2; r3 P.cbo=1 R.cbo=1 P.alloc=2; r4 P.cbo=1 R.cbo=1 P.alloc=2; r5 P.cbo=0 R.cbo=1 P.alloc=2; r6 P.cbo=0 R.cbo=1 P.alloc=2; "

namespace {

void arm_fault(const char* id) {
#ifndef UIA1A_NO_FAULT_HOOK
    primitive_inst::arm_prepare_fault_for_test(id);
#else
    (void)id;
#endif
}

ExecutionConfig base_cfg(engine& eng) {
    ExecutionConfig c = get_test_default_config(eng);
    c.set_property(ov::intel_gpu::optimize_data(true));
    c.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    return c;
}

memory::ptr f32_mem(engine& e, const ov::PartialShape& ps, int seed) {
    auto m = e.allocate_memory(layout{ps, data_types::f32, format::bfyx});
    std::vector<float> v(m->get_layout().count());
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(static_cast<int>((i * 7 + seed * 13) % 23) - 11);
    }
    if (!v.empty()) {
        set_values(m, v);
    }
    return m;
}

std::vector<float> read_f32(const memory::ptr& m) {
    std::vector<float> r(m->get_layout().count());
    if (r.empty()) {
        return r;
    }
    mem_lock<float, mem_lock_type::read> lock(m, get_test_stream());
    for (size_t i = 0; i < r.size(); i++) {
        r[i] = lock[i];
    }
    return r;
}

// ------------------------------------------------------------------------------------------------------------------------------
// T-UIA1-N17 / N17b: _allocation_done_by_other is cross-round state (UIA-1 review N-17).
// in1..in3 -> P1(abs) P2(relu) P3(abs) -> C (axis 1, runtime in-place) -> A (relu, output).
// HEAD resets the flag only in rounds where the concat output shape changes. A reset at round entry, or a reset in every round after the
// !SHAPE_CHANGED early return is removed, makes the flag false in rounds of an unchanged shape. The flag is the observable (a reset flag makes the
// first predecessor that re-acquires memory allocate the holder again and makes predecessors zero the shared holder when the consumer needs a reset).
// ------------------------------------------------------------------------------------------------------------------------------
topology topo_concat3() {
    layout dyn4{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};
    topology t;
    t.add(input_layout("in1", dyn4));
    t.add(input_layout("in2", dyn4));
    t.add(input_layout("in3", dyn4));
    t.add(activation("P1", input_info("in1"), activation_func::abs));
    t.add(activation("P2", input_info("in2"), activation_func::relu));
    t.add(activation("P3", input_info("in3"), activation_func::abs));
    t.add(concatenation("C", {input_info("P1"), input_info("P2"), input_info("P3")}, 1));
    t.add(activation("A", input_info("C"), activation_func::relu));
    return t;
}

std::vector<float> ref_concat3(const std::vector<ov::Shape>& s, int seed) {
    std::vector<float> r;
    for (size_t k = 0; k < s.size(); ++k) {
        const size_t n = ov::shape_size(s[k]);
        for (size_t i = 0; i < n; ++i) {
            const float v = static_cast<float>(static_cast<int>((i * 7 + (seed + static_cast<int>(k)) * 13) % 23) - 11);
            r.push_back(k == 1 ? std::max(v, 0.f) : std::abs(v));
        }
    }
    for (auto& v : r) {
        v = std::max(v, 0.f);
    }
    return r;
}

void run_n17_rounds(const bool expect_skip_note) {
    (void)expect_skip_note;
    auto& eng = get_test_engine();
    auto topo = topo_concat3();
    auto net = get_network(eng, topo, base_cfg(eng), get_test_stream_ptr(), false);
    ASSERT_TRUE(net->get_primitive("C")->get_node().can_be_optimized());

    const std::vector<std::vector<ov::Shape>> rounds = {
        {{1, 4, 3, 2}, {1, 5, 3, 2}, {1, 3, 3, 2}},  // 0: first round, predecessors allocate the holder
        {{1, 4, 3, 2}, {1, 5, 3, 2}, {1, 3, 3, 2}},  // 1: same shapes
        {{1, 4, 3, 2}, {1, 5, 3, 2}, {1, 3, 3, 2}},  // 2: same shapes
        {{1, 2, 3, 2}, {1, 6, 3, 2}, {1, 4, 3, 2}},  // 3: new shapes (flag is reset by the shape change, then set again by the allocation)
        {{1, 2, 3, 2}, {1, 6, 3, 2}, {1, 4, 3, 2}},  // 4: same as 3
    };
    int seed = 1;
    for (size_t r = 0; r < rounds.size(); ++r, ++seed) {
        for (size_t k = 0; k < 3; ++k) {
            net->set_input_data("in" + std::to_string(k + 1), f32_mem(eng, ov::PartialShape(rounds[r][k]), seed + static_cast<int>(k)));
        }
        auto outs = net->execute();
        auto c = net->get_primitive("C");
        ASSERT_TRUE(c->can_be_optimized()) << "round " << r << ": the runtime in-place concat must stay active";
        EXPECT_EQ(read_f32(outs.at("A").get_memory()), ref_concat3(rounds[r], seed)) << "round " << r;
        // the observable: the flag set by the first allocating predecessor survives the rounds of an unchanged shape
        EXPECT_TRUE(PrimitiveInstTestHelper::get_allocation_done_by_other(c)) << "round " << r << ": _allocation_done_by_other must be cross-round state";
        for (const char* id : {"P1", "P2", "P3", "C", "A"}) {
            EXPECT_FALSE(PrimitiveInstTestHelper::get_update_shape_done_by_other(net->get_primitive(id))) << id << " round " << r;
        }
    }
}

}  // namespace

TEST(unified_inplace_uia1a, T_UIA1_N17_concat_alloc_flag_persists) {
    run_n17_rounds(false);
}

TEST(unified_inplace_uia1a, T_UIA1_N17b_concat_alloc_flag_persists_in_loop_body) {
    // A loop body network is executed by body_network->execute() once per iteration, i.e. the same per-round entry/exit protocol as a standalone
    // network (network::execute is the only place that resets). A dynamic loop whose body holds a runtime in-place concat was not constructed:
    // the body topology needs a dynamic concat of three predecessors inside loop_inst, which the unit infrastructure builds only with a loop
    // primitive and body program wiring that has no precedent here. Reported as uncovered, the standalone test above locks the same code path.
    GTEST_SKIP() << "loop body variant not constructed (uncovered); the standalone network variant T_UIA1_N17 covers the same network::execute protocol";
}

// ------------------------------------------------------------------------------------------------------------------------------
// ARG_UPDATE_REQUIRED persistence (I-U11): reset_flags() at the end of a round keeps it, execute() clears it only after the kernel really ran.
// ------------------------------------------------------------------------------------------------------------------------------
namespace {
topology topo_permute_skip() {
    topology t;
    t.add(input_layout("in1", layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}));
    t.add(permute("P", input_info("in1"), std::vector<uint16_t>{0, 2, 1, 3}));
    t.add(reorder("R", input_info("P"), format::bfyx, data_types::f32));
    return t;
}
}  // namespace

TEST(unified_inplace_uia1a, T_UIA1a_arg_update_required_is_persistent) {
    auto& eng = get_test_engine();
    auto topo = topo_permute_skip();
    auto net = get_network(eng, topo, base_cfg(eng), get_test_stream_ptr(), false);
    auto p = net->get_primitive("P");
    // round 0: P executes (dim 1 and 2 differ)
    net->set_input_data("in1", f32_mem(eng, ov::PartialShape{2, 3, 4, 5}, 1));
    net->execute();
    ASSERT_FALSE(p->can_be_optimized());
    p->set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
    // round 1: P is skipped (a unit dimension), the request has to survive the round
    net->set_input_data("in1", f32_mem(eng, ov::PartialShape{2, 1, 4, 5}, 2));
    net->execute();
    ASSERT_TRUE(p->can_be_optimized());
    EXPECT_TRUE(p->get_flag(ExecutionFlags::ARG_UPDATE_REQUIRED)) << "an optimized-out round must not consume the request";
    // the other flags are reset at the end of the round
    EXPECT_FALSE(p->get_flag(ExecutionFlags::SHAPE_CHANGED));
    EXPECT_FALSE(p->get_flag(ExecutionFlags::SKIP));
    // round 2: P executes again, the request is consumed by the kernel execution
    net->set_input_data("in1", f32_mem(eng, ov::PartialShape{2, 3, 4, 5}, 3));
    net->execute();
    ASSERT_FALSE(p->can_be_optimized());
    EXPECT_FALSE(p->get_flag(ExecutionFlags::ARG_UPDATE_REQUIRED));
}

// ------------------------------------------------------------------------------------------------------------------------------
// T-UIA1-N18: i8 dynamic_quantize runs after an injected exception (UIA-1 review N-18 / K-1-2). Nothing may be restored to the constructor value
// (noop_skip) on the exception path, flags and the shape-update marker are cleared, ARG_UPDATE_REQUIRED is kept.
// ------------------------------------------------------------------------------------------------------------------------------
namespace {
topology topo_dq(engine& eng) {
    auto w = eng.allocate_memory(layout{ov::PartialShape{128, 128}, data_types::u8, format::oiyx});
    std::vector<uint8_t> wv(128 * 128);
    for (size_t i = 0; i < wv.size(); ++i) {
        wv[i] = static_cast<uint8_t>((i * 5 + 3) % 17);
    }
    set_values(w, wv);
    auto sc = eng.allocate_memory(layout{ov::PartialShape{128}, data_types::f16, format::bfyx});
    std::vector<ov::float16> sv(128, ov::float16(0.05f));
    set_values(sc, sv);
    dynamic_quantize::Attributes attrs;
    attrs.group_sizes = {1, 128};
    attrs.quantization_dt = data_types::i8;
    attrs.scale_dt = data_types::f16;
    topology t;
    t.add(input_layout("in1", layout{ov::PartialShape{-1, 128}, data_types::f16, format::bfyx}));
    t.add(data("weights", w));
    t.add(data("scale", sc));
    t.add(activation("P", input_info("in1"), activation_func::relu));
    t.add(dynamic_quantize("dq", input_info("P"), attrs, 2, 128));
    for (const char* nm : {"fc1", "fc2"}) {
        auto fc = fully_connected(nm, input_info("dq", 0), "weights", "", "scale", "", input_info("dq", 1), input_info(""), input_info(""), data_types::f16, 2, 2);
        fc.decompression_zero_point_scalar = 8.0f;
        t.add(fc);
        t.add(reorder(std::string(nm) + "_out", input_info(nm), format::bfyx, data_types::f32));
    }
    return t;
}

ExecutionConfig dq_cfg(engine& e) {
    ExecutionConfig c = base_cfg(e);
    ov::intel_gpu::ImplementationDesc d = {format::bfyx, "", impl_types::onednn};
    c.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"fc1", d}, {"fc2", d}}));
    return c;
}

memory::ptr dq_input(engine& e, int batch, int r) {
    auto m = e.allocate_memory(layout{ov::PartialShape{batch, 128}, data_types::f16, format::bfyx});
    std::vector<ov::float16> v(m->get_layout().count());
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = ov::float16(static_cast<float>(static_cast<int>((i * 7 + r * 13) % 23) - 11) * 0.1f);
    }
    set_values(m, v);
    return m;
}

bool dq_available() {
#ifdef ENABLE_ONEDNN_FOR_GPU
    return get_test_engine().get_device_info().supports_immad;
#else
    return false;
#endif
}
}  // namespace

TEST(unified_inplace_uia1a, T_UIA1_N18_i8_dq_runs_after_injected_exception) {
    if (!dq_available()) {
        GTEST_SKIP() << "dynamic_quantize + FC requires oneDNN on an immad device (uncovered)";
    }
    auto& eng = get_test_engine();
    auto topo = topo_dq(eng);
    auto net = get_network(eng, topo, dq_cfg(eng), get_test_stream_ptr(), false);
    auto dq = net->get_primitive("dq");
    ASSERT_TRUE(dq->get_node().is_runtime_skippable());

    // round 0: batch 128 > threshold, dq executes (the decision is taken in update_shape of a shape change round only)
    net->set_input_data("in1", dq_input(eng, 128, 0));
    auto out0 = read_f32(net->execute().at("fc1_out").get_memory());
    ASSERT_FALSE(dq->can_be_optimized()) << "dq must execute for batch 128";

    // round 1: same input, an exception is injected into the prepare of dq (after upstream nodes were prepared)
    auto fc1 = net->get_primitive("fc1_out");
    fc1->set_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
    net->set_input_data("in1", dq_input(eng, 128, 0));
    arm_fault("dq");
    EXPECT_ANY_THROW(net->execute());
    arm_fault("");  // disarm in any case (one-shot, but keep the process clean when nothing consumed it)

    // exception path: the shape-update marker and SKIP are cleared, the change flags are re-raised (B-1), ARG_UPDATE_REQUIRED stays, nothing is restored to the ctor value
    for (const char* id : {"P", "dq", "fc1_out", "fc2_out"}) {
        auto inst = net->get_primitive(id);
        // UIA-fix B-1: the exception path re-raises the construction time "everything changed" state (a retry has to redo update_impl / realloc)
        EXPECT_TRUE(inst->get_flag(ExecutionFlags::SHAPE_CHANGED)) << id;
        EXPECT_TRUE(inst->get_flag(ExecutionFlags::IMPL_CHANGED)) << id;
        EXPECT_TRUE(inst->get_flag(ExecutionFlags::MEMORY_CHANGED)) << id;
        EXPECT_FALSE(inst->get_flag(ExecutionFlags::SKIP)) << id;
        EXPECT_FALSE(PrimitiveInstTestHelper::get_update_shape_done_by_other(inst)) << id;
    }
    EXPECT_TRUE(fc1->get_flag(ExecutionFlags::ARG_UPDATE_REQUIRED)) << "the exception path must keep the persistent request";
    EXPECT_FALSE(dq->can_be_optimized()) << "the exception path must not restore the constructor value (noop_skip) of dq";

    // round 2: same shape as round 0: dq must still execute (a restored noop_skip would make update_shape return early and skip dq)
    net->set_input_data("in1", dq_input(eng, 128, 0));
    auto out2 = read_f32(net->execute().at("fc1_out").get_memory());
    EXPECT_FALSE(dq->can_be_optimized());
    EXPECT_EQ(out0, out2);
}

// ------------------------------------------------------------------------------------------------------------------------------
// T-UIA1-K13: kv_cache must not be written through set_can_be_optimized (Debug assertion, spec 3.2 / K-1-3).
// ------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia1a, T_UIA1_K13_kv_cache_set_can_be_optimized_asserts) {
#ifdef NDEBUG
    GTEST_SKIP() << "Debug assertion only (NDEBUG build, uncovered)";
#else
    auto& engine = get_test_engine();
    auto input_lay = layout{ov::PartialShape{1, 32, 1, 128}, data_types::f32, format::bfyx};
    ov::op::util::VariableInfo info{ov::PartialShape{-1, 32, -1, 128}, data_types::f32, "v0"};
    auto input_kv_lay = layout{info.data_shape, info.data_type, format::bfyx};
    topology topology(input_layout("past", input_lay),
                      input_layout("present", input_lay),
                      read_value("kv_cache", {input_info("past")}, info.variable_id, {input_kv_lay}),
                      kv_cache("concat", {input_info("kv_cache"), input_info("present")}, info, 0, 0, false, false, false),
                      reorder("reorder", input_info("concat"), format::bfyx, data_types::f32));
    auto network = get_network(engine, topology, base_cfg(engine), get_test_stream_ptr(), false);
    auto kv = network->get_primitive("concat");
    EXPECT_ANY_THROW(kv->set_can_be_optimized(true));
    EXPECT_ANY_THROW(kv->set_can_be_optimized(false));
    // a regular node accepts the setter and the derived copy follows (non kv: both views are the same bit)
    auto rd = network->get_primitive("reorder");
    rd->set_can_be_optimized(true);
    EXPECT_TRUE(rd->can_be_optimized());
    EXPECT_TRUE(rd->get_impl_params()->_can_be_optimized);
    rd->set_can_be_optimized(false);
    EXPECT_FALSE(rd->can_be_optimized());
    EXPECT_FALSE(rd->get_impl_params()->_can_be_optimized);
#endif
}

// ------------------------------------------------------------------------------------------------------------------------------
// T-UIA1-K14: consumer decides output reorder, host allocation order. Dynamic producer P (permute, skipped on unit dimension rounds) feeding a
// reorder R that is skippable and a network output. Skip/execute alternate. HEAD behaviour lock: allocation type of P's output per round, cbo of P
// and R per round, outputs element wise equal to the host reference.
// ------------------------------------------------------------------------------------------------------------------------------
namespace {
std::vector<float> ref_permute_0213(const std::vector<float>& in, const ov::Shape& s) {
    std::vector<float> r(in.size());
    const size_t N = s[0], C = s[1], H = s[2], W = s[3];
    for (size_t n = 0; n < N; ++n)
        for (size_t c = 0; c < C; ++c)
            for (size_t h = 0; h < H; ++h)
                for (size_t w = 0; w < W; ++w)
                    r[((n * H + h) * C + c) * W + w] = in[((n * C + c) * H + h) * W + w];
    return r;
}
}  // namespace

TEST(unified_inplace_uia1a, T_UIA1_K14_consumer_decides_output_reorder_host_alloc) {
    auto& eng = get_test_engine();
    auto topo = topo_permute_skip();
    auto net = get_network(eng, topo, base_cfg(eng), get_test_stream_ptr(), false);
    const std::vector<ov::Shape> rounds = {{2, 3, 4, 5}, {2, 1, 4, 5}, {2, 3, 4, 5}, {2, 3, 1, 5}, {2, 1, 4, 5}, {2, 3, 4, 5}, {1, 3, 4, 5}};
    std::ostringstream trace;
    for (size_t r = 0; r < rounds.size(); ++r) {
        auto in = f32_mem(eng, ov::PartialShape(rounds[r]), static_cast<int>(r) + 1);
        const auto in_v = read_f32(in);
        net->set_input_data("in1", in);
        auto outs = net->execute();
        EXPECT_EQ(read_f32(outs.at("R").get_memory()), ref_permute_0213(in_v, rounds[r])) << "round " << r;
        auto p = net->get_primitive("P");
        auto rr = net->get_primitive("R");
        const auto pm = p->output_memory_ptr();
        trace << "r" << r << " P.cbo=" << p->can_be_optimized() << " R.cbo=" << rr->can_be_optimized() << " P.alloc="
              << (pm ? static_cast<int>(pm->get_allocation_type()) : -1) << "; ";
    }
    std::cout << "[K14 trace] " << trace.str() << std::endl;
#ifdef UIA1A_GOLDEN_K14
    EXPECT_EQ(trace.str(), UIA1A_GOLDEN_K14);
#endif
}

// ------------------------------------------------------------------------------------------------------------------------------
// T-UIA1-PA-stale-partitions: value changes with unchanged shape (MAX_CONTEXT_LEN / past_lens crossing a partition boundary). Not attempted:
// the paged_attention fixture (paged_attention_gpu_test.h, ocl_v2 and cm variants) and a device that selects the GENERATE path with
// partitions are needed. Recorded as uncovered; no code of the PA impl changed in UIA-1a.
// ------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia1a, T_UIA1_PA_stale_partitions) {
    GTEST_SKIP() << "PA GENERATE stale num_of_partitions reproduction not attempted in UIA-1a (needs the paged_attention fixture, uncovered)";
}

// ------------------------------------------------------------------------------------------------------------------------------
// T-UIA1-K15: per round, per bit trace of inst cbo and _impl_params->_can_be_optimized equals HEAD.
// ------------------------------------------------------------------------------------------------------------------------------
namespace {

struct trace_case {
    std::string name;
    topology topo;
    ExecutionConfig cfg;
    int rounds = 0;
    std::function<void(engine&, network&, int)> feed;
    std::vector<std::string> nodes;
};

std::string run_trace(engine& eng, trace_case& tc, std::function<void(network&)> after_build = nullptr) {
    auto net = get_network(eng, tc.topo, tc.cfg, get_test_stream_ptr(), false);
    if (after_build) {
        after_build(*net);
    }
    std::ostringstream os;
    for (int r = 0; r < tc.rounds; ++r) {
        tc.feed(eng, *net, r);
        net->execute();
        os << "r" << r << ":";
        for (const auto& id : tc.nodes) {
            auto inst = net->get_primitive(id);
            os << " " << id << "=" << inst->can_be_optimized() << "/" << inst->get_impl_params()->_can_be_optimized;
        }
        os << "; ";
    }
    return os.str();
}

void check_trace(const std::string& name, const std::string& trace, const char* golden) {
    std::cout << "[K15 " << name << "] " << trace << std::endl;
    if (golden != nullptr && golden[0] != 0) {
        EXPECT_EQ(trace, golden) << name;
    }
}

#ifndef UIA1A_GOLDEN_NMS
#define UIA1A_GOLDEN_NMS ""
#endif
#ifndef UIA1A_GOLDEN_RESHAPE
#define UIA1A_GOLDEN_RESHAPE ""
#endif
#ifndef UIA1A_GOLDEN_DQ
#define UIA1A_GOLDEN_DQ ""
#endif
#ifndef UIA1A_GOLDEN_KV
#define UIA1A_GOLDEN_KV ""
#endif
#ifndef UIA1A_GOLDEN_KV_INPLACE
#define UIA1A_GOLDEN_KV_INPLACE ""
#endif
}  // namespace

TEST(unified_inplace_uia1a, T_UIA1_K15_trace_nms_gather) {
    auto& eng = get_test_engine();
    auto mk1 = [&](float v) {
        auto m = eng.allocate_memory(layout(data_types::f32, format::bfyx, tensor(batch(1))));
        set_values(m, {v});
        return m;
    };
    trace_case tc;
    tc.name = "nms_gather";
    tc.topo.add(input_layout("boxes", layout{ov::PartialShape{1, -1, 4}, data_types::f32, format::bfyx}));
    tc.topo.add(input_layout("scores", layout{ov::PartialShape{1, 2, -1}, data_types::f32, format::bfyx}));
    tc.topo.add(data("num_per_class", mk1(3.f)));
    tc.topo.add(data("iou_threshold", mk1(0.4f)));
    tc.topo.add(data("score_threshold", mk1(0.4f)));
    tc.topo.add(reorder("reformat_boxes", input_info("boxes"), format::bfyx, data_types::f32));
    tc.topo.add(reorder("reformat_scores", input_info("scores"), format::bfyx, data_types::f32));
    auto nms = non_max_suppression("nms", input_info("reformat_boxes"), input_info("reformat_scores"), 40, false, true, "num_per_class", "iou_threshold",
                                   "score_threshold", "", "", "", 3);
    nms.output_data_types = {optional_data_type{}, optional_data_type{data_types::f32}, optional_data_type{}};
    nms.output_paddings = {padding(), padding(), padding()};
    tc.topo.add(nms);
    tc.topo.add(non_max_suppression_gather("nms_gather", {input_info("nms", 0), input_info("nms", 1), input_info("nms", 2)}, 3));
    const data_types dts[3] = {data_types::i32, data_types::f32, data_types::i32};
    for (size_t k = 0; k < 3; ++k) {
        const std::string s = "g" + std::to_string(k);
        tc.topo.add(reorder(s + "_a", input_info("nms_gather", static_cast<int>(k)), format::bfyx, data_types::f32));
        tc.topo.add(reorder(s + "_b", input_info("nms_gather", static_cast<int>(k)), format::bfyx, dts[k]));
    }
    tc.cfg = base_cfg(eng);
    static const std::vector<std::pair<int, bool>> rounds = {{6, false}, {6, true}, {10, false}, {10, true}, {10, false}, {4, true}, {8, false}, {8, false}};
    tc.rounds = static_cast<int>(rounds.size());
    tc.feed = [](engine& e, network& n, int r) {
        const auto s = rounds[static_cast<size_t>(r)];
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
    tc.nodes = {"nms", "nms_gather", "g0_a", "g1_a", "g2_a"};
    check_trace("nms_gather", run_trace(eng, tc), UIA1A_GOLDEN_NMS);
}

TEST(unified_inplace_uia1a, T_UIA1_K15_trace_dynamic_reshape) {
    auto& eng = get_test_engine();
    trace_case tc;
    tc.name = "dyn_reshape";
    tc.topo.add(input_layout("in1", layout{ov::PartialShape{-1, 4, 8}, data_types::f32, format::bfyx}));
    tc.topo.add(activation("P", input_info("in1"), activation_func::relu));
    tc.topo.add(reshape("r", input_info("P"), false, {-1, 8}, ov::PartialShape{-1, 8}, reshape::reshape_mode::base));
    tc.topo.add(activation("U", input_info("r"), activation_func::abs));
    tc.cfg = base_cfg(eng);
    static const std::vector<int> batches = {2, 2, 3, 3, 1, 4, 4};
    tc.rounds = static_cast<int>(batches.size());
    tc.feed = [](engine& e, network& n, int r) {
        n.set_input_data("in1", f32_mem(e, ov::PartialShape{batches[static_cast<size_t>(r)], 4, 8}, r + 1));
    };
    tc.nodes = {"P", "r", "U"};
    check_trace("dyn_reshape", run_trace(eng, tc), UIA1A_GOLDEN_RESHAPE);
}

TEST(unified_inplace_uia1a, T_UIA1_K15_trace_dynamic_quantize) {
    if (!dq_available()) {
        GTEST_SKIP() << "dynamic_quantize + FC requires oneDNN on an immad device (uncovered)";
    }
    auto& eng = get_test_engine();
    trace_case tc;
    tc.name = "dq";
    tc.topo = topo_dq(eng);
    tc.cfg = dq_cfg(eng);
    // batch <= 64: skipped, > 64 executed; the shape-unchanged rounds are (97,97) (128,128,128) (8,8)
    static const std::vector<int> batches = {8, 8, 97, 97, 16, 128, 128, 128, 64, 65, 8, 8};
    tc.rounds = static_cast<int>(batches.size());
    tc.feed = [](engine& e, network& n, int r) { n.set_input_data("in1", dq_input(e, batches[static_cast<size_t>(r)], r)); };
    tc.nodes = {"P", "dq", "fc1_out", "fc2_out"};
    check_trace("dq", run_trace(eng, tc), UIA1A_GOLDEN_DQ);
}

namespace {
// kv_cache with a variable. present has `len` tokens in every round; `past` is only the initializer of the (not yet set) variable.
std::string run_kv_trace(bool vary_len, const char* golden, const char* name) {
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{get_test_engine().get_device()});
    auto& engine = context->get_engine();
    auto past_lay = layout{ov::PartialShape{1, 32, 1, 128}, data_types::f32, format::bfyx};
    auto present_lay = layout{ov::PartialShape{1, 32, -1, 128}, data_types::f32, format::bfyx};
    ov::op::util::VariableInfo info{ov::PartialShape{-1, 32, -1, 128}, data_types::f32, "v0"};
    auto input_kv_lay = layout{info.data_shape, info.data_type, format::bfyx};
    topology topology(input_layout("past", past_lay),
                      input_layout("present", present_lay),
                      read_value("kv_cache", {input_info("past")}, info.variable_id, {input_kv_lay}),
                      kv_cache("concat", {input_info("kv_cache"), input_info("present")}, info, 2, 0, false, false, false),
                      reorder("reorder", input_info("concat"), format::bfyx, data_types::f32));
    auto network = get_network(engine, topology, base_cfg(engine), get_test_stream_ptr(), false);
    auto read_value_inst = network->get_primitive("kv_cache");
    auto kv_cache_inst = network->get_primitive("concat");
    ov::intel_gpu::VariableStateInfo var_info{info.variable_id, past_lay};
    var_info.m_release_variable_inst.emplace_back(std::dynamic_pointer_cast<memory_state::releasable_variable>(read_value_inst));
    var_info.m_release_variable_inst.emplace_back(std::dynamic_pointer_cast<memory_state::releasable_variable>(kv_cache_inst));
    auto variable = std::make_shared<ov::intel_gpu::VariableState>(var_info, context, network->get_shape_predictor());
    network->set_variable("v0", variable);

    std::ostringstream os;
    static const std::vector<int> lens_fixed = {1, 1, 1, 1, 1, 1};
    static const std::vector<int> lens_vary = {1, 2, 1, 3, 1, 1};
    const auto& lens = vary_len ? lens_vary : lens_fixed;
    for (size_t r = 0; r < lens.size(); ++r) {
        auto past = engine.allocate_memory(past_lay);
        set_random_values<float>(past);
        auto present = engine.allocate_memory(layout{ov::PartialShape{1, 32, lens[r], 128}, data_types::f32, format::bfyx});
        set_random_values<float>(present);
        network->set_input_data("past", past);
        network->set_input_data("present", present);
        network->execute();
        auto inst = network->get_primitive("concat");
        os << "r" << r << ": concat=" << inst->can_be_optimized() << "/" << inst->get_impl_params()->_can_be_optimized << "; ";
    }
    std::cout << "[K15 " << name << "] " << os.str() << std::endl;
    if (golden != nullptr && golden[0] != 0) {
        EXPECT_EQ(os.str(), golden) << name;
    }
    return os.str();
}
}  // namespace

// Both runtime write paths of the kv in-place state: the realloc path (present output allocated, variable set to it) and the in-place path
// (do_runtime_in_place_kv_cache). The trace prints inst cbo (must stay false for kv_cache) and the derived impl_params copy.
TEST(unified_inplace_uia1a, T_UIA1_K15_trace_kv_cache_growing) {
    const auto t = run_kv_trace(true, UIA1A_GOLDEN_KV, "kv_vary");
    EXPECT_NE(t.find("concat="), std::string::npos);
}

TEST(unified_inplace_uia1a, T_UIA1_K15_trace_kv_cache_steady) {
    const auto t = run_kv_trace(false, UIA1A_GOLDEN_KV_INPLACE, "kv_fixed");
    EXPECT_NE(t.find("concat="), std::string::npos);
}
