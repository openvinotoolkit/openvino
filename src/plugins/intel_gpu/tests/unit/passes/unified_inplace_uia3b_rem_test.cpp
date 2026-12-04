// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-3b-rem (design 25, r2 + orchestrator ruling R2-1).
//
// S-A1: death_inf has one source (is_user_visible_tensor / storage_class::user_visible) and OUTPUT_DOMAIN classes that are pure in-place concat
//       holder classes with static members and readers are promoted with an infinite death point.
//   OD1   holder with a cbo Result view is promoted, request interval has death_inf, slots carry the root uid
//   OD2a  holder that is itself an output is not promoted
//   OD2b  holder that becomes an output through mutable_data is not promoted
//   OD3   legacy mode and unified_pool + OOOQ: nothing is promoted
//   OD4/OD9 (pipeline / plugin level): NOT constructible, see the note at the end of this file
//   OD5   non-Result port of an output node has a finite death point (the node-wide `is_output()` source is gone)
//   OD6   a tensor born after the holder never gets an interval disjoint from the holder (death_inf)
//   OD7   a runtime skippable member keeps the class out of the pool
//   OD8   sum class and mixed (concat + sum) class with an output view keep rj_storage_class
//   OC3   (DISABLED) concat slot predecessor carrying the output mark through mutable_data
//   R2-1  a user visible slot predecessor (not reachable over view edges) is rejected by the predicate
//
// S-B4 (design 25 r2 section 4): one admission function (class_admission_reject_mask), mixed (concat + sum) classes in unified_active
//   MX0   pure classes: merged == forced holder / sum view == the old function names; the rs-reader rule differs per kind
//   MX1   hand mixed class (hypothetical sum edge): admitted in unified_active; MX1b cascaded in-place concats (R3p at any depth) and the negatives
//   MX1c  a static runtime skippable reader keeps a mixed class out (union rule)
//   MX2   a mixed class stays rejected outside unified_active (legacy switches, unified_pool + OOOQ)
//   MX5   a class with a MAY_INPLACE (mul) member is rejected (white-box kind check; the real mul class needs a oneDNN post-op, see the report)
//   MX7   L3 (materialize_class_restrictions) does not depend on the order of the promoted classes
#include "test_utils.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "alias_analysis.h"
#include "class_level_memory_dependencies.h"
#include "exec_axis.h"
#include "inplace_proposal_guard.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/arg_max_min.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/mutable_data.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"
#include "program_node.h"
#include "program_wrapper.h"

using namespace cldnn;
using namespace ::tests;
using ov::intel_gpu::MemoryOptMode;

#define REQUIRE_OCL_RM(eng)                                                                 \
    if ((eng).type() != engine_types::ocl || (eng).runtime_type() != runtime_types::ocl) { \
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered on this engine)"; \
    }

namespace {

layout f32_l(const ov::PartialShape& s = ov::PartialShape{1, 16, 32, 32}) {
    return layout{s, data_types::f32, format::bfyx};
}

ExecutionConfig cfg_of(engine& eng, MemoryOptMode mode, const std::vector<std::string>& outs, QueueTypes q = QueueTypes::in_order) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(false));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(q));
    if (q == QueueTypes::out_of_order) {
        config.set_user_property(ov::intel_gpu::use_onednn(false));   // oneDNN forces in_order
    }
    config.set_property(ov::intel_gpu::memory_optimization_mode(mode));
    if (!outs.empty()) {
        config.set_property(ov::intel_gpu::custom_outputs(outs));
    }
    return config;
}

program::ptr make_hand(engine& eng, const topology& t, MemoryOptMode mode, const std::vector<std::string>& outs, QueueTypes q = QueueTypes::in_order) {
    auto prog = program::build_program(eng, t, cfg_of(eng, mode, outs, q), false, /*no_optimizations=*/true, false);
    for (auto* n : prog->get_processing_order()) {
        n->get_output_layouts(false);
        n->set_unique_id();
    }
    return prog;
}

void force_order(program& prog, const std::vector<primitive_id>& ids) {
    auto& po = prog.get_processing_order();
    for (size_t i = ids.size() - 1; i-- > 0;) {
        auto& node = prog.get_node(ids[i]);
        auto& next = prog.get_node(ids[i + 1]);
        po.erase(&node);
        po.insert(&next, &node);
    }
}

// what the post-optimize pipeline does at the end: frozen exec axis and storage graph (a hand graph has none)
void install_storage(program& prog) {
    prog.set_exec_axis(std::make_unique<exec_axis>(exec_axis::build(prog)));
    const auto mag = mutable_alias_graph::build(prog);
    prog.set_storage_graph(std::make_unique<storage_graph>(storage_graph::build(prog, mag, *prog.get_exec_axis())));
}

void make_concat_inplace(program& prog, const std::string& id) {
    auto& c = prog.get_node(id);
    c.can_be_optimized(true);
    ASSERT_TRUE(inplace_proposal_guard::propose_concat_slots(c, binding_certainty::must_alias));
}

void make_view(program& prog, const std::string& id) {
    auto& v = prog.get_node(id);
    v.can_be_optimized(true);
    ASSERT_TRUE(inplace_proposal_guard::propose_view(v, 0, 0, binding_certainty::must_alias, offset_mode::zero));
}

// in1 -> P1 --+
//             C (axis 1) -> R (reorder, cbo view, Result)
// in2 -> P2 --+      in3 -> Z -> Y (born after the Result)
topology holder_with_output_view() {
    topology t;
    t.add(input_layout("in1", f32_l()));
    t.add(input_layout("in2", f32_l()));
    t.add(input_layout("in3", f32_l()));
    t.add(activation("P1", input_info("in1"), activation_func::relu));
    t.add(activation("P2", input_info("in2"), activation_func::abs));
    t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
    t.add(reorder("R", input_info("C"), format::bfyx, data_types::f32));   // the Result reorder: the only kind of node that may be an output view
    t.add(activation("Z", input_info("in3"), activation_func::relu));
    t.add(activation("Y", input_info("Z"), activation_func::abs));
    return t;
}

const std::vector<primitive_id> kOrder = {"in1", "in2", "in3", "P1", "P2", "C", "R", "Z", "Y"};

program::ptr build_od(engine& eng, MemoryOptMode mode, const std::vector<std::string>& outs, QueueTypes q = QueueTypes::in_order,
                      bool view_r = true, bool concat_inplace = true) {
    auto prog = make_hand(eng, holder_with_output_view(), mode, outs, q);
    if (concat_inplace) {
        make_concat_inplace(*prog, "C");
    }
    if (view_r) {
        make_view(*prog, "R");
    }
    force_order(*prog, kOrder);
    install_storage(*prog);
    return prog;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// OD1
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b_rem, OD1_output_domain_holder_promoted_with_death_inf) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto prog = build_od(eng, MemoryOptMode::unified_pool, {"R", "Y"});
    const auto* sg = prog->get_storage_graph();
    ASSERT_NE(sg, nullptr);
    ASSERT_TRUE(sg->unified_active());
    auto& C = prog->get_node("C");
    const auto* c = sg->class_of(C, 0);
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(c->root_node, &C);
    ASSERT_EQ(c->get_placement(), placement::OUTPUT_DOMAIN) << "precondition: the Result view puts the holder class in the output domain";
    ASSERT_GE(c->members.size(), 4u) << "holder, two slots and the view";
    EXPECT_EQ(class_level::unified_storage_gate(*prog, &C, 0), 0u);

    program_wrapper::prepare_memory_dependencies(*prog);
    const uint32_t c_uid = static_cast<uint32_t>(C.get_unique_id());
    EXPECT_TRUE(C.is_pool_class_root());
    EXPECT_EQ(C.get_alias_pool_root_uid(), c_uid);
    for (const char* id : {"P1", "P2"}) {
        EXPECT_EQ(prog->get_node(id).get_alias_pool_root_uid(), c_uid) << id;
    }
    const auto rq = sg->make_output_request(C, 0);
    ASSERT_TRUE(rq.interval.valid);
    EXPECT_TRUE(rq.interval.death_inf) << "the pool must never reuse the block of a class with a user visible member";
    EXPECT_TRUE(c->user_visible());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// OD2a / OD2b: the root is (or becomes) an output
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b_rem, OD2a_holder_that_is_an_output_is_not_promoted) {
    // not reachable in the pipeline: concat_in_place_optimization::match rejects an output concat (prepare_buffer_fusing). Forced by hand.
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto prog = build_od(eng, MemoryOptMode::unified_pool, {"C", "Y"}, QueueTypes::in_order, /*view_r=*/false);
    ASSERT_TRUE(prog->get_node("C").is_output());
    auto& C = prog->get_node("C");
    const auto* c = prog->get_storage_graph()->class_of(C, 0);
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(c->get_placement(), placement::OUTPUT_DOMAIN);
    EXPECT_FALSE(class_level::output_domain_promotable(*prog, c->get_placement(), c->fallback, &C, 0));
    EXPECT_NE(class_level::unified_storage_gate(*prog, &C, 0), 0u);
    program_wrapper::prepare_memory_dependencies(*prog);
    EXPECT_FALSE(C.is_pool_class_root());
}

TEST(unified_inplace_uia3b_rem, OD2b_holder_made_output_by_mutable_data_is_not_promoted) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto t = holder_with_output_view();
    t.add(mutable_data("md", {input_info("C")}, eng.allocate_memory(f32_l(ov::PartialShape{1, 32, 32, 32}))));
    auto prog = make_hand(eng, t, MemoryOptMode::unified_pool, {"R", "Y", "md"});
    make_concat_inplace(*prog, "C");
    make_view(*prog, "R");
    force_order(*prog, {"in1", "in2", "in3", "P1", "P2", "C", "R", "md", "Z", "Y"});
    install_storage(*prog);
    auto& C = prog->get_node("C");
    ASSERT_TRUE(program_helpers::is_or_becomes_output(C)) << "precondition: the output mark reaches C through the mutable_data user";
    const auto* c = prog->get_storage_graph()->class_of(C, 0);
    ASSERT_NE(c, nullptr);
    EXPECT_FALSE(class_level::output_domain_promotable(*prog, c->get_placement(), c->fallback, &C, 0));
    EXPECT_NE(class_level::unified_storage_gate(*prog, &C, 0), 0u);
    program_wrapper::prepare_memory_dependencies(*prog);
    EXPECT_FALSE(C.is_pool_class_root());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// OD3: nothing changes outside unified_active
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b_rem, OD3_legacy_and_unified_oooq_promote_nothing) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    {
        auto prog = build_od(eng, MemoryOptMode::legacy, {"R", "Y"});
        EXPECT_FALSE(prog->get_storage_graph()->unified_active());
        program_wrapper::prepare_memory_dependencies(*prog);
        for (auto* n : prog->get_processing_order()) {
            EXPECT_FALSE(n->is_pool_class_root()) << "legacy: " << n->id();
            EXPECT_FALSE(n->has_alias_pool_root()) << "legacy: " << n->id();
        }
    }
    {
        auto prog = build_od(eng, MemoryOptMode::unified_pool, {"R", "Y"}, QueueTypes::out_of_order);
        ASSERT_EQ(prog->get_config().get_queue_type(), QueueTypes::out_of_order);
        EXPECT_FALSE(prog->get_storage_graph()->unified_active());
        auto& C = prog->get_node("C");
        const auto* c = prog->get_storage_graph()->class_of(C, 0);
        ASSERT_NE(c, nullptr);
        EXPECT_FALSE(class_level::output_domain_promotable(*prog, c->get_placement(), c->fallback, &C, 0)) << "needs unified_active";
        program_wrapper::prepare_memory_dependencies(*prog);
        for (auto* n : prog->get_processing_order()) {
            EXPECT_FALSE(n->is_pool_class_root()) << "oooq: " << n->id();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// OD5: one death_inf source, per port
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b_rem, OD5_non_result_port_of_an_output_node_has_a_finite_death_point) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto input_mem = eng.allocate_memory({data_types::f32, format::bfyx, {2, 4, 2, 2}});
    auto top_k_input = eng.allocate_memory({data_types::f32, format::bfyx, {1, 1, 1, 1}});
    topology t;
    t.add(input_layout("in", input_mem->get_layout()));
    t.add(cldnn::data("const", {top_k_input}));
    auto arg = arg_max_min("x", {input_info("in"), input_info("const")}, ov::op::TopKMode::MAX, 2, 0, ov::op::TopKSortType::SORT_VALUES, false, false,
                           data_types::f32, 2);
    arg.output_paddings = {padding(), padding()};
    arg.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
    t.add(arg);
    t.add(activation("Q", input_info("x", 1), activation_func::abs));
    t.add(activation("O1", input_info("Q"), activation_func::relu));
    auto prog = make_hand(eng, t, MemoryOptMode::unified_pool, {"x", "O1"});
    force_order(*prog, {"in", "const", "x", "Q", "O1"});
    install_storage(*prog);
    auto& x = prog->get_node("x");
    ASSERT_EQ(x.get_outputs_count(), 2u);
    ASSERT_TRUE(x.is_output_port(0));
    ASSERT_FALSE(x.is_output_port(1)) << "precondition: only port 0 is a Result";
    const auto* sg = prog->get_storage_graph();
    const auto* k0 = sg->class_of(x, 0);
    const auto* k1 = sg->class_of(x, 1);
    ASSERT_NE(k0, nullptr);
    ASSERT_NE(k1, nullptr);
    ASSERT_NE(k0, k1);
    ASSERT_TRUE(k0->class_iv.valid);
    ASSERT_TRUE(k1->class_iv.valid);
    EXPECT_TRUE(k0->class_iv.death_inf);
    EXPECT_FALSE(k1->class_iv.death_inf) << "port 1 is not visible to the user: the node-wide is_output() must not make it immortal";
    EXPECT_EQ(k0->user_visible(), k0->class_iv.death_inf);
    EXPECT_EQ(k1->user_visible(), k1->class_iv.death_inf);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// OD6: a later tensor conflicts with the promoted holder
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b_rem, OD6_later_tensor_always_overlaps_the_output_domain_root) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto prog = build_od(eng, MemoryOptMode::unified_pool, {"R", "Y"});
    program_wrapper::prepare_memory_dependencies(*prog);
    auto& C = prog->get_node("C");
    ASSERT_TRUE(C.is_pool_class_root());
    const auto* sg = prog->get_storage_graph();
    const auto rc = sg->make_output_request(C, 0);
    const auto rz = sg->make_output_request(prog->get_node("Z"), 0);
    const auto ry = sg->make_output_request(prog->get_node("Y"), 0);
    ASSERT_TRUE(rc.interval.valid && rz.interval.valid && ry.interval.valid);
    EXPECT_TRUE(rc.interval.overlaps(rz.interval)) << "Z runs after birth(C): it must not share the block";
    EXPECT_TRUE(rc.interval.overlaps(ry.interval));
    EXPECT_FALSE(rz.interval.death_inf);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// OD7: dynamic / runtime skippable members and readers keep the class out
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b_rem, OD7_runtime_skippable_member_is_not_promoted) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    for (const char* skippable : {"R", "P1"}) {
        SCOPED_TRACE(skippable);
        auto t = holder_with_output_view();
        auto prog = make_hand(eng, t, MemoryOptMode::unified_pool, {"R", "Y"});
        make_concat_inplace(*prog, "C");
        make_view(*prog, "R");
        prog->get_node(skippable).set_runtime_skippable(true);
        force_order(*prog, kOrder);
        install_storage(*prog);
        auto& C = prog->get_node("C");
        const auto* c = prog->get_storage_graph()->class_of(C, 0);
        ASSERT_NE(c, nullptr);
        if (c->get_placement() != placement::OUTPUT_DOMAIN) {
            GTEST_SKIP() << "the storage graph already rejects this form (placement " << static_cast<int>(c->get_placement()) << ")";
        }
        EXPECT_FALSE(class_level::output_domain_promotable(*prog, c->get_placement(), c->fallback, &C, 0));
        EXPECT_NE(class_level::unified_storage_gate(*prog, &C, 0), 0u);
        program_wrapper::prepare_memory_dependencies(*prog);
        EXPECT_FALSE(C.is_pool_class_root());
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// OD8: sum class and mixed class stay rejected
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b_rem, OD8_sum_class_with_output_view_keeps_rj_storage_class) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    topology t;
    t.add(input_layout("in", f32_l()));
    t.add(input_layout("in2", f32_l()));
    t.add(activation("R0", input_info("in"), activation_func::relu));
    t.add(eltwise("W", {input_info("R0"), input_info("in2")}, eltwise_mode::sum));
    t.add(reorder("V", input_info("W"), format::bfyx, data_types::f32));
    auto prog = make_hand(eng, t, MemoryOptMode::unified_pool, {"V"});
    ASSERT_TRUE(inplace_proposal_guard::propose_overwrite(prog->get_node("W"), 0, 0, binding_certainty::must_alias));
    make_view(*prog, "V");
    force_order(*prog, {"in", "in2", "R0", "W", "V"});
    install_storage(*prog);
    auto& R0 = prog->get_node("R0");
    const auto* c = prog->get_storage_graph()->class_of(R0, 0);
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(c->get_placement(), placement::OUTPUT_DOMAIN);
    bool has_inplace = false;
    for (const auto& m : c->members) {
        has_inplace = has_inplace || m.kind == alias_kind::MUST_INPLACE || m.kind == alias_kind::MAY_INPLACE;
    }
    ASSERT_TRUE(has_inplace) << "precondition: the sum edge is in the class";
    EXPECT_FALSE(class_level::output_domain_promotable(*prog, c->get_placement(), c->fallback, &R0, 0));
    EXPECT_EQ(class_level::unified_storage_gate(*prog, &R0, 0), class_level::rj_storage_class);
}

TEST(unified_inplace_uia3b_rem, OD8b_mixed_class_with_sum_and_output_view_keeps_rj_storage_class) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto t = holder_with_output_view();
    t.add(input_layout("in4", f32_l(ov::PartialShape{1, 32, 32, 32})));
    t.add(eltwise("W", {input_info("C"), input_info("in4")}, eltwise_mode::sum));
    t.add(reorder("V", input_info("W"), format::bfyx, data_types::f32));
    auto prog = make_hand(eng, t, MemoryOptMode::unified_pool, {"V", "Y"});
    make_concat_inplace(*prog, "C");
    ASSERT_TRUE(inplace_proposal_guard::propose_overwrite(prog->get_node("W"), 0, 0, binding_certainty::must_alias));
    make_view(*prog, "V");
    force_order(*prog, {"in1", "in2", "in3", "in4", "P1", "P2", "C", "R", "W", "V", "Z", "Y"});
    install_storage(*prog);
    auto& C = prog->get_node("C");
    const auto* c = prog->get_storage_graph()->class_of(C, 0);
    ASSERT_NE(c, nullptr);
    ASSERT_EQ(c->get_placement(), placement::OUTPUT_DOMAIN);
    bool has_inplace = false, has_slot = false;
    for (const auto& m : c->members) {
        has_inplace = has_inplace || m.kind == alias_kind::MUST_INPLACE || m.kind == alias_kind::MAY_INPLACE;
        has_slot = has_slot || m.kind == alias_kind::MUST_SUBREGION;
    }
    ASSERT_TRUE(has_inplace && has_slot) << "precondition: concat slots and the sum edge share one class";
    EXPECT_FALSE(class_level::output_domain_promotable(*prog, c->get_placement(), c->fallback, &C, 0));
    EXPECT_EQ(class_level::unified_storage_gate(*prog, &C, 0), class_level::rj_storage_class);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// R2-1: user visible slot predecessor (OC-3 form)
// ---------------------------------------------------------------------------------------------------------------------------------------------------
namespace {
// P1 is a slot of C and carries the output mark through a mutable_data user (the mark propagates to P1 after the concat decision)
program::ptr build_oc3(engine& eng) {
    auto t = holder_with_output_view();
    t.add(mutable_data("md", {input_info("P1")}, eng.allocate_memory(f32_l())));
    auto prog = make_hand(eng, t, MemoryOptMode::unified_pool, {"R", "Y", "md"});
    make_concat_inplace(*prog, "C");
    make_view(*prog, "R");
    force_order(*prog, {"in1", "in2", "in3", "P1", "P2", "md", "C", "R", "Z", "Y"});
    install_storage(*prog);
    return prog;
}
}  // namespace

TEST(unified_inplace_uia3b_rem, R2_1_user_visible_slot_predecessor_is_not_promoted) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto prog = build_oc3(eng);
    auto& C = prog->get_node("C");
    auto& P1 = prog->get_node("P1");
    ASSERT_TRUE(is_user_visible_tensor(P1, 0)) << "precondition: the output mark sits on the slot predecessor";
    ASSERT_FALSE(program_helpers::is_or_becomes_output(C));
    const auto* c = prog->get_storage_graph()->class_of(C, 0);
    ASSERT_NE(c, nullptr);
    if (c->get_placement() != placement::OUTPUT_DOMAIN) {
        GTEST_SKIP() << "the storage graph already rejects this form (placement " << static_cast<int>(c->get_placement()) << ")";
    }
    EXPECT_FALSE(class_level::output_domain_promotable(*prog, c->get_placement(), c->fallback, &C, 0))
        << "R2-1: the plugin rebinds only {P1}; the concat would read stale data";
    EXPECT_NE(class_level::unified_storage_gate(*prog, &C, 0), 0u);
    program_wrapper::prepare_memory_dependencies(*prog);
    EXPECT_FALSE(C.is_pool_class_root());
}

// OC-3 (LEGACY defect, registered, not fixed): the same graph in legacy mode. The plugin rebinding chain of P1 is {P1} (P1 is not a cbo node), so
// after the user buffer is bound to P1 the concat reads the slot of its own holder block, which P1 no longer writes. Needs a plugin level
// reproduction (two inferences with set_output on the mutable_data output); not reproducible with the unit network API alone.
TEST(unified_inplace_uia3b_rem, DISABLED_OC3_slot_predecessor_with_output_mark_is_rebound_alone) {
    auto& eng = get_test_engine();
    auto prog = build_oc3(eng);
    (void)prog;
    FAIL() << "OC-3: P1 (slot of an in-place concat) also feeds a mutable_data Result; the output chain contains only P1, the holder keeps the old "
              "block and the concat reads stale slot data after set_output_memory. Reproduce through ov::Core with a user output tensor.";
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Note on OD4 / OD9 (design 25 r2): the pipeline never produces the promoted form. Probed with an output reorder of the concat, an output reshape and
// a reshape followed by an output reorder, in unified_pool and with optimize_data: the Result is always a compute node (reorder / reshape with
// is_output() is not an optimizable view), the concat holder stays a plain POOL class (already admitted before S-A1) and no concat class ever
// contains a user visible cbo view. The OUTPUT_DOMAIN holder form only exists in hand graphs (above), which have no implementations and cannot be
// executed, so the end-to-end comparison (OD4) and the two-request plugin test (OD9, invariant I-A1-3) have no runnable model. Not covered.

// ===================================================================================================================================================
// S-A2
// ===================================================================================================================================================
namespace {

ExecutionConfig net_cfg(engine& eng, MemoryOptMode mode, QueueTypes q = QueueTypes::in_order) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(q));
    if (q == QueueTypes::out_of_order) {
        config.set_user_property(ov::intel_gpu::use_onednn(false));
    }
    config.set_property(ov::intel_gpu::memory_optimization_mode(mode));
    return config;
}

// in -> A -> W (Result);  V = abs(W);  U = sum(in, V) (Result): `in` is read again after W has run. U reads `in` together with V (not W), so
// basic_memory_dependencies adds no dependency-pair restriction (W, in); skipped_branch_memory_dependencies restricts `in` with every node between
// it and its last user, so legacy answers false here without the interval term.
topology first_node_gap_topology(bool late_reader) {
    topology t;
    t.add(input_layout("in", f32_l(ov::PartialShape{1, 4, 8, 8})));
    t.add(activation("A", input_info("in"), activation_func::abs));
    t.add(activation("W", input_info("A"), activation_func::relu));
    if (late_reader) {
        t.add(activation("V", input_info("W"), activation_func::abs));
        t.add(eltwise("U", {input_info("in"), input_info("V")}, eltwise_mode::sum));
    }
    return t;
}

topology writer_reads_input_topology() {
    topology t;
    t.add(input_layout("in", f32_l(ov::PartialShape{1, 4, 8, 8})));
    t.add(activation("W", input_info("in"), activation_func::relu));
    return t;
}

// in -> p2 -> q -> x (2 outputs) ;  h = concat(x:1, p2) (slot of h, MO-i form, never executed);  W = sum(x:1, x:0) is the Result
// x runs after the only reader of `in` (p2), but port 1 of x lives in the class of the holder h, which is born at p2.
topology two_port_topology(engine& eng) {
    auto top_k_input = eng.allocate_memory({data_types::f32, format::bfyx, {1, 1, 1, 1}});
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{2, 4, 2, 2}, data_types::f32, format::bfyx}));
    t.add(cldnn::data("const", {top_k_input}));
    t.add(activation("p2", input_info("in"), activation_func::abs));
    t.add(activation("q", input_info("p2"), activation_func::relu));
    auto arg = arg_max_min("x", {input_info("q"), input_info("const")}, ov::op::TopKMode::MAX, 2, 0, ov::op::TopKSortType::SORT_VALUES, false, false,
                           data_types::f32, 2);
    arg.output_paddings = {padding(), padding()};
    arg.output_data_types = {optional_data_type{data_types::f32}, optional_data_type{data_types::f32}};
    t.add(arg);
    t.add(concatenation("h", {input_info("x", 1), input_info("p2")}, 1, data_types::f32));
    t.add(activation("H2", input_info("h"), activation_func::relu));   // keeps the concat alive; Result together with W
    t.add(eltwise("W", {input_info("x", 1), input_info("x", 0)}, eltwise_mode::sum));
    return t;
}

}  // namespace

namespace {
// Builds the program of first_node_gap_topology through the pipeline, optionally erases the restriction pair (W, in) from both nodes (what the
// first node gap of oooq_memory_dependencies would leave behind for a reader that no other pass covers), and wraps it into a network.
std::unique_ptr<network> gap_network(engine& eng, MemoryOptMode mode, bool erase_restriction) {
    auto cfg = net_cfg(eng, mode);
    cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"W", "U"}));
    auto prog = program::build_program(eng, first_node_gap_topology(true), cfg);
    if (erase_restriction) {
        const auto uid_in = static_cast<uint32_t>(prog->get_node("in").get_unique_id());
        const auto uid_w = static_cast<uint32_t>(prog->get_node("W").get_unique_id());
        for (const auto& pr : {std::make_pair("W", uid_in), std::make_pair("in", uid_w)}) {
            auto& v = const_cast<std::vector<uint32_t>&>(prog->get_node(pr.first).get_memory_dependencies());
            v.erase(std::remove(v.begin(), v.end(), pr.second), v.end());
        }
    }
    return std::make_unique<network>(prog, 0);
}
}  // namespace

TEST(unified_inplace_uia3b_rem, MA1_without_the_restriction_unified_and_legacy_answer_alike_K5_gap_is_open) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    // as built: the restriction exists (skipped_branch_memory_dependencies), both modes answer false
    EXPECT_FALSE(gap_network(eng, MemoryOptMode::legacy, false)->may_alias("W", "in"));
    EXPECT_FALSE(gap_network(eng, MemoryOptMode::unified_pool, false)->may_alias("W", "in"));
    // restriction removed (the first node gap of oooq_memory_dependencies, K5): neither mode has another guard
    auto legacy = gap_network(eng, MemoryOptMode::legacy, true);
    auto uni = gap_network(eng, MemoryOptMode::unified_pool, true);
    ASSERT_TRUE(uni->get_program()->get_storage_graph()->unified_active());
    ASSERT_FALSE(legacy->get_program()->get_node("W").has_memory_dependency(
        static_cast<uint32_t>(legacy->get_program()->get_node("in").get_unique_id())))
        << "precondition: the restriction pair is gone";
    // MA1b: characterization, not a requirement. U still reads `in` after W wrote the buffer, yet legacy relies on the restriction alone.
    EXPECT_TRUE(legacy->may_alias("W", "in")) << "MA1b: legacy has no second guard once the restriction is missing (defect K5 class); when that is fixed this "
                                                "expectation must be rewritten, it is not a regression";
    // MA1: the S-A2 interval term of may_alias was removed (the input of may_alias is always an input_layout, an external root class that is never
    // interval-eligible; the term was constructively false for it and disabled the zero-copy stateless_kv binding). Unified now answers like legacy;
    // the K5 gap stays open here (characterization, see MA1b), it is not covered by the interval pool.
    EXPECT_TRUE(uni->may_alias("W", "in")) << "characterization: same answer as legacy since the interval term was removed";
}

TEST(unified_inplace_uia3b_rem, MA2_input_dead_before_the_writer_is_still_aliasable) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    for (auto mode : {MemoryOptMode::legacy, MemoryOptMode::unified_pool}) {
        SCOPED_TRACE(mode == MemoryOptMode::legacy ? "legacy" : "unified_pool");
        auto cfg = net_cfg(eng, mode);
        network net(eng, first_node_gap_topology(false), cfg);
        EXPECT_EQ(net.get_program()->get_storage_graph()->unified_active(), mode == MemoryOptMode::unified_pool);
        EXPECT_TRUE(net.may_alias("W", "in")) << "the only reader of `in` runs before the writer: the interval term must not add false negatives";
    }
}

TEST(unified_inplace_uia3b_rem, MA3_answers_outside_unified_active_table) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    struct row {
        const char* name;
        std::function<topology()> make;
        std::vector<std::string> outs;
        const char* out;
        bool legacy_expected;
    };
    const std::vector<row> rows = {{"writer_reads_input", [] { return writer_reads_input_topology(); }, {}, "W", false},
                                   {"later_writer_no_read", [] { return first_node_gap_topology(false); }, {}, "W", true},
                                   {"multi_reader_input", [] { return first_node_gap_topology(true); }, {"W", "U"}, "W", false}};
    for (const auto& r : rows) {
        auto lcfg = net_cfg(eng, MemoryOptMode::legacy);
        if (!r.outs.empty()) {
            lcfg.set_property(ov::intel_gpu::custom_outputs(r.outs));
        }
        network legacy(eng, r.make(), lcfg);
        const bool legacy_answer = legacy.may_alias(r.out, "in");
        std::cout << "MA_TABLE " << r.name << " legacy " << legacy_answer << std::endl;
        EXPECT_EQ(legacy_answer, r.legacy_expected) << r.name;
        // OOOQ: always false (never reaches the interval term); unified_pool with OOOQ is not unified_active
        auto ocfg = net_cfg(eng, MemoryOptMode::unified_pool, QueueTypes::out_of_order);
        if (!r.outs.empty()) {
            ocfg.set_property(ov::intel_gpu::custom_outputs(r.outs));
        }
        network ooo(eng, r.make(), ocfg);
        ASSERT_EQ(ooo.get_stream().get_queue_type(), QueueTypes::out_of_order);
        EXPECT_FALSE(ooo.get_program()->get_storage_graph()->unified_active());
        const bool ooo_answer = ooo.may_alias(r.out, "in");
        std::cout << "MA_TABLE " << r.name << " ooo " << ooo_answer << std::endl;
        EXPECT_FALSE(ooo_answer) << r.name;
    }
}

// MA4 is a guard, NOT a discriminating test. Design 25 r2 wanted a case where port 1 of a multi-output instance overlaps the input class and port 0
// does not, so that a visited set keyed by instance alone would answer true. That is not constructible: the interval of a non-root member is the
// closure of that member (own position and readers), so every port of one instance is born at the position of the instance and both ports decide
// alike; the root of a class cannot be born before the instance it is allocated by. The test exercises the (inst, port) walk with both ports on the
// chain and checks the answer; a per-instance visited set gives the same answer here.
TEST(unified_inplace_uia3b_rem, MA4_guard_two_ports_of_one_instance_on_the_chain) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    ExecutionConfig cfg = net_cfg(eng, MemoryOptMode::unified_pool);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"W", "H2"}));
    auto prog = program::build_program(eng, two_port_topology(eng), cfg);
    auto& x = prog->get_node("x");
    auto& W = prog->get_node("W");
    ASSERT_EQ(x.get_outputs_count(), 2u);
    ASSERT_TRUE(prog->get_storage_graph()->unified_active());
    W.set_runtime_skippable(true);   // makes may_alias follow the data dependencies of W (never executed)
    network net(prog, 0);
    // dependency order of W is (x:1, x:0); x runs after the only reader of `in`
    EXPECT_TRUE(net.may_alias("W", "in"));
}

TEST(unified_inplace_uia3b_rem, OC0_output_chain_shadow_counter_stays_zero) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    {
        auto cfg = net_cfg(eng, MemoryOptMode::unified_pool);
        cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"W", "U"}));
        network net(eng, first_node_gap_topology(true), cfg);
        EXPECT_EQ(net.get_output_chain_foreign_members(), 0u);
    }
    {
        // holder class with a plain Result reader (the concat stays a pool class root)
        topology t;
        t.add(input_layout("in1", f32_l()));
        t.add(input_layout("in2", f32_l()));
        t.add(activation("P1", input_info("in1"), activation_func::relu));
        t.add(activation("P2", input_info("in2"), activation_func::abs));
        t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
        t.add(reshape("R0", input_info("C"), false, std::vector<int64_t>{1, 32, 1024}, ov::PartialShape{1, 32, 1024}));
        t.add(reorder("R", input_info("R0"), format::bfyx, data_types::f32));
        auto cfg = net_cfg(eng, MemoryOptMode::unified_pool);
        cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"R"}));
        network net(eng, t, cfg);
        EXPECT_EQ(net.get_output_chain_foreign_members(), 0u);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------
// Registered LEGACY defects (characterization shells: the preconditions are described, the reproduction needs an environment that is not available)
// ---------------------------------------------------------------------------------------------------------------------------------------------------
TEST(unified_inplace_uia3b_rem, DISABLED_OC1_output_chain_of_unallocated_dynamic_output_contains_shape_deps) {
    FAIL() << "OC-1 ([inference], not reproduced): add_default_output_chains builds the chain of a dynamic output before it is allocated; the "
              "outputs_allocated() guard of build_output_chain then admits every dependency of a cbo node, shape inference dependencies included "
              "(may_alias excludes them). A direct network::set_output_memory(id, mem, /*is_remote=*/false) could bind the user buffer to a shape "
              "dependency producer. Assert get_output_chain_foreign_members() > 0 and the chain content once a reproduction exists.";
}

TEST(unified_inplace_uia3b_rem, DISABLED_MA_G1_may_alias_ignores_mutable_data_chain_writers) {
    FAIL() << "MA-G1 (read from the code, not reproduced): build_output_chain rebinds the dependencies, second order dependencies and users of a "
              "mutable_data in the chain (add_mdata_chain); may_alias does not walk them, so neither the restriction term nor the new interval term "
              "covers a writer that only reaches the output through a mutable_data.";
}

TEST(unified_inplace_uia3b_rem, DISABLED_OC2_output_view_of_sum_writer_rebinds_dst_without_root) {
    FAIL() << "OC-2 ([inference], not reproduced; needs oneDNN and a plugin inference): R=conv(x); W=conv(y)+sum(R); V=reshape(W) cbo Result. The "
              "plugin set_output_memory chain rebinds the dst of W to the user memory but not R, so W accumulates onto the old user memory. F6 "
              "(program_helpers) does not look at the forward views of W. Fix: reject the sum when the forward view closure of W contains a user "
              "visible member (same shape as forward_view_chain_is_visible_or_concat_slot).";
}

// ===================================================================================================================================================
// S-B4: one admission function, mixed classes
// ===================================================================================================================================================
#include <random>

namespace {

const auto kNotAmbiguous = [](uint32_t) { return false; };

struct mixed_graph {
    program::ptr prog;
    std::unique_ptr<alias_analysis> aa;
    class_level::sum_root_marks_index marks;
    const alias_class* k = nullptr;
    std::string why;
    bool ok() const {
        return why.empty();
    }
    program_node& node(const std::string& id) const {
        return prog->get_node(id);
    }
};

// P1, P2 -> C (in-place concat, 2 x 16 = 32 ch) ; W = sum(C, in4) (hypothetical in-place edge into C) ; Z = abs(W) (Result)
// cascaded: Q1, Q2 -> H2 (in-place) ; H2, P3 -> H (in-place, 48 ch) ; W = sum(H, in4) ; Z = abs(W)
// legacy_flags: legacy mode with the two P1 switches (no storage graph: not unified_active)
std::unique_ptr<mixed_graph> make_mixed(engine& eng, MemoryOptMode mode, bool cascaded, bool legacy_flags = false, QueueTypes q = QueueTypes::in_order) {
    auto g = std::make_unique<mixed_graph>();
    const int64_t total = cascaded ? 48 : 32;
    topology t;
    t.add(input_layout("in1", f32_l()));
    t.add(input_layout("in2", f32_l()));
    t.add(input_layout("in3", f32_l()));
    t.add(input_layout("in4", f32_l(ov::PartialShape{1, total, 32, 32})));
    if (cascaded) {
        t.add(activation("Q1", input_info("in1"), activation_func::relu));
        t.add(activation("Q2", input_info("in2"), activation_func::abs));
        t.add(concatenation("H2", {input_info("Q1"), input_info("Q2")}, 1));
        t.add(activation("P3", input_info("in3"), activation_func::relu));
        t.add(concatenation("C", {input_info("H2"), input_info("P3")}, 1));
    } else {
        t.add(activation("P1", input_info("in1"), activation_func::relu));
        t.add(activation("P2", input_info("in2"), activation_func::abs));
        t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
    }
    t.add(eltwise("W", {input_info("C"), input_info("in4")}, eltwise_mode::sum));
    t.add(activation("Z", input_info("W"), activation_func::abs));
    auto cfg = cfg_of(eng, mode, {"Z"}, q);
    if (legacy_flags) {
        cfg.set_property(ov::intel_gpu::enable_concat_holder_pool(true));
        cfg.set_property(ov::intel_gpu::enable_sum_root_pool(true));
    }
    g->prog = program::build_program(eng, t, cfg, false, /*no_optimizations=*/true, false);
    for (auto* n : g->prog->get_processing_order()) {
        n->get_output_layouts(false);
        n->set_unique_id();
    }
    auto& prog = *g->prog;
    if (cascaded) {
        make_concat_inplace(prog, "H2");
    }
    make_concat_inplace(prog, "C");
    if (cascaded) {
        force_order(prog, {"in1", "in2", "in3", "in4", "Q1", "Q2", "H2", "P3", "C", "W", "Z"});
    } else {
        force_order(prog, {"in1", "in2", "in3", "in4", "P1", "P2", "C", "W", "Z"});
    }
    if (mode == MemoryOptMode::unified_pool) {
        install_storage(prog);
    }
    prog.get_node("W").can_share_buffer(false);
    std::vector<hypothetical_inplace> extra = {{&prog.get_node("W"), 0}};
    g->aa = std::make_unique<alias_analysis>(alias_analysis::build(prog, compile_time_envelope{}, &extra));
    if (!g->aa->rejected_hypotheticals().empty()) {
        g->why = "the hypothetical sum edge was rejected";
        return g;
    }
    g->k = g->aa->class_of(prog.get_node("C"));
    if (g->k == nullptr || g->k->root_node != &prog.get_node("C")) {
        g->why = "C is not the root of its class";
        return g;
    }
    bool has_sub = false, has_inplace = false;
    for (const auto& m : g->k->members) {
        has_sub = has_sub || m.kind == alias_kind::MUST_SUBREGION;
        has_inplace = has_inplace || m.kind == alias_kind::MUST_INPLACE;
    }
    if (!has_sub || !has_inplace) {
        g->why = "the class is not mixed (slots and the sum edge)";
        return g;
    }
    // what basic_memory_dependencies marks for the writer: the legacy root walks through the cbo concat to its first predecessor (defect B)
    auto* leaf = &prog.get_node(cascaded ? "Q1" : "P1");
    auto* C = &prog.get_node("C");
    auto* W = &prog.get_node("W");
    g->marks.of_writer[W] = {leaf, C};
    g->marks.writers_marking[leaf] = {W};
    g->marks.writers_marking[C] = {W};
    return g;
}

uint32_t mixed_mask(const mixed_graph& g, class_level::admission_view v = class_level::admission_view::merged, const alias_class* k = nullptr) {
    const class_level::admission_context ctx{*g.prog, g.aa.get(), &g.marks, nullptr, kNotAmbiguous, /*include_hypothetical=*/true, /*admit_padded_root=*/true};
    return class_level::class_admission_reject_mask(k != nullptr ? *k : *g.k, ctx, v);
}

// a hand program has no 1a report: the sum program level bit (L1S-0) always fires and is the only expected one
uint32_t without_program_level(uint32_t m) {
    EXPECT_NE(m & class_level::rj_program_level, 0u) << "a hand program has no 1a report: L1S-0 must fire";
    return m & ~static_cast<uint32_t>(class_level::rj_program_level);
}

}  // namespace

TEST(unified_inplace_uia3b_rem, MX1_hand_mixed_class_is_admitted_in_unified_active) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto g = make_mixed(eng, MemoryOptMode::unified_pool, false);
    ASSERT_TRUE(g->ok()) << g->why;
    ASSERT_TRUE(g->prog->get_storage_graph()->unified_active());
    EXPECT_EQ(without_program_level(mixed_mask(*g)), 0u) << class_level::to_string(mixed_mask(*g));
    // discriminating: the forced holder view (the pre-merge L1 rules) refuses the very same class (MUST_INPLACE member, reused eltwise writer)
    const auto holder_view = mixed_mask(*g, class_level::admission_view::holder);
    EXPECT_NE(holder_view & (class_level::rj_member_kind | class_level::rj_reused_eltw), 0u) << class_level::to_string(holder_view);
    // and the forced sum view refuses a concat root
    EXPECT_NE(mixed_mask(*g, class_level::admission_view::sum) & class_level::rj_root_kind, 0u);
}

TEST(unified_inplace_uia3b_rem, MX1_negative_marks_of_the_writer_must_form_one_chain_rooted_at_the_holder) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto g = make_mixed(eng, MemoryOptMode::unified_pool, false);
    ASSERT_TRUE(g->ok()) << g->why;
    auto* W = &g->node("W");
    auto* C = &g->node("C");
    auto* Z = &g->node("Z");
    {   // (c) another writer outside the class also marks the root
        auto saved = g->marks;
        g->marks.writers_marking[C].push_back(Z);
        EXPECT_EQ(without_program_level(mixed_mask(*g)), class_level::rj_sum_provenance);
        g->marks = saved;
    }
    {   // owner is not the root: the relaxation needs o == root
        auto saved = g->marks;
        g->marks.of_writer[W] = {&g->node("P1"), &g->node("P2")};
        EXPECT_NE(without_program_level(mixed_mask(*g)) & class_level::rj_sum_provenance, 0u);
        g->marks = saved;
    }
    {   // the writer is not marked at all
        auto saved = g->marks;
        g->marks.of_writer.erase(W);
        EXPECT_NE(without_program_level(mixed_mask(*g)) & class_level::rj_sum_provenance, 0u);
        g->marks = saved;
    }
    EXPECT_EQ(without_program_level(mixed_mask(*g)), 0u) << "the marks are restored";
}

TEST(unified_inplace_uia3b_rem, MX1b_cascaded_inplace_concats_any_depth_and_negatives) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto g = make_mixed(eng, MemoryOptMode::unified_pool, true);
    ASSERT_TRUE(g->ok()) << g->why;
    auto* W = &g->node("W");
    auto* H = &g->node("C");
    // depth 2: the legacy root Q1 is a slot of H2 which is a slot of H
    EXPECT_EQ(without_program_level(mixed_mask(*g)), 0u) << class_level::to_string(mixed_mask(*g));
    {   // depth 1: the legacy root is H2 itself (a slot of H)
        auto saved = g->marks;
        g->marks.of_writer[W] = {&g->node("H2"), H};
        g->marks.writers_marking[&g->node("H2")] = {W};
        EXPECT_EQ(without_program_level(mixed_mask(*g)), 0u);
        g->marks = saved;
    }
    {   // the legacy root is a member that is not a slot (the writer itself)
        auto saved = g->marks;
        g->marks.of_writer[W] = {W, H};
        g->marks.writers_marking[W] = {W};
        EXPECT_NE(without_program_level(mixed_mask(*g)) & class_level::rj_sum_provenance, 0u);
        g->marks = saved;
    }
    {   // the legacy root is not in the class at all
        auto saved = g->marks;
        g->marks.of_writer[W] = {&g->node("Z"), H};
        g->marks.writers_marking[&g->node("Z")] = {W};
        EXPECT_NE(without_program_level(mixed_mask(*g)) & class_level::rj_sum_provenance, 0u);
        g->marks = saved;
    }
    EXPECT_EQ(without_program_level(mixed_mask(*g)), 0u);
}

TEST(unified_inplace_uia3b_rem, MX1c_mixed_class_with_a_static_runtime_skippable_reader_is_rejected) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto g = make_mixed(eng, MemoryOptMode::unified_pool, false);
    ASSERT_TRUE(g->ok()) << g->why;
    g->node("Z").set_runtime_skippable(true);
    EXPECT_EQ(without_program_level(mixed_mask(*g)), class_level::rj_dynamic);
    g->node("Z").set_runtime_skippable(false);
    EXPECT_EQ(without_program_level(mixed_mask(*g)), 0u);
    // a dynamic root is refused as well (R5: the mixed class is static)
    g->node("C").set_runtime_skippable(true);
    EXPECT_NE(without_program_level(mixed_mask(*g)) & (class_level::rj_dynamic | class_level::rj_root_kind), 0u);
    g->node("C").set_runtime_skippable(false);
}

TEST(unified_inplace_uia3b_rem, MX2_mixed_class_stays_rejected_outside_unified_active) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    const auto expect_rejected = [&](const mixed_graph& g, const char* what) {
        ASSERT_TRUE(g.ok()) << what << ": " << g.why;
        ASSERT_FALSE(g.prog->get_storage_graph() != nullptr && g.prog->get_storage_graph()->unified_active()) << what << ": precondition: not unified_active";
        const auto m = mixed_mask(g);
        EXPECT_EQ(m & (class_level::rj_root_kind | class_level::rj_member_kind), class_level::rj_root_kind | class_level::rj_member_kind)
            << what << ": " << class_level::to_string(m);
    };
    expect_rejected(*make_mixed(eng, MemoryOptMode::legacy, false, /*legacy_flags=*/true), "legacy switches");
    expect_rejected(*make_mixed(eng, MemoryOptMode::unified_pool, false, false, QueueTypes::out_of_order), "unified_pool + out_of_order");
}

TEST(unified_inplace_uia3b_rem, MX5_a_member_with_a_mul_kind_keeps_the_mixed_class_rejected) {
    auto& eng = get_test_engine();
    REQUIRE_OCL_RM(eng);
    auto g = make_mixed(eng, MemoryOptMode::unified_pool, false);
    ASSERT_TRUE(g->ok()) << g->why;
    alias_class k = *g->k;
    for (auto& m : k.members) {
        if (m.node == &g->node("W")) {
            m.kind = alias_kind::MAY_INPLACE;   // what an onednn_mul edge gives its writer
        }
    }
    EXPECT_NE(without_program_level(mixed_mask(*g, class_level::admission_view::merged, &k)) & class_level::rj_member_kind, 0u);
}

// MX0: for pure classes the derived (merged) view, the forced view and the old function names give the same mask
TEST(unified_inplace_uia3b_rem, MX0_pure_holder_class_masks_are_equal_and_a_static_rs_reader_is_allowed) {
    auto& eng = get_test_engine();
    auto cfg = cfg_of(eng, MemoryOptMode::legacy, {"R", "Y"});
    cfg.set_property(ov::intel_gpu::enable_concat_holder_pool(true));
    auto prog = program::build_program(eng, holder_with_output_view(), cfg, false, /*no_optimizations=*/true, false);
    for (auto* n : prog->get_processing_order()) {
        n->get_output_layouts(false);
        n->set_unique_id();
    }
    make_concat_inplace(*prog, "C");
    force_order(*prog, kOrder);
    auto aa = alias_analysis::build(*prog);
    const auto* k = aa.class_of(prog->get_node("C"));
    ASSERT_NE(k, nullptr);
    ASSERT_EQ(k->root_node, &prog->get_node("C"));
    const auto all = [&](uint32_t expect_or_max) {
        const class_level::admission_context ctx{*prog, &aa, nullptr, nullptr, kNotAmbiguous};
        const auto merged = class_level::class_admission_reject_mask(*k, ctx);
        const auto holder = class_level::class_admission_reject_mask(*k, ctx, class_level::admission_view::holder);
        const auto old_name = class_level::pool_admission_reject_mask(*k, *prog, kNotAmbiguous);
        EXPECT_EQ(merged, holder) << class_level::to_string(merged) << " vs " << class_level::to_string(holder);
        EXPECT_EQ(merged, old_name);
        (void)expect_or_max;
        return merged;
    };
    const auto before = all(0);
    EXPECT_EQ(before & class_level::rj_dynamic, 0u) << class_level::to_string(before);
    // R reads C: a static runtime skippable reader does not matter to a pure holder class (L1-5 looks at is_dynamic() only)
    prog->get_node("R").set_runtime_skippable(true);
    const auto with_rs = all(0);
    EXPECT_EQ(with_rs, before) << "pure concat class: a static rs reader is allowed";
    prog->get_node("R").set_runtime_skippable(false);
}

TEST(unified_inplace_uia3b_rem, MX0b_pure_sum_class_masks_are_equal_and_a_static_rs_reader_is_rejected) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", f32_l(ov::PartialShape{1, 4, 8, 8})));
    t.add(input_layout("f1", f32_l(ov::PartialShape{1, 4, 8, 8})));
    t.add(input_layout("f2", f32_l(ov::PartialShape{1, 4, 8, 8})));
    t.add(activation("R", input_info("in"), activation_func::relu));
    t.add(eltwise("W1", {input_info("R"), input_info("f1")}, eltwise_mode::sum));
    t.add(eltwise("W2", {input_info("W1"), input_info("f2")}, eltwise_mode::sum));
    t.add(activation("Z", input_info("W2"), activation_func::abs));
    auto cfg = cfg_of(eng, MemoryOptMode::legacy, {"Z"});
    cfg.set_property(ov::intel_gpu::enable_sum_root_pool(true));
    auto prog = program::build_program(eng, t, cfg, false, /*no_optimizations=*/true, false);
    for (auto* n : prog->get_processing_order()) {
        n->get_output_layouts(false);
        n->set_unique_id();
    }
    auto *R = &prog->get_node("R"), *W1 = &prog->get_node("W1"), *W2 = &prog->get_node("W2");
    W1->can_share_buffer(false);
    W2->can_share_buffer(false);
    std::vector<hypothetical_inplace> extra = {{W1, 0}, {W2, 0}};
    auto aa = alias_analysis::build(*prog, compile_time_envelope{}, &extra);
    ASSERT_TRUE(aa.rejected_hypotheticals().empty());
    const auto* k = aa.class_of(*R);
    ASSERT_NE(k, nullptr);
    ASSERT_EQ(k->members.size(), 3u);
    class_level::sum_root_marks_index marks;
    marks.of_writer[W1] = {R, R};
    marks.of_writer[W2] = {W1, W1};
    marks.writers_marking[R] = {W1};
    marks.writers_marking[W1] = {W2};
    const auto all = [&]() {
        const class_level::admission_context ctx{*prog, &aa, &marks, nullptr, kNotAmbiguous, true, true};
        const auto merged = class_level::class_admission_reject_mask(*k, ctx);
        const auto sum_view = class_level::class_admission_reject_mask(*k, ctx, class_level::admission_view::sum);
        const auto old_name = class_level::sum_class_reject_mask(*k, aa, *prog, marks, kNotAmbiguous, true, true);
        EXPECT_EQ(merged, sum_view) << class_level::to_string(merged) << " vs " << class_level::to_string(sum_view);
        EXPECT_EQ(merged, old_name);
        return merged & ~static_cast<uint32_t>(class_level::rj_program_level);
    };
    EXPECT_EQ(all(), 0u);
    prog->get_node("Z").set_runtime_skippable(true);
    EXPECT_EQ(all(), class_level::rj_dynamic) << "pure sum class: a static rs reader is rejected (L1S-5)";
    prog->get_node("Z").set_runtime_skippable(false);
}

// MX7: the L3 closure is a function of the set of promoted classes, not of their order (lemma O). Random stores and view owner maps; the production
// pass replays every promotion in reverse order under P1B_DEBUG_CHECKS as well.
TEST(unified_inplace_uia3b_rem, MX7_materialize_class_restrictions_is_independent_of_the_promotion_order) {
    std::mt19937 rng(20261130);
    for (int round = 0; round < 200; ++round) {
        const size_t n = 12;
        class_level::simple_restriction_store base;
        for (size_t i = 0; i < n; ++i) {
            base.uids.push_back(static_cast<uint32_t>(100 + i));
            base.sets.emplace_back();
        }
        // symmetric random restrictions
        for (size_t a = 0; a < n; ++a) {
            for (size_t b = a + 1; b < n; ++b) {
                if (rng() % 4 == 0) {
                    base.insert(a, base.uids[b]);
                    base.insert(b, base.uids[a]);
                }
            }
        }
        // disjoint classes: roots 0, 4, 8 and members following them
        std::vector<class_level::promoted_class> classes;
        for (size_t r : {size_t{0}, size_t{4}, size_t{8}}) {
            if (rng() % 3 == 0) {
                continue;
            }
            class_level::promoted_class pc;
            pc.root = r;
            pc.members = {r, r + 1, r + 2};
            classes.push_back(pc);
        }
        // views: nodes 3, 7, 11 are views whose owner is a random non-view node (a root or a member of any class included)
        std::vector<std::vector<uint32_t>> owners(n);
        const std::vector<size_t> non_view = {0, 1, 2, 4, 5, 6, 8, 9, 10};
        for (size_t v : {size_t{3}, size_t{7}, size_t{11}}) {
            owners[v].push_back(base.uids[non_view[rng() % non_view.size()]]);
        }
        const class_level::view_owner_fn fn = [&](uint32_t u, std::vector<uint32_t>& out) {
            for (size_t i = 0; i < n; ++i) {
                if (base.uids[i] == u) {
                    out.insert(out.end(), owners[i].begin(), owners[i].end());
                }
            }
        };
        auto fwd = base;
        class_level::materialize_class_restrictions(fwd, classes, &fn);
        auto rev = base;
        std::vector<class_level::promoted_class> reversed(classes.rbegin(), classes.rend());
        class_level::materialize_class_restrictions(rev, reversed, &fn);
        ASSERT_EQ(class_level::snapshot_restrictions(fwd), class_level::snapshot_restrictions(rev)) << "round " << round;
    }
}

