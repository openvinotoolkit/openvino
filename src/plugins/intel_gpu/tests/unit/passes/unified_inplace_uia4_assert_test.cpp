// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-4 (S-A3a): pool level assertions in their Debug (throw) and Release (safe direction + counter) form.
//
//   A1   an interval-eligible request must carry a valid interval; invalid intervals are counted (fail_closed_*)
//   A1b  a request without interval information never shares a block with a unified (interval) user
//   A4   a sub-buffer never enters the pool path: releasing it must not touch the record of its parent
//   S_A3a_*  the eligibility predicate lives in storage_graph and is the one the leaf filter uses
//   A2   fallback_boundary >= oooq (Debug only: trial run of oooq with a recording filter)
//   A3   a V2b defect of the runtime oracle in a unified_active program (enforce_unified_oracle_verdict)
//
// A4(i) (register_live meets an already indexed tracker) is not reachable through the public pool API: new records always hold a fresh allocation.
// It is only guarded in the code (uncovered by a test).
#include "test_utils.h"
#include "primitive_inst_test_helper.h"

#include "alias_analysis.h"
#include "alias_oracle.h"
#include "pass_manager.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "program_node.h"
#include "primitive_inst.h"

#include <atomic>
#include <thread>

using namespace cldnn;
using namespace ::tests;
using ov::intel_gpu::MemoryOptMode;

namespace {

pool_request areq(uint32_t uid, uint32_t birth, uint32_t death, bool valid, bool eligible) {
    pool_request r;
    r.tkey = tensor_key::make(uid, tensor_space::output, 0);
    r.interval.birth = birth;
    r.interval.death = death;
    r.interval.valid = valid;
    r.total_exec_len = 100;
    r.eligible = eligible;
    return r;
}

layout flat(int64_t n) {
    return layout{ov::PartialShape{1, n, 8, 8}, data_types::f32, format::bfyx};
}

struct assert_fixture : ::testing::Test {
    engine& eng = get_test_engine();
    ExecutionConfig config = get_test_default_config(eng);
    memory_restricter<uint32_t> none;
    allocation_type type = eng.get_preferred_memory_allocation_type();

    memory::ptr get(memory_pool& pool, const layout& l, size_t uid, const pool_request* r) {
        return pool.get_memory(l, "n" + std::to_string(uid), uid, 0, none, type, true, true, false, r);
    }
};

#ifndef NDEBUG
constexpr bool kDebug = true;
#else
constexpr bool kDebug = false;
#endif

}  // namespace

TEST_F(assert_fixture, A1_eligible_request_without_interval) {
    memory_pool pool(eng, config);
    const auto ra = areq(1, 0, 3, true, true);
    auto a = get(pool, flat(16), 1, &ra);
    // a valid eligible request passes
    EXPECT_EQ(pool.get_uia_diagnostics().eligible_without_interval, 0u);
    EXPECT_EQ(pool.get_uia_diagnostics().fail_closed_requests, 0u);

    const auto bad = areq(2, 50, 60, /*valid=*/false, /*eligible=*/true);
    if (kDebug) {
        EXPECT_THROW(get(pool, flat(16), 2, &bad), ov::Exception);
        EXPECT_EQ(pool.get_non_padded_pool_size(), 1u) << "the violation is detected before any block is touched";
    } else {
        auto b = get(pool, flat(16), 2, &bad);
        EXPECT_EQ(pool.get_uia_diagnostics().eligible_without_interval, 1u);
        EXPECT_EQ(pool.get_uia_diagnostics().fail_closed_requests, 1u);
        EXPECT_NE(a->get_internal_params().mem, b->get_internal_params().mem) << "fail closed: [0, inf) shares nothing";
        EXPECT_EQ(pool.get_non_padded_pool_size(), 2u);
    }
}

TEST_F(assert_fixture, A1_fail_closed_counters) {
    memory_pool pool(eng, config);
    const auto r1 = areq(1, 0, 0, /*valid=*/false, /*eligible=*/false);
    const auto r2 = areq(2, 0, 0, /*valid=*/false, /*eligible=*/false);
    const auto ok = areq(3, 0, 0, true, false);
    auto a = get(pool, flat(16), 1, &r1);
    auto b = get(pool, flat(32), 2, &r2);
    auto c = get(pool, flat(8), 3, &ok);
    const auto& d = pool.get_uia_diagnostics();
    EXPECT_EQ(d.fail_closed_requests, 2u);
    EXPECT_EQ(d.fail_closed_bytes, flat(16).bytes_count() + flat(32).bytes_count());
    EXPECT_EQ(d.eligible_without_interval, 0u) << "an ineligible node is allowed to have no interval";
}

TEST_F(assert_fixture, A1b_null_request_on_unified_block) {
    memory_pool pool(eng, config);
    const auto ra = areq(1, 0, 3, true, true);
    auto a = get(pool, flat(16), 1, &ra);
    if (kDebug) {
        EXPECT_THROW(get(pool, flat(16), 2, nullptr), ov::Exception);
    } else {
        auto b = get(pool, flat(16), 2, nullptr);
        EXPECT_NE(a->get_internal_params().mem, b->get_internal_params().mem) << "a legacy request must not share a unified block";
        EXPECT_EQ(pool.get_uia_diagnostics().legacy_request_on_unified_block, 1u);
    }
}

TEST_F(assert_fixture, A1b_legacy_only_network_is_untouched) {
    memory_pool pool(eng, config);
    auto a = get(pool, flat(16), 1, nullptr);
    auto b = get(pool, flat(16), 2, nullptr);
    EXPECT_EQ(a->get_internal_params().mem, b->get_internal_params().mem);
    EXPECT_EQ(pool.get_uia_diagnostics().legacy_request_on_unified_block, 0u);
}

TEST_F(assert_fixture, A4_subbuffer_release_does_not_touch_parent) {
    if (!memory_capabilities::is_usm_type(type)) {
        GTEST_SKIP() << "USM only: the sub-buffer pointer differs from the parent only for USM here (uncovered)";
    }
    memory_pool pool(eng, config);
    const auto ra = areq(1, 0, 3, true, true);
    const layout big = flat(64);
    auto parent = get(pool, big, 1, &ra);
    ASSERT_EQ(pool.user_count(0), 1u);
    const layout small_l = flat(16);
    const size_t offset = 256;  // > 0 and aligned
    ASSERT_LE(offset + small_l.bytes_count(), parent->size());
    auto sub = eng.create_subbuffer(*parent, small_l, offset);
    ASSERT_NE(sub, nullptr);
    // precondition of A4(ii): the sub-buffer shares the tracker of its parent (the pool index finds the parent record) but is not the same buffer
    ASSERT_NE(parent->get_mem_tracker(), nullptr);
    EXPECT_EQ(sub->get_mem_tracker(), parent->get_mem_tracker()) << "otherwise A4(ii) would be an empty check";
    EXPECT_FALSE(eng.is_the_same_buffer(*sub, *parent)) << "offset > 0: the sub-buffer must be distinguishable from the parent block";
    if (kDebug) {
        EXPECT_THROW(pool.release_memory(sub.get(), 1, "n1", 0), ov::Exception);
    } else {
        pool.release_memory(sub.get(), 1, "n1", 0);
        EXPECT_EQ(pool.get_uia_diagnostics().foreign_buffer_release, 1u);
    }
    EXPECT_EQ(pool.user_count(0), 1u) << "the user of the parent block must still be registered";
    EXPECT_EQ(pool.live_index_size(), 1u);
    pool.release_memory(parent.get(), 1, "n1", 0);
    EXPECT_EQ(pool.user_count(0), 0u);
    EXPECT_EQ(pool.live_index_size(), 0u);
}

TEST_F(assert_fixture, A4_reinterpreted_release_still_works) {
    memory_pool pool(eng, config);
    const auto ra = areq(1, 0, 3, true, true);
    auto a = get(pool, flat(16), 1, &ra);
    const auto rb = areq(2, 4, 6, true, true);
    auto b = get(pool, flat(16), 2, &rb);  // reinterpret of the same block
    ASSERT_EQ(a->get_internal_params().mem, b->get_internal_params().mem);
    ASSERT_EQ(pool.user_count(0), 2u);
    pool.release_memory(b.get(), 2, "n2", 0);
    EXPECT_EQ(pool.user_count(0), 1u);
    pool.release_memory(a.get(), 1, "n1", 0);
    EXPECT_EQ(pool.user_count(0), 0u);
    EXPECT_EQ(pool.get_uia_diagnostics().foreign_buffer_release, 0u);
}

// S-F item 2: A4(ii) applies to records that hold a unified (interval) user only. A legacy record keeps the pre-UIA behavior: no throw in Debug, no
// counter, and the release through the shared tracker is processed as before (Debug and Release are the same).
TEST_F(assert_fixture, SF_A4_legacy_record_subbuffer_release_is_not_an_error) {
    if (!memory_capabilities::is_usm_type(type)) {
        GTEST_SKIP() << "USM only: the sub-buffer pointer differs from the parent only for USM here (uncovered)";
    }
    memory_pool pool(eng, config);
    const layout big = flat(64);
    auto parent = get(pool, big, 1, nullptr);
    ASSERT_EQ(pool.user_count(0), 1u);
    const layout small_l = flat(16);
    auto sub = eng.create_subbuffer(*parent, small_l, 256);
    ASSERT_NE(sub, nullptr);
    ASSERT_EQ(sub->get_mem_tracker(), parent->get_mem_tracker());
    ASSERT_FALSE(eng.is_the_same_buffer(*sub, *parent));
    EXPECT_NO_THROW(pool.release_memory(sub.get(), 1, "n1", 0)) << "legacy networks must not see the unified A4 assertion";
    EXPECT_EQ(pool.get_uia_diagnostics().foreign_buffer_release, 0u);
    EXPECT_EQ(pool.get_uia_diagnostics().index_collision, 0u);
    // HEAD (a09d861960) behavior: the record found through the tracker loses the user of that key
    EXPECT_EQ(pool.user_count(0), 0u);
    pool.release_memory(parent.get(), 1, "n1", 0);
    EXPECT_EQ(pool.user_count(0), 0u) << "no ghost user";
    EXPECT_EQ(pool.live_index_size(), 0u);
}

TEST(unified_inplace_uia4_assert, S_A3a_eligibility_predicate_in_storage_graph) {
    auto& eng = get_test_engine();
    if (eng.type() != engine_types::ocl || eng.runtime_type() != runtime_types::ocl) {
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    }
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::memory_optimization_mode(MemoryOptMode::unified_pool));
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{4, 8}, data_types::f32, format::bfyx}));
    t.add(activation("P", input_info("in"), activation_func::relu));
    t.add(activation("Q", input_info("P"), activation_func::abs));
    auto prog = program::build_program(eng, t, cfg);
    const auto* sg = prog->get_storage_graph();
    ASSERT_NE(sg, nullptr);
    ASSERT_TRUE(sg->unified_active());
    EXPECT_TRUE(sg->interval_eligible(prog->get_node("P")));
    EXPECT_EQ(sg->node_classes(prog->get_node("P")).size(), 1u);
    EXPECT_EQ(sg->node_classes(prog->get_node("P"))[0], sg->class_of(prog->get_node("P"), 0));
    // the request of an eligible node carries `eligible` and a valid interval
    const auto rq = sg->make_output_request(prog->get_node("P"), 0);
    EXPECT_TRUE(rq.eligible);
    EXPECT_TRUE(rq.interval.valid);
    // the external input is not eligible (external root) and its request is not marked eligible
    EXPECT_FALSE(sg->interval_eligible(prog->get_node("in")));
    EXPECT_FALSE(sg->make_output_request(prog->get_node("in"), 0).eligible);
}

namespace {
ExecutionConfig unified_cfg(engine& eng, bool force_cpu_x1 = false) {
    ExecutionConfig cfg = get_test_default_config(eng);
    if (force_cpu_x1) {
        // X1 is a sibling of X0 / X2 that cannot reach them: a CPU node is ineligible, so its oooq entries must stay
        cfg.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{{"X1", ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::cpu}}}));
    }
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    cfg.set_property(ov::intel_gpu::memory_optimization_mode(MemoryOptMode::unified_pool));
    return cfg;
}

// Pattern A: N sibling branches that share the upstream P and are structurally unreachable from each other; the input is an external root
// (ineligible); the branch ends are summed.
topology two_input_branches() {
    topology t;
    const layout l{ov::PartialShape{16, 32}, data_types::f32, format::bfyx};
    t.add(input_layout("in1", l));
    t.add(activation("P", input_info("in1"), activation_func::relu));
    for (int k = 0; k < 3; ++k) {
        t.add(activation("X" + std::to_string(k), input_info("P"), activation_func::relu));
        t.add(activation("Y" + std::to_string(k), input_info("X" + std::to_string(k)), activation_func::abs));
    }
    t.add(eltwise("J1", {input_info("Y0"), input_info("Y1")}, eltwise_mode::sum));
    t.add(eltwise("J2", {input_info("J1"), input_info("Y2")}, eltwise_mode::sum));
    return t;
}

#ifndef NDEBUG
struct override_guard {
    explicit override_guard(unified_leaf_filter_override fn) {
        set_unified_leaf_filter_override_for_test(fn);
    }
    ~override_guard() {
        set_unified_leaf_filter_override_for_test(nullptr);
    }
};

bool skip_everything(const program_node&, const program_node&) {
    return true;
}
#endif
}  // namespace

TEST(unified_inplace_uia4_assert, A2_real_filter_satisfies_the_superset_check) {
    auto& eng = get_test_engine();
    if (eng.type() != engine_types::ocl || eng.runtime_type() != runtime_types::ocl) {
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    }
    std::shared_ptr<program> prog;
    ASSERT_NO_THROW(prog = program::build_program(eng, two_input_branches(), unified_cfg(eng)));
    ASSERT_NE(prog->get_storage_graph(), nullptr);
    ASSERT_TRUE(prog->get_storage_graph()->unified_active());
    EXPECT_FALSE(prog->get_storage_graph()->interval_eligible(prog->get_node("in1")));
    // a CPU sibling: ineligible, its entries are kept by the real filter, the superset check holds
    ASSERT_NO_THROW(prog = program::build_program(eng, two_input_branches(), unified_cfg(eng, true)));
    ASSERT_NE(prog->get_storage_graph(), nullptr);
    if (prog->get_node("X1").get_selected_impl() == nullptr || !prog->get_node("X1").get_selected_impl()->is_cpu()) {
        GTEST_SKIP() << "the CPU implementation was not selected for X1 (the CPU part is uncovered)";
    }
    EXPECT_FALSE(prog->get_storage_graph()->interval_eligible(prog->get_node("X1")));
}

TEST(unified_inplace_uia4_assert, A2_superset_check_catches_a_wrong_filter) {
#ifdef NDEBUG
    GTEST_SKIP() << "the leaf filter test hook exists in Debug builds only (uncovered)";
#else
    auto& eng = get_test_engine();
    if (eng.type() != engine_types::ocl || eng.runtime_type() != runtime_types::ocl) {
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    }
    override_guard g(skip_everything);  // also drops the entries of the CPU node X1 although it is ineligible
    EXPECT_THROW(program::build_program(eng, two_input_branches(), unified_cfg(eng, true)), ov::Exception);
    // without an ineligible node every recorded pair is droppable: the same wrong filter is (correctly) not caught
    EXPECT_NO_THROW(program::build_program(eng, two_input_branches(), unified_cfg(eng, false)));
#endif
}

TEST(unified_inplace_uia4_assert, A3_unified_v2b_defect_verdict) {
    alias_oracle_report defect;
    defect.ran = true;
    oracle_hit h;
    h.id = rule_id::V2;
    h.sev = severity::defect;
    h.a = "a";
    h.b = "b";
    h.detail = "overlap";
    defect.v2b_hits.push_back(h);
    ASSERT_EQ(defect.v2b_defect_count(), 1u);

    alias_oracle_report info_only;
    info_only.ran = true;
    h.sev = severity::info;
    info_only.v2b_hits.push_back(h);
    ASSERT_EQ(info_only.v2b_defect_count(), 0u);

    uint64_t v = 0;
    network::enforce_unified_oracle_verdict(info_only, true, &v);   // info hits (padded slots) are not judged
    network::enforce_unified_oracle_verdict(defect, false, &v);     // not unified_active: not judged
    alias_oracle_report not_ran = defect;
    not_ran.ran = false;
    network::enforce_unified_oracle_verdict(not_ran, true, &v);     // oracle did not run
    EXPECT_EQ(v, 0u);

    if (kDebug) {
        EXPECT_THROW(network::enforce_unified_oracle_verdict(defect, true, &v), ov::Exception);
    } else {
        network::enforce_unified_oracle_verdict(defect, true, &v);
    }
    EXPECT_EQ(v, 1u);
}

// S-F item 3: the A3 verdict is judged after the round guard is disarmed. A Debug throw of a successful round must not be treated as a failed round
// (reset_after_exception would raise IMPL/SHAPE/MEMORY_CHANGED and the redo markers of every instance).
TEST(unified_inplace_uia4_assert, SF_A3_throw_does_not_mark_the_round_as_failed) {
#ifdef NDEBUG
    GTEST_SKIP() << "the A3 throw and its injection hook exist in Debug builds only (uncovered)";
#else
    auto& eng = get_test_engine();
    if (eng.type() != engine_types::ocl || eng.runtime_type() != runtime_types::ocl) {
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    }
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{-1, 8}, data_types::f32, format::bfyx}));
    t.add(activation("A", input_info("in"), activation_func::relu));
    t.add(activation("B", input_info("A"), activation_func::abs));
    ExecutionConfig cfg = unified_cfg(eng);
    network net(eng, t, cfg);
    const auto* sg = net.get_program()->get_storage_graph();
    if (sg == nullptr || !sg->unified_active()) {
        GTEST_SKIP() << "unified_active is false for this program (uncovered)";
    }
    auto in = eng.allocate_memory(layout{ov::PartialShape{4, 8}, data_types::f32, format::bfyx});
    set_values(in, std::vector<float>(32, 1.f));
    net.set_input_data("in", in);
    ASSERT_NO_THROW(net.execute());

    alias_oracle_report defect;
    defect.ran = true;
    oracle_hit h;
    h.id = rule_id::V2;
    h.sev = severity::defect;
    h.a = "a";
    h.b = "b";
    h.detail = "overlap";
    defect.v2b_hits.push_back(h);
    net.inject_oracle_report_for_test(defect);
    EXPECT_THROW(net.execute(), ov::Exception);

    for (const char* id : {"A", "B"}) {
        auto inst = net.get_primitive(id);
        EXPECT_FALSE(inst->get_flag(ExecutionFlags::IMPL_CHANGED)) << id;
        EXPECT_FALSE(inst->get_flag(ExecutionFlags::SHAPE_CHANGED)) << id;
        EXPECT_FALSE(inst->get_flag(ExecutionFlags::MEMORY_CHANGED)) << id;
        EXPECT_FALSE(PrimitiveInstTestHelper::get_redo_layouts(inst)) << id;
        EXPECT_FALSE(PrimitiveInstTestHelper::get_redo_resources(inst)) << id;
    }
    // the pending verdict was consumed: the next round runs clean
    EXPECT_NO_THROW(net.execute());
#endif
}

// S-F item 1 (B-1): storage_graph::pool_info is read-only after build(); concurrent readers (several streams share one program) agree and nothing is
// written. A node that was not part of the graph at build() time gets the safe default instead of a cache insertion.
TEST(unified_inplace_uia4_assert, SF_B1_storage_graph_queries_are_thread_safe) {
    auto& eng = get_test_engine();
    if (eng.type() != engine_types::ocl || eng.runtime_type() != runtime_types::ocl) {
        GTEST_SKIP() << "the interval pool requires the OCL backend (uncovered)";
    }
    auto prog = program::build_program(eng, two_input_branches(), unified_cfg(eng));
    const auto* sg = prog->get_storage_graph();
    ASSERT_NE(sg, nullptr);
    ASSERT_TRUE(sg->unified_active());
    std::vector<const program_node*> nodes;
    for (const auto* n : prog->get_processing_order()) {
        nodes.push_back(n);
    }
    ASSERT_FALSE(nodes.empty());
    struct snap {
        bool eligible;
        size_t classes;
        bool req_eligible;
        bool req_valid;
        bool operator==(const snap& o) const {
            return eligible == o.eligible && classes == o.classes && req_eligible == o.req_eligible && req_valid == o.req_valid;
        }
    };
    auto take = [&](const program_node* n) {
        const auto rq = sg->make_output_request(*n, 0);
        return snap{sg->interval_eligible(*n), sg->node_classes(*n).size(), rq.eligible, rq.interval.valid};
    };
    std::vector<snap> expected;
    for (const auto* n : nodes) {
        expected.push_back(take(n));
    }
    std::atomic<int> mismatches{0};
    std::vector<std::thread> threads;
    for (int th = 0; th < 8; ++th) {
        threads.emplace_back([&, th]() {
            for (int it = 0; it < 500; ++it) {
                for (size_t k = 0; k < nodes.size(); ++k) {
                    const size_t i = (k + th) % nodes.size();
                    if (!(take(nodes[i]) == expected[i])) {
                        ++mismatches;
                    }
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    EXPECT_EQ(mismatches.load(), 0);

    // a node of another program: unknown to this graph, safe default, and repeated queries still agree (no cache insertion)
    auto other = program::build_program(eng, two_input_branches(), unified_cfg(eng));
    const auto& foreign = other->get_node("P");
    EXPECT_FALSE(sg->interval_eligible(foreign));
    EXPECT_TRUE(sg->node_classes(foreign).empty());
    EXPECT_FALSE(sg->interval_eligible(foreign));
}
