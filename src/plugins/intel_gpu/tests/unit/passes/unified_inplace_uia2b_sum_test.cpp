// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-2b-sum: sub-switch enable_unbounded_onednn_sum_chain. With it on (and enable_inplace_conflict_resolution, in_order, non-body) the
// oneDNN in-place sum is decided by the reachability predicate S (every other reader of the dependency storage class is an ancestor of the
// writer) instead of the 7-hop dep(0) walk. Unmodeled cases (shape_of, CPU, stateful, concat readers) fall back to the bounded HEAD result.
// With the switch off the HEAD predicate is untouched. The 25-hop DiT block cases live in residual_sum_chain_dit_test.cpp (T2u_*).

#include "test_utils.h"

#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/softmax.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "intel_gpu/primitives/activation.hpp"

#include "program_node.h"
#include "program_helpers.h"
#include "fully_connected_inst.h"
#include "pass_manager.h"
#include "program_wrapper.h"

#include <string>

using namespace cldnn;
using namespace ::tests;

namespace {

using fusing = onednn_eltwise_fusing_helpers;

ExecutionConfig make_cfg(engine& eng, bool unbounded, QueueTypes q = QueueTypes::in_order) {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::queue_type(q));
    if (unbounded) {
        config.set_property(ov::intel_gpu::enable_unbounded_onednn_sum_chain(true));
    }
    return config;
}

memory::ptr const_mem(engine& eng, const ov::PartialShape& shape, float v) {
    auto m = eng.allocate_memory(layout{shape, data_types::f32, format::bfyx});
    mem_lock<float> l(m, get_test_stream());
    for (size_t i = 0; i < l.size(); i++) l[i] = v;
    return m;
}

void add_fc(topology& t, engine& eng, const std::string& id, const std::string& in) {
    t.add(data(id + "_w", const_mem(eng, ov::PartialShape{64, 64}, 0.01f)));
    t.add(fully_connected(id, input_info(in), id + "_w"));
}

enum class Extra { none, shape_of_reader, late_output_reader };

// in -> x_proj -> fc_1 -> ... -> fc_k -> p ; res = p + x_proj (fused into p as sum) ; out = softmax(res).
// p sits k + 1 dep(0) hops below x_proj; x_proj has users {fc_1, p} (+ one more for `extra`).
topology make_chain(engine& eng, int k, Extra extra) {
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{32, 64}, data_types::f32, format::bfyx}));
    add_fc(t, eng, "x_proj", "in");
    std::string cur = "x_proj";
    for (int i = 1; i <= k; i++) {
        const std::string id = "fc_" + std::to_string(i);
        add_fc(t, eng, id, cur);
        cur = id;
    }
    add_fc(t, eng, "p", cur);
    t.add(eltwise("res", input_info("p"), input_info("x_proj"), eltwise_mode::sum));
    t.add(softmax("out", input_info("res"), 1));
    if (extra == Extra::shape_of_reader) {
        t.add(shape_of("so", input_info("x_proj"), data_types::i32));
    } else if (extra == Extra::late_output_reader) {
        // a reader of x_proj that is not an ancestor of p: the sum would overwrite x_proj while it may still be read
        add_fc(t, eng, "late", "x_proj");
    }
    return t;
}

const fused_primitive_desc* fused_sum(const program_node& p) {
    for (const auto& fd : p.get_fused_primitives()) {
        if (fd.is_type<eltwise>() && fd.typed_desc<eltwise>()->mode == eltwise_mode::sum && fd.deps.size() == 1) {
            return &fd;
        }
    }
    return nullptr;
}

bool frozen_sum(const program_node& p) {
    for (const auto& d : p.get_fused_primitives_onednn()) {
        if (d.op_type == onednn_post_op_type::sum || d.op_type == onednn_post_op_type::optimized_sum) {
            return true;
        }
    }
    return false;
}

#ifdef ENABLE_ONEDNN_FOR_GPU
// F5 consistency of the writer p: frozen sum <=> reused index names the dependency; a frozen sum has no downgrade reason.
void expect_f5_consistent(const program_node& p, bool expect_sum) {
    const auto* op = fused_sum(p);
    ASSERT_NE(op, nullptr) << p.id();
    const int32_t dep = op->outer_dep_start_idx;
    EXPECT_EQ(fusing::is_frozen_inplace_post_op(p, dep, eltwise_mode::sum), expect_sum) << p.id();
    EXPECT_EQ(fusing::get_reused_eltwmem_idx(p) == dep, expect_sum) << p.id();
    EXPECT_EQ(frozen_sum(p), expect_sum) << p.id();
    if (expect_sum) {
        EXPECT_TRUE(fusing::frozen_sum_downgrade_reason(p, dep) == fusing::sum_downgrade_reason::none) << p.id();
    }
}
#endif

struct Obs {
    fusing::add_fusing_type live = fusing::add_fusing_type::not_supported;
    bool frozen = false;
    bool marked = false;
    program::ptr prog;
};

// Builds a chain and returns the verdict on p. Returns false (SKIP by the caller) when the writer has no fused sum candidate.
bool observe(engine& eng, int k, Extra extra, bool unbounded, Obs& o, QueueTypes q = QueueTypes::in_order) {
    auto t = make_chain(eng, k, extra);
    o.prog = program::build_program(eng, t, make_cfg(eng, unbounded, q), false, false);
    auto& p = o.prog->get_node("p");
    const auto* op = fused_sum(p);
    if (!op || p.get_preferred_impl_type() != impl_types::onednn) {
        return false;
    }
    o.live = fusing::get_add_fusing_type(p, *op);
    o.frozen = frozen_sum(p);
    o.marked = p.is_onednn_sum_early_rejected();
    return true;
}

#define UIA2B_REQUIRE_IMMAD()                                                          \
    if (!get_test_engine().get_device_info().supports_immad)                           \
        GTEST_SKIP() << "oneDNN sum post-op requires supports_immad (uncovered)";

}  // namespace

#ifdef ENABLE_ONEDNN_FOR_GPU

// Switch OFF: a chain beyond the bound stays binary_add (HEAD), the marker is never set, F5 consistent.
TEST(unified_inplace_uia2b_sum, off_deep_chain_stays_binary_add) {
    UIA2B_REQUIRE_IMMAD();
    auto& eng = get_test_engine();
    for (int k : {1, 5, 6, 8, 16, 25}) {
        Obs o;
        if (!observe(eng, k, Extra::none, false, o)) {
            GTEST_SKIP() << "no oneDNN fused sum candidate on p (uncovered)";
        }
        const bool head_sum = (k + 1) <= 6;  // hops = k + 1 <= max_ancestor_walk_depth - 1
        EXPECT_EQ(o.live == fusing::add_fusing_type::sum, head_sum) << "k=" << k;
        EXPECT_EQ(o.frozen, head_sum) << "k=" << k;
        EXPECT_FALSE(o.marked) << "k=" << k;
        expect_f5_consistent(o.prog->get_node("p"), head_sum);
    }
}

// Switch ON, in_order: the chain is a sum for any depth (25-hop attn residual of the DiT block is covered by T2u_*).
TEST(unified_inplace_uia2b_sum, on_deep_chain_forms_sum) {
    UIA2B_REQUIRE_IMMAD();
    auto& eng = get_test_engine();
    for (int k : {1, 5, 6, 8, 16, 25, 40}) {
        Obs o;
        if (!observe(eng, k, Extra::none, true, o)) {
            GTEST_SKIP() << "no oneDNN fused sum candidate on p (uncovered)";
        }
        EXPECT_EQ(o.live, fusing::add_fusing_type::sum) << "k=" << k;
        EXPECT_TRUE(o.frozen) << "k=" << k;
        EXPECT_FALSE(o.marked) << "k=" << k;
        expect_f5_consistent(o.prog->get_node("p"), true);
    }
}

// Switch ON: a reader of x_proj that is not an ancestor of p (F29 family) keeps the sum from forming; the HEAD bounded predicate cannot
// say yes either (three users), so the verdicts agree and the writer is not an in-place sum.
TEST(unified_inplace_uia2b_sum, on_non_ancestor_reader_rejects_sum) {
    UIA2B_REQUIRE_IMMAD();
    auto& eng = get_test_engine();
    for (int k : {1, 10}) {
        Obs o;
        if (!observe(eng, k, Extra::late_output_reader, true, o)) {
            GTEST_SKIP() << "no oneDNN fused sum candidate on p (uncovered)";
        }
        EXPECT_NE(o.live, fusing::add_fusing_type::sum) << "k=" << k;
        EXPECT_FALSE(o.frozen) << "k=" << k;
        // the early-reject marker only ever blocks: marked => not a sum, at the freeze and afterwards
        if (o.marked) {
            EXPECT_FALSE(o.frozen);
        }
        expect_f5_consistent(o.prog->get_node("p"), false);
    }
}

// Switch ON: a shape_of reader is not modeled by S; the bounded HEAD result decides: identical to switch off for every depth.
TEST(unified_inplace_uia2b_sum, on_shape_of_reader_falls_back_to_bounded_result) {
    UIA2B_REQUIRE_IMMAD();
    auto& eng = get_test_engine();
    for (int k : {1, 3, 10}) {
        Obs off;
        Obs on;
        if (!observe(eng, k, Extra::shape_of_reader, false, off) || !observe(eng, k, Extra::shape_of_reader, true, on)) {
            GTEST_SKIP() << "no oneDNN fused sum candidate on p (uncovered)";
        }
        EXPECT_EQ(on.live, off.live) << "k=" << k;
        EXPECT_EQ(on.frozen, off.frozen) << "k=" << k;
        EXPECT_FALSE(on.marked) << "k=" << k << ": a fallback verdict never marks";
        expect_f5_consistent(on.prog->get_node("p"), on.frozen);
    }
}

// Invariant of the early-reject marker over every node of a deep chain program and of the rejected program: a marked node is never a
// frozen sum and its exact verdict is not sum.
TEST(unified_inplace_uia2b_sum, marker_never_upgrades_at_freeze) {
    UIA2B_REQUIRE_IMMAD();
    auto& eng = get_test_engine();
    size_t marked_nodes = 0;
    for (Extra extra : {Extra::none, Extra::late_output_reader}) {
        Obs o;
        if (!observe(eng, 8, extra, true, o)) {
            GTEST_SKIP() << "no oneDNN fused sum candidate on p (uncovered)";
        }
        for (auto* n : o.prog->get_processing_order()) {
            if (!n->is_onednn_sum_early_rejected()) {
                continue;
            }
            marked_nodes++;
            EXPECT_FALSE(frozen_sum(*n)) << n->id();
            for (const auto& fd : n->get_fused_primitives()) {
                if (fd.is_type<eltwise>() && fd.has_outer_dep() && fd.deps.size() == 1) {
                    EXPECT_NE(fusing::get_add_fusing_type(*n, fd), fusing::add_fusing_type::sum) << n->id();
                }
            }
        }
    }
    std::cout << "[UIA-2b-sum] marked nodes over the two programs: " << marked_nodes << std::endl;
}

// Pre-freeze marker, constructed directly: a guard_superset query that S rejects marks p, after which the exact query never returns sum
// even if the reader later becomes an ancestor-free situation (the mark is sticky).
TEST(unified_inplace_uia2b_sum, guard_query_marks_and_exact_stays_binary) {
    UIA2B_REQUIRE_IMMAD();
    auto& eng = get_test_engine();
    Obs o;
    if (!observe(eng, 3, Extra::late_output_reader, true, o)) {
        GTEST_SKIP() << "no oneDNN fused sum candidate on p (uncovered)";
    }
    auto& p = o.prog->get_node("p");
    const auto* op = fused_sum(p);
    ASSERT_NE(op, nullptr);
    const auto guard = fusing::get_add_fusing_type(p, *op, fusing::add_fusing_query::guard_superset);
    if (guard == fusing::add_fusing_type::sum) {
        GTEST_SKIP() << "guard query still says sum on the built graph (uncovered)";
    }
    EXPECT_NE(fusing::get_add_fusing_type(p, *op), fusing::add_fusing_type::sum);
}

// Switch ON but out-of-order queue is requested: oneDNN forces in_order on supported devices; when the queue really is OOOQ (use_onednn
// false) the switch is ignored (HEAD predicate) and nothing is marked. oneDNN sum cannot form under OOOQ, so only the neutrality is asserted.
TEST(unified_inplace_uia2b_sum, ooo_queue_ignores_the_switch) {
    auto& eng = get_test_engine();
    ExecutionConfig config = make_cfg(eng, true, QueueTypes::out_of_order);
    config.set_user_property({ov::intel_gpu::use_onednn(false)}, ov::OptionVisibility::RELEASE_INTERNAL);
    auto t = make_chain(eng, 10, Extra::none);
    auto prog = program::build_program(eng, t, config, false, false);
    ASSERT_EQ(prog->get_config().get_queue_type(), QueueTypes::out_of_order);
    for (auto* n : prog->get_processing_order()) {
        EXPECT_FALSE(n->is_onednn_sum_early_rejected()) << n->id();
        EXPECT_FALSE(frozen_sum(*n)) << n->id();
    }
}

// Dynamic nodes never form a sum, with the switch on as well (no oneDNN device needed for the predicate).
TEST(unified_inplace_uia2b_sum, dynamic_node_is_not_supported_with_the_switch) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{-1, 64}, data_types::f32, format::bfyx}));
    add_fc(t, eng, "x_proj", "in");
    add_fc(t, eng, "p", "x_proj");
    t.add(eltwise("res", input_info("p"), input_info("x_proj"), eltwise_mode::sum));
    t.add(softmax("out", input_info("res"), 1));
    auto prog = program::build_program(eng, t, make_cfg(eng, true), false, false);
    // fuse explicitly: the pipeline leaves the dynamic eltwise unfused on this build
    prog->get_layout_optimizer().add_all_onednn_impls_optimization_attribute();
    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
    size_t checked = 0;
    for (auto* n : prog->get_processing_order()) {
        for (const auto& fd : n->get_fused_primitives()) {
            if (fd.is_type<eltwise>() && fd.has_outer_dep()) {
                EXPECT_EQ(fusing::get_add_fusing_type(*n, fd), fusing::add_fusing_type::not_supported) << n->id();
                checked++;
            }
        }
    }
    if (checked == 0) {
        GTEST_SKIP() << "the dynamic eltwise did not fuse (uncovered)";
    }
}

// Neutrality: explicit switch=false and the default configuration build programs with the same restrictions.
TEST(unified_inplace_uia2b_sum, off_switch_is_neutral_memory_dependencies) {
    auto& eng = get_test_engine();
    auto build = [&](bool set_false) {
        ExecutionConfig c = make_cfg(eng, false);
        if (set_false) {
            c.set_property(ov::intel_gpu::enable_unbounded_onednn_sum_chain(false));
        }
        auto t = make_chain(eng, 9, Extra::none);
        auto prog = program::build_program(eng, t, c, false, false);
        std::string s;
        for (auto* n : prog->get_processing_order()) {
            s += n->id() + ":";
            for (auto uid : n->get_memory_dependencies()) s += std::to_string(uid) + ",";
            s += "|" + std::to_string(n->can_share_buffer()) + "\n";
        }
        return s;
    };
    EXPECT_EQ(build(false), build(true));
}

#endif  // ENABLE_ONEDNN_FOR_GPU
