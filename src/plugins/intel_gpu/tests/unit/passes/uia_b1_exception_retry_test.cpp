// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-fix B-1: after an exception in prepare_primitive() the next execute() of the SAME network has to produce the reference output, whatever the
// window the exception hit (spec: round exception path of UIA-1a, I-U7). update_shape() assigns SHAPE_CHANGED from a layout comparison, so a retry
// with the same shape does not redo update_impl / realloc unless the exception path demands it.
//
// Every test runs a network with the injected fault and a twin network without it, with the same inputs, and compares the outputs elementwise.
// A test whose fault does not fire (the window is not reachable in this configuration) is skipped and counted as "uncovered".

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "primitive_inst.h"
#include "primitive_inst_test_helper.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;
using fault_site = primitive_inst::fault_site;

namespace {

ExecutionConfig b1_cfg(engine& eng) {
    ExecutionConfig c = get_test_default_config(eng);
    c.set_property(ov::intel_gpu::optimize_data(true));
    c.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    return c;
}

memory::ptr f32_input(engine& e, const ov::PartialShape& ps, int seed) {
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

// Disarms the one shot hook on scope exit so that a failing test cannot poison the next one.
struct fault_disarm {
    ~fault_disarm() {
        primitive_inst::arm_fault_for_test("", fault_site::prepare_entry);
    }
};

// A pair of networks (faulty, reference) fed with the same inputs. Inputs are kept alive for the whole test: a stale kernel argument must not
// point into freed memory (that would hide the defect behind a device fault).
struct twin {
    std::shared_ptr<network> net;
    std::shared_ptr<network> ref;
    std::vector<memory::ptr> keep;

    twin(engine& eng, topology t, const ExecutionConfig& cfg)
        : net(get_network(eng, t, cfg, get_test_stream_ptr(), false)),
          ref(get_network(eng, t, cfg, get_test_stream_ptr(), false)) {}

    void feed(const std::vector<std::string>& ids, const std::vector<ov::PartialShape>& shapes, int seed) {
        auto& eng = get_test_engine();
        for (size_t k = 0; k < ids.size(); ++k) {
            auto m = f32_input(eng, shapes[k], seed + static_cast<int>(k));
            keep.push_back(m);
            net->set_input_data(ids[k], m);
            ref->set_input_data(ids[k], m);
        }
    }
    std::vector<float> run(network& n, const std::string& out) {
        return read_f32(n.execute().at(out).get_memory());
    }
};

topology chain_topo() {
    layout dyn4{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};
    topology t;
    t.add(input_layout("in", dyn4));
    t.add(activation("A", input_info("in"), activation_func::abs));
    t.add(activation("B", input_info("A"), activation_func::relu));
    return t;
}

const ov::PartialShape kBig{1, 40, 30, 20};
const ov::PartialShape kSmall{1, 4, 3, 2};
const ov::PartialShape kMid{1, 12, 10, 5};

}  // namespace

// T1a: the exception hits after update_shape() wrote the new layouts, before update_impl()/realloc. Retry with the same shape, growing: the output
// buffer of the node is too small for the new layout. Without the fix the retry writes past the buffer (a device fault, CL_OUT_OF_RESOURCES, that
// poisons the process: run it alone).
TEST(uia_b1_exception_retry, T1a_same_shape_retry_after_update_shape_grow) {
    fault_disarm guard;
    auto& eng = get_test_engine();
    twin tw(eng, chain_topo(), b1_cfg(eng));
    tw.feed({"in"}, {kSmall}, 1);
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));

    tw.feed({"in"}, {kBig}, 2);
    primitive_inst::arm_fault_for_test("A", fault_site::after_update_shape);
    ASSERT_ANY_THROW(tw.net->execute());
    auto a = tw.net->get_primitive("A");
    auto out = tw.run(*tw.net, "B");
    EXPECT_EQ(out, tw.run(*tw.ref, "B")) << "the retry ran a stale impl / buffer";
    ASSERT_NE(a->output_memory_ptr(), nullptr);
    EXPECT_GE(a->output_memory_ptr()->size(), a->get_output_layout().bytes_count());
}

// T1a_down: same as T1a but shrinking (the stale buffer is big enough; regression guard, passes without the fix).
TEST(uia_b1_exception_retry, T1a_down_same_shape_retry_after_update_shape_shrink) {
    fault_disarm guard;
    auto& eng = get_test_engine();
    twin tw(eng, chain_topo(), b1_cfg(eng));
    tw.feed({"in"}, {kBig}, 1);
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));

    tw.feed({"in"}, {kSmall}, 2);
    primitive_inst::arm_fault_for_test("A", fault_site::after_update_shape);
    ASSERT_ANY_THROW(tw.net->execute());
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));
}

// T1b: after the exception the retry comes with a different shape (the comparison sees a change, everything is redone even before the fix).
TEST(uia_b1_exception_retry, T1b_different_shape_retry_after_update_shape) {
    fault_disarm guard;
    auto& eng = get_test_engine();
    twin tw(eng, chain_topo(), b1_cfg(eng));
    tw.feed({"in"}, {kSmall}, 1);
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));

    tw.feed({"in"}, {kBig}, 2);
    primitive_inst::arm_fault_for_test("A", fault_site::after_update_shape);
    ASSERT_ANY_THROW(tw.net->execute());
    tw.feed({"in"}, {kMid}, 3);
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));
}

// T3a: the exception hits between the release of the old pool block and the acquisition of a new one. Retry with a smaller shape: the node must not
// keep an output buffer that the pool no longer knows (a ghost buffer another node may be handed).
TEST(uia_b1_exception_retry, T3a_pool_get_after_release_then_smaller_shape) {
    fault_disarm guard;
    auto& eng = get_test_engine();
    twin tw(eng, chain_topo(), b1_cfg(eng));
    tw.feed({"in"}, {kSmall}, 1);
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));
    auto a = tw.net->get_primitive("A");
    const auto uid = a->get_node().get_unique_id();
    auto& pool = tw.net->get_memory_pool();
    if (a->output_memory_ptr() == nullptr || pool.count_records_with_user(uid, tw.net->get_id()) == 0) {
        GTEST_SKIP() << "A is not a pool user in this configuration (uncovered)";
    }

    tw.feed({"in"}, {kBig}, 2);
    primitive_inst::arm_fault_for_test("A", fault_site::pool_get_after_release);
    if (!(([&] {
            try {
                tw.net->execute();
            } catch (...) {
                return true;
            }
            return false;
        })())) {
        GTEST_SKIP() << "A did not reach a pool re-acquisition for the bigger shape (uncovered)";
    }
    // consistency right after the exception: a bound output buffer must have a pool record
    EXPECT_TRUE(a->output_memory_ptr() == nullptr || pool.count_records_with_user(uid, tw.net->get_id()) >= 1)
        << "A keeps an output buffer that has no pool record (ghost buffer)";

    tw.feed({"in"}, {ov::PartialShape{1, 2, 3, 2}}, 3);
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));
    ASSERT_NE(a->output_memory_ptr(), nullptr);
    EXPECT_GE(pool.count_records_with_user(uid, tw.net->get_id()), 1u) << "A runs on an output buffer that has no pool record";
}

// T13: two consecutive exceptions, then a success.
TEST(uia_b1_exception_retry, T13_two_exceptions_then_success) {
    fault_disarm guard;
    auto& eng = get_test_engine();
    twin tw(eng, chain_topo(), b1_cfg(eng));
    tw.feed({"in"}, {kBig}, 1);
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));

    tw.feed({"in"}, {kSmall}, 2);
    primitive_inst::arm_fault_for_test("A", fault_site::after_update_shape);
    ASSERT_ANY_THROW(tw.net->execute());
    primitive_inst::arm_fault_for_test("B", fault_site::after_update_shape);
    ASSERT_ANY_THROW(tw.net->execute());
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));
}

// T6a: dynamic in-place concat, the exception hits the entry of the second predecessor after the first predecessor updated the shapes of the
// whole group. Retry with the same shapes.
TEST(uia_b1_exception_retry, T6a_inplace_concat_predecessor_prepare_entry_same_shape_retry) {
    fault_disarm guard;
    auto& eng = get_test_engine();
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
    twin tw(eng, t, b1_cfg(eng));
    if (!tw.net->get_primitive("C")->get_node().can_be_optimized()) {
        GTEST_SKIP() << "the concat is not an in-place concat in this configuration (uncovered)";
    }
    const std::vector<std::string> ids = {"in1", "in2", "in3"};
    tw.feed(ids, {{1, 8, 6, 4}, {1, 10, 6, 4}, {1, 6, 6, 4}}, 1);
    EXPECT_EQ(tw.run(*tw.net, "A"), tw.run(*tw.ref, "A"));

    tw.feed(ids, {{1, 4, 3, 2}, {1, 5, 3, 2}, {1, 3, 3, 2}}, 2);
    primitive_inst::arm_fault_for_test("P2", fault_site::prepare_entry);
    ASSERT_ANY_THROW(tw.net->execute());
    EXPECT_EQ(tw.run(*tw.net, "A"), tw.run(*tw.ref, "A"));
}

// T8: a member of a shape_of subgraph throws, same shape retry.
TEST(uia_b1_exception_retry, T8_shape_of_subgraph_member_same_shape_retry) {
    fault_disarm guard;
    auto& eng = get_test_engine();
    auto zeros = eng.allocate_memory(layout{ov::PartialShape{4}, data_types::i32, format::bfyx});
    set_values<int32_t>(zeros, {0, 0, 0, 0});
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}));
    t.add(activation("P", input_info("in"), activation_func::abs));
    t.add(shape_of("S", input_info("P"), data_types::i32));
    t.add(data("Z", zeros));
    t.add(eltwise("E", {input_info("S"), input_info("Z")}, eltwise_mode::sum));
    t.add(reshape("R", input_info("P"), input_info("E"), false, ov::PartialShape::dynamic(4)));
    twin tw(eng, t, b1_cfg(eng));
    if (!tw.net->get_primitive("E")->get_node().is_in_shape_of_subgraph()) {
        GTEST_SKIP() << "E is not a shape_of subgraph member in this configuration (uncovered)";
    }
    tw.feed({"in"}, {kBig}, 1);
    EXPECT_EQ(tw.run(*tw.net, "R"), tw.run(*tw.ref, "R"));

    tw.feed({"in"}, {kSmall}, 2);
    primitive_inst::arm_fault_for_test("E", fault_site::after_update_shape);
    ASSERT_ANY_THROW(tw.net->execute());
    std::vector<float> out;
    ASSERT_NO_THROW(out = tw.run(*tw.net, "R")) << "the retry reshaped with a stale shape pattern";
    EXPECT_EQ(out, tw.run(*tw.ref, "R"));
}

// T5: the exception hits before the weights reorder is enqueued. The reordered weights cache must not keep the (uninitialised) memory of the failed
// reorder. Needs a dynamic convolution that reorders its weights.
TEST(uia_b1_exception_retry, T5_weights_reorder_before_enqueue_then_retry) {
    fault_disarm guard;
    auto& eng = get_test_engine();
    auto weights = eng.allocate_memory(layout{ov::PartialShape{16, 8, 3, 3}, data_types::f32, format::bfyx});
    std::vector<float> wv(16 * 8 * 3 * 3);
    for (size_t i = 0; i < wv.size(); ++i) {
        wv[i] = static_cast<float>(static_cast<int>((i * 3 + 1) % 7) - 3) * 0.25f;
    }
    set_values(weights, wv);
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{1, 8, -1, -1}, data_types::f32, format::bfyx}));
    t.add(data("W", weights));
    t.add(convolution("conv", input_info("in"), "W", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    twin tw(eng, t, b1_cfg(eng));
    tw.feed({"in"}, {ov::PartialShape{1, 8, 10, 10}}, 1);
    primitive_inst::arm_fault_for_test("conv", fault_site::weights_before_enqueue);
    bool thrown = false;
    try {
        tw.net->execute();
    } catch (...) {
        thrown = true;
    }
    if (!thrown) {
        GTEST_SKIP() << "no weights reorder is enqueued for this convolution (uncovered)";
    }
    EXPECT_EQ(tw.run(*tw.net, "conv"), tw.run(*tw.ref, "conv")) << "the retry used weights of a reorder that never ran";
}

// T15: without an exception the two redo markers stay false in every round; they are raised by an exception and cleared by the successful retry.
TEST(uia_b1_exception_retry, T15_redo_markers_are_false_without_exception) {
    fault_disarm guard;
    auto& eng = get_test_engine();
    twin tw(eng, chain_topo(), b1_cfg(eng));
    auto check = [&](bool expect_raised) {
        for (const char* id : {"A", "B"}) {
            auto inst = tw.net->get_primitive(id);
            EXPECT_EQ(PrimitiveInstTestHelper::get_redo_layouts(inst), expect_raised) << id;
            EXPECT_EQ(PrimitiveInstTestHelper::get_redo_resources(inst), expect_raised) << id;
        }
    };
    check(false);
    for (int r = 0; r < 3; ++r) {
        tw.feed({"in"}, {r == 1 ? kBig : kSmall}, r);
        EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));
        check(false);
    }
    tw.feed({"in"}, {kBig}, 7);
    primitive_inst::arm_fault_for_test("A", fault_site::after_update_shape);
    ASSERT_ANY_THROW(tw.net->execute());
    check(true);
    EXPECT_EQ(tw.run(*tw.net, "B"), tw.run(*tw.ref, "B"));
    check(false);
}
