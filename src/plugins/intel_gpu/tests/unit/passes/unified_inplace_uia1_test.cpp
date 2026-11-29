// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-1b (spec 20 r3.opus.3, 3.6.1): per output port memory state (port_mem_state), provider record (port_provider_ref), the single re-pointing
// primitive bind_output_tensor() / detach_output_tensor() and the provider-swap detection used by realloc_outputs().
//
// In this slice the state is bookkeeping next to the legacy _mem_allocated flag; the tests lock the state transitions, the provider
// record, the persistent ARG_UPDATE_REQUIRED request of the users, and that outputs are unchanged.

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/convolution.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"
#include "primitive_inst_test_helper.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

ExecutionConfig uia1b_cfg(engine& eng) {
    ExecutionConfig c = get_test_default_config(eng);
    c.set_property(ov::intel_gpu::optimize_data(true));
    c.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    return c;
}

memory::ptr uia1b_mem(engine& e, const ov::PartialShape& ps, int seed) {
    auto m = e.allocate_memory(layout{ps, data_types::f32, format::bfyx});
    std::vector<float> v(m->get_layout().count());
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(static_cast<int>((i * 7 + seed * 13) % 23) - 11);
    }
    set_values(m, v);
    return m;
}

std::vector<float> uia1b_read(const memory::ptr& m) {
    std::vector<float> r(m->get_layout().count());
    mem_lock<float, mem_lock_type::read> lock(m, get_test_stream());
    for (size_t i = 0; i < r.size(); i++) {
        r[i] = lock[i];
    }
    return r;
}

std::vector<float> uia1b_ref(const std::vector<float>& in) {
    std::vector<float> r;
    for (float v : in) {
        r.push_back(std::abs(std::max(v, 0.f)));
    }
    return r;
}

// in -> P (relu) -> r (reshape, optimized out) -> U (abs, output)
topology uia1b_topo(bool dynamic) {
    topology t;
    if (dynamic) {
        t.add(input_layout("in1", layout{ov::PartialShape{-1, 4, 8}, data_types::f32, format::bfyx}));
    } else {
        t.add(input_layout("in1", layout{ov::PartialShape{2, 4, 8}, data_types::f32, format::bfyx}));
    }
    t.add(activation("P", input_info("in1"), activation_func::relu));
    t.add(reshape("r", input_info("P"), false, {-1, 8}, ov::PartialShape{-1, 8}, reshape::reshape_mode::base));
    t.add(activation("U", input_info("r"), activation_func::abs));
    return t;
}

}  // namespace

// Port states after a round: the producer owns its buffer, the optimized-out reshape borrows from it (provider recorded), the network input is
// borrowed from the caller, the (output) consumer owns a private buffer.
TEST(unified_inplace_uia1, T_UIA1b_1_port_states_after_round) {
    for (bool dynamic : {false, true}) {
        auto& eng = get_test_engine();
        auto topo = uia1b_topo(dynamic);
        auto net = get_network(eng, topo, uia1b_cfg(eng), get_test_stream_ptr(), false);
        auto in = uia1b_mem(eng, ov::PartialShape{2, 4, 8}, 3);
        const auto in_v = uia1b_read(in);
        net->set_input_data("in1", in);
        auto outs = net->execute();
        EXPECT_EQ(uia1b_read(outs.at("U").get_memory()), uia1b_ref(in_v)) << "dynamic=" << dynamic;

        auto p = net->get_primitive("P");
        auto r = net->get_primitive("r");
        auto u = net->get_primitive("U");
        auto i1 = net->get_primitive("in1");
        ASSERT_TRUE(r->can_be_optimized()) << "dynamic=" << dynamic;
        EXPECT_EQ(i1->get_output_mem_state(0), port_mem_state::aliased_borrowed) << "dynamic=" << dynamic;
        const auto ps = p->get_output_mem_state(0);
        EXPECT_TRUE(ps == port_mem_state::pool_owned || ps == port_mem_state::direct_owned) << "dynamic=" << dynamic << " P state " << static_cast<int>(ps);
        EXPECT_EQ(r->get_output_mem_state(0), port_mem_state::aliased_borrowed) << "dynamic=" << dynamic;
        EXPECT_EQ(r->get_output_provider(0).provider, p.get()) << "dynamic=" << dynamic;
        EXPECT_EQ(r->get_output_provider(0).provider_port, 0u);
        EXPECT_FALSE(r->output_provider_swapped(0)) << "dynamic=" << dynamic;
        const auto us = u->get_output_mem_state(0);
        EXPECT_TRUE(us == port_mem_state::direct_owned || us == port_mem_state::pool_owned) << "dynamic=" << dynamic << " U state " << static_cast<int>(us);
    }
}

// The provider swapped its block: the borrowing port reports it; re-binding refreshes the record, flags the users once, and a second identical
// binding is a no-op (short circuit).
TEST(unified_inplace_uia1, T_UIA1b_2_provider_swap_detection_and_rebind) {
    auto& eng = get_test_engine();
    auto topo = uia1b_topo(false);
    auto net = get_network(eng, topo, uia1b_cfg(eng), get_test_stream_ptr(), false);
    net->set_input_data("in1", uia1b_mem(eng, ov::PartialShape{2, 4, 8}, 5));
    net->execute();
    auto p = net->get_primitive("P");
    auto r = net->get_primitive("r");
    auto u = net->get_primitive("U");
    ASSERT_TRUE(r->can_be_optimized());
    ASSERT_FALSE(r->output_provider_swapped(0));
    // a port that does not borrow never reports a swap
    EXPECT_FALSE(p->output_provider_swapped(0));

    // swap the producer block behind the reshape's back
    auto fresh = eng.allocate_memory(p->output_memory_ptr()->get_layout());
    p->set_output_memory(fresh, false, 0);
    EXPECT_TRUE(r->output_provider_swapped(0)) << "the producer block changed since the binding";
    EXPECT_FALSE(p->output_provider_swapped(0));

    u->unset_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
    r->update_output_memory();  // re-points the borrowing port through bind_output_tensor()
    EXPECT_FALSE(r->output_provider_swapped(0));
    EXPECT_TRUE(eng.is_the_same_buffer(*r->output_memory_ptr(), *fresh));
    EXPECT_EQ(r->get_output_provider(0).provider, p.get());
    EXPECT_TRUE(u->get_flag(ExecutionFlags::ARG_UPDATE_REQUIRED)) << "the direct user must re-read the binding";

    // same binding again: nothing changes, the users are not flagged
    u->unset_flag(ExecutionFlags::ARG_UPDATE_REQUIRED);
    r->update_output_memory();
    EXPECT_FALSE(u->get_flag(ExecutionFlags::ARG_UPDATE_REQUIRED)) << "an unchanged binding is a no-op";
    EXPECT_FALSE(r->output_provider_swapped(0));
}

// detach returns pool memory of an owned port and unbinds it; a borrowed port is just unbound
TEST(unified_inplace_uia1, T_UIA1b_3_detach_output_tensor) {
    auto& eng = get_test_engine();
    auto topo = uia1b_topo(true);
    auto net = get_network(eng, topo, uia1b_cfg(eng), get_test_stream_ptr(), false);
    net->set_input_data("in1", uia1b_mem(eng, ov::PartialShape{2, 4, 8}, 7));
    net->execute();
    auto p = net->get_primitive("P");
    auto r = net->get_primitive("r");
    ASSERT_TRUE(r->can_be_optimized());
    ASSERT_NE(r->get_output_mem_state(0), port_mem_state::unbound);
    r->detach_output_tensor(0);
    EXPECT_EQ(r->get_output_mem_state(0), port_mem_state::unbound);
    EXPECT_EQ(r->output_memory_ptr(0), nullptr);
    EXPECT_EQ(r->get_output_provider(0).provider, nullptr);
    EXPECT_FALSE(r->output_provider_swapped(0));
    // the provider is untouched
    EXPECT_NE(p->output_memory_ptr(0), nullptr);
    p->detach_output_tensor(0);
    EXPECT_EQ(p->get_output_mem_state(0), port_mem_state::unbound);
    EXPECT_EQ(p->output_memory_ptr(0), nullptr);
}

// Dynamic rounds: shape growth swaps the producer block, shrinking keeps it; after every round the borrowing port has re-bound (not swapped) and
// the output is right. Locks that the provider record follows the producer through realloc.
TEST(unified_inplace_uia1, T_UIA1b_4_dynamic_rounds_provider_follows_producer) {
    auto& eng = get_test_engine();
    auto topo = uia1b_topo(true);
    auto net = get_network(eng, topo, uia1b_cfg(eng), get_test_stream_ptr(), false);
    const std::vector<int> batches = {1, 2, 2, 5, 3, 9, 9, 1};
    for (size_t k = 0; k < batches.size(); ++k) {
        auto in = uia1b_mem(eng, ov::PartialShape{batches[k], 4, 8}, static_cast<int>(k) + 1);
        const auto in_v = uia1b_read(in);
        net->set_input_data("in1", in);
        auto outs = net->execute();
        {
            // the output buffer may be pre-allocated larger than the logical shape: compare the logical prefix
            auto got = uia1b_read(outs.at("U").get_memory());
            const auto exp = uia1b_ref(in_v);
            ASSERT_GE(got.size(), exp.size()) << "round " << k;
            got.resize(exp.size());
            EXPECT_EQ(got, exp) << "round " << k;
        }
        auto p = net->get_primitive("P");
        auto r = net->get_primitive("r");
        ASSERT_TRUE(r->can_be_optimized()) << "round " << k;
        EXPECT_EQ(r->get_output_mem_state(0), port_mem_state::aliased_borrowed) << "round " << k;
        EXPECT_EQ(r->get_output_provider(0).provider, p.get()) << "round " << k;
        EXPECT_FALSE(r->output_provider_swapped(0)) << "round " << k;
        EXPECT_TRUE(eng.is_the_same_buffer(*r->output_memory_ptr(), *p->output_memory_ptr())) << "round " << k;
    }
}

// The host API pins the output instance (external_locked); the network input stays borrowed.
TEST(unified_inplace_uia1, T_UIA1b_5_external_output_is_locked) {
    auto& eng = get_test_engine();
    auto topo = uia1b_topo(false);
    auto net = get_network(eng, topo, uia1b_cfg(eng), get_test_stream_ptr(), false);
    auto ext = eng.allocate_memory(layout{ov::PartialShape{2, 4, 8}, data_types::f32, format::bfyx});
    net->set_output_memory("U", ext);
    auto in = uia1b_mem(eng, ov::PartialShape{2, 4, 8}, 11);
    const auto in_v = uia1b_read(in);
    net->set_input_data("in1", in);
    auto outs = net->execute();
    (void)outs.at("U").get_memory();  // waits for the producing event
    auto u = net->get_primitive("U");
    EXPECT_EQ(u->get_output_mem_state(0), port_mem_state::external_locked);
    EXPECT_TRUE(eng.is_the_same_buffer(*u->output_memory_ptr(), *ext));
    EXPECT_EQ(uia1b_read(ext), uia1b_ref(in_v));
}

// N-17 with a convolution consumer: dynamic in-place concat of three predecessors feeding a 1x1 convolution, consecutive rounds of identical shape.
// _allocation_done_by_other must survive the unchanged rounds (a reset would make each predecessor zero the shared holder and erase the slots
// written before it). Whether the convolution makes the predecessors zero the holder (need_reset_output_memory) is not forced here: with an
// unpadded holder it does not, so this checks the flag and the numerics, not the zeroing branch itself (recorded as not covered).
TEST(unified_inplace_uia1, T_UIA1b_6_n17_conv_consumer_same_shape_rounds) {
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
    auto w = eng.allocate_memory(layout{ov::PartialShape{2, 12, 1, 1}, data_types::f32, format::bfyx});
    set_values(w, std::vector<float>(24, 1.f));
    t.add(data("w", w));
    t.add(convolution("A", input_info("C"), "w", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    auto net = get_network(eng, t, uia1b_cfg(eng), get_test_stream_ptr(), false);
    if (!net->get_primitive("C")->get_node().can_be_optimized())
        GTEST_SKIP() << "the concat is not an in-place concat in this configuration (uncovered)";
    const std::vector<std::vector<int>> chans = {{4, 5, 3}, {4, 5, 3}, {4, 5, 3}, {2, 6, 4}, {2, 6, 4}};
    for (size_t r = 0; r < chans.size(); ++r) {
        std::vector<float> ref(2 * 6, 0.f);  // [1,2,3,2] -> channel 0 and 1 hold the same sum
        std::vector<float> sum(6, 0.f);
        for (size_t k = 0; k < 3; ++k) {
            auto m = uia1b_mem(eng, ov::PartialShape{1, chans[r][k], 3, 2}, static_cast<int>(r * 3 + k) + 1);
            const auto v = uia1b_read(m);
            for (size_t c = 0; c < static_cast<size_t>(chans[r][k]); ++c)
                for (size_t i = 0; i < 6; ++i) {
                    const float x = v[c * 6 + i];
                    sum[i] += (k == 1) ? std::max(x, 0.f) : std::abs(x);
                }
            net->set_input_data("in" + std::to_string(k + 1), m);
        }
        for (size_t o = 0; o < 2; ++o)
            for (size_t i = 0; i < 6; ++i)
                ref[o * 6 + i] = sum[i];
        auto outs = net->execute();
        auto got = uia1b_read(outs.at("A").get_memory());
        ASSERT_GE(got.size(), ref.size()) << "round " << r;
        got.resize(ref.size());
        for (size_t i = 0; i < ref.size(); ++i)
            EXPECT_NEAR(got[i], ref[i], 1e-3f) << "round " << r << " idx " << i;
        EXPECT_TRUE(PrimitiveInstTestHelper::get_allocation_done_by_other(net->get_primitive("C"))) << "round " << r;
    }
}

// UIA-1b-ii: the static in-place concat slot binding (Pass 2a) and the static reshape view binding happen in network::allocate_primitives(),
// not in the constructors. After construction (no execute) the predecessors share the holder buffer and the reshape borrows from its producer.
TEST(unified_inplace_uia1, T_UIA1b_7_static_slot_and_view_bound_after_construction) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in1", layout{ov::PartialShape{1, 4, 3, 2}, data_types::f32, format::bfyx}));
    t.add(input_layout("in2", layout{ov::PartialShape{1, 5, 3, 2}, data_types::f32, format::bfyx}));
    t.add(activation("P1", input_info("in1"), activation_func::abs));
    t.add(activation("P2", input_info("in2"), activation_func::relu));
    t.add(concatenation("C", {input_info("P1"), input_info("P2")}, 1));
    t.add(reshape("R", input_info("C"), false, {1, 9, 6}, ov::PartialShape{1, 9, 6}, reshape::reshape_mode::base));
    t.add(activation("U", input_info("R"), activation_func::abs));
    auto net = get_network(eng, t, uia1b_cfg(eng), get_test_stream_ptr(), false);
    auto c = net->get_primitive("C");
    if (!c->get_node().can_be_optimized())
        GTEST_SKIP() << "the concat is not in place in this configuration (uncovered)";
    auto p1 = net->get_primitive("P1");
    auto p2 = net->get_primitive("P2");
    auto r = net->get_primitive("R");
    ASSERT_TRUE(c->output_memory_ptr() && p1->output_memory_ptr() && p2->output_memory_ptr());
    EXPECT_TRUE(eng.is_the_same_buffer(*p1->output_memory_ptr(), *c->output_memory_ptr()));
    EXPECT_TRUE(eng.is_the_same_buffer(*p2->output_memory_ptr(), *c->output_memory_ptr()));
    EXPECT_EQ(p1->get_output_mem_state(0), port_mem_state::aliased_borrowed);
    ASSERT_TRUE(r->get_node().can_be_optimized());
    ASSERT_TRUE(r->output_memory_ptr());
    EXPECT_TRUE(eng.is_the_same_buffer(*r->output_memory_ptr(), *c->output_memory_ptr()));
    EXPECT_EQ(r->get_output_mem_state(0), port_mem_state::aliased_borrowed);
    // numerics
    auto m1 = uia1b_mem(eng, ov::PartialShape{1, 4, 3, 2}, 1);
    auto m2 = uia1b_mem(eng, ov::PartialShape{1, 5, 3, 2}, 2);
    auto v1 = uia1b_read(m1);
    auto v2 = uia1b_read(m2);
    net->set_input_data("in1", m1);
    net->set_input_data("in2", m2);
    auto outs = net->execute();
    auto got = uia1b_read(outs.at("U").get_memory());
    std::vector<float> ref;
    for (float v : v1) ref.push_back(std::abs(v));
    for (float v : v2) ref.push_back(std::max(v, 0.f));
    for (auto& v : ref) v = std::abs(v);
    ASSERT_EQ(got.size(), ref.size());
    EXPECT_EQ(got, ref);
}
