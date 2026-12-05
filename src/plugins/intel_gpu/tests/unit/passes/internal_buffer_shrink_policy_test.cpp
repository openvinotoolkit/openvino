// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// realloc_intermediates: descriptor-count shrink policy. Small surplus internal buffers stay held (parked) so alternating shapes do not
// free and re-create tiny pool blocks (granite-4.0-h-small: 132 -> 137 allocations); large ones are released.

#include "test_utils.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "activation_inst.h"
#include "primitive_inst.h"
#include "program_node.h"

using namespace cldnn;
using namespace ::tests;

namespace {

struct ibshrink_abs_impl : public typed_primitive_impl<activation> {
    using parent = typed_primitive_impl<activation>;
    std::function<std::vector<BufferDescriptor>(const kernel_impl_params&)> descs;
    explicit ibshrink_abs_impl(std::function<std::vector<BufferDescriptor>(const kernel_impl_params&)> d)
        : parent("ibshrink_abs", true), descs(std::move(d)) {}
    const std::string& get_type_info() const override {
        static const std::string name = "ibshrink_abs_impl";
        return name;
    }
    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& p) const override {
        return descs(p);
    }
    void init_kernels(const kernels_cache&, const kernel_impl_params&) override {}
    std::unique_ptr<primitive_impl> clone() const override {
        auto c = std::make_unique<ibshrink_abs_impl>(descs);
        c->m_manager = m_manager;
        return c;
    }
    event::ptr execute_impl(const std::vector<event::ptr>& events, activation_inst& instance) override {
        auto& stream = instance.get_network().get_stream();
        stream.wait_for_events(events);
        auto in = instance.dep_memory_ptr(0);
        auto out = instance.output_memory_ptr();
        cldnn::mem_lock<float, mem_lock_type::read> ip(in, stream);
        cldnn::mem_lock<float, mem_lock_type::write> op(out, stream);
        for (size_t i = 0; i < out->get_layout().count(); ++i) {
            op[i] = std::abs(ip[i]);
        }
        return stream.create_user_event(true);
    }
};

struct round_view {
    size_t ims = 0;
    size_t records = 0;
    std::vector<const void*> ptrs;
    bool device = false;  // internal buffers are usm_device (only then can realloc_intermediates reuse a buffer in place)
};

// Runs batches {1,2,1,2,...}; descs(round) gives the descriptor list. Returns what was observed after each round.
std::vector<round_view> run_rounds(size_t reclaim_min_size, size_t buf_elems, size_t rounds, const std::vector<size_t>& desc_count_per_round) {
    auto& eng = get_test_engine();
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{-1, 16, 4, 4}, data_types::f32, format::bfyx}));
    t.add(activation("act", input_info("in"), activation_func::abs));
    t.add(activation("out", input_info("act"), activation_func::relu));

    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::enable_memory_pool(true));
    cfg.set_property(ov::intel_gpu::output_reclaim_min_size(reclaim_min_size));
    auto prog = program::build_program(eng, t, cfg, false, false);
    auto& n = prog->get_node("act");
    size_t round_idx = 0;
    auto fn = [&](const kernel_impl_params&) {
        std::vector<BufferDescriptor> d;
        for (size_t i = 0; i < desc_count_per_round[round_idx % desc_count_per_round.size()]; ++i) {
            d.emplace_back(buf_elems, ov::element::f32);
        }
        return d;
    };
    auto w = std::make_unique<ibshrink_abs_impl>(fn);
    if (n.get_selected_impl()) {
        w->m_manager = n.get_selected_impl()->m_manager;
    }
    n.set_selected_impl(std::move(w));

    auto strm = eng.create_stream(cfg);
    network net(prog, strm, 0);
    auto inst = net.get_primitive("act");
    std::vector<round_view> out;
    for (size_t r = 0; r < rounds; ++r) {
        const int b = (r % 2 == 0) ? 1 : 2;
        const layout rl{ov::PartialShape{b, 16, 4, 4}, data_types::f32, format::bfyx};
        auto in_m = eng.allocate_memory(rl);
        set_values(in_m, std::vector<float>(rl.count(), -2.0f));
        net.set_input_data("in", in_m);
        auto outs = net.execute();
        strm->finish();
        round_idx = r + 1;  // descs for the next round
        round_view v;
        v.ims = inst->get_intermediates_memories().size();
        v.records = net.get_memory_pool().count_records_with_user(inst->get_node().get_unique_id(), net.get_id());
        for (const auto& m : inst->get_intermediates_memories()) {
            v.device = m->get_allocation_type() == allocation_type::usm_device;
            v.ptrs.push_back(m->buffer_ptr());
        }
        out.push_back(v);
        cldnn::mem_lock<float, mem_lock_type::read> lk(outs.at("out").get_memory(), *strm);
        for (size_t i = 0; i < rl.count(); ++i) {
            EXPECT_EQ(lk[i], 2.0f) << "round " << r;
        }
    }
    return out;
}

}  // namespace

// Small buffers: 3 -> 0 -> 3 -> 0 -> 3. The impl-visible vector follows the descriptors; the pool records and the buffers themselves are
// kept across the 0-descriptor rounds (no free + re-create), output unchanged.
TEST(internal_buffer_shrink_policy, small_buffers_survive_descriptor_count_shrink) {
    // desc_count_per_round[r] is the descriptor count requested during round r
    const auto v = run_rounds(/*reclaim_min_size=*/1024 * 1024, /*buf_elems=*/64, 5, {3, 0, 3, 0, 3});
    ASSERT_EQ(v.size(), 5u);
    EXPECT_EQ(v[0].ims, 3u);
    EXPECT_EQ(v[1].ims, 0u);
    EXPECT_EQ(v[2].ims, 3u);
    EXPECT_EQ(v[3].ims, 0u);
    EXPECT_EQ(v[4].ims, 3u);
    ASSERT_GE(v[0].records, 1u) << "internal buffers are not pool users in this configuration (uncovered)";
    EXPECT_EQ(v[1].records, v[0].records) << "small buffers must stay held (pool records kept) while descriptors are 0";
    EXPECT_EQ(v[2].records, v[0].records);
    EXPECT_EQ(v[3].records, v[0].records);
    EXPECT_EQ(v[4].records, v[0].records);
    // In the unit-test engine the dependencies are usm_host, so the internal buffers are usm_host and realloc_intermediates never reuses them in
    // place (pre-existing rule): the reuse-after-regrowth part is then NOT covered here (pool-record retention above is the evidence).
    if (v[0].device) {
        EXPECT_EQ(v[2].ptrs, v[0].ptrs) << "buffers must be reused after regrowth, not re-created";
        EXPECT_EQ(v[4].ptrs, v[0].ptrs);
    } else {
        std::cout << "[  NOTE    ] internal buffers are not usm_device: reuse-after-regrowth pointer identity not covered" << std::endl;
    }
}

// Large buffers (>= output_reclaim_min_size) are still released on shrink: the big-block path is not weakened.
TEST(internal_buffer_shrink_policy, large_buffers_are_released_on_descriptor_count_shrink) {
    const auto v = run_rounds(/*reclaim_min_size=*/1024, /*buf_elems=*/1024, 5, {3, 0, 3, 0, 3});  // 4096 B each >= 1024 B
    ASSERT_EQ(v.size(), 5u);
    EXPECT_EQ(v[0].ims, 3u);
    EXPECT_EQ(v[1].ims, 0u);
    ASSERT_GE(v[0].records, 1u) << "internal buffers are not pool users in this configuration (uncovered)";
    // records = output record (1) + one per internal buffer: the 3 internal records must be gone after the shrink
    EXPECT_EQ(v[1].records + 3, v[0].records) << "large surplus buffers must be released to the pool";
    EXPECT_EQ(v[2].ims, 3u);
    EXPECT_EQ(v[3].records + 3, v[0].records);
}

// Partial shrink 3 -> 1 -> 3 with small buffers: slot 0 stays live, slots 1..2 are parked and come back.
TEST(internal_buffer_shrink_policy, partial_shrink_parks_only_the_tail) {
    const auto v = run_rounds(1024 * 1024, 64, 5, {3, 1, 3, 1, 3});
    ASSERT_EQ(v.size(), 5u);
    EXPECT_EQ(v[1].ims, 1u);
    ASSERT_GE(v[0].records, 1u);
    EXPECT_EQ(v[1].records, v[0].records);
    EXPECT_EQ(v[2].ims, 3u);
    if (v[0].device) {
        EXPECT_EQ(v[2].ptrs, v[0].ptrs);
    }
}
