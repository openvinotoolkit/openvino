// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// UIA-1b-fix: a static optimized (can_be_optimized) crop must not allocate its output at construction. Commit 046df4b0f0 moved the
// constructor-time view binding of the reshape out of the constructor, so the crop's update_output_memory() returned early
// (input_memory_ptr()==nullptr) and the block allocated by allocate_output() lingered until allocate_primitives() bound the views,
// producing a construction-time peak above the steady-state footprint.
//
// V1/V3: device-memory peak of network construction equals the footprint after construction (within less than one transient crop block).
// V2:    alloc trace has no record for static cbo crop nodes; crop output aliases the producer buffer.
// V4:    lazy input_layout feeding a static cbo crop, two rounds with different buffers.
// T1b:   probes (static in-place concat predecessor with second user / non-cbo reorder predecessor) record construction peak vs steady state.

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/crop.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "primitive_inst.h"
#include "program_node.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

constexpr int64_t kF = 4, kY = 8, kX = 4096;  // producer [1, kF, kY, kX] f32; every crop takes kY/4 rows

uint64_t used_device_total(engine& e) {
    uint64_t s = 0;
    for (auto t : {allocation_type::cl_mem, allocation_type::usm_host, allocation_type::usm_shared, allocation_type::usm_device}) {
        s += e.get_used_device_memory(t);
    }
    return s;
}

struct expected_out {
    primitive_id id;
    std::function<std::vector<float>(const std::vector<float>&)> make;
};

struct scenario {
    topology t;
    layout in_layout;
    std::vector<primitive_id> crops;  // must be static can_be_optimized
    std::vector<primitive_id> views;  // other optimized view nodes (reshape/reorder), must be can_be_optimized
    std::vector<expected_out> outs;
};

std::vector<float> make_input(size_t n, int seed) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<float>(static_cast<int>((i * 7 + static_cast<size_t>(seed) * 13) % 23) - 11) * 0.25f;
    }
    return v;
}

// P(v) = 2v + 1 ; every output is relu of a slice of P
float prod(float v) {
    return 2.f * v + 1.f;
}

// rows [y0, y0+n) of every feature of P (P flat = input flat), then relu
std::vector<float> rows(const std::vector<float>& in, int64_t y0, int64_t n) {
    std::vector<float> r;
    for (int64_t f = 0; f < kF; ++f) {
        for (int64_t y = y0; y < y0 + n; ++y) {
            for (int64_t x = 0; x < kX; ++x) {
                r.push_back(std::max(0.f, prod(in[static_cast<size_t>((f * kY + y) * kX + x)])));
            }
        }
    }
    return r;
}

crop mk_crop(const primitive_id& id, const input_info& in, int64_t y0, int64_t n) {
    return crop(id, in, tensor(1, static_cast<int>(kF), static_cast<int>(kX), static_cast<int>(n)), tensor(0, 0, 0, static_cast<int>(y0)));
}

topology add_producer(topology t, bool with_reshape, layout& in_l) {
    if (with_reshape) {
        in_l = layout{ov::PartialShape{1, kF, kY * kX / 512, 512}, data_types::f32, format::bfyx};
    } else {
        in_l = layout{ov::PartialShape{1, kF, kY, kX}, data_types::f32, format::bfyx};
    }
    t.add(input_layout("in", in_l));
    t.add(activation("P", input_info("in"), activation_func::linear, activation_additional_params{2.f, 1.f}));
    return t;
}

// variant A: P -> reshape -> 4 crops -> relu
// variant D: P -> 4 crops -> relu
scenario make_split(bool with_reshape) {
    scenario s;
    s.t = add_producer(topology{}, with_reshape, s.in_layout);
    input_info src("P");
    if (with_reshape) {
        s.t.add(reshape("R", input_info("P"), false, {1, kF, kY, kX}, ov::PartialShape{1, kF, kY, kX}, reshape::reshape_mode::base));
        src = input_info("R");
        s.views.push_back("R");
    }
    for (int k = 0; k < 4; ++k) {
        const auto c = "c" + std::to_string(k);
        const auto o = "o" + std::to_string(k);
        s.t.add(mk_crop(c, src, 2 * k, 2));
        s.t.add(activation(o, input_info(c), activation_func::relu));
        s.crops.push_back(c);
        s.outs.push_back({o, [k](const std::vector<float>& in) { return rows(in, 2 * k, 2); }});
    }
    return s;
}

// variant B: P -> c1(y0..4, cbo) -> c2(y2..4 of c1, compute: a crop of a crop is not in-place) -> reshape(cbo) -> relu ; P -> c3(y4..8, cbo) -> relu
// variant C: P -> c1(y0..4, compute because its user is a reorder) -> reorder(no-op) -> reshape -> relu ; P -> c3(cbo) -> relu
scenario make_chain(bool with_reorder) {
    scenario s;
    s.t = add_producer(topology{}, false, s.in_layout);
    s.t.add(mk_crop("c1", input_info("P"), 0, 4));
    if (with_reorder) {
        s.t.add(reorder("ro", input_info("c1"), format::bfyx, data_types::f32));
        s.t.add(reshape("Rb", input_info("ro"), false, {1, kF, 2, 2 * kX}, ov::PartialShape{1, kF, 2, 2 * kX}, reshape::reshape_mode::base));
        s.t.add(activation("ob", input_info("Rb"), activation_func::relu));
        s.outs.push_back({"ob", [](const std::vector<float>& in) { return rows(in, 0, 4); }});
    } else {
        s.crops.push_back("c1");
        s.t.add(mk_crop("c2", input_info("c1"), 2, 2));
        s.t.add(reshape("Rb", input_info("c2"), false, {1, kF, 1, 2 * kX}, ov::PartialShape{1, kF, 1, 2 * kX}, reshape::reshape_mode::base));
        s.views.push_back("Rb");
        s.t.add(activation("ob", input_info("Rb"), activation_func::relu));
        s.outs.push_back({"ob", [](const std::vector<float>& in) { return rows(in, 2, 2); }});
    }
    s.t.add(mk_crop("c3", input_info("P"), 4, 4));
    s.crops.push_back("c3");
    s.t.add(activation("oc", input_info("c3"), activation_func::relu));
    s.outs.push_back({"oc", [](const std::vector<float>& in) { return rows(in, 4, 4); }});
    return s;
}

struct measured {
    uint64_t cur0 = 0, cur1 = 0, peak = 0, crop_bytes = 0, pool_bytes = 0;
    std::string skip_reason;
};

ExecutionConfig cfg_for(engine& e, bool pool, int trace = 0) {
    ExecutionConfig c = get_test_default_config(e);
    c.set_property(ov::intel_gpu::optimize_data(true));
    c.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    c.set_property(ov::intel_gpu::enable_memory_pool(pool));
#ifdef GPU_DEBUG_CONFIG
    if (trace > 0) {
        c.set_user_property({ov::intel_gpu::dump_alloc_trace(trace)});
    }
#else
    (void)trace;
#endif
    return c;
}

// Builds the scenario on a fresh engine, checks construction peak and outputs. Returns false (m.skip_reason set) if the scenario premise fails.
#ifdef GPU_DEBUG_CONFIG
using trace_records_t = std::vector<alloc_trace_record>;
#else
using trace_records_t = std::vector<int>;  // placeholder: alloc trace exists only with debug caps
#endif
bool run_scenario(const scenario& s, bool pool, measured& m, trace_records_t* trace_out = nullptr) {
    auto eng = create_test_engine();
    m.cur0 = used_device_total(*eng);
    auto cfg = cfg_for(*eng, pool, trace_out ? 2 : 0);
    network net(*eng, s.t, cfg);
    m.cur1 = used_device_total(*eng);
    m.peak = eng->get_max_used_device_memory();
    for (const auto& id : s.crops) {
        std::cout << "[uia1b-cbo] " << id << "=" << net.get_primitive(id)->get_node().can_be_optimized() << std::endl;
    }
    for (const auto& id : s.views) {
        std::cout << "[uia1b-cbo] " << id << "=" << net.get_primitive(id)->get_node().can_be_optimized() << std::endl;
    }
    for (const auto& id : s.crops) {
        auto inst = net.get_primitive(id);
        if (inst->get_node().is_dynamic() || !inst->get_node().can_be_optimized()) {
            m.skip_reason = "premise: crop " + id + " is not a static can_be_optimized node";
            return false;
        }
        m.crop_bytes = std::max<uint64_t>(m.crop_bytes, inst->get_output_layout().bytes_count());
    }
    for (const auto& id : s.views) {
        auto inst = net.get_primitive(id);
        if (!inst->get_node().can_be_optimized()) {
            m.skip_reason = "premise: view " + id + " is not can_be_optimized";
            return false;
        }
    }
#ifdef GPU_DEBUG_CONFIG
    if (trace_out) {
        *trace_out = net.get_alloc_trace_records();
    }
#endif
    m.pool_bytes = net.get_memory_pool().get_total_mem_pool_size(allocation_type::usm_device);

    auto in_data = make_input(s.in_layout.count(), 1);
    auto in_mem = eng->allocate_memory(s.in_layout);
    {
        mem_lock<float> l(in_mem, net.get_stream());
        std::copy(in_data.begin(), in_data.end(), l.begin());
    }
    net.set_input_data("in", in_mem);
    auto outputs = net.execute();
    for (const auto& eo : s.outs) {
        auto ref = eo.make(in_data);
        auto om = outputs.at(eo.id).get_memory();
        mem_lock<float> l(om, net.get_stream());
        EXPECT_EQ(l.size(), ref.size()) << eo.id;
        size_t bad = 0;
        for (size_t i = 0; i < std::min(l.size(), ref.size()); ++i) {
            if (std::fabs(l[i] - ref[i]) > 1e-5f) {
                ++bad;
            }
        }
        EXPECT_EQ(bad, 0u) << "output " << eo.id << " mismatches the reference";
    }
    std::cout << "[uia1b] pool=" << pool << " cur0=" << m.cur0 << " cur1=" << m.cur1 << " peak=" << m.peak << " peak-cur1=" << (m.peak - m.cur1)
              << " crop_bytes=" << m.crop_bytes << " pool_dev_bytes=" << m.pool_bytes << std::endl;
    return true;
}

void check_peak(const scenario& s) {
    for (bool pool : {true, false}) {
        measured m;
        if (!run_scenario(s, pool, m)) {
            GTEST_SKIP() << m.skip_reason;
        }
        ASSERT_GT(m.crop_bytes, 0u);
        EXPECT_LT(m.peak - m.cur1, m.crop_bytes) << "construction peak exceeds steady-state footprint by a transient crop block (pool=" << pool << ")";
        if (m.peak != m.cur1) {
            std::cout << "[uia1b] report: peak != cur1 by " << (m.peak - m.cur1) << " bytes (pool=" << pool << ")" << std::endl;
        }
    }
}

}  // namespace

TEST(uia1b_ctor_transient_peak, V1_split_after_reshape) {
    check_peak(make_split(true));
}

TEST(uia1b_ctor_transient_peak, V3_producer_direct_split) {
    check_peak(make_split(false));
}

TEST(uia1b_ctor_transient_peak, V3_crop_crop_reshape_chain) {
    check_peak(make_chain(false));
}

TEST(uia1b_ctor_transient_peak, V3_crop_reorder_reshape_chain) {
    check_peak(make_chain(true));
}

TEST(uia1b_ctor_transient_peak, V2_static_crop_view_no_ctor_allocation) {
#ifndef GPU_DEBUG_CONFIG
    GTEST_SKIP() << "alloc trace needs GPU_DEBUG_CONFIG";
#else
    auto s = make_split(true);
    auto eng = create_test_engine();
    auto cfg = cfg_for(*eng, true, 2);
    network net(*eng, s.t, cfg);
    for (const auto& id : s.crops) {
        auto inst = net.get_primitive(id);
        if (inst->get_node().is_dynamic() || !inst->get_node().can_be_optimized()) {
            GTEST_SKIP() << "premise: " << id << " not static cbo";
        }
    }
    const auto recs = net.get_alloc_trace_records();
    for (const auto& r : recs) {
        std::cout << "[uia1b-trace] " << r.node_id << " port=" << r.port << " bytes=" << r.bytes << " pooled=" << r.pooled << " internal=" << r.is_internal_buffer
                  << std::endl;
        for (const auto& id : s.crops) {
            EXPECT_NE(r.node_id, id) << "static cbo crop has an allocation record";
        }
    }
    // after construction the crop is bound (or left unbound and bound at first execute) but never to a private block of its own
    auto prod_inst = net.get_primitive("P");
    for (const auto& id : s.crops) {
        auto inst = net.get_primitive(id);
        if (inst->outputs_allocated()) {
            EXPECT_TRUE(eng->is_the_same_buffer(inst->output_memory(), prod_inst->output_memory())) << id << " does not alias its producer";
        }
    }
#endif
}

TEST(uia1b_ctor_transient_peak, V4_lazy_input_layout_feeds_static_crop) {
    scenario s;
    s.in_layout = layout{ov::PartialShape{1, kF, kY, kX}, data_types::f32, format::bfyx};
    s.t.add(input_layout("in", s.in_layout));
    for (int k = 0; k < 4; ++k) {
        s.t.add(mk_crop("c" + std::to_string(k), input_info("in"), 2 * k, 2));
        s.t.add(activation("o" + std::to_string(k), input_info("c" + std::to_string(k)), activation_func::relu));
    }
    auto eng = create_test_engine();
    auto cfg = cfg_for(*eng, true);
    network net(*eng, s.t, cfg);
    for (int k = 0; k < 4; ++k) {
        auto inst = net.get_primitive("c" + std::to_string(k));
        if (inst->get_node().is_dynamic() || !inst->get_node().can_be_optimized()) {
            GTEST_SKIP() << "premise: crop c" << k << " is not static cbo";
        }
        if (inst->outputs_allocated()) {
            auto in_inst = net.get_primitive("in");
            ASSERT_TRUE(in_inst->outputs_allocated());
            EXPECT_TRUE(eng->is_the_same_buffer(inst->output_memory(), in_inst->output_memory()));
        }
    }
    for (int round = 0; round < 2; ++round) {
        auto in_data = make_input(s.in_layout.count(), 5 + round);
        auto in_mem = eng->allocate_memory(s.in_layout);
        {
            mem_lock<float> l(in_mem, net.get_stream());
            std::copy(in_data.begin(), in_data.end(), l.begin());
        }
        net.set_input_data("in", in_mem);
        auto outputs = net.execute();
        for (int k = 0; k < 4; ++k) {
            std::vector<float> ref;
            for (int64_t f = 0; f < kF; ++f) {
                for (int64_t y = 2 * k; y < 2 * k + 2; ++y) {
                    for (int64_t x = 0; x < kX; ++x) {
                        ref.push_back(std::max(0.f, in_data[static_cast<size_t>((f * kY + y) * kX + x)]));
                    }
                }
            }
            auto om = outputs.at("o" + std::to_string(k)).get_memory();
            mem_lock<float> l(om, net.get_stream());
            ASSERT_EQ(l.size(), ref.size());
            size_t bad = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                if (std::fabs(l[i] - ref[i]) > 1e-6f) {
                    ++bad;
                }
            }
            EXPECT_EQ(bad, 0u) << "round " << round << " out o" << k;
        }
    }
}

TEST(uia1b_ctor_transient_peak, V6_trace_has_no_static_cbo_crop_direct_records) {
#ifndef GPU_DEBUG_CONFIG
    GTEST_SKIP() << "alloc trace needs GPU_DEBUG_CONFIG";
#else
    auto s = make_split(true);
    for (bool pool : {true, false}) {
        measured m;
        trace_records_t recs;
        if (!run_scenario(s, pool, m, &recs)) {
            GTEST_SKIP() << m.skip_reason;
        }
        uint64_t total = 0;
        size_t n_pooled = 0;
        for (const auto& r : recs) {
            total += r.bytes;
            n_pooled += r.pooled ? 1 : 0;
            for (const auto& id : s.crops) {
                EXPECT_NE(r.node_id, id);
            }
        }
        // signature compared across binaries by the caller (before/after the fix): records, pooled records, bytes, pool bytes, cur1
        std::cout << "[uia1b-sig] pool=" << pool << " records=" << recs.size() << " pooled=" << n_pooled << " bytes=" << total << " pool_dev_bytes=" << m.pool_bytes
                  << " cur1=" << m.cur1 << std::endl;
    }
#endif
}

// V3 (F26 fix scope): crops that are NOT static can_be_optimized keep their construction-time allocation and stay correct.
TEST(uia1b_ctor_transient_peak, V3_non_optimized_crop_still_allocates_at_construction) {
#ifndef GPU_DEBUG_CONFIG
    GTEST_SKIP() << "alloc trace needs GPU_DEBUG_CONFIG";
#else
    auto s = make_chain(true);  // c1 feeds a reorder: compute crop, not cbo
    auto eng = create_test_engine();
    auto cfg = cfg_for(*eng, true, 2);
    network net(*eng, s.t, cfg);
    auto c1 = net.get_primitive("c1");
    if (c1->get_node().can_be_optimized()) {
        GTEST_SKIP() << "premise: c1 is unexpectedly can_be_optimized";
    }
    bool found = false;
    for (const auto& r : net.get_alloc_trace_records()) {
        if (r.node_id == "c1") {
            found = true;
        }
    }
    EXPECT_TRUE(found) << "non-optimized crop has no allocation record";
    EXPECT_TRUE(c1->outputs_allocated());
    auto in_data = make_input(s.in_layout.count(), 3);
    auto in_mem = eng->allocate_memory(s.in_layout);
    {
        mem_lock<float> l(in_mem, net.get_stream());
        std::copy(in_data.begin(), in_data.end(), l.begin());
    }
    net.set_input_data("in", in_mem);
    auto outputs = net.execute();
    for (const auto& eo : s.outs) {
        auto ref = eo.make(in_data);
        mem_lock<float> l(outputs.at(eo.id).get_memory(), net.get_stream());
        ASSERT_EQ(l.size(), ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            ASSERT_NEAR(l[i], ref[i], 1e-5f) << eo.id << " @" << i;
        }
    }
#endif
}

// V3: a dynamic crop is untouched by the fix (is_dynamic() keeps the old allocation decision) and computes the right values.
TEST(uia1b_ctor_transient_peak, V3_dynamic_crop_unchanged) {
    layout dl{ov::PartialShape{-1, kF, kY, kX}, data_types::f32, format::bfyx};
    topology t;
    t.add(input_layout("in", dl));
    t.add(crop("c0", input_info("in"), tensor(1, 1, static_cast<int>(kX), 2), tensor(0, 0, 0, 0)));  // feature 0, rows 0..1, zero offsets
    t.add(activation("o0", input_info("c0"), activation_func::relu));
    auto eng = create_test_engine();
    auto cfg = cfg_for(*eng, true);
    network net(*eng, t, cfg);
    ASSERT_TRUE(net.get_primitive("c0")->get_node().is_dynamic());
    // A crop of the reference/offset form has axis=-1. It must not be made an in-place view: indexing the dynamic padding mask with the axis
    // is out of bounds (access violation on MSVC; caught by this test on Windows CI).
    ASSERT_EQ(net.get_primitive("c0")->get_node().as<crop>().get_primitive()->axis, -1);
    ASSERT_FALSE(net.get_primitive("c0")->get_node().can_be_optimized());
    layout sl{ov::PartialShape{1, kF, kY, kX}, data_types::f32, format::bfyx};
    auto in_data = make_input(sl.count(), 2);
    auto in_mem = eng->allocate_memory(sl);
    {
        mem_lock<float> l(in_mem, net.get_stream());
        std::copy(in_data.begin(), in_data.end(), l.begin());
    }
    net.set_input_data("in", in_mem);
    auto outputs = net.execute();
    std::vector<float> ref;
    for (int64_t f = 0; f < 1; ++f) {
        for (int64_t y = 0; y < 2; ++y) {
            for (int64_t x = 0; x < kX; ++x) {
                ref.push_back(std::max(0.f, in_data[static_cast<size_t>((f * kY + y) * kX + x)]));
            }
        }
    }
    mem_lock<float> l(outputs.at("o0").get_memory(), net.get_stream());
    ASSERT_EQ(l.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        ASSERT_NEAR(l[i], ref[i], 1e-6f) << "@" << i;
    }
}

// T1-b probes -------------------------------------------------------------------------------------------------------------------

// Static in-place concat whose predecessor Pk has a second user (eltwise), plus a non-cbo reorder predecessor.
// DISABLED: reproduces the concat-side construction transient (concatenation.cpp, conditional T1-b, outside the F26 crop fix): peak-cur1 = 2 x P0_bytes.
TEST(uia1b_ctor_transient_peak, DISABLED_T1b_probe_concat_predecessor_with_second_user) {
    const int64_t Fa = 2, Y = 8, X = 4096;
    layout l{ov::PartialShape{1, Fa, Y, X}, data_types::f32, format::bfyx};
    topology t;
    t.add(input_layout("in", l));
    t.add(activation("P0", input_info("in"), activation_func::linear, activation_additional_params{2.f, 1.f}));
    t.add(activation("P1", input_info("in"), activation_func::linear, activation_additional_params{3.f, 1.f}));
    t.add(activation("P2", input_info("in"), activation_func::abs));
    t.add(reorder("ro", input_info("P2"), format::bfyx, data_types::f16));  // type-converting (non-cbo) predecessor
    t.add(reorder("ro32", input_info("ro"), format::bfyx, data_types::f32));
    t.add(concatenation("cc", {input_info("P0"), input_info("P1"), input_info("ro32")}, 2));
    t.add(activation("oc", input_info("cc"), activation_func::relu));
    t.add(eltwise("second_user", {input_info("P1"), input_info("P0")}, eltwise_mode::sum));
    // Tail of smaller nodes (262144 B, allocated after the concat in the byte-descending allocation order, 3 MB in total): a predecessor block
    // that lingers from the concat construction until Pass 2a shows up as peak > cur1.
    {
        layout lt{ov::PartialShape{1, 2, 8, 4096}, data_types::f32, format::bfyx};
        t.add(input_layout("in_t", lt));
        input_info prev("in_t");
        for (int i = 0; i < 12; ++i) {
            const auto id = "tail" + std::to_string(i);
            t.add(activation(id, prev, i % 2 ? activation_func::abs : activation_func::relu));
            prev = input_info(id);
        }
    }
    for (bool pool : {true, false}) {
        auto eng = create_test_engine();
        auto cfg = cfg_for(*eng, pool);
        network net(*eng, t, cfg);
        const auto cur1 = used_device_total(*eng);
        const auto peak = eng->get_max_used_device_memory();
        const bool concat_cbo = net.get_primitive("cc")->get_node().can_be_optimized();
        std::cout << "[uia1b-T1b] pool=" << pool << " concat_in_place=" << concat_cbo << " cur1=" << cur1 << " peak=" << peak << " peak-cur1=" << (peak - cur1)
                  << " P0_bytes=" << net.get_primitive("P0")->get_output_layout().bytes_count() << std::endl;
        EXPECT_GE(peak, cur1);
        if (!pool) {
            EXPECT_LT(peak - cur1, net.get_primitive("P0")->get_output_layout().bytes_count())
                << "predecessor blocks of the in-place concat linger from construction to Pass 2a";
        }
    }
}
