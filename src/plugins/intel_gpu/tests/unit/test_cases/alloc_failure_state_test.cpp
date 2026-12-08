// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// When a runtime reallocation fails after the old block was already handed back to the memory pool, the instance must not keep pointing at that
// block: the pool no longer knows it, so another node could take it while this node still treats it as its own output / intermediate buffer.

#include "test_utils.h"

#include <cmath>
#include <functional>
#include <memory>
#include <vector>

#include "activation_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "primitive_inst.h"
#include "program_node.h"

using namespace cldnn;
using namespace ::tests;

namespace {

struct failing_alloc_impl : public typed_primitive_impl<activation> {
    using parent = typed_primitive_impl<activation>;
    std::function<size_t()> desc_elements;
    failing_alloc_impl(std::function<size_t()> d, bool dynamic) : parent("failing_alloc_impl", dynamic), desc_elements(std::move(d)) {}
    const std::string& get_type_info() const override {
        static const std::string name = "failing_alloc_impl";
        return name;
    }
    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params&) const override {
        return {BufferDescriptor(desc_elements(), ov::element::f32)};
    }
    void init_kernels(const kernels_cache&, const kernel_impl_params&) override {}
    std::unique_ptr<primitive_impl> clone() const override {
        auto c = std::make_unique<failing_alloc_impl>(desc_elements, is_dynamic());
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

// number of f32 elements that exceed the largest single allocation of the device
size_t too_many_elements(engine& eng) {
    return static_cast<size_t>(eng.get_device_info().max_alloc_mem_size / sizeof(float)) + (size_t{1} << 20);
}

ExecutionConfig dyn_cfg(engine& eng) {
    ExecutionConfig cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::enable_memory_pool(true));
    cfg.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    return cfg;
}

}  // namespace

// Output: A = in0 + in1 (broadcast, dynamic) -> out. The second round asks for an output larger than the device can allocate.
TEST(alloc_failure_state, failed_output_realloc_leaves_no_stale_output) {
    auto& eng = get_test_engine();
    const size_t n = static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(too_many_elements(eng))))) + 1;
    topology t;
    t.add(input_layout("in0", layout{ov::PartialShape{-1, 1}, data_types::f32, format::bfyx}));
    t.add(input_layout("in1", layout{ov::PartialShape{1, -1}, data_types::f32, format::bfyx}));
    t.add(eltwise("A", {input_info("in0"), input_info("in1")}, eltwise_mode::sum));
    t.add(activation("out", input_info("A"), activation_func::relu));

    auto net = network::build_network(eng, t, dyn_cfg(eng));
    auto run = [&](size_t rows, size_t cols) {
        auto m0 = eng.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(rows), 1}, data_types::f32, format::bfyx});
        auto m1 = eng.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(cols)}, data_types::f32, format::bfyx});
        set_values(m0, std::vector<float>(rows, 1.f));
        set_values(m1, std::vector<float>(cols, 2.f));
        net->set_input_data("in0", m0);
        net->set_input_data("in1", m1);
        return net->execute();
    };
    ASSERT_NO_THROW(run(8, 8));
    auto a = net->get_primitive("A");
    ASSERT_NE(a->output_memory_ptr(), nullptr);
    const auto uid = a->get_node().get_unique_id();
    ASSERT_EQ(net->get_memory_pool().count_records_with_user(uid, net->get_id()), 1u) << "precondition: the output of A is a pool block";

    bool threw = false;
    try {
        run(n, n);
    } catch (...) {
        threw = true;
    }
    if (!threw) {
        GTEST_SKIP() << "the oversized request did not fail on this device";
    }
    const bool pool_knows_block = net->get_memory_pool().count_records_with_user(uid, net->get_id()) != 0;
    EXPECT_TRUE(a->output_memory_ptr() == nullptr || pool_knows_block)
        << "the failed reallocation left the instance with an output block that the pool no longer tracks";
}

// Internal buffer: the second round asks for an internal buffer larger than the device can allocate.
TEST(alloc_failure_state, failed_intermediate_realloc_leaves_no_stale_buffer) {
    auto& eng = get_test_engine();
    size_t elements = 64;
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{-1, 16, 4, 4}, data_types::f32, format::bfyx}));
    t.add(activation("act", input_info("in"), activation_func::abs));
    t.add(activation("out", input_info("act"), activation_func::relu));
    auto cfg = dyn_cfg(eng);
    auto prog = program::build_program(eng, t, cfg, false, false);
    auto& n = prog->get_node("act");
    auto w = std::make_unique<failing_alloc_impl>([&elements] { return elements; }, true);
    if (n.get_selected_impl()) {
        w->m_manager = n.get_selected_impl()->m_manager;
    }
    n.set_selected_impl(std::move(w));
    auto strm = eng.create_stream(cfg);
    network net(prog, strm, 0);
    auto act = net.get_primitive("act");

    auto run = [&](int b) {
        const layout rl{ov::PartialShape{b, 16, 4, 4}, data_types::f32, format::bfyx};
        auto in = eng.allocate_memory(rl);
        set_values(in, std::vector<float>(rl.count(), -2.f));
        net.set_input_data("in", in);
        return net.execute();
    };
    ASSERT_NO_THROW(run(1));
    ASSERT_EQ(act->get_intermediates_memories().size(), 1u);
    ASSERT_NE(act->get_intermediates_memories()[0], nullptr);

    elements = too_many_elements(eng);
    bool threw = false;
    try {
        run(2);
    } catch (...) {
        threw = true;
    }
    if (!threw) {
        GTEST_SKIP() << "the oversized request did not fail on this device";
    }
    ASSERT_EQ(act->get_intermediates_memories().size(), 1u);
    EXPECT_EQ(act->get_intermediates_memories()[0], nullptr) << "the failed reallocation left a stale intermediate buffer the pool no longer tracks";
}
