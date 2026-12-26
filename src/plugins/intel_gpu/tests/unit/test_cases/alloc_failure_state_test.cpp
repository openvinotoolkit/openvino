// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// When a runtime reallocation fails after the old block was already handed back to the memory pool, the instance must not keep pointing at that
// block: the pool no longer knows it, so another node could take it while this node still treats it as its own output / intermediate buffer.

#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "activation_inst.h"
#include "arg_max_min_inst.h"
#include "dynamic_quantize_inst.h"
#include "fully_connected_inst.h"
#include "intel_gpu/graph/network.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/arg_max_min.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/dynamic_quantize.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_pool.hpp"
#include "primitive_inst.h"
#include "program_node.h"
#include "test_utils.h"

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

// Dynamic arg_max_min stand-in: copies the input to output port 0 and writes the element index to output port 1. Rounds with a large tensor
// only check the allocation and skip the computation.
struct two_port_impl : public typed_primitive_impl<arg_max_min> {
    using parent = typed_primitive_impl<arg_max_min>;
    two_port_impl() : parent("two_port_impl", true) {}
    const std::string& get_type_info() const override {
        static const std::string name = "two_port_impl";
        return name;
    }
    void init_kernels(const kernels_cache&, const kernel_impl_params&) override {}
    std::unique_ptr<primitive_impl> clone() const override {
        auto c = std::make_unique<two_port_impl>();
        c->m_manager = m_manager;
        return c;
    }
    event::ptr execute_impl(const std::vector<event::ptr>& events, arg_max_min_inst& instance) override {
        auto& stream = instance.get_network().get_stream();
        stream.wait_for_events(events);
        const size_t count = instance.output_memory_ptr(0)->get_layout().count();
        if (count <= 1024) {
            cldnn::mem_lock<int16_t, mem_lock_type::read> ip(instance.dep_memory_ptr(0), stream);
            cldnn::mem_lock<int16_t, mem_lock_type::write> values(instance.output_memory_ptr(0), stream);
            cldnn::mem_lock<int32_t, mem_lock_type::write> indices(instance.output_memory_ptr(1), stream);
            for (size_t i = 0; i < count; ++i) {
                values[i] = ip[i];
                indices[i] = static_cast<int32_t>(i);
            }
        }
        return stream.create_user_event(true);
    }
};

// Accepts every shape; only gives a stand-in impl something to point at (nothing is created through it).
struct accept_all_shapes_manager : public ImplementationManager {
    const ov::DiscreteTypeInfo& get_type_info() const override {
        static const ov::DiscreteTypeInfo type_info{"accept_all_shapes_manager"};
        return type_info;
    }
    accept_all_shapes_manager() : ImplementationManager(impl_types::ocl, shape_types::dynamic_shape) {}
    std::unique_ptr<primitive_impl> create_impl(const program_node&, const kernel_impl_params&) const override {
        OPENVINO_NOT_IMPLEMENTED;
    }
};

// Fully connected stand-in that only records whether the memory of its first dependency was reported as changed in the round.
struct dependency_flag_probe_impl : public typed_primitive_impl<fully_connected> {
    using parent = typed_primitive_impl<fully_connected>;
    std::vector<bool>* memory_changed_per_round;
    explicit dependency_flag_probe_impl(std::vector<bool>* rounds) : parent("dependency_flag_probe_impl", true), memory_changed_per_round(rounds) {}
    const std::string& get_type_info() const override {
        static const std::string name = "dependency_flag_probe_impl";
        return name;
    }
    void init_kernels(const kernels_cache&, const kernel_impl_params&) override {}
    std::unique_ptr<primitive_impl> clone() const override {
        auto c = std::make_unique<dependency_flag_probe_impl>(memory_changed_per_round);
        c->m_manager = m_manager;
        return c;
    }
    event::ptr execute_impl(const std::vector<event::ptr>& events, fully_connected_inst& instance) override {
        auto& stream = instance.get_network().get_stream();
        stream.wait_for_events(events);
        memory_changed_per_round->push_back(instance.dependencies().at(0).first->get_flag(ExecutionFlags::MEMORY_CHANGED));
        return stream.create_user_event(true);
    }
};

// number of f32 elements that exceed the largest single allocation of the device
size_t too_many_elements(engine& eng) {
    return static_cast<size_t>(eng.get_device_info().max_alloc_mem_size / sizeof(float)) + (size_t{1} << 20);
}

// Temporarily lowers the largest single allocation the shared test engine accepts, so that a small request fails like an oversized one.
// The program sets the large-allocation switch of the engine from its configuration, so the previous value is restored as well.
struct max_alloc_limit_guard {
    explicit max_alloc_limit_guard(engine& e)
        : eng(e),
          info(const_cast<device_info&>(e.get_device_info())),
          previous(info.max_alloc_mem_size),
          previous_large_allocations(e.get_enable_large_allocations()) {}
    ~max_alloc_limit_guard() {
        info.max_alloc_mem_size = previous;
        eng.set_enable_large_allocations(previous_large_allocations);
    }
    void limit(uint64_t bytes) {
        info.max_alloc_mem_size = bytes;
    }
    void restore() {
        info.max_alloc_mem_size = previous;
    }
    engine& eng;
    device_info& info;
    uint64_t previous;
    bool previous_large_allocations;
};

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
    ASSERT_TRUE(a->get_node().is_dynamic()) << "precondition: the node reallocates at runtime";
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
    max_alloc_limit_guard guard(eng);
    size_t elements = 64;
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{-1, 16, 4, 4}, data_types::f32, format::bfyx}));
    t.add(activation("act", input_info("in"), activation_func::abs));
    t.add(activation("out", input_info("act"), activation_func::relu));
    auto cfg = dyn_cfg(eng);
    // the limit on a single allocation is only checked when large allocations are not enabled
    cfg.set_property(ov::intel_gpu::hint::enable_large_allocations(false));
    auto prog = program::build_program(eng, t, cfg, false, false);
    auto& n = prog->get_node("act");
    auto w = std::make_unique<failing_alloc_impl>(
        [&elements] {
            return elements;
        },
        true);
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

    // 4 MiB internal buffer against a 1 MiB limit
    elements = 1 << 20;
    guard.limit(1 << 20);
    bool threw = false;
    try {
        run(2);
    } catch (...) {
        threw = true;
    }
    guard.restore();
    if (!threw) {
        GTEST_SKIP() << "the oversized request did not fail on this device";
    }
    ASSERT_EQ(act->get_intermediates_memories().size(), 1u);
    EXPECT_EQ(act->get_intermediates_memories()[0], nullptr) << "the failed reallocation left a stale intermediate buffer the pool no longer tracks";
}

// Internal buffer: after the failed round, the same input shape is requested again and the internal buffer fits this time (the impl asks
// for a normal size). The failure left the slot empty and the stored layouts equal the input of the retry, so only the retry condition
// decides whether the buffer is allocated again.
TEST(alloc_failure_state, retry_with_same_shape_allocates_failed_intermediate_again) {
    auto& eng = get_test_engine();
    max_alloc_limit_guard guard(eng);
    size_t elements = 64;
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{-1, 16, 4, 4}, data_types::f32, format::bfyx}));
    t.add(activation("act", input_info("in"), activation_func::abs));
    t.add(activation("out", input_info("act"), activation_func::relu));
    auto cfg = dyn_cfg(eng);
    // the limit on a single allocation is only checked when large allocations are not enabled
    cfg.set_property(ov::intel_gpu::hint::enable_large_allocations(false));
    auto prog = program::build_program(eng, t, cfg, false, false);
    auto& n = prog->get_node("act");
    ASSERT_TRUE(n.is_dynamic()) << "precondition: the node reallocates at runtime";
    auto w = std::make_unique<failing_alloc_impl>(
        [&elements] {
            return elements;
        },
        true);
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

    // 4 MiB internal buffer against a 1 MiB limit
    elements = 1 << 20;
    guard.limit(1 << 20);
    bool threw = false;
    try {
        run(2);
    } catch (...) {
        threw = true;
    }
    guard.restore();
    if (!threw) {
        GTEST_SKIP() << "the oversized request did not fail on this device";
    }
    ASSERT_EQ(act->get_intermediates_memories().size(), 1u);
    ASSERT_EQ(act->get_intermediates_memories()[0], nullptr) << "precondition: the failed reallocation emptied the slot";

    elements = 64;
    std::map<primitive_id, network_output> outputs;
    ASSERT_NO_THROW(outputs = run(2));
    ASSERT_EQ(act->get_intermediates_memories().size(), 1u);
    EXPECT_NE(act->get_intermediates_memories()[0], nullptr) << "the retry with the same shape did not allocate the internal buffer again";
    cldnn::mem_lock<float, mem_lock_type::read> lock(outputs.at("out").get_memory(), get_test_stream());
    ASSERT_EQ(lock.size(), 2u * 16u * 4u * 4u);
    for (size_t i = 0; i < lock.size(); ++i) {
        ASSERT_EQ(lock[i], 2.f) << "at " << i;
    }
}

// Multi-output node: output port 1 is twice as large as port 0 (i32 indices vs f16 values), so with a lowered allocation limit the request
// fails on port 1 after port 0 was reallocated successfully. The retry with the same input shape (and the limit restored) must allocate
// port 1 again instead of executing with an empty port.
TEST(alloc_failure_state, retry_with_same_shape_allocates_failed_second_output_port_again) {
    auto& eng = get_test_engine();
    constexpr int64_t row_size = 8;
    constexpr uint32_t top_k = 4;
    // Output bytes per row: f16 values 2 * top_k, i32 indices 4 * top_k. With this many rows port 0 (0.8 MB) fits under the limit and
    // port 1 (1.6 MB) does not.
    const size_t big_rows = 100 * 1000;
    const uint64_t limit = 1 << 20;
    max_alloc_limit_guard guard(eng);
    topology t;
    t.add(input_layout("in", layout{ov::PartialShape{-1, row_size}, data_types::f16, format::bfyx}));
    auto topk = arg_max_min("topk", {input_info("in")}, ov::op::TopKMode::MAX, top_k, 1, ov::op::TopKSortType::SORT_VALUES, false, false, data_types::f16, 2);
    topk.output_data_types = {optional_data_type{data_types::f16}, optional_data_type{data_types::i32}};
    t.add(topk);
    // both ports have a consumer, so the node is not a network output and its ports are reallocated through the regular runtime path
    t.add(reorder("values_f32", input_info("topk", 0), format::bfyx, data_types::f32));
    t.add(reorder("indices_f32", input_info("topk", 1), format::bfyx, data_types::f32));
    auto cfg = dyn_cfg(eng);
    // the limit on a single allocation is only checked when large allocations are not enabled
    cfg.set_property(ov::intel_gpu::hint::enable_large_allocations(false));
    auto prog = program::build_program(eng, t, cfg, false, false);
    auto& n = prog->get_node("topk");
    ASSERT_TRUE(n.is_dynamic()) << "precondition: the node reallocates at runtime";
    ASSERT_FALSE(n.is_output()) << "precondition: the node is not a network output";
    ASSERT_NE(n.get_selected_impl(), nullptr) << "precondition: a shape-agnostic impl is selected";
    auto w = std::make_unique<two_port_impl>();
    w->m_manager = n.get_selected_impl()->m_manager;
    n.set_selected_impl(std::move(w));
    auto strm = eng.create_stream(cfg);
    network net(prog, strm, 0);
    auto node = net.get_primitive("topk");

    // The allocation limit applies to the output buffers only, so the input is created before it is lowered.
    auto run = [&](size_t rows, bool lower_limit) {
        const layout rl{ov::PartialShape{static_cast<int64_t>(rows), row_size}, data_types::f16, format::bfyx};
        auto in = eng.allocate_memory(rl);
        if (rows <= 128) {
            std::vector<ov::float16> values(rl.count());
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = ov::float16(static_cast<float>(i % 100));
            }
            set_values(in, values);
        }
        net.set_input_data("in", in);
        if (lower_limit) {
            guard.limit(limit);
        }
        struct restore_on_exit {
            max_alloc_limit_guard& g;
            ~restore_on_exit() {
                g.restore();
            }
        } restore{guard};
        return net.execute();
    };
    ASSERT_NO_THROW(run(8, false));
    ASSERT_EQ(node->outputs_memory_count(), 2u);
    ASSERT_NE(node->output_memory_ptr(0), nullptr);
    ASSERT_NE(node->output_memory_ptr(1), nullptr);

    bool threw = false;
    try {
        run(big_rows, true);
    } catch (...) {
        threw = true;
    }
    if (!threw) {
        GTEST_SKIP() << "the request above the lowered allocation limit did not fail";
    }
    ASSERT_NE(node->output_memory_ptr(0), nullptr) << "precondition: port 0 fits under the limit";
    ASSERT_EQ(node->output_memory_ptr(1), nullptr) << "precondition: the failed reallocation emptied output port 1";

    ASSERT_NO_THROW(run(big_rows, false));
    ASSERT_NE(node->output_memory_ptr(0), nullptr);
    ASSERT_NE(node->output_memory_ptr(1), nullptr) << "the retry with the same shape did not allocate output port 1 again";
    EXPECT_GE(node->output_memory_ptr(1)->size(), big_rows * top_k * sizeof(int32_t));

    // the node keeps working with small shapes after the recovery
    ASSERT_NO_THROW(run(16, false));
    const size_t count = 16 * top_k;
    cldnn::mem_lock<ov::float16, mem_lock_type::read> values(node->output_memory_ptr(0), get_test_stream());
    cldnn::mem_lock<int32_t, mem_lock_type::read> indices(node->output_memory_ptr(1), get_test_stream());
    ASSERT_GE(values.size(), count);
    ASSERT_GE(indices.size(), count);
    for (size_t i = 0; i < count; ++i) {
        EXPECT_EQ(static_cast<float>(values[i]), static_cast<float>(i % 100)) << "at " << i;
        EXPECT_EQ(indices[i], static_cast<int32_t>(i)) << "at " << i;
    }
}

// A dynamic_quantize that is skipped from the first round on (few tokens, f16 input) never gets memory for its scale ports: they are empty
// by design, not because an allocation failed. Such a node must not be reallocated, and must not report changed memory to its consumers, in
// every round (a consumer rebinds its kernel arguments whenever a dependency reports changed memory).
TEST(alloc_failure_state, skipped_dynamic_quantize_does_not_report_memory_change_every_round) {
    auto& eng = get_test_engine();
    if (!eng.get_device_info().supports_immad) {
        GTEST_SKIP() << "the quantized activation path of the fully connected needs oneDNN";
    }
    const int64_t ifm = 1024;
    const int64_t ofm = 256;
    const int64_t group = 128;
    auto weights = eng.allocate_memory({{ofm, ifm}, data_types::u4, format::bfyx});
    auto scale = eng.allocate_memory({{ofm, ifm / group}, data_types::f16, format::bfyx});
    set_values(weights, std::vector<uint8_t>(ofm * ifm / 2, 0x88));
    set_values(scale, std::vector<ov::float16>(ofm * ifm / group, ov::float16(0.05f)));
    ov::op::internal::DynamicQuantize::Attributes dq_attrs;
    dq_attrs.group_sizes = {1, 1, static_cast<uint64_t>(ifm)};
    dq_attrs.scale_dt = ov::element::f16;
    dq_attrs.quantization_dt = ov::element::i8;
    dq_attrs.quantization_type = ov::op::internal::DynamicQuantize::QuantizationType::Symmetric;
    dq_attrs.scales_zp_output_order = {0, 1, 2};
    dq_attrs.output_storage_type = ov::op::internal::DynamicQuantize::OutputStorageType::Planar;
    topology t;
    t.add(input_layout("input", layout{ov::PartialShape{-1, 1, ifm}, data_types::f16, format::bfyx}));
    t.add(data("weights", weights));
    t.add(data("scale", scale));
    t.add(dynamic_quantize("dyn_quan", input_info("input"), dq_attrs, 2));
    auto fc = fully_connected("fc",
                              input_info("dyn_quan", 0),
                              "weights",
                              "",
                              "scale",
                              "",
                              input_info("dyn_quan", 1),
                              input_info("", 0),
                              input_info("", 0),
                              data_types::f16,
                              3,
                              2);
    fc.decompression_zero_point_scalar = 8.0f;
    t.add(fc);
    auto cfg = get_test_default_config(eng);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(eng, t, cfg, false, false);

    auto& dq_node = prog->get_node("dyn_quan");
    ASSERT_TRUE(dq_node.is_dynamic());
    auto& fc_node = prog->get_node("fc");
    std::vector<bool> memory_changed_per_round;
    auto probe = std::make_unique<dependency_flag_probe_impl>(&memory_changed_per_round);
    static const accept_all_shapes_manager manager;
    probe->m_manager = &manager;
    fc_node.set_selected_impl(std::move(probe));
    auto strm = eng.create_stream(cfg);
    network net(prog, strm, 0);
    auto dq = net.get_primitive("dyn_quan");

    // The same input buffer in every round: a skipped node aliases its input, so a new input buffer is a real memory change.
    const int64_t batch = 8;
    auto in = eng.allocate_memory({{batch, 1, ifm}, data_types::f16, format::bfyx});
    set_values(in, std::vector<ov::float16>(batch * ifm, ov::float16(1.f)));
    auto run = [&]() {
        net.set_input_data("input", in);
        return net.execute();
    };
    ASSERT_NO_THROW(run());
    ASSERT_TRUE(dq->can_be_optimized()) << "precondition: the quantization is skipped (token count below the threshold)";
    ASSERT_EQ(dq->outputs_memory_count(), 2u);
    ASSERT_EQ(dq->output_memory_ptr(1), nullptr) << "precondition: the scale port has no memory while the node is skipped";
    ASSERT_EQ(memory_changed_per_round.size(), 1u);

    for (int round = 0; round < 3; ++round) {
        ASSERT_NO_THROW(run());
    }
    ASSERT_EQ(memory_changed_per_round.size(), 4u);
    for (size_t r = 1; r < memory_changed_per_round.size(); ++r) {
        EXPECT_FALSE(memory_changed_per_round[r]) << "round " << r << ": the skipped dynamic_quantize reported changed memory with an unchanged shape";
    }
}
