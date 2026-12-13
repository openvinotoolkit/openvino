// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/graph/network.hpp"

#include <memory>

#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/remote_tensor.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/broadcast.hpp"
#include "intel_gpu/primitives/concatenation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/gather.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/range.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/primitives/reshape.hpp"
#include "intel_gpu/primitives/shape_of.hpp"
#include "intel_gpu/primitives/slice_scatter.hpp"
#include "primitive_inst.h"
#include "runtime/ocl/ocl_event.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

TEST(network_test, model_with_scalar_input_is_not_dynamic) {
    auto& engine = get_test_engine();
    ov::PartialShape input_shape = {};
    layout in_layout{input_shape, data_types::f32, format::bfyx};

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(broadcast("output", input_info("input"), {1, 2}, ov::AxisSet{}));

    network net(engine, topology);

    ASSERT_FALSE(net.is_dynamic());
}

TEST(network_test, model_with_empty_input_is_not_dynamic) {
    auto& engine = get_test_engine();
    ov::PartialShape input_shape = {1, 0};
    layout in_layout{input_shape, data_types::f32, format::bfyx};
    auto const_mem = engine.allocate_memory({{1, 2}, data_types::f32, format::bfyx});

    topology topology;
    topology.add(input_layout("input0", in_layout));
    topology.add(data("input1", const_mem));
    topology.add(concatenation("output", { input_info("input0"), input_info("input1") }, 1));

    network net(engine, topology, {ov::intel_gpu::allow_new_shape_infer(true)});

    ASSERT_FALSE(net.is_dynamic());
}

static void run_zero_size_remote_tensor_input(ov::intel_gpu::TensorType tensor_type, const ov::PartialShape& port_shape) {
    auto& engine = get_test_engine();
    const ov::Shape zero_shape{1, 0, 2};
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto remote = std::make_shared<ov::intel_gpu::RemoteTensorImpl>(context, zero_shape, ov::element::f32, tensor_type);
    auto input_mem = remote->get_memory();
    ASSERT_EQ(remote->get_shape(), zero_shape);
    ASSERT_EQ(remote->get_byte_size(), 0u);
    ASSERT_EQ(input_mem->get_layout().get_partial_shape(), ov::PartialShape(zero_shape));
    ASSERT_EQ(input_mem->size(), 0u);

    auto const_mem = engine.allocate_memory({{1, 1, 2}, data_types::f32, format::bfyx});
    set_values(const_mem, {1.0f, 2.0f});

    topology topology;
    topology.add(input_layout("input0", layout{port_shape, data_types::f32, format::bfyx}));
    topology.add(data("input1", const_mem));
    topology.add(concatenation("output", {input_info("input0"), input_info("input1")}, 1));

    network net(engine, topology, {ov::intel_gpu::allow_new_shape_infer(true)});
    OV_ASSERT_NO_THROW(net.set_input_data("input0", input_mem));
    ASSERT_EQ(net.get_primitive("input0")->output_memory().get_layout().get_partial_shape(), ov::PartialShape(zero_shape));

    // Remote memory must keep the zero dim, otherwise shape inference sees a non-empty input
    auto outputs = net.execute();
    auto output_mem = outputs.at("output").get_memory();
    ASSERT_EQ(output_mem->get_layout().get_partial_shape(), ov::PartialShape({1, 1, 2}));
    mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
    ASSERT_EQ(output_ptr[0], 1.0f);
    ASSERT_EQ(output_ptr[1], 2.0f);
}

TEST(network_test, zero_size_remote_tensor_input) {
    auto& engine = get_test_engine();
    std::vector<ov::intel_gpu::TensorType> tensor_types = {ov::intel_gpu::TensorType::BT_BUF_INTERNAL};
    if (engine.supports_allocation(allocation_type::usm_device))
        tensor_types.push_back(ov::intel_gpu::TensorType::BT_USM_DEVICE_INTERNAL);
    if (engine.supports_allocation(allocation_type::usm_host))
        tensor_types.push_back(ov::intel_gpu::TensorType::BT_USM_HOST_INTERNAL);

    for (auto tensor_type : tensor_types) {
        for (const auto& port_shape : {ov::PartialShape{1, 0, 2}, ov::PartialShape{1, -1, 2}}) {
            SCOPED_TRACE(static_cast<int>(tensor_type));
            SCOPED_TRACE(port_shape.to_string());
            run_zero_size_remote_tensor_input(tensor_type, port_shape);
        }
    }
}

TEST(network_test, model_with_dynamic_input_is_dynamic) {
    auto& engine = get_test_engine();
    ov::PartialShape input_shape = {1, -1};
    layout in_layout{input_shape, data_types::f32, format::bfyx};
    auto const_mem = engine.allocate_memory({{1, 2}, data_types::f32, format::bfyx});

    topology topology;
    topology.add(input_layout("input0", in_layout));
    topology.add(data("input1", const_mem));
    topology.add(concatenation("output", { input_info("input0"), input_info("input1") }, 1));

    network net(engine, topology, {ov::intel_gpu::allow_new_shape_infer(true)});

    ASSERT_TRUE(net.is_dynamic());
}

TEST(network_test, has_proper_event_for_in_order_queue) {
    auto& engine = get_test_engine();
    layout in_layout{{1, 2, 2, 4}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory(in_layout);
    auto const_mem = engine.allocate_memory({{1, 2, 2, 4}, data_types::f32, format::bfyx});

    topology topology;
    topology.add(input_layout("input1", in_layout));
    topology.add(data("input2", const_mem));
    topology.add(activation("activation1", input_info("input1"), activation_func::clamp, {-10.f, 10.f}));
    topology.add(concatenation("concat", { input_info("activation1"), input_info("input2") }, 1));
    topology.add(reorder("reorder", input_info("concat"), in_layout));
    topology.add(activation("activation2", input_info("concat"), activation_func::relu));

    auto impl_desc = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::cpu};
    auto impl_forcing_map = ov::intel_gpu::ImplForcingMap{{"activation2", impl_desc}};

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(impl_forcing_map));

    network net(engine, topology, config);

    net.set_input_data("input1", input_mem);
    net.execute();

    ASSERT_TRUE(net.has_event("activation1"));
    ASSERT_TRUE(net.has_event("concat"));
    ASSERT_TRUE(net.has_event("reorder"));
    ASSERT_TRUE(net.has_event("activation2"));

    auto concat_ev = net.get_primitive_event("concat");
    auto reorder_ev = net.get_primitive_event("reorder");
    auto activation_ev = net.get_primitive_event("activation2");

    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(concat_ev.get()));
    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(reorder_ev.get()));
    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(activation_ev.get()));

    // Check if we have real underlying OpenCL events
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(concat_ev.get())->get().get() != nullptr);
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(reorder_ev.get())->get().get() != nullptr);
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(activation_ev.get())->get().get() != nullptr);
}

TEST(network_test, has_proper_event_for_in_order_queue_optimized_out) {
    auto& engine = get_test_engine();
    layout in_layout{{1, 2, 2, 4}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory(in_layout);
    auto const_mem = engine.allocate_memory({{1, 2, 2, 4}, data_types::f32, format::bfyx});

    topology topology;
    topology.add(input_layout("input1", in_layout));
    topology.add(data("input2", const_mem));
    topology.add(concatenation("concat", { input_info("input1"), input_info("input2") }, 1));
    topology.add(reshape("reshape", input_info("concat"), false, {1, 2, 4, 4}, {1, 2, 4, 4}));
    topology.add(reorder("reorder", input_info("reshape"), in_layout));
    topology.add(activation("activation", input_info("reshape"), activation_func::relu));

    auto impl_desc = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::cpu};
    auto impl_forcing_map = ov::intel_gpu::ImplForcingMap{{"activation", impl_desc}};

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(impl_forcing_map));

    network net(engine, topology, config);

    net.set_input_data("input1", input_mem);
    net.execute();

    // reshape is optimized out with need_completion_event=true. So it doesn't have event.
    ASSERT_TRUE(net.has_event("concat"));
    ASSERT_TRUE(net.has_event("reorder"));
    ASSERT_TRUE(net.has_event("activation"));

    auto concat_ev = net.get_primitive_event("concat");
    auto reorder_ev = net.get_primitive_event("reorder");
    auto activation_ev = net.get_primitive_event("activation");

    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(concat_ev.get()));
    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(reorder_ev.get()));
    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(activation_ev.get()));

    // Check if we have real underlying OpenCL events
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(concat_ev.get())->get().get() != nullptr);
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(reorder_ev.get())->get().get() != nullptr);
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(activation_ev.get())->get().get() != nullptr);
}

TEST(network_test, has_proper_event_for_shape_infer_dep_chain) {
    auto& engine = get_test_engine();
    layout shape_layout{ov::PartialShape{4}, data_types::i64, format::bfyx};
    layout idx_layout{ov::PartialShape{1}, data_types::i32, format::bfyx};
    layout scalar_layout{ov::PartialShape{}, data_types::i64, format::bfyx};
    auto shape_mem = engine.allocate_memory(shape_layout);
    auto idx_mem = engine.allocate_memory(idx_layout);
    auto start_mem = engine.allocate_memory(scalar_layout);
    auto step_mem = engine.allocate_memory(scalar_layout);
    set_values<int64_t>(shape_mem, {4, 1, 2, 3});
    set_values<int32_t>(idx_mem, {0});
    set_values<int64_t>(start_mem, {0});
    set_values<int64_t>(step_mem, {1});

    topology topology;
    topology.add(input_layout("shape_input", shape_layout));
    topology.add(data("indices", idx_mem));
    topology.add(data("start", start_mem));
    topology.add(data("step", step_mem));
    topology.add(gather("gather", input_info("shape_input"), input_info("indices"), 0, 1, ov::Shape{1}));
    topology.add(reshape("squeeze", input_info("gather"), false, std::vector<int64_t>{0}, ov::PartialShape{}, reshape::reshape_mode::squeeze));
    topology.add(range("range", {input_info("start"), input_info("squeeze"), input_info("step")}, data_types::i64));

    auto impl_desc = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::cpu};
    auto impl_forcing_map = ov::intel_gpu::ImplForcingMap{{"gather", impl_desc}};

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(impl_forcing_map));

    network net(engine, topology, config);

    net.set_input_data("shape_input", shape_mem);
    auto outputs = net.execute();

    ASSERT_TRUE(net.get_primitive("squeeze")->get_node().can_be_optimized());
    ASSERT_TRUE(net.get_primitive("gather")->get_node().is_shape_infer_dep());
    ASSERT_TRUE(net.get_primitive("squeeze")->get_node().is_shape_infer_dep());

    ASSERT_TRUE(net.has_event("gather"));
    ASSERT_TRUE(net.has_event("squeeze"));
    ASSERT_TRUE(net.has_event("range"));

    auto gather_ev = net.get_primitive_event("gather");
    auto squeeze_ev = net.get_primitive_event("squeeze");
    auto range_ev = net.get_primitive_event("range");

    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(gather_ev.get()));
    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(range_ev.get()));

    ASSERT_TRUE(downcast<ocl::ocl_base_event>(gather_ev.get())->get().get() != nullptr);
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(range_ev.get())->get().get() != nullptr);

    // optimized out squeeze forwards the event of its input
    ASSERT_EQ(squeeze_ev.get(), gather_ev.get());

    mem_lock<int64_t> output_ptr{outputs.at("range").get_memory(), get_test_stream()};
    ASSERT_EQ(output_ptr.size(), 4u);
    for (size_t i = 0; i < output_ptr.size(); ++i) {
        ASSERT_EQ(output_ptr[i], static_cast<int64_t>(i));
    }
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST(network_test, has_proper_event_for_in_order_queue_onednn) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        return;

    layout in_layout{{1, 16, 2, 4}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory(in_layout);
    auto weights = engine.allocate_memory({{16, 16, 1, 1}, data_types::f32, format::bfyx});

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights));
    topology.add(convolution("conv", input_info("input"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
    topology.add(activation("activation", input_info("conv"), activation_func::relu));
    topology.add(reorder("reorder", input_info("conv"), in_layout));

    auto impl_desc_cpu = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::cpu};
    auto impl_desc_onednn = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::onednn};
    auto impl_forcing_map = ov::intel_gpu::ImplForcingMap{{"conv", impl_desc_onednn}, {"activation", impl_desc_cpu}};

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(impl_forcing_map));

    network net(engine, topology, config);
    net.set_input_data("input", input_mem);
    net.execute();

    ASSERT_TRUE(net.has_event("conv"));
    ASSERT_TRUE(net.has_event("reorder"));
    ASSERT_TRUE(net.has_event("activation"));

    auto conv_ev = net.get_primitive_event("conv");
    auto reorder_ev = net.get_primitive_event("reorder");
    auto activation_ev = net.get_primitive_event("activation");

    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(conv_ev.get()));
    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(reorder_ev.get()));
    OV_ASSERT_NO_THROW(downcast<ocl::ocl_base_event>(activation_ev.get()));

    // Check if we have real underlying OpenCL events
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(conv_ev.get())->get().get() != nullptr);
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(reorder_ev.get())->get().get() != nullptr);
    ASSERT_TRUE(downcast<ocl::ocl_base_event>(activation_ev.get())->get().get() != nullptr);
}

TEST(network_test, scratchpad_test) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        return;

    // benchdnn parameters:
    // --ip --engine=gpu:0 --dir=FWD_B --dt=f16:f16:f16 --stag=abcd --wtag=any --dtag=ab --attr-scratchpad=user mb16384ic768ih1iw1oc3072
    layout in_layout{{16384, 768}, data_types::f16, format::bfyx};
    auto input_mem = engine.allocate_memory(in_layout);
    auto weights = engine.allocate_memory({{3072, 768}, data_types::f16, format::oiyx});

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(data("weights", weights));
    topology.add(fully_connected("fc_prim", input_info("input"), "weights", ""));

    auto impl_desc_onednn = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::onednn};
    auto impl_forcing_map = ov::intel_gpu::ImplForcingMap{{"fc_prim", impl_desc_onednn}};

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(false));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(impl_forcing_map));

    network net1(engine, topology, config);
    net1.set_input_data("input", input_mem);
    net1.execute();

    network net2(net1.get_program(), 1);
    net2.set_input_data("input", input_mem);
    net2.execute();

    auto fc1 = net1.get_primitive("fc_prim");
    auto fc2 = net2.get_primitive("fc_prim");

    if (fc1->get_intermediates_memories().size() > 0 && fc2->get_intermediates_memories().size() > 0) {
        ASSERT_TRUE(fc1->get_intermediates_memories()[0]->buffer_ptr() !=
                    fc2->get_intermediates_memories()[0]->buffer_ptr());
    }
}

// this test verifies the case where an example primitive - in this case it's slice_scatter
// calls update_output_memory before build_deps is called, in this case we expect
// that build_deps will be called from update_output_memory before accessing calling things like input_memory_ptr
TEST(network_test, update_output_memory_calls_build_deps) {
    auto& engine = get_test_engine();

    auto data_mem = engine.allocate_memory({data_types::f32, format::bfyx, {1, 1, 2, 3}});
    auto updates_mem = engine.allocate_memory({data_types::f32, format::bfyx, {1, 1, 2, 3}});
    auto start_mem = engine.allocate_memory(layout{ov::PartialShape{4}, data_types::i64, format::bfyx});
    auto stop_mem = engine.allocate_memory(layout{ov::PartialShape{4}, data_types::i64, format::bfyx});
    auto step_mem = engine.allocate_memory(layout{ov::PartialShape{4}, data_types::i64, format::bfyx});

    set_values<float>(data_mem, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f});
    set_values<float>(updates_mem, {10.f, 20.f, 30.f, 40.f, 50.f, 60.f});
    set_values<int64_t>(start_mem, {0, 0, 0, 0});
    set_values<int64_t>(stop_mem, {1, 1, 2, 3});
    set_values<int64_t>(step_mem, {1, 1, 1, 1});

    topology topo;
    topo.add(input_layout("data", data_mem->get_layout()));
    topo.add(input_layout("updates", updates_mem->get_layout()));
    topo.add(data("start", start_mem));
    topo.add(data("stop", stop_mem));
    topo.add(data("step", step_mem));
    // slice scatter is used here, but there are other primitives that have similar logic: gather, scatter_update, etc...
    topo.add(slice_scatter("slice_scatter", {input_info("data"), input_info("updates"), input_info("start"), input_info("stop"), input_info("step")}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topo, config);
    auto& slice_scatter_node = prog->get_node("slice_scatter");
    // force the flag to be true, so that it can pass the early return at the top of slice_scatter_inst::update_output_memory
    slice_scatter_node.can_be_optimized(true);
    ASSERT_TRUE(slice_scatter_node.can_be_optimized());

    cldnn::network::ptr network;
    ASSERT_NO_THROW(network = network::allocate_network(engine, prog));
    ASSERT_NE(network, nullptr);
}

#endif

TEST(network_test, release_activation_memory_frees_dynamic_pool_and_preserves_correctness) {
    auto& engine = get_test_engine();
    ov::PartialShape dyn_shape{1, -1, 16, 16};
    layout in_layout{dyn_shape, data_types::f32, format::bfyx};

    topology topo;
    topo.add(input_layout("input", in_layout));
    topo.add(activation("act1", input_info("input"), activation_func::relu));
    topo.add(activation("act2", input_info("act1"), activation_func::abs));
    topo.add(eltwise("add", {input_info("act1"), input_info("act2")}, eltwise_mode::sum));
    topo.add(reorder("output", input_info("add"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo, config);
    ASSERT_TRUE(net.is_dynamic());

    auto make_input = [&](size_t ch, float base) {
        layout lay{ov::Shape{1, ch, 16, 16}, data_types::f32, format::bfyx};
        auto mem = engine.allocate_memory(lay);
        std::vector<float> vals(lay.count());
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = base + static_cast<float>(i % 7) - 3.0f;
        }
        set_values(mem, vals);
        return std::make_pair(mem, vals);
    };

    auto [in1, vals1] = make_input(32, 1.5f);
    net.set_input_data("input", in1);
    auto out1 = net.execute();
    auto out1_mem = out1.at("output").get_memory();

    const size_t pool_before = net.get_memory_pool().get_non_padded_pool_size();
    const size_t used_before = engine.get_used_device_memory(allocation_type::usm_device);
    ASSERT_GT(pool_before, 0u);

    const size_t released = net.release_activation_memory();
    EXPECT_GT(released, 0u);
    EXPECT_LT(net.get_memory_pool().get_non_padded_pool_size(), pool_before);
    EXPECT_LT(engine.get_used_device_memory(allocation_type::usm_device), used_before);

    // Idempotent second release must be a no-op.
    EXPECT_EQ(net.release_activation_memory(), 0u);

    // Previous network output buffer must still hold valid data after release_activation_memory().
    {
        mem_lock<float, mem_lock_type::read> ptr(out1_mem, get_test_stream());
        for (size_t i = 0; i < vals1.size(); ++i) {
            const float r = std::max(0.0f, vals1[i]);
            EXPECT_FLOAT_EQ(ptr[i], r + std::abs(r));
        }
    }

    // Re-execute with identical shape after release.
    net.set_input_data("input", in1);
    auto out2 = net.execute();
    {
        mem_lock<float, mem_lock_type::read> ptr(out2.at("output").get_memory(), get_test_stream());
        for (size_t i = 0; i < vals1.size(); ++i) {
            const float r = std::max(0.0f, vals1[i]);
            EXPECT_FLOAT_EQ(ptr[i], r + std::abs(r));
        }
    }

    // Re-execute with a different shape after a second release.
    EXPECT_GT(net.release_activation_memory(), 0u);
    auto [in3, vals3] = make_input(8, -0.5f);
    net.set_input_data("input", in3);
    auto out3 = net.execute();
    {
        mem_lock<float, mem_lock_type::read> ptr(out3.at("output").get_memory(), get_test_stream());
        ASSERT_EQ(ptr.size(), vals3.size());
        for (size_t i = 0; i < vals3.size(); ++i) {
            const float r = std::max(0.0f, vals3[i]);
            EXPECT_FLOAT_EQ(ptr[i], r + std::abs(r));
        }
    }
}

TEST(network_test, release_activation_memory_preserves_shape_of_subgraph) {
    auto& engine = get_test_engine();
    ov::PartialShape dyn_shape{1, -1, 4, 4};
    layout in_layout{dyn_shape, data_types::f32, format::bfyx};

    auto zero_mem = engine.allocate_memory({ov::Shape{4}, data_types::i64, format::bfyx});
    set_values<int64_t>(zero_mem, {0, 0, 0, 0});

    topology topo;
    topo.add(input_layout("input", in_layout));
    topo.add(data("zero_i64", zero_mem));
    topo.add(shape_of("shape", input_info("input"), data_types::i64));
    topo.add(eltwise("shape_add", {input_info("shape"), input_info("zero_i64")}, eltwise_mode::sum));
    topo.add(activation("act1", input_info("input"), activation_func::relu));
    topo.add(activation("act2", input_info("act1"), activation_func::abs));
    topo.add(eltwise("sum", {input_info("act1"), input_info("act2")}, eltwise_mode::sum));
    topo.add(reshape("reshaped", input_info("sum"), input_info("shape_add"), false, dyn_shape));
    topo.add(activation("act3", input_info("reshaped"), activation_func::relu));
    topo.add(reorder("output", input_info("act3"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo, config);
    ASSERT_TRUE(net.get_primitive("shape_add")->get_node().is_in_shape_of_subgraph());
    layout concrete{ov::Shape{1, 8, 4, 4}, data_types::f32, format::bfyx};
    auto in_mem = engine.allocate_memory(concrete);
    std::vector<float> vals(concrete.count());
    for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = static_cast<float>(i) - 20.0f;
    }
    set_values(in_mem, vals);

    net.set_input_data("input", in_mem);
    auto out1 = net.execute();
    EXPECT_GT(net.release_activation_memory(), 0u);
    EXPECT_NE(net.get_primitive("shape_add")->output_memory_ptr(), nullptr);

    // Repeating the exact same shape exercises the SKIP path for shape_of subgraph nodes.
    net.set_input_data("input", in_mem);
    auto out2 = net.execute();
    mem_lock<float, mem_lock_type::read> ptr1(out1.at("output").get_memory(), get_test_stream());
    mem_lock<float, mem_lock_type::read> ptr2(out2.at("output").get_memory(), get_test_stream());
    ASSERT_EQ(ptr1.size(), ptr2.size());
    for (size_t i = 0; i < ptr1.size(); ++i) {
        EXPECT_FLOAT_EQ(ptr1[i], ptr2[i]);
    }
}

TEST(network_test, release_activation_memory_handles_optimized_out_aliases) {
    auto& engine = get_test_engine();
    ov::PartialShape dyn_shape{1, -1, 4, 4};
    layout in_layout{dyn_shape, data_types::f32, format::bfyx};

    topology topo;
    topo.add(input_layout("input", in_layout));
    topo.add(activation("act1", input_info("input"), activation_func::relu));
    topo.add(reshape("mid_reshape", input_info("act1"), false, {1, -1, 16}, ov::PartialShape{1, -1, 16}));
    topo.add(activation("act2", input_info("mid_reshape"), activation_func::abs));
    topo.add(reshape("out_reshape", input_info("act2"), false, {1, -1, 4, 4}, dyn_shape));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network net(engine, topo, config);
    layout concrete{ov::Shape{1, 16, 4, 4}, data_types::f32, format::bfyx};
    auto in_mem = engine.allocate_memory(concrete);
    std::vector<float> vals(concrete.count());
    for (size_t i = 0; i < vals.size(); ++i) {
        vals[i] = static_cast<float>(i % 13) - 6.0f;
    }
    set_values(in_mem, vals);

    net.set_input_data("input", in_mem);
    auto out1 = net.execute();
    auto out1_mem = out1.at("out_reshape").get_memory();

    const size_t used_before = engine.get_used_device_memory(allocation_type::usm_device);
    const size_t released = net.release_activation_memory();
    EXPECT_GT(released, 0u);
    EXPECT_LT(engine.get_used_device_memory(allocation_type::usm_device), used_before);

    // Output aliased through optimized-out out_reshape must remain intact.
    {
        mem_lock<float, mem_lock_type::read> ptr(out1_mem, get_test_stream());
        for (size_t i = 0; i < vals.size(); ++i) {
            EXPECT_FLOAT_EQ(ptr[i], std::abs(std::max(0.0f, vals[i])));
        }
    }

    net.set_input_data("input", in_mem);
    auto out2 = net.execute();
    mem_lock<float, mem_lock_type::read> ptr2(out2.at("out_reshape").get_memory(), get_test_stream());
    for (size_t i = 0; i < vals.size(); ++i) {
        EXPECT_FLOAT_EQ(ptr2[i], std::abs(std::max(0.0f, vals[i])));
    }
}

TEST(network_test, release_activation_memory_skips_static_network) {
    auto& engine = get_test_engine();
    layout in_layout{ov::Shape{1, 8, 4, 4}, data_types::f32, format::bfyx};

    topology topo;
    topo.add(input_layout("input", in_layout));
    topo.add(activation("act1", input_info("input"), activation_func::relu));
    topo.add(activation("act2", input_info("act1"), activation_func::abs));

    network net(engine, topo, get_test_default_config(engine));
    ASSERT_FALSE(net.is_dynamic());

    auto in_mem = engine.allocate_memory(in_layout);
    std::vector<float> vals(in_layout.count(), 2.0f);
    set_values(in_mem, vals);

    net.set_input_data("input", in_mem);
    auto out1 = net.execute();
    EXPECT_EQ(net.release_activation_memory(), 0u);

    net.set_input_data("input", in_mem);
    auto out2 = net.execute();
    mem_lock<float, mem_lock_type::read> ptr1(out1.at("act2").get_memory(), get_test_stream());
    mem_lock<float, mem_lock_type::read> ptr2(out2.at("act2").get_memory(), get_test_stream());
    ASSERT_EQ(ptr1.size(), ptr2.size());
    for (size_t i = 0; i < ptr1.size(); ++i) {
        EXPECT_FLOAT_EQ(ptr1[i], ptr2[i]);
    }
}
