// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/internal_properties.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "test_utils.h"
#include "random_generator.hpp"
#include "program_wrapper.h"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/permute.hpp>
#include <intel_gpu/primitives/rnn.hpp>
#include <intel_gpu/primitives/slice_scatter.hpp>

#include <cstddef>

using namespace cldnn;
using namespace ::tests;

TEST(data_gpu, attach_host_buffer) {
    auto& engine = get_test_engine();

    auto in_layout = layout{ov::PartialShape{6, 4}, data_types::f32, format::bfyx};
    auto weights_layout = layout{ov::PartialShape{2, 4}, data_types::f32, format::bfyx};
    std::vector<float> weights_data = {1.5f, 1.0f, -1.0f, 0.0f,
                                       0.5f, -0.5f, -0.5f, 1.0f };
    auto input_memory = engine.allocate_memory(in_layout);
    auto weights_memory = engine.attach_memory(weights_layout, weights_data.data());

    set_values(input_memory, {-0.5f, 2.0f, 0.5f, 1.f,  -1.5f, 2.0f, 0.5f, 1.f,
                              -0.5f, 2.5f, 0.5f, 1.f,  -0.5f, 3.0f, 0.5f, 1.f,
                              -0.5f, 2.0f, 0.5f, 1.f,  -0.5f, 2.0f, 2.5f, 1.f});

    cldnn::topology topology{
        input_layout("input", in_layout),
        data("weights", weights_memory),
        fully_connected("fc", input_info("input"), "weights", "", in_layout.get_partial_shape().size()),
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    network.set_input_data("input", input_memory);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "fc");

    auto output_prim_mem = outputs.begin()->second.get_memory();

    auto out_l = network.get_output_layout(outputs.begin()->first);
    ov::Shape expected_shape = {6, 2};
    ASSERT_EQ(output_prim_mem->get_layout().get_shape(), expected_shape);

    std::vector<float> expected_output = { 0.75, -0.5, -0.75, -1, 1.25, -0.75, 1.75, -1, 0.75, -0.5, -1.25, -1.5 };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_prim_mem, get_test_stream());

    for (size_t i = 0 ; i < out_l.get_linear_size(); i++) {
        ASSERT_EQ(expected_output[i], output_ptr[i]);
    }
}

TEST(data_gpu, usm_device_buffer) {
    auto& engine = get_test_engine();
    if (!engine.supports_allocation(allocation_type::usm_device))
        GTEST_SKIP();

    auto in_layout = layout{ov::PartialShape{6, 4}, data_types::f32, format::bfyx};
    auto weights_layout = layout{ov::PartialShape{2, 4}, data_types::f32, format::bfyx};
    std::vector<float> weights_data = {1.5f, 1.0f, -1.0f, 0.0f,
                                       0.5f, -0.5f, -0.5f, 1.0f };
    auto input_memory = engine.allocate_memory(in_layout);
    auto weights_memory = engine.allocate_memory(weights_layout, allocation_type::usm_device, false);

    weights_memory->copy_from(get_test_stream(), weights_data.data(), true);

    set_values(input_memory, {-0.5f, 2.0f, 0.5f, 1.f,  -1.5f, 2.0f, 0.5f, 1.f,
                              -0.5f, 2.5f, 0.5f, 1.f,  -0.5f, 3.0f, 0.5f, 1.f,
                              -0.5f, 2.0f, 0.5f, 1.f,  -0.5f, 2.0f, 2.5f, 1.f});

    cldnn::topology topology{
        input_layout("input", in_layout),
        data("weights", weights_memory),
        fully_connected("fc", input_info("input"), "weights", "", in_layout.get_partial_shape().size()),
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    network.set_input_data("input", input_memory);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "fc");

    auto output_prim_mem = outputs.begin()->second.get_memory();

    auto out_l = network.get_output_layout(outputs.begin()->first);
    ov::Shape expected_shape = {6, 2};
    ASSERT_EQ(output_prim_mem->get_layout().get_shape(), expected_shape);

    std::vector<float> expected_output = { 0.75, -0.5, -0.75, -1, 1.25, -0.75, 1.75, -1, 0.75, -0.5, -1.25, -1.5 };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_prim_mem, get_test_stream());

    for (size_t i = 0 ; i < out_l.get_linear_size(); i++) {
        ASSERT_EQ(expected_output[i], output_ptr[i]);
    }
}

TEST(data_gpu, transfer_memory_padding_mismatch_forced) {
    auto& engine = get_test_engine();

    if (!engine.get_device_info().has_separate_cache) {
        GTEST_SKIP() << "Device doesn't have separate cache, test not applicable";
    }

    if (!engine.supports_allocation(allocation_type::usm_device)) {
        GTEST_SKIP() << "USM device allocation not supported, skipping test";
    }

    layout mem_layout_no_pad{data_types::f32, format::bfyx, {1, 1, 1, 91}};
    auto const_mem = engine.allocate_memory(mem_layout_no_pad, allocation_type::usm_host, false);

    std::vector<float> const_data(mem_layout_no_pad.count(), 1.0f);
    const_mem->copy_from(get_test_stream(), const_data.data());
    get_test_stream().finish();

    cldnn::topology topology;
    topology.add(input_layout("input", layout{data_types::f32, format::bfyx, {1, 1, 1, 91}}));
    topology.add(data("const_data", const_mem));
    topology.add(eltwise("output", {input_info("input"), input_info("const_data")}, eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    auto prog = program::build_program(engine, topology, config, nullptr, nullptr, false, false, false);

    auto& data_node = prog->get_node("const_data");
    padding node_padding;
    node_padding._lower_size = {0, 0, 0, 0};
    node_padding._upper_size = {0, 16, 0, 1};
    layout node_layout_with_pad{data_types::f32, format::bfyx, {1, 1, 1, 91}, node_padding};
    data_node.set_output_layout(node_layout_with_pad, false);

    bool exception_thrown = false;
    std::string exception_msg;

    try {
        program_wrapper::init_graph(*prog);
        auto& prog_config = const_cast<ExecutionConfig&>(prog->get_config());
        prog_config.finalize(prog->get_engine());
        prog->get_engine().set_enable_large_allocations(prog_config.get_enable_large_allocations());
        program_wrapper::pre_optimize_graph(*prog, false);
        program_wrapper::run_graph_compilation(*prog);
        program_wrapper::post_optimize_graph(*prog, false);
        program_wrapper::prepare_memory_dependencies(*prog);
        program_wrapper::apply_opt_pass<build_implementations>(*prog);

        if (prog->get_engine().get_device_info().has_separate_cache) {
            program_wrapper::transfer_memory_to_device(*prog);
        }
    } catch (const std::invalid_argument& e) {
        exception_thrown = true;
        exception_msg = e.what();
    }
    ASSERT_FALSE(exception_thrown) << "Padding fix failed! Exception: " << exception_msg;
}

TEST(data_gpu, transfer_memory_keeps_shape_infer_constant_lockable) {
    auto& engine = get_test_engine();
    if (!engine.keeps_constants_in_device_memory()) {
        GTEST_SKIP() << "Constants are not kept in usm_device memory on this device";
    }

    // CreateConstantOp allocates constants in usm_device on such devices, including a Reshape pattern
    // that shape inference reads on the host.
    auto pattern_layout = layout{ov::PartialShape{2}, data_types::i64, format::bfyx};
    auto pattern_mem = engine.allocate_memory(pattern_layout, allocation_type::usm_device, false);
    std::vector<int64_t> pattern = {-1, 4};
    pattern_mem->copy_from(get_test_stream(), pattern.data(), true);

    auto in_layout = layout{ov::PartialShape::dynamic(2), data_types::f32, format::bfyx};
    topology topology(input_layout("input", in_layout),
                      data("pattern", pattern_mem),
                      reshape("reshape", input_info("input"), input_info("pattern"), false, ov::PartialShape::dynamic(2)),
                      activation("relu", input_info("reshape"), activation_func::relu));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    ASSERT_NE(network.get_primitive("pattern")->output_memory().get_allocation_type(), allocation_type::usm_device);

    auto input_mem = engine.allocate_memory(layout{ov::PartialShape{2, 6}, data_types::f32, format::bfyx});
    std::vector<float> input = {1.f, -2.f, 3.f, -4.f, 5.f, -6.f, 7.f, -8.f, 9.f, -10.f, 11.f, -12.f};
    set_values(input_mem, input);
    network.set_input_data("input", input_mem);

    auto outputs = network.execute();
    auto output_mem = outputs.at("relu").get_memory();
    ASSERT_EQ(output_mem->get_layout().get_shape(), (ov::Shape{3, 4}));

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
    for (size_t i = 0; i < input.size(); i++) {
        ASSERT_EQ(std::max(input[i], 0.f), output_ptr[i]);
    }
}

TEST(data_gpu, attached_constant_moves_to_device_memory_during_build) {
    auto& engine = get_test_engine();
    if (!engine.keeps_constants_in_device_memory()) {
        GTEST_SKIP() << "Constants are not kept in usm_device memory on this device";
    }

    // CreateConstantOp attaches the model data of such constants; the program copies them to usm_device by the end of
    // the build and lets go of the model constant, after which the model data may go away.
    auto const_layout = layout{ov::PartialShape{1, 8}, data_types::f32, format::bfyx};
    auto constant = std::make_shared<ov::op::v0::Constant>(ov::element::f32,
                                                           ov::Shape{1, 8},
                                                           std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    std::vector<float> input = {0.5f, -1.f, 1.5f, -2.f, 2.5f, -3.f, 3.5f, -4.f};
    data const_prim("const", engine.attach_memory(const_layout, const_cast<void*>(constant->get_data_ptr())));
    const_prim.attached_constant = constant;
    auto topo = std::make_shared<topology>(input_layout("input", const_layout),
                                           const_prim,
                                           eltwise("sum", {input_info("input"), input_info("const")}, eltwise_mode::sum));
    const_prim.attached_constant.reset();

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    // The program releases the topology, and with it the topology's reference to the constant
    network network(program::build_program(engine, std::move(topo), config, nullptr, nullptr, false, false, false));
    const std::vector<float> expected = {1.5f, 1.f, 4.5f, 2.f, 7.5f, 3.f, 10.5f, 4.f};
    ASSERT_EQ(constant.use_count(), 1);
    std::fill_n(static_cast<float*>(const_cast<void*>(constant->get_data_ptr())), 8, 0.f);

    ASSERT_EQ(network.get_primitive("const")->output_memory().get_allocation_type(), allocation_type::usm_device);

    auto input_mem = engine.allocate_memory(const_layout);
    set_values(input_mem, input);
    network.set_input_data("input", input_mem);
    auto outputs = network.execute();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(outputs.at("sum").get_memory(), get_test_stream());
    for (size_t i = 0; i < expected.size(); i++) {
        ASSERT_EQ(expected[i], output_ptr[i]);
    }
}

TEST(data_gpu, reuse_topology_with_attached_constant) {
    auto& engine = get_test_engine();

    // Placing the constant in engine memory for one program must leave the topology usable for the next one
    auto const_layout = layout{ov::PartialShape{1, 4}, data_types::f32, format::bfyx};
    std::vector<float> const_data = {1.f, 2.f, 3.f, 4.f};
    topology topology(input_layout("input", const_layout),
                      data("const", engine.attach_memory(const_layout, const_data.data())),
                      eltwise("sum", {input_info("input"), input_info("const")}, eltwise_mode::sum));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto input_mem = engine.allocate_memory(const_layout);
    set_values(input_mem, {10.f, 20.f, 30.f, 40.f});
    const std::vector<float> expected = {11.f, 22.f, 33.f, 44.f};
    for (size_t build = 0; build < 2; build++) {
        network network(engine, topology, config);
        network.set_input_data("input", input_mem);
        auto outputs = network.execute();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(outputs.at("sum").get_memory(), get_test_stream());
        for (size_t i = 0; i < expected.size(); i++) {
            ASSERT_EQ(expected[i], output_ptr[i]) << "build " << build;
        }
    }
}

TEST(data_gpu, attached_constant_shared_by_parallel_impl_creation) {
    auto& engine = get_test_engine();

    // slice_scatter reads its constant start, step and axes when its implementation is created, which compile_graph does
    // in parallel, so the nodes place the shared constants while the implementations of their users are selected
    const size_t num_nodes = 64;
    auto data_layout = layout{ov::PartialShape{8, 8}, data_types::f32, format::bfyx};
    auto updates_layout = layout{ov::PartialShape{2, 8}, data_types::f32, format::bfyx};
    auto index_layout = layout{ov::PartialShape{1}, data_types::i64, format::bfyx};
    std::vector<int64_t> start = {3}, stop = {5}, step = {1}, axes = {0};

    topology topology(input_layout("input", data_layout),
                      input_layout("updates", updates_layout),
                      data("start", engine.attach_memory(index_layout, start.data())),
                      data("stop", engine.attach_memory(index_layout, stop.data())),
                      data("step", engine.attach_memory(index_layout, step.data())),
                      data("axes", engine.attach_memory(index_layout, axes.data())));
    for (size_t n = 0; n < num_nodes; n++) {
        topology.add(slice_scatter("scatter" + std::to_string(n),
                                   {input_info("input"),
                                    input_info("updates"),
                                    input_info("start"),
                                    input_info("stop"),
                                    input_info("step"),
                                    input_info("axes")}));
    }

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    auto input_mem = engine.allocate_memory(data_layout);
    set_values(input_mem, std::vector<float>(data_layout.count(), 1.f));
    auto updates_mem = engine.allocate_memory(updates_layout);
    set_values(updates_mem, std::vector<float>(updates_layout.count(), 2.f));
    network.set_input_data("input", input_mem);
    network.set_input_data("updates", updates_mem);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), num_nodes);
    for (const auto& [id, output] : outputs) {
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output.get_memory(), get_test_stream());
        for (size_t i = 0; i < output_ptr.size(); i++) {
            const bool updated = i / 8 == 3 || i / 8 == 4;
            ASSERT_EQ(output_ptr[i], updated ? 2.f : 1.f) << id << " i = " << i;
        }
    }
}

TEST(data_gpu, attached_constant_fused_with_transpose) {
    auto& engine = get_test_engine();

    // Fusing the transpose into the constant reinterprets the constant's memory, which needs engine memory
    auto in_layout = layout{ov::PartialShape{2, 32}, data_types::f16, format::bfyx};
    auto weights_layout = layout{ov::PartialShape{32, 2}, data_types::f16, format::bfyx};
    tests::random_generator rg(GET_SUITE_NAME);
    auto input_data = rg.generate_random_1d<ov::float16>(in_layout.count(), -1, 1);
    auto weights_data = rg.generate_random_1d<ov::float16>(weights_layout.count(), -1, 1);
    auto input_mem = engine.allocate_memory(in_layout);
    set_values(input_mem, input_data);
    auto weights_mem = engine.allocate_memory(weights_layout);
    set_values(weights_mem, weights_data);

    auto make_topology = [&](memory::ptr weights) {
        return topology(input_layout("input", in_layout),
                        data("weights", weights),
                        permute("permute", input_info("weights"), {1, 0}),
                        fully_connected("fc", input_info("input"), {"permute"}, "", data_types::f16));
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, make_topology(engine.attach_memory(weights_layout, weights_data.data())), config);
    network net_ref(engine, make_topology(weights_mem), config);
    net.set_input_data("input", input_mem);
    net_ref.set_input_data("input", input_mem);

    auto output = net.execute().at("fc").get_memory();
    auto output_ref = net_ref.execute().at("fc").get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ref_ptr(output_ref, get_test_stream());
    ASSERT_EQ(output_ptr.size(), output_ref_ptr.size());
    for (size_t i = 0; i < output_ref_ptr.size(); i++) {
        ASSERT_EQ(output_ref_ptr[i], output_ptr[i]);
    }
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST(data_gpu, transfer_memory_keeps_gru_seq_constants_in_device_memory) {
    auto& engine = get_test_engine();
    if (!engine.keeps_constants_in_device_memory()) {
        GTEST_SKIP() << "Constants are not kept in usm_device memory on this device";
    }
    // As in the plugin, which uses oneDNN for GRUSequence from Xe-LP on.
    if (engine.get_device_info().arch < gpu_arch::xe_lp) {
        GTEST_SKIP() << "gru_seq is implemented only by oneDNN, which is not used for it on this device";
    }

    const size_t seq_len = 4;
    const size_t input_size = 8;
    const size_t hidden_size = 16;
    // CreateConstantOp allocates constants in usm_device on such devices. gru_seq shape inference reads none of
    // them, so they must stay there: the oneDNN GRU reads the recurrent weights at every time step.
    auto make_constant = [&](const layout& l, auto value) {
        auto mem = engine.allocate_memory(l, allocation_type::usm_device, false);
        std::vector<decltype(value)> values(l.count(), value);
        mem->copy_from(get_test_stream(), values.data(), true);
        return mem;
    };
    // Zero weights and biases make every gate sigmoid(0) = 0.5 and the candidate tanh(0) = 0, so h(t) = 0.5 * h(t - 1).
    const ov::float16 zero(0.f);
    auto hidden = make_constant({ov::Shape{1, 1, hidden_size}, data_types::f16, format::bfyx}, ov::float16(1.f));
    auto weights = make_constant({ov::Shape{1, 3 * hidden_size, input_size}, data_types::f16, format::bfyx}, zero);
    auto recurrent = make_constant({ov::Shape{1, 3 * hidden_size, hidden_size}, data_types::f16, format::bfyx}, zero);
    auto bias = make_constant({ov::Shape{1, 4 * hidden_size}, data_types::f16, format::bfyx}, zero);
    auto sequence_lengths = make_constant({ov::Shape{1}, data_types::i32, format::bfyx}, static_cast<int32_t>(seq_len));

    gru_seq gru("gru",
                input_info("input"),
                input_info("hidden"),
                input_info(),
                input_info("weights"),
                input_info("recurrent"),
                input_info("bias"),
                input_info("sequence_lengths"),
                0.f,
                false,
                {activation_func::logistic, activation_func::hyperbolic_tan},
                {},
                lstm_weights_order::fizo,
                ov::op::RecurrentSequenceDirection::FORWARD,
                2);
    gru.linear_before_reset = true;

    auto in_layout = layout{ov::Shape{1, seq_len, input_size}, data_types::f16, format::bfyx};
    topology topology(input_layout("input", in_layout),
                      data("hidden", hidden),
                      data("weights", weights),
                      data("recurrent", recurrent),
                      data("bias", bias),
                      data("sequence_lengths", sequence_lengths),
                      gru);

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::use_onednn(true));
    network network(engine, topology, config);

    auto gru_inst = network.get_primitive("gru");
    ASSERT_TRUE(gru_inst->get_impl()->is_onednn());
    // W and R are read through the constants that propagate_constants computes from their permutes.
    ASSERT_EQ(gru_inst->dep_memory(2).get_layout().get_shape(), (ov::Shape{1, input_size, 3 * hidden_size}));
    ASSERT_EQ(gru_inst->dep_memory(3).get_layout().get_shape(), (ov::Shape{1, hidden_size, 3 * hidden_size}));
    for (size_t i = 1; i < gru_inst->dependencies().size(); i++) {
        EXPECT_EQ(gru_inst->dep_memory(i).get_allocation_type(), allocation_type::usm_device) << "gru_seq input " << i;
    }

    auto input_mem = engine.allocate_memory(in_layout);
    set_values(input_mem, std::vector<ov::float16>(in_layout.count(), ov::float16(1.f)));
    network.set_input_data("input", input_mem);

    auto outputs = network.execute();
    auto output_mem = outputs.at("gru").get_memory();
    ASSERT_EQ(output_mem->get_layout().get_shape(), (ov::Shape{1, 1, seq_len, hidden_size}));

    // With batch 1 and one direction, the output is laid out as [seq_len, hidden_size] in any of its formats.
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
    float expected = 1.f;
    for (size_t t = 0; t < seq_len; t++) {
        expected *= 0.5f;
        for (size_t h = 0; h < hidden_size; h++) {
            ASSERT_NEAR(expected, static_cast<float>(output_ptr[t * hidden_size + h]), 1e-3f) << "t=" << t << " h=" << h;
        }
    }
}
#endif  // ENABLE_ONEDNN_FOR_GPU
