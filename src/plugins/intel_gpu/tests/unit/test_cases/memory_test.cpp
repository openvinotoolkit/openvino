// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <fully_connected_inst.h>
#include <primitive_inst.h>

#include <atomic>
#include <cmath>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/concatenation.hpp>
#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/grid_sample.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/pooling.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <intel_gpu/runtime/memory_pool.hpp>
#include <limits>
#include <thread>

#include "intel_gpu/primitives/fully_connected.hpp"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

#if 0
TEST(memory_tests, DISABLED_execution_loop)
{
    engine eng;

    memory in = memory::allocate(eng, layout{ data_types::f32, format::bfyx, { 1, 1, 1000, 1000 } });

    topology tpl{
        input_layout("in", in->get_layout()),
        activation("out", "in", activation_func::linear)
    };

    network net(eng, tpl);

    while (true)
    {
        net.set_input_data("in", in);
        net.execute();
    }
}

TEST(memory_tests, DISABLED_network_creation_loop)
{
    engine eng;

    memory in = memory::allocate(eng, layout{ data_types::f32, format::bfyx, { 1, 1, 1000, 1000 } });

    topology tpl{
        input_layout("in", in->get_layout()),
        activation("out", "in", activation_func::linear)
    };

    while (true)
    {
        network net(eng, tpl);
    }
}
#endif
namespace {
class memory_pool: public ::testing::Test {
public:
    void test_basic_non_padded_relu_pipe(bool is_caching_test) {
        // We need a new engine here to get correct get_max_used_device_memory() result
        // If we reuse common engine, then max memory value will be taken from some previously executed tests
        // as it's tracked within engine instance
        auto engine = create_test_engine();
        auto batch_num = 1;
        auto feature_num = 4;
        auto x_size = 1;
        auto y_size = 1;

        auto input = engine->allocate_memory({ data_types::f32, format::bfyx, { tensor(spatial(x_size, y_size), feature(feature_num), batch(batch_num)) } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(activation("relu", input_info("input"), activation_func::relu));
        topology.add(activation("relu1", input_info("relu"), activation_func::relu));
        topology.add(activation("relu2", input_info("relu1"), activation_func::relu));
        topology.add(activation("relu3", input_info("relu2"), activation_func::relu));
        topology.add(activation("relu4", input_info("relu3"), activation_func::relu));
        topology.add(activation("relu5", input_info("relu4"), activation_func::relu));

        std::vector<float> input_vec = { -1.f, 2.f, -3.f, 4.f };
        set_values(input, input_vec);
        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network::ptr network = get_network(*engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);
        auto outputs = network->execute();

        // input_layout no longer pre-allocates memory at network construction time
        // so we have only 16 bytes usm_host for the input buffer, 16 bytes for "relu" output, and 16 bytes for "relu5" output.
        ASSERT_EQ(engine->get_max_used_device_memory(), 48ull);
    }

    void test_basic_non_padded_relu_and_pooling_pipe(bool is_caching_test) {
        // We need a new engine here to get correct get_max_used_device_memory() result
        // If we reuse common engine, then max memory value will be taken from some previously executed tests
        // as it's tracked within engine instance
        auto engine = create_test_engine();
        auto batch_num = 1;
        auto feature_num = 4;
        auto x_size = 4;
        auto y_size = 4;

        auto input = engine->allocate_memory({ data_types::f32, format::bfyx, { tensor(spatial(x_size, y_size), feature(feature_num), batch(batch_num)) } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(activation("relu", input_info("input"), activation_func::relu));
        topology.add(activation("relu1", input_info("relu"), activation_func::relu));
        topology.add(pooling("pool1", input_info("relu1"), pooling_mode::max, { 3, 3 }, { 2, 2 }));
        topology.add(activation("relu2", input_info("pool1"), activation_func::relu));
        topology.add(activation("relu3", input_info("relu2"), activation_func::relu));
        topology.add(activation("relu4", input_info("relu3"), activation_func::relu));
        topology.add(activation("relu5", input_info("relu4"), activation_func::relu));

        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network::ptr network = get_network(*engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);
        auto outputs = network->execute();

        // input_layout no longer pre-allocates memory at network construction time,
        // The remaining peak is 640 bytes:
        // 256 bytes host for the input, 256 bytes device for relu output,
        // 64 bytes device for pool1 output, and 64 bytes host for relu5 output.
        ASSERT_EQ(engine->get_max_used_device_memory(), 640ull);
    }

    void test_multi_outputs_network(bool is_caching_test) {
        //            -- relu -- relu1 -- relu4
        //     input<
        //            -- relu2 --  relu3 -- relu5--relu6--relu7
        // neither of relu5, relu6 nor relu7 can share resource with relu4.

        auto engine = create_test_engine();
        auto batch_num = 1;
        auto feature_num = 4;
        auto x_size = 4;
        auto y_size = 4;

        auto input = engine->allocate_memory({ data_types::f32, format::bfyx, { tensor(spatial(x_size, y_size), feature(feature_num), batch(batch_num)) } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(activation("relu", input_info("input"), activation_func::relu));
        topology.add(activation("relu1", input_info("relu"), activation_func::relu));
        topology.add(activation("relu2", input_info("input"), activation_func::relu));
        topology.add(activation("relu3", input_info("relu2"), activation_func::relu));
        topology.add(activation("relu4", input_info("relu1"), activation_func::relu));
        topology.add(activation("relu5", input_info("relu3"), activation_func::relu));
        topology.add(activation("relu6", input_info("relu5"), activation_func::relu));
        topology.add(activation("relu7", input_info("relu6"), activation_func::relu));

        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network::ptr network = get_network(*engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);
        auto outputs = network->execute();

        auto input_inst = network->get_primitive("input");
        auto relu_inst  = network->get_primitive("relu");
        auto relu2_inst = network->get_primitive("relu2");

        // Both direct consumers of the lazy-allocated input must see the same external buffer.
        ASSERT_TRUE(engine->is_the_same_buffer(*input_inst->output_memory_ptr(), *input));
        ASSERT_TRUE(engine->is_the_same_buffer(*relu_inst->dep_memory_ptr(0),  *input));
        ASSERT_TRUE(engine->is_the_same_buffer(*relu2_inst->dep_memory_ptr(0), *input));

        // input_layout no longer pre-allocates memory at network construction time,
        // The remaining peak is 1280 bytes:
        // 256 bytes host for the input, 256 bytes host for relu4 output, 256 bytes host for relu7 output,
        // and 256 bytes device for two outputs from the first relu on a branch
        ASSERT_EQ(engine->get_max_used_device_memory(), 1280ull);
    }

    void test_oooq(bool is_caching_test) {
        /*          -- relu1 - concat1- relu4 --
            input<  -- relu2 /                   >-- concat2 -- relu6
                    -- relu3 --  relu5 ---------
        neither of relu5, relu6 nor relu7 can share resource with relu4. */

        // We need a new engine here to get correct get_max_used_device_memory() result
        // If we reuse common engine, then max memory value will be taken from some previously executed tests
        // as it's tracked within engine instance
        auto engine = create_test_engine();
        auto batch_num = 1;
        auto feature_num = 4;
        auto x_size = 4;
        auto y_size = 4;

        auto input = engine->allocate_memory({ data_types::f32, format::bfyx, { tensor(spatial(x_size, y_size), feature(feature_num), batch(batch_num)) } });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(activation("relu1", input_info("input"), activation_func::relu));
        topology.add(activation("relu2", input_info("input"), activation_func::relu));
        topology.add(activation("relu3", input_info("input"), activation_func::relu));
        topology.add(concatenation("concat1", { input_info("relu1"), input_info("relu2") }, 1));
        topology.add(activation("relu4", input_info("concat1"), activation_func::relu));
        topology.add(activation("relu5", input_info("relu3"), activation_func::relu));
        topology.add(concatenation("concat2", { input_info("relu4"), input_info("relu5") }, 1));
        topology.add(activation("relu6", input_info("concat2"), activation_func::relu));

        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network::ptr network = get_network(*engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input", input);
        auto outputs = network->execute();

        // input_layout no longer pre-allocates memory at network construction time,
        // The remaining peak is 2304 bytes:
        // 256 bytes host for the input, 768 bytes host for the final relu6 output,
        // and 1280 bytes device for intermediates: 256 bytes each for relu1,
        // relu2, and the lower branch feeding concat2, plus 512 bytes for concat1 / relu4.
        ASSERT_EQ(engine->get_max_used_device_memory(), 2304ull);
    }

    void test_shared_mem_pool_same_topology_twice() {
        /*                -- relu1 - concat1- relu4 --
        input<  -- relu2 |                             >-- concat2 -- relu6
                        -- relu3 --  relu5 ---------
        neither of relu5, relu6 nor relu7 can share resource with relu4. */

        // We need a new engine here to get correct get_max_used_device_memory() result
        // If we reuse common engine, then max memory value will be taken from some previously executed tests
        // as it's tracked within engine instance
        auto engine = create_test_engine();
        auto batch_num = 1;
        auto feature_num = 4;
        auto inp_x_size = 4;
        auto inp_y_size = 4;

        auto input = engine->allocate_memory({ data_types::f32, format::bfyx, { tensor(spatial(inp_x_size, inp_y_size), feature(feature_num), batch(batch_num)) } });

        set_values(input,
        {   1.0f, 2.5f, 3.0f, 4.0f, 5.0f, 2.0f, 2.0f, 3.0f, 6.1f, 4.7f, 1.0f, 1.0f, 8.2f, 1.0f, 2.0f, 1.0f,
            5.0f, 2.0f, 2.0f, 3.0f, 5.0f, 2.0f, 2.0f, 3.0f, 1.1f, 2.4f, 1.0f, 1.0f, 4.0f, 6.0f, 3.0f, 3.6f,
            4.0f, 6.0f, 3.0f, 3.0f, 1.0f, 1.0f, 1.5f, 1.0f, 4.0f, 6.5f, 3.0f, 3.0f, 4.0f, 6.0f, 1.8f, 3.5f,
            3.0f, 5.0f, 1.0f, 1.0f, 1.3f, 1.0f, 0.4f, 1.3f, 4.0f, 7.0f, 3.0f, 3.0f, 1.0f, 2.0f, 3.9f, 4.0f
        });

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(activation("relu1", input_info("input"), activation_func::relu));
        topology.add(activation("relu2", input_info("input"), activation_func::sqrt));
        topology.add(activation("relu3", input_info("input"), activation_func::square));
        topology.add(concatenation("concat1", { input_info("relu1"), input_info("relu2") }, 1));
        topology.add(activation("relu4", input_info("concat1"), activation_func::relu));
        topology.add(activation("relu5", input_info("relu3"), activation_func::relu));
        topology.add(concatenation("concat2", { input_info("relu4"), input_info("relu5") }, 1));
        topology.add(activation("relu6", input_info("concat2"), activation_func::linear, { 1.0f, 0.5f }));

        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network network_first(*engine, topology, config);
        network_first.set_input_data("input", input);
        auto outputs = network_first.execute();

        auto output_memory_first = outputs.at("relu6").get_memory();
        auto output_layout_first = output_memory_first->get_layout();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr_first(output_memory_first, get_test_stream());

        ASSERT_EQ(engine->get_max_used_device_memory(), (uint64_t) 2560);

        network network_second(*engine, topology, config);
        network_second.set_input_data("input", input);
        auto outputs_second = network_second.execute();

        auto output_memory_second = outputs_second.at("relu6").get_memory();
        auto output_layout_second = output_memory_second->get_layout();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr_second(output_memory_second, get_test_stream());

        ASSERT_EQ(engine->get_max_used_device_memory(), (uint64_t) 3328);

        ASSERT_EQ(output_layout_first, output_layout_second);

        int y_size = output_layout_first.spatial(1);
        int x_size = output_layout_first.spatial(0);
        int f_size = output_layout_first.feature();
        int b_size = output_layout_first.batch();
        int f_offset = y_size*x_size;
        int b_offset = f_size * f_offset;
        for (int b = 0; b < b_size; ++b)
        {
            for (int f = 0; f < f_size; ++f)
            {
                for (int y = 0; y < y_size; ++y)
                {
                    for (int x = 0; x < x_size; ++x)
                    {
                        int idx = b * b_offset + f * f_offset + y * x_size + x;
                        ASSERT_EQ(output_ptr_first[idx], output_ptr_second[idx]);
                    }
                }
            }
        }
    }

    void test_shared_mem_pool_same_topology_twice_weights() {
        // We need a new engine here to get correct get_max_used_device_memory() result
        // If we reuse common engine, then max memory value will be taken from some previously executed tests
        // as it's tracked within engine instance
        auto engine = create_test_engine();
        auto batch_num = 1;
        auto feature_num = 3;
        auto inp_x_size = 4;
        auto inp_y_size = 4;

        auto input= engine->allocate_memory({ data_types::f32, format::bfyx, { tensor(spatial(inp_x_size, inp_y_size), feature(feature_num), batch(batch_num)) } });
        auto weights = engine->allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 3, 2 } });

        std::vector<float> dummy_input_data_1 = {
        /*f0 xy*/ 0.8f, 0.65f, 0.1f, 1.0f, 1.0f, 0.5f, 0.11f, 0.33f, 0.66f, 0.11f, 0.22f, 0.33f, 0.99f, 0.8f, 0.7f, 0.5f,
        /*f1 xy*/ 0.48f, 0.05f, 0.35f, 1.0f, 1.0f, 0.51f, 0.51f, 0.13f, 0.86f, 0.10f, 0.29f, 0.53f, 0.99f, 0.4f, 0.3f, 0.1f,
        /*f2 xy*/ 0.98f, 0.35f, 0.3f, 0.01f, 0.9f, 0.55f, 0.15f, 0.39f, 0.36f, 0.01f, 0.32f, 0.4f, 0.3f, 0.2f, 0.1f, 0.5f,
        };

        set_values(input, dummy_input_data_1);
        set_values(weights, { 0.10f, 0.2f, 0.1f, 0.2f, 0.1f, 0.2f });

        topology topology(
            input_layout("input", input->get_layout()),
            data("weights", weights),
            convolution("conv", input_info("input"), "weights", "", 1, {1, 2}, {1, 1}, {0, 0}, {0, 0}, false),
            softmax("softmax", input_info("conv")));

        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network network_first(*engine, topology, config);
        network_first.set_input_data("input", input);
        auto outputs = network_first.execute();
        uint64_t cl_mem_result = 824;
        uint64_t usm_result = 1208; // USM have a higher peak, since transfering memory to device adds temporay memory bytes allocated. Old memory is deallocated quickly, but max peak is higher.
        auto is_correct = engine->get_max_used_device_memory() == cl_mem_result
            || engine->get_max_used_device_memory() == usm_result;
        ASSERT_TRUE(is_correct) << "Memory max peak is not correct";

        auto output_memory_first = outputs.at("softmax").get_memory();
        auto output_layout_first = output_memory_first->get_layout();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr_first(output_memory_first, get_test_stream());

        network network_second(*engine, topology, config);
        network_second.set_input_data("input", input);
        auto outputs_second = network_second.execute();

        auto output_memory_second = outputs_second.at("softmax").get_memory();
        auto output_layout_second = output_memory_second->get_layout();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr_second(output_memory_second, get_test_stream());

        cl_mem_result = 1224;
        usm_result = 1992; // USM have a higher peak, since transfering memory to device adds temporay memory bytes allocated. Old memory is deallocated quickly, but max peak is higher.
        is_correct = engine->get_max_used_device_memory() == cl_mem_result
            || engine->get_max_used_device_memory() == usm_result;
        ASSERT_TRUE(is_correct) << "Memory max peak is not correct";
        ASSERT_EQ(output_layout_first, output_layout_second);

        int y_size = output_layout_first.spatial(1);
        int x_size = output_layout_first.spatial(0);
        int f_size = output_layout_first.feature();
        int b_size = output_layout_first.batch();
        int f_offset = y_size * x_size;
        int b_offset = f_size * f_offset;
        for (int b = 0; b < b_size; ++b)
        {
            for (int f = 0; f < f_size; ++f)
            {
                for (int y = 0; y < y_size; ++y)
                {
                    for (int x = 0; x < x_size; ++x)
                    {
                        int idx = b * b_offset + f * f_offset + y * x_size + x;
                        ASSERT_EQ(output_ptr_first[idx], output_ptr_second[idx]);
                    }
                }
            }
        }
    }

    void test_shared_mem_pool_diff_batches(bool is_caching_test) {
        tests::random_generator rg(GET_SUITE_NAME);
        // We need a new engine here to get correct get_max_used_device_memory() result
        // If we reuse common engine, then max memory value will be taken from some previously executed tests
        // as it's tracked within engine instance
        auto engine = create_test_engine();
        auto batch_8 = 8;
        auto batch_1 = 1;
        auto feature_num = 3;
        auto inp_x_size = 4;
        auto inp_y_size = 4;
        auto dt = data_types::f32;
        auto fmt = format::bfyx;
        layout lay_batch_1 = { dt, fmt, { tensor(spatial(inp_x_size, inp_y_size), feature(feature_num), batch(batch_1)) }};
        layout lay_batch_8 = { dt, fmt, { tensor(spatial(inp_x_size, inp_y_size), feature(feature_num), batch(batch_8)) }};
        auto input_1 = engine->allocate_memory(lay_batch_1);
        auto input_8 = engine->allocate_memory(lay_batch_8);
        auto weights = engine->allocate_memory({ dt, fmt, { 1, 3, 3, 2 } });
        // so far we allocated 192+1536+72 = 1800 bytes host memory

        std::vector<float> dummy_input_data_1 = rg.generate_random_1d<float>(batch_1 * feature_num * inp_x_size * inp_y_size, 0, 1);
        std::vector<float> dummy_input_data_8 = rg.generate_random_1d<float>(batch_8 * feature_num * inp_x_size * inp_y_size, 0, 1);

        set_values(input_1, dummy_input_data_1);
        set_values(input_8, dummy_input_data_8);
        set_values(weights, { 0.10f, 0.2f, 0.1f, 0.2f, 0.1f, 0.2f,
                            0.10f, 0.2f, 0.1f, 0.2f, 0.1f, 0.2f,
                            0.10f, 0.2f, 0.1f, 0.2f, 0.1f, 0.2f });

        topology topo(
            input_layout("input", input_8->get_layout()),
            data("weights", weights),
            convolution("conv", input_info("input"), { "weights" }, {}, 1, { 2, 1 }, {1, 1}, {0, 0}, {0, 0}, false),
            softmax("softmax", input_info("conv")));

        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        // Must share the engine's OpenCL context with the device memory.
        auto engine_stream = engine->create_stream(config);

        network::ptr network_first = get_network(*engine, topo, config, engine_stream, is_caching_test);
        network_first->set_input_data("input", input_8);
        auto outputs = network_first->execute();

        // Compute expected allocations from actual primitive layouts chosen by the runtime,
        // rather than hardcoding device-dependent byte totals.
        // get_max_used_device_memory() sums independent peaks per allocation type (cl_mem,
        // usm_host, usm_device). On USM devices the sum of per-type peaks may slightly
        // exceed the true simultaneous peak, producing device-dependent totals.
        auto sum_internal_alloc = [](const network::ptr& net) -> uint64_t {
            uint64_t total = 0;
            for (auto& pi : net->get_primitives_info()) {
                // Take into account primitive's intermediate buffers
                auto inst = net->get_primitive(pi.original_id);
                for (auto &m_ptr : inst->get_intermediates_memories())
                    total += m_ptr->get_layout().bytes_count();
                if (pi.original_id != "input")
                    total += pi.output_layout.bytes_count();
            }
            return total;
        };

        uint64_t manual_allocs = lay_batch_1.bytes_count() + lay_batch_8.bytes_count()
                               + weights->get_layout().bytes_count();
        uint64_t net1_internal = sum_internal_alloc(network_first);
        uint64_t expected_peak1 = manual_allocs + net1_internal;
        ASSERT_EQ(engine->get_max_used_device_memory(), expected_peak1);

        topo.change_input_layout("input", input_1->get_layout());//change input layout to batch=1

        network::ptr network_second = get_network(*engine, topo, config, engine_stream, is_caching_test);
        network_second->set_input_data("input", input_1);
        auto outputs_second = network_second->execute();

        uint64_t net2_internal = sum_internal_alloc(network_second);
        auto peak_after_second = engine->get_max_used_device_memory();
        auto delta = peak_after_second - expected_peak1;

        // Delta should equal net2's internal allocations. Memory pool may reuse one
        // intermediate buffer (e.g. in-place softmax on cl_mem), reducing delta by up
        // to one intermediate buffer size.
        uint64_t min_intermediate = std::numeric_limits<uint64_t>::max();
        for (auto& pi : network_second->get_primitives_info()) {
            if (pi.original_id != "input" && pi.original_id.find("weights") == std::string::npos)
                min_intermediate = std::min(min_intermediate, static_cast<uint64_t>(pi.output_layout.bytes_count()));
        }
        if (min_intermediate == std::numeric_limits<uint64_t>::max())
            min_intermediate = 0;

        ASSERT_LE(delta, net2_internal);
        ASSERT_GE(delta, net2_internal - min_intermediate);
        // Smaller batch must use less or equal internal memory
        ASSERT_LE(net2_internal, net1_internal);
    }

    void test_rebind_external_memory_multiple_times(bool is_caching_test) {
        auto engine = create_test_engine();
        layout input_lay{data_types::f32, format::bfyx, {1, 1, 2, 4}};
        auto input_first = engine->allocate_memory(input_lay);
        auto input_second = engine->allocate_memory(input_lay);

        const std::vector<float> first_values = {-1.0f, 2.0f, -3.0f, 4.0f, -5.0f, 6.0f, -7.0f, 8.0f};
        const std::vector<float> second_values = {10.0f, -20.0f, 30.0f, -40.0f, 50.0f, -60.0f, 70.0f, -80.0f};
        set_values(input_first, first_values);
        set_values(input_second, second_values);

        topology topology;
        topology.add(input_layout("input", input_lay));
        topology.add(activation("relu", input_info("input"), activation_func::relu));

        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network::ptr network = get_network(*engine, topology, config, get_test_stream_ptr(), is_caching_test);

        auto input_inst = network->get_primitive("input");
        auto relu_inst = network->get_primitive("relu");

        // Lazy input allocation means input_layout should stay unmaterialized until set_input_data().
        ASSERT_EQ(input_inst->output_memory_ptr(), nullptr);

        network->set_input_data("input", input_first);
        auto outputs_first = network->execute();

        // After the first bind, both input_layout and the downstream consumer must point to the
        // external memory object passed through set_input_data().
        ASSERT_TRUE(engine->is_the_same_buffer(*input_inst->output_memory_ptr(), *input_first));
        ASSERT_TRUE(engine->is_the_same_buffer(*relu_inst->dep_memory_ptr(0), *input_first));

        auto first_bound_input_ptr = relu_inst->dep_memory_ptr(0)->buffer_ptr();
        {
            cldnn::mem_lock<float> first_output_ptr(outputs_first.at("relu").get_memory(), get_test_stream());
            ASSERT_EQ(first_output_ptr[0], 0.0f);
            ASSERT_EQ(first_output_ptr[1], 2.0f);
            ASSERT_EQ(first_output_ptr[2], 0.0f);
            ASSERT_EQ(first_output_ptr[3], 4.0f);
            ASSERT_EQ(first_output_ptr[4], 0.0f);
            ASSERT_EQ(first_output_ptr[5], 6.0f);
            ASSERT_EQ(first_output_ptr[6], 0.0f);
            ASSERT_EQ(first_output_ptr[7], 8.0f);
        }

        network->set_input_data("input", input_second);
        auto outputs_second = network->execute();

        // Rebinding must refresh the consumer dependency as well, not only input_layout itself.
        ASSERT_TRUE(engine->is_the_same_buffer(*input_inst->output_memory_ptr(), *input_second));
        ASSERT_TRUE(engine->is_the_same_buffer(*relu_inst->dep_memory_ptr(0), *input_second));

        auto second_bound_input_ptr = relu_inst->dep_memory_ptr(0)->buffer_ptr();
        // The consumer should no longer reference the buffer from the first inference.
        ASSERT_NE(first_bound_input_ptr, second_bound_input_ptr);

        cldnn::mem_lock<float> second_output_ptr(outputs_second.at("relu").get_memory(), get_test_stream());
        ASSERT_EQ(second_output_ptr[0], 10.0f);
        ASSERT_EQ(second_output_ptr[1], 0.0f);
        ASSERT_EQ(second_output_ptr[2], 30.0f);
        ASSERT_EQ(second_output_ptr[3], 0.0f);
        ASSERT_EQ(second_output_ptr[4], 50.0f);
        ASSERT_EQ(second_output_ptr[5], 0.0f);
        ASSERT_EQ(second_output_ptr[6], 70.0f);
        ASSERT_EQ(second_output_ptr[7], 0.0f);
    }

    void test_aliasing_through_chain_of_optimized_ops(bool is_caching_test) {
        auto engine = create_test_engine();
        layout input_lay{ov::PartialShape{5, 6, 1, 1}, data_types::f32, format::bfyx};
        auto input = engine->allocate_memory(input_lay);

        set_values(input, { 0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 
                            0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 
                            0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 
                            0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 
                            0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f });

        topology topology;
        topology.add(input_layout("input", input_lay));
        topology.add(crop("crop1", {input_info("input")}, tensor(5, 5, 1, 1), {tensor(0, 0, 0, 0)}));
        topology.add(crop("crop2", {input_info("crop1")}, tensor(5, 4, 1, 1), {tensor(0, 0, 0, 0)}));
        topology.add(reorder("reorder_out", input_info("crop2"), layout{ov::PartialShape{5, 4, 1, 1}, data_types::f32, format::bfyx}));

        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network::ptr network = get_network(*engine, topology, config, get_test_stream_ptr(), is_caching_test);

        auto input_inst = network->get_primitive("input");
        auto crop1_inst = network->get_primitive("crop1");
        auto crop2_inst = network->get_primitive("crop2");
        auto reorder_inst = network->get_primitive("reorder_out");

        ASSERT_EQ(input_inst->output_memory_ptr(), nullptr);

        network->set_input_data("input", input);
        auto outputs = network->execute();

        ASSERT_TRUE(crop1_inst->can_be_optimized());
        ASSERT_TRUE(crop2_inst->can_be_optimized());

        // The optimized crop chain should stay backed by the original external input buffer.
        ASSERT_TRUE(engine->is_the_same_buffer(*input_inst->output_memory_ptr(), *input));
        ASSERT_TRUE(engine->is_the_same_buffer(*network->get_output_memory("crop1"), *input));
        ASSERT_TRUE(engine->is_the_same_buffer(*network->get_output_memory("crop2"), *input));

        // The final consumer must receive the aliased view from the last optimized op in the chain.
        ASSERT_TRUE(engine->is_the_same_buffer(*reorder_inst->dep_memory_ptr(0), *network->get_output_memory("crop2")));

        cldnn::mem_lock<float> output_ptr(outputs.at("reorder_out").get_memory(), get_test_stream());
        const std::vector<float> expected = { 0.0f, 1.0f, 2.0f, 3.0f, 
                                              0.0f, 1.0f, 2.0f, 3.0f, 
                                              0.0f, 1.0f, 2.0f, 3.0f, 
                                              0.0f, 1.0f, 2.0f, 3.0f, 
                                              0.0f, 1.0f, 2.0f, 3.0f };
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_EQ(output_ptr[i], expected[i]);
        }
    }

    void test_shared_dep_two_output(bool is_caching_test) {
        // We need a new engine here to get correct get_max_used_device_memory() result
        // If we reuse common engine, then max memory value will be taken from some previously executed tests
        // as it's tracked within engine instance
        auto engine = create_test_engine();

        auto input_1 = engine->allocate_memory({ {1, 1, 4, 4}, data_types::f32, format::bfyx });
        set_random_values<float>(input_1);

        //build and execute network
        topology topo;
        topo.add(cldnn::data("constant_0_0", input_1));
        topo.add(cldnn::concatenation("result_1_0", { input_info("constant_0_0") }, 0));
        topo.add(cldnn::concatenation("result_2_0", { input_info("constant_0_0") }, 0));

        ExecutionConfig config = get_test_default_config(*engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network::ptr network = get_network(*engine, topo, config, get_test_stream_ptr(), is_caching_test);
        auto outputs = network->execute();
        ASSERT_EQ(engine->get_max_used_device_memory(), (uint64_t)192);
    }

    void test_non_opt_intermidate_opt_after(bool is_caching_test) {
        auto& engine = get_test_engine();
        auto input_layout1 = layout(cldnn::data_types::f32, cldnn::format::bfyx, { 1, 1, 2, 2 });
        auto input_layout2 = layout(cldnn::data_types::f32, cldnn::format::bfyx, { 1, 1, 2, 2 });

        auto input_memory1 = engine.allocate_memory(input_layout1);
        auto input_memory2 = engine.allocate_memory(input_layout2);
        auto scale_memory = engine.allocate_memory(layout(cldnn::data_types::f32, cldnn::format::bfyx, { 1, 1, 1, 1 }));
        auto data_memory = cldnn::data("scale_mem", scale_memory);

        set_values(input_memory1, { 1.0f, 2.0f, 3.0f, 4.0f });
        set_values(input_memory2, { 5.0f, 6.0f, 7.0f, 8.0f });
        set_values(scale_memory, { 1.0f });

        auto reshape_tensor = cldnn::tensor(8, 1, 1, 1);
        auto input = cldnn::input_layout("input1", input_layout1);
        auto input2 = cldnn::input_layout("input2", input_layout2);
        auto concat = cldnn::concatenation("concat", { input_info("input1"), input_info("input2") }, 0);
        auto reshape = cldnn::reshape("reshape", input_info("concat"), reshape_tensor);
        auto crop1 = cldnn::crop("crop1", input_info("reshape"), { 1, 1, 1, 1 }, { 0, 0, 0, 0 });
        auto crop2 = cldnn::crop("crop2", input_info("reshape"), { 1, 1, 1, 1 }, { 1, 0, 0, 0 });
        auto eltwise1 = cldnn::eltwise("elt1", { input_info("crop1"), input_info("scale_mem") }, eltwise_mode::prod);
        auto eltwise2 = cldnn::eltwise("elt2", { input_info("crop2"), input_info("scale_mem") }, eltwise_mode::prod);

        auto topology = cldnn::topology(
            input, input2,
            concat,
            reshape,
            crop1, crop2,
            eltwise1, eltwise2,
            data_memory
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(false));

        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input1", input_memory1);
        network->set_input_data("input2", input_memory2);
        auto outputs = network->execute();
        ASSERT_EQ(outputs.size(), static_cast<size_t>(2));

        auto out1 = outputs.at("elt1");
        auto out2 = outputs.at("elt2");

        cldnn::mem_lock<float> out1_ptr(out1.get_memory(), get_test_stream());
        cldnn::mem_lock<float> out2_ptr(out2.get_memory(), get_test_stream());
        ASSERT_EQ(out1_ptr[0], 1.0f);
        ASSERT_EQ(out2_ptr[0], 2.0f);
    }

    void test_add_mem_dep(bool is_caching_test) {
        auto& engine = get_test_engine();

        auto input_layout1 = layout(cldnn::data_types::f32, cldnn::format::bfyx, { 1, 2, 2, 2 });

        auto input_memory1 = engine.allocate_memory(input_layout1);
        auto scale_memory = engine.allocate_memory(layout(cldnn::data_types::f32, cldnn::format::bfyx, { 1, 1, 1, 1 }));
        auto data_memory = cldnn::data("scale_mem", scale_memory);

        set_values(input_memory1, { 1.0f, 2.0f, 3.0f, 4.0f,
            5.0f, 6.0f, 7.0f, 8.0f});
        set_values(scale_memory, { 1.0f });

        auto input = cldnn::input_layout("input1", input_layout1);
        auto actv1 = cldnn::activation("input_activ1", input_info("input1"), activation_func::abs);
        auto actv2 = cldnn::activation("input_activ2", input_info("input1"), activation_func::abs);
        auto crop1 = cldnn::crop("crop1", input_info("input_activ1"), { 1, 1, 2, 2 }, { 0, 0, 0, 0 });
        auto crop2 = cldnn::crop("crop2", input_info("input_activ2"), { 1, 1, 2, 2 }, { 0, 1, 0, 0 });
        auto eltwise1 = cldnn::eltwise("elt1", { input_info("crop1"), input_info("scale_mem") }, eltwise_mode::prod);
        auto eltwise2 = cldnn::eltwise("elt2", { input_info("crop2"), input_info("scale_mem") }, eltwise_mode::prod);
        auto actv3 = cldnn::activation("out3", input_info("elt1"), activation_func::abs);
        auto actv4 = cldnn::activation("out4", input_info("elt2"), activation_func::abs);

        auto topology = cldnn::topology(
            input,
            crop1, crop2,
            actv1, actv2,
            eltwise1, eltwise2,
            data_memory,
            actv3, actv4
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        network::ptr network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);
        network->set_input_data("input1", input_memory1);
        auto outputs = network->execute();
        ASSERT_EQ(outputs.size(), static_cast<size_t>(2));

        auto out1 = outputs.at("out3");
        auto out2 = outputs.at("out4");

        cldnn::mem_lock<float> out1_ptr(out1.get_memory(), get_test_stream());
        cldnn::mem_lock<float> out2_ptr(out2.get_memory(), get_test_stream());
        ASSERT_EQ(out1_ptr[0], 1.0f);
        ASSERT_EQ(out1_ptr[1], 2.0f);
        ASSERT_EQ(out1_ptr[2], 3.0f);
        ASSERT_EQ(out1_ptr[3], 4.0f);

        ASSERT_EQ(out2_ptr[0], 5.0f);
        ASSERT_EQ(out2_ptr[1], 6.0f);
        ASSERT_EQ(out2_ptr[2], 7.0f);
        ASSERT_EQ(out2_ptr[3], 8.0f);
    }

    void test_dynamic_mem_reuse() {
        auto& engine = get_test_engine();

        const int32_t input_f = 3, weight_b = 4;

        auto input_dyn_layout = layout{ ov::PartialShape{ ov::Dimension(), input_f }, data_types::f32,format::bfyx };
        auto input_actual_layout1 = layout{ ov::PartialShape{ 2, input_f }, data_types::f32,format::bfyx};
        auto input_actual_layout2 = layout{ ov::PartialShape{ 1, input_f }, data_types::f32,format::bfyx};
        auto input_data1 = engine.allocate_memory(input_actual_layout1);
        auto input_data2 = engine.allocate_memory(input_actual_layout2);
        auto fc_weights_data = engine.allocate_memory({ ov::PartialShape{ weight_b, input_f }, data_types::f32,format::bfyx});

        set_values(input_data1, { -0.5f, 2.0f, 0.5f,
                                   0.5f, -2.0f, -0.5f});
        set_values(input_data2, { 0.5f, -2.0f, -0.5f });
        set_values(fc_weights_data, { 1.5f, 1.0f, 0.5f,
                                -1.0f, 0.0f, 0.5f,
                                0.5f, -0.5f, -2.0f,
                                -0.5f, 1.0f, 1.5f });

        cldnn::topology topology{
            input_layout("input", input_dyn_layout),
            activation("relu1", input_info("input"), activation_func::relu),
            eltwise("elt1", { input_info("input"), input_info("relu1") }, eltwise_mode::prod),
            activation("relu2", input_info("elt1"), activation_func::sqrt),
            eltwise("elt2", { input_info("elt1"), input_info("relu2") }, eltwise_mode::prod),
            data("fc_weights", fc_weights_data),
            fully_connected("fc", input_info("elt2"), "fc_weights")
        };

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network network(engine, topology, config);

        {
            network.set_input_data("input", input_data1);

            auto outputs = network.execute();

            ASSERT_EQ(std::static_pointer_cast<fully_connected_inst>(network.get_primitive("relu1"))->output_memory_ptr()->buffer_ptr(),
                      std::static_pointer_cast<fully_connected_inst>(network.get_primitive("relu2"))->output_memory_ptr()->buffer_ptr());
        }

        {
            network.set_input_data("input", input_data2);

            auto outputs = network.execute();

            ASSERT_EQ(std::static_pointer_cast<fully_connected_inst>(network.get_primitive("relu1"))->output_memory_ptr()->buffer_ptr(),
                      std::static_pointer_cast<fully_connected_inst>(network.get_primitive("relu2"))->output_memory_ptr()->buffer_ptr());
        }
    }

    void test_dynamic_mem_reuse_for_null_sel_impl() {
        auto& engine = get_test_engine();

        const int32_t input_f = 3;

        auto input_static_layout = layout{ ov::PartialShape{ 2, input_f, 1, 2 }, data_types::f32, format::bfyx };
        auto input_dyn_layout = layout{ ov::PartialShape{ 2, input_f, ov::Dimension(), 2 }, data_types::f32, format::bfyx };
        auto input_data1 = engine.allocate_memory(input_static_layout);
        auto fc_weights_data = engine.allocate_memory({ ov::PartialShape{ 2, input_f, 1, 1 }, data_types::f32, format::bfyx});

        set_values(input_data1, { 0.5f, -2.0f, -0.5f, -0.5f, 2.0f, 0.5f,
                                -0.5f, 2.0f, 0.5f, -0.5f, 2.0f, 0.5f });
        set_values(fc_weights_data, { 1.5f, 1.0f, 0.5f,
                                -1.0f, 0.0f, 0.5f});

        GridSampleOp::Attributes attributes(false, GridSampleOp::InterpolationMode::NEAREST, GridSampleOp::PaddingMode::ZEROS);

        cldnn::topology topology{
            input_layout("input", input_static_layout),
            input_layout("input_dyn", input_dyn_layout),
            activation("relu1", input_info("input"), activation_func::relu),
            eltwise("elt1", { input_info("input"), input_info("relu1") }, eltwise_mode::prod),
            activation("relu2", input_info("elt1"), activation_func::sqrt),
            // The 'grid_sample' layer should be dynamic, not 'shape agnostic kernel' and user of 'elt1'. This is a key condition of this test.
            grid_sample("grid_sample", { input_info("elt1"), input_info("input_dyn") }, attributes),
            data("fc_weights", fc_weights_data),
            fully_connected("fc", input_info("grid_sample"), "fc_weights", "", 4, 4)
        };

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network network(engine, topology, config);

        {
            network.set_input_data("input", input_data1);
            network.set_input_data("input_dyn", input_data1);

            auto outputs = network.execute();

            // Should be false for memory-reuse
            ASSERT_NE(std::static_pointer_cast<fully_connected_inst>(network.get_primitive("relu1"))->output_memory_ptr()->buffer_ptr(),
                      std::static_pointer_cast<fully_connected_inst>(network.get_primitive("relu2"))->output_memory_ptr()->buffer_ptr());
        }
    }

#ifdef ENABLE_ONEDNN_FOR_GPU
    void test_static_reuse_unaligned_feature() {
        auto& engine = get_test_engine();
        if (!engine.get_device_info().supports_immad)
            return;

        const int32_t x = 64;
        const int32_t y = 64;
        const int32_t f_can = 97;
        const int32_t f_req = 88;

        auto l_in = layout{ ov::PartialShape{1, f_can, y, x}, data_types::f16, format::bfyx };
        auto l_can_blk = layout{ ov::PartialShape{1, f_can, y, x}, data_types::f16, format::b_fs_yx_fsv16 };
        auto l_can_pln = layout{ ov::PartialShape{1, f_can, y, x}, data_types::f16, format::bfyx };
        auto l_req_blk = layout{ ov::PartialShape{1, f_req, y, x}, data_types::f16, format::b_fs_yx_fsv16 };
        auto m_in = engine.allocate_memory(l_in);

        topology topology(
            input_layout("input", l_in),
            reorder("can_a", input_info("input"), l_can_blk),
            reorder("can_b", input_info("input"), l_can_blk),
            eltwise("reuse_can", { input_info("can_a"), input_info("can_b") }, eltwise_mode::sum),
            reorder("can_planar", input_info("reuse_can"), l_can_pln),
            activation("can_consume", input_info("can_planar"), activation_func::relu),
            crop("req_crop", input_info("can_consume"),{ 1, f_req, x, y }, { 0, 0, 0, 0 }),
            reorder("req_a", input_info("req_crop"), l_req_blk),
            reorder("req_b", input_info("req_crop"), l_req_blk),
            eltwise("reuse_req", { input_info("req_a"), input_info("req_b") }, eltwise_mode::sum),
            activation("req_sink", input_info("reuse_req"), activation_func::relu)
        );

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));

        network network(engine, topology, config);
        network.set_input_data("input", m_in);
        network.execute();

        auto m_can = network.get_primitive("reuse_can")->output_memory_ptr();
        auto m_req = network.get_primitive("reuse_req")->output_memory_ptr();

        ASSERT_NE(m_can, nullptr);
        ASSERT_NE(m_req, nullptr);
        ASSERT_NE(m_can->buffer_ptr(), nullptr);
        ASSERT_NE(m_req->buffer_ptr(), nullptr);

        EXPECT_NE(m_can->buffer_ptr(), m_req->buffer_ptr());
    }
#endif // ENABLE_ONEDNN_FOR_GPU

};

TEST_F(memory_pool, basic_non_padded_relu_pipe) {
    this->test_basic_non_padded_relu_pipe(false);
}

TEST_F(memory_pool, basic_non_padded_relu_and_pooling_pipe) {
    this->test_basic_non_padded_relu_and_pooling_pipe(false);
}

TEST_F(memory_pool, multi_outputs_network) {
    this->test_multi_outputs_network(false);
}

TEST_F(memory_pool, oooq) {
    this->test_oooq(false);
}

TEST_F(memory_pool, DISABLED_shared_mem_pool_same_topology_twice) {
    this->test_shared_mem_pool_same_topology_twice();
}

TEST_F(memory_pool, DISABLED_shared_mem_pool_same_topology_twice_weights) {
    this->test_shared_mem_pool_same_topology_twice_weights();
}

TEST_F(memory_pool, shared_mem_pool_diff_batches) {
    this->test_shared_mem_pool_diff_batches(false);
}

TEST_F(memory_pool, rebind_external_memory_multiple_times) {
    this->test_rebind_external_memory_multiple_times(false);
}

TEST_F(memory_pool, aliasing_through_chain_of_optimized_ops) {
    this->test_aliasing_through_chain_of_optimized_ops(false);
}

TEST_F(memory_pool, shared_dep_two_output) {
    this->test_shared_dep_two_output(false);
}

TEST_F(memory_pool, non_opt_intermidate_opt_after) {
    this->test_non_opt_intermidate_opt_after(false);
}

TEST_F(memory_pool, add_mem_dep_test) {
    this->test_add_mem_dep(false);
}

TEST_F(memory_pool, dynamic_mem_reuse) {
    this->test_dynamic_mem_reuse();
}

TEST_F(memory_pool, dynamic_mem_reuse_for_null_sel_impl) {
    this->test_dynamic_mem_reuse_for_null_sel_impl();
}

TEST_F(memory_pool, dynamic_reuse_respects_utilization_boundary_and_restrictions) {
    auto& engine = get_test_engine();
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::mem_pool_util_threshold(0.5f));
    cldnn::memory_pool pool(engine, config);
    const auto alloc_type = engine.get_preferred_memory_allocation_type();
    const layout large_layout({1, 1, 1, 256}, data_types::i32, format::bfyx);
    const layout eligible({1, 1, 1, 192}, data_types::i32, format::bfyx);
    const layout boundary({1, 1, 1, 128}, data_types::i32, format::bfyx);

    memory_restricter<uint32_t> none;
    auto a = pool.get_memory(large_layout, "a", 11, 0, none, alloc_type);
    memory_restricter<uint32_t> restricted;
    restricted.insert(11);
    auto b = pool.get_memory(large_layout, "b", 12, 0, restricted, alloc_type);
    ASSERT_FALSE(engine.is_the_same_buffer(*a, *b));

    auto reused = pool.get_memory(eligible, "reused", 13, 0, restricted, alloc_type, true, false, true);
    EXPECT_TRUE(engine.is_the_same_buffer(*b, *reused));
    auto too_small = pool.get_memory(boundary, "boundary", 14, 0, none, alloc_type, true, false, true);
    EXPECT_FALSE(engine.is_the_same_buffer(*a, *too_small));
    EXPECT_FALSE(engine.is_the_same_buffer(*b, *too_small));
}

TEST_F(memory_pool, dynamic_reuse_edge_thresholds_and_static_reuse) {
    auto& engine = get_test_engine();
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::mem_pool_util_threshold(0.0f));
    cldnn::memory_pool pool(engine, config);
    const auto alloc_type = engine.get_preferred_memory_allocation_type();
    const layout large_layout({1, 1, 1, 256}, data_types::i32, format::bfyx);
    const layout small_layout({1, 1, 1, 16}, data_types::i32, format::bfyx);
    memory_restricter<uint32_t> none;
    auto a = pool.get_memory(large_layout, "a", 11, 0, none, alloc_type);
    auto dynamic = pool.get_memory(small_layout, "dynamic", 12, 0, none, alloc_type, true, false, true);
    EXPECT_TRUE(engine.is_the_same_buffer(*a, *dynamic));

    auto static_config = get_test_default_config(engine);
    static_config.set_property(ov::intel_gpu::mem_pool_util_threshold(1.0f));
    cldnn::memory_pool static_pool(engine, static_config);
    auto b = static_pool.get_memory(large_layout, "b", 21, 0, none, alloc_type);
    auto reused = static_pool.get_memory(small_layout, "static", 22, 0, none, alloc_type, true, false, false);
    EXPECT_TRUE(engine.is_the_same_buffer(*b, *reused));

    auto unordered_config = get_test_default_config(engine);
    unordered_config.set_property(ov::intel_gpu::mem_pool_util_threshold(std::numeric_limits<float>::quiet_NaN()));
    cldnn::memory_pool unordered_pool(engine, unordered_config);
    auto c = unordered_pool.get_memory(large_layout, "c", 31, 0, none, alloc_type);
    auto not_reused = unordered_pool.get_memory(small_layout, "unordered", 32, 0, none, alloc_type, true, false, true);
    EXPECT_FALSE(engine.is_the_same_buffer(*c, *not_reused));
}

TEST_F(memory_pool, release_reinterpreted_buffers_preserves_other_users) {
    auto& engine = get_test_engine();
    for (auto type : {allocation_type::cl_mem, allocation_type::usm_host, allocation_type::usm_device, allocation_type::usm_shared}) {
        if (!engine.supports_allocation(type))
            continue;
        SCOPED_TRACE(::testing::Message() << type);
        auto config = get_test_default_config(engine);
        cldnn::memory_pool pool(engine, config);
        const layout large_layout({1, 1, 1, 64}, data_types::i32, format::bfyx);
        const layout small_layout({1, 1, 1, 16}, data_types::i32, format::bfyx);
        memory_restricter<uint32_t> none;
        auto a = pool.get_memory(large_layout, "a", 11, 0, none, type);
        auto view = pool.get_memory(small_layout, "view", 12, 0, none, type);
        ASSERT_TRUE(engine.is_the_same_buffer(*a, *view));
        pool.release_memory(view.get(), 12, "view", 0);
        EXPECT_EQ(pool.get_non_padded_pool_size(), 1);

        memory_restricter<uint32_t> restricted;
        restricted.insert(11);
        auto b = pool.get_memory(large_layout, "b", 13, 0, restricted, type);
        ASSERT_FALSE(engine.is_the_same_buffer(*a, *b));
        pool.release_memory(a.get(), 11, "a", 0);
        EXPECT_EQ(pool.get_non_padded_pool_size(), 1);
        auto reused = pool.get_memory(large_layout, "reused", 14, 0, none, type);
        EXPECT_TRUE(engine.is_the_same_buffer(*b, *reused));
        pool.release_memory(b.get(), 13, "b", 0);
        EXPECT_EQ(pool.get_non_padded_pool_size(), 1);
        pool.release_memory(reused.get(), 14, "reused", 0);
        EXPECT_EQ(pool.get_non_padded_pool_size(), 0);
    }
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST_F(memory_pool, test_static_reuse_unaligned_feature) {
    this->test_static_reuse_unaligned_feature();
}
#endif

#ifdef RUN_ALL_MODEL_CACHING_TESTS
TEST_F(memory_pool, basic_non_padded_relu_pipe_cached) {
    this->test_basic_non_padded_relu_pipe(true);
}

TEST_F(memory_pool, basic_non_padded_relu_and_pooling_pipe_cached) {
    this->test_basic_non_padded_relu_and_pooling_pipe(true);
}

TEST_F(memory_pool, multi_outputs_network_cached) {
    this->test_multi_outputs_network(true);
}

TEST_F(memory_pool, oooq_cached) {
    this->test_oooq(true);
}

TEST_F(memory_pool, shared_mem_pool_diff_batches_cached) {
    this->test_shared_mem_pool_diff_batches(true);
}

TEST_F(memory_pool, rebind_external_memory_multiple_times_cached) {
    this->test_rebind_external_memory_multiple_times(true);
}

TEST_F(memory_pool, aliasing_through_chain_of_optimized_ops_cached) {
    this->test_aliasing_through_chain_of_optimized_ops(true);
}

TEST_F(memory_pool, shared_dep_two_output_cached) {
    this->test_shared_dep_two_output(true);
}

TEST_F(memory_pool, non_opt_intermidate_opt_after_cached) {
    this->test_non_opt_intermidate_opt_after(true);
}
#endif

TEST_F(memory_pool, add_mem_dep_test_cached) {
    this->test_add_mem_dep(true);
}

TEST_F(memory_pool, shared_pool_reuses_buffers_across_networks_and_isolates_groups) {
    auto& engine = get_test_engine();
    const layout in_layout(data_types::f32, format::bfyx, {1, 8, 16, 16});

    auto make_topo = [&]() {
        // Interleave pooling so primitive fusing cannot collapse intermediate nodes away.
        return topology(input_layout("in", in_layout),
                        activation("act1", input_info("in"), activation_func::linear, {2.0f, 1.0f}),
                        pooling("pool1", input_info("act1"), pooling_mode::max, {1, 1}, {1, 1}),
                        activation("act2", input_info("pool1"), activation_func::linear, {0.5f, 3.0f}),
                        pooling("pool2", input_info("act2"), pooling_mode::max, {1, 1}, {1, 1}),
                        activation("out", input_info("pool2"), activation_func::relu));
    };

    auto cfg_group_a = get_test_default_config(engine);
    cfg_group_a.set_property(ov::intel_gpu::optimize_data(true));
    cfg_group_a.set_property(ov::intel_gpu::memory_pool_group("test_shared_group_a"));

    auto cfg_group_b = get_test_default_config(engine);
    cfg_group_b.set_property(ov::intel_gpu::optimize_data(true));
    cfg_group_b.set_property(ov::intel_gpu::memory_pool_group("test_shared_group_b"));

    auto cfg_unshared = get_test_default_config(engine);
    cfg_unshared.set_property(ov::intel_gpu::optimize_data(true));

    network net_a1(engine, make_topo(), cfg_group_a);
    const size_t pool_records_after_first = net_a1.get_memory_pool().get_non_padded_pool_size();
    ASSERT_GT(pool_records_after_first, 0U);
    ASSERT_TRUE(net_a1.get_memory_pool().is_shared());

    network net_a2(engine, make_topo(), cfg_group_a);
    EXPECT_EQ(&net_a1.get_memory_pool(), &net_a2.get_memory_pool());
    EXPECT_EQ(net_a2.get_memory_pool().get_non_padded_pool_size(), pool_records_after_first);

    // Intermediate buffers of net_a2 must reuse the exact underlying buffers allocated for net_a1.
    bool reused_any_intermediate = false;
    for (const auto* id : {"act1", "pool1", "pool2"}) {
        auto m1 = net_a1.get_primitive(id)->output_memory_ptr(0);
        for (const auto* id2 : {"act1", "pool1", "pool2"}) {
            auto m2 = net_a2.get_primitive(id2)->output_memory_ptr(0);
            if (m1 && m2 && engine.is_the_same_buffer(*m1, *m2)) {
                reused_any_intermediate = true;
            }
        }
    }
    EXPECT_TRUE(reused_any_intermediate);

    // Different group and unshared networks must get separate pools.
    network net_b(engine, make_topo(), cfg_group_b);
    network net_unshared(engine, make_topo(), cfg_unshared);
    EXPECT_TRUE(net_b.get_memory_pool().is_shared());
    EXPECT_NE(&net_a1.get_memory_pool(), &net_b.get_memory_pool());
    EXPECT_FALSE(net_unshared.get_memory_pool().is_shared());
    EXPECT_NE(&net_a1.get_memory_pool(), &net_unshared.get_memory_pool());
}

TEST_F(memory_pool, shared_pool_preserves_outputs_and_output_aliases_across_interleaved_runs) {
    auto& engine = get_test_engine();
    const layout in_layout(data_types::f32, format::bfyx, {1, 4, 8, 8});
    const size_t elem_count = in_layout.count();

    // Final reshape is optimized out, so act3 aliases the network output and must NOT be shared.
    auto make_topo = [&](float a1, float b1, float a2, float b2) {
        return topology(input_layout("in", in_layout),
                        activation("act1", input_info("in"), activation_func::linear, {a1, b1}),
                        activation("act2", input_info("act1"), activation_func::linear, {a2, b2}),
                        activation("act3", input_info("act2"), activation_func::linear, {1.0f, 0.25f}),
                        reshape("out", input_info("act3"), tensor(1, 4, 8, 8)));
    };

    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::memory_pool_group("test_shared_group_output_alias"));

    network net_a(engine, make_topo(2.0f, 1.0f, 3.0f, -0.5f), cfg);
    network net_b(engine, make_topo(-1.5f, 4.0f, 2.0f, 1.0f), cfg);
    ASSERT_EQ(&net_a.get_memory_pool(), &net_b.get_memory_pool());

    auto in_a = engine.allocate_memory(in_layout);
    auto in_b = engine.allocate_memory(in_layout);
    std::vector<float> vals_a(elem_count), vals_b(elem_count);
    for (size_t i = 0; i < elem_count; ++i) {
        vals_a[i] = static_cast<float>(i % 17) * 0.25f;
        vals_b[i] = -static_cast<float>(i % 13) * 0.5f + 2.0f;
    }
    set_values(in_a, vals_a);
    set_values(in_b, vals_b);

    net_a.set_input_data("in", in_a);
    auto outputs_a = net_a.execute();

    // Run net_b BEFORE reading net_a's output to verify net_b does not overwrite net_a's output buffer.
    net_b.set_input_data("in", in_b);
    auto outputs_b = net_b.execute();

    auto out_mem_a = outputs_a.at("out").get_memory();
    auto out_mem_b = outputs_b.at("out").get_memory();
    EXPECT_FALSE(engine.is_the_same_buffer(*out_mem_a, *out_mem_b));

    cldnn::mem_lock<float> lock_a(out_mem_a, get_test_stream());
    cldnn::mem_lock<float> lock_b(out_mem_b, get_test_stream());
    for (size_t i = 0; i < elem_count; ++i) {
        const float expected_a = (vals_a[i] * 2.0f + 1.0f) * 3.0f - 0.5f + 0.25f;
        const float expected_b = (vals_b[i] * -1.5f + 4.0f) * 2.0f + 1.0f + 0.25f;
        EXPECT_NEAR(lock_a[i], expected_a, 1e-4f) << "net_a mismatch at " << i;
        EXPECT_NEAR(lock_b[i], expected_b, 1e-4f) << "net_b mismatch at " << i;
    }
}

TEST_F(memory_pool, shared_pool_dynamic_networks_reuse_and_accuracy) {
    auto& engine = get_test_engine();
    const layout dyn_layout(ov::PartialShape{1, 16, -1, -1}, data_types::f32, format::bfyx);

    auto make_topo = [&](float scale, float bias) {
        return topology(input_layout("in", dyn_layout),
                        activation("act1", input_info("in"), activation_func::linear, {scale, bias}),
                        activation("act2", input_info("act1"), activation_func::linear, {0.5f, 1.0f}),
                        activation("act3", input_info("act2"), activation_func::linear, {2.0f, -0.5f}),
                        activation("out", input_info("act3"), activation_func::linear, {1.0f, 0.0f}));
    };

    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::memory_pool_group("test_shared_group_dynamic"));

    network net_a(engine, make_topo(2.0f, 0.5f), cfg);
    network net_b(engine, make_topo(-3.0f, 2.0f), cfg);
    ASSERT_EQ(&net_a.get_memory_pool(), &net_b.get_memory_pool());

    for (const int spatial : {8, 16, 12}) {
        const layout cur_layout(ov::PartialShape{1, 16, spatial, spatial}, data_types::f32, format::bfyx);
        const size_t n = cur_layout.count();
        auto in_a = engine.allocate_memory(cur_layout);
        auto in_b = engine.allocate_memory(cur_layout);
        std::vector<float> va(n), vb(n);
        for (size_t i = 0; i < n; ++i) {
            va[i] = static_cast<float>(i % 19) * 0.1f;
            vb[i] = static_cast<float>(i % 11) * 0.2f - 1.0f;
        }
        set_values(in_a, va);
        set_values(in_b, vb);

        net_a.set_input_data("in", in_a);
        auto out_a = net_a.execute().at("out").get_memory();
        const size_t pool_after_a = net_a.get_memory_pool().get_non_padded_pool_size();
        ASSERT_GT(pool_after_a, 0U);

        net_b.set_input_data("in", in_b);
        auto out_b = net_b.execute().at("out").get_memory();
        // When shape grows, net_b releases its old smaller buffer (reclaiming it) and reuses net_a's new buffer.
        EXPECT_LE(net_b.get_memory_pool().get_non_padded_pool_size(), pool_after_a);
        EXPECT_EQ(net_b.get_memory_pool().get_non_padded_pool_size(), 1U);
        auto mem_a = net_a.get_primitive("act1")->output_memory_ptr(0);
        auto mem_b = net_b.get_primitive("act1")->output_memory_ptr(0);
        ASSERT_TRUE(mem_a && mem_b);
        EXPECT_TRUE(engine.is_the_same_buffer(*mem_a, *mem_b));

        cldnn::mem_lock<float> la(out_a, get_test_stream());
        cldnn::mem_lock<float> lb(out_b, get_test_stream());
        for (size_t i = 0; i < n; ++i) {
            const float exp_a = ((va[i] * 2.0f + 0.5f) * 0.5f + 1.0f) * 2.0f - 0.5f;
            const float exp_b = ((vb[i] * -3.0f + 2.0f) * 0.5f + 1.0f) * 2.0f - 0.5f;
            EXPECT_NEAR(la[i], exp_a, 1e-4f);
            EXPECT_NEAR(lb[i], exp_b, 1e-4f);
        }
    }
}

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST_F(memory_pool, shared_pool_static_unaligned_blocked_reset_on_network_switch) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Requires systolic array (oneDNN blocked convolution)";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    const ov::PartialShape in_pshape{1, 9, 16, 16};
    const ov::PartialShape wei_pshape{16, 9, 3, 3};
    const layout in_layout(in_pshape, data_types::f16, format::bfyx);
    const layout wei_layout(wei_pshape, data_types::f16, format::bfyx);

    auto in_data = rg.generate_random_1d<ov::float16>(ov::shape_size(in_pshape.get_shape()), -1, 1);
    auto wei_data = rg.generate_random_1d<ov::float16>(wei_layout.count(), -1, 1);
    auto in_mem = engine.allocate_memory(in_layout);
    auto wei_mem = engine.allocate_memory(wei_layout);
    set_values(in_mem, in_data);
    set_values(wei_mem, wei_data);

    topology conv_topo(input_layout("in1", in_layout),
                       input_layout("in2", in_layout),
                       data("weights", wei_mem),
                       eltwise("elt", {input_info("in1"), input_info("in2")}, eltwise_mode::sum),
                       reorder("blocked", input_info("elt"), format::b_fs_yx_fsv16, data_types::f16),
                       convolution("conv",
                                   input_info("blocked"),
                                   "weights",
                                   "",
                                   1,
                                   ov::Strides{1, 1},
                                   ov::Strides{1, 1},
                                   ov::CoordinateDiff{0, 0},
                                   ov::CoordinateDiff{0, 0},
                                   false),
                       reorder("out", input_info("conv"), format::bfyx, data_types::f32));

    auto conv_cfg = get_test_default_config(engine);
    ov::intel_gpu::ImplementationDesc conv_impl{format::b_fs_yx_fsv16, "", impl_types::onednn};
    conv_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"conv", conv_impl}}));
    conv_cfg.set_property(ov::intel_gpu::optimize_data(true));
    conv_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    conv_cfg.set_property(ov::intel_gpu::memory_pool_group("test_shared_group_static_reset"));

    // Filler network uses the same byte size as the blocked 16-channel f16 buffer (1*16*16*16*2 = 8192 B)
    // and fills every element with a large non-zero value to dirty the padded channel tail (channels 9..15).
    const layout filler_layout(ov::PartialShape{1, 16, 16, 16}, data_types::f16, format::bfyx);
    auto filler_in = engine.allocate_memory(filler_layout);
    set_values(filler_in, std::vector<ov::float16>(filler_layout.count(), ov::float16(50.0f)));
    topology filler_topo(input_layout("in", filler_layout),
                         activation("dirty1", input_info("in"), activation_func::linear, {1.0f, 10.0f}),
                         activation("dirty2", input_info("dirty1"), activation_func::linear, {1.0f, 10.0f}),
                         activation("out", input_info("dirty2"), activation_func::linear, {1.0f, 0.0f}));

    auto filler_cfg = get_test_default_config(engine);
    filler_cfg.set_property(ov::intel_gpu::optimize_data(true));
    filler_cfg.set_property(ov::intel_gpu::memory_pool_group("test_shared_group_static_reset"));

    network conv_net(engine, conv_topo, conv_cfg);
    network filler_net(engine, filler_topo, filler_cfg);
    ASSERT_EQ(&conv_net.get_memory_pool(), &filler_net.get_memory_pool());

    conv_net.set_input_data("in1", in_mem);
    conv_net.set_input_data("in2", in_mem);
    auto ref_mem = conv_net.execute().at("out").get_memory();
    std::vector<float> ref_vals;
    {
        cldnn::mem_lock<float> ref_lock(ref_mem, conv_net.get_stream());
        ref_vals.assign(ref_lock.begin(), ref_lock.end());
    }

    // Dirty the shared pool with filler_net, then re-run conv_net.
    filler_net.set_input_data("in", filler_in);
    filler_net.execute();

    conv_net.set_input_data("in1", in_mem);
    conv_net.set_input_data("in2", in_mem);
    auto after_mem = conv_net.execute().at("out").get_memory();
    cldnn::mem_lock<float> after_lock(after_mem, conv_net.get_stream());
    ASSERT_EQ(after_lock.size(), ref_vals.size());
    for (size_t i = 0; i < ref_vals.size(); ++i) {
        EXPECT_NEAR(after_lock[i], ref_vals[i], 1e-3f) << "mismatch after shared-pool switch at " << i;
    }
}
#endif

TEST_F(memory_pool, shared_pool_concurrent_multithreaded_execution_serializes_safely) {
    auto& engine = get_test_engine();
    const layout dyn_layout(ov::PartialShape{1, 16, -1, -1}, data_types::f32, format::bfyx);
    const layout run_layout(ov::PartialShape{1, 16, 16, 16}, data_types::f32, format::bfyx);
    const size_t n = run_layout.count();

    auto make_topo = [&](float scale, float bias) {
        return topology(input_layout("in", dyn_layout),
                        activation("act1", input_info("in"), activation_func::linear, {scale, bias}),
                        activation("act2", input_info("act1"), activation_func::linear, {1.5f, -0.5f}),
                        activation("act3", input_info("act2"), activation_func::linear, {0.5f, 2.0f}),
                        activation("out", input_info("act3"), activation_func::linear, {1.0f, 0.0f}));
    };

    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cfg.set_property(ov::intel_gpu::memory_pool_group("test_shared_group_concurrent"));

    network net_a(engine, make_topo(2.0f, 1.0f), cfg);
    network net_b(engine, make_topo(-2.0f, 3.0f), cfg);
    ASSERT_EQ(&net_a.get_memory_pool(), &net_b.get_memory_pool());

    auto in_a = engine.allocate_memory(run_layout);
    auto in_b = engine.allocate_memory(run_layout);
    std::vector<float> va(n), vb(n);
    for (size_t i = 0; i < n; ++i) {
        va[i] = static_cast<float>(i % 23) * 0.125f;
        vb[i] = static_cast<float>(i % 17) * 0.25f - 2.0f;
    }
    set_values(in_a, va);
    set_values(in_b, vb);

    std::atomic<bool> failed{false};
    constexpr int kIters = 15;
    auto worker = [&](network& net, const memory::ptr& input, const std::vector<float>& vals, float scale, float bias) {
        try {
            for (int iter = 0; iter < kIters; ++iter) {
                net.set_input_data("in", input);
                auto out = net.execute().at("out").get_memory();
                cldnn::mem_lock<float> lock(out, net.get_stream());
                for (size_t i = 0; i < n; ++i) {
                    const float expected = ((vals[i] * scale + bias) * 1.5f - 0.5f) * 0.5f + 2.0f;
                    if (std::fabs(lock[i] - expected) > 1e-3f) {
                        failed.store(true);
                        return;
                    }
                }
            }
        } catch (...) {
            failed.store(true);
        }
    };

    std::thread t1(worker, std::ref(net_a), std::cref(in_a), std::cref(va), 2.0f, 1.0f);
    std::thread t2(worker, std::ref(net_b), std::cref(in_b), std::cref(vb), -2.0f, 3.0f);
    t1.join();
    t2.join();
    EXPECT_FALSE(failed.load());
}

TEST_F(memory_pool, shared_pool_lifecycle_releases_unused_buffers_on_network_destruction) {
    auto& engine = get_test_engine();
    const layout large_layout(data_types::f32, format::bfyx, {1, 32, 32, 32});
    const layout small_layout(data_types::f32, format::bfyx, {1, 4, 4, 4});

    auto make_topo = [](const layout& l) {
        return topology(input_layout("in", l),
                        activation("act1", input_info("in"), activation_func::linear, {2.0f, 1.0f}),
                        activation("act2", input_info("act1"), activation_func::linear, {0.5f, 0.5f}),
                        activation("out", input_info("act2"), activation_func::linear, {1.0f, 0.0f}));
    };

    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::memory_pool_group("test_shared_group_lifecycle"));

    const cldnn::memory_pool* first_pool_addr = nullptr;
    {
        auto net_small = std::make_unique<network>(engine, make_topo(small_layout), cfg);
        first_pool_addr = &net_small->get_memory_pool();
        const size_t small_records = net_small->get_memory_pool().get_non_padded_pool_size();

        {
            auto net_large = std::make_unique<network>(engine, make_topo(large_layout), cfg);
            EXPECT_EQ(&net_large->get_memory_pool(), first_pool_addr);
            EXPECT_GT(net_large->get_memory_pool().get_non_padded_pool_size(), small_records);
        }

        // Destroying net_large must release its exclusive large buffers while keeping net_small functional.
        EXPECT_EQ(net_small->get_memory_pool().get_non_padded_pool_size(), small_records);
        auto in_small = engine.allocate_memory(small_layout);
        set_values(in_small, std::vector<float>(small_layout.count(), 3.0f));
        net_small->set_input_data("in", in_small);
        auto out_small = net_small->execute().at("out").get_memory();
        cldnn::mem_lock<float> lock(out_small, net_small->get_stream());
        for (size_t i = 0; i < small_layout.count(); ++i) {
            EXPECT_NEAR(lock[i], 4.0f, 1e-4f);
        }
    }

    // After all networks in the group are destroyed, the weak_ptr expires and a new network gets a fresh pool.
    network net_fresh(engine, make_topo(small_layout), cfg);
    EXPECT_TRUE(net_fresh.get_memory_pool().is_shared());
    EXPECT_GT(net_fresh.get_memory_pool().get_non_padded_pool_size(), 0U);
}

TEST_F(memory_pool, shared_pool_ignored_for_multi_stream) {
    auto& engine = get_test_engine();
    const layout in_layout(data_types::f32, format::bfyx, {1, 4, 8, 8});
    topology topo(input_layout("in", in_layout),
                  activation("act1", input_info("in"), activation_func::relu),
                  activation("out", input_info("act1"), activation_func::relu));

    auto cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::optimize_data(true));
    cfg.set_property(ov::intel_gpu::memory_pool_group("test_shared_group_multistream"));
    cfg.set_property(ov::num_streams(2));

    network net(engine, topo, cfg);
    EXPECT_FALSE(net.get_memory_pool().is_shared());
}
}
