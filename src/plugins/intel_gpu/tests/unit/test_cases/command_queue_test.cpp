// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include <intel_gpu/primitives/arg_max_min.hpp>
#include <intel_gpu/primitives/input_layout.hpp>

#if defined(OV_GPU_WITH_OCL_RT)
#    include "runtime/ocl/ocl_engine.hpp"
#    include "runtime/ocl/ocl_stream.hpp"
#endif
#include "test_utils/test_utils.h"

using namespace cldnn;
using namespace ::tests;
using namespace std;

namespace {
#if defined(OV_GPU_WITH_OCL_RT)
cl_command_queue_properties get_queue_properties(cl_command_queue queue) {
    cl_command_queue_properties properties = 0;
    EXPECT_EQ(clGetCommandQueueInfo(queue, CL_QUEUE_PROPERTIES, sizeof(properties), &properties, nullptr), CL_SUCCESS);
    return properties;
}

void expect_stream_matches_queue(const stream& stream, cl_command_queue queue) {
    const auto properties = get_queue_properties(queue);
    const auto queue_type = (properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) ? QueueTypes::out_of_order : QueueTypes::in_order;
    EXPECT_EQ(stream.get_queue_type(), queue_type);
    const auto expected_sync_method = queue_type == QueueTypes::out_of_order ? SyncMethods::barriers : SyncMethods::none;
    EXPECT_EQ(stream.get_sync_method(), expected_sync_method);
}
#endif  // OV_GPU_WITH_OCL_RT

// Run some topology too see if command queue does work correctly
// Coppied from arg_max_gpu.base test.
void exexute_network(cldnn::engine& engine, const ExecutionConfig& cfg, bool is_caching_test=false) {
    //  Input  : 2x4x2x2
    static const int32_t x_size = 2, y_size = 2, feature_num = 4, batch_num = 2;
    const int top_k = 2;
    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ batch_num, feature_num, x_size, y_size } });
    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(arg_max_min("arg_max", { input_info("input") }, ov::op::TopKMode::MIN, top_k, 0));

    std::vector<float> input_vec = {
        //y0x0 y0x1 y1x0 y1x1
        /*b0f0*/0.1f, -0.1f, 0.9f,  1.5f,
        /*b0f1*/0.2f, 0.2f,  -10.f, 5.2f,
        /*b0f2*/0.2f, 0.2f,  -10.f, 5.2f,
        /*b0f3*/0.2f, 0.2f,  -10.f, 4.2f,

        /*b1f0*/3.f,  0.5f,  7.f,   10.f,
        /*b1f1*/4.f,  0.5f,  8.f,   8.2f,
        /*b1f2*/0.2f, 0.2f,  -10.f, 5.2f,
        /*b1f3*/4.f,  0.5f,  8.f,   8.2f
    };
    auto stream = engine.create_stream(cfg);
    {
        cldnn::mem_lock<float, mem_lock_type::write> input_ptr(input, *stream);
        auto it = input_ptr.begin();
        for (auto value : input_vec)
            *it++ = value;
    }

    cldnn::network::ptr network = get_network(engine, topology, cfg, stream, is_caching_test);

    network->set_input_data("input", input);
    auto outputs = network->execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "arg_max");
    const int out_size = y_size * feature_num * x_size * top_k;
    auto output = outputs.at("arg_max").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, *stream);
    float out_buffer[out_size];
    for (uint32_t i = 0; i < out_size; i++) {
        out_buffer[i] = get_value<float>(output_ptr.data(), i);
    }
    for (int i = 0; i < out_size; i++) {
        ASSERT_EQ(out_buffer[i], i < (out_size / 2) ? 0 : 1);
    }
}
}  // namespace

#if defined(OV_GPU_WITH_OCL_RT)
TEST(command_queue_test, created_stream_matches_queue_properties) {
    auto engine = engine::create(engine_types::ocl, runtime_types::ocl);
    ExecutionConfig cfg({ov::intel_gpu::queue_type(QueueTypes::out_of_order)});
    auto stream = engine->create_stream(cfg);
    auto& ocl_engine = dynamic_cast<const ocl::ocl_engine&>(*engine);
    auto& ocl_stream = dynamic_cast<const ocl::ocl_stream&>(*stream);

    const auto queue_properties = get_queue_properties(ocl_stream.get_cl_queue().get());
    const auto device_properties = ocl_engine.get_cl_device().getInfo<CL_DEVICE_QUEUE_PROPERTIES>();
    const bool supports_out_of_order = device_properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE;
    EXPECT_EQ((queue_properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) != 0, supports_out_of_order);
    expect_stream_matches_queue(*stream, ocl_stream.get_cl_queue().get());
}

TEST(command_queue_test, caller_owned_stream_matches_queue_properties) {
    auto engine = engine::create(engine_types::ocl, runtime_types::ocl);
    auto& ocl_engine = dynamic_cast<const ocl::ocl_engine&>(*engine);
    const auto device_properties = ocl_engine.get_cl_device().getInfo<CL_DEVICE_QUEUE_PROPERTIES>();
    const bool supports_out_of_order = device_properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE;

    cl_int error = CL_SUCCESS;
#if CL_TARGET_OPENCL_VERSION >= 200
    const cl_queue_properties caller_queue_properties = static_cast<cl_queue_properties>(supports_out_of_order ? CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE : 0);
    const cl_queue_properties properties[] = {CL_QUEUE_PROPERTIES, caller_queue_properties, 0};
    cl_command_queue raw_queue = clCreateCommandQueueWithProperties(ocl_engine.get_cl_context().get(), ocl_engine.get_cl_device().get(), properties, &error);
#else
    const auto caller_queue_properties = supports_out_of_order ? CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE : 0;
    cl_command_queue raw_queue = clCreateCommandQueue(ocl_engine.get_cl_context().get(), ocl_engine.get_cl_device().get(), caller_queue_properties, &error);
#endif
    ASSERT_EQ(error, CL_SUCCESS);
    cl::CommandQueue caller_queue(raw_queue, false);

    const auto requested_queue_type = supports_out_of_order ? QueueTypes::in_order : QueueTypes::out_of_order;
    ExecutionConfig cfg({ov::intel_gpu::queue_type(requested_queue_type)});
    auto stream = engine->create_stream(cfg, caller_queue.get());
    expect_stream_matches_queue(*stream, caller_queue.get());
}
#endif  // OV_GPU_WITH_OCL_RT

TEST(command_queue_test, test_priority_hints) {
    auto engine = engine::create(engine_types::ocl, runtime_types::ocl);
    ExecutionConfig cfg = get_test_default_config(*engine,
                        {ov::intel_gpu::queue_type(QueueTypes::out_of_order),
                        ov::intel_gpu::hint::queue_priority(ov::hint::Priority::LOW)});
    if (engine->get_device_info().supports_immad) {
        // Onednn currently does NOT support out_of_order queue-type
        return;
    }

    exexute_network(*engine, cfg);
}

TEST(command_queue_test, test_throttle_hints) {
    auto engine = engine::create(engine_types::ocl, runtime_types::ocl);
    ExecutionConfig cfg = get_test_default_config(*engine,
                        {ov::intel_gpu::queue_type(QueueTypes::out_of_order),
                        ov::intel_gpu::hint::queue_throttle(ov::intel_gpu::hint::ThrottleLevel::HIGH)});
    if (engine->get_device_info().supports_immad) {
        // Onednn currently does NOT support out_of_order queue-type
        return;
    }

    exexute_network(*engine, cfg);
}

TEST(command_queue_test, test_priority_and_throttle_hints) {
    auto engine = engine::create(engine_types::ocl, runtime_types::ocl);
    ExecutionConfig cfg = get_test_default_config(*engine,
                        {ov::intel_gpu::queue_type(QueueTypes::out_of_order),
                        ov::intel_gpu::hint::queue_priority(ov::hint::Priority::HIGH),
                        ov::intel_gpu::hint::queue_throttle(ov::intel_gpu::hint::ThrottleLevel::LOW)});
    if (engine->get_device_info().supports_immad) {
        // Onednn currently does NOT support out_of_order queue-type
        return;
    }

    exexute_network(*engine, cfg);
}

TEST(export_import_command_queue_test, test_priority_and_throttle_hints) {
    auto engine = engine::create(engine_types::ocl, runtime_types::ocl);
    ExecutionConfig cfg = get_test_default_config(*engine,
                        {ov::intel_gpu::queue_type(QueueTypes::out_of_order),
                        ov::intel_gpu::hint::queue_priority(ov::hint::Priority::HIGH),
                        ov::intel_gpu::hint::queue_throttle(ov::intel_gpu::hint::ThrottleLevel::LOW)});
    if (engine->get_device_info().supports_immad) {
        // Onednn currently does NOT support out_of_order queue-type
        return;
    }

    exexute_network(*engine, cfg, true);
}
