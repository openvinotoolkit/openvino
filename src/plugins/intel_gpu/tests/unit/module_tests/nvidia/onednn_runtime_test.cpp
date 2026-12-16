// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include "primitive_inst.h"

using namespace cldnn;
using namespace tests;

TEST(nvidia_onednn_runtime, default_test_engine_initializes_onednn) {
    auto engine = create_test_engine();
    ASSERT_EQ(engine->get_device_info().vendor_id, NVIDIA_VENDOR_ID);
    SKIP_IF_NOT_ONEDNN_SUPPORTED(engine->get_device_info());

    EXPECT_TRUE(onednn::is_primary_backend());
    EXPECT_FALSE(engine->get_device_info().supports_immad);
    EXPECT_EQ(get_test_default_config(*engine).get_queue_type(), QueueTypes::in_order);
#ifdef ENABLE_ONEDNN_FOR_GPU
    EXPECT_NO_THROW(engine->get_onednn_engine());
#endif
}

TEST(nvidia_onednn_runtime, explicit_test_engine_initializes_onednn) {
    auto engine = create_test_engine(get_default_engine_type(), get_default_runtime_type());
    ASSERT_EQ(engine->get_device_info().vendor_id, NVIDIA_VENDOR_ID);
    SKIP_IF_NOT_ONEDNN_SUPPORTED(engine->get_device_info());

    EXPECT_TRUE(onednn::is_primary_backend());
    EXPECT_FALSE(engine->get_device_info().supports_immad);
    EXPECT_EQ(get_test_default_config(*engine).get_queue_type(), QueueTypes::in_order);
#ifdef ENABLE_ONEDNN_FOR_GPU
    EXPECT_NO_THROW(engine->get_onednn_engine());
#endif
}

TEST(nvidia_kernels_cache, sycl_network_executes_without_opencl_builder) {
    auto& engine = get_test_engine();
    const layout input_layout_value{{1, 1, 2, 2}, data_types::f32, format::bfyx};
    auto left = engine.allocate_memory(input_layout_value);
    auto right = engine.allocate_memory(input_layout_value);
    set_values(left, {1.f, 2.f, 3.f, 4.f});
    set_values(right, {5.f, 6.f, 7.f, 8.f});
    topology topology(input_layout("left", input_layout_value),
                      input_layout("right", input_layout_value),
                      eltwise("sum", {input_info("left"), input_info("right")}, eltwise_mode::sum));
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(false));
    auto net = get_network(engine, topology, config, get_test_stream_ptr(), false);
    ASSERT_EQ(net->get_primitive("sum")->get_impl()->m_manager->get_impl_type(), impl_types::sycl);
    net->set_input_data("left", left);
    net->set_input_data("right", right);
    auto outputs = net->execute();
    auto output = outputs.at("sum").get_memory();
    mem_lock<float> values(output, net->get_stream());
    const std::vector<float> expected{6.f, 8.f, 10.f, 12.f};
    ASSERT_EQ(values.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(values[i], expected[i]);
    }
}

TEST(nvidia_kernels_cache, cached_input_network_imports_without_opencl_builder) {
    auto& engine = get_test_engine();
    const layout input_layout_value{{1, 1, 2, 2}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(input_layout_value);
    const std::vector<float> expected{1.f, 2.f, 3.f, 4.f};
    set_values(input, expected);
    // Exercise graph export/import with an empty kernel cache. SYCL eltwise
    // currently has no serialization binding, so it is tested separately above.
    topology topology(input_layout("input", input_layout_value));
    auto config = get_test_default_config(engine);
    auto net = get_network(engine, topology, config, get_test_stream_ptr(), true);
    net->set_input_data("input", input);
    auto outputs = net->execute();
    auto output = outputs.at("input").get_memory();
    mem_lock<float> values(output, net->get_stream());
    ASSERT_EQ(values.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(values[i], expected[i]);
    }
}
