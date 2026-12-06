// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include "random_generator.hpp"
#include "concatenation_inst.h"
#include "intel_gpu/runtime/compilation_context.hpp"
#include "permute_inst.h"

#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/grid_sample.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <thread>
#include <type_traits>
#include <fstream>

using namespace cldnn;
using namespace ::tests;

TEST(concat_gpu, mixed_input_types) {
    auto& engine = get_test_engine();

    auto input0 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 4, 3 } });
    auto input1 = engine.allocate_memory({ data_types::i32, format::bfyx, { 1, 1, 4, 3 } });
    auto input2 = engine.allocate_memory({ data_types::i8, format::bfyx, { 1, 1, 4, 3 } });
    auto input3 = engine.allocate_memory({ data_types::f16, format::bfyx, { 1, 1, 4, 3 } });
    auto input4 = engine.allocate_memory({ data_types::i64, format::bfyx, { 1, 1, 4, 3 } });

    set_values<float>(input0, { 1.0f, 2.0f, 3.0f, 4.0f, 2.0f, 2.0f, 3.0f, 4.0f, 3.0f, 3.0f, 3.0f, 5.0f });
    set_values<int32_t>(input1, { 11, 12, 13, 14, 12, 12, 13, 14, 13, 13, 13, 15 });
    set_values<int8_t>(input2, { 21, 22, 23, 24, 22, 22, 23, 24, 23, 23, 23, 25 });
    set_values(input3, { ov::float16(31.f), ov::float16(32.f), ov::float16(33.f),
                         ov::float16(34.f), ov::float16(32.f), ov::float16(32.f),
                         ov::float16(33.f), ov::float16(34.f), ov::float16(33.f),
                         ov::float16(33.f), ov::float16(33.f), ov::float16(35.f) });
    set_values<int64_t>(input4, { 41, 42, 43, 44, 42, 42, 43, 44, 43, 43, 43, 45 });

    VF<float> output_vec = {
            1.0f, 2.0f, 3.0f, 4.0f, 2.0f, 2.0f, 3.0f, 4.0f, 3.0f, 3.0f, 3.0f, 5.0f,
            11.0f, 12.0f, 13.0f, 14.0f, 12.0f, 12.0f, 13.0f, 14.0f, 13.0f, 13.0f, 13.0f, 15.0f,
            21.0f, 22.0f, 23.0f, 24.0f, 22.0f, 22.0f, 23.0f, 24.0f, 23.0f, 23.0f, 23.0f, 25.0f,
            31.0f, 32.0f, 33.0f, 34.0f, 32.0f, 32.0f, 33.0f, 34.0f, 33.0f, 33.0f, 33.0f, 35.0f,
            41.0f, 42.0f, 43.0f, 44.0f, 42.0f, 42.0f, 43.0f, 44.0f, 43.0f, 43.0f, 43.0f, 45.0f };

    topology topology(
            input_layout("input0", input0->get_layout()),
            input_layout("input1", input1->get_layout()),
            input_layout("input2", input2->get_layout()),
            input_layout("input3", input3->get_layout()),
            input_layout("input4", input4->get_layout()),
            concatenation("concat",
                          { input_info("input0"), input_info("input1"), input_info("input2"), input_info("input3"), input_info("input4") },
                          1,
                          data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);
    network.set_input_data("input4", input4);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "concat");

    auto output_memory = outputs.at("concat").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::bfyx);
    ASSERT_EQ(y_size, 3);
    ASSERT_EQ(x_size, 4);
    ASSERT_EQ(f_size, 5);
    ASSERT_EQ(b_size, 1);

    for (size_t x = 0; x < output_layout.count(); ++x) {
        ASSERT_EQ(output_vec[x], output_ptr[x]);
    }
}

TEST(concat_cpu, disable_usm) {
    auto engine = create_test_engine(engine_types::ocl, runtime_types::ocl, false);

    auto input0 = engine->allocate_memory({ data_types::i8, format::bfyx, { 1, 1, 4, 3 } });
    auto input1 = engine->allocate_memory({ data_types::i8, format::bfyx, { 1, 1, 4, 3 } });
    auto input2 = engine->allocate_memory({ data_types::i8, format::bfyx, { 1, 1, 4, 3 } });
    auto input3 = engine->allocate_memory({ data_types::i8, format::bfyx, { 1, 1, 4, 3 } });
    auto input4 = engine->allocate_memory({ data_types::i8, format::bfyx, { 1, 1, 4, 3 } });

    set_values<int8_t>(input0, { 1, 2, 3, 4, 2, 2, 3, 4, 3, 3, 3, 5 });
    set_values<int8_t>(input1, { 11, 12, 13, 14, 12, 12, 13, 14, 13, 13, 13, 15 });
    set_values<int8_t>(input2, { 21, 22, 23, 24, 22, 22, 23, 24, 23, 23, 23, 25 });
    set_values<int8_t>(input3, { 31, 32, 33, 34, 32, 32, 33, 34, 33, 33, 33, 35 });
    set_values<int8_t>(input4, { 41, 42, 43, 44, 42, 42, 43, 44, 43, 43, 43, 45 });

    std::vector<int8_t> output_vec = {
            1, 2, 3, 4, 2, 2, 3, 4, 3, 3, 3, 5,
            11, 12, 13, 14, 12, 12, 13, 14, 13, 13, 13, 15,
            21, 22, 23, 24, 22, 22, 23, 24, 23, 23, 23, 25,
            31, 32, 33, 34, 32, 32, 33, 34, 33, 33, 33, 35,
            41, 42, 43, 44, 42, 42, 43, 44, 43, 43, 43, 45 };

    topology topology(
            input_layout("input0", input0->get_layout()),
            input_layout("input1", input1->get_layout()),
            input_layout("input2", input2->get_layout()),
            input_layout("input3", input3->get_layout()),
            input_layout("input4", input4->get_layout()),
            concatenation("concat",
                          { input_info("input0"), input_info("input1"), input_info("input2"), input_info("input3"), input_info("input4") },
                          1,
                          data_types::i8)
    );
    ExecutionConfig cfg = get_test_default_config(*engine);
    cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"concat", {format::bfyx, "", impl_types::cpu}} }));
    network network(*engine, topology, cfg);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);
    network.set_input_data("input4", input4);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "concat");

    auto output_memory = outputs.at("concat").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::bfyx);
    ASSERT_EQ(y_size, 3);
    ASSERT_EQ(x_size, 4);
    ASSERT_EQ(f_size, 5);
    ASSERT_EQ(b_size, 1);

    for (size_t x = 0; x < output_layout.count(); ++x) {
        ASSERT_EQ(output_vec[x], output_ptr[x]);
    }
}

void start_concat_test_dynamic(impl_types impl_type = impl_types::any);

template <typename T>
void start_concat_test_dynamic_typed(impl_types impl_type = impl_types::any) {
    auto& engine = get_test_engine();
    const auto dt = ov::element::from<T>();

    layout layout0_dyn = {{1, -1, -1, -1}, dt, format::bfyx};
    layout layout1_dyn = {{1, -1,  3, -1}, dt, format::bfyx};
    layout layout2_dyn = {{1,  3,  3, -1}, dt, format::bfyx};
    layout layout3_dyn = {{1, -1, -1, -1}, dt, format::bfyx};

    topology topology(
            input_layout("input0", layout0_dyn),
            input_layout("input1", layout1_dyn),
            input_layout("input2", layout2_dyn),
            input_layout("input3", layout3_dyn),
            concatenation("concat",
                          { input_info("input0"), input_info("input1"), input_info("input2"), input_info("input3") },
                          1,
                          dt)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (impl_type != impl_types::any) {
        auto force_impl = ov::intel_gpu::ImplementationDesc{ format::bfyx, "", impl_type };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {primitive_id("concat"), force_impl} }));
    }

    auto network = cldnn::network::build_network(engine, topology, config);

    auto run_on_shapes = [&](layout layout0, layout layout1, layout layout2, layout layout3) {
        auto input0 = engine.allocate_memory(layout0);
        auto input1 = engine.allocate_memory(layout1);
        auto input2 = engine.allocate_memory(layout2);
        auto input3 = engine.allocate_memory(layout3);

        int counter = 0;

        {
            cldnn::mem_lock<T> ptr0(input0, get_test_stream());
            cldnn::mem_lock<T> ptr1(input1, get_test_stream());
            cldnn::mem_lock<T> ptr2(input2, get_test_stream());
            cldnn::mem_lock<T> ptr3(input3, get_test_stream());

            for (size_t i = 0; i < input0->count(); i++) {
                ptr0[i] = static_cast<T>(counter++);
            }
            for (size_t i = 0; i < input1->count(); i++) {
                ptr1[i] = static_cast<T>(counter++);
            }
            for (size_t i = 0; i < input2->count(); i++) {
                ptr2[i] = static_cast<T>(counter++);
            }
            for (size_t i = 0; i < input3->count(); i++) {
                ptr3[i] = static_cast<T>(counter++);
            }
        }
        std::vector<T> expected_out(input0->count() + input1->count() + input2->count() + input3->count());
        for (size_t i = 0; i < expected_out.size(); ++i)
            expected_out[i] = static_cast<T>(i);

        network->set_input_data("input0", input0);
        network->set_input_data("input1", input1);
        network->set_input_data("input2", input2);
        network->set_input_data("input3", input3);

        auto outputs = network->execute();
        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "concat");

        auto output_memory = outputs.at("concat").get_memory();
        auto output_layout = outputs.at("concat").get_layout();
        cldnn::mem_lock<T, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

        ov::PartialShape expected_shape = layout0.get_partial_shape();
        expected_shape[1] = layout0.get_partial_shape()[1] +
                            layout1.get_partial_shape()[1] +
                            layout2.get_partial_shape()[1] +
                            layout3.get_partial_shape()[1];

        ASSERT_EQ(output_layout.get_partial_shape(), expected_shape);

        for (size_t i = 0; i < output_layout.count(); ++i) {
            ASSERT_EQ(expected_out[i], output_ptr[i]) << " i = " << i;
        }
    };


    run_on_shapes({{1, 3, 3, 2}, dt, format::bfyx},
                  {{1, 5, 3, 2}, dt, format::bfyx},
                  {{1, 3, 3, 2}, dt, format::bfyx},
                  {{1, 1, 3, 2}, dt, format::bfyx});

    run_on_shapes({{1, 2, 3, 2}, dt, format::bfyx},
                  {{1, 5, 3, 2}, dt, format::bfyx},
                  {{1, 3, 3, 2}, dt, format::bfyx},
                  {{1, 2, 3, 2}, dt, format::bfyx});

    run_on_shapes({{1, 2, 3, 4}, dt, format::bfyx},
                  {{1, 5, 3, 4}, dt, format::bfyx},
                  {{1, 3, 3, 4}, dt, format::bfyx},
                  {{1, 2, 3, 4}, dt, format::bfyx});

    if (impl_type == impl_types::cpu) {
        run_on_shapes({{1, 2, 3, 4}, dt, format::bfyx},
                    {{1, 0, 3, 4}, dt, format::bfyx},
                    {{1, 3, 3, 4}, dt, format::bfyx},
                    {{1, 8, 3, 4}, dt, format::bfyx});
    }
}

void start_concat_test_dynamic(impl_types impl_type) {
    start_concat_test_dynamic_typed<float>(impl_type);
}

TEST(concat_gpu, dynamic_4d_f) {
    start_concat_test_dynamic();
}

TEST(concat_gpu, dynamic_4d_bf16) {
    start_concat_test_dynamic_typed<ov::bfloat16>();
}

TEST(concat_cpu_impl, dynamic_4d_f) {
    start_concat_test_dynamic(impl_types::cpu);
}

#ifdef ENABLE_ONEDNN_FOR_GPU
template <typename T, typename U = T>
void test_dynamic_batch_bfyx_int8_static_impl() {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP();

    const auto dt = ov::element::from<T>();
    const auto input1_dt = ov::element::from<U>();
    const ov::PartialShape in_pshape{-1, 16, 4, 8};
    topology topology(input_layout("input0", layout{in_pshape, dt, format::bfyx}),
                      input_layout("input1", layout{in_pshape, input1_dt, format::bfyx}),
                      concatenation("concat", {input_info("input0"), input_info("input1")}, 1, dt));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto network = cldnn::network::build_network(engine, topology, config);

    auto run = [&](int64_t batch) {
        const layout in_layout{ov::PartialShape{batch, 16, 4, 8}, dt, format::bfyx};
        const layout input1_layout{ov::PartialShape{batch, 16, 4, 8}, input1_dt, format::bfyx};
        auto input0 = engine.allocate_memory(in_layout);
        auto input1 = engine.allocate_memory(input1_layout);
        const size_t count = in_layout.count();
        std::vector<T> data0(count);
        std::vector<U> data1(count);
        for (size_t i = 0; i < count; ++i) {
            data0[i] = static_cast<T>(i % (std::is_unsigned<T>::value ? 256 : 128));
            if constexpr (!std::is_same<T, U>::value) {
                data1[i] = static_cast<U>(i % 128);
            } else if constexpr (std::is_unsigned<U>::value) {
                data1[i] = static_cast<U>(255 - i % 256);
            } else {
                data1[i] = static_cast<U>(-static_cast<int>(i % 128));
            }
        }
        set_values(input0, data0);
        set_values(input1, data1);
        network->set_input_data("input0", input0);
        network->set_input_data("input1", input1);

        auto outputs = network->execute();
        auto output = outputs.at("concat").get_memory();
        cldnn::mem_lock<T, mem_lock_type::read> output_ptr(output, get_test_stream());
        const size_t per_batch = count / static_cast<size_t>(batch);
        for (size_t b = 0; b < static_cast<size_t>(batch); ++b) {
            for (size_t i = 0; i < per_batch; ++i) {
                ASSERT_EQ(output_ptr[b * 2 * per_batch + i], data0[b * per_batch + i]);
                ASSERT_EQ(output_ptr[b * 2 * per_batch + per_batch + i], data1[b * per_batch + i]);
            }
        }
    };

    run(2);
    auto impl = network->get_primitive("concat")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_TRUE(impl->is_dynamic());

    network->get_program()->get_compilation_context().wait_all();
    run(2);

    impl = network->get_primitive("concat")->get_impl();
    ASSERT_NE(impl, nullptr);
    if constexpr (!std::is_same<T, U>::value) {
        EXPECT_TRUE(impl->is_dynamic());
        EXPECT_FALSE(impl->is_onednn());
        run(1);
        network->get_program()->get_compilation_context().wait_all();
        run(1);
        impl = network->get_primitive("concat")->get_impl();
        ASSERT_NE(impl, nullptr);
        EXPECT_TRUE(impl->is_dynamic());
        EXPECT_FALSE(impl->is_onednn());
        return;
    }
    ASSERT_FALSE(impl->is_dynamic());
    EXPECT_TRUE(impl->is_onednn());

    run(1);
    impl = network->get_primitive("concat")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_TRUE(impl->is_dynamic());

    network->get_program()->get_compilation_context().wait_all();
    run(2);
    impl = network->get_primitive("concat")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_FALSE(impl->is_dynamic());
    EXPECT_TRUE(impl->is_onednn());

    run(1);
    impl = network->get_primitive("concat")->get_impl();
    ASSERT_NE(impl, nullptr);
    EXPECT_FALSE(impl->is_dynamic());
    EXPECT_TRUE(impl->is_onednn());
}

TEST(concat_gpu, dynamic_batch_bfyx_i8_switches_to_static_impl) {
    test_dynamic_batch_bfyx_int8_static_impl<int8_t>();
}

TEST(concat_gpu, dynamic_batch_bfyx_u8_switches_to_static_impl) {
    test_dynamic_batch_bfyx_int8_static_impl<uint8_t>();
}

TEST(concat_gpu, dynamic_batch_bfyx_mixed_int8_stays_dynamic) {
    test_dynamic_batch_bfyx_int8_static_impl<uint8_t, int8_t>();
}
#endif  // ENABLE_ONEDNN_FOR_GPU

TEST(concat_gpu, dynamic_2d_bfyx_and_b_fs_yx_fsv32) {
    auto& engine = get_test_engine();

    topology topology(
            input_layout("input0", { {  2, 4 }, data_types::f32, format::bfyx }),
            input_layout("input1", { { -1, 1 }, data_types::f32, format::bfyx }),
            reorder("reorder_input1", input_info("input1"), { { -1, 1 }, data_types::f16, format::b_fs_yx_fsv32 }),
            concatenation("concat",
                          { input_info("input0"), input_info("reorder_input1") },
                          1,
                          data_types::f32)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(false));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ov::intel_gpu::ImplementationDesc impl = { format::bfyx, "", impl_types::ocl };
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "concat", impl } }));

    auto network = cldnn::network::build_network(engine, topology, config);

    layout layout0 = { { 2, 4 }, data_types::f32, format::bfyx };
    layout layout1 = { { 2, 1 }, data_types::f32, format::bfyx };

    auto input0 = engine.allocate_memory(layout0);
    auto input1 = engine.allocate_memory(layout1);

    set_values<float>(input0, { 0, 1, 2, 3, 4, 5, 6, 7 });
    set_values<float>(input1, { 8, 9 });
    VF<float> expected_out = { 0, 1, 2, 3, 8, 4, 5, 6, 7, 9 };

    network->set_input_data("input0", input0);
    network->set_input_data("input1", input1);

    auto outputs = network->execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "concat");

    auto output_memory = outputs.at("concat").get_memory();
    auto output_layout = outputs.at("concat").get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    ov::PartialShape expected_shape = layout0.get_partial_shape();
    expected_shape[1] = layout0.get_partial_shape()[1] +
                        layout1.get_partial_shape()[1];

    ASSERT_EQ(output_layout.get_partial_shape(), expected_shape);

    for (size_t i = 0; i < output_layout.count(); ++i) {
        ASSERT_EQ(expected_out[i], output_ptr[i]) << " i = " << i;
    }
}

TEST(concat_gpu, dynamic_4d_bfyx_and_b_fs_yx_fsv32) {
    auto& engine = get_test_engine();

    topology topology(
            input_layout("input0", { { -1, -1, -1, -1 }, data_types::f32, format::bfyx }),
            input_layout("input1", { { -1, -1, -1, -1 }, data_types::f32, format::bfyx }),
            reorder("reorder_input1", input_info("input1"), { { -1, -1, -1, -1 }, data_types::f16, format::b_fs_yx_fsv32 }),
            concatenation("concat",
                          { input_info("input0"), input_info("reorder_input1") },
                          1,
                          data_types::f32)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(false));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ov::intel_gpu::ImplementationDesc impl = { format::bfyx, "", impl_types::ocl };
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "concat", impl } }));

    auto network = cldnn::network::build_network(engine, topology, config);

    layout layout0 = { { 2, 4, 1, 1 }, data_types::f32, format::bfyx };
    layout layout1 = { { 2, 1, 1, 1 }, data_types::f32, format::bfyx };

    auto input0 = engine.allocate_memory(layout0);
    auto input1 = engine.allocate_memory(layout1);

    set_values<float>(input0, { 0, 1, 2, 3, 4, 5, 6, 7 });
    set_values<float>(input1, { 8, 9 });
    VF<float> expected_out = { 0, 1, 2, 3, 8, 4, 5, 6, 7, 9 };

    network->set_input_data("input0", input0);
    network->set_input_data("input1", input1);

    auto outputs = network->execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "concat");

    auto output_memory = outputs.at("concat").get_memory();
    auto output_layout = outputs.at("concat").get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    ov::PartialShape expected_shape = layout0.get_partial_shape();
    expected_shape[1] = layout0.get_partial_shape()[1] +
                        layout1.get_partial_shape()[1];

    ASSERT_EQ(output_layout.get_partial_shape(), expected_shape);

    for (size_t i = 0; i < output_layout.count(); ++i) {
        ASSERT_EQ(expected_out[i], output_ptr[i]) << " i = " << i;
    }
}

TEST(concat_gpu, dynamic_6d_f) {
    auto& engine = get_test_engine();

    layout layout0_dyn = {{1, -1, -1, -1, -1, -1}, data_types::f32, format::bfwzyx};
    layout layout1_dyn = {{1, -1,  3, -1, -1, -1}, data_types::f32, format::bfwzyx};
    layout layout2_dyn = {{1,  3,  3, -1, -1, -1}, data_types::f32, format::bfwzyx};
    layout layout3_dyn = {{1, -1, -1, -1, -1, -1}, data_types::f32, format::bfwzyx};

    topology topology(
            input_layout("input0", layout0_dyn),
            input_layout("input1", layout1_dyn),
            input_layout("input2", layout2_dyn),
            input_layout("input3", layout3_dyn),
            concatenation("concat",
                          { input_info("input0"), input_info("input1"), input_info("input2"), input_info("input3") },
                          1,
                          data_types::f32)
    );

    ExecutionConfig config{ov::intel_gpu::allow_new_shape_infer(true)};

    auto network = cldnn::network::build_network(engine, topology, config);

    auto run_on_shapes = [&](layout layout0, layout layout1, layout layout2, layout layout3) {
        auto input0 = engine.allocate_memory(layout0);
        auto input1 = engine.allocate_memory(layout1);
        auto input2 = engine.allocate_memory(layout2);
        auto input3 = engine.allocate_memory(layout3);

        int counter = 0;

        {
            cldnn::mem_lock<float> ptr0(input0, get_test_stream());
            cldnn::mem_lock<float> ptr1(input1, get_test_stream());
            cldnn::mem_lock<float> ptr2(input2, get_test_stream());
            cldnn::mem_lock<float> ptr3(input3, get_test_stream());

            for (size_t i = 0; i < input0->count(); i++) {
                ptr0[i] = counter++;
            }
            for (size_t i = 0; i < input1->count(); i++) {
                ptr1[i] = counter++;
            }
            for (size_t i = 0; i < input2->count(); i++) {
                ptr2[i] = counter++;
            }
            for (size_t i = 0; i < input3->count(); i++) {
                ptr3[i] = counter++;
            }
        }
        std::vector<float> expected_out(input0->count() + input1->count() + input2->count() + input3->count());
        std::iota(std::begin(expected_out), std::end(expected_out), 0);

        network->set_input_data("input0", input0);
        network->set_input_data("input1", input1);
        network->set_input_data("input2", input2);
        network->set_input_data("input3", input3);

        auto outputs = network->execute();
        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "concat");

        auto output_memory = outputs.at("concat").get_memory();
        auto output_layout = output_memory->get_layout();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

        ov::PartialShape expected_shape = layout0.get_partial_shape();
        expected_shape[1] = layout0.get_partial_shape()[1] +
                            layout1.get_partial_shape()[1] +
                            layout2.get_partial_shape()[1] +
                            layout3.get_partial_shape()[1];

        ASSERT_EQ(output_layout.get_partial_shape(), expected_shape);

        for (size_t i = 0; i < output_layout.count(); ++i) {
            ASSERT_EQ(expected_out[i], output_ptr[i]) << " i = " << i;
        }
    };


    run_on_shapes({{1, 3, 3, 2, 3, 4}, data_types::f32, format::bfwzyx},
                  {{1, 5, 3, 2, 3, 4}, data_types::f32, format::bfwzyx},
                  {{1, 3, 3, 2, 3, 4}, data_types::f32, format::bfwzyx},
                  {{1, 1, 3, 2, 3, 4}, data_types::f32, format::bfwzyx});

    run_on_shapes({{1, 2, 3, 2, 2, 2}, data_types::f32, format::bfwzyx},
                  {{1, 5, 3, 2, 2, 2}, data_types::f32, format::bfwzyx},
                  {{1, 3, 3, 2, 2, 2}, data_types::f32, format::bfwzyx},
                  {{1, 2, 3, 2, 2, 2}, data_types::f32, format::bfwzyx});

    run_on_shapes({{1, 2, 3, 4, 1, 3}, data_types::f32, format::bfwzyx},
                  {{1, 5, 3, 4, 1, 3}, data_types::f32, format::bfwzyx},
                  {{1, 3, 3, 4, 1, 3}, data_types::f32, format::bfwzyx},
                  {{1, 2, 3, 4, 1, 3}, data_types::f32, format::bfwzyx});
}

TEST(concat_gpu, mixed_input_types_5d) {
    auto& engine = get_test_engine();

    auto input0 = engine.allocate_memory({ data_types::f16, format::bfzyx, { 1, 1, 1, 4, 3 } });
    auto input1 = engine.allocate_memory({ data_types::f16, format::bfzyx, { 1, 1, 1, 4, 3 } });
    auto input2 = engine.allocate_memory({ data_types::f16, format::bfzyx, { 1, 1, 1, 4, 3 } });
    auto input3 = engine.allocate_memory({ data_types::f16, format::bfzyx, { 1, 1, 1, 4, 3 } });

    set_values(input0, { ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f),
                         ov::float16(4.0f), ov::float16(2.0f), ov::float16(2.0f),
                         ov::float16(3.0f), ov::float16(4.0f), ov::float16(3.0f),
                         ov::float16(3.0f), ov::float16(3.0f), ov::float16(5.0f) });
    set_values(input1, { ov::float16(11), ov::float16(12), ov::float16(13),
                         ov::float16(14), ov::float16(12), ov::float16(12),
                         ov::float16(13), ov::float16(14), ov::float16(13),
                         ov::float16(13), ov::float16(13), ov::float16(15) });
    set_values(input2, { ov::float16(21), ov::float16(22), ov::float16(23),
                         ov::float16(24), ov::float16(22), ov::float16(22),
                         ov::float16(23), ov::float16(24), ov::float16(23),
                         ov::float16(23), ov::float16(23), ov::float16(25) });
    set_values(input3, { ov::float16(31.f), ov::float16(32.f), ov::float16(33.f),
                         ov::float16(34.f), ov::float16(32.f), ov::float16(32.f),
                         ov::float16(33.f), ov::float16(34.f), ov::float16(33.f),
                         ov::float16(33.f), ov::float16(33.f), ov::float16(35.f) });

    VF<float> output_vec = {
            1.0f, 2.0f, 3.0f, 4.0f, 2.0f, 2.0f, 3.0f, 4.0f, 3.0f, 3.0f, 3.0f, 5.0f,
            11.0f, 12.0f, 13.0f, 14.0f, 12.0f, 12.0f, 13.0f, 14.0f, 13.0f, 13.0f, 13.0f, 15.0f,
            21.0f, 22.0f, 23.0f, 24.0f, 22.0f, 22.0f, 23.0f, 24.0f, 23.0f, 23.0f, 23.0f, 25.0f,
            31.0f, 32.0f, 33.0f, 34.0f, 32.0f, 32.0f, 33.0f, 34.0f, 33.0f, 33.0f, 33.0f, 35.0f };

    topology topology(
            input_layout("input0", input0->get_layout()),
            input_layout("input1", input1->get_layout()),
            input_layout("input2", input2->get_layout()),
            input_layout("input3", input3->get_layout()),
            concatenation("concat",
                          { input_info("input0"), input_info("input1"), input_info("input2"), input_info("input3") },
                          1,
                          data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "concat");

    auto output_memory = outputs.at("concat").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int z_size = output_layout.spatial(2);
    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::bfzyx);
    ASSERT_EQ(z_size, 3);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 1);
    ASSERT_EQ(f_size, 4);
    ASSERT_EQ(b_size, 1);

    for (size_t x = 0; x < output_layout.count(); ++x) {
        ASSERT_EQ(output_vec[x], output_ptr[x]);
    }
}


TEST(concat_gpu, pooling_dynamic_input_no_exception) {
    auto& engine = get_test_engine();

    auto input0 = engine.allocate_memory({data_types::f32, format::bfyx, {1, 1, 8, 3}});
    auto input1 = engine.allocate_memory({data_types::f32, format::bfyx, {1, 1, 8, 3}});

    auto input_dyn_layout = layout{ ov::PartialShape{ 1, ov::Dimension(), 8, 2 }, data_types::f32, format::bfyx };
    auto input_actual_grid = layout{ ov::PartialShape{ 1, 3, 8, 2 }, data_types::f32, format::bfyx};
    auto input_grid = engine.allocate_memory(input_actual_grid);

    set_values(input_grid, { 13, 13, 13, 13, 15, 15,
                        16, 15, 16, 14, 13, 14,
                        13, 14, 13, 18, 16, 18,
                        16, 15, 16, 15, 18, 14 });

    set_values<float>(input0, { 11, 12, 13,
                                 14, 12, 12,
                                 13, -14, 13,
                                 13, -13, 15,
                                 16, -16, -13,
                                 -14, 12, 11,
                                 16, -14, -13,
                                 18, -13, -15, });
    set_values<float>(input1, { 11, 12, 13,
                         15, 12, 12,
                         13, 14, 12,
                         13, 13, 15,
                         12, 14, 13,
                         14, 17, 18,
                         13, 14, 11,
                         13, 13, 15 });

    GridSampleOp::Attributes attributes(false, GridSampleOp::InterpolationMode::NEAREST, GridSampleOp::PaddingMode::ZEROS);

    layout reorder_layout(data_types::f32, format::yxfb, {7, 2, 2, 1});
    topology topology(input_layout("input0", input0->get_layout()),
                      input_layout("input1", input1->get_layout()),
                      input_layout("input_dyn", input_dyn_layout),
                      grid_sample("grid_sample", { input_info("input0"), input_info("input_dyn") }, attributes),
                      pooling("pool0", input_info("grid_sample"), pooling_mode::max, {2, 2}, {1, 1}),
                      pooling("pool1", input_info("input1"), pooling_mode::max, {2, 2}, {1, 1}),
                      concatenation("concat",
                                    { input_info("pool0"), input_info("pool1") },
                                    1,
                                    data_types::f32),
                      reorder("reorder", input_info("concat"), reorder_layout));
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    network.set_input_data("input_dyn", input_grid);

    EXPECT_NO_THROW(network.execute());
}

TEST(concat_gpu, i8_optimization_with_pool) {
    auto& engine = get_test_engine();

    auto input0 = engine.allocate_memory({data_types::i8, format::bfyx, {1, 1, 8, 3}});
    auto input1 = engine.allocate_memory({data_types::i8, format::bfyx, {1, 1, 8, 3}});


    set_values<int8_t>(input0, { 11, 12, 13,
                         14, 12, 12,
                         13, -14, 13,
                         13, -13, 15,
                         16, -16, -13,
                         -14, 12, 11,
                         16, -14, -13,
                         18, -13, -15, });
    set_values<int8_t>(input1, { 11, 12, 13,
                         15, 12, 12,
                         13, 14, 12,
                         13, 13, 15,
                         12, 14, 13,
                         14, 17, 18,
                         13, 14, 11,
                         13, 13, 15 });


    VF<int8_t> output_vec = {13, 13, 13, 13, 15, 15,
                        16, 15, 16, 14, 13, 14,
                        13, 14, 13, 18, 16, 18,
                        16, 15, 16, 15, 18, 14,
                        18, 14, -13, 15};

    layout reorder_layout(data_types::i8, format::yxfb, {7, 2, 2, 1});
    topology topology(input_layout("input0", input0->get_layout()),
                      input_layout("input1", input1->get_layout()),
                      pooling("pool0", input_info("input0"), pooling_mode::max, {2, 2}, {1, 1}),
                      pooling("pool1", input_info("input1"), pooling_mode::max, {2, 2}, {1, 1}),
                      concatenation("concat",
                                    { input_info("pool0"), input_info("pool1") },
                                    1,
                                    data_types::i8),
                      reorder("reorder", input_info("concat"), reorder_layout));
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "reorder");

    auto output_memory = outputs.at("reorder").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(0);
    int x_size = output_layout.spatial(1);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 7);
    ASSERT_EQ(x_size, 2);
    ASSERT_EQ(f_size, 2);
    ASSERT_EQ(b_size, 1);

    for (size_t x = 0; x < output_layout.count(); ++x) {
        ASSERT_EQ(output_vec[x], output_ptr[x]);
    }
}

TEST(concat_gpu, i8_optimization_with_conv) {
    //  Filter : 3x2x3
    //  Stride : 2x1
    //  Input1  : 4x5
    //  Input2  : 4x5
    //  Input3  : 4x5
    //  Concat output  : 3x4x5
    //  Conv input  : 3x4x5
    //  Output : 2x3
    //
    //  Input0:
    //  1  2  3  -4  5
    //  2  2  3  4  -6
    //  -3  3  3  5  1
    //  -1  1  1  1  -1
    //  Input1:
    //  5  5  3  -4  5
    //  2  -2  5  4  6
    //  6  1  3  5  1
    //  1  2  -3  -4  5
    //  Input2:
    //  -2  1  3  2  -5
    //  1  2  -2  4  2
    //  3  5  3  -3  1
    //  5  4  3  2  1
    //
    //  Filter:
    //  1  2  1     1  2  1     1  2  1
    //  2  1  2     2  1  2     2  1  2
    //
    //  Output:
    // 53  54  30
    // 52  47  37
    auto& engine = get_test_engine();

    auto input0 = engine.allocate_memory({data_types::i8, format::bfyx, {1, 1, 5, 4}});
    auto input1 = engine.allocate_memory({data_types::i8, format::bfyx, {1, 1, 5, 4}});
    auto input2 = engine.allocate_memory({data_types::i8, format::bfyx, {1, 1, 5, 4}});
    auto weights = engine.allocate_memory({ data_types::i8, format::bfyx, { 1, 3, 3, 2 } });

    set_values<int8_t>(weights, { 1, 2, 1,
                          2, 1, 2, 1, 2, 1,
                          2, 1, 2, 1, 2, 1,
                          2, 1, 2 });

    set_values<int8_t>(input0, {  1, 2, 3, -4, 5,
                          2, 2, 3, 4, -6,
                          -3, 3, 3, 5, 1,
                          -1, 1, 1, 1, -1 });
    set_values<int8_t>(input1, { 5, 5, 3, -4, 5,
                         2, -2, 5, 4, 6,
                         6, 1, 3, 5, 1,
                         1, 2, -3, -4, 5 });
    set_values<int8_t>(input2, {  -2, 1, 3, 2, -5,
                          1, 2, -2, 4, 2,
                          3, 5, 3, -3, 1,
                          5, 4, 3, 2, 1 });

    VF<int8_t> output_vec = { 53, 54, 30, 52, 47, 37 };


    layout reorder_layout(data_types::i8, format::bfyx, {1, 1, 2, 3});
    topology topology(input_layout("input0", input0->get_layout()),
                      input_layout("input1", input1->get_layout()),
                      input_layout("input2", input2->get_layout()),
                      concatenation("concat",
                                    { input_info("input0"), input_info("input1"), input_info("input2") },
                                    1,
                                    data_types::i8),
                      data("weights", weights),
                      convolution("conv", input_info("concat"), "weights", "", 1, { 2, 1 }, {1, 1}, {0, 0}, {0, 0}, false),
                      reorder("output", input_info("conv"), reorder_layout));
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "output");

    auto output_memory = outputs.at("output").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::bfyx);
    ASSERT_EQ(y_size, 2);
    ASSERT_EQ(x_size, 3);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t x = 0; x < output_layout.count(); ++x) {
        ASSERT_EQ(output_vec[x], output_ptr[x]);
    }
}

TEST(concat_gpu, i8_optimization_with_pool_conv) {
    //  Filter : 32x2x1
    //  Input offset : 0x0x-1x0
    //  Stride : 1x1
    //  Input0  : 16x3x2
    //  Input1  : 16x3x2
    //  Output : 1x1x3
    //
    //  Input0:
    // -3 6 0 2 -1 -1 6 0 5 4 1 6 2 4 0 5
    // -2 -1 1 0 2 3 3 3 6 2 4 7 3 6 7 -1
    // 7 7 5 -3 1 -1 5 4 0 3 -2 6 2 5 2 4
    // 5 -1 3 6 2 0 -3 -1 0 3 0 -1 1 6 1 6
    // 5 -2 2 -1 5 6 3 4 1 0 6 6 7 2 6 3
    // 6 7 -1 5 5 6 -1 0 -1 5 5 2 3 -1 -3 4
    //
    //  Input1:
    //  4 -2 0 0 6 2 0 4 6 4 4 4 -3 -1 4 -3
    //  1 0 -1 5 -1 1 4 2 7 7 0 2 3 4 -1 3
    //  7 7 2 -3 -1 5 -2 2 6 -3 0 7 0 3 3 3
    //  -1 0 -2 -2 7 -3 -3 -1 5 0 3 4 0 -1 2 5
    //  2 -1 2 -3 0 -3 -3 2 4 3 3 5 5 7 5 1
    //  2 2 -3 6 6 7 1 -1 -2 5 1 -1 4 5 -3 -2
    //
    // Filters:
    // -1, 2, -2, 2, -2, 1, 1, 0, -1, 1, 2, -2, 2, 1, -2, 0,
    // 0, -2, -2, -2, -2, -1, 2, 1, 2, -1, -1, 0, 2, -2, -2, 1,
    // 0, -2, 0, 1, -2, -1, -2, 0, -1, -1, -2, 1, -2, 0, 1, 2,
    // 2, 2, 2, -2, 0, 2, 1, -2, -1, -1, 0, -2, 2, -1, 2, -1
    //
    //  Output:
    //  -14, -35, -10

    auto& engine = get_test_engine();

    auto input0 = engine.allocate_memory({data_types::i8, format::bfyx, {1, 16, 3, 2}});
    auto input1 = engine.allocate_memory({data_types::i8, format::bfyx, {1, 16, 3, 2}});
    auto weights = engine.allocate_memory({data_types::i8, format::bfyx, {1, 32, 2, 1}});

    set_values<int8_t>(weights, {-1, 2, -2, 2, -2, 1, 1, 0, -1, 1, 2, -2, 2, 1, -2, 0, 0, -2, -2, -2, -2, -1, 2, 1, 2, -1, -1, 0, 2, -2, -2, 1,
                                0, -2, 0, 1, -2, -1, -2, 0, -1, -1, -2, 1, -2, 0, 1, 2, 2, 2, 2, -2, 0, 2, 1, -2, -1, -1, 0, -2, 2, -1, 2, -1});

    set_values<int8_t>(input0, {-3, 6, 0, 2, -1, -1, 6, 0, 5, 4, 1, 6, 2, 4, 0, 5,
                                -2, -1, 1, 0, 2, 3, 3, 3, 6, 2, 4, 7, 3, 6, 7, -1,
                                7, 7, 5, -3, 1, -1, 5, 4, 0, 3, -2, 6, 2, 5, 2, 4,
                                5, -1, 3, 6, 2, 0, -3, -1, 0, 3, 0, -1, 1, 6, 1, 6,
                                5, -2, 2, -1, 5, 6, 3, 4, 1, 0, 6, 6, 7, 2, 6, 3,
                                6, 7, -1, 5, 5, 6, -1, 0, -1, 5, 5, 2, 3, -1, -3, 4 });

    set_values<int8_t>(input1, { 4, -2, 0, 0, 6, 2, 0, 4, 6, 4, 4, 4, -3, -1, 4, -3,
                                 1, 0, -1, 5, -1, 1, 4, 2, 7, 7, 0, 2, 3, 4, -1, 3,
                                 7, 7, 2, -3, -1, 5, -2, 2, 6, -3, 0, 7, 0, 3, 3, 3,
                                 -1, 0, -2, -2, 7, -3, -3, -1, 5, 0, 3, 4, 0, -1, 2, 5,
                                 2, -1, 2, -3, 0, -3, -3, 2, 4, 3, 3, 5, 5, 7, 5, 1,
                                 2, 2, -3, 6, 6, 7, 1, -1, -2, 5, 1, -1, 4, 5, -3, -2});

    VF<int8_t> output_vec = { -14, -35, -10 };

    layout reorder_layout(data_types::i8, format::bfyx, {1, 1, 3, 1});
    topology topology(input_layout("input0", input0->get_layout()),
                      input_layout("input1", input1->get_layout()),
                      pooling("pool0", input_info("input0"), pooling_mode::max, {2, 2}, {1, 1}),
                      pooling("pool1", input_info("input1"), pooling_mode::max, {2, 2}, {1, 1}),
                      concatenation("concat",
                                    { input_info("pool0"), input_info("pool1") },
                                    1,
                                    data_types::i8),
                      data("weights", weights),
                      convolution("conv", input_info("concat"), "weights", "", 1, {1, 1}, {1, 1}, {0, 1}, {0, 1}, false),
                      reorder("output", input_info("conv"), reorder_layout) );
    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "output");

    auto output_memory = outputs.at("output").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(0);
    int x_size = output_layout.spatial(1);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::bfyx);
    ASSERT_EQ(y_size, 3);
    ASSERT_EQ(x_size, 1);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t x = 0; x < output_layout.count(); ++x) {
        ASSERT_EQ(output_vec[x], output_ptr[x]);
    }
}

TEST(concat_gpu, no_exception_in_input_order_opt_b_fs_yx_fsv16_with_conv_port2) {
    auto& engine = get_test_engine();

    auto concat_input0 = engine.allocate_memory({ data_types::f32, format::b_fs_yx_fsv16, { 1, 24, 6, 6 }});
    auto concat_input1 = engine.allocate_memory({ data_types::f32, format::b_fs_yx_fsv16, { 1, 48, 6, 6 }});
    auto concat_input2 = engine.allocate_memory({ data_types::f32, format::b_fs_yx_fsv16, { 1, 96, 6, 6 }});
    auto concat_input3 = engine.allocate_memory({ data_types::f32, format::b_fs_yx_fsv16, { 1, 128, 6, 6 }});
    auto weights0 = engine.allocate_memory({ data_types::f32, format::bfyx, { 296, 296, 1, 1 } });

    std::vector<float> concat_input0_data(concat_input0->get_layout().count());
    std::vector<float> concat_input1_data(concat_input1->get_layout().count());
    std::vector<float> concat_input2_data(concat_input2->get_layout().count());
    std::vector<float> concat_input3_data(concat_input3->get_layout().count());
    std::vector<float> weights0_data(weights0->get_layout().count());

    std::iota(concat_input0_data.begin(), concat_input0_data.end(), 0.f);
    std::iota(concat_input1_data.begin(), concat_input1_data.end(), 0.f);
    std::iota(concat_input2_data.begin(), concat_input2_data.end(), 0.f);
    std::iota(concat_input3_data.begin(), concat_input3_data.end(), 0.f);
    std::iota(weights0_data.begin(), weights0_data.end(), 0.f);

    set_values(concat_input0, concat_input0_data);
    set_values(concat_input1, concat_input1_data);
    set_values(concat_input2, concat_input2_data);
    set_values(concat_input3, concat_input3_data);
    set_values(weights0, weights0_data);

    layout reorder_layout(data_types::f32, format::b_fs_yx_fsv16, {1, 296, 6, 6});

    topology topology(input_layout("concat_input0", concat_input0->get_layout()),
                      input_layout("concat_input1", concat_input1->get_layout()),
                      input_layout("concat_input2", concat_input2->get_layout()),
                      input_layout("concat_input3", concat_input3->get_layout()),
                      concatenation("concat",
                                    { input_info("concat_input0"), input_info("concat_input1"), input_info("concat_input2"), input_info("concat_input3")  },
                                    1,
                                    data_types::f32),
                      pooling("pooling", input_info("concat"), pooling_mode::max, { 2, 2 }, { 1, 1 }),
                      data("weights0", weights0),
                      convolution("conv0", input_info("pooling"), "weights0", "", 1, { 1, 1 }, {1, 1}, {0, 0}, {0, 0}, false),
                      permute("permute", input_info("conv0"), {0, 1, 2, 3}));

    ov::intel_gpu::ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("concat_input0", concat_input0);
    network.set_input_data("concat_input1", concat_input1);
    network.set_input_data("concat_input2", concat_input2);
    network.set_input_data("concat_input3", concat_input3);

    ASSERT_NO_FATAL_FAILURE(network.execute());
}

using TestParamType_concat = ::testing::tuple<size_t,   // 0 - Input Batch size
        std::vector<size_t>,                            // 1 - Inputs Features Sizes
        size_t,                                         // 2 - Input Y Size
        size_t,                                         // 3 - Input X Size
        bool>;                                          // 4 - is_caching_test

struct concat_gpu : public ::testing::TestWithParam<TestParamType_concat>
{
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    static std::string
    PrintToStringParamName(testing::TestParamInfo<TestParamType_concat> param_info)
    {
        std::string in;
        for (size_t i = 0; i < testing::get<1>(param_info.param).size() - 1; i++) {
            in += std::to_string(testing::get<1>(param_info.param)[i]) + "_";
        }
        in += std::to_string(testing::get<1>(param_info.param)[testing::get<1>(param_info.param).size() - 1]);

        return "in" + std::to_string(testing::get<0>(param_info.param))
               + "x" + in + "x" + std::to_string(testing::get<2>(param_info.param))
               + 'x' + std::to_string(testing::get<3>(param_info.param))
               + "is_caching_test" + std::to_string(testing::get<4>(param_info.param));
    }
};

using TestParamType_concat_axis3 = ::testing::tuple<size_t,   // 0 - Input Batch size
        size_t,                                               // 1 - Inputs Features Sizes
        size_t,                                               // 2 - Input Y Size
        std::vector<size_t>>;                                 // 3 - Input X Size

struct concat_axis3_gpu : public ::testing::TestWithParam<TestParamType_concat_axis3>
{
    tests::random_generator rg;
    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    static std::string
    PrintToStringParamName(testing::TestParamInfo<TestParamType_concat_axis3> param_info)
    {
        std::string in;
        for (size_t i = 0; i < testing::get<3>(param_info.param).size() - 1; i++) {
            in += std::to_string(testing::get<3>(param_info.param)[i]) + "_";
        }
        in += std::to_string(testing::get<3>(param_info.param)[testing::get<3>(param_info.param).size() - 1]);

        return "in" + std::to_string(testing::get<0>(param_info.param))
               + "x" + in + "x" + std::to_string(testing::get<1>(param_info.param))
               + 'x' + std::to_string(testing::get<2>(param_info.param));
    }
};

static const auto concat_gpu_all_params = ::testing::Values(
    // Input Batch, Input Features, Input Y, Input X
    TestParamType_concat(2, { 2, 15 }, 2, 1, false),
    TestParamType_concat(2, { 2, 31 }, 2, 1, false),
    TestParamType_concat(2, { 2, 32 }, 2, 1, false),
    TestParamType_concat(2, { 2, 37 }, 2, 1, false),
    TestParamType_concat(2, { 2, 63 }, 2, 1, false),
    TestParamType_concat(2, { 2, 64 }, 2, 1, false),
    TestParamType_concat(2, { 2, 65 }, 2, 1, false),
    TestParamType_concat(2, { 2, 75 }, 2, 1, false),
    TestParamType_concat(2, { 15, 2 }, 2, 1, false),
    TestParamType_concat(2, { 31, 2 }, 2, 1, false),
    TestParamType_concat(2, { 32, 2 }, 2, 1, false),
    TestParamType_concat(2, { 37, 2 }, 2, 1, false),
    TestParamType_concat(2, { 63, 2 }, 2, 1, false),
    TestParamType_concat(2, { 64, 2 }, 2, 1, false),
    TestParamType_concat(2, { 65, 2 }, 2, 1, false),
    TestParamType_concat(2, { 75, 2 }, 2, 1, false),
    TestParamType_concat(2, { 2, 15 }, 1, 2, false),
    TestParamType_concat(2, { 2, 31 }, 1, 2, false),
    TestParamType_concat(2, { 2, 32 }, 1, 2, false),
    TestParamType_concat(2, { 2, 37 }, 1, 2, false),
    TestParamType_concat(2, { 2, 63 }, 1, 2, false),
    TestParamType_concat(2, { 2, 64 }, 1, 2, false),
    TestParamType_concat(2, { 2, 65 }, 1, 2, false),
    TestParamType_concat(2, { 2, 75 }, 1, 2, false),
    TestParamType_concat(2, { 15, 2 }, 1, 2, false),
    TestParamType_concat(2, { 31, 2 }, 1, 2, false),
    TestParamType_concat(2, { 32, 2 }, 1, 2, false),
    TestParamType_concat(2, { 37, 2 }, 1, 2, false),
    TestParamType_concat(2, { 63, 2 }, 1, 2, false),
    TestParamType_concat(2, { 64, 2 }, 1, 2, false),
    TestParamType_concat(2, { 65, 2 }, 1, 2, false),
    TestParamType_concat(2, { 75, 2 }, 1, 2, false),
    TestParamType_concat(2, { 32, 32 }, 1, 1, false),
    TestParamType_concat(2, { 64, 64 }, 1, 1, false),
    TestParamType_concat(2, { 2, 2, 2 }, 1, 1, false),
    TestParamType_concat(2, { 2, 32, 2 }, 1, 1, false),
    TestParamType_concat(2, { 31, 32, 32 }, 1, 1, false),
    TestParamType_concat(2, { 32, 31, 2 }, 1, 1, false),
    TestParamType_concat(2, { 32, 31, 32 }, 1, 1, false),
    TestParamType_concat(2, { 32, 32, 32 }, 1, 1, false),
    TestParamType_concat(2, { 33, 32, 32 }, 1, 1, false),
    TestParamType_concat(2, { 33, 3, 3 }, 1, 1, false),
    TestParamType_concat(2, { 33, 3, 33 }, 1, 1, false),
    TestParamType_concat(2, { 64, 64, 64, 64 }, 1, 1, false)
);

template <typename Type>
struct concat_gpu_4d : public concat_gpu {
public:

    void test(format::type fmt) {
        auto data_type = ov::element::from<Type>();

        auto& engine = get_test_engine();
        const size_t batch_num = testing::get<0>(GetParam());
        const std::vector<size_t> in_features = testing::get<1>(GetParam());
        const size_t input_y = testing::get<2>(GetParam());
        const size_t input_x = testing::get<3>(GetParam());
        topology topology;

        std::vector<VVVVF<Type>> in_data;
        std::vector<memory::ptr> in_memory;
        std::vector<input_info> input_ids;
        for (size_t i = 0; i < in_features.size(); i++) {
            auto size = tensor(static_cast<int32_t>(batch_num),
                               static_cast<int32_t>(in_features[i]),
                               static_cast<int32_t>(input_x),
                               static_cast<int32_t>(input_y));
            auto data = rg.generate_random_4d<Type>(batch_num, in_features[i], input_y, input_x, -1, 1);
            auto in_lay = layout(data_type, fmt, size);
            auto data_flat = std::vector<Type>(in_lay.get_linear_size(), 0);

            for (size_t bi = 0; bi < batch_num; ++bi) {
                for (size_t fi = 0; fi < in_features[i]; ++fi) {
                    for (size_t yi = 0; yi < input_y; ++yi) {
                        for (size_t xi = 0; xi < input_x; ++xi) {
                            auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                            auto in_offset = in_lay.get_linear_offset(coords);

                            data_flat[in_offset] = data[bi][fi][yi][xi];
                        }
                    }
                }
            }

            auto in_mem = engine.allocate_memory(in_lay);
            set_values(in_mem, data_flat);
            in_memory.push_back(in_mem);

            topology.add(input_layout("input" + std::to_string(i), in_lay));
            in_data.emplace_back(std::move(data));
            input_ids.push_back(input_info("input" + std::to_string(i)));
        }

        topology.add(concatenation("concat", input_ids, 1));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        network network(engine, topology, config);

        for (size_t i = 0; i < in_features.size(); i++) {
            network.set_input_data(input_ids[i].pid, in_memory[i]);
        }

        auto outputs = network.execute();

        auto out_mem = outputs.at("concat").get_memory();
        cldnn::mem_lock<Type, mem_lock_type::read> out_ptr(out_mem, get_test_stream());

        ASSERT_EQ(out_mem->get_layout().format, fmt) << "concat output was reordered away from the requested format";

        for (size_t bi = 0; bi < batch_num; bi++) {
            size_t f_sum = 0;
            for (size_t in_i = 0; in_i < in_features.size(); in_i++) {
                for (size_t fi = 0; fi < in_features[in_i]; fi++) {
                    for (size_t yi = 0; yi < input_y; yi++) {
                        for (size_t xi = 0; xi < input_x; xi++) {
                            auto output_coords = tensor(batch(bi), feature(f_sum + fi), spatial(xi, yi, 0, 0));
                            auto output_offset = out_mem->get_layout().get_linear_offset(output_coords);

                            auto ref_val = in_data[in_i][bi][fi][yi][xi];
                            auto actual_val = out_ptr[output_offset];
                            ASSERT_EQ(ref_val, actual_val)
                                << " b=" << bi << ", f=" << f_sum + fi << "(input " << in_i << "), y=" << yi << ", x=" << xi;
                        }
                    }
                }
                f_sum += in_features[in_i];
            }
        }
    }
};

// Test case for axis=3 case in 4D
template <typename Type>
struct concat_gpu_4d_axis3 : public concat_axis3_gpu {
public:

    void test(format::type fmt) {
        auto data_type = ov::element::from<Type>();

        auto& engine = get_test_engine();
        const size_t batch_num = testing::get<0>(GetParam());
        const size_t in_feature = testing::get<1>(GetParam());
        const size_t input_y = testing::get<2>(GetParam());
        const std::vector<size_t> input_x = testing::get<3>(GetParam());
        topology topology;

        std::vector<VVVVF<Type>> in_data;
        std::vector<memory::ptr> in_memory;
        std::vector<input_info> input_ids;
        for (size_t i = 0; i < input_x.size(); i++) {
            auto size = tensor(static_cast<int32_t>(batch_num),
                               static_cast<int32_t>(in_feature),
                               static_cast<int32_t>(input_x[i]),
                               static_cast<int32_t>(input_y));
            auto data = rg.generate_random_4d<Type>(batch_num, in_feature, input_y, input_x[i], -1, 1);
            auto in_lay = layout(data_type, fmt, size);
            auto data_flat = std::vector<Type>(in_lay.get_linear_size(), 0);

            for (size_t bi = 0; bi < batch_num; ++bi) {
                for (size_t fi = 0; fi < in_feature; ++fi) {
                    for (size_t yi = 0; yi < input_y; ++yi) {
                        for (size_t xi = 0; xi < input_x[i]; ++xi) {
                            auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                            auto in_offset = in_lay.get_linear_offset(coords);

                            data_flat[in_offset] = data[bi][fi][yi][xi];
                        }
                    }
                }
            }

            auto in_mem = engine.allocate_memory(in_lay);
            set_values(in_mem, data_flat);
            in_memory.push_back(in_mem);

            topology.add(input_layout("input" + std::to_string(i), in_lay));
            in_data.emplace_back(std::move(data));
            input_ids.push_back(input_info("input" + std::to_string(i)));
        }

        topology.add(concatenation("concat", input_ids, 3));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        network network(engine, topology, config);

        for (size_t i = 0; i < input_x.size(); i++) {
            network.set_input_data(input_ids[i].pid, in_memory[i]);
        }

        auto outputs = network.execute();

        auto out_mem = outputs.at("concat").get_memory();
        cldnn::mem_lock<Type, mem_lock_type::read> out_ptr(out_mem, get_test_stream());

        ASSERT_EQ(out_mem->get_layout().format, fmt) << "concat output was reordered away from the requested format";

        for (size_t bi = 0; bi < batch_num; bi++) {
            for (size_t fi = 0; fi < in_feature; fi++) {
                for (size_t yi = 0; yi < input_y; yi++) {
                    size_t x_sum = 0;
                    for (size_t in_i = 0; in_i < input_x.size(); in_i++) {
                        for (size_t xi = 0; xi < input_x[in_i]; xi++) {
                            auto output_coords = tensor(batch(bi), feature(fi), spatial((x_sum + xi), yi, 0, 0));
                            auto output_offset = out_mem->get_layout().get_linear_offset(output_coords);

                            auto ref_val = in_data[in_i][bi][fi][yi][xi];
                            auto actual_val = out_ptr[output_offset];
                            ASSERT_EQ(ref_val, actual_val)
                                << " b=" << bi << ", f=" << fi << ", y=" << yi << ", x=" << x_sum + xi << "(input " << in_i << ")";
                        }
                        x_sum += input_x[in_i];
                    }
                }
            }
        }
    }
};


using concat_gpu_4d_f16 = concat_gpu_4d<ov::float16>;
using concat_gpu_4d_i8 = concat_gpu_4d<int8_t>;
using concat_gpu_4d_u8 = concat_gpu_4d<uint8_t>;

TEST_P(concat_gpu_4d_f16, fs_b_yx_fsv32) {
    ASSERT_NO_FATAL_FAILURE(test(format::fs_b_yx_fsv32));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                        concat_gpu_4d_f16,
                        concat_gpu_all_params,
                        concat_gpu::PrintToStringParamName);

TEST_P(concat_gpu_4d_i8, b_fs_yx_fsv32) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv32));
}

TEST_P(concat_gpu_4d_i8, b_fs_yx_fsv16) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv16));
}

INSTANTIATE_TEST_SUITE_P(smoke_low_precision,
                        concat_gpu_4d_i8,
                        concat_gpu_all_params,
                        concat_gpu::PrintToStringParamName);

TEST_P(concat_gpu_4d_u8, b_fs_yx_fsv32) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv32));
}

INSTANTIATE_TEST_SUITE_P(smoke_low_precision,
                        concat_gpu_4d_u8,
                        concat_gpu_all_params,
                        concat_gpu::PrintToStringParamName);

using concat_gpu_4d_axis3_f16 = concat_gpu_4d_axis3<ov::float16>;

TEST_P(concat_gpu_4d_axis3_f16, fs_b_yx_fsv32) {
    ASSERT_NO_FATAL_FAILURE(test(format::fs_b_yx_fsv32));
}

TEST_P(concat_gpu_4d_axis3_f16, b_fs_yx_fsv16) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv16));
}

TEST_P(concat_gpu_4d_axis3_f16, bs_fs_yx_bsv16_fsv16) {
    ASSERT_NO_FATAL_FAILURE(test(format::bs_fs_yx_bsv16_fsv16));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                        concat_gpu_4d_axis3_f16,
                        ::testing::Values(
                            TestParamType_concat_axis3(2, 16, 2, { 2, 3 }),
                            TestParamType_concat_axis3(2, 19, 2, { 2, 3, 2 }),
                            TestParamType_concat_axis3(2, 32, 2, { 2, 3, 2, 1 }),
                            TestParamType_concat_axis3(2, 35, 2, { 3, 2, 3, 2 })
                        ),
                        concat_axis3_gpu::PrintToStringParamName);

using concat_gpu_4d_bf16 = concat_gpu_4d<ov::bfloat16>;

TEST_P(concat_gpu_4d_bf16, b_fs_yx_fsv16) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv16));
}

TEST_P(concat_gpu_4d_bf16, b_fs_yx_fsv32) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv32));
}

TEST_P(concat_gpu_4d_bf16, fs_b_yx_fsv32) {
    ASSERT_NO_FATAL_FAILURE(test(format::fs_b_yx_fsv32));
}

INSTANTIATE_TEST_SUITE_P(smoke_bf16,
                        concat_gpu_4d_bf16,
                        concat_gpu_all_params,
                        concat_gpu::PrintToStringParamName);

using concat_gpu_4d_axis3_bf16 = concat_gpu_4d_axis3<ov::bfloat16>;

TEST_P(concat_gpu_4d_axis3_bf16, b_fs_yx_fsv16) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv16));
}

TEST_P(concat_gpu_4d_axis3_bf16, fs_b_yx_fsv32) {
    ASSERT_NO_FATAL_FAILURE(test(format::fs_b_yx_fsv32));
}

INSTANTIATE_TEST_SUITE_P(smoke_bf16,
                        concat_gpu_4d_axis3_bf16,
                        ::testing::Values(
                            TestParamType_concat_axis3(2, 16, 2, { 2, 3 }),
                            TestParamType_concat_axis3(2, 19, 2, { 2, 3, 2 }),
                            TestParamType_concat_axis3(2, 32, 2, { 2, 3, 2, 1 }),
                            TestParamType_concat_axis3(2, 35, 2, { 3, 2, 3, 2 })
                        ),
                        concat_axis3_gpu::PrintToStringParamName);

template <typename Type, typename OutputT>
struct concat_id_conv_gpu_4d : public concat_gpu {
public:

    void test(format::type fmt) {
        auto data_type = ov::element::from<Type>();

        auto& engine = get_test_engine();
        const size_t batch_num = testing::get<0>(GetParam());
        const std::vector<size_t> in_features = testing::get<1>(GetParam());
        const size_t input_y = testing::get<2>(GetParam());
        const size_t input_x = testing::get<3>(GetParam());
        size_t output_f = 0;
        for (auto& f : in_features)
            output_f += f;

        topology topology;

        std::vector<VVVVF<Type>> in_data;
        std::vector<memory::ptr> in_memory;
        std::vector<input_info> input_ids;
        for (size_t i = 0; i < in_features.size(); i++) {
            auto size = tensor(static_cast<int32_t>(batch_num),
                               static_cast<int32_t>(in_features[i]),
                               static_cast<int32_t>(input_x),
                               static_cast<int32_t>(input_y));
            auto data = rg.generate_random_4d<Type>(batch_num, in_features[i], input_y, input_x, -128, 128);
            auto in_lay = layout(data_type, fmt, size);
            auto data_flat = std::vector<Type>(in_lay.get_linear_size(), 0);

            for (size_t bi = 0; bi < batch_num; ++bi) {
                for (size_t fi = 0; fi < in_features[i]; ++fi) {
                    for (size_t yi = 0; yi < input_y; ++yi) {
                        for (size_t xi = 0; xi < input_x; ++xi) {
                            auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                            auto in_offset = in_lay.get_linear_offset(coords);

                            data_flat[in_offset] = data[bi][fi][yi][xi];
                        }
                    }
                }
            }

            auto in_mem = engine.allocate_memory(in_lay);
            set_values(in_mem, data_flat);
            in_memory.push_back(in_mem);

            topology.add(input_layout("input" + std::to_string(i), in_lay));
            in_data.emplace_back(std::move(data));
            input_ids.push_back(input_info("input" + std::to_string(i)));
        }

        topology.add(concatenation("concat", input_ids, 1));
        // Add identity convolution
        auto weights_lay = cldnn::layout(data_type, cldnn::format::bfyx, tensor(batch(output_f), feature(output_f)));
        auto weights_mem = engine.allocate_memory(weights_lay);
        weights_mem->fill(get_test_stream());
        get_test_stream().finish();
        {
            cldnn::mem_lock<Type> weights_ptr(weights_mem, get_test_stream());
            for (size_t fi = 0; fi < output_f; ++fi) {
                auto coords = tensor(batch(fi), feature(fi), spatial(0, 0, 0, 0));
                auto offset = weights_lay.get_linear_offset(coords);
                weights_ptr[offset] = static_cast<Type>(1.f);
            }
        }
        topology.add(data("weights", weights_mem));
        topology.add(convolution("conv", input_info("concat"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        auto conv_forcing = ov::intel_gpu::ImplementationDesc{ fmt, std::string() };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {primitive_id("conv"), conv_forcing} }));
        network network(engine, topology, config);

        for (size_t i = 0; i < in_features.size(); i++) {
            network.set_input_data(input_ids[i].pid, in_memory[i]);
        }

        auto outputs = network.execute();

        auto out_mem = outputs.at("conv").get_memory();
        cldnn::mem_lock<OutputT, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        ASSERT_EQ(out_mem->get_layout().format, fmt);

        for (size_t bi = 0; bi < batch_num; bi++) {
            size_t f_sum = 0;
            for (size_t in_i = 0; in_i < in_features.size(); in_i++) {
                for (size_t fi = 0; fi < in_features[in_i]; fi++) {
                    for (size_t yi = 0; yi < input_y; yi++) {
                        for (size_t xi = 0; xi < input_x; xi++) {
                            auto output_coords = tensor(batch(bi), feature(f_sum + fi), spatial(xi, yi, 0, 0));
                            auto output_offset = out_mem->get_layout().get_linear_offset(output_coords);

                            auto ref_val = in_data[in_i][bi][fi][yi][xi];
                            auto actual_val = static_cast<Type>(out_ptr[output_offset]);
                            ASSERT_EQ(ref_val, actual_val)
                                << " b=" << bi << ", f=" << f_sum + fi << "(input " << in_i << "), y=" << yi << ", x=" << xi;
                        }
                    }
                }
                f_sum += in_features[in_i];
            }
        }
    }
};

using concat_id_conv_gpu_4d_f16 = concat_id_conv_gpu_4d<ov::float16, ov::float16>;
using concat_id_conv_gpu_4d_i8 = concat_id_conv_gpu_4d<int8_t, float>;

TEST_P(concat_id_conv_gpu_4d_f16, input_order_opt_b_fs_yx_fsv16) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv16));
}

INSTANTIATE_TEST_SUITE_P(smoke_low_precision,
                        concat_id_conv_gpu_4d_f16,
                        ::testing::Values(
                            TestParamType_concat(2, { 2, 32 }, 2, 1, false),
                            TestParamType_concat(2, { 31, 64 }, 2, 2, false),
                            TestParamType_concat(2, { 15, 15, 16 }, 2, 1, false),
                            TestParamType_concat(2, { 16, 15, 16 }, 2, 2, false),
                            TestParamType_concat(2, { 15, 2, 16, 64 }, 1, 2, false)
                        ),
                        concat_gpu::PrintToStringParamName);

TEST_P(concat_id_conv_gpu_4d_i8, input_order_opt_b_fs_yx_fsv16) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv16));
}

INSTANTIATE_TEST_SUITE_P(smoke_low_precision,
                        concat_id_conv_gpu_4d_i8,
                        ::testing::Values(
                            TestParamType_concat(2, { 2, 32 }, 2, 1, false),
                            TestParamType_concat(2, { 31, 64 }, 2, 2, false),
                            TestParamType_concat(2, { 15, 15, 16 }, 2, 1, false),
                            TestParamType_concat(2, { 16, 15, 16 }, 2, 2, false),
                            TestParamType_concat(2, { 15, 2, 16, 64 }, 1, 2, false)
                        ),
                        concat_gpu::PrintToStringParamName);

using TestParamType_implicit_concat = ::testing::tuple<size_t,      // 0 - Input Batch size
    std::vector<size_t>,                                            // 1 - Inputs Features Sizes
    size_t,                                                         // 2 - Input Y Size
    size_t,                                                         // 3 - Input X Size
    format::type,                                                   // 4 - Format
    bool,                                                           // 5 - Implicit concat
    bool>;                                                          // 6 - is_caching_test
struct concat_gpu_implicit : public ::testing::TestWithParam<TestParamType_implicit_concat>
{
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    static std::string
    PrintToStringParamName(testing::TestParamInfo<TestParamType_implicit_concat> param_info)
    {
        std::string in;
        for (size_t i = 0; i < testing::get<1>(param_info.param).size() - 1; i++) {
            in += std::to_string(testing::get<1>(param_info.param)[i]) + "_";
        }
        in += std::to_string(testing::get<1>(param_info.param)[testing::get<1>(param_info.param).size() - 1]);
        format::type fmt = testing::get<4>(param_info.param);
        return "in" + std::to_string(testing::get<0>(param_info.param))
               + "x" + in + "x" + std::to_string(testing::get<2>(param_info.param))
               + 'x' + std::to_string(testing::get<3>(param_info.param))
               + "_format_" + format(fmt).to_string()
               + "_implicit_concat" + std::to_string(testing::get<5>(param_info.param))
               + "_is_caching_test" + std::to_string(testing::get<6>(param_info.param));
    }
};
template <typename Type>
struct concat_gpu_4d_implicit : public concat_gpu_implicit {
public:
    cldnn::memory::ptr run_concat_network(std::vector<std::vector<std::vector<std::vector<std::vector<Type>>>>> input, format::type fmt, ExecutionConfig config) {
        auto data_type = ov::element::from<Type>();
        auto& engine = get_test_engine();
        const size_t batch_num = testing::get<0>(GetParam());
        const std::vector<size_t> in_features = testing::get<1>(GetParam());
        const size_t input_y = testing::get<2>(GetParam());
        const size_t input_x = testing::get<3>(GetParam());
        const bool is_implicit_concat = testing::get<5>(GetParam());
        const bool is_caching_test = testing::get<6>(GetParam());
        size_t output_f = 0;
        for (auto& f : in_features)
            output_f += f;

        topology topology;

        std::vector<memory::ptr> in_memory;
        std::vector<primitive_id> input_ids;
        std::vector<input_info> pooling_ids;

        for (size_t i = 0; i < in_features.size(); i++) {
            auto size = tensor(static_cast<int32_t>(batch_num),
                               static_cast<int32_t>(in_features[i]),
                               static_cast<int32_t>(input_x),
                               static_cast<int32_t>(input_y));
            auto data = input[i];
            auto in_lay = layout(data_type, fmt, size);
            auto data_flat = std::vector<Type>(in_lay.get_linear_size(), 0);

            for (size_t bi = 0; bi < batch_num; ++bi) {
                for (size_t fi = 0; fi < in_features[i]; ++fi) {
                    for (size_t yi = 0; yi < input_y; ++yi) {
                        for (size_t xi = 0; xi < input_x; ++xi) {
                            auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                            auto in_offset = in_lay.get_linear_offset(coords);
                            data_flat[in_offset] = data[bi][fi][yi][xi];
                        }
                    }
                }
            }

            auto in_mem = engine.allocate_memory(in_lay);
            set_values(in_mem, data_flat);
            in_memory.push_back(in_mem);

            topology.add(input_layout("input" + std::to_string(i), in_lay));
            topology.add(pooling("pool" +  std::to_string(i), input_info("input" + std::to_string(i)), pooling_mode::max, {1, 1}, {1, 1}));

            input_ids.push_back("input" + std::to_string(i));
            pooling_ids.push_back(input_info("pool" + std::to_string(i)));
        }

        topology.add(concatenation("concat", pooling_ids, 1));
        auto weights_lay = cldnn::layout(data_type, cldnn::format::bfyx, tensor(batch(output_f), feature(output_f)));
        auto weights_mem = engine.allocate_memory(weights_lay);
        weights_mem->fill(get_test_stream());
        get_test_stream().finish();
        {
            cldnn::mem_lock<Type> weights_ptr(weights_mem, get_test_stream());
            for (size_t fi = 0; fi < output_f; ++fi) {
                auto coords = tensor(batch(fi), feature(fi), spatial(0, 0, 0, 0));
                auto offset = weights_lay.get_linear_offset(coords);
                weights_ptr[offset] = static_cast<Type>(1.f);
            }
        }
        topology.add(data("weights" , weights_mem));
        topology.add(convolution("conv", input_info("concat"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        topology.add(pooling("pool_final", input_info("conv"), pooling_mode::max, {1, 1}, {1, 1}));
        topology.add(reorder("reorder", input_info("pool_final"), layout(data_type, format::bfyx, {(int32_t)batch_num, (int32_t)output_f, (int32_t)input_y, (int32_t)input_x})));

        cldnn::network::ptr concat_network = get_network(engine, topology, config, get_test_stream_ptr(), is_caching_test);

        for (size_t i = 0; i < in_features.size(); i++) {
            concat_network->set_input_data(input_ids[i], in_memory[i]);
        }
        auto outputs = concat_network->execute();

        bool concat_opt_enabled = config.get_optimize_data();
        if (concat_opt_enabled)
            concat_opt_enabled = is_implicit_concat;
        bool concat_opt_result = std::static_pointer_cast<concatenation_inst>(concat_network->get_primitive("concat"))->can_be_optimized();
        EXPECT_EQ(concat_opt_enabled, concat_opt_result);

        return outputs.at("reorder").get_memory();
    }

    std::vector<std::vector<std::vector<std::vector<std::vector<Type>>>>> generate_input() {
        const size_t batch_num = testing::get<0>(GetParam());
        const std::vector<size_t> in_features = testing::get<1>(GetParam());
        const size_t input_y = testing::get<2>(GetParam());
        const size_t input_x = testing::get<3>(GetParam());

        std::vector<std::vector<std::vector<std::vector<std::vector<Type>>>>> input(in_features.size());
        for (size_t i = 0; i < in_features.size(); ++i) {
            input[i] = rg.generate_random_4d<Type>(batch_num, in_features[i], input_y, input_x, -1, 1);
        }
        return input;
    }

    void test() {
        auto input = generate_input();
        format::type fmt = testing::get<4>(GetParam());
        // implicit concat
        ExecutionConfig config1 = get_test_default_config(get_test_engine());
        config1.set_property(ov::intel_gpu::optimize_data(true));
        auto out_mem1 = run_concat_network(input, fmt, config1);
        cldnn::mem_lock<Type> out_ptr1(out_mem1, get_test_stream());

        // explicit concat
        ExecutionConfig config2 = get_test_default_config(get_test_engine());
        config2.set_property(ov::intel_gpu::optimize_data(false));
        auto out_mem2 = run_concat_network(input, fmt, config2);
        cldnn::mem_lock<Type> out_ptr2(out_mem2, get_test_stream());

        ASSERT_EQ(out_ptr1.size(), out_ptr2.size());
        size_t diff_count = 0;
        for (size_t i = 0; i < out_ptr1.size(); ++i) {
            if (out_ptr1[i] != out_ptr2[i]) diff_count++;
        }
        ASSERT_EQ(diff_count, 0);
    }
};

using concat_implicit_gpu_4d_f16 = concat_gpu_4d_implicit<ov::float16>;
using concat_implicit_gpu_4d_i8 = concat_gpu_4d_implicit<int8_t>;

TEST_P(concat_implicit_gpu_4d_f16, input_order_opt_b_fs_yx_fsv16) {
    ASSERT_NO_FATAL_FAILURE(test());
}

INSTANTIATE_TEST_SUITE_P(smoke,
                        concat_implicit_gpu_4d_f16,
                        ::testing::Values(
                            TestParamType_implicit_concat(1, { 16, 16 }, 2, 2, format::b_fs_yx_fsv16, true, false),
                            TestParamType_implicit_concat(1, { 16, 8 }, 2, 2, format::b_fs_yx_fsv16, true, false),
                            TestParamType_implicit_concat(1, { 8, 16 }, 2, 2, format::b_fs_yx_fsv16, true, false)
                        ),
                        concat_gpu_implicit::PrintToStringParamName);

INSTANTIATE_TEST_SUITE_P(export_import,
                        concat_implicit_gpu_4d_f16,
                        ::testing::Values(
                            TestParamType_implicit_concat(1, { 8, 16 }, 2, 2, format::b_fs_yx_fsv16, true, true)
                        ),
                        concat_gpu_implicit::PrintToStringParamName);

TEST_P(concat_implicit_gpu_4d_i8, input_order_opt_b_fs_yx_fsv32) {
    ASSERT_NO_FATAL_FAILURE(test());
}
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(concat_implicit_gpu_4d_i8);

#ifdef ENABLE_ONEDNN_FOR_GPU
TEST(concat_gpu_onednn, basic_input_types) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";

    auto input0 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 4, 3 } });
    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 4, 3 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 4, 3 } });
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 4, 3 } });
    auto input4 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 4, 3 } });

    set_values<float>(input0, { 1.0f, 2.0f, 3.0f, 4.0f, 2.0f, 2.0f, 3.0f, 4.0f, 3.0f, 3.0f, 3.0f, 5.0f });
    set_values<float>(input1, { 11.0f, 12.0f, 13.0f, 14.0f, 12.0f, 12.0f, 13.0f, 14.0f, 13.0f, 13.0f, 13.0f, 15.0f });
    set_values<float>(input2, { 21.0f, 22.0f, 23.0f, 24.0f, 22.0f, 22.0f, 23.0f, 24.0f, 23.0f, 23.0f, 23.0f, 25.0f });
    set_values<float>(input3, { 31.0f, 32.0f, 33.0f, 34.0f, 32.0f, 32.0f, 33.0f, 34.0f, 33.0f, 33.0f, 33.0f, 35.0f });
    set_values<float>(input4, { 41.0f, 42.0f, 43.0f, 44.0f, 42.0f, 42.0f, 43.0f, 44.0f, 43.0f, 43.0f, 43.0f, 45.0f });

    VF<float> output_vec = {
            1.0f, 2.0f, 3.0f, 4.0f, 2.0f, 2.0f, 3.0f, 4.0f, 3.0f, 3.0f, 3.0f, 5.0f,
            11.0f, 12.0f, 13.0f, 14.0f, 12.0f, 12.0f, 13.0f, 14.0f, 13.0f, 13.0f, 13.0f, 15.0f,
            21.0f, 22.0f, 23.0f, 24.0f, 22.0f, 22.0f, 23.0f, 24.0f, 23.0f, 23.0f, 23.0f, 25.0f,
            31.0f, 32.0f, 33.0f, 34.0f, 32.0f, 32.0f, 33.0f, 34.0f, 33.0f, 33.0f, 33.0f, 35.0f,
            41.0f, 42.0f, 43.0f, 44.0f, 42.0f, 42.0f, 43.0f, 44.0f, 43.0f, 43.0f, 43.0f, 45.0f };

    topology topology(
            input_layout("input0", input0->get_layout()),
            input_layout("input1", input1->get_layout()),
            input_layout("input2", input2->get_layout()),
            input_layout("input3", input3->get_layout()),
            input_layout("input4", input4->get_layout()),
            concatenation("concat",
                          { input_info("input0"), input_info("input1"), input_info("input2"), input_info("input3"), input_info("input4") },
                          1,
                          data_types::f32)
    );

    ov::intel_gpu::ImplementationDesc impl = { format::bfyx, std::string(""), impl_types::onednn };

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{ "concat" }));
    cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"concat", impl} }));
    network network(engine, topology, cfg);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);
    network.set_input_data("input4", input4);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "concat");

    auto output_memory = outputs.at("concat").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::bfyx);
    ASSERT_EQ(y_size, 3);
    ASSERT_EQ(x_size, 4);
    ASSERT_EQ(f_size, 5);
    ASSERT_EQ(b_size, 1);

    for (size_t x = 0; x < output_layout.count(); ++x) {
        ASSERT_EQ(output_vec[x], output_ptr[x]);
    }
}

// oneDNN counts DNNL_ARG_MULTIPLE_SRC + i (i >= 512) as an attribute argument because the arg id
// bit-collides with DNNL_ARG_ATTR_PRECOMPUTED_REDUCTIONS (512), so executing a concat with more
// than 512 inputs is rejected with "could not execute a primitive".
static void run_concat_onednn_many_inputs(const std::vector<int32_t>& input_features, impl_types expected_impl) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";

    constexpr int32_t spatial_size = 2;
    constexpr size_t elems_per_feature = spatial_size * spatial_size;

    topology topology;
    std::vector<input_info> concat_inputs;
    std::vector<memory::ptr> input_mems;
    int32_t total_features = 0;
    for (size_t i = 0; i < input_features.size(); ++i) {
        auto id = "input" + std::to_string(i);
        layout in_layout = { data_types::f16, format::bfyx, tensor{ 1, input_features[i], spatial_size, spatial_size } };
        auto mem = engine.allocate_memory(in_layout);
        set_values(mem, VF<ov::float16>(in_layout.count(), ov::float16(static_cast<float>(i))));
        topology.add(input_layout(id, in_layout));
        concat_inputs.emplace_back(id);
        input_mems.push_back(mem);
        total_features += input_features[i];
    }
    topology.add(concatenation("concat", concat_inputs, 1, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{ "concat" }));

    network network(engine, topology, config);
    for (size_t i = 0; i < input_mems.size(); ++i)
        network.set_input_data("input" + std::to_string(i), input_mems[i]);

    auto impl = network.get_primitive("concat")->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->m_manager != nullptr);
    EXPECT_EQ(impl->m_manager->get_impl_type(), expected_impl);

    std::map<primitive_id, network_output> outputs;
    ASSERT_NO_THROW(outputs = network.execute());

    auto output_memory = outputs.at("concat").get_memory();
    ASSERT_EQ(output_memory->get_layout().feature(), total_features);
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    size_t offset = 0;
    for (size_t i = 0; i < input_features.size(); ++i) {
        const size_t elems = static_cast<size_t>(input_features[i]) * elems_per_feature;
        for (size_t e = 0; e < elems; ++e, ++offset) {
            ASSERT_EQ(static_cast<float>(output_ptr[offset]), static_cast<float>(i)) << "input " << i;
        }
    }
}

TEST(concat_gpu_onednn, max_supported_input_count_uses_onednn) {
    ASSERT_NO_FATAL_FAILURE(run_concat_onednn_many_inputs(std::vector<int32_t>(512, 1), impl_types::onednn));
}

TEST(concat_gpu_onednn, above_max_input_count_falls_back_to_ocl) {
    ASSERT_NO_FATAL_FAILURE(run_concat_onednn_many_inputs(std::vector<int32_t>(513, 1), impl_types::ocl));
}

// Wide concat whose sources do not all share one layout, so oneDNN source descriptors must be
// indexed past 255 correctly.
TEST(concat_gpu_onednn, varying_input_shapes_across_index_255) {
    std::vector<int32_t> input_features(300, 1);
    std::fill(input_features.begin() + 256, input_features.end(), 3);
    ASSERT_NO_FATAL_FAILURE(run_concat_onednn_many_inputs(input_features, impl_types::onednn));
}

TEST(concat_gpu_onednn, impl_selection_unaligned_feature_axis) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";

    layout in_layout = { data_types::f16, format::b_fs_yx_fsv16, { 1, 18, 2, 2 } };
    auto input0 = engine.allocate_memory(in_layout);
    auto input1 = engine.allocate_memory(in_layout);

    topology topology(
            input_layout("input0", in_layout),
            input_layout("input1", in_layout),
            concatenation("concat",
                          { input_info("input0"), input_info("input1") },
                          1,
                          data_types::f16)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    network network(engine, topology, config);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);

    auto concat_inst = network.get_primitive("concat");
    auto impl = concat_inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->m_manager != nullptr);
    EXPECT_EQ(impl->m_manager->get_impl_type(), impl_types::ocl);
    EXPECT_FALSE(impl->is_onednn());

    ASSERT_NO_THROW(network.execute());
}

TEST(concat_gpu_onednn, impl_selection_partial_feature_block_falls_back_to_ocl) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";

    const int32_t batch = 1;
    const int32_t feature = 8;
    const int32_t spatial_y = 16;
    const int32_t spatial_x = 16;
    const int32_t feature_block = 16;
    layout in_layout = { data_types::f16, format::b_fs_yx_fsv16, { batch, feature, spatial_x, spatial_y } };
    layout out_layout = { data_types::f16, format::bfyx, { batch, feature * 2, spatial_x, spatial_y } };

    auto fill_input = [&](int32_t base_value) {
        auto values = std::vector<ov::float16>(in_layout.get_linear_size(), ov::float16(std::numeric_limits<float>::quiet_NaN()));
        for (int32_t b = 0; b < batch; ++b) {
            for (int32_t f = 0; f < feature; ++f) {
                for (int32_t y = 0; y < spatial_y; ++y) {
                    for (int32_t x = 0; x < spatial_x; ++x) {
                        auto coords = tensor(cldnn::batch(b), cldnn::feature(f), spatial(x, y, 0, 0));
                        auto offset = in_layout.get_linear_offset(coords);
                        values[offset] = ov::float16(base_value + f);
                    }
                }
            }
        }
        return values;
    };

    auto input0 = engine.allocate_memory(in_layout);
    auto input1 = engine.allocate_memory(in_layout);
    set_values(input0, fill_input(0));
    set_values(input1, fill_input(feature_block));

    topology topology(
            input_layout("input0", in_layout),
            input_layout("input1", in_layout),
            concatenation("concat",
                          { input_info("input0"), input_info("input1") },
                          1,
                          data_types::f16),
            reorder("reorder_out", input_info("concat"), out_layout)
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    network network(engine, topology, config);
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);

    auto concat_inst = network.get_primitive("concat");
    auto impl = concat_inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->m_manager != nullptr);
    EXPECT_EQ(impl->m_manager->get_impl_type(), impl_types::ocl);
    EXPECT_FALSE(impl->is_onednn());

    auto outputs = network.execute();
    auto output_memory = outputs.at("reorder_out").get_memory();
    cldnn::mem_lock<ov::float16> output_ptr(output_memory, get_test_stream());

    for (size_t i = 0; i < output_memory->get_layout().count(); ++i) {
        ASSERT_FALSE(std::isnan(static_cast<float>(output_ptr[i])))
            << "NaN detected at index " << i;
    }
}

TEST(concat_gpu_onednn, dynamic_non_block_aligned_feature) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";

    tests::random_generator rg(GET_SUITE_NAME);

    const int32_t b = 2, f = 24, y = 16, x = 256;
    const int32_t fsv = 16;
    const int32_t f_slices = (f + fsv - 1) / fsv;
    const int32_t f_real_in_last = f - (f_slices - 1) * fsv;

    layout in_layout_dyn = { ov::PartialShape{ -1, f, x, y }, data_types::f16, format::b_fs_yx_fsv16 };

    topology topology(
            input_layout("input0", in_layout_dyn),
            input_layout("input1", in_layout_dyn),
            concatenation("concat",
                          { input_info("input0"), input_info("input1") },
                          1,
                          data_types::f16),
            reorder("reorder_out", input_info("concat"), { ov::PartialShape{ -1, f * 2, x, y }, data_types::f16, format::bfyx })
    );

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto network = cldnn::network::build_network(engine, topology, config);

    layout actual_layout = { data_types::f16, format::b_fs_yx_fsv16, { b, f, x, y } };
    auto input0 = engine.allocate_memory(actual_layout);
    auto input1 = engine.allocate_memory(actual_layout);

    auto data0_5d = rg.generate_random_5d<ov::float16>(b, f_slices, y, x, fsv, -1, 1);
    auto data1_5d = rg.generate_random_5d<ov::float16>(b, f_slices, y, x, fsv, -1, 1);

    ov::float16 nan_val(std::numeric_limits<float>::quiet_NaN());
    for (int bi = 0; bi < b; bi++) {
        for (int yi = 0; yi < y; yi++) {
            for (int xi = 0; xi < x; xi++) {
                for (int vi = f_real_in_last; vi < fsv; vi++) {
                    data0_5d[bi][f_slices-1][yi][xi][vi] = nan_val;
                    data1_5d[bi][f_slices-1][yi][xi][vi] = nan_val;
                }
            }
        }
    }

    set_values<ov::float16>(input0, flatten_5d(format::bfzyx, data0_5d));
    set_values<ov::float16>(input1, flatten_5d(format::bfzyx, data1_5d));

    network->set_input_data("input0", input0);
    network->set_input_data("input1", input1);

    auto outputs = network->execute();

    auto concat_inst = network->get_primitive("concat");
    auto impl = concat_inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->m_manager != nullptr);
    EXPECT_NE(impl->m_manager->get_impl_type(), impl_types::onednn)
        << "Dynamic non-block-aligned concat should NOT use onednn";

    auto output_memory = outputs.at("reorder_out").get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    for (size_t i = 0; i < output_memory->get_layout().count(); ++i) {
        ASSERT_FALSE(std::isnan(static_cast<float>(output_ptr[i])))
            << "NaN detected at index " << i;
    }
}

TEST(concat_gpu_onednn, b_fs_yx_fsv16_input_types) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";

    tests::random_generator rg(GET_SUITE_NAME);
    const int32_t input_b = 1, input_f = 88, input_y = 52, input_x = 52;
    const int32_t input_fsv16 = 16;
    const int32_t input_fs = input_f / input_fsv16 + 1;
    const int32_t input_f_padding = input_fs * input_fsv16 - input_f;
    auto test_dt = data_types::f16;
    auto test_format = format::b_fs_yx_fsv16;

    layout input0_layout = { test_dt, test_format, { input_b, input_f, input_x, input_y } };
    layout input1_layout = { test_dt, test_format, { input_b, input_f, input_x, input_y } };
    auto input0 = engine.allocate_memory(input0_layout);
    auto input1 = engine.allocate_memory(input1_layout);

    using test_data_type = ov::float16;
    auto data_input0 = rg.generate_random_5d<test_data_type>(input_b, input_fs, input_y, input_x, input_fsv16, -1, 1);
    auto data_input1 = rg.generate_random_5d<test_data_type>(input_b, input_fs, input_y, input_x, input_fsv16, -1, 1);
    // zero-pad for the padding part
    for(int b=0; b < input_b; ++b) {
        for(int f=0; f < input_fs; ++f) {
            for(int y=0; y < input_y; ++y) {
                for(int x=0; x < input_x; ++x) {
                    for(int v=0; v < input_fsv16; ++v) {
                        if(f == input_fs-1 && v >= input_fsv16 - input_f_padding) {
                            data_input0[b][f][y][x][v] = 0;
                            data_input1[b][f][y][x][v] = 0;
                        }
                    }
                }
            }
        }
    }
    auto data_input0_flat = flatten_5d(format::bfzyx, data_input0);
    auto data_input1_flat = flatten_5d(format::bfzyx, data_input1);

    set_values<test_data_type>(input0, data_input0_flat);
    set_values<test_data_type>(input1, data_input1_flat);

    auto output_name = "reorder";
    layout reorder_layout = { test_dt, format::bfyx, { input_b, input_f * 2, input_x, input_y } };

    topology topology(
            input_layout("input0", input0_layout),
            input_layout("input1", input1_layout),
            concatenation("concat",
                          { input_info("input0"), input_info("input1") },
                          1,
                          test_dt),
            reorder("reorder", input_info("concat"), reorder_layout)
    );

    ov::intel_gpu::ImplementationDesc impl_test = { test_format, std::string(""), impl_types::onednn };
    ov::intel_gpu::ImplementationDesc impl_ref = { test_format, std::string(""), impl_types::ocl };

    ExecutionConfig cfg_test = get_test_default_config(engine);
    cfg_test.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{ output_name }));
    cfg_test.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"concat", impl_test} }));

    ExecutionConfig cfg_ref = get_test_default_config(engine);
    cfg_ref.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{ output_name }));
    cfg_ref.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"concat", impl_ref} }));

    network network_test(engine, topology, cfg_test);
    network network_ref(engine, topology, cfg_ref);

    network_test.set_input_data("input0", input0);
    network_test.set_input_data("input1", input1);
    network_ref.set_input_data("input0", input0);
    network_ref.set_input_data("input1", input1);

    auto outputs_test = network_test.execute();
    auto outputs_ref = network_ref.execute();

    ASSERT_EQ(outputs_test.size(), size_t(1));
    ASSERT_EQ(outputs_test.begin()->first, output_name);
    ASSERT_EQ(outputs_ref.size(), size_t(1));
    ASSERT_EQ(outputs_ref.begin()->first, output_name);

    auto output_memory_test = outputs_test.at(output_name).get_memory();
    auto output_layout_test = output_memory_test->get_layout();
    int y_size_test = output_layout_test.spatial(1);
    int x_size_test = output_layout_test.spatial(0);
    int f_size_test = output_layout_test.feature();
    int b_size_test = output_layout_test.batch();

    ASSERT_EQ(output_layout_test.format, format::bfyx);
    ASSERT_EQ(y_size_test, input_y);
    ASSERT_EQ(x_size_test, input_x);
    ASSERT_EQ(f_size_test, input_f * 2);
    ASSERT_EQ(b_size_test, input_b);

    auto output_memory_ref = outputs_ref.at(output_name).get_memory();
    auto output_layout_ref = output_memory_ref->get_layout();
    int y_size_ref = output_layout_ref.spatial(1);
    int x_size_ref = output_layout_ref.spatial(0);
    int f_size_ref = output_layout_ref.feature();
    int b_size_ref = output_layout_ref.batch();

    ASSERT_EQ(output_layout_ref.format, format::bfyx);
    ASSERT_EQ(y_size_ref, input_y);
    ASSERT_EQ(x_size_ref, input_x);
    ASSERT_EQ(f_size_ref, input_f * 2);
    ASSERT_EQ(b_size_ref, input_b);

    cldnn::mem_lock<test_data_type> output_ptr_test(output_memory_test, get_test_stream());
    cldnn::mem_lock<test_data_type> output_ptr_ref(output_memory_ref, get_test_stream());

    for (size_t x = 0; x < output_layout_test.count(); ++x) {
        ASSERT_EQ(output_ptr_test[x], output_ptr_ref[x]);
    }
}

template <typename Type>
struct concat_gpu_4d_implicit_onednn : public concat_gpu_implicit {
public:
    cldnn::memory::ptr run_concat_network(std::vector<std::vector<std::vector<std::vector<std::vector<Type>>>>> input, format::type fmt, ExecutionConfig config) {
        auto data_type = ov::element::from<Type>();
        auto& engine = get_test_engine();
        const size_t batch_num = testing::get<0>(GetParam());
        const std::vector<size_t> in_features = testing::get<1>(GetParam());
        const size_t input_y = testing::get<2>(GetParam());
        const size_t input_x = testing::get<3>(GetParam());
        const bool is_implicit_concat = testing::get<5>(GetParam());

        size_t output_f = 0;
        for (auto& f : in_features)
            output_f += f;

        topology topology;

        std::vector<memory::ptr> in_memory;
        std::vector<primitive_id> input_ids;
        std::vector<input_info> pooling_ids;

        for (size_t i = 0; i < in_features.size(); i++) {
            auto size = tensor(static_cast<int32_t>(batch_num),
                               static_cast<int32_t>(in_features[i]),
                               static_cast<int32_t>(input_x),
                               static_cast<int32_t>(input_y));
            auto data = input[i];
            auto in_lay = layout(data_type, fmt, size);
            auto data_flat = std::vector<Type>(in_lay.get_linear_size(), 0);

            for (size_t bi = 0; bi < batch_num; ++bi) {
                for (size_t fi = 0; fi < in_features[i]; ++fi) {
                    for (size_t yi = 0; yi < input_y; ++yi) {
                        for (size_t xi = 0; xi < input_x; ++xi) {
                            auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                            auto in_offset = in_lay.get_linear_offset(coords);
                            data_flat[in_offset] = data[bi][fi][yi][xi];
                        }
                    }
                }
            }

            auto in_mem = engine.allocate_memory(in_lay);
            set_values(in_mem, data_flat);
            in_memory.push_back(in_mem);

            topology.add(input_layout("input" + std::to_string(i), in_lay));
            topology.add(pooling("pool" +  std::to_string(i), input_info("input" + std::to_string(i)), pooling_mode::max, {1, 1}, {1, 1}));

            input_ids.push_back("input" + std::to_string(i));
            pooling_ids.push_back(input_info("pool" + std::to_string(i)));
        }

        topology.add(concatenation("concat", pooling_ids, 1));
        auto weights_lay = cldnn::layout(data_type, cldnn::format::bfyx, tensor(batch(output_f), feature(output_f)));
        auto weights_mem = engine.allocate_memory(weights_lay);
        auto& stream = get_test_stream();
        weights_mem->fill(stream);
        stream.finish();
        {
            cldnn::mem_lock<Type> weights_ptr(weights_mem, stream);
            for (size_t fi = 0; fi < output_f; ++fi) {
                auto coords = tensor(batch(fi), feature(fi), spatial(0, 0, 0, 0));
                auto offset = weights_lay.get_linear_offset(coords);
                weights_ptr[offset] = static_cast<Type>(1.f);
            }
        }
        topology.add(data("weights" , weights_mem));
        topology.add(convolution("conv", input_info("concat"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        topology.add(pooling("pool_final", input_info("conv"), pooling_mode::max, {1, 1}, {1, 1}));
        topology.add(reorder("reorder", input_info("pool_final"), layout(data_type, format::bfyx, {(int32_t)batch_num, (int32_t)output_f, (int32_t)input_y, (int32_t)input_x})));

        network concat_network(engine, topology, config);
        for (size_t i = 0; i < in_features.size(); i++) {
            concat_network.set_input_data(input_ids[i], in_memory[i]);
        }
        auto outputs = concat_network.execute();

        bool concat_opt_enabled = config.get_optimize_data();
        if (concat_opt_enabled)
            concat_opt_enabled = is_implicit_concat;
        bool concat_opt_result = std::static_pointer_cast<concatenation_inst>(concat_network.get_primitive("concat"))->get_node().can_be_optimized();
        EXPECT_EQ(concat_opt_enabled, concat_opt_result);

        return outputs.at("reorder").get_memory();
    }

    std::vector<std::vector<std::vector<std::vector<std::vector<Type>>>>> generate_input() {
        const size_t batch_num = testing::get<0>(GetParam());
        const std::vector<size_t> in_features = testing::get<1>(GetParam());
        const size_t input_y = testing::get<2>(GetParam());
        const size_t input_x = testing::get<3>(GetParam());

        std::vector<std::vector<std::vector<std::vector<std::vector<Type>>>>> input(in_features.size());
        for (size_t i = 0; i < in_features.size(); ++i) {
            input[i] = rg.generate_random_4d<Type>(batch_num, in_features[i], input_y, input_x, -1, 1);
        }
        return input;
    }

    void test() {
        auto& engine = get_test_engine();
        auto& stream = get_test_stream();
        auto input = generate_input();
        format::type fmt = testing::get<4>(GetParam());

        // implicit concat
        ExecutionConfig config1 = get_test_default_config(engine);
        config1.set_property(ov::intel_gpu::optimize_data(true));
        ov::intel_gpu::ImplementationDesc onednn_impl = { fmt, std::string(""), impl_types::onednn };
        ov::intel_gpu::ImplementationDesc ocl_impl = { fmt, std::string(""), impl_types::ocl };
        config1.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"conv", onednn_impl},
                                                                                                 {"pool0", ocl_impl},
                                                                                                 {"pool1", onednn_impl} }));

        auto out_mem1 = run_concat_network(input, fmt, config1);
        cldnn::mem_lock<Type> out_ptr1(out_mem1, stream);

        // explicit concat
        ExecutionConfig config2 = get_test_default_config(engine);
        config2.set_property(ov::intel_gpu::optimize_data(false));
        auto out_mem2 = run_concat_network(input, fmt, config2);
        cldnn::mem_lock<Type> out_ptr2(out_mem2, stream);

        ASSERT_EQ(out_ptr1.size(), out_ptr2.size());
        size_t diff_count = 0;
        for (size_t i = 0; i < out_ptr1.size(); ++i) {
            if (out_ptr1[i] != out_ptr2[i]) diff_count++;
        }
        ASSERT_EQ(diff_count, 0);
    }
};

using concat_implicit_gpu_onednn_4d_f16 = concat_gpu_4d_implicit_onednn<ov::float16>;
using concat_implicit_gpu_onednn_4d_i8 = concat_gpu_4d_implicit_onednn<int8_t>;

TEST_P(concat_implicit_gpu_onednn_4d_f16, default) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";
    ASSERT_NO_FATAL_FAILURE(test());
}

INSTANTIATE_TEST_SUITE_P(smoke,
                        concat_implicit_gpu_onednn_4d_f16,
                        ::testing::Values(
                            TestParamType_implicit_concat(1, { 16, 16 }, 2, 2, format::b_fs_yx_fsv16, true, false),
                            TestParamType_implicit_concat(1, { 16, 8 }, 2, 2, format::b_fs_yx_fsv16, true, false),
                            TestParamType_implicit_concat(1, { 8, 16 }, 2, 2, format::b_fs_yx_fsv16, true, false),
                            TestParamType_implicit_concat(1, { 16, 16 }, 1, 1, format::b_fs_yx_fsv16, false, false),
                            TestParamType_implicit_concat(1, { 16, 32 }, 9, 9, format::b_fs_yx_fsv16, false, false),
                            TestParamType_implicit_concat(1, { 16, 16 }, 2, 2, format::bfyx, true, false),
                            TestParamType_implicit_concat(1, { 16, 8 }, 2, 2, format::bfyx, true, false),
                            TestParamType_implicit_concat(1, { 8, 16 }, 2, 2, format::bfyx, true, false),
                            TestParamType_implicit_concat(1, { 16, 16 }, 1, 1, format::bfyx, false, false),
                            TestParamType_implicit_concat(1, { 16, 32 }, 9, 9, format::bfyx, false, false),
                            TestParamType_implicit_concat(1, { 16, 16 }, 2, 2, format::byxf, false, false),
                            TestParamType_implicit_concat(1, { 16, 8 }, 2, 2, format::byxf, false, false),
                            TestParamType_implicit_concat(1, { 8, 16 }, 2, 2, format::byxf, false, false),
                            TestParamType_implicit_concat(1, { 16, 16 }, 1, 1, format::byxf, false, false),
                            TestParamType_implicit_concat(1, { 16, 32 }, 9, 9, format::byxf, false, false)
                        ),
                        concat_gpu_implicit::PrintToStringParamName);

TEST_P(concat_implicit_gpu_onednn_4d_i8, default) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";
    ASSERT_NO_FATAL_FAILURE(test());
}

INSTANTIATE_TEST_SUITE_P(smoke,
                        concat_implicit_gpu_onednn_4d_i8,
                        ::testing::Values(
                            TestParamType_implicit_concat(1, { 32, 32 }, 2, 2, format::b_fs_yx_fsv32, true, false),
                            TestParamType_implicit_concat(1, { 32, 8 }, 2, 2, format::b_fs_yx_fsv32, true, false),
                            TestParamType_implicit_concat(1, { 8, 32 }, 2, 2, format::b_fs_yx_fsv32, true, false),
                            TestParamType_implicit_concat(1, { 32, 32 }, 17, 17, format::b_fs_yx_fsv32, false, false),
                            TestParamType_implicit_concat(1, { 32, 32 }, 2, 2, format::bfyx, true, false),
                            TestParamType_implicit_concat(1, { 32, 8 }, 2, 2, format::bfyx, true, false),
                            TestParamType_implicit_concat(1, { 8, 32 }, 2, 2, format::bfyx, false, false),
                            TestParamType_implicit_concat(1, { 32, 32 }, 17, 17, format::bfyx, false, false),
                            TestParamType_implicit_concat(1, { 32, 32 }, 2, 2, format::byxf, false, false),
                            TestParamType_implicit_concat(1, { 32, 8 }, 2, 2, format::byxf, false, false),
                            TestParamType_implicit_concat(1, { 8, 32 }, 2, 2, format::byxf, false, false),
                            TestParamType_implicit_concat(1, { 32, 32 }, 17, 17, format::byxf, false, false)
                        ),
                        concat_gpu_implicit::PrintToStringParamName);

template <typename Type>
struct concat_gpu_4d_explicit : public concat_gpu_implicit {
public:
    cldnn::memory::ptr run_concat_network(std::vector<std::vector<std::vector<std::vector<std::vector<Type>>>>> input, format::type fmt, ExecutionConfig config) {
        auto data_type = ov::element::from<Type>();
        auto& engine = get_test_engine();
        const size_t batch_num = testing::get<0>(GetParam());
        const std::vector<size_t> in_features = testing::get<1>(GetParam()); // only use first element.
        const size_t input_y = testing::get<2>(GetParam());
        const size_t input_x = testing::get<3>(GetParam());
        const bool is_implicit_concat = testing::get<5>(GetParam());
        size_t output_f = in_features[0];

        topology topology;

        std::vector<memory::ptr> in_memory;
        std::vector<primitive_id> input_ids;

        // input0 --- eltwise1 --- concat --- reorder
        //          /            /
        // input1 --            /
        //                     /
        // input2 --- eltwise2 -------------- conv
        //          /
        // input3 --
        for (size_t i = 0; i < 4; i++) {
            auto size = tensor(static_cast<int32_t>(batch_num),
                               static_cast<int32_t>(output_f),
                               static_cast<int32_t>(input_x),
                               static_cast<int32_t>(input_y));
            auto data = input[i];
            auto in_lay = layout(data_type, format::bfyx, size);
            auto data_flat = std::vector<Type>(in_lay.get_linear_size(), 0);

            for (size_t bi = 0; bi < batch_num; ++bi) {
                for (size_t fi = 0; fi < output_f; ++fi) {
                    for (size_t yi = 0; yi < input_y; ++yi) {
                        for (size_t xi = 0; xi < input_x; ++xi) {
                            auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                            auto in_offset = in_lay.get_linear_offset(coords);
                            data_flat[in_offset] = data[bi][fi][yi][xi];
                        }
                    }
                }
            }

            auto in_mem = engine.allocate_memory(in_lay);
            set_values(in_mem, data_flat);
            in_memory.push_back(in_mem);

            topology.add(input_layout("input" + std::to_string(i), in_lay));
            input_ids.push_back("input" + std::to_string(i));
        }

        topology.add(eltwise("eltwise1", {input_info(input_ids[0]), input_info(input_ids[1])}, eltwise_mode::sum));
        topology.add(eltwise("eltwise2", {input_info(input_ids[2]), input_info(input_ids[3])}, eltwise_mode::sum));

        auto weights_lay = cldnn::layout(data_type, cldnn::format::bfyx, tensor(batch(output_f), feature(output_f)));
        auto weights_mem = engine.allocate_memory(weights_lay);
        auto& stream = get_test_stream();
        weights_mem->fill(stream);
        stream.finish();
        {
            cldnn::mem_lock<Type> weights_ptr(weights_mem, stream);
            for (size_t fi = 0; fi < output_f; ++fi) {
                auto coords = tensor(batch(fi), feature(fi), spatial(0, 0, 0, 0));
                auto offset = weights_lay.get_linear_offset(coords);
                weights_ptr[offset] = static_cast<Type>(1.f);
            }
        }
        topology.add(data("weights" , weights_mem));
        topology.add(convolution("conv", input_info("eltwise2"), "weights", "", 1, {1, 1}, {1, 1}, {0, 0}, {0, 0}, false));
        topology.add(concatenation("concat", {input_info("eltwise1"), input_info("eltwise2")}, concat_axis));
        topology.add(reorder("reorder", input_info("concat"), layout(data_types::f32, format::bfyx, {(int32_t)batch_num, (int32_t)(output_f * 2), (int32_t)input_y, (int32_t)input_x})));

        network concat_network(engine, topology, config);
        for (size_t i = 0; i < 4; i++) {
            concat_network.set_input_data(input_ids[i], in_memory[i]);
        }
        auto outputs = concat_network.execute();

        bool concat_opt_enabled = config.get_optimize_data();
        if (concat_opt_enabled)
            concat_opt_enabled = is_implicit_concat;
        bool concat_opt_result = std::static_pointer_cast<concatenation_inst>(concat_network.get_primitive("concat"))->get_node().can_be_optimized();

        EXPECT_EQ(concat_opt_enabled, concat_opt_result);

        return outputs.at("reorder").get_memory();
    }

    std::vector<std::vector<std::vector<std::vector<std::vector<Type>>>>> generate_input() {
        const size_t batch_num = testing::get<0>(GetParam());
        const std::vector<size_t> in_features = testing::get<1>(GetParam());
        const size_t input_y = testing::get<2>(GetParam());
        const size_t input_x = testing::get<3>(GetParam());

        std::vector<std::vector<std::vector<std::vector<std::vector<Type>>>>> inputs(4);
        for (size_t i = 0; i < 4; ++i) {
            inputs[i] = rg.generate_random_4d<Type>(batch_num, in_features[0], input_y, input_x, -1, 1);
        }
        return inputs;
    }

    void test() {
        auto& engine = get_test_engine();
        auto& stream = get_test_stream();
        auto input = generate_input();
        format::type fmt = testing::get<4>(GetParam());

        // implicit concat when batch size is 1.
        ExecutionConfig config1 = get_test_default_config(engine);
        config1.set_property(ov::intel_gpu::optimize_data(true));
        ov::intel_gpu::ImplementationDesc impl = { fmt, std::string(""), impl_types::onednn };
        config1.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"conv", impl}}));
        config1.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"concat", impl}}));

        auto out_mem1 = run_concat_network(input, fmt, config1);
        cldnn::mem_lock<Type> out_ptr1(out_mem1, stream);

        // explicit concat
        ExecutionConfig config2 = get_test_default_config(engine);
        config2.set_property(ov::intel_gpu::optimize_data(false));
        auto out_mem2 = run_concat_network(input, fmt, config2);
        cldnn::mem_lock<Type> out_ptr2(out_mem2, stream);

        ASSERT_EQ(out_ptr1.size(), out_ptr2.size());
        size_t diff_count = 0;
        for (size_t i = 0; i < out_ptr1.size(); ++i) {
            if (out_ptr1[i] != out_ptr2[i]) diff_count++;
        }
        ASSERT_EQ(diff_count, 0);
    }

    void set_concat_axis(size_t axis) {
        concat_axis = axis;
    }

    size_t concat_axis = 1;
};

using concat_no_implicit_gpu_onednn_4d_f16 = concat_gpu_4d_explicit<ov::float16>;
using concat_no_implicit_gpu_onednn_4d_f16_spatial = concat_gpu_4d_explicit<ov::float16>;

TEST_P(concat_no_implicit_gpu_onednn_4d_f16, default) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";
    ASSERT_NO_FATAL_FAILURE(test());
}

INSTANTIATE_TEST_SUITE_P(smoke,
                        concat_no_implicit_gpu_onednn_4d_f16,
                        ::testing::Values(
                            TestParamType_implicit_concat(1, { 16 }, 2, 2, format::b_fs_yx_fsv16, true, false),
                            TestParamType_implicit_concat(2, { 16 }, 2, 2, format::b_fs_yx_fsv16, false, false)
                        ),
                        concat_gpu_implicit::PrintToStringParamName);

TEST_P(concat_no_implicit_gpu_onednn_4d_f16_spatial, default) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";
    set_concat_axis(2);
    ASSERT_NO_FATAL_FAILURE(test());
}

TEST_P(concat_no_implicit_gpu_onednn_4d_f16_spatial, other_spatial) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "Skipping oneDNN concat test: device does not support IMMAD";
    set_concat_axis(3);
    ASSERT_NO_FATAL_FAILURE(test());
}

INSTANTIATE_TEST_SUITE_P(smoke,
                        concat_no_implicit_gpu_onednn_4d_f16_spatial,
                        ::testing::Values(
                            TestParamType_implicit_concat(1, { 16 }, 2, 2, format::b_fs_yx_fsv16, false, false)
                        ),
                        concat_gpu_implicit::PrintToStringParamName);
#endif
// ============================================================================
// Tests for concatenation_gpu_b_fs_yx_fsv32 kernel (int8/uint8, feature axis)
// Forces OCL impl with b_fs_yx_fsv32 format to ensure the optimized kernel
// is selected instead of falling back to ref kernel.
// ============================================================================
using TestParamType_concat_fsv32 = ::testing::tuple<
    size_t,                   // 0 - Batch
    std::vector<size_t>,      // 1 - Input feature sizes
    size_t,                   // 2 - Input Y
    size_t,                   // 3 - Input X
    data_types>;              // 4 - Data type (i8/u8)

struct concat_gpu_b_fs_yx_fsv32_force : public ::testing::TestWithParam<TestParamType_concat_fsv32> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    static std::string PrintToStringParamName(testing::TestParamInfo<TestParamType_concat_fsv32> param_info) {
        auto batch = testing::get<0>(param_info.param);
        auto& feats = testing::get<1>(param_info.param);
        auto y = testing::get<2>(param_info.param);
        auto x = testing::get<3>(param_info.param);
        auto dt = testing::get<4>(param_info.param);
        std::string feat_str;
        for (size_t i = 0; i < feats.size(); i++)
            feat_str += (i ? "_" : "") + std::to_string(feats[i]);
        return "b" + std::to_string(batch) + "_f" + feat_str +
               "_y" + std::to_string(y) + "_x" + std::to_string(x) +
               "_" + ov::element::Type(dt).get_type_name();
    }

    void test() {
        auto& engine = get_test_engine();
        const auto batch_num = testing::get<0>(GetParam());
        const auto& in_features = testing::get<1>(GetParam());
        const auto input_y = testing::get<2>(GetParam());
        const auto input_x = testing::get<3>(GetParam());
        const auto dt = testing::get<4>(GetParam());

        topology topology;
        std::vector<memory::ptr> in_memory;
        std::vector<input_info> input_ids;

        for (size_t i = 0; i < in_features.size(); i++) {
            auto sz = tensor(static_cast<int32_t>(batch_num), static_cast<int32_t>(in_features[i]),
                             static_cast<int32_t>(input_x), static_cast<int32_t>(input_y));
            auto in_lay = layout(dt, format::b_fs_yx_fsv32, sz);
            auto in_mem = engine.allocate_memory(in_lay);
            auto count = static_cast<int>(batch_num * in_features[i] * input_y * input_x);
            if (dt == data_types::i8)
                set_values<int8_t>(in_mem, rg.generate_random_1d<int8_t>(count, -50, 50));
            else
                set_values<uint8_t>(in_mem, rg.generate_random_1d<uint8_t>(count, 0, 200));
            in_memory.push_back(in_mem);
            topology.add(input_layout("input" + std::to_string(i), in_lay));
            input_ids.push_back(input_info("input" + std::to_string(i)));
        }

        topology.add(concatenation("concat", input_ids, 1, dt));
        topology.add(reorder("output", input_info("concat"), format::bfyx, dt));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        ov::intel_gpu::ImplementationDesc impl = { format::b_fs_yx_fsv32, "concatenation_gpu_b_fs_yx_fsv32", impl_types::ocl };
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ { "concat", impl } }));

        network network(engine, topology, config);
        for (size_t i = 0; i < in_features.size(); i++)
            network.set_input_data(input_ids[i].pid, in_memory[i]);

        auto outputs = network.execute();
        auto out_mem = outputs.at("output").get_memory();
        auto out_lay = out_mem->get_layout();
        size_t total_f = 0;
        for (auto f : in_features) total_f += f;
        ASSERT_EQ(out_lay.feature(), static_cast<int>(total_f));

        // Verify element-by-element against inputs read in logical order
        size_t f_offset = 0;
        for (size_t in_i = 0; in_i < in_features.size(); in_i++) {
            for (size_t b = 0; b < batch_num; b++) {
                for (size_t f = 0; f < in_features[in_i]; f++) {
                    for (size_t y = 0; y < input_y; y++) {
                        for (size_t x = 0; x < input_x; x++) {
                            auto in_coords = tensor(batch(b), feature(f), spatial(x, y, 0, 0));
                            auto out_coords = tensor(batch(b), feature(f_offset + f), spatial(x, y, 0, 0));
                            if (dt == data_types::i8) {
                                cldnn::mem_lock<int8_t> in_ptr(in_memory[in_i], get_test_stream());
                                cldnn::mem_lock<int8_t> out_ptr(out_mem, get_test_stream());
                                ASSERT_EQ(in_ptr[in_memory[in_i]->get_layout().get_linear_offset(in_coords)],
                                          out_ptr[out_lay.get_linear_offset(out_coords)])
                                    << " b=" << b << " f=" << f_offset + f << " y=" << y << " x=" << x;
                            } else {
                                cldnn::mem_lock<uint8_t> in_ptr(in_memory[in_i], get_test_stream());
                                cldnn::mem_lock<uint8_t> out_ptr(out_mem, get_test_stream());
                                ASSERT_EQ(in_ptr[in_memory[in_i]->get_layout().get_linear_offset(in_coords)],
                                          out_ptr[out_lay.get_linear_offset(out_coords)])
                                    << " b=" << b << " f=" << f_offset + f << " y=" << y << " x=" << x;
                            }
                        }
                    }
                }
            }
            f_offset += in_features[in_i];
        }
    }
};

TEST_P(concat_gpu_b_fs_yx_fsv32_force, feature_axis) {
    ASSERT_NO_FATAL_FAILURE(test());
}

INSTANTIATE_TEST_SUITE_P(smoke,
    concat_gpu_b_fs_yx_fsv32_force,
    ::testing::Values(
        // Aligned features (all 32-aligned)
        TestParamType_concat_fsv32(1, { 32, 64, 32 }, 2, 2, data_types::i8),
        TestParamType_concat_fsv32(1, { 32, 64, 32 }, 2, 2, data_types::u8),
        // Unaligned features
        TestParamType_concat_fsv32(1, { 24, 48, 17 }, 3, 3, data_types::i8),
        TestParamType_concat_fsv32(1, { 24, 48, 17 }, 3, 3, data_types::u8),
        // Mixed aligned/unaligned, batch > 1
        TestParamType_concat_fsv32(2, { 64, 33, 15 }, 2, 2, data_types::i8),
        TestParamType_concat_fsv32(2, { 64, 33, 15 }, 2, 2, data_types::u8),
        // Single small unaligned input
        TestParamType_concat_fsv32(1, { 3, 5 }, 4, 4, data_types::i8),
        // Large aligned
        TestParamType_concat_fsv32(1, { 64, 64, 64, 64 }, 1, 1, data_types::i8)
    ),
    concat_gpu_b_fs_yx_fsv32_force::PrintToStringParamName);

// f8e4m3 Concat: exercises the f8 in/out path enabled for a quantized KV cache (GroupQueryAttention
// f8e4m3 dynamic Slice+Concat). Uses a dynamic shape (as GQA does) and concatenates two f8 inputs along
// the feature axis; values are exactly representable so the result is exact.
TEST(concat_gpu, dynamic_f8e4m3) {
    auto& engine = get_test_engine();

    layout layout0_dyn = {{1, -1, 2, 2}, data_types::f8e4m3, format::bfyx};
    layout layout1_dyn = {{1, -1, 2, 2}, data_types::f8e4m3, format::bfyx};

    topology topology(input_layout("input0", layout0_dyn),
                      input_layout("input1", layout1_dyn),
                      concatenation("concat", {input_info("input0"), input_info("input1")}, 1, data_types::f8e4m3));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto network = cldnn::network::build_network(engine, topology, config);

    auto input0 = engine.allocate_memory({{1, 1, 2, 2}, data_types::f8e4m3, format::bfyx});
    auto input1 = engine.allocate_memory({{1, 1, 2, 2}, data_types::f8e4m3, format::bfyx});
    set_values<ov::float8_e4m3>(input0, {0.5f, 1.0f, 1.5f, 2.0f});
    set_values<ov::float8_e4m3>(input1, {-0.5f, -1.0f, -1.5f, -2.0f});

    network->set_input_data("input0", input0);
    network->set_input_data("input1", input1);
    auto outputs = network->execute();
    ASSERT_EQ(outputs.begin()->first, "concat");

    auto output_memory = outputs.at("concat").get_memory();
    cldnn::mem_lock<ov::float8_e4m3, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    std::vector<float> expected = {0.5f, 1.0f, 1.5f, 2.0f, -0.5f, -1.0f, -1.5f, -2.0f};
    ASSERT_EQ(output_ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        ASSERT_EQ(expected[i], static_cast<float>(output_ptr[i])) << "i=" << i;
}

// 5D (bfzyx) feature-axis concat and 3-input batch-axis concat, run for both
// BF16 and FP16 (values are exactly representable in both).
class concat_2dtype_gpu_test : public ::testing::TestWithParam<data_types> {
public:
    void set_data(const memory::ptr& mem, const std::vector<float>& vals) const {
        if (GetParam() == data_types::bf16) {
            std::vector<ov::bfloat16> data(vals.begin(), vals.end());
            set_values(mem, data);
        } else {
            std::vector<ov::float16> data(vals.begin(), vals.end());
            set_values(mem, data);
        }
    }
};

static std::string concat_2dtype_test_name(testing::TestParamInfo<data_types> info) {
    return info.param == data_types::bf16 ? "bf16" : "f16";
}

INSTANTIATE_TEST_SUITE_P(smoke, concat_2dtype_gpu_test,
                         ::testing::Values(data_types::bf16, data_types::f16),
                         concat_2dtype_test_name);

// BF16/F16 Concat: 5D (bfzyx) along feature axis
TEST_P(concat_2dtype_gpu_test, feature_axis_5d) {
    const auto dt = GetParam();
    auto& engine = get_test_engine();

    auto input0 = engine.allocate_memory({dt, format::bfzyx, {1, 2, 2, 3, 2}});
    auto input1 = engine.allocate_memory({dt, format::bfzyx, {1, 1, 2, 3, 2}});

    std::vector<float> input0_data;
    std::vector<float> input1_data;
    for (int i = 0; i < 24; ++i) input0_data.push_back(static_cast<float>(i * 0.5f));
    for (int i = 0; i < 12; ++i) input1_data.push_back(static_cast<float>(-(i * 0.5f)));

    set_data(input0, input0_data);
    set_data(input1, input1_data);

    topology topology(
        input_layout("input0", input0->get_layout()),
        input_layout("input1", input1->get_layout()),
        concatenation("concat",
                      {input_info("input0"), input_info("input1")},
                      1,
                      dt),
        reorder("output", input_info("concat"), format::bfzyx, data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "output");

    auto output_memory = outputs.at("output").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    ASSERT_EQ(output_layout.format, format::bfzyx);
    ASSERT_EQ(output_layout.feature(), 3);  // 2 + 1
    ASSERT_EQ(output_layout.batch(), 1);

    for (size_t i = 0; i < input0_data.size(); ++i) {
        ASSERT_EQ(output_ptr[i], input0_data[i])
            << "input0 mismatch at i=" << i;
    }
    for (size_t i = 0; i < input1_data.size(); ++i) {
        ASSERT_EQ(output_ptr[input0_data.size() + i], input1_data[i])
            << "input1 mismatch at i=" << i;
    }
}

// BF16/F16 Concat: 3 inputs along batch axis (axis=0)
TEST_P(concat_2dtype_gpu_test, batch_axis_3_inputs) {
    const auto dt = GetParam();
    auto& engine = get_test_engine();

    auto input0 = engine.allocate_memory({dt, format::bfyx, {2, 4, 3, 3}});
    auto input1 = engine.allocate_memory({dt, format::bfyx, {1, 4, 3, 3}});
    auto input2 = engine.allocate_memory({dt, format::bfyx, {3, 4, 3, 3}});

    std::vector<float> input0_data, input1_data, input2_data;
    for (int i = 0; i < 72; ++i) input0_data.push_back(static_cast<float>(i));
    for (int i = 0; i < 36; ++i) input1_data.push_back(static_cast<float>(-(i + 1)));
    for (int i = 0; i < 108; ++i) input2_data.push_back(static_cast<float>((i + 1) * 0.25f));

    set_data(input0, input0_data);
    set_data(input1, input1_data);
    set_data(input2, input2_data);

    topology topology(
        input_layout("input0", input0->get_layout()),
        input_layout("input1", input1->get_layout()),
        input_layout("input2", input2->get_layout()),
        concatenation("concat",
                      {input_info("input0"), input_info("input1"), input_info("input2")},
                      0,  // batch axis
                      dt),
        reorder("output", input_info("concat"), format::bfyx, data_types::f32)
    );

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input0", input0);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "output");

    auto output_memory = outputs.at("output").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    ASSERT_EQ(output_layout.batch(), 6);  // 2 + 1 + 3
    ASSERT_EQ(output_layout.feature(), 4);

    size_t offset = 0;
    for (auto& src_data : {input0_data, input1_data, input2_data}) {
        for (size_t i = 0; i < src_data.size(); ++i) {
            ASSERT_EQ(output_ptr[offset + i], src_data[i])
                << "Mismatch at offset=" << offset + i;
        }
        offset += src_data.size();
    }
}

namespace {
template <typename T>
void run_dynamic_partial_rope_concat_test(bool is_caching_test, bool with_dynamic_f_padding) {
    auto& engine = get_test_engine();
    const auto dt = ov::element::from<T>();
    constexpr int64_t heads = 8;
    constexpr int64_t rot_dim = 96;
    constexpr int64_t pass_dim = 32;
    constexpr int64_t head_dim = rot_dim + pass_dim;

    padding::DynamicDimsMask dyn_pad_mask = padding::EMPTY_MASK;
    if (with_dynamic_f_padding) {
        dyn_pad_mask[1] = true;
    }
    layout dyn_in0{ov::PartialShape{-1, heads, 1, rot_dim}, dt, format::bfyx, padding({0, 0, 0, 0}, {0, 0, 0, 0}, dyn_pad_mask)};
    layout dyn_in1{ov::PartialShape{-1, heads, 1, pass_dim}, dt, format::bfyx};

    topology topo(
        input_layout("in_rot", dyn_in0),
        input_layout("in_pass", dyn_in1),
        concatenation("concat", {input_info("in_rot"), input_info("in_pass")}, 3, dt));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), is_caching_test);

    for (int64_t batch_len : {int64_t{17}, int64_t{1}}) {
        const ov::Dimension::value_type pad_before_f = with_dynamic_f_padding ? 4 : 0;
        const ov::Dimension::value_type pad_after_f = with_dynamic_f_padding ? 4 : 0;
        const int64_t total_f0 = heads + pad_before_f + pad_after_f;

        padding rt_pad0({0, pad_before_f, 0, 0}, {0, pad_after_f, 0, 0}, dyn_pad_mask);
        auto mem0 = engine.allocate_memory({ov::PartialShape{batch_len, heads, 1, rot_dim}, dt, format::bfyx, rt_pad0});
        auto mem1 = engine.allocate_memory({ov::PartialShape{batch_len, heads, 1, pass_dim}, dt, format::bfyx});

        {
            cldnn::mem_lock<T, mem_lock_type::write> ptr0(mem0, get_test_stream());
            for (size_t i = 0; i < ptr0.size(); ++i) {
                ptr0[i] = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
            }
            for (int64_t b = 0; b < batch_len; ++b) {
                for (int64_t h = 0; h < heads; ++h) {
                    const size_t base = static_cast<size_t>((b * total_f0 + (h + pad_before_f)) * rot_dim);
                    for (int64_t x = 0; x < rot_dim; ++x) {
                        ptr0[base + static_cast<size_t>(x)] =
                            static_cast<T>(static_cast<float>(((b * heads + h) * head_dim + x) % 127) * 0.25f);
                    }
                }
            }
        }
        {
            cldnn::mem_lock<T, mem_lock_type::write> ptr1(mem1, get_test_stream());
            for (int64_t b = 0; b < batch_len; ++b) {
                for (int64_t h = 0; h < heads; ++h) {
                    const size_t base = static_cast<size_t>((b * heads + h) * pass_dim);
                    for (int64_t x = 0; x < pass_dim; ++x) {
                        ptr1[base + static_cast<size_t>(x)] =
                            static_cast<T>(static_cast<float>(((b * heads + h) * head_dim + rot_dim + x) % 127) * 0.25f);
                    }
                }
            }
        }

        net->set_input_data("in_rot", mem0);
        net->set_input_data("in_pass", mem1);
        auto outputs = net->execute();

        auto inst = net->get_primitive("concat");
        ASSERT_NE(inst->get_impl(), nullptr);
        std::istringstream entries(inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries());
        size_t stage_cnt = 0;
        for (std::string kname; entries >> kname;) {
            EXPECT_EQ(kname.rfind("concatenation_gpu_bfyx_opt_", 0), 0u) << "Unexpected kernel entry: " << kname;
            ++stage_cnt;
        }
        EXPECT_EQ(stage_cnt, 1u);

        auto out_mem = outputs.at("concat").get_memory();
        ASSERT_EQ(out_mem->get_layout().get_partial_shape(), (ov::PartialShape{batch_len, heads, 1, head_dim}));

        cldnn::mem_lock<T, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        for (int64_t b = 0; b < batch_len; ++b) {
            for (int64_t h = 0; h < heads; ++h) {
                for (int64_t x = 0; x < head_dim; ++x) {
                    const size_t out_idx = static_cast<size_t>((b * heads + h) * head_dim + x);
                    const T expected = static_cast<T>(static_cast<float>(((b * heads + h) * head_dim + x) % 127) * 0.25f);
                    ASSERT_EQ(out_ptr[out_idx], expected) << "b=" << b << " h=" << h << " x=" << x;
                }
            }
        }
    }
}
}  // namespace

TEST(concat_vec_opt_gpu, dynamic_partial_rope_96_32_f16_and_bf16) {
    run_dynamic_partial_rope_concat_test<ov::float16>(false, false);
    run_dynamic_partial_rope_concat_test<ov::bfloat16>(false, false);
}

TEST(concat_vec_opt_gpu, dynamic_partial_rope_dyn_pad_and_cache_f16) {
    run_dynamic_partial_rope_concat_test<ov::float16>(true, true);
}

TEST(concat_vec_opt_gpu, dynamic_3d_rotary_emb_mode_y_f32) {
    auto& engine = get_test_engine();
    layout dyn_in{ov::PartialShape{-1, 1, 48}, data_types::f32, format::bfyx};

    topology topo(
        input_layout("in0", dyn_in),
        input_layout("in1", dyn_in),
        concatenation("concat", {input_info("in0"), input_info("in1")}, 2, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto net = cldnn::network::build_network(engine, topo, config);
    auto mem0 = engine.allocate_memory({ov::PartialShape{19, 1, 48}, data_types::f32, format::bfyx});
    auto mem1 = engine.allocate_memory({ov::PartialShape{19, 1, 48}, data_types::f32, format::bfyx});
    {
        cldnn::mem_lock<float, mem_lock_type::write> ptr0(mem0, get_test_stream());
        cldnn::mem_lock<float, mem_lock_type::write> ptr1(mem1, get_test_stream());
        for (size_t i = 0; i < ptr0.size(); ++i) {
            ptr0[i] = static_cast<float>(i) * 0.5f;
            ptr1[i] = -static_cast<float>(i) * 0.5f;
        }
    }

    net->set_input_data("in0", mem0);
    net->set_input_data("in1", mem1);
    auto outputs = net->execute();

    auto inst = net->get_primitive("concat");
    std::istringstream entries(inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries());
    size_t stage_cnt = 0;
    for (std::string kname; entries >> kname;) {
        EXPECT_EQ(kname.rfind("concatenation_gpu_bfyx_opt_", 0), 0u) << "Unexpected kernel entry: " << kname;
        ++stage_cnt;
    }
    EXPECT_EQ(stage_cnt, 1u);

    auto out_mem = outputs.at("concat").get_memory();
    ASSERT_EQ(out_mem->get_layout().get_partial_shape(), (ov::PartialShape{19, 1, 96}));
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    for (size_t b = 0; b < 19; ++b) {
        for (size_t y = 0; y < 48; ++y) {
            ASSERT_EQ(out_ptr[b * 96 + y], static_cast<float>(b * 48 + y) * 0.5f);
            ASSERT_EQ(out_ptr[b * 96 + 48 + y], -static_cast<float>(b * 48 + y) * 0.5f);
        }
    }
}

TEST(concat_vec_opt_gpu, dynamic_3_and_4_input_single_kernel_with_cache_f16) {
    auto& engine = get_test_engine();

    // 3-way inner-X concat with mixed vec-4 / vec-8 widths (12 + 20 + 16 = 48 -> VEC_SIZE = 4) + model cache export/import.
    {
        constexpr int64_t heads = 4;
        constexpr int64_t w0 = 12, w1 = 20, w2 = 16;
        constexpr int64_t out_w = w0 + w1 + w2;
        topology topo(
            input_layout("in0", layout{ov::PartialShape{-1, heads, 1, w0}, data_types::f16, format::bfyx}),
            input_layout("in1", layout{ov::PartialShape{-1, heads, 1, w1}, data_types::f16, format::bfyx}),
            input_layout("in2", layout{ov::PartialShape{-1, heads, 1, w2}, data_types::f16, format::bfyx}),
            concatenation("concat", {input_info("in0"), input_info("in1"), input_info("in2")}, 3, data_types::f16));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(false));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), true);

        for (int64_t batch_len : {int64_t{11}, int64_t{1}}) {
            auto mem0 = engine.allocate_memory({ov::PartialShape{batch_len, heads, 1, w0}, data_types::f16, format::bfyx});
            auto mem1 = engine.allocate_memory({ov::PartialShape{batch_len, heads, 1, w1}, data_types::f16, format::bfyx});
            auto mem2 = engine.allocate_memory({ov::PartialShape{batch_len, heads, 1, w2}, data_types::f16, format::bfyx});

            {
                cldnn::mem_lock<ov::float16, mem_lock_type::write> p0(mem0, get_test_stream());
                cldnn::mem_lock<ov::float16, mem_lock_type::write> p1(mem1, get_test_stream());
                cldnn::mem_lock<ov::float16, mem_lock_type::write> p2(mem2, get_test_stream());
                for (int64_t b = 0; b < batch_len; ++b) {
                    for (int64_t h = 0; h < heads; ++h) {
                        const int64_t row = b * heads + h;
                        for (int64_t x = 0; x < w0; ++x) {
                            p0[static_cast<size_t>(row * w0 + x)] = ov::float16(static_cast<float>((row * out_w + x) % 113) * 0.25f);
                        }
                        for (int64_t x = 0; x < w1; ++x) {
                            p1[static_cast<size_t>(row * w1 + x)] = ov::float16(static_cast<float>((row * out_w + w0 + x) % 113) * 0.25f);
                        }
                        for (int64_t x = 0; x < w2; ++x) {
                            p2[static_cast<size_t>(row * w2 + x)] = ov::float16(static_cast<float>((row * out_w + w0 + w1 + x) % 113) * 0.25f);
                        }
                    }
                }
            }

            net->set_input_data("in0", mem0);
            net->set_input_data("in1", mem1);
            net->set_input_data("in2", mem2);
            auto outputs = net->execute();

            auto inst = net->get_primitive("concat");
            std::istringstream entries(inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries());
            size_t stage_cnt = 0;
            for (std::string kname; entries >> kname;) {
                EXPECT_EQ(kname.rfind("concatenation_gpu_bfyx_opt_", 0), 0u) << "Unexpected kernel entry: " << kname;
                ++stage_cnt;
            }
            EXPECT_EQ(stage_cnt, 1u);

            auto out_mem = outputs.at("concat").get_memory();
            ASSERT_EQ(out_mem->get_layout().get_partial_shape(), (ov::PartialShape{batch_len, heads, 1, out_w}));
            cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
            for (int64_t row = 0; row < batch_len * heads; ++row) {
                for (int64_t x = 0; x < out_w; ++x) {
                    const ov::float16 expected(static_cast<float>((row * out_w + x) % 113) * 0.25f);
                    ASSERT_EQ(out_ptr[static_cast<size_t>(row * out_w + x)], expected) << "row=" << row << " x=" << x;
                }
            }
        }
    }

    // 4-way dynamic FEATURE-axis concat (including a runtime zero-feature input -> per-input vectorized path
    // so stateless_kv / kv_cache dynamic-concat-axis callers retain per-input sub-kernels).
    {
        constexpr int64_t width = 16;
        layout dyn_lay{ov::PartialShape{-1, -1, 1, width}, data_types::f16, format::bfyx};
        topology topo(
            input_layout("in0", dyn_lay),
            input_layout("in1", dyn_lay),
            input_layout("in2", dyn_lay),
            input_layout("in3", dyn_lay),
            concatenation("concat", {input_info("in0"), input_info("in1"), input_info("in2"), input_info("in3")}, 1, data_types::f16));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(false));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        auto net = cldnn::network::build_network(engine, topo, config);

        for (const auto& f_sizes : {std::array<int64_t, 4>{3, 5, 2, 6}, std::array<int64_t, 4>{3, 0, 2, 4}}) {
            constexpr int64_t batch_len = 3;
            const int64_t total_f = f_sizes[0] + f_sizes[1] + f_sizes[2] + f_sizes[3];
            size_t expected_stages = 0;
            std::array<memory::ptr, 4> mems;
            for (size_t i = 0; i < 4; ++i) {
                mems[i] = engine.allocate_memory({ov::PartialShape{batch_len, f_sizes[i], 1, width}, data_types::f16, format::bfyx});
                if (f_sizes[i] > 0) {
                    ++expected_stages;
                    cldnn::mem_lock<ov::float16, mem_lock_type::write> ptr(mems[i], get_test_stream());
                    for (int64_t b = 0; b < batch_len; ++b) {
                        for (int64_t f = 0; f < f_sizes[i]; ++f) {
                            for (int64_t x = 0; x < width; ++x) {
                                ptr[static_cast<size_t>((b * f_sizes[i] + f) * width + x)] =
                                    ov::float16(static_cast<float>((i + 1) * 100 + b * 17 + f * 3 + x) * 0.125f);
                            }
                        }
                    }
                }
                net->set_input_data("in" + std::to_string(i), mems[i]);
            }

            auto outputs = net->execute();
            auto inst = net->get_primitive("concat");
            std::istringstream entries(inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries());
            size_t stage_cnt = 0;
            for (std::string kname; entries >> kname;) {
                EXPECT_EQ(kname.rfind("concatenation_gpu_bfyx_opt_", 0), 0u) << "Unexpected kernel entry: " << kname;
                ++stage_cnt;
            }
            EXPECT_EQ(stage_cnt, expected_stages);

            auto out_mem = outputs.at("concat").get_memory();
            ASSERT_EQ(out_mem->get_layout().get_partial_shape(), (ov::PartialShape{batch_len, total_f, 1, width}));
            cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
            for (int64_t b = 0; b < batch_len; ++b) {
                int64_t f_prefix = 0;
                for (size_t i = 0; i < 4; ++i) {
                    for (int64_t f = 0; f < f_sizes[i]; ++f) {
                        for (int64_t x = 0; x < width; ++x) {
                            const ov::float16 expected(static_cast<float>((i + 1) * 100 + b * 17 + f * 3 + x) * 0.125f);
                            ASSERT_EQ(out_ptr[static_cast<size_t>((b * total_f + f_prefix + f) * width + x)], expected);
                        }
                    }
                    f_prefix += f_sizes[i];
                }
            }
        }
    }
}

TEST(concat_vec_opt_gpu, mixed_dtype_and_5_input_per_input_fallback) {
    auto& engine = get_test_engine();

    // Mixed u8 + i8 -> f16 must use per-input fallback (2 dispatches of concatenation_gpu_bfyx_opt_).
    {
        topology topo(
            input_layout("in0", layout{ov::PartialShape{-1, 2, 1, 16}, data_types::u8, format::bfyx}),
            input_layout("in1", layout{ov::PartialShape{-1, 2, 1, 16}, data_types::i8, format::bfyx}),
            concatenation("concat", {input_info("in0"), input_info("in1")}, 3, data_types::f16));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(false));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), true);
        auto mem0 = engine.allocate_memory({ov::PartialShape{3, 2, 1, 16}, data_types::u8, format::bfyx});
        auto mem1 = engine.allocate_memory({ov::PartialShape{3, 2, 1, 16}, data_types::i8, format::bfyx});
        {
            cldnn::mem_lock<uint8_t, mem_lock_type::write> p0(mem0, get_test_stream());
            cldnn::mem_lock<int8_t, mem_lock_type::write> p1(mem1, get_test_stream());
            for (size_t i = 0; i < p0.size(); ++i) {
                p0[i] = static_cast<uint8_t>(i % 200);
                p1[i] = static_cast<int8_t>(-static_cast<int>(i % 100));
            }
        }

        net->set_input_data("in0", mem0);
        net->set_input_data("in1", mem1);
        auto outputs = net->execute();

        auto inst = net->get_primitive("concat");
        std::istringstream entries(inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries());
        size_t stage_cnt = 0;
        for (std::string kname; entries >> kname;) {
            EXPECT_EQ(kname.rfind("concatenation_gpu_bfyx_opt_", 0), 0u) << "Unexpected kernel entry: " << kname;
            ++stage_cnt;
        }
        EXPECT_EQ(stage_cnt, 2u);

        auto out_mem = outputs.at("concat").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        for (size_t row = 0; row < 6; ++row) {
            for (size_t x = 0; x < 16; ++x) {
                ASSERT_EQ(out_ptr[row * 32 + x], ov::float16(static_cast<float>((row * 16 + x) % 200)));
                ASSERT_EQ(out_ptr[row * 32 + 16 + x], ov::float16(-static_cast<float>((row * 16 + x) % 100)));
            }
        }
    }

    // 5 inputs (> 4) must cleanly fall back to per-input GetCommonKernelsData (5 dispatches).
    {
        topology topo;
        std::vector<input_info> in_infos;
        for (size_t i = 0; i < 5; ++i) {
            const std::string name = "in" + std::to_string(i);
            topo.add(input_layout(name, layout{ov::PartialShape{-1, 2, 1, 16}, data_types::f16, format::bfyx}));
            in_infos.emplace_back(name);
        }
        topo.add(concatenation("concat", in_infos, 3, data_types::f16));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(false));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        auto net = cldnn::network::build_network(engine, topo, config);
        std::array<memory::ptr, 5> mems;
        for (size_t i = 0; i < 5; ++i) {
            mems[i] = engine.allocate_memory({ov::PartialShape{2, 2, 1, 16}, data_types::f16, format::bfyx});
            cldnn::mem_lock<ov::float16, mem_lock_type::write> ptr(mems[i], get_test_stream());
            for (size_t k = 0; k < ptr.size(); ++k) {
                ptr[k] = ov::float16(static_cast<float>(i * 50 + k) * 0.5f);
            }
            net->set_input_data("in" + std::to_string(i), mems[i]);
        }

        auto outputs = net->execute();
        auto inst = net->get_primitive("concat");
        std::istringstream entries(inst->get_impl()->get_kernels_dump_info(*inst->get_impl_params()).get_entries());
        size_t stage_cnt = 0;
        for (std::string kname; entries >> kname;) {
            EXPECT_EQ(kname.rfind("concatenation_gpu_bfyx_opt_", 0), 0u) << "Unexpected kernel entry: " << kname;
            ++stage_cnt;
        }
        EXPECT_EQ(stage_cnt, 5u);

        auto out_mem = outputs.at("concat").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        for (size_t row = 0; row < 4; ++row) {
            for (size_t i = 0; i < 5; ++i) {
                for (size_t x = 0; x < 16; ++x) {
                    const ov::float16 expected(static_cast<float>(i * 50 + row * 16 + x) * 0.5f);
                    ASSERT_EQ(out_ptr[row * 80 + i * 16 + x], expected);
                }
            }
        }
    }
}
