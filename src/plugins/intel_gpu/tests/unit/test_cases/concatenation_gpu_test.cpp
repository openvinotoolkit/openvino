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
#include <cmath>
#include <iostream>
#include <iomanip>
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

// bf16 differs from f16, and u8 differs from i8, only by the JIT type string (same element size, no
// type-specific kernel code), so a subset of the full grid is enough. It keeps feature sizes that are aligned and unaligned to the
// 16/32 blocks in the first and second input, both Y/X variants, and 3 and 4 inputs.
static const auto concat_gpu_reduced_params = ::testing::Values(
    TestParamType_concat(2, { 2, 15 }, 2, 1, false),
    TestParamType_concat(2, { 2, 32 }, 2, 1, false),
    TestParamType_concat(2, { 2, 37 }, 2, 1, false),
    TestParamType_concat(2, { 2, 65 }, 2, 1, false),
    TestParamType_concat(2, { 31, 2 }, 2, 1, false),
    TestParamType_concat(2, { 64, 2 }, 2, 1, false),
    TestParamType_concat(2, { 2, 31 }, 1, 2, false),
    TestParamType_concat(2, { 2, 64 }, 1, 2, false),
    TestParamType_concat(2, { 75, 2 }, 1, 2, false),
    TestParamType_concat(2, { 32, 32 }, 1, 1, false),
    TestParamType_concat(2, { 2, 2, 2 }, 1, 1, false),
    TestParamType_concat(2, { 2, 32, 2 }, 1, 1, false),
    TestParamType_concat(2, { 31, 32, 32 }, 1, 1, false),
    TestParamType_concat(2, { 33, 3, 33 }, 1, 1, false),
    TestParamType_concat(2, { 64, 64, 64, 64 }, 1, 1, false)
);

TEST_P(concat_gpu_4d_u8, b_fs_yx_fsv32) {
    ASSERT_NO_FATAL_FAILURE(test(format::b_fs_yx_fsv32));
}

INSTANTIATE_TEST_SUITE_P(smoke_low_precision,
                        concat_gpu_4d_u8,
                        concat_gpu_reduced_params,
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
                        concat_gpu_reduced_params,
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

// Feature offsets 32/48/49 are not 16-aligned, so the blocked concat cannot be done in place and its kernel runs.
TEST(concat_gpu_dynamic, shape_agnostic_fsv16_misaligned_features_f16) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const std::vector<int64_t> features = {32, 16, 1, 1};

    topology topology;
    std::vector<input_info> concat_inputs;
    for (size_t i = 0; i < features.size(); ++i) {
        const auto id = "input" + std::to_string(i);
        topology.add(input_layout(id, layout{ov::PartialShape{1, features[i], -1}, data_types::f16, format::bfyx}));
        concat_inputs.emplace_back(id);
    }
    topology.add(concatenation("concat", concat_inputs, 1, data_types::f16));
    topology.add(reorder("out", input_info("concat"), format::bfyx, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"concat", {format::b_fs_yx_fsv16, "", impl_types::any}}}));
    network network(engine, topology, config);

    // A new length runs the shape-agnostic impl and queues a static impl in the background, which the same length
    // runs once it is compiled.
    std::vector<int64_t> seen_lengths;
    for (int64_t len : {5, 9, 3, 5}) {
        std::vector<std::vector<ov::float16>> input_data;
        for (size_t i = 0; i < features.size(); ++i) {
            auto input = engine.allocate_memory(layout{ov::PartialShape{1, features[i], len}, data_types::f16, format::bfyx});
            input_data.push_back(rg.generate_random_1d<ov::float16>(input->count(), -8, 8));
            set_values(input, input_data.back());
            network.set_input_data("input" + std::to_string(i), input);
        }

        auto run = [&](bool expect_shape_agnostic) {
            auto outputs = network.execute();
            auto output = outputs.at("out").get_memory();
            auto impl = network.get_primitive("concat")->get_impl();
            ASSERT_NE(impl, nullptr);
            ASSERT_EQ(impl->is_dynamic(), expect_shape_agnostic) << "len " << len;
            if (expect_shape_agnostic) {
                ASSERT_EQ(impl->get_kernel_name(), "concatenation_gpu_ref");
            }

            ASSERT_EQ(outputs.at("out").get_layout().get_partial_shape(), (ov::PartialShape{1, 50, len}));
            cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
            size_t offset = 0;
            for (const auto& src : input_data) {
                for (size_t i = 0; i < src.size(); ++i) {
                    ASSERT_EQ(output_ptr[offset + i], src[i]) << "len " << len << ", offset " << offset + i;
                }
                offset += src.size();
            }
        };

        const bool new_length = std::find(seen_lengths.begin(), seen_lengths.end(), len) == seen_lengths.end();
        seen_lengths.push_back(len);
        ASSERT_NO_FATAL_FAILURE(run(new_length));
        if (new_length) {
            network.get_program()->get_compilation_context().wait_all();
            ASSERT_NO_FATAL_FAILURE(run(false));
        }
    }
}

// 5D feature-axis concat through a forced kernel (blocked fsv16 or channels-last), including
// channel splits that are not multiples of 16; the result must equal the plain bfzyx concat.
struct concat_5d_forced_params {
    data_types dt;
    format fmt;
    std::string kernel;
    std::vector<size_t> features;
    ov::Shape spatial;  // z, y, x
    size_t batch;
};

class concat_5d_forced_kernel_test : public ::testing::TestWithParam<concat_5d_forced_params> {};

TEST_P(concat_5d_forced_kernel_test, run) {
    const auto p = GetParam();
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    topology topo;
    std::vector<input_info> concat_inputs;
    std::vector<std::vector<float>> data;
    std::vector<memory::ptr> mems;
    size_t total_f = 0;
    for (size_t i = 0; i < p.features.size(); ++i) {
        const ov::Shape shape{p.batch, p.features[i], p.spatial[0], p.spatial[1], p.spatial[2]};
        const layout l{ov::PartialShape(shape), p.dt, format::bfzyx};
        auto vals = rg.generate_random_1d<float>(ov::shape_size(shape), -8.f, 8.f);
        auto mem = engine.allocate_memory(l);
        if (p.dt == data_types::f16) {
            std::vector<ov::float16> h(vals.begin(), vals.end());
            set_values(mem, h);
            for (size_t k = 0; k < vals.size(); ++k)
                vals[k] = static_cast<float>(h[k]);
        } else {
            set_values(mem, vals);
        }
        const std::string in_id = "input" + std::to_string(i);
        const std::string re_id = "to_fmt" + std::to_string(i);
        topo.add(input_layout(in_id, l));
        topo.add(reorder(re_id, input_info(in_id), p.fmt, p.dt));
        concat_inputs.emplace_back(re_id);
        data.push_back(std::move(vals));
        mems.push_back(mem);
        total_f += p.features[i];
    }
    topo.add(concatenation("concat", concat_inputs, 1));
    topo.add(reorder("out", input_info("concat"), format::bfzyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    // Forcing an impl re-enables optimize_data; an output concat is never fused in place.
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"concat", "out"}));
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"concat", {p.fmt, p.kernel, impl_types::ocl}}}));
    network net(engine, topo, config);
    for (size_t i = 0; i < mems.size(); ++i)
        net.set_input_data("input" + std::to_string(i), mems[i]);
    const auto concat_inst = net.get_primitive("concat");
    const auto kernel_name = concat_inst->get_impl()->get_kernel_name();
    ASSERT_EQ(kernel_name.find(p.kernel), 0u) << "selected kernel: " << kernel_name;

    auto output = net.execute().at("out").get_memory();
    mem_lock<float> out(output, get_test_stream());

    const size_t S = ov::shape_size(p.spatial);
    for (size_t b = 0; b < p.batch; ++b) {
        size_t f_out = 0;
        for (size_t i = 0; i < p.features.size(); ++i) {
            for (size_t f = 0; f < p.features[i]; ++f, ++f_out) {
                for (size_t s = 0; s < S; ++s) {
                    const float ref = data[i][(b * p.features[i] + f) * S + s];
                    ASSERT_EQ(out[(b * total_f + f_out) * S + s], ref) << "input " << i << " f " << f << " s " << s;
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(concat_5d_forced_kernel, concat_5d_forced_kernel_test,
    ::testing::Values(
        concat_5d_forced_params{data_types::f16, format::b_fs_zyx_fsv16, "concatenation_gpu_blocked", {32, 24}, {6, 10, 8}, 1},
        concat_5d_forced_params{data_types::f16, format::b_fs_zyx_fsv16, "concatenation_gpu_blocked", {8, 8}, {5, 7, 9}, 2},
        concat_5d_forced_params{data_types::f32, format::b_fs_zyx_fsv16, "concatenation_gpu_blocked", {16, 5, 19}, {3, 4, 6}, 1},
        // Misaligned full_write path (>= 32 channels after offset 8); TILE_XY=2 tiles cross Y/Z boundaries
        concat_5d_forced_params{data_types::f16, format::b_fs_zyx_fsv16, "concatenation_gpu_blocked", {8, 32}, {6, 3, 3}, 2},
        concat_5d_forced_params{data_types::f32, format::b_fs_zyx_fsv16, "concatenation_gpu_blocked", {8, 32}, {6, 3, 3}, 2},
        concat_5d_forced_params{data_types::f16, format::bzyxf, "concatenation_gpu_channels_last", {8, 8}, {6, 10, 8}, 1},
        concat_5d_forced_params{data_types::f16, format::bzyxf, "concatenation_gpu_channels_last", {3, 5, 2}, {5, 7, 9}, 2},
        concat_5d_forced_params{data_types::f32, format::bzyxf, "concatenation_gpu_channels_last", {16, 1}, {4, 4, 4}, 1},
        // more than 4 inputs: one kernel per input
        concat_5d_forced_params{data_types::f16, format::bzyxf, "concatenation_gpu_channels_last", {3, 5, 2, 8, 4}, {3, 5, 7}, 2}));

// 5D bzyxf concat without a forced kernel. Feature-axis concat must take concatenation_gpu_channels_last;
// other axes are outside that kernel, so f16 must stay on oneDNN where available, and f32 (no oneDNN concat)
// must not be left in bzyxf without a kernel.
struct concat_5d_bzyxf_params {
    data_types dt;
    int64_t axis;
    std::vector<ov::Shape> shapes;
    bool force_bzyxf;
    bool relu = false;
    bool pad_input0 = false;
};

class concat_5d_bzyxf_impl_test : public ::testing::TestWithParam<concat_5d_bzyxf_params> {};

TEST_P(concat_5d_bzyxf_impl_test, run) {
    const auto p = GetParam();
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const size_t axis = static_cast<size_t>(p.axis);
#ifdef ENABLE_ONEDNN_FOR_GPU
    const bool onednn_concat = p.dt == data_types::f16 && engine.get_device_info().supports_immad;
#else
    const bool onednn_concat = false;
#endif
    // Without oneDNN no kernel takes a non-feature-axis bzyxf concat, so only force it where one exists.
    const bool force_bzyxf = p.force_bzyxf && (axis == 1 || onednn_concat);

    topology topo;
    std::vector<input_info> concat_inputs;
    std::vector<std::vector<float>> data;
    std::vector<memory::ptr> mems;
    ov::Shape out_shape = p.shapes[0];
    out_shape[axis] = 0;
    for (size_t i = 0; i < p.shapes.size(); ++i) {
        const layout l{ov::PartialShape(p.shapes[i]), p.dt, format::bfzyx};
        auto vals = rg.generate_random_1d<float>(ov::shape_size(p.shapes[i]), -8.f, 8.f);
        auto mem = engine.allocate_memory(l);
        if (p.dt == data_types::f16) {
            std::vector<ov::float16> h(vals.begin(), vals.end());
            set_values(mem, h);
            for (size_t k = 0; k < vals.size(); ++k)
                vals[k] = static_cast<float>(h[k]);
        } else {
            set_values(mem, vals);
        }
        const std::string in_id = "input" + std::to_string(i);
        const std::string re_id = "to_fmt" + std::to_string(i);
        topo.add(input_layout(in_id, l));
        if (i == 0 && p.pad_input0) {
            topo.add(reorder(re_id, input_info(in_id),
                             layout{ov::PartialShape(p.shapes[i]), p.dt, format::bzyxf, padding({0, 0, 0, 0, 1}, {0, 0, 0, 0, 1})}));
        } else {
            topo.add(reorder(re_id, input_info(in_id), format::bzyxf, p.dt));
        }
        concat_inputs.emplace_back(re_id);
        data.push_back(std::move(vals));
        mems.push_back(mem);
        out_shape[axis] += p.shapes[i][axis];
    }
    topo.add(concatenation("concat", concat_inputs, p.axis));
    if (p.relu) {
        topo.add(activation("act", input_info("concat"), activation_func::relu));
        topo.add(reorder("out", input_info("act"), format::bfzyx, data_types::f32));
    } else {
        topo.add(reorder("out", input_info("concat"), format::bfzyx, data_types::f32));
    }

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    // Activation is fused into concat only on the non-oneDNN path (out-of-order queue or no IMAD).
    if (p.relu) {
        config.set_user_property(ov::intel_gpu::use_onednn(false));
        config.set_property(ov::intel_gpu::queue_type(QueueTypes::out_of_order));
    }
    config.set_property(ov::intel_gpu::custom_outputs(p.relu ? std::vector<std::string>{"out"}
                                                             : std::vector<std::string>{"concat", "out"}));
    if (force_bzyxf) {
        config.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{{"concat", {format::bzyxf, "", impl_types::any}}}));
    }
    network net(engine, topo, config);
    for (size_t i = 0; i < mems.size(); ++i)
        net.set_input_data("input" + std::to_string(i), mems[i]);

    const auto impl = net.get_primitive("concat")->get_impl();
    ASSERT_NE(impl, nullptr);
    if (axis == 1 && !p.pad_input0) {
        ASSERT_EQ(impl->get_kernel_name().find("concatenation_gpu_channels_last"), 0u)
            << "selected kernel: " << impl->get_kernel_name();
    } else if (onednn_concat && !p.pad_input0) {
        ASSERT_TRUE(impl->is_onednn()) << "selected kernel: " << impl->get_kernel_name();
    } else {
        ASSERT_NE(net.get_primitive("concat")->get_output_layout().format, format::bzyxf)
            << "selected kernel: " << impl->get_kernel_name();
    }
    if (p.relu) {
        ASSERT_TRUE(net.get_primitive("concat")->get_node().has_fused_primitives());
    }

    auto output = net.execute().at("out").get_memory();
    mem_lock<float> out(output, get_test_stream());

    const auto out_strides = ov::row_major_strides(out_shape);
    for (size_t o = 0; o < ov::shape_size(out_shape); ++o) {
        std::vector<size_t> c(5);
        for (size_t k = 0; k < 5; ++k)
            c[k] = (o / out_strides[k]) % out_shape[k];
        size_t i = 0;
        while (c[axis] >= p.shapes[i][axis]) {
            c[axis] -= p.shapes[i][axis];
            ++i;
        }
        const auto in_strides = ov::row_major_strides(p.shapes[i]);
        size_t in_idx = 0;
        for (size_t k = 0; k < 5; ++k)
            in_idx += c[k] * in_strides[k];
        const float ref = p.relu ? std::max(data[i][in_idx], 0.f) : data[i][in_idx];
        ASSERT_EQ(out[o], ref) << "output index " << o;
    }
}

INSTANTIATE_TEST_SUITE_P(concat_5d_bzyxf_impl, concat_5d_bzyxf_impl_test,
    ::testing::Values(
        concat_5d_bzyxf_params{data_types::f16, 1, {{1, 8, 4, 6, 5}, {1, 8, 4, 6, 5}}, true},
        concat_5d_bzyxf_params{data_types::f16, 0, {{1, 8, 4, 6, 5}, {2, 8, 4, 6, 5}}, true},
        concat_5d_bzyxf_params{data_types::f16, 2, {{1, 8, 4, 6, 5}, {1, 8, 3, 6, 5}}, true},
        concat_5d_bzyxf_params{data_types::f16, 4, {{1, 8, 4, 6, 5}, {1, 8, 4, 6, 7}}, true},
        concat_5d_bzyxf_params{data_types::f32, 1, {{1, 8, 4, 6, 5}, {1, 3, 4, 6, 5}}, true},
        concat_5d_bzyxf_params{data_types::f32, 0, {{1, 8, 4, 6, 5}, {2, 8, 4, 6, 5}}, false},
        concat_5d_bzyxf_params{data_types::f32, 3, {{1, 8, 4, 6, 5}, {1, 8, 4, 2, 5}}, false},
        concat_5d_bzyxf_params{data_types::f16, 1, {{1, 8, 4, 6, 5}, {1, 8, 4, 6, 5}}, true, true},
        concat_5d_bzyxf_params{data_types::f16, 1, {{1, 8, 4, 6, 5}, {1, 3, 4, 6, 5}}, true, true},
        concat_5d_bzyxf_params{data_types::f32, 1, {{1, 8, 4, 6, 5}, {1, 3, 4, 6, 5}}, true, true},
        concat_5d_bzyxf_params{data_types::f16, 1, {{1, 8, 4, 6, 5}, {1, 4, 4, 6, 5}, {1, 8, 4, 6, 5}, {1, 2, 4, 6, 5}, {1, 8, 4, 6, 5}}, true, true},
        concat_5d_bzyxf_params{data_types::f16, 1, {{1, 0, 4, 6, 5}, {1, 8, 4, 6, 5}}, true},
        concat_5d_bzyxf_params{data_types::f32, 1, {{1, 8, 4, 6, 5}, {1, 0, 4, 6, 5}, {1, 3, 4, 6, 5}}, true},
        // padded input is outside concatenation_gpu_channels_last and f32 has no oneDNN concat: falls back to planar
        concat_5d_bzyxf_params{data_types::f32, 1, {{1, 8, 4, 6, 5}, {1, 3, 4, 6, 5}}, false, false, true}));

// concatenation_gpu_channels_last needs matching input/output types: a following f16->f32 convert must not be folded
// into a bzyxf concat, and mixed-type inputs must still get a working layout, all without forcing an implementation.
TEST(concat_5d_bzyxf_impl, mixed_types_not_forced) {
    auto& engine = get_test_engine();
    const std::vector<ov::Shape> shapes = {{1, 8, 4, 6, 5}, {1, 3, 4, 6, 5}};
    const ov::Shape out_shape = {1, 11, 4, 6, 5};

    for (bool mixed_inputs : {false, true}) {
        topology topo;
        std::vector<input_info> concat_inputs;
        std::vector<std::vector<float>> data;
        std::vector<memory::ptr> mems;
        for (size_t i = 0; i < shapes.size(); ++i) {
            const auto dt = (mixed_inputs && i == 1) ? data_types::f32 : data_types::f16;
            const layout l{ov::PartialShape(shapes[i]), dt, format::bfzyx};
            std::vector<float> vals(ov::shape_size(shapes[i]));
            for (size_t k = 0; k < vals.size(); ++k)
                vals[k] = static_cast<float>(static_cast<int>((k * 7 + i) % 17) - 8);
            auto mem = engine.allocate_memory(l);
            if (dt == data_types::f16)
                set_values(mem, std::vector<ov::float16>(vals.begin(), vals.end()));
            else
                set_values(mem, vals);
            topo.add(input_layout("input" + std::to_string(i), l));
            topo.add(reorder("to_fmt" + std::to_string(i), input_info("input" + std::to_string(i)), format::bzyxf, dt));
            concat_inputs.emplace_back("to_fmt" + std::to_string(i));
            data.push_back(std::move(vals));
            mems.push_back(mem);
        }
        if (mixed_inputs) {
            topo.add(concatenation("concat", concat_inputs, 1, data_types::f32));
            topo.add(reorder("out", input_info("concat"), format::bfzyx, data_types::f32));
        } else {
            topo.add(concatenation("concat", concat_inputs, 1));
            topo.add(reorder("cvt", input_info("concat"), format::bzyxf, data_types::f32));
            topo.add(reorder("out", input_info("cvt"), format::bfzyx, data_types::f32));
        }

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        network net(engine, topo, config);
        for (size_t i = 0; i < mems.size(); ++i)
            net.set_input_data("input" + std::to_string(i), mems[i]);

        auto output = net.execute().at("out").get_memory();
        mem_lock<float> out(output, get_test_stream());
        const size_t spatial = 4 * 6 * 5;
        for (size_t f = 0; f < out_shape[1]; ++f) {
            const size_t i = f < shapes[0][1] ? 0 : 1;
            const size_t fi = i == 0 ? f : f - shapes[0][1];
            for (size_t s = 0; s < spatial; ++s)
                ASSERT_EQ(out[f * spatial + s], data[i][fi * spatial + s])
                    << "mixed_inputs=" << mixed_inputs << " f=" << f << " s=" << s;
        }
    }
}

// A bzyxf runtime input concatenated with a bfzyx runtime input or constant must fall back, not fail to compile.
TEST(concat_5d_bzyxf_impl, mixed_layouts_not_forced) {
    auto& engine = get_test_engine();
    const std::vector<ov::Shape> shapes = {{1, 8, 4, 6, 5}, {1, 3, 4, 6, 5}};
    const ov::Shape out_shape = {1, 11, 4, 6, 5};
    const size_t spatial = 4 * 6 * 5;

    for (bool const_input : {false, true}) {
        for (bool optimize : {false, true}) {
            topology topo;
            std::vector<std::vector<float>> ref;
            std::vector<memory::ptr> mems;
            for (size_t i = 0; i < shapes.size(); ++i) {
                const layout l{ov::PartialShape(shapes[i]), data_types::f32, format::bfzyx};
                std::vector<float> vals(ov::shape_size(shapes[i]));
                for (size_t k = 0; k < vals.size(); ++k)
                    vals[k] = static_cast<float>(static_cast<int>((k * 7 + i) % 17) - 8);
                auto mem = engine.allocate_memory(l);
                set_values(mem, vals);
                ref.push_back(std::move(vals));
                mems.push_back(mem);
            }
            topo.add(input_layout("input0", mems[0]->get_layout()));
            topo.add(reorder("to_fmt0", input_info("input0"), format::bzyxf, data_types::f32));
            if (const_input)
                topo.add(data("input1", mems[1]));
            else
                topo.add(input_layout("input1", mems[1]->get_layout()));
            topo.add(concatenation("concat", {input_info("to_fmt0"), input_info("input1")}, 1));
            topo.add(reorder("out", input_info("concat"), format::bfzyx, data_types::f32));

            ExecutionConfig config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::optimize_data(optimize));
            network net(engine, topo, config);
            net.set_input_data("input0", mems[0]);
            if (!const_input)
                net.set_input_data("input1", mems[1]);

            auto output = net.execute().at("out").get_memory();
            mem_lock<float> out(output, get_test_stream());
            for (size_t f = 0; f < out_shape[1]; ++f) {
                const size_t i = f < shapes[0][1] ? 0 : 1;
                const size_t fi = i == 0 ? f : f - shapes[0][1];
                for (size_t s = 0; s < spatial; ++s)
                    ASSERT_EQ(out[f * spatial + s], ref[i][fi * spatial + s])
                        << "const_input=" << const_input << " optimize=" << optimize << " f=" << f << " s=" << s;
            }
        }
    }
}

// Two concats share a bzyxf reorder; the one falling back to a bfzyx constant's format must not retarget it.
TEST(concat_5d_bzyxf_impl, shared_reorder_with_constant_fallback) {
    auto& engine = get_test_engine();
    const std::vector<ov::Shape> shapes = {{1, 8, 4, 6, 5}, {1, 3, 4, 6, 5}};
    const ov::Shape out_shape = {1, 11, 4, 6, 5};
    const size_t spatial = 4 * 6 * 5;

    for (bool const_concat_first : {false, true}) {
        for (bool optimize : {false, true}) {
            std::vector<std::vector<float>> ref;
            std::vector<memory::ptr> mems;
            for (size_t i = 0; i < shapes.size(); ++i) {
                const layout l{ov::PartialShape(shapes[i]), data_types::f32, format::bfzyx};
                std::vector<float> vals(ov::shape_size(shapes[i]));
                for (size_t k = 0; k < vals.size(); ++k)
                    vals[k] = static_cast<float>(static_cast<int>((k * 7 + i) % 17) - 8);
                auto mem = engine.allocate_memory(l);
                set_values(mem, vals);
                ref.push_back(std::move(vals));
                mems.push_back(mem);
            }
            auto const_mem = engine.allocate_memory(mems[1]->get_layout());
            set_values(const_mem, ref[1]);

            topology topo;
            topo.add(input_layout("input0", mems[0]->get_layout()));
            topo.add(input_layout("input1", mems[1]->get_layout()));
            topo.add(data("const1", const_mem));
            topo.add(reorder("to_fmt0", input_info("input0"), format::bzyxf, data_types::f32));
            topo.add(reorder("to_fmt1", input_info("input1"), format::bzyxf, data_types::f32));
            auto add_runtime_concat = [&] {
                topo.add(concatenation("concat_rt", {input_info("to_fmt0"), input_info("to_fmt1")}, 1));
                topo.add(reorder("out_rt", input_info("concat_rt"), format::bfzyx, data_types::f32));
            };
            auto add_const_concat = [&] {
                topo.add(concatenation("concat_const", {input_info("to_fmt0"), input_info("const1")}, 1));
                topo.add(reorder("out_const", input_info("concat_const"), format::bfzyx, data_types::f32));
            };
            if (const_concat_first) {
                add_const_concat();
                add_runtime_concat();
            } else {
                add_runtime_concat();
                add_const_concat();
            }

            ExecutionConfig config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::optimize_data(optimize));
            network net(engine, topo, config);
            net.set_input_data("input0", mems[0]);
            net.set_input_data("input1", mems[1]);

            auto outputs = net.execute();
            for (const auto* name : {"out_rt", "out_const"}) {
                mem_lock<float> out(outputs.at(name).get_memory(), get_test_stream());
                for (size_t f = 0; f < out_shape[1]; ++f) {
                    const size_t i = f < shapes[0][1] ? 0 : 1;
                    const size_t fi = i == 0 ? f : f - shapes[0][1];
                    for (size_t s = 0; s < spatial; ++s)
                        ASSERT_EQ(out[f * spatial + s], ref[i][fi * spatial + s])
                            << name << " const_concat_first=" << const_concat_first << " optimize=" << optimize
                            << " f=" << f << " s=" << s;
                }
            }
        }
    }
}

// Two fused activations are not legacy activations, which concatenation_gpu_channels_last needs: fall back to planar.
TEST(concat_5d_bzyxf_impl, two_fused_activations) {
    auto& engine = get_test_engine();
    const std::vector<ov::Shape> shapes = {{1, 8, 4, 6, 5}, {1, 3, 4, 6, 5}};
    const ov::Shape out_shape = {1, 11, 4, 6, 5};
    const size_t spatial = 4 * 6 * 5;

    topology topo;
    std::vector<std::vector<float>> ref;
    std::vector<memory::ptr> mems;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const layout l{ov::PartialShape(shapes[i]), data_types::f32, format::bfzyx};
        std::vector<float> vals(ov::shape_size(shapes[i]));
        for (size_t k = 0; k < vals.size(); ++k)
            vals[k] = static_cast<float>(static_cast<int>((k * 7 + i) % 17) - 8);
        auto mem = engine.allocate_memory(l);
        set_values(mem, vals);
        topo.add(input_layout("input" + std::to_string(i), l));
        topo.add(reorder("to_fmt" + std::to_string(i), input_info("input" + std::to_string(i)), format::bzyxf, data_types::f32));
        ref.push_back(std::move(vals));
        mems.push_back(mem);
    }
    topo.add(concatenation("concat", {input_info("to_fmt0"), input_info("to_fmt1")}, 1));
    topo.add(activation("relu", input_info("concat"), activation_func::relu));
    topo.add(activation("clamp", input_info("relu"), activation_func::clamp, {0.f, 5.f}));
    topo.add(reorder("out", input_info("clamp"), format::bfzyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_user_property(ov::intel_gpu::use_onednn(false));
    config.set_property(ov::intel_gpu::queue_type(QueueTypes::out_of_order));
    network net(engine, topo, config);
    for (size_t i = 0; i < mems.size(); ++i)
        net.set_input_data("input" + std::to_string(i), mems[i]);

    // The output reorder can be merged into the concat, so find it by type rather than by id.
    const auto infos = net.get_primitives_info();
    const auto concat_info = std::find_if(infos.begin(), infos.end(), [](const primitive_info& info) {
        return info.type_id == "concatenation";
    });
    ASSERT_NE(concat_info, infos.end());
    for (const auto* id : {"relu", "clamp"})
        ASSERT_NE(std::find(concat_info->c_fused_ids.begin(), concat_info->c_fused_ids.end(), id), concat_info->c_fused_ids.end()) << id;
    ASSERT_NE(concat_info->kernel_id.find("concatenation_gpu_channels_last"), 0u) << concat_info->kernel_id;

    auto output = net.execute().at("out").get_memory();
    mem_lock<float> out(output, get_test_stream());
    for (size_t f = 0; f < out_shape[1]; ++f) {
        const size_t i = f < shapes[0][1] ? 0 : 1;
        const size_t fi = i == 0 ? f : f - shapes[0][1];
        for (size_t s = 0; s < spatial; ++s)
            ASSERT_EQ(out[f * spatial + s], std::min(std::max(ref[i][fi * spatial + s], 0.f), 5.f)) << "f=" << f << " s=" << s;
    }
}

// A bzyxf reorder that is also a network output must keep its format when its concat falls back to a bfzyx constant.
TEST(concat_5d_bzyxf_impl, output_reorder_with_constant_fallback) {
    auto& engine = get_test_engine();
    const std::vector<ov::Shape> shapes = {{1, 8, 4, 6, 5}, {1, 3, 4, 6, 5}};
    const ov::Shape out_shape = {1, 11, 4, 6, 5};
    const size_t spatial = 4 * 6 * 5;

    std::vector<std::vector<float>> ref;
    for (size_t i = 0; i < shapes.size(); ++i) {
        std::vector<float> vals(ov::shape_size(shapes[i]));
        for (size_t k = 0; k < vals.size(); ++k)
            vals[k] = static_cast<float>(static_cast<int>((k * 7 + i) % 17) - 8);
        ref.push_back(std::move(vals));
    }
    const layout in_layout{ov::PartialShape(shapes[0]), data_types::f32, format::bfzyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, ref[0]);
    auto const_mem = engine.allocate_memory({ov::PartialShape(shapes[1]), data_types::f32, format::bfzyx});
    set_values(const_mem, ref[1]);

    topology topo;
    topo.add(input_layout("input0", in_layout));
    topo.add(data("const1", const_mem));
    topo.add(reorder("to_fmt0", input_info("input0"), format::bzyxf, data_types::f32));
    topo.add(concatenation("concat", {input_info("to_fmt0"), input_info("const1")}, 1));
    topo.add(reorder("out", input_info("concat"), format::bfzyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(false));
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"to_fmt0", "out"}));
    network net(engine, topo, config);
    net.set_input_data("input0", input);

    auto outputs = net.execute();
    auto fmt_mem = outputs.at("to_fmt0").get_memory();
    ASSERT_EQ(fmt_mem->get_layout().format, format::bzyxf);
    {
        const size_t features = shapes[0][1];
        mem_lock<float> out(fmt_mem, get_test_stream());
        for (size_t f = 0; f < features; ++f)
            for (size_t s = 0; s < spatial; ++s)
                ASSERT_EQ(out[s * features + f], ref[0][f * spatial + s]) << "to_fmt0 f=" << f << " s=" << s;
    }
    mem_lock<float> out(outputs.at("out").get_memory(), get_test_stream());
    for (size_t f = 0; f < out_shape[1]; ++f) {
        const size_t i = f < shapes[0][1] ? 0 : 1;
        const size_t fi = i == 0 ? f : f - shapes[0][1];
        for (size_t s = 0; s < spatial; ++s)
            ASSERT_EQ(out[f * spatial + s], ref[i][fi * spatial + s]) << "out f=" << f << " s=" << s;
    }
}
