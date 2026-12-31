// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstring>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/gather.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/reshape.hpp>

#include "activation/activation_kernel_base.h"
#include "eltwise/eltwise_kernel_blocked_opt.h"
#include "eltwise/eltwise_kernel_vload8.h"
#include "eltwise_inst.h"
#include "intel_gpu/runtime/layout.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "random_generator.hpp"
#include "reshape_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

#define DEFAULT_BROADCAST_SPEC ov::op::AutoBroadcastSpec(ov::op::AutoBroadcastType::NUMPY)

namespace {
template <typename T>
T eltwise_execute(cldnn::eltwise_mode mode, T x, T y) {
    switch (mode) {
    case eltwise_mode::sum:
        return x + y;
    case eltwise_mode::sub:
        return x - y;
    case eltwise_mode::max:
        return std::max(x, y);
    case eltwise_mode::prod:
        return x * y;
    case eltwise_mode::div:
        return x / y;
    case eltwise_mode::min:
        return std::min(x, y);
    case eltwise_mode::pow:
        return std::pow((float)x, (float)y);
    case eltwise_mode::mod:
        return std::fmod((float)x, (float)y);
    case eltwise_mode::eq:
        return (float)((float)x == (float)y);
    default:
        return (T)0;
    }
}

template <typename T>
VVVVF<T> eltwise_reference(VVVVF<T> &input1, VVVVF<T> &input2,
    cldnn::eltwise_mode mode, bool relu = false, T slope = 0.0f,
    int input_padding_y = 0, int input_padding_x = 0,
    int output_padding_y = 0, int output_padding_x = 0) {

    size_t padding_y = input_padding_y + output_padding_y;
    size_t padding_x = input_padding_x + output_padding_x;
    size_t output_b = input1.size();
    size_t output_f = input1[0].size();
    size_t output_y = input1[0][0].size() + 2 * padding_y;
    size_t output_x = input1[0][0][0].size() + 2 * padding_x;
    VVVVF<T> output(output_b, VVVF<T>(output_f, VVF<T>(output_y, VF<T>(output_x))));

    T res;
    for (size_t b = 0; b < output_b; ++b) {
        for (size_t f = 0; f < output_f; ++f) {
            for (size_t y = 0; y < input1[0][0].size(); ++y) {
                for (size_t x = 0; x < input1[0][0][0].size(); ++x) {
                    res = eltwise_execute<T>(mode, input1[b][f][y][x], input2[b][f][y][x]);
                    if (relu && res < (T)0)
                        res *= slope;
                    output[b][f][y + padding_y][x + padding_x] = res;
                }
            }
        }
    }
    return output;
}

template <typename T>
void generic_eltwise_test(cldnn::format test_input_fmt, int input_b, int input_f, int input_y, int input_x, cldnn::eltwise_mode mode,
    bool relu, T slope,    int input_padding_y, int input_padding_x, int output_padding_y, int output_padding_x) {

    tests::random_generator rg(GET_SUITE_NAME);
    int min_random = -2, max_random = 2;
    VVVVF<T> input1_rnd = rg.generate_random_4d<T>(input_b, input_f, input_y, input_x, min_random, max_random);
    VVVVF<T> input2_rnd = rg.generate_random_4d<T>(input_b, input_f, input_y, input_x, min_random, max_random);
    VF<T> input1_rnd_vec = flatten_4d<T>(test_input_fmt, input1_rnd);
    VF<T> input2_rnd_vec = flatten_4d<T>(test_input_fmt, input2_rnd);

    auto& engine = get_test_engine();
    tensor input_tensor( input_b, input_f, input_x, input_y );
    auto input1 = engine.allocate_memory({ ov::element::from<T>(), test_input_fmt, input_tensor });
    auto input2 = engine.allocate_memory({ ov::element::from<T>(), test_input_fmt, input_tensor });
    set_values(input1, input1_rnd_vec);
    set_values(input2, input2_rnd_vec);

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(reorder("reorder1", input_info("input1"), input1->get_layout().with_padding(padding{{ 0, 0, input_padding_y, input_padding_x }, 0 })));
    auto eltwise_prim = eltwise("eltwise", { input_info("reorder1"), input_info("input2") }, mode, DEFAULT_BROADCAST_SPEC);
    eltwise_prim.output_paddings = { padding{ { 0, 0, output_padding_y, output_padding_x }, 0 } };
    topology.add(eltwise_prim);
    primitive_id out_id = "eltwise";
    if (relu)
    {
        topology.add(activation("out", out_id, activation_func::relu, { slope, 0.0f }));
        out_id = "out";
    }
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, out_id);

    auto output_memory = outputs.at(out_id).get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<T, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    VVVVF<T> output_cpu = eltwise_reference<T>(input1_rnd, input2_rnd, mode, relu, slope, input_padding_y, input_padding_x, output_padding_y, output_padding_x);
    ASSERT_EQ(output_layout.format.value, test_input_fmt.value);
    auto output_tensor = output_layout.get_padded_dims();
    int x_size = output_tensor[3];
    int y_size = output_tensor[2];
    int f_size = output_tensor[1];
    int b_size = output_tensor[0];
    ASSERT_EQ(y_size, (int)output_cpu[0][0].size());
    ASSERT_EQ(x_size, (int)output_cpu[0][0][0].size());
    ASSERT_EQ(f_size, (int)output_cpu[0].size());
    ASSERT_EQ(b_size, (int)output_cpu.size());

    bool test_is_correct = true;
    VF<T> output_cpu_vec = flatten_4d<T>(test_input_fmt, output_cpu);
    for (size_t i = 0; i < output_cpu_vec.size(); ++i) {
        if (!floating_point_equal(output_cpu_vec[i], output_ptr[i]) && !(std::isnan((float)output_cpu_vec[i]) && std::isnan((float)output_ptr[i]))) {
            test_is_correct = false;
            break;
        }
    }
    ASSERT_EQ(test_is_correct, true) << std::endl
        << "failing test parameters:" << std::endl
        << "input_b = " << input_b << std::endl
        << "input_f = " << input_f << std::endl
        << "input_y = " << input_y << std::endl
        << "input_x = " << input_x << std::endl
        << "eltwise_mode = " << (int)mode << std::endl
        << "relu = " << relu << std::endl
        << "slope = " << (float)slope << std::endl
        << "input_padding_y = " << input_padding_y << std::endl
        << "input_padding_x = " << input_padding_x << std::endl
        << "output_padding_y = " << output_padding_y << std::endl
        << "output_padding_x = " << output_padding_x << std::endl
        << "type = " << (std::is_same<T, ov::float16>::value ? "float16" : (std::is_same<T, ov::bfloat16>::value ? "bfloat16" : "float32")) << std::endl;
}

void run_eltwise_generic_test(cldnn::eltwise_mode mode) {
    cldnn::format test_inputs_fmt = cldnn::format::bfyx;
    std::pair<int, int> input_size = { 227, 227 };

    auto& engine = get_test_engine();
    bool f16_supported = engine.get_device_info().supports_fp16;
    if (!f16_supported) {
        std::cout << "[ SKIPPED  ] float16 combinations are skipped (cl_khr_fp16 is not supported)." << std::endl;
    }

    generic_eltwise_test<float>(test_inputs_fmt, 1, 1, input_size.first, input_size.second, mode, false, 0.f, 0, 0, 0, 0);
    if (f16_supported)
        generic_eltwise_test<ov::float16>(test_inputs_fmt, 1, 1, input_size.first, input_size.second, mode, false, (ov::float16)0.f, 0, 0, 0, 0);

}

template <typename T, typename TOut>
TOut eltwise_int_execute(cldnn::eltwise_mode mode, T x, T y) {
    switch (mode) {
    case eltwise_mode::eq:
        return x == y;
    case eltwise_mode::ne:
        return x != y;
    case eltwise_mode::lt:
        return x < y;
    case eltwise_mode::le:
        return x <= y;
    case eltwise_mode::gt:
        return x > y;
    case eltwise_mode::ge:
        return x >= y;
    case eltwise_mode::logic_and:
        return x && y;
    case eltwise_mode::logic_or:
        return x || y;
    case eltwise_mode::right_shift:
        return x >> y;
    case eltwise_mode::left_shift:
        return x << y;
    case eltwise_mode::bitwise_and:
        return x & y;
    case eltwise_mode::bitwise_or:
        return x | y;
    case eltwise_mode::bitwise_xor:
        return x ^ y;
    default:
        return (TOut)0;
    }
}

template <typename T, typename TOut>
VVVVF<TOut> eltwise_int_reference(VVVVF<T> &input1, VVVVF<T> &input2,
    cldnn::eltwise_mode mode, int input_padding_y = 0,
    int input_padding_x = 0, int output_padding_y = 0,
    int output_padding_x = 0) {

    size_t padding_y = input_padding_y + output_padding_y;
    size_t padding_x = input_padding_x + output_padding_x;
    size_t output_b = input1.size();
    size_t output_f = input1[0].size();
    size_t output_y = input1[0][0].size() + 2 * padding_y;
    size_t output_x = input1[0][0][0].size() + 2 * padding_x;
    VVVVF<TOut> output(output_b, VVVF<TOut>(output_f, VVF<TOut>(output_y, VF<TOut>(output_x))));

    T res;
    for (size_t b = 0; b < output_b; ++b) {
        for (size_t f = 0; f < output_f; ++f) {
            for (size_t y = 0; y < input1[0][0].size(); ++y) {
                for (size_t x = 0; x < input1[0][0][0].size(); ++x) {
                    res = eltwise_int_execute<T, TOut>(mode, input1[b][f][y][x], input2[b][f][y][x]);
                    output[b][f][y + padding_y][x + padding_x] = res;
                }
            }
        }
    }
    return output;
}

template <typename T, typename TOut>
void generic_eltwise_int_test(cldnn::format test_input_fmt,
                              int input_b,
                              int input_f,
                              int input_y,
                              int input_x,
                              cldnn::eltwise_mode mode,
                              int input_padding_y,
                              int input_padding_x,
                              int output_padding_y,
                              int output_padding_x,
                              int input1_min_val,
                              int input1_max_val,
                              int input2_min_val,
                              int input2_max_val) {
    static_assert(std::is_integral<T>::value, "T must be an integral type");
    static_assert(std::is_integral<TOut>::value, "TOut must be an integral type");

    tests::random_generator rg(GET_SUITE_NAME);

    VVVVF<T> input1_rnd = rg.generate_random_4d<T>(input_b, input_f, input_y, input_x, input1_min_val, input1_max_val);
    VVVVF<T> input2_rnd = rg.generate_random_4d<T>(input_b, input_f, input_y, input_x, input2_min_val, input2_max_val);
    VF<T> input1_rnd_vec = flatten_4d<T>(test_input_fmt, input1_rnd);
    VF<T> input2_rnd_vec = flatten_4d<T>(test_input_fmt, input2_rnd);

    auto& engine = get_test_engine();
    tensor input_tensor( input_b, input_f, input_x, input_y );
    auto input1 = engine.allocate_memory({ ov::element::from<T>(), test_input_fmt, input_tensor });
    auto input2 = engine.allocate_memory({ ov::element::from<T>(), test_input_fmt, input_tensor });
    set_values(input1, input1_rnd_vec);
    set_values(input2, input2_rnd_vec);

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(reorder("reorder1", input_info("input1"), input1->get_layout().with_padding(padding{{ 0, 0, input_padding_y, input_padding_x }, 0 })));
    auto eltwise_prim = eltwise("eltwise", { input_info("reorder1"), input_info("input2") }, mode, DEFAULT_BROADCAST_SPEC);
    eltwise_prim.output_paddings = { padding{ { 0, 0, output_padding_y, output_padding_x }, 0 } };
    topology.add(eltwise_prim);

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output_memory = outputs.at("eltwise").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<TOut, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    VVVVF<TOut> output_cpu = eltwise_int_reference<T, TOut>(input1_rnd, input2_rnd, mode, input_padding_y, input_padding_x, output_padding_y, output_padding_x);
    ASSERT_EQ(output_layout.format.value, test_input_fmt.value);
    auto output_tensor = output_layout.get_padded_dims();
    int x_size = output_tensor[3];
    int y_size = output_tensor[2];
    int f_size = output_tensor[1];
    int b_size = output_tensor[0];

    ASSERT_EQ(y_size, (int)output_cpu[0][0].size());
    ASSERT_EQ(x_size, (int)output_cpu[0][0][0].size());
    ASSERT_EQ(f_size, (int)output_cpu[0].size());
    ASSERT_EQ(b_size, (int)output_cpu.size());

    bool test_is_correct = true;
    VF<TOut> output_cpu_vec = flatten_4d<TOut>(test_input_fmt, output_cpu);
    for (size_t i = 0; i < output_cpu_vec.size(); ++i) {
        const TOut cpu_val = output_cpu_vec[i];
        const TOut gpu_val = output_ptr[i];
        if (cpu_val != gpu_val) {
            test_is_correct = false;
            break;
        }
    }
    ASSERT_EQ(test_is_correct, true) << std::endl
        << "failing test parameters:" << std::endl
        << "input_b = " << input_b << std::endl
        << "input_f = " << input_f << std::endl
        << "input_y = " << input_y << std::endl
        << "input_x = " << input_x << std::endl
        << "eltwise_mode = " << (int)mode << std::endl
        << "input_padding_y = " << input_padding_y << std::endl
        << "input_padding_x = " << input_padding_x << std::endl
        << "output_padding_y = " << output_padding_y << std::endl
        << "output_padding_x = " << output_padding_x << std::endl
        << "type = " << (sizeof(T) == 1 ? "int8" : "int32") << std::endl;
}

void run_eltwise_bool_generic_test(cldnn::eltwise_mode mode)
{
    cldnn::format test_inputs_fmt = cldnn::format::bfyx;
    std::pair<int, int> input_size = { 227, 227 };

    generic_eltwise_int_test<int32_t, int8_t>(test_inputs_fmt, 1, 1, input_size.first, input_size.second, mode, 0, 0, 0, 0, -2, 2, -2, 2);
    generic_eltwise_int_test<int8_t, int8_t>(test_inputs_fmt, 1, 1, input_size.first, input_size.second, mode, 0, 0, 0, 0, -2, 2, -2, 2);
}

void run_eltwise_int_shift_generic_test(cldnn::eltwise_mode mode) {
    OPENVINO_ASSERT(mode == eltwise_mode::right_shift || mode == eltwise_mode::left_shift,
                    "Only right_shift amd left_shift mode is supported for this test");
    cldnn::format test_inputs_fmt = cldnn::format::bfyx;
    const int dim_size = 227;

#define ELTWISE_INT_TEST_CASES(type)                                                             \
    generic_eltwise_int_test<type, type>(test_inputs_fmt,                                        \
                                         1,                                                      \
                                         1,                                                      \
                                         dim_size,                                               \
                                         dim_size,                                               \
                                         mode,                                                   \
                                         0,                                                      \
                                         0,                                                      \
                                         0,                                                      \
                                         0,                                                      \
                                         0,                                                      \
                                         static_cast<int>(std::numeric_limits<type>::max()) /16, \
                                         0,                                                      \
                                         ((sizeof(type) * 8) - 1) / 2);

    ELTWISE_INT_TEST_CASES(int8_t);
    ELTWISE_INT_TEST_CASES(uint8_t);
    ELTWISE_INT_TEST_CASES(int16_t);
    ELTWISE_INT_TEST_CASES(uint16_t);
    ELTWISE_INT_TEST_CASES(int32_t);
    ELTWISE_INT_TEST_CASES(uint32_t);
    ELTWISE_INT_TEST_CASES(int64_t);

#undef ELTWISE_INT_TEST_CASES
}

void run_eltwise_int_bitwise_generic_test(cldnn::eltwise_mode mode) {
    cldnn::format test_inputs_fmt = cldnn::format::bfyx;
    const int dim_size = 227;

#define ELTWISE_INT_TEST_CASES(type)                                                           \
    generic_eltwise_int_test<type, type>(test_inputs_fmt,                                      \
                                         1,                                                    \
                                         1,                                                    \
                                         dim_size,                                             \
                                         dim_size,                                             \
                                         mode,                                                 \
                                         0,                                                    \
                                         0,                                                    \
                                         0,                                                    \
                                         0,                                                    \
                                         0,                                                    \
                                         static_cast<int>(std::numeric_limits<type>::max())/16,\
                                         0,                                                    \
                                         static_cast<int>(std::numeric_limits<type>::max())/16);

    ELTWISE_INT_TEST_CASES(int8_t);
    ELTWISE_INT_TEST_CASES(uint8_t);
    ELTWISE_INT_TEST_CASES(int16_t);
    ELTWISE_INT_TEST_CASES(uint16_t);
    ELTWISE_INT_TEST_CASES(int32_t);
    ELTWISE_INT_TEST_CASES(uint32_t);
    ELTWISE_INT_TEST_CASES(int64_t);

#undef ELTWISE_INT_TEST_CASES
}
}  // namespace

TEST(eltwise_gpu_f32, equal_in2_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Output:
    //  0, 1, 0, 1,
    //  0, 0, 1, 0,
    //  0, 0, 0, 0,
    //  0, 1, 0, 0

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::eq));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 0, 1, 0, 1,
                                    0, 0, 1, 0,
                                    0, 0, 0, 0,
                                    0, 1, 0, 0 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, not_equal_in2_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Output:
    //  1, 0, 1, 0,
    //  1, 1, 0, 1,
    //  1, 1, 1, 1,
    //  1, 0, 1, 1

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::ne));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 1, 0, 1, 0,
                                    1, 1, 0, 1,
                                    1, 1, 1, 1,
                                    1, 0, 1, 1 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, less_in2_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Output:
    //  0, 0, 0, 0,
    //  1, 1, 0, 0,
    //  1, 1, 1, 0,
    //  0, 0, 0, 0

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::lt));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 0, 0, 0, 0,
                                    1, 1, 0, 0,
                                    1, 1, 1, 0,
                                    0, 0, 0, 0 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, less_equal_in2_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Output:
    //  0, 1, 0, 1,
    //  1, 1, 1, 0,
    //  1, 1, 1, 0,
    //  0, 1, 0, 0

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::le));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 0, 1, 0, 1,
                                    1, 1, 1, 0,
                                    1, 1, 1, 0,
                                    0, 1, 0, 0 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, greater_in2_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Output:
    //  1, 0, 1, 0,
    //  0, 0, 0, 1,
    //  0, 0, 0, 1,
    //  1, 0, 1, 1

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::gt));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 1, 0, 1, 0,
                                    0, 0, 0, 1,
                                    0, 0, 0, 1,
                                    1, 0, 1, 1 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, greater_equal_in2_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Output:
    //  1, 1, 1, 1,
    //  0, 0, 1, 1,
    //  0, 0, 0, 1,
    //  1, 1, 1, 1

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::ge));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 1, 1, 1, 1,
                                    0, 0, 1, 1,
                                    0, 0, 0, 1,
                                    1, 1, 1, 1 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, logicalAND_in2_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Output:
    //  1, 1, 1, 1,
    //  1, 0, 1, 1,
    //  1, 1, 1, 1,
    //  1, 0, 1, 1

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::logic_and));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 1, 1, 1, 1,
                                    1, 0, 1, 1,
                                    1, 1, 1, 1,
                                    1, 0, 1, 1 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, logicalAND_in3_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input3 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Input3
    //  0.f, 0.f, 0.f, 0.f,
    //  0.f, 0.f, 0.f, 0.f,
    //  1.f, 1.f, 1.f, 1.f,
    //  1.f, 1.f, 1.f, 1.f
    //
    //  Output:
    //  0, 0, 0, 0,
    //  0, 0, 0, 0,
    //  1, 1, 1, 1,
    //  1, 0, 1, 1

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    set_values(input3, {
            0.f, 0.f, 0.f, 0.f,
            0.f, 0.f, 0.f, 0.f,
            1.f, 1.f, 1.f, 1.f,
            1.f, 1.f, 1.f, 1.f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(input_layout("input3", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2"), input_info("input3") }, eltwise_mode::logic_and));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 0, 0, 0, 0,
                                    0, 0, 0, 0,
                                    1, 1, 1, 1,
                                    1, 0, 1, 1 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, logicalOR_in2_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Output:
    //  1, 1, 1, 1,
    //  1, 1, 1, 1,
    //  1, 1, 1, 1,
    //  1, 0, 1, 1

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::logic_or));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 1, 1, 1, 1,
                                    1, 1, 1, 1,
                                    1, 1, 1, 1,
                                    1, 0, 1, 1 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, logicalOR_in3_float_out1_int) {
    //  Input3 : 2x2x2x2
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Input3
    //  0.f, 1.f, 1.f, 1.f,
    //  0.f, 1.f, 1.f, 0.f,
    //  1.f, 1.f, 1.f, 1.f,
    //  1.f, 1.f, 1.f, 1.f
    //
    //  Output:
    //  1, 1, 1, 1,
    //  1, 1, 1, 1,
    //  1, 1, 1, 1,
    //  1, 1, 1, 1

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    set_values(input3, {
            0.f, 1.f, 1.f, 1.f,
            0.f, 1.f, 1.f, 0.f,
            1.f, 1.f, 1.f, 1.f,
            1.f, 1.f, 1.f, 1.f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(input_layout("input3", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2"), input_info("input3") }, eltwise_mode::logic_or));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 1, 1, 1, 1,
                                    1, 1, 1, 1,
                                    1, 1, 1, 1,
                                    1, 1, 1, 1 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, logicalXOR_in2_float_out1_int) {
    //  Input2 : 2x2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  1.f,   2.5f,    5.f,    1.5f,
    //  2.f,   0.f,     6.f,    5.2f,
    //  3.f,   0.5f,    7.f,    12.f,
    //  4.f,   0.f,     8.f,    8.f
    //
    //  Input2
    //  0.5f,  2.5f,    0.5f,   1.5f,
    //  5.f,   7.f,     6.f,    4.f,
    //  15.f,  17.f,    8.f,    10.f,
    //  -2.f,  0.f,     -0.5f,  -2.5f
    //
    //  Output:
    //  0, 0, 0, 0,
    //  0, 1, 0, 0,
    //  0, 0, 0, 0,
    //  0, 0, 0, 0

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    set_values(input1, {
            1.f,   2.5f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, 0.f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  1.5f,
            5.f,   7.f,    6.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  0.f,  -0.5f, -2.5f
    });

    topology topology;
    topology.add(input_layout("input", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::logic_xor));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int8_t> answers = { 0, 0, 0, 0,
                                    0, 1, 0, 0,
                                    0, 0, 0, 0,
                                    0, 0, 0, 0 };

    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, isfinite_in1_float_out1_int) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, {2, 2, 2, 2}});
    set_values(input,
               {
                   1.f,
                   2.5f,
                   5.f,
                   std::numeric_limits<float>::infinity(),
                   2.f,
                   0.f,
                   6.f,
                   -std::numeric_limits<float>::infinity(),
                   3.f,
                   0.5f,
                   7.f,
                   std::numeric_limits<float>::quiet_NaN(),
                   4.f,
                   0.f,
                   8.f,
                   -std::numeric_limits<float>::quiet_NaN(),
               });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(eltwise("eltwise", {input_info("input")}, eltwise_mode::is_finite));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    const auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    const auto output = outputs.at("eltwise").get_memory();
    const cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    const std::vector<int8_t> answers = {1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0};
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32, isinf_in1_float_out1_int) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, {2, 2, 2, 2}});
    set_values(input,
               {
                   1.f,
                   2.5f,
                   5.f,
                   std::numeric_limits<float>::infinity(),
                   2.f,
                   0.f,
                   6.f,
                   -std::numeric_limits<float>::infinity(),
                   3.f,
                   0.5f,
                   7.f,
                   std::numeric_limits<float>::quiet_NaN(),
                   4.f,
                   0.f,
                   8.f,
                   -std::numeric_limits<float>::quiet_NaN(),
               });

    const std::vector<std::pair<std::vector<float>, std::vector<int8_t>>> params = {
        {{0.f, 0.f}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {{0.f, 1.f}, {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}},
        {{1.f, 0.f}, {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}},
        {{1.f, 1.f}, {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0}},
    };

    for (const auto& param : params) {
        const auto& coefficients = param.first;
        const auto& answers = param.second;

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(eltwise("eltwise", {input_info("input")}, eltwise_mode::is_inf, coefficients, data_types::i8));

        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("input", input);

        const auto outputs = network.execute();
        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "eltwise");

        const auto output = outputs.at("eltwise").get_memory();
        const cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

        for (size_t i = 0; i < answers.size(); ++i) {
            ASSERT_EQ(answers[i], output_ptr[i]);
        }
    }
}

TEST(eltwise_gpu_f32, isnan_in1_float_out1_int) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, {2, 2, 2, 2}});
    set_values(input,
               {
                   1.f,
                   2.5f,
                   5.f,
                   std::numeric_limits<float>::infinity(),
                   2.f,
                   0.f,
                   6.f,
                   -std::numeric_limits<float>::infinity(),
                   3.f,
                   0.5f,
                   7.f,
                   std::numeric_limits<float>::quiet_NaN(),
                   4.f,
                   0.f,
                   8.f,
                   -std::numeric_limits<float>::quiet_NaN(),
               });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(eltwise("eltwise", {input_info("input")}, eltwise_mode::is_nan));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);

    const auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    const auto output = outputs.at("eltwise").get_memory();
    const cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    const std::vector<int8_t> answers = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1};
    for (size_t i = 0; i < answers.size(); ++i) {
        ASSERT_EQ(answers[i], output_ptr[i]);
    }
}

// Maximum/Minimum must follow the OpenVINO reference (std::max/std::min):
// max(a, b) == ((a < b) ? b : a) and min(a, b) == ((b < a) ? b : a), so a NaN
// in the first operand propagates to the output while a NaN in the second
// operand loses to the finite first operand. OpenCL fmax/fmin return the
// non-NaN operand in both orders and silently dropped NaN (ticket 37730).
template <typename T>
void run_extremum_nan_propagation_test(cldnn::eltwise_mode mode) {
    auto& engine = get_test_engine();

    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> in0 = {nan, 1.f, nan, 2.f, nan, 1.f, nan, 2.f,
                                    nan, 1.f, nan, 2.f, nan, 1.f, nan, 2.f};
    const std::vector<float> in1 = {1.5f, 1.5f, 1.5f, 1.5f,
                                    -1.5f, -1.5f, -1.5f, -1.5f,
                                    nan, nan, nan, nan,
                                    1.f, 3.f, 0.5f, 2.5f};

    std::vector<float> expected;
    expected.reserve(in0.size());
    for (size_t i = 0; i < in0.size(); ++i) {
        const float a = in0[i];
        const float b = in1[i];
        expected.push_back(mode == eltwise_mode::max ? (a < b ? b : a) : (b < a ? b : a));
    }

    std::vector<T> buf0, buf1;
    for (size_t i = 0; i < in0.size(); ++i) {
        buf0.push_back(static_cast<T>(in0[i]));
        buf1.push_back(static_cast<T>(in1[i]));
    }

    auto input1 = engine.allocate_memory({ ov::element::from<T>(), format::bfyx, { 1, 4, 1, 4 } });
    auto input2 = engine.allocate_memory({ ov::element::from<T>(), format::bfyx, { 1, 4, 1, 4 } });
    set_values(input1, buf0);
    set_values(input2, buf1);

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input1"), input_info("input2") }, mode, DEFAULT_BROADCAST_SPEC));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    const auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    const auto output = outputs.at("eltwise").get_memory();
    const cldnn::mem_lock<T, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (size_t i = 0; i < expected.size(); ++i) {
        if (std::isnan(expected[i])) {
            ASSERT_TRUE(std::isnan(static_cast<float>(output_ptr[i]))) << "at index " << i << ": expected NaN";
        } else {
            ASSERT_TRUE(floating_point_equal(static_cast<T>(expected[i]), output_ptr[i])) << "at index " << i;
        }
    }
}

TEST(eltwise_gpu_f32, nan_propagation_max) {
    run_extremum_nan_propagation_test<float>(eltwise_mode::max);
}

TEST(eltwise_gpu_f32, nan_propagation_min) {
    run_extremum_nan_propagation_test<float>(eltwise_mode::min);
}

TEST(eltwise_gpu_f16, nan_propagation_max) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "float16 combinations are skipped (cl_khr_fp16 is not supported).";
    }
    run_extremum_nan_propagation_test<ov::float16>(eltwise_mode::max);
}

TEST(eltwise_gpu_f16, nan_propagation_min) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "float16 combinations are skipped (cl_khr_fp16 is not supported).";
    }
    run_extremum_nan_propagation_test<ov::float16>(eltwise_mode::min);
}

TEST(eltwise_gpu_f32, dynamic_kernel_no_broadcast) {
    auto& engine = get_test_engine();

    ov::Shape in_shape = {2, 2, 2, 2};
    auto in_layout = layout{ov::PartialShape::dynamic(in_shape.size()), data_types::f32, format::bfyx};
    auto in_mem_layout = layout{ov::PartialShape(in_shape), data_types::f32, format::bfyx};
    auto input1 = engine.allocate_memory(in_mem_layout);
    auto input2 = engine.allocate_memory(in_mem_layout);

    topology topology;
    topology.add(input_layout("input1", in_layout));
    topology.add(input_layout("input2", in_layout));
    topology.add(eltwise("eltwise", { input_info("input1"), input_info("input2") }, eltwise_mode::sum));

    set_values(input1, {
        1.f,   0.f, 5.f, 1.5f,
        2.f,   0.f, 6.f, 5.2f,
        3.f,  0.5f, 7.f, 12.f,
        4.f, -0.5f, 8.f,  8.f
    });

    set_values(input2, {
        0.5f,   2.5f,  0.5f,  2.5f,
         5.f,   7.f,    2.f,   4.f,
        15.f,  17.f,    8.f,  10.f,
        -2.f,  6.5f,  -0.5f, -2.5f });

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    auto inst = network.get_primitive("eltwise");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 1.5f, 2.5f,   5.5f,    4.f,
                          7.f,   7.f,    8.f,   9.2f,
                          18.f,17.5f,   15.f,   22.f,
                          2.f,   6.f,   7.5f,  5.5f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

struct eltwise_dynamic_broadcast_params {
    format::type input_format;
    std::vector<float> expected_output;
};

class eltwise_gpu_f32_dynamic_kernel_broadcast : public ::testing::TestWithParam<eltwise_dynamic_broadcast_params> {};

TEST_P(eltwise_gpu_f32_dynamic_kernel_broadcast, basic) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();

    ov::Shape in1_shape = {2, 2, 2, 2};
    ov::Shape in2_shape = {1, 2, 1, 1};
    auto in1_layout = layout{ov::PartialShape::dynamic(in1_shape.size()), data_types::f32, p.input_format};
    auto in2_layout = layout{ov::PartialShape::dynamic(in2_shape.size()), data_types::f32, p.input_format};
    auto in1_mem_layout = layout{ov::PartialShape(in1_shape), data_types::f32, p.input_format};
    auto in2_mem_layout = layout{ov::PartialShape(in2_shape), data_types::f32, p.input_format};
    auto input1 = engine.allocate_memory(in1_mem_layout);
    auto input2 = engine.allocate_memory(in2_mem_layout);

    topology topology;
    topology.add(input_layout("input1", in1_layout));
    topology.add(input_layout("input2", in2_layout));
    topology.add(eltwise("eltwise", { input_info("input1"), input_info("input2") }, eltwise_mode::sum));

    set_values(input1, {
        1.f,   0.f, 5.f, 1.5f,
        2.f,   0.f, 6.f, 5.2f,
        3.f,  0.5f, 7.f, 12.f,
        4.f, -0.5f, 8.f,  8.f
    });

    set_values(input2, { 0.5f, -0.5f });

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    auto inst = network.get_primitive("eltwise");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    ASSERT_EQ(output->get_layout().format, p.input_format);

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    ASSERT_EQ(output_ptr.size(), p.expected_output.size());
    for (size_t i = 0; i < p.expected_output.size(); i++) {
        ASSERT_TRUE(are_equal(p.expected_output[i], output_ptr[i])) << "i=" << i;
    }
}

INSTANTIATE_TEST_SUITE_P(eltwise_gpu_f32,
                         eltwise_gpu_f32_dynamic_kernel_broadcast,
                         ::testing::Values(eltwise_dynamic_broadcast_params{format::bfyx,
                                                                            {1.5f,  0.5f, 5.5f, 2.f,
                                                                             1.5f, -0.5f, 5.5f, 4.7f,
                                                                             3.5f,  1.0f, 7.5f, 12.5f,
                                                                             3.5f, -1.0f, 7.5f, 7.5f}},
                                           // byxf buffer order: features are innermost, so input2 is added alternately
                                           eltwise_dynamic_broadcast_params{format::byxf,
                                                                            {1.5f, -0.5f, 5.5f, 1.f,
                                                                             2.5f, -0.5f, 6.5f, 4.7f,
                                                                             3.5f,  0.f,  7.5f, 11.5f,
                                                                             4.5f, -1.0f, 8.5f, 7.5f}}),
                         [](const ::testing::TestParamInfo<eltwise_dynamic_broadcast_params>& info) {
                             return format(info.param.input_format).to_string();
                         });


TEST(eltwise_gpu_f32, dynamic_kernel_broadcast_mixed_ranks_3d_2d) {
    auto& engine = get_test_engine();

    ov::PartialShape in1_shape = {3, 1, 5};
    ov::PartialShape in2_shape = {1, 5};
    auto in1_layout = layout{{-1, -1, 5}, data_types::f32, format::bfyx};
    auto in2_layout = layout{{-1, 5}, data_types::f32, format::bfyx};
    auto in1_mem_layout = layout{in1_shape, data_types::f32, format::bfyx};
    auto in2_mem_layout = layout{in2_shape, data_types::f32, format::bfyx};
    auto input1 = engine.allocate_memory(in1_mem_layout);
    auto input2 = engine.allocate_memory(in2_mem_layout);

    topology topology;
    topology.add(input_layout("input1", in1_layout));
    topology.add(input_layout("input2", in2_layout));
    topology.add(eltwise("eltwise", { input_info("input1"), input_info("input2") }, eltwise_mode::sum));

    set_values(input1, {
        1.f,  0.f , 5.f,  1.5f, 2.f,
        0.f,  6.f, 5.2f,   3.f, 0.5f,
        7.f, 12.f,  4.f, -0.5f, 8.f
    });

    set_values(input2, { 0.5f, -0.5f, 1.0f, -1.0f, 2.f });

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    auto inst = network.get_primitive("eltwise");

    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    ov::PartialShape expected_shape{3, 1, 5};

    ASSERT_EQ(output->get_layout().get_partial_shape(), expected_shape);

    float answers[15] = { 1.5f, -0.5f, 6.f,  0.5f, 4.f,
                          0.5f,  5.5f, 6.2f,  2.f, 2.5f,
                          7.5f, 11.5f, 5.f,  -1.5f, 10.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 15; i++) {
        ASSERT_EQ(answers[i], output_ptr[i]) << "i = " << i;
    }
}

TEST(eltwise_gpu_f32, dynamic_kernel_broadcast_mixed_ranks_5d_2d) {
    auto& engine = get_test_engine();

    ov::PartialShape in1_shape = {1, 1, 3, 1, 5};
    ov::PartialShape in2_shape = {1, 5};
    auto in1_layout = layout{{1, 1, -1, -1, 5}, data_types::f32, format::bfzyx};
    auto in2_layout = layout{{-1, 5}, data_types::f32, format::bfyx};
    auto in1_mem_layout = layout{in1_shape, data_types::f32, format::bfzyx};
    auto in2_mem_layout = layout{in2_shape, data_types::f32, format::bfyx};
    auto input1 = engine.allocate_memory(in1_mem_layout);
    auto input2 = engine.allocate_memory(in2_mem_layout);

    topology topology;
    topology.add(input_layout("input1", in1_layout));
    topology.add(input_layout("input2", in2_layout));
    topology.add(eltwise("eltwise", { input_info("input1"), input_info("input2") }, eltwise_mode::sum));

    set_values(input1, {
        1.f,  0.f , 5.f,  1.5f, 2.f,
        0.f,  6.f, 5.2f,   3.f, 0.5f,
        7.f, 12.f,  4.f, -0.5f, 8.f
    });

    set_values(input2, { 0.5f, -0.5f, 1.0f, -1.0f, 2.f });

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    auto inst = network.get_primitive("eltwise");

    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    ov::PartialShape expected_shape{1, 1, 3, 1, 5};

    ASSERT_EQ(output->get_layout().get_partial_shape(), expected_shape);

    float answers[15] = { 1.5f, -0.5f, 6.f,  0.5f, 4.f,
                          0.5f,  5.5f, 6.2f,  2.f, 2.5f,
                          7.5f, 11.5f, 5.f,  -1.5f, 10.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 15; i++) {
        ASSERT_EQ(answers[i], output_ptr[i]) << "i = " << i;
    }
}

TEST(eltwise_cpu_impl_f32, dynamic_kernel_broadcast_mixed_ranks_5d_2d) {
    auto& engine = get_test_engine();

    ov::PartialShape in1_shape = {1, 1, 3, 1, 5};
    ov::PartialShape in2_shape = {1, 5};
    auto in1_layout = layout{{1, 1, -1, -1, 5}, data_types::f32, format::bfzyx};
    auto in2_layout = layout{{-1, 5}, data_types::f32, format::bfyx};
    auto in1_mem_layout = layout{in1_shape, data_types::f32, format::bfzyx};
    auto in2_mem_layout = layout{in2_shape, data_types::f32, format::bfyx};
    auto input1 = engine.allocate_memory(in1_mem_layout);
    auto input2 = engine.allocate_memory(in2_mem_layout);

    topology topology;
    topology.add(input_layout("input1", in1_layout));
    topology.add(input_layout("input2", in2_layout));
    topology.add(eltwise("eltwise", { input_info("input1"), input_info("input2") }, eltwise_mode::sum));

    set_values(input1, {
        1.f,  0.f , 5.f,  1.5f, 2.f,
        0.f,  6.f, 5.2f,   3.f, 0.5f,
        7.f, 12.f,  4.f, -0.5f, 8.f
    });

    set_values(input2, { 0.5f, -0.5f, 1.0f, -1.0f, 2.f });

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"eltwise", {format::bfzyx, "", impl_types::cpu}}}));

    network network(engine, topology, config);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    auto inst = network.get_primitive("eltwise");

    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    ov::PartialShape expected_shape{1, 1, 3, 1, 5};

    ASSERT_EQ(output->get_layout().get_partial_shape(), expected_shape);

    float answers[15] = { 1.5f, -0.5f, 6.f,  0.5f, 4.f,
                          0.5f,  5.5f, 6.2f,  2.f, 2.5f,
                          7.5f, 11.5f, 5.f,  -1.5f, 10.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 15; i++) {
        ASSERT_EQ(answers[i], output_ptr[i]) << "i = " << i;
    }
}

TEST(eltwise_cpu_impl, multiply_mixed_f32_f16) {
    auto& engine = get_test_engine();

    const auto input_layout_f32 = layout{{1, 1, 1, 4}, data_types::f32, format::bfyx};
    const auto input_layout_f16 = layout{{1, 1, 1, 4}, data_types::f16, format::bfyx};
    auto input_f32 = engine.allocate_memory(input_layout_f32);
    auto input_f16 = engine.allocate_memory(input_layout_f16);

    topology topology;
    topology.add(input_layout("input_f32", input_layout_f32));
    topology.add(input_layout("input_f16", input_layout_f16));
    topology.add(eltwise("eltwise",
                         {input_info("input_f32"), input_info("input_f16")},
                         eltwise_mode::prod,
                         data_types::f32));

    set_values(input_f32, {1.f, 2.f, 3.f, 4.f});
    set_values(input_f16, {ov::float16(0.5f), ov::float16(1.5f), ov::float16(2.f), ov::float16(4.f)});

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"eltwise", {format::bfyx, "", impl_types::cpu}}}));
    network network(engine, topology, config);
    network.set_input_data("input_f32", input_f32);
    network.set_input_data("input_f16", input_f16);

    auto outputs = network.execute();
    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    const std::vector<float> expected = {0.5f, 3.f, 6.f, 16.f};
    ASSERT_EQ(output->count(), expected.size());
    for (size_t i = 0; i < expected.size(); i++) {
        ASSERT_EQ(output_ptr[i], expected[i]);
    }
}

// This pattern occurs wrong output index due to miss the dyn_pad offset calculation.
//
// input0: [dynamic_shape]
// input1: [static_shape]
// fused_input0: [dynamic_shape + dyn_pad]
// output: [dynamic_shape]
//
TEST(eltwise_gpu_f32, dynamic_padding) {
    auto& engine = get_test_engine();

    ov::Shape in_shape = {2, 2, 2, 2};
    auto in_layout_1 = layout{ov::PartialShape::dynamic(in_shape.size()), data_types::f32, format::bfyx};
    auto in_const_layout = layout{{1, 1, 1, 2}, data_types::f32, format::bfyx};
    const padding::DynamicDimsMask mask("1000");
    auto in_layout_2 = layout{ov::PartialShape::dynamic(in_shape.size()), data_types::f32, format::bfyx, padding{{0, 0, 0, 1}, {0, 0, 0, 1}, mask}};
    auto in_mem_layout = layout{ov::PartialShape(in_shape), data_types::f32, format::bfyx};
    auto in_const_mem_layout = layout{{1, 1, 1, 2}, data_types::f32, format::bfyx};
    auto input1 = engine.allocate_memory(in_mem_layout);
    auto input2 = engine.allocate_memory(in_mem_layout);
    auto input_const = engine.allocate_memory(in_const_mem_layout);

    topology topology;
    topology.add(input_layout("input1", in_layout_1));
    topology.add(data("input_const", input_const));
    topology.add(input_layout("input2", in_layout_2));
    topology.add(eltwise("eltwise1", { input_info("input1"), input_info("input_const") }, eltwise_mode::prod));
    topology.add(eltwise("eltwise2", { input_info("eltwise1"), input_info("input2") }, eltwise_mode::prod));
    topology.add(reorder("out", input_info("eltwise2"), format::bfyx, data_types::f32));

    set_values(input1, {
        1.f,   0.f, 5.f, 1.5f,
        2.f,   0.f, 6.f, 5.2f,
        3.f,  0.5f, 7.f, 12.f,
        4.f, -0.5f, 8.f,  8.f
    });

    set_values(input2, {
        0.5f,   2.5f,  0.5f,  2.5f,
         5.f,   7.f,    2.f,   4.f,
        15.f,  17.f,    8.f,  10.f,
        -2.f,  6.5f,  -0.5f, -2.5f });

    set_values(input_const, {
        0.5f,   2.5f });

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    // config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);
    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    auto inst = network.get_primitive("out");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "out");

    auto output = outputs.at("out").get_memory();

    float answers[16] = {  0.25f,  0.f,     1.25f,  9.375f,
                           5.f,    0.f,     6.f,   52.f,
                          22.5f,  21.25f,  28.f,  300.f,
                          -4.f,   -8.125f, -2.f,  -50.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++) {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, add_basic_8d) {
    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({{1, 3, 2, 2, 2, 3, 2, 3}, data_types::f32, format::bfvuwzyx });
    auto input2 = engine.allocate_memory({{1, 3, 2, 2, 2, 3, 2, 3}, data_types::f32, format::bfvuwzyx });

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input1"), input_info("input2") }, eltwise_mode::sum));

    {
        mem_lock<float> lock1(input1, get_test_stream());
        mem_lock<float> lock2(input2, get_test_stream());

        std::iota(lock1.begin(), lock1.end(), 0);
        std::iota(lock2.begin(), lock2.end(), 0);
    }

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);

    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    ov::PartialShape expected_shape = {1, 3, 2, 2, 2, 3, 2, 3};
    ASSERT_EQ(output->get_layout().get_partial_shape(), expected_shape);

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (size_t i = 0; i < output->count(); i++) {
        ASSERT_EQ(2.f*i, output_ptr[i]) << " i = " << i;
    }
}

void eltwise_cpu_impl_f32(bool disable_usm = false);
void eltwise_cpu_impl_f32(bool disable_usm) {
    auto engine = create_test_engine(engine_types::ocl, runtime_types::ocl, !disable_usm);

    auto input1 = engine->allocate_memory({{1, 3, 2, 2, 2, 3, 2, 3}, data_types::f32, format::bfvuwzyx });
    auto input2 = engine->allocate_memory({{1, 3, 2, 2, 2, 3, 2, 3}, data_types::f32, format::bfvuwzyx });

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input1"), input_info("input2") }, eltwise_mode::sum));

    {
        mem_lock<float> lock1(input1, get_test_stream());
        mem_lock<float> lock2(input2, get_test_stream());

        std::iota(lock1.begin(), lock1.end(), 0);
        std::iota(lock2.begin(), lock2.end(), 0);
    }

    auto config = get_test_default_config(*engine);
    auto forcing_map = ov::intel_gpu::ImplForcingMap{ {"eltwise", {format::bfvuwzyx, "", impl_types::cpu}} };
    config.set_property(ov::intel_gpu::force_implementations(forcing_map));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(*engine, topology, config);

    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();
    ov::PartialShape expected_shape = {1, 3, 2, 2, 2, 3, 2, 3};
    ASSERT_EQ(output->get_layout().get_partial_shape(), expected_shape);

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (size_t i = 0; i < output->count(); i++) {
        ASSERT_EQ(2.f*i, output_ptr[i]) << " i = " << i;
    }
}

TEST(eltwise_cpu_impl_f32, add_basic_8d) {
    eltwise_cpu_impl_f32();
}

TEST(eltwise_cpu_impl_f32, add_basic_8d_disable_usm) {
    eltwise_cpu_impl_f32(true);
}

TEST(eltwise_gpu_f32, add_basic_in4x4x2x2) {
    //  Input2   : 2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1.5  5.2
    //  f1: b0:  7    8  b1:   12   8
    //
    //  Input2
    //  f0: b0: 0.5  5   b1: 2.5  7
    //  f0: b0: 15  -2   b1: 17   6.5
    //  f1: b0: 0.5  2   b1: 2.5  4
    //  f1: b0: 8   -0.5 b1: 10   -2.5
    //
    //  Output:
    //  f0: b0:   1.5  7    b1:  2.5   7
    //  f0: b0:   18   2    b1:  17.5  6
    //  f1: b0:   5.5  8    b1:   4    9.2
    //  f1: b0:   15  16.5  b1:  22    16.5
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::sum));

    set_values(input, {
        1.f,   0.f, 5.f, 1.5f,
        2.f,   0.f, 6.f, 5.2f,
        3.f,  0.5f, 7.f, 12.f,
        4.f, -0.5f, 8.f,  8.f
    });

    set_values(input2, {
        0.5f,   2.5f,  0.5f,  2.5f,
         5.f,   7.f,    2.f,   4.f,
        15.f,  17.f,    8.f,  10.f,
        -2.f,  6.5f,  -0.5f, -2.5f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 1.5f, 2.5f,   5.5f,    4.f,
                          7.f,   7.f,    8.f,   9.2f,
                          18.f,17.5f,   15.f,   22.f,
                          2.f,   6.f,   7.5f,  5.5f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, add_in2x2x2x2_broadcast_channel) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 1, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::sum));

    set_values(input, {
        1.f,   0.f,
        2.f,   0.f,

        3.f,  0.5f,
        4.f, -0.5f,
    });

    set_values(input2, {
         0.5f,  2.5f,
         0.5f,  2.5f,

          5.f,   7.f,
          2.f,   4.f,

         15.f,  17.f,
          8.f,  10.f,

         -2.f,  6.5f,
        -0.5f, -2.5f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 1.5f, 2.5f,
                          2.5f, 2.5f,

                          6.f,   7.f,
                          4.f,   4.f,

                          18.f, 17.5f,
                          12.f,  9.5f,

                          1.f,   7.f,
                          3.5f, -3.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, add_in2x2x2x2_broadcast_x) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 1, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::sum));

    set_values(input, {
            0.5f,  2.5f,
            0.5f,  2.5f,

            5.f,   7.f,
            2.f,   4.f,

            15.f,  17.f,
            8.f,  10.f,

            -2.f,  6.5f,
            -0.5f, -2.5f });

    set_values(input2, {
        1.f,
        0.f,

        2.f,
        0.f,

        3.f,
        0.5f,

        4.f,
        -0.5f,
    });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 1.5f, 3.5f,
                          0.5f, 2.5f,

                          7.f,   9.f,
                          2.f,   4.f,

                          18.f, 20.f,
                          8.5f,  10.5f,

                          2.f,   10.5f,
                          -1.f, -3.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, add_in2x2x2x2_broadcast_y) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::sum));

    set_values(input, {
            0.5f,  2.5f,
            0.5f,  2.5f,

            5.f,   7.f,
            2.f,   4.f,

            15.f,  17.f,
            8.f,  10.f,

            -2.f,  6.5f,
            -0.5f, -2.5f });

    set_values(input2, {
        1.f, 0.f,
        2.f, 0.f,

        3.f, 0.5f,
        4.f, -0.5f,
    });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 1.5f, 2.5f,
                          2.5f, 2.5f,

                          8.f,   7.5f,
                          6.f,   3.5f,

                          16.f,  17.f,
                          10.f,  10.f,

                          1.f,   7.f,
                          3.5f, -3.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, add_in2x2x2x2_broadcast_batch) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 1 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2")}, eltwise_mode::sum));

    set_values(input, {
            0.5f,  2.5f,
            0.5f,  2.5f,

            5.f,   7.f,
            2.f,   4.f,

            15.f,  17.f,
            8.f,  10.f,

            -2.f,  6.5f,
            -0.5f, -2.5f });

    set_values(input2, {
        1.f, 0.f,

        2.f, 0.f,

        3.f, 0.5f,

        4.f, -0.5f,
    });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 1.5f, 2.5f,
                          1.5f, 2.5f,

                          7.f,   7.f,
                          4.f,   4.f,

                          18.f,  17.5f,
                          11.f,  10.5f,

                          2.f,   6.f,
                          3.5f, -3.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, add_in2x2x2x2_broadcast_multiple_dims) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 2, 1, 1 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2")}, eltwise_mode::sum));

    set_values(input, {
            0.5f,  2.5f,
            0.5f,  2.5f,

            5.f,   7.f,
            2.f,   4.f,

            15.f,  17.f,
            8.f,  10.f,

            -2.f,  6.5f,
            -0.5f, -2.5f });

    set_values(input2, {
            1.f,
            2.f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 1.5f, 3.5f,
                          1.5f, 3.5f,

                          7.f,   9.f,
                          4.f,   6.f,

                          16.f, 18.f,
                          9.f,  11.f,

                          0.f,   8.5f,
                          1.5f, -0.5f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, pow_in2x2x2x2_broadcast_all) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 1 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::pow));

    set_values(input, {
            1.f,  2.f,
            3.f,  4.f,

            5.f,  6.f,
            7.f,  8.f,

            9.f,  10.f,
           11.f,  12.f,

            13.f, 14.f,
            15.f, 16.f });

    set_values(input2, { 2.0f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 1.f, 4.f,
                          9.f, 16.f,

                          25.f, 36.f,
                          49.f, 64.f,

                          81.f,  100.f,
                          121.f, 144.f,

                          169.f, 196.f,
                          225.f, 256.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, atan2_basic_in1x1x1x8) {
    auto& engine = get_test_engine();

    auto input_y = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 8 } });
    auto input_x = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, 1, 8 } });

    topology topology;
    topology.add(input_layout("input_y", input_y->get_layout()));
    topology.add(input_layout("input_x", input_x->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input_y"), input_info("input_x") }, eltwise_mode::atan2));

    // (y, x) pairs covering all four quadrants and axis cases.
    std::vector<std::pair<float, float>> ys_xs = {
        { 1.f,  1.f},   //  Q1 →  π/4
        { 1.f, -1.f},   //  Q2 →  3π/4
        {-1.f, -1.f},   //  Q3 → -3π/4
        {-1.f,  1.f},   //  Q4 → -π/4
        { 1.f,  0.f},   //  +y axis →  π/2
        {-1.f,  0.f},   //  -y axis → -π/2
        { 0.f,  1.f},   //  +x axis →  0
        { 0.f, -1.f},   //  -x axis →  π
    };

    std::vector<float> ys, xs;
    for (auto& p : ys_xs) { ys.push_back(p.first); xs.push_back(p.second); }
    set_values(input_y, ys);
    set_values(input_x, xs);

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input_y", input_y);
    network.set_input_data("input_x", input_x);
    auto outputs = network.execute();

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<float> out_ptr(output, get_test_stream());

    for (size_t i = 0; i < ys_xs.size(); ++i) {
        float expected = std::atan2(ys_xs[i].first, ys_xs[i].second);
        ASSERT_NEAR(out_ptr[i], expected, 1e-5f) << "i=" << i;
    }
}

TEST(eltwise_gpu_f32, add_basic_in2x2x2x2_broadcast_2_inputs_same_dim) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 1 } });
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 1 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(input_layout("input3", input3->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2"), input_info("input3") }, eltwise_mode::sum));

    set_values(input, {
            0.5f,  2.5f,
            0.5f,  2.5f,

            5.f,   7.f,
            2.f,   4.f,

            15.f,  17.f,
            8.f,  10.f,

            -2.f,  6.5f,
            -0.5f, -2.5f });

    set_values(input2, {
        1.f, 0.f,

        2.f, 0.f,

        3.f, 0.5f,

        4.f, -0.5f,
    });

    set_values(input3, {
        3.f, 2.f,

        1.f, 2.f,

        -2.f, 1.5f,

        -4.f, 0.5f,
    });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 4.5f, 4.5f,
                          4.5f, 4.5f,

                          8.f,   9.f,
                          5.f,   6.f,

                          16.f,  19.f,
                          9.f,  12.f,

                          -2.f,  6.5f,
                          -0.5f, -2.5f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, add_basic_in2x2x2x2_broadcast_2_inputs_diff_dim) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 2, 2, 1 } });
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx, { 2, 1, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(input_layout("input3", input3->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2"), input_info("input3") }, eltwise_mode::sum));

    set_values(input, {
            0.5f,  2.5f,
            0.5f,  2.5f,

            5.f,   7.f,
            2.f,   4.f,

            15.f,  17.f,
            8.f,  10.f,

            -2.f,  6.5f,
            -0.5f, -2.5f });

    set_values(input2, {
        1.f, 0.f,

        2.f, 0.f,

        3.f, 0.5f,

        4.f, -0.5f,
    });

    set_values(input3, {
        3.f, 2.f,
        1.f, 2.f,

        -2.f, 1.5f,
        -4.f, 0.5f,
    });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 4.5f, 4.5f,
                          2.5f, 4.5f,

                          10.f,  9.f,
                          5.f,   6.f,

                          16.f,  19.f,
                          7.f,  11.f,

                           0.f,   7.5f,
                          -0.5f, -2.5f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, max_basic_in4x4x4x4) {
    //  Input2   : 2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1.5  5.2
    //  f1: b0:  7    8  b1:   12   8
    //
    //  Input2
    //  f0: b0: 0.5  5   b1: 2.5  7
    //  f0: b0: 15   6   b1: 17   8
    //  f1: b0: 0.5  2   b1: 2.5  4
    //  f1: b0: 8   -0.5 b1: 10   -2.5
    //
    //  Output:
    //  f0: b0:    1   5    b1:  2.5   7
    //  f0: b0:   15   6    b1:  17    8
    //  f1: b0:    5   6    b1:  2.5   5.2
    //  f1: b0:    8   8    b1:  12    8
    //
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::max));

    set_values(input, {
        1.f,   0.f,  5.f,  1.5f,
        2.f,   0.f,  6.f,  5.2f,
        3.f,   0.5f, 7.f, 12.f,
        4.f,  -0.5f, 8.f,  8.f
    });

    set_values(input2, {
        0.5f,  2.5f,  0.5f,  2.5f,
         5.f,   7.f,   2.f,   4.f,
        15.f,  17.f,   8.f,  10.f,
         6.f,   8.f, -0.5f, -2.5f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = {
         1.f,   2.5f,  5.f,   2.5f,
         5.f,   7.f,   6.f,   5.2f,
        15.f,  17.f,   8.f,  12.f,
         6.f,   8.f,   8.f,   8.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, sub_basic_in4x4x4x4) {
    //  Input2   : 2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1.5  5.2
    //  f1: b0:  7    8  b1:   12   8
    //
    //  Input2
    //  f0: b0: 0.5  5   b1: 2.5  7
    //  f0: b0: 15   6   b1: 17   8
    //  f1: b0: 0.5  2   b1: -1   2
    //  f1: b0: 8   -0.5 b1: 8.5  10.5
    //
    //  Output:
    //  f0: b0:   0.5  -3    b1:  -2.5  -7
    //  f0: b0:   -12  -2    b1:  -16.5 -8.5
    //  f1: b0:   4.5   4    b1:  2.5    3.2
    //  f1: b0:   -1    8.5  b1:  3.5   -2.5
    //

    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2")}, eltwise_mode::sub));

    set_values(input, {
        1.f,   0.f,  5.f,  1.5f,
        2.f,   0.f,  6.f,  5.2f,
        3.f,   0.5f, 7.f,  12.f,
        4.f,  -0.5f, 8.f,   8.f
    });

    set_values(input2, {
        0.5f,  2.5f,  0.5f, -1.f,
        5.f,   7.f,   2.f,   2.f,
       15.f,  17.f,   8.f,   8.5f,
        6.f,   8.f, -0.5f,  10.5f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = {
         0.5f,  -2.5f,   4.5f,   2.5f,
        -3.f,   -7.f,    4.f,    3.2f,
       -12.f,  -16.5f,  -1.f,    3.5f,
        -2.f,   -8.5f,   8.5f,  -2.5f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_int, basic_in4x4x4x4) {
    //  Same params as in eltwise_gpu_f32, sub_basic_in4x4x4x4 but using int types instead

    std::vector<data_types> data_types_to_test = { data_types::i8, data_types::i32, data_types::i64 };
    std::vector<eltwise_mode> eltwise_ops_to_test = {
        eltwise_mode::sum,
        eltwise_mode::sub,
        eltwise_mode::div,
        eltwise_mode::prod,
        eltwise_mode::min,
        eltwise_mode::max,
        eltwise_mode::mod,
        eltwise_mode::floor_mod
    };

    for (auto& data_type : data_types_to_test)
    {
        for (auto& mode : eltwise_ops_to_test)
        {
            auto& engine = get_test_engine();
            auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 2, 2, 2, 2 } });
            auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb,{ 2, 2, 2, 2 } });

            topology topology;
            topology.add(input_layout("input", input->get_layout()));
            topology.add(input_layout("input2", input2->get_layout()));
            topology.add(reorder("input_reorder", input_info("input"), { data_type, format::yxfb,{ 2, 2, 2, 2 } }));
            topology.add(reorder("input2_reorder", input_info("input2"), { data_type, format::yxfb,{ 2, 2, 2, 2 } }));
            topology.add(eltwise("eltwise", { input_info("input_reorder"), input_info("input2_reorder") }, mode));
            topology.add(reorder("eltwise_reorder", input_info("eltwise"), { data_types::f32, format::yxfb,{ 2, 2, 2, 2 } }));

            std::vector<float> input_1_vec = {
                1.f,   0.f,  5.f,  1.f,
                2.f,   0.f,  6.f,  5.f,
                3.f,   0.f, 7.f,  12.f,
                4.f,   0.f, 8.f,   8.f
            };
            set_values(input, input_1_vec);

            std::vector<float> input_2_vec = {
                0.f,  2.f,  0.f, -1.f,
                5.f,   7.f,   2.f,   2.f,
                15.f,  17.f,   8.f,   8.f,
                6.f,   8.f, 0.f,  10.f };
            set_values(input2, input_2_vec);

            network network(engine, topology, get_test_default_config(engine));
            network.set_input_data("input", input);
            network.set_input_data("input2", input2);
            auto outputs = network.execute();

            ASSERT_EQ(outputs.size(), size_t(1));
            ASSERT_EQ(outputs.begin()->first, "eltwise_reorder");

            auto output = outputs.at("eltwise_reorder").get_memory();

            cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

            for (int i = 0; i < 16; i++)
            {
                float expected = 0.f;
                if (mode == eltwise_mode::sum)
                    expected = input_1_vec[i] + input_2_vec[i];
                else if (mode == eltwise_mode::sub)
                    expected = input_1_vec[i] - input_2_vec[i];
                else if (mode == eltwise_mode::prod)
                    expected = input_1_vec[i] * input_2_vec[i];
                else if (mode == eltwise_mode::div)
                    expected = input_1_vec[i] / input_2_vec[i];
                else if (mode == eltwise_mode::min)
                    expected = std::min(input_1_vec[i], input_2_vec[i]);
                else if (mode == eltwise_mode::max)
                    expected = std::max(input_1_vec[i], input_2_vec[i]);
                else if (mode == eltwise_mode::mod)
                    expected = std::fmod(input_1_vec[i], input_2_vec[i]);
                else if (mode == eltwise_mode::floor_mod) {
                    const double divisor = static_cast<double>(input_2_vec[i]);
                    expected =  input_1_vec[i] - input_2_vec[i] * std::floor(input_1_vec[i] / divisor);
                }

                ASSERT_TRUE(are_equal(std::floor(expected), output_ptr[i]));
            }
        }
    }
}

TEST(eltwise_gpu_int, i8_overflow_wraparound) {
    // Test that int8 eltwise operations correctly wrap around on overflow
    // instead of saturating. This tests values that overflow the [-128, 127] range.
    // Subtraction examples: -100 - 100 = -200 -> wraps to 56
    // Addition examples: 100 + 100 = 200 -> wraps to -56

    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::i8, format::bfyx, { 1, 1, 4, 1 } });
    auto input2 = engine.allocate_memory({ data_types::i8, format::bfyx, { 1, 1, 4, 1 } });

    std::vector<int8_t> input1_data = { -100, 100, 127, -128 };
    std::vector<int8_t> input2_data = {  100, -100, -1,   1 };

    set_values(input1, input1_data);
    set_values(input2, input2_data);

    for (auto mode : { eltwise_mode::sub, eltwise_mode::sum }) {
        topology topology;
        topology.add(input_layout("input1", input1->get_layout()));
        topology.add(input_layout("input2", input2->get_layout()));
        topology.add(eltwise("eltwise", { input_info("input1"), input_info("input2") }, mode));

        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("input1", input1);
        network.set_input_data("input2", input2);
        auto outputs = network.execute();

        auto output = outputs.at("eltwise").get_memory();
        cldnn::mem_lock<int8_t> output_ptr(output, get_test_stream());

        for (size_t i = 0; i < input1_data.size(); ++i) {
            int16_t wide_result = (mode == eltwise_mode::sub)
                ? static_cast<int16_t>(input1_data[i]) - static_cast<int16_t>(input2_data[i])
                : static_cast<int16_t>(input1_data[i]) + static_cast<int16_t>(input2_data[i]);
            int8_t expected = static_cast<int8_t>(wide_result);
            ASSERT_EQ(expected, output_ptr[i])
                << "Mode: " << (mode == eltwise_mode::sub ? "sub" : "sum")
                << ", index " << i << ": " << static_cast<int>(input1_data[i])
                << (mode == eltwise_mode::sub ? " - " : " + ") << static_cast<int>(input2_data[i]);
        }
    }
}

TEST(eltwise_gpu_int, i8_overflow_wraparound_blocked_format) {
    auto& engine = get_test_engine();

    const int batch = 1, features = 32, height = 1, width = 4;
    tensor input_tensor(batch, features, width, height);

    auto input1 = engine.allocate_memory({ data_types::i8, format::bfyx, input_tensor });
    auto input2 = engine.allocate_memory({ data_types::i8, format::bfyx, input_tensor });

    std::vector<int8_t> input1_data(batch * features * height * width);
    std::vector<int8_t> input2_data(batch * features * height * width);

    for (size_t i = 0; i < input1_data.size(); ++i) {
        input1_data[i] = (i % 4 == 0) ? -100 : ((i % 4 == 1) ? 100 : ((i % 4 == 2) ? 127 : -128));
        input2_data[i] = (i % 4 == 0) ?  100 : ((i % 4 == 1) ? -100 : ((i % 4 == 2) ? -1 : 1));
    }

    set_values(input1, input1_data);
    set_values(input2, input2_data);

    for (auto mode : { eltwise_mode::sub, eltwise_mode::sum }) {
        topology topology;
        topology.add(input_layout("input1", input1->get_layout()));
        topology.add(input_layout("input2", input2->get_layout()));
        topology.add(reorder("reorder1", input_info("input1"), layout(data_types::i8, format::b_fs_yx_fsv16, input_tensor)));
        topology.add(reorder("reorder2", input_info("input2"), layout(data_types::i8, format::b_fs_yx_fsv16, input_tensor)));
        topology.add(eltwise("eltwise", { input_info("reorder1"), input_info("reorder2") }, mode));
        topology.add(reorder("output_reorder", input_info("eltwise"), layout(data_types::i8, format::bfyx, input_tensor)));

        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("input1", input1);
        network.set_input_data("input2", input2);
        auto outputs = network.execute();

        auto output = outputs.at("output_reorder").get_memory();
        cldnn::mem_lock<int8_t> output_ptr(output, get_test_stream());

        for (size_t i = 0; i < input1_data.size(); ++i) {
            int16_t wide_result = (mode == eltwise_mode::sub)
                ? static_cast<int16_t>(input1_data[i]) - static_cast<int16_t>(input2_data[i])
                : static_cast<int16_t>(input1_data[i]) + static_cast<int16_t>(input2_data[i]);
            int8_t expected = static_cast<int8_t>(wide_result);
            ASSERT_EQ(expected, output_ptr[i])
                << "Mode: " << (mode == eltwise_mode::sub ? "sub" : "sum")
                << ", index " << i << ": " << static_cast<int>(input1_data[i])
                << (mode == eltwise_mode::sub ? " - " : " + ") << static_cast<int>(input2_data[i]);
        }
    }
}

TEST(eltwise_gpu_int, div_gather_fusing) {
    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({ data_types::i32, format::bfyx, tensor{ 3, 2, 1, 2 } }); // Dictionary
    auto input2 = engine.allocate_memory({ data_types::i32, format::bfyx, tensor{ 2, 2, 1, 1 } }); // Indexes
    auto input3 = engine.allocate_memory({ data_types::i32, format::bfyx, { 2, 2, 2, 2 } });       // 2nd input of eltwise

    set_values(input1, {
        5, 6, 7, 8,
        -5, -6, -7, -8,
        9, 10, 11, 12
    });

    set_values(input2, {
        0, 1,
        2, 1
    });

    std::vector<int32_t> input_3_vec = {
        2, 2, 2, 2,
        2, 2, 2, 2,
        -2, -2, -2, -2,
        -2, -2, -2, -2
    };
    set_values(input3, input_3_vec);

    topology topology;
    topology.add(input_layout("InputDictionary", input1->get_layout()));
    topology.add(input_layout("InputText", input2->get_layout()));
    topology.add(input_layout("Input3", input3->get_layout()));
    topology.add(gather("gather", input_info("InputDictionary"), input_info("InputText"), 0, 4, ov::Shape{2, 2, 2, 2}));
    topology.add(reorder("gather_reorder", input_info("gather"), { data_types::i32, format::bfyx, { 2, 2, 2, 2 } }));
    topology.add(eltwise("eltwise",
                 { input_info("gather_reorder"), input_info("Input3") },
                 eltwise_mode::div,
                 std::vector<float>(0),
                 data_types::i32,
                 DEFAULT_BROADCAST_SPEC,
                 true));
    topology.add(reorder("eltwise_reorder", input_info("eltwise"), { data_types::i32, format::bfyx, { 2, 2, 2, 2 } }));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("InputDictionary", input1);
    network.set_input_data("InputText", input2);
    network.set_input_data("Input3", input3);

    auto outputs = network.execute();

    auto output = outputs.at("eltwise_reorder").get_memory();
    cldnn::mem_lock<int32_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    std::vector<int32_t> gather_expected_results = {
        5, 6, 7, 8,
        -5, -6, -7, -8,
        9, 10, 11, 12,
        -5, -6, -7, -8
    };

    for (size_t i = 0; i < 16; ++i) {
        auto expected = gather_expected_results[i] / input_3_vec[i];
        auto rem = gather_expected_results[i] % input_3_vec[i];
        if (rem != 0 && (gather_expected_results[i] < 0) != (input_3_vec[i] < 0))
            expected -= 1;
        ASSERT_EQ(expected, output_ptr[i]);
    }
}

TEST(eltwise_gpu_int, python_division) {
    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({data_types::i32, format::bfyx, tensor{4, 1, 1, 1}});
    auto input2 = engine.allocate_memory({data_types::i32, format::bfyx, tensor{4, 1, 1, 1}});

    set_values(input1, {-5, 5, -5, 5});
    set_values(input2, {2, -2, -2, 2});

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise",
                         {input_info("input1"), input_info("input2")},
                         eltwise_mode::div,
                         std::vector<float>(0),
                         data_types::i32,
                         DEFAULT_BROADCAST_SPEC,
                         true));

    ExecutionConfig config = get_test_default_config(engine);
    network network(engine, topology, config);

    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int32_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    const std::vector<int32_t> expected = {-3, -3, 2, 2};

    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(expected[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_int, python_division_i16) {
    auto& engine = get_test_engine();

    auto input1 = engine.allocate_memory({data_types::i16, format::bfyx, tensor{4, 1, 1, 1}});
    auto input2 = engine.allocate_memory({data_types::i16, format::bfyx, tensor{4, 1, 1, 1}});

    set_values(input1, {int16_t(-5), int16_t(5), int16_t(-5), int16_t(5)});
    set_values(input2, {int16_t(2), int16_t(-2), int16_t(-2), int16_t(2)});

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise",
                         {input_info("input1"), input_info("input2")},
                         eltwise_mode::div,
                         std::vector<float>(0),
                         data_types::i16,
                         DEFAULT_BROADCAST_SPEC,
                         true));

    ExecutionConfig config = get_test_default_config(engine);
    network network(engine, topology, config);

    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);

    auto outputs = network.execute();

    auto output = outputs.at("eltwise").get_memory();
    cldnn::mem_lock<int16_t, mem_lock_type::read> output_ptr(output, get_test_stream());

    const std::vector<int16_t> expected = {int16_t(-3), int16_t(-3), 2, 2};

    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(expected[i], output_ptr[i]);
    }
}

TEST(eltwise_gpu_f32_int, basic_in4x4x4x4) {
    // Same params as in eltwise_gpu_f32, sub_basic_in4x4x4x4 but using int types for first input.
    //
    // Eltwise supports mixed inputs, but only first input can be set as intX.

    std::vector<data_types> data_types_to_test = { data_types::i8, data_types::i32, data_types::i64 };
    std::vector<eltwise_mode> eltwise_ops_to_test = { eltwise_mode::sum, eltwise_mode::sub, eltwise_mode::div, eltwise_mode::prod, eltwise_mode::min, eltwise_mode::max, eltwise_mode::mod };

    for (auto& data_type : data_types_to_test)
    {
        for (auto& mode : eltwise_ops_to_test)
        {
            auto& engine = get_test_engine();
            auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 2, 2, 2, 2 } });
            auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb,{ 2, 2, 2, 2 } });

            topology topology;
            topology.add(input_layout("input", input->get_layout()));
            topology.add(input_layout("input2", input2->get_layout()));
            topology.add(reorder("input_reorder", input_info("input"), { data_type, format::yxfb,{ 2, 2, 2, 2 } }));
            topology.add(eltwise("eltwise", { input_info("input_reorder"), input_info("input2") }, mode));
            topology.add(reorder("eltwise_reorder", input_info("eltwise"), { data_types::f32, format::yxfb,{ 2, 2, 2, 2 } }));

            std::vector<float> input_1_vec = {
                1.f,   0.f,  5.f,  1.f,
                2.f,   0.f,  6.f,  5.f,
                3.f,   0.f, 7.f,  12.f,
                4.f,   0.f, 8.f,   8.f
            };
            set_values(input, input_1_vec);

            std::vector<float> input_2_vec = {
                0.f,  2.f,  0.f, -1.f,
                5.f,   7.f,   2.f,   2.f,
                15.f,  17.f,   8.f,   8.f,
                6.f,   8.f, 0.f,  10.f };
            set_values(input2, input_2_vec);

            network network(engine, topology, get_test_default_config(engine));
            network.set_input_data("input", input);
            network.set_input_data("input2", input2);
            auto outputs = network.execute();

            ASSERT_EQ(outputs.size(), size_t(1));
            ASSERT_EQ(outputs.begin()->first, "eltwise_reorder");

            auto output = outputs.at("eltwise_reorder").get_memory();

            cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

            for (int i = 0; i < 16; i++)
            {
                float expected = 0.f;
                if (mode == eltwise_mode::sum)
                    expected = input_1_vec[i] + input_2_vec[i];
                else if (mode == eltwise_mode::sub)
                    expected = input_1_vec[i] - input_2_vec[i];
                else if (mode == eltwise_mode::prod)
                    expected = input_1_vec[i] * input_2_vec[i];
                else if (mode == eltwise_mode::div)
                    expected = input_1_vec[i] / input_2_vec[i];
                else if (mode == eltwise_mode::min)
                    expected = std::min(input_1_vec[i], input_2_vec[i]);
                else if (mode == eltwise_mode::max)
                    expected = std::max(input_1_vec[i], input_2_vec[i]);
                else if (mode == eltwise_mode::mod)
                    expected = std::fmod(input_1_vec[i], input_2_vec[i]);

                ASSERT_TRUE(are_equal(std::floor(expected), output_ptr[i]));
            }
        }
    }
}

TEST(eltwise_gpu_f32, prod_basic_in4x4x4x4) {
    //  Input2   : 2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1    5.2
    //  f1: b0:  7    8  b1:   12   7.5
    //
    //  Input2
    //  f0: b0: 0.5  0.5   b1: 5  2
    //  f0: b0: 2.5  2.5   b1: 7  4
    //  f1: b0: 15   8     b1: 6  -0.5
    //  f1: b0: 17   10    b1: 8  -2.5
    //
    //  Output:
    //  f0: b0:   0.5  1     b1:  0      0
    //  f0: b0:   7.5  10    b1:  3.5   -2
    //  f1: b0:   75   48    b1:  6     -2.6
    //  f1: b0:   119  80    b1:  96   -18.75
    //

    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::prod));

    set_values(input, {
        1.f,   0.f,  5.f,  1.f,
        2.f,   0.f,  6.f,  5.2f,
        3.f,   0.5f, 7.f, 12.f,
        4.f,  -0.5f, 8.f,  7.5f
    });

    set_values(input2, {
        0.5f,   5.f,  15.f,    6.f,
        0.5f,   2.f,   8.f,   -0.5f,
        2.5f,   7.f,  17.f,    8.f,
        2.5f,   4.f,  10.f,   -2.5f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = {
        0.5f,   0.0f,    75.f,    6.0f,
        1.0f,   0.0f,    48.f,   -2.6f,
        7.5f,   3.5f,   119.f,   96.0f,
       10.0f,  -2.0f,    80.f, -18.75f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, max_basic_in4x4x4x4_input_padding) {
    //  Input2   : 2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2
    //  Input Padding: 2x1 (with reorder)

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1.5  5.2
    //  f1: b0:  7    8  b1:   12   8
    //
    //  Input2
    //  f0: b0: 0.5  5   b1: 2.5  7
    //  f0: b0: 15   6   b1: 17   8
    //  f1: b0: 0.5  2   b1: 2.5  4
    //  f1: b0: 8   -0.5 b1: 10   -2.5
    //
    //  Output:
    //  f0: b0:    1   5    b1:  2.5   7
    //  f0: b0:   15   6    b1:  17    8
    //  f1: b0:    5   6    b1:  2.5   5.2
    //  f1: b0:    8   8    b1:  12    8
    //
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx,{ 2, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(reorder("reorder", input_info("input"), input->get_layout().with_padding(padding{ { 0, 0, 1, 2 }, 0 })));
    topology.add(reorder("reorder2", input_info("input2"), input->get_layout().with_padding(padding{ { 0, 0, 1, 2 }, 0 })));
    topology.add(eltwise("eltwise", { input_info("reorder"), input_info("reorder2") }, eltwise_mode::max));

    set_values(input, {
        1.f,   0.f,  5.f,  1.5f,
        2.f,   0.f,  6.f,  5.2f,
        3.f,   0.5f, 7.f, 12.f,
        4.f,  -0.5f, 8.f,  8.f
    });

    set_values(input2, {
        0.5f,  2.5f,  0.5f,  2.5f,
        5.f,   7.f,   2.f,   4.f,
        15.f,  17.f,   8.f,  10.f,
        6.f,   8.f, -0.5f, -2.5f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = {
        1.f,   2.5f,  5.f,   2.5f,
        5.f,   7.f,   6.f,   5.2f,
        15.f,  17.f,   8.f,  12.f,
        6.f,   8.f,   8.f,   8.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, add_basic_in4x4x2x2_with_coefficients) {
    //  Input2   : 2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1.5  5.2
    //  f1: b0:  7    8  b1:   12   8
    //
    //  Input2
    //  f0: b0: 0.5  5   b1: 2.5  7
    //  f0: b0: 15  -2   b1: 17   6.5
    //  f1: b0: 0.5  2   b1: 2.5  4
    //  f1: b0: 8   -0.5 b1: 10   -2.5
    //
    //  Output:
    //  f0: b0:   0.75  3.5  b1:  1.25  3.5
    //  f0: b0:   9     1    b1:  8.75  3
    //  f1: b0:   2.75  4    b1:   2    4.6
    //  f1: b0:   7.5  8.25  b1:  11    8.25
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::sum, {0.5f, 0.5f}, data_types::f32));

    set_values(input, {
            1.f,   0.f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, -0.5f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  2.5f,
            5.f,   7.f,    2.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  6.5f,  -0.5f, -2.5f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 0.75f, 1.25f, 2.75f,  2.f,
                          3.5f,  3.5f,   4.f, 4.6f,
                          9.f, 8.75f,  7.5f, 11.f,
                          1.f,   3.f, 3.75f, 2.75f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, coefficients_count_check) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    auto input3 = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(input_layout("input3", input3->get_layout()));

    std::vector<float> coeffs0 = {};
    std::vector<float> coeffs1 = {0.5f};
    std::vector<float> coeffs2 = {0.5f, 0.5f};
    std::vector<float> coeffs3 = {0.5f, 0.5f, 0.5f};

    EXPECT_THROW(topology.add(eltwise("eltwise1", { input_info("input"), input_info("input2") }, eltwise_mode::sum, coeffs1, data_types::f32)), std::invalid_argument);
    EXPECT_THROW(topology.add(eltwise("eltwise2", { input_info("input"), input_info("input2") }, eltwise_mode::sum, coeffs3, data_types::f32)), std::invalid_argument);

    EXPECT_THROW(topology.add(eltwise("eltwise3", { input_info("input"), input_info("input2"), input_info("input3") }, eltwise_mode::sum, coeffs1, data_types::f32)), std::invalid_argument);
    EXPECT_THROW(topology.add(eltwise("eltwise4", { input_info("input"), input_info("input2"), input_info("input3") }, eltwise_mode::sum, coeffs2, data_types::f32)), std::invalid_argument);

    EXPECT_NO_THROW(topology.add(eltwise("eltwise5", { input_info("input"), input_info("input2") }, eltwise_mode::sum, coeffs0, data_types::f32)));
    EXPECT_NO_THROW(topology.add(eltwise("eltwise6", { input_info("input"), input_info("input2") }, eltwise_mode::sum, coeffs2, data_types::f32)));

    EXPECT_NO_THROW(topology.add(eltwise("eltwise7", { input_info("input"), input_info("input2"), input_info("input3") }, eltwise_mode::sum, coeffs0, data_types::f32)));
    EXPECT_NO_THROW(topology.add(eltwise("eltwise8", { input_info("input"), input_info("input2"), input_info("input3") }, eltwise_mode::sum, coeffs3, data_types::f32)));
}

TEST(eltwise_gpu_f32, add_basic_in4x4x2x2_with_coefficients_3inputs) {
    //  Input3   : 2x2x2
    //  Input2   : 2x2x2
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1.5  5.2
    //  f1: b0:  7    8  b1:   12   8
    //
    //  Input2
    //  f0: b0: 0.5  5   b1: 2.5  7
    //  f0: b0: 15  -2   b1: 17   6.5
    //  f1: b0: 0.5  2   b1: 2.5  4
    //  f1: b0: 8   -0.5 b1: 10   -2.5
    //
    //  Input3
    //  f0: b0: 8  7 b1: 0 1
    //  f0: b0: 6  5 b1: 0 1
    //  f1: b0: 4  3 b1: 0 1
    //  f1: b0: 2  1 b1: 0 1
    //
    //  Output:
    //  f0: b0:   4.75  7      b1:  1.25  4
    //  f0: b0:   12    3.5    b1:  8.75  3.5
    //  f1: b0:   4.75  5.5    b1:   2    5.1
    //  f1: b0:   8.5   8.75   b1:  11    8.75
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });
    auto input3 = engine.allocate_memory({ data_types::f32, format::yxfb, { 2, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(input_layout("input3", input3->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2"), input_info("input3") }, eltwise_mode::sum, {0.5f, 0.5f, 0.5f}, data_types::f32));

    set_values(input, {
            1.f,   0.f, 5.f, 1.5f,
            2.f,   0.f, 6.f, 5.2f,
            3.f,  0.5f, 7.f, 12.f,
            4.f, -0.5f, 8.f,  8.f
    });

    set_values(input2, {
            0.5f,   2.5f,  0.5f,  2.5f,
            5.f,   7.f,    2.f,   4.f,
            15.f,  17.f,    8.f,  10.f,
            -2.f,  6.5f,  -0.5f, -2.5f });

    set_values(input3, {
            8.f,  0.f,  4.f, 0.f,
            7.f,  1.f,  3.f, 1.f,
            6.f,  0.f,  2.f, 0.f,
            5.f,  1.f,  1.f, 1.f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = { 4.75f, 1.25f, 4.75f,  2.f,
                          7.0f,  4.0f,  5.5f, 5.1f,
                          12.f, 8.75f,  8.5f, 11.f,
                          3.5f,  3.5f, 4.25f, 3.25f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, max_3inputs_in4x4x4x4_input_padding) {
    //  Input  : 2x2x2x2
    //  Input2 : 2x2x2x2
    //  Input3 : 2x2x2x2
    //  Output : 2x2x2x2
    //  Input Padding: 2x1 (with reorder)

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1.5  5.2
    //  f1: b0:  7    8  b1:   12   8
    //
    //  Input2
    //  f0: b0: 0.5  5   b1: 2.5  7
    //  f0: b0: 15   6   b1: 17   8
    //  f1: b0: 0.5  2   b1: 2.5  4
    //  f1: b0: 8   -0.5 b1: 10   -2.5
    //
    //  Input3
    //  f0: b0: 1.1  1   b1: 4  0
    //  f0: b0: 15  -1   b1: 3  6
    //  f1: b0: 1.5  2   b1: 2  7
    //  f1: b0: 9   0.5  b1: 1  8
    //
    //  Output:
    //  f0: b0:   1.1  5    b1:  4   7
    //  f0: b0:   15   6    b1:  17    8
    //  f1: b0:    5   6    b1:  2.5   7
    //  f1: b0:    9   8    b1:  12    8
    //
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfyx,{ 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx,{ 2, 2, 2, 2 } });
    auto input3 = engine.allocate_memory({ data_types::f32, format::bfyx,{ 2, 2, 2, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(input_layout("input3", input3->get_layout()));
    topology.add(reorder("reorder", input_info("input"), input->get_layout().with_padding(padding{ { 0, 0, 1, 2 }, 0 })));
    topology.add(reorder("reorder2", input_info("input2"), input->get_layout().with_padding(padding{ { 0, 0, 1, 2 }, 0 })));
    topology.add(reorder("reorder3", input_info("input3"), input->get_layout().with_padding(padding{ { 0, 0, 1, 2 }, 0 })));
    topology.add(eltwise("eltwise", { input_info("reorder"), input_info("reorder2"), input_info("reorder3") }, eltwise_mode::max));

    set_values(input, {
         1.f,  0.f,  5.f,  1.5f,
         2.f,  0.f,  6.f,  5.2f,
         3.f,  0.5f, 7.f,  12.f,
         4.f, -0.5f, 8.f,   8.f
    });

    set_values(input2, {
        0.5f, 2.5f,  0.5f,  2.5f,
         5.f,  7.f,   2.f,   4.f,
        15.f, 17.f,   8.f,  10.f,
         6.f,  8.f, -0.5f, -2.5f });

    set_values(input3, {
        1.1f,  4.f, 1.5f, 2.f,
         1.f,  0.f,  2.f, 7.f,
        15.f,  3.f,  9.f, 1.f,
        -1.f,  6.f, 0.5f, 8.f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    network.set_input_data("input3", input3);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = {
        1.1f,   4.f,  5.f,   2.5f,
        5.f,   7.f,   6.f,   7.f,
        15.f,  17.f,   9.f,  12.f,
        6.f,   8.f,   8.f,   8.f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, stride_test_2x2) {
    //  Input  : 2x2x2x2
    //  Input2 : 2x2x4x4
    //  Output : 2x2x2x2

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1.5  5.2
    //  f1: b0:  7    8  b1:   12   8
    //
    //  Input2
    //  f0: b0: 1  2  3  4   b1: 17 18 19 20
    //  f0: b0: 5  6  7  8   b1: 21 22 23 24
    //  f0: b0: 9  10 11 12  b1: 25 26 27 28
    //  f0: b0: 13 14 15 16  b1: 29 30 31 32

    //  f1: b0: 33 34 35 36  b1: 49 50 51 52
    //  f1: b0: 37 38 39 40  b1: 53 54 55 56
    //  f1: b0: 41 42 43 44  b1: 57 58 59 60
    //  f1: b0: 45 46 47 48  b1: 61 62 63 64

    //
    //  Output:
    //  f0: b0: 1  3    b1:  17  19
    //  f0: b0: 9  11   b1:  25  27
    //  f1: b0: 33 35   b1:  49  51
    //  f1: b0: 41 43   b1:  57  59
    //
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb,{ 2, 2, 4, 4 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", input_info("input"), input_info("input2"), { {0,0,1,1}, {0,0,2,2} }, eltwise_mode::max));

    set_values(input, {
        1.f,   0.f,  5.f,  1.5f,
        2.f,   0.f,  6.f,  5.2f,
        3.f,   0.5f, 7.f, 12.f,
        4.f,  -0.5f, 8.f,  8.f
        });

    set_values<float>(input2, {
        1,  17, 33, 49,
        2,  18, 33, 50,
        3,  19, 35, 51,
        4,  20, 36, 52,
        5,  21, 37, 53,
        6,  22, 38, 54,
        7,  23, 39, 55,
        8,  24, 40, 56,
        9,  25, 41, 57,
        10, 26, 42, 58,
        11, 27, 43, 59,
        12, 28, 44, 60,
        13, 29, 45, 61,
        14, 30, 46, 62,
        15, 31, 47, 63,
        16, 32, 48, 64 });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = {
        1,  17,  33,  49,
        3,  19,  35,  51,
        9,  25,  41,  57,
        11, 27,  43,  59 };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, broadcast_test_in4x4x2x2) {
    //  Input2   : 2x1x1
    //  Input  : 2x2x2x2
    //  Output : 2x2x2x2

    //  Input:
    //  f0: b0:  1    2  b1:   0    0
    //  f0: b0:  3    4  b1:   0.5 -0.5
    //  f1: b0:  5    6  b1:   1.5  5.2
    //  f1: b0:  7    8  b1:   12   8
    //
    //  Input2
    //  f0: b0: 0.5  b1: 2.5
    //  f1: b0: 0.5  b1: 2.5
    //
    //  Output:
    //  f0: b0:   1.5  7    b1:  2.5   7
    //  f0: b0:   18   2    b1:  17.5  6
    //  f1: b0:   5.5  8    b1:   4    9.2
    //  f1: b0:   15  16.5  b1:  22    16.5
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 2, 2, 2, 2 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::yxfb,{ 2, 2, 1, 1 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::sum));

    set_values(input, {
        1.f,   0.f, 5.f, 1.5f,
        2.f,   0.f, 6.f, 5.2f,
        3.f,  0.5f, 7.f, 12.f,
        4.f, -0.5f, 8.f,  8.f
    });

    set_values(input2, {
        0.5f,   2.5f,  0.5f,  2.5f
    });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[16] = {
        1.5f,   2.5f,   5.5f,   4.f,
        2.5f,   2.5f,   6.5f,   7.7f,
        3.5f,    3.f,   7.5f,  14.5f,
        4.5f,    2.f,   8.5f,  10.5f };

    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

    for (int i = 0; i < 16; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f32, broadcast_test_dim3_dim4) {
    auto& engine = get_test_engine();

    ov::Shape in2_shape = {1, 1, 4, 1};
    auto input2 = engine.allocate_memory({ ov::PartialShape(in2_shape), data_types::f32, format::bfyx });

    std::vector<float> const_input = {
        1.f,   0.f, 5.f, 1.5f,
        2.f,   0.f, 6.f, 5.2f,
        3.f,  0.5f, 7.f, 12.f,
        4.f, -0.5f, 8.f,  8.f
    };

    set_values(input2, {
        0.5f,   2.5f,  0.5f,  2.5f
    });

    float answers[16] = {
        1.5, 0.5, 7.5, 4,
        2.5, 0.5, 8.5, 7.7,
        3.5, 1, 9.5, 14.5,
        4.5, 0, 10.5, 10.5
    };

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    // in1:dim3, int2:dim4
    {
        ov::Shape in1_shape = {2, 4, 2};

        auto input = engine.allocate_memory({ ov::PartialShape(in1_shape), data_types::f32, format::bfyx });
        set_values(input, const_input);

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(input_layout("input2", input2->get_layout()));
        topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::sum));

        network network(engine, topology, config);

        network.set_input_data("input", input);
        network.set_input_data("input2", input2);
        auto outputs = network.execute();

        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "eltwise");

        auto output = outputs.at("eltwise").get_memory();

        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

        for (int i = 0; i < 16; i++)
        {
            ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
        }
    }

    // in1:extended_dim4_from_dim3, int2:dim4
    // in1_shape = {2, 4, 2} is extended to {1, 2, 4, 2} internally in case allow_new_shape_infer true.
    // So explicit 4d input shpae {1, 2, 4, 2} should have same result from input{2, 4, 2}
    {
        ov::Shape in1_shape = {1, 2, 4, 2};

        auto input = engine.allocate_memory({ ov::PartialShape(in1_shape), data_types::f32, format::bfyx });
        set_values(input, const_input);

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(input_layout("input2", input2->get_layout()));
        topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::sum));

        network network(engine, topology, config);

        network.set_input_data("input", input);
        network.set_input_data("input2", input2);
        auto outputs = network.execute();

        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "eltwise");

        auto output = outputs.at("eltwise").get_memory();

        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());

        for (int i = 0; i < 16; i++)
        {
            ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
        }
    }
}

namespace {
template <typename T>
data_types get_eltwise_dt();

template <>
data_types get_eltwise_dt<ov::float16>() {
    return data_types::f16;
}

template <>
data_types get_eltwise_dt<ov::bfloat16>() {
    return data_types::bf16;
}

void skip_if_no_fp16() {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "float16 combinations are skipped (cl_khr_fp16 is not supported).";
    }
}

template <typename T>
void run_fs_b_yx_fsv32_basic_test() {
    tensor input_tensor(2, 2, 2, 2);
    auto input_data = {
        T(1111), T(1112), T(1121), T(1122),
        T(1211), T(1212), T(1221), T(1222),
        T(2111), T(2112), T(2121), T(2122),
        T(2211), T(2212), T(2221), T(2222)
    };

    auto& engine = get_test_engine();
    const auto dt = get_eltwise_dt<T>();

    auto input1 = engine.allocate_memory({dt, format::bfyx, input_tensor});
    auto input2 = engine.allocate_memory({dt, format::bfyx, input_tensor});

    set_values(input1, input_data);
    set_values(input2, input_data);

    topology golden_topology;
    golden_topology.add(input_layout("input1", input1->get_layout()));
    golden_topology.add(input_layout("input2", input2->get_layout()));
    golden_topology.add(eltwise("eltwise", input_info("input1"), input_info("input2"), eltwise_mode::sum));

    network golden_network(engine, golden_topology, get_test_default_config(engine));
    golden_network.set_input_data("input1", input1);
    golden_network.set_input_data("input2", input2);

    auto golden_outputs = golden_network.execute();
    auto golden_output = golden_outputs.at("eltwise").get_memory();
    cldnn::mem_lock<T, mem_lock_type::read> golden_ptr(golden_output, get_test_stream());

    topology fsv32_topology;
    fsv32_topology.add(input_layout("input1", input1->get_layout()));
    fsv32_topology.add(input_layout("input2", input2->get_layout()));
    fsv32_topology.add(reorder("reorder1", input_info("input1"), layout(dt, format::fs_b_yx_fsv32, input_tensor)));
    fsv32_topology.add(reorder("reorder2", input_info("input2"), layout(dt, format::fs_b_yx_fsv32, input_tensor)));
    fsv32_topology.add(eltwise("eltwise", input_info("reorder1"), input_info("reorder2"), eltwise_mode::sum));
    fsv32_topology.add(reorder("reorderOutput", input_info("eltwise"), layout(dt, format::bfyx, input_tensor)));

    network fsv32_network(engine, fsv32_topology, get_test_default_config(engine));
    fsv32_network.set_input_data("input1", input1);
    fsv32_network.set_input_data("input2", input2);

    auto fsv32_outputs = fsv32_network.execute();
    auto fsv32_output = fsv32_outputs.at("reorderOutput").get_memory();
    cldnn::mem_lock<T, mem_lock_type::read> fsv32_ptr(fsv32_output, get_test_stream());

    ASSERT_EQ(golden_ptr.size(), fsv32_ptr.size());
    for (size_t i = 0; i < golden_ptr.size(); i++) {
        ASSERT_EQ(float(golden_ptr[i]), float(fsv32_ptr[i]));
    }
}

template <typename T>
void run_fs_b_yx_fsv32_broadcast_test(bool reorder_second_input) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    const auto dt = get_eltwise_dt<T>();

    tensor::value_type input_b = 2;
    tensor::value_type input_f = 72;
    tensor::value_type input1_y = 10, input1_x = 10;

    tensor input1_tensor(input_b, input_f, input1_x, input1_y);
    tensor input2_tensor = reorder_second_input ? tensor(input_b, input_f, 1, 1) : tensor(1, input_f, 1, 1);

    VVVVF<T> input1_rnd = rg.generate_random_4d<T>(input_b, input_f, input1_y, input1_x, 1, 3);
    VVVVF<T> input2_rnd = reorder_second_input ? rg.generate_random_4d<T>(input_b, input_f, 1, 1, 1, 3)
                                                : rg.generate_random_4d<T>(1, input_f, 1, 1, 1, 3);

    VF<T> input1_flatten = flatten_4d<T>(format::bfyx, input1_rnd);
    VF<T> input2_flatten = flatten_4d<T>(format::bfyx, input2_rnd);

    auto input1 = engine.allocate_memory({dt, format::bfyx, input1_tensor});
    auto input2 = engine.allocate_memory({dt, format::bfyx, input2_tensor});

    set_values(input1, input1_flatten);
    set_values(input2, input2_flatten);

    topology ref_topology;
    ref_topology.add(input_layout("input1", input1->get_layout()));
    ref_topology.add(input_layout("input2", input2->get_layout()));
    ref_topology.add(eltwise("eltwise", input_info("input1"), input_info("input2"), eltwise_mode::prod));

    network ref_network(engine, ref_topology, get_test_default_config(engine));
    ref_network.set_input_data("input1", input1);
    ref_network.set_input_data("input2", input2);

    auto ref_outputs = ref_network.execute();
    auto ref_output = ref_outputs.at("eltwise").get_memory();
    cldnn::mem_lock<T, mem_lock_type::read> ref_ptr(ref_output, get_test_stream());

    topology fsv32_topology;
    fsv32_topology.add(input_layout("input1", input1->get_layout()));
    fsv32_topology.add(input_layout("input2", input2->get_layout()));
    fsv32_topology.add(reorder("reorder1", input_info("input1"), layout(dt, format::fs_b_yx_fsv32, input1_tensor)));
    if (reorder_second_input) {
        fsv32_topology.add(reorder("reorder2", input_info("input2"), layout(dt, format::fs_b_yx_fsv32, input2_tensor)));
        fsv32_topology.add(eltwise("eltwise", input_info("reorder1"), input_info("reorder2"), eltwise_mode::prod));
    } else {
        fsv32_topology.add(eltwise("eltwise", input_info("reorder1"), input_info("input2"), eltwise_mode::prod));
    }
    fsv32_topology.add(reorder("reorder_bfyx", input_info("eltwise"), layout(dt, format::bfyx, input1_tensor)));

    network fsv32_network(engine, fsv32_topology, get_test_default_config(engine));
    fsv32_network.set_input_data("input1", input1);
    fsv32_network.set_input_data("input2", input2);

    auto fsv32_outputs = fsv32_network.execute();
    auto fsv32_output = fsv32_outputs.at("reorder_bfyx").get_memory();
    cldnn::mem_lock<T, mem_lock_type::read> fsv32_ptr(fsv32_output, get_test_stream());

    ASSERT_EQ(ref_ptr.size(), fsv32_ptr.size());
    for (size_t i = 0; i < ref_ptr.size(); i++) {
        ASSERT_EQ(float(ref_ptr[i]), float(fsv32_ptr[i]));
    }
}

enum class padding_mode {
    none,
    output,
    input
};

template <typename T>
void run_bfyx_and_fs_b_yx_fsv32_sum_test(padding_mode mode) {
    tests::random_generator rg(GET_SUITE_NAME);
    tensor input_tensor(32, 96, 20, 20);
    VVVVF<T> input_rnd = rg.generate_random_4d<T>(32, 96, 20, 20, 1, 3);
    VF<T> input_flatten = flatten_4d<T>(format::bfyx, input_rnd);

    auto& engine = get_test_engine();
    const auto dt = get_eltwise_dt<T>();

    auto input1 = engine.allocate_memory({dt, format::bfyx, input_tensor});
    auto input2 = engine.allocate_memory({dt, format::bfyx, input_tensor});

    set_values(input1, input_flatten);
    set_values(input2, input_flatten);

    topology golden_topology;
    golden_topology.add(input_layout("input1", input1->get_layout()));
    golden_topology.add(input_layout("input2", input2->get_layout()));

    if (mode == padding_mode::input) {
        golden_topology.add(reorder("reorder1", input_info("input1"), layout(dt, format::bfyx, input_tensor, padding{{0, 0, 15, 10}})));
        golden_topology.add(reorder("reorder2", input_info("input2"), layout(dt, format::bfyx, input_tensor, padding{{0, 0, 7, 5}})));
    }

    if (mode == padding_mode::output) {
        auto golden_eltwise_prim = eltwise("eltwise", input_info("input1"), input_info("input2"), eltwise_mode::sum, DEFAULT_BROADCAST_SPEC);
        golden_eltwise_prim.output_paddings = {padding{{0, 0, 10, 5}, 0}};
        golden_topology.add(golden_eltwise_prim);
    } else {
        golden_topology.add(eltwise("eltwise", input_info("input1"), input_info("input2"), eltwise_mode::sum));
    }

    network golden_network(engine, golden_topology, get_test_default_config(engine));
    golden_network.set_input_data("input1", input1);
    golden_network.set_input_data("input2", input2);

    auto golden_outputs = golden_network.execute();
    auto golden_output = golden_outputs.at("eltwise").get_memory();
    cldnn::mem_lock<T, mem_lock_type::read> golden_ptr(golden_output, get_test_stream());

    topology fsv32_out_topology;
    fsv32_out_topology.add(input_layout("input1", input1->get_layout()));
    fsv32_out_topology.add(input_layout("input2", input2->get_layout()));

    if (mode == padding_mode::input) {
        fsv32_out_topology.add(reorder("reorder1", input_info("input1"), layout(dt, format::fs_b_yx_fsv32, input_tensor, padding{{0, 0, 15, 10}})));
        fsv32_out_topology.add(reorder("reorder2", input_info("input2"), layout(dt, format::byxf, input_tensor, padding{{0, 0, 7, 5}})));
    } else {
        fsv32_out_topology.add(reorder("reorder1", input_info("input1"), layout(dt, format::fs_b_yx_fsv32, input_tensor)));
        fsv32_out_topology.add(reorder("reorder2", input_info("input2"), layout(dt, format::byxf, input_tensor)));
    }

    if (mode == padding_mode::output) {
        auto fsv32_eltwise_prim = eltwise("eltwise", input_info("reorder1"), input_info("reorder2"), eltwise_mode::sum, DEFAULT_BROADCAST_SPEC);
        fsv32_eltwise_prim.output_paddings = {padding{{0, 0, 10, 5}, 0}};
        fsv32_out_topology.add(fsv32_eltwise_prim);
        fsv32_out_topology.add(reorder("reorderOutput", input_info("eltwise"), layout(dt, format::bfyx, input_tensor, padding{{0, 0, 10, 5}, 0})));
    } else {
        fsv32_out_topology.add(eltwise("eltwise", input_info("reorder1"), input_info("reorder2"), eltwise_mode::sum));
        fsv32_out_topology.add(reorder("reorderOutput", input_info("eltwise"), layout(dt, format::bfyx, input_tensor)));
    }

    network fsv32_out_network(engine, fsv32_out_topology, get_test_default_config(engine));
    fsv32_out_network.set_input_data("input1", input1);
    fsv32_out_network.set_input_data("input2", input2);

    auto fsv32_outputs = fsv32_out_network.execute();
    auto fsv32_output = fsv32_outputs.at("reorderOutput").get_memory();
    cldnn::mem_lock<T, mem_lock_type::read> fsv32_ptr(fsv32_output, get_test_stream());

    topology byxf_out_topology;
    byxf_out_topology.add(input_layout("input1", input1->get_layout()));
    byxf_out_topology.add(input_layout("input2", input2->get_layout()));

    if (mode == padding_mode::input) {
        byxf_out_topology.add(reorder("reorder1", input_info("input1"), layout(dt, format::byxf, input_tensor, padding{{0, 0, 15, 10}})));
        byxf_out_topology.add(reorder("reorder2", input_info("input2"), layout(dt, format::fs_b_yx_fsv32, input_tensor, padding{{0, 0, 7, 5}})));
    } else {
        byxf_out_topology.add(reorder("reorder1", input_info("input1"), layout(dt, format::byxf, input_tensor)));
        byxf_out_topology.add(reorder("reorder2", input_info("input2"), layout(dt, format::fs_b_yx_fsv32, input_tensor)));
    }

    if (mode == padding_mode::output) {
        auto byxf_eltwise_prim = eltwise("eltwise", input_info("reorder1"), input_info("reorder2"), eltwise_mode::sum, DEFAULT_BROADCAST_SPEC);
        byxf_eltwise_prim.output_paddings = {padding{{0, 0, 10, 5}, 0}};
        byxf_out_topology.add(byxf_eltwise_prim);
        byxf_out_topology.add(reorder("reorderOutput", input_info("eltwise"), layout(dt, format::bfyx, input_tensor, padding{{0, 0, 10, 5}, 0})));
    } else {
        byxf_out_topology.add(eltwise("eltwise", input_info("reorder1"), input_info("reorder2"), eltwise_mode::sum));
        byxf_out_topology.add(reorder("reorderOutput", input_info("eltwise"), layout(dt, format::bfyx, input_tensor)));
    }

    network byxf_out_network(engine, byxf_out_topology, get_test_default_config(engine));
    byxf_out_network.set_input_data("input1", input1);
    byxf_out_network.set_input_data("input2", input2);

    auto byxf_outputs = byxf_out_network.execute();
    auto byxf_output = byxf_outputs.at("reorderOutput").get_memory();
    cldnn::mem_lock<T, mem_lock_type::read> byxf_ptr(byxf_output, get_test_stream());

    ASSERT_EQ(golden_ptr.size(), fsv32_ptr.size());
    ASSERT_EQ(golden_ptr.size(), byxf_ptr.size());

    for (size_t i = 0; i < golden_ptr.size(); i++) {
        ASSERT_EQ(float(golden_ptr[i]), float(fsv32_ptr[i]));
    }
    for (size_t i = 0; i < golden_ptr.size(); i++) {
        ASSERT_EQ(float(golden_ptr[i]), float(byxf_ptr[i]));
    }
}
}  // namespace

TEST(eltwise_gpu_f16, fs_b_yx_fsv32_basic) {
    skip_if_no_fp16();
    run_fs_b_yx_fsv32_basic_test<ov::float16>();
}

TEST(eltwise_gpu_f16, fs_b_yx_fsv32_broadcast) {
    skip_if_no_fp16();
    run_fs_b_yx_fsv32_broadcast_test<ov::float16>(true);
}

TEST(eltwise_gpu_f16, fs_b_yx_fsv32_broadcast_bfyx) {
    skip_if_no_fp16();
    run_fs_b_yx_fsv32_broadcast_test<ov::float16>(false);
}

TEST(eltwise_gpu_f32, broadcast_test_in4x4x2x2x2) {
    //  Input  : 2x2x2x2x1
    //  Input2 : 2x2x1x1x2
    //  Output : 2x2x2x2x2

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 2, 2, 2, 2, 1 } });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 2, 2, 1, 1, 2 } });

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(eltwise("eltwise", { input_info("input"), input_info("input2") }, eltwise_mode::sum));

    set_values(input, {
        1.f,   0.f, 5.f, 1.5f,
        2.f,   0.f, 6.f, 5.2f,
        3.f,  0.5f, 7.f, 12.f,
        4.f, -0.5f, 8.f,  8.f
    });

    set_values(input2, { 0.5f, 2.5f, 0.5f, 2.5f, 1.f, 2.f, 3.f, 4.f });

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "eltwise");

    auto output = outputs.at("eltwise").get_memory();

    float answers[32] = {
        1.5f,   0.5f,   5.5f,   2.f,
        3.5f,   2.5f,   7.5f,   4.f,
        2.5f,   0.5f,   6.5f,   5.7f,
        4.5f,   2.5f,   8.5f,   7.7f,
        4.f,    1.5f,   8.f,    13.f,
        5.f,    2.5f,   9.f,    14.f,
        7.f,    2.5f,   11.f,   11.f,
        8.f,    3.5f,   12.f,   12.f
    };

    cldnn::mem_lock<float> output_ptr(output, get_test_stream());

    for (int i = 0; i < 32; i++)
    {
        ASSERT_TRUE(are_equal(answers[i], output_ptr[i]));
    }
}

TEST(eltwise_gpu_f16, bfyx_and_fs_b_yx_fsv32_basic) {
    skip_if_no_fp16();
    run_bfyx_and_fs_b_yx_fsv32_sum_test<ov::float16>(padding_mode::none);
}

TEST(eltwise_gpu_f16, bfyx_and_fs_b_yx_fsv32_output_padding) {
    skip_if_no_fp16();
    run_bfyx_and_fs_b_yx_fsv32_sum_test<ov::float16>(padding_mode::output);
}

TEST(eltwise_gpu_f16, bfyx_and_fs_b_yx_fsv32_input_padding) {
    skip_if_no_fp16();
    run_bfyx_and_fs_b_yx_fsv32_sum_test<ov::float16>(padding_mode::input);
}

TEST(eltwise_gpu_bf16, fs_b_yx_fsv32_basic) {
    run_fs_b_yx_fsv32_basic_test<ov::bfloat16>();
}

TEST(eltwise_gpu_bf16, fs_b_yx_fsv32_broadcast) {
    run_fs_b_yx_fsv32_broadcast_test<ov::bfloat16>(true);
}

TEST(eltwise_gpu_bf16, fs_b_yx_fsv32_broadcast_bfyx) {
    run_fs_b_yx_fsv32_broadcast_test<ov::bfloat16>(false);
}

TEST(eltwise_gpu_bf16, bfyx_and_fs_b_yx_fsv32_basic) {
    run_bfyx_and_fs_b_yx_fsv32_sum_test<ov::bfloat16>(padding_mode::none);
}

TEST(eltwise_gpu_bf16, bfyx_and_fs_b_yx_fsv32_output_padding) {
    run_bfyx_and_fs_b_yx_fsv32_sum_test<ov::bfloat16>(padding_mode::output);
}

TEST(eltwise_gpu_bf16, bfyx_and_fs_b_yx_fsv32_input_padding) {
    run_bfyx_and_fs_b_yx_fsv32_sum_test<ov::bfloat16>(padding_mode::input);
}

TEST(eltwise_gpu_bool, eltwise_eq) {
    run_eltwise_bool_generic_test(cldnn::eltwise_mode::eq);
}

TEST(eltwise_gpu_bool, eltwise_ne) {
    run_eltwise_bool_generic_test(cldnn::eltwise_mode::ne);
}

TEST(eltwise_gpu_bool, eltwise_lt) {
    run_eltwise_bool_generic_test(cldnn::eltwise_mode::lt);
}

TEST(eltwise_gpu_bool, eltwise_le) {
    run_eltwise_bool_generic_test(cldnn::eltwise_mode::le);
}

TEST(eltwise_gpu_bool, eltwise_gt) {
    run_eltwise_bool_generic_test(cldnn::eltwise_mode::gt);
}

TEST(eltwise_gpu_bool, eltwise_ge) {
    run_eltwise_bool_generic_test(cldnn::eltwise_mode::ge);
}

TEST(eltwise_gpu_bool, eltwise_and) {
    run_eltwise_bool_generic_test(cldnn::eltwise_mode::logic_and);
}

TEST(eltwise_gpu_bool, eltwise_or) {
    run_eltwise_bool_generic_test(cldnn::eltwise_mode::logic_or);
}

TEST(eltwise_gpu, eltwise_right_shift) {
    run_eltwise_int_shift_generic_test(cldnn::eltwise_mode::right_shift);
}

TEST(eltwise_gpu, eltwise_left_shift) {
    run_eltwise_int_shift_generic_test(cldnn::eltwise_mode::left_shift);
}

TEST(eltwise_gpu, eltwise_bitwise_and) {
    run_eltwise_int_bitwise_generic_test(cldnn::eltwise_mode::bitwise_and);
}

TEST(eltwise_gpu, eltwise_bitwise_or) {
    run_eltwise_int_bitwise_generic_test(cldnn::eltwise_mode::bitwise_or);
}

TEST(eltwise_gpu, eltwise_bitwise_xor) {
    run_eltwise_int_bitwise_generic_test(cldnn::eltwise_mode::bitwise_xor);
}

TEST(eltwise_gpu, eltwise_div) {
    run_eltwise_generic_test(cldnn::eltwise_mode::div);
}

TEST(eltwise_gpu, eltwise_min) {
    run_eltwise_generic_test(cldnn::eltwise_mode::min);
}

TEST(eltwise_gpu, eltwise_pow) {
    run_eltwise_generic_test(cldnn::eltwise_mode::pow);
}

TEST(eltwise_gpu, eltwise_mod) {
    run_eltwise_generic_test(cldnn::eltwise_mode::mod);
}


TEST(eltwise_gpu, b_fs_yx_fsv4_wo_callib) {
    //
    // Input data
    const int BATCH = 1;
    const int in_B = BATCH;

    auto& engine = get_test_engine();

    int in_F = 256;

    int in_X = 56,
        in_Y = in_X;

    // Input data init
    std::vector<char> Data(in_B * in_F * in_X * in_Y);
    for (size_t i = 0; i < Data.size(); i++)
        Data[i] = static_cast<char>(i);
    std::vector<char> DataGold(Data);

    // Mem initialization
    // This is user data, no kernels here
    auto input1 = engine.allocate_memory({ data_types::i8, format::bfyx, { in_B, in_F, in_X, in_Y } });
    std::vector<char> data_i1(DataGold);
    for (size_t i = 0; i < data_i1.size(); i++) data_i1[i] = data_i1[i] + 1;
    set_values(input1, std::move(data_i1));

    auto input2 = engine.allocate_memory({ data_types::i8, format::bfyx, { in_B, in_F, in_X, in_Y } });
    std::vector<char> data_i2(DataGold);
    for (size_t i = 0; i < data_i2.size(); i++) data_i2[i] = data_i2[i] + 2;
    set_values(input2, std::move(data_i2));

    auto input3 = engine.allocate_memory({ data_types::i8, format::bfyx, { in_B, in_F, in_X, in_Y } });
    std::vector<char> data_i3(DataGold);
    for (size_t i = 0; i < data_i3.size(); i++) data_i3[i] = data_i3[i] + 3;
    set_values(input3, std::move(data_i3));

    cldnn::eltwise_mode mode[] = { cldnn::eltwise_mode::min,
                                   cldnn::eltwise_mode::max,
                                   cldnn::eltwise_mode::sum };

    for (int i = 0; i < 3; i++) {
        // Expected "gold" output and IMAD output.
        std::vector<char>  vGoldOutput;
        std::vector<char>  vTestOutput;

        // "Golden" Eltwise
        {
            topology topology;

            auto eltw = eltwise("eltw_GOLD_no_relu",
                                { input_info("input1"), input_info("input2"), input_info("input3") },
                                mode[i]);
            auto actv = activation("eltw_GOLD", input_info(eltw), activation_func::relu);

            // Create a topology
            topology.add(input_layout("input1", input1->get_layout()),
                         input_layout("input2", input2->get_layout()),
                         input_layout("input3", input3->get_layout()),
                         eltw, actv);

            // Network processing
            network network(engine, topology, get_test_default_config(engine));
            network.set_input_data("input1", input1);
            network.set_input_data("input2", input2);
            network.set_input_data("input3", input3);
            auto outputs = network.execute();

            // Validation
            auto searchC = outputs.find("eltw_GOLD");
            EXPECT_NE(searchC, outputs.end());
            auto output = outputs.begin()->second.get_memory();
            cldnn::mem_lock<char, mem_lock_type::read> output_ptr(output, get_test_stream());
            vGoldOutput.reserve(output_ptr.size());
            for (size_t i = 0; i < output_ptr.size(); i++)
                vGoldOutput.push_back(output_ptr[i]);
        }

        // "IMAD" Eltwise
        {
            topology topology;

            // Reorder (a-ka swizzelling) input to MMAD/IMAD Pooling format
            topology.add(reorder("reorder1_Swizzelled",
                                 input_info("input1"),
                                 layout(data_types::i8,
                                        format::b_fs_yx_fsv4,
                                        { in_B, in_F, in_X, in_Y })),
                         reorder("reorder2_Swizzelled",
                                 input_info("input2"),
                                 layout(data_types::i8,
                                        format::b_fs_yx_fsv4,
                                        { in_B, in_F, in_X, in_Y })),
                         reorder("reorder3_Swizzelled",
                                 input_info("input3"),
                                 layout(data_types::i8,
                                        format::b_fs_yx_fsv4,
                                        { in_B, in_F, in_X, in_Y })));

            auto eltw = eltwise("eltw_IMAD_no_relu",
                                { input_info("reorder1_Swizzelled"),
                                  input_info("reorder2_Swizzelled"),
                                  input_info("reorder3_Swizzelled") },
                                mode[i]);
            auto actv = activation("eltw_IMAD", input_info(eltw), activation_func::relu);
            topology.add(input_layout("input1", input1->get_layout()),
                         input_layout("input2", input2->get_layout()),
                         input_layout("input3", input3->get_layout()),
                         eltw, actv);

            // Back reordering (a-ka unswizzelling) output from MMAD/IMAD pooling
            topology.add(reorder("reorder_UnSwizzelled",
                                 input_info("eltw_IMAD"),
                                 layout(data_types::i8,
                                     format::bfyx,
                                     { in_B, in_F, in_X, in_Y })));

            // Network processing
            network network(engine, topology, get_test_default_config(engine));
            network.set_input_data("input1", input1);
            network.set_input_data("input2", input2);
            network.set_input_data("input3", input3);
            auto outputs = network.execute();

            // Validation
            auto searchC = outputs.find("reorder_UnSwizzelled");
            EXPECT_NE(searchC, outputs.end());
            auto output = outputs.begin()->second.get_memory();
            cldnn::mem_lock<char, mem_lock_type::read> output_ptr(output, get_test_stream());
            vTestOutput.reserve(output_ptr.size());
            for (size_t i = 0; i < output_ptr.size(); i++)
                vTestOutput.push_back(output_ptr[i]);
        }

        // Result validation
        ASSERT_TRUE(vGoldOutput.size() == vTestOutput.size());
        for (size_t i = 0; i < vGoldOutput.size(); i++)
            ASSERT_TRUE(vTestOutput[i] == vGoldOutput[i]);
    }
}

TEST(DISABLED_eltwise_gpu, generic_random) {
    VF<cldnn::format> test_inputs_fmts = { cldnn::format::bfyx, cldnn::format::yxfb };
    VF<cldnn::eltwise_mode> modes = { cldnn::eltwise_mode::sum, cldnn::eltwise_mode::sub, cldnn::eltwise_mode::max, cldnn::eltwise_mode::prod };
    VF<bool> relu = { true, false };
    VF<float> slopes = { 0.0f, -0.0f, -17.19f, 1028.8f, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity() };
    std::vector<std::pair<int, int>> input_sizes = { { 100, 100 },{ 227, 227 },{ 400, 600 } };

    auto& engine = get_test_engine();
    bool f16_supported = engine.get_device_info().supports_fp16;
    if (!f16_supported) {
        std::cout << "[ SKIPPED  ] float16 combinations are skipped (cl_khr_fp16 is not supported)." << std::endl;
    }

    for (cldnn::format test_input_fmt : test_inputs_fmts) {
        for (int input_b = 1; input_b <= 16; input_b *= 2) {
            for (int input_f = 1; input_f <= 1; ++input_f) {
                for (std::pair<int, int> &input_yx : input_sizes) {
                    for (cldnn::eltwise_mode mode : modes) {
                        for (bool relu_activated : relu) {
                            for (float slope : slopes) {
                                for (int input_padding_y = 0; input_padding_y <= 0; ++input_padding_y) {
                                    for (int input_padding_x = 0; input_padding_x <= 0; ++input_padding_x) {
                                        for (int output_padding_y = 0; output_padding_y <= 1; ++output_padding_y) {
                                            for (int output_padding_x = 0; output_padding_x <= 1; ++output_padding_x) {
                                                generic_eltwise_test<float>(test_input_fmt, input_b, input_f, input_yx.first, input_yx.second, mode, relu_activated, slope, input_padding_y, input_padding_x, output_padding_y, output_padding_x);
                                                if (!f16_supported) continue;
                                                generic_eltwise_test<ov::float16>(test_input_fmt, input_b, input_f, input_yx.first, input_yx.second, mode, relu_activated, (ov::float16)slope, input_padding_y, input_padding_x, output_padding_y, output_padding_x);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

//
struct eltwise_same_input_test_params {
    data_types  input_type;
    tensor      input_size;

    format::type in_format;
    format::type out_format;
};

struct eltwise_same_input_test : testing::TestWithParam<eltwise_same_input_test_params>
{
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    template <typename T>
    void fill_random_typed(memory::ptr mem, int min, int max, int k) {
        auto l = mem->get_layout();
        size_t b = l.batch();
        size_t f = l.feature();
        size_t x = l.spatial(0);
        size_t y = l.spatial(1);

        auto data = rg.generate_random_4d<T>(b, f, y, x, min, max, k);
        mem_lock<T> ptr{mem, get_test_stream()};
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto offset = mem->get_layout().get_linear_offset(coords);
                        ptr[offset] = data[bi][fi][yi][xi];
                    }
                }
            }
        }
    }

    void fill_random(memory::ptr mem) {
        auto dt = mem->get_layout().data_type;
        switch (dt) {
        case data_types::f32:
            fill_random_typed<float>(mem, -127, 127, 2);
            break;
        case data_types::f16:
            fill_random_typed<ov::float16>(mem, -127, 127, 2);
            break;
        case data_types::bf16:
            fill_random_typed<ov::bfloat16>(mem, -127, 127, 2);
            break;
        case data_types::i8:
            fill_random_typed<int8_t>(mem, -127, 127, 1);
            break;
        case data_types::u8:
            fill_random_typed<uint8_t>(mem, 0, 255, 1);
            break;
        default:
            break;
        }
    }

    template <typename T>
    void compare_outputs(const memory::ptr out_ref, const memory::ptr input_ref) {
        auto output_lay = out_ref->get_layout();
        auto opt_output_lay = input_ref->get_layout();

        size_t b = output_lay.batch();
        size_t f = output_lay.feature();
        size_t x = output_lay.spatial(0);
        size_t y = output_lay.spatial(1);
        mem_lock<T> ref_ptr{out_ref, get_test_stream()};
        mem_lock<T> input_ptr{input_ref, get_test_stream()};
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto ref_out_coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto ref_out_offset = output_lay.get_linear_offset(ref_out_coords);
                        auto ref_out_val = ref_ptr[ref_out_offset];

                        auto opt_out_offset = opt_output_lay.get_linear_offset(ref_out_coords);
                        auto input_out_val = input_ptr[opt_out_offset];

                        ASSERT_EQ((input_out_val+input_out_val), ref_out_val);
                        // ASSERT_NEAR(static_cast<float>(opt_out_val), static_cast<float>(ref_out_val), 1.e-1f);
                    }
                }
            }
        }
    }

    void execute_same_input(const eltwise_same_input_test_params& params, bool check_result) {
        auto& engine = get_test_engine();

        auto in_layout = layout(params.input_type, params.in_format, params.input_size);
        auto input = engine.allocate_memory(in_layout);
        fill_random(input);

        cldnn::topology topo;
        topo.add(input_layout("input1", input->get_layout()));
        topo.add(input_layout("input2", input->get_layout()));
        auto prim = eltwise("eltwise", { input_info("input1"), input_info("input2") }, eltwise_mode::sum);
        topo.add(prim);

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise"}));

        cldnn::network net(engine, topo, config);
        net.set_input_data("input1", input);
        net.set_input_data("input2", input);

        auto result = net.execute();
        auto output = result.at("eltwise").get_memory();

        if (check_result == true) {
            // Check data_types
            if (params.input_type == data_types::f32) {
                compare_outputs<float>(output, input);
            } else if (params.input_type == data_types::f16) {
                compare_outputs<ov::float16>(output, input);
            } else if (params.input_type == data_types::bf16) {
                compare_outputs<ov::bfloat16>(output, input);
            } else if (params.input_type == data_types::i8) {
                compare_outputs<int8_t>(output, input);
            } else if (params.input_type == data_types::u8) {
                compare_outputs<uint8_t>(output, input);
            } else {
                FAIL() << "Not supported data type: " << static_cast<size_t>(params.input_type);
            }
        }
    }
};

struct eltwise_same_input_param_generator : std::vector<eltwise_same_input_test_params> {
    eltwise_same_input_param_generator& add(eltwise_same_input_test_params params) {
        push_back(params);
        return *this;
    }

    eltwise_same_input_param_generator& simple_params(data_types type, format::type input_format, format::type output_format) {
        push_back(eltwise_same_input_test_params{ type, {1, 40, 4, 4}, input_format, output_format});
        push_back(eltwise_same_input_test_params{ type, {1, 5, 4, 4}, input_format, output_format});
        return *this;
    }
};

TEST_P(eltwise_same_input_test, random) {
    auto param = GetParam();
    execute_same_input(param, true);
}

INSTANTIATE_TEST_SUITE_P(eltwise_same_input,
                        eltwise_same_input_test,
                        testing::ValuesIn(
                            eltwise_same_input_param_generator()
                            .simple_params(data_types::f32, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .simple_params(data_types::f32, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .simple_params(data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params(data_types::f32, format::fs_b_yx_fsv32, format::fs_b_yx_fsv32)
                        ));

// mode, input type, input sizes
using eltwise_test_params = std::tuple<eltwise_mode, data_types, std::vector<std::vector<ov::Dimension::value_type>>>;

template<typename T>
class BaseEltwiseTest : public ::testing::TestWithParam<T> {
public:
    template<typename T1, typename T2>
    VF<float> eltwise_ref(VVVVVVF<T1> input0, VVVVVVF<T2> input1, tensor input0_size, tensor input1_size, eltwise_mode mode) {
        auto out_size = tensor::max(input0_size, input1_size);

        int output_b = out_size.batch[0];
        int output_f = out_size.feature[0];
        int output_w = out_size.spatial[3];
        int output_z = out_size.spatial[2];
        int output_y = out_size.spatial[1];
        int output_x = out_size.spatial[0];

        VVVVVVF<float> output(output_b, VVVVVF<float>(output_f,
                                         VVVVF<float>(output_w,
                                          VVVF<float>(output_z,
                                           VVF<float>(output_y,
                                            VF<float>(output_x))))));

        for (int b = 0; b < output_b; ++b) {
            for (int f = 0; f < output_f; ++f) {
                for (int w = 0; w <output_w; ++w) {
                    for (int z = 0; z <output_z; ++z) {
                        for (int y = 0; y <output_y; ++y) {
                            for (int x = 0; x < output_x; ++x) {
                                int in0_b = b % input0_size.batch[0];
                                int in0_f = f % input0_size.feature[0];
                                int in0_w = w % input0_size.spatial[3];
                                int in0_z = z % input0_size.spatial[2];
                                int in0_y = y % input0_size.spatial[1];
                                int in0_x = x % input0_size.spatial[0];

                                int in1_b = b % input1_size.batch[0];
                                int in1_f = f % input1_size.feature[0];
                                int in1_w = w % input1_size.spatial[3];
                                int in1_z = z % input1_size.spatial[2];
                                int in1_y = y % input1_size.spatial[1];
                                int in1_x = x % input1_size.spatial[0];

                                auto in0 = static_cast<float>(input0[in0_b][in0_f][in0_w][in0_z][in0_y][in0_x]);
                                auto in1 = static_cast<float>(input1[in1_b][in1_f][in1_w][in1_z][in1_y][in1_x]);
                                output[b][f][w][z][y][x] = eltwise_execute<float>(mode, in0, in1);
                            }
                        }
                    }
                }
            }
        }

        return flatten_6d<float>(format::bfwzyx, output);
    }
};

class eltwise_test : public BaseEltwiseTest<eltwise_test_params> {
};

TEST_P(eltwise_test, fsv16) {
    auto p = GetParam();
    tests::random_generator rg(GET_SUITE_NAME);

    ASSERT_EQ(std::get<2>(p).size(), 2);

    auto mode = std::get<0>(p);
    auto dt = std::get<1>(p);
    auto input0_size = std::get<2>(p)[0];
    auto input1_size = std::get<2>(p)[1];

    int b0 = input0_size[0];
    int f0 = input0_size[1];
    int z0 = input0_size.size() == 4 ? 1 : input0_size[2];
    int y0 = input0_size[input0_size.size() == 4 ? 2 : 3];
    int x0 = input0_size[input0_size.size() == 4 ? 3 : 4];

    int b1 = input1_size[0];
    int f1 = input1_size[1];
    int z1 = input1_size.size() == 4 ? 1 : input1_size[2];
    int y1 = input1_size[input1_size.size() == 4 ? 2 : 3];
    int x1 = input1_size[input1_size.size() == 4 ? 3 : 4];

    int min_random = -2, max_random = 2;
    VVVVVVF<float> input1_rnd = rg.generate_random_6d<float>(b0, f0, 1, z0, y0, x0, min_random, max_random);
    VVVVVVF<float> input2_rnd = rg.generate_random_6d<float>(b1, f1, 1, z1, y1, x1, min_random, max_random);
    VF<float> input1_rnd_vec = flatten_6d<float>(format::bfwzyx, input1_rnd);
    VF<float> input2_rnd_vec = flatten_6d<float>(format::bfwzyx, input2_rnd);

    auto& engine = get_test_engine();
    auto fmt_pln = input0_size.size() == 4 ? format::bfyx : format::bfzyx;
    auto fmt_fsv16 = input0_size.size() == 4 ? format::b_fs_yx_fsv16 : format::b_fs_zyx_fsv16;

    auto in0_size = tensor(fmt_pln, input0_size);
    auto in1_size = tensor(fmt_pln, input1_size);

    auto input1 = engine.allocate_memory({ data_types::f32, fmt_pln, in0_size });
    auto input2 = engine.allocate_memory({ data_types::f32, fmt_pln, in1_size });
    set_values(input1, input1_rnd_vec);
    set_values(input2, input2_rnd_vec);

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(reorder("reorder1", input_info("input1"), fmt_fsv16, dt));
    topology.add(reorder("reorder2", input_info("input2"), fmt_fsv16, dt));
    topology.add(eltwise("eltwise", { input_info("reorder1"), input_info("reorder2") }, mode));
    topology.add(reorder("out", input_info("eltwise"), fmt_pln, data_types::f32));
    primitive_id out_id = "out";

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, out_id);

    auto output_memory = outputs.at(out_id).get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    VF<float> output_cpu_vec = eltwise_ref(input1_rnd, input2_rnd, in0_size, in1_size, mode);
    for (size_t i = 0; i < output_cpu_vec.size(); ++i) {
        ASSERT_TRUE(!(std::isnan((float)output_cpu_vec[i]) && std::isnan((float)output_ptr[i])));
        ASSERT_FLOAT_EQ(output_cpu_vec[i], output_ptr[i]);
    }
}


static std::vector<eltwise_mode> modes = {eltwise_mode::sum, eltwise_mode::prod};
static std::vector<data_types> types = {data_types::f32, data_types::f16, data_types::bf16};
static std::vector<std::vector<std::vector<ov::Dimension::value_type>>> inputs = {
        {{1, 2, 3, 4}, {1, 2, 3, 4}},
        {{1, 16, 8, 2}, {1, 16, 8, 2}},
        {{1, 128, 16, 8}, {1, 1, 16, 8}},
        {{1, 32, 2, 2}, {1, 32, 2, 2}},
        {{8, 32, 4, 5}, {8, 32, 4, 5}},
        {{1, 2, 3, 4}, {1, 2, 1, 1}},
        {{1, 16, 8, 2}, {1, 16, 1, 1}},
        {{1, 32, 2, 2}, {1, 32, 1, 1}},
        {{8, 32, 4, 5}, {1, 32, 1, 1}},
        {{1, 2, 3, 4}, {1, 1, 1, 1}},
        {{1, 16, 8, 2}, {1, 1, 1, 1}},
        {{1, 32, 2, 2}, {1, 1, 1, 1}},
        {{8, 32, 4, 5}, {1, 1, 1, 1}},
        {{1, 2, 1, 1}, {1, 2, 3, 4}},
        {{1, 16, 1, 1}, {1, 16, 8, 2}},
        {{1, 32, 1, 1}, {1, 32, 2, 2}},
        {{1, 32, 1, 1}, {8, 32, 4, 5}},
        {{1, 2, 1, 1}, {1, 1, 3, 1}},
        {{1, 2, 1, 1}, {4, 1, 3, 5}},

        {{1, 16, 8, 2, 4}, {1, 16, 8, 2, 4}},
        {{8, 32, 4, 5, 6}, {1, 32, 1, 1, 1}},
        {{1, 2, 3, 4, 5}, {1, 2, 3, 4, 5}},
        {{1, 32, 1, 1, 1}, {8, 32, 3, 4, 5}},
};

// The mode (sum/prod) only selects the operator in the JIT and does not interact with the shapes or broadcasting,
// so it is paired with the input index instead of being crossed with it. Every dtype and shape is still run,
// and each dtype runs both modes for every input rank; broadcasting inputs run both modes.
static std::vector<eltwise_test_params> make_eltwise_test_params() {
    std::vector<eltwise_test_params> params;
    for (auto dt : types) {
        for (size_t i = 0; i < inputs.size(); ++i) {
            // Broadcasting inputs (different shapes) run both modes; same-shape inputs alternate the mode.
            const bool broadcast = inputs[i].size() == 2 && inputs[i][0] != inputs[i][1];
            if (broadcast) {
                for (auto m : modes)
                    params.emplace_back(m, dt, inputs[i]);
            } else {
                params.emplace_back(modes[i % modes.size()], dt, inputs[i]);
            }
        }
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(eltwise, eltwise_test, ::testing::ValuesIn(make_eltwise_test_params()));

class eltwise_test_6d : public eltwise_test {};
TEST_P(eltwise_test_6d, bfwzyx) {
    auto p = GetParam();
    tests::random_generator rg(GET_SUITE_NAME);

    ASSERT_EQ(std::get<2>(p).size(), 2);

    auto mode = std::get<0>(p);
    auto dt = std::get<1>(p);
    auto input0_size = std::get<2>(p)[0];
    auto input1_size = std::get<2>(p)[1];

    int b0 = input0_size[0];
    int f0 = input0_size[1];
    int w0 = input0_size[2];
    int z0 = input0_size[3];
    int y0 = input0_size[4];
    int x0 = input0_size[5];

    int b1 = input1_size[0];
    int f1 = input1_size[1];
    int w1 = input1_size[2];
    int z1 = input1_size[3];
    int y1 = input1_size[4];
    int x1 = input1_size[5];

    int min_random = -2, max_random = 2;
    VVVVVVF<float> input1_rnd = rg.generate_random_6d<float>(b0, f0, w0, z0, y0, x0, min_random, max_random);
    VVVVVVF<float> input2_rnd = rg.generate_random_6d<float>(b1, f1, w1, z1, y1, x1, min_random, max_random);
    VF<float> input1_rnd_vec = flatten_6d<float>(format::bfwzyx, input1_rnd);
    VF<float> input2_rnd_vec = flatten_6d<float>(format::bfwzyx, input2_rnd);

    auto in0_size = tensor(format::bfwzyx, input0_size);
    auto in1_size = tensor(format::bfwzyx, input1_size);

    auto& engine = get_test_engine();
    auto input1 = engine.allocate_memory({ data_types::f32, format::bfwzyx, in0_size });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfwzyx, in1_size });
    set_values(input1, input1_rnd_vec);
    set_values(input2, input2_rnd_vec);

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(reorder("reorder1", input_info("input1"), format::bfwzyx, dt));
    topology.add(reorder("reorder2", input_info("input2"), format::bfwzyx, dt));
    topology.add(eltwise("eltwise", { input_info("reorder1"), input_info("reorder2") }, mode));
    topology.add(reorder("out", input_info("eltwise"), format::bfwzyx, data_types::f32));
    primitive_id out_id = "out";

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, out_id);

    auto output_memory = outputs.at(out_id).get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    VF<float> output_cpu_vec = eltwise_ref(input1_rnd, input2_rnd, in0_size, in1_size, mode);
    for (size_t i = 0; i < output_cpu_vec.size(); ++i) {
        ASSERT_TRUE(!(std::isnan((float)output_cpu_vec[i]) && std::isnan((float)output_ptr[i])));
        ASSERT_FLOAT_EQ(output_cpu_vec[i], output_ptr[i]);
    }
}

static std::vector<std::vector<std::vector<ov::Dimension::value_type>>> inputs_6d = {
        {{1, 2, 3, 4, 5, 6},  {1, 2, 3, 4, 5, 6}},
        {{1, 32, 1, 1, 1, 1}, {8, 32, 4, 5, 6, 7}},
        {{1, 32, 1, 1, 1, 7}, {8, 32, 4, 5, 6, 7}},
};

INSTANTIATE_TEST_SUITE_P(eltwise, eltwise_test_6d,
                        ::testing::Combine(
                                ::testing::ValuesIn(modes),
                                ::testing::ValuesIn(types),
                                ::testing::ValuesIn(inputs_6d)
                                ));

class eltwise_test_mixed_precision : public eltwise_test {};
TEST_P(eltwise_test_mixed_precision, fsv16) {
    auto p = GetParam();
    tests::random_generator rg(GET_SUITE_NAME);

    ASSERT_EQ(std::get<2>(p).size(), 2);

    auto mode = std::get<0>(p);
    auto input0_dt = data_types::f16;
    auto input1_dt = std::get<1>(p);
    auto input0_size = std::get<2>(p)[0];
    auto input1_size = std::get<2>(p)[1];

    int b0 = input0_size[0];
    int f0 = input0_size[1];
    int z0 = input0_size.size() == 4 ? 1 : input0_size[2];
    int y0 = input0_size[input0_size.size() == 4 ? 2 : 3];
    int x0 = input0_size[input0_size.size() == 4 ? 3 : 4];

    int b1 = input1_size[0];
    int f1 = input1_size[1];
    int z1 = input1_size.size() == 4 ? 1 : input1_size[2];
    int y1 = input1_size[input1_size.size() == 4 ? 2 : 3];
    int x1 = input1_size[input1_size.size() == 4 ? 3 : 4];

    int min_random = input1_dt == data_types::u8 ? 0 : -2;
    int max_random = input1_dt == data_types::u8 ? 4 : 2;
    VVVVVVF<float> input1_rnd = rg.generate_random_6d<float>(b0, f0, 1, z0, y0, x0, min_random, max_random);
    VVVVVVF<int> input2_rnd = rg.generate_random_6d<int>(b1, f1, 1, z1, y1, x1, min_random, max_random);
    VF<float> input1_rnd_vec = flatten_6d<float>(format::bfwzyx, input1_rnd);
    VF<int> input2_rnd_vec = flatten_6d<int>(format::bfwzyx, input2_rnd);

    auto& engine = get_test_engine();
    auto fmt_pln = input0_size.size() == 4 ? format::bfyx : format::bfzyx;
    auto fmt_fsv16 = input0_size.size() == 4 ? format::b_fs_yx_fsv16 : format::b_fs_zyx_fsv16;

    auto in0_size = tensor(fmt_pln, input0_size);
    auto in1_size = tensor(fmt_pln, input1_size);

    auto input1 = engine.allocate_memory({ data_types::f32, fmt_pln, in0_size });
    auto input2 = engine.allocate_memory({ data_types::i32, fmt_pln, in1_size });
    set_values(input1, input1_rnd_vec);
    set_values(input2, input2_rnd_vec);

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(reorder("reorder1", input_info("input1"), fmt_fsv16, input0_dt));
    topology.add(reorder("reorder2", input_info("input2"), fmt_fsv16, input1_dt));
    topology.add(eltwise("eltwise", { input_info("reorder1"), input_info("reorder2") }, mode));
    topology.add(reorder("out", input_info("eltwise"), fmt_pln, data_types::f32));
    primitive_id out_id = "out";

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    network network(engine, topology, config);

    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, out_id);

    auto output_memory = outputs.at(out_id).get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    VF<float> output_cpu_vec = eltwise_ref(input1_rnd, input2_rnd, in0_size, in1_size, mode);
    for (size_t i = 0; i < output_cpu_vec.size(); ++i) {
        ASSERT_TRUE(!(std::isnan((float)output_cpu_vec[i]) && std::isnan((float)output_ptr[i])));
        ASSERT_FLOAT_EQ(output_cpu_vec[i], output_ptr[i]);
    }
}

static std::vector<data_types> mixed_types = {data_types::i8, data_types::u8};

INSTANTIATE_TEST_SUITE_P(eltwise, eltwise_test_mixed_precision,
                        ::testing::Combine(
                                ::testing::ValuesIn(modes),
                                ::testing::ValuesIn(mixed_types),
                                ::testing::ValuesIn(inputs)
                                ));

class eltwise_kernel_vload8_for_test : public kernel_selector::EltwiseKernel_vload8 {
public:
    using EltwiseKernel_vload8::Validate;
};

struct vload8_padding_options {
    int64_t upper_batch = 0;
    bool pad_weights = true;
};

static kernel_selector::eltwise_params make_vload8_feature_broadcast_params(size_t x, size_t y) {
    kernel_selector::eltwise_params params;
    params.inputs = {
        kernel_selector::DataTensor(std::vector<size_t>{x, y, 4, 2}, kernel_selector::Datatype::F32, kernel_selector::DataLayout::bfyx),
        kernel_selector::DataTensor(std::vector<size_t>{x, y, 1, 2}, kernel_selector::Datatype::F32, kernel_selector::DataLayout::bfyx),
    };
    params.outputs = {
        kernel_selector::DataTensor(std::vector<size_t>{x, y, 4, 2}, kernel_selector::Datatype::F32, kernel_selector::DataLayout::bfyx),
    };
    params.operations.push_back({
        {kernel_selector::eltwise_params::InputType::Buffer(0), kernel_selector::eltwise_params::InputType::Buffer(1)},
        kernel_selector::EltwiseMode::MUL,
    });
    return params;
}

template <typename T>
void test_vload8_feature_broadcast(data_types data_type,
                                   bool broadcast_first,
                                   const tensor& values_size = tensor(2, 4, 16, 3),
                                   const tensor& weights_size = tensor(2, 1, 16, 3),
                                   bool expect_vload8 = true,
                                   bool pad_broadcast = false,
                                   bool pad_output = false,
                                   format::type broadcast_format = format::bfyx,
                                   const vload8_padding_options& padding_options = {}) {
    auto& engine = get_test_engine();
    const layout values_layout(data_type, format::bfyx, values_size);
    const layout weights_layout(data_type, format::bfyx, weights_size);
    const bool matching_batch_padding = padding_options.upper_batch != 0;
    const padding matching_padding({0, 0, 0, 0}, {padding_options.upper_batch, 0, 0, 0});
    const bool reorder_output = pad_output || matching_batch_padding;

    auto values = engine.allocate_memory(values_layout);
    auto weights = engine.allocate_memory(weights_layout);
    VF<T> values_data(values_layout.count());
    VF<T> weights_data(weights_layout.count());
    for (size_t i = 0; i < values_data.size(); ++i)
        values_data[i] = T((static_cast<int>(i % 29) - 14) * 0.125f);
    for (size_t i = 0; i < weights_data.size(); ++i)
        weights_data[i] = T((static_cast<int>(i % 13) - 6) * 0.0625f);
    set_values(values, values_data);
    set_values(weights, weights_data);

    auto make_topology = [&](const primitive_id& eltwise_id) {
        topology topo;
        topo.add(input_layout("values", values_layout));
        topo.add(input_layout("weights", weights_layout));
        primitive_id values_id = "values";
        primitive_id weights_id = "weights";
        if (matching_batch_padding) {
            values_id = "values_prepared";
            topo.add(reorder(values_id, input_info("values"), values_layout.with_padding(matching_padding)));
            if (padding_options.pad_weights) {
                weights_id = "weights_prepared";
                topo.add(reorder(weights_id, input_info("weights"), weights_layout.with_padding(matching_padding)));
            }
        } else if (pad_broadcast || broadcast_format != format::bfyx) {
            weights_id = "weights_prepared";
            const layout prepared_layout(data_type, broadcast_format, weights_size, pad_broadcast ? padding{{0, 0, 0, 1}, 0} : padding{});
            topo.add(reorder(weights_id, input_info("weights"), prepared_layout));
        }
        const std::vector<input_info> inputs = broadcast_first ? std::vector<input_info>{input_info(weights_id), input_info(values_id)}
                                                               : std::vector<input_info>{input_info(values_id), input_info(weights_id)};
        auto eltwise_prim = eltwise(eltwise_id, inputs, eltwise_mode::prod, DEFAULT_BROADCAST_SPEC);
        if (pad_output)
            eltwise_prim.output_paddings = {padding({0, 0, 0, 1}, {0, 0, 0, 0})};
        if (matching_batch_padding)
            eltwise_prim.output_paddings = {matching_padding};
        topo.add(eltwise_prim);
        if (reorder_output)
            topo.add(reorder(eltwise_id + "_out", input_info(eltwise_id), layout(data_type, format::bfyx, values_size)));
        return topo;
    };

    const auto opt_output_id = reorder_output ? primitive_id("eltwise_opt_out") : primitive_id("eltwise_opt");
    ExecutionConfig opt_config = get_test_default_config(engine);
    opt_config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{opt_output_id}));
    network opt_network(engine, make_topology("eltwise_opt"), opt_config);
    opt_network.set_input_data("values", values);
    opt_network.set_input_data("weights", weights);
    const auto opt_info = opt_network.get_primitive_info("eltwise_opt");
    if (expect_vload8) {
        ASSERT_NE(opt_info.find("eltwise_simple_vload8"), std::string::npos) << opt_info;
    } else {
        ASSERT_EQ(opt_info.find("eltwise_simple_vload8"), std::string::npos) << opt_info;
    }
    auto opt_output = opt_network.execute().at(opt_output_id).get_memory();

    const auto ref_output_id = reorder_output ? primitive_id("eltwise_ref_out") : primitive_id("eltwise_ref");
    ExecutionConfig ref_config = get_test_default_config(engine);
    ref_config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{ref_output_id}));
    ref_config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"eltwise_ref", {format::bfyx, "generic_eltwise_ref"}}}));
    network ref_network(engine, make_topology("eltwise_ref"), ref_config);
    ref_network.set_input_data("values", values);
    ref_network.set_input_data("weights", weights);
    auto ref_output = ref_network.execute().at(ref_output_id).get_memory();

    mem_lock<T, mem_lock_type::read> opt_ptr(opt_output, get_test_stream());
    mem_lock<T, mem_lock_type::read> ref_ptr(ref_output, get_test_stream());
    ASSERT_EQ(opt_output->get_layout().count(), ref_output->get_layout().count());
    ASSERT_EQ(std::memcmp(opt_ptr.data(), ref_ptr.data(), opt_output->get_layout().bytes_count()), 0);
}

TEST(eltwise_gpu, vload8_f16_feature_broadcast_bit_exact) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, false);
}

TEST(eltwise_gpu, vload8_f16_feature_broadcast_first_bit_exact) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, true);
}

TEST(eltwise_gpu, vload8_f32_feature_broadcast_bit_exact) {
    test_vload8_feature_broadcast<float>(data_types::f32, false);
}

TEST(eltwise_gpu, vload8_f32_feature_broadcast_first_bit_exact) {
    test_vload8_feature_broadcast<float>(data_types::f32, true);
}

TEST(eltwise_gpu, vload8_bf16_feature_broadcast_bit_exact) {
    test_vload8_feature_broadcast<ov::bfloat16>(data_types::bf16, false);
}

TEST(eltwise_gpu, vload8_bf16_feature_broadcast_first_bit_exact) {
    test_vload8_feature_broadcast<ov::bfloat16>(data_types::bf16, true);
}

TEST(eltwise_gpu, vload8_rejects_unaligned_feature_plane) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, false, tensor(2, 4, 5, 3), tensor(2, 1, 5, 3), false);
}

TEST(eltwise_gpu, vload8_rejects_padded_broadcast_input) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, false, tensor(2, 4, 16, 3), tensor(2, 1, 16, 3), false, true);
}

TEST(eltwise_gpu, vload8_same_shape_regression_bit_exact) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, false, tensor(2, 4, 16, 3), tensor(2, 4, 16, 3));
}

TEST(eltwise_gpu, vload8_scalar_first_broadcast_bit_exact) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, true, tensor(2, 4, 16, 3), tensor(1, 1, 1, 1));
}

TEST(eltwise_gpu, vload8_rejects_padded_output) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, false, tensor(2, 4, 16, 3), tensor(2, 1, 16, 3), false, false, true);
}

TEST(eltwise_gpu, vload8_matching_batch_padding_regression_bit_exact) {
    vload8_padding_options padding_options;
    padding_options.upper_batch = 1;
    test_vload8_feature_broadcast<float>(data_types::f32, false, tensor(2, 4, 16, 3), tensor(2, 4, 16, 3), true, false, false, format::bfyx, padding_options);
}

TEST(eltwise_gpu, vload8_rejects_unaligned_logical_size_with_matching_batch_padding) {
    vload8_padding_options padding_options;
    padding_options.upper_batch = 3;
    padding_options.pad_weights = false;
    test_vload8_feature_broadcast<float>(data_types::f32, false, tensor(1, 1, 10, 1), tensor(1, 1, 1, 1), false, false, false, format::bfyx, padding_options);
}

TEST(eltwise_gpu, vload8_accepts_aligned_logical_size_with_unaligned_physical_padding) {
    const layout padded_output(data_types::f32, format::bfyx, tensor(8, 1, 1, 1), padding({0, 0, 0, 0}, {1, 0, 0, 0}));
    ASSERT_EQ(padded_output.count(), size_t(8));
    ASSERT_EQ(padded_output.get_linear_size(), size_t(9));

    vload8_padding_options padding_options;
    padding_options.upper_batch = 1;
    padding_options.pad_weights = false;
    test_vload8_feature_broadcast<float>(data_types::f32, false, tensor(8, 1, 1, 1), tensor(1, 1, 1, 1), true, false, false, format::bfyx, padding_options);
}

TEST(eltwise_gpu, vload8_supports_shape_agnostic_feature_broadcast) {
    auto params = make_vload8_feature_broadcast_params(16, 3);
    eltwise_kernel_vload8_for_test kernel;
    params.is_shape_agnostic = true;
    ASSERT_TRUE(kernel.Validate(params));
    params.is_shape_agnostic = false;
    ASSERT_TRUE(kernel.Validate(params));
}

TEST(eltwise_gpu, vload8_dynamic_validate_rejections) {
    namespace ks = kernel_selector;
    eltwise_kernel_vload8_for_test kernel;

    auto make_dyn_params = [](ks::Datatype dt, ks::DataLayout layout, ks::EltwiseMode mode) {
        ks::eltwise_params params;
        params.is_shape_agnostic = true;
        ks::DataTensor t(std::vector<size_t>{1, 16, 1, 2}, dt, layout);
        params.inputs = {t, t};
        params.outputs = {t};
        params.operations.push_back({{ks::eltwise_params::InputType::Buffer(0), ks::eltwise_params::InputType::Buffer(1)}, mode});
        return params;
    };

    ASSERT_TRUE(kernel.Validate(make_dyn_params(ks::Datatype::F16, ks::DataLayout::bfyx, ks::EltwiseMode::ADD)));
    ASSERT_TRUE(kernel.Validate(make_dyn_params(ks::Datatype::F16, ks::DataLayout::bfzyx, ks::EltwiseMode::MUL)));

    // Reject blocked formats (handled by EltwiseKernel_blocked_opt / Ref)
    ASSERT_FALSE(kernel.Validate(make_dyn_params(ks::Datatype::F16, ks::DataLayout::b_fs_yx_fsv16, ks::EltwiseMode::ADD)));

    // Reject bool-producing comparison modes
    ASSERT_FALSE(kernel.Validate(make_dyn_params(ks::Datatype::F16, ks::DataLayout::bfyx, ks::EltwiseMode::EQ)));
    ASSERT_FALSE(kernel.Validate(make_dyn_params(ks::Datatype::F32, ks::DataLayout::bfyx, ks::EltwiseMode::LT)));

    // Reject non-empty stride
    auto strided_params = make_dyn_params(ks::Datatype::F16, ks::DataLayout::bfyx, ks::EltwiseMode::ADD);
    strided_params.stride = {{2, 2, 1}, {2, 2, 1}};
    ASSERT_FALSE(kernel.Validate(strided_params));

    // Reject BF16 with fused ops
    auto bf16_fused = make_dyn_params(ks::Datatype::BF16, ks::DataLayout::bfyx, ks::EltwiseMode::ADD);
    ks::fused_operation_desc fused_act;
    fused_act.op_params = std::make_shared<ks::activation_fuse_params>(ks::base_activation_params{ks::ActivationFunction::SWISH, 1.0f, 0.0f});
    fused_act.op_id = 0;
    fused_act.output_tensors = {ks::DataTensor(std::vector<size_t>{1, 16, 1, 2}, ks::Datatype::BF16, ks::DataLayout::bfyx)};
    bf16_fused.fused_ops.push_back(fused_act);
    ASSERT_FALSE(kernel.Validate(bf16_fused));

    // Accept valid F16/F32 legacy activations on dynamic path (single-activation fusion via set_default_params)
    auto f16_relu_params = make_dyn_params(ks::Datatype::F16, ks::DataLayout::bfyx, ks::EltwiseMode::ADD);
    f16_relu_params.activations.push_back({ks::ActivationFunction::RELU, 0.0f, 0.0f});
    ASSERT_TRUE(kernel.Validate(f16_relu_params));

    auto f16_swish_params = make_dyn_params(ks::Datatype::F16, ks::DataLayout::bfyx, ks::EltwiseMode::ASSIGN);
    f16_swish_params.inputs = {f16_swish_params.inputs[0]};
    f16_swish_params.operations = {{{ks::eltwise_params::InputType::Buffer(0)}, ks::EltwiseMode::ASSIGN}};
    f16_swish_params.activations.push_back({ks::ActivationFunction::SWISH, 1.0f, 0.0f});
    ASSERT_TRUE(kernel.Validate(f16_swish_params));

    auto f32_gelu_params = make_dyn_params(ks::Datatype::F32, ks::DataLayout::bfzyx, ks::EltwiseMode::ADD);
    f32_gelu_params.activations.push_back({ks::ActivationFunction::GELU, 0.0f, 0.0f});
    ASSERT_TRUE(kernel.Validate(f32_gelu_params));

    auto f32_clamp_params = make_dyn_params(ks::Datatype::F32, ks::DataLayout::bfyx, ks::EltwiseMode::MUL);
    f32_clamp_params.activations.push_back({ks::ActivationFunction::CLAMP, -1.0f, 6.0f});
    ASSERT_TRUE(kernel.Validate(f32_clamp_params));

    // Reject simultaneous legacy activations + modern fused_ops
    auto both_act_and_fused = f16_relu_params;
    ks::fused_operation_desc f16_fused_act;
    f16_fused_act.op_params = std::make_shared<ks::activation_fuse_params>(ks::base_activation_params{ks::ActivationFunction::SWISH, 1.0f, 0.0f});
    f16_fused_act.op_id = 0;
    f16_fused_act.output_tensors = {ks::DataTensor(std::vector<size_t>{1, 16, 1, 2}, ks::Datatype::F16, ks::DataLayout::bfyx)};
    both_act_and_fused.fused_ops.push_back(f16_fused_act);
    ASSERT_FALSE(kernel.Validate(both_act_and_fused));

    // Reject BF16 and integer types with legacy activations on dynamic path
    auto bf16_act_params = make_dyn_params(ks::Datatype::BF16, ks::DataLayout::bfyx, ks::EltwiseMode::ADD);
    bf16_act_params.activations.push_back({ks::ActivationFunction::SWISH, 1.0f, 0.0f});
    ASSERT_FALSE(kernel.Validate(bf16_act_params));

    auto i32_act_params = make_dyn_params(ks::Datatype::INT32, ks::DataLayout::bfyx, ks::EltwiseMode::ADD);
    i32_act_params.activations.push_back({ks::ActivationFunction::RELU, 0.0f, 0.0f});
    ASSERT_FALSE(kernel.Validate(i32_act_params));
}

namespace {
template <typename T>
void compare_dynamic_eltwise_bit_exact(const memory::ptr& opt_mem, const memory::ptr& ref_mem) {
    ASSERT_EQ(opt_mem->get_layout().count(), ref_mem->get_layout().count());
    ASSERT_EQ(opt_mem->get_layout().bytes_count(), ref_mem->get_layout().bytes_count());
    mem_lock<T, mem_lock_type::read> opt_ptr(opt_mem, get_test_stream());
    mem_lock<T, mem_lock_type::read> ref_ptr(ref_mem, get_test_stream());
    ASSERT_EQ(std::memcmp(opt_ptr.data(), ref_ptr.data(), opt_mem->get_layout().bytes_count()), 0);
}
}  // namespace

TEST(eltwise_gpu, vload8_dynamic_3d_llm_equal_and_multi_shape_f16) {
    skip_if_no_fp16();
    auto& engine = get_test_engine();

    const layout dyn_layout{ov::PartialShape{ov::Dimension::dynamic(), 1, 2880}, data_types::f16, format::bfyx};

    auto make_topo = [&](const primitive_id& ew_id) {
        topology topo;
        topo.add(input_layout("in0", dyn_layout));
        topo.add(input_layout("in1", dyn_layout));
        topo.add(eltwise(ew_id, {input_info("in0"), input_info("in1")}, eltwise_mode::sum, DEFAULT_BROADCAST_SPEC));
        return topo;
    };

    ExecutionConfig opt_cfg = get_test_default_config(engine);
    opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    opt_cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"ew_opt"}));
    network opt_net(engine, make_topo("ew_opt"), opt_cfg);

    ExecutionConfig ref_cfg = get_test_default_config(engine);
    ref_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ref_cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"ew_ref"}));
    ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"ew_ref", {format::bfyx, "generic_eltwise_ref", impl_types::ocl}},
    }));
    network ref_net(engine, make_topo("ew_ref"), ref_cfg);

    const auto opt_info = opt_net.get_primitive_info("ew_opt");
    ASSERT_NE(opt_info.find("eltwise_simple_vload8"), std::string::npos) << opt_info;
    ASSERT_TRUE(opt_net.get_primitive("ew_opt")->get_impl()->is_dynamic());

    // Execute both 1-token decode and multi-token prefill on the same dynamic network.
    for (size_t seq_len : {size_t{1}, size_t{17}}) {
        const layout mem_layout{ov::PartialShape{static_cast<int64_t>(seq_len), 1, 2880}, data_types::f16, format::bfyx};
        auto in0 = engine.allocate_memory(mem_layout);
        auto in1 = engine.allocate_memory(mem_layout);
        VF<ov::float16> d0(mem_layout.count());
        VF<ov::float16> d1(mem_layout.count());
        for (size_t i = 0; i < d0.size(); ++i) {
            d0[i] = ov::float16((static_cast<int>(i % 31) - 15) * 0.125f);
            d1[i] = ov::float16((static_cast<int>(i % 19) - 9) * 0.25f);
        }
        set_values(in0, d0);
        set_values(in1, d1);

        opt_net.set_input_data("in0", in0);
        opt_net.set_input_data("in1", in1);
        auto opt_out = opt_net.execute().at("ew_opt").get_memory();

        ref_net.set_input_data("in0", in0);
        ref_net.set_input_data("in1", in1);
        auto ref_out = ref_net.execute().at("ew_ref").get_memory();

        compare_dynamic_eltwise_bit_exact<ov::float16>(opt_out, ref_out);
    }
}

TEST(eltwise_gpu, vload8_dynamic_3d_variadicsplit_bias_add_f16) {
    skip_if_no_fp16();
    auto& engine = get_test_engine();

    // Mirrors gpt-oss-20b QKV VariadicSplit [?, 1, 5120] -> [4096, 512, 512] (dynamic padding on Y) + 1D bias Add.
    const layout dyn_qkv_layout{ov::PartialShape{ov::Dimension::dynamic(), 1, 5120}, data_types::f16, format::bfyx};
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_mem = engine.allocate_memory({{3}, data_types::i64, format::bfyx});
    auto bias_q_mem = engine.allocate_memory({ov::PartialShape{1, 1, 4096}, data_types::f16, format::bfyx});
    auto bias_v_mem = engine.allocate_memory({ov::PartialShape{1, 1, 512}, data_types::f16, format::bfyx});
    set_values<int64_t>(axis_mem, {2});
    set_values<int64_t>(splits_mem, {4096, 512, 512});

    VF<ov::float16> bias_q_data(4096), bias_v_data(512);
    for (size_t i = 0; i < bias_q_data.size(); ++i)
        bias_q_data[i] = ov::float16((static_cast<int>(i % 23) - 11) * 0.0625f);
    for (size_t i = 0; i < bias_v_data.size(); ++i)
        bias_v_data[i] = ov::float16((static_cast<int>(i % 17) - 8) * 0.125f);
    set_values(bias_q_mem, bias_q_data);
    set_values(bias_v_mem, bias_v_data);

    auto make_topo = [&]() {
        topology topo;
        topo.add(input_layout("qkv", dyn_qkv_layout));
        topo.add(data("split_axis", axis_mem));
        topo.add(data("splits", splits_mem));
        topo.add(data("bias_q", bias_q_mem));
        topo.add(data("bias_v", bias_v_mem));
        const auto op_mode = crop_ngraph_op_mode::variadic_split;
        topo.add(crop("split.q", {input_info("qkv"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 0, 2));
        topo.add(crop("split.k", {input_info("qkv"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 1, 2));
        topo.add(crop("split.v", {input_info("qkv"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 2, 2));
        topo.add(eltwise("add_q", {input_info("split.q"), input_info("bias_q")}, eltwise_mode::sum, DEFAULT_BROADCAST_SPEC));
        topo.add(eltwise("add_v", {input_info("split.v"), input_info("bias_v")}, eltwise_mode::sum, DEFAULT_BROADCAST_SPEC));
        return topo;
    };

    ExecutionConfig opt_cfg = get_test_default_config(engine);
    opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
    opt_cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"add_q", "add_v"}));
    network opt_net(engine, make_topo(), opt_cfg);

    ExecutionConfig ref_cfg = opt_cfg;
    ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"add_q", {format::bfyx, "generic_eltwise_ref", impl_types::ocl}},
        {"add_v", {format::bfyx, "generic_eltwise_ref", impl_types::ocl}},
    }));
    network ref_net(engine, make_topo(), ref_cfg);

    ASSERT_NE(opt_net.get_primitive_info("add_q").find("eltwise_simple_vload8"), std::string::npos) << opt_net.get_primitive_info("add_q");
    ASSERT_NE(opt_net.get_primitive_info("add_v").find("eltwise_simple_vload8"), std::string::npos) << opt_net.get_primitive_info("add_v");

    for (size_t seq_len : {size_t{1}, size_t{9}}) {
        const layout qkv_mem_layout{ov::PartialShape{static_cast<int64_t>(seq_len), 1, 5120}, data_types::f16, format::bfyx};
        auto qkv_mem = engine.allocate_memory(qkv_mem_layout);
        VF<ov::float16> qkv_data(qkv_mem_layout.count());
        for (size_t i = 0; i < qkv_data.size(); ++i)
            qkv_data[i] = ov::float16((static_cast<int>(i % 29) - 14) * 0.0625f);
        set_values(qkv_mem, qkv_data);

        opt_net.set_input_data("qkv", qkv_mem);
        auto opt_outs = opt_net.execute();

        ref_net.set_input_data("qkv", qkv_mem);
        auto ref_outs = ref_net.execute();

        compare_dynamic_eltwise_bit_exact<ov::float16>(opt_outs.at("add_q").get_memory(), ref_outs.at("add_q").get_memory());
        compare_dynamic_eltwise_bit_exact<ov::float16>(opt_outs.at("add_v").get_memory(), ref_outs.at("add_v").get_memory());
    }
}

TEST(eltwise_gpu, vload8_dynamic_3d_phi4_variadicsplit_swish_awq_mul_f16) {
    skip_if_no_fp16();
    auto& engine = get_test_engine();

    // Mirrors phi-4-mini MLP: VariadicSplit([?, 1, 512] -> 256 + 256)
    //   out0 (crop + fused Swish) -> Mul(scale [1, 1, 256]) fused with Mul(out1 with dyn_pad_dims[Y]).
    const layout dyn_in_layout{ov::PartialShape{ov::Dimension::dynamic(), 1, 512}, data_types::f16, format::bfyx};
    auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
    auto splits_mem = engine.allocate_memory({{2}, data_types::i64, format::bfyx});
    auto scale_mem = engine.allocate_memory({ov::PartialShape{1, 1, 256}, data_types::f16, format::bfyx});
    set_values<int64_t>(axis_mem, {2});
    set_values<int64_t>(splits_mem, {256, 256});

    VF<ov::float16> scale_data(256);
    for (size_t i = 0; i < scale_data.size(); ++i)
        scale_data[i] = ov::float16(0.5f + static_cast<float>(i % 7) * 0.125f);
    set_values(scale_mem, scale_data);

    auto make_topo = [&]() {
        topology topo;
        topo.add(input_layout("gate_up", dyn_in_layout));
        topo.add(data("split_axis", axis_mem));
        topo.add(data("splits", splits_mem));
        topo.add(data("awq_scale", scale_mem));
        const auto op_mode = crop_ngraph_op_mode::variadic_split;
        topo.add(crop("split.out0", {input_info("gate_up"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 0, 2));
        topo.add(crop("split.out1", {input_info("gate_up"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 1, 2));
        topo.add(activation("swish", input_info("split.out0"), activation_func::swish, {1.0f, 0.0f}));
        topo.add(eltwise("awq_mul", {input_info("swish"), input_info("awq_scale")}, eltwise_mode::prod, DEFAULT_BROADCAST_SPEC));
        topo.add(eltwise("mlp_mul", {input_info("awq_mul"), input_info("split.out1")}, eltwise_mode::prod, DEFAULT_BROADCAST_SPEC));
        topo.add(reorder("out", input_info("mlp_mul"), format::bfyx, data_types::f32));
        return topo;
    };

    ExecutionConfig opt_cfg = get_test_default_config(engine);
    opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
    network opt_net(engine, make_topo(), opt_cfg);

    ExecutionConfig ref_cfg = opt_cfg;
    ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"split.out0", {format::bfyx, "generic_eltwise_ref", impl_types::ocl}},
        {"awq_mul", {format::bfyx, "generic_eltwise_ref", impl_types::ocl}},
    }));
    network ref_net(engine, make_topo(), ref_cfg);

    const auto split0_inst = opt_net.get_primitive("split.out0");
    ASSERT_NE(split0_inst->get_impl(), nullptr);
    ASSERT_TRUE(split0_inst->get_impl()->is_dynamic());
    ASSERT_EQ(split0_inst->get_impl()->get_kernel_name(), "eltwise_simple_vload8");
    ASSERT_GE(split0_inst->get_node().get_fused_primitives().size(), size_t{1});

    const auto awq_inst = opt_net.get_primitive("awq_mul");
    ASSERT_NE(awq_inst->get_impl(), nullptr);
    ASSERT_TRUE(awq_inst->get_impl()->is_dynamic());
    ASSERT_EQ(awq_inst->get_impl()->get_kernel_name(), "eltwise_simple_vload8");
    ASSERT_GE(awq_inst->get_node().get_fused_primitives().size(), size_t{1});

    for (size_t seq_len : {size_t{1}, size_t{11}}) {
        const layout mem_layout{ov::PartialShape{static_cast<int64_t>(seq_len), 1, 512}, data_types::f16, format::bfyx};
        auto mem = engine.allocate_memory(mem_layout);
        VF<ov::float16> data_vec(mem_layout.count());
        for (size_t i = 0; i < data_vec.size(); ++i)
            data_vec[i] = ov::float16((static_cast<int>(i % 25) - 12) * 0.125f);
        set_values(mem, data_vec);

        opt_net.set_input_data("gate_up", mem);
        auto opt_out = opt_net.execute().at("out").get_memory();

        ref_net.set_input_data("gate_up", mem);
        auto ref_out = ref_net.execute().at("out").get_memory();

        ASSERT_EQ(opt_out->get_layout().count(), ref_out->get_layout().count());
        mem_lock<float, mem_lock_type::read> opt_ptr(opt_out, get_test_stream());
        mem_lock<float, mem_lock_type::read> ref_ptr(ref_out, get_test_stream());
        for (size_t i = 0; i < opt_out->get_layout().count(); ++i) {
            ASSERT_NEAR(opt_ptr[i], ref_ptr[i], 1e-2f) << "idx=" << i;
        }
    }
}

TEST(eltwise_gpu, vload8_dynamic_legacy_activations_vec_and_tail) {
    skip_if_no_fp16();
    auto& engine = get_test_engine();

    struct ActCase {
        activation_func func;
        activation_additional_params params;
    };
    const std::vector<ActCase> act_cases = {
        {activation_func::swish, {1.0f, 0.0f}},
        {activation_func::relu, {0.0f, 0.0f}},
        {activation_func::gelu, {0.0f, 0.0f}},
        {activation_func::clamp, {-0.5f, 1.5f}},
    };

    auto run_dt = [&](data_types dt, float tol) {
        const layout dyn_layout{ov::PartialShape::dynamic(3), dt, format::bfyx};

        for (const auto& ac : act_cases) {
            auto make_topo = [&]() {
                topology topo;
                topo.add(input_layout("in0", dyn_layout));
                topo.add(input_layout("in1", dyn_layout));
                topo.add(eltwise("ew", {input_info("in0"), input_info("in1")}, eltwise_mode::sum, DEFAULT_BROADCAST_SPEC));
                topo.add(activation("act", input_info("ew"), ac.func, ac.params));
                topo.add(reorder("out", input_info("act"), format::bfyx, data_types::f32));
                return topo;
            };

            ExecutionConfig opt_cfg = get_test_default_config(engine);
            opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
            network opt_net(engine, make_topo(), opt_cfg);

            ExecutionConfig ref_cfg = opt_cfg;
            ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
                {"ew", {format::bfyx, "generic_eltwise_ref", impl_types::ocl}},
            }));
            network ref_net(engine, make_topo(), ref_cfg);

            const auto ew_inst = opt_net.get_primitive("ew");
            ASSERT_NE(ew_inst->get_impl(), nullptr);
            ASSERT_TRUE(ew_inst->get_impl()->is_dynamic());
            ASSERT_EQ(ew_inst->get_impl()->get_kernel_name(), "eltwise_simple_vload8");
            ASSERT_EQ(ew_inst->get_node().get_fused_primitives().size(), size_t{1});

            // Inner dim 19 exercises both 8-wide vectors (0..15) and HAS_INNER_TAIL scalar tail (16..18);
            // inner dim 16 exercises full 8-wide vectors with inner broadcast.
            const std::vector<std::pair<ov::Shape, ov::Shape>> shape_pairs = {
                {{2, 3, 19}, {1, 3, 19}},
                {{1, 2, 16}, {1, 1, 1}},
            };

            for (const auto& sp : shape_pairs) {
                const layout l0{ov::PartialShape(sp.first), dt, format::bfyx};
                const layout l1{ov::PartialShape(sp.second), dt, format::bfyx};
                auto m0 = engine.allocate_memory(l0);
                auto m1 = engine.allocate_memory(l1);
                if (dt == data_types::f16) {
                    VF<ov::float16> d0(l0.count()), d1(l1.count());
                    for (size_t i = 0; i < d0.size(); ++i)
                        d0[i] = ov::float16((static_cast<int>(i % 21) - 10) * 0.25f);
                    for (size_t i = 0; i < d1.size(); ++i)
                        d1[i] = ov::float16((static_cast<int>(i % 13) - 6) * 0.125f);
                    set_values(m0, d0);
                    set_values(m1, d1);
                } else {
                    VF<float> d0(l0.count()), d1(l1.count());
                    for (size_t i = 0; i < d0.size(); ++i)
                        d0[i] = (static_cast<int>(i % 21) - 10) * 0.25f;
                    for (size_t i = 0; i < d1.size(); ++i)
                        d1[i] = (static_cast<int>(i % 13) - 6) * 0.125f;
                    set_values(m0, d0);
                    set_values(m1, d1);
                }

                opt_net.set_input_data("in0", m0);
                opt_net.set_input_data("in1", m1);
                auto opt_out = opt_net.execute().at("out").get_memory();

                ref_net.set_input_data("in0", m0);
                ref_net.set_input_data("in1", m1);
                auto ref_out = ref_net.execute().at("out").get_memory();

                ASSERT_EQ(opt_out->get_layout().count(), ref_out->get_layout().count());
                mem_lock<float, mem_lock_type::read> opt_ptr(opt_out, get_test_stream());
                mem_lock<float, mem_lock_type::read> ref_ptr(ref_out, get_test_stream());
                for (size_t i = 0; i < opt_out->get_layout().count(); ++i) {
                    ASSERT_NEAR(opt_ptr[i], ref_ptr[i], tol) << "idx=" << i;
                }
            }
        }
    };

    run_dt(data_types::f16, 1e-3f);
    run_dt(data_types::f32, 1e-5f);
}

TEST(eltwise_gpu, vload8_dynamic_4d_and_5d_bfzyx_broadcast_tails_and_unaligned_pad) {
    skip_if_no_fp16();
    auto& engine = get_test_engine();

    // 1) 4D [?, ?, 35, 256] + fused scalar Mul (gemma-4-e2b Add_4 pattern)
    {
        const layout dyn_4d{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 35, 256}, data_types::f16, format::bfyx};
        auto scale = engine.allocate_memory({ov::PartialShape{1, 1, 1, 1}, data_types::f16, format::bfyx});
        set_values<ov::float16>(scale, {ov::float16(0.70703125f)});

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in0", dyn_4d));
            topo.add(input_layout("in1", dyn_4d));
            topo.add(data("scale", scale));
            topo.add(eltwise("add", {input_info("in0"), input_info("in1")}, eltwise_mode::sum, DEFAULT_BROADCAST_SPEC));
            topo.add(eltwise("mul", {input_info("add"), input_info("scale")}, eltwise_mode::prod, DEFAULT_BROADCAST_SPEC));
            topo.add(reorder("out", input_info("mul"), format::bfyx, data_types::f32));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"add", {format::bfyx, "generic_eltwise_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        const auto add_inst = opt_net.get_primitive("add");
        ASSERT_NE(add_inst->get_impl(), nullptr);
        ASSERT_EQ(add_inst->get_impl()->get_kernel_name(), "eltwise_simple_vload8");
        ASSERT_GE(add_inst->get_node().get_fused_primitives().size(), size_t{1});

        const layout mem_4d{ov::PartialShape{3, 1, 35, 256}, data_types::f16, format::bfyx};
        auto m0 = engine.allocate_memory(mem_4d);
        auto m1 = engine.allocate_memory(mem_4d);
        VF<ov::float16> d0(mem_4d.count()), d1(mem_4d.count());
        for (size_t i = 0; i < d0.size(); ++i) {
            d0[i] = ov::float16((static_cast<int>(i % 19) - 9) * 0.125f);
            d1[i] = ov::float16((static_cast<int>(i % 23) - 11) * 0.0625f);
        }
        set_values(m0, d0);
        set_values(m1, d1);

        opt_net.set_input_data("in0", m0);
        opt_net.set_input_data("in1", m1);
        auto opt_out = opt_net.execute().at("out").get_memory();

        ref_net.set_input_data("in0", m0);
        ref_net.set_input_data("in1", m1);
        auto ref_out = ref_net.execute().at("out").get_memory();

        compare_dynamic_eltwise_bit_exact<float>(opt_out, ref_out);
    }

    // 2) Fully dynamic 4D with non-multiple-of-8 tails, runtime inner-axis broadcast, and unaligned dynamic padding on fused input.
    {
        const layout dyn_in{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};
        const padding::DynamicDimsMask mask("1000");
        const layout dyn_padded{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx, padding{{0, 0, 0, 1}, {0, 0, 0, 1}, mask}};

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in0", dyn_in));
            topo.add(input_layout("in1", dyn_in));
            topo.add(input_layout("in2", dyn_padded));
            topo.add(eltwise("ew1", {input_info("in0"), input_info("in1")}, eltwise_mode::sum, DEFAULT_BROADCAST_SPEC));
            topo.add(eltwise("ew2", {input_info("ew1"), input_info("in2")}, eltwise_mode::prod, DEFAULT_BROADCAST_SPEC));
            topo.add(reorder("out", input_info("ew2"), format::bfyx, data_types::f32));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"ew1", {format::bfyx, "generic_eltwise_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        const auto ew1_inst = opt_net.get_primitive("ew1");
        ASSERT_NE(ew1_inst->get_impl(), nullptr);
        ASSERT_EQ(ew1_inst->get_impl()->get_kernel_name(), "eltwise_simple_vload8");
        ASSERT_GE(ew1_inst->get_node().get_fused_primitives().size(), size_t{1});

        const std::vector<std::pair<ov::Shape, ov::Shape>> shape_pairs = {
            {{2, 3, 4, 19}, {2, 3, 4, 1}},   // inner-X broadcast + non-multiple-of-8 tail (19) + unaligned fused pad
            {{2, 3, 13, 1}, {1, 1, 13, 1}},  // runtime Y-axis vectorization + tail (13)
            {{2, 2, 2, 16}, {1, 1, 1, 16}},  // full vectors + unaligned fused pad (pad_before_x=1 -> scalar fused fallback)
        };

        for (const auto& sp : shape_pairs) {
            const layout l0{ov::PartialShape(sp.first), data_types::f32, format::bfyx};
            const layout l1{ov::PartialShape(sp.second), data_types::f32, format::bfyx};
            const layout l2{ov::PartialShape(sp.first), data_types::f32, format::bfyx, padding{{0, 0, 0, 1}, {0, 0, 0, 1}}};
            auto m0 = engine.allocate_memory(l0);
            auto m1 = engine.allocate_memory(l1);
            auto m2 = engine.allocate_memory(l2);
            VF<float> d0(l0.count()), d1(l1.count()), d2(l2.get_linear_size());
            for (size_t i = 0; i < d0.size(); ++i) {
                d0[i] = static_cast<float>(i % 17) * 0.25f - 2.0f;
            }
            for (size_t i = 0; i < d2.size(); ++i) {
                d2[i] = static_cast<float>(i % 11) * 0.5f - 1.5f;
            }
            for (size_t i = 0; i < d1.size(); ++i) {
                d1[i] = static_cast<float>(i % 13) * 0.125f - 0.5f;
            }
            set_values(m0, d0);
            set_values(m1, d1);
            set_values(m2, d2);

            opt_net.set_input_data("in0", m0);
            opt_net.set_input_data("in1", m1);
            opt_net.set_input_data("in2", m2);
            auto opt_out = opt_net.execute().at("out").get_memory();

            ref_net.set_input_data("in0", m0);
            ref_net.set_input_data("in1", m1);
            ref_net.set_input_data("in2", m2);
            auto ref_out = ref_net.execute().at("out").get_memory();

            compare_dynamic_eltwise_bit_exact<float>(opt_out, ref_out);
        }
    }

    // 3) 5D bfzyx dynamic equal-shape & broadcast with non-multiple-of-8 tail
    {
        const layout dyn_5d{ov::PartialShape::dynamic(5), data_types::f16, format::bfzyx};

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in0", dyn_5d));
            topo.add(input_layout("in1", dyn_5d));
            topo.add(eltwise("ew5d", {input_info("in0"), input_info("in1")}, eltwise_mode::sum, DEFAULT_BROADCAST_SPEC));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"ew5d"}));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"ew5d", {format::bfzyx, "generic_eltwise_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        ASSERT_NE(opt_net.get_primitive_info("ew5d").find("eltwise_simple_vload8"), std::string::npos) << opt_net.get_primitive_info("ew5d");

        const std::vector<std::pair<ov::Shape, ov::Shape>> shape_pairs = {
            {{2, 3, 2, 4, 16}, {1, 3, 1, 1, 16}},
            {{2, 2, 3, 5, 13}, {1, 1, 1, 1, 1}},
        };

        for (const auto& sp : shape_pairs) {
            const layout l0{ov::PartialShape(sp.first), data_types::f16, format::bfzyx};
            const layout l1{ov::PartialShape(sp.second), data_types::f16, format::bfzyx};
            auto m0 = engine.allocate_memory(l0);
            auto m1 = engine.allocate_memory(l1);
            VF<ov::float16> d0(l0.count()), d1(l1.count());
            for (size_t i = 0; i < d0.size(); ++i)
                d0[i] = ov::float16((static_cast<int>(i % 21) - 10) * 0.125f);
            for (size_t i = 0; i < d1.size(); ++i)
                d1[i] = ov::float16((static_cast<int>(i % 15) - 7) * 0.25f);
            set_values(m0, d0);
            set_values(m1, d1);

            opt_net.set_input_data("in0", m0);
            opt_net.set_input_data("in1", m1);
            auto opt_out = opt_net.execute().at("ew5d").get_memory();

            ref_net.set_input_data("in0", m0);
            ref_net.set_input_data("in1", m1);
            auto ref_out = ref_net.execute().at("ew5d").get_memory();

            compare_dynamic_eltwise_bit_exact<ov::float16>(opt_out, ref_out);
        }
    }
}

TEST(eltwise_gpu, vload8_dynamic_bf16_and_caching) {
    auto& engine = get_test_engine();
    const layout dyn_layout{ov::PartialShape::dynamic(4), data_types::bf16, format::bfyx};

    topology topo;
    topo.add(input_layout("in0", dyn_layout));
    topo.add(input_layout("in1", dyn_layout));
    topo.add(eltwise("ew_cached", {input_info("in0"), input_info("in1")}, eltwise_mode::sum, DEFAULT_BROADCAST_SPEC));

    ExecutionConfig opt_cfg = get_test_default_config(engine);
    opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    opt_cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"ew_cached"}));

    auto opt_net = get_network(engine, topo, opt_cfg, get_test_stream_ptr(), true /* is_caching_test */);

    ExecutionConfig ref_cfg = opt_cfg;
    ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"ew_cached", {format::bfyx, "generic_eltwise_ref", impl_types::ocl}},
    }));
    network ref_net(engine, topo, ref_cfg);

    ASSERT_NE(opt_net->get_primitive_info("ew_cached").find("eltwise_simple_vload8"), std::string::npos)
        << opt_net->get_primitive_info("ew_cached");

    const std::vector<std::pair<ov::Shape, ov::Shape>> shapes = {
        {{1, 1, 64, 1}, {1, 1, 64, 1}},
        {{4, 2, 3, 24}, {1, 2, 1, 24}},
    };

    for (const auto& sp : shapes) {
        const layout l0{ov::PartialShape(sp.first), data_types::bf16, format::bfyx};
        const layout l1{ov::PartialShape(sp.second), data_types::bf16, format::bfyx};
        auto m0 = engine.allocate_memory(l0);
        auto m1 = engine.allocate_memory(l1);
        VF<ov::bfloat16> d0(l0.count()), d1(l1.count());
        for (size_t i = 0; i < d0.size(); ++i)
            d0[i] = ov::bfloat16((static_cast<int>(i % 19) - 9) * 0.25f);
        for (size_t i = 0; i < d1.size(); ++i)
            d1[i] = ov::bfloat16((static_cast<int>(i % 13) - 6) * 0.5f);
        set_values(m0, d0);
        set_values(m1, d1);

        opt_net->set_input_data("in0", m0);
        opt_net->set_input_data("in1", m1);
        auto opt_out = opt_net->execute().at("ew_cached").get_memory();

        ref_net.set_input_data("in0", m0);
        ref_net.set_input_data("in1", m1);
        auto ref_out = ref_net.execute().at("ew_cached").get_memory();

        compare_dynamic_eltwise_bit_exact<ov::bfloat16>(opt_out, ref_out);
    }
}

TEST(eltwise_gpu, vload8_rejects_empty_feature_broadcast) {
    eltwise_kernel_vload8_for_test kernel;
    ASSERT_FALSE(kernel.Validate(make_vload8_feature_broadcast_params(0, 3)));
    ASSERT_FALSE(kernel.Validate(make_vload8_feature_broadcast_params(16, 0)));
}

TEST(eltwise_gpu, vload8_rejects_batch_broadcast) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, false, tensor(2, 4, 16, 3), tensor(1, 1, 16, 3), false);
}

TEST(eltwise_gpu, vload8_rejects_spatial_broadcast) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, false, tensor(2, 4, 16, 3), tensor(2, 1, 1, 3), false);
}

TEST(eltwise_gpu, vload8_rejects_blocked_feature_broadcast) {
    skip_if_no_fp16();
    test_vload8_feature_broadcast<ov::float16>(data_types::f16, false, tensor(2, 4, 16, 3), tensor(2, 1, 16, 3), false, false, false, format::b_fs_yx_fsv16);
}

namespace {
template <typename OutputT>
void test_generic_ref_zeros_feature_padding_of_single_element_output(data_types output_type) {
    // A single-element b_fs_yx_fsv16 output has one valid feature lane and 15 padding lanes. The padding-reset
    // work-items of generic_eltwise_ref must store to their own lanes. OUTPUT_GET_INDEX of a single-element tensor is
    // folded to the first element offset, so storing through it made every padding lane overwrite the result.
    constexpr size_t feature_block_size = 16;
    auto& engine = get_test_engine();

    const layout in_layout{ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::b_fs_yx_fsv16};
    auto input = engine.allocate_memory(in_layout);
    std::vector<float> input_data(in_layout.get_linear_size(), 0.0f);
    input_data[0] = 3.0f;
    set_values(input, input_data);
    auto scale = engine.allocate_memory({ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::bfyx});
    set_values(scale, {0.5f});

    topology topology(input_layout("input", in_layout),
                      data("scale", scale),
                      eltwise("eltwise", {input_info("input"), input_info("scale")}, eltwise_mode::prod, output_type));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"eltwise", {format::b_fs_yx_fsv16, "generic_eltwise_ref", impl_types::ocl}},
    }));
    network network(engine, topology, config);
    network.set_input_data("input", input);
    ASSERT_NE(network.get_primitive_info("eltwise").find("generic_eltwise_ref"), std::string::npos);

    // Fill the output with a dirty value to check that the padding lanes are reset.
    auto eltwise_output = network.get_primitive("eltwise")->output_memory_ptr();
    ASSERT_EQ(eltwise_output->get_layout().get_linear_size(), feature_block_size);
    set_values(eltwise_output, std::vector<OutputT>(feature_block_size, OutputT(7.0f)));

    auto outputs = network.execute();
    auto output = outputs.at("eltwise").get_memory();
    ASSERT_TRUE(engine.is_the_same_buffer(*eltwise_output, *output));
    cldnn::mem_lock<OutputT, mem_lock_type::read> output_ptr(output, get_test_stream());
    ASSERT_EQ(static_cast<float>(output_ptr[0]), 1.5f);
    for (size_t lane = 1; lane < feature_block_size; ++lane) {
        ASSERT_EQ(static_cast<float>(output_ptr[lane]), 0.0f) << "padding lane " << lane;
    }
}
}  // namespace

TEST(eltwise_gpu, generic_ref_zeros_feature_padding_of_single_element_output_f32) {
    test_generic_ref_zeros_feature_padding_of_single_element_output<float>(data_types::f32);
}

TEST(eltwise_gpu, generic_ref_zeros_feature_padding_of_single_element_output_f16) {
    skip_if_no_fp16();
    test_generic_ref_zeros_feature_padding_of_single_element_output<ov::float16>(data_types::f16);
}

namespace {
template <typename T>
void verify_fsv16_output_and_padding(const memory::ptr& ref_mem, const memory::ptr& opt_mem) {
    const auto layout = opt_mem->get_layout();
    ASSERT_EQ(layout, ref_mem->get_layout());
    const size_t batch_size = layout.batch();
    const size_t feature_size = layout.feature();
    const size_t y_size = layout.spatial(1);
    const size_t x_size = layout.spatial(0);
    constexpr size_t fsv = 16U;
    const size_t f_blocks = (feature_size + fsv - 1U) / fsv;

    cldnn::mem_lock<T, mem_lock_type::read> ref_ptr(ref_mem, get_test_stream());
    cldnn::mem_lock<T, mem_lock_type::read> opt_ptr(opt_mem, get_test_stream());
    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t fb = 0; fb < f_blocks; ++fb) {
            for (size_t y = 0; y < y_size; ++y) {
                for (size_t x = 0; x < x_size; ++x) {
                    const size_t base_offset = (((b * f_blocks + fb) * y_size + y) * x_size + x) * fsv;
                    for (size_t lane = 0; lane < fsv; ++lane) {
                        const size_t f = fb * fsv + lane;
                        if (f < feature_size) {
                            ASSERT_EQ(opt_ptr[base_offset + lane], ref_ptr[base_offset + lane])
                                << "Mismatch at b=" << b << " f=" << f << " y=" << y << " x=" << x;
                        } else {
                            ASSERT_EQ(static_cast<float>(opt_ptr[base_offset + lane]), 0.0F)
                                << "Non-zero padding at b=" << b << " f=" << f << " y=" << y << " x=" << x;
                        }
                    }
                }
            }
        }
    }
}
}  // namespace

TEST(eltwise_gpu, blocked_opt_dynamic_fsv16_multi_shape_and_broadcast) {
    skip_if_no_fp16();
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const layout dyn_layout{ov::PartialShape::dynamic(4), data_types::f16, format::b_fs_yx_fsv16};
    topology topo(input_layout("input0", dyn_layout),
                  input_layout("input1", dyn_layout),
                  eltwise("eltwise", {input_info("input0"), input_info("input1")}, eltwise_mode::prod));

    ExecutionConfig ref_config = get_test_default_config(engine);
    ref_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ref_config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"eltwise", {format::b_fs_yx_fsv16, "generic_eltwise_ref", impl_types::ocl}},
    }));
    network ref_net(engine, topo, ref_config);

    ExecutionConfig opt_config = get_test_default_config(engine);
    opt_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network opt_net(engine, topo, opt_config);

    const auto* opt_impl = opt_net.get_primitive("eltwise")->get_impl();
    ASSERT_NE(opt_impl, nullptr);
    ASSERT_TRUE(opt_impl->is_dynamic());
    ASSERT_EQ(opt_impl->get_kernel_name(), "eltwise_blocked_opt");

    const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> shapes = {
        {{1, 32, 16, 16}, {1, 32, 1, 1}},
        {{2, 20, 7, 5}, {2, 20, 1, 1}},
        {{2, 1, 8, 6}, {1, 10, 8, 6}},
        {{1, 16, 8, 8}, {1, 1, 8, 8}},
        {{1, 5, 4, 4}, {1, 5, 4, 4}},
        {{1, 8, 4, 4}, {1, 8, 4, 4}},
        {{1, 1, 3, 3}, {1, 1, 3, 3}},
    };

    for (const auto& [shape0, shape1] : shapes) {
        const layout mem_layout0{shape0, data_types::f16, format::b_fs_yx_fsv16};
        const layout mem_layout1{shape1, data_types::f16, format::b_fs_yx_fsv16};
        auto mem0 = engine.allocate_memory(mem_layout0);
        auto mem1 = engine.allocate_memory(mem_layout1);
        set_values(mem0, rg.generate_random_1d<ov::float16>(mem_layout0.get_linear_size(), -4, 4, 4));
        set_values(mem1, rg.generate_random_1d<ov::float16>(mem_layout1.get_linear_size(), -4, 4, 4));

        ref_net.set_input_data("input0", mem0);
        ref_net.set_input_data("input1", mem1);
        auto ref_out = ref_net.execute().at("eltwise").get_memory();

        opt_net.set_input_data("input0", mem0);
        opt_net.set_input_data("input1", mem1);
        auto opt_out = opt_net.execute().at("eltwise").get_memory();

        verify_fsv16_output_and_padding<ov::float16>(ref_out, opt_out);
    }
}

TEST(eltwise_gpu, blocked_opt_dynamic_fsv16_static_channel_se_mul_and_cache) {
    skip_if_no_fp16();
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    const layout dyn_in0{ov::PartialShape{-1, 32, -1, -1}, data_types::f16, format::b_fs_yx_fsv16};
    const layout dyn_in1{ov::PartialShape{-1, 32, 1, 1}, data_types::f16, format::b_fs_yx_fsv16};
    topology topo(input_layout("input0", dyn_in0),
                  input_layout("input1", dyn_in1),
                  eltwise("eltwise", {input_info("input0"), input_info("input1")}, eltwise_mode::prod));

    ExecutionConfig ref_config = get_test_default_config(engine);
    ref_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ref_config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"eltwise", {format::b_fs_yx_fsv16, "generic_eltwise_ref", impl_types::ocl}},
    }));
    network ref_net(engine, topo, ref_config);

    ExecutionConfig opt_config = get_test_default_config(engine);
    opt_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto opt_net = get_network(engine, topo, opt_config, get_test_stream_ptr(), true);

    const auto* opt_impl = opt_net->get_primitive("eltwise")->get_impl();
    ASSERT_NE(opt_impl, nullptr);
    ASSERT_TRUE(opt_impl->is_dynamic());
    ASSERT_EQ(opt_impl->get_kernel_name(), "eltwise_blocked_opt");

    const std::vector<std::pair<ov::PartialShape, ov::PartialShape>> shapes = {
        {{1, 32, 20, 18}, {1, 32, 1, 1}},
        {{3, 32, 8, 12}, {3, 32, 1, 1}},
    };

    for (const auto& [shape0, shape1] : shapes) {
        const layout mem_layout0{shape0, data_types::f16, format::b_fs_yx_fsv16};
        const layout mem_layout1{shape1, data_types::f16, format::b_fs_yx_fsv16};
        auto mem0 = engine.allocate_memory(mem_layout0);
        auto mem1 = engine.allocate_memory(mem_layout1);
        set_values(mem0, rg.generate_random_1d<ov::float16>(mem_layout0.get_linear_size(), -4, 4, 4));
        set_values(mem1, rg.generate_random_1d<ov::float16>(mem_layout1.get_linear_size(), -4, 4, 4));

        ref_net.set_input_data("input0", mem0);
        ref_net.set_input_data("input1", mem1);
        auto ref_out = ref_net.execute().at("eltwise").get_memory();

        opt_net->set_input_data("input0", mem0);
        opt_net->set_input_data("input1", mem1);
        auto opt_out = opt_net->execute().at("eltwise").get_memory();

        verify_fsv16_output_and_padding<ov::float16>(ref_out, opt_out);
    }
}

TEST(eltwise_gpu, blocked_opt_dynamic_fsv16_static_scalar_and_fallbacks) {
    skip_if_no_fp16();
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    auto make_opt_config = [&engine]() {
        ExecutionConfig cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        return cfg;
    };

    // Dynamic fsv16 + static bfyx scalar (also with lower-X padding) should select dynamic eltwise_blocked_opt
    {
        auto scale = engine.allocate_memory({ov::PartialShape{1, 1, 1, 1}, data_types::f16, format::bfyx});
        set_values(scale, {ov::float16(2.5F)});
        auto padded_scale = engine.allocate_memory(layout{ov::PartialShape{1, 1, 1, 1}, data_types::f16, format::bfyx, padding({0, 0, 0, 1}, {0, 0, 0, 0})});
        set_values(padded_scale, {ov::float16(100.0F), ov::float16(2.5F)});

        for (const auto& scale_mem : {scale, padded_scale}) {
            auto make_topo = [&scale_mem]() {
                return topology(input_layout("input0", layout{ov::PartialShape::dynamic(4), data_types::f16, format::b_fs_yx_fsv16}),
                                data("scale", scale_mem),
                                eltwise("eltwise", {input_info("input0"), input_info("scale")}, eltwise_mode::prod));
            };

            ExecutionConfig ref_config = make_opt_config();
            ref_config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
                {"eltwise", {format::b_fs_yx_fsv16, "generic_eltwise_ref", impl_types::ocl}},
            }));
            network ref_net(engine, make_topo(), ref_config);
            network opt_net(engine, make_topo(), make_opt_config());

            const auto* opt_impl = opt_net.get_primitive("eltwise")->get_impl();
            ASSERT_NE(opt_impl, nullptr);
            ASSERT_TRUE(opt_impl->is_dynamic());
            ASSERT_EQ(opt_impl->get_kernel_name(), "eltwise_blocked_opt");

            const layout mem_layout{ov::PartialShape{1, 10, 6, 4}, data_types::f16, format::b_fs_yx_fsv16};
            auto mem0 = engine.allocate_memory(mem_layout);
            set_values(mem0, rg.generate_random_1d<ov::float16>(mem_layout.get_linear_size(), -4, 4, 4));

            ref_net.set_input_data("input0", mem0);
            auto ref_out = ref_net.execute().at("eltwise").get_memory();
            opt_net.set_input_data("input0", mem0);
            auto opt_out = opt_net.execute().at("eltwise").get_memory();
            verify_fsv16_output_and_padding<ov::float16>(ref_out, opt_out);
        }
    }

    // Unsupported vector mode (eq) must fall back to generic_eltwise_ref
    {
        const layout dyn_layout{ov::PartialShape::dynamic(4), data_types::f16, format::b_fs_yx_fsv16};
        topology topo(input_layout("input0", dyn_layout),
                      input_layout("input1", dyn_layout),
                      eltwise("eltwise", {input_info("input0"), input_info("input1")}, eltwise_mode::eq));
        network net(engine, topo, make_opt_config());
        const auto* impl = net.get_primitive("eltwise")->get_impl();
        ASSERT_NE(impl, nullptr);
        ASSERT_TRUE(impl->is_dynamic());
        ASSERT_EQ(impl->get_kernel_name(), "generic_eltwise_ref");
    }

    // Dynamic bfyx second input mixed with dynamic fsv16 must fall back to generic_eltwise_ref
    {
        topology topo(input_layout("input0", layout{ov::PartialShape::dynamic(4), data_types::f16, format::b_fs_yx_fsv16}),
                      input_layout("input1", layout{ov::PartialShape::dynamic(4), data_types::f16, format::bfyx}),
                      eltwise("eltwise", {input_info("input0"), input_info("input1")}, eltwise_mode::sum));
        network net(engine, topo, make_opt_config());
        const auto* impl = net.get_primitive("eltwise")->get_impl();
        ASSERT_NE(impl, nullptr);
        ASSERT_TRUE(impl->is_dynamic());
        ASSERT_EQ(impl->get_kernel_name(), "generic_eltwise_ref");
    }
}

TEST(eltwise_gpu, blocked_opt_dynamic_fsv16_fused_per_channel) {
    skip_if_no_fp16();
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);

    auto make_config = []() {
        ExecutionConfig cfg = get_test_default_config(get_test_engine());
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        return cfg;
    };

    // The per-channel fused input is reordered to fsv16, so the partial vector (C=10) still reads within its feature block
    for (const int64_t channels : {16, 10}) {
        const layout dyn_layout{ov::PartialShape{-1, channels, -1, -1}, data_types::f16, format::b_fs_yx_fsv16};
        const layout scale_layout{ov::PartialShape{1, channels, 1, 1}, data_types::f16, format::bfyx};
        topology topo(input_layout("input0", dyn_layout),
                      input_layout("input1", dyn_layout),
                      input_layout("scale", scale_layout),
                      eltwise("eltwise", {input_info("input0"), input_info("input1")}, eltwise_mode::sum),
                      eltwise("eltwise_fused", {input_info("eltwise"), input_info("scale")}, eltwise_mode::prod),
                      reorder("out", input_info("eltwise_fused"), format::bfyx, data_types::f32));

        ExecutionConfig ref_config = make_config();
        ref_config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"eltwise", {format::b_fs_yx_fsv16, "generic_eltwise_ref", impl_types::ocl}},
        }));
        network ref_net(engine, topo, ref_config);
        network opt_net(engine, topo, make_config());

        const auto opt_inst = opt_net.get_primitive("eltwise");
        const auto& fused_prims = opt_inst->get_node().get_fused_primitives();
        ASSERT_EQ(fused_prims.size(), 1U) << "channels=" << channels;
        ASSERT_EQ(opt_inst->get_node().get_dependency(fused_prims[0].outer_dep_start_idx).get_output_layout().format, format::b_fs_yx_fsv16);
        const auto* opt_impl = opt_inst->get_impl();
        ASSERT_NE(opt_impl, nullptr);
        ASSERT_TRUE(opt_impl->is_dynamic());
        ASSERT_EQ(opt_impl->get_kernel_name(), "eltwise_blocked_opt") << "channels=" << channels;

        const layout mem_layout{ov::PartialShape{2, channels, 5, 3}, data_types::f16, format::b_fs_yx_fsv16};
        auto mem0 = engine.allocate_memory(mem_layout);
        auto mem1 = engine.allocate_memory(mem_layout);
        auto scale = engine.allocate_memory(scale_layout);
        set_values(mem0, rg.generate_random_1d<ov::float16>(mem_layout.get_linear_size(), -4, 4, 4));
        set_values(mem1, rg.generate_random_1d<ov::float16>(mem_layout.get_linear_size(), -4, 4, 4));
        set_values(scale, rg.generate_random_1d<ov::float16>(static_cast<size_t>(channels), -4, 4, 4));

        for (auto* net : {&ref_net, &opt_net}) {
            net->set_input_data("input0", mem0);
            net->set_input_data("input1", mem1);
            net->set_input_data("scale", scale);
        }
        auto ref_out = ref_net.execute().at("out").get_memory();
        auto opt_out = opt_net.execute().at("out").get_memory();

        cldnn::mem_lock<float, mem_lock_type::read> ref_ptr(ref_out, get_test_stream());
        cldnn::mem_lock<float, mem_lock_type::read> opt_ptr(opt_out, get_test_stream());
        ASSERT_EQ(ref_ptr.size(), opt_ptr.size());
        for (size_t i = 0; i < ref_ptr.size(); ++i) {
            ASSERT_EQ(opt_ptr[i], ref_ptr[i]) << "channels=" << channels << " i=" << i;
        }
    }
}

class eltwise_kernel_blocked_opt_for_test : public kernel_selector::EltwiseKernel_blocked_opt {
public:
    using EltwiseKernel_blocked_opt::Validate;
};

namespace {
// Like convert_data_tensor(), only explicit padding is stored as pad (the size-based constructor also stores block alignment there)
kernel_selector::DataTensor make_blocked_opt_fsv16_tensor(size_t channels, size_t pad_before = 0, size_t pad_after = 0) {
    namespace ks = kernel_selector;
    constexpr size_t x = 3;
    constexpr size_t y = 5;
    constexpr size_t batch = 2;
    return ks::DataTensor({ks::Tensor::Dim(x, 1),
                           ks::Tensor::Dim(y, x),
                           ks::Tensor::Dim(channels, x * y, ks::Tensor::Pad(pad_before, pad_after)),
                           ks::Tensor::Dim(batch, x * y * (pad_before + channels + pad_after))},
                          ks::Datatype::F16,
                          ks::DataLayout::b_fs_yx_fsv16);
}
}  // namespace

TEST(eltwise_gpu, blocked_opt_dynamic_rejects_unaligned_fused_vector) {
    namespace ks = kernel_selector;
    const auto make_params = [](size_t channels, const ks::DataTensor& fused_tensor) {
        ks::eltwise_params params;
        params.is_shape_agnostic = true;
        const auto tensor = make_blocked_opt_fsv16_tensor(channels);
        params.inputs = {tensor, tensor};
        params.outputs = {tensor};
        params.operations.push_back({{ks::eltwise_params::InputType::Buffer(0), ks::eltwise_params::InputType::Buffer(1)}, ks::EltwiseMode::ADD});
        ks::fused_operation_desc fused_op;
        fused_op.op_params = std::make_shared<ks::eltwise_fuse_params>(ks::EltwiseMode::MUL, false);
        fused_op.dep_idx_start = 2;
        fused_op.dep_size = 1;
        fused_op.op_id = 0;
        fused_op.tensors = {fused_tensor};
        params.fused_ops.push_back(fused_op);
        return params;
    };
    const auto planar = [](size_t channels) {
        return ks::DataTensor(std::vector<size_t>{1, 1, channels, 1}, ks::Datatype::F16, ks::DataLayout::bfyx);
    };

    eltwise_kernel_blocked_opt_for_test kernel;
    ASSERT_TRUE(kernel.Validate(make_params(16, planar(16))));
    // vload8 of the second vector would read past a 10-element planar tensor
    ASSERT_FALSE(kernel.Validate(make_params(10, planar(10))));
    // A blocked fused tensor is padded to 16 features, so the second vector stays in bounds
    ASSERT_TRUE(kernel.Validate(make_params(10, ks::DataTensor(std::vector<size_t>{1, 1, 10, 1}, ks::Datatype::F16, ks::DataLayout::b_fs_yx_fsv16))));
    // Lower-X padding makes the planar features non-contiguous
    const ks::DataTensor padded_planar({ks::Tensor::Dim(1, 1, ks::Tensor::Pad(1, 0)), ks::Tensor::Dim(1, 2), ks::Tensor::Dim(16, 2), ks::Tensor::Dim(1, 32)},
                                       ks::Datatype::F16,
                                       ks::DataLayout::bfyx,
                                       1);
    ASSERT_FALSE(kernel.Validate(make_params(16, padded_planar)));
    // A lower feature pad of 4 makes the second vector of a blocked fused tensor cross into the next feature block
    ASSERT_FALSE(kernel.Validate(make_params(16, make_blocked_opt_fsv16_tensor(16, 4, 0))));
    ASSERT_TRUE(kernel.Validate(make_params(16, make_blocked_opt_fsv16_tensor(16, 8, 0))));
}

TEST(eltwise_gpu, blocked_opt_dynamic_rejects_feature_padded_output) {
    namespace ks = kernel_selector;
    const auto make_params = [](const ks::DataTensor& output) {
        ks::eltwise_params params;
        params.is_shape_agnostic = true;
        params.inputs = {make_blocked_opt_fsv16_tensor(10), make_blocked_opt_fsv16_tensor(10)};
        params.outputs = {output};
        params.operations.push_back({{ks::eltwise_params::InputType::Buffer(0), ks::eltwise_params::InputType::Buffer(1)}, ks::EltwiseMode::ADD});
        return params;
    };

    eltwise_kernel_blocked_opt_for_test kernel;
    ASSERT_TRUE(kernel.Validate(make_params(make_blocked_opt_fsv16_tensor(10))));
    // A pad that is not a multiple of 16 leaves the upper lanes of the last block outside the dispatch
    ASSERT_FALSE(kernel.Validate(make_params(make_blocked_opt_fsv16_tensor(10, 8, 0))));
    // Tail-lane zeroing would overwrite upper padding that may hold another tensor's data
    ASSERT_FALSE(kernel.Validate(make_params(make_blocked_opt_fsv16_tensor(10, 0, 6))));
}

struct eltwise_layout_test_params {
    eltwise_mode mode;
    std::vector<ov::Dimension::value_type> input0_size;
    std::vector<ov::Dimension::value_type> input1_size;
    format input0_format;
    format input1_format;
    std::string selected_kernel_name;
};

#define CASE_ELTWISE_TEST1  eltwise_mode::sum, {1, 2, 1, 1}, {4, 2, 4, 4}, format::b_fs_yx_fsv16, format::bfyx, "generic_eltwise_ref"
#define CASE_ELTWISE_TEST2  eltwise_mode::sum, {4, 1, 4, 4}, {1, 5, 1, 1}, format::b_fs_yx_fsv16, format::bfyx, "generic_eltwise_ref"
#define CASE_ELTWISE_TEST3  eltwise_mode::sum, {4, 5, 4, 1}, {4, 1, 4, 1}, format::b_fs_yx_fsv16, format::bfyx, "generic_eltwise_ref"
#define CASE_ELTWISE_TEST4  eltwise_mode::sum, {4, 2, 4, 4}, {1, 1, 1, 1}, format::b_fs_yx_fsv16, format::bfyx, "eltwise_blocked_opt"
#define CASE_ELTWISE_TEST5  eltwise_mode::sum, {1, 2, 1, 1}, {4, 2, 4, 4}, format::bfyx, format::b_fs_yx_fsv16, "generic_eltwise_ref"
#define CASE_ELTWISE_TEST6  eltwise_mode::sum, {4, 1, 4, 4}, {1, 5, 1, 1}, format::bfyx, format::b_fs_yx_fsv16, "generic_eltwise_ref"
#define CASE_ELTWISE_TEST7  eltwise_mode::sum, {4, 5, 4, 1}, {4, 1, 4, 1}, format::bfyx, format::b_fs_yx_fsv16, "generic_eltwise_ref"
#define CASE_ELTWISE_TEST8  eltwise_mode::sum, {4, 2, 4, 4}, {1, 1, 1, 1}, format::bfyx, format::b_fs_yx_fsv16, "generic_eltwise_ref"
#define CASE_ELTWISE_TEST9  eltwise_mode::eq,  {4, 2, 4, 4}, {1, 1, 1, 1}, format::b_fs_yx_fsv16, format::bfyx, "generic_eltwise_ref"
#define CASE_ELTWISE_TEST10 eltwise_mode::sum, {4, 8, 1, 1}, {1, 8, 1, 1}, format::b_fs_yx_fsv32, format::bfyx, "eltwise_blocked_opt"
#define CASE_ELTWISE_TEST11 eltwise_mode::sum, {4, 8, 1, 1}, {1, 8, 1, 1}, format::b_fs_yx_fsv16, format::bfyx, "eltwise_blocked_opt"
#define CASE_ELTWISE_TEST12 eltwise_mode::sum, {4, 16, 4, 4}, {1, 16, 1, 1}, format::b_fs_yx_fsv16, format::bfyx, "eltwise_blocked_opt"
#define CASE_ELTWISE_TEST13 eltwise_mode::sum, {4, 7, 4, 4}, {1, 7, 1, 1}, format::b_fs_yx_fsv16, format::bfyx, "generic_eltwise_ref"
#define CASE_ELTWISE_TEST14 eltwise_mode::sum, {1, 8, 1, 1}, {4, 8, 1, 1}, format::bfyx, format::b_fs_yx_fsv32, "generic_eltwise_ref"

class eltwise_layout_test : public BaseEltwiseTest<eltwise_layout_test_params> {
public:
    std::string PrintToString(const eltwise_layout_test_params& params) {
        std::string res;
        res += " format1 (" + format::traits(params.input0_format).str + ")";
        res += " format2 (" + format::traits(params.input1_format).str + ")";

        return res;
    }
};

class eltwise_test_mixed_layout : public eltwise_layout_test {};
TEST_P(eltwise_test_mixed_layout, mixed_layout) {
    auto p = GetParam();
    tests::random_generator rg(GET_SUITE_NAME);

    auto mode = p.mode;
    auto input0_size = p.input0_size;
    auto input1_size = p.input1_size;
    auto format0 = p.input0_format;
    auto format1 = p.input1_format;
    auto selected_kernel = p.selected_kernel_name;

    auto b0 = input0_size[0];
    auto f0 = input0_size[1];
    auto y0 = input0_size[2];
    auto x0 = input0_size[3];

    auto b1 = input1_size[0];
    auto f1 = input1_size[1];
    auto y1 = input1_size[2];
    auto x1 = input1_size[3];

    int min_random = -2, max_random = 2;
    VVVVVVF<float> input1_rnd = rg.generate_random_6d<float>(b0, f0, 1, 1, y0, x0, min_random, max_random);
    VVVVVVF<float> input2_rnd = rg.generate_random_6d<float>(b1, f1, 1, 1, y1, x1, min_random, max_random);
    VF<float> input1_rnd_vec = flatten_6d<float>(format::bfwzyx, input1_rnd);
    VF<float> input2_rnd_vec = flatten_6d<float>(format::bfwzyx, input2_rnd);

    auto& engine = get_test_engine();
    auto in0_size = tensor(format::bfyx, input0_size);
    auto in1_size = tensor(format::bfyx, input1_size);

    auto input1 = engine.allocate_memory({ data_types::f32, format::bfyx, in0_size });
    auto input2 = engine.allocate_memory({ data_types::f32, format::bfyx, in1_size });
    set_values(input1, input1_rnd_vec);
    set_values(input2, input2_rnd_vec);

    topology topology;
    topology.add(input_layout("input1", input1->get_layout()));
    topology.add(input_layout("input2", input2->get_layout()));
    topology.add(reorder("reorder1", input_info("input1"), format0, data_types::f32));
    topology.add(reorder("reorder2", input_info("input2"), format1, data_types::f32));
    topology.add(eltwise("eltwise", { input_info("reorder1"), input_info("reorder2") }, mode));
    topology.add(reorder("out", input_info("eltwise"), format::bfyx, data_types::f32));
    primitive_id out_id = "out";

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input1", input1);
    network.set_input_data("input2", input2);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, out_id);

    ASSERT_TRUE(network.get_primitive_info("eltwise").find(selected_kernel) != std::string::npos);

    auto output_memory = outputs.at(out_id).get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    VF<float> output_cpu_vec = eltwise_ref(input1_rnd, input2_rnd, in0_size, in1_size, mode);
    for (size_t i = 0; i < output_cpu_vec.size(); ++i) {
        ASSERT_TRUE(!(std::isnan((float)output_cpu_vec[i]) && std::isnan((float)output_ptr[i])));
        ASSERT_FLOAT_EQ(output_cpu_vec[i], output_ptr[i]);
    }
}

INSTANTIATE_TEST_SUITE_P(eltwise, eltwise_test_mixed_layout,
                        ::testing::ValuesIn(std::vector<eltwise_layout_test_params>{
                            eltwise_layout_test_params{CASE_ELTWISE_TEST1},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST2},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST3},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST4},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST5},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST6},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST7},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST8},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST9},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST10},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST11},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST12},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST13},
                            eltwise_layout_test_params{CASE_ELTWISE_TEST14},
                        }));

//
struct eltwise_random_test_params {
    data_types  input_type;
    ov::PartialShape first_input_size;
    ov::PartialShape second_input_size;

    format::type in_format;
    format::type in_format_second;  // For testing 1x1x1x1 bfyx
    format::type out_format;
    eltwise_mode mode;
    impl_types   impl_type;
    bool         is_caching_test;
    bool         is_dynamic_shape;
};

struct eltwise_random_test : testing::TestWithParam<eltwise_random_test_params>
{
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    static std::string PrintToString(const eltwise_random_test_params& params) {
        std::string res = " data (" + ov::element::Type(params.input_type).get_type_name() + "), ";
        res += " format (" + format::traits(params.in_format).str + ") input1 : ";
        res += params.first_input_size.to_string() + " / input2 : ";
        res += params.second_input_size.to_string() + "\n";

        return res;
    }

    template <typename T>
    void fill_random_typed(memory::ptr mem, int min, int max, int k) {
        auto l = mem->get_layout();
        size_t b = l.batch();
        size_t f = l.feature();
        size_t x = l.spatial(0);
        size_t y = l.spatial(1);

        auto data = rg.generate_random_4d<T>(b, f, y, x, min, max, k);
        mem_lock<T> ptr{mem, get_test_stream()};
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto offset = mem->get_layout().get_linear_offset(coords);
                        ptr[offset] = data[bi][fi][yi][xi];
                    }
                }
            }
        }
    }

    void fill_random(memory::ptr mem) {
        auto dt = mem->get_layout().data_type;
        switch (dt) {
        case data_types::f32:
            fill_random_typed<float>(mem, -127, 127, 2);
            break;
        case data_types::f16:
            fill_random_typed<ov::float16>(mem, -127, 127, 2);
            break;
        case data_types::bf16:
            fill_random_typed<ov::bfloat16>(mem, -127, 127, 2);
            break;
        case data_types::i8:
            fill_random_typed<int8_t>(mem, -127, 127, 1);
            break;
        case data_types::u8:
            fill_random_typed<uint8_t>(mem, 0, 255, 1);
            break;
        default:
            break;
        }
    }

    template <typename T>
    void compare_outputs(const memory::ptr out_ref, const memory::ptr out_opt) {
        auto output_lay = out_ref->get_layout();
        auto opt_output_lay = out_opt->get_layout();

        size_t b = output_lay.batch();
        size_t f = output_lay.feature();
        size_t x = output_lay.spatial(0);
        size_t y = output_lay.spatial(1);
        mem_lock<T> ref_ptr{out_ref, get_test_stream()};
        mem_lock<T> opt_ptr{out_opt, get_test_stream()};
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t yi = 0; yi < y; ++yi) {
                    for (size_t xi = 0; xi < x; ++xi) {
                        auto ref_out_coords = tensor(batch(bi), feature(fi), spatial(xi, yi, 0, 0));
                        auto ref_out_offset = output_lay.get_linear_offset(ref_out_coords);
                        auto ref_out_val = ref_ptr[ref_out_offset];

                        auto opt_out_offset = opt_output_lay.get_linear_offset(ref_out_coords);
                        auto opt_out_val = opt_ptr[opt_out_offset];

                        ASSERT_EQ(opt_out_val, ref_out_val) << (float)ref_out_val << ' ' << (float)opt_out_val;
                        // ASSERT_NEAR(static_cast<float>(opt_out_val), static_cast<float>(ref_out_val), 1.e-1f);
                    }
                }
            }
        }
    }

    void execute_compare(const eltwise_random_test_params& params, bool check_result) {
        auto& engine = get_test_engine();

        layout in_layout1;
        layout in_mem_layout1;
        layout in_layout2;
        layout in_mem_layout2;
        if (params.is_dynamic_shape) {
            in_layout1 = layout{ov::PartialShape::dynamic(params.first_input_size.rank()), params.input_type, params.in_format};
            in_mem_layout1 = layout{params.first_input_size, params.input_type, params.in_format};
            in_layout2 = layout{ov::PartialShape::dynamic(params.second_input_size.rank()), params.input_type, params.in_format_second};
            in_mem_layout2 = layout{params.second_input_size, params.input_type, params.in_format_second};
        } else {
            in_layout1 = layout(params.first_input_size, params.input_type, params.in_format);
            in_layout2 = layout(params.second_input_size, params.input_type, params.in_format_second);
            in_mem_layout1 = in_layout1;
            in_mem_layout2 = in_layout2;
        }

        bool is_caching_test = params.is_caching_test;
        auto input1 = engine.allocate_memory(in_mem_layout1);
        auto input2 = engine.allocate_memory(in_mem_layout2);
        fill_random(input1);
        fill_random(input2);

        cldnn::topology topo;
        topo.add(input_layout("input1", in_layout1));
        topo.add(input_layout("input2", in_layout2));
        auto prim = eltwise("eltwise", { input_info("input1"), input_info("input2") }, params.mode);
        topo.add(prim);

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise"}));
        if (params.impl_type != impl_types::any)
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"eltwise", {params.in_format, "", params.impl_type}} }));
        else
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"eltwise", {params.in_format, "generic_eltwise_ref"}} }));
        if (params.is_dynamic_shape) {
            config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        }

        cldnn::network net(engine, topo, config);
        net.set_input_data("input1", input1);
        net.set_input_data("input2", input2);

        auto result = net.execute();
        auto output = result.at("eltwise").get_memory();

        cldnn::topology topo_opt;
        topo_opt.add(input_layout("input1", in_layout1));
        topo_opt.add(input_layout("input2", in_layout2));
        auto prim_opt = eltwise("eltwise_opt", { input_info("input1"), input_info("input2") }, params.mode);
        topo_opt.add(prim_opt);

        ExecutionConfig config_opt = get_test_default_config(engine);
        config_opt.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"eltwise_opt"}));
        if (params.is_dynamic_shape) {
            config_opt.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        }


        cldnn::network::ptr net_opt = get_network(engine, topo_opt, config_opt, get_test_stream_ptr(), is_caching_test);

        net_opt->set_input_data("input1", input1);
        net_opt->set_input_data("input2", input2);

        auto result_opt = net_opt->execute();
        auto output_opt = result_opt.at("eltwise_opt").get_memory();

        if (params.is_dynamic_shape) {
            auto inst = net_opt->get_primitive("eltwise_opt");
            auto impl = inst->get_impl();
            ASSERT_TRUE(impl != nullptr);
            ASSERT_TRUE(impl->is_dynamic());
        }


        if (check_result == true) {
            // Check data_types
            if (params.input_type == data_types::f32) {
                compare_outputs<float>(output, output_opt);
            } else if (params.input_type == data_types::f16) {
                compare_outputs<ov::float16>(output, output_opt);
            } else if (params.input_type == data_types::i8) {
                compare_outputs<int8_t>(output, output_opt);
            } else if (params.input_type == data_types::u8) {
                compare_outputs<uint8_t>(output, output_opt);
            } else if (params.input_type == data_types::bf16) {
                compare_outputs<ov::bfloat16>(output, output_opt);
            } else {
                FAIL() << "Not supported data type: " << static_cast<size_t>(params.input_type);
            }
        }
    }
};

struct eltwise_random_test_param_generator : std::vector<eltwise_random_test_params> {
    eltwise_random_test_param_generator& add(eltwise_random_test_params params) {
        push_back(params);
        return *this;
    }

    eltwise_random_test_param_generator& broadcast_params(data_types type, format::type input_format, format::type output_format, impl_types impl_type = impl_types::any, bool is_dynamic_shape = false) {
        push_back(eltwise_random_test_params{ type, {1, 1, 48, 64},  {1, 10, 48, 64}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 16, 8, 8},   {1, 1, 8, 8},    input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 36, 8, 16},  {1, 36, 1, 1},   input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 36, 4, 4},   {1, 1, 4, 4},    input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 8, 4, 4},    {1, 1, 1, 1},    input_format, format::bfyx, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 1, 1, 1},    {1, 8, 4, 4},    input_format, format::bfyx, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        return *this;
    }

    eltwise_random_test_param_generator& simple_params(data_types type, format::type input_format, format::type output_format, impl_types impl_type = impl_types::any, bool is_dynamic_shape = false) {
        push_back(eltwise_random_test_params{ type, {1, 10, 10, 10}, {1, 10, 10, 10}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 20, 10, 10}, {1, 20, 10, 10}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 5, 4, 4},    {1, 5, 4, 4},    input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 32, 16, 16}, {1, 32, 16, 16}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        return *this;
    }

    eltwise_random_test_param_generator& simple_params_bsv(data_types type, format::type input_format, format::type output_format, impl_types impl_type = impl_types::any) {
        push_back(eltwise_random_test_params{ type, {16, 32, 4, 4}, {16, 32, 4, 4}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, false });
        push_back(eltwise_random_test_params{ type, {20, 16, 4, 1}, {20, 16, 4, 1}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, false });
        return *this;
    }

    eltwise_random_test_param_generator& simple_params_zyx(data_types type, format::type input_format, format::type output_format, impl_types impl_type = impl_types::any, bool is_dynamic_shape = false) {
        push_back(eltwise_random_test_params{ type, {1, 32, 4, 4, 4}, {1, 32, 4, 4, 4}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        return *this;
    }

    eltwise_random_test_param_generator& broadcast_params_zyx(data_types type, format::type input_format, format::type output_format, impl_types impl_type = impl_types::any, bool is_dynamic_shape = false) {
        push_back(eltwise_random_test_params{ type, {1, 1,  4, 4, 8},  {1, 10, 4, 4, 8}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 36, 8, 8, 16}, {1, 36, 1, 1, 1}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        push_back(eltwise_random_test_params{ type, {1, 1,  1, 1, 1},  {1, 16, 4, 4, 2}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, is_dynamic_shape });
        return *this;
    }

    eltwise_random_test_param_generator& simple_params_bsv_zyx(data_types type, format::type input_format, format::type output_format, impl_types impl_type = impl_types::any) {
        push_back(eltwise_random_test_params{ type, {48, 32, 4, 4, 4}, {48, 32, 4, 4, 4}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, false });
        return *this;
    }

    eltwise_random_test_param_generator& broadcast_params_bsv_zyx(data_types type, format::type input_format, format::type output_format, impl_types impl_type = impl_types::any) {
        push_back(eltwise_random_test_params{ type, {32, 1,  4, 4, 8}, {32, 10, 4, 4, 8}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, false });
        push_back(eltwise_random_test_params{ type, {32, 36, 4, 4, 4}, {32, 36, 1, 1, 1}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, false });
        push_back(eltwise_random_test_params{ type, {1,  1,  1, 1, 1}, {32, 16, 4, 4, 4}, input_format, input_format, output_format, eltwise_mode::sum, impl_type, false, false });
        return *this;
    }
};

TEST_P(eltwise_random_test, random) {
    auto param = GetParam();
    execute_compare(param, true);
}

INSTANTIATE_TEST_SUITE_P(eltwise_smoke_fsv4,
                        eltwise_random_test,
                        testing::ValuesIn(
                            eltwise_random_test_param_generator()
                            .broadcast_params(data_types::f32, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .broadcast_params(data_types::f16, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .broadcast_params(data_types::bf16, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .broadcast_params(data_types::i8, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .broadcast_params(data_types::u8, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .simple_params(data_types::f32, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .simple_params(data_types::f16, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .simple_params(data_types::bf16, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .simple_params(data_types::i8, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                            .simple_params(data_types::u8, format::b_fs_yx_fsv4, format::b_fs_yx_fsv4)
                        ));

INSTANTIATE_TEST_SUITE_P(eltwise_smoke_export_import,
                         eltwise_random_test,
                         testing::ValuesIn(
                            eltwise_random_test_param_generator()
                            .add(eltwise_random_test_params{ data_types::f16, {1, 1, 48, 64}, {1, 10, 48, 64}, format::b_fs_yx_fsv4,
                                                             format::b_fs_yx_fsv4, format::b_fs_yx_fsv4, eltwise_mode::sum, impl_types::any, true, false })
                            .add(eltwise_random_test_params{ data_types::bf16, {1, 1, 48, 64}, {1, 10, 48, 64}, format::b_fs_yx_fsv4,
                                                             format::b_fs_yx_fsv4, format::b_fs_yx_fsv4, eltwise_mode::sum, impl_types::any, true, false })
                         ));

INSTANTIATE_TEST_SUITE_P(eltwise_smoke_fsv16,
                        eltwise_random_test,
                        testing::ValuesIn(
                            eltwise_random_test_param_generator()
                            .broadcast_params(data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .broadcast_params(data_types::f16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .broadcast_params(data_types::bf16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .broadcast_params(data_types::i8, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .broadcast_params(data_types::u8, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params(data_types::f32, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params(data_types::f16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params(data_types::bf16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params(data_types::i8, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params(data_types::u8, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                        ));

INSTANTIATE_TEST_SUITE_P(eltwise_smoke_dynamic,
                        eltwise_random_test,
                        testing::ValuesIn([]() {
                            auto dyn_types = {
                                data_types::f32,
                                data_types::f16,
                                data_types::bf16,
                                data_types::i8,
                                data_types::u8,
                            };

                            auto dyn_formats1 = {
                                format::bfyx,
                                format::b_fs_yx_fsv16,
                            };

                            auto dyn_formats2 = {
                                format::bfzyx,
                            };

                            auto params = eltwise_random_test_param_generator();
                            for (auto dt : dyn_types) {
                                for (auto fmt : dyn_formats1) {
                                    params.broadcast_params(dt, fmt, fmt, impl_types::any, true);
                                    params.simple_params(dt, fmt, fmt, impl_types::any, true);
                                }
                                for (auto fmt : dyn_formats2) {
                                    params.broadcast_params_zyx(dt, fmt, fmt, impl_types::any, true);
                                    params.simple_params_zyx(dt, fmt, fmt, impl_types::any, true);
                                }
                            }
                            return params;
                        }()
                        ));

INSTANTIATE_TEST_SUITE_P(eltwise_smoke_fsv32,
                        eltwise_random_test,
                        testing::ValuesIn(
                            eltwise_random_test_param_generator()
                            .broadcast_params(data_types::f32, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .broadcast_params(data_types::f16, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .broadcast_params(data_types::bf16, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .broadcast_params(data_types::i8, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .broadcast_params(data_types::u8, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .simple_params(data_types::f32, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .simple_params(data_types::f16, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .simple_params(data_types::bf16, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .simple_params(data_types::i8, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .simple_params(data_types::u8, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                        ));

INSTANTIATE_TEST_SUITE_P(eltwise_smoke_bsv_fsv,
                        eltwise_random_test,
                        testing::ValuesIn(
                            eltwise_random_test_param_generator()
                            .broadcast_params(data_types::f32, format::bs_fs_yx_bsv16_fsv16, format::bs_fs_yx_bsv16_fsv16)
                            .broadcast_params(data_types::f16, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16)
                            .broadcast_params(data_types::bf16, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16)
                            .broadcast_params(data_types::i8, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32)
                            .broadcast_params(data_types::u8, format::bs_fs_yx_bsv16_fsv32, format::bs_fs_yx_bsv16_fsv32)
                            .simple_params(data_types::f32, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16)
                            .simple_params(data_types::f16, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16)
                            .simple_params(data_types::bf16, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16)
                            .simple_params(data_types::i8, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32)
                            .simple_params(data_types::u8, format::bs_fs_yx_bsv16_fsv32, format::bs_fs_yx_bsv16_fsv32)
                        ));

INSTANTIATE_TEST_SUITE_P(eltwise_smoke_batch_case_neg,
                        eltwise_random_test,
                        testing::ValuesIn(
                            eltwise_random_test_param_generator()
                            .simple_params(data_types::f16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params_bsv(data_types::f16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params(data_types::bf16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params_bsv(data_types::bf16, format::b_fs_yx_fsv16, format::b_fs_yx_fsv16)
                            .simple_params(data_types::u8, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                            .simple_params_bsv(data_types::u8, format::b_fs_yx_fsv32, format::b_fs_yx_fsv32)
                        ));

INSTANTIATE_TEST_SUITE_P(eltwise_smoke_batch_case_pos,
                        eltwise_random_test,
                        testing::ValuesIn(
                            eltwise_random_test_param_generator()
                            .simple_params(data_types::f16, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32)
                            .simple_params_bsv(data_types::f16, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32)
                            .simple_params(data_types::bf16, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32)
                            .simple_params_bsv(data_types::bf16, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32)
                            .simple_params_bsv(data_types::u8, format::bs_fs_yx_bsv32_fsv32, format::bs_fs_yx_bsv32_fsv32)
                            .simple_params_bsv(data_types::f16, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16)
                            .simple_params_bsv(data_types::bf16, format::bs_fs_yx_bsv32_fsv16, format::bs_fs_yx_bsv32_fsv16)
                        ));

INSTANTIATE_TEST_SUITE_P(eltwise_smoke_zyx,
                        eltwise_random_test,
                        testing::ValuesIn(
                            eltwise_random_test_param_generator()
                            .simple_params_zyx(data_types::f16, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)
                            .simple_params_zyx(data_types::bf16, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)
                            .simple_params_zyx(data_types::u8, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32)
                            .broadcast_params_zyx(data_types::f16, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)
                            .broadcast_params_zyx(data_types::bf16, format::b_fs_zyx_fsv16, format::b_fs_zyx_fsv16)
                            .broadcast_params_zyx(data_types::u8, format::b_fs_zyx_fsv32, format::b_fs_zyx_fsv32)
                            .simple_params_bsv_zyx(data_types::f16, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32)
                            .simple_params_bsv_zyx(data_types::bf16, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32)
                            .simple_params_bsv_zyx(data_types::u8, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32)
                            .simple_params_bsv_zyx(data_types::f16, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16)
                            .simple_params_bsv_zyx(data_types::bf16, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16)
                            .broadcast_params_bsv_zyx(data_types::f16, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32)
                            .broadcast_params_bsv_zyx(data_types::bf16, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32)
                            .broadcast_params_bsv_zyx(data_types::u8, format::bs_fs_zyx_bsv32_fsv32, format::bs_fs_zyx_bsv32_fsv32)
                            .broadcast_params_bsv_zyx(data_types::f16, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16)
                            .broadcast_params_bsv_zyx(data_types::bf16, format::bs_fs_zyx_bsv32_fsv16, format::bs_fs_zyx_bsv32_fsv16)
                        ));

INSTANTIATE_TEST_SUITE_P(eltwise_cpu_impl,
                         eltwise_random_test,
                         testing::ValuesIn(
                             eltwise_random_test_param_generator()
                             .broadcast_params(data_types::f32, format::bfyx, format::bfyx, impl_types::cpu)
                             .broadcast_params(data_types::f16, format::bfyx, format::bfyx, impl_types::cpu)
                             .broadcast_params(data_types::bf16, format::bfyx, format::bfyx, impl_types::cpu)
                             .simple_params(data_types::f32, format::bfyx, format::bfyx, impl_types::cpu)
                             .simple_params(data_types::f16, format::bfyx, format::bfyx, impl_types::cpu)
                             .simple_params(data_types::bf16, format::bfyx, format::bfyx, impl_types::cpu)
                         ));
