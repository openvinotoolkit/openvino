// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstring>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/concatenation.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/permute.hpp>
#include <intel_gpu/primitives/quantize.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <intel_gpu/primitives/select.hpp>
#include <limits>

#include "activation/activation_kernel_opt.h"
#include "activation_inst.h"
#include "graph/impls/ocl/primitive_base.hpp"
#include "intel_gpu/op/swoosh.hpp"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

class activation_relu_byxf_gpu_test : public ::testing::TestWithParam<bool> {};

TEST_P(activation_relu_byxf_gpu_test, basic) {
    const bool is_dynamic = GetParam();
    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ov::PartialShape{2, 2, 2, 2}, data_types::f32, format::byxf});
    set_values(input, {1.f, -3.f, -2.f, 4.f, -5.f, 6.f, 7.f, -8.f,
                       9.f, -10.f, -11.f, 12.f, -13.f, 14.f, 15.f, -16.f});

    auto in_layout = is_dynamic ? layout{ov::PartialShape::dynamic(4), data_types::f32, format::byxf}
                                : input->get_layout();
    topology topology(input_layout("input", in_layout),
                      activation("activation", input_info("input"), activation_func::relu));

    ExecutionConfig config = get_test_default_config(engine);
    if (is_dynamic)
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto output = network.execute().at("activation").get_memory();
    ASSERT_EQ(output->get_layout().format, format::byxf);
    mem_lock<float, mem_lock_type::read> result(output, get_test_stream());
    const std::vector<float> expected = {1.f, 0.f, 0.f, 4.f, 0.f, 6.f, 7.f, 0.f,
                                         9.f, 0.f, 0.f, 12.f, 0.f, 14.f, 15.f, 0.f};
    ASSERT_EQ(result.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         activation_relu_byxf_gpu_test,
                         ::testing::Values(false, true),
                         [](const ::testing::TestParamInfo<bool>& info) {
                             return info.param ? "dynamic" : "static";
                         });

TEST(activation_f32_fw_gpu, dynamic) {
    auto& engine = get_test_engine();

    ov::PartialShape in_shape  = { 1, 1, 4, 2 };
    layout in_layout { ov::PartialShape::dynamic(in_shape.size()), data_types::f32, format::bfyx };

    auto input = engine.allocate_memory({ in_shape, data_types::f32, format::bfyx });
    set_values(input, { -0.12f, 0.56f, 0.45f, -0.789f, 42.f, 0.999f, 0.7899f, 0.f});

    std::vector<activation_func> funcs = {
        activation_func::gelu,
        activation_func::relu,
        activation_func::hyperbolic_tan,
        activation_func::sqrt
    };

    for (auto func : funcs) {
        topology topology(input_layout("input", in_layout));
        topology.add(activation("activation", input_info("input"), func));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network network(engine, topology, config);

        network.set_input_data("input", input);

        auto inst = network.get_primitive("activation");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_TRUE(impl->is_dynamic());

        auto outputs = network.execute();
        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "activation");

        auto output_memory = outputs.at("activation").get_memory();
        auto output_layout = output_memory->get_layout();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
        cldnn::mem_lock<float> input_ptr(input, get_test_stream());

        int y_size = output_layout.spatial(1);
        int x_size = output_layout.spatial(0);
        int f_size = output_layout.feature();
        int b_size = output_layout.batch();

        ASSERT_EQ(output_layout.format, format::bfyx);
        ASSERT_EQ(y_size, 4);
        ASSERT_EQ(x_size, 2);
        ASSERT_EQ(f_size, 1);
        ASSERT_EQ(b_size, 1);

        for (size_t i = 0; i < output_layout.get_linear_size(); ++i) {
            switch (func) {
            case activation_func::gelu:
                ASSERT_NEAR(0.5f * static_cast<float>(input_ptr[i]) * (1.f + std::erf(static_cast<float>((input_ptr[i])) / std::sqrt(2.0f))),
                            output_ptr[i], 1e-5f);
                break;
            case activation_func::relu:
                ASSERT_EQ(std::max(input_ptr[i], static_cast<float>(0)), output_ptr[i]);
                break;
            case activation_func::hyperbolic_tan:
                    ASSERT_FLOAT_EQ(std::tanh(static_cast<float>(input_ptr[i])), output_ptr[i]);
                break;
            case activation_func::sqrt:
                    if (input_ptr[i] >= 0) {
                        ASSERT_FLOAT_EQ(std::sqrt(static_cast<float>(input_ptr[i])), output_ptr[i]);
                    }
                    break;
            default:
                break;
            }
        }
    }
}

TEST(activation_f32_fw_cpu_impl, dynamic_8d) {
    auto& engine = get_test_engine();

    ov::PartialShape in_shape  = { 1, 1, 2, 1, 1, 1, 2, 2 };
    layout in_layout { ov::PartialShape::dynamic(in_shape.size()), data_types::f32, format::bfvuwzyx };

    auto input = engine.allocate_memory({ in_shape, data_types::f32, format::bfvuwzyx });
    set_values(input, { -0.12f, 0.56f, 0.45f, -0.789f, 42.f, 0.999f, 0.7899f, 0.f});

    std::vector<activation_func> funcs = {
        activation_func::gelu,
        activation_func::relu,
        activation_func::hyperbolic_tan
    };

    for (auto func : funcs) {
        topology topology(input_layout("input", in_layout));
        topology.add(activation("activation", input_info("input"), func));

        ExecutionConfig config = get_test_default_config(engine);
        auto forcing_map = ov::intel_gpu::ImplForcingMap{ {"activation", {format::bfvuwzyx, "", impl_types::cpu}} };
        config.set_property(ov::intel_gpu::force_implementations(forcing_map));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network network(engine, topology, config);

        network.set_input_data("input", input);

        auto inst = network.get_primitive("activation");
        auto impl = inst->get_impl();
        ASSERT_TRUE(impl != nullptr);
        ASSERT_TRUE(impl->is_dynamic());

        auto outputs = network.execute();
        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "activation");

        auto output_memory = outputs.at("activation").get_memory();
        auto output_layout = output_memory->get_layout();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
        cldnn::mem_lock<float> input_ptr(input, get_test_stream());

        ASSERT_EQ(output_layout.format, format::bfvuwzyx);

        for (size_t i = 0; i < output_layout.get_linear_size(); ++i) {
            switch (func) {
            case activation_func::gelu:
                ASSERT_NEAR(0.5f * static_cast<float>(input_ptr[i]) * (1.f + std::erf(static_cast<float>((input_ptr[i])) / std::sqrt(2.0f))),
                            output_ptr[i], 1e-5f);
                break;
            case activation_func::relu:
                ASSERT_EQ(std::max(input_ptr[i], static_cast<float>(0)), output_ptr[i]);
                break;
            case activation_func::hyperbolic_tan:
                    ASSERT_FLOAT_EQ(std::tanh(static_cast<float>(input_ptr[i])), output_ptr[i]);
                break;
            default:
                break;
            }
        }
    }
}

TEST(activation_f32_fw_cpu, not_basic_yxfb_disable_usm) {
    //  Input:
    //  1  0 -3  4  5
    //  0  2  3  4 -6
    //  3 -3  3  0  1
    //  1  1  1 -1  0
    //
    //  Output:
    //  0, 1, 0, 0, 0,
    //  1, 0, 0, 0, 0,
    //  0, 0, 0, 1, 0,
    //  0, 0, 0, 0, 1

    auto engine = create_test_engine(engine_types::ocl, runtime_types::ocl, false);

    auto input = engine->allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    set_values(input,
    { 1.0f, 0.0f, -3.0f, 4.0f, 5.0f,
      0.0f, 2.0f, 3.0f, 4.0f, -6.0f,
      3.0f, -3.0f, 3.0f, 0.0f, 1.0f,
      1.0f, 1.0f, 1.0f, -1.0f, 0.0f });
    VF<float> output_vec = {
        0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 1.0f };

    topology topology(
        input_layout("input", input->get_layout()),
        activation("not", input_info("input"), activation_func::negation));

    ExecutionConfig config = get_test_default_config(*engine);
    auto forcing_map = ov::intel_gpu::ImplForcingMap{ {"not", {format::yxfb, "", impl_types::cpu}} };
    config.set_property(ov::intel_gpu::force_implementations(forcing_map));

    network network(*engine, topology, config);
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < output_vec.size(); ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, not_basic_yxfb) {
    //  Input:
    //  1  0 -3  4  5
    //  0  2  3  4 -6
    //  3 -3  3  0  1
    //  1  1  1 -1  0
    //
    //  Output:
    //  0, 1, 0, 0, 0,
    //  1, 0, 0, 0, 0,
    //  0, 0, 0, 1, 0,
    //  0, 0, 0, 0, 1

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    set_values(input,
    { 1.0f, 0.0f, -3.0f, 4.0f, 5.0f,
      0.0f, 2.0f, 3.0f, 4.0f, -6.0f,
      3.0f, -3.0f, 3.0f, 0.0f, 1.0f,
      1.0f, 1.0f, 1.0f, -1.0f, 0.0f });
    VF<float> output_vec = {
        0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 1.0f };

    topology topology(
        input_layout("input", input->get_layout()),
        activation("not", input_info("input"), activation_func::negation));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < output_vec.size(); ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, erf_basic_yxfb) {
    //  Input:
    //  1 0 -3  4  5
    //  0  2  3  4 -6
    //  3 -3  3  0  1
    //  1  1  1 -1  0

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    set_values(input,
               { 1.0f, 0.0f, -3.0f, 4.0f, 5.0f,
                 0.0f, 2.0f, 3.0f, 4.0f, -6.0f,
                 3.0f, -3.0f, 3.0f, 0.0f, 1.0f,
                 1.0f, 1.0f, 1.0f, -1.0f, 0.0f });

    topology topology(
            input_layout("input", input->get_layout()),
            activation("not", input_info("input"), activation_func::erf));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<float> input_ptr(input, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < b_size * f_size * y_size * x_size; ++i) {
        ASSERT_FLOAT_EQ(std::erf(input_ptr[i]), output_ptr[i]);
    }
}

namespace helpers {
static float ref_erfinv(float x) {
  if (x == 0.0f) return 0.0f;
  if (x == 1.0f) return std::numeric_limits<float>::infinity();
  if (x == -1.0f) return -std::numeric_limits<float>::infinity();
  if (std::fabs(x) > 1.0f) return std::numeric_limits<float>::quiet_NaN();
  float w = -std::log((1.0f - x) * (1.0f + x));
  float r;
  if (w < 5.0f) {
    float s = w - 2.5f;
    r = 2.81022636e-08f;
    r = 3.43273939e-07f + r * s;
    r = -3.5233877e-06f + r * s;
    r = -4.39150654e-06f + r * s;
    r = 0.00021858087f + r * s;
    r = -0.00125372503f + r * s;
    r = -0.00417768164f + r * s;
    r = 0.246640727f + r * s;
    r = 1.50140941f + r * s;
  } else {
    float s = std::sqrt(w) - 3.0f;
    r = -0.000200214257f;
    r = 0.000100950558f + r * s;
    r = 0.00134934322f + r * s;
    r = -0.00367342844f + r * s;
    r = 0.00573950773f + r * s;
    r = -0.0076224613f + r * s;
    r = -0.00943887047f + r * s;
    r = 1.00167406f + r * s;
    r = 2.83297682f + r * s;
  }
  return x * r;
}

static std::vector<float> run_erfinv_gpu(const std::vector<float>& input_data,
                                         data_types precision,
                                         const tensor& shape) {
  auto& engine = get_test_engine();
  layout in_layout{precision, format::bfyx, shape};
  auto input = engine.allocate_memory(in_layout);

  if (precision == data_types::f16) {
    std::vector<ov::float16> input_h(input_data.size());
    std::transform(input_data.begin(), input_data.end(), input_h.begin(),
                   [](float v) { return ov::float16(v); });
    set_values(input, input_h);
  } else if (precision == data_types::bf16) {
    std::vector<ov::bfloat16> input_h(input_data.size());
    std::transform(input_data.begin(), input_data.end(), input_h.begin(),
                   [](float v) { return ov::bfloat16(v); });
    set_values(input, input_h);
  } else {
    set_values(input, input_data);
  }

  topology topology(
      input_layout("input", input->get_layout()),
      activation("erfinv", input_info("input"), activation_func::erfinv));
  network network(engine, topology, get_test_default_config(engine));
  network.set_input_data("input", input);
  auto outputs = network.execute();
  EXPECT_EQ(outputs.size(), size_t(1));

  auto output_memory = outputs.at("erfinv").get_memory();
  std::vector<float> result(output_memory->count());
  if (precision == data_types::f16) {
    cldnn::mem_lock<ov::float16> output_ptr(output_memory, get_test_stream());
    for (size_t i = 0; i < result.size(); ++i) {
      result[i] = static_cast<float>(output_ptr[i]);
    }
  } else if (precision == data_types::bf16) {
    cldnn::mem_lock<ov::bfloat16> output_ptr(output_memory, get_test_stream());
    for (size_t i = 0; i < result.size(); ++i) {
      result[i] = static_cast<float>(output_ptr[i]);
    }
  } else {
    cldnn::mem_lock<float> output_ptr(output_memory, get_test_stream());
    for (size_t i = 0; i < result.size(); ++i) {
      result[i] = output_ptr[i];
    }
  }
  return result;
}

static void verify_erfinv_basic(data_types precision, float tolerance) {
  const std::vector<float> erfinv_basic_inputs = {
      0.0f,   0.1f,  -0.1f,  0.5f,  -0.5f,  0.9f,  -0.9f,  0.99f,
      -0.99f, 0.25f, -0.25f, 0.75f, -0.75f, 0.42f, -0.42f, 0.0f,
  };
  const auto outputs =
      run_erfinv_gpu(erfinv_basic_inputs, precision, {1, 1, 4, 4});
  ASSERT_EQ(outputs.size(), erfinv_basic_inputs.size());
  for (size_t i = 0; i < outputs.size(); ++i) {
    // Round the input to the target precision so the reference matches the
    // value the kernel actually saw.
    const float x =
        (precision == data_types::f16)
            ? static_cast<float>(ov::float16(erfinv_basic_inputs[i]))
        : (precision == data_types::bf16)
            ? static_cast<float>(ov::bfloat16(erfinv_basic_inputs[i]))
            : erfinv_basic_inputs[i];
    ASSERT_NEAR(ref_erfinv(x), outputs[i], tolerance)
        << "Mismatch at index " << i << " for input " << erfinv_basic_inputs[i];
  }
}

static void verify_erfinv_special_values(data_types precision) {
  const std::vector<float> erfinv_special_inputs = {0.0f, 1.0f, -1.0f, 1.5f};

  const auto outputs =
      run_erfinv_gpu(erfinv_special_inputs, precision, {1, 1, 1, 4});
  ASSERT_EQ(outputs.size(), size_t(4));
  ASSERT_FLOAT_EQ(0.0f, outputs[0]);
  ASSERT_TRUE(std::isinf(outputs[1]) && outputs[1] > 0.0f);
  ASSERT_TRUE(std::isinf(outputs[2]) && outputs[2] < 0.0f);
  ASSERT_TRUE(std::isnan(outputs[3]));
}
}  // namespace helpers

TEST(activation_f32_fw_gpu, erfinv_basic_bfyx) {
    helpers::verify_erfinv_basic(data_types::f32, 1e-5f);
}

TEST(activation_f32_fw_gpu, erfinv_special_values) {
    helpers::verify_erfinv_special_values(data_types::f32);
}

TEST(activation_f16_fw_gpu, erfinv_basic_bfyx) {
    helpers::verify_erfinv_basic(data_types::f16, 1e-3f);
}

TEST(activation_f16_fw_gpu, erfinv_special_values) {
    helpers::verify_erfinv_special_values(data_types::f16);
}

TEST(activation_bf16_fw_gpu, erfinv_basic_bfyx) {
    helpers::verify_erfinv_basic(data_types::bf16, 1e-2f);
}

TEST(activation_bf16_fw_gpu, erfinv_special_values) {
    helpers::verify_erfinv_special_values(data_types::bf16);
}

TEST(activation_f32_fw_gpu, hard_sigmoid_basic_yxfb) {
    //  Input:
    //  1 0 -3  4  5
    //  0  2  3  4 -6
    //  3 -3  3  0  1
    //  1  1  1 -1  0

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    activation_additional_params params = { 1.0f, 0.5f };
    set_values(input,
               { 1.0f, 0.0f, -3.0f, 4.0f, 5.0f,
                 0.0f, 2.0f, 3.0f, 4.0f, -6.0f,
                 3.0f, -3.0f, 3.0f, 0.0f, 1.0f,
                 1.0f, 1.0f, 1.0f, -1.0f, 0.0f });

    topology topology(
            input_layout("input", input->get_layout()),
            activation("not", input_info("input"), activation_func::hard_sigmoid, params));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<float> input_ptr(input, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < b_size * f_size * y_size * x_size; ++i) {
        float res = std::fmax(0.0f, std::fmin(1.0f, params.a * input_ptr[i] + params.b));
        ASSERT_FLOAT_EQ(res, output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, reciprocal_basic_yxfb) {
    //  Input:
    //  1 0 -3  4  5
    //  0  2  3  4 -6
    //  3 -3  3  0  1
    //  1  1  1 -1  0

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    set_values(input,
               { 1.0f, 0.3f, -3.0f, 4.0f, 5.0f,
                 21.0f, 2.0f, 3.0f, 4.0f, -6.0f,
                 3.0f, -3.0f, 3.0f, 0.0f, 1.0f,
                 1.0f, 1.0f, 1.0f, -1.0f, 0.1f });

    topology topology(
            input_layout("input", input->get_layout()),
            activation("not", input_info("input"), activation_func::reciprocal));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<float> input_ptr(input, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < b_size * f_size * y_size * x_size; ++i) {
        float res = 1 / input_ptr[i];
        ASSERT_FLOAT_EQ(res, output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, selu_basic_yxfb) {
    //  Input:
    //  1 0 -3  4  5
    //  0  2  3  4 -6
    //  3 -3  3  0  1
    //  1  1  1 -1  0

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    activation_additional_params params = { 1.0f, 0.5f };
    set_values(input,
               { 1.0f, 0.3f, -3.0f, 4.0f, 5.0f,
                 21.0f, 2.0f, 3.0f, 4.0f, -6.0f,
                 3.0f, -3.0f, 3.0f, 0.0f, 1.0f,
                 1.0f, 1.0f, 1.0f, -1.0f, 0.1f });

    topology topology(
            input_layout("input", input->get_layout()),
            activation("not", input_info("input"), activation_func::selu, params));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<float> input_ptr(input, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < b_size * f_size * y_size * x_size; ++i) {
        float res = input_ptr[i] <= 0 ? params.b * (params.a * std::exp(input_ptr[i]) - params.a) :
                                        params.b * input_ptr[i];
        ASSERT_FLOAT_EQ(res, output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, softplus_basic_yxfb) {
    //  Input:
    //  1 0 -3  4  5
    //  0  2  3  4 -6
    //  3 -3  3  0  1
    //  1  1  1 -1  0

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    set_values(input,
               { 1.0f, 0.3f, -3.0f, 4.0f, 5.0f,
                 21.0f, 2.0f, 3.0f, 4.0f, -6.0f,
                 3.0f, -3.0f, 3.0f, 0.0f, 1.0f,
                 1.0f, 1.0f, 1.0f, -1.0f, 0.1f });

    topology topology(
            input_layout("input", input->get_layout()),
            activation("not", input_info("input"), activation_func::softplus));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<float> input_ptr(input, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < b_size * f_size * y_size * x_size; ++i) {
        float res = std::log(std::exp(input_ptr[i]) + 1);
        ASSERT_FLOAT_EQ(res, output_ptr[i]);
    }
}

template <data_types DataType, typename ValueType>
void test_swoosh_activation(float offset, float bias, float tolerance) {
    auto& engine = get_test_engine();
    const std::vector<float> input_values = {-100.0f, -20.0f, -1.0f, 0.0f, 1.0f, 4.0f, 12.0f, 100.0f};
    std::vector<ValueType> typed_input(input_values.begin(), input_values.end());

    auto input = engine.allocate_memory({DataType, format::bfyx, {1, 1, static_cast<tensor::value_type>(input_values.size()), 1}});
    set_values<ValueType>(input, typed_input);

    topology topology(input_layout("input", input->get_layout()),
                      activation("swoosh", input_info("input"), activation_func::swoosh, {offset, bias}));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto output_memory = network.execute().at("swoosh").get_memory();
    cldnn::mem_lock<ValueType, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    for (size_t i = 0; i < input_values.size(); ++i) {
        const float input_value = static_cast<float>(typed_input[i]);
        const float shifted = input_value - offset;
        const float softplus = std::max(shifted, 0.0f) + std::log1p(std::exp(-std::abs(shifted)));
        const float expected = softplus - ov::intel_gpu::op::swoosh_constants::slope * input_value - bias;
        ASSERT_NEAR(expected, static_cast<float>(output_ptr[i]), tolerance);
    }
}

TEST(activation_f32_fw_gpu, swoosh_l_and_r) {
    namespace constants = ov::intel_gpu::op::swoosh_constants;
    test_swoosh_activation<data_types::f32, float>(constants::swoosh_l_offset, constants::swoosh_l_bias, 1e-5f);
    test_swoosh_activation<data_types::f32, float>(constants::swoosh_r_offset, constants::swoosh_r_bias, 1e-5f);
}

TEST(activation_f16_fw_gpu, swoosh_l_and_r) {
    namespace constants = ov::intel_gpu::op::swoosh_constants;
    test_swoosh_activation<data_types::f16, ov::float16>(constants::swoosh_l_offset, constants::swoosh_l_bias, 4e-2f);
    test_swoosh_activation<data_types::f16, ov::float16>(constants::swoosh_r_offset, constants::swoosh_r_bias, 4e-2f);
}

TEST(activation_f32_fw_gpu, softsign_basic_yxfb) {
    //  Input:
    //  1 0 -3  4  5
    //  0  2  3  4 -6
    //  3 -3  3  0  1
    //  1  1  1 -1  0

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    set_values(input,
               { 1.0f, 0.3f, -3.0f, 4.0f, 5.0f,
                 21.0f, 2.0f, 3.0f, 4.0f, -6.0f,
                 3.0f, -3.0f, 3.0f, 0.0f, 1.0f,
                 1.0f, 1.0f, 1.0f, -1.0f, 0.1f });

    topology topology(
            input_layout("input", input->get_layout()),
            activation("not", input_info("input"), activation_func::softsign));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<float> input_ptr(input, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < b_size * f_size * y_size * x_size; ++i) {
        float res = input_ptr[i] / (1 + std::abs(input_ptr[i]));
        ASSERT_FLOAT_EQ(res, output_ptr[i]);
    }
}

TEST(activation_f16_fw_gpu, softsign_basic_yxfb) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f16, format::yxfb, {1, 1, 2, 2}});
    set_values(input, {ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.5f)});
    VF<ov::float16> output_vec = {ov::float16(0.5f), ov::float16(0.66650391f), ov::float16(0.75f), ov::float16(0.81835938f)};

    topology topology(input_layout("input", input->get_layout()),
                      activation("not", input_info("input"), activation_func::softsign));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<ov::float16> input_ptr(input, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 2);
    ASSERT_EQ(x_size, 2);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < b_size * f_size * y_size * x_size; ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_bf16_fw_gpu, softsign_basic_yxfb) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::bf16, format::yxfb, {1, 1, 2, 2}});
    set_values(input, {ov::bfloat16(1.0f), ov::bfloat16(2.0f), ov::bfloat16(3.0f), ov::bfloat16(4.5f)});
    VF<float> input_vec = {1.0f, 2.0f, 3.0f, 4.5f};

    topology topology(input_layout("input", input->get_layout()),
                      activation("not", input_info("input"), activation_func::softsign));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 2);
    ASSERT_EQ(x_size, 2);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < b_size * f_size * y_size * x_size; ++i) {
        float ref = input_vec[i] / (1.f + std::abs(input_vec[i]));
        ASSERT_NEAR(ref, static_cast<float>(output_ptr[i]), 1e-2f);
    }
}

TEST(activation_f32_fw_gpu, sign_basic_yxfb) {
    //  Input:
    //  1 0 -3  4  5
    //  0  2  3  4 -6
    //  3 -3  3  0  1
    //  1  1  1 -1  0

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    set_values(input,
               { 1.0f, 0.0f, -3.0f, 4.0f, 5.0f,
                 21.0f, 2.0f, 3.0f, 4.0f, -6.0f,
                 3.0f, -3.0f, 3.0f, 0.0f, 1.0f,
                 1.0f, 1.0f, 1.0f, -1.0f, 0.1f });

    topology topology(
            input_layout("input", input->get_layout()),
            activation("not", input_info("input"), activation_func::sign));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "not");

    auto output_memory = outputs.at("not").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<float> input_ptr(input, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < b_size * f_size * y_size * x_size; ++i) {
        float res = input_ptr[i] > 0 ? 1.0f : input_ptr[i] < 0 ? -1.0f : 0.0f;
        ASSERT_FLOAT_EQ(res, output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, pow_basic_yxfb) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 2, 2 } });
    set_values(input,
    { 1.0f, 2.0f, 3.0f, 4.0f });
    VF<float> output_vec = { 1.0f, 4.0f, 9.0f, 16.0f };

    topology topology(
        input_layout("input", input->get_layout()),
        activation("pow", input_info("input"), activation_func::pow, { 2.0f, 0.0f }));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "pow");

    auto output_memory = outputs.at("pow").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 2);
    ASSERT_EQ(x_size, 2);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < output_vec.size(); ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_f16_fw_gpu, pow_basic_yxfb) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f16, format::yxfb, { 1, 1, 2, 2 } });
    set_values(input,
        { ov::float16(1.0f), ov::float16(2.0f), ov::float16(3.0f), ov::float16(4.5f) });
    VF<ov::float16> output_vec = { ov::float16(1.0f), ov::float16(8.0f), ov::float16(27.0f), ov::float16(91.125f) };

    topology topology(
        input_layout("input", input->get_layout()),
        activation("pow", input_info("input"), activation_func::pow, { ov::float16(3.0f), ov::float16(0.0f) }));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "pow");

    auto output_memory = outputs.at("pow").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 2);
    ASSERT_EQ(x_size, 2);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < output_vec.size(); ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_bf16_fw_gpu, pow_basic_yxfb) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::bf16, format::yxfb, { 1, 1, 2, 2 } });
    set_values(input,
        { ov::bfloat16(1.0f), ov::bfloat16(2.0f), ov::bfloat16(3.0f), ov::bfloat16(4.5f) });
    VF<float> ref_vec = { 1.0f, 8.0f, 27.0f, 91.125f };

    topology topology(
        input_layout("input", input->get_layout()),
        activation("pow", input_info("input"), activation_func::pow, { ov::bfloat16(3.0f), ov::bfloat16(0.0f) }));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "pow");

    auto output_memory = outputs.at("pow").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 2);
    ASSERT_EQ(x_size, 2);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < ref_vec.size(); ++i) {
        ASSERT_NEAR(ref_vec[i], static_cast<float>(output_ptr[i]), ref_vec[i] * 1e-2f + 1e-2f);
    }
}

TEST(activation_f16_fw_gpu, softplus_f16_fusion_test) {
    auto& engine = get_test_engine();

    tensor input_shape{2, 4, 2, 3};
    auto input = engine.allocate_memory({data_types::f16, format::bfyx, input_shape});
    set_values<ov::float16>(input, std::vector<ov::float16>(input_shape.count(), ov::float16(12.0f)));

    auto zero = engine.allocate_memory({data_types::f16, format::bfyx, input_shape});
    set_values<ov::float16>(zero, std::vector<ov::float16>(input_shape.count(), ov::float16(0.0f)));

    topology topology1(input_layout("input", input->get_layout()),
                      data("zero", zero),
                      eltwise("sum", input_info("input"), input_info("zero"), eltwise_mode::sum),
                      activation("softplus", input_info("sum"), activation_func::softplus),
                      permute("permute", input_info("softplus"), {0, 1, 2, 3}));

    topology topology2(input_layout("input", input->get_layout()),
                      data("zero", zero),
                      eltwise("sum", input_info("input"), input_info("zero"), eltwise_mode::sum),
                      activation("softplus", input_info("sum"), activation_func::softplus),
                      permute("permute", input_info("softplus"), {0, 1, 2, 3}));

    ExecutionConfig config_fuse = get_test_default_config(engine);
    config_fuse.set_property(ov::intel_gpu::optimize_data(true));
    network network_fuse(engine, topology1, config_fuse);
    network_fuse.set_input_data("input", input);
    auto output_fuse = network_fuse.execute().begin()->second.get_memory();

    ExecutionConfig config_unfuse = get_test_default_config(engine);
    config_unfuse.set_property(ov::intel_gpu::optimize_data(false));
    network network_unfuse(engine, topology2, config_unfuse);
    network_unfuse.set_input_data("input", input);
    auto output_unfuse = network_unfuse.execute().begin()->second.get_memory();

    cldnn::mem_lock<ov::float16, mem_lock_type::read> fuse_ptr(output_fuse, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> unfuse_ptr(output_unfuse, get_test_stream());

    for (size_t i = 0; i < fuse_ptr.size(); ++i) {
        float fuse_val = static_cast<float>(fuse_ptr[i]);
        float unfuse_val = static_cast<float>(unfuse_ptr[i]);

        ASSERT_FALSE(std::isinf(fuse_val));
        ASSERT_FALSE(std::isinf(unfuse_val));
        ASSERT_NEAR(fuse_val, unfuse_val, 1e-3f);
    }
}

// For bf16, fusion happens in f32, so no overflow is happening
TEST(activation_bf16_fw_gpu, softplus_bf16_fusion_test) {
    auto& engine = get_test_engine();

    tensor input_shape{2, 4, 2, 3};
    auto input = engine.allocate_memory({data_types::bf16, format::bfyx, input_shape});
    set_values<ov::bfloat16>(input, std::vector<ov::bfloat16>(input_shape.count(), ov::bfloat16(12.0f)));

    auto zero = engine.allocate_memory({data_types::bf16, format::bfyx, input_shape});
    set_values<ov::bfloat16>(zero, std::vector<ov::bfloat16>(input_shape.count(), ov::bfloat16(0.0f)));

    topology topology1(input_layout("input", input->get_layout()),
                      data("zero", zero),
                      eltwise("sum", input_info("input"), input_info("zero"), eltwise_mode::sum),
                      activation("softplus", input_info("sum"), activation_func::softplus),
                      reorder("reorder", input_info("softplus"), format::bfyx, data_types::bf16));

    topology topology2(input_layout("input", input->get_layout()),
                      data("zero", zero),
                      eltwise("sum", input_info("input"), input_info("zero"), eltwise_mode::sum),
                      activation("softplus", input_info("sum"), activation_func::softplus),
                      reorder("reorder", input_info("softplus"), format::bfyx, data_types::bf16));

    ExecutionConfig config_fuse = get_test_default_config(engine);
    config_fuse.set_property(ov::intel_gpu::optimize_data(true));
    network network_fuse(engine, topology1, config_fuse);
    network_fuse.set_input_data("input", input);
    auto output_fuse = network_fuse.execute().at("reorder").get_memory();

    ExecutionConfig config_unfuse = get_test_default_config(engine);
    config_unfuse.set_property(ov::intel_gpu::optimize_data(false));
    network network_unfuse(engine, topology2, config_unfuse);
    network_unfuse.set_input_data("input", input);
    auto output_unfuse = network_unfuse.execute().at("reorder").get_memory();

    cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> fuse_ptr(output_fuse, get_test_stream());
    cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> unfuse_ptr(output_unfuse, get_test_stream());

    for (size_t i = 0; i < fuse_ptr.size(); ++i) {
        float fuse_val = static_cast<float>(fuse_ptr[i]);
        float unfuse_val = static_cast<float>(unfuse_ptr[i]);

        ASSERT_FALSE(std::isinf(fuse_val));
        ASSERT_FALSE(std::isinf(unfuse_val));
        ASSERT_NEAR(fuse_val, unfuse_val, 1e-2f);
    }
}

TEST(activation_f16_fw_gpu, gws_b_fs_yx_fsv16_small_feature_batch) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    auto in_layout = cldnn::layout(ov::PartialShape{4, 1, 384}, cldnn::data_types::f16, cldnn::format::bfyx);
    auto in_mem = engine.allocate_memory(in_layout);
    auto in_data = rg.generate_random_4d<ov::float16>(4, 1, 384, 1, -1, 1);

    set_values(in_mem, flatten_4d<ov::float16>(format::bfyx, in_data));

    auto topology_ref = cldnn::topology(cldnn::input_layout("input", in_layout),
                                        cldnn::activation("softplus", input_info("input"), cldnn::activation_func::softplus));
    auto config_ref = get_test_default_config(engine);
    auto impl_desc_ref = ov::intel_gpu::ImplementationDesc{cldnn::format::bfyx, "", cldnn::impl_types::cpu};
    ov::intel_gpu::ImplForcingMap forcing_map_ref{{"softplus", impl_desc_ref}};
    config_ref.set_property(ov::intel_gpu::force_implementations(forcing_map_ref));
    cldnn::network net_ref(engine, topology_ref, config_ref);
    net_ref.set_input_data("input", in_mem);
    auto out_ref = net_ref.execute().at("softplus").get_memory();

    auto topology = cldnn::topology(cldnn::input_layout("input", in_layout),
                                    cldnn::reorder("reorder", input_info("input"), cldnn::format::b_fs_yx_fsv16, cldnn::data_types::f16),
                                    cldnn::activation("softplus", input_info("reorder"), cldnn::activation_func::softplus),
                                    cldnn::reorder("output", input_info("softplus"), cldnn::format::bfyx, cldnn::data_types::f16));

    auto config = get_test_default_config(engine);
    auto impl_desc = ov::intel_gpu::ImplementationDesc{cldnn::format::b_fs_yx_fsv16, "activation_ref", cldnn::impl_types::ocl};
    ov::intel_gpu::ImplForcingMap forcing_map{{"softplus", impl_desc}};
    config.set_property(ov::intel_gpu::force_implementations(forcing_map));

    cldnn::network net(engine, topology, config);
    net.set_input_data("input", in_mem);

    cldnn::memory::ptr out_mem;
    OV_ASSERT_NO_THROW(out_mem = net.execute().at("output").get_memory());

    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_ptr(out_ref, get_test_stream());
    ASSERT_EQ(ref_ptr.size(), out_ptr.size());
    for (size_t i = 0; i < ref_ptr.size(); ++i) {
        // CPU (fp32) vs GPU (fp16) softplus: mathematically identical but the
        // fp16 rounding can differ by a ULP from the fp32 reference, so compare
        // with a tolerance rather than bit-exactly (as the F16 fusion tests do).
        ASSERT_NEAR(static_cast<float>(ref_ptr[i]), static_cast<float>(out_ptr[i]), 1e-2f) << "at i=" << i;
    }
}

TEST(activation_bf16_fw_gpu, gws_b_fs_yx_fsv16_small_feature_batch) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    auto in_layout = cldnn::layout(ov::PartialShape{4, 1, 384}, cldnn::data_types::bf16, cldnn::format::bfyx);
    auto in_mem = engine.allocate_memory(in_layout);
    auto in_data = rg.generate_random_4d<ov::bfloat16>(4, 1, 384, 1, -1, 1);

    set_values(in_mem, flatten_4d<ov::bfloat16>(format::bfyx, in_data));

    auto topology_ref = cldnn::topology(cldnn::input_layout("input", in_layout),
                                        cldnn::activation("softplus", input_info("input"), cldnn::activation_func::softplus));
    auto config_ref = get_test_default_config(engine);
    auto impl_desc_ref = ov::intel_gpu::ImplementationDesc{cldnn::format::bfyx, "", cldnn::impl_types::cpu};
    ov::intel_gpu::ImplForcingMap forcing_map_ref{{"softplus", impl_desc_ref}};
    config_ref.set_property(ov::intel_gpu::force_implementations(forcing_map_ref));
    cldnn::network net_ref(engine, topology_ref, config_ref);
    net_ref.set_input_data("input", in_mem);
    auto out_ref = net_ref.execute().at("softplus").get_memory();

    auto topology = cldnn::topology(cldnn::input_layout("input", in_layout),
                                    cldnn::reorder("reorder", input_info("input"), cldnn::format::b_fs_yx_fsv16, cldnn::data_types::bf16),
                                    cldnn::activation("softplus", input_info("reorder"), cldnn::activation_func::softplus),
                                    cldnn::reorder("output", input_info("softplus"), cldnn::format::bfyx, cldnn::data_types::bf16));

    auto config = get_test_default_config(engine);
    auto impl_desc = ov::intel_gpu::ImplementationDesc{cldnn::format::b_fs_yx_fsv16, "activation_ref", cldnn::impl_types::ocl};
    ov::intel_gpu::ImplForcingMap forcing_map{{"softplus", impl_desc}};
    config.set_property(ov::intel_gpu::force_implementations(forcing_map));

    cldnn::network net(engine, topology, config);
    net.set_input_data("input", in_mem);

    cldnn::memory::ptr out_mem;
    OV_ASSERT_NO_THROW(out_mem = net.execute().at("output").get_memory());

    cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> ref_ptr(out_ref, get_test_stream());
    ASSERT_EQ(ref_ptr.size(), out_ptr.size());
    for (size_t i = 0; i < ref_ptr.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(ref_ptr[i]), static_cast<float>(out_ptr[i]), 1e-2f) << "at i=" << i;
    }
}

TEST(activation_f32_fw_gpu, relu_basic_yxfb) {
    //  Input:
    //  1 -2 -3  4  5
    //  2  2  3  4 -6
    //  3 -3  3  5  1
    //  1  1  1 -1  1
    //
    //  Slope: 0.5
    //
    //  Output:
    //  1   -1   -1.5  4    5
    //  2    2    3    4   -3
    //  3   -1.5  3    5    1
    //  1    1    1   -0.5  1

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    set_values(input,
    { 1.0f, -2.0f, -3.0f, 4.0f, 5.0f,
      2.0f, 2.0f, 3.0f, 4.0f, -6.0f,
      3.0f, -3.0f, 3.0f, 5.0f, 1.0f,
      1.0f, 1.0f, 1.0f, -1.0f, 1.0f });
    VF<float> output_vec = {
        1.0f, -1.0f, -1.5f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -3.0f,
        3.0f, -1.5f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -0.5f, 1.0f };

    topology topology(
        input_layout("input", input->get_layout()),
        activation("relu", input_info("input"), activation_func::relu_negative_slope, { 0.5f, 0.f }));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "relu");

    auto output_memory = outputs.at("relu").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < output_vec.size(); ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, relu_basic_bfzyx) {
    //  Input:
    //  1 -2 -3  4  5
    //  2  2  3  4 -6
    //  3 -3  3  5  1
    //  1  1  1 -1  1
    //
    //  2 -1 -4  5  2
    //  2  1 -3  2 -2
    //  4 -3  2  4 -1
    //  1  2  1 -2  2
    //
    //  Slope: 0.5
    //
    //  Output:
    //  1   -1   -1.5  4    5
    //  2    2    3    4   -3
    //  3   -1.5  3    5    1
    //  1    1    1   -0.5  1
    //
    //  2   -0.5 -2    5    2
    //  2    1   -1.5  2   -1
    //  4   -1.5  2    4   -0.5
    //  1    2    1   -1    2
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 1, 1, 5, 4, 2 } });
    set_values(input,
    { 1.0f, -2.0f, -3.0f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -6.0f,
        3.0f, -3.0f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -1.0f, 1.0f,
        2.0f, -1.0f, -4.0f, 5.0f, 2.0f,
        2.0f, 1.0f, -3.0f, 2.0f, -2.0f,
        4.0f, -3.0f, 2.0f, 4.0f, -1.0f,
        1.0f, 2.0f, 1.0f, -2.0f, 2.0f });
    VF<float> output_vec = {
        1.0f, -1.0f, -1.5f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -3.0f,
        3.0f, -1.5f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -0.5f, 1.0f,
        2.0f, -0.5f, -2.0f, 5.0f, 2.0f,
        2.0f, 1.0f, -1.5f, 2.0f, -1.0f,
        4.0f, -1.5f, 2.0f, 4.0f, -0.5f,
        1.0f, 2.0f, 1.0f, -1.0f, 2.0f };

    topology topology(
        input_layout("input", input->get_layout()),
        activation("relu", input_info("input"), activation_func::relu_negative_slope, { 0.5f, 0.f }));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "relu");

    auto output_memory = outputs.at("relu").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int z_size = output_layout.spatial(2);
    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::bfzyx);
    ASSERT_EQ(z_size, 2);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < output_vec.size(); ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, basic_yxfb_all_functions)
{
    //  Input:
    //  1 -2 -3  4  5
    //  2  2  3  4 -6
    //  3 -3  3  5  1
    //  1  1  1 -1  1
    //
    //  a: 0.5, b: 2.5
    //

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 1, 1, 5, 4 } });
    auto input_params = engine.allocate_memory({ data_types::f32, format::yxfb,{ 1, 2, 1, 1 } });
    set_values(input,
    { 0.0f, -2.0f, -3.0f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -6.0f,
        3.0f, -3.0f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -1.0f, 1.0f });

    std::vector<activation_func> funcs = {
        activation_func::none,
        activation_func::logistic,
        activation_func::hyperbolic_tan,
        activation_func::relu,
        activation_func::relu_negative_slope,
        activation_func::clamp,
        activation_func::softrelu,
        activation_func::abs,
        activation_func::linear,
        activation_func::square,
        activation_func::sqrt,
        activation_func::elu,
        activation_func::sin,
        activation_func::sinh,
        activation_func::cos,
        activation_func::cosh,
        activation_func::exp,
        activation_func::negation,
        activation_func::log2,
        activation_func::tan,
        activation_func::negative,
        activation_func::abs,
        activation_func::swish,
        activation_func::hswish,
        activation_func::mish,
        activation_func::gelu,
        activation_func::hsigmoid
    };

    activation_additional_params params = { 0.5f, 2.5f };
    set_values(input_params, { params.a, params.b });

    for (uint8_t i = 0 ; i < 2 ; i++)
    {
        for (auto func : funcs)
        {
            topology topology(input_layout("input", input->get_layout()));

            if (i == 0)
            {
                topology.add(activation("activation", input_info("input"), func, params));
            }
            else
            {
                topology.add(data("input_params", input_params));
                topology.add(activation("activation", input_info("input"), "input_params", func));
            }

            network network(engine, topology, get_test_default_config(engine));
            network.set_input_data("input", input);
            auto outputs = network.execute();
            ASSERT_EQ(outputs.size(), size_t(1));
            ASSERT_EQ(outputs.begin()->first, "activation");

            auto output_memory = outputs.at("activation").get_memory();
            auto output_layout = output_memory->get_layout();
            cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
            cldnn::mem_lock<float> input_ptr(input, get_test_stream());

            int y_size = output_layout.spatial(1);
            int x_size = output_layout.spatial(0);
            int f_size = output_layout.feature();
            int b_size = output_layout.batch();
            ASSERT_EQ(output_layout.format, format::yxfb);
            ASSERT_EQ(y_size, 4);
            ASSERT_EQ(x_size, 5);
            ASSERT_EQ(f_size, 1);
            ASSERT_EQ(b_size, 1);

            for (size_t i = 0; i < output_layout.get_linear_size(); ++i)
            {
                switch (func)
                {
                case activation_func::none:
                    ASSERT_FLOAT_EQ(input_ptr[i], output_ptr[i]);
                    break;
                case activation_func::logistic:
                    ASSERT_FLOAT_EQ(1.f / (1.f + std::exp((float)-input_ptr[i])), output_ptr[i]);
                    break;
                case activation_func::hyperbolic_tan:
                    ASSERT_FLOAT_EQ(std::tanh((float)input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::relu:
                    ASSERT_FLOAT_EQ(std::fmax((float)input_ptr[i], 0.f), output_ptr[i]);
                    break;
                case activation_func::clamp:
                    ASSERT_FLOAT_EQ(std::fmin((float)std::fmax((float)input_ptr[i], params.a), params.b), output_ptr[i]);
                    break;
                case activation_func::softrelu:
                    ASSERT_FLOAT_EQ(std::log(1.f + std::exp((float)input_ptr[i])), output_ptr[i]);
                    break;
                case activation_func::abs:
                    ASSERT_FLOAT_EQ(std::fabs(input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::linear:
                    ASSERT_FLOAT_EQ((params.a*input_ptr[i] + params.b), output_ptr[i]);
                    break;
                case activation_func::square:
                    ASSERT_FLOAT_EQ((input_ptr[i] * input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::sqrt:
                    if (input_ptr[i] >= 0)
                    {
                        ASSERT_FLOAT_EQ(std::sqrt((float)input_ptr[i]), output_ptr[i]);
                    }
                    break;
                case activation_func::elu:
                    ASSERT_FLOAT_EQ(std::fmax((float)input_ptr[i], 0.0f) +
                                    params.a*(std::exp(std::fmin((float)input_ptr[i], 0.0f)) - 1), output_ptr[i]);
                    break;
                case activation_func::sin:
                    ASSERT_FLOAT_EQ(std::sin((float)input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::sinh:
                    ASSERT_FLOAT_EQ(std::sinh((float)input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::cos:
                    ASSERT_FLOAT_EQ(std::cos((float)input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::cosh:
                    ASSERT_FLOAT_EQ(std::cosh((float)input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::exp:
                    ASSERT_FLOAT_EQ(std::exp((float)input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::negation:
                    ASSERT_FLOAT_EQ((float)(!input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::log2:
                    if (input_ptr[i] > 0) //logarithm exist only for positive real values
                    {
                        ASSERT_FLOAT_EQ(std::log2((float)input_ptr[i]), output_ptr[i]);
                    }
                    break;
                case activation_func::tan:
                    ASSERT_FLOAT_EQ(std::tan((float)input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::negative:
                    ASSERT_FLOAT_EQ(-((float)input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::swish:
                    ASSERT_FLOAT_EQ((float)input_ptr[i] / (1.f + std::exp((float)(-params.a * input_ptr[i]))), output_ptr[i]);
                    break;
                case activation_func::hswish:
                    ASSERT_FLOAT_EQ((float)input_ptr[i] * std::fmin(std::fmax(0.f, (float)input_ptr[i] + 3.f), 6.f) / 6.f, output_ptr[i]);
                    break;
                case activation_func::mish:
                    ASSERT_NEAR((float)input_ptr[i] * std::tanh(std::log(1.f + std::exp((float)input_ptr[i]))),
                                output_ptr[i], 1e-5f);
                    break;
                case activation_func::gelu:
                    ASSERT_NEAR(0.5f * (float)input_ptr[i] * (1.f + std::erf((float)(input_ptr[i]) / std::sqrt(2.0f))),
                                output_ptr[i], 1e-5f);
                    break;
                case activation_func::hsigmoid:
                    ASSERT_FLOAT_EQ(std::fmin(std::fmax(0.f, (float)input_ptr[i] + 3.f), 6.f) / 6.f, output_ptr[i]);
                    break;
                default:
                    break;
                }
            }
        }
    }
}

TEST(activation_f16_fw_gpu, basic_bfyx_all_functions)
{
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f16, format::bfyx, { 1, 1, 2, 4 } });
    auto input_params = engine.allocate_memory({ data_types::f16, format::bfyx, { 1, 2, 1, 1 } });

    set_values(input, { ov::float16(-4.5f), ov::float16(-2.5f), ov::float16(-1.5f), ov::float16(0.5f),
                        ov::float16(0.9f),  ov::float16(1.5f),  ov::float16(2.0f),  ov::float16(2.5f) });

    std::vector<activation_func> funcs = {
        activation_func::linear,
        activation_func::mish,
        activation_func::hswish,
        activation_func::hsigmoid,
        activation_func::round_half_to_even,
        activation_func::round_half_away_from_zero
    };

    activation_additional_params params = { 3.f, 2.f };
    set_values(input_params, { ov::float16(params.a), ov::float16(params.b) });

    for (uint8_t i = 0 ; i < 2 ; i++) {
        for (auto func : funcs) {
            topology topology(input_layout("input", input->get_layout()));

            if (i == 0) {
                topology.add(activation("activation", input_info("input"), func, params));
            } else {
                topology.add(data("input_params", input_params));
                topology.add(activation("activation", input_info("input"), "input_params", func));
            }

            network network(engine, topology, get_test_default_config(engine));
            network.set_input_data("input", input);
            auto outputs = network.execute();
            ASSERT_EQ(outputs.size(), size_t(1));
            ASSERT_EQ(outputs.begin()->first, "activation");

            auto output_memory = outputs.at("activation").get_memory();
            auto output_layout = output_memory->get_layout();
            cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
            cldnn::mem_lock<ov::float16, mem_lock_type::read> input_ptr(input, get_test_stream());

            int y_size = output_layout.spatial(1);
            int x_size = output_layout.spatial(0);
            int f_size = output_layout.feature();
            int b_size = output_layout.batch();
            ASSERT_EQ(output_layout.format, format::bfyx);
            ASSERT_EQ(y_size, 4);
            ASSERT_EQ(x_size, 2);
            ASSERT_EQ(f_size, 1);
            ASSERT_EQ(b_size, 1);

            for (size_t i = 0; i < output_layout.get_linear_size(); ++i) {
                switch (func) {
                case activation_func::linear: {
                    VF<ov::float16> output_vec = {ov::float16(-11.5f), ov::float16(-5.5f), ov::float16(-2.5f), ov::float16(3.5f),
                                              ov::float16(4.7f), ov::float16(6.5f), ov::float16(8.0f), ov::float16(9.5f)};
                    ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
                    break;
                }
                case activation_func::mish:
                    ASSERT_NEAR((ov::float16)((float)input_ptr[i] * std::tanh(std::log(1.f + std::exp((float)input_ptr[i])))),
                        output_ptr[i], 1e-2f);
                    break;
                case activation_func::hswish:
                    ASSERT_NEAR((ov::float16)((float)input_ptr[i] * std::fmin(std::fmax(0.f, (float)input_ptr[i] + 3.f), 6.f) / 6.f),
                        output_ptr[i], 1e-3f);
                    break;
                case activation_func::hsigmoid:
                    ASSERT_NEAR((ov::float16)(std::fmin(std::fmax(0.f, (float)input_ptr[i] + 3.f), 6.f) / 6.f),
                        output_ptr[i], 1e-3f);
                    break;
                case activation_func::round_half_to_even:
                    ASSERT_FLOAT_EQ((ov::float16)std::rint((float)input_ptr[i]), output_ptr[i]);
                    break;
                case activation_func::round_half_away_from_zero:
                    ASSERT_FLOAT_EQ((ov::float16)std::round((float)input_ptr[i]), output_ptr[i]);
                    break;
                default:
                    break;
                }
            }
        }
    }
}

TEST(activation_bf16_fw_gpu, basic_bfyx_all_functions)
{
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::bf16, format::bfyx, { 1, 1, 2, 4 } });
    auto input_params = engine.allocate_memory({ data_types::bf16, format::bfyx, { 1, 2, 1, 1 } });

    set_values(input, { ov::bfloat16(-4.5f), ov::bfloat16(-2.5f), ov::bfloat16(-1.5f), ov::bfloat16(0.5f),
                        ov::bfloat16(0.9f),  ov::bfloat16(1.5f),  ov::bfloat16(2.0f),  ov::bfloat16(2.5f) });

    std::vector<activation_func> funcs = {
        activation_func::linear,
        activation_func::mish,
        activation_func::hswish,
        activation_func::hsigmoid,
        activation_func::round_half_to_even,
        activation_func::round_half_away_from_zero
    };

    activation_additional_params params = { 3.f, 2.f };
    set_values(input_params, { ov::bfloat16(params.a), ov::bfloat16(params.b) });

    for (uint8_t i = 0 ; i < 2 ; i++) {
        for (auto func : funcs) {
            topology topology(input_layout("input", input->get_layout()));

            if (i == 0) {
                topology.add(activation("activation", input_info("input"), func, params));
            } else {
                topology.add(data("input_params", input_params));
                topology.add(activation("activation", input_info("input"), "input_params", func));
            }

            network network(engine, topology, get_test_default_config(engine));
            network.set_input_data("input", input);
            auto outputs = network.execute();
            ASSERT_EQ(outputs.size(), size_t(1));
            ASSERT_EQ(outputs.begin()->first, "activation");

            auto output_memory = outputs.at("activation").get_memory();
            auto output_layout = output_memory->get_layout();
            cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
            cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> input_ptr(input, get_test_stream());

            int y_size = output_layout.spatial(1);
            int x_size = output_layout.spatial(0);
            int f_size = output_layout.feature();
            int b_size = output_layout.batch();
            ASSERT_EQ(output_layout.format, format::bfyx);
            ASSERT_EQ(y_size, 4);
            ASSERT_EQ(x_size, 2);
            ASSERT_EQ(f_size, 1);
            ASSERT_EQ(b_size, 1);

            for (size_t i = 0; i < output_layout.get_linear_size(); ++i) {
                switch (func) {
                case activation_func::linear: {
                    float ref = 3.f * static_cast<float>(input_ptr[i]) + 2.f;
                    ASSERT_NEAR(ref, static_cast<float>(output_ptr[i]), 1e-1f);
                    break;
                }
                case activation_func::mish:
                    ASSERT_NEAR((float)input_ptr[i] * std::tanh(std::log(1.f + std::exp((float)input_ptr[i]))),
                        static_cast<float>(output_ptr[i]), 1e-1f);
                    break;
                case activation_func::hswish:
                    ASSERT_NEAR((float)input_ptr[i] * std::fmin(std::fmax(0.f, (float)input_ptr[i] + 3.f), 6.f) / 6.f,
                        static_cast<float>(output_ptr[i]), 1.1e-2f);
                    break;
                case activation_func::hsigmoid:
                    ASSERT_NEAR(std::fmin(std::fmax(0.f, (float)input_ptr[i] + 3.f), 6.f) / 6.f,
                        static_cast<float>(output_ptr[i]), 1e-2f);
                    break;
                case activation_func::round_half_to_even:
                    ASSERT_FLOAT_EQ((float)(ov::bfloat16)std::rint((float)input_ptr[i]), static_cast<float>(output_ptr[i]));
                    break;
                case activation_func::round_half_away_from_zero:
                    //TODO: This test Passes on BMG/PTL,MTL but fails on DG2, need to debug and re-enable this test case.
                    //ASSERT_FLOAT_EQ((float)(ov::bfloat16)std::round((float)input_ptr[i]), static_cast<float>(output_ptr[i]));
                    break;
                default:
                    break;
                }
            }
        }
    }
}

TEST(activation_f32_fw_gpu, basic_yxfb_asin_acos_log_atan)
{
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 1, 1, 2, 4 } });
    set_values(input, { 0.12f, 0.56f, 0.45f, 0.789f, 0.546f, 0.999f, 0.7899f, 0.6677f});

    std::vector<activation_func> funcs = {
        activation_func::asin,
        activation_func::acos,
        activation_func::log,
        activation_func::log2,
        activation_func::atan,
        activation_func::asin,
        activation_func::asinh,
        activation_func::atanh
    };

    for (auto func : funcs)
    {
        topology topology(input_layout("input", input->get_layout()));
        topology.add(activation("activation", input_info("input"), func));

        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("input", input);
        auto outputs = network.execute();
        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "activation");

        auto output_memory = outputs.at("activation").get_memory();
        auto output_layout = output_memory->get_layout();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
        cldnn::mem_lock<float> input_ptr(input, get_test_stream());

        int y_size = output_layout.spatial(1);
        int x_size = output_layout.spatial(0);
        int f_size = output_layout.feature();
        int b_size = output_layout.batch();
        ASSERT_EQ(output_layout.format, format::yxfb);
        ASSERT_EQ(y_size, 4);
        ASSERT_EQ(x_size, 2);
        ASSERT_EQ(f_size, 1);
        ASSERT_EQ(b_size, 1);

        for (size_t i = 0; i < output_layout.get_linear_size(); ++i)
        {
            switch (func)
            {
            case activation_func::asin:
                ASSERT_FLOAT_EQ(std::asin((float)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::acos:
                ASSERT_FLOAT_EQ(std::acos((float)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::log:
                ASSERT_FLOAT_EQ(std::log((float)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::log2:
                ASSERT_FLOAT_EQ(std::log2((float)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::atan:
                ASSERT_FLOAT_EQ(std::atan((float)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::asinh:
                ASSERT_FLOAT_EQ(std::asinh((float)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::acosh:
                ASSERT_FLOAT_EQ(std::acosh((float)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::atanh:
                ASSERT_FLOAT_EQ(std::atanh((float)input_ptr[i]), output_ptr[i]);
                break;
            default:
                break;
            }
        }
    }
}

TEST(activation_f32_fw_gpu, relu_basic_acosh_yxfb) {
    //  Input Padding: 2x1 (yx format) out of the reorder layer
    //  The expected size is the same as input - the output padding is set to 0, 0
    //
    //  Input:
    //  z  z  z  z  z  z  z
    //  z  z  z  z  z  z  z
    //  z  1 -2 -3  4  5  z
    //  z  2  2  3  4 -6  z
    //  z  3 -3  3  5  1  z
    //  z  1  1  1 -1  1  z
    //  z  z  z  z  z  z  z
    //  z  z  z  z  z  z  z
    //
    //  Slope: 0.5

    auto &engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::yxfb, {1, 1, 5, 4}});

    set_values(input,
               {1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
                2.0f, 2.0f, 3.0f, 4.0f, 6.0f,
                3.0f, 3.0f, 3.0f, 5.0f, 1.0f,
                1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    topology topology(
            input_layout("input", input->get_layout()),
            reorder("reorder", input_info("input"), input->get_layout().with_padding(padding{ { 0, 0, 2, 1 }, 0 })),
            activation("relu", input_info("reorder"), activation_func::acosh, {0.5f, 0.f}));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.begin()->first, "relu");

    auto output_memory = outputs.at("relu").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<float> input_ptr(input, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (int i = 0; i < x_size * y_size * f_size * b_size; ++i) {
        ASSERT_FLOAT_EQ(std::acosh(input_ptr[i]), output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, relu_basic_input_padding_yxfb) {
    //  Input Padding: 2x1 (yx format) out of the reorder layer
    //  The expected size is the same as in put - the output padding is set to 0, 0
    //
    //  Input:
    //  z  z  z  z  z  z  z
    //  z  z  z  z  z  z  z
    //  z  1 -2 -3  4  5  z
    //  z  2  2  3  4 -6  z
    //  z  3 -3  3  5  1  z
    //  z  1  1  1 -1  1  z
    //  z  z  z  z  z  z  z
    //  z  z  z  z  z  z  z
    //
    //  Slope: 0.5
    //
    //  Output:
    //  1   -1   -1.5  4    5
    //  2    2    3    4   -3
    //  3   -1.5  3    5    1
    //  1    1    1   -0.5  1

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });

    set_values(input,
    { 1.0f, -2.0f, -3.0f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -6.0f,
        3.0f, -3.0f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -1.0f, 1.0f });
    VF<float> output_vec = {
         1.0f, -1.0f, -1.5f, 4.0f, 5.0f,
         2.0f, 2.0f, 3.0f, 4.0f, -3.0f,
         3.0f, -1.5f, 3.0f, 5.0f, 1.0f,
         1.0f, 1.0f, 1.0f, -0.5f, 1.0f};

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reorder", input_info("input"), input->get_layout().with_padding(padding{ { 0, 0, 2, 1 }, 0 })),
        activation("relu", input_info("reorder"), activation_func::relu_negative_slope, { 0.5f, 0.f }));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.begin()->first, "relu");

    auto output_memory = outputs.at("relu").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < output_vec.size(); ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, relu_basic_input_padding_bfzyx) {
    //  Input Padding: 0x2x1 (zyx format) out of the reorder layer
    //  The expected size is the same as input - the output padding is set to 0, 0
    //
    //  Input:
    //  z  z  z  z  z  z  z
    //  z  z  z  z  z  z  z
    //  z  1 -2 -3  4  5  z
    //  z  2  2  3  4 -6  z
    //  z  3 -3  3  5  1  z
    //  z  1  1  1 -1  1  z
    //  z  z  z  z  z  z  z
    //  z  z  z  z  z  z  z
    //
    //  z  z  z  z  z  z  z
    //  z  z  z  z  z  z  z
    //  z  1 -2 -3  4  5  z
    //  z  2  2  3  4 -6  z
    //  z  3 -3  3  5  1  z
    //  z  1  1  1 -1  1  z
    //  z  z  z  z  z  z  z
    //  z  z  z  z  z  z  z
    //
    //  Slope: 0.5
    //
    //  Output:
    //  1   -1   -1.5  4    5
    //  2    2    3    4   -3
    //  3   -1.5  3    5    1
    //  1    1    1   -0.5  1
    //  1   -1   -1.5  4    5
    //  2    2    3    4   -3
    //  3   -1.5  3    5    1
    //  1    1    1   -0.5  1

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::bfzyx,{ 1, 1, 5, 4, 2 } });
    set_values(input,
    {
        1.0f, -2.0f, -3.0f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -6.0f,
        3.0f, -3.0f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -1.0f, 1.0f,

        1.0f, -2.0f, -3.0f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -6.0f,
        3.0f, -3.0f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -1.0f, 1.0f });
    VF<float> output_vec = {
        1.0f, -1.0f, -1.5f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -3.0f,
        3.0f, -1.5f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -0.5f, 1.0f,
        1.0f, -1.0f, -1.5f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -3.0f,
        3.0f, -1.5f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -0.5f, 1.0f };

    topology topology(
        input_layout("input", input->get_layout()),
        reorder("reorder", input_info("input"), input->get_layout().with_padding(padding{ { 0, 0, 2, 1, 0 }, 0 })),
        activation("relu", input_info("reorder"), activation_func::relu_negative_slope, { 0.5f, 0.f }));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.begin()->first, "relu");

    auto output_memory = outputs.at("relu").get_memory();

    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int z_size = output_layout.spatial(2);
    int y_size = output_layout.spatial(1);
    int x_size = output_layout.spatial(0);
    int f_size = output_layout.feature();
    int b_size = output_layout.batch();
    ASSERT_EQ(output_layout.format, format::bfzyx);
    ASSERT_EQ(z_size, 2);
    ASSERT_EQ(y_size, 4);
    ASSERT_EQ(x_size, 5);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < output_vec.size(); ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, relu_basic_output_padding_yxfb) {
    //  Output Padding: 3x3 (yx format)
    //
    //  Input:
    //  1 -2 -3  4  5
    //  2  2  3  4 -6
    //  3 -3  3  5  1
    //  1  1  1 -1  1
    //
    //  Slope: 0.5
    //
    //  Output:
    //  0    0    0    0    0    0    0    0    0    0    0
    //  0    0    0    0    0    0    0    0    0    0    0
    //  0    0    0    0    0    0    0    0    0    0    0
    //  0    0    0    1   -1   -1.5  4    5    0    0    0
    //  0    0    0    2    2    3    4   -3    0    0    0
    //  0    0    0    3   -1.5  3    5    1    0    0    0
    //  0    0    0    1    1    1   -0.5  1    0    0    0
    //  0    0    0    0    0    0    0    0    0    0    0
    //  0    0    0    0    0    0    0    0    0    0    0
    //  0    0    0    0    0    0    0    0    0    0    0

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb, { 1, 1, 5, 4 } });
    set_values(input,
    { 1.0f, -2.0f, -3.0f, 4.0f, 5.0f,
        2.0f, 2.0f, 3.0f, 4.0f, -6.0f,
        3.0f, -3.0f, 3.0f, 5.0f, 1.0f,
        1.0f, 1.0f, 1.0f, -1.0f, 1.0f });
    VF<float> output_vec = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f, -1.0f, -1.5f, 4.0f, 5.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 2.0f, 2.0f, 3.0f, 4.0f, -3.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 3.0f, -1.5f, 3.0f, 5.0f, 1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, -0.5f, 1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    auto act = activation("relu", input_info("input"), activation_func::relu_negative_slope, { 0.5f, 0.f });
    act.output_paddings = {padding{ { 0, 0, 3, 3 }, 0 } };
    topology topology(input_layout("input", input->get_layout()),
                      act);
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "relu");

    auto output_memory = outputs.at("relu").get_memory();
    auto output_layout = output_memory->get_layout();
    auto output_size = output_layout.get_padded_dims();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());

    int y_size = output_size[2 + 0];
    int x_size = output_size[2 + 1];
    int f_size = output_size[1];
    int b_size = output_size[0];
    ASSERT_EQ(output_layout.format, format::yxfb);
    ASSERT_EQ(y_size, 10);
    ASSERT_EQ(x_size, 11);
    ASSERT_EQ(f_size, 1);
    ASSERT_EQ(b_size, 1);

    for (size_t i = 0; i < output_vec.size(); ++i) {
        ASSERT_FLOAT_EQ(output_vec[i], output_ptr[i]);
    }
}

TEST(activation_f32_fw_gpu, basic_yxfb_floor_ceil)
{
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ data_types::f32, format::yxfb,{ 1, 1, 2, 4 } });
    set_values(input, { 0.01f, 0.99f, -0.01f, -0.99f, 1.1f, 1.0f, 0.0f, -1.1f });

    std::vector<activation_func> funcs = {
        activation_func::floor,
        activation_func::ceil
    };

    for (auto func : funcs)
    {
        topology topology(input_layout("input", input->get_layout()));
        topology.add(activation("activation", input_info("input"), func));

        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("input", input);
        auto outputs = network.execute();
        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "activation");

        auto output_memory = outputs.at("activation").get_memory();
        auto output_layout = output_memory->get_layout();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
        cldnn::mem_lock<float> input_ptr(input, get_test_stream());

        int y_size = output_layout.spatial(1);
        int x_size = output_layout.spatial(0);
        int f_size = output_layout.feature();
        int b_size = output_layout.batch();
        ASSERT_EQ(output_layout.format, format::yxfb);
        ASSERT_EQ(y_size, 4);
        ASSERT_EQ(x_size, 2);
        ASSERT_EQ(f_size, 1);
        ASSERT_EQ(b_size, 1);

        for (size_t i = 0; i < output_layout.get_linear_size(); ++i)
        {
            switch (func)
            {
            case activation_func::floor:
                ASSERT_FLOAT_EQ(std::floor((float)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::ceil:
                ASSERT_FLOAT_EQ(std::ceil((float)input_ptr[i]), output_ptr[i]);
                break;
            default:
                break;
            }
        }
    }
}

TEST(activation_i8_fw_gpu, basic_yxfb_all_funcs)
{
    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ data_types::i8, format::yxfb,{ 2, 2, 2, 2 } });

    std::vector<int8_t> input_vec = {
        1,   0,  5,   1,
        2,   0,  6,  -5,
        3,   0, -7,  12,
        4,   0, -8,   8
    };
    set_values(input, input_vec);

    // functions valid for int8 type input
    std::vector<activation_func> funcs = {
        activation_func::none,
        activation_func::negative,
        activation_func::negation
    };

    for (auto func : funcs)
    {
        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(activation("activation", input_info("input"), func));

        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("input", input);
        auto outputs = network.execute();

        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "activation");

        auto output_memory = outputs.at("activation").get_memory();
        auto output_layout = output_memory->get_layout();
        cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
        cldnn::mem_lock<int8_t> input_ptr(input, get_test_stream());

        for (size_t i = 0; i < output_layout.get_linear_size(); ++i) {
            switch (func) {
            case activation_func::none:
                ASSERT_EQ((int8_t)input_ptr[i], output_ptr[i]);
                break;
            case activation_func::negative:
                ASSERT_EQ(-((int8_t)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::negation:
                ASSERT_EQ(!((int8_t)input_ptr[i]), output_ptr[i]);
                break;
            default:
                break;
            }
        }
    }
}

TEST(activation_i8_fw_gpu, clamp_basic_bfzyx)
{
    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ data_types::i8, format::bfzyx, { 1, 2, 2, 2, 2 } });

    std::vector<int8_t> input_vec = {
        1,   0,  5,   1,
        2,   0,  6,  -5,
        3,   0, -7,  12,
        4,   0, -8,   8
    };
    set_values(input, input_vec);

    topology topology;
    activation_additional_params params = {-136, 136};
    topology.add(input_layout("input", input->get_layout()));
    topology.add(activation("activation", input_info("input"), activation_func::clamp, params));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto outputs = network.execute();

    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "activation");

    auto output_memory = outputs.at("activation").get_memory();
    auto output_layout = output_memory->get_layout();
    cldnn::mem_lock<int8_t, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
    cldnn::mem_lock<int8_t> input_ptr(input, get_test_stream());

    for (size_t i = 0; i < output_layout.get_linear_size(); ++i) {
        ASSERT_EQ(std::min(std::max(static_cast<int32_t>(input_ptr[i]), static_cast<int32_t>(params.a)), static_cast<int32_t>(params.b)), static_cast<int32_t>(output_ptr[i]));
    }
}

TEST(activation_i32_fw_gpu, basic_yxfb_i32_funcs) {
    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({ data_types::i32, format::yxfb,{ 2, 2, 2, 2 } });

    std::vector<int32_t> input_vec = {
        1,   0,  5,   1,
        2,   0,  6,  -5,
        3,   0, -7,  12,
        4,   0, -8,   8
    };
    set_values(input, input_vec);

    // functions valid for int8 type input
    std::vector<activation_func> funcs = {
        activation_func::none,
        activation_func::negative,
        activation_func::negation,
        activation_func::relu,
        activation_func::clamp,
        activation_func::floor,
        activation_func::abs,
        activation_func::sign
    };

    for (auto func : funcs) {
        topology topology;
        activation_additional_params params = {0.0, 1.0};
        topology.add(input_layout("input", input->get_layout()));
        topology.add(activation("activation", input_info("input"), func, params));

        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("input", input);
        auto outputs = network.execute();

        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "activation");

        auto output_memory = outputs.at("activation").get_memory();
        auto output_layout = output_memory->get_layout();
        cldnn::mem_lock<int32_t, mem_lock_type::read> output_ptr(output_memory, get_test_stream());
        cldnn::mem_lock<int32_t> input_ptr(input, get_test_stream());

        for (size_t i = 0; i < output_layout.get_linear_size(); ++i) {
            switch (func) {
            case activation_func::none:
                ASSERT_EQ((int32_t)input_ptr[i], output_ptr[i]);
                break;
            case activation_func::negative:
                ASSERT_EQ(-((int32_t)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::negation:
                ASSERT_EQ(!((int32_t)input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::relu:
                ASSERT_EQ(std::max(static_cast<int32_t>(input_ptr[i]), 0), output_ptr[i]);
                break;
            case activation_func::clamp:
                ASSERT_EQ(std::min(std::max(input_ptr[i], static_cast<int32_t>(params.a)), static_cast<int32_t>(params.b)), output_ptr[i]);
                break;
            case activation_func::floor:
                ASSERT_EQ((int32_t)std::floor(input_ptr[i]), output_ptr[i]);
                break;
            case activation_func::abs:
                ASSERT_EQ(std::abs(static_cast<int32_t>(input_ptr[i])), output_ptr[i]);
                break;
            case activation_func::sign: {
                const int32_t val = static_cast<int32_t>(input_ptr[i]);
                ASSERT_EQ(val > 0 ? 1 : (val == 0 ? 0 : -1), output_ptr[i]);
                break;
            }
            default:
                break;
            }
        }
    }
}

namespace {

static void set_prelu_values(const memory::ptr& mem, data_types precision, const std::vector<float>& values) {
    if (precision == data_types::f16) {
        std::vector<ov::float16> converted;
        converted.reserve(values.size());
        for (const auto value : values) {
            converted.emplace_back(value);
        }
        set_values(mem, converted);
    } else {
        set_values(mem, values);
    }
}

static std::vector<float> run_prelu_broadcast(const std::vector<float>& input_values,
                                              const std::vector<float>& slope_values,
                                              data_types precision,
                                              bool runtime_slope) {
    auto& engine = get_test_engine();
    const layout data_layout{{1, 16, 2, 2}, precision, format::bfyx};
    const layout params_layout{{1, 1, 2, 2}, precision, format::bfyx};
    auto input = engine.allocate_memory(data_layout);
    auto slope = engine.allocate_memory(params_layout);
    set_prelu_values(input, precision, input_values);
    set_prelu_values(slope, precision, slope_values);

    topology topology;
    topology.add(input_layout("input", data_layout));
    if (runtime_slope) {
        topology.add(input_layout("slope", params_layout));
    } else {
        topology.add(data("slope", slope));
    }
    topology.add(activation("prelu", input_info("input"), "slope", activation_func::relu_negative_slope));

    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    if (runtime_slope) {
        network.set_input_data("slope", slope);
    }

    const auto output = network.execute().at("prelu").get_memory();
    std::vector<float> result(output->count());
    if (precision == data_types::f16) {
        mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = static_cast<float>(output_ptr[i]);
        }
    } else {
        mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        for (size_t i = 0; i < result.size(); ++i) {
            result[i] = output_ptr[i];
        }
    }
    return result;
}

static void verify_prelu_broadcast_and_special_values(data_types precision) {
    constexpr size_t element_count = 1 * 16 * 2 * 2;
    const std::vector<float> spatial_slope = {1.f / 16.f, 2.f / 16.f, 3.f / 16.f, 4.f / 16.f};

    for (const auto runtime_slope : {false, true}) {
        SCOPED_TRACE(runtime_slope ? "runtime slope" : "constant slope");
        const std::vector<float> negative_input(element_count, -1.f);
        const auto finite_result = run_prelu_broadcast(negative_input, spatial_slope, precision, runtime_slope);
        ASSERT_EQ(finite_result.size(), element_count);
        for (size_t i = 0; i < finite_result.size(); ++i) {
            ASSERT_FLOAT_EQ(finite_result[i], -spatial_slope[i % spatial_slope.size()]) << "at index " << i;
        }

        const std::vector<float> special_input_pattern = {std::numeric_limits<float>::quiet_NaN(), -1.f, 1.f, -1.f};
        const std::vector<float> special_slope = {
            0.5f,
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
        };
        std::vector<float> special_input;
        std::vector<float> expected;
        special_input.reserve(element_count);
        expected.reserve(element_count);
        for (size_t i = 0; i < element_count; ++i) {
            const auto spatial_index = i % special_input_pattern.size();
            special_input.push_back(special_input_pattern[spatial_index]);
            switch (spatial_index) {
            case 0:
            case 2:
                expected.push_back(special_input_pattern[spatial_index]);
                break;
            case 1:
                expected.push_back(std::numeric_limits<float>::infinity());
                break;
            default:
                expected.push_back(-std::numeric_limits<float>::infinity());
                break;
            }
        }

        const auto special_result = run_prelu_broadcast(special_input, special_slope, precision, runtime_slope);
        ASSERT_EQ(special_result.size(), expected.size());
        for (size_t i = 0; i < special_result.size(); ++i) {
            if (std::isnan(expected[i])) {
                ASSERT_TRUE(std::isnan(special_result[i])) << "at index " << i;
            } else if (std::isinf(expected[i])) {
                ASSERT_TRUE(std::isinf(special_result[i])) << "at index " << i;
                ASSERT_EQ(std::signbit(special_result[i]), std::signbit(expected[i])) << "at index " << i;
            } else {
                ASSERT_FLOAT_EQ(special_result[i], expected[i]) << "at index " << i;
            }
        }
    }
}

}  // namespace

TEST(activation_f32_fw_gpu, prelu_broadcast_and_special_values) {
    verify_prelu_broadcast_and_special_values(data_types::f32);
}

TEST(activation_f16_fw_gpu, prelu_broadcast_and_special_values) {
    verify_prelu_broadcast_and_special_values(data_types::f16);
}

TEST(activation_f32_fw_gpu, linear_rejects_broadcast_params) {
    // linear needs two values per feature, so 16 values for 16 features must not pass as a broadcast slope
    auto& engine = get_test_engine();
    const layout data_layout{{1, 16, 2, 2}, data_types::f32, format::bfyx};
    auto params = engine.allocate_memory({{1, 16, 1, 1}, data_types::f32, format::bfyx});

    topology topology;
    topology.add(input_layout("input", data_layout));
    topology.add(data("params", params));
    topology.add(activation("linear", input_info("input"), "params", activation_func::linear));

    OV_EXPECT_THROW(network net(engine, topology, get_test_default_config(engine)), ov::Exception, ::testing::HasSubstr("Invalid slope size"));
}

TEST(activation_f32_fw_gpu, b_fs_yx_fsv16_prelu) {
    constexpr int b = 1;
    constexpr int f = 17;
    constexpr int x = 2;
    constexpr int y = 2;

    tests::random_generator rg(GET_SUITE_NAME);
    auto& eng = get_test_engine();

    auto in_lay = cldnn::layout(cldnn::data_types::f32, cldnn::format::bfyx, cldnn::tensor(b, f, x, y));
    auto params_lay = cldnn::layout(cldnn::data_types::f32, cldnn::format::bfyx, cldnn::tensor(1, f, 1, 1));

    auto in_mem = eng.allocate_memory(in_lay);
    auto params_mem = eng.allocate_memory(params_lay);

    auto in_data = rg.generate_random_4d<float>(b, f, y, x, -1, 1);
    auto params_data = rg.generate_random_1d<float>(f, -1, 1);

    set_values(params_mem, params_data);

    auto topo = cldnn::topology(
        cldnn::input_layout("in", in_lay),
        cldnn::reorder("in_fsv16", input_info("in"), cldnn::format::b_fs_yx_fsv16, cldnn::data_types::f32),
        cldnn::data("actv_params", params_mem),
        cldnn::activation("actv", input_info("in_fsv16"), "actv_params", cldnn::activation_func::relu_negative_slope),
        cldnn::reorder("out", input_info("actv"), cldnn::format::bfyx, cldnn::data_types::f32)
    );

    cldnn::network net(eng, topo, get_test_default_config(eng));
    set_values(in_mem, flatten_4d(format::bfyx, in_data));
    net.set_input_data("in", in_mem);

    auto result = net.execute();
    auto out_mem = result.at("out").get_memory();

    std::vector<float> expected = flatten_4d(format::bfyx, in_data);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] < 0.f) {
            expected[i] = expected[i] * params_data[i / (x * y) % f];
        }
    }

    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(expected.size(), out_ptr.size());

    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(expected[i], out_ptr[i]) << "at i=" << i;
    }
}

TEST(activation_f32_fw_gpu, bfyx_prelu_dyn) {
    constexpr int b = 1;
    constexpr int f = 17;
    constexpr int x = 2;
    constexpr int y = 2;

    tests::random_generator rg(GET_SUITE_NAME);
    auto& eng = get_test_engine();

    ov::PartialShape in_shape = { b, f, y, x };
    auto in_lay = cldnn::layout(ov::PartialShape::dynamic(in_shape.size()), cldnn::data_types::f32, cldnn::format::bfyx);
    auto params_lay = cldnn::layout(ov::PartialShape{ 1, f, 1, 1 }, cldnn::data_types::f32, cldnn::format::bfyx);

    auto in_mem = eng.allocate_memory({ in_shape, cldnn::data_types::f32, cldnn::format::bfyx });
    auto params_mem = eng.allocate_memory(params_lay);

    auto in_data = rg.generate_random_4d<float>(b, f, y, x, -1, 1);
    auto params_data = rg.generate_random_1d<float>(f, -1, 1);

    set_values(params_mem, params_data);

    auto topo = cldnn::topology(
        cldnn::input_layout("in", in_lay),
        cldnn::data("actv_params", params_mem),
        cldnn::activation("actv", input_info("in"), "actv_params", cldnn::activation_func::relu_negative_slope)
    );

    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    cldnn::network net(eng, topo, config);

    set_values(in_mem, flatten_4d(format::bfyx, in_data));
    net.set_input_data("in", in_mem);

    auto inst = net.get_primitive("actv");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = net.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "actv");

    auto out_mem = outputs.at("actv").get_memory();
    auto out_layout = out_mem->get_layout();

    int b_size = out_layout.batch();
    int f_size = out_layout.feature();
    int y_size = out_layout.spatial(1);
    int x_size = out_layout.spatial(0);

    ASSERT_EQ(out_layout.format, format::bfyx);
    ASSERT_EQ(b_size, b);
    ASSERT_EQ(f_size, f);
    ASSERT_EQ(y_size, y);
    ASSERT_EQ(x_size, x);

    std::vector<float> expected = flatten_4d(format::bfyx, in_data);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] < 0.f) {
            expected[i] = expected[i] * params_data[i / (x * y) % f];
        }
    }

    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(expected.size(), out_ptr.size());

    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(expected[i], out_ptr[i]) << "at i=" << i;
    }
}

using activation_random_test_params = std::tuple<data_types,
                                                 format::type,                  // input_format
                                                 tensor,                        // input_size
                                                 activation_func,               // func_type
                                                 activation_additional_params,  // additional_params
                                                 padding,
                                                 impl_types,
                                                 bool>;

struct activation_random_test : testing::TestWithParam<activation_random_test_params>
{
    tests::random_generator rg;
    bool enable_profiling = false;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    size_t get_x_pitch(layout& layout) {
        auto tensor_x0 = tensor(batch(0), feature(0), spatial(0, 0, 0, 0));
        auto tensor_x1 = tensor(batch(0), feature(0), spatial(1, 0, 0, 0));
        auto x0 = layout.get_linear_offset(tensor_x0);
        auto x1 = layout.get_linear_offset(tensor_x1);
        return (x1 - x0);
    }

    template <typename T>
    void fill_random_typed(memory::ptr mem, int min, int max, int k) {
        auto l = mem->get_layout();
        auto b = l.batch();
        auto f = l.feature();
        auto x = l.spatial(0);
        auto y = l.spatial(1);

        auto data = rg.generate_random_4d<T>(b, f, y, x, min, max, k);
        mem_lock<T> ptr{mem, get_test_stream()};
        for (auto bi = 0; bi < b; ++bi) {
            for (auto fi = 0; fi < f; ++fi) {
                for (auto yi = 0; yi < y; ++yi) {
                    for (auto xi = 0; xi < x; ++xi) {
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
        auto b = output_lay.batch();
        auto f = output_lay.feature();
        auto x = output_lay.spatial(0);
        auto y = output_lay.spatial(1);
        cldnn::mem_lock<T, mem_lock_type::read> ref_ptr(out_ref, get_test_stream());
        cldnn::mem_lock<T, mem_lock_type::read> opt_ptr(out_opt, get_test_stream());

        auto ref_x_pitch = get_x_pitch(output_lay);
        auto opt_x_pitch = get_x_pitch(opt_output_lay);

        for (auto bi = 0; bi < b; ++bi) {
            for (auto fi = 0; fi < f; ++fi) {
                for (auto yi = 0; yi < y; ++yi) {
                    auto ref_out_coords = tensor(batch(bi), feature(fi), spatial(0, yi, 0, 0));
                    auto ref_out_offset = output_lay.get_linear_offset(ref_out_coords);
                    auto opt_out_offset = opt_output_lay.get_linear_offset(ref_out_coords);
                    for (auto xi = 0; xi < x; ++xi) {
                        auto ref_out_val = ref_ptr[ref_out_offset + xi * ref_x_pitch];
                        auto opt_out_val = opt_ptr[opt_out_offset + xi * opt_x_pitch];
                        if (ref_out_val != opt_out_val) {
                            if constexpr (std::is_same_v<T, ov::bfloat16>) {
                                ASSERT_TRUE(floating_point_equal(ref_out_val, opt_out_val))
                                    << "ref_out_val=" << ref_out_val << " opt_out_val=" << opt_out_val;
                            } else {
                                ASSERT_NEAR(ref_out_val, opt_out_val, 1e-4);
                            }
                        }
                    }
                }
            }
        }
    }

    void execute_compare(const activation_random_test_params& params, bool check_result) {
        auto& engine = get_test_engine();

        const auto& [input_type, input_format, input_size, func_type, additional_params, padd, impl_type, is_caching_test] = params;
        auto in_layout = layout(input_type, format::bfyx, input_size);

        auto in_mem = engine.allocate_memory(in_layout);
        fill_random(in_mem);

        /// bfyx
        cldnn::topology topo;
        topo.add(input_layout("in", in_layout));
        auto prim = activation("activation", input_info("in"), func_type);
        prim.additional_params = additional_params;
        topo.add(prim);

        ExecutionConfig config = get_test_default_config(engine,
                                    ov::intel_gpu::custom_outputs(std::vector<std::string>{"activation"}));

        cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), is_caching_test);

        net->set_input_data("in", in_mem);

        // first execution of ref
        auto result = net->execute();
        auto output = result.at("activation").get_memory();

        cldnn::topology topo_opt;
        topo_opt.add(input_layout("in", in_layout));
        topo_opt.add(reorder("in_to_input_type", input_info("in"), input_format, input_type));
        auto prim_opt = activation("activation_blocked", input_info("in_to_input_type"), func_type);
        prim_opt.additional_params = additional_params;
        topo_opt.add(prim_opt);
        // force output format to input format.
        topo_opt.add(reorder("res_to_input_format", input_info("activation_blocked"), input_format, input_type));

        auto activation_impl_desc = ov::intel_gpu::ImplementationDesc();
        activation_impl_desc.output_format = input_format;
        ExecutionConfig config_opt = get_test_default_config(engine,
                                        {ov::intel_gpu::custom_outputs(std::vector<std::string>{"activation_blocked", "res_to_input_format"}),
                                         ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"activation_blocked", {input_format, "activation_ref", impl_type}}})});

        network net_opt(engine, topo_opt, config_opt);

        // Use in_mem from ref network
        net_opt.set_input_data("in", in_mem);

        // first execution of opt
        auto result_opt = net_opt.execute();
        auto output_opt = result_opt.at("res_to_input_format").get_memory();

        if (check_result == true) {
            // Check data_types
            if (input_type == data_types::f32) {
                compare_outputs<float>(output, output_opt);
            } else if (input_type == data_types::f16) {
                compare_outputs<ov::float16>(output, output_opt);
            } else if (input_type == data_types::bf16) {
                compare_outputs<ov::bfloat16>(output, output_opt);
            } else if (input_type == data_types::i8) {
                compare_outputs<int8_t>(output, output_opt);
            } else if (input_type == data_types::u8) {
                compare_outputs<uint8_t>(output, output_opt);
            } else {
                FAIL() << "Not supported data type: " << static_cast<size_t>(input_type);
            }
        }
    }
};

TEST_P(activation_random_test, random) {
    auto param = GetParam();
    execute_compare(param, true);
}

const auto reluParams = testing::ValuesIn(std::vector<activation_random_test_params>{
    {data_types::i8, format::b_fs_yx_fsv32, {1, 32, 5, 5}, activation_func::relu, {}, {}, impl_types::any, false},
    {data_types::i8, format::bs_fs_yx_bsv32_fsv32, {32, 32, 5, 5}, activation_func::relu, {}, {}, impl_types::any, false},
    {data_types::f16, format::bs_fs_yx_bsv32_fsv16, {32, 32, 5, 5}, activation_func::relu, {}, {}, impl_types::any, false},
    {data_types::bf16, format::bs_fs_yx_bsv32_fsv16, {32, 32, 5, 5}, activation_func::relu, {}, {}, impl_types::any, false},
    {data_types::i8, format::bs_fs_yx_bsv32_fsv32, {16, 16, 5, 5}, activation_func::relu, {}, {}, impl_types::any, false},
    {data_types::f16, format::bs_fs_yx_bsv32_fsv16, {16, 16, 5, 5}, activation_func::relu, {}, {}, impl_types::any, false},
    {data_types::bf16, format::bs_fs_yx_bsv32_fsv16, {16, 16, 5, 5}, activation_func::relu, {}, {}, impl_types::any, false},
});

INSTANTIATE_TEST_SUITE_P(relu_activation_blocked_tests, activation_random_test, reluParams);

const std::vector<data_types> dataTypes = {data_types::f16, data_types::f32, data_types::bf16};
const std::vector<format::type> types = {format::b_fs_yx_fsv2,
                                         format::b_fs_zyx_fsv2,
                                         format::bs_fs_yx_bsv32_fsv32,
                                         format::bs_fs_yx_bsv32_fsv16};

// TODO: need to investigate input for commented activation functions
const std::vector<activation_func> activationFunctions = {activation_func::none,
                                                          activation_func::logistic,
                                                          activation_func::gelu,
                                                          activation_func::hyperbolic_tan,
                                                          activation_func::relu,
                                                          activation_func::relu_negative_slope,
                                                          activation_func::clamp,
                                                          activation_func::softrelu,
                                                          activation_func::abs,
                                                          activation_func::linear,
                                                          activation_func::square,
//                                                          activation_func::sqrt,
                                                          activation_func::elu,
                                                          activation_func::sin,
//                                                          activation_func::asin,
                                                          activation_func::sinh,
//                                                          activation_func::asinh,
                                                          activation_func::cos,
//                                                          activation_func::acos,
                                                          activation_func::cosh,
//                                                          activation_func::acosh,
//                                                          activation_func::log,
//                                                          activation_func::log2,
                                                          activation_func::exp,
                                                          activation_func::tan,
                                                          activation_func::atan,
//                                                          activation_func::atanh,
                                                          activation_func::floor,
                                                          activation_func::ceil,
                                                          activation_func::negative,
                                                          activation_func::negation,
                                                          activation_func::pow,
                                                          activation_func::reciprocal,
                                                          activation_func::erf,
                                                          activation_func::hard_sigmoid,
                                                          activation_func::hsigmoid,
                                                          activation_func::selu,
                                                          activation_func::sign,
                                                          activation_func::softplus,
                                                          activation_func::swish,
                                                          activation_func::hswish,
                                                          activation_func::mish,
                                                          activation_func::round_half_to_even,
                                                          activation_func::round_half_away_from_zero,
                                                          activation_func::gelu_tanh,
                                                          activation_func::softsign};

const std::vector<tensor> inputShapes = {
    {1, 32, 5, 5},
    {32, 32, 5, 5},
    {16, 16, 5, 5},
};

INSTANTIATE_TEST_SUITE_P(
    fp_activation_blocked_tests0,
    activation_random_test,
    ::testing::Combine(::testing::Values(dataTypes[0]),
                       ::testing::Values(types[0]),
                       ::testing::Values(inputShapes[0]),
                       ::testing::ValuesIn(activationFunctions),
                       ::testing::Values(activation_additional_params{}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::any),
                       ::testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(
    bf16_activation_blocked_tests0,
    activation_random_test,
    ::testing::Combine(::testing::Values(dataTypes[2]),
                       ::testing::Values(types[0]),
                       ::testing::Values(inputShapes[0]),
                       ::testing::ValuesIn(activationFunctions),
                       ::testing::Values(activation_additional_params{}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::any),
                       ::testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(
    fp_activation_blocked_tests1,
    activation_random_test,
    ::testing::Combine(::testing::Values(dataTypes[1]),
                       ::testing::Values(types[3]),
                       ::testing::Values(inputShapes[2]),
                       ::testing::ValuesIn(activationFunctions),
                       ::testing::Values(activation_additional_params{}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::any),
                       ::testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(
    fp_activation_blocked_tests2,
    activation_random_test,
    ::testing::Combine(::testing::Values(dataTypes[0]),
                       ::testing::Values(types[2]),
                       ::testing::Values(inputShapes[1]),
                       ::testing::ValuesIn(activationFunctions),
                       ::testing::Values(activation_additional_params{}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::any),
                       ::testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(
    bf16_activation_blocked_tests2,
    activation_random_test,
    ::testing::Combine(::testing::Values(dataTypes[2]),
                       ::testing::Values(types[2]),
                       ::testing::Values(inputShapes[1]),
                       ::testing::ValuesIn(activationFunctions),
                       ::testing::Values(activation_additional_params{}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::any),
                       ::testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(
    fp_activation_blocked_tests3,
    activation_random_test,
    ::testing::Combine(::testing::ValuesIn(dataTypes),
                       ::testing::ValuesIn(types),
                       ::testing::ValuesIn(inputShapes),
                       ::testing::Values(activationFunctions.front()),
                       ::testing::Values(activation_additional_params{}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::any),
                       ::testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(
    fp_activation_blocked_tests4,
    activation_random_test,
    ::testing::Combine(::testing::ValuesIn(dataTypes),
                       ::testing::ValuesIn(types),
                       ::testing::ValuesIn(inputShapes),
                       ::testing::Values(activationFunctions.back()),
                       ::testing::Values(activation_additional_params{}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::any),
                       ::testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(
    export_import,
    activation_random_test,
    ::testing::Combine(::testing::Values(dataTypes[0]),
                       ::testing::Values(types[0]),
                       ::testing::Values(inputShapes[0]),
                       ::testing::Values(activationFunctions.back()),
                       ::testing::Values(activation_additional_params{}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::any),
                       ::testing::Values(true)));

INSTANTIATE_TEST_SUITE_P(
    export_import_bf16,
    activation_random_test,
    ::testing::Combine(::testing::Values(dataTypes[2]),
                       ::testing::Values(types[0]),
                       ::testing::Values(inputShapes[0]),
                       ::testing::Values(activationFunctions.back()),
                       ::testing::Values(activation_additional_params{}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::any),
                       ::testing::Values(true)));

INSTANTIATE_TEST_SUITE_P(
    cpu_impls,
    activation_random_test,
    ::testing::Combine(::testing::Values(data_types::f16),
                       ::testing::Values(format::bfyx),
                       ::testing::Values(tensor{1, 3, 2, 4}),
                       ::testing::ValuesIn({ activation_func::relu, activation_func::abs, activation_func::gelu,
                                             activation_func::round_half_to_even, activation_func::clamp, activation_func::pow,
                                             activation_func::negative, activation_func::swish }),
                       ::testing::Values(activation_additional_params{2.0f, 3.5f}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::cpu),
                       ::testing::Values(true)));

INSTANTIATE_TEST_SUITE_P(
    cpu_impls_bf16,
    activation_random_test,
    ::testing::Combine(::testing::Values(data_types::bf16),
                       ::testing::Values(format::bfyx),
                       ::testing::Values(tensor{1, 3, 2, 4}),
                       ::testing::ValuesIn({ activation_func::relu, activation_func::abs, activation_func::gelu,
                                             activation_func::round_half_to_even, activation_func::clamp, activation_func::pow,
                                             activation_func::negative, activation_func::swish }),
                       ::testing::Values(activation_additional_params{2.0f, 3.5f}),
                       ::testing::Values(padding{}),
                       ::testing::Values(impl_types::cpu),
                       ::testing::Values(true)));

TEST(activation_gpu, has_proper_synchronization) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    auto in_layout = layout({1, 2, 2, 4}, data_types::f32, format::bfyx);
    auto input_mem = engine.allocate_memory(in_layout);
    auto const_mem = engine.allocate_memory({{1, 2, 2, 4}, data_types::f32, format::bfyx});

    auto in_data = rg.generate_random_4d<float>(1, 2, 2, 4, -1, 1);
    auto const_data = rg.generate_random_4d<float>(1, 2, 2, 4, -1, 1);

    set_values(input_mem, flatten_4d(format::bfyx, in_data));
    set_values(const_mem, flatten_4d(format::bfyx, const_data));

    auto create_topology =[&]() {
        topology topology;
        topology.add(input_layout("input1", in_layout));
        topology.add(data("input2", const_mem));
        topology.add(concatenation("concat", { input_info("input1"), input_info("input2") }, 1));
        topology.add(reshape("reshape", input_info("concat"), false, {1, 2, 4, 4}, {1, 2, 4, 4}));
        topology.add(reorder("reorder", input_info("reshape"), in_layout));
        topology.add(activation("activation", input_info("reshape"), activation_func::relu));
        return topology;
    };

    auto topology_ref = create_topology();
    auto topology_test = create_topology();

    auto impl_desc = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::cpu};
    auto impl_forcing_map = ov::intel_gpu::ImplForcingMap{{"activation", impl_desc}};

    auto config_ref = get_test_default_config(engine);
    config_ref.set_property(ov::intel_gpu::queue_type(QueueTypes::in_order));
    config_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto config_test = config_ref;
    config_test.set_property(ov::intel_gpu::force_implementations(impl_forcing_map));

    network net_test(engine, topology_test, config_test);
    net_test.set_input_data("input1", input_mem);
    auto outputs_test = net_test.execute();
    auto res_test = outputs_test.at("activation").get_memory();

    network net_ref(engine, topology_ref, config_ref);
    net_ref.set_input_data("input1", input_mem);
    auto outputs_ref = net_ref.execute();
    auto res_ref = outputs_ref.at("activation").get_memory();

    ASSERT_EQ(res_test->get_layout().get_linear_size(), res_ref->get_layout().get_linear_size());

    cldnn::mem_lock<float, mem_lock_type::read> test_mem(res_test, get_test_stream());
    cldnn::mem_lock<float, mem_lock_type::read> ref_mem(res_ref, get_test_stream());

    for (size_t i = 0; i < res_ref->get_layout().get_linear_size(); ++i) {
        ASSERT_EQ(test_mem[i], ref_mem[i]);
    }
}

// F16 Softplus enablement: the vectorised activation_opt
// kernel (half4) must evaluate Softplus without overflowing float16.
// exp(15) is already past the f16 max (~65504), so the naive log(exp(x) + 1)
// in half precision returns +INF; the fp32 evaluation must yield a finite
// value ~= x for large x.
TEST(activation_f16_fw_gpu, softplus_fsv16_opt_large_input_finite) {
    auto& engine = get_test_engine();

    const size_t b = 2, f = 16, y = 8, x = 8;
    auto in_layout = cldnn::layout(ov::PartialShape{b, f, y, x}, cldnn::data_types::f16, cldnn::format::bfyx);
    auto in_mem = engine.allocate_memory(in_layout);
    set_values<ov::float16>(in_mem, std::vector<ov::float16>(in_layout.get_linear_size(), ov::float16(15.0f)));

    auto topology = cldnn::topology(
        cldnn::input_layout("input", in_layout),
        cldnn::reorder("to_fsv16", input_info("input"), cldnn::format::b_fs_yx_fsv16, cldnn::data_types::f16),
        cldnn::activation("softplus", input_info("to_fsv16"), cldnn::activation_func::softplus));

    auto config = get_test_default_config(engine);
    auto impl_desc = ov::intel_gpu::ImplementationDesc{cldnn::format::b_fs_yx_fsv16, "activation_opt", cldnn::impl_types::ocl};
    ov::intel_gpu::ImplForcingMap forcing_map{{"softplus", impl_desc}};
    config.set_property(ov::intel_gpu::force_implementations(forcing_map));

    cldnn::network net(engine, topology, config);
    net.set_input_data("input", in_mem);
    auto out_mem = net.execute().at("softplus").get_memory();

    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    ASSERT_EQ(out_ptr.size(), in_layout.get_linear_size());
    for (size_t i = 0; i < out_ptr.size(); ++i) {
        float v = static_cast<float>(out_ptr[i]);
        ASSERT_FALSE(std::isinf(v)) << "at i=" << i;
        ASSERT_FALSE(std::isnan(v)) << "at i=" << i;
        // softplus(15) ~= 15.0
        ASSERT_NEAR(v, 15.0f, 0.02f) << "at i=" << i;
    }
}

namespace {

class activation_kernel_opt_for_test : public kernel_selector::ActivationKernelOpt {
public:
    using kernel_selector::ActivationKernelOpt::GetJitConstants;
    using kernel_selector::ActivationKernelOpt::SetDefault;
    using kernel_selector::ActivationKernelOpt::Validate;
};

template <typename T>
void compare_dynamic_activation_outputs(const network_output& opt_out, const network_output& ref_out, float tol) {
    const auto opt_layout = opt_out.get_layout();
    const auto ref_layout = ref_out.get_layout();
    ASSERT_EQ(opt_layout.count(), ref_layout.count());
    ASSERT_EQ(opt_layout.get_shape(), ref_layout.get_shape());
    ASSERT_FALSE(static_cast<bool>(opt_layout.data_padding));
    ASSERT_FALSE(static_cast<bool>(ref_layout.data_padding));

    auto opt_mem = opt_out.get_memory();
    auto ref_mem = ref_out.get_memory();
    ASSERT_GE(opt_mem->count(), opt_layout.count());
    ASSERT_GE(ref_mem->count(), ref_layout.count());

    mem_lock<T, mem_lock_type::read> opt_ptr(opt_mem, get_test_stream());
    mem_lock<T, mem_lock_type::read> ref_ptr(ref_mem, get_test_stream());
    for (size_t i = 0; i < opt_layout.count(); ++i) {
        if constexpr (std::is_integral_v<T>) {
            ASSERT_EQ(opt_ptr[i], ref_ptr[i]) << "at i=" << i;
        } else {
            ASSERT_NEAR(static_cast<float>(opt_ptr[i]), static_cast<float>(ref_ptr[i]), tol) << "at i=" << i;
        }
    }
}

}  // namespace

TEST(activation_opt_dynamic_gpu, validate_dynamic_and_dispatch_lws) {
    namespace ks = kernel_selector;
    activation_kernel_opt_for_test kernel;

    auto make_params = [](const std::vector<size_t>& dims_xyfb,
                          ks::Datatype in_dt,
                          ks::Datatype out_dt,
                          ks::DataLayout layout,
                          ks::ActivationFunction func,
                          bool is_shape_agnostic) {
        ks::activation_params params;
        params.is_shape_agnostic = is_shape_agnostic;
        params.engineInfo.maxWorkGroupSize = 1024;
        params.engineInfo.computeUnitsCount = 256;
        params.engineInfo.supports_intel_subgroups = true;
        params.engineInfo.supports_intel_subgroups_short = true;
        params.engineInfo.supports_intel_subgroups_char = true;
        params.engineInfo.supports_intel_required_subgroup_size = true;
        params.engineInfo.supportedSimdSizes = {16, 32};
        params.inputs = {ks::DataTensor(dims_xyfb, in_dt, layout)};
        params.outputs = {ks::DataTensor(dims_xyfb, out_dt, layout)};
        params.activations.push_back({func, 1.0f, 0.0f});
        return params;
    };

    // Valid dynamic bfyx and bfzyx across supported dtypes.
    for (auto dt : {ks::Datatype::F16, ks::Datatype::BF16, ks::Datatype::F32, ks::Datatype::INT32, ks::Datatype::INT8, ks::Datatype::UINT8}) {
        ASSERT_TRUE(kernel.Validate(make_params({1, 1, 128, 4}, dt, dt, ks::DataLayout::bfyx, ks::ActivationFunction::RELU, true)));
        ASSERT_TRUE(kernel.Validate(make_params({8, 4, 2, 3, 2}, dt, dt, ks::DataLayout::bfzyx, ks::ActivationFunction::RELU, true)));
    }

    // Reject blocked / non-planar layouts on dynamic path.
    ASSERT_FALSE(kernel.Validate(make_params({4, 4, 16, 1}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::b_fs_yx_fsv16, ks::ActivationFunction::SWISH, true)));
    ASSERT_FALSE(kernel.Validate(make_params({4, 4, 16, 1}, ks::Datatype::F32, ks::Datatype::F32, ks::DataLayout::byxf, ks::ActivationFunction::RELU, true)));

    // Reject parameterized activation (slope buffer -> ActivationKernelRef).
    auto prelu_params = make_params({4, 4, 16, 1}, ks::Datatype::F32, ks::Datatype::F32, ks::DataLayout::bfyx, ks::ActivationFunction::RELU_NEGATIVE_SLOPE, true);
    prelu_params.inputActivationParams.push_back(ks::DataTensor(std::vector<size_t>{1, 1, 16, 1}, ks::Datatype::F32, ks::DataLayout::bfyx));
    ASSERT_FALSE(kernel.Validate(prelu_params));

    // Reject ABS on signed integer types.
    ASSERT_FALSE(kernel.Validate(make_params({16, 1, 1, 1}, ks::Datatype::INT8, ks::Datatype::INT8, ks::DataLayout::bfyx, ks::ActivationFunction::ABS, true)));
    ASSERT_FALSE(kernel.Validate(make_params({16, 1, 1, 1}, ks::Datatype::INT32, ks::Datatype::INT32, ks::DataLayout::bfyx, ks::ActivationFunction::ABS, true)));

    // Reject BF16 with fused ops.
    auto bf16_fused = make_params({1, 1, 128, 4}, ks::Datatype::BF16, ks::Datatype::BF16, ks::DataLayout::bfyx, ks::ActivationFunction::SWISH, true);
    ks::fused_operation_desc fused_act;
    fused_act.op_params = std::make_shared<ks::activation_fuse_params>(ks::base_activation_params{ks::ActivationFunction::CLAMP, -1.0f, 1.0f});
    fused_act.op_id = 0;
    fused_act.output_tensors = {ks::DataTensor(std::vector<size_t>{1, 1, 128, 4}, ks::Datatype::BF16, ks::DataLayout::bfyx)};
    bf16_fused.fused_ops.push_back(fused_act);
    ASSERT_FALSE(kernel.Validate(bf16_fused));

    // Preserve exact legacy static path rejection when pitches differ from logical dims.
    auto static_padded = make_params({16, 2, 1, 1}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::RELU, false);
    ks::Tensor::NDims padded_dims = static_padded.inputs[0].GetDims();
    padded_dims[0].pad = {1, 1};
    size_t pitch = 1;
    for (auto& d : padded_dims) {
        d.pitch = pitch;
        pitch *= d.LogicalDimPadded();
    }
    static_padded.inputs[0] = ks::DataTensor(padded_dims, ks::Datatype::F16, ks::DataLayout::bfyx);
    ASSERT_TRUE(static_padded.inputs[0].PitchesDifferFromLogicalDims());
    ASSERT_FALSE(kernel.Validate(static_padded));

    // Verify occupancy-aware SIMD16 subgroup-pinned SetDefault dispatch on wide GPUs.
    {
        // 16k prefill Swish [16384, 8192, 1, 1]: 8 SIMD16 subgroups/WG = 128 WIs.
        auto p = make_params({1, 1, 8192, 16384}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::SWISH, true);
        ASSERT_EQ(p.outputs[0].Batch().v, 16384u);
        ASSERT_EQ(p.outputs[0].Feature().v, 8192u);
        auto d = kernel.SetDefault(p);
        EXPECT_EQ(d.gws, (std::vector<size_t>{1024, 16384, 1}));
        EXPECT_EQ(d.lws, (std::vector<size_t>{128, 1, 1}));
    }
    {
        // 16k prefill Swish [524288, 128, 1, 1]: lws = {16, 8, 1} (128 WIs, 8 SIMD16 subgroups/WG).
        auto p = make_params({1, 1, 128, 524288}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::SWISH, true);
        auto d = kernel.SetDefault(p);
        EXPECT_EQ(d.gws, (std::vector<size_t>{16, 524288, 1}));
        EXPECT_EQ(d.lws, (std::vector<size_t>{16, 8, 1}));
    }
    {
        // 16k prefill SoftPlus [16384, 1, 32, 1]: lws0 = 16 (full SIMD16 subgroup), lws2 = 8.
        auto p = make_params({1, 32, 1, 16384}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::SOFTPLUS, true);
        auto d = kernel.SetDefault(p);
        EXPECT_EQ(d.gws, (std::vector<size_t>{16, 1, 16384}));
        EXPECT_EQ(d.lws, (std::vector<size_t>{16, 1, 8}));
    }
    {
        // 16k real prompt SoftPlus [16394, 1, 32, 1] (16394 = 2 * 8197): lws = {16, 1, 2}.
        auto p = make_params({1, 32, 1, 16394}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::SOFTPLUS, true);
        auto d = kernel.SetDefault(p);
        EXPECT_EQ(d.gws, (std::vector<size_t>{16, 1, 16394}));
        EXPECT_EQ(d.lws, (std::vector<size_t>{16, 1, 2}));
    }
    {
        // 1-token decode Swish [1, 8192, 1, 1]: adaptive_wg = 16 -> 64 WGs for high occupancy.
        auto p = make_params({1, 1, 8192, 1}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::SWISH, true);
        auto d = kernel.SetDefault(p);
        EXPECT_EQ(d.gws, (std::vector<size_t>{1024, 1, 1}));
        EXPECT_EQ(d.lws, (std::vector<size_t>{16, 1, 1}));
    }
    {
        // 1-token decode Swish [32, 128, 1, 1]: adaptive_wg = 16 -> 32 WGs for high occupancy.
        auto p = make_params({1, 1, 128, 32}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::SWISH, true);
        auto d = kernel.SetDefault(p);
        EXPECT_EQ(d.gws, (std::vector<size_t>{16, 32, 1}));
        EXPECT_EQ(d.lws, (std::vector<size_t>{16, 1, 1}));
    }
    {
        // 1-token decode SoftPlus [1, 1, 32, 1]: 1 full SIMD16 subgroup (2 coalesced elems/lane).
        auto p = make_params({1, 32, 1, 1}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::SOFTPLUS, true);
        auto d = kernel.SetDefault(p);
        EXPECT_EQ(d.gws, (std::vector<size_t>{16, 1, 1}));
        EXPECT_EQ(d.lws, (std::vector<size_t>{16, 1, 1}));
    }
    {
        // Non-subgroup fallback (e.g., when subgroups are disabled): exact inner_vecs = 4.
        auto p = make_params({1, 32, 1, 1}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::SOFTPLUS, true);
        p.engineInfo.supports_intel_subgroups = false;
        auto d = kernel.SetDefault(p);
        EXPECT_EQ(d.gws, (std::vector<size_t>{4, 1, 1}));
        EXPECT_EQ(d.lws, (std::vector<size_t>{4, 1, 1}));
    }
    {
        // 0-element dynamic tensor guard.
        auto p = make_params({1, 32, 1, 0}, ks::Datatype::F16, ks::Datatype::F16, ks::DataLayout::bfyx, ks::ActivationFunction::SWISH, true);
        auto d = kernel.SetDefault(p);
        EXPECT_EQ(d.gws, (std::vector<size_t>{1, 1, 1}));
        EXPECT_EQ(d.lws, (std::vector<size_t>{1, 1, 1}));
    }
}

TEST(activation_opt_dynamic_gpu, qwen35_llm_shapes_swish_softplus_f16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP();
    }

    struct LlmActCase {
        ov::PartialShape dyn_shape;
        std::vector<ov::Shape> runtime_shapes;
        activation_func func;
        activation_additional_params params;
        float scale;
    };

    const std::vector<LlmActCase> cases = {
        // qwen3.5-9b linear_attn/aten::silu/Swish: [?, 8192, 1] -> FEATURE stride-1 axis (decode + prefill)
        {{ov::Dimension::dynamic(), 8192, 1}, {{1, 8192, 1}, {17, 8192, 1}}, activation_func::swish, {1.0f, 0.0f}, 0.125f},
        // qwen3.5-9b linear_attn.norm/aten::silu/Swish: [?, 128] -> FEATURE stride-1 axis (decode + prefill)
        {{ov::Dimension::dynamic(), 128}, {{32, 128}, {544, 128}}, activation_func::swish, {1.0f, 0.0f}, 0.25f},
        // qwen3.5-9b linear_attn/aten::softplus/SoftPlus: [?, 1, 32] -> Y stride-1 axis (including large x >= 15)
        {{ov::Dimension::dynamic(), 1, 32}, {{1, 1, 32}, {19, 1, 32}}, activation_func::softplus, {0.0f, 0.0f}, 1.0f},
        // Non-128-divisible inner tails (32, 37, 96, 131) across single and multi-row batches (also unaligned row base at 131*2B)
        {{ov::Dimension::dynamic(), 1, ov::Dimension::dynamic()},
         {{1, 1, 32}, {3, 1, 37}, {3, 1, 96}, {1, 1, 131}, {3, 1, 131}},
         activation_func::swish,
         {1.0f, 0.0f},
         0.25f},
    };

    for (const auto& tc : cases) {
        const layout dyn_layout{tc.dyn_shape, data_types::f16, format::bfyx};

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in", dyn_layout));
            topo.add(activation("act", input_info("in"), tc.func, tc.params));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        const auto act_inst = opt_net.get_primitive("act");
        ASSERT_NE(act_inst->get_impl(), nullptr);
        ASSERT_TRUE(act_inst->get_impl()->is_dynamic());
        ASSERT_EQ(act_inst->get_impl()->get_kernel_name(), "activation_opt");

        for (const auto& shape : tc.runtime_shapes) {
            const layout mem_layout{ov::PartialShape(shape), data_types::f16, format::bfyx};
            auto in_mem = engine.allocate_memory(mem_layout);
            VF<ov::float16> in_data(mem_layout.count());
            for (size_t i = 0; i < in_data.size(); ++i) {
                in_data[i] = ov::float16((static_cast<int>(i % 35) - 16) * tc.scale);
            }
            set_values(in_mem, in_data);

            opt_net.set_input_data("in", in_mem);
            auto opt_outs = opt_net.execute();

            ref_net.set_input_data("in", in_mem);
            auto ref_outs = ref_net.execute();

            compare_dynamic_activation_outputs<ov::float16>(opt_outs.at("act"), ref_outs.at("act"), 1e-2f);
        }
    }
}

TEST(activation_opt_dynamic_gpu, rotary_sin_cos_and_gelu_logistic_f32_and_tails) {
    auto& engine = get_test_engine();

    const std::vector<std::pair<activation_func, activation_additional_params>> funcs = {
        {activation_func::sin, {0.0f, 0.0f}},
        {activation_func::cos, {0.0f, 0.0f}},
        {activation_func::gelu, {0.0f, 0.0f}},
        {activation_func::logistic, {0.0f, 0.0f}},
        {activation_func::swish, {1.0f, 0.0f}},
    };

    const layout dyn_4d{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx};

    // Exercises all 4 runtime axes (X, Y, F, B) with full float4 vectors and scalar inner tails.
    const std::vector<ov::Shape> runtime_shapes = {
        {1, 1, 64, 1},   // Y axis, aligned (qwen3.5 rotary_emb)
        {5, 1, 96, 1},   // Y axis, aligned (phi-4-mini rotary_emb)
        {2, 3, 4, 19},   // X axis, non-multiple-of-4 tail (3)
        {2, 3, 13, 1},   // Y axis, non-multiple-of-4 tail (1)
        {3, 15, 1, 1},   // F axis, non-multiple-of-4 tail (3)
        {11, 1, 1, 1},   // B axis, non-multiple-of-4 tail (3)
        {1, 1, 1, 1},    // scalar edge case
    };

    for (const auto& [func, act_params] : funcs) {
        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in", dyn_4d));
            topo.add(activation("act", input_info("in"), func, act_params));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        const auto act_inst = opt_net.get_primitive("act");
        ASSERT_NE(act_inst->get_impl(), nullptr);
        ASSERT_TRUE(act_inst->get_impl()->is_dynamic());
        ASSERT_EQ(act_inst->get_impl()->get_kernel_name(), "activation_opt");

        for (const auto& shape : runtime_shapes) {
            const layout mem_layout{ov::PartialShape(shape), data_types::f32, format::bfyx};
            auto in_mem = engine.allocate_memory(mem_layout);
            VF<float> in_data(mem_layout.count());
            for (size_t i = 0; i < in_data.size(); ++i) {
                in_data[i] = (static_cast<int>(i % 29) - 14) * 0.25f;
            }
            set_values(in_mem, in_data);

            opt_net.set_input_data("in", in_mem);
            auto opt_outs = opt_net.execute();

            ref_net.set_input_data("in", in_mem);
            auto ref_outs = ref_net.execute();

            compare_dynamic_activation_outputs<float>(opt_outs.at("act"), ref_outs.at("act"), 1e-5f);
        }
    }
}

TEST(activation_opt_dynamic_gpu, dynamic_5d_bfzyx_all_axes_and_tails_f16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP();
    }

    const layout dyn_5d{ov::PartialShape::dynamic(5), data_types::f16, format::bfzyx};

    auto make_topo = [&]() {
        topology topo;
        topo.add(input_layout("in", dyn_5d));
        topo.add(activation("act5d", input_info("in"), activation_func::swish, {1.0f, 0.0f}));
        return topo;
    };

    ExecutionConfig opt_cfg = get_test_default_config(engine);
    opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network opt_net(engine, make_topo(), opt_cfg);

    ExecutionConfig ref_cfg = opt_cfg;
    ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"act5d", {format::bfzyx, "activation_ref", impl_types::ocl}},
    }));
    network ref_net(engine, make_topo(), ref_cfg);

    const auto act_inst = opt_net.get_primitive("act5d");
    ASSERT_NE(act_inst->get_impl(), nullptr);
    ASSERT_TRUE(act_inst->get_impl()->is_dynamic());
    ASSERT_EQ(act_inst->get_impl()->get_kernel_name(), "activation_opt");

    // Exercises all 5 runtime axes in bfzyx: X, Y, Z, F, B (both aligned and tail sizes, including ShapePredictor preallocation).
    const std::vector<ov::Shape> shapes = {
        {2, 2, 2, 3, 19},  // X axis with tail (3)
        {2, 3, 2, 13, 1},  // Y axis with tail (5)
        {2, 3, 11, 1, 1},  // Z axis with tail (3)
        {1, 2, 24, 1, 1},  // Z axis aligned
        {3, 17, 1, 1, 1},  // F axis with tail (1)
        {19, 1, 1, 1, 1},  // B axis with tail (3)
        {2, 3, 2, 4, 16},  // X axis aligned (triggers ShapePredictor preallocation > 768)
        {2, 3, 2, 5, 16},  // X axis aligned (reuses preallocated buffer)
    };

    for (const auto& shape : shapes) {
        const layout mem_layout{ov::PartialShape(shape), data_types::f16, format::bfzyx};
        auto in_mem = engine.allocate_memory(mem_layout);
        VF<ov::float16> in_data(mem_layout.count());
        for (size_t i = 0; i < in_data.size(); ++i) {
            in_data[i] = ov::float16((static_cast<int>(i % 25) - 12) * 0.125f);
        }
        set_values(in_mem, in_data);

        opt_net.set_input_data("in", in_mem);
        auto opt_outs = opt_net.execute();

        ref_net.set_input_data("in", in_mem);
        auto ref_outs = ref_net.execute();

        compare_dynamic_activation_outputs<ov::float16>(opt_outs.at("act5d"), ref_outs.at("act5d"), 1e-3f);
    }
}

TEST(activation_opt_dynamic_gpu, dynamic_padding_input_and_output_f16_and_f32) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP();
    }

    // 1) Dynamic input padding via VariadicSplit with odd split offsets (unaligned input offset + inner tail).
    {
        const layout dyn_in{ov::PartialShape{ov::Dimension::dynamic(), 1, 32}, data_types::f16, format::bfyx};
        auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
        auto splits_mem = engine.allocate_memory({{2}, data_types::i64, format::bfyx});
        set_values<int64_t>(axis_mem, {2});
        set_values<int64_t>(splits_mem, {13, 19});

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in", dyn_in));
            topo.add(data("split_axis", axis_mem));
            topo.add(data("splits", splits_mem));
            const auto op_mode = crop_ngraph_op_mode::variadic_split;
            topo.add(crop("split.0", {input_info("in"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 0, 2));
            topo.add(crop("split.1", {input_info("in"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 1, 2));
            topo.add(activation("act_0", input_info("split.0"), activation_func::swish, {1.0f, 0.0f}));
            topo.add(activation("act_1", input_info("split.1"), activation_func::softplus));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
        opt_cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"act_0", "act_1"}));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act_0", {format::bfyx, "activation_ref", impl_types::ocl}},
            {"act_1", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        ASSERT_EQ(opt_net.get_primitive("act_0")->get_impl()->get_kernel_name(), "activation_opt");
        ASSERT_EQ(opt_net.get_primitive("act_1")->get_impl()->get_kernel_name(), "activation_opt");

        for (size_t seq_len : {size_t{1}, size_t{9}}) {
            const layout mem_layout{ov::PartialShape{static_cast<int64_t>(seq_len), 1, 32}, data_types::f16, format::bfyx};
            auto in_mem = engine.allocate_memory(mem_layout);
            VF<ov::float16> in_data(mem_layout.count());
            for (size_t i = 0; i < in_data.size(); ++i) {
                in_data[i] = ov::float16((static_cast<int>(i % 27) - 13) * 0.25f);
            }
            set_values(in_mem, in_data);

            opt_net.set_input_data("in", in_mem);
            auto opt_outs = opt_net.execute();

            ref_net.set_input_data("in", in_mem);
            auto ref_outs = ref_net.execute();

            compare_dynamic_activation_outputs<ov::float16>(opt_outs.at("act_0"), ref_outs.at("act_0"), 1e-3f);
            compare_dynamic_activation_outputs<ov::float16>(opt_outs.at("act_1"), ref_outs.at("act_1"), 1e-2f);
        }
    }

    // 2) Dynamic input padding via VariadicSplit with odd split offsets (offset = 1, 3, 7 elements on F16)
    //    and split.3 = 393 (>= 3 * 128) to exercise unaligned full-block SoA fallback + aligned BLOCK_WRITE8 + partial tail.
    {
        const layout dyn_in{ov::PartialShape{ov::Dimension::dynamic(), 1, 400}, data_types::f16, format::bfyx};
        auto axis_mem = engine.allocate_memory({{}, data_types::i64, format::bfyx});
        auto splits_mem = engine.allocate_memory({{4}, data_types::i64, format::bfyx});
        set_values<int64_t>(axis_mem, {2});
        set_values<int64_t>(splits_mem, {1, 2, 4, 393});

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in", dyn_in));
            topo.add(data("split_axis", axis_mem));
            topo.add(data("splits", splits_mem));
            const auto op_mode = crop_ngraph_op_mode::variadic_split;
            topo.add(crop("split.0", {input_info("in"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 0, 2));
            topo.add(crop("split.1", {input_info("in"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 1, 2));
            topo.add(crop("split.2", {input_info("in"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 2, 2));
            topo.add(crop("split.3", {input_info("in"), input_info("split_axis"), input_info("splits")}, tensor(1), tensor(0), op_mode, 3, 2));
            topo.add(activation("act_0", input_info("split.0"), activation_func::swish, {1.0f, 0.0f}));
            topo.add(activation("act_1", input_info("split.1"), activation_func::swish, {1.0f, 0.0f}));
            topo.add(activation("act_2", input_info("split.2"), activation_func::softplus));
            topo.add(activation("act_3", input_info("split.3"), activation_func::swish, {1.0f, 0.0f}));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
        opt_cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"act_0", "act_1", "act_2", "act_3"}));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act_0", {format::bfyx, "activation_ref", impl_types::ocl}},
            {"act_1", {format::bfyx, "activation_ref", impl_types::ocl}},
            {"act_2", {format::bfyx, "activation_ref", impl_types::ocl}},
            {"act_3", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        ASSERT_EQ(opt_net.get_primitive("act_1")->get_impl()->get_kernel_name(), "activation_opt");
        ASSERT_EQ(opt_net.get_primitive("act_2")->get_impl()->get_kernel_name(), "activation_opt");
        ASSERT_EQ(opt_net.get_primitive("act_3")->get_impl()->get_kernel_name(), "activation_opt");

        for (size_t seq_len : {size_t{1}, size_t{5}}) {
            const layout mem_layout{ov::PartialShape{static_cast<int64_t>(seq_len), 1, 400}, data_types::f16, format::bfyx};
            auto in_mem = engine.allocate_memory(mem_layout);
            VF<ov::float16> in_data(mem_layout.count());
            for (size_t i = 0; i < in_data.size(); ++i) {
                in_data[i] = ov::float16((static_cast<int>(i % 29) - 14) * 0.25f);
            }
            set_values(in_mem, in_data);

            opt_net.set_input_data("in", in_mem);
            auto opt_outs = opt_net.execute();

            ref_net.set_input_data("in", in_mem);
            auto ref_outs = ref_net.execute();

            compare_dynamic_activation_outputs<ov::float16>(opt_outs.at("act_0"), ref_outs.at("act_0"), 1e-3f);
            compare_dynamic_activation_outputs<ov::float16>(opt_outs.at("act_1"), ref_outs.at("act_1"), 1e-3f);
            compare_dynamic_activation_outputs<ov::float16>(opt_outs.at("act_2"), ref_outs.at("act_2"), 1e-2f);
            compare_dynamic_activation_outputs<ov::float16>(opt_outs.at("act_3"), ref_outs.at("act_3"), 1e-3f);
        }
    }

    // 3) Dynamic output padding via Concatenation buffer fusing (mirrors sd-3.5-large-turbo time_proj sin/cos [?, 128]).
    {
        const layout dyn_in{ov::PartialShape{ov::Dimension::dynamic(), 128}, data_types::f32, format::bfyx};

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in", dyn_in));
            topo.add(activation("act_sin", input_info("in"), activation_func::sin));
            topo.add(activation("act_cos", input_info("in"), activation_func::cos));
            topo.add(concatenation("concat", {input_info("act_sin"), input_info("act_cos")}, 1));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act_sin", {format::bfyx, "activation_ref", impl_types::ocl}},
            {"act_cos", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        ASSERT_EQ(opt_net.get_primitive("act_sin")->get_impl()->get_kernel_name(), "activation_opt");
        ASSERT_EQ(opt_net.get_primitive("act_cos")->get_impl()->get_kernel_name(), "activation_opt");

        for (size_t batch_size : {size_t{1}, size_t{7}}) {
            const layout mem_layout{ov::PartialShape{static_cast<int64_t>(batch_size), 128}, data_types::f32, format::bfyx};
            auto in_mem = engine.allocate_memory(mem_layout);
            VF<float> in_data(mem_layout.count());
            for (size_t i = 0; i < in_data.size(); ++i) {
                in_data[i] = (static_cast<int>(i % 31) - 15) * 0.2f;
            }
            set_values(in_mem, in_data);

            opt_net.set_input_data("in", in_mem);
            auto opt_outs = opt_net.execute();

            ref_net.set_input_data("in", in_mem);
            auto ref_outs = ref_net.execute();

            compare_dynamic_activation_outputs<float>(opt_outs.at("concat"), ref_outs.at("concat"), 1e-5f);
        }
    }

    // 4) Unaligned dynamic output offset via Concatenation buffer fusing ([?, 3] + [?, 135] on F16):
    //    exercises aligned DT_INPUT_BLOCK_READ8 + unaligned full-block SoA output store + partial tail.
    {
        const layout dyn_in0{ov::PartialShape{ov::Dimension::dynamic(), 3}, data_types::f16, format::bfyx};
        const layout dyn_in1{ov::PartialShape{ov::Dimension::dynamic(), 135}, data_types::f16, format::bfyx};

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in0", dyn_in0));
            topo.add(input_layout("in1", dyn_in1));
            topo.add(activation("act0", input_info("in0"), activation_func::swish, {1.0f, 0.0f}));
            topo.add(activation("act1", input_info("in1"), activation_func::swish, {1.0f, 0.0f}));
            topo.add(concatenation("concat_f16", {input_info("act0"), input_info("act1")}, 1));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act0", {format::bfyx, "activation_ref", impl_types::ocl}},
            {"act1", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        ASSERT_EQ(opt_net.get_primitive("act0")->get_impl()->get_kernel_name(), "activation_opt");
        ASSERT_EQ(opt_net.get_primitive("act1")->get_impl()->get_kernel_name(), "activation_opt");

        for (size_t batch_size : {size_t{1}, size_t{4}}) {
            const layout l0{ov::PartialShape{static_cast<int64_t>(batch_size), 3}, data_types::f16, format::bfyx};
            const layout l1{ov::PartialShape{static_cast<int64_t>(batch_size), 135}, data_types::f16, format::bfyx};
            auto m0 = engine.allocate_memory(l0);
            auto m1 = engine.allocate_memory(l1);
            VF<ov::float16> d0(l0.count()), d1(l1.count());
            for (size_t i = 0; i < d0.size(); ++i) {
                d0[i] = ov::float16((static_cast<int>(i % 19) - 9) * 0.25f);
            }
            for (size_t i = 0; i < d1.size(); ++i) {
                d1[i] = ov::float16((static_cast<int>(i % 23) - 11) * 0.25f);
            }
            set_values(m0, d0);
            set_values(m1, d1);

            opt_net.set_input_data("in0", m0);
            opt_net.set_input_data("in1", m1);
            auto opt_outs = opt_net.execute();

            ref_net.set_input_data("in0", m0);
            ref_net.set_input_data("in1", m1);
            auto ref_outs = ref_net.execute();

            compare_dynamic_activation_outputs<ov::float16>(opt_outs.at("concat_f16"), ref_outs.at("concat_f16"), 1e-3f);
        }
    }
}

TEST(activation_opt_dynamic_gpu, fused_post_ops_activation_and_quantize_dynamic) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP();
    }

    // 1) Fused tensor-free ACTIVATION (Swish + Clamp) on dynamic F16 with full vectors and scalar tail.
    {
        const layout dyn_layout{ov::PartialShape::dynamic(4), data_types::f16, format::bfyx};

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in", dyn_layout));
            topo.add(activation("act1", input_info("in"), activation_func::swish, {1.0f, 0.0f}));
            topo.add(activation("act2", input_info("act1"), activation_func::clamp, {-0.5f, 1.5f}));
            topo.add(reorder("out", input_info("act2"), format::bfyx, data_types::f32));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act1", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        const auto act_inst = opt_net.get_primitive("act1");
        ASSERT_NE(act_inst->get_impl(), nullptr);
        ASSERT_TRUE(act_inst->get_impl()->is_dynamic());
        ASSERT_EQ(act_inst->get_impl()->get_kernel_name(), "activation_opt");
        ASSERT_GE(act_inst->get_node().get_fused_primitives().size(), size_t{1});

        for (const ov::Shape& shape : {ov::Shape{2, 16, 1, 1}, ov::Shape{2, 3, 1, 19}, ov::Shape{1, 1, 13, 1}}) {
            const layout mem_layout{ov::PartialShape(shape), data_types::f16, format::bfyx};
            auto in_mem = engine.allocate_memory(mem_layout);
            VF<ov::float16> in_data(mem_layout.count());
            for (size_t i = 0; i < in_data.size(); ++i) {
                in_data[i] = ov::float16((static_cast<int>(i % 23) - 11) * 0.25f);
            }
            set_values(in_mem, in_data);

            opt_net.set_input_data("in", in_mem);
            auto opt_outs = opt_net.execute();

            ref_net.set_input_data("in", in_mem);
            auto ref_outs = ref_net.execute();

            compare_dynamic_activation_outputs<float>(opt_outs.at("out"), ref_outs.at("out"), 1e-3f);
        }
    }

    // 2) Fused per-channel QUANTIZE (F32 -> U8) with fused tensor alignment and broadcast checks.
    {
        const size_t channels = 16;
        const layout dyn_layout{ov::PartialShape{ov::Dimension::dynamic(), static_cast<int64_t>(channels), ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                                data_types::f32,
                                format::bfyx};
        const layout q_param_layout{ov::PartialShape{1, static_cast<int64_t>(channels), 1, 1}, data_types::f32, format::bfyx};
        auto in_lo = engine.allocate_memory(q_param_layout);
        auto in_hi = engine.allocate_memory(q_param_layout);
        auto out_lo = engine.allocate_memory({ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::bfyx});
        auto out_hi = engine.allocate_memory({ov::PartialShape{1, 1, 1, 1}, data_types::f32, format::bfyx});

        VF<float> lo_vals(channels), hi_vals(channels);
        for (size_t c = 0; c < channels; ++c) {
            lo_vals[c] = -2.0f - static_cast<float>(c) * 0.1f;
            hi_vals[c] = 2.0f + static_cast<float>(c) * 0.1f;
        }
        set_values(in_lo, lo_vals);
        set_values(in_hi, hi_vals);
        set_values(out_lo, {0.0f});
        set_values(out_hi, {255.0f});

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in", dyn_layout));
            topo.add(data("in_lo", in_lo));
            topo.add(data("in_hi", in_hi));
            topo.add(data("out_lo", out_lo));
            topo.add(data("out_hi", out_hi));
            topo.add(activation("act_q", input_info("in"), activation_func::swish, {1.0f, 0.0f}));
            topo.add(quantize("quant",
                              input_info("act_q"),
                              input_info("in_lo"),
                              input_info("in_hi"),
                              input_info("out_lo"),
                              input_info("out_hi"),
                              256,
                              data_types::u8));
            topo.add(reorder("out", input_info("quant"), format::bfyx, data_types::f32));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act_q", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        const auto act_inst = opt_net.get_primitive("act_q");
        ASSERT_NE(act_inst->get_impl(), nullptr);
        ASSERT_TRUE(act_inst->get_impl()->is_dynamic());
        ASSERT_EQ(act_inst->get_impl()->get_kernel_name(), "activation_opt");
        ASSERT_GE(act_inst->get_node().get_fused_primitives().size(), size_t{1});

        for (const ov::Shape& shape : {ov::Shape{2, channels, 1, 1}, ov::Shape{1, channels, 3, 10}, ov::Shape{2, channels, 5, 1}}) {
            const layout mem_layout{ov::PartialShape(shape), data_types::f32, format::bfyx};
            auto in_mem = engine.allocate_memory(mem_layout);
            VF<float> in_data(mem_layout.count());
            for (size_t i = 0; i < in_data.size(); ++i) {
                in_data[i] = (static_cast<int>(i % 25) - 12) * 0.25f;
            }
            set_values(in_mem, in_data);

            opt_net.set_input_data("in", in_mem);
            auto opt_outs = opt_net.execute();

            ref_net.set_input_data("in", in_mem);
            auto ref_outs = ref_net.execute();

            compare_dynamic_activation_outputs<float>(opt_outs.at("out"), ref_outs.at("out"), 1.0f);
        }
    }
}

TEST(activation_opt_dynamic_gpu, dynamic_bf16_and_model_caching) {
    auto& engine = get_test_engine();
    const layout dyn_layout{ov::PartialShape::dynamic(4), data_types::bf16, format::bfyx};

    topology topo;
    topo.add(input_layout("in", dyn_layout));
    topo.add(activation("act_cached", input_info("in"), activation_func::swish, {1.0f, 0.0f}));

    ExecutionConfig opt_cfg = get_test_default_config(engine);
    opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    opt_cfg.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"act_cached"}));

    auto opt_net = get_network(engine, topo, opt_cfg, get_test_stream_ptr(), true /* is_caching_test */);

    ExecutionConfig ref_cfg = opt_cfg;
    ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"act_cached", {format::bfyx, "activation_ref", impl_types::ocl}},
    }));
    network ref_net(engine, topo, ref_cfg);

    const auto act_inst = opt_net->get_primitive("act_cached");
    ASSERT_NE(act_inst->get_impl(), nullptr);
    ASSERT_TRUE(act_inst->get_impl()->is_dynamic());
    ASSERT_EQ(act_inst->get_impl()->get_kernel_name(), "activation_opt");

    const std::vector<ov::Shape> shapes = {
        {1, 8192, 1, 1}, // F axis aligned (BLOCK_READ8 / BLOCK_WRITE8 decode)
        {32, 128, 1, 1}, // F axis aligned (BLOCK_READ8 / BLOCK_WRITE8 decode)
        {3, 131, 1, 1},  // F axis non-128-divisible tail + unaligned row 1/2
        {1, 1, 64, 1},   // Y axis
        {4, 24, 1, 1},   // F axis
        {3, 2, 4, 21},   // X axis with tail
    };

    for (const auto& shape : shapes) {
        const layout mem_layout{ov::PartialShape(shape), data_types::bf16, format::bfyx};
        auto in_mem = engine.allocate_memory(mem_layout);
        VF<ov::bfloat16> in_data(mem_layout.count());
        for (size_t i = 0; i < in_data.size(); ++i) {
            in_data[i] = ov::bfloat16((static_cast<int>(i % 21) - 10) * 0.25f);
        }
        set_values(in_mem, in_data);

        opt_net->set_input_data("in", in_mem);
        auto opt_outs = opt_net->execute();

        ref_net.set_input_data("in", in_mem);
        auto ref_outs = ref_net.execute();

        compare_dynamic_activation_outputs<ov::bfloat16>(opt_outs.at("act_cached"), ref_outs.at("act_cached"), 1e-2f);
    }
}

namespace {

template <typename T>
void run_dynamic_aligned_block_io_dtype_test(data_types dt,
                                             activation_func func,
                                             activation_additional_params params,
                                             float tol) {
    auto& engine = get_test_engine();
    if (dt == data_types::f16 && !engine.get_device_info().supports_fp16) {
        return;
    }

    for (int64_t feat : {int64_t{128}, int64_t{8192}}) {
        const layout dyn_layout{ov::PartialShape{ov::Dimension::dynamic(), feat, 1, 1}, dt, format::bfyx};

        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("in", dyn_layout));
            topo.add(activation("act", input_info("in"), func, params));
            return topo;
        };

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        network opt_net(engine, make_topo(), opt_cfg);

        ExecutionConfig ref_cfg = opt_cfg;
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, make_topo(), ref_cfg);

        const auto act_inst = opt_net.get_primitive("act");
        ASSERT_NE(act_inst->get_impl(), nullptr);
        ASSERT_TRUE(act_inst->get_impl()->is_dynamic());
        ASSERT_EQ(act_inst->get_impl()->get_kernel_name(), "activation_opt");

        const std::vector<int64_t> batches = (feat == 8192) ? std::vector<int64_t>{1, 3} : std::vector<int64_t>{1, 32, 65};
        for (int64_t b : batches) {
            const layout mem_layout{ov::PartialShape{b, feat, 1, 1}, dt, format::bfyx};
            auto in_mem = engine.allocate_memory(mem_layout);
            std::vector<T> in_data(mem_layout.count());
            for (size_t i = 0; i < in_data.size(); ++i) {
                if constexpr (std::is_same_v<T, uint8_t>) {
                    in_data[i] = static_cast<uint8_t>((i * 7 + 13) % 251);
                } else if constexpr (std::is_integral_v<T>) {
                    in_data[i] = static_cast<T>(static_cast<int>(i % 199) - 99);
                } else {
                    in_data[i] = T((static_cast<int>(i % 33) - 16) * 0.25f);
                }
            }
            set_values(in_mem, in_data);

            opt_net.set_input_data("in", in_mem);
            auto opt_outs = opt_net.execute();

            ref_net.set_input_data("in", in_mem);
            auto ref_outs = ref_net.execute();

            compare_dynamic_activation_outputs<T>(opt_outs.at("act"), ref_outs.at("act"), tol);
        }
    }
}

}  // namespace

TEST(activation_opt_dynamic_gpu, aligned_block_io_all_dtypes_and_decode_shapes) {
    run_dynamic_aligned_block_io_dtype_test<ov::float16>(data_types::f16, activation_func::swish, {1.0f, 0.0f}, 1e-2f);
    run_dynamic_aligned_block_io_dtype_test<ov::bfloat16>(data_types::bf16, activation_func::swish, {1.0f, 0.0f}, 1e-2f);
    run_dynamic_aligned_block_io_dtype_test<float>(data_types::f32, activation_func::swish, {1.0f, 0.0f}, 1e-5f);
    run_dynamic_aligned_block_io_dtype_test<int32_t>(data_types::i32, activation_func::clamp, {-40.0f, 45.0f}, 0.0f);
    run_dynamic_aligned_block_io_dtype_test<int8_t>(data_types::i8, activation_func::clamp, {-40.0f, 45.0f}, 0.0f);
    run_dynamic_aligned_block_io_dtype_test<uint8_t>(data_types::u8, activation_func::clamp, {15.0f, 210.0f}, 0.0f);
}
