// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/concatenation.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/permute.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/reshape.hpp>
#include <intel_gpu/primitives/select.hpp>
#include <intel_gpu/primitives/softmax.hpp>
#include <limits>
#include <type_traits>

#include "activation_inst.h"
#include "graph/impls/ocl/primitive_base.hpp"
#include "impls/ocl/kernel_selector_helper.h"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/op/swoosh.hpp"
#include "kernel_selector/kernels/activation/activation_kernel_base.h"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "random_generator.hpp"
#include "softmax_inst.h"
#include "test_utils.h"
#include "transformations/rt_info/disable_precision_conversion.hpp"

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
        float res = static_cast<float>(std::log1p(std::exp(static_cast<double>(input_ptr[i]))));
        ASSERT_FLOAT_EQ(res, output_ptr[i]);
    }
}

TEST(activation_fw_gpu, softplus_negative_tail) {
    auto& engine = get_test_engine();
    RecordProperty("device", engine.get_device_info().dev_name);

    const std::vector<float> input_values = {-20.0f, -17.0f, -15.0f, -12.0f, -10.0f, -9.0f, -8.0f, -7.0f, -5.0f};
    const auto run = [&](data_types data_type, const auto& typed_inputs) {
        using ValueType = typename std::decay_t<decltype(typed_inputs)>::value_type;
        const tensor input_shape{1, 1, static_cast<tensor::value_type>(input_values.size()), 1};
        auto input = engine.allocate_memory({data_type, format::bfyx, input_shape});
        set_values(input, typed_inputs);

        topology topology(input_layout("input", input->get_layout()),
                          activation("softplus", input_info("input"), activation_func::softplus));
        network network(engine, topology, get_test_default_config(engine));
        network.set_input_data("input", input);
        auto output = network.execute().at("softplus").get_memory();
        mem_lock<ValueType, mem_lock_type::read> output_ptr(output, get_test_stream());
        ASSERT_EQ(output_ptr.size(), input_values.size());

        for (size_t i = 0; i < input_values.size(); ++i) {
            const auto x = input_values[i];
            SCOPED_TRACE(::testing::Message() << ov::element::Type(data_type).get_type_name() << " input " << x);
            const auto reference = std::log1p(std::exp(static_cast<double>(x)));
            const auto expected = static_cast<float>(static_cast<ValueType>(reference));
            const auto actual = static_cast<float>(output_ptr[i]);
            if constexpr (std::is_same_v<ValueType, ov::float16>) {
                EXPECT_EQ(actual, expected);
            } else {
                EXPECT_NEAR(actual, expected, expected * 1e-6f);
            }
        }
    };

    run(data_types::f16, std::vector<ov::float16>(input_values.begin(), input_values.end()));
    run(data_types::f32, input_values);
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

TEST(activation_f16_fw_gpu, dynamic_activation_opt_swish_gelu) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_fp16) {
        GTEST_SKIP() << "float16 is not supported on this device.";
    }
    tests::random_generator rg(GET_SUITE_NAME);

    const layout dyn_in{ov::PartialShape{-1, 1, 4096}, data_types::f16, format::bfyx};
    const std::vector<std::pair<activation_func, activation_additional_params>> funcs = {
        {activation_func::swish, {1.0f, 0.0f}},
        {activation_func::gelu, {0.0f, 0.0f}},
    };

    for (const auto& [func, act_params] : funcs) {
        topology topo(input_layout("input", dyn_in), activation("act", input_info("input"), func, act_params));

        ExecutionConfig ref_cfg = get_test_default_config(engine);
        ref_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        ref_cfg.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"act", {format::bfyx, "activation_ref", impl_types::ocl}},
        }));
        network ref_net(engine, topo, ref_cfg);

        ExecutionConfig opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        auto opt_net = get_network(engine, topo, opt_cfg, get_test_stream_ptr(), true);

        const auto* opt_impl = opt_net->get_primitive("act")->get_impl();
        ASSERT_NE(opt_impl, nullptr);
        ASSERT_TRUE(opt_impl->is_dynamic());
        ASSERT_EQ(opt_impl->get_kernel_name(), "activation_opt");

        for (int64_t b : {1, 3}) {
            const layout mem_l{ov::PartialShape{b, 1, 4096}, data_types::f16, format::bfyx};
            auto mem_in = engine.allocate_memory(mem_l);
            set_values(mem_in, rg.generate_random_1d<ov::float16>(mem_l.get_linear_size(), -3, 3, 4));

            ref_net.set_input_data("input", mem_in);
            auto ref_out = ref_net.execute().at("act").get_memory();

            opt_net->set_input_data("input", mem_in);
            auto opt_out = opt_net->execute().at("act").get_memory();

            cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_ptr(ref_out, get_test_stream());
            cldnn::mem_lock<ov::float16, mem_lock_type::read> opt_ptr(opt_out, get_test_stream());
            ASSERT_EQ(opt_ptr.size(), ref_ptr.size());
            for (size_t i = 0; i < opt_ptr.size(); ++i) {
                ASSERT_NEAR(static_cast<float>(opt_ptr[i]), static_cast<float>(ref_ptr[i]), 2e-3f) << "b=" << b << " i=" << i;
            }
        }
    }
}

TEST(activation_f32_fw_gpu, dynamic_activation_opt_fallbacks) {
    auto& engine = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    // Unaligned static dim (4095 % 4 != 0) must fall back to activation_ref
    {
        topology topo(input_layout("input", layout{ov::PartialShape{-1, 1, 4095}, data_types::f32, format::bfyx}),
                      activation("act", input_info("input"), activation_func::swish, {1.0f, 0.0f}));
        network net(engine, topo, cfg);
        ASSERT_EQ(net.get_primitive("act")->get_impl()->get_kernel_name(), "activation_ref");
    }

    // Fully dynamic [-1, -1, -1, -1] must fall back to activation_ref
    {
        topology topo(input_layout("input", layout{ov::PartialShape::dynamic(4), data_types::f32, format::bfyx}),
                      activation("act", input_info("input"), activation_func::gelu));
        network net(engine, topo, cfg);
        ASSERT_EQ(net.get_primitive("act")->get_impl()->get_kernel_name(), "activation_ref");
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

// Pairs the input shape with the data type: every data type runs on every format and every shape runs on every format,
// but the full (data type x shape) cross product is not needed for an element-wise kernel.
static std::vector<activation_random_test_params> make_paired_activation_params(activation_func func, size_t shape_offset) {
    std::vector<activation_random_test_params> res;
    for (size_t d = 0; d < dataTypes.size(); ++d) {
        for (auto fmt : types) {
            res.push_back({dataTypes[d], fmt, inputShapes[(d + shape_offset) % inputShapes.size()], func,
                           activation_additional_params{}, padding{}, impl_types::any, false});
        }
    }
    return res;
}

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
    ::testing::ValuesIn(make_paired_activation_params(activationFunctions.front(), 0)));
INSTANTIATE_TEST_SUITE_P(
    fp_activation_blocked_tests4,
    activation_random_test,
    ::testing::ValuesIn(make_paired_activation_params(activationFunctions.back(), 1)));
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

// Kernel selector parameters that a fused activation gets in the OCL kernels.
kernel_selector::base_activation_params fused_activation_params(activation_func func, float a, float b = 0.0f) {
    auto desc = std::make_shared<activation>("act", input_info("input"), func, activation_additional_params{a, b});
    auto converted = convert_fuse_params(std::make_shared<ActivationFuseParams>(desc));
    auto activation_params = std::dynamic_pointer_cast<kernel_selector::activation_fuse_params>(converted);
    EXPECT_NE(activation_params, nullptr);
    return activation_params ? activation_params->param : kernel_selector::base_activation_params{};
}

}  // namespace

// pow() is expensive in OpenCL even for a constant exponent, while x * x gives the same value for exponent 2
// (e.g. the Snake activation of vocoders, sin(a * x)^2): the kernels get SQUARE for it.
TEST(activation_gpu, fused_pow_with_exponent_two_is_square) {
    const auto params = fused_activation_params(activation_func::pow, 2.0f);
    EXPECT_EQ(params.function, kernel_selector::activation_function::SQUARE);
    EXPECT_EQ(params.m, 2.0f);
    EXPECT_EQ(params.n, 0.0f);
}

TEST(activation_gpu, fused_pow_with_other_exponent_stays_pow) {
    for (float exponent : {3.0f, 0.5f, 1.0f, 0.0f, -2.0f, std::nextafter(2.0f, 3.0f), std::nextafter(2.0f, 1.0f)}) {
        const auto params = fused_activation_params(activation_func::pow, exponent);
        EXPECT_EQ(params.function, kernel_selector::activation_function::POW) << "exponent " << exponent;
        EXPECT_EQ(params.m, exponent);
    }
}

TEST(activation_gpu, fused_activation_other_functions_keep_their_mapping) {
    EXPECT_EQ(fused_activation_params(activation_func::square, 2.0f).function, kernel_selector::activation_function::SQUARE);
    EXPECT_EQ(fused_activation_params(activation_func::sqrt, 2.0f).function, kernel_selector::activation_function::SQRT);
    EXPECT_EQ(fused_activation_params(activation_func::relu, 2.0f).function, kernel_selector::activation_function::RELU);
    EXPECT_EQ(fused_activation_params(activation_func::clamp, -1.0f, 2.0f).function, kernel_selector::activation_function::CLAMP);
}

struct activation_pow_params {
    data_types type;
    bool is_dynamic;
};

class activation_pow_exponent_two_gpu_test : public ::testing::TestWithParam<activation_pow_params> {};

// The activation primitive with pow and exponent 2 must give the square for every sign and magnitude.
TEST_P(activation_pow_exponent_two_gpu_test, equals_square) {
    const auto param = GetParam();
    auto& engine = get_test_engine();

    const std::vector<float> values = {-12.f, -3.f, -0.5f, 0.f, 0.25f, 1.f, 7.f, 100.f};
    const layout in_layout{ov::PartialShape{1, 1, 2, 4}, param.type, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    if (param.type == data_types::f16) {
        set_values<ov::float16>(input, std::vector<ov::float16>(values.begin(), values.end()));
    } else {
        set_values(input, values);
    }

    const layout topology_layout = param.is_dynamic ? layout{ov::PartialShape::dynamic(4), param.type, format::bfyx} : in_layout;
    topology topology(input_layout("input", topology_layout), activation("pow", input_info("input"), activation_func::pow, {2.0f, 0.0f}));
    ExecutionConfig config = get_test_default_config(engine);
    if (param.is_dynamic) {
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    }
    network network(engine, topology, config);
    network.set_input_data("input", input);
    auto output = network.execute().at("pow").get_memory();

    std::vector<float> result;
    if (param.type == data_types::f16) {
        mem_lock<ov::float16, mem_lock_type::read> ptr(output, get_test_stream());
        result.assign(ptr.begin(), ptr.end());
    } else {
        mem_lock<float, mem_lock_type::read> ptr(output, get_test_stream());
        result.assign(ptr.begin(), ptr.end());
    }
    ASSERT_EQ(result.size(), values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        const float expected = values[i] * values[i];
        EXPECT_NEAR(result[i], expected, expected * 2e-3f) << "x = " << values[i];
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         activation_pow_exponent_two_gpu_test,
                         ::testing::Values(activation_pow_params{data_types::f32, false},
                                           activation_pow_params{data_types::f32, true},
                                           activation_pow_params{data_types::f16, false},
                                           activation_pow_params{data_types::f16, true}),
                         [](const ::testing::TestParamInfo<activation_pow_params>& info) {
                             return std::string(info.param.type == data_types::f16 ? "f16" : "f32") + (info.param.is_dynamic ? "_dynamic" : "_static");
                         });

// Other exponents must not turn into a square.
TEST(activation_f32_fw_gpu, pow_exponent_three_is_not_square) {
    auto& engine = get_test_engine();
    const layout in_layout{ov::PartialShape{1, 1, 1, 3}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    set_values(input, {-2.f, 1.5f, 3.f});

    topology topology(input_layout("input", in_layout), activation("pow", input_info("input"), activation_func::pow, {3.0f, 0.0f}));
    network network(engine, topology, get_test_default_config(engine));
    network.set_input_data("input", input);
    auto output = network.execute().at("pow").get_memory();

    mem_lock<float, mem_lock_type::read> ptr(output, get_test_stream());
    const std::vector<float> expected = {-8.f, 3.375f, 27.f};
    ASSERT_EQ(ptr.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(ptr[i], expected[i], 1e-4f);
    }
}

class activation_snake_power_gpu_test : public ::testing::TestWithParam<bool> {};

// The Snake activation of vocoders, x + 1/b * sin(a * x)^2, next to an RMSNorm-like subgraph that stays in f32 and
// shares the exponent constant 2 with it. ConvertPrecision then leaves the constant in f32 and puts a Convert in front
// of the Power of the f16 Snake, which no pass folds afterwards. The Power must still become an activation that is
// fused into the Multiply + Sin before it, not a separate eltwise pow.
TEST_P(activation_snake_power_gpu_test, exponent_behind_convert_is_fused) {
    const bool is_dynamic = GetParam();
    const size_t channels = 16;
    const size_t frames = 40;

    std::vector<float> alpha(channels);
    std::vector<float> inv_beta(channels);
    for (size_t c = 0; c < channels; ++c) {
        alpha[c] = 0.5f + 0.1f * static_cast<float>(c);
        inv_beta[c] = 1.0f / alpha[c];
    }

    auto make_model = [&]() {
        const ov::PartialShape shape{1, static_cast<int64_t>(channels), is_dynamic ? ov::Dimension::dynamic() : ov::Dimension(frames)};
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto exponent = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1}, {2.0f});

        auto alpha_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, channels, 1}, alpha);
        auto mul_alpha = std::make_shared<ov::op::v1::Multiply>(x, alpha_const);
        mul_alpha->set_friendly_name("snake_mul_alpha");
        auto sin = std::make_shared<ov::op::v0::Sin>(mul_alpha);
        sin->set_friendly_name("snake_sin");
        auto power = std::make_shared<ov::op::v1::Power>(sin, exponent);
        power->set_friendly_name("snake_power");
        auto inv_beta_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, channels, 1}, inv_beta);
        auto mul_beta = std::make_shared<ov::op::v1::Multiply>(power, inv_beta_const);
        mul_beta->set_friendly_name("snake_mul_beta");
        auto snake = std::make_shared<ov::op::v1::Add>(x, mul_beta);
        snake->set_friendly_name("snake_add");

        auto rms_power = std::make_shared<ov::op::v1::Power>(x, exponent);
        rms_power->set_friendly_name("rms_power");
        ov::disable_conversion(rms_power, ov::element::f16);
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(rms_power, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), true);
        auto eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, 1}, {1e-6f}));
        auto rsqrt = std::make_shared<ov::op::v0::Sqrt>(eps);
        auto rms = std::make_shared<ov::op::v1::Divide>(x, rsqrt);
        return std::make_shared<ov::Model>(ov::OutputVector{snake, rms}, ov::ParameterVector{x});
    };

    auto model = make_model();
    ov::Core core;
    auto compiled = core.compile_model(model, get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f16));

    // The runtime node that executes the Power must also execute the Multiply before it.
    std::string power_node_names;
    std::string all_node_names;
    for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& info = op->get_rt_info();
        auto it = info.find(ov::exec_model_info::ORIGINAL_NAMES);
        if (it == info.end()) {
            continue;
        }
        const auto names = it->second.as<std::string>();
        all_node_names += "[" + names + "] ";
        if (names.find("snake_power") != std::string::npos) {
            power_node_names = names;
        }
    }
    ASSERT_FALSE(power_node_names.empty()) << "no runtime node for the Power: " << all_node_names;
    EXPECT_NE(power_node_names.find("snake_mul_alpha"), std::string::npos)
        << "the Power was not fused into the Multiply + Sin before it, runtime nodes: " << all_node_names;

    // The Convert of the exponent and the constant behind it are not read any more, which the program drops: the runtime model
    // has one Result per output of the model, no Result for the exponent chain.
    EXPECT_EQ(compiled.get_runtime_model()->get_results().size(), model->get_results().size())
        << "the folded exponent chain was exposed as an output, runtime nodes: " << all_node_names;

    // The Snake output is the activation of the inputs, to f16 precision.
    ov::Tensor input(ov::element::f32, ov::Shape{1, channels, frames});
    auto* in_ptr = input.data<float>();
    for (size_t i = 0; i < input.get_size(); ++i) {
        in_ptr[i] = 0.125f * static_cast<float>(static_cast<int>(i % 41) - 20);
    }
    auto request = compiled.create_infer_request();
    request.set_input_tensor(input);
    request.infer();
    auto output = request.get_output_tensor(0);
    ASSERT_EQ(output.get_shape(), input.get_shape());
    const auto* out_ptr = output.data<const float>();
    for (size_t c = 0; c < channels; ++c) {
        for (size_t t = 0; t < frames; ++t) {
            const double x = in_ptr[c * frames + t];
            const double s = std::sin(static_cast<double>(alpha[c]) * x);
            const double expected = x + static_cast<double>(inv_beta[c]) * s * s;
            EXPECT_NEAR(out_ptr[c * frames + t], expected, 5e-2) << "c = " << c << ", t = " << t;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, activation_snake_power_gpu_test, ::testing::Values(false, true), [](const ::testing::TestParamInfo<bool>& info) {
    return info.param ? "dynamic" : "static";
});

class activation_power_shape_exponent_gpu_test : public ::testing::TestWithParam<bool> {};

// Power(x[2,?], Convert(Gather(ShapeOf(x), [0]))): the bounds of the shape give the exponent 2, but the chain of the exponent (ShapeOf, Gather,
// Convert) is lowered before the Power and is a computation of the program. Folding the exponent would leave that chain without users, and
// the program would expose it as an extra output, a second Result of the runtime model. Only the Convert of a Constant is folded.
TEST_P(activation_power_shape_exponent_gpu_test, exponent_derived_from_shape_is_not_folded) {
    const bool with_control_dependency = GetParam();
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, ov::Dimension::dynamic()});
    auto shape = std::make_shared<ov::op::v3::ShapeOf>(x, ov::element::i64);
    auto dim = std::make_shared<ov::op::v8::Gather>(shape,
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}),
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    auto exponent = std::make_shared<ov::op::v0::Convert>(dim, ov::element::f32);
    auto power = std::make_shared<ov::op::v1::Power>(x, exponent);
    if (with_control_dependency) {
        power->add_control_dependency(exponent);
    }
    auto model = std::make_shared<ov::Model>(ov::OutputVector{power}, ov::ParameterVector{x});

    ov::Core core;
    auto compiled = core.compile_model(model, get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f32));
    EXPECT_EQ(compiled.get_runtime_model()->get_results().size(), model->get_results().size())
        << "the chain of the exponent was exposed as an output of the program";

    ov::Tensor input(ov::element::f32, ov::Shape{2, 5});
    auto* in_ptr = input.data<float>();
    for (size_t i = 0; i < input.get_size(); ++i) {
        in_ptr[i] = 0.5f + 0.25f * static_cast<float>(i);
    }
    auto request = compiled.create_infer_request();
    request.set_input_tensor(input);
    request.infer();
    auto output = request.get_output_tensor(0);
    ASSERT_EQ(output.get_shape(), input.get_shape());
    const auto* out_ptr = output.data<const float>();
    for (size_t i = 0; i < input.get_size(); ++i) {
        EXPECT_NEAR(out_ptr[i], in_ptr[i] * in_ptr[i], 1e-4f) << "i = " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, activation_power_shape_exponent_gpu_test, ::testing::Values(false, true), [](const ::testing::TestParamInfo<bool>& info) {
    return info.param ? "with_control_dependency" : "without_control_dependency";
});

namespace {

// The softmax node of a program, searched by type: its id changes when the reorder behind it is removed.
const program_node* find_softmax_node(program& prog) {
    for (const auto* node : prog.get_processing_order()) {
        if (node->is_type<softmax>()) {
            return node;
        }
    }
    return nullptr;
}

}  // namespace

// A single activation fused into a softmax (or convolution, eltwise, ...) is a legacy fused activation. The old kernels call
// ACTIVATION(expression, params) with expressions such as `acc + bias` or `my_chunk[output_idx++]`, while SQUARE is
// `(input*input)` without parentheses around input: the first gives the wrong value, the second is read twice. So pow with
// exponent 2 must stay pow in the legacy conversion.
TEST(activation_gpu, legacy_fused_pow_with_exponent_two_stays_pow) {
    auto& engine = get_test_engine();
    const layout in_layout{ov::PartialShape{2, 37, 1, 1}, data_types::f32, format::bfyx};
    topology topology(input_layout("input", in_layout),
                      softmax("softmax", input_info("input"), 1),
                      activation("pow", input_info("softmax"), activation_func::pow, {2.0f, 0.0f}),
                      reorder("output", input_info("pow"), format::bfyx, data_types::f32));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topology, config);

    const auto* softmax_node = find_softmax_node(*prog);
    ASSERT_NE(softmax_node, nullptr);
    ASSERT_EQ(softmax_node->get_fused_primitives().size(), 1u) << "the activation is expected to be fused into the softmax";
    const auto impl_params = softmax_node->get_kernel_impl_params();
    ASSERT_TRUE(use_legacy_fused_ops(*impl_params));

    std::vector<kernel_selector::base_activation_params> activations;
    convert_fused_ops_to_legacy_activations(*impl_params, activations);
    ASSERT_EQ(activations.size(), 1u);
    EXPECT_EQ(activations[0].function, kernel_selector::activation_function::POW);
    EXPECT_EQ(activations[0].m, 2.0f);
}

struct activation_legacy_pow_params {
    data_types type;
    bool is_dynamic;
    int64_t batch;
    int64_t features;
};

class activation_legacy_fused_pow_gpu_test : public ::testing::TestWithParam<activation_legacy_pow_params> {};

// softmax followed by a Power with exponent 2 runs as one softmax kernel with the legacy fused activation. With SQUARE the
// data set tail of softmax_gpu_bf (read through `my_chunk[output_idx++]`) gave NaN for these shapes.
TEST_P(activation_legacy_fused_pow_gpu_test, softmax_then_square_matches_reference) {
    const auto param = GetParam();
    auto& engine = get_test_engine();
    const size_t batch = static_cast<size_t>(param.batch);
    const size_t features = static_cast<size_t>(param.features);

    std::vector<float> values(batch * features);
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = 3.0f * std::sin(0.37f * static_cast<float>(i));
    }
    const layout in_layout{ov::PartialShape{param.batch, param.features, 1, 1}, param.type, format::bfyx};
    auto input = engine.allocate_memory(in_layout);
    if (param.type == data_types::f16) {
        const std::vector<ov::float16> half(values.begin(), values.end());
        set_values(input, half);
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(half[i]);  // the reference starts from the f16 inputs
        }
    } else {
        set_values(input, values);
    }

    const layout topology_layout = param.is_dynamic ? layout{ov::PartialShape::dynamic(4), param.type, format::bfyx} : in_layout;
    topology topology(input_layout("input", topology_layout),
                      softmax("softmax", input_info("input"), 1),
                      activation("pow", input_info("softmax"), activation_func::pow, {2.0f, 0.0f}),
                      reorder("output", input_info("pow"), format::bfyx, data_types::f32));
    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    if (param.is_dynamic) {
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    }
    network network(engine, topology, config);

    const auto* softmax_node = find_softmax_node(*network.get_program());
    ASSERT_NE(softmax_node, nullptr);
    ASSERT_EQ(softmax_node->get_fused_primitives().size(), 1u) << "the activation is expected to be fused into the softmax";

    network.set_input_data("input", input);
    auto output = network.execute().at("output").get_memory();
    mem_lock<float, mem_lock_type::read> ptr(output, get_test_stream());
    ASSERT_EQ(ptr.size(), values.size());

    const double relative_tolerance = param.type == data_types::f16 ? 3e-2 : 1e-4;
    for (size_t b = 0; b < batch; ++b) {
        const float* row = &values[b * features];
        double max_value = row[0];
        for (size_t f = 1; f < features; ++f) {
            max_value = std::max(max_value, static_cast<double>(row[f]));
        }
        double sum = 0.0;
        for (size_t f = 0; f < features; ++f) {
            sum += std::exp(row[f] - max_value);
        }
        std::vector<double> expected(features);
        double largest = 0.0;
        for (size_t f = 0; f < features; ++f) {
            const double probability = std::exp(row[f] - max_value) / sum;
            expected[f] = probability * probability;
            largest = std::max(largest, expected[f]);
        }
        // relative to the largest value of the row: the tail of a long row is tiny
        for (size_t f = 0; f < features; ++f) {
            const float actual = ptr[b * features + f];
            ASSERT_FALSE(std::isnan(actual)) << "b = " << b << ", f = " << f;
            EXPECT_NEAR(actual, expected[f], relative_tolerance * largest + 1e-7) << "b = " << b << ", f = " << f;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         activation_legacy_fused_pow_gpu_test,
                         ::testing::Values(activation_legacy_pow_params{data_types::f32, false, 1, 7},
                                           activation_legacy_pow_params{data_types::f32, false, 2, 37},
                                           activation_legacy_pow_params{data_types::f32, false, 3, 100},
                                           activation_legacy_pow_params{data_types::f32, false, 2, 1000},
                                           activation_legacy_pow_params{data_types::f16, false, 1, 33},
                                           activation_legacy_pow_params{data_types::f16, false, 4, 129},
                                           activation_legacy_pow_params{data_types::f16, true, 2, 37},
                                           activation_legacy_pow_params{data_types::f16, true, 3, 100}),
                         [](const ::testing::TestParamInfo<activation_legacy_pow_params>& info) {
                             return std::string(info.param.type == data_types::f16 ? "f16" : "f32") + (info.param.is_dynamic ? "_dynamic" : "_static") + "_b" +
                                    std::to_string(info.param.batch) + "_n" + std::to_string(info.param.features);
                         });
