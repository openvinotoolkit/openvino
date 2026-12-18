// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/permute.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/rms.hpp>

#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/runtime/core.hpp"
#include "rms_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;
using QuantizationType = ov::op::internal::DynamicQuantize::QuantizationType;
using OutputStorageType = ov::op::internal::DynamicQuantize::OutputStorageType;

class rms_gpu_test : public ::testing::TestWithParam<cldnn::format> {};

template <typename T, typename G = T>
void rms_ref(const memory::ptr input, const memory::ptr gamma, memory::ptr output, float epsilon) {
    auto input_layout = input->get_layout();

    uint32_t batch_size = input_layout.batch();
    uint32_t feature_size = input_layout.feature();
    uint32_t y_size = input_layout.spatial(1);
    uint32_t x_size = input_layout.spatial(0);

    cldnn::mem_lock<T> src(input, get_test_stream());
    cldnn::mem_lock<T> dst(output, get_test_stream());

    std::unique_ptr<cldnn::mem_lock<G>> weight;
    if (gamma) {
        weight = std::make_unique<cldnn::mem_lock<G>>(gamma, get_test_stream());
    }
    const bool scalar_gamma = gamma && gamma->count() == 1;

    // RMS normalization follows the last logical axis, including rank-4 inputs with X == 1.
    bool norm_over_x = input_layout.get_partial_shape().size() >= 4;
    uint32_t outer_y = norm_over_x ? y_size : 1;
    uint32_t norm_size = norm_over_x ? x_size : y_size;

    for (uint32_t b = 0; b < batch_size; ++b) {
        for (uint32_t f = 0; f < feature_size; ++f) {
            for (uint32_t oy = 0; oy < outer_y; ++oy) {
                float rms = 0.f;
                for (uint32_t n = 0; n < norm_size; ++n) {
                    uint32_t y = norm_over_x ? oy : n;
                    uint32_t x = norm_over_x ? n : 0;
                    auto t = tensor(batch(b), feature(f), spatial(x, y, 0, 0));
                    rms += std::pow(static_cast<float>(src[input_layout.get_linear_offset(t)]), 2);
                }
                rms /= norm_size;
                rms += epsilon;
                rms = std::pow(std::sqrt(rms), -1);

                for (uint32_t n = 0; n < norm_size; ++n) {
                    uint32_t y = norm_over_x ? oy : n;
                    uint32_t x = norm_over_x ? n : 0;
                    auto t = tensor(batch(b), feature(f), spatial(x, y, 0, 0));
                    size_t offset = input_layout.get_linear_offset(t);

                    float gamma_val = weight ? static_cast<float>((*weight)[scalar_gamma ? 0 : n]) : 1.0f;
                    dst[offset] = static_cast<T>(rms * static_cast<float>(src[offset]) * gamma_val);
                }
            }
        }
    }
}

TEST(rms_gpu_test, rms_test_bfyx_ref) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ov::PartialShape{1, 2, 6}, data_types::f32, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 6}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{1, 2, 6}, data_types::f32, format::bfyx});

    set_values(input, {
        0.001839f, -0.003815f, 0.000961f, 0.002930f, -0.003998f, -0.008057f,
        0.006744f, -0.000004f, 0.004303f, -0.002380f, 0.000072f, 0.001404f
    });
    set_values(gamma, {
        0.029785f, 0.014038f, 0.003098f, 0.013123f, 0.015137f, 0.009399f
    });

    rms_ref<float>(input, gamma, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-5f));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(rms_gpu_test, rms_test_bfyx_ref_last_axis_by_rank) {
    auto& engine = get_test_engine();
    const std::vector<ov::PartialShape> input_shapes = {
        {8},
        {2, 8},
        {2, 3, 8},
        {2, 3, 4, 8},
    };

    for (const auto& input_shape : input_shapes) {
        const auto rank = input_shape.size();
        const auto norm_size = static_cast<size_t>(input_shape[rank - 1].get_length());
        auto input = engine.allocate_memory({input_shape, data_types::f32, format::bfyx});
        auto gamma = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(norm_size)},
                             data_types::f32,
                             format::bfyx});

        std::vector<float> input_values(input->count());
        std::vector<float> gamma_values(norm_size);
        for (size_t index = 0; index < input_values.size(); ++index) {
            input_values[index] = static_cast<float>(index % 13) - 6.0f;
        }
        for (size_t index = 0; index < gamma_values.size(); ++index) {
            gamma_values[index] = 0.5f + static_cast<float>(index) * 0.125f;
        }
        set_values(input, input_values);
        set_values(gamma, gamma_values);

        constexpr float epsilon = 1e-5f;
        std::vector<float> expected(input_values.size());
        for (size_t offset = 0; offset < input_values.size(); offset += norm_size) {
            float sum_squares = 0.0f;
            for (size_t index = 0; index < norm_size; ++index) {
                sum_squares += input_values[offset + index] * input_values[offset + index];
            }
            const float rms = 1.0f / std::sqrt(sum_squares / norm_size + epsilon);
            for (size_t index = 0; index < norm_size; ++index) {
                expected[offset + index] = input_values[offset + index] * rms * gamma_values[index];
            }
        }

        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(input_layout("gamma", gamma->get_layout()));
        topology.add(rms("rms", input_info("input"), input_info("gamma"), epsilon));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"rms", {format::bfyx, "rms_gpu_ref"}}
        }));
        network network(engine, topology, config);
        network.set_input_data("input", input);
        network.set_input_data("gamma", gamma);

        auto output = network.execute().at("rms").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        for (size_t index = 0; index < expected.size(); ++index) {
            EXPECT_NEAR(output_ptr[index], expected[index], 1e-4f)
                << " rank=" << rank << " index=" << index;
        }
    }
}

TEST(rms_gpu_test, rms_test_bfyx_ref_rank4_scalar_gamma_dyn) {
    auto& engine = get_test_engine();

    const ov::PartialShape input_shape{1, 3, 4, 8};
    auto input_layout_dynamic = layout{ov::PartialShape{-1, -1, 4, 8}, data_types::f32, format::bfyx};
    auto input = engine.allocate_memory({input_shape, data_types::f32, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({input_shape, data_types::f32, format::bfyx});

    std::vector<float> input_values(input->count());
    for (size_t index = 0; index < input_values.size(); ++index) {
        input_values[index] = static_cast<float>(index % 17) - 8.0f;
    }
    set_values(input, input_values);
    set_values(gamma, {3.875f});
    rms_ref<float>(input, gamma, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-5f));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"rms", {format::bfyx, "rms_gpu_ref"}}
    }));
    network network(engine, topology, config);
    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto impl = network.get_primitive("rms")->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_TRUE(impl->is_dynamic());
    ASSERT_EQ(impl->get_kernel_name(), "rms_gpu_ref");

    auto output = network.execute().at("rms").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());
    for (size_t index = 0; index < output_ref->count(); ++index) {
        EXPECT_NEAR(output_ptr[index], output_ref_ptr[index], 1e-4f) << " index=" << index;
    }
}

template <typename T = float, typename G = T>
static void run_rms_test_bfyx_feature_axis(const std::string& kernel_name) {
    auto& engine = get_test_engine();

    constexpr size_t batch_size = 1;
    constexpr size_t feature_size = 18;
    constexpr size_t y_size = 2;
    constexpr size_t x_size = 5;
    constexpr float epsilon = 1e-5f;
    const ov::PartialShape input_shape{batch_size, feature_size, y_size, x_size};
    auto input = engine.allocate_memory({input_shape, ov::element::from<T>(), format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{feature_size}, ov::element::from<G>(), format::bfyx});

    std::vector<T> input_values(input->count());
    std::vector<G> gamma_values(feature_size);
    for (size_t index = 0; index < input_values.size(); ++index) {
        input_values[index] = static_cast<T>(static_cast<float>(index % 23) * 0.125f - 1.25f);
    }
    for (size_t feature = 0; feature < feature_size; ++feature) {
        gamma_values[feature] = static_cast<G>(0.5f + static_cast<float>(feature) * 0.03125f);
    }
    set_values(input, input_values);
    set_values(gamma, gamma_values);

    std::vector<float> expected(input_values.size());
    for (size_t y = 0; y < y_size; ++y) {
        for (size_t x = 0; x < x_size; ++x) {
            float sum_squares = 0.0f;
            for (size_t feature = 0; feature < feature_size; ++feature) {
                const auto offset = (feature * y_size + y) * x_size + x;
                const auto value = static_cast<float>(input_values[offset]);
                sum_squares += value * value;
            }
            const float scale = 1.0f / std::sqrt(sum_squares / feature_size + epsilon);
            for (size_t feature = 0; feature < feature_size; ++feature) {
                const auto offset = (feature * y_size + y) * x_size + x;
                expected[offset] = static_cast<float>(input_values[offset]) * scale * static_cast<float>(gamma_values[feature]);
            }
        }
    }

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), epsilon, 1));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"rms", {format::bfyx, kernel_name}}
    }));
    network network(engine, topology, config);
    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto impl = network.get_primitive("rms")->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_EQ(impl->get_kernel_name(), kernel_name);

    auto output = network.execute().at("rms").get_memory();
    cldnn::mem_lock<T, mem_lock_type::read> output_ptr(output, get_test_stream());
    for (size_t index = 0; index < expected.size(); ++index) {
        const float tolerance = std::is_same_v<T, float> ? 1e-4f : std::max(1e-2f, std::abs(expected[index]) * 1e-2f);
        EXPECT_NEAR(static_cast<float>(output_ptr[index]), expected[index], tolerance) << " index=" << index;
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_feature_axis) {
    run_rms_test_bfyx_feature_axis("rms_gpu_bfyx_opt");
}

TEST(rms_gpu_test, rms_test_bfyx_ref_feature_axis) {
    run_rms_test_bfyx_feature_axis("rms_gpu_ref");
}

TEST(rms_gpu_test, rms_test_bfzyx_opt_feature_axis_matches_transposed_fp16) {
    auto& engine = get_test_engine();

    constexpr size_t feature_size = 96;
    constexpr size_t y_size = 8;
    constexpr size_t x_size = 16;
    constexpr float epsilon = 1e-12f;
    const ov::PartialShape input_shape{1, feature_size, 1, y_size, x_size};
    auto input = engine.allocate_memory({input_shape, data_types::f16, format::bfzyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, 1, 1, feature_size}, data_types::f16, format::bfzyx});

    std::vector<ov::float16> input_values(input->count());
    std::vector<ov::float16> gamma_values(feature_size);
    uint32_t random_state = 0x12345678;
    for (size_t index = 0; index < input_values.size(); ++index) {
        random_state = random_state * 1664525u + 1013904223u;
        const float unit_value = static_cast<float>(random_state >> 8) / static_cast<float>(1u << 24);
        input_values[index] = ov::float16((unit_value * 2.0f - 1.0f) * 3.0f);
    }
    for (size_t feature = 0; feature < feature_size; ++feature) {
        random_state = random_state * 1664525u + 1013904223u;
        const float unit_value = static_cast<float>(random_state >> 8) / static_cast<float>(1u << 24);
        gamma_values[feature] = ov::float16(0.25f + unit_value * 1.75f);
    }
    set_values(input, input_values);
    set_values(gamma, gamma_values);

    const layout dynamic_feature_layout{ov::PartialShape{-1, feature_size, -1, -1, -1}, data_types::f16, format::bfzyx};
    const layout dynamic_last_layout{ov::PartialShape{-1, -1, -1, -1, feature_size}, data_types::f16, format::bfzyx};

    topology transpose_topology;
    transpose_topology.add(input_layout("input", dynamic_feature_layout));
    transpose_topology.add(permute("output", input_info("input"), {0, 2, 3, 4, 1}));

    topology last_topology;
    last_topology.add(input_layout("input", dynamic_last_layout));
    last_topology.add(input_layout("gamma", gamma->get_layout()));
    last_topology.add(rms("output", input_info("input"), input_info("gamma"), epsilon));

    topology feature_topology;
    feature_topology.add(input_layout("input", dynamic_feature_layout));
    feature_topology.add(input_layout("gamma", gamma->get_layout()));
    feature_topology.add(rms("output", input_info("input"), input_info("gamma"), epsilon, 1));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(false));
    network transpose_network(engine, transpose_topology, config);
    network last_network(engine, last_topology, config);
    network feature_network(engine, feature_topology, config);
    transpose_network.set_input_data("input", input);
    auto transposed_input = transpose_network.execute().at("output").get_memory();
    last_network.set_input_data("input", transposed_input);
    last_network.set_input_data("gamma", gamma);
    feature_network.set_input_data("input", input);
    feature_network.set_input_data("gamma", gamma);

    auto transposed_impl = last_network.get_primitive("output")->get_impl();
    auto feature_impl = feature_network.get_primitive("output")->get_impl();
    ASSERT_NE(transposed_impl, nullptr);
    ASSERT_NE(feature_impl, nullptr);
    ASSERT_EQ(transposed_impl->get_kernel_name(), "rms_gpu_bfyx_opt");
    ASSERT_EQ(feature_impl->get_kernel_name(), "rms_gpu_bfyx_opt");
    ASSERT_FALSE(transpose_network.get_primitive("output")->can_be_optimized());

    auto transposed_output = last_network.execute().at("output").get_memory();
    auto feature_output = feature_network.execute().at("output").get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> transposed_ptr(transposed_output, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> feature_ptr(feature_output, get_test_stream());

    for (size_t feature = 0; feature < feature_size; ++feature) {
        for (size_t y = 0; y < y_size; ++y) {
            for (size_t x = 0; x < x_size; ++x) {
                const size_t feature_index = (feature * y_size + y) * x_size + x;
                const size_t transposed_index = (y * x_size + x) * feature_size + feature;
                EXPECT_EQ(feature_ptr[feature_index], transposed_ptr[transposed_index])
                    << " feature=" << feature << " y=" << y << " x=" << x;
            }
        }
    }

}

TEST(rms_gpu_test, rms_test_bfzyx_opt_feature_axis_dyn) {
    auto& engine = get_test_engine();

    constexpr size_t feature_size = 18;
    constexpr size_t z_size = 2;
    constexpr size_t y_size = 2;
    constexpr size_t x_size = 5;
    constexpr float epsilon = 1e-5f;
    const ov::PartialShape input_shape{1, feature_size, z_size, y_size, x_size};
    auto input = engine.allocate_memory({input_shape, data_types::f32, format::bfzyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{feature_size}, data_types::f32, format::bfzyx});

    std::vector<float> input_values(input->count());
    std::vector<float> gamma_values(feature_size);
    for (size_t index = 0; index < input_values.size(); ++index) {
        input_values[index] = static_cast<float>(index % 23) * 0.125f - 1.25f;
    }
    for (size_t feature = 0; feature < feature_size; ++feature) {
        gamma_values[feature] = 0.5f + static_cast<float>(feature) * 0.03125f;
    }
    set_values(input, input_values);
    set_values(gamma, gamma_values);

    std::vector<float> expected(input_values.size());
    for (size_t z = 0; z < z_size; ++z) {
        for (size_t y = 0; y < y_size; ++y) {
            for (size_t x = 0; x < x_size; ++x) {
                float sum_squares = 0.0f;
                for (size_t feature = 0; feature < feature_size; ++feature) {
                    const auto offset = ((feature * z_size + z) * y_size + y) * x_size + x;
                    sum_squares += input_values[offset] * input_values[offset];
                }
                const float scale = 1.0f / std::sqrt(sum_squares / feature_size + epsilon);
                for (size_t feature = 0; feature < feature_size; ++feature) {
                    const auto offset = ((feature * z_size + z) * y_size + y) * x_size + x;
                    expected[offset] = input_values[offset] * scale * gamma_values[feature];
                }
            }
        }
    }

    topology topology;
    topology.add(input_layout("input", layout{ov::PartialShape{-1, feature_size, -1, -1, -1},
                                               data_types::f32,
                                               format::bfzyx}));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), epsilon, 1));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"rms", {format::bfzyx, "rms_gpu_bfyx_opt"}}
    }));
    network network(engine, topology, config);
    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto impl = network.get_primitive("rms")->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_TRUE(impl->is_dynamic());
    ASSERT_EQ(impl->get_kernel_name(), "rms_gpu_bfyx_opt");

    auto output = network.execute().at("rms").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    for (size_t index = 0; index < expected.size(); ++index) {
        EXPECT_NEAR(output_ptr[index], expected[index], 1e-4f) << " index=" << index;
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_rank4_scalar_gamma_dyn) {
    auto& engine = get_test_engine();

    for (const int64_t hidden_size : {1, 128, 2560}) {
        const ov::PartialShape input_shape{1, 3, 4, hidden_size};
        auto input_layout_dynamic = layout{ov::PartialShape{-1, -1, 4, hidden_size},
                                           data_types::f32,
                                           format::bfyx};
        auto input = engine.allocate_memory({input_shape, data_types::f32, format::bfyx});
        auto gamma = engine.allocate_memory({ov::PartialShape{1}, data_types::f32, format::bfyx});
        auto output_ref = engine.allocate_memory({input_shape, data_types::f32, format::bfyx});

        std::vector<float> input_values(input->count());
        for (size_t index = 0; index < input_values.size(); ++index) {
            input_values[index] = static_cast<float>(index % 17) - 8.0f;
        }
        set_values(input, input_values);
        constexpr float gamma_value = 3.875f;
        constexpr float epsilon = 1e-5f;
        set_values(gamma, {gamma_value});
        rms_ref<float>(input, gamma, output_ref, epsilon);

        topology topology;
        topology.add(input_layout("input", input_layout_dynamic));
        topology.add(input_layout("gamma", gamma->get_layout()));
        topology.add(rms("rms", input_info("input"), input_info("gamma"), epsilon));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"rms", {format::bfyx, "rms_gpu_bfyx_opt"}}
        }));
        network network(engine, topology, config);
        network.set_input_data("input", input);
        network.set_input_data("gamma", gamma);

        auto impl = network.get_primitive("rms")->get_impl();
        ASSERT_NE(impl, nullptr);
        ASSERT_TRUE(impl->is_dynamic());
        ASSERT_EQ(impl->get_kernel_name(), "rms_gpu_bfyx_opt");

        auto output = network.execute().at("rms").get_memory();
        cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
        cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());
        for (size_t index = 0; index < output_ref->count(); ++index) {
            EXPECT_NEAR(output_ptr[index], output_ref_ptr[index], 1e-4f)
                << " hidden_size=" << hidden_size << " index=" << index;
        }
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ov::PartialShape{1, 2, 16}, data_types::f32, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 16}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{1, 2, 16}, data_types::f32, format::bfyx});

    set_values(input, {
        0.001839f, -0.003815f, 0.000961f, 0.002930f, -0.003998f, -0.008057f, -0.005402f, -0.002945f,
        0.006744f, -0.000004f, 0.004303f, -0.002380f, 0.000072f, 0.001404f, 0.000568f, 0.002579f,
        0.003098f, -0.006989f, -0.000244f, 0.010193f, 0.002899f, -0.005798f, -0.026978f, 0.008789f,
        0.002258f, 0.006500f, 0.003159f, -0.012329f, 0.026245f, -0.001839f, 0.000259f, 0.002670f
    });
    set_values(gamma, {
        0.029785f, 0.014038f, 0.003098f, 0.013123f, 0.015137f, 0.009399f, 0.008362f, 0.008179f,
        0.018188f, 0.021973f, 0.005249f, 0.004639f, 0.004272f, 0.020264f, 0.013489f, 0.008789f
    });

    rms_ref<float>(input, gamma, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-5f));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_leftovers) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ov::PartialShape{1, 2, 18}, data_types::f32, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 18}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{1, 2, 18}, data_types::f32, format::bfyx});

    set_values(input, {
        0.001839f, -0.003815f, 0.000961f, 0.002930f, -0.003998f, -0.008057f, -0.005402f, -0.002945f, 0.006744f,
        -0.000004f, 0.004303f, -0.002380f, 0.000072f, 0.001404f, 0.000568f, 0.002579f, 0.003098f, -0.006989f,
        -0.000244f, 0.010193f, 0.002899f, -0.005798f, -0.026978f, 0.008789f, 0.002258f, 0.006500f, 0.003159f,
        -0.012329f, 0.026245f, -0.001839f, 0.000259f, 0.002670f, 0.001419f, 0.001617f,-0.006622f, 0.010864f
    });
    set_values(gamma, {
        0.029785f, 0.014038f, 0.003098f, 0.013123f, 0.015137f, 0.009399f, 0.008362f, 0.008179f, 0.018188f,
        0.021973f, 0.005249f, 0.004639f, 0.004272f, 0.020264f, 0.013489f, 0.008789f, 0.006653f, 0.010315f
    });

    rms_ref<float>(input, gamma, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-5f));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_dyn) {
    auto& engine = get_test_engine();

    auto input_layout_dynamic = layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 4096},
                                       data_types::f32, format::bfyx};
    auto input = engine.allocate_memory({ov::PartialShape{2, 1, 4096}, data_types::f32, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, 4096}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{2, 1, 4096}, data_types::f32, format::bfyx});

    tests::set_random_values<float>(input, true, 8, 100);
    tests::set_random_values<float>(gamma, true, 8, 100);

    rms_ref<float>(input, gamma, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-5f));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto inst = network.get_primitive("rms");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_fused_eltwise_f16_dyn) {
    auto& engine = get_test_engine();

    const ov::PartialShape input_shape{1, 2, 256};
    auto input_layout_dynamic = layout{ov::PartialShape{-1, -1, 256}, data_types::f16, format::bfyx};
    auto input = engine.allocate_memory({input_shape, data_types::f16, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, 256}, data_types::f16, format::bfyx});
    auto bias = engine.allocate_memory({input_shape, data_types::f16, format::bfyx});
    auto output_ref = engine.allocate_memory({input_shape, data_types::f16, format::bfyx});

    tests::set_random_values<ov::float16>(input, true, 8, 100);
    tests::set_random_values<ov::float16>(gamma, true, 8, 10);
    tests::set_random_values<ov::float16>(bias, true, 8, 10);

    constexpr float epsilon = 1e-6f;
    rms_ref<ov::float16>(input, gamma, output_ref, epsilon);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(data("gamma", gamma));
    topology.add(data("bias", bias));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), epsilon));
    topology.add(eltwise("sum", {input_info("rms"), input_info("bias")}, eltwise_mode::sum, data_types::f16));
    topology.add(reorder("output", input_info("sum"), format::bfyx, data_types::f16));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"rms", {format::bfyx, "rms_gpu_bfyx_opt"}}
    }));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto impl = network.get_primitive("rms")->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_TRUE(impl->is_dynamic());
    ASSERT_EQ(impl->get_kernel_name(), "rms_gpu_bfyx_opt");

    auto outputs = network.execute();
    ASSERT_EQ(network.get_executed_primitives().count("sum"), 0);
    auto output = outputs.at("output").get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<ov::float16> output_ref_ptr(output_ref, get_test_stream());
    cldnn::mem_lock<ov::float16> bias_ptr(bias, get_test_stream());
    for (size_t index = 0; index < output_ref->count(); ++index) {
        const auto expected = ov::float16(output_ref_ptr[index] + bias_ptr[index]);
        EXPECT_NEAR(static_cast<float>(output_ptr[index]), static_cast<float>(expected), 1e-3f) << "index=" << index;
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_all_dims_dyn) {
    auto& engine = get_test_engine();

    auto input_layout_dynamic = layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                                       data_types::f32, format::bfyx};
    auto input = engine.allocate_memory({ov::PartialShape{2, 1, 4096}, data_types::f32, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, 4096}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{2, 1, 4096}, data_types::f32, format::bfyx});

    tests::set_random_values<float>(input, true, 8, 100);
    tests::set_random_values<float>(gamma, true, 8, 100);

    rms_ref<float>(input, gamma, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-5f));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto inst = network.get_primitive("rms");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_leftovers_dyn) {
    auto& engine = get_test_engine();

    auto input_layout_dynamic = layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 18},
                                       data_types::f32, format::bfyx};
    auto input = engine.allocate_memory({ov::PartialShape{2, 1, 18}, data_types::f32, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, 18}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{2, 1, 18}, data_types::f32, format::bfyx});

    tests::set_random_values<float>(input, true, 8, 100);
    tests::set_random_values<float>(gamma, true, 8, 100);

    rms_ref<float>(input, gamma, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-5f));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto inst = network.get_primitive("rms");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_unaligned_dyn) {
    auto& engine = get_test_engine();

    auto input_layout_dynamic = layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 3083},
                                       data_types::f32, format::bfyx};
    auto input = engine.allocate_memory({ov::PartialShape{2, 1, 3083}, data_types::f32, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, 3083}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{2, 1, 3083}, data_types::f32, format::bfyx});

    tests::set_random_values<float>(input, true, 8, 100);
    tests::set_random_values<float>(gamma, true, 8, 100);

    rms_ref<float>(input, gamma, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-5f));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto inst = network.get_primitive("rms");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_padding) {
    auto& engine = get_test_engine();

    auto input_layout_dynamic = layout{ov::PartialShape{-1, 2, 16}, data_types::f32, format::bfyx, cldnn::padding({0,0,2}, {0,0,4}, 0x4)};

    auto input = engine.allocate_memory({ov::PartialShape{1, 2, 16}, data_types::f32, format::bfyx, cldnn::padding({0,0,2}, {0,0,4})});
    auto input_ref = engine.allocate_memory({ov::PartialShape{1, 2, 16}, data_types::f32, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 16}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{1, 2, 16}, data_types::f32, format::bfyx});

    set_values(input,  {
        0.0f,       0.0f,      0.001839f,  -0.003815f, 0.000961f,  0.002930f, -0.003998f, -0.008057f, -0.005402f, -0.002945f, 0.006744f,
        -0.000004f, 0.004303f, -0.002380f, 0.000072f,  0.001404f,  0.000568f, 0.002579f,  0.0f,       0.0f,       0.0f,       0.0f,
        0.0f,       0.0f,      0.003098f,  -0.006989f, -0.000244f, 0.010193f, 0.002899f,  -0.005798f, -0.026978f, 0.008789f,  0.002258f,
        0.006500f,  0.003159f, -0.012329f, 0.026245f,  -0.001839f, 0.000259f, 0.002670f,  0.0f,       0.0f,       0.0f,       0.0f,
    });

    set_values(input_ref, {
        0.001839f, -0.003815f, 0.000961f, 0.002930f, -0.003998f, -0.008057f, -0.005402f, -0.002945f,
        0.006744f, -0.000004f, 0.004303f, -0.002380f, 0.000072f, 0.001404f, 0.000568f, 0.002579f,
        0.003098f, -0.006989f, -0.000244f, 0.010193f, 0.002899f, -0.005798f, -0.026978f, 0.008789f,
        0.002258f, 0.006500f, 0.003159f, -0.012329f, 0.026245f, -0.001839f, 0.000259f, 0.002670f
    });
    set_values(gamma, {
        0.029785f, 0.014038f, 0.003098f, 0.013123f, 0.015137f, 0.009399f, 0.008362f, 0.008179f,
        0.018188f, 0.021973f, 0.005249f, 0.004639f, 0.004272f, 0.020264f, 0.013489f, 0.008789f
    });

    rms_ref<float>(input_ref, gamma, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(input_layout("gamma", gamma->get_layout()));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-5f));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input", input);
    network.set_input_data("gamma", gamma);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        ASSERT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3) << " index=" << i;
    }
}

TEST(rms_gpu_test, rms_test_without_gamma_bfyx_ref) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ov::PartialShape{1, 2, 6}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{1, 2, 6}, data_types::f32, format::bfyx});

    set_values(input, {
        0.001839f, -0.003815f, 0.000961f, 0.002930f, -0.003998f, -0.008057f,
        0.006744f, -0.000004f, 0.004303f, -0.002380f, 0.000072f, 0.001404f
    });

    rms_ref<float>(input, nullptr, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(rms("rms", input_info("input"), 1e-5f));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(rms_gpu_test, rms_test_without_gamma_bfyx_opt) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({ov::PartialShape{1, 2, 16}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{1, 2, 16}, data_types::f32, format::bfyx});

    set_values(input, {
        0.001839f, -0.003815f, 0.000961f, 0.002930f, -0.003998f, -0.008057f, -0.005402f, -0.002945f,
        0.006744f, -0.000004f, 0.004303f, -0.002380f, 0.000072f, 0.001404f, 0.000568f, 0.002579f,
        0.003098f, -0.006989f, -0.000244f, 0.010193f, 0.002899f, -0.005798f, -0.026978f, 0.008789f,
        0.002258f, 0.006500f, 0.003159f, -0.012329f, 0.026245f, -0.001839f, 0.000259f, 0.002670f
    });

    rms_ref<float>(input, nullptr, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(rms("rms", input_info("input"), 1e-5f));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(rms_gpu_test, rms_test_without_gamma_dyn) {
    auto& engine = get_test_engine();

    auto input_layout_dynamic = layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 4096},
                                       data_types::f32, format::bfyx};
    auto input = engine.allocate_memory({ov::PartialShape{2, 1, 4096}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{2, 1, 4096}, data_types::f32, format::bfyx});

    tests::set_random_values<float>(input, true, 8, 100);

    rms_ref<float>(input, nullptr, output_ref, 1e-5f);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(rms("rms", input_info("input"), 1e-5f));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input", input);

    auto inst = network.get_primitive("rms");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

// Regression test for in-place crop on spatial axis followed by RMS normalization.
// RMS kernels may not correctly handle spatial padding introduced by in-place crop.
TEST(rms_gpu_test, in_place_crop_rms_spatial_split) {
    auto& engine = get_test_engine();

    // Input [1,2,3,16] bfyx. VariadicSplit on axis 2 (spatial Y) into [2, 1].
    // crop_0 covers y=[0..1] (size 2), crop_1 covers y=2 (size 1).
    // Each crop feeds RMS normalization.
    // dim_x = 16 is the minimum for the bfyx_opt kernel (requires gamma >= subgroup_size(16)).
    // force_implementations ensures bfyx_opt is selected regardless of other heuristics.
    const int64_t dim_b = 1, dim_f = 2, dim_y = 3, dim_x = 16;
    const int64_t split0 = 2, split1 = 1;
    const int64_t off_y0 = 0, off_y1 = 2;
    const float epsilon = 1e-6f;

    auto input_mem = engine.allocate_memory({ov::PartialShape{dim_b, dim_f, dim_y, dim_x},
                                             data_types::f32, format::bfyx});
    auto axis_mem = engine.allocate_memory({ov::PartialShape{}, data_types::i64, format::bfyx});
    auto splits_length_mem = engine.allocate_memory({ov::PartialShape{2}, data_types::i64, format::bfyx});
    // Gamma weights for RMS: shape [1, 1, 1, dim_x] — per-element scale on X axis
    auto gamma_mem = engine.allocate_memory({ov::PartialShape{1, 1, 1, dim_x}, data_types::f32, format::bfyx});

    const int64_t axis = 2;
    const size_t total = static_cast<size_t>(dim_b * dim_f * dim_y * dim_x);

    // Deterministic input with small values
    std::vector<float> input_data(total);
    for (size_t i = 0; i < total; i++)
        input_data[i] = static_cast<float>(i + 1);
    set_values(input_mem, input_data);
    set_values<int64_t>(axis_mem, {axis});
    set_values<int64_t>(splits_length_mem, {split0, split1});
    // Gamma = 1.0 (identity scale) for easy reference computation
    std::vector<float> gamma_data(dim_x, 1.0f);
    set_values(gamma_mem, gamma_data);

    // Prepare crop slices and compute reference outputs using rms_ref
    auto make_crop_ref = [&](int64_t split_size, int64_t y_offset) {
        auto crop_mem = engine.allocate_memory({ov::PartialShape{dim_b, dim_f, split_size, dim_x}, data_types::f32, format::bfyx});
        auto out_mem  = engine.allocate_memory({ov::PartialShape{dim_b, dim_f, split_size, dim_x}, data_types::f32, format::bfyx});
        std::vector<float> crop_data;
        for (int64_t f = 0; f < dim_f; f++)
            for (int64_t y = 0; y < split_size; y++)
                for (int64_t x = 0; x < dim_x; x++)
                    crop_data.push_back(input_data[static_cast<size_t>(f * dim_y * dim_x + (y_offset + y) * dim_x + x)]);
        set_values(crop_mem, crop_data);
        rms_ref<float>(crop_mem, gamma_mem, out_mem, epsilon);
        return out_mem;
    };
    auto output_ref_0 = make_crop_ref(split0, off_y0);
    auto output_ref_1 = make_crop_ref(split1, off_y1);

    cldnn::crop_ngraph_op_mode op_mode = cldnn::crop_ngraph_op_mode::variadic_split;
    topology topology;
    topology.add(input_layout("input", input_mem->get_layout()));
    topology.add(data("axis", axis_mem));
    topology.add(data("splits_length", splits_length_mem));
    topology.add(data("gamma", gamma_mem));
    // Branch 0: crop [1,2,2,16] -> RMS normalization
    topology.add(crop("crop_0", {input_info("input"), input_info("axis"), input_info("splits_length")},
                      tensor(1), tensor(0, 0, 0, off_y0), op_mode, 0, axis));
    topology.add(rms("rms_0", input_info("crop_0"), input_info("gamma"), epsilon));
    topology.add(reorder("output_0", input_info("rms_0"), format::bfyx, data_types::f32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));
    // Branch 1: crop [1,2,1,16] -> RMS normalization
    topology.add(crop("crop_1", {input_info("input"), input_info("axis"), input_info("splits_length")},
                      tensor(1), tensor(0, 0, 0, off_y1), op_mode, 1, axis));
    topology.add(rms("rms_1", input_info("crop_1"), input_info("gamma"), epsilon));
    topology.add(reorder("output_1", input_info("rms_1"), format::bfyx, data_types::f32,
                         std::vector<float>(), reorder_mean_mode::subtract, padding(), true));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
        {"rms_0", {format::bfyx, "rms_gpu_bfyx_opt"}},
        {"rms_1", {format::bfyx, "rms_gpu_bfyx_opt"}}
    }));
    network network(engine, topology, config);
    network.set_input_data("input", input_mem);

    auto outputs = network.execute();

    ASSERT_TRUE(network.get_primitive("crop_0")->can_be_optimized());
    ASSERT_TRUE(network.get_primitive("crop_1")->can_be_optimized());

    // Verify branch 0: crop [1,2,2,16], y-offset = 0
    auto out0_mem = outputs.at("output_0").get_memory();
    cldnn::mem_lock<float> out0(out0_mem, get_test_stream());
    cldnn::mem_lock<float> ref0(output_ref_0, get_test_stream());
    ASSERT_EQ(out0.size(), ref0.size());
    for (size_t i = 0; i < ref0.size(); i++) {
        ASSERT_NEAR(out0[i], ref0[i], 1e-4f) << "Branch 0 mismatch at index=" << i;
    }

    // Verify branch 1: crop [1,2,1,16], y-offset = 2
    auto out1_mem = outputs.at("output_1").get_memory();
    cldnn::mem_lock<float> out1(out1_mem, get_test_stream());
    cldnn::mem_lock<float> ref1(output_ref_1, get_test_stream());
    ASSERT_EQ(out1.size(), ref1.size());
    for (size_t i = 0; i < ref1.size(); i++) {
        ASSERT_NEAR(out1[i], ref1[i], 1e-4f) << "Branch 1 mismatch at index=" << i;
    }
}

// ============================================================================
// RMS with input type T and gamma type G: reference is computed in FP32 via rms_ref<T, G>.
// GPU output is compared with relative tolerance to account for native_rsqrt
// approximation in the opt kernel.
// ============================================================================
template <typename T, typename G = T>
static void run_rms_typed(const std::string& kernel_name,
                          const ov::PartialShape& in_shape,
                          bool with_gamma,
                          bool dynamic,
                          float epsilon = 1e-5f,
                          float in_min = 7.f,
                          float in_max = 100.f,
                          float abs_floor = 0.01f,
                          float rel_tol = 0.02f,
                          bool scalar_gamma = false) {
    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({in_shape, ov::element::from<T>(), format::bfyx});
    // Rank-3 input [1, C, W] normalizes over the last dim W; gamma covers W elements (or 1 if scalar).
    const size_t W = scalar_gamma ? 1 : in_shape[in_shape.size() - 1].get_length();
    memory::ptr gamma = nullptr;
    if (with_gamma)
        gamma = engine.allocate_memory({ov::PartialShape{1, static_cast<int64_t>(W)}, ov::element::from<G>(), format::bfyx});
    auto output_ref = engine.allocate_memory({in_shape, ov::element::from<T>(), format::bfyx});

    std::mt19937 rnd_gen;
    auto random_values = [&](size_t count, float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        std::vector<float> values(count);
        for (auto& value : values)
            value = dist(rnd_gen);
        return values;
    };
    const auto input_values = random_values(input->count(), in_min, in_max);
    set_values(input, std::vector<T>(input_values.begin(), input_values.end()));
    if (with_gamma) {
        const auto gamma_values = random_values(gamma->count(), 0.5f, 1.5f);
        set_values(gamma, std::vector<G>(gamma_values.begin(), gamma_values.end()));
    }

    rms_ref<T, G>(input, gamma, output_ref, epsilon);

    topology topology;
    auto input_layout_dyn =
        layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), ov::Dimension::dynamic()}, ov::element::from<T>(), format::bfyx};
    topology.add(input_layout("input", dynamic ? input_layout_dyn : input->get_layout()));
    if (with_gamma) {
        topology.add(input_layout("gamma", gamma->get_layout()));
        topology.add(rms("rms", input_info("input"), input_info("gamma"), epsilon));
    } else {
        topology.add(rms("rms", input_info("input"), epsilon));
    }

    ExecutionConfig config = get_test_default_config(engine);
    if (dynamic)
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ov::intel_gpu::ImplForcingMap forced{
        {"rms", ov::intel_gpu::ImplementationDesc{format::bfyx, kernel_name}},
    };
    config.set_property(ov::intel_gpu::force_implementations(forced));

    network network(engine, topology, config);
    network.set_input_data("input", input);
    if (with_gamma)
        network.set_input_data("gamma", gamma);

    if (dynamic) {
        auto inst = network.get_primitive("rms");
        ASSERT_TRUE(inst->get_impl() != nullptr);
        ASSERT_TRUE(inst->get_impl()->is_dynamic());
    }

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rms");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<T> output_ptr(output, get_test_stream());
    cldnn::mem_lock<T> output_ref_ptr(output_ref, get_test_stream());

    // Relative tolerance accounts for the output precision (BF16 has ~7 mantissa bits) and native_rsqrt.
    for (size_t i = 0; i < output_ref->count(); ++i) {
        float gpu_val = static_cast<float>(output_ptr[i]);
        float ref_val = static_cast<float>(output_ref_ptr[i]);
        float diff = std::abs(gpu_val - ref_val);
        float tolerance = std::max(abs_floor, std::abs(ref_val) * rel_tol);
        ASSERT_LE(diff, tolerance) << "Mismatch at i=" << i
            << " gpu=" << gpu_val << " ref=" << ref_val << " diff=" << diff;
    }
}

// BF16 RMS on the ref kernel, small rank-3 shape, with gamma
TEST(rms_gpu_test, rms_test_bf16_bfyx_ref) {
    run_rms_typed<ov::bfloat16>("rms_gpu_ref", ov::PartialShape{1, 2, 6}, /*with_gamma=*/true, /*dynamic=*/false);
}

// BF16 RMS on the ref kernel, small rank-3 shape, without gamma
TEST(rms_gpu_test, rms_test_bf16_without_gamma_ref) {
    run_rms_typed<ov::bfloat16>("rms_gpu_ref", ov::PartialShape{1, 2, 6}, /*with_gamma=*/false, /*dynamic=*/false);
}

// BF16 RMS on the opt kernel, 16-wide (subgroup-aligned), with gamma
TEST(rms_gpu_test, rms_test_bf16_bfyx_opt) {
    run_rms_typed<ov::bfloat16>("rms_gpu_bfyx_opt", ov::PartialShape{1, 2, 16}, /*with_gamma=*/true, /*dynamic=*/false);
}

// BF16 RMS on the opt kernel, 18-wide (leftovers path), with gamma
TEST(rms_gpu_test, rms_test_bf16_bfyx_opt_leftovers) {
    run_rms_typed<ov::bfloat16>("rms_gpu_bfyx_opt", ov::PartialShape{1, 2, 18}, /*with_gamma=*/true, /*dynamic=*/false);
}

// BF16 RMS on the opt kernel, 16-wide, without gamma
TEST(rms_gpu_test, rms_test_bf16_without_gamma_opt) {
    run_rms_typed<ov::bfloat16>("rms_gpu_bfyx_opt", ov::PartialShape{1, 2, 16}, /*with_gamma=*/false, /*dynamic=*/false);
}

// BF16 RMS, dynamic shape 4096-wide (auto kernel selection), with gamma
TEST(rms_gpu_test, rms_test_bf16_bfyx_opt_dyn) {
    run_rms_typed<ov::bfloat16>("rms_gpu_bfyx_opt", ov::PartialShape{2, 1, 4096}, /*with_gamma=*/true, /*dynamic=*/true);
}

// BF16 RMS, dynamic shape 3083-wide (unaligned leftovers), with gamma
TEST(rms_gpu_test, rms_test_bf16_bfyx_opt_unaligned_dyn) {
    run_rms_typed<ov::bfloat16>("rms_gpu_bfyx_opt", ov::PartialShape{2, 1, 3083}, /*with_gamma=*/true, /*dynamic=*/true);
}

TEST(rms_gpu_test, rms_test_bf16_bfyx_opt_near_zero) {
    run_rms_typed<ov::bfloat16>("rms_gpu_bfyx_opt",
                                ov::PartialShape{1, 1, 4096},
                                /*with_gamma=*/true,
                                /*dynamic=*/false,
                                /*epsilon=*/1e-5f,
                                /*in_min=*/0.001f,
                                /*in_max=*/0.003f,
                                /*abs_floor=*/0.01f,
                                /*rel_tol=*/0.05f);
}

class rms_mxfp8_dynamic_quantize_test : public ::testing::TestWithParam<std::tuple<size_t, data_types, bool>> {};

TEST_P(rms_mxfp8_dynamic_quantize_test, rms_test_bfyx_opt_mxfp8_dynamic_quantize) {
    auto& engine = get_test_engine();
    const auto& [data_size, quantization_dt, additional_fusion] = GetParam();
    const ov::Shape input_shape{1, 1, data_size};
    const auto epsilon = 1e-6f;

    auto input = engine.allocate_memory({input_shape, data_types::f16, format::bfyx});
    auto gamma = engine.allocate_memory({ov::Shape{1, 1, data_size}, data_types::f16, format::bfyx});

    std::vector<ov::float16> input_data(ov::shape_size(input_shape));
    std::vector<ov::float16> gamma_data(ov::shape_size(input_shape));
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = ov::float16(static_cast<float>(static_cast<int>(i % 127) - 63) / 16.0f);
        gamma_data[i] = ov::float16(0.75f + static_cast<float>(i % 17) / 32.0f);
    }
    set_values(input, input_data);
    set_values(gamma, gamma_data);

    dynamic_quantize::Attributes dq_config;
    dq_config.quantization_type = QuantizationType::Symmetric;
    dq_config.quantization_dt = quantization_dt;
    dq_config.scale_dt = data_types::f8e8m0;
    dq_config.zp_dt = data_types::dynamic;
    dq_config.group_sizes = {1, 1, 32};
    dq_config.scales_zp_output_order = {0, 1, 2};
    dq_config.output_storage_type = OutputStorageType::Planar;

    ov::Shape scale_shape = input_shape;
    scale_shape.back() = input_shape.back() / 32;
    // copy additional_fusion to the lambda capture as capture struct bind is cpp20 extension
    auto make_topology = [&, additional_fusion = additional_fusion]() {
        topology topology;
        topology.add(input_layout("input", input->get_layout()));
        topology.add(data("gamma", gamma));
        topology.add(rms("rms", input_info("input"), input_info("gamma"), epsilon));
        if (additional_fusion) {
            topology.add(activation("activation", input_info("rms"), activation_func::relu));
            topology.add(dynamic_quantize("dyn_quan", input_info("activation"), dq_config));
        } else {
            topology.add(dynamic_quantize("dyn_quan", input_info("rms"), dq_config));
        }
        topology.add(reorder("output_data", input_info("dyn_quan", 0), layout{input_shape, data_types::f16, format::bfyx}));
        topology.add(reorder("output_scale", input_info("dyn_quan", 1), layout{scale_shape, data_types::f16, format::bfyx}));
        return topology;
    };

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));

    network fused_network(engine, make_topology(), config);
    fused_network.set_input_data("input", input);
    auto outputs = fused_network.execute();

    auto ref_config = get_test_default_config(engine);
    ref_config.set_property(ov::intel_gpu::optimize_data(false));
    ref_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network ref_network(engine, make_topology(), ref_config);
    ref_network.set_input_data("input", input);
    auto ref_outputs = ref_network.execute();

    const auto ref_network_prims = ref_network.get_all_primitive_ids();
    const auto fused_network_prims = fused_network.get_all_primitive_ids();

	const auto fused_primitives_info = fused_network.get_primitives_info();
	const auto fused_rms_info = std::find_if(fused_primitives_info.begin(), fused_primitives_info.end(),
		[](const auto& info) { return info.original_id == "rms"; });
	ASSERT_NE(fused_rms_info, fused_primitives_info.end());
	const auto& fused_prim_ids = fused_rms_info->c_fused_ids;

    ASSERT_EQ(fused_network.get_primitive("rms")->outputs_memory_count(), 2);
    ASSERT_EQ(fused_prim_ids.size(), 1 + additional_fusion);
    ASSERT_EQ(fused_prim_ids.back(), "dyn_quan");

    ASSERT_NE(std::find(ref_network_prims.begin(), ref_network_prims.end(), "dyn_quan"), ref_network_prims.end());
    ASSERT_EQ(std::find(fused_network_prims.begin(), fused_network_prims.end(), "dyn_quan"), fused_network_prims.end());

    if (additional_fusion) {
		ASSERT_EQ(fused_prim_ids[0], "activation");
		ASSERT_NE(std::find(ref_network_prims.begin(), ref_network_prims.end(), "activation"), ref_network_prims.end());
        ASSERT_EQ(std::find(fused_network_prims.begin(), fused_network_prims.end(), "activation"), fused_network_prims.end());
    }

    auto compare_output = [&](const primitive_id& output_id) {
        auto output_mem = outputs.at(output_id).get_memory();
        auto ref_output_mem = ref_outputs.at(output_id).get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_output_ptr(ref_output_mem, get_test_stream());
        ASSERT_EQ(output_ptr.size(), ref_output_ptr.size());
        for (size_t i = 0; i < ref_output_ptr.size(); ++i) {
            ASSERT_EQ(output_ptr[i], ref_output_ptr[i]) << "Mismatch in " << output_id << " at index=" << i;
        }
    };

    compare_output("output_data");
    compare_output("output_scale");
}

INSTANTIATE_TEST_SUITE_P(rms_mxfp8,
                         rms_mxfp8_dynamic_quantize_test,
                         ::testing::Combine(::testing::Values(size_t{32}, size_t{320}, size_t{4096}),
                                            ::testing::Values(data_types::f8e4m3, data_types::f8e5m2),
                                            ::testing::Values(true, false)));

template <typename P>
class rms_gpu_mixed_gamma_type_test : public ::testing::Test {
protected:
    using input_type = typename P::first_type;
    using gamma_type = typename P::second_type;
};

// IncreasePrecisionForQwenVLMerger converts the RMS input to f32 and keeps gamma in f16
using rms_mixed_gamma_types = ::testing::Types<std::pair<float, ov::float16>,
                                               std::pair<ov::float16, float>,
                                               std::pair<ov::bfloat16, float>,
                                               std::pair<float, ov::bfloat16>,
                                               std::pair<ov::bfloat16, ov::float16>,
                                               std::pair<ov::float16, ov::bfloat16>>;
TYPED_TEST_SUITE(rms_gpu_mixed_gamma_type_test, rms_mixed_gamma_types);

TYPED_TEST(rms_gpu_mixed_gamma_type_test, bfyx_opt) {
    run_rms_typed<typename TestFixture::input_type, typename TestFixture::gamma_type>("rms_gpu_bfyx_opt",
                                                                                      ov::PartialShape{2, 1, 4096},
                                                                                      /*with_gamma=*/true,
                                                                                      /*dynamic=*/false);
}

TYPED_TEST(rms_gpu_mixed_gamma_type_test, bfyx_opt_leftovers) {
    run_rms_typed<typename TestFixture::input_type, typename TestFixture::gamma_type>("rms_gpu_bfyx_opt",
                                                                                      ov::PartialShape{1, 2, 18},
                                                                                      /*with_gamma=*/true,
                                                                                      /*dynamic=*/false);
}

TYPED_TEST(rms_gpu_mixed_gamma_type_test, bfyx_opt_dyn) {
    run_rms_typed<typename TestFixture::input_type, typename TestFixture::gamma_type>("rms_gpu_bfyx_opt",
                                                                                      ov::PartialShape{2, 1, 4096},
                                                                                      /*with_gamma=*/true,
                                                                                      /*dynamic=*/true);
}

TYPED_TEST(rms_gpu_mixed_gamma_type_test, bfyx_opt_unaligned_dyn) {
    run_rms_typed<typename TestFixture::input_type, typename TestFixture::gamma_type>("rms_gpu_bfyx_opt",
                                                                                      ov::PartialShape{2, 1, 3083},
                                                                                      /*with_gamma=*/true,
                                                                                      /*dynamic=*/true);
}

TYPED_TEST(rms_gpu_mixed_gamma_type_test, ref) {
    run_rms_typed<typename TestFixture::input_type, typename TestFixture::gamma_type>("rms_gpu_ref",
                                                                                      ov::PartialShape{1, 2, 6},
                                                                                      /*with_gamma=*/true,
                                                                                      /*dynamic=*/false);
}

TYPED_TEST(rms_gpu_mixed_gamma_type_test, bfyx_opt_scalar_gamma) {
    run_rms_typed<typename TestFixture::input_type, typename TestFixture::gamma_type>("rms_gpu_bfyx_opt",
                                                                                      ov::PartialShape{2, 1, 4096},
                                                                                      /*with_gamma=*/true,
                                                                                      /*dynamic=*/false,
                                                                                      /*epsilon=*/1e-5f,
                                                                                      /*in_min=*/7.f,
                                                                                      /*in_max=*/100.f,
                                                                                      /*abs_floor=*/0.01f,
                                                                                      /*rel_tol=*/0.02f,
                                                                                      /*scalar_gamma=*/true);
}

TYPED_TEST(rms_gpu_mixed_gamma_type_test, bfyx_opt_feature_axis) {
    run_rms_test_bfyx_feature_axis<typename TestFixture::input_type, typename TestFixture::gamma_type>("rms_gpu_bfyx_opt");
}

TYPED_TEST(rms_gpu_mixed_gamma_type_test, ref_feature_axis) {
    run_rms_test_bfyx_feature_axis<typename TestFixture::input_type, typename TestFixture::gamma_type>("rms_gpu_ref");
}

// Feature-axis RMS on fsv16-blocked tensors (b_fs_yx_fsv16 / b_fs_zyx_fsv16). Whole-fsv16-block cases are served by
// rms_gpu_fsv16 (sub-group block read/write over XBLK columns), the others by the feature-axis path of rms_gpu_bfyx_opt;
// the tiling rms_gpu_fsv16 picks is checked through the jit constants of the compiled kernel.
// A blocked input with a plain output is not covered: rms takes its output format from its input
// (calc_output_layout), so forcing a plain rms format just moves the reorder in front of rms.
namespace {

enum class rms_fsv16_gamma { per_channel, scalar, none };

struct rms_fsv16_case {
    std::string name;
    ov::Shape shape;  // [B, C, (Z,) Y, X]
    data_types dt;
    rms_fsv16_gamma gamma;
    bool fused_sum;            // eltwise sum (full-shape bias) fused into rms
    padding in_pad;            // padding of the blocked rms input
    padding out_pad;           // padding of the rms output
    bool expect_fsv16_kernel;  // rms_gpu_fsv16 selected, else rms_gpu_bfyx_opt
    int64_t expect_xblk;       // -1: don't check
    int64_t expect_fsplit;     // -1: don't check, 0: expect > 1, else exact value
    int64_t expect_cache;      // -1: don't check
};

std::string rms_fsv16_jit_value(const std::string& jit, const std::string& name) {
    const std::string key = "#define " + name + " ";
    const auto pos = jit.find(key);
    if (pos == std::string::npos) {
        return {};
    }
    const auto begin = pos + key.size();
    return jit.substr(begin, jit.find_first_of(" \n\r\\", begin) - begin);
}

int64_t rms_fsv16_jit_int(const std::string& jit, const std::string& name) {
    const auto value = rms_fsv16_jit_value(jit, name);
    return value.empty() ? -1 : std::stoll(value);
}

template <typename T>
void run_rms_fsv16_feature_axis(const rms_fsv16_case& p) {
    auto& engine = get_test_engine();
    const bool is_5d = p.shape.size() == 5;
    const auto plain_fmt = is_5d ? format::bfzyx : format::bfyx;
    const auto blocked_fmt = is_5d ? format::b_fs_zyx_fsv16 : format::b_fs_yx_fsv16;
    const size_t batch_size = p.shape[0];
    const size_t channels = p.shape[1];
    const size_t spatial = ov::shape_size(p.shape) / (batch_size * channels);
    constexpr float epsilon = 1e-5f;

    uint32_t random_state = 0x2468ace1u + static_cast<uint32_t>(ov::shape_size(p.shape));
    auto next_unit = [&]() {
        random_state = random_state * 1664525u + 1013904223u;
        return static_cast<float>(random_state >> 8) / static_cast<float>(1u << 24);
    };

    std::vector<T> input_values(ov::shape_size(p.shape));
    for (auto& v : input_values) {
        v = static_cast<T>((next_unit() * 2.0f - 1.0f) * 3.0f);
    }
    const size_t gamma_size = p.gamma == rms_fsv16_gamma::scalar ? 1 : channels;
    std::vector<T> gamma_values(gamma_size);
    for (auto& v : gamma_values) {
        v = static_cast<T>(0.25f + next_unit() * 1.75f);
    }
    std::vector<T> bias_values(p.fused_sum ? input_values.size() : 0);
    for (auto& v : bias_values) {
        v = static_cast<T>(next_unit() * 2.0f - 1.0f);
    }

    // Reference on the plain [B, C, S] view, computed in double from the (rounded) host values.
    std::vector<float> expected(input_values.size());
    for (size_t b = 0; b < batch_size; ++b) {
        for (size_t s = 0; s < spatial; ++s) {
            double sum_squares = 0.0;
            for (size_t c = 0; c < channels; ++c) {
                const double v = static_cast<float>(input_values[(b * channels + c) * spatial + s]);
                sum_squares += v * v;
            }
            const double inv_rms = 1.0 / std::sqrt(sum_squares / channels + epsilon);
            for (size_t c = 0; c < channels; ++c) {
                const size_t idx = (b * channels + c) * spatial + s;
                double g = 1.0;
                if (p.gamma != rms_fsv16_gamma::none) {
                    g = static_cast<float>(gamma_values[p.gamma == rms_fsv16_gamma::scalar ? 0 : c]);
                }
                double r = static_cast<float>(input_values[idx]) * inv_rms * g;
                if (p.fused_sum) {
                    r += static_cast<float>(bias_values[idx]);
                }
                expected[idx] = static_cast<float>(r);
            }
        }
    }

    auto input = engine.allocate_memory({ov::PartialShape(p.shape), p.dt, plain_fmt});
    set_values(input, input_values);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(reorder("input_blocked", input_info("input"), layout{ov::PartialShape(p.shape), p.dt, blocked_fmt, p.in_pad}));
    std::shared_ptr<rms> rms_prim;
    if (p.gamma == rms_fsv16_gamma::none) {
        rms_prim = std::make_shared<rms>("rms", input_info("input_blocked"), epsilon, 1);
    } else {
        auto gamma = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(gamma_size)}, p.dt, format::bfyx});
        set_values(gamma, gamma_values);
        topology.add(data("gamma", gamma));
        rms_prim = std::make_shared<rms>("rms", input_info("input_blocked"), input_info("gamma"), epsilon, 1);
    }
    rms_prim->output_paddings = {p.out_pad};
    topology.add_primitive(rms_prim);
    std::string last = "rms";
    if (p.fused_sum) {
        auto bias = engine.allocate_memory({ov::PartialShape(p.shape), p.dt, plain_fmt});
        set_values(bias, bias_values);
        topology.add(data("bias", bias));
        topology.add(eltwise("sum", {input_info("rms"), input_info("bias")}, eltwise_mode::sum, p.dt));
        last = "sum";
    }
    topology.add(reorder("output", input_info(last), plain_fmt, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"rms", {blocked_fmt, ""}}}));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto inst = network.get_primitive("rms");
    auto impl = inst->get_impl();
    ASSERT_NE(impl, nullptr);
    ASSERT_EQ(impl->get_kernel_name(), p.expect_fsv16_kernel ? "rms_gpu_fsv16" : "rms_gpu_bfyx_opt");
    const auto& node = inst->get_node();
    const auto in_layout = node.get_input_layout(0);
    const auto out_layout = node.get_output_layout(0);
    ASSERT_EQ(in_layout.format, blocked_fmt) << in_layout.to_short_string();
    ASSERT_EQ(out_layout.format, blocked_fmt) << out_layout.to_short_string();
    ASSERT_EQ(in_layout.data_padding, p.in_pad) << in_layout.to_short_string();
    ASSERT_EQ(out_layout.data_padding, p.out_pad) << out_layout.to_short_string();
    ASSERT_EQ(node.has_fused_primitives(), p.fused_sum);

    std::string jit;
    auto source_impl = node.type()->create_impl(node);
    ASSERT_NE(source_impl, nullptr);
    for (const auto& source : source_impl->get_kernels_source()) {
        if (source) {
            jit += source->jit;
        }
    }
    ASSERT_FALSE(jit.empty());
    if (p.expect_xblk >= 0) {
        EXPECT_EQ(rms_fsv16_jit_int(jit, "XBLK"), p.expect_xblk);
    }
    if (p.expect_fsplit > 0) {
        EXPECT_EQ(rms_fsv16_jit_int(jit, "FSPLIT"), p.expect_fsplit);
    } else if (p.expect_fsplit == 0) {
        EXPECT_GT(rms_fsv16_jit_int(jit, "FSPLIT"), 1);
    }
    if (p.expect_cache >= 0) {
        EXPECT_EQ(rms_fsv16_jit_int(jit, "CACHE_INPUT"), p.expect_cache);
    }

    auto outputs = network.execute();
    if (p.fused_sum) {
        ASSERT_EQ(network.get_executed_primitives().count("sum"), 0);
    }
    auto output = outputs.at("output").get_memory();
    ASSERT_EQ(output->get_layout().format, plain_fmt);
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    ASSERT_EQ(output_ptr.size(), expected.size());
    const bool is_f32 = p.dt == data_types::f32;
    const bool is_bf16 = p.dt == data_types::bf16;
    const float abs_tol = is_f32 ? 1e-4f : (is_bf16 ? 3e-2f : 1e-2f);
    const float rel_tol = is_f32 ? 1e-5f : (is_bf16 ? 1.6e-2f : 4e-3f);
    size_t failures = 0;
    for (size_t i = 0; i < expected.size() && failures < 10; ++i) {
        const float tol = abs_tol + rel_tol * std::fabs(expected[i]);
        if (!std::isfinite(output_ptr[i]) || std::fabs(output_ptr[i] - expected[i]) > tol) {
            ++failures;
            ADD_FAILURE() << "index=" << i << " got=" << output_ptr[i] << " expected=" << expected[i];
        }
    }
}

const padding no_pad{};
const padding pad_4d_in({0, 0, 1, 2}, {0, 0, 2, 1});
const padding pad_4d_out({0, 0, 2, 1}, {0, 0, 1, 3});
const padding pad_5d_in({0, 0, 1, 1, 2}, {0, 0, 0, 2, 1});
const padding pad_5d_out({0, 0, 0, 1, 1}, {0, 0, 1, 0, 2});

// Tiling (get_fsv16_tiling): XBLK = largest of 8/4/2/1 dividing X; FSPLIT grows while blocks per sub-group * XBLK > 64
// or tiles * FSPLIT < 32 * EUs (capped at 16 and F/16); CACHE_INPUT = blocks per sub-group * XBLK <= 64.
const std::vector<rms_fsv16_case> rms_fsv16_cases = {
    // clang-format off
    // name                         shape                     dt              gamma                         fused  in_pad     out_pad     fsv16  xblk fsplit cache
    {"f32_4d_xblk8",                {2, 32, 3, 8},            data_types::f32, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  8,   -1,  1},
    {"f16_4d_xblk4",                {1, 48, 5, 4},            data_types::f16, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  4,   -1,  1},
    {"f32_4d_xblk2",                {1, 32, 2, 6},            data_types::f32, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  2,   -1,  1},
    {"f16_4d_xblk1",                {2, 16, 3, 3},            data_types::f16, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  1,    1,  1},
    {"f16_5d_xblk8",                {1, 32, 2, 3, 8},         data_types::f16, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  8,   -1,  1},
    {"f32_5d_xblk1",                {1, 48, 2, 2, 3},         data_types::f32, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  1,   -1,  1},
    {"f16_4d_fsplit",               {1, 256, 1, 2},           data_types::f16, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  2,    0,  1},
    {"f32_5d_fsplit",               {1, 128, 1, 1, 4},        data_types::f32, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  4,    0,  1},
    {"f16_4d_no_cache",             {1, 4096, 1, 8},          data_types::f16, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  8,   16,  0},
    {"f32_5d_no_cache",             {1, 4096, 1, 1, 8},       data_types::f32, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     true,  8,   16,  0},
    {"f16_4d_scalar_gamma",         {1, 64, 2, 4},            data_types::f16, rms_fsv16_gamma::scalar,      false, no_pad,    no_pad,     true,  4,   -1,  1},
    {"f32_5d_scalar_gamma",         {1, 32, 2, 2, 6},         data_types::f32, rms_fsv16_gamma::scalar,      false, no_pad,    no_pad,     true,  2,   -1,  1},
    {"f32_4d_no_gamma",             {1, 32, 3, 8},            data_types::f32, rms_fsv16_gamma::none,        false, no_pad,    no_pad,     true,  8,   -1,  1},
    {"f16_5d_no_gamma",             {1, 16, 2, 2, 4},         data_types::f16, rms_fsv16_gamma::none,        false, no_pad,    no_pad,     true,  4,    1,  1},
    {"f16_4d_fused_sum",            {1, 32, 3, 8},            data_types::f16, rms_fsv16_gamma::per_channel, true,  no_pad,    no_pad,     true,  8,   -1,  1},
    {"f32_5d_fused_sum_xblk2",      {1, 48, 2, 2, 6},         data_types::f32, rms_fsv16_gamma::per_channel, true,  no_pad,    no_pad,     true,  2,   -1,  1},
    {"f16_4d_in_out_pad",           {1, 32, 3, 8},            data_types::f16, rms_fsv16_gamma::per_channel, false, pad_4d_in, pad_4d_out, true,  8,   -1,  1},
    {"f32_4d_in_pad_xblk1",         {1, 32, 3, 5},            data_types::f32, rms_fsv16_gamma::per_channel, false, pad_4d_in, no_pad,     true,  1,   -1,  1},
    {"f32_5d_in_out_pad",           {1, 32, 2, 3, 4},         data_types::f32, rms_fsv16_gamma::per_channel, false, pad_5d_in, pad_5d_out, true,  4,   -1,  1},
    // F % 16 != 0: generic feature-axis path on the blocked layout
    {"f16_4d_generic_f24",          {1, 24, 3, 8},            data_types::f16, rms_fsv16_gamma::per_channel, false, no_pad,    no_pad,     false, -1,  -1, -1},
    {"f32_5d_generic_f40_fused",    {1, 40, 2, 2, 4},         data_types::f32, rms_fsv16_gamma::per_channel, true,  no_pad,    no_pad,     false, -1,  -1, -1},
    {"bf16_4d_xblk8",               {1, 32, 3, 8},            data_types::bf16, rms_fsv16_gamma::per_channel, false, no_pad,   no_pad,     true,  8,   -1,  1},
    {"bf16_5d_no_gamma",            {1, 16, 2, 2, 4},         data_types::bf16, rms_fsv16_gamma::none,        false, no_pad,   no_pad,     true,  4,    1,  1},
    {"bf16_4d_scalar_gamma_fsplit", {1, 256, 1, 2},           data_types::bf16, rms_fsv16_gamma::scalar,      false, no_pad,   no_pad,     true,  2,    0,  1},
    {"bf16_4d_fused_sum_in_out_pad",{1, 32, 3, 8},            data_types::bf16, rms_fsv16_gamma::per_channel, true,  pad_4d_in, pad_4d_out, true, 8,   -1,  1},
    {"bf16_4d_no_cache",            {1, 4096, 1, 8},          data_types::bf16, rms_fsv16_gamma::per_channel, false, no_pad,   no_pad,     true,  8,   16,  0},
    {"bf16_5d_fused_sum_xblk2",     {1, 48, 2, 2, 6},         data_types::bf16, rms_fsv16_gamma::per_channel, true,  no_pad,   no_pad,     true,  2,   -1,  1},
    {"bf16_4d_generic_f24",         {1, 24, 3, 8},            data_types::bf16, rms_fsv16_gamma::per_channel, false, no_pad,   no_pad,     false, -1,  -1, -1},
    // clang-format on
};

}  // namespace

class rms_gpu_fsv16_feature_axis_test : public ::testing::TestWithParam<rms_fsv16_case> {};

TEST_P(rms_gpu_fsv16_feature_axis_test, feature_axis) {
    const auto& p = GetParam();
    if (p.dt == data_types::f16) {
        run_rms_fsv16_feature_axis<ov::float16>(p);
    } else if (p.dt == data_types::bf16) {
        run_rms_fsv16_feature_axis<ov::bfloat16>(p);
    } else {
        run_rms_fsv16_feature_axis<float>(p);
    }
}

INSTANTIATE_TEST_SUITE_P(rms_gpu_fsv16,
                         rms_gpu_fsv16_feature_axis_test,
                         ::testing::ValuesIn(rms_fsv16_cases),
                         [](const ::testing::TestParamInfo<rms_fsv16_case>& info) {
                             return info.param.name;
                         });

namespace {

bool gpu_in_core(ov::Core& core) {
    std::vector<std::string> devices;
    try {
        devices = core.get_available_devices();
    } catch (...) {
    }
    return std::any_of(devices.begin(), devices.end(), [](const std::string& dev) {
        return dev.rfind("GPU", 0) == 0;
    });
}

}  // namespace

// End-to-end GPU compilation & execution check: 6D decomposed Power(0.5) RMSNorm stays decomposed because GPU RMS
// supports only up to 5D layouts (bfyx / bfzyx).
TEST(rms_gpu_test, power_half_rank_six_rms_stays_decomposed_on_gpu) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    constexpr size_t norm_hidden = 64;
    constexpr float norm_eps = 1e-5F;

    std::vector<float> gamma_f32(norm_hidden, 1.25F);
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 2, 2, 2, 4, norm_hidden});
    auto sq = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, {1}, {2.0F}));
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {5});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(sq, axes, true);
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, {1}, {norm_eps}));
    auto pow_half = std::make_shared<ov::op::v1::Power>(add_eps, ov::op::v0::Constant::create(ov::element::f32, {1}, {0.5F}));
    auto rsqrt = std::make_shared<ov::op::v1::Power>(pow_half, ov::op::v0::Constant::create(ov::element::f32, {1}, {-1.0F}));
    auto mul_x = std::make_shared<ov::op::v1::Multiply>(x, rsqrt);
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, {norm_hidden}, gamma_f32);
    auto out = std::make_shared<ov::op::v1::Multiply>(mul_x, gamma);
    auto ov_model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});

    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled = core.compile_model(ov_model, tests::get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f32)));

    auto runtime_model = compiled.get_runtime_model();
    bool found_rms = false;
    for (const auto& op : runtime_model->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        auto it = rt.find("layerType");
        if (it != rt.end() && it->second.is<std::string>()) {
            const auto& layer_type = it->second.as<std::string>();
            if (layer_type == "rms" || layer_type == "RMS") {
                found_rms = true;
            }
        }
    }
    EXPECT_FALSE(found_rms) << "Expected 6D RMSNorm to remain decomposed on GPU";

    auto req = compiled.create_infer_request();
    std::vector<float> input_vals(ov::shape_size(ov::Shape{2, 2, 2, 2, 4, norm_hidden}), 2.0F);
    req.set_input_tensor(0, ov::Tensor(ov::element::f32, {2, 2, 2, 2, 4, norm_hidden}, input_vals.data()));
    ASSERT_NO_THROW(req.infer());
    const float* actual = req.get_output_tensor(0).data<const float>();
    const float expected_val = 2.0F / std::sqrt(4.0F + norm_eps) * 1.25F;
    EXPECT_NEAR(actual[0], expected_val, 1e-3F);
}

// End-to-end GPU execution check: decomposed Power(0.5) RMSNorm with large finite inputs (400..1700, where
// x^2 > 65504 overflows FP16 if left unfused) fuses to RMS and executes in FP32 accumulation without Inf/NaN.
TEST(rms_gpu_test, power_half_decomposed_rms_fuses_to_rms) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    constexpr size_t seq_len = 4;
    constexpr size_t norm_hidden = 1024;
    constexpr float norm_eps = 1e-5F;

    std::vector<float> gamma_f32(norm_hidden);
    std::vector<ov::bfloat16> gamma_bf16(norm_hidden);
    for (size_t i = 0; i < norm_hidden; ++i) {
        gamma_f32[i] = 0.75F + 0.5F * static_cast<float>(i % 7) / 6.0F;
        gamma_bf16[i] = ov::bfloat16(gamma_f32[i]);
    }

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::bf16, ov::PartialShape{1, -1, norm_hidden});
    auto sq = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::bf16, {1}, {2.0F}));
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {2});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(sq, axes, true);
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::bf16, {1}, {norm_eps}));
    auto pow_half = std::make_shared<ov::op::v1::Power>(add_eps, ov::op::v0::Constant::create(ov::element::bf16, {1}, {0.5F}));
    auto rsqrt = std::make_shared<ov::op::v1::Power>(pow_half, ov::op::v0::Constant::create(ov::element::bf16, {1}, {-1.0F}));
    auto mul_x = std::make_shared<ov::op::v1::Multiply>(x, rsqrt);
    auto gamma = ov::op::v0::Constant::create(ov::element::bf16, {1, 1, norm_hidden}, gamma_bf16);
    auto mul_gamma = std::make_shared<ov::op::v1::Multiply>(mul_x, gamma);
    auto out_f32 = std::make_shared<ov::op::v0::Convert>(mul_gamma, ov::element::f32);
    auto ov_model = std::make_shared<ov::Model>(ov::OutputVector{out_f32}, ov::ParameterVector{x});

    auto compiled = core.compile_model(ov_model, tests::get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f16));
    auto runtime_model = compiled.get_runtime_model();
    bool found_rms = false;
    bool found_reduce_mean = false;
    for (const auto& op : runtime_model->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        auto it = rt.find("layerType");
        if (it != rt.end() && it->second.is<std::string>()) {
            const auto& layer_type = it->second.as<std::string>();
            if (layer_type == "rms" || layer_type == "RMS") {
                found_rms = true;
            } else if (layer_type == "ReduceMean" || layer_type == "Reduce") {
                found_reduce_mean = true;
            }
        }
    }
    EXPECT_TRUE(found_rms) << "Expected decomposed Power(0.5) RMSNorm to fuse into a GPU RMS primitive";
    EXPECT_FALSE(found_reduce_mean) << "Expected ReduceMean to be fused into RMS";

    std::vector<ov::bfloat16> in_bf16(seq_len * norm_hidden);
    std::vector<float> expected(seq_len * norm_hidden);
    const float row_scales[seq_len] = {408.0F, 900.0F, 1400.0F, 1700.0F};
    for (size_t s = 0; s < seq_len; ++s) {
        float sum_sq = 0.0F;
        for (size_t i = 0; i < norm_hidden; ++i) {
            const float sign = (i % 2 == 0) ? 1.0F : -1.0F;
            const float v = sign * row_scales[s] * (0.5F + 0.5F * static_cast<float>(i % 16) / 15.0F);
            in_bf16[s * norm_hidden + i] = ov::bfloat16(v);
            const float v_q = static_cast<float>(in_bf16[s * norm_hidden + i]);
            sum_sq += v_q * v_q;
        }
        const float inv_rms = 1.0F / std::sqrt(sum_sq / static_cast<float>(norm_hidden) + norm_eps);
        for (size_t i = 0; i < norm_hidden; ++i) {
            const float v_q = static_cast<float>(in_bf16[s * norm_hidden + i]);
            expected[s * norm_hidden + i] = v_q * inv_rms * static_cast<float>(gamma_bf16[i]);
        }
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, ov::Tensor(ov::element::bf16, {1, seq_len, norm_hidden}, in_bf16.data()));
    req.infer();
    const float* actual = req.get_output_tensor(0).data<const float>();
    for (size_t idx = 0; idx < expected.size(); ++idx) {
        ASSERT_TRUE(std::isfinite(actual[idx])) << "Non-finite output at index " << idx;
        EXPECT_NEAR(actual[idx], expected[idx], 2e-2F) << "Mismatch at index " << idx;
    }
}

// End-to-end GPU numerical check: last-axis Power(0.5) RMSNorm with row-varying gamma ({2, 1} and {2, 2})
// leaves the broadcast Multiply outside GPU RMS so per-row scaling is preserved accurately.
TEST(rms_gpu_test, power_half_nonuniform_row_gamma_preserves_numerical_accuracy) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    constexpr float norm_eps = 1e-5F;
    const std::vector<float> input_vals = {1.0F, 3.0F, 2.0F, 4.0F};

    auto run_case = [&](const ov::Shape& gamma_shape, const std::vector<float>& gamma_vals) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 2});
        auto sq = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, {1}, {2.0F}));
        auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(sq, axes, true);
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, {1}, {norm_eps}));
        auto pow_half = std::make_shared<ov::op::v1::Power>(add_eps, ov::op::v0::Constant::create(ov::element::f32, {1}, {0.5F}));
        auto rsqrt = std::make_shared<ov::op::v1::Power>(pow_half, ov::op::v0::Constant::create(ov::element::f32, {1}, {-1.0F}));
        auto mul_x = std::make_shared<ov::op::v1::Multiply>(x, rsqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32, gamma_shape, gamma_vals);
        auto out = std::make_shared<ov::op::v1::Multiply>(mul_x, gamma);
        auto ov_model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});

        auto compiled = core.compile_model(ov_model, tests::get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f32));
        auto req = compiled.create_infer_request();
        std::vector<float> in_buf = input_vals;
        req.set_input_tensor(0, ov::Tensor(ov::element::f32, {2, 2}, in_buf.data()));
        req.infer();
        const float* actual = req.get_output_tensor(0).data<const float>();

        for (size_t r = 0; r < 2; ++r) {
            const float x0 = input_vals[r * 2];
            const float x1 = input_vals[r * 2 + 1];
            const float inv_rms = 1.0F / std::sqrt(0.5F * (x0 * x0 + x1 * x1) + norm_eps);
            for (size_t c = 0; c < 2; ++c) {
                const float g = gamma_shape[1] == 1 ? gamma_vals[r] : gamma_vals[r * 2 + c];
                const float expected = input_vals[r * 2 + c] * inv_rms * g;
                EXPECT_NEAR(actual[r * 2 + c], expected, 1e-4F)
                    << "Mismatch at (" << r << ", " << c << ") for gamma shape " << gamma_shape;
            }
        }
    };

    run_case({2, 1}, {2.0F, 3.0F});
    run_case({2, 2}, {2.0F, 4.0F, 3.0F, 5.0F});
}

// End-to-end GPU pipeline regression: Multiply(scalar_gamma, normalized_x) with scalar gamma as input 0
// must compile and execute cleanly without accessing an empty shape vector in the RMSFusionMatcher callback.
TEST(rms_gpu_test, power_half_scalar_gamma_as_first_multiply_input) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    constexpr size_t norm_hidden = 16;
    constexpr float norm_eps = 1e-5F;
    constexpr float scalar_scale = 2.5F;

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, norm_hidden});
    auto sq = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, {1}, {2.0F}));
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(sq, axes, true);
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, {1}, {norm_eps}));
    auto pow_half = std::make_shared<ov::op::v1::Power>(add_eps, ov::op::v0::Constant::create(ov::element::f32, {1}, {0.5F}));
    auto rsqrt = std::make_shared<ov::op::v1::Power>(pow_half, ov::op::v0::Constant::create(ov::element::f32, {1}, {-1.0F}));
    auto mul_x = std::make_shared<ov::op::v1::Multiply>(x, rsqrt);
    auto scalar_gamma = ov::op::v0::Constant::create(ov::element::f32, {}, {scalar_scale});
    auto out = std::make_shared<ov::op::v1::Multiply>(scalar_gamma, mul_x);
    auto ov_model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});

    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled = core.compile_model(ov_model, tests::get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f32)));

    auto runtime_model = compiled.get_runtime_model();
    bool found_rms = false;
    for (const auto& op : runtime_model->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        auto it = rt.find("layerType");
        if (it != rt.end() && it->second.is<std::string>()) {
            const auto& layer_type = it->second.as<std::string>();
            if (layer_type == "rms" || layer_type == "RMS") {
                found_rms = true;
            }
        }
    }
    EXPECT_TRUE(found_rms) << "Expected scalar-gamma Power(0.5) RMSNorm to fuse into a GPU RMS primitive";

    std::vector<float> input_vals(2 * norm_hidden);
    for (size_t i = 0; i < input_vals.size(); ++i) {
        input_vals[i] = static_cast<float>(i % 5) - 2.0F;
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, ov::Tensor(ov::element::f32, {2, norm_hidden}, input_vals.data()));
    ASSERT_NO_THROW(req.infer());
    const float* actual = req.get_output_tensor(0).data<const float>();

    for (size_t r = 0; r < 2; ++r) {
        float sum_sq = 0.0F;
        for (size_t c = 0; c < norm_hidden; ++c) {
            const float v = input_vals[r * norm_hidden + c];
            sum_sq += v * v;
        }
        const float inv_rms = 1.0F / std::sqrt(sum_sq / static_cast<float>(norm_hidden) + norm_eps);
        for (size_t c = 0; c < norm_hidden; ++c) {
            const float expected = input_vals[r * norm_hidden + c] * inv_rms * scalar_scale;
            EXPECT_NEAR(actual[r * norm_hidden + c], expected, 1e-4F);
        }
    }
}

// End-to-end GPU semantic regression: standalone Power(-0.0, 0.5) must return +0.0 (not -0.0 from Sqrt),
// so Divide(1.0, Power(-0.0, 0.5)) produces +inf rather than -inf.
TEST(rms_gpu_test, power_half_negative_zero_preserves_positive_infinity) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
    auto pow_half = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, {1}, {0.5F}));
    auto inv = std::make_shared<ov::op::v1::Divide>(ov::op::v0::Constant::create(ov::element::f32, {1}, {1.0F}), pow_half);
    auto ov_model = std::make_shared<ov::Model>(ov::OutputVector{inv}, ov::ParameterVector{x});

    auto compiled = core.compile_model(ov_model, tests::get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f32));
    auto req = compiled.create_infer_request();
    std::vector<float> input_vals = {-0.0F, -0.0F, 4.0F, +0.0F};
    req.set_input_tensor(0, ov::Tensor(ov::element::f32, {1, 4}, input_vals.data()));
    req.infer();

    const float* actual = req.get_output_tensor(0).data<const float>();
    EXPECT_TRUE(std::isinf(actual[0]) && !std::signbit(actual[0])) << "Expected +inf for 1/pow(-0.0, 0.5), got " << actual[0];
    EXPECT_TRUE(std::isinf(actual[1]) && !std::signbit(actual[1])) << "Expected +inf for 1/pow(-0.0, 0.5), got " << actual[1];
    EXPECT_NEAR(actual[2], 0.5F, 1e-5F);
    EXPECT_TRUE(std::isinf(actual[3]) && !std::signbit(actual[3])) << "Expected +inf for 1/pow(+0.0, 0.5), got " << actual[3];
}

// End-to-end GPU numerical regression: last-axis ReduceMean with keep_dims=false whose reduced dimension is not
// restored (or reshaped into column broadcasting {1, 2}) broadcasts the denominator by column rather than by row,
// so it must stay decomposed instead of fusing into GPU RMS.
TEST(rms_gpu_test, power_half_keep_dims_false_unrestored_stays_decomposed_on_gpu) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    constexpr float norm_eps = 1e-5F;
    const std::vector<float> input_vals = {1.0F, 3.0F, 2.0F, 4.0F};
    // Row 0 mean = (1 + 9) / 2 = 5; Row 1 mean = (4 + 16) / 2 = 10.
    // Unrestored denominator [sqrt(5 + eps), sqrt(10 + eps)] broadcasts by column across {2, 2}.
    const float denom_col0 = std::sqrt(5.0F + norm_eps);
    const float denom_col1 = std::sqrt(10.0F + norm_eps);
    const std::vector<float> expected = {
        1.0F / denom_col0,
        3.0F / denom_col1,
        2.0F / denom_col0,
        4.0F / denom_col1,
    };

    auto run_case = [&](bool with_column_reshape) {
        auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 2});
        auto sq = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, {1}, {2.0F}));
        auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {1});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(sq, axes, false);
        auto add_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, {1}, {norm_eps}));
        std::shared_ptr<ov::Node> variance = add_eps;
        if (with_column_reshape) {
            variance = std::make_shared<ov::op::v1::Reshape>(
                add_eps,
                ov::op::v0::Constant::create(ov::element::i64, {2}, {1, 2}),
                false);
        }
        auto pow_half = std::make_shared<ov::op::v1::Power>(variance, ov::op::v0::Constant::create(ov::element::f32, {1}, {0.5F}));
        auto rsqrt = std::make_shared<ov::op::v1::Power>(pow_half, ov::op::v0::Constant::create(ov::element::f32, {1}, {-1.0F}));
        auto mul_x = std::make_shared<ov::op::v1::Multiply>(x, rsqrt);
        auto gamma = ov::op::v0::Constant::create(ov::element::f32, {2}, {1.0F, 1.0F});
        auto out = std::make_shared<ov::op::v1::Multiply>(mul_x, gamma);
        auto ov_model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});

        auto compiled = core.compile_model(ov_model, tests::get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f32));
        auto runtime_model = compiled.get_runtime_model();
        bool found_rms = false;
        for (const auto& op : runtime_model->get_ordered_ops()) {
            const auto& rt = op->get_rt_info();
            auto it = rt.find("layerType");
            if (it != rt.end() && it->second.is<std::string>()) {
                const auto& layer_type = it->second.as<std::string>();
                if (layer_type == "rms" || layer_type == "RMS") {
                    found_rms = true;
                }
            }
        }
        EXPECT_FALSE(found_rms) << "Expected keep_dims=false unrestored denominator not to fuse into GPU RMS"
                                << " (with_column_reshape=" << with_column_reshape << ")";

        auto req = compiled.create_infer_request();
        std::vector<float> in_buf = input_vals;
        req.set_input_tensor(0, ov::Tensor(ov::element::f32, {2, 2}, in_buf.data()));
        req.infer();
        const float* actual = req.get_output_tensor(0).data<const float>();
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(actual[i], expected[i], 1e-4F)
                << "Mismatch at index " << i << " (with_column_reshape=" << with_column_reshape << ")";
        }
    };

    run_case(/*with_column_reshape=*/false);
    run_case(/*with_column_reshape=*/true);
}

// End-to-end GPU regression: a rank-expanding gamma Multiply after RMS must keep its higher-rank output
// shape instead of being fused as a post-op into the lower-rank RMS primitive, while the inner RMS still fuses.
TEST(rms_gpu_test, power_half_rank_expanding_gamma_preserves_shape_and_accuracy) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    constexpr size_t norm_hidden = 64;
    constexpr float norm_eps = 1e-5F;
    const ov::Shape in_shape{1, 2, 2, norm_hidden};
    const ov::Shape gamma_shape{1, 1, 1, 1, norm_hidden};
    const ov::Shape expected_out_shape{1, 1, 2, 2, norm_hidden};

    std::vector<float> gamma_vals(norm_hidden);
    for (size_t i = 0; i < norm_hidden; ++i) {
        gamma_vals[i] = 0.5F + static_cast<float>(i % 7) * 0.25F;
    }

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, in_shape);
    auto sq = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, {1}, {2.0F}));
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(sq, axes, true);
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, {1}, {norm_eps}));
    auto pow_half = std::make_shared<ov::op::v1::Power>(add_eps, ov::op::v0::Constant::create(ov::element::f32, {1}, {0.5F}));
    auto rsqrt = std::make_shared<ov::op::v1::Power>(pow_half, ov::op::v0::Constant::create(ov::element::f32, {1}, {-1.0F}));
    auto mul_x = std::make_shared<ov::op::v1::Multiply>(x, rsqrt);
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, gamma_shape, gamma_vals);
    auto out = std::make_shared<ov::op::v1::Multiply>(mul_x, gamma);
    auto ov_model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});

    auto compiled = core.compile_model(ov_model, tests::get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f32));
    auto runtime_model = compiled.get_runtime_model();
    bool found_rms = false;
    for (const auto& op : runtime_model->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        auto it = rt.find("layerType");
        if (it != rt.end() && it->second.is<std::string>()) {
            const auto& layer_type = it->second.as<std::string>();
            if (layer_type == "rms" || layer_type == "RMS") {
                found_rms = true;
            }
        }
    }
    EXPECT_TRUE(found_rms) << "Expected inner Power(0.5) RMSNorm to fuse into a GPU RMS primitive";

    std::vector<float> input_vals(ov::shape_size(in_shape));
    for (size_t i = 0; i < input_vals.size(); ++i) {
        input_vals[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.75F;
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(0, ov::Tensor(ov::element::f32, in_shape, input_vals.data()));
    ASSERT_NO_THROW(req.infer());

    const auto out_tensor = req.get_output_tensor(0);
    ASSERT_EQ(out_tensor.get_shape(), expected_out_shape);
    const float* actual = out_tensor.data<const float>();

    const size_t num_rows = ov::shape_size(in_shape) / norm_hidden;
    for (size_t r = 0; r < num_rows; ++r) {
        float sum_sq = 0.0F;
        for (size_t c = 0; c < norm_hidden; ++c) {
            const float v = input_vals[r * norm_hidden + c];
            sum_sq += v * v;
        }
        const float inv_rms = 1.0F / std::sqrt(sum_sq / static_cast<float>(norm_hidden) + norm_eps);
        for (size_t c = 0; c < norm_hidden; ++c) {
            const float expected = input_vals[r * norm_hidden + c] * inv_rms * gamma_vals[c];
            EXPECT_NEAR(actual[r * norm_hidden + c], expected, 1e-4F) << "Mismatch at row=" << r << " col=" << c;
        }
    }
}

// End-to-end GPU regression: gamma expanding the normalized axis ({2, 1} * {4} -> {2, 4}) leaves Multiply
// outside RMS and preserves the expanded output shape and numerical values.
TEST(rms_gpu_test, power_half_gamma_expands_normalized_axis_preserves_shape_and_accuracy) {
    ov::Core core;
    if (!gpu_in_core(core)) {
        GTEST_SKIP() << "GPU plugin is not available in ov::Core";
    }

    constexpr float norm_eps = 1e-5F;
    const std::vector<float> input_vals = {2.0F, -3.0F};
    const std::vector<float> gamma_vals = {1.0F, 2.0F, 3.0F, 4.0F};

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 1});
    auto sq = std::make_shared<ov::op::v1::Power>(x, ov::op::v0::Constant::create(ov::element::f32, {1}, {2.0F}));
    auto axes = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(sq, axes, true);
    auto add_eps = std::make_shared<ov::op::v1::Add>(mean, ov::op::v0::Constant::create(ov::element::f32, {1}, {norm_eps}));
    auto pow_half = std::make_shared<ov::op::v1::Power>(add_eps, ov::op::v0::Constant::create(ov::element::f32, {1}, {0.5F}));
    auto rsqrt = std::make_shared<ov::op::v1::Power>(pow_half, ov::op::v0::Constant::create(ov::element::f32, {1}, {-1.0F}));
    auto mul_x = std::make_shared<ov::op::v1::Multiply>(x, rsqrt);
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, {4}, gamma_vals);
    auto out = std::make_shared<ov::op::v1::Multiply>(mul_x, gamma);
    auto ov_model = std::make_shared<ov::Model>(ov::OutputVector{out}, ov::ParameterVector{x});

    auto compiled = core.compile_model(ov_model, tests::get_engine_gpu_device_name(), ov::hint::inference_precision(ov::element::f32));
    auto req = compiled.create_infer_request();
    std::vector<float> in_buf = input_vals;
    req.set_input_tensor(0, ov::Tensor(ov::element::f32, {2, 1}, in_buf.data()));
    ASSERT_NO_THROW(req.infer());

    const auto out_tensor = req.get_output_tensor(0);
    ASSERT_EQ(out_tensor.get_shape(), (ov::Shape{2, 4}));
    const float* actual = out_tensor.data<const float>();
    for (size_t r = 0; r < 2; ++r) {
        const float v = input_vals[r];
        const float inv_rms = 1.0F / std::sqrt(v * v + norm_eps);
        for (size_t c = 0; c < 4; ++c) {
            EXPECT_NEAR(actual[r * 4 + c], v * inv_rms * gamma_vals[c], 1e-4F)
                << "Mismatch at (" << r << ", " << c << ")";
        }
    }
}
