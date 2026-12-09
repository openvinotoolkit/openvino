// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/permute.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/rms.hpp>
#include <intel_gpu/primitives/shape_of.hpp>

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

// Dynamic shapes for d=64 (4D QK-Norm), d=2560 (items=10 cascade 8+2), and d=3584 (items=14 cascade 8+4+2)
TEST(rms_gpu_test, rms_test_bfyx_opt_qk_norm_d64_dyn) {
    auto& engine = get_test_engine();
    const ov::PartialShape in_shape{1, 4, 16, 64};
    auto in_layout_dyn = layout{ov::PartialShape{-1, 4, -1, 64}, data_types::f16, format::bfyx};
    auto input = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, 1, 64}, data_types::f16, format::bfyx});
    auto output_ref = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});

    tests::set_random_values<ov::float16>(input, true, 8, 16);
    tests::set_random_values<ov::float16>(gamma, false, 8, 16);
    rms_ref<ov::float16>(input, gamma, output_ref, 1e-6f);

    topology topology;
    topology.add(input_layout("input", in_layout_dyn));
    topology.add(data("gamma", gamma));
    topology.add(rms("rms", input_info("input"), input_info("gamma"), 1e-6f));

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

    auto output = network.execute().at("rms").get_memory();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(output, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> ref_ptr(output_ref, get_test_stream());
    for (size_t i = 0; i < output_ref->count(); ++i) {
        const float tol = std::max(0.01f, std::fabs(static_cast<float>(ref_ptr[i])) * 0.01f);
        ASSERT_NEAR(static_cast<float>(out_ptr[i]), static_cast<float>(ref_ptr[i]), tol) << "i=" << i;
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_cascade_d2560_and_d3584_dyn) {
    run_rms_typed<ov::float16>("rms_gpu_bfyx_opt", ov::PartialShape{2, 3, 2560}, /*with_gamma=*/true, /*dynamic=*/true);
    run_rms_typed<ov::float16>("rms_gpu_bfyx_opt", ov::PartialShape{2, 3, 3584}, /*with_gamma=*/true, /*dynamic=*/true);
}

class rms_int8_dynamic_quantize_test : public ::testing::TestWithParam<std::tuple<size_t, uint64_t>> {};

TEST_P(rms_int8_dynamic_quantize_test, rms_test_bfyx_opt_static_int8_dynamic_quantize) {
    auto& engine = get_test_engine();
    const auto& [data_size, group_size] = GetParam();
    const ov::Shape input_shape{4, 2, data_size};
    constexpr float epsilon = 1e-6f;

    auto input = engine.allocate_memory({input_shape, data_types::f16, format::bfyx});
    auto gamma = engine.allocate_memory({ov::Shape{1, 1, data_size}, data_types::f16, format::bfyx});

    std::vector<ov::float16> input_data(ov::shape_size(input_shape));
    std::vector<ov::float16> gamma_data(data_size);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = ov::float16(static_cast<float>(static_cast<int>(i % 127) - 63) / 16.0f);
    }
    for (size_t i = 0; i < gamma_data.size(); ++i) {
        gamma_data[i] = ov::float16(0.75f + static_cast<float>(i % 17) / 32.0f);
    }
    set_values(input, input_data);
    set_values(gamma, gamma_data);

    dynamic_quantize::Attributes dq_config;
    dq_config.quantization_type = QuantizationType::Symmetric;
    dq_config.quantization_dt = data_types::i8;
    dq_config.scale_dt = data_types::f16;
    dq_config.zp_dt = data_types::dynamic;
    dq_config.group_sizes = {1, 1, group_size};
    dq_config.scales_zp_output_order = {0, 1, 2};
    dq_config.output_storage_type = OutputStorageType::Planar;

    ov::Shape scale_shape = input_shape;
    scale_shape.back() = (group_size == UINT64_MAX) ? 1 : (input_shape.back() / static_cast<size_t>(group_size));

    auto make_topology = [&]() {
        topology topo;
        topo.add(input_layout("input", input->get_layout()));
        topo.add(data("gamma", gamma));
        topo.add(rms("rms", input_info("input"), input_info("gamma"), epsilon));
        topo.add(dynamic_quantize("dyn_quan", input_info("rms"), dq_config));
        topo.add(reorder("output_data", input_info("dyn_quan", 0), layout{input_shape, data_types::f16, format::bfyx}));
        topo.add(reorder("output_scale", input_info("dyn_quan", 1), layout{scale_shape, data_types::f16, format::bfyx}));
        return topo;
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

    const auto fused_network_prims = fused_network.get_all_primitive_ids();
    ASSERT_EQ(fused_network.get_primitive("rms")->outputs_memory_count(), 2);
    ASSERT_EQ(std::find(fused_network_prims.begin(), fused_network_prims.end(), "dyn_quan"), fused_network_prims.end());

    {
        auto out_scale = outputs.at("output_scale").get_memory();
        auto ref_scale = ref_outputs.at("output_scale").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> s_ptr(out_scale, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> s_ref(ref_scale, get_test_stream());
        ASSERT_EQ(s_ptr.size(), s_ref.size());
        for (size_t i = 0; i < s_ref.size(); ++i) {
            const float ref_v = static_cast<float>(s_ref[i]);
            ASSERT_NEAR(static_cast<float>(s_ptr[i]), ref_v, std::max(1e-3f, std::fabs(ref_v) * 0.02f)) << "scale i=" << i;
        }
    }
    {
        auto out_data = outputs.at("output_data").get_memory();
        auto ref_data = ref_outputs.at("output_data").get_memory();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> d_ptr(out_data, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> d_ref(ref_data, get_test_stream());
        ASSERT_EQ(d_ptr.size(), d_ref.size());
        for (size_t i = 0; i < d_ref.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(d_ptr[i]), static_cast<float>(d_ref[i]), 1.0f) << "data i=" << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(rms_int8_dq,
                         rms_int8_dynamic_quantize_test,
                         ::testing::Combine(::testing::Values(size_t{2432}, size_t{2560}, size_t{4096}),
                                            ::testing::Values(uint64_t{128}, UINT64_MAX)));

// Test 1: Dynamic RMS -> DynamicQuantize(i8, gs=128 / per-token, 2- & 3-output precomputed_reduction) -> FC_compressed:
// verifies DQ IS fused into RMS AND executes accurately at both S=1 (runtime decode skip -> f16/bf16 path)
// and S=128 (> threshold=64 -> i8 quantized path), including prefill -> decode transitions.
TEST(rms_gpu_test, rms_test_bfyx_opt_dynamic_int8_dq_fc_fused_with_decode_skip) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Compressed FC dynamic quantization requires XMX/IMMAD oneDNN support";
    }

    constexpr size_t K = 4096;
    constexpr size_t N = 64;
    constexpr size_t w_gs = 128;
    constexpr float epsilon = 1e-6f;

    auto weights_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(N), static_cast<int64_t>(K)}, data_types::i8, format::bfyx});
    auto w_scale_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(N), static_cast<int64_t>(K / w_gs)}, data_types::f16, format::bfyx});
    auto w_zp_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(N), static_cast<int64_t>(K / w_gs)}, data_types::i8, format::bfyx});

    std::vector<int8_t> w_vals(N * K);
    for (size_t i = 0; i < w_vals.size(); ++i) {
        w_vals[i] = static_cast<int8_t>(static_cast<int>(i % 15) - 7);
    }
    std::vector<ov::float16> ws_vals(N * (K / w_gs));
    std::vector<int8_t> wzp_vals(N * (K / w_gs));
    for (size_t i = 0; i < ws_vals.size(); ++i) {
        ws_vals[i] = ov::float16(0.03125f + static_cast<float>(i % 7) * 0.0078125f);
        wzp_vals[i] = static_cast<int8_t>(static_cast<int>(i % 5) - 2);
    }
    set_values(weights_mem, w_vals);
    set_values(w_scale_mem, ws_vals);
    set_values(w_zp_mem, wzp_vals);

    struct TestCase {
        data_types act_dt;
        uint64_t dq_gs;
        bool precomp_reduction;
    };
    const std::vector<TestCase> cases = {
        {data_types::f16, 128, false},
        {data_types::f16, 128, true},
        {data_types::f16, UINT64_MAX, false},
    };

    for (const auto& tc : cases) {
        auto dyn_in_layout = layout{ov::PartialShape{-1, -1, static_cast<int64_t>(K)}, tc.act_dt, format::bfyx};
        auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(K)}, tc.act_dt, format::bfyx});
        if (tc.act_dt == data_types::f16) {
            std::vector<ov::float16> g_vals(K);
            for (size_t i = 0; i < K; ++i) {
                g_vals[i] = ov::float16(0.75f + static_cast<float>(i % 17) / 32.0f);
            }
            set_values(gamma, g_vals);
        } else {
            std::vector<ov::bfloat16> g_vals(K);
            for (size_t i = 0; i < K; ++i) {
                g_vals[i] = ov::bfloat16(0.75f + static_cast<float>(i % 17) / 32.0f);
            }
            set_values(gamma, g_vals);
        }

        dynamic_quantize::Attributes dq_config;
        dq_config.quantization_type = QuantizationType::Symmetric;
        dq_config.quantization_dt = data_types::i8;
        dq_config.scale_dt = data_types::f16;
        dq_config.zp_dt = data_types::dynamic;
        dq_config.group_sizes = {1, 1, tc.dq_gs};
        dq_config.scales_zp_output_order = {0, 1, 2};
        dq_config.output_storage_type = OutputStorageType::Planar;
        dq_config.precomputed_reduction = tc.precomp_reduction;
        dq_config.precomputed_reduction_dt = tc.precomp_reduction ? data_types::i32 : data_types::dynamic;

        auto make_topo = [&](bool allow_rms_dq_fusion) {
            topology topo;
            topo.add(input_layout("input", dyn_in_layout));
            topo.add(data("gamma", gamma));
            topo.add(data("weights", weights_mem));
            topo.add(data("w_scale", w_scale_mem));
            if (tc.precomp_reduction) {
                topo.add(data("w_zp", w_zp_mem));
            }
            topo.add(rms("rms", input_info("input"), input_info("gamma"), epsilon));
            if (!allow_rms_dq_fusion) {
                topo.add(reorder("rms_tap", input_info("rms"), layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
            }
            topo.add(dynamic_quantize("dyn_quan", input_info("rms"), dq_config));
            topo.add(fully_connected("fc",
                                     input_info("dyn_quan", 0),
                                     "weights",
                                     "",
                                     "w_scale",
                                     tc.precomp_reduction ? "w_zp" : "",
                                     input_info("dyn_quan", 1),
                                     input_info(),
                                     tc.precomp_reduction ? input_info("dyn_quan", 2) : input_info(),
                                     data_types::f16,
                                     3,
                                     2));
            topo.add(reorder("fc_out", input_info("fc"), layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
            return topo;
        };

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::optimize_data(true));

        network fused_net(engine, make_topo(true), config);
        network ref_net(engine, make_topo(false), config);

        const auto fused_org_ids = fused_net.get_all_primitive_org_ids();
        ASSERT_EQ(std::find(fused_org_ids.begin(), fused_org_ids.end(), "dyn_quan"), fused_org_ids.end());
        auto rms_prim_inst = fused_net.get_primitive("rms");
        ASSERT_NE(rms_prim_inst, nullptr);
        ASSERT_EQ(rms_prim_inst->outputs_memory_count(), tc.precomp_reduction ? 3u : 2u);
        ASSERT_NE(rms_prim_inst->get_impl(), nullptr);
        ASSERT_EQ(rms_prim_inst->get_impl()->get_kernel_name(), "rms_gpu_bfyx_opt");

        const auto ref_org_ids = ref_net.get_all_primitive_org_ids();
        ASSERT_NE(std::find(ref_org_ids.begin(), ref_org_ids.end(), "dyn_quan"), ref_org_ids.end());

        // Test S=1 (decode skip -> f16/bf16), S=128 (prefill -> i8), and S=1 again (prefill -> decode transition)
        for (size_t seq_len : {size_t{1}, size_t{128}, size_t{1}}) {
            const ov::PartialShape run_shape{1, static_cast<int64_t>(seq_len), static_cast<int64_t>(K)};
            auto in_mem = engine.allocate_memory({run_shape, tc.act_dt, format::bfyx});
            if (tc.act_dt == data_types::f16) {
                std::vector<ov::float16> vals(seq_len * K);
                for (size_t i = 0; i < vals.size(); ++i) {
                    vals[i] = ov::float16(static_cast<float>(static_cast<int>((i * 13 + seq_len * 7) % 127) - 63) / 32.0f);
                }
                set_values(in_mem, vals);
            } else {
                std::vector<ov::bfloat16> vals(seq_len * K);
                for (size_t i = 0; i < vals.size(); ++i) {
                    vals[i] = ov::bfloat16(static_cast<float>(static_cast<int>((i * 13 + seq_len * 7) % 127) - 63) / 32.0f);
                }
                set_values(in_mem, vals);
            }

            fused_net.set_input_data("input", in_mem);
            auto fused_outputs = fused_net.execute();

            ref_net.set_input_data("input", in_mem);
            auto ref_outputs = ref_net.execute();

            if (seq_len == 1) {
                EXPECT_EQ(rms_prim_inst->get_output_layout(0).data_type, tc.act_dt);
            } else {
                EXPECT_EQ(rms_prim_inst->get_output_layout(0).data_type, data_types::i8);
            }

            auto fused_mem = fused_outputs.at("fc_out").get_memory();
            auto ref_mem = ref_outputs.at("fc_out").get_memory();
            cldnn::mem_lock<float, mem_lock_type::read> f_ptr(fused_mem, get_test_stream());
            cldnn::mem_lock<float, mem_lock_type::read> r_ptr(ref_mem, get_test_stream());
            ASSERT_EQ(f_ptr.size(), seq_len * N);
            ASSERT_EQ(f_ptr.size(), r_ptr.size());
            for (size_t i = 0; i < r_ptr.size(); ++i) {
                const float tol = std::max(0.05f, std::fabs(r_ptr[i]) * 0.02f);
                ASSERT_NEAR(f_ptr[i], r_ptr[i], tol)
                    << "seq_len=" << seq_len << " gs=" << tc.dq_gs << " precomp=" << tc.precomp_reduction << " idx=" << i;
            }
        }
    }
}

// Test 2: Dynamic-shape RMS -> DynamicQuantize(i8) where DQ is a network output (not feeding FC) MUST NOT fuse.
TEST(rms_gpu_test, rms_test_bfyx_opt_dynamic_int8_dq_not_fused) {
    auto& engine = get_test_engine();
    const ov::Shape actual_shape{1, 1, 4096};
    auto dyn_in_layout = layout{ov::PartialShape{-1, -1, 4096}, data_types::f16, format::bfyx};
    auto input = engine.allocate_memory({actual_shape, data_types::f16, format::bfyx});
    auto gamma = engine.allocate_memory({ov::Shape{1, 1, 4096}, data_types::f16, format::bfyx});
    tests::set_random_values<ov::float16>(input, true, 8, 16);
    tests::set_random_values<ov::float16>(gamma, false, 8, 16);

    dynamic_quantize::Attributes dq_config;
    dq_config.quantization_type = QuantizationType::Symmetric;
    dq_config.quantization_dt = data_types::i8;
    dq_config.scale_dt = data_types::f16;
    dq_config.zp_dt = data_types::dynamic;
    dq_config.group_sizes = {1, 1, 128};
    dq_config.scales_zp_output_order = {0, 1, 2};
    dq_config.output_storage_type = OutputStorageType::Planar;

    topology topo;
    topo.add(input_layout("input", dyn_in_layout));
    topo.add(data("gamma", gamma));
    topo.add(rms("rms", input_info("input"), input_info("gamma"), 1e-6f));
    topo.add(dynamic_quantize("dyn_quan", input_info("rms"), dq_config));
    topo.add(reorder("output_data", input_info("dyn_quan", 0), layout{ov::PartialShape::dynamic(3), data_types::f16, format::bfyx}));
    topo.add(reorder("output_scale", input_info("dyn_quan", 1), layout{ov::PartialShape::dynamic(3), data_types::f16, format::bfyx}));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);
    const auto org_ids = net.get_all_primitive_org_ids();
    ASSERT_NE(std::find(org_ids.begin(), org_ids.end(), "dyn_quan"), org_ids.end());
    ASSERT_EQ(net.get_primitive("rms")->outputs_memory_count(), 1);
}

TEST(rms_gpu_test, rms_test_bfyx_opt_static_eltwise_int8_dynamic_quantize) {
    auto& engine = get_test_engine();
    constexpr size_t data_size = 2432;
    const ov::Shape input_shape{1, 8, data_size};
    constexpr float epsilon = 1e-6f;

    auto input = engine.allocate_memory({input_shape, data_types::f16, format::bfyx});
    auto gamma = engine.allocate_memory({ov::Shape{1, 1, data_size}, data_types::f16, format::bfyx});

    std::vector<ov::float16> input_data(ov::shape_size(input_shape));
    std::vector<ov::float16> gamma_data(data_size);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = ov::float16(static_cast<float>(static_cast<int>(i % 127) - 63) / 16.0f);
    }
    for (size_t i = 0; i < gamma_data.size(); ++i) {
        gamma_data[i] = ov::float16(0.8f + static_cast<float>(i % 23) / 64.0f);
    }
    set_values(input, input_data);
    set_values(gamma, gamma_data);

    for (uint64_t group_size : {uint64_t{128}, UINT64_MAX}) {
        dynamic_quantize::Attributes dq_config;
        dq_config.quantization_type = QuantizationType::Symmetric;
        dq_config.quantization_dt = data_types::i8;
        dq_config.scale_dt = data_types::f16;
        dq_config.zp_dt = data_types::dynamic;
        dq_config.group_sizes = {1, 1, group_size};
        dq_config.scales_zp_output_order = {0, 1, 2};
        dq_config.output_storage_type = OutputStorageType::Planar;

        ov::Shape scale_shape = input_shape;
        scale_shape.back() = (group_size == UINT64_MAX) ? 1 : (input_shape.back() / static_cast<size_t>(group_size));

        auto make_topology = [&]() {
            topology topo;
            topo.add(input_layout("input", input->get_layout()));
            topo.add(data("gamma", gamma));
            topo.add(rms("rms", input_info("input"), epsilon));
            topo.add(eltwise("mul_gamma", {input_info("rms"), input_info("gamma")}, eltwise_mode::prod, data_types::f16));
            topo.add(dynamic_quantize("dyn_quan", input_info("mul_gamma"), dq_config));
            topo.add(reorder("output_data", input_info("dyn_quan", 0), layout{input_shape, data_types::f16, format::bfyx}));
            topo.add(reorder("output_scale", input_info("dyn_quan", 1), layout{scale_shape, data_types::f16, format::bfyx}));
            return topo;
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

        const auto fused_org_ids = fused_network.get_all_primitive_org_ids();
        ASSERT_EQ(fused_network.get_primitive("rms")->outputs_memory_count(), 2);
        ASSERT_EQ(fused_network.get_primitive("rms")->get_impl()->get_kernel_name(), "rms_gpu_bfyx_opt");
        ASSERT_EQ(std::find(fused_org_ids.begin(), fused_org_ids.end(), "mul_gamma"), fused_org_ids.end());
        ASSERT_EQ(std::find(fused_org_ids.begin(), fused_org_ids.end(), "dyn_quan"), fused_org_ids.end());

        {
            auto out_scale = outputs.at("output_scale").get_memory();
            auto ref_scale = ref_outputs.at("output_scale").get_memory();
            cldnn::mem_lock<ov::float16, mem_lock_type::read> s_ptr(out_scale, get_test_stream());
            cldnn::mem_lock<ov::float16, mem_lock_type::read> s_ref(ref_scale, get_test_stream());
            ASSERT_EQ(s_ptr.size(), s_ref.size());
            for (size_t i = 0; i < s_ref.size(); ++i) {
                const float ref_v = static_cast<float>(s_ref[i]);
                ASSERT_NEAR(static_cast<float>(s_ptr[i]), ref_v, std::max(1e-3f, std::fabs(ref_v) * 0.02f)) << "gs=" << group_size << " scale i=" << i;
            }
        }
        {
            auto out_data = outputs.at("output_data").get_memory();
            auto ref_data = ref_outputs.at("output_data").get_memory();
            cldnn::mem_lock<ov::float16, mem_lock_type::read> d_ptr(out_data, get_test_stream());
            cldnn::mem_lock<ov::float16, mem_lock_type::read> d_ref(ref_data, get_test_stream());
            ASSERT_EQ(d_ptr.size(), d_ref.size());
            for (size_t i = 0; i < d_ref.size(); ++i) {
                ASSERT_NEAR(static_cast<float>(d_ptr[i]), static_cast<float>(d_ref[i]), 1.0f) << "gs=" << group_size << " data i=" << i;
            }
        }
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_bf16_int8_dynamic_quantize) {
    auto& engine = get_test_engine();
    constexpr size_t data_size = 2432;
    const ov::Shape input_shape{2, 4, data_size};
    constexpr float epsilon = 1e-6f;

    auto input = engine.allocate_memory({input_shape, data_types::bf16, format::bfyx});
    auto gamma = engine.allocate_memory({ov::Shape{1, 1, data_size}, data_types::bf16, format::bfyx});

    std::vector<ov::bfloat16> input_data(ov::shape_size(input_shape));
    std::vector<ov::bfloat16> gamma_data(data_size);
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = ov::bfloat16(static_cast<float>(static_cast<int>(i % 127) - 63) / 16.0f);
    }
    for (size_t i = 0; i < gamma_data.size(); ++i) {
        gamma_data[i] = ov::bfloat16(0.75f + static_cast<float>(i % 17) / 32.0f);
    }
    set_values(input, input_data);
    set_values(gamma, gamma_data);

    struct Bf16Case {
        uint64_t group_size;
        bool precomp_reduction;
    };
    for (const auto& tc : {Bf16Case{128, false}, Bf16Case{128, true}, Bf16Case{UINT64_MAX, false}}) {
        dynamic_quantize::Attributes dq_config;
        dq_config.quantization_type = QuantizationType::Symmetric;
        dq_config.quantization_dt = data_types::i8;
        dq_config.scale_dt = data_types::f16;
        dq_config.zp_dt = data_types::dynamic;
        dq_config.group_sizes = {1, 1, tc.group_size};
        dq_config.scales_zp_output_order = {0, 1, 2};
        dq_config.output_storage_type = OutputStorageType::Planar;
        dq_config.precomputed_reduction = tc.precomp_reduction;
        dq_config.precomputed_reduction_dt = tc.precomp_reduction ? data_types::i32 : data_types::dynamic;

        ov::Shape scale_shape = input_shape;
        scale_shape.back() = (tc.group_size == UINT64_MAX) ? 1 : (input_shape.back() / static_cast<size_t>(tc.group_size));

        auto make_topology = [&]() {
            topology topo;
            topo.add(input_layout("input", input->get_layout()));
            topo.add(data("gamma", gamma));
            topo.add(rms("rms", input_info("input"), input_info("gamma"), epsilon));
            topo.add(dynamic_quantize("dyn_quan", input_info("rms"), dq_config));
            topo.add(reorder("output_data", input_info("dyn_quan", 0), layout{input_shape, data_types::f32, format::bfyx}));
            topo.add(reorder("output_scale", input_info("dyn_quan", 1), layout{scale_shape, data_types::f32, format::bfyx}));
            if (tc.precomp_reduction) {
                topo.add(reorder("output_precomp", input_info("dyn_quan", 2), layout{scale_shape, data_types::i32, format::bfyx}));
            }
            return topo;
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

        const auto fused_prims = fused_network.get_all_primitive_org_ids();
        ASSERT_EQ(fused_network.get_primitive("rms")->outputs_memory_count(), tc.precomp_reduction ? 3u : 2u);
        ASSERT_EQ(fused_network.get_primitive("rms")->get_impl()->get_kernel_name(), "rms_gpu_bfyx_opt");
        ASSERT_EQ(std::find(fused_prims.begin(), fused_prims.end(), "dyn_quan"), fused_prims.end());

        {
            auto out_scale = outputs.at("output_scale").get_memory();
            auto ref_scale = ref_outputs.at("output_scale").get_memory();
            cldnn::mem_lock<float, mem_lock_type::read> s_ptr(out_scale, get_test_stream());
            cldnn::mem_lock<float, mem_lock_type::read> s_ref(ref_scale, get_test_stream());
            ASSERT_EQ(s_ptr.size(), s_ref.size());
            for (size_t i = 0; i < s_ref.size(); ++i) {
                ASSERT_NEAR(s_ptr[i], s_ref[i], std::max(1e-3f, std::fabs(s_ref[i]) * 0.02f)) << "gs=" << tc.group_size << " scale i=" << i;
            }
        }
        {
            auto out_data = outputs.at("output_data").get_memory();
            auto ref_data = ref_outputs.at("output_data").get_memory();
            cldnn::mem_lock<float, mem_lock_type::read> d_ptr(out_data, get_test_stream());
            cldnn::mem_lock<float, mem_lock_type::read> d_ref(ref_data, get_test_stream());
            ASSERT_EQ(d_ptr.size(), d_ref.size());
            for (size_t i = 0; i < d_ref.size(); ++i) {
                ASSERT_NEAR(d_ptr[i], d_ref[i], 1.0f) << "gs=" << tc.group_size << " data i=" << i;
            }
        }
        if (tc.precomp_reduction) {
            auto out_pre = outputs.at("output_precomp").get_memory();
            auto ref_pre = ref_outputs.at("output_precomp").get_memory();
            cldnn::mem_lock<int32_t, mem_lock_type::read> p_ptr(out_pre, get_test_stream());
            cldnn::mem_lock<int32_t, mem_lock_type::read> p_ref(ref_pre, get_test_stream());
            ASSERT_EQ(p_ptr.size(), p_ref.size());
            for (size_t i = 0; i < p_ref.size(); ++i) {
                ASSERT_NEAR(static_cast<double>(p_ptr[i]), static_cast<double>(p_ref[i]), 8.0) << "precomp i=" << i;
            }
        }
    }
}

namespace {
template <typename T>
void run_residual_add_rms_single_user(size_t data_size, float abs_tol, float rel_tol) {
    auto& engine = get_test_engine();
    const auto dt = ov::element::from<T>();
    constexpr float epsilon = 1e-6f;

    auto dyn_in_layout = layout{ov::PartialShape{-1, -1, static_cast<int64_t>(data_size)}, dt, format::bfyx};
    auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(data_size)}, dt, format::bfyx});
    std::vector<T> gamma_vals(data_size);
    for (size_t i = 0; i < data_size; ++i) {
        gamma_vals[i] = static_cast<T>(0.75f + static_cast<float>(i % 19) / 32.0f);
    }
    set_values(gamma, gamma_vals);

    topology topo;
    topo.add(input_layout("x", dyn_in_layout));
    topo.add(input_layout("res", dyn_in_layout));
    topo.add(data("gamma", gamma));
    topo.add(eltwise("res_add", {input_info("x"), input_info("res")}, eltwise_mode::sum, dt));
    topo.add(rms("rms", input_info("res_add"), input_info("gamma"), epsilon));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);

    const auto org_ids = net.get_all_primitive_org_ids();
    ASSERT_EQ(std::find(org_ids.begin(), org_ids.end(), "res_add"), org_ids.end());
    auto rms_inst = net.get_primitive("rms");
    ASSERT_NE(rms_inst, nullptr);
    ASSERT_EQ(rms_inst->outputs_memory_count(), 1u);
    ASSERT_EQ(rms_inst->get_impl()->get_kernel_name(), "rms_gpu_bfyx_opt");

    for (size_t seq_len : {size_t{16}, size_t{1}}) {
        const ov::PartialShape run_shape{1, static_cast<int64_t>(seq_len), static_cast<int64_t>(data_size)};
        auto x_mem = engine.allocate_memory({run_shape, dt, format::bfyx});
        auto r_mem = engine.allocate_memory({run_shape, dt, format::bfyx});
        std::vector<T> x_vals(seq_len * data_size);
        std::vector<T> r_vals(seq_len * data_size);
        std::vector<float> sum_vals(seq_len * data_size);
        for (size_t i = 0; i < x_vals.size(); ++i) {
            x_vals[i] = static_cast<T>(static_cast<float>(static_cast<int>((i * 11 + seq_len) % 97) - 48) / 32.0f);
            r_vals[i] = static_cast<T>(static_cast<float>(static_cast<int>((i * 7 + 3) % 89) - 44) / 32.0f);
            sum_vals[i] = static_cast<float>(x_vals[i]) + static_cast<float>(r_vals[i]);
        }
        set_values(x_mem, x_vals);
        set_values(r_mem, r_vals);

        net.set_input_data("x", x_mem);
        net.set_input_data("res", r_mem);
        auto out_mem = net.execute().at("rms").get_memory();
        cldnn::mem_lock<T, mem_lock_type::read> out_ptr(out_mem, get_test_stream());

        for (size_t row = 0; row < seq_len; ++row) {
            float ss = 0.0f;
            for (size_t c = 0; c < data_size; ++c) {
                const float sv = sum_vals[row * data_size + c];
                ss += sv * sv;
            }
            const float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(data_size) + epsilon);
            for (size_t c = 0; c < data_size; ++c) {
                const size_t idx = row * data_size + c;
                const float ref_v = sum_vals[idx] * inv_rms * static_cast<float>(gamma_vals[c]);
                const float gpu_v = static_cast<float>(out_ptr[idx]);
                ASSERT_NEAR(gpu_v, ref_v, std::max(abs_tol, std::fabs(ref_v) * rel_tol))
                    << "D=" << data_size << " T=" << seq_len << " idx=" << idx;
            }
        }
    }
}
}  // namespace

TEST(rms_gpu_test, rms_test_bfyx_opt_residual_add_single_user_dyn) {
    run_residual_add_rms_single_user<ov::float16>(256, 0.01f, 0.01f);
    run_residual_add_rms_single_user<ov::float16>(2048, 0.01f, 0.01f);
    run_residual_add_rms_single_user<ov::bfloat16>(2048, 0.02f, 0.02f);
    run_residual_add_rms_single_user<float>(256, 1e-4f, 1e-4f);
}

TEST(rms_gpu_test, rms_test_bfyx_opt_residual_add_multi_user_skippable_dq_and_f32_reorder) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Compressed FC dynamic quantization requires XMX/IMMAD oneDNN support";
    }

    constexpr size_t K = 2048;
    constexpr size_t N = 64;
    constexpr size_t w_gs = 128;
    constexpr float epsilon = 1e-6f;

    auto weights_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(N), static_cast<int64_t>(K)}, data_types::i8, format::bfyx});
    auto w_scale_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(N), static_cast<int64_t>(K / w_gs)}, data_types::f16, format::bfyx});
    std::vector<int8_t> w_vals(N * K);
    for (size_t i = 0; i < w_vals.size(); ++i) {
        w_vals[i] = static_cast<int8_t>(static_cast<int>(i % 15) - 7);
    }
    std::vector<ov::float16> ws_vals(N * (K / w_gs));
    for (size_t i = 0; i < ws_vals.size(); ++i) {
        ws_vals[i] = ov::float16(0.03125f + static_cast<float>(i % 7) * 0.0078125f);
    }
    set_values(weights_mem, w_vals);
    set_values(w_scale_mem, ws_vals);

    std::vector<float> w_deq(N * K);
    for (size_t n = 0; n < N; ++n) {
        for (size_t k = 0; k < K; ++k) {
            w_deq[n * K + k] = static_cast<float>(w_vals[n * K + k]) *
                               static_cast<float>(ws_vals[n * (K / w_gs) + (k / w_gs)]);
        }
    }

    for (bool f32_rms_with_f16_reorder : {false, true}) {
        const auto in_dt = f32_rms_with_f16_reorder ? data_types::f32 : data_types::f16;
        auto dyn_in_layout = layout{ov::PartialShape{-1, -1, static_cast<int64_t>(K)}, in_dt, format::bfyx};
        auto gamma = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(K)}, in_dt, format::bfyx});
        std::vector<float> g_ref(K);
        if (f32_rms_with_f16_reorder) {
            for (size_t i = 0; i < K; ++i) {
                g_ref[i] = 0.75f + static_cast<float>(i % 17) / 32.0f;
            }
            set_values(gamma, g_ref);
        } else {
            std::vector<ov::float16> g_vals(K);
            for (size_t i = 0; i < K; ++i) {
                g_vals[i] = ov::float16(0.75f + static_cast<float>(i % 17) / 32.0f);
                g_ref[i] = static_cast<float>(g_vals[i]);
            }
            set_values(gamma, g_vals);
        }

        dynamic_quantize::Attributes dq_config;
        dq_config.quantization_type = QuantizationType::Symmetric;
        dq_config.quantization_dt = data_types::i8;
        dq_config.scale_dt = data_types::f16;
        dq_config.zp_dt = data_types::dynamic;
        dq_config.group_sizes = {1, 1, 128};
        dq_config.scales_zp_output_order = {0, 1, 2};
        dq_config.output_storage_type = OutputStorageType::Planar;

        topology topo;
        topo.add(input_layout("x", dyn_in_layout));
        topo.add(input_layout("res", dyn_in_layout));
        topo.add(input_layout("delta2", dyn_in_layout));
        topo.add(data("gamma", gamma));
        topo.add(data("weights", weights_mem));
        topo.add(data("w_scale", w_scale_mem));
        topo.add(eltwise("res_add", {input_info("x"), input_info("res")}, eltwise_mode::sum, in_dt));
        topo.add(rms("rms", input_info("res_add"), input_info("gamma"), epsilon));
        std::string dq_in = "rms";
        if (f32_rms_with_f16_reorder) {
            topo.add(reorder("rms_to_f16", input_info("rms"), layout{ov::PartialShape{-1, -1, static_cast<int64_t>(K)}, data_types::f16, format::bfyx}));
            dq_in = "rms_to_f16";
        }
        topo.add(shape_of("rms_shape", input_info(dq_in), data_types::i64));
        topo.add(reorder("shape_out", input_info("rms_shape"), layout{ov::PartialShape{3}, data_types::i64, format::bfyx}));
        topo.add(dynamic_quantize("dyn_quan", input_info(dq_in), dq_config));
        topo.add(fully_connected("fc",
                                 input_info("dyn_quan", 0),
                                 "weights",
                                 "",
                                 "w_scale",
                                 "",
                                 input_info("dyn_quan", 1),
                                 input_info(),
                                 input_info(),
                                 data_types::f16,
                                 3,
                                 2));
        topo.add(reorder("fc_out", input_info("fc"), layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
        topo.add(eltwise("next_res", {input_info("res_add"), input_info("delta2")}, eltwise_mode::sum, in_dt));
        topo.add(reorder("sum_out", input_info("next_res"), layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));

        auto opt_cfg = get_test_default_config(engine);
        opt_cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        opt_cfg.set_property(ov::intel_gpu::optimize_data(true));
        network fused_net(engine, topo, opt_cfg);

        const auto fused_org_ids = fused_net.get_all_primitive_org_ids();
        EXPECT_EQ(std::find(fused_org_ids.begin(), fused_org_ids.end(), "res_add"), fused_org_ids.end());
        EXPECT_EQ(std::find(fused_org_ids.begin(), fused_org_ids.end(), "dyn_quan"), fused_org_ids.end());
        auto rms_inst = fused_net.get_primitive("rms");
        ASSERT_NE(rms_inst, nullptr);
        EXPECT_EQ(rms_inst->outputs_memory_count(), 3u);
        EXPECT_EQ(rms_inst->get_impl()->get_kernel_name(), "rms_gpu_bfyx_opt");

        for (size_t seq_len : {size_t{16}, size_t{128}, size_t{1}}) {
            const ov::PartialShape run_shape{1, static_cast<int64_t>(seq_len), static_cast<int64_t>(K)};
            auto x_mem = engine.allocate_memory({run_shape, in_dt, format::bfyx});
            auto r_mem = engine.allocate_memory({run_shape, in_dt, format::bfyx});
            auto d2_mem = engine.allocate_memory({run_shape, in_dt, format::bfyx});

            std::vector<float> x_f32(seq_len * K), r_f32(seq_len * K), d2_f32(seq_len * K);
            if (f32_rms_with_f16_reorder) {
                for (size_t i = 0; i < x_f32.size(); ++i) {
                    x_f32[i] = static_cast<float>(static_cast<int>((i * 13 + seq_len) % 97) - 48) / 32.0f;
                    r_f32[i] = static_cast<float>(static_cast<int>((i * 7 + 5) % 89) - 44) / 32.0f;
                    d2_f32[i] = static_cast<float>(static_cast<int>((i * 5 + 1) % 61) - 30) / 32.0f;
                }
                set_values(x_mem, x_f32);
                set_values(r_mem, r_f32);
                set_values(d2_mem, d2_f32);
            } else {
                std::vector<ov::float16> xv(seq_len * K), rv(seq_len * K), dv(seq_len * K);
                for (size_t i = 0; i < xv.size(); ++i) {
                    xv[i] = ov::float16(static_cast<float>(static_cast<int>((i * 13 + seq_len) % 97) - 48) / 32.0f);
                    rv[i] = ov::float16(static_cast<float>(static_cast<int>((i * 7 + 5) % 89) - 44) / 32.0f);
                    dv[i] = ov::float16(static_cast<float>(static_cast<int>((i * 5 + 1) % 61) - 30) / 32.0f);
                    x_f32[i] = static_cast<float>(xv[i]);
                    r_f32[i] = static_cast<float>(rv[i]);
                    d2_f32[i] = static_cast<float>(dv[i]);
                }
                set_values(x_mem, xv);
                set_values(r_mem, rv);
                set_values(d2_mem, dv);
            }

            fused_net.set_input_data("x", x_mem);
            fused_net.set_input_data("res", r_mem);
            fused_net.set_input_data("delta2", d2_mem);
            auto f_outs = fused_net.execute();

            // Verify DQ decode skip on port 0 while residual sum output on port 2 stays full shape!
            const bool dq_skipped = (seq_len <= 16);
            if (dq_skipped) {
                EXPECT_EQ(rms_inst->get_output_layout(0).data_type, data_types::f16);
            } else {
                EXPECT_EQ(rms_inst->get_output_layout(0).data_type, data_types::i8);
            }
            EXPECT_EQ(rms_inst->get_output_layout(2).get_shape(), (ov::Shape{1, seq_len, K}));

            // Exact CPU FP32 reference for sum_out and fc_out (avoiding standalone optimize_data(false) DQ skip bug)
            std::vector<float> sum_ref(seq_len * K);
            std::vector<float> fc_ref(seq_len * N, 0.0f);
            std::vector<float> act_row(K);
            for (size_t t = 0; t < seq_len; ++t) {
                double sq_sum = 0.0;
                for (size_t k = 0; k < K; ++k) {
                    const size_t idx = t * K + k;
                    const float s_f32 = x_f32[idx] + r_f32[idx];
                    const float s_out = f32_rms_with_f16_reorder
                                            ? s_f32
                                            : static_cast<float>(ov::float16(s_f32));
                    sum_ref[idx] = f32_rms_with_f16_reorder
                                       ? (s_out + d2_f32[idx])
                                       : static_cast<float>(ov::float16(s_out + d2_f32[idx]));
                    act_row[k] = s_f32;
                    sq_sum += static_cast<double>(s_f32) * static_cast<double>(s_f32);
                }
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq_sum / static_cast<double>(K)) + epsilon);
                for (size_t k = 0; k < K; ++k) {
                    act_row[k] = static_cast<float>(ov::float16(act_row[k] * inv_rms * g_ref[k]));
                }
                if (!dq_skipped) {
                    for (size_t g = 0; g < K / w_gs; ++g) {
                        float max_abs = 0.0f;
                        for (size_t j = 0; j < w_gs; ++j) {
                            max_abs = std::max(max_abs, std::fabs(act_row[g * w_gs + j]));
                        }
                        const float a_scale = max_abs > 0.0f ? static_cast<float>(ov::float16(max_abs / 127.0f)) : 0.0f;
                        for (size_t j = 0; j < w_gs; ++j) {
                            if (a_scale > 0.0f) {
                                const float q = std::clamp(std::nearbyint(act_row[g * w_gs + j] / a_scale), -127.0f, 127.0f);
                                act_row[g * w_gs + j] = q * a_scale;
                            } else {
                                act_row[g * w_gs + j] = 0.0f;
                            }
                        }
                    }
                }
                for (size_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (size_t k = 0; k < K; ++k) {
                        acc += static_cast<double>(act_row[k]) * static_cast<double>(w_deq[n * K + k]);
                    }
                    fc_ref[t * N + n] = static_cast<float>(acc);
                }
            }

            {
                cldnn::mem_lock<float, mem_lock_type::read> fs(f_outs.at("sum_out").get_memory(), get_test_stream());
                ASSERT_EQ(fs.size(), seq_len * K);
                for (size_t i = 0; i < sum_ref.size(); ++i) {
                    ASSERT_NEAR(fs[i], sum_ref[i], 1e-3f) << "sum_out T=" << seq_len << " i=" << i;
                }
            }
            {
                cldnn::mem_lock<float, mem_lock_type::read> ff(f_outs.at("fc_out").get_memory(), get_test_stream());
                ASSERT_EQ(ff.size(), seq_len * N);
                const float abs_tol = dq_skipped ? 0.05f : 0.15f;
                const float rel_tol = dq_skipped ? 0.01f : 0.03f;
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t i = 0; i < fc_ref.size(); ++i) {
                    dot += static_cast<double>(ff[i]) * static_cast<double>(fc_ref[i]);
                    na += static_cast<double>(ff[i]) * static_cast<double>(ff[i]);
                    nb += static_cast<double>(fc_ref[i]) * static_cast<double>(fc_ref[i]);
                    ASSERT_NEAR(ff[i], fc_ref[i], std::max(abs_tol, std::fabs(fc_ref[i]) * rel_tol))
                        << "fc_out f32_reorder=" << f32_rms_with_f16_reorder << " T=" << seq_len << " i=" << i;
                }
                if (na > 0.0 && nb > 0.0) {
                    EXPECT_GE(dot / (std::sqrt(na) * std::sqrt(nb)), 0.9995);
                }
            }
        }
    }
}

TEST(rms_gpu_test, rms_test_bfyx_opt_residual_add_multi_output_feeds_fc_post_op_add) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "oneDNN compressed FC post-op Add requires XMX/IMMAD support";
    }

    constexpr size_t D = 256;
    constexpr size_t M = 512;
    constexpr size_t w_gs = 128;
    constexpr float epsilon = 1e-6f;

    auto w_up_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(M), static_cast<int64_t>(D)}, data_types::i8, format::bfyx});
    auto ws_up_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(M), static_cast<int64_t>(D / w_gs)}, data_types::f16, format::bfyx});
    auto w_dn_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(D), static_cast<int64_t>(M)}, data_types::i8, format::bfyx});
    auto ws_dn_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(D), static_cast<int64_t>(M / w_gs)}, data_types::f16, format::bfyx});
    auto gamma_mem = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(D)}, data_types::f32, format::bfyx});

    std::vector<int8_t> w_up_v(M * D), w_dn_v(D * M);
    std::vector<ov::float16> ws_up_v(M * (D / w_gs)), ws_dn_v(D * (M / w_gs));
    std::vector<float> g_v(D);
    for (size_t i = 0; i < w_up_v.size(); ++i) {
        w_up_v[i] = static_cast<int8_t>(static_cast<int>((i * 11 + 3) % 15) - 7);
    }
    for (size_t i = 0; i < ws_up_v.size(); ++i) {
        ws_up_v[i] = ov::float16(0.015625f + static_cast<float>(i % 5) * 0.00390625f);
    }
    for (size_t i = 0; i < w_dn_v.size(); ++i) {
        w_dn_v[i] = static_cast<int8_t>(static_cast<int>((i * 7 + 1) % 15) - 7);
    }
    for (size_t i = 0; i < ws_dn_v.size(); ++i) {
        ws_dn_v[i] = ov::float16(0.015625f + static_cast<float>(i % 5) * 0.00390625f);
    }
    for (size_t i = 0; i < D; ++i) {
        g_v[i] = 0.85f + static_cast<float>(i % 13) / 64.0f;
    }
    set_values(w_up_mem, w_up_v);
    set_values(ws_up_mem, ws_up_v);
    set_values(w_dn_mem, w_dn_v);
    set_values(ws_dn_mem, ws_dn_v);
    set_values(gamma_mem, g_v);

    std::vector<float> w_up_deq(M * D), w_dn_deq(D * M);
    for (size_t n = 0; n < M; ++n) {
        for (size_t k = 0; k < D; ++k) {
            w_up_deq[n * D + k] = static_cast<float>(w_up_v[n * D + k]) * static_cast<float>(ws_up_v[n * (D / w_gs) + (k / w_gs)]);
        }
    }
    for (size_t n = 0; n < D; ++n) {
        for (size_t k = 0; k < M; ++k) {
            w_dn_deq[n * M + k] = static_cast<float>(w_dn_v[n * M + k]) * static_cast<float>(ws_dn_v[n * (M / w_gs) + (k / w_gs)]);
        }
    }

    dynamic_quantize::Attributes dq_config;
    dq_config.quantization_type = QuantizationType::Symmetric;
    dq_config.quantization_dt = data_types::i8;
    dq_config.scale_dt = data_types::f16;
    dq_config.zp_dt = data_types::dynamic;
    dq_config.group_sizes = {1, 1, 128};
    dq_config.scales_zp_output_order = {0, 1, 2};
    dq_config.output_storage_type = OutputStorageType::Planar;

    // Test both 2-output RMS (no DQ -> port 1 is f32 sum) and 3-output RMS (with DQ -> port 2 is f32 sum),
    // across both static (build-time create_onednn_primitive_attributes with impl_params == nullptr) and dynamic ping-pong!
    for (bool with_dq : {false, true}) {
        for (bool is_dynamic_topo : {false, true}) {
            const ov::PartialShape in_ps = is_dynamic_topo
                                               ? ov::PartialShape{1, -1, static_cast<int64_t>(D)}
                                               : ov::PartialShape{1, 64, static_cast<int64_t>(D)};

            topology topo;
            topo.add(input_layout("x", layout{in_ps, data_types::f32, format::bfyx}));
            topo.add(input_layout("res", layout{in_ps, data_types::f32, format::bfyx}));
            topo.add(data("gamma", gamma_mem));
            topo.add(data("w_up", w_up_mem));
            topo.add(data("ws_up", ws_up_mem));
            topo.add(data("w_dn", w_dn_mem));
            topo.add(data("ws_dn", ws_dn_mem));
            topo.add(eltwise("h1", {input_info("x"), input_info("res")}, eltwise_mode::sum, data_types::f32));
            topo.add(rms("rms", input_info("h1"), input_info("gamma"), epsilon));
            topo.add(reorder("rms_f16", input_info("rms"), layout{in_ps, data_types::f16, format::bfyx}));
            if (with_dq) {
                topo.add(dynamic_quantize("dq_up", input_info("rms_f16"), dq_config));
                topo.add(fully_connected("fc_up",
                                         input_info("dq_up", 0),
                                         "w_up",
                                         "",
                                         "ws_up",
                                         "",
                                         input_info("dq_up", 1),
                                         input_info(),
                                         input_info(),
                                         data_types::f16,
                                         3,
                                         2));
            } else {
                topo.add(fully_connected("fc_up",
                                         input_info("rms_f16"),
                                         "w_up",
                                         "",
                                         "ws_up",
                                         "",
                                         input_info(),
                                         input_info(),
                                         input_info(),
                                         data_types::f16,
                                         3,
                                         2));
            }
            topo.add(activation("swish", input_info("fc_up"), activation_func::swish, {1.0f, 0.0f}));
            if (with_dq) {
                topo.add(dynamic_quantize("dq_dn", input_info("swish"), dq_config));
                topo.add(fully_connected("fc_dn",
                                         input_info("dq_dn", 0),
                                         "w_dn",
                                         "",
                                         "ws_dn",
                                         "",
                                         input_info("dq_dn", 1),
                                         input_info(),
                                         input_info(),
                                         data_types::f32,
                                         3,
                                         2));
            } else {
                topo.add(fully_connected("fc_dn",
                                         input_info("swish"),
                                         "w_dn",
                                         "",
                                         "ws_dn",
                                         "",
                                         input_info(),
                                         input_info(),
                                         input_info(),
                                         data_types::f32,
                                         3,
                                         2));
            }
            topo.add(eltwise("h2", {input_info("h1"), input_info("fc_dn")}, eltwise_mode::sum, data_types::f32));
            topo.add(reorder("out_f16", input_info("h2"), layout{in_ps, data_types::f16, format::bfyx}));
            topo.add(reorder("out_f32", input_info("out_f16"), layout{in_ps, data_types::f32, format::bfyx}));

            auto cfg = get_test_default_config(engine);
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg.set_property(ov::intel_gpu::optimize_data(true));
            network net(engine, topo, cfg);

            const auto org_ids = net.get_all_primitive_org_ids();
            EXPECT_EQ(std::find(org_ids.begin(), org_ids.end(), "h1"), org_ids.end());
            EXPECT_EQ(std::find(org_ids.begin(), org_ids.end(), "h2"), org_ids.end());

            const std::vector<size_t> seq_lens = is_dynamic_topo ? std::vector<size_t>{128, 1, 16, 1} : std::vector<size_t>{64};
            for (size_t seq_len : seq_lens) {
                const ov::PartialShape run_ps{1, static_cast<int64_t>(seq_len), static_cast<int64_t>(D)};
                auto x_mem = engine.allocate_memory({run_ps, data_types::f32, format::bfyx});
                auto r_mem = engine.allocate_memory({run_ps, data_types::f32, format::bfyx});
                std::vector<float> xv(seq_len * D), rv(seq_len * D);
                for (size_t i = 0; i < xv.size(); ++i) {
                    xv[i] = static_cast<float>(static_cast<int>((i * 17 + seq_len) % 83) - 41) / 64.0f;
                    rv[i] = static_cast<float>(static_cast<int>((i * 9 + 7) % 79) - 39) / 64.0f;
                }
                set_values(x_mem, xv);
                set_values(r_mem, rv);

                net.set_input_data("x", x_mem);
                net.set_input_data("res", r_mem);
                auto outs = net.execute();
                cldnn::mem_lock<float, mem_lock_type::read> gpu_out(outs.at("out_f32").get_memory(), get_test_stream());
                ASSERT_EQ(gpu_out.size(), seq_len * D);

                std::vector<float> h1_row(D), norm_row(D), up_row(M);
                const bool dq_active = with_dq && (!is_dynamic_topo || seq_len > cfg.get_dynamic_quantization_threshold());
                auto quantize_row_gs128 = [&](std::vector<float>& row) {
                    if (!dq_active) {
                        return;
                    }
                    const float min_max = static_cast<float>(ov::float16(0.003f));
                    for (size_t g = 0; g < row.size() / w_gs; ++g) {
                        float max_abs = min_max;
                        for (size_t j = 0; j < w_gs; ++j) {
                            max_abs = std::max(max_abs, std::fabs(row[g * w_gs + j]));
                        }
                        const float max_h = static_cast<float>(ov::float16(max_abs));
                        const float q_scale = static_cast<float>(ov::float16(127.0f / max_h));
                        const float deq_scale = static_cast<float>(ov::float16(1.0f / q_scale));
                        for (size_t j = 0; j < w_gs; ++j) {
                            const float val_h = static_cast<float>(ov::float16(row[g * w_gs + j]));
                            const float scaled_h = static_cast<float>(ov::float16(val_h * q_scale));
                            const float q = std::clamp(std::nearbyint(scaled_h), -127.0f, 127.0f);
                            row[g * w_gs + j] = q * deq_scale;
                        }
                    }
                };
                const float abs_tol = dq_active ? 0.12f : 0.05f;
                const float rel_tol = dq_active ? 0.03f : 0.02f;
                for (size_t t = 0; t < seq_len; ++t) {
                    double sq = 0.0;
                    for (size_t d = 0; d < D; ++d) {
                        const float s = xv[t * D + d] + rv[t * D + d];
                        h1_row[d] = s;
                        sq += static_cast<double>(s) * static_cast<double>(s);
                    }
                    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + epsilon);
                    for (size_t d = 0; d < D; ++d) {
                        norm_row[d] = static_cast<float>(ov::float16(h1_row[d] * inv_rms * g_v[d]));
                    }
                    quantize_row_gs128(norm_row);
                    for (size_t m = 0; m < M; ++m) {
                        double acc = 0.0;
                        for (size_t d = 0; d < D; ++d) {
                            acc += static_cast<double>(norm_row[d]) * static_cast<double>(w_up_deq[m * D + d]);
                        }
                        const float u = static_cast<float>(acc);
                        up_row[m] = static_cast<float>(ov::float16(u / (1.0f + std::exp(-u))));
                    }
                    quantize_row_gs128(up_row);
                    for (size_t d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (size_t m = 0; m < M; ++m) {
                            acc += static_cast<double>(up_row[m]) * static_cast<double>(w_dn_deq[d * M + m]);
                        }
                        const float ref_v = static_cast<float>(ov::float16(h1_row[d] + static_cast<float>(acc)));
                        ASSERT_NEAR(gpu_out[t * D + d], ref_v, std::max(abs_tol, std::fabs(ref_v) * rel_tol))
                            << "with_dq=" << with_dq << " is_dyn=" << is_dynamic_topo << " T=" << seq_len << " t=" << t << " d=" << d;
                    }
                }
            }
        }
    }
}

// Regression test for PagedAttention Gemma-4 pattern:
// 2-user Add([?, ?, 128], [?, 1, 128]) (including swapped operand order with a 1-user RMS([?, 1, 128]) parent)
// -> {RMS (+ skippable DQ -> FC), next residual consumer}, executed on both [4, 1, 128] + [4, 1, 128] (PA shape)
// and [2, 3, 128] + [2, 1, 128] (broadcast shape), plus [64, 1, 128] / [32, 3, 128] (active DQ path).
TEST(rms_gpu_test, rms_test_bfyx_opt_residual_add_pa_broadcast_dyn) {
    auto& engine = get_test_engine();
    constexpr size_t D = 128;
    constexpr size_t N = 32;
    constexpr size_t w_gs = 128;
    constexpr float epsilon = 1e-6f;

    auto gamma_pre = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(D)}, data_types::f16, format::bfyx});
    auto gamma_main = engine.allocate_memory({ov::PartialShape{1, 1, static_cast<int64_t>(D)}, data_types::f16, format::bfyx});
    auto weights_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(N), static_cast<int64_t>(D)}, data_types::i8, format::bfyx});
    auto w_scale_mem = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(N), static_cast<int64_t>(D / w_gs)}, data_types::f16, format::bfyx});

    std::vector<ov::float16> gp_vals(D), gm_vals(D);
    for (size_t i = 0; i < D; ++i) {
        gp_vals[i] = ov::float16(0.8f + static_cast<float>(i % 13) / 32.0f);
        gm_vals[i] = ov::float16(0.75f + static_cast<float>(i % 17) / 32.0f);
    }
    std::vector<int8_t> w_vals(N * D);
    for (size_t i = 0; i < w_vals.size(); ++i) {
        w_vals[i] = static_cast<int8_t>(static_cast<int>((i * 11 + 3) % 15) - 7);
    }
    std::vector<ov::float16> ws_vals(N * (D / w_gs));
    for (size_t i = 0; i < ws_vals.size(); ++i) {
        ws_vals[i] = ov::float16(0.03125f + static_cast<float>(i % 5) * 0.0078125f);
    }
    set_values(gamma_pre, gp_vals);
    set_values(gamma_main, gm_vals);
    set_values(weights_mem, w_vals);
    set_values(w_scale_mem, ws_vals);

    std::vector<float> w_deq(N * D);
    for (size_t n = 0; n < N; ++n) {
        for (size_t k = 0; k < D; ++k) {
            w_deq[n * D + k] = static_cast<float>(w_vals[n * D + k]) * static_cast<float>(ws_vals[n * (D / w_gs) + (k / w_gs)]);
        }
    }

    dynamic_quantize::Attributes dq_config;
    dq_config.quantization_type = QuantizationType::Symmetric;
    dq_config.quantization_dt = data_types::i8;
    dq_config.scale_dt = data_types::f16;
    dq_config.zp_dt = data_types::dynamic;
    dq_config.group_sizes = {1, 1, w_gs};
    dq_config.scales_zp_output_order = {0, 1, 2};
    dq_config.output_storage_type = OutputStorageType::Planar;

    const std::vector<bool> dq_modes = engine.get_device_info().supports_immad
                                           ? std::vector<bool>{false, true}
                                           : std::vector<bool>{false};

    for (bool with_dq : dq_modes) {
        for (bool swap_add_inputs : {false, true}) {
            const layout dyn_full_lay{ov::PartialShape{-1, -1, static_cast<int64_t>(D)}, data_types::f16, format::bfyx};
            const layout dyn_pa_lay{ov::PartialShape{-1, 1, static_cast<int64_t>(D)}, data_types::f16, format::bfyx};

            topology topo;
            topo.add(input_layout("x_full", dyn_full_lay));
            topo.add(input_layout("res_pa_in", dyn_pa_lay));
            topo.add(input_layout("delta2", dyn_full_lay));
            topo.add(data("gamma_pre", gamma_pre));
            topo.add(data("gamma_main", gamma_main));
            // 1-user RMS([?, 1, 128]) feeding Add([?, ?, 128], [?, 1, 128]) — must NOT block Add -> rms_main fusion!
            topo.add(rms("pre_norm", input_info("res_pa_in"), input_info("gamma_pre"), epsilon));
            if (swap_add_inputs) {
                topo.add(eltwise("res_add", {input_info("pre_norm"), input_info("x_full")}, eltwise_mode::sum, data_types::f16));
            } else {
                topo.add(eltwise("res_add", {input_info("x_full"), input_info("pre_norm")}, eltwise_mode::sum, data_types::f16));
            }
            topo.add(rms("rms_main", input_info("res_add"), input_info("gamma_main"), epsilon));
            if (with_dq) {
                topo.add(data("weights", weights_mem));
                topo.add(data("w_scale", w_scale_mem));
                topo.add(dynamic_quantize("dyn_quan", input_info("rms_main"), dq_config));
                topo.add(fully_connected("fc",
                                         input_info("dyn_quan", 0),
                                         "weights",
                                         "",
                                         "w_scale",
                                         "",
                                         input_info("dyn_quan", 1),
                                         input_info(),
                                         input_info(),
                                         data_types::f16,
                                         3,
                                         2));
                topo.add(reorder("main_out", input_info("fc"), layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
            } else {
                topo.add(reorder("main_out", input_info("rms_main"), layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
            }
            topo.add(eltwise("next_res", {input_info("res_add"), input_info("delta2")}, eltwise_mode::sum, data_types::f16));
            topo.add(reorder("sum_out", input_info("next_res"), layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));

            auto cfg = get_test_default_config(engine);
            cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            cfg.set_property(ov::intel_gpu::optimize_data(true));
            network net(engine, topo, cfg);

            const auto org_ids = net.get_all_primitive_org_ids();
            EXPECT_EQ(std::find(org_ids.begin(), org_ids.end(), "res_add"), org_ids.end())
                << "res_add was not fused for with_dq=" << with_dq << " swap=" << swap_add_inputs;
            if (with_dq) {
                EXPECT_EQ(std::find(org_ids.begin(), org_ids.end(), "dyn_quan"), org_ids.end());
            }
            auto rms_inst = net.get_primitive("rms_main");
            ASSERT_NE(rms_inst, nullptr);
            EXPECT_EQ(rms_inst->outputs_memory_count(), with_dq ? 3u : 2u);
            EXPECT_EQ(rms_inst->get_impl()->get_kernel_name(), "rms_gpu_bfyx_opt");

            struct ShapeCase {
                size_t B;
                size_t F;
            };
            for (const auto& sc : {ShapeCase{4, 1}, ShapeCase{2, 3}, ShapeCase{64, 1}, ShapeCase{32, 3}}) {
                const ov::PartialShape full_ps{static_cast<int64_t>(sc.B), static_cast<int64_t>(sc.F), static_cast<int64_t>(D)};
                const ov::PartialShape pa_ps{static_cast<int64_t>(sc.B), 1, static_cast<int64_t>(D)};
                auto x_mem = engine.allocate_memory({full_ps, data_types::f16, format::bfyx});
                auto r_mem = engine.allocate_memory({pa_ps, data_types::f16, format::bfyx});
                auto d2_mem = engine.allocate_memory({full_ps, data_types::f16, format::bfyx});

                std::vector<ov::float16> xv(sc.B * sc.F * D), rv(sc.B * D), d2v(sc.B * sc.F * D);
                for (size_t i = 0; i < xv.size(); ++i) {
                    xv[i] = ov::float16(static_cast<float>(static_cast<int>((i * 13 + sc.B + sc.F) % 97) - 48) / 32.0f);
                    d2v[i] = ov::float16(static_cast<float>(static_cast<int>((i * 5 + 3) % 61) - 30) / 32.0f);
                }
                for (size_t i = 0; i < rv.size(); ++i) {
                    rv[i] = ov::float16(static_cast<float>(static_cast<int>((i * 7 + 5) % 89) - 44) / 32.0f);
                }
                set_values(x_mem, xv);
                set_values(r_mem, rv);
                set_values(d2_mem, d2v);

                net.set_input_data("x_full", x_mem);
                net.set_input_data("res_pa_in", r_mem);
                net.set_input_data("delta2", d2_mem);
                auto outs = net.execute();

                const size_t sum_port = with_dq ? 2u : 1u;
                EXPECT_EQ(rms_inst->get_output_layout(sum_port).get_shape(), (ov::Shape{sc.B, sc.F, D}));

                // Compute exact CPU reference for pre_norm([B, 1, D]), broadcast sum([B, F, D]), and rms_main (+ DQ -> FC)
                std::vector<float> pre_norm_ref(sc.B * D);
                for (size_t b = 0; b < sc.B; ++b) {
                    double sq = 0.0;
                    for (size_t d = 0; d < D; ++d) {
                        const float v = static_cast<float>(rv[b * D + d]);
                        sq += static_cast<double>(v) * static_cast<double>(v);
                    }
                    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + epsilon);
                    for (size_t d = 0; d < D; ++d) {
                        pre_norm_ref[b * D + d] =
                            static_cast<float>(ov::float16(static_cast<float>(rv[b * D + d]) * inv_rms * static_cast<float>(gp_vals[d])));
                    }
                }

                const bool dq_active = with_dq && (sc.B * sc.F > cfg.get_dynamic_quantization_threshold());
                std::vector<float> sum_ref(sc.B * sc.F * D);
                std::vector<float> main_ref(sc.B * sc.F * (with_dq ? N : D), 0.0f);
                std::vector<float> act_row(D);
                for (size_t b = 0; b < sc.B; ++b) {
                    for (size_t f = 0; f < sc.F; ++f) {
                        const size_t row = b * sc.F + f;
                        double sq = 0.0;
                        for (size_t d = 0; d < D; ++d) {
                            const size_t idx = row * D + d;
                            const float s = static_cast<float>(xv[idx]) + pre_norm_ref[b * D + d];
                            const float s_h = static_cast<float>(ov::float16(s));
                            sum_ref[idx] = static_cast<float>(ov::float16(s_h + static_cast<float>(d2v[idx])));
                            act_row[d] = s;
                            sq += static_cast<double>(s) * static_cast<double>(s);
                        }
                        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(D)) + epsilon);
                        for (size_t d = 0; d < D; ++d) {
                            act_row[d] = static_cast<float>(ov::float16(act_row[d] * inv_rms * static_cast<float>(gm_vals[d])));
                        }
                        if (!with_dq) {
                            for (size_t d = 0; d < D; ++d) {
                                main_ref[row * D + d] = act_row[d];
                            }
                        } else {
                            if (dq_active) {
                                const float min_max = static_cast<float>(ov::float16(0.003f));
                                float max_abs = min_max;
                                for (size_t d = 0; d < D; ++d) {
                                    max_abs = std::max(max_abs, std::fabs(act_row[d]));
                                }
                                const float max_h = static_cast<float>(ov::float16(max_abs));
                                const float q_scale = static_cast<float>(ov::float16(127.0f / max_h));
                                const float deq_scale = static_cast<float>(ov::float16(1.0f / q_scale));
                                for (size_t d = 0; d < D; ++d) {
                                    const float scaled_h = static_cast<float>(ov::float16(act_row[d] * q_scale));
                                    const float q = std::clamp(std::nearbyint(scaled_h), -127.0f, 127.0f);
                                    act_row[d] = q * deq_scale;
                                }
                            }
                            for (size_t n = 0; n < N; ++n) {
                                double acc = 0.0;
                                for (size_t d = 0; d < D; ++d) {
                                    acc += static_cast<double>(act_row[d]) * static_cast<double>(w_deq[n * D + d]);
                                }
                                main_ref[row * N + n] = static_cast<float>(acc);
                            }
                        }
                    }
                }

                {
                    cldnn::mem_lock<float, mem_lock_type::read> gs(outs.at("sum_out").get_memory(), get_test_stream());
                    ASSERT_EQ(outs.at("sum_out").get_layout().count(), sum_ref.size());
                    ASSERT_GE(gs.size(), sum_ref.size());
                    for (size_t i = 0; i < sum_ref.size(); ++i) {
                        ASSERT_NEAR(gs[i], sum_ref[i], 5e-3f)
                            << "sum_out B=" << sc.B << " F=" << sc.F << " swap=" << swap_add_inputs << " i=" << i;
                    }
                }
                {
                    cldnn::mem_lock<float, mem_lock_type::read> gm(outs.at("main_out").get_memory(), get_test_stream());
                    ASSERT_EQ(outs.at("main_out").get_layout().count(), main_ref.size());
                    ASSERT_GE(gm.size(), main_ref.size());
                    const float abs_tol = with_dq ? (dq_active ? 0.12f : 0.05f) : 0.01f;
                    const float rel_tol = with_dq ? (dq_active ? 0.03f : 0.015f) : 0.01f;
                    for (size_t i = 0; i < main_ref.size(); ++i) {
                        ASSERT_NEAR(gm[i], main_ref[i], std::max(abs_tol, std::fabs(main_ref[i]) * rel_tol))
                            << "main_out with_dq=" << with_dq << " B=" << sc.B << " F=" << sc.F
                            << " swap=" << swap_add_inputs << " i=" << i;
                    }
                }
            }
        }
    }
}
