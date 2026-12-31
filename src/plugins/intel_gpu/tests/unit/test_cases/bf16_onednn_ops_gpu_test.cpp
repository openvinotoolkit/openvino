// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include "random_generator.hpp"

#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/convolution.hpp>
#include <intel_gpu/primitives/gemm.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/pooling.hpp>
#include <intel_gpu/primitives/quantize.hpp>
#include <intel_gpu/primitives/concatenation.hpp>
#include <intel_gpu/primitives/reduce.hpp>
#include <intel_gpu/primitives/deconvolution.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/moe_gemm.hpp>

#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "ov_ops/moe_compressed.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

using namespace cldnn;
using namespace ::tests;

#ifdef ENABLE_ONEDNN_FOR_GPU

// Helper: generate random f32 values and convert to bf16
static std::vector<ov::bfloat16> generate_bf16_data(tests::random_generator& rg, size_t count) {
    auto f32_data = rg.generate_random_1d<float>(count, -1.0f, 1.0f);
    std::vector<ov::bfloat16> bf16_data(count);
    for (size_t i = 0; i < count; ++i) {
        bf16_data[i] = ov::bfloat16(f32_data[i]);
    }
    return bf16_data;
}

// Helper: compare f32 outputs with tolerance.
// bf16 keeps only 8 mantissa bits, so an output element whose magnitude sits far below the tensor
// peak is dominated by cancellation noise rather than by kernel error. Gate the relative check with
// an absolute floor derived from the peak magnitude; the previous fixed 1e-5 cutoff was calibrated
// for f32 and is ~250x below the bf16 noise floor of these networks.
static void compare_outputs(const std::vector<float>& ref, const std::vector<float>& actual, float tolerance) {
    ASSERT_EQ(ref.size(), actual.size());

    constexpr float bf16_unit_roundoff = 1.0f / 256;  // 8 explicit mantissa bits
    float peak = 0.f;
    for (auto v : ref)
        peak = std::max(peak, std::abs(v));
    const float abs_tolerance = std::max(peak * bf16_unit_roundoff, 1e-5f);

    for (size_t i = 0; i < ref.size(); ++i) {
        const float abs_err = std::abs(actual[i] - ref[i]);
        if (abs_err <= abs_tolerance)
            continue;
        const float rel_err = abs_err / std::max(std::abs(ref[i]), 1e-5f);
        ASSERT_LT(rel_err, tolerance)
            << "Relative error at index " << i << ": " << rel_err
            << " (ref=" << ref[i] << ", actual=" << actual[i]
            << ", abs_err=" << abs_err << ", abs_tolerance=" << abs_tolerance << ")";
    }
}

// Helper: run a network and get output as f32 vector
// If force_onednn_for is non-empty, forces the given primitive to use oneDNN implementation.
static std::vector<float> run_network_get_f32_output(engine& eng, topology& tp,
                                                      const std::string& input_name, memory::ptr input_mem,
                                                      const std::string& output_name,
                                                      const std::string& force_onednn_for = "") {
    ExecutionConfig config = get_test_default_config(eng);
    config.set_property(ov::intel_gpu::optimize_data(true));
    if (!force_onednn_for.empty()) {
        ov::intel_gpu::ImplementationDesc onednn_impl = { format::bfyx, "", impl_types::onednn };
        config.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{ {force_onednn_for, onednn_impl} }));
    }
    network net(eng, tp, config);
    net.set_input_data(input_name, input_mem);
    auto outputs = net.execute();
    auto out_mem = outputs.at(output_name).get_memory();
    mem_lock<float> out_ptr(out_mem, get_test_stream());
    return std::vector<float>(out_ptr.begin(), out_ptr.end());
}

// =====================================================
// TEST: Convolution bf16
// =====================================================
TEST(bf16_onednn_ops, convolution_bf16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "BF16 oneDNN requires XMX/DPAS support (Xe-HPG+)";

    tests::random_generator rg("bf16_conv");
    const int batch = 1, in_f = 16, in_y = 8, in_x = 8;
    const int out_f = 16, k_y = 3, k_x = 3;

    auto input_bf16 = generate_bf16_data(rg, batch * in_f * in_y * in_x);
    auto weights_bf16 = generate_bf16_data(rg, out_f * in_f * k_y * k_x);

    // Convert bf16 data to f32 for reference
    std::vector<float> input_f32(input_bf16.size());
    std::vector<float> weights_f32(weights_bf16.size());
    for (size_t i = 0; i < input_bf16.size(); ++i) input_f32[i] = static_cast<float>(input_bf16[i]);
    for (size_t i = 0; i < weights_bf16.size(); ++i) weights_f32[i] = static_cast<float>(weights_bf16[i]);

    // BF16 path
    auto input_mem_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { batch, in_f, in_x, in_y } });
    auto weights_mem_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { out_f, in_f, k_x, k_y } });
    set_values(input_mem_bf16, input_bf16);
    set_values(weights_mem_bf16, weights_bf16);

    topology tp_bf16;
    tp_bf16.add(input_layout("input", input_mem_bf16->get_layout()));
    tp_bf16.add(data("weights", weights_mem_bf16));
    tp_bf16.add(convolution("conv", input_info("input"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    tp_bf16.add(reorder("output", input_info("conv"), format::bfyx, data_types::f32));

    auto result_bf16 = run_network_get_f32_output(engine, tp_bf16, "input", input_mem_bf16, "output", "conv");

    // F32 reference path
    auto input_mem_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { batch, in_f, in_x, in_y } });
    auto weights_mem_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { out_f, in_f, k_x, k_y } });
    set_values(input_mem_f32, input_f32);
    set_values(weights_mem_f32, weights_f32);

    topology tp_f32;
    tp_f32.add(input_layout("input", input_mem_f32->get_layout()));
    tp_f32.add(data("weights", weights_mem_f32));
    tp_f32.add(convolution("conv", input_info("input"), "weights", "", 1, {1, 1}, {1, 1}, {1, 1}, {1, 1}, false));
    tp_f32.add(reorder("output", input_info("conv"), format::bfyx, data_types::f32));

    auto result_f32 = run_network_get_f32_output(engine, tp_f32, "input", input_mem_f32, "output");

    // bf16 has 7-bit mantissa → ~0.8% relative error per multiply-accumulate
    // With 16 input channels and 3x3 kernel = 144 MACs, error can accumulate
    compare_outputs(result_f32, result_bf16, 0.05f);  // 5% tolerance
}

// =====================================================
// TEST: Convolution with bias and fused post-ops for each destination type, f16 vs bf16 parity
// Float destination is the compute type: the static conv output type follows the src unless a fused op changes it
// =====================================================
struct conv_post_ops_params {
    data_types compute_type;
    data_types output_type;
    uint32_t kernel;
};

class bf16_onednn_conv_post_ops : public ::testing::TestWithParam<conv_post_ops_params> {};

TEST_P(bf16_onednn_conv_post_ops, bias_relu) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "The test is skipped (device does not support immad)";

    tests::random_generator rg("bf16_conv_post_ops");
    const int in_f = 16, out_f = 32, spatial = 8;
    const int k = static_cast<int>(p.kernel);
    const ptrdiff_t pad = k / 2;
    const bool int_output = p.output_type == data_types::u8 || p.output_type == data_types::i8;

    // bf16-representable values, so the f16 and f32 paths see the same inputs
    auto input = generate_bf16_data(rg, in_f * spatial * spatial);
    auto weights = generate_bf16_data(rg, out_f * in_f * k * k);
    auto bias = generate_bf16_data(rg, out_f);

    auto make_mem = [&](const ov::PartialShape& shape, data_types dt, const std::vector<ov::bfloat16>& values) {
        auto mem = engine.allocate_memory({shape, dt, format::bfyx});
        std::vector<float> f32(values.begin(), values.end());
        if (dt == data_types::bf16) {
            set_values(mem, values);
        } else if (dt == data_types::f16) {
            set_values(mem, std::vector<ov::float16>(f32.begin(), f32.end()));
        } else {
            set_values(mem, f32);
        }
        return mem;
    };

    auto run = [&](data_types dt, bool check_impl) {
        auto in_mem = make_mem({1, in_f, spatial, spatial}, dt, input);
        topology tp;
        tp.add(input_layout("input", in_mem->get_layout()));
        tp.add(data("weights", make_mem({out_f, in_f, k, k}, dt, weights)));
        tp.add(data("bias", make_mem({1, out_f, 1, 1}, dt, bias)));
        tp.add(convolution("conv", input_info("input"), "weights", "bias", 1, {1, 1}, {1, 1}, {pad, pad}, {pad, pad}, false));
        tp.add(activation("relu", input_info("conv"), activation_func::relu));
        std::string last = "relu";
        if (int_output) {
            const bool is_u8 = p.output_type == data_types::u8;
            auto scalar = [&](float v) {
                auto mem = engine.allocate_memory({{1, 1, 1, 1}, data_types::f32, format::bfyx});
                set_values(mem, {v});
                return mem;
            };
            tp.add(data("in_lo", scalar(is_u8 ? 0.f : -8.f)));
            tp.add(data("in_hi", scalar(8.f)));
            tp.add(data("out_lo", scalar(is_u8 ? 0.f : -127.f)));
            tp.add(data("out_hi", scalar(is_u8 ? 255.f : 127.f)));
            tp.add(quantize("quantize", input_info("relu"), input_info("in_lo"), input_info("in_hi"),
                            input_info("out_lo"), input_info("out_hi"), is_u8 ? 256 : 255, p.output_type));
            last = "quantize";
        }
        tp.add(reorder("output", input_info(last), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        network net(engine, tp, config);
        net.set_input_data("input", in_mem);
        auto outputs = net.execute();

        if (check_impl) {
            auto impl = net.get_primitive("conv")->get_impl();
            EXPECT_NE(impl, nullptr);
            if (impl) {
                EXPECT_TRUE(impl->is_onednn()) << "conv selected " << impl->get_kernel_name();
            }
            auto executed = net.get_executed_primitive_ids();
            EXPECT_EQ(std::count(executed.begin(), executed.end(), "relu"), 0) << "relu was not fused into conv";
            EXPECT_EQ(std::count(executed.begin(), executed.end(), "quantize"), 0) << "quantize was not fused into conv";
        }

        mem_lock<float> out_ptr(outputs.at("output").get_memory(), get_test_stream());
        return std::vector<float>(out_ptr.begin(), out_ptr.end());
    };

    auto actual = run(p.compute_type, true);
    auto ref = run(data_types::f32, false);

    if (int_output) {
        // Accumulation order may move a value across one quantization step
        ASSERT_EQ(ref.size(), actual.size());
        for (size_t i = 0; i < ref.size(); ++i)
            ASSERT_NEAR(ref[i], actual[i], 1.f) << "index " << i;
    } else {
        compare_outputs(ref, actual, 0.05f);
    }
}

INSTANTIATE_TEST_SUITE_P(
    bf16_onednn_ops,
    bf16_onednn_conv_post_ops,
    ::testing::ValuesIn([] {
        std::vector<conv_post_ops_params> params;
        for (auto compute : {data_types::f16, data_types::bf16})
            for (auto out : {compute, data_types::u8, data_types::i8})
                for (uint32_t kernel : {1u, 3u})
                    params.push_back({compute, out, kernel});
        return params;
    }()),
    [](const ::testing::TestParamInfo<conv_post_ops_params>& info) {
        return ov::element::Type(info.param.compute_type).get_type_name() + "_to_" +
               ov::element::Type(info.param.output_type).get_type_name() + "_k" + std::to_string(info.param.kernel);
    });

// =====================================================
// TEST: Gemm bf16
// =====================================================
TEST(bf16_onednn_ops, gemm_bf16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "BF16 oneDNN requires XMX/DPAS support (Xe-HPG+)";

    tests::random_generator rg("bf16_gemm");

    const int M = 16, K = 32, N = 16;

    auto input0_bf16 = generate_bf16_data(rg, M * K);
    auto input1_bf16 = generate_bf16_data(rg, K * N);

    std::vector<float> input0_f32(input0_bf16.size());
    std::vector<float> input1_f32(input1_bf16.size());
    for (size_t i = 0; i < input0_bf16.size(); ++i) input0_f32[i] = static_cast<float>(input0_bf16[i]);
    for (size_t i = 0; i < input1_bf16.size(); ++i) input1_f32[i] = static_cast<float>(input1_bf16[i]);

    // BF16 path
    auto mem0_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { 1, 1, K, M } });
    auto mem1_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { 1, 1, N, K } });
    set_values(mem0_bf16, input0_bf16);
    set_values(mem1_bf16, input1_bf16);

    topology tp_bf16;
    tp_bf16.add(input_layout("input0", mem0_bf16->get_layout()));
    tp_bf16.add(input_layout("input1", mem1_bf16->get_layout()));
    tp_bf16.add(gemm("gemm", { input_info("input0"), input_info("input1") }, data_types::bf16, false, false));
    tp_bf16.add(reorder("output", input_info("gemm"), format::bfyx, data_types::f32));

    ExecutionConfig config_bf16 = get_test_default_config(engine);
    config_bf16.set_property(ov::intel_gpu::optimize_data(true));
    ov::intel_gpu::ImplementationDesc gemm_onednn_impl = { format::bfyx, "", impl_types::onednn };
    config_bf16.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{ {"gemm", gemm_onednn_impl} }));
    network net_bf16(engine, tp_bf16, config_bf16);
    net_bf16.set_input_data("input0", mem0_bf16);
    net_bf16.set_input_data("input1", mem1_bf16);
    auto outputs_bf16 = net_bf16.execute();
    auto out_bf16 = outputs_bf16.at("output").get_memory();
    mem_lock<float> result_bf16_ptr(out_bf16, get_test_stream());
    std::vector<float> result_bf16(result_bf16_ptr.begin(), result_bf16_ptr.end());

    // F32 reference path
    auto mem0_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, K, M } });
    auto mem1_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { 1, 1, N, K } });
    set_values(mem0_f32, input0_f32);
    set_values(mem1_f32, input1_f32);

    topology tp_f32;
    tp_f32.add(input_layout("input0", mem0_f32->get_layout()));
    tp_f32.add(input_layout("input1", mem1_f32->get_layout()));
    tp_f32.add(gemm("gemm", { input_info("input0"), input_info("input1") }, data_types::f32, false, false));
    tp_f32.add(reorder("output", input_info("gemm"), format::bfyx, data_types::f32));

    ExecutionConfig config_f32 = get_test_default_config(engine);
    config_f32.set_property(ov::intel_gpu::optimize_data(true));
    network net_f32(engine, tp_f32, config_f32);
    net_f32.set_input_data("input0", mem0_f32);
    net_f32.set_input_data("input1", mem1_f32);
    auto outputs_f32 = net_f32.execute();
    auto out_f32 = outputs_f32.at("output").get_memory();
    mem_lock<float> result_f32_ptr(out_f32, get_test_stream());
    std::vector<float> result_f32(result_f32_ptr.begin(), result_f32_ptr.end());

    compare_outputs(result_f32, result_bf16, 0.05f);
}

// =====================================================
// TEST: Fully Connected bf16
// =====================================================
TEST(bf16_onednn_ops, fully_connected_bf16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "BF16 oneDNN requires XMX/DPAS support (Xe-HPG+)";

    tests::random_generator rg("bf16_fc");

    const int batch = 4, input_f = 64, output_f = 32;

    auto input_bf16 = generate_bf16_data(rg, batch * input_f);
    auto weights_bf16 = generate_bf16_data(rg, output_f * input_f);

    std::vector<float> input_f32(input_bf16.size());
    std::vector<float> weights_f32(weights_bf16.size());
    for (size_t i = 0; i < input_bf16.size(); ++i) input_f32[i] = static_cast<float>(input_bf16[i]);
    for (size_t i = 0; i < weights_bf16.size(); ++i) weights_f32[i] = static_cast<float>(weights_bf16[i]);

    // BF16 path
    auto input_mem_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { batch, input_f, 1, 1 } });
    auto weights_mem_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { output_f, input_f, 1, 1 } });
    set_values(input_mem_bf16, input_bf16);
    set_values(weights_mem_bf16, weights_bf16);

    topology tp_bf16;
    tp_bf16.add(input_layout("input", input_mem_bf16->get_layout()));
    tp_bf16.add(data("weights", weights_mem_bf16));
    tp_bf16.add(fully_connected("fc", input_info("input"), "weights"));
    tp_bf16.add(reorder("output", input_info("fc"), format::bfyx, data_types::f32));

    auto result_bf16 = run_network_get_f32_output(engine, tp_bf16, "input", input_mem_bf16, "output", "fc");

    // F32 reference path
    auto input_mem_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { batch, input_f, 1, 1 } });
    auto weights_mem_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { output_f, input_f, 1, 1 } });
    set_values(input_mem_f32, input_f32);
    set_values(weights_mem_f32, weights_f32);

    topology tp_f32;
    tp_f32.add(input_layout("input", input_mem_f32->get_layout()));
    tp_f32.add(data("weights", weights_mem_f32));
    tp_f32.add(fully_connected("fc", input_info("input"), "weights"));
    tp_f32.add(reorder("output", input_info("fc"), format::bfyx, data_types::f32));

    auto result_f32 = run_network_get_f32_output(engine, tp_f32, "input", input_mem_f32, "output");

    compare_outputs(result_f32, result_bf16, 0.05f);
}

// =====================================================
// TEST: Pooling (avg) bf16
// =====================================================
TEST(bf16_onednn_ops, pooling_avg_bf16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "BF16 oneDNN requires XMX/DPAS support (Xe-HPG+)";

    tests::random_generator rg("bf16_pool");

    const int batch = 1, features = 16, in_y = 8, in_x = 8;
    auto input_bf16 = generate_bf16_data(rg, batch * features * in_y * in_x);

    std::vector<float> input_f32(input_bf16.size());
    for (size_t i = 0; i < input_bf16.size(); ++i) input_f32[i] = static_cast<float>(input_bf16[i]);

    // BF16 path
    auto input_mem_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { batch, features, in_x, in_y } });
    set_values(input_mem_bf16, input_bf16);

    topology tp_bf16;
    tp_bf16.add(input_layout("input", input_mem_bf16->get_layout()));
    tp_bf16.add(pooling("pool", input_info("input"), pooling_mode::average, { 2, 2 }, { 2, 2 }));
    tp_bf16.add(reorder("output", input_info("pool"), format::bfyx, data_types::f32));

    auto result_bf16 = run_network_get_f32_output(engine, tp_bf16, "input", input_mem_bf16, "output", "pool");

    // F32 reference path
    auto input_mem_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { batch, features, in_x, in_y } });
    set_values(input_mem_f32, input_f32);

    topology tp_f32;
    tp_f32.add(input_layout("input", input_mem_f32->get_layout()));
    tp_f32.add(pooling("pool", input_info("input"), pooling_mode::average, { 2, 2 }, { 2, 2 }));
    tp_f32.add(reorder("output", input_info("pool"), format::bfyx, data_types::f32));

    auto result_f32 = run_network_get_f32_output(engine, tp_f32, "input", input_mem_f32, "output");

    compare_outputs(result_f32, result_bf16, 0.02f);  // pooling is simple avg, low error
}

// =====================================================
// TEST: Concatenation bf16
// =====================================================
TEST(bf16_onednn_ops, concatenation_bf16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "BF16 oneDNN requires XMX/DPAS support (Xe-HPG+)";

    tests::random_generator rg("bf16_concat");

    const int batch = 1, f1 = 8, f2 = 8, y = 4, x = 4;
    auto data1_bf16 = generate_bf16_data(rg, batch * f1 * y * x);
    auto data2_bf16 = generate_bf16_data(rg, batch * f2 * y * x);

    std::vector<float> data1_f32(data1_bf16.size()), data2_f32(data2_bf16.size());
    for (size_t i = 0; i < data1_bf16.size(); ++i) data1_f32[i] = static_cast<float>(data1_bf16[i]);
    for (size_t i = 0; i < data2_bf16.size(); ++i) data2_f32[i] = static_cast<float>(data2_bf16[i]);

    // BF16 path
    auto mem1_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { batch, f1, x, y } });
    auto mem2_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { batch, f2, x, y } });
    set_values(mem1_bf16, data1_bf16);
    set_values(mem2_bf16, data2_bf16);

    topology tp_bf16;
    tp_bf16.add(input_layout("in1", mem1_bf16->get_layout()));
    tp_bf16.add(input_layout("in2", mem2_bf16->get_layout()));
    tp_bf16.add(concatenation("concat", { input_info("in1"), input_info("in2") }, 1));
    tp_bf16.add(reorder("output", input_info("concat"), format::bfyx, data_types::f32));

    ExecutionConfig config_bf16 = get_test_default_config(engine);
    config_bf16.set_property(ov::intel_gpu::optimize_data(true));
    ov::intel_gpu::ImplementationDesc concat_onednn_impl = { format::bfyx, "", impl_types::onednn };
    config_bf16.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{ {"concat", concat_onednn_impl} }));
    network net_bf16(engine, tp_bf16, config_bf16);
    net_bf16.set_input_data("in1", mem1_bf16);
    net_bf16.set_input_data("in2", mem2_bf16);
    auto outputs_bf16 = net_bf16.execute();
    auto out_bf16 = outputs_bf16.at("output").get_memory();
    mem_lock<float> result_bf16_ptr(out_bf16, get_test_stream());
    std::vector<float> result_bf16(result_bf16_ptr.begin(), result_bf16_ptr.end());

    // F32 reference
    auto mem1_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { batch, f1, x, y } });
    auto mem2_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { batch, f2, x, y } });
    set_values(mem1_f32, data1_f32);
    set_values(mem2_f32, data2_f32);

    topology tp_f32;
    tp_f32.add(input_layout("in1", mem1_f32->get_layout()));
    tp_f32.add(input_layout("in2", mem2_f32->get_layout()));
    tp_f32.add(concatenation("concat", { input_info("in1"), input_info("in2") }, 1));
    tp_f32.add(reorder("output", input_info("concat"), format::bfyx, data_types::f32));

    ExecutionConfig config_f32 = get_test_default_config(engine);
    config_f32.set_property(ov::intel_gpu::optimize_data(true));
    network net_f32(engine, tp_f32, config_f32);
    net_f32.set_input_data("in1", mem1_f32);
    net_f32.set_input_data("in2", mem2_f32);
    auto outputs_f32 = net_f32.execute();
    auto out_f32 = outputs_f32.at("output").get_memory();
    mem_lock<float> result_f32_ptr(out_f32, get_test_stream());
    std::vector<float> result_f32(result_f32_ptr.begin(), result_f32_ptr.end());

    // Concatenation is just data movement, should be exact match
    compare_outputs(result_f32, result_bf16, 0.001f);
}

// =====================================================
// TEST: Reduce bf16 (parameterized over reduce_mode)
// Covers sum (unrestricted dtype branch) and sum_square/l1/l2
// (dtype-gated branch enabled for bf16 on Xe2+).
// =====================================================
struct reduce_bf16_params {
    reduce_mode mode;
    float tolerance;
    const char* name;
};

class bf16_onednn_reduce : public ::testing::TestWithParam<reduce_bf16_params> {};

TEST_P(bf16_onednn_reduce, mode) {
    const auto& p = GetParam();

    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "BF16 oneDNN requires XMX/DPAS support (Xe-HPG+)";

    tests::random_generator rg(std::string("bf16_reduce_") + p.name);

    const int batch = 1, features = 16, in_y = 4, in_x = 4;
    auto input_bf16 = generate_bf16_data(rg, batch * features * in_y * in_x);

    std::vector<float> input_f32(input_bf16.size());
    for (size_t i = 0; i < input_bf16.size(); ++i) input_f32[i] = static_cast<float>(input_bf16[i]);

    // BF16 path (force oneDNN reduce to ensure validate_impl is exercised)
    auto input_mem_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { batch, features, in_x, in_y } });
    set_values(input_mem_bf16, input_bf16);

    topology tp_bf16;
    tp_bf16.add(input_layout("input", input_mem_bf16->get_layout()));
    tp_bf16.add(reduce("reduce", input_info("input"), p.mode, {2, 3}, true));
    tp_bf16.add(reorder("output", input_info("reduce"), format::bfyx, data_types::f32));

    auto result_bf16 = run_network_get_f32_output(engine, tp_bf16, "input", input_mem_bf16, "output", "reduce");

    // F32 reference
    auto input_mem_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { batch, features, in_x, in_y } });
    set_values(input_mem_f32, input_f32);

    topology tp_f32;
    tp_f32.add(input_layout("input", input_mem_f32->get_layout()));
    tp_f32.add(reduce("reduce", input_info("input"), p.mode, {2, 3}, true));
    tp_f32.add(reorder("output", input_info("reduce"), format::bfyx, data_types::f32));

    auto result_f32 = run_network_get_f32_output(engine, tp_f32, "input", input_mem_f32, "output");

    compare_outputs(result_f32, result_bf16, p.tolerance);
}

INSTANTIATE_TEST_SUITE_P(
    bf16_onednn_ops,
    bf16_onednn_reduce,
    ::testing::Values(
        reduce_bf16_params{ reduce_mode::sum,        0.05f, "sum" },
        reduce_bf16_params{ reduce_mode::l1,         0.05f, "l1" },
        reduce_bf16_params{ reduce_mode::l2,         0.05f, "l2" },
        reduce_bf16_params{ reduce_mode::sum_square, 0.05f, "sum_square" }
    ),
    [](const ::testing::TestParamInfo<reduce_bf16_params>& info) {
        return std::string(info.param.name);
    });

// =====================================================
// TEST: Deconvolution bf16
// =====================================================
TEST(bf16_onednn_ops, deconvolution_bf16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "BF16 oneDNN requires XMX/DPAS support (Xe-HPG+)";

    tests::random_generator rg("bf16_deconv");

    const int batch = 1, in_f = 16, in_y = 4, in_x = 4;
    const int out_f = 16, k_y = 3, k_x = 3;

    auto input_bf16 = generate_bf16_data(rg, batch * in_f * in_y * in_x);
    auto weights_bf16 = generate_bf16_data(rg, in_f * out_f * k_y * k_x);

    std::vector<float> input_f32(input_bf16.size());
    std::vector<float> weights_f32(weights_bf16.size());
    for (size_t i = 0; i < input_bf16.size(); ++i) input_f32[i] = static_cast<float>(input_bf16[i]);
    for (size_t i = 0; i < weights_bf16.size(); ++i) weights_f32[i] = static_cast<float>(weights_bf16[i]);

    // BF16 path
    auto input_mem_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { batch, in_f, in_x, in_y } });
    // Deconv weights: { out_f, in_f, k_x, k_y } — note: oneDNN expects { in_f, out_f, kx, ky } for deconv
    auto weights_mem_bf16 = engine.allocate_memory({ data_types::bf16, format::bfyx, { out_f, in_f, k_x, k_y } });
    set_values(input_mem_bf16, input_bf16);
    set_values(weights_mem_bf16, weights_bf16);

    topology tp_bf16;
    tp_bf16.add(input_layout("input", input_mem_bf16->get_layout()));
    tp_bf16.add(data("weights", weights_mem_bf16));
    tp_bf16.add(deconvolution("deconv", input_info("input"), "weights", ""));
    tp_bf16.add(reorder("output", input_info("deconv"), format::bfyx, data_types::f32));

    auto result_bf16 = run_network_get_f32_output(engine, tp_bf16, "input", input_mem_bf16, "output", "deconv");

    // F32 reference
    auto input_mem_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { batch, in_f, in_x, in_y } });
    auto weights_mem_f32 = engine.allocate_memory({ data_types::f32, format::bfyx, { out_f, in_f, k_x, k_y } });
    set_values(input_mem_f32, input_f32);
    set_values(weights_mem_f32, weights_f32);

    topology tp_f32;
    tp_f32.add(input_layout("input", input_mem_f32->get_layout()));
    tp_f32.add(data("weights", weights_mem_f32));
    tp_f32.add(deconvolution("deconv", input_info("input"), "weights", ""));
    tp_f32.add(reorder("output", input_info("deconv"), format::bfyx, data_types::f32));

    auto result_f32 = run_network_get_f32_output(engine, tp_f32, "input", input_mem_f32, "output");

    compare_outputs(result_f32, result_bf16, 0.05f);
}

// =====================================================
// TEST: Fully Connected bf16 activations x int8 compressed weights (mixed precision)
// =====================================================
TEST(bf16_onednn_ops, fully_connected_bf16_compressed_int8) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "BF16 oneDNN requires XMX/DPAS support (Xe-HPG+)";

    tests::random_generator rg("bf16_fc_compressed");

    const int batch = 4, input_f = 64, output_f = 32, group_size = 32;
    const int scale_groups = input_f / group_size;

    auto input_bf16 = generate_bf16_data(rg, batch * input_f);
    auto weights_data = rg.generate_random_1d<int8_t>(output_f * input_f, -4, 4);
    auto scale_data = rg.generate_random_1d<ov::float16>(output_f * scale_groups, -1.0f, 1.0f);

    auto input_mem = engine.allocate_memory({ ov::PartialShape{batch, 1, input_f}, data_types::bf16, format::bfyx });
    auto weights_mem = engine.allocate_memory({ ov::PartialShape{output_f, input_f}, data_types::i8, format::bfyx });
    auto scale_mem = engine.allocate_memory({ ov::PartialShape{output_f, scale_groups}, data_types::f16, format::bfyx });
    set_values(input_mem, input_bf16);
    set_values(weights_mem, weights_data);
    set_values(scale_mem, scale_data);

    topology tp;
    tp.add(input_layout("input", input_mem->get_layout()));
    tp.add(data("weights", weights_mem));
    tp.add(data("scale", scale_mem));
    tp.add(fully_connected("fc", input_info("input"), "weights", "", "scale", "", data_types::bf16, 3, 2));
    tp.add(reorder("output", input_info("fc"), format::bfyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ov::intel_gpu::ImplementationDesc fc_impl = { format::bfyx, "", impl_types::onednn };
    config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{{"fc", fc_impl}}));

    network net(engine, tp, config);
    net.set_input_data("input", input_mem);
    auto out_mem = net.execute().at("output").get_memory();
    mem_lock<float> result_ptr(out_mem, get_test_stream());
    std::vector<float> result(result_ptr.begin(), result_ptr.end());

    // F32 reference: decompressed_weight[o][i] = weights_i8[o][i] * scale[o][i/group_size]
    std::vector<float> ref(batch * output_f, 0.0f);
    for (int b = 0; b < batch; ++b) {
        for (int o = 0; o < output_f; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < input_f; ++i) {
                float w = static_cast<float>(weights_data[o * input_f + i]) *
                          static_cast<float>(scale_data[o * scale_groups + i / group_size]);
                acc += static_cast<float>(input_bf16[b * input_f + i]) * w;
            }
            ref[b * output_f + o] = acc;
        }
    }

    compare_outputs(ref, result, 0.1f);
}

// =====================================================
// TEST: MoE GEMM bf16 (bf16 vs f16 comparison)
// =====================================================
TEST(bf16_onednn_ops, moe_gemm_bf16) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP() << "BF16 oneDNN requires XMX/DPAS support (Xe-HPG+)";

    // Minimal config: 1 expert, 4 tokens, hidden=64, out=32
    const int num_experts = 1, num_tokens = 4, hidden = 64, out_N = 32;

    tests::random_generator rg("bf16_moe_gemm");
    auto input_f32 = rg.generate_random_1d<float>(num_tokens * hidden, -0.5f, 0.5f);
    auto weight_f32 = rg.generate_random_1d<float>(num_experts * out_N * hidden, -0.5f, 0.5f);

    ov::op::internal::MOECompressed::Config moe_config;
    moe_config.top_k = 1;
    moe_config.num_expert = num_experts;
    moe_config.has_batch_dim = false;
    moe_config.hidden_size = hidden;
    moe_config.inter_size = out_N;

    auto run_moe_gemm = [&](data_types act_dt) -> std::vector<float> {
        auto input_shape = ov::PartialShape{ov::Dimension(num_tokens), ov::Dimension(1), ov::Dimension(hidden)};
        auto weight_shape = ov::PartialShape{ov::Dimension(num_experts), ov::Dimension(out_N), ov::Dimension(hidden)};

        auto input_mem = engine.allocate_memory({input_shape, act_dt, format::bfyx});
        auto weight_mem = engine.allocate_memory({weight_shape, act_dt, format::bfyx});
        if (act_dt == data_types::bf16) {
            std::vector<ov::bfloat16> in_bf16(input_f32.size()), w_bf16(weight_f32.size());
            for (size_t i = 0; i < input_f32.size(); ++i) in_bf16[i] = ov::bfloat16(input_f32[i]);
            for (size_t i = 0; i < weight_f32.size(); ++i) w_bf16[i] = ov::bfloat16(weight_f32[i]);
            set_values(input_mem, in_bf16);
            set_values(weight_mem, w_bf16);
        } else {
            std::vector<ov::float16> in_f16(input_f32.size()), w_f16(weight_f32.size());
            for (size_t i = 0; i < input_f32.size(); ++i) in_f16[i] = ov::float16(input_f32[i]);
            for (size_t i = 0; i < weight_f32.size(); ++i) w_f16[i] = ov::float16(weight_f32[i]);
            set_values(input_mem, in_f16);
            set_values(weight_mem, w_f16);
        }

        // Expert routing: single expert, all tokens go to expert 0
        std::vector<int32_t> expert_ids = {0};
        std::vector<int32_t> offsets = {0};  // cumulative prefix: expert 0 starts at token 0
        std::vector<int32_t> token_lens = {num_tokens};

        auto eid_mem = engine.allocate_memory({ov::PartialShape{1}, data_types::i32, format::bfyx});
        auto off_mem = engine.allocate_memory({ov::PartialShape{1}, data_types::i32, format::bfyx});
        auto len_mem = engine.allocate_memory({ov::PartialShape{1}, data_types::i32, format::bfyx});
        set_values(eid_mem, expert_ids);
        set_values(off_mem, offsets);
        set_values(len_mem, token_lens);

        topology tp;
        tp.add(input_layout("input", input_mem->get_layout()));
        tp.add(data("weight", weight_mem));
        tp.add(input_layout("eid", eid_mem->get_layout()));
        tp.add(input_layout("off", off_mem->get_layout()));
        tp.add(input_layout("len", len_mem->get_layout()));
        std::vector<input_info> inputs = {input_info("input"), input_info("weight"),
                                          input_info("eid"), input_info("off"), input_info("len")};
        tp.add(moe_gemm("moe", inputs, moe_config));
        tp.add(reorder("output", input_info("moe"), format::bfyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::optimize_data(true));
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

        network net(engine, tp, config);
        net.set_input_data("input", input_mem);
        net.set_input_data("eid", eid_mem);
        net.set_input_data("off", off_mem);
        net.set_input_data("len", len_mem);
        auto out_mem = net.execute().at("output").get_memory();
        mem_lock<float> ptr(out_mem, get_test_stream());
        return std::vector<float>(ptr.begin(), ptr.end());
    };

    // oneDNN grouped matmul bf16 hits a vISA "bf_cvt_1: variable redeclaration" bug
    // in the JIT quantization path.
    // Fix: https://github.com/uxlfoundation/oneDNN/commit/772847a58c
    std::vector<float> result_bf16;
    try {
        result_bf16 = run_moe_gemm(data_types::bf16);
    } catch (const std::exception&) {
        GTEST_SKIP() << "moe_gemm bf16 hits oneDNN JIT bug (772847a58c not yet merged)";
    }
    auto result_f16 = run_moe_gemm(data_types::f16);

    compare_outputs(result_f16, result_bf16, 0.05f);
}

#endif  // ENABLE_ONEDNN_FOR_GPU
