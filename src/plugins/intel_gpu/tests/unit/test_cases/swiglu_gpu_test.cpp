// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include "intel_gpu/runtime/internal_properties.hpp"
#include "program_wrapper.h"

#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/swiglu.hpp>
#include "ov_ops/glu.hpp"
#include "swiglu_inst.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace cldnn;
using namespace ::tests;

class swiglu_gpu_test : public ::testing::TestWithParam<cldnn::format> {};

template <typename T>
void swiglu_ref(const memory::ptr input,
                memory::ptr output,
                int32_t swiglu_axis,
                int32_t gate_idx,
                int32_t glu_stride,
                float clamp_min,
                float clamp_max,
                float swish_beta = 1.0f,
                float up_add_val = 0.0f) {
    auto input_layout = input->get_layout();
    auto output_layout = output->get_layout();

    uint32_t batch_size = output_layout.batch();
    uint32_t feature_size = output_layout.feature();
    uint32_t y_size = output_layout.spatial(1);
    uint32_t x_size = output_layout.spatial(0);

    cldnn::mem_lock<T> src(input, get_test_stream());
    cldnn::mem_lock<T> dst(output, get_test_stream());

    for (uint32_t b = 0; b < batch_size; ++b) {
        auto b_in = b;
        if (glu_stride == 2 && swiglu_axis == 0)
            b_in *= 2;
        for (uint32_t f = 0; f < feature_size; ++f) {
            auto f_in = f;
            if (glu_stride == 2 && swiglu_axis == 1)
                f_in *= 2;
            for (uint32_t y = 0; y < y_size; ++y) {
                auto y_in = y;
                if (glu_stride == 2 && swiglu_axis == 2)
                    y_in *= 2;
                for (uint32_t x = 0; x < x_size; ++x) {
                    auto x_in = x;
                    if (glu_stride == 2 && swiglu_axis == 3)
                        x_in *= 2;
                    size_t src_offset = input_layout.get_linear_offset({static_cast<int32_t>(b_in), static_cast<int32_t>(f_in),
                                                                        static_cast<int32_t>(x_in), static_cast<int32_t>(y_in), 0, 0});
                    size_t dst_offset = output_layout.get_linear_offset({static_cast<int32_t>(b), static_cast<int32_t>(f),
                                                                        static_cast<int32_t>(x), static_cast<int32_t>(y), 0, 0});
                    T gate = src[src_offset];
                    T up = (glu_stride == 2) ? src[src_offset + 1] : src[src_offset + static_cast<size_t>(glu_stride)];
                    if (gate_idx == 1) {
                        std::swap(gate, up);
                    }
                    if (clamp_min != clamp_max) {
                        gate = std::min(static_cast<T>(clamp_max), gate);
                        up = std::min(static_cast<T>(clamp_max), std::max(static_cast<T>(clamp_min), up));
                    }
                    gate = (gate / (static_cast<T>(1) + (std::exp((-(static_cast<T>(swish_beta) * gate))))));
                    T res = (up + up_add_val) * gate;
                    dst[dst_offset] = res;
                }
            }
        }
     }
}

TEST(swiglu_gpu_test, swiglu_test_bfyx_dyn) {
    auto& engine = get_test_engine();

    auto input_layout_dynamic = layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 6},
                                       data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({ov::PartialShape{2, 1, 6}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{2, 1, 3}, data_types::f32, format::bfyx});

    set_values(input_mem, {
        0.049011f, 0.000260f, -0.176636f, 0.016098f, 0.279297f, 0.036377f,
        -0.127686f, 0.066650f, -0.394043f, -0.135620f, 0.040985f, -0.011589f
    });

    swiglu_ref<float>(input_mem, output_ref, 2, 0, 3, 0., 0.);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(swiglu("swiglu", input_info("input"), -1, 3, ov::op::internal::GLU::GluType::Swish, 0, tensor()));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input", input_mem);

    auto inst = network.get_primitive("swiglu");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "swiglu");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(swiglu_gpu_test, swiglu_test_bfyx_dyn_clamp) {
    auto& engine = get_test_engine();

    auto input_layout_dynamic = layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 6}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({ov::PartialShape{2, 1, 6}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{2, 1, 3}, data_types::f32, format::bfyx});

    auto clamp_min = -0.7;
    auto clamp_max = 7.0;

    set_values(input_mem, {4.9011f, 2.60f, -1.76636f, 0.16098f, 2.79297f, 3.6377f, -0.127686f, 6.6650f, -3.94043f, -1.35620f, 4.0985f, -1.1589f});

    swiglu_ref<float>(input_mem, output_ref, 2, 0, 3, clamp_min, clamp_max);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(swiglu("swiglu", input_info("input"), -1, 3, ov::op::internal::GLU::GluType::Swish, 0, clamp_min, clamp_max, 1.0f, 0.0f, tensor()));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input", input_mem);

    auto inst = network.get_primitive("swiglu");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "swiglu");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

TEST(swiglu_gpu_test, swiglu_test_bfyx_dyn_clamp_swish_beta_up_add_val) {
    auto& engine = get_test_engine();
    ov::PartialShape input_shape = ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(), 6};
    auto input_layout_dynamic = layout{input_shape, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({ov::PartialShape{2, 1, 6}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{2, 1, 3}, data_types::f32, format::bfyx});

    auto clamp_min = -0.7f;
    auto clamp_max = 7.0f;

    int32_t gate_idx = 0;
    int32_t glu_stride = 2;
    float swish_beta = 1.2f;
    float up_add_val = 1.0f;

    set_values(input_mem, {4.9011f, 2.60f, -1.76636f, 0.16098f, 2.79297f, 3.6377f, -0.127686f, 6.6650f, -3.94043f, -1.35620f, 4.0985f, -1.1589f});

    swiglu_ref<float>(input_mem, output_ref, 2, gate_idx, glu_stride, clamp_min, clamp_max, swish_beta, up_add_val);

    topology topology;
    topology.add(input_layout("input", input_layout_dynamic));
    topology.add(swiglu("swiglu", input_info("input"), -1, glu_stride, ov::op::internal::GLU::GluType::Swish, gate_idx, clamp_min, clamp_max, swish_beta, up_add_val, tensor()));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);

    network.set_input_data("input", input_mem);

    auto inst = network.get_primitive("swiglu");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "swiglu");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

// Regression: stride==2 + gate_idx=1 (GPT-OSS). OPT kernel previously read input[y+GLU_STRIDE]
// for gate instead of input[y+1], causing OOB on the last x. Static shape forces OPT.
TEST(swiglu_gpu_test, swiglu_test_bfyx_static_clamp_swish_beta_up_add_val_gate_idx_1) {
    auto& engine = get_test_engine();
    auto input_layout_static = layout{ov::PartialShape{2, 1, 12}, data_types::f32, format::bfyx};
    auto input_mem = engine.allocate_memory({ov::PartialShape{2, 1, 12}, data_types::f32, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{2, 1, 6}, data_types::f32, format::bfyx});

    auto clamp_min = -0.7f;
    auto clamp_max = 7.0f;

    int32_t gate_idx = 1;
    int32_t glu_stride = 2;
    float swish_beta = 1.2f;
    float up_add_val = 1.0f;

    // Sequential values keep input[y+1] vs input[y+2] swish results distinguishable.
    set_values(input_mem, {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f,
        0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f, 8.5f, 9.5f, 10.5f, 11.5f,
    });

    swiglu_ref<float>(input_mem, output_ref, 2, gate_idx, glu_stride, clamp_min, clamp_max, swish_beta, up_add_val);

    topology topology;
    topology.add(input_layout("input", input_layout_static));
    // bfyx tensor for {2, 1, 6} -> b=2, f=1, x=6, y=1 (cldnn::tensor takes b, f, x, y)
    topology.add(swiglu("swiglu", input_info("input"), -1, glu_stride, ov::op::internal::GLU::GluType::Swish, gate_idx, clamp_min, clamp_max, swish_beta, up_add_val, cldnn::tensor(2, 1, 6, 1)));

    ExecutionConfig config = get_test_default_config(engine);
    // Bug lives in OPT kernel; default selector picks REF for these shapes.
    ov::intel_gpu::ImplForcingMap forced{
        {"swiglu", ov::intel_gpu::ImplementationDesc{format::bfyx, "swiglu_gpu_opt"}},
    };
    config.set_property(ov::intel_gpu::force_implementations(forced));

    network network(engine, topology, config);

    network.set_input_data("input", input_mem);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "swiglu");

    auto output = outputs.begin()->second.get_memory();
    cldnn::mem_lock<float> output_ptr(output, get_test_stream());
    cldnn::mem_lock<float> output_ref_ptr(output_ref, get_test_stream());

    for (unsigned int i = 0; i < output_ref->count(); ++i) {
        EXPECT_NEAR(output_ptr[i], output_ref_ptr[i], 1e-3);
    }
}

// ============================================================================
// BF16/F16 SwiGLU: reference computed in FP32 mirroring swiglu_gpu_opt/ref kernels.
// Input layout [1, C, W] bfyx (contiguous: index = c*W + x), output [1, C, W_out].
// Supports split mode (glu_stride > 2) and alternating mode (glu_stride == 2),
// gate_idx 0/1 and all three GLU types, plus clamp / swish_beta / up_add_val.
// ============================================================================
static void swiglu_ref_typed(data_types dt, const memory::ptr input, memory::ptr output,
                             int32_t C, int32_t W_out, int32_t glu_stride, int32_t gate_idx,
                             ov::op::internal::GLU::GluType glu_type,
                             float clamp_min, float clamp_max,
                             float swish_beta, float up_add_val) {
    cldnn::mem_lock<ov::bfloat16> src_bf16(input, get_test_stream());
    cldnn::mem_lock<ov::float16> src_f16(input, get_test_stream());
    cldnn::mem_lock<float> dst(output, get_test_stream());
    // Input row holds two halves (gates + values): W = 2 * W_out always.
    const int32_t W = 2 * W_out;

    auto read = [&](size_t i) -> float {
        return dt == data_types::bf16 ? static_cast<float>(src_bf16[i])
                                      : static_cast<float>(src_f16[i]);
    };

    for (int32_t c = 0; c < C; ++c) {
        for (int32_t x = 0; x < W_out; ++x) {
            const size_t base = static_cast<size_t>(c) * W;
            float gate, up;
            if (glu_stride == 2) {
                // alternating: pair is at (base + 2*x, base + 2*x + 1)
                if (gate_idx == 0) {
                    gate = read(base + 2 * x);
                    up = read(base + 2 * x + 1);
                } else {
                    up = read(base + 2 * x);
                    gate = read(base + 2 * x + 1);
                }
            } else {
                // split: input row is blocks of 2*glu_stride: [stride gates | stride values].
                // opt kernel: y = x + (x/stride)*stride => gate at 2*g*stride + i, value at +stride.
                // (classic config glu_stride == W_out degenerates to gate=x, value=x+W_out).
                const int32_t g = x / glu_stride;
                const int32_t i = x % glu_stride;
                const size_t gate_off = base + 2 * g * glu_stride + i;
                if (gate_idx == 0) {
                    gate = read(gate_off);
                    up = read(gate_off + glu_stride);
                } else {
                    up = read(gate_off);
                    gate = read(gate_off + glu_stride);
                }
            }
            if (glu_type == ov::op::internal::GLU::GluType::Swish &&
                (clamp_min > std::numeric_limits<float>::lowest() || clamp_max < std::numeric_limits<float>::max())) {
                gate = std::min(clamp_max, gate);
                up = std::min(clamp_max, std::max(clamp_min, up));
            }
            switch (glu_type) {
            case ov::op::internal::GLU::GluType::Swish:
                gate = gate / (1.0f + std::exp(-swish_beta * gate));
                break;
            case ov::op::internal::GLU::GluType::Gelu:
                gate = 0.5f * gate * (1.0f + std::erf(gate * 0.7071067811865475f));
                break;
            case ov::op::internal::GLU::GluType::Gelu_Tanh:
                gate = 0.5f * gate * (1.0f + std::tanh(0.79788458347320556640625f * gate * (1.0f + 0.044715f * gate * gate)));
                break;
            }
            float res = (up + up_add_val) * gate;
            dst[static_cast<size_t>(c) * W_out + x] = res;
        }
    }
}

// Runs a BF16/F16 swiglu network with forced kernel and compares against the FP32 reference.
static void run_swiglu(data_types dt, const std::string& kernel_name, int32_t C, int32_t W_out, int32_t glu_stride,
                       int32_t gate_idx, ov::op::internal::GLU::GluType glu_type,
                       float clamp_min, float clamp_max, float swish_beta, float up_add_val,
                       bool dynamic = false) {
    auto& engine = get_test_engine();
    // Split mode consumes 2*glu_stride inputs per glu_stride outputs (first half gates, second half
    // values for the classic glu_stride == W_out config); alternating (glu_stride==2) also needs 2*W_out.
    const int32_t W = 2 * W_out;

    auto input_layout_static = layout{ov::PartialShape{1, C, W}, dt, format::bfyx};
    auto input_mem = engine.allocate_memory({ov::PartialShape{1, C, W}, dt, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{1, C, W_out}, data_types::f32, format::bfyx});

    // Generate random values (7 significand bits for bf16, 10 for f16)
    if (dt == data_types::bf16)
        tests::set_random_values<ov::bfloat16>(input_mem, true, 7, 100);
    else
        tests::set_random_values<ov::float16>(input_mem, true, 10, 100);

    swiglu_ref_typed(dt, input_mem, output_ref, C, W_out, glu_stride, gate_idx, glu_type,
                     clamp_min, clamp_max, swish_beta, up_add_val);

    topology topology;
    topology.add(input_layout("input", input_layout_static));
    topology.add(swiglu("swiglu", input_info("input"), -1, glu_stride,
                        glu_type, gate_idx,
                        clamp_min, clamp_max, swish_beta, up_add_val,
                        cldnn::tensor(1, C, W_out, 1)));

    ExecutionConfig config = get_test_default_config(engine);
    if (dynamic)
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ov::intel_gpu::ImplForcingMap forced{
        {"swiglu", ov::intel_gpu::ImplementationDesc{format::bfyx, kernel_name}},
    };
    config.set_property(ov::intel_gpu::force_implementations(forced));

    network network(engine, topology, config);
    network.set_input_data("input", input_mem);
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "swiglu");
    auto output = outputs.at("swiglu").get_memory();

    cldnn::mem_lock<ov::bfloat16> gpu_bf16(output, get_test_stream());
    cldnn::mem_lock<ov::float16> gpu_f16(output, get_test_stream());
    cldnn::mem_lock<float> ref_ptr(output_ref, get_test_stream());
    auto read_gpu = [&](size_t i) -> float {
        return dt == data_types::bf16 ? static_cast<float>(gpu_bf16[i])
                                      : static_cast<float>(gpu_f16[i]);
    };

    // BF16 ~7 mantissa bits; F16 ~10 but accumulates in half on GPU -> slightly looser
    float abs_floor = (dt == data_types::bf16) ? 0.25f : 0.05f;
    float rel_tol = (dt == data_types::bf16) ? 0.01f : 0.03f;
    for (size_t i = 0; i < output_ref->count(); ++i) {
        float gpu_val = read_gpu(i);
        float ref_val = ref_ptr[i];
        float diff = std::abs(gpu_val - ref_val);
        float tolerance = std::max(abs_floor, std::abs(ref_val) * rel_tol);
        ASSERT_LE(diff, tolerance) << "Mismatch at i=" << i
            << " gpu=" << gpu_val << " ref=" << ref_val << " diff=" << diff;
    }
}

class swiglu_2dtype_test : public ::testing::TestWithParam<data_types> {};

static std::string swiglu_2dtype_test_name(testing::TestParamInfo<data_types> info) {
    return info.param == data_types::bf16 ? "bf16" : "f16";
}

INSTANTIATE_TEST_SUITE_P(smoke, swiglu_2dtype_test,
                         ::testing::Values(data_types::bf16, data_types::f16),
                         swiglu_2dtype_test_name);

// SwiGLU on the ref kernel, split mode, gate_idx=0, Swish
TEST_P(swiglu_2dtype_test, ref_split_swish) {
    run_swiglu(GetParam(), "swiglu_gpu_ref", /*C=*/4, /*W_out=*/512, /*glu_stride=*/512, /*gate_idx=*/0,
               ov::op::internal::GLU::GluType::Swish, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f);
}

// SwiGLU on the opt kernel, alternating mode (glu_stride==2), gate_idx=0, Swish
TEST_P(swiglu_2dtype_test, opt_alternating) {
    run_swiglu(GetParam(), "swiglu_gpu_opt", /*C=*/4, /*W_out=*/512, /*glu_stride=*/2, /*gate_idx=*/0,
               ov::op::internal::GLU::GluType::Swish, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f);
}

// SwiGLU on the ref kernel, alternating mode, gate_idx=1 (GPT-OSS style), Swish
TEST_P(swiglu_2dtype_test, ref_alternating_gate_idx_1) {
    run_swiglu(GetParam(), "swiglu_gpu_ref", /*C=*/4, /*W_out=*/512, /*glu_stride=*/2, /*gate_idx=*/1,
               ov::op::internal::GLU::GluType::Swish, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f);
}

// SwiGLU on the opt kernel, alternating mode, gate_idx=1, Swish
TEST_P(swiglu_2dtype_test, opt_alternating_gate_idx_1) {
    run_swiglu(GetParam(), "swiglu_gpu_opt", /*C=*/4, /*W_out=*/512, /*glu_stride=*/2, /*gate_idx=*/1,
               ov::op::internal::GLU::GluType::Swish, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f);
}

// SwiGLU on the opt kernel, split mode with block-interleaved stride 8
// (exercises the opt kernel's y = x + (x/stride)*stride indexing)
TEST_P(swiglu_2dtype_test, opt_split_block_stride) {
    run_swiglu(GetParam(), "swiglu_gpu_opt", /*C=*/4, /*W_out=*/512, /*glu_stride=*/8, /*gate_idx=*/0,
               ov::op::internal::GLU::GluType::Swish, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f);
}

// SwiGLU on the opt kernel, split mode, Gelu_Tanh activation
TEST_P(swiglu_2dtype_test, opt_gelu_tanh) {
    run_swiglu(GetParam(), "swiglu_gpu_opt", /*C=*/4, /*W_out=*/512, /*glu_stride=*/512, /*gate_idx=*/0,
               ov::op::internal::GLU::GluType::Gelu_Tanh, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f);
}

// SwiGLU on the ref kernel, split mode, Gelu activation
TEST_P(swiglu_2dtype_test, ref_gelu) {
    run_swiglu(GetParam(), "swiglu_gpu_ref", /*C=*/4, /*W_out=*/512, /*glu_stride=*/512, /*gate_idx=*/0,
               ov::op::internal::GLU::GluType::Gelu, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f);
}

// SwiGLU on the opt kernel, split mode, Swish with clamp + swish_beta + up_add_val
TEST_P(swiglu_2dtype_test, opt_clamp_beta_up_add_val) {
    run_swiglu(GetParam(), "swiglu_gpu_opt", /*C=*/4, /*W_out=*/512, /*glu_stride=*/512, /*gate_idx=*/0,
               ov::op::internal::GLU::GluType::Swish, -0.7f, 7.0f, 1.2f, 1.0f);
}

// SwiGLU on the ref kernel, split mode, Swish with clamp + swish_beta + up_add_val
TEST_P(swiglu_2dtype_test, ref_clamp_beta_up_add_val) {
    run_swiglu(GetParam(), "swiglu_gpu_ref", /*C=*/4, /*W_out=*/512, /*glu_stride=*/512, /*gate_idx=*/1,
               ov::op::internal::GLU::GluType::Swish, -0.7f, 7.0f, 1.2f, 1.0f);
}

// SwiGLU split mode on the opt kernel, matching the ViT action_expert MLP config
// input [1,10,8192] -> output [1,10,4096]
TEST_P(swiglu_2dtype_test, split_swish_large) {
    run_swiglu(GetParam(), "swiglu_gpu_opt", /*C=*/10, /*W_out=*/4096, /*glu_stride=*/4096, /*gate_idx=*/0,
               ov::op::internal::GLU::GluType::Swish, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f);
}

// SwiGLU with dynamic shape (auto kernel selection)
TEST_P(swiglu_2dtype_test, dynamic) {
    auto& engine = get_test_engine();
    const auto dt = GetParam();
    const int32_t C = 4, W_out = 512, glu_stride = 512, W = 2 * W_out;

    auto input_layout_dyn = layout{ov::PartialShape{1, ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                                   dt, format::bfyx};
    auto input_mem = engine.allocate_memory({ov::PartialShape{1, C, W}, dt, format::bfyx});
    auto output_ref = engine.allocate_memory({ov::PartialShape{1, C, W_out}, data_types::f32, format::bfyx});

    if (dt == data_types::bf16)
        tests::set_random_values<ov::bfloat16>(input_mem, true, 7, 100);
    else
        tests::set_random_values<ov::float16>(input_mem, true, 10, 100);
    swiglu_ref_typed(dt, input_mem, output_ref, C, W_out, glu_stride, 0,
                     ov::op::internal::GLU::GluType::Swish, std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f);

    topology topology;
    topology.add(input_layout("input", input_layout_dyn));
    topology.add(swiglu("swiglu", input_info("input"), -1, glu_stride,
                        ov::op::internal::GLU::GluType::Swish, 0,
                        std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max(), 1.0f, 0.0f, cldnn::tensor(1, C, W_out, 1)));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network(engine, topology, config);
    network.set_input_data("input", input_mem);
    auto inst = network.get_primitive("swiglu");
    ASSERT_TRUE(inst->get_impl() != nullptr);
    ASSERT_TRUE(inst->get_impl()->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "swiglu");
    auto output = outputs.at("swiglu").get_memory();

    cldnn::mem_lock<ov::bfloat16> gpu_bf16(output, get_test_stream());
    cldnn::mem_lock<ov::float16> gpu_f16(output, get_test_stream());
    cldnn::mem_lock<float> ref_ptr(output_ref, get_test_stream());
    auto read_gpu = [&](size_t i) -> float {
        return dt == data_types::bf16 ? static_cast<float>(gpu_bf16[i])
                                      : static_cast<float>(gpu_f16[i]);
    };

    float abs_floor = (dt == data_types::bf16) ? 0.25f : 0.05f;
    float rel_tol = (dt == data_types::bf16) ? 0.01f : 0.03f;
    for (size_t i = 0; i < output_ref->count(); ++i) {
        float gpu_val = read_gpu(i);
        float ref_val = ref_ptr[i];
        float diff = std::abs(gpu_val - ref_val);
        float tolerance = std::max(abs_floor, std::abs(ref_val) * rel_tol);
        ASSERT_LE(diff, tolerance) << "Mismatch at i=" << i
            << " gpu=" << gpu_val << " ref=" << ref_val << " diff=" << diff;
    }
}

namespace {

bool has_primitive_id(const network& net, const primitive_id& id) {
    const auto ids = net.get_all_primitive_ids();
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

dynamic_quantize::Attributes make_sym_i8_dq_attrs(size_t rank, size_t group_size, bool precomputed_reduction) {
    using DQ = ov::op::internal::DynamicQuantize;
    dynamic_quantize::Attributes attrs;
    attrs.quantization_type = DQ::QuantizationType::Symmetric;
    attrs.quantization_dt = ov::element::i8;
    attrs.scale_dt = ov::element::f16;
    attrs.zp_dt = ov::element::dynamic;
    attrs.group_sizes.assign(rank, 1U);
    attrs.group_sizes.back() = group_size;
    attrs.scales_zp_output_order.resize(rank);
    for (size_t i = 0U; i < rank; ++i) {
        attrs.scales_zp_output_order[i] = static_cast<uint64_t>(i);
    }
    attrs.output_storage_type = DQ::OutputStorageType::Planar;
    attrs.precomputed_reduction = precomputed_reduction;
    if (precomputed_reduction) {
        attrs.precomputed_reduction_dt = ov::element::i32;
    }
    return attrs;
}

void verify_swiglu_dq_f16_ref(const std::vector<ov::float16>& input_data,
                              size_t rows,
                              size_t out_row,
                              size_t group_size,
                              int64_t glu_stride,
                              size_t gate_idx,
                              float clamp_min,
                              float clamp_max,
                              float swish_beta,
                              float up_add_val,
                              float scale_factor,
                              const int8_t* payload_ptr,
                              const ov::float16* scale_ptr,
                              size_t scale_row_stride,
                              size_t scale_row_offset,
                              const int32_t* red_ptr) {
    const size_t in_row = 2U * out_row;
    const size_t groups = out_row / group_size;
    const bool use_clamp = clamp_min > std::numeric_limits<float>::lowest() ||
                           clamp_max < std::numeric_limits<float>::max();
    size_t payload_mismatches = 0U;

    for (size_t r = 0U; r < rows; ++r) {
        const size_t row_base = r * in_row;
        std::vector<double> values(out_row);
        for (size_t i = 0U; i < out_row; ++i) {
            double a = 0.0;
            double b = 0.0;
            if (glu_stride == 2) {
                a = static_cast<double>(input_data[row_base + 2U * i]);
                b = static_cast<double>(input_data[row_base + 2U * i + 1U]);
            } else {
                a = static_cast<double>(input_data[row_base + i]);
                b = static_cast<double>(input_data[row_base + out_row + i]);
            }
            double gate = (gate_idx == 0U) ? a : b;
            double up = (gate_idx == 0U) ? b : a;
            if (scale_factor > 0.0F) {
                gate *= static_cast<double>(scale_factor);
                up *= static_cast<double>(scale_factor);
            }
            if (use_clamp) {
                gate = std::min(static_cast<double>(clamp_max), gate);
                up = std::min(static_cast<double>(clamp_max), std::max(static_cast<double>(clamp_min), up));
            }
            gate = gate / (1.0 + std::exp(-static_cast<double>(swish_beta) * gate));
            double res = (up + static_cast<double>(up_add_val)) * gate;
            if (scale_factor > 0.0F) {
                res /= static_cast<double>(scale_factor);
            }
            values[i] = static_cast<double>(ov::float16(static_cast<float>(res)));
        }

        for (size_t g = 0U; g < groups; ++g) {
            double amax = 0.003;
            for (size_t i = g * group_size; i < (g + 1U) * group_size; ++i) {
                amax = std::max(amax, std::fabs(values[i]));
            }
            const double ref_scale = amax / 127.0;
            const size_t s_idx = r * scale_row_stride + scale_row_offset + g;
            EXPECT_NEAR(static_cast<double>(scale_ptr[s_idx]), ref_scale, ref_scale * 5e-3)
                << "row=" << r << " group=" << g;

            int32_t sum = 0;
            for (size_t i = g * group_size; i < (g + 1U) * group_size; ++i) {
                int64_t expected = std::lround(values[i] / ref_scale);
                expected = std::min<int64_t>(127, std::max<int64_t>(-127, expected));
                const int8_t actual = payload_ptr[r * out_row + i];
                if (std::labs(expected - static_cast<int64_t>(actual)) > 1) {
                    payload_mismatches++;
                }
                sum += static_cast<int32_t>(actual);
            }
            if (red_ptr != nullptr) {
                EXPECT_EQ(sum, red_ptr[r * groups + g]) << "row=" << r << " group=" << g;
            }
        }
    }
    EXPECT_EQ(payload_mismatches, 0U);
}

std::vector<ov::float16> make_deterministic_f16(size_t count, float scale = 1.0F) {
    std::vector<ov::float16> data(count);
    for (size_t i = 0U; i < count; ++i) {
        const float v = (static_cast<float>(static_cast<int>(i % 97U) - 48) / 24.0F) * scale;
        data[i] = ov::float16(v);
    }
    return data;
}

}  // namespace

TEST(swiglu_gpu_test, swiglu_dq_alternating_clamp_up_add) {
    auto& engine = get_test_engine();
    const ov::Shape in_shape{1, 4, 1, 512};
    constexpr size_t rows = 4U;
    constexpr size_t out_row = 256U;
    constexpr size_t group_size = 64U;
    constexpr float clamp_min = -7.0F;
    constexpr float clamp_max = 7.0F;
    constexpr float swish_beta = 1.702F;
    constexpr float up_add_val = 1.0F;

    auto input_mem = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    const auto input_data = make_deterministic_f16(ov::shape_size(in_shape), 4.0F);
    set_values(input_mem, input_data);

    for (size_t gate_idx : {0U, 1U}) {
        for (bool precomputed_reduction : {false, true}) {
            topology topology;
            topology.add(input_layout("input", input_mem->get_layout()));
            topology.add(swiglu("swiglu",
                                input_info("input"),
                                3,
                                2,
                                ov::op::internal::GLU::GluType::Swish,
                                gate_idx,
                                clamp_min,
                                clamp_max,
                                swish_beta,
                                up_add_val,
                                tensor()));
            topology.add(dynamic_quantize("dq",
                                          input_info("swiglu"),
                                          make_sym_i8_dq_attrs(4U, group_size, precomputed_reduction),
                                          4U,
                                          out_row));
            topology.add(reorder("out_data",
                                 input_info("dq", 0),
                                 layout{ov::Shape{1, 4, 1, out_row}, data_types::f32, format::bfyx}));

            ExecutionConfig config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::optimize_data(true));
            config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

            network net(engine, topology, config);
            net.set_input_data("input", input_mem);
            auto outputs = net.execute();
            ASSERT_NE(outputs.find("out_data"), outputs.end());
            outputs.at("out_data").get_memory();
            net.get_stream().finish();

            ASSERT_FALSE(has_primitive_id(net, "dq"));
            auto swiglu_inst = net.get_primitive("swiglu");
            ASSERT_TRUE(swiglu_inst->has_fused_primitives());
            ASSERT_EQ(swiglu_inst->outputs_memory_count(), precomputed_reduction ? 3U : 2U);

            cldnn::mem_lock<int8_t, mem_lock_type::read> payload_ptr(swiglu_inst->output_memory_ptr(0), get_test_stream());
            cldnn::mem_lock<ov::float16, mem_lock_type::read> scale_ptr(swiglu_inst->output_memory_ptr(1), get_test_stream());
            if (precomputed_reduction) {
                cldnn::mem_lock<int32_t, mem_lock_type::read> red_ptr(swiglu_inst->output_memory_ptr(2), get_test_stream());
                verify_swiglu_dq_f16_ref(input_data,
                                         rows,
                                         out_row,
                                         group_size,
                                         2,
                                         gate_idx,
                                         clamp_min,
                                         clamp_max,
                                         swish_beta,
                                         up_add_val,
                                         -1.0F,
                                         payload_ptr.data(),
                                         scale_ptr.data(),
                                         out_row / group_size,
                                         0U,
                                         red_ptr.data());
            } else {
                verify_swiglu_dq_f16_ref(input_data,
                                         rows,
                                         out_row,
                                         group_size,
                                         2,
                                         gate_idx,
                                         clamp_min,
                                         clamp_max,
                                         swish_beta,
                                         up_add_val,
                                         -1.0F,
                                         payload_ptr.data(),
                                         scale_ptr.data(),
                                         out_row / group_size,
                                         0U,
                                         nullptr);
            }
        }
    }
}

TEST(swiglu_gpu_test, swiglu_dq_scale_factor) {
    auto& engine = get_test_engine();
    const ov::Shape in_shape{1, 4, 1, 512};
    constexpr size_t rows = 4U;
    constexpr size_t out_row = 256U;
    constexpr size_t group_size = 64U;
    constexpr float clamp_min = -7.0F;
    constexpr float clamp_max = 7.0F;
    constexpr float scale_factor = 2.0F;

    auto input_mem = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    const auto input_data = make_deterministic_f16(ov::shape_size(in_shape), 2.5F);
    set_values(input_mem, input_data);

    topology topology;
    topology.add(input_layout("input", input_mem->get_layout()));
    topology.add(swiglu("swiglu",
                        input_info("input"),
                        3,
                        static_cast<int64_t>(out_row),
                        ov::op::internal::GLU::GluType::Swish,
                        0U,
                        clamp_min,
                        clamp_max,
                        1.0F,
                        0.0F,
                        tensor(),
                        scale_factor));
    topology.add(dynamic_quantize("dq",
                                  input_info("swiglu"),
                                  make_sym_i8_dq_attrs(4U, group_size, true),
                                  4U,
                                  out_row));
    topology.add(reorder("out_data",
                         input_info("dq", 0),
                         layout{ov::Shape{1, 4, 1, out_row}, data_types::f32, format::bfyx}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network net(engine, topology, config);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();
    ASSERT_NE(outputs.find("out_data"), outputs.end());
    outputs.at("out_data").get_memory();
    net.get_stream().finish();

    ASSERT_FALSE(has_primitive_id(net, "dq"));
    auto swiglu_inst = net.get_primitive("swiglu");
    ASSERT_TRUE(swiglu_inst->has_fused_primitives());
    ASSERT_EQ(swiglu_inst->outputs_memory_count(), 3U);

    cldnn::mem_lock<int8_t, mem_lock_type::read> payload_ptr(swiglu_inst->output_memory_ptr(0), get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> scale_ptr(swiglu_inst->output_memory_ptr(1), get_test_stream());
    cldnn::mem_lock<int32_t, mem_lock_type::read> red_ptr(swiglu_inst->output_memory_ptr(2), get_test_stream());
    verify_swiglu_dq_f16_ref(input_data,
                             rows,
                             out_row,
                             group_size,
                             static_cast<int64_t>(out_row),
                             0U,
                             clamp_min,
                             clamp_max,
                             1.0F,
                             0.0F,
                             scale_factor,
                             payload_ptr.data(),
                             scale_ptr.data(),
                             out_row / group_size,
                             0U,
                             red_ptr.data());
}

TEST(swiglu_gpu_test, swiglu_dq_mixed_precision_unfused) {
    auto& engine = get_test_engine();
    const ov::Shape in_shape{1, 4, 512};
    constexpr size_t out_row = 256U;
    constexpr size_t group_size = 64U;

    auto input_mem = engine.allocate_memory({in_shape, data_types::f32, format::bfyx});
    std::vector<float> input_data(ov::shape_size(in_shape));
    for (size_t i = 0U; i < input_data.size(); ++i) {
        input_data[i] = static_cast<float>(static_cast<int>(i % 97U) - 48) / 24.0F;
    }
    set_values(input_mem, input_data);

    auto swiglu_prim = swiglu("swiglu",
                              input_info("input"),
                              2,
                              static_cast<int64_t>(out_row),
                              ov::op::internal::GLU::GluType::Swish,
                              0U,
                              tensor());
    swiglu_prim.output_data_types = {optional_data_type{data_types::f16}};

    topology topology;
    topology.add(input_layout("input", input_mem->get_layout()));
    topology.add(swiglu_prim);
    topology.add(dynamic_quantize("dq",
                                  input_info("swiglu"),
                                  make_sym_i8_dq_attrs(3U, group_size, false),
                                  3U,
                                  out_row));
    topology.add(reorder("out_data",
                         input_info("dq", 0),
                         layout{ov::Shape{1, 4, out_row}, data_types::f32, format::bfyx}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network net(engine, topology, config);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();
    ASSERT_TRUE(has_primitive_id(net, "dq"));
    ASSERT_FALSE(net.get_primitive("swiglu")->has_fused_primitives());
    ASSERT_NE(outputs.find("out_data"), outputs.end());
    outputs.at("out_data").get_memory();
    net.get_stream().finish();
}

TEST(swiglu_gpu_test, swiglu_dq_custom_output_unfused) {
    auto& engine = get_test_engine();
    const ov::Shape in_shape{1, 4, 512};
    constexpr size_t rows = 4U;
    constexpr size_t out_row = 256U;
    constexpr size_t group_size = 64U;
    constexpr float clamp_min = -7.0F;
    constexpr float clamp_max = 7.0F;
    constexpr float swish_beta = 1.702F;
    constexpr float up_add_val = 1.0F;

    auto input_mem = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    const auto input_data = make_deterministic_f16(ov::shape_size(in_shape), 4.0F);
    set_values(input_mem, input_data);

    topology topology;
    topology.add(input_layout("input", input_mem->get_layout()));
    topology.add(swiglu("swiglu",
                        input_info("input"),
                        2,
                        2,
                        ov::op::internal::GLU::GluType::Swish,
                        0U,
                        clamp_min,
                        clamp_max,
                        swish_beta,
                        up_add_val,
                        tensor()));
    topology.add(dynamic_quantize("dq",
                                  input_info("swiglu"),
                                  make_sym_i8_dq_attrs(3U, group_size, false),
                                  3U,
                                  out_row));
    topology.add(reorder("out_data",
                         input_info("dq", 0),
                         layout{ov::Shape{1, 4, out_row}, data_types::f32, format::bfyx}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"swiglu", "out_data"}));

    network net(engine, topology, config);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();
    net.get_stream().finish();

    // custom_outputs must block the fusion so swiglu keeps its floating-point output.
    ASSERT_TRUE(has_primitive_id(net, "dq"));
    ASSERT_FALSE(net.get_primitive("swiglu")->has_fused_primitives());
    ASSERT_NE(outputs.find("swiglu"), outputs.end());
    const auto swiglu_mem = outputs.at("swiglu").get_memory();
    ASSERT_NE(swiglu_mem, nullptr);
    ASSERT_EQ(swiglu_mem->get_layout().data_type, data_types::f16);
    ASSERT_EQ(swiglu_mem->get_layout().count(), rows * out_row);

    std::vector<double> expected(rows * out_row);
    for (size_t r = 0U; r < rows; ++r) {
        for (size_t i = 0U; i < out_row; ++i) {
            double gate = static_cast<double>(input_data[r * 2U * out_row + 2U * i]);
            double up = static_cast<double>(input_data[r * 2U * out_row + 2U * i + 1U]);
            gate = std::min(static_cast<double>(clamp_max), gate);
            up = std::min(static_cast<double>(clamp_max), std::max(static_cast<double>(clamp_min), up));
            gate = gate / (1.0 + std::exp(-static_cast<double>(swish_beta) * gate));
            expected[r * out_row + i] = static_cast<double>(ov::float16(static_cast<float>((up + up_add_val) * gate)));
        }
    }

    cldnn::mem_lock<ov::float16, mem_lock_type::read> gpu_ptr(swiglu_mem, get_test_stream());
    const auto swiglu_layout = swiglu_mem->get_layout();
    for (size_t r = 0U; r < rows; ++r) {
        for (size_t i = 0U; i < out_row; ++i) {
            const size_t offset = swiglu_layout.get_linear_offset(tensor(cldnn::batch(0), cldnn::feature(r), cldnn::spatial(0, i, 0, 0)));
            const double gpu_val = static_cast<double>(gpu_ptr[offset]);
            const double ref = expected[r * out_row + i];
            EXPECT_LE(std::fabs(gpu_val - ref), std::max(0.05, std::fabs(ref) * 0.03))
                << "r=" << r << " i=" << i << " gpu=" << gpu_val << " ref=" << ref;
        }
    }
}

TEST(swiglu_gpu_test, swiglu_dq_padded_scale_and_reduction_outputs) {
    auto& engine = get_test_engine();
    const ov::Shape in_shape{1, 2, 3, 256};
    constexpr size_t batch = 1U;
    constexpr size_t feature = 2U;
    constexpr size_t y_size = 3U;
    constexpr size_t in_row = 256U;
    constexpr size_t out_row = 128U;
    constexpr size_t group_size = 64U;
    constexpr size_t groups = out_row / group_size;

    auto input_mem = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    const auto input_data = make_deterministic_f16(ov::shape_size(in_shape), 3.0F);
    set_values(input_mem, input_data);

    topology topology;
    topology.add(input_layout("input", input_mem->get_layout()));
    topology.add(swiglu("swiglu",
                        input_info("input"),
                        3,
                        static_cast<int64_t>(out_row),
                        ov::op::internal::GLU::GluType::Swish,
                        0U,
                        tensor()));
    topology.add(dynamic_quantize("dq",
                                  input_info("swiglu"),
                                  make_sym_i8_dq_attrs(4U, group_size, true),
                                  4U,
                                  out_row));
    topology.add(reorder("out_data",
                         input_info("dq", 0),
                         layout{ov::Shape{1, 2, 3, out_row}, data_types::f32, format::bfyx}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, nullptr, nullptr, false, false, false);

    program_wrapper::init_graph(*prog);
    auto& prog_config = const_cast<ExecutionConfig&>(prog->get_config());
    prog_config.finalize(prog->get_engine());
    prog->get_engine().set_enable_large_allocations(prog_config.get_enable_large_allocations());
    program_wrapper::pre_optimize_graph(*prog, false);

    ASSERT_FALSE(prog->has_node("dq"));
    auto& swiglu_node = prog->get_node("swiglu");
    ASSERT_TRUE(swiglu_node.has_fused_primitives());
    ASSERT_EQ(swiglu_node.get_output_layouts().size(), 3U);

    // Different paddings on the scale and the precomputed reduction outputs mimic what buffer fusing produces in real models.
    swiglu_node.merge_output_padding(padding({0, 1, 1, 2}, {0, 1, 1, 3}), 1);
    swiglu_node.merge_output_padding(padding({0, 0, 2, 1}, {0, 1, 1, 2}), 2);

    program_wrapper::run_graph_compilation(*prog);
    program_wrapper::post_optimize_graph(*prog, false);
    program_wrapper::prepare_memory_dependencies(*prog);
    program_wrapper::apply_opt_pass<build_implementations>(*prog);
    if (prog->get_engine().get_device_info().has_separate_cache) {
        program_wrapper::transfer_memory_to_device(*prog);
    }

    network net(prog);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();
    net.get_stream().finish();

    auto swiglu_inst = net.get_primitive("swiglu");
    ASSERT_NE(swiglu_inst, nullptr);
    ASSERT_TRUE(swiglu_inst->has_fused_primitives());
    ASSERT_EQ(swiglu_inst->outputs_memory_count(), 3U);

    const auto payload_layout = swiglu_inst->get_output_layout(0);
    const auto scale_layout = swiglu_inst->get_output_layout(1);
    const auto red_layout = swiglu_inst->get_output_layout(2);

    // Both secondary outputs must be padded, and padded differently, so their origins cannot share one offset.
    ASSERT_TRUE(static_cast<bool>(scale_layout.data_padding));
    ASSERT_TRUE(static_cast<bool>(red_layout.data_padding));
    const auto origin = tensor(cldnn::batch(0), cldnn::feature(0), cldnn::spatial(0, 0, 0, 0));
    const auto scale_origin = scale_layout.get_linear_offset(origin);
    const auto red_origin = red_layout.get_linear_offset(origin);
    ASSERT_GT(scale_origin, 0U);
    ASSERT_GT(red_origin, 0U);
    ASSERT_NE(scale_origin, red_origin);

    const auto payload_mem = swiglu_inst->output_memory_ptr(0);
    const auto scale_mem = swiglu_inst->output_memory_ptr(1);
    const auto red_mem = swiglu_inst->output_memory_ptr(2);
    ASSERT_GT(scale_mem->size(), scale_layout.count() * sizeof(ov::float16));
    ASSERT_GT(red_mem->size(), red_layout.count() * sizeof(int32_t));

    cldnn::mem_lock<int8_t, mem_lock_type::read> payload_ptr(payload_mem, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> scale_ptr(scale_mem, get_test_stream());
    cldnn::mem_lock<int32_t, mem_lock_type::read> red_ptr(red_mem, get_test_stream());

    const auto coord = [](size_t b, size_t f, size_t x, size_t y) {
        return tensor(cldnn::batch(b), cldnn::feature(f), cldnn::spatial(x, y, 0, 0));
    };

    size_t payload_mismatches = 0U;
    for (size_t b = 0U; b < batch; ++b) {
        for (size_t f = 0U; f < feature; ++f) {
            for (size_t y = 0U; y < y_size; ++y) {
                const size_t row_base = ((b * feature + f) * y_size + y) * in_row;
                std::vector<double> vals(out_row);
                for (size_t i = 0U; i < out_row; ++i) {
                    const double gate = static_cast<double>(input_data[row_base + i]);
                    const double up = static_cast<double>(input_data[row_base + out_row + i]);
                    const double activated = gate / (1.0 + std::exp(-gate));
                    vals[i] = static_cast<double>(ov::float16(static_cast<float>(up * activated)));
                }
                for (size_t g = 0U; g < groups; ++g) {
                    double amax = 0.003;
                    for (size_t i = g * group_size; i < (g + 1U) * group_size; ++i) {
                        amax = std::max(amax, std::fabs(vals[i]));
                    }
                    const double ref_scale = amax / 127.0;
                    const size_t scale_idx = scale_layout.get_linear_offset(coord(b, f, g, y));
                    EXPECT_NEAR(static_cast<double>(scale_ptr[scale_idx]), ref_scale, ref_scale * 5e-3)
                        << "b=" << b << " f=" << f << " y=" << y << " g=" << g;
                    int32_t sum = 0;
                    for (size_t i = g * group_size; i < (g + 1U) * group_size; ++i) {
                        int64_t expected = std::lround(vals[i] / ref_scale);
                        expected = std::min<int64_t>(127, std::max<int64_t>(-127, expected));
                        const size_t payload_idx = payload_layout.get_linear_offset(coord(b, f, i, y));
                        if (std::labs(expected - static_cast<int64_t>(payload_ptr[payload_idx])) > 1) {
                            payload_mismatches++;
                        }
                        sum += static_cast<int32_t>(payload_ptr[payload_idx]);
                    }
                    const size_t red_idx = red_layout.get_linear_offset(coord(b, f, g, y));
                    EXPECT_EQ(sum, red_ptr[red_idx]) << "b=" << b << " f=" << f << " y=" << y << " g=" << g;
                }
            }
        }
    }
    EXPECT_EQ(payload_mismatches, 0U);
}

// Buffer fusing can leave padding on the dynamic_quantize outputs before primitive fusing runs, and the
// fused SwiGLU kernel cannot publish it, so the fusion has to be rejected and the DQ node must stay.
TEST(swiglu_gpu_test, swiglu_dq_preexisting_dq_padding_unfused) {
    auto& engine = get_test_engine();
    const ov::Shape in_shape{1, 4, 512};
    constexpr size_t out_row = 256U;
    constexpr size_t group_size = 64U;

    topology topology;
    topology.add(input_layout("input", layout{in_shape, data_types::f16, format::bfyx}));
    topology.add(swiglu("swiglu",
                        input_info("input"),
                        2,
                        static_cast<int64_t>(out_row),
                        ov::op::internal::GLU::GluType::Swish,
                        0U,
                        tensor()));
    topology.add(dynamic_quantize("dq",
                                  input_info("swiglu"),
                                  make_sym_i8_dq_attrs(3U, group_size, false),
                                  3U,
                                  out_row));
    topology.add(reorder("out_data",
                         input_info("dq", 0),
                         layout{ov::Shape{1, 4, out_row}, data_types::f32, format::bfyx}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto prog = program::build_program(engine, topology, config, false, true);
    ASSERT_TRUE(prog->has_node("dq"));
    auto& dq_node = prog->get_node("dq");
    // Pre-existing padding on the physical singleton X dim of the rank-3 bfyx scale output must block fusion.
    dq_node.merge_output_padding(padding({0, 0, 0, 1}, {0, 0, 0, 1}), 1);
    ASSERT_TRUE(static_cast<bool>(dq_node.get_output_layout(false, 1).data_padding));

    program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);

    ASSERT_TRUE(prog->has_node("dq"));
    ASSERT_FALSE(prog->get_node("swiglu").has_fused_primitives());
}

TEST(swiglu_gpu_test, swiglu_dq_bfzyx_5d) {
    auto& engine = get_test_engine();
    const ov::Shape in_shape{1, 2, 2, 2, 256};
    constexpr size_t rows = 8U;
    constexpr size_t out_row = 128U;
    constexpr size_t group_size = 64U;
    constexpr float clamp_min = -7.0F;
    constexpr float clamp_max = 7.0F;
    constexpr float swish_beta = 1.702F;
    constexpr float up_add_val = 1.0F;

    auto input_mem = engine.allocate_memory({in_shape, data_types::f16, format::bfzyx});
    const auto input_data = make_deterministic_f16(ov::shape_size(in_shape), 3.0F);
    set_values(input_mem, input_data);

    topology topology;
    topology.add(input_layout("input", input_mem->get_layout()));
    topology.add(swiglu("swiglu",
                        input_info("input"),
                        4,
                        2,
                        ov::op::internal::GLU::GluType::Swish,
                        0U,
                        clamp_min,
                        clamp_max,
                        swish_beta,
                        up_add_val,
                        tensor()));
    topology.add(dynamic_quantize("dq",
                                  input_info("swiglu"),
                                  make_sym_i8_dq_attrs(5U, group_size, true),
                                  5U,
                                  out_row));
    topology.add(reorder("out_data",
                         input_info("dq", 0),
                         layout{ov::Shape{1, 2, 2, 2, out_row}, data_types::f32, format::bfzyx}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network net(engine, topology, config);
    net.set_input_data("input", input_mem);
    auto outputs = net.execute();
    ASSERT_NE(outputs.find("out_data"), outputs.end());
    outputs.at("out_data").get_memory();
    net.get_stream().finish();

    ASSERT_FALSE(has_primitive_id(net, "dq"));
    auto swiglu_inst = net.get_primitive("swiglu");
    ASSERT_TRUE(swiglu_inst->has_fused_primitives());
    ASSERT_EQ(swiglu_inst->outputs_memory_count(), 3U);

    cldnn::mem_lock<int8_t, mem_lock_type::read> payload_ptr(swiglu_inst->output_memory_ptr(0), get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> scale_ptr(swiglu_inst->output_memory_ptr(1), get_test_stream());
    cldnn::mem_lock<int32_t, mem_lock_type::read> red_ptr(swiglu_inst->output_memory_ptr(2), get_test_stream());
    verify_swiglu_dq_f16_ref(input_data,
                             rows,
                             out_row,
                             group_size,
                             2,
                             0U,
                             clamp_min,
                             clamp_max,
                             swish_beta,
                             up_add_val,
                             -1.0F,
                             payload_ptr.data(),
                             scale_ptr.data(),
                             out_row / group_size,
                             0U,
                             red_ptr.data());
}
