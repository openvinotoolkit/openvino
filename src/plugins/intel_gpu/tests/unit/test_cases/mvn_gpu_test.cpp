// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <cstdint>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/mvn.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/runtime/debug_configuration.hpp>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <type_traits>
#include <vector>

#include "mvn_inst.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

class mvn_gpu_test : public ::testing::TestWithParam<cldnn::format> {};

// Element-wise validation against an independent CPU reference (defined below),
// templated over the element type (f16/bf16).
template <typename T>
void mvn_check_cpu_reference(cldnn::memory::ptr input, cldnn::memory::ptr output,
                             const std::vector<int64_t>& axes, bool normalize_variance,
                             float eps, bool eps_inside_sqrt,
                             cldnn::memory::ptr scale = nullptr,
                             cldnn::memory::ptr shift = nullptr);

template <typename T>
void mvn_compute_mean_across_channels(cldnn::memory::ptr output, bool normalize_variance, float err_margin_override = 0.f) {
    auto l = output->get_layout();

    uint32_t batch_size = l.batch();
    uint32_t feature_size = l.feature();
    uint32_t z_size = l.spatial(2);
    uint32_t y_size = l.spatial(1);
    uint32_t x_size = l.spatial(0);

    cldnn::mem_lock<T> buff(output, get_test_stream());

    // normalize_variance=false outputs are x - mean rounded to bf16; the rounding fraction of
    // (x - mean) is constant per magnitude bin (mean mod ulp), so the output mean carries a
    // structural bf16 quantization bias of up to ~1/2 ulp regardless of dataset size. The
    // default bf16 margin (1e-2) cannot absorb it; the affected tests pass an override.
    float err_margin = err_margin_override > 0.f ? err_margin_override :
                       (output->get_layout().data_type == data_types::f32 ? 1e-03F :
                        output->get_layout().data_type == data_types::bf16 ? 1e-02F : 1e-02F);

    for (uint32_t b = 0; b < batch_size; ++b) {
        float sum = 0.f;
        float variance = 0.f;
        for (uint32_t f = 0; f < feature_size; ++f) {
            for (uint32_t z = 0; z < z_size; z++) {
                for (uint32_t y = 0; y < y_size; ++y) {
                    for (uint32_t x = 0; x < x_size; ++x) {
                        auto index_tensor = tensor(batch(b), feature(f), spatial(x, y, z, 0));
                        size_t data_index = output->get_layout().get_linear_offset(index_tensor);
                        float data = static_cast<float>(buff[data_index]);
                        sum += data;
                        if (normalize_variance)
                            variance += data * data;
                    }
                }
            }
        }
        sum /= feature_size * y_size * x_size * z_size;
        T result_sum = static_cast<T>(sum);
        ASSERT_NEAR(result_sum, 0.f, err_margin) << "at b=" << b;

        if (normalize_variance) {
            variance /= feature_size * y_size * x_size * z_size;
            T result_variance = static_cast<T>(variance);
            ASSERT_NEAR(result_variance, 1.f, err_margin) << " at b=" << b;
        }
    }
}

template <typename T>
void mvn_compute_mean_within_channels(cldnn::memory::ptr output, bool normalize_variance, float err_margin_override = 0.f) {
    auto l = output->get_layout();

    uint32_t batch_size = l.batch();
    uint32_t feature_size = l.feature();
    uint32_t z_size = l.spatial(2);
    uint32_t y_size = l.spatial(1);
    uint32_t x_size = l.spatial(0);

    cldnn::mem_lock<T> buff(output, get_test_stream());

    float err_margin = err_margin_override > 0.f ? err_margin_override :
                       output->get_layout().data_type == data_types::f32 ? 1e-03F :
                       output->get_layout().data_type == data_types::bf16 ? 1e-02F : 2e-02F;

    for (uint32_t b = 0; b < batch_size; ++b) {
        for (uint32_t f = 0; f < feature_size; ++f) {
            float sum = 0.f;
            float variance = 0.f;
            for (uint32_t z = 0; z < z_size; ++z) {
                for (uint32_t y = 0; y < y_size; ++y) {
                    for (uint32_t x = 0; x < x_size; ++x) {
                        auto index_tensor = tensor(batch(b), feature(f), spatial(x, y, z, 0));
                        size_t data_index = output->get_layout().get_linear_offset(index_tensor);
                        float data = static_cast<float>(buff[data_index]);
                        sum += data;
                        if (normalize_variance)
                            variance += data * data;
                    }
                }
            }
            sum /= y_size * x_size * z_size;
            T result_sum = static_cast<T>(sum);
            ASSERT_NEAR(result_sum, 0.f, err_margin) << "at b=" << b << ", f=" << f;

            if (normalize_variance) {
                variance /= y_size * x_size * z_size;
                T result_variance = static_cast<T>(variance);
                ASSERT_NEAR(result_variance, 1.f, err_margin) << " at b=" << b << ", f=" << f;
            }
        }
    }
}

// Element-wise validation against an independent CPU reference. Mean/variance invariants
// alone cannot catch a kernel that mis-decodes bf16 bit patterns (such a kernel still
// produces zero-mean / unit-variance output), so the f16/bf16 tests also compare every
// element against a reference computed from the original inputs (decoded to f32).
// scale/shift are optional fused-op operands (LayerNorm pattern) applied after MVN.
template <typename T>
void mvn_check_cpu_reference(cldnn::memory::ptr input, cldnn::memory::ptr output,
                             const std::vector<int64_t>& axes, bool normalize_variance,
                             float eps, bool eps_inside_sqrt,
                             cldnn::memory::ptr scale,
                             cldnn::memory::ptr shift) {
    using namespace cldnn;
    auto in_l = input->get_layout();
    auto out_l = output->get_layout();

    const size_t B = in_l.batch();
    const size_t C = in_l.feature();
    const size_t X = in_l.spatial(0);
    const size_t Y = in_l.spatial(1);
    const size_t Z = in_l.spatial(2);
    const size_t S = X * Y * Z;
    // cldnn/OpenVINO MVN semantics: the reduction is per batch item. Across channels
    // (axes {1,2,3}) reduces over all (feature, spatial) elements of each batch; within
    // channels (axes {2,3}) reduces over spatial per (batch, feature).
    const bool across = axes.size() == 3;

    mem_lock<T> in_ptr(input, get_test_stream());
    mem_lock<T> out_ptr(output, get_test_stream());
    auto s_lock = scale ? std::make_unique<mem_lock<T>>(scale, get_test_stream()) : nullptr;
    auto sh_lock = shift ? std::make_unique<mem_lock<T>>(shift, get_test_stream()) : nullptr;

    auto in_off = [&](size_t b, size_t f, size_t x, size_t y, size_t z) {
        return in_l.get_linear_offset(tensor(batch(b), feature(f), spatial(x, y, z, 0)));
    };
    auto out_off = [&](size_t b, size_t f, size_t x, size_t y, size_t z) {
        return out_l.get_linear_offset(tensor(batch(b), feature(f), spatial(x, y, z, 0)));
    };
    auto f_off = [&](const layout& l, size_t f) {
        return l.get_linear_offset(tensor(batch(0), feature(f), spatial(0, 0, 0, 0)));
    };
    auto group_idx = [&](size_t b, size_t f, size_t s) {
        return across ? b : b * C + f;
    };

    // Two-pass reference (matches the two-pass kernel structure): sums, then variances.
    std::vector<float> group_sum(across ? B : B * C, 0.f);
    for (size_t b = 0; b < B; ++b)
        for (size_t f = 0; f < C; ++f)
            for (size_t s = 0; s < S; ++s) {
                const size_t x = s % X;
                const size_t y = (s / X) % Y;
                const size_t z = s / (X * Y);
                group_sum[group_idx(b, f, s)] += static_cast<float>(in_ptr[in_off(b, f, x, y, z)]);
            }
    const float divisor = static_cast<float>(across ? C * S : S);
    for (auto& g : group_sum)
        g /= divisor;

    std::vector<float> group_var(group_sum.size(), 0.f);
    for (size_t b = 0; b < B; ++b)
        for (size_t f = 0; f < C; ++f)
            for (size_t s = 0; s < S; ++s) {
                const size_t x = s % X;
                const size_t y = (s / X) % Y;
                const size_t z = s / (X * Y);
                const float d = static_cast<float>(in_ptr[in_off(b, f, x, y, z)]) - group_sum[group_idx(b, f, s)];
                group_var[group_idx(b, f, s)] += d * d;
            }
    for (auto& g : group_var)
        g /= divisor;

    size_t mismatches = 0;
    // One output-type ulp at the binade of v (f16: 10, bf16: 7 explicit mantissa bits).
    constexpr int explicit_bits = std::is_same_v<T, ov::float16> ? 10 : 7;
    auto ulp = [&](float v) {
        v = std::fabs(v);
        if (v == 0.f) return 0.f;
        int e = 0;
        std::frexp(v, &e);
        return std::ldexp(1.f, e - explicit_bits - 1);
    };
    for (size_t b = 0; b < B; ++b)
        for (size_t f = 0; f < C; ++f)
            for (size_t s = 0; s < S; ++s) {
                const size_t x = s % X;
                const size_t y = (s / X) % Y;
                const size_t z = s / (X * Y);
                const size_t gi = group_idx(b, f, s);

                float ref = static_cast<float>(in_ptr[in_off(b, f, x, y, z)]) - group_sum[gi];
                if (normalize_variance) {
                    const float inv = eps_inside_sqrt ? 1.f / std::sqrt(group_var[gi] + eps)
                                                     : 1.f / (std::sqrt(group_var[gi]) + eps);
                    ref *= inv;
                }

                // Tolerance components:
                //  - 0.01 absolute floor for small magnitudes,
                //  - 2% relative,
                //  - half an output-type ulp for the final store rounding,
                //  - when a fused scale is applied: one intermediate-product output-type ulp.
                //    Fused eltwise nodes declare the output precision: the kernel rounds
                //    each op's result to the output type before feeding the next op
                //    (exactly what an unfused execution would produce); that rounding is
                //    modeled below. An f32 micro-divergence between this reference and the
                //    kernel (summation order, native_rsqrt) can flip which side of an
                //    output-type rounding boundary the product lands on, changing the
                //    rounded result by one full output-type step of the pre-rounding magnitude.
                float extra_tol = 0.f;

                if (scale) {
                    ref *= static_cast<float>((*s_lock)[f_off(scale->get_layout(), f)]);
                    if (out_l.data_type != data_types::f32) {
                        extra_tol = ulp(ref);
                        ref = static_cast<float>(T(ref));
                    }
                }
                if (shift)
                    ref += static_cast<float>((*sh_lock)[f_off(shift->get_layout(), f)]);

                const float gpu = static_cast<float>(out_ptr[out_off(b, f, x, y, z)]);
                const float diff = std::abs(gpu - ref);
                float tol = std::max(0.01f, 0.02f * std::abs(ref));
                tol = std::max(tol, 0.5f * ulp(ref));
                tol = std::max(tol, extra_tol);
                if (diff > tol) {
                    if (mismatches < 5)
                        ADD_FAILURE() << "Element mismatch at b=" << b << " f=" << f << " s=" << s
                                      << " gpu=" << gpu << " ref=" << ref << " diff=" << diff;
                    ++mismatches;
                }
            }
    ASSERT_LT(mismatches, 10u) << mismatches << " of " << B * C * S << " elements outside bf16 tolerance (across=" << across << ")";
}

template <typename T>
void test_mvn_test_across_channels_outside_sqrt_bfyx(bool is_caching_test) {
    // mvn across channels fp32 test with normalize_variance set to false
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();

    cldnn::data_types input_data_type = std::is_same<T, ov::float16>::value ? data_types::f16 : data_types::f32;

    auto input = engine.allocate_memory({input_data_type, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<T>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), false, 1e-10f, false, {1, 2, 3}));

    cldnn::network::ptr network = get_network(engine, topology, get_test_default_config(engine), get_test_stream_ptr(), is_caching_test);

    network->set_input_data("input", input);

    auto outputs = network->execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_across_channels<T>(output, false);
}

TEST(mvn_gpu_test, mvn_test_across_channels_outside_sqrt_bfyx) {
    test_mvn_test_across_channels_outside_sqrt_bfyx<float>(false);
}

template <typename T>
void test_mvn_test_across_channels_inside_sqrt_bfyx(bool is_caching_test) {
    // mvn across channels fp32 test with normalize_variance set to false
    using namespace cldnn;
    using namespace tests;

    auto& engine = get_test_engine();

    cldnn::data_types input_data_type = std::is_same<T, ov::float16>::value ? data_types::f16 : data_types::f32;

    auto input = engine.allocate_memory({input_data_type, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<T>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), false, 1e-10f, true, {1, 2, 3}));

    cldnn::network::ptr network = get_network(engine, topology, get_test_default_config(engine), get_test_stream_ptr(), is_caching_test);

    network->set_input_data("input", input);

    auto outputs = network->execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_across_channels<T>(output, false);
}

TEST(mvn_gpu_test, mvn_test_across_channels_inside_sqrt_bfyx) {
    test_mvn_test_across_channels_inside_sqrt_bfyx<float>(false);
}

TEST(mvn_gpu_test, mvn_test_across_channels_outside_sqrt_bfyx_fp16) {
    test_mvn_test_across_channels_outside_sqrt_bfyx<ov::float16>(false);
}

TEST(mvn_gpu_test, mvn_test_across_channels_inside_sqrt_bfyx_fp16) {
    test_mvn_test_across_channels_inside_sqrt_bfyx<ov::float16>(false);
}

TEST(mvn_gpu_test, mvn_test_across_channels_outside_sqrt_bfyx_normalize_variance) {
    // mvn across channels fp32 test with normalize_variance set to true
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<float>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, false, {1, 2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_across_channels<float>(output, true);
}

TEST(mvn_gpu_test, mvn_test_across_channels_inside_sqrt_bfyx_normalize_variance) {
    // mvn across channels fp32 test with normalize_variance set to true
    using namespace cldnn;
    using namespace tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<float>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, true, {1, 2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_across_channels<float>(output, true);
}

TEST(mvn_gpu_test, mvn_test_across_channels_outside_sqrt_bfyx_normalize_variance_fp16) {
    // mvn across channels fp16 test with normalize_variance set to true
    using namespace cldnn;
    using namespace tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f16, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<ov::float16>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, false, {1, 2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_across_channels<ov::float16>(output, true);
}

TEST(mvn_gpu_test, mvn_test_across_channels_inside_sqrt_bfyx_normalize_variance_fp16) {
    // mvn across channels fp16 test with normalize_variance set to true
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f16, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<ov::float16>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, true, {1, 2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_across_channels<ov::float16>(output, true);
}

TEST(mvn_gpu_test, dynamic_across_channels_inside_sqrt_bfyx_normalize_variance_fp16) {
    // mvn across channels fp16 test with normalize_variance set to true
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();

    ov::Shape in_shape = {7, 10, 17, 13};
    auto in_layout = layout{ov::PartialShape::dynamic(in_shape.size()), data_types::f16, format::bfyx};
    auto input = engine.allocate_memory(layout{ov::PartialShape(in_shape), data_types::f16, format::bfyx});

    tests::set_random_values<ov::float16>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, true, {1, 2, 3}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto inst = network.get_primitive("mvn");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_across_channels<ov::float16>(output, true);
}

typedef std::tuple<cldnn::data_types, bool, bool, bool, bool>  // (input_dt, across, nv, eps_inside, small)
    mvn_bfyx_precision_test_params;

class mvn_bfyx_precision_test : public ::testing::TestWithParam<mvn_bfyx_precision_test_params> {};

static std::string mvn_bfyx_precision_test_name(const ::testing::TestParamInfo<mvn_bfyx_precision_test_params>& info) {
    const auto& [input_dt, across_channels, normalize_variance, eps_inside_sqrt, small_shape] = info.param;
    std::ostringstream name;
    name << (input_dt == cldnn::data_types::bf16 ? "bf16" : "f16")
         << "_across=" << (across_channels ? 1 : 0)
         << "_nv=" << (normalize_variance ? 1 : 0)
         << "_epsInSqrt=" << (eps_inside_sqrt ? 1 : 0)
         << (small_shape ? "_small" : "");
    return name.str();
}

static std::vector<int64_t> mvn_test_axes(bool across_channels) {
    return across_channels ? std::vector<int64_t>{1, 2, 3} : std::vector<int64_t>{2, 3};
}

static void mvn_fill_random(cldnn::memory::ptr mem, cldnn::data_types dt) {
    if (dt == cldnn::data_types::bf16)
        ::tests::set_random_values<ov::bfloat16>(mem, true, 7, 100);
    else
        ::tests::set_random_values<ov::float16>(mem, true, 8, 100);
}

static void mvn_check_output(cldnn::memory::ptr input, cldnn::memory::ptr output,
                             cldnn::data_types dt, bool across, bool normalize_variance, bool eps_inside) {
    using namespace cldnn;
    if (dt == data_types::bf16) {
        // normalize_variance=false outputs x - mean rounded to bf16: the output mean carries
        // a structural bf16 quantization bias regardless of dataset size (each stored value
        // rounds by at most 1/2 ulp of |x - mean|), so the mean invariants need wider
        // margins (mvn_check_cpu_reference covers the per-element accuracy).
        // across: the mean over all elements of a batch item; within: the mean per channel
        // (fewer elements, so the residual bias is less cancelled). With |x|, |mean| <= 100,
        // |x - mean| < 256 => ulp <= 1 => per-element rounding residual is bounded by 0.5.
        const float margin_across = normalize_variance ? 0.f : 1e-1f;
        const float margin_within = normalize_variance ? 0.f : 5e-1f;
        if (across)
            mvn_compute_mean_across_channels<ov::bfloat16>(output, normalize_variance, margin_across);
        else
            mvn_compute_mean_within_channels<ov::bfloat16>(output, normalize_variance, margin_within);
        mvn_check_cpu_reference<ov::bfloat16>(input, output, mvn_test_axes(across), normalize_variance, 1e-10f, eps_inside);
    } else {
        if (across)
            mvn_compute_mean_across_channels<ov::float16>(output, normalize_variance);
        else
            mvn_compute_mean_within_channels<ov::float16>(output, normalize_variance);
        mvn_check_cpu_reference<ov::float16>(input, output, mvn_test_axes(across), normalize_variance, 1e-10f, eps_inside);
    }
}

TEST_P(mvn_bfyx_precision_test, run) {
    using namespace cldnn;
    const auto& [dt, across, normalize_variance, eps_inside, small_shape] = GetParam();

    auto& engine = get_test_engine();
    auto input_size = small_shape ? tensor{batch(7), feature(10), spatial(17, 13)}
                                  : tensor{batch(3), feature(1024), spatial(1, 1152)};
    auto input = engine.allocate_memory({dt, format::bfyx, input_size});
    mvn_fill_random(input, dt);

    topology topo;
    topo.add(input_layout("input", input->get_layout()));
    topo.add(mvn("mvn", input_info("input"), normalize_variance, 1e-10f, eps_inside, mvn_test_axes(across)));

    network net(engine, topo, get_test_default_config(engine));
    net.set_input_data("input", input);

    auto outputs = net.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_check_output(input, output, dt, across, normalize_variance, eps_inside);
}

INSTANTIATE_TEST_SUITE_P(mvn_bfyx_precision, mvn_bfyx_precision_test,
                         ::testing::Combine(::testing::Values(cldnn::data_types::f16, cldnn::data_types::bf16),
                                            ::testing::Values(true, false),  // across_channels
                                            ::testing::Values(true, false),  // normalize_variance
                                            ::testing::Values(true, false),  // eps_inside_sqrt
                                            ::testing::Values(true, false)),  // small_shape
                         mvn_bfyx_precision_test_name);

typedef std::tuple<cldnn::data_types, cldnn::format, std::string, bool>  // (input_dt, format, kernel, across)
    mvn_forced_kernel_test_params;

class mvn_forced_kernel_test : public ::testing::TestWithParam<mvn_forced_kernel_test_params> {};

static std::string mvn_forced_kernel_test_name(const ::testing::TestParamInfo<mvn_forced_kernel_test_params>& info) {
    const auto& [input_dt, fmt, kernel, across_channels] = info.param;
    std::ostringstream name;
    name << (input_dt == cldnn::data_types::bf16 ? "bf16" : "f16")
         << "_" << kernel
         << "_across=" << (across_channels ? 1 : 0);
    return name.str();
}

TEST_P(mvn_forced_kernel_test, run) {
    using namespace cldnn;
    const auto& [dt, fmt, kernel, across] = GetParam();

    auto& engine = get_test_engine();
    auto input = engine.allocate_memory({dt, fmt, tensor{batch(2), feature(64), spatial(17, 13)}});
    mvn_fill_random(input, dt);

    topology topo;
    topo.add(input_layout("input", input->get_layout()));
    topo.add(mvn("mvn", input_info("input"), true, 1e-10f, true, mvn_test_axes(across)));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"mvn", {fmt, kernel}}}));

    network net(engine, topo, config);
    net.set_input_data("input", input);

    auto output = net.execute().at("mvn").get_memory();
    mvn_check_output(input, output, dt, across, true, true);
}

INSTANTIATE_TEST_SUITE_P(mvn_forced_kernel, mvn_forced_kernel_test,
                         ::testing::Values(
                             mvn_forced_kernel_test_params{cldnn::data_types::f16, cldnn::format::bfyx, "mvn_gpu_bfyx_opt", true},
                             mvn_forced_kernel_test_params{cldnn::data_types::f16, cldnn::format::bfyx, "mvn_gpu_bfyx_opt", false},
                             mvn_forced_kernel_test_params{cldnn::data_types::f16, cldnn::format::bfyx, "mvn_gpu_ref", true},
                             mvn_forced_kernel_test_params{cldnn::data_types::f16, cldnn::format::bfyx, "mvn_gpu_ref", false},
                             mvn_forced_kernel_test_params{cldnn::data_types::f16, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", false},
                             mvn_forced_kernel_test_params{cldnn::data_types::f16, cldnn::format::bs_fs_yx_bsv32_fsv16, "mvn_gpu_b_fs_yx_bsv32", false},
                             mvn_forced_kernel_test_params{data_types::bf16, format::bfyx, "mvn_gpu_bfyx_opt", true},
                             mvn_forced_kernel_test_params{data_types::bf16, format::bfyx, "mvn_gpu_ref", true}),
                         mvn_forced_kernel_test_name);

TEST(mvn_gpu_test, mvn_bf16_bfyx_opt_layernorm_fusion) {
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();
    auto input_size = tensor{batch(3), feature(1024), spatial(1, 1152)};
    auto input = engine.allocate_memory({data_types::bf16, format::bfyx, input_size});
    tests::set_random_values<ov::bfloat16>(input, true, 7, 100);

    // Scale (gamma) and shift (beta) for layer norm — shape [1,1024,1,1].
    // set_random_values(mem, sign, significand_bits, scale): value = scale * 2^-bits * k;
    // unsigned 8-bit mantissa gives [0, 4) and [0, 3) respectively.
    auto scale = engine.allocate_memory({data_types::bf16, format::bfyx, tensor{batch(1), feature(1024), spatial(1, 1)}});
    tests::set_random_values<ov::bfloat16>(scale, false, 7, 4);
    auto shift = engine.allocate_memory({data_types::bf16, format::bfyx, tensor{batch(1), feature(1024), spatial(1, 1)}});
    tests::set_random_values<ov::bfloat16>(shift, false, 7, 3);

    // Topology: MVN with Multiply + Add (graph optimizer fuses them automatically)
    topology topo;
    topo.add(input_layout("input", input->get_layout()));
    topo.add(data("scale_data", scale));
    topo.add(data("shift_data", shift));
    topo.add(mvn("mvn_opt", input_info("input"), true, 1e-10f, true, {1, 2, 3}));
    topo.add(eltwise("scale", {input_info("mvn_opt"), input_info("scale_data")}, eltwise_mode::prod, data_types::bf16));
    topo.add(eltwise("shift", {input_info("scale"), input_info("shift_data")}, eltwise_mode::sum, data_types::bf16));
    // Terminal output after shift: shift must not be a network output, otherwise the
    // fusing pass skips output eltwise nodes and the full scale+shift fused JIT
    // path would not be exercised.
    topo.add(reorder("shift_out", input_info("shift"), {data_types::bf16, format::bfyx, input_size},
                     std::vector<float>{}, reorder_mean_mode::none));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"mvn_opt", {format::bfyx, "mvn_gpu_bfyx_opt"}}}));
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"mvn_opt", "shift_out"}));

    network net(engine, topo, config);
    net.set_input_data("input", input);
    auto outputs = net.execute();

    // Both eltwise ops must be fused into the mvn JIT (see comment above).
    auto executed_primitives = net.get_executed_primitives();
    ASSERT_TRUE(executed_primitives.count("scale") == 0) << "scale should be fused into mvn";
    ASSERT_TRUE(executed_primitives.count("shift") == 0) << "shift should be fused into mvn";

    auto out_gpu = outputs.at("shift_out").get_memory();

    mvn_check_cpu_reference<ov::bfloat16>(input, out_gpu, {1, 2, 3}, true, 1e-10f, true, scale, shift);
}

TEST(mvn_gpu_test, mvn_bf16_fsv32_fsv16_layernorm_fusion) {
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();
    auto input_size = tensor{batch(3), feature(1024), spatial(1, 1152)};
    // fsv32 input layout forces the fsv16 kernel onto the cross-layout per-spatial branch
    auto input = engine.allocate_memory({data_types::bf16, format::b_fs_yx_fsv32, input_size});
    tests::set_random_values<ov::bfloat16>(input, true, 7, 100);

    auto scale = engine.allocate_memory({data_types::bf16, format::b_fs_yx_fsv32, tensor{batch(1), feature(1024), spatial(1, 1)}});
    tests::set_random_values<ov::bfloat16>(scale, false, 7, 4);
    auto shift = engine.allocate_memory({data_types::bf16, format::b_fs_yx_fsv32, tensor{batch(1), feature(1024), spatial(1, 1)}});
    tests::set_random_values<ov::bfloat16>(shift, false, 7, 3);

    // Within-channels MVN (the fsv16 kernel only supports within channels)
    topology topo;
    topo.add(input_layout("input", input->get_layout()));
    topo.add(data("scale_data", scale));
    topo.add(data("shift_data", shift));
    topo.add(mvn("mvn_opt", input_info("input"), true, 1e-10f, true, {2, 3}));
    topo.add(eltwise("scale", {input_info("mvn_opt"), input_info("scale_data")}, eltwise_mode::prod, data_types::bf16));
    topo.add(eltwise("shift", {input_info("scale"), input_info("shift_data")}, eltwise_mode::sum, data_types::bf16));
    // Terminal output after shift so that shift itself is not a network output
    // (the fusing pass skips output eltwise nodes) and both ops are fused into the mvn JIT.
    topo.add(reorder("shift_out", input_info("shift"), {data_types::bf16, format::bfyx, input_size},
                     std::vector<float>{}, reorder_mean_mode::none));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"mvn_opt", {format::b_fs_yx_fsv32, "mvn_gpu_b_fs_yx_fsv16"}}}));
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"mvn_opt", "shift_out"}));

    network net(engine, topo, config);
    net.set_input_data("input", input);
    auto outputs = net.execute();

    auto executed_primitives = net.get_executed_primitives();
    ASSERT_TRUE(executed_primitives.count("scale") == 0) << "scale should be fused into mvn";
    ASSERT_TRUE(executed_primitives.count("shift") == 0) << "shift should be fused into mvn";

    auto out_gpu = outputs.at("shift_out").get_memory();
    mvn_check_cpu_reference<ov::bfloat16>(input, out_gpu, {2, 3}, true, 1e-10f, true, scale, shift);
}

TEST(mvn_gpu_test, mvn_bf16_bsv32_fsv16_layernorm_fusion) {
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();
    auto input_size = tensor{batch(32), feature(64), spatial(17, 13)};
    auto input = engine.allocate_memory({data_types::bf16, format::bs_fs_yx_bsv32_fsv16, input_size});
    tests::set_random_values<ov::bfloat16>(input, true, 7, 100);

    auto scale = engine.allocate_memory({data_types::bf16, format::bs_fs_yx_bsv32_fsv16,
                                        tensor{batch(1), feature(64), spatial(1, 1)}});
    tests::set_random_values<ov::bfloat16>(scale, false, 7, 4);
    auto shift = engine.allocate_memory({data_types::bf16, format::bs_fs_yx_bsv32_fsv16,
                                        tensor{batch(1), feature(64), spatial(1, 1)}});
    tests::set_random_values<ov::bfloat16>(shift, false, 7, 3);

    topology topo;
    topo.add(input_layout("input", input->get_layout()));
    topo.add(data("scale_data", scale));
    topo.add(data("shift_data", shift));
    topo.add(mvn("mvn_opt", input_info("input"), true, 1e-10f, true, {2, 3}));
    topo.add(eltwise("scale", {input_info("mvn_opt"), input_info("scale_data")}, eltwise_mode::prod, data_types::bf16));
    topo.add(eltwise("shift", {input_info("scale"), input_info("shift_data")}, eltwise_mode::sum, data_types::bf16));
    topo.add(reorder("shift_out", input_info("shift"), {data_types::bf16, format::bfyx, input_size},
                     std::vector<float>{}, reorder_mean_mode::none));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"mvn_opt", {format::bs_fs_yx_bsv32_fsv16, "mvn_gpu_b_fs_yx_bsv32"}}}));
    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"mvn_opt", "shift_out"}));

    network net(engine, topo, config);
    net.set_input_data("input", input);
    auto outputs = net.execute();

    auto executed_primitives = net.get_executed_primitives();
    ASSERT_TRUE(executed_primitives.count("scale") == 0) << "scale should be fused into mvn";
    ASSERT_TRUE(executed_primitives.count("shift") == 0) << "shift should be fused into mvn";

    auto out_gpu = outputs.at("shift_out").get_memory();
    mvn_check_cpu_reference<ov::bfloat16>(input, out_gpu, {2, 3}, true, 1e-10f, true, scale, shift);
}

TEST(mvn_gpu_test, mvn_test_within_channels_outside_sqrt_bfyx) {
    // mvn within channels fp32 test with normalize_variance set to false
    using namespace cldnn;
    using namespace tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<float>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), false, 1e-10f, false, {2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_within_channels<float>(output, false);
}

TEST(mvn_gpu_test, mvn_test_within_channels_inside_sqrt__bfyx) {
    // mvn within channels fp32 test with normalize_variance set to false
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<float>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), false, 1e-10f, true, {2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_within_channels<float>(output, false);
}

TEST(mvn_gpu_test, mvn_test_within_channels_outside_sqrt_bfyx_fp16) {
    // mvn within channels fp16 test with normalize_variance set to false
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f16, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<ov::float16>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), false, 1e-10f, false, {2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_within_channels<ov::float16>(output, false);
}

TEST(mvn_gpu_test, mvn_test_within_channels_inside_sqrt_bfyx_fp16) {
    // mvn within channels fp16 test with normalize_variance set to false
    using namespace cldnn;
    using namespace tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f16, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<ov::float16>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), false, 1e-10f, true, {2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_within_channels<ov::float16>(output, false);
}

TEST(mvn_gpu_test, mvn_test_within_channels_outside_sqrt_bfyx_normalize_variance) {
    // mvn within channels fp32 test with normalize_variance set to true
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<float>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, false, {2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_within_channels<float>(output, true);
}

TEST(mvn_gpu_test, mvn_test_within_channels_inside_sqrt_bfyx_normalize_variance) {
    // mvn within channels fp32 test with normalize_variance set to true
    using namespace cldnn;
    using namespace tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<float>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, true, {2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_within_channels<float>(output, true);
}

TEST(mvn_gpu_test, mvn_test_within_channels_outside_sqrt_bfyx_normalize_variance_fp16) {
    // mvn within channels fp16 test with normalize_variance set to true
    using namespace cldnn;
    using namespace tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f16, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<ov::float16>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, false, {2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_within_channels<ov::float16>(output, true);
}

TEST(mvn_gpu_test, mvn_test_within_channels_inside_sqrt_bfyx_normalize_variance_fp16) {
    // mvn within channels fp16 test with normalize_variance set to true
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();

    auto input = engine.allocate_memory({data_types::f16, format::bfyx, {7, 10, 17, 13}});

    tests::set_random_values<ov::float16>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", input->get_layout()));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, true, {2, 3}));

    network network(engine, topology, get_test_default_config(engine));

    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_within_channels<ov::float16>(output, true);
}

TEST(mvn_gpu_test, dynamic_within_channels_inside_sqrt_bfyx_normalize_variance_fp16) {
    // mvn within channels fp16 test with normalize_variance set to true
    using namespace cldnn;
    using namespace ::tests;

    auto& engine = get_test_engine();

    ov::Shape in_shape = {7, 10, 17, 13};
    auto in_layout = layout{ov::PartialShape::dynamic(in_shape.size()), data_types::f16, format::bfyx};
    auto input = engine.allocate_memory(layout{ov::PartialShape(in_shape), data_types::f16, format::bfyx});

    tests::set_random_values<ov::float16>(input, true, 8, 100);

    topology topology;
    topology.add(input_layout("input", in_layout));
    topology.add(mvn("mvn", input_info("input"), true, 1e-10f, true, {2, 3}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, config);
    network.set_input_data("input", input);

    auto inst = network.get_primitive("mvn");
    auto impl = inst->get_impl();
    ASSERT_TRUE(impl != nullptr);
    ASSERT_TRUE(impl->is_dynamic());

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "mvn");

    auto output = outputs.begin()->second.get_memory();
    mvn_compute_mean_within_channels<ov::float16>(output, true);
}

struct mvn_basic_test_params {
    format::type input_format;
    data_types input_type;
    tensor input_size;
    bool normalize_variance;
    bool eps_inside_sqrt;
    bool across_channels;
    padding output_pad;
};

struct mvn_random_test : ::testing::TestWithParam<mvn_basic_test_params> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    template <typename T>
    void fill_data(memory::ptr mem, const tests::VVVVVF<T>& data) {
        auto l = mem->get_layout();
        cldnn::mem_lock<T> ptr(mem, get_test_stream());
        for (size_t bi = 0; bi < static_cast<size_t>(l.batch()); ++bi) {
            for (size_t fi = 0; fi < static_cast<size_t>(l.feature()); ++fi) {
                for (size_t zi = 0; zi < static_cast<size_t>(l.spatial(2)); ++zi) {
                    for (size_t yi = 0; yi < static_cast<size_t>(l.spatial(1)); ++yi) {
                        for (size_t xi = 0; xi < static_cast<size_t>(l.spatial(0)); ++xi) {
                            auto tensor_addr = tensor(batch(bi), feature(fi), spatial(xi, yi, zi, 0));
                            auto offset = mem->get_layout().get_linear_offset(tensor_addr);
                            ptr[offset] = data[bi][fi][xi][yi][zi];
                        }
                    }
                }
            }
        }
    }

    template <typename T>
    void fill_random_data(memory::ptr mem, int min, int max, int k = 8) {
        auto l = mem->get_layout();
        auto input_data = rg.generate_random_5d<T>(l.batch(),
                                                   l.feature(),
                                                   l.spatial(0),
                                                   l.spatial(1),
                                                   l.spatial(2),
                                                   min,
                                                   max,
                                                   k);
        fill_data(mem, input_data);
    }

    void check_result(memory::ptr output, bool across_channels, bool normalize_variance) {
        if (output->get_layout().data_type == data_types::f32) {
            if (across_channels) {
                mvn_compute_mean_across_channels<float>(output, normalize_variance);
            } else {
                mvn_compute_mean_within_channels<float>(output, normalize_variance);
            }
        } else if (output->get_layout().data_type == data_types::f16) {
            if (across_channels) {
                mvn_compute_mean_across_channels<ov::float16>(output, normalize_variance);
            } else {
                mvn_compute_mean_within_channels<ov::float16>(output, normalize_variance);
            }
        } else if (output->get_layout().data_type == data_types::bf16) {
            if (across_channels) {
                mvn_compute_mean_across_channels<ov::bfloat16>(output, normalize_variance);
            } else {
                mvn_compute_mean_within_channels<ov::bfloat16>(output, normalize_variance);
            }
        }
    }

    void execute(const mvn_basic_test_params& params, engine& eng, bool is_caching_test) {
        auto& size = params.input_size;
        auto& output_pad = params.output_pad;

        auto input = eng.allocate_memory({params.input_type, params.input_format, size});

        switch (params.input_type) {
            case data_types::f32:
                fill_random_data<float>(input, -127, 127);
                break;
            case data_types::f16:
                fill_random_data<ov::float16>(input, -127, 127);
                break;
            case data_types::bf16:
                fill_random_data<ov::bfloat16>(input, -127, 127);
                break;
            case data_types::i8:
                fill_random_data<int8_t>(input, -127, 127);
                break;
            case data_types::u8:
                fill_random_data<uint8_t>(input, -127, 127);
                break;
            default:
                break;
        }
        auto axes = params.across_channels ? std::vector<int64_t>{1, 2, 3} : std::vector<int64_t>{2, 3};
        topology topo;
        topo.add(input_layout("input", input->get_layout()));
        auto prim = mvn("mvn", input_info("input"), params.normalize_variance, 1e-10f, false, axes);
        prim.output_paddings = {output_pad};
        topo.add(prim);

        cldnn::network::ptr net = get_network(eng, topo, get_test_default_config(eng), get_test_stream_ptr(), is_caching_test);

        net->set_input_data("input", input);

        auto outputs = net->execute();
        ASSERT_EQ(outputs.size(), size_t(1));
        ASSERT_EQ(outputs.begin()->first, "mvn");

        auto output = outputs.begin()->second.get_memory();
        check_result(output, params.across_channels, params.normalize_variance);
    }
};

TEST_P(mvn_random_test, random) {
    auto& engine = tests::get_test_engine();
    this->execute(GetParam(), engine, false);
}

struct mvn_test_case_generator : std::vector<mvn_basic_test_params> {
    mvn_test_case_generator& add(mvn_basic_test_params params) {
        push_back(params);
        return *this;
    }

    mvn_test_case_generator& smoke_tests(format::type fmt, data_types in_dt) {
        push_back(mvn_basic_test_params{fmt, in_dt, {7, 10, 17, 13}, false, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {7, 10, 17, 13}, true, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {7, 10, 17, 13}, false, true, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {7, 10, 17, 13}, false, false, true, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {7, 10, 17, 13}, true, true, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {7, 10, 17, 13}, true, false, true, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {7, 10, 17, 13}, false, true, true, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {7, 10, 17, 13}, true, true, true, padding()});
        return *this;
    }

    mvn_test_case_generator& zyx_tests(format::type fmt, data_types in_dt) {
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 1, 67, 71}, false, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 1, 67, 71}, true, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 1, 67, 71}, false, true, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 1, 67, 71}, false, false, true, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 1, 67, 71}, true, true, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 1, 67, 71}, true, false, true, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 1, 67, 71}, false, true, true, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 1, 67, 71}, true, true, true, padding()});
        return *this;
    }

    mvn_test_case_generator& extended_tests(format::type fmt, data_types in_dt) {
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, false, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, true, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, false, true, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, false, false, true, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, true, true, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, true, false, true, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, false, true, true, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, true, true, true, padding()});
        // output padding
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, false, false, false, padding({0, 0, 1, 1})});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, true, false, false, padding({0, 0, 1, 1})});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, false, true, false, padding({0, 0, 1, 1})});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, false, false, true, padding({0, 0, 1, 1})});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, true, true, false, padding({0, 0, 1, 1})});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, true, false, true, padding({0, 0, 1, 1})});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, false, true, true, padding({0, 0, 1, 1})});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 17, 67, 71}, true, true, true, padding({0, 0, 1, 1})});

        return *this;
    }
};

// Export/import of the compiled network does not depend on normalize_variance / eps_inside_sqrt values, so the cached
// variants run the first parameter set for every format / data type / across_channels combination.
// The tensor size is NOT irrelevant: large spatial sizes (e.g. {1, 16, 257, 256}) make MVNKernel_b_fs_yx_fsv16 select
// the multi-stage path (several kernels with F32 internal buffers), which must survive export/import as well.
// Those cases are instantiated separately as *_large_spatial with mvn_random_test_bsv32_cached.
static std::vector<mvn_basic_test_params> mvn_cached_subset(const std::vector<mvn_basic_test_params>& all) {
    std::vector<mvn_basic_test_params> result;
    std::set<std::tuple<format::type, data_types, bool>> seen;
    for (const auto& p : all) {
        if (seen.insert(std::make_tuple(p.input_format, p.input_type, p.across_channels)).second)
            result.push_back(p);
    }
    return result;
}

using mvn_random_test_cached = mvn_random_test;
TEST_P(mvn_random_test_cached, random) {
    auto& engine = tests::get_test_engine();
    this->execute(GetParam(), engine, true);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                        mvn_random_test,
                        testing::ValuesIn(mvn_test_case_generator()
                                              .smoke_tests(format::b_fs_yx_fsv16, data_types::i8)
                                              .smoke_tests(format::b_fs_yx_fsv16, data_types::u8)));
INSTANTIATE_TEST_SUITE_P(smoke,
                        mvn_random_test_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator()
                                              .smoke_tests(format::b_fs_yx_fsv16, data_types::i8)
                                              .smoke_tests(format::b_fs_yx_fsv16, data_types::u8))));

INSTANTIATE_TEST_SUITE_P(zyx,
                        mvn_random_test,
                        testing::ValuesIn(mvn_test_case_generator()
                                              .zyx_tests(format::b_fs_zyx_fsv16, data_types::i8)
                                              .zyx_tests(format::b_fs_zyx_fsv16, data_types::u8)));
INSTANTIATE_TEST_SUITE_P(zyx,
                        mvn_random_test_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator()
                                              .zyx_tests(format::b_fs_zyx_fsv16, data_types::i8)
                                              .zyx_tests(format::b_fs_zyx_fsv16, data_types::u8))));

INSTANTIATE_TEST_SUITE_P(extended,
                        mvn_random_test,
                        testing::ValuesIn(mvn_test_case_generator()
                                              .extended_tests(format::b_fs_yx_fsv16, data_types::i8)
                                              .extended_tests(format::b_fs_yx_fsv16, data_types::u8)));
INSTANTIATE_TEST_SUITE_P(extended,
                        mvn_random_test_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator()
                                              .extended_tests(format::b_fs_yx_fsv16, data_types::i8)
                                              .extended_tests(format::b_fs_yx_fsv16, data_types::u8))));

struct mvn_random_test_bsv32 : ::testing::TestWithParam<mvn_basic_test_params> {
    tests::random_generator rg;

    void SetUp() override {
        rg.set_seed(GET_SUITE_NAME);
    }

    template <typename T>
    void fill_data(cldnn::memory::ptr mem, const tests::VVVVVF<T>& data) {
        auto l = mem->get_layout();
        cldnn::mem_lock<T> ptr(mem, get_test_stream());
        for (size_t bi = 0; bi < static_cast<size_t>(l.batch()); ++bi) {
            for (size_t fi = 0; fi < static_cast<size_t>(l.feature()); ++fi) {
                for (size_t zi = 0; zi < static_cast<size_t>(l.spatial(2)); ++zi) {
                    for (size_t yi = 0; yi < static_cast<size_t>(l.spatial(1)); ++yi) {
                        auto tensor_addr = tensor(batch(bi), feature(fi), spatial(0, yi, zi, 0));
                        auto offset = mem->get_layout().get_linear_offset(tensor_addr);
                        for (size_t xi = 0; xi < static_cast<size_t>(l.spatial(0)); ++xi) {
                            ptr[offset + xi] = data[bi][fi][xi][yi][zi];
                        }
                    }
                }
            }
        }
    }

    template <typename T>
    void fill_random_data(cldnn::memory::ptr mem, int min, int max, int k = 8) {
        auto l = mem->get_layout();
        auto input_data = rg.generate_random_5d<T>(l.batch(),
                                                   l.feature(),
                                                   l.spatial(0),
                                                   l.spatial(1),
                                                   l.spatial(2),
                                                   min,
                                                   max,
                                                   k);
        fill_data(mem, input_data);
    }

    template <typename T>
    void compare_outputs(const cldnn::memory::ptr out_ref, const cldnn::memory::ptr out_opt) {
        auto output_lay = out_ref->get_layout();
        auto opt_output_lay = out_opt->get_layout();

        size_t b = output_lay.batch();
        size_t f = output_lay.feature();
        size_t x = output_lay.spatial(0);
        size_t y = output_lay.spatial(1);
        size_t z = output_lay.spatial(2);
        cldnn::mem_lock<T> ref_ptr(out_ref, get_test_stream());
        cldnn::mem_lock<T> opt_ptr(out_opt, get_test_stream());

        float tolerance = (output_lay.data_type == data_types::f16) ? 5.e-2f :
                          (output_lay.data_type == data_types::bf16) ? 1.e-2f : 1.e-2f;

        size_t err_count = 0;
        for (size_t bi = 0; bi < b; ++bi) {
            for (size_t fi = 0; fi < f; ++fi) {
                for (size_t zi = 0; zi < z; ++zi) {
                    for (size_t yi = 0; yi < y; ++yi) {
                        for (size_t xi = 0; xi < x; ++xi) {
                            auto coords = tensor(batch(bi), feature(fi), spatial(xi, yi, zi, 0));
                            auto ref_out_offset = output_lay.get_linear_offset(coords);
                            auto opt_out_offset = opt_output_lay.get_linear_offset(coords);
                            auto ref_out_val = ref_ptr[ref_out_offset];
                            auto opt_out_val = opt_ptr[opt_out_offset];
                            float diff = std::abs(static_cast<float>(opt_out_val) - static_cast<float>(ref_out_val));
                            if (diff > tolerance && err_count < 5) {
                                std::cerr << "MISMATCH at b=" << bi << " f=" << fi << " z=" << zi
                                          << " y=" << yi << " x=" << xi
                                          << " ref=" << static_cast<float>(ref_out_val)
                                          << " opt=" << static_cast<float>(opt_out_val)
                                          << " diff=" << diff
                                          << " ref_off=" << ref_out_offset
                                          << " opt_off=" << opt_out_offset
                                          << std::endl;
                                err_count++;
                            }
                            ASSERT_NEAR(static_cast<float>(opt_out_val), static_cast<float>(ref_out_val), tolerance);
                        }
                    }
                }
            }
        }
    }

    void execute(const mvn_basic_test_params& params, bool is_caching_test) {
        auto& size = params.input_size;
        auto& output_pad = params.output_pad;
        auto& engine = get_test_engine();
        bool is_5d = size.spatial[2] > 1;
        auto ref_fmt = is_5d ? format::bfzyx : format::bfyx;
        auto input = engine.allocate_memory({params.input_type, ref_fmt, params.input_size});
        switch (params.input_type) {
            case data_types::f32:
                fill_random_data<float>(input, -127, 127);
                break;
            case data_types::f16:
                fill_random_data<ov::float16>(input, -10, 10, 1);
                break;
            case data_types::bf16:
                fill_random_data<ov::bfloat16>(input, -10, 10, 1);
                break;
            case data_types::i8:
                fill_random_data<int8_t>(input, -127, 127, 1);
                break;
            case data_types::u8:
                fill_random_data<uint8_t>(input, 0, 255, 1);
                break;
            default:
                break;
        }

        auto axes = params.across_channels
            ? (is_5d ? std::vector<int64_t>{1, 2, 3, 4} : std::vector<int64_t>{1, 2, 3})
            : (is_5d ? std::vector<int64_t>{2, 3, 4} : std::vector<int64_t>{2, 3});
        topology topo;
        topo.add(input_layout("input", input->get_layout()));
        auto prim = mvn("mvn", input_info("input"), params.normalize_variance, 1e-10f, false, axes);
        prim.output_paddings = {output_pad};
        topo.add(prim);
        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"mvn"}));
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"mvn", {ref_fmt, "mvn_gpu_bfyx_opt"}} }));

        cldnn::network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), is_caching_test);

        net->set_input_data("input", input);

        auto outputs = net->execute();
        auto output = outputs.at("mvn").get_memory();

        topology topo_opt;
        topo_opt.add(input_layout("input", input->get_layout()));
        topo_opt.add(reorder("input_to_target_layout", input_info("input"), {params.input_type, params.input_format, size}));
        auto prim_opt = mvn("mvn_opt", input_info("input_to_target_layout"), params.normalize_variance, 1e-10f, false, axes);
        prim_opt.output_paddings = {output_pad};
        topo_opt.add(prim_opt);
        ExecutionConfig config_opt = get_test_default_config(engine);
        config_opt.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"mvn_opt", "input_to_target_layout"}));
          const auto opt_kernel = (params.input_format == format::bs_fs_yx_bsv32_fsv16 ||
                                 params.input_format == format::bs_fs_yx_bsv32_fsv32)
                                    ? "mvn_gpu_b_fs_yx_bsv32"
                                    : params.input_format == format::bs_fs_zyx_bsv16_fsv16
                                        ? "mvn_gpu_ref"
                                        : "mvn_gpu_b_fs_yx_fsv16";
        config_opt.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"mvn_opt", {params.input_format, opt_kernel}} }));

        cldnn::network::ptr net_opt = get_network(engine, topo_opt, config_opt, get_test_stream_ptr(), is_caching_test);

        net_opt->set_input_data("input", input);

        auto outputs_opt = net_opt->execute();
        auto output_opt = outputs_opt.at("mvn_opt").get_memory();

        ASSERT_EQ(output_opt->get_layout().format, params.input_format)
            << "mvn_opt output was reordered away from the requested format "
            << fmt_to_str(params.input_format);

        auto output_dtype = output->get_layout().data_type;
        auto output_opt_dtype = output_opt->get_layout().data_type;
        if (output_dtype == output_opt_dtype) {
            if(output_dtype == data_types::f32) {
                compare_outputs<float>(output, output_opt);
            } else if (output_dtype == data_types::f16) {
                compare_outputs<ov::float16>(output, output_opt);
            } else if (output_dtype == data_types::bf16) {
                compare_outputs<ov::bfloat16>(output, output_opt);
            } else if (output_dtype == data_types::i8) {
                compare_outputs<int8_t>(output, output_opt);
            } else if (output_dtype == data_types::u8) {
                compare_outputs<uint8_t>(output, output_opt);
            } else {
                FAIL() << "Not supported data type: " << static_cast<size_t>(params.input_type);
            }
        } else {
            FAIL() << "Outputs have diffent data types: "
                << static_cast<size_t>(output_dtype) << ", "
                << static_cast<size_t>(output_opt_dtype);
        }
    }
};

TEST_P(mvn_random_test_bsv32, random) {
    this->execute(GetParam(), false);
}

struct mvn_test_case_generator_bsv32 : std::vector<mvn_basic_test_params> {
    mvn_test_case_generator_bsv32& add(mvn_basic_test_params params) {
        push_back(params);
        return *this;
    }

    mvn_test_case_generator_bsv32& bsv32_tests(format::type fmt, data_types in_dt) {
        push_back(mvn_basic_test_params{fmt, in_dt, {32, 32, 10, 10}, true, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {32, 32, 10, 10}, false, false, false, padding()});
        return *this;
    }

    mvn_test_case_generator_bsv32& fsv_tests(format::type fmt, data_types in_dt) {
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 32, 17, 13}, false, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 32, 17, 13}, true, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 32, 17, 13}, false, true, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 32, 17, 13}, true, true, false, padding()});
        return *this;
    }

    mvn_test_case_generator_bsv32& fsv_large_spatial_tests(format::type fmt, data_types in_dt) {
        push_back(mvn_basic_test_params{fmt, in_dt, {1, 16, 257, 256}, true, false, false, padding()});
        return *this;
    }

    mvn_test_case_generator_bsv32& fsv_zyx_tests(format::type fmt, data_types in_dt) {
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 32, 5, 13, 7}, false, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 32, 5, 13, 7}, true, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 32, 5, 13, 7}, false, true, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {2, 32, 5, 13, 7}, true, true, false, padding()});
        return *this;
    }

    mvn_test_case_generator_bsv32& bsv16_zyx_tests(format::type fmt, data_types in_dt) {
        push_back(mvn_basic_test_params{fmt, in_dt, {16, 16, 3, 13, 7}, false, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {16, 16, 3, 13, 7}, true, false, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {16, 16, 3, 13, 7}, false, true, false, padding()});
        push_back(mvn_basic_test_params{fmt, in_dt, {16, 16, 3, 13, 7}, true, true, false, padding()});
        return *this;
    }
};

using mvn_random_test_bsv32_cached = mvn_random_test_bsv32;
TEST_P(mvn_random_test_bsv32_cached, random) {
    this->execute(GetParam(), true);
}

INSTANTIATE_TEST_SUITE_P(mvn_bsv32_fsv32,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::bs_fs_yx_bsv32_fsv32, data_types::i8)));
INSTANTIATE_TEST_SUITE_P(mvn_bsv32_fsv32,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::bs_fs_yx_bsv32_fsv32, data_types::i8))));


INSTANTIATE_TEST_SUITE_P(mvn_bsv32_fsv16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::bs_fs_yx_bsv32_fsv16, data_types::f16)));
INSTANTIATE_TEST_SUITE_P(mvn_bsv32_fsv16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::bs_fs_yx_bsv32_fsv16, data_types::f16))));

// BF16 bsv32 (validates mvn_gpu_b_fs_yx_bsv32 bf16 decode/accumulate/final paths)
INSTANTIATE_TEST_SUITE_P(mvn_bsv32_fsv16_bf16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::bs_fs_yx_bsv32_fsv16, data_types::bf16)));
INSTANTIATE_TEST_SUITE_P(mvn_bsv32_fsv16_bf16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::bs_fs_yx_bsv32_fsv16, data_types::bf16))));

INSTANTIATE_TEST_SUITE_P(mvn_bsv32_fsv32_bf16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::bs_fs_yx_bsv32_fsv32, data_types::bf16)));
INSTANTIATE_TEST_SUITE_P(mvn_bsv32_fsv32_bf16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::bs_fs_yx_bsv32_fsv32, data_types::bf16))));

// BF16 5D bsv16: validates OCL implementation registration for bs_fs_zyx_bsv16_fsv16.
INSTANTIATE_TEST_SUITE_P(mvn_bsv16_zyx_bf16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .bsv16_zyx_tests(format::bs_fs_zyx_bsv16_fsv16, data_types::bf16)));
INSTANTIATE_TEST_SUITE_P(mvn_bsv16_zyx_bf16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .bsv16_zyx_tests(format::bs_fs_zyx_bsv16_fsv16, data_types::bf16))));

INSTANTIATE_TEST_SUITE_P(mvn_fsv16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::b_fs_yx_fsv16, data_types::i8)));
INSTANTIATE_TEST_SUITE_P(mvn_fsv16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .bsv32_tests(format::b_fs_yx_fsv16, data_types::i8))));

// 4D fsv16 with float types (new: covers F16/F32 + mvn_gpu_b_fs_yx_fsv16 kernel path)
INSTANTIATE_TEST_SUITE_P(mvn_fsv16_f16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv16, data_types::f16)));
INSTANTIATE_TEST_SUITE_P(mvn_fsv16_f16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv16, data_types::f16))));

INSTANTIATE_TEST_SUITE_P(mvn_fsv16_f16_large_spatial,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_large_spatial_tests(format::b_fs_yx_fsv16, data_types::f16)));

INSTANTIATE_TEST_SUITE_P(mvn_fsv16_f16_large_spatial,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_large_spatial_tests(format::b_fs_yx_fsv16, data_types::f16)));

INSTANTIATE_TEST_SUITE_P(mvn_fsv16_f32,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv16, data_types::f32)));
INSTANTIATE_TEST_SUITE_P(mvn_fsv16_f32,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv16, data_types::f32))));

// 4D fsv32 (new: covers INPUT_SLICE_PITCH=32 kernel path)
INSTANTIATE_TEST_SUITE_P(mvn_fsv32_f16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv32, data_types::f16)));
INSTANTIATE_TEST_SUITE_P(mvn_fsv32_f16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv32, data_types::f16))));

INSTANTIATE_TEST_SUITE_P(mvn_fsv32_f32,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv32, data_types::f32)));
INSTANTIATE_TEST_SUITE_P(mvn_fsv32_f32,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv32, data_types::f32))));

INSTANTIATE_TEST_SUITE_P(mvn_fsv32_i8,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv32, data_types::i8)));
INSTANTIATE_TEST_SUITE_P(mvn_fsv32_i8,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv32, data_types::i8))));

INSTANTIATE_TEST_SUITE_P(mvn_fsv16_bf16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv16, data_types::bf16)));
INSTANTIATE_TEST_SUITE_P(mvn_fsv16_bf16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv16, data_types::bf16))));

INSTANTIATE_TEST_SUITE_P(mvn_fsv16_bf16_large_spatial,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_large_spatial_tests(format::b_fs_yx_fsv16, data_types::bf16)));

INSTANTIATE_TEST_SUITE_P(mvn_fsv16_bf16_large_spatial,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_large_spatial_tests(format::b_fs_yx_fsv16, data_types::bf16)));

INSTANTIATE_TEST_SUITE_P(mvn_fsv32_bf16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv32, data_types::bf16)));
INSTANTIATE_TEST_SUITE_P(mvn_fsv32_bf16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_tests(format::b_fs_yx_fsv32, data_types::bf16))));

// 5D zyx fsv16 (new: covers b_fs_zyx_fsv16 kernel path with float types)
INSTANTIATE_TEST_SUITE_P(mvn_zyx_fsv16_f16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_zyx_tests(format::b_fs_zyx_fsv16, data_types::f16)));
INSTANTIATE_TEST_SUITE_P(mvn_zyx_fsv16_f16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_zyx_tests(format::b_fs_zyx_fsv16, data_types::f16))));

INSTANTIATE_TEST_SUITE_P(mvn_zyx_fsv16_f32,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_zyx_tests(format::b_fs_zyx_fsv16, data_types::f32)));
INSTANTIATE_TEST_SUITE_P(mvn_zyx_fsv16_f32,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_zyx_tests(format::b_fs_zyx_fsv16, data_types::f32))));

// 5D zyx fsv32 (new: covers b_fs_zyx_fsv32 + INPUT_SLICE_PITCH=32 kernel path)
INSTANTIATE_TEST_SUITE_P(mvn_zyx_fsv32_f16,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_zyx_tests(format::b_fs_zyx_fsv32, data_types::f16)));
INSTANTIATE_TEST_SUITE_P(mvn_zyx_fsv32_f16,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_zyx_tests(format::b_fs_zyx_fsv32, data_types::f16))));

INSTANTIATE_TEST_SUITE_P(mvn_zyx_fsv32_f32,
                        mvn_random_test_bsv32,
                        testing::ValuesIn(mvn_test_case_generator_bsv32()
                                              .fsv_zyx_tests(format::b_fs_zyx_fsv32, data_types::f32)));
INSTANTIATE_TEST_SUITE_P(mvn_zyx_fsv32_f32,
                        mvn_random_test_bsv32_cached,
                        testing::ValuesIn(mvn_cached_subset(mvn_test_case_generator_bsv32()
                                              .fsv_zyx_tests(format::b_fs_zyx_fsv32, data_types::f32))));

TEST(mvn_gpu_test, mvn_test_across_channels_outside_sqrt_bfyx_cached) {
    test_mvn_test_across_channels_outside_sqrt_bfyx<float>(true);
}
#ifdef RUN_ALL_MODEL_CACHING_TESTS
TEST(mvn_gpu_test, mvn_test_across_channels_inside_sqrt_bfyx_cached) {
    test_mvn_test_across_channels_inside_sqrt_bfyx<float>(true);
}

TEST(mvn_gpu_test, mvn_test_across_channels_outside_sqrt_bfyx_fp16_cached) {
    test_mvn_test_across_channels_outside_sqrt_bfyx<ov::float16>(true);
}

TEST(mvn_gpu_test, mvn_test_across_channels_inside_sqrt_bfyx_fp16_cached) {
    test_mvn_test_across_channels_inside_sqrt_bfyx<ov::float16>(true);
}

TEST(mvn_bfyx_opt_fused_ops, basic_fused) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    auto input_dyn_layout = layout{ov::PartialShape{-1,-1,2048}, data_types::f16, format::bfyx};
    auto input0_layout = layout{ov::PartialShape{2,990,2048}, data_types::f16, format::bfyx};
    auto input1_layout = layout{ov::PartialShape{2,1,2048}, data_types::f16, format::bfyx};

    topology topo;
    topo.add(input_layout("input0", input_dyn_layout));
    topo.add(input_layout("input1", input_dyn_layout));
    topo.add(input_layout("input2", input_dyn_layout));
    topo.add(mvn("mvn", input_info("input0"), true, 1e-10f, true, {2}));
    topo.add(eltwise("mul", { input_info("mvn"), input_info("input1") }, eltwise_mode::prod, data_types::f16));
    topo.add(eltwise("add", { input_info("mul"), input_info("input2") }, eltwise_mode::sum, data_types::f16));
    topo.add(reorder("reorder", input_info("add"), format::bfyx, data_types::f16));

    auto input0 = engine.allocate_memory(input0_layout);
    auto input1 = engine.allocate_memory(input1_layout);
    auto input2 = engine.allocate_memory(input1_layout);

    std::vector<ov::float16> input0_data = rg.generate_random_1d<ov::float16>(input0->get_layout().count(), -1, 1, 128);
    std::vector<ov::float16> input1_data = rg.generate_random_1d<ov::float16>(input1->get_layout().count(), -1, 1, 128);
    std::vector<ov::float16> input2_data = rg.generate_random_1d<ov::float16>(input2->get_layout().count(), -1, 1, 128);
    set_values(input0, input0_data);
    set_values(input1, input1_data);
    set_values(input2, input2_data);

    ExecutionConfig config_fused = get_test_default_config(engine);
    config_fused.set_property(ov::intel_gpu::optimize_data(true));
    config_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config_fused.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{ {"mvn", {format::type::bfyx, "mvn_gpu_bfyx_opt"}} }));

    network network_fused(engine, topo, config_fused);
    network_fused.set_input_data("input0", input0);
    network_fused.set_input_data("input1", input1);
    network_fused.set_input_data("input2", input2);

    auto outputs_fused = network_fused.execute();
    ASSERT_EQ(outputs_fused.size(), size_t(1));
    ASSERT_EQ(outputs_fused.begin()->first, "reorder");
    auto output_fused = outputs_fused.begin()->second.get_memory();

    ExecutionConfig config_unfused = get_test_default_config(engine);
    config_unfused.set_property(ov::intel_gpu::optimize_data(false));
    config_unfused.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    network network_unfused(engine, topo, config_unfused);
    network_unfused.set_input_data("input0", input0);
    network_unfused.set_input_data("input1", input1);
    network_unfused.set_input_data("input2", input2);

    auto outputs_unfused = network_unfused.execute();
    ASSERT_EQ(outputs_unfused.size(), size_t(1));
    ASSERT_EQ(outputs_unfused.begin()->first, "reorder");
    auto output_unfused = outputs_unfused.begin()->second.get_memory();

    ASSERT_NE(network_fused.get_executed_primitive_ids().size(), network_unfused.get_executed_primitive_ids().size());
    ASSERT_EQ(output_fused->get_layout(), output_unfused->get_layout());

    cldnn::mem_lock<ov::float16, mem_lock_type::read> buff_fused(output_fused, get_test_stream());
    cldnn::mem_lock<ov::float16, mem_lock_type::read> buff_unfused(output_unfused, get_test_stream());
    float tolerance = 0.002f;
    for (size_t i = 0; i < output_fused->get_layout().count(); ++i) {
        ASSERT_NEAR(buff_fused[i], buff_unfused[i], tolerance) << " at index: " << i
            << " fused: " << static_cast<float>(buff_fused[i])
            << " unfused: " << static_cast<float>(buff_unfused[i]);
    }
}

#endif

// In-place crop feeding an MVN that requires alignment must materialize a contiguous
// buffer: MVN canonicalizes the shape and reads with contiguous pitches, so a strided
// sub-view from in-place crop would be read incorrectly (only row 0 was correct).
TEST(mvn_gpu_test, crop_then_mvn_last_axis_contiguous_input) {
    auto& engine = get_test_engine();

    // [3,4,5,64] -> crop -> [1,2,2,32] -> MVN(axis=-1). tensor ctor: (b, f, x, y).
    const tensor src_size{3, 4, /*x=*/64, /*y=*/5};
    const tensor crop_size{1, 2, /*x=*/32, /*y=*/2};
    const tensor crop_offset{0, 0, 0, 0};

    auto input = engine.allocate_memory({data_types::f32, format::bfyx, src_size});

    tests::random_generator rg(GET_SUITE_NAME);
    auto input_vec = rg.generate_random_1d<float>(input->count(), -1.f, 1.f);
    set_values(input, input_vec);

    topology topo;
    topo.add(input_layout("input", input->get_layout()));
    topo.add(crop("crop", input_info("input"), crop_size, crop_offset));
    topo.add(mvn("mvn", input_info("crop"), /*normalize_variance=*/true,
                 /*epsilon=*/0.f, /*eps_inside_sqrt=*/false,
                 /*reduction_axes=*/std::vector<int64_t>{3}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));

    network network(engine, topo, config);
    network.set_input_data("input", input);

    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    auto output = outputs.at("mvn").get_memory();

    const int64_t B = crop_size.batch[0];
    const int64_t F = crop_size.feature[0];
    const int64_t Y = crop_size.spatial[1];
    const int64_t X = crop_size.spatial[0];
    std::vector<float> reference(B * F * Y * X);

    const int64_t SF = src_size.feature[0];
    const int64_t SY = src_size.spatial[1];
    const int64_t SX = src_size.spatial[0];

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t f = 0; f < F; ++f) {
            for (int64_t y = 0; y < Y; ++y) {
                float mean = 0.f;
                for (int64_t x = 0; x < X; ++x) {
                    int64_t src_idx = ((b * SF + f) * SY + y) * SX + x;
                    mean += input_vec[src_idx];
                }
                mean /= static_cast<float>(X);
                float var = 0.f;
                for (int64_t x = 0; x < X; ++x) {
                    int64_t src_idx = ((b * SF + f) * SY + y) * SX + x;
                    float v = input_vec[src_idx] - mean;
                    var += v * v;
                }
                var /= static_cast<float>(X);
                float inv_std = 1.f / std::sqrt(var);
                for (int64_t x = 0; x < X; ++x) {
                    int64_t src_idx = ((b * SF + f) * SY + y) * SX + x;
                    int64_t dst_idx = ((b * F + f) * Y + y) * X + x;
                    reference[dst_idx] = (input_vec[src_idx] - mean) * inv_std;
                }
            }
        }
    }

    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(output, get_test_stream());
    ASSERT_EQ(out_ptr.size(), reference.size());
    const float tolerance = 1e-4f;
    for (size_t i = 0; i < reference.size(); ++i) {
        ASSERT_NEAR(out_ptr[i], reference[i], tolerance) << " mismatch at index " << i;
    }
}

namespace {

void run_sd35_dynamic_mvn_2432_fused_adaln_test(bool is_caching_test) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    constexpr int64_t hidden = 2432;
    constexpr float eps = 1e-6f;

    layout in_dyn_layout{ov::PartialShape{-1, -1, hidden}, data_types::f16, format::bfyx};
    layout mod_dyn_layout{ov::PartialShape{-1, 1, hidden}, data_types::f16, format::bfyx};

    topology topo;
    topo.add(input_layout("input0", in_dyn_layout));
    topo.add(input_layout("scale", mod_dyn_layout));
    topo.add(input_layout("shift", mod_dyn_layout));
    topo.add(mvn("mvn", input_info("input0"), true, eps, true, {2}));
    topo.add(eltwise("mul", {input_info("mvn"), input_info("scale")}, eltwise_mode::prod, data_types::f16));
    topo.add(eltwise("add", {input_info("mul"), input_info("shift")}, eltwise_mode::sum, data_types::f16));
    topo.add(reorder("reorder", input_info("add"), format::bfyx, data_types::f16));

    ExecutionConfig config_fused = get_test_default_config(engine);
    config_fused.set_property(ov::intel_gpu::optimize_data(true));
    config_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    ExecutionConfig config_unfused = get_test_default_config(engine);
    config_unfused.set_property(ov::intel_gpu::optimize_data(false));
    config_unfused.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto net_fused = get_network(engine, topo, config_fused, get_test_stream_ptr(), is_caching_test);
    auto net_unfused = get_network(engine, topo, config_unfused, get_test_stream_ptr(), is_caching_test);

    auto verify_shape = [&](int64_t batch, int64_t seq) {
        layout in0_lay{ov::PartialShape{batch, seq, hidden}, data_types::f16, format::bfyx};
        layout mod_lay{ov::PartialShape{batch, 1, hidden}, data_types::f16, format::bfyx};

        auto mem_in0 = engine.allocate_memory(in0_lay);
        auto mem_scale = engine.allocate_memory(mod_lay);
        auto mem_shift = engine.allocate_memory(mod_lay);

        auto data_in0 = rg.generate_random_1d<ov::float16>(mem_in0->count(), -1.0f, 1.0f, 128);
        auto data_scale = rg.generate_random_1d<ov::float16>(mem_scale->count(), -1.0f, 1.0f, 128);
        auto data_shift = rg.generate_random_1d<ov::float16>(mem_shift->count(), -1.0f, 1.0f, 128);
        set_values(mem_in0, data_in0);
        set_values(mem_scale, data_scale);
        set_values(mem_shift, data_shift);

        net_fused->set_input_data("input0", mem_in0);
        net_fused->set_input_data("scale", mem_scale);
        net_fused->set_input_data("shift", mem_shift);
        auto out_fused = net_fused->execute().at("reorder").get_memory();

        auto mvn_inst = net_fused->get_primitive("mvn");
        ASSERT_NE(mvn_inst, nullptr);
        ASSERT_NE(mvn_inst->get_impl(), nullptr);
        EXPECT_TRUE(mvn_inst->get_impl()->is_dynamic());
        EXPECT_EQ(mvn_inst->get_impl()->get_kernel_name(), "mvn_gpu_bfyx_opt");

        net_unfused->set_input_data("input0", mem_in0);
        net_unfused->set_input_data("scale", mem_scale);
        net_unfused->set_input_data("shift", mem_shift);
        auto out_unfused = net_unfused->execute().at("reorder").get_memory();

        EXPECT_LT(net_fused->get_executed_primitive_ids().size(), net_unfused->get_executed_primitive_ids().size());
        ASSERT_EQ(out_fused->get_layout(), out_unfused->get_layout());

        cldnn::mem_lock<ov::float16, mem_lock_type::read> ptr_fused(out_fused, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> ptr_unfused(out_unfused, get_test_stream());
        const float tolerance = 3e-3f;
        for (size_t i = 0; i < out_fused->count(); ++i) {
            ASSERT_NEAR(static_cast<float>(ptr_fused[i]), static_cast<float>(ptr_unfused[i]), tolerance) << "Mismatch at index " << i;
        }
    };

    verify_shape(2, 154);
    if (!is_caching_test) {
        verify_shape(1, 256);
    }
}

void run_sd35_dynamic_mvn_norm_q_64_test(bool is_caching_test) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    constexpr int64_t heads = 38;
    constexpr int64_t head_dim = 64;
    constexpr float eps = 1e-6f;

    layout in_dyn_layout{ov::PartialShape{-1, heads, -1, head_dim}, data_types::f16, format::bfyx};

    topology topo;
    topo.add(input_layout("input", in_dyn_layout));
    topo.add(mvn("mvn", input_info("input"), true, eps, true, {3}));

    ExecutionConfig config_opt = get_test_default_config(engine);
    config_opt.set_property(ov::intel_gpu::optimize_data(true));
    config_opt.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto net_opt = get_network(engine, topo, config_opt, get_test_stream_ptr(), is_caching_test);

    auto verify_shape = [&](int64_t batch, int64_t seq) {
        layout in_lay{ov::PartialShape{batch, heads, seq, head_dim}, data_types::f16, format::bfyx};
        auto mem_in = engine.allocate_memory(in_lay);
        auto data_in = rg.generate_random_1d<ov::float16>(mem_in->count(), -2.0f, 2.0f, 128);
        set_values(mem_in, data_in);

        net_opt->set_input_data("input", mem_in);
        auto out_opt = net_opt->execute().at("mvn").get_memory();

        auto mvn_inst = net_opt->get_primitive("mvn");
        ASSERT_NE(mvn_inst, nullptr);
        ASSERT_NE(mvn_inst->get_impl(), nullptr);
        EXPECT_TRUE(mvn_inst->get_impl()->is_dynamic());
        EXPECT_EQ(mvn_inst->get_impl()->get_kernel_name(), "mvn_gpu_bfyx_opt");

        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_opt, get_test_stream());
        const size_t num_rows = static_cast<size_t>(batch * heads * seq);
        const size_t row_len = static_cast<size_t>(head_dim);
        const float tolerance = 3e-3f;
        for (size_t r = 0; r < num_rows; ++r) {
            const size_t base = r * row_len;
            float mean = 0.0f;
            for (size_t x = 0; x < row_len; ++x) {
                mean += static_cast<float>(data_in[base + x]);
            }
            mean /= static_cast<float>(row_len);

            float var = 0.0f;
            for (size_t x = 0; x < row_len; ++x) {
                const float diff = static_cast<float>(data_in[base + x]) - mean;
                var += diff * diff;
            }
            var /= static_cast<float>(row_len);
            const float inv_std = 1.0f / std::sqrt(var + eps);

            for (size_t x = 0; x < row_len; ++x) {
                const float ref_val = (static_cast<float>(data_in[base + x]) - mean) * inv_std;
                ASSERT_NEAR(static_cast<float>(out_ptr[base + x]), ref_val, tolerance) << "Mismatch at row=" << r << ", x=" << x;
            }
        }
    };

    verify_shape(1, 154);
    if (!is_caching_test) {
        verify_shape(2, 64);
    }
}

}  // namespace

TEST(mvn_gpu_test, sd35_dynamic_2432_fused_mul_add) {
    run_sd35_dynamic_mvn_2432_fused_adaln_test(false);
}

TEST(mvn_gpu_test, sd35_dynamic_2432_fused_mul_add_cached) {
    run_sd35_dynamic_mvn_2432_fused_adaln_test(true);
}

TEST(mvn_gpu_test, sd35_dynamic_38_seq_64_norm_q) {
    run_sd35_dynamic_mvn_norm_q_64_test(false);
}

TEST(mvn_gpu_test, sd35_dynamic_38_seq_64_norm_q_cached) {
    run_sd35_dynamic_mvn_norm_q_64_test(true);
}

TEST(mvn_gpu_test, sd35_scalar_reg_cache_bit_exact_vs_legacy) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();
    constexpr float eps = 1e-6f;

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    // 1. D=2432 with fused AdaLN Mul+Add: static hidden (MVN_SCALAR_REG_CACHE) vs dynamic hidden (legacy path)
    {
        constexpr int64_t batch = 2, seq = 154, hidden = 2432;
        auto build_adaln_topo = [](int64_t h_dim) {
            ov::Dimension h = (h_dim > 0) ? ov::Dimension(h_dim) : ov::Dimension::dynamic();
            topology topo;
            topo.add(input_layout("input0", layout{ov::PartialShape{-1, -1, h}, data_types::f16, format::bfyx}));
            topo.add(input_layout("scale", layout{ov::PartialShape{-1, 1, h}, data_types::f16, format::bfyx}));
            topo.add(input_layout("shift", layout{ov::PartialShape{-1, 1, h}, data_types::f16, format::bfyx}));
            topo.add(mvn("mvn", input_info("input0"), true, eps, true, {2}));
            topo.add(eltwise("mul", {input_info("mvn"), input_info("scale")}, eltwise_mode::prod, data_types::f16));
            topo.add(eltwise("add", {input_info("mul"), input_info("shift")}, eltwise_mode::sum, data_types::f16));
            topo.add(reorder("reorder", input_info("add"), format::bfyx, data_types::f16));
            return topo;
        };

        auto topo_reg_cache = build_adaln_topo(hidden);
        auto topo_legacy = build_adaln_topo(-1);
        auto net_reg_cache = get_network(engine, topo_reg_cache, config, get_test_stream_ptr(), false);
        auto net_legacy = get_network(engine, topo_legacy, config, get_test_stream_ptr(), false);

        auto mem_in0 = engine.allocate_memory(layout{ov::PartialShape{batch, seq, hidden}, data_types::f16, format::bfyx});
        auto mem_scale = engine.allocate_memory(layout{ov::PartialShape{batch, 1, hidden}, data_types::f16, format::bfyx});
        auto mem_shift = engine.allocate_memory(layout{ov::PartialShape{batch, 1, hidden}, data_types::f16, format::bfyx});
        set_values(mem_in0, rg.generate_random_1d<ov::float16>(mem_in0->count(), -1.0f, 1.0f, 128));
        set_values(mem_scale, rg.generate_random_1d<ov::float16>(mem_scale->count(), -1.0f, 1.0f, 128));
        set_values(mem_shift, rg.generate_random_1d<ov::float16>(mem_shift->count(), -1.0f, 1.0f, 128));

        net_reg_cache->set_input_data("input0", mem_in0);
        net_reg_cache->set_input_data("scale", mem_scale);
        net_reg_cache->set_input_data("shift", mem_shift);
        auto out_reg_cache = net_reg_cache->execute().at("reorder").get_memory();

        net_legacy->set_input_data("input0", mem_in0);
        net_legacy->set_input_data("scale", mem_scale);
        net_legacy->set_input_data("shift", mem_shift);
        auto out_legacy = net_legacy->execute().at("reorder").get_memory();

        ASSERT_EQ(net_reg_cache->get_primitive("mvn")->get_impl()->get_kernel_name(), "mvn_gpu_bfyx_opt");
        ASSERT_EQ(net_legacy->get_primitive("mvn")->get_impl()->get_kernel_name(), "mvn_gpu_bfyx_opt");
        ASSERT_EQ(out_reg_cache->count(), out_legacy->count());

        cldnn::mem_lock<ov::float16, mem_lock_type::read> ptr_opt(out_reg_cache, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> ptr_leg(out_legacy, get_test_stream());
        for (size_t i = 0; i < out_reg_cache->count(); ++i) {
            ASSERT_EQ(ptr_opt[i].to_bits(), ptr_leg[i].to_bits()) << "Bit mismatch at D=2432 index " << i;
        }
    }

    // 2. D=64 per-head norm_q: static head_dim (MVN_SCALAR_REG_CACHE) vs dynamic head_dim (legacy path)
    {
        constexpr int64_t batch = 1, heads = 38, seq = 154, head_dim = 64;
        topology topo_opt;
        topo_opt.add(input_layout("input", layout{ov::PartialShape{-1, heads, -1, head_dim}, data_types::f16, format::bfyx}));
        topo_opt.add(mvn("mvn", input_info("input"), true, eps, true, {3}));

        topology topo_leg;
        topo_leg.add(input_layout("input", layout{ov::PartialShape{-1, heads, -1, -1}, data_types::f16, format::bfyx}));
        topo_leg.add(mvn("mvn", input_info("input"), true, eps, true, {3}));

        auto net_opt = get_network(engine, topo_opt, config, get_test_stream_ptr(), false);
        auto net_leg = get_network(engine, topo_leg, config, get_test_stream_ptr(), false);

        auto mem_in = engine.allocate_memory(layout{ov::PartialShape{batch, heads, seq, head_dim}, data_types::f16, format::bfyx});
        set_values(mem_in, rg.generate_random_1d<ov::float16>(mem_in->count(), -2.0f, 2.0f, 128));

        net_opt->set_input_data("input", mem_in);
        auto out_opt = net_opt->execute().at("mvn").get_memory();

        net_leg->set_input_data("input", mem_in);
        auto out_leg = net_leg->execute().at("mvn").get_memory();

        ASSERT_EQ(net_opt->get_primitive("mvn")->get_impl()->get_kernel_name(), "mvn_gpu_bfyx_opt");
        ASSERT_EQ(net_leg->get_primitive("mvn")->get_impl()->get_kernel_name(), "mvn_gpu_bfyx_opt");
        ASSERT_EQ(out_opt->count(), out_leg->count());

        cldnn::mem_lock<ov::float16, mem_lock_type::read> ptr_opt(out_opt, get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> ptr_leg(out_leg, get_test_stream());
        for (size_t i = 0; i < out_opt->count(); ++i) {
            ASSERT_EQ(ptr_opt[i].to_bits(), ptr_leg[i].to_bits()) << "Bit mismatch at D=64 index " << i;
        }
    }
}

// Verifies SD3.5 DiT dynamic MVN([-1,-1,2432]) -> Multiply([-1,1,2432]) -> Add([-1,1,2432]) ->
// DynamicQuantize(i8, gs=128, 2- & 3-output precomputed_reduction) -> FC_compressed fuses into mvn_gpu_bfyx_opt
// and passes accuracy at S=1 (runtime decode skip -> f16), S=128 (i8 quantized path, including batch=2 AdaLN), and S=1 transition.
TEST(mvn_gpu_test, sd35_dynamic_2432_fused_adaln_int8_dq_fc_with_decode_skip) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "Compressed FC dynamic quantization requires XMX/IMMAD oneDNN support";
    }

    constexpr size_t K = 2432;
    constexpr size_t N = 64;
    constexpr size_t w_gs = 128;
    constexpr float eps = 1e-6f;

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

    using QuantizationType = ov::op::internal::DynamicQuantize::QuantizationType;
    using OutputStorageType = ov::op::internal::DynamicQuantize::OutputStorageType;

    struct DqSubCase {
        uint64_t group_size;
        bool precomp_reduction;
    };
    for (const auto& sc : {DqSubCase{128, false}, DqSubCase{128, true}, DqSubCase{UINT64_MAX, false}}) {
        const bool precomp_reduction = sc.precomp_reduction;
        layout in_dyn_layout{ov::PartialShape{-1, -1, static_cast<int64_t>(K)}, data_types::f16, format::bfyx};
        layout mod_dyn_layout{ov::PartialShape{-1, 1, static_cast<int64_t>(K)}, data_types::f16, format::bfyx};

        dynamic_quantize::Attributes dq_config;
        dq_config.quantization_type = QuantizationType::Symmetric;
        dq_config.quantization_dt = data_types::i8;
        dq_config.scale_dt = data_types::f16;
        dq_config.zp_dt = data_types::dynamic;
        dq_config.group_sizes = {1, 1, sc.group_size};
        dq_config.scales_zp_output_order = {0, 1, 2};
        dq_config.output_storage_type = OutputStorageType::Planar;
        dq_config.precomputed_reduction = precomp_reduction;
        dq_config.precomputed_reduction_dt = precomp_reduction ? data_types::i32 : data_types::dynamic;

        auto make_topo = [&](bool allow_mvn_dq_fusion) {
            topology topo;
            topo.add(input_layout("input0", in_dyn_layout));
            topo.add(input_layout("scale", mod_dyn_layout));
            topo.add(input_layout("shift", mod_dyn_layout));
            topo.add(data("weights", weights_mem));
            topo.add(data("w_scale", w_scale_mem));
            if (precomp_reduction) {
                topo.add(data("w_zp", w_zp_mem));
            }
            topo.add(mvn("mvn", input_info("input0"), true, eps, true, {2}));
            topo.add(eltwise("mul", {input_info("mvn"), input_info("scale")}, eltwise_mode::prod, data_types::f16));
            topo.add(eltwise("add", {input_info("mul"), input_info("shift")}, eltwise_mode::sum, data_types::f16));
            if (!allow_mvn_dq_fusion) {
                topo.add(reorder("adaln_tap", input_info("add"), layout{ov::PartialShape::dynamic(3), data_types::f32, format::bfyx}));
            }
            topo.add(dynamic_quantize("dyn_quan", input_info("add"), dq_config));
            topo.add(fully_connected("fc",
                                     input_info("dyn_quan", 0),
                                     "weights",
                                     "",
                                     "w_scale",
                                     precomp_reduction ? "w_zp" : "",
                                     input_info("dyn_quan", 1),
                                     input_info(),
                                     precomp_reduction ? input_info("dyn_quan", 2) : input_info(),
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
        ASSERT_EQ(std::find(fused_org_ids.begin(), fused_org_ids.end(), "mul"), fused_org_ids.end());
        ASSERT_EQ(std::find(fused_org_ids.begin(), fused_org_ids.end(), "add"), fused_org_ids.end());
        ASSERT_EQ(std::find(fused_org_ids.begin(), fused_org_ids.end(), "dyn_quan"), fused_org_ids.end());
        auto mvn_prim_inst = fused_net.get_primitive("mvn");
        ASSERT_NE(mvn_prim_inst, nullptr);
        ASSERT_EQ(mvn_prim_inst->outputs_memory_count(), precomp_reduction ? 3u : 2u);
        ASSERT_NE(mvn_prim_inst->get_impl(), nullptr);
        ASSERT_EQ(mvn_prim_inst->get_impl()->get_kernel_name(), "mvn_gpu_bfyx_opt");

        const auto ref_org_ids = ref_net.get_all_primitive_org_ids();
        ASSERT_NE(std::find(ref_org_ids.begin(), ref_org_ids.end(), "dyn_quan"), ref_org_ids.end());

        struct ShapeStep {
            size_t batch;
            size_t seq;
        };
        for (const auto& step : {ShapeStep{1, 1}, ShapeStep{1, 128}, ShapeStep{2, 154}, ShapeStep{1, 1}}) {
            const ov::PartialShape in_shape{static_cast<int64_t>(step.batch), static_cast<int64_t>(step.seq), static_cast<int64_t>(K)};
            const ov::PartialShape mod_shape{static_cast<int64_t>(step.batch), 1, static_cast<int64_t>(K)};
            auto in_mem = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
            auto scale_mem = engine.allocate_memory({mod_shape, data_types::f16, format::bfyx});
            auto shift_mem = engine.allocate_memory({mod_shape, data_types::f16, format::bfyx});

            std::vector<ov::float16> in_vals(step.batch * step.seq * K);
            for (size_t i = 0; i < in_vals.size(); ++i) {
                in_vals[i] = ov::float16(static_cast<float>(static_cast<int>((i * 13 + step.seq * 7) % 127) - 63) / 32.0f);
            }
            std::vector<ov::float16> scale_vals(step.batch * K);
            std::vector<ov::float16> shift_vals(step.batch * K);
            for (size_t i = 0; i < scale_vals.size(); ++i) {
                scale_vals[i] = ov::float16(0.75f + static_cast<float>((i * 5 + step.batch * 3) % 17) / 32.0f);
                shift_vals[i] = ov::float16(static_cast<float>(static_cast<int>((i * 11 + step.batch) % 19) - 9) / 64.0f);
            }
            set_values(in_mem, in_vals);
            set_values(scale_mem, scale_vals);
            set_values(shift_mem, shift_vals);

            fused_net.set_input_data("input0", in_mem);
            fused_net.set_input_data("scale", scale_mem);
            fused_net.set_input_data("shift", shift_mem);
            auto fused_outputs = fused_net.execute();

            ref_net.set_input_data("input0", in_mem);
            ref_net.set_input_data("scale", scale_mem);
            ref_net.set_input_data("shift", shift_mem);
            auto ref_outputs = ref_net.execute();

            if (step.batch * step.seq == 1) {
                EXPECT_EQ(mvn_prim_inst->get_output_layout(0).data_type, data_types::f16);
            } else {
                EXPECT_EQ(mvn_prim_inst->get_output_layout(0).data_type, data_types::i8);
            }

            auto fused_mem = fused_outputs.at("fc_out").get_memory();
            auto ref_mem = ref_outputs.at("fc_out").get_memory();
            cldnn::mem_lock<float, mem_lock_type::read> f_ptr(fused_mem, get_test_stream());
            cldnn::mem_lock<float, mem_lock_type::read> r_ptr(ref_mem, get_test_stream());
            const size_t expected_elems = step.batch * step.seq * N;
            ASSERT_EQ(fused_outputs.at("fc_out").get_layout().count(), expected_elems);
            ASSERT_EQ(ref_outputs.at("fc_out").get_layout().count(), expected_elems);
            ASSERT_GE(f_ptr.size(), expected_elems);
            ASSERT_GE(r_ptr.size(), expected_elems);
            for (size_t idx = 0; idx < expected_elems; ++idx) {
                const float tol = std::max(0.05f, std::fabs(r_ptr[idx]) * 0.02f);
                ASSERT_NEAR(f_ptr[idx], r_ptr[idx], tol)
                    << "batch=" << step.batch << " seq=" << step.seq << " gs=" << sc.group_size << " precomp=" << precomp_reduction << " idx=" << idx;
            }
        }
    }
}

// Verifies static fused MVN + Eltwise(BF16/F16) + DynamicQuantize(i8, gs=128) fuses into mvn_gpu_bfyx_opt
// while unfused static MVN retains the current-master MVN_CACHE_ITERS path.
TEST(mvn_gpu_test, static_mvn_int8_dq_and_unfused_static_cache_preserved) {
    auto& engine = get_test_engine();
    constexpr size_t B = 2;
    constexpr size_t S = 4;
    constexpr size_t K = 2432;
    constexpr float eps = 1e-6f;
    const ov::Shape in_shape{B, S, K};
    const ov::Shape mod_shape{B, 1, K};

    using QuantizationType = ov::op::internal::DynamicQuantize::QuantizationType;
    using OutputStorageType = ov::op::internal::DynamicQuantize::OutputStorageType;

    for (data_types act_dt : {data_types::f16, data_types::bf16}) {
        auto in_mem = engine.allocate_memory({in_shape, act_dt, format::bfyx});
        auto scale_mem = engine.allocate_memory({mod_shape, act_dt, format::bfyx});
        if (act_dt == data_types::f16) {
            std::vector<ov::float16> iv(B * S * K), sv(B * K);
            for (size_t i = 0; i < iv.size(); ++i) {
                iv[i] = ov::float16(static_cast<float>(static_cast<int>((i * 17 + 5) % 127) - 63) / 16.0f);
            }
            for (size_t i = 0; i < sv.size(); ++i) {
                sv[i] = ov::float16(0.75f + static_cast<float>((i * 7) % 19) / 32.0f);
            }
            set_values(in_mem, iv);
            set_values(scale_mem, sv);
        } else {
            std::vector<ov::bfloat16> iv(B * S * K), sv(B * K);
            for (size_t i = 0; i < iv.size(); ++i) {
                iv[i] = ov::bfloat16(static_cast<float>(static_cast<int>((i * 17 + 5) % 127) - 63) / 16.0f);
            }
            for (size_t i = 0; i < sv.size(); ++i) {
                sv[i] = ov::bfloat16(0.75f + static_cast<float>((i * 7) % 19) / 32.0f);
            }
            set_values(in_mem, iv);
            set_values(scale_mem, sv);
        }

        dynamic_quantize::Attributes dq_config;
        dq_config.quantization_type = QuantizationType::Symmetric;
        dq_config.quantization_dt = data_types::i8;
        dq_config.scale_dt = data_types::f16;
        dq_config.zp_dt = data_types::dynamic;
        dq_config.group_sizes = {1, 1, 128};
        dq_config.scales_zp_output_order = {0, 1, 2};
        dq_config.output_storage_type = OutputStorageType::Planar;

        const ov::Shape dq_scale_shape{B, S, K / 128};
        auto make_topo = [&]() {
            topology topo;
            topo.add(input_layout("input0", in_mem->get_layout()));
            topo.add(data("scale", scale_mem));
            topo.add(mvn("mvn", input_info("input0"), true, eps, true, {2}));
            topo.add(eltwise("mul", {input_info("mvn"), input_info("scale")}, eltwise_mode::prod, act_dt));
            topo.add(dynamic_quantize("dyn_quan", input_info("mul"), dq_config, in_shape.size(), K));
            topo.add(reorder("out_q", input_info("dyn_quan", 0), layout{in_shape, data_types::f32, format::bfyx}));
            topo.add(reorder("out_s", input_info("dyn_quan", 1), layout{dq_scale_shape, data_types::f32, format::bfyx}));
            return topo;
        };

        auto cfg_fused = get_test_default_config(engine);
        cfg_fused.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg_fused.set_property(ov::intel_gpu::optimize_data(true));
        network fused_net(engine, make_topo(), cfg_fused);
        fused_net.set_input_data("input0", in_mem);
        auto fused_out = fused_net.execute();

        auto cfg_ref = get_test_default_config(engine);
        cfg_ref.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        cfg_ref.set_property(ov::intel_gpu::optimize_data(false));
        network ref_net(engine, make_topo(), cfg_ref);
        ref_net.set_input_data("input0", in_mem);
        auto ref_out = ref_net.execute();

        const auto fused_ids = fused_net.get_all_primitive_org_ids();
        ASSERT_EQ(std::find(fused_ids.begin(), fused_ids.end(), "mul"), fused_ids.end());
        ASSERT_EQ(std::find(fused_ids.begin(), fused_ids.end(), "dyn_quan"), fused_ids.end());
        ASSERT_EQ(fused_net.get_primitive("mvn")->outputs_memory_count(), 2u);
        ASSERT_EQ(fused_net.get_primitive("mvn")->get_impl()->get_kernel_name(), "mvn_gpu_bfyx_opt");

        cldnn::mem_lock<float, mem_lock_type::read> fq(fused_out.at("out_q").get_memory(), get_test_stream());
        cldnn::mem_lock<float, mem_lock_type::read> rq(ref_out.at("out_q").get_memory(), get_test_stream());
        cldnn::mem_lock<float, mem_lock_type::read> fs(fused_out.at("out_s").get_memory(), get_test_stream());
        cldnn::mem_lock<float, mem_lock_type::read> rs(ref_out.at("out_s").get_memory(), get_test_stream());
        // For BF16, fused MVN+eltwise+DQ skips the intermediate MVN->BF16 rounding before the multiply;
        // both paths stay within 1 INT8 LSB of FP32, so fused vs unfused can differ by up to 2 LSBs.
        const float q_tol = (act_dt == data_types::bf16) ? 2.0f : 1.0f;
        for (size_t i = 0; i < rq.size(); ++i) {
            ASSERT_NEAR(fq[i], rq[i], q_tol) << "act_dt=" << static_cast<int>(act_dt) << " q idx=" << i;
        }
        for (size_t i = 0; i < rs.size(); ++i) {
            ASSERT_NEAR(fs[i], rs[i], std::max(1e-3f, std::fabs(rs[i]) * 0.02f)) << "act_dt=" << static_cast<int>(act_dt) << " s idx=" << i;
        }
    }

    // Verify unfused static MVN still compiles with MVN_CACHE_ITERS (not MVN_SCALAR_REG_CACHE)
    {
        const ov::Shape unfused_shape{2, 4, 256};
        auto in_mem = engine.allocate_memory({unfused_shape, data_types::f16, format::bfyx});
        std::vector<ov::float16> iv(2 * 4 * 256, ov::float16(0.5f));
        set_values(in_mem, iv);

        topology topo;
        topo.add(input_layout("input0", in_mem->get_layout()));
        topo.add(mvn("mvn", input_info("input0"), true, eps, true, {2}));

        auto cfg = get_test_default_config(engine);
        cfg.set_property(ov::intel_gpu::optimize_data(true));
        network net(engine, topo, cfg);
        net.set_input_data("input0", in_mem);
        net.execute();

        auto mvn_inst = net.get_primitive("mvn");
        ASSERT_NE(mvn_inst, nullptr);
        ASSERT_NE(mvn_inst->get_impl(), nullptr);
        ASSERT_EQ(mvn_inst->get_impl()->get_kernel_name(), "mvn_gpu_bfyx_opt");
    }
}

TEST(mvn_gpu_test, dynamic_negative_axis_matches_positive_axis) {
    tests::random_generator rg(GET_SUITE_NAME);
    auto& engine = get_test_engine();

    constexpr int64_t hidden = 100;  // not a multiple of 64: the kernel has leftover elements

    const layout in_dyn_layout{ov::PartialShape{-1, -1, hidden}, data_types::f16, format::bfyx};
    topology topo;
    topo.add(input_layout("input", in_dyn_layout));
    topo.add(mvn("mvn_neg", input_info("input"), true, 1e-6f, true, {-1}));
    topo.add(mvn("mvn_pos", input_info("input"), true, 1e-6f, true, {2}));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto network = get_network(engine, topo, config, get_test_stream_ptr(), false);

    for (const auto& [batch, seq] : std::vector<std::pair<int64_t, int64_t>>{{2, 7}, {1, 33}}) {
        auto input = engine.allocate_memory({ov::PartialShape{batch, seq, hidden}, data_types::f16, format::bfyx});
        set_values(input, rg.generate_random_1d<ov::float16>(input->count(), -1.0f, 1.0f, 128));
        network->set_input_data("input", input);
        const auto outputs = network->execute();

        cldnn::mem_lock<ov::float16, mem_lock_type::read> neg(outputs.at("mvn_neg").get_memory(), get_test_stream());
        cldnn::mem_lock<ov::float16, mem_lock_type::read> pos(outputs.at("mvn_pos").get_memory(), get_test_stream());
        ASSERT_EQ(neg.size(), static_cast<size_t>(batch * seq * hidden));
        ASSERT_EQ(neg.size(), pos.size());
        for (size_t i = 0; i < neg.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(neg[i]), static_cast<float>(pos[i]), 1e-3f) << "Mismatch at index " << i;
        }
    }
}
