// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"
#include <set>
#include "random_generator.hpp"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/mvn.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/crop.hpp>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/quantize.hpp>
#include <intel_gpu/runtime/debug_configuration.hpp>

#include <iostream>
#include <cmath>
#include <memory>
#include <vector>
#include <sstream>
#include <type_traits>

#include "mvn_inst.h"
#include "program_wrapper.h"
#include "registry/registry.hpp"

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

    // Offsets are integers, so computing each one once and reusing it is exact. The input
    // offset is needed in three passes and the output offset in one; without the tables
    // layout::get_linear_offset was called 4 times per element.
    std::vector<size_t> in_offs(B * C * S);
    std::vector<size_t> out_offs(B * C * S);
    for (size_t b = 0; b < B; ++b)
        for (size_t f = 0; f < C; ++f)
            for (size_t s = 0; s < S; ++s) {
                const size_t x = s % X;
                const size_t y = (s / X) % Y;
                const size_t z = s / (X * Y);
                const size_t idx = (b * C + f) * S + s;
                in_offs[idx] = in_off(b, f, x, y, z);
                out_offs[idx] = out_off(b, f, x, y, z);
            }

    // Two-pass reference (matches the two-pass kernel structure): sums, then variances.
    std::vector<float> group_sum(across ? B : B * C, 0.f);
    for (size_t b = 0; b < B; ++b)
        for (size_t f = 0; f < C; ++f)
            for (size_t s = 0; s < S; ++s) {
                group_sum[group_idx(b, f, s)] += static_cast<float>(in_ptr[in_offs[(b * C + f) * S + s]]);
            }
    const float divisor = static_cast<float>(across ? C * S : S);
    for (auto& g : group_sum)
        g /= divisor;

    std::vector<float> group_var(group_sum.size(), 0.f);
    for (size_t b = 0; b < B; ++b)
        for (size_t f = 0; f < C; ++f)
            for (size_t s = 0; s < S; ++s) {
                const float d = static_cast<float>(in_ptr[in_offs[(b * C + f) * S + s]]) - group_sum[group_idx(b, f, s)];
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
                const size_t gi = group_idx(b, f, s);

                float ref = static_cast<float>(in_ptr[in_offs[(b * C + f) * S + s]]) - group_sum[gi];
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

                const float gpu = static_cast<float>(out_ptr[out_offs[(b * C + f) * S + s]]);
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

// Within-channel MVN with a forced kernel: plain bfyx/bfzyx data is reordered to the tested layout,
// normalized over all spatial axes and reordered back, then compared with a double-precision reference.
struct mvn_5d_forced_params {
    cldnn::data_types dt;
    cldnn::format fmt;
    std::string kernel;
    ov::Shape shape;  // b, f, [z,] y, x
    bool normalize_variance;
    bool eps_inside_sqrt;
    float offset;  // added to all inputs; large values stress single-pass variance stability
    float first_outlier = 0.f;  // if non-zero: first voxel of each channel is this value, all others are 0
    float alternating = 0.f;    // if non-zero: inputs alternate +alternating / -alternating
    float last_outlier = 0.f;   // if non-zero: last voxel of each channel is this value
    float half_step = 0.f;      // if non-zero: no noise, second half of each channel is offset + half_step
    float epsilon = 1e-5f;
    size_t alternating_run = 1;  // the sign of alternating inputs flips every alternating_run voxels
    bool constant_channels = false;  // if true: no noise, every channel is constant
    size_t block_skew = 0;  // if non-zero: offset + half_step on one row of each 8-row block in the first half of every
                            // block_skew blocks and on seven rows in the second half
};

class mvn_5d_forced_kernel_test : public ::testing::TestWithParam<mvn_5d_forced_params> {};

TEST_P(mvn_5d_forced_kernel_test, run) {
    using namespace cldnn;
    const auto p = GetParam();
    auto& engine = get_test_engine();

    const size_t B = p.shape[0], F = p.shape[1], S = ov::shape_size(p.shape) / (B * F);
    const auto plain_fmt = p.shape.size() == 4 ? format::bfyx : format::bfzyx;
    std::vector<int64_t> axes;
    for (size_t i = 2; i < p.shape.size(); ++i)
        axes.push_back(static_cast<int64_t>(i));
    const float eps = p.epsilon;

    std::vector<float> src(B * F * S);
    tests::random_generator rg(GET_SUITE_NAME);
    auto noise = rg.generate_random_1d<float>(src.size(), -2.f, 2.f);
    for (size_t i = 0; i < src.size(); ++i) {
        const size_t f = (i / S) % F;
        src[i] = p.offset + 0.25f * static_cast<float>(f) + (p.constant_channels ? 0.f : noise[i]);
        if (p.first_outlier != 0.f)
            src[i] = (i % S == 0) ? p.first_outlier : 0.f;
        if (p.alternating != 0.f)
            src[i] = ((i / p.alternating_run) % 2 == 0) ? p.alternating : -p.alternating;
        if (p.last_outlier != 0.f && i % S == S - 1)
            src[i] = p.last_outlier;
        if (p.half_step != 0.f)
            src[i] = p.offset + (i % S >= S / 2 ? p.half_step : 0.f);
        if (p.block_skew != 0) {
            const size_t s = i % S;
            const bool high = (s % 8 == 7) != ((s / 8) % p.block_skew >= p.block_skew / 2);
            src[i] = p.offset + (high ? p.half_step : 0.f);
        }
    }

    const layout in_l{ov::PartialShape(p.shape), p.dt, plain_fmt};
    auto input = engine.allocate_memory(in_l);
    if (p.dt == data_types::f16) {
        std::vector<ov::float16> h(src.begin(), src.end());
        set_values(input, h);
        for (size_t i = 0; i < src.size(); ++i)
            src[i] = static_cast<float>(h[i]);
    } else {
        set_values(input, src);
    }

    topology topo;
    topo.add(input_layout("input", in_l));
    topo.add(reorder("to_fmt", input_info("input"), p.fmt, p.dt));
    topo.add(mvn("mvn", input_info("to_fmt"), p.normalize_variance, eps, p.eps_inside_sqrt, axes));
    topo.add(reorder("out", input_info("mvn"), plain_fmt, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"mvn", {p.fmt, p.kernel, impl_types::ocl}}}));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);
    net.set_input_data("input", input);
    ASSERT_EQ(net.get_primitive("mvn")->get_impl()->get_kernel_name().find(p.kernel), 0u);
    if (p.kernel == "mvn_gpu_b_fs_yx_fsv16") {
        // Below max_work_group_size * 16 items the kernel falls back to its unchanged single-kernel path.
        const size_t max_wg = engine.get_device_info().max_work_group_size;
        ASSERT_GE(S, max_wg / 16 * 16 * 16) << "spatial size is below the multi-stage threshold";
        ASSERT_GT(net.get_primitive("mvn")->get_impl()->get_kernels().size(), 1u);
    }

    auto output = net.execute().at("out").get_memory();
    mem_lock<float> out(output, get_test_stream());

    const float tol = p.dt == data_types::f16 ? 2e-2f : 1e-3f;
    for (size_t g = 0; g < B * F; ++g) {
        double mean = 0.0, var = 0.0, max_dev = 0.0;
        for (size_t s = 0; s < S; ++s)
            mean += src[g * S + s];
        mean /= S;
        for (size_t s = 0; s < S; ++s) {
            var += (src[g * S + s] - mean) * (src[g * S + s] - mean);
            max_dev = std::max(max_dev, std::fabs(src[g * S + s] - mean));
        }
        var /= S;
        const double scale = !p.normalize_variance ? 1.0
                             : p.eps_inside_sqrt   ? 1.0 / std::sqrt(var + eps)
                                                   : 1.0 / (std::sqrt(var) + eps);
        // An f32 mean of extreme-spread data is only exact to a few ulps of that spread.
        const double mean_tol = 4.0 * std::numeric_limits<float>::epsilon() * max_dev * scale;
        for (size_t s = 0; s < S; ++s) {
            const double ref = (src[g * S + s] - mean) * scale;
            ASSERT_NEAR(out[g * S + s], ref, tol + tol * std::fabs(ref) + mean_tol) << "group " << g << " s " << s;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(mvn_5d_forced_kernel, mvn_5d_forced_kernel_test,
    ::testing::Values(
        // channels-last kernel, odd spatial sizes and batch > 1
        mvn_5d_forced_params{cldnn::data_types::f16, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 8, 9, 10, 11}, true, true, 0.f},
        mvn_5d_forced_params{cldnn::data_types::f16, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {2, 3, 4, 5, 7}, true, false, 0.f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 32, 6, 5, 4}, false, true, 0.f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 8, 16, 16, 16}, true, true, 1000.f},
        // more than one stats work-group (spatial > 4096), batch > 1
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {2, 8, 32, 32, 20}, true, false, 0.f},
        // first voxel is a large outlier: variance must not collapse
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 128, 128, 64}, true, true, 0.f, 10000.f},
        // outlier whose squared deviations alone are ~1e38: the merged M2 must not overflow
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 64, 32, 32}, true, true, 0.f, 1e19f},
        // sparse 1e20 outlier: any local variance overflows although the channel variance (~1.5e35) is finite
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 64, 32, 32}, true, true, 0.f, 1e20f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {2, 3, 32, 32, 20}, true, true, 0.f, 1e20f},
        // all values +-1e19: variance ~1e38 is finite but M2 = n * variance is not
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 2, 2, 1}, true, true, 0.f, 0.f, 1e19f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {2, 3, 32, 32, 20}, true, true, 0.f, 0.f, 1e19f},
        // opposite extremes: the difference of the means overflows although the mean is 0
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 2}, false, true, 0.f, 0.f, 3e38f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 2}, true, true, 0.f, 0.f, 3e38f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 257}, false, true, 0.f, 3e38f, 0.f, -3e38f},
        // {1e8, 1e8 + 16}: the mean 1e8 + 8 is representable and must not be lost to split rounding (merge and per-item paths)
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 2}, false, true, 1e8f, 0.f, 0.f, 0.f, 16.f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 512}, false, true, 1e8f, 0.f, 0.f, 0.f, 16.f},
        // two samples per work-item, {1e6, 1e6 + 0.125}: biased partial means would double the variance
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 512}, true, true, 1e6f, 0.f, 0.f, 0.f, 0.125f},
        // four samples per work-item and one per work-item: rounded running or merged means would shrink the variance
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 1024}, true, true, 1e6f, 0.f, 0.f, 0.f, 0.125f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 256}, true, true, 1e6f, 0.f, 0.f, 0.f, 0.125f},
        // +-1.5e-19 with epsilon 0: the variance 2.25e-38 is normal, but each contribution divided by the size is not
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 64, 32, 32}, true, true, 0.f, 0.f, 1.5e-19f, 0.f, 0.f, 0.f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {2, 3, 32, 32, 20}, true, true, 0.f, 0.f, 1.5e-19f, 0.f, 0.f, 0.f},
        // runs of eight +-1.5e-19: each subgroup merge contribution is subnormal unless M2 is kept up-scaled
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 256}, true, true, 0.f, 0.f, 1.5e-19f, 0.f, 0.f, 0.f, 8},
        // +-2e38: the variance overflows f32 unless the fallback M2 is scaled down
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 256}, true, true, 0.f, 0.f, 2e38f},
        // 255 x 3e38 and one -3e38: the outlier minus the mean overflows, although its output is ~-15.97
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 256}, true, true, 3e38f, 0.f, 0.f, -3e38f},
        // +-2e19: the variance 4e38 overflows, yet a huge epsilon must still be applied (outputs +-2/3 and ~+-0.756)
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 256}, true, false, 0.f, 0.f, 2e19f, 0.f, 0.f, 1e19f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::bzyxf, "mvn_gpu_bzyxf", {1, 1, 1, 1, 256}, true, true, 0.f, 0.f, 2e19f, 0.f, 0.f, 3e38f},
        // fsv16 single-pass statistics path (spatial size large enough for the multi-stage kernels)
        mvn_5d_forced_params{cldnn::data_types::f16, cldnn::format::b_fs_zyx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 24, 20, 32, 32}, true, true, 0.f},
        mvn_5d_forced_params{cldnn::data_types::f16, cldnn::format::b_fs_zyx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {2, 16, 24, 30, 25}, true, false, 0.f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_zyx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 20, 32, 32}, true, true, 1000.f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_zyx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 20, 32, 32}, false, true, 0.f},
        // first voxel is a large outlier: variance must not collapse
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_zyx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 64, 128, 128}, true, true, 0.f, 10000.f},
        // outlier whose squared deviations alone are ~1e38: the statistics must not overflow
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_zyx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 64, 128, 128}, true, true, 0.f, 1e19f},
        // a single 1e20 outlier: n * variance ~1e40 overflows unless M2 is kept at variance scale
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_zyx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 64, 128, 128}, true, true, 0.f, 1e20f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 0.f, 1e20f},
        // a single 1e38 outlier: seven -1e38 deviations overflow an 8-row block sum and the variance overflows f32
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 0.f, 1e38f},
        // all values +-1e19: variance ~1e38 is finite but an unscaled 8-row block M2 is not
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 0.f, 0.f, 1e19f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_zyx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 20, 32, 32}, true, true, 0.f, 0.f, 1e19f},
        // all values +-2e38: differences of opposite extremes overflow f32 unless the statistics are scaled
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 0.f, 0.f, 2e38f},
        // 20479 x 3e38 and one -3e38 per channel: the outlier minus the mean overflows, although its output is ~-143.1
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 3e38f, 0.f, 0.f, -3e38f},
        // +-2e19: the variance 4e38 overflows, yet a huge epsilon must still be applied (outputs +-2/3 and ~+-0.756)
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, false, 0.f, 0.f, 2e19f, 0.f, 0.f, 1e19f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 0.f, 0.f, 2e19f, 0.f, 0.f, 3e38f},
        // 4D fsv16 single-pass statistics path
        mvn_5d_forced_params{cldnn::data_types::f16, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 24, 144, 144}, true, true, 0.f},
        mvn_5d_forced_params{cldnn::data_types::f16, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {2, 16, 150, 141}, true, false, 0.f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 1000.f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 1024, 1024}, true, true, 0.f, 1024.f},
        // constant channels with a large offset: the mean must be exact so the output is 0, not noise * 1/sqrt(eps)
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 1000.1f, 0.f, 0.f, 0.f, 0.f, 1e-5f, 1, true},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_zyx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 20, 32, 32}, true, true, 1000.1f, 0.f, 0.f, 0.f, 0.f, 1e-5f, 1, true},
        // +-1.5e-19 with epsilon 0: the variance 2.25e-38 is normal, but each contribution divided by the size is not
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 0.f, 0.f, 1.5e-19f, 0.f, 0.f, 0.f},
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 1024, 1024}, true, true, 0.f, 0.f, 1.5e-19f, 0.f, 0.f, 0.f},
        // runs of eight +-1.5e-19: only block merges contribute to M2, each must stay normal
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 0.f, 0.f, 1.5e-19f, 0.f, 0.f, 0.f, 8},
        // 1e6 with one or seven +0.125 rows per block in groups 0-19 / 20-39 (40 groups): partial means relative to
        // their shifts must not be rounded to the ulp of 1e6
        mvn_5d_forced_params{cldnn::data_types::f32, cldnn::format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", {1, 16, 160, 128}, true, true, 1e6f, 0.f, 0.f, 0.f, 0.125f, 1e-5f, 1, false, 640}));

// f16 and f32 channels-last MVNs in one network are compiled into one program; each must keep its own statistics helpers.
TEST(mvn_gpu_test, bzyxf_mixed_precision_in_one_program) {
    using namespace cldnn;
    auto& engine = get_test_engine();
    const layout in_l{ov::PartialShape{1, 1, 2, 2, 1}, data_types::f32, format::bfzyx};
    const float expected = 1.f / std::sqrt(1.f + 1e-5f);

    for (bool f16_first : {true, false}) {
        auto input = engine.allocate_memory(in_l);
        set_values<float>(input, {1.f, -1.f, 1.f, -1.f});

        topology topo;
        topo.add(input_layout("input", in_l));
        auto add_branch = [&](const std::string& name, data_types dt) {
            topo.add(reorder(name + "_in", input_info("input"), format::bzyxf, dt));
            topo.add(mvn(name, input_info(name + "_in"), true, 1e-5f, true, {2, 3, 4}));
            topo.add(reorder(name + "_out", input_info(name), format::bfzyx, data_types::f32));
        };
        add_branch(f16_first ? "mvn_f16" : "mvn_f32", f16_first ? data_types::f16 : data_types::f32);
        add_branch(f16_first ? "mvn_f32" : "mvn_f16", f16_first ? data_types::f32 : data_types::f16);

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"mvn_f16", {format::bzyxf, "mvn_gpu_bzyxf", impl_types::ocl}},
            {"mvn_f32", {format::bzyxf, "mvn_gpu_bzyxf", impl_types::ocl}}}));
        config.set_property(ov::intel_gpu::optimize_data(true));
        network net(engine, topo, config);
        net.set_input_data("input", input);
        auto outputs = net.execute();

        for (const auto* name : {"mvn_f16_out", "mvn_f32_out"}) {
            mem_lock<float> out(outputs.at(name).get_memory(), get_test_stream());
            for (size_t i = 0; i < 4; ++i)
                ASSERT_NEAR(out[i], (i % 2 == 0 ? expected : -expected), 1e-2f)
                    << name << " f16_first=" << f16_first << " i=" << i;
        }
    }
}

// {-3e-23, 3e-23}: the variance 9e-46 is subnormal, so it must stay scaled up for the outputs to be +-1 without denormals.
TEST(mvn_gpu_test, bzyxf_raw_m2_underflow_stays_finite) {
    using namespace cldnn;
    auto& engine = get_test_engine();
    const layout in_l{ov::PartialShape{1, 1, 1, 1, 2}, data_types::f32, format::bfzyx};
    auto input = engine.allocate_memory(in_l);
    set_values<float>(input, {-3e-23f, 3e-23f});

    topology topo;
    topo.add(input_layout("input", in_l));
    topo.add(reorder("to_fmt", input_info("input"), format::bzyxf, data_types::f32));
    topo.add(mvn("mvn", input_info("to_fmt"), true, 0.f, true, {2, 3, 4}));
    topo.add(reorder("out", input_info("mvn"), format::bfzyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"mvn", {format::bzyxf, "mvn_gpu_bzyxf", impl_types::ocl}}}));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);
    net.set_input_data("input", input);

    mem_lock<float> out(net.execute().at("out").get_memory(), get_test_stream());
    for (size_t i = 0; i < 2; ++i)
        ASSERT_NEAR(out[i], i == 1 ? 1.f : -1.f, 1e-3f) << "i=" << i;
}

// With the 512-group cap each of the 131072 work-items (LWS 256) sees one outlier and then 127 zeros, so an
// uncompensated running mean drifts by several ulps of the outlier per work-item, the same for all of them.
TEST(mvn_gpu_test, bzyxf_capped_groups_keep_means_unbiased) {
    using namespace cldnn;
    auto& engine = get_test_engine();
    const ov::Shape shape = {1, 1, 128, 256, 512};
    const size_t S = ov::shape_size(shape), outliers = 131072;
    const float a = 2848.6162109375f;
    const layout in_l{ov::PartialShape(shape), data_types::f32, format::bfzyx};
    std::vector<float> src(S, 0.f);
    std::fill(src.begin(), src.begin() + outliers, a);
    auto input = engine.allocate_memory(in_l);
    set_values(input, src);

    topology topo;
    topo.add(input_layout("input", in_l));
    topo.add(reorder("to_fmt", input_info("input"), format::bzyxf, data_types::f32));
    topo.add(mvn("mvn", input_info("to_fmt"), true, 0.f, true, {2, 3, 4}));
    topo.add(reorder("out", input_info("mvn"), format::bfzyx, data_types::f32));

    ExecutionConfig config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::force_implementations(
        ov::intel_gpu::ImplForcingMap{{"mvn", {format::bzyxf, "mvn_gpu_bzyxf", impl_types::ocl}}}));
    config.set_property(ov::intel_gpu::optimize_data(true));
    network net(engine, topo, config);
    net.set_input_data("input", input);

    mem_lock<float> out(net.execute().at("out").get_memory(), get_test_stream());
    const double p = static_cast<double>(outliers) / S;
    const double inv_std = 1.0 / (a * std::sqrt(p * (1.0 - p)));
    const double hi = a * (1.0 - p) * inv_std, lo = -a * p * inv_std;
    // An uncompensated mean is off by ~6.5e-6 of the std here.
    for (size_t i = 0; i < S; ++i) {
        const double ref = i < outliers ? hi : lo;
        ASSERT_NEAR(out[i], ref, 1e-6 * std::max(1.0, std::fabs(ref))) << "i=" << i;
    }
}

// Fused activation, per-channel and spatially broadcast eltwise operands on the forced channels-last MVN must match a host reference.
TEST(mvn_gpu_test, bzyxf_fused_ops_match_reference) {
    using namespace cldnn;
    auto& engine = get_test_engine();
    const ov::Shape shape = {2, 8, 4, 5, 6};
    const size_t F = shape[1], S = shape[2] * shape[3] * shape[4];
    const ov::Shape channel_shape = {1, F, 1, 1, 1};
    const ov::Shape spatial_shape = {1, 1, shape[2], shape[3], shape[4]};
    const float eps = 1e-5f, slope = 0.1f;

    tests::random_generator rg(GET_SUITE_NAME);
    const auto src0 = rg.generate_random_1d<float>(ov::shape_size(shape), -2.f, 2.f);
    const auto scale0 = rg.generate_random_1d<float>(F, 0.5f, 2.f);
    const auto shift0 = rg.generate_random_1d<float>(S, -1.f, 1.f);

    for (auto dt : {data_types::f16, data_types::f32}) {
        auto make_mem = [&](const ov::Shape& s, std::vector<float> vals, std::vector<float>& used) {
            auto mem = engine.allocate_memory({ov::PartialShape(s), dt, format::bfzyx});
            if (dt == data_types::f16) {
                std::vector<ov::float16> h(vals.begin(), vals.end());
                set_values(mem, h);
                vals.assign(h.begin(), h.end());
            } else {
                set_values(mem, vals);
            }
            used = std::move(vals);
            return mem;
        };
        std::vector<float> src, scale, shift;
        auto input = make_mem(shape, src0, src);
        auto scale_mem = make_mem(channel_shape, scale0, scale);
        auto shift_mem = make_mem(spatial_shape, shift0, shift);

        topology topo;
        topo.add(input_layout("input", input->get_layout()));
        topo.add(data("scale", scale_mem));
        topo.add(data("shift", shift_mem));
        topo.add(reorder("to_fmt", input_info("input"), format::bzyxf, dt));
        topo.add(mvn("mvn", input_info("to_fmt"), true, eps, true, {2, 3, 4}));
        topo.add(activation("act", input_info("mvn"), activation_func::relu_negative_slope, {slope, 0.f}));
        topo.add(eltwise("mul", {input_info("act"), input_info("scale")}, eltwise_mode::prod, dt));
        topo.add(eltwise("add", {input_info("mul"), input_info("shift")}, eltwise_mode::sum, dt));
        topo.add(reorder("out", input_info("add"), format::bfzyx, data_types::f32));

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::force_implementations(
            ov::intel_gpu::ImplForcingMap{{"mvn", {format::bzyxf, "mvn_gpu_bzyxf", impl_types::ocl}}}));
        config.set_property(ov::intel_gpu::optimize_data(true));
        network net(engine, topo, config);
        net.set_input_data("input", input);
        ASSERT_EQ(net.get_primitive("mvn")->get_impl()->get_kernel_name().find("mvn_gpu_bzyxf"), 0u) << "dt=" << dt;

        const auto infos = net.get_primitives_info();
        const auto mvn_info = std::find_if(infos.begin(), infos.end(), [](const primitive_info& info) {
            return info.original_id == "mvn";
        });
        ASSERT_NE(mvn_info, infos.end());
        for (const auto* id : {"act", "mul", "add"})
            ASSERT_NE(std::find(mvn_info->c_fused_ids.begin(), mvn_info->c_fused_ids.end(), id), mvn_info->c_fused_ids.end())
                << id << " dt=" << dt;

        mem_lock<float> out(net.execute().at("out").get_memory(), get_test_stream());
        const float tol = dt == data_types::f16 ? 2e-2f : 1e-4f;
        for (size_t g = 0; g < shape[0] * F; ++g) {
            double mean = 0.0, var = 0.0;
            for (size_t s = 0; s < S; ++s)
                mean += src[g * S + s];
            mean /= S;
            for (size_t s = 0; s < S; ++s)
                var += (src[g * S + s] - mean) * (src[g * S + s] - mean);
            var /= S;
            for (size_t s = 0; s < S; ++s) {
                double v = (src[g * S + s] - mean) / std::sqrt(var + eps);
                v = (v < 0.0 ? v * slope : v) * scale[g % F] + shift[s];
                ASSERT_NEAR(out[g * S + s], v, tol + tol * std::fabs(v)) << "dt=" << dt << " group " << g << " s " << s;
            }
        }
    }
}

// Like bzyxf_mixed_precision_in_one_program for the fsv16 single-pass statistics: constant f32 channels must stay exact next to an f16 MVN.
TEST(mvn_gpu_test, fsv16_stats_mixed_precision_in_one_program) {
    using namespace cldnn;
    auto& engine = get_test_engine();
    const layout in_l{ov::PartialShape{1, 16, 160, 128}, data_types::f32, format::bfyx};

    for (bool f16_first : {true, false}) {
        auto input = engine.allocate_memory(in_l);
        set_values(input, std::vector<float>(in_l.count(), 1000.1f));

        topology topo;
        topo.add(input_layout("input", in_l));
        auto add_branch = [&](const std::string& name, data_types dt) {
            topo.add(reorder(name + "_in", input_info("input"), format::b_fs_yx_fsv16, dt));
            topo.add(mvn(name, input_info(name + "_in"), true, 1e-5f, true, {2, 3}));
            topo.add(reorder(name + "_out", input_info(name), format::bfyx, data_types::f32));
        };
        add_branch(f16_first ? "mvn_f16" : "mvn_f32", f16_first ? data_types::f16 : data_types::f32);
        add_branch(f16_first ? "mvn_f32" : "mvn_f16", f16_first ? data_types::f32 : data_types::f16);

        ExecutionConfig config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
            {"mvn_f16", {format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", impl_types::ocl}},
            {"mvn_f32", {format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", impl_types::ocl}}}));
        config.set_property(ov::intel_gpu::optimize_data(true));
        network net(engine, topo, config);
        net.set_input_data("input", input);
        auto outputs = net.execute();

        for (const auto* name : {"mvn_f16_out", "mvn_f32_out"}) {
            // only f32 guarantees an exact mean; f16 may be off by an ulp of the offset
            const float tol = name == std::string("mvn_f32_out") ? 1e-3f : 5e-2f;
            mem_lock<float> out(outputs.at(name).get_memory(), get_test_stream());
            for (size_t i = 0; i < out.size(); ++i)
                ASSERT_NEAR(out[i], 0.f, tol) << name << " f16_first=" << f16_first << " i=" << i;
        }
    }
}

// Fused eltwise and quantize ops on the three-kernel fsv16 statistics path must match unfused execution, including
// the integer output branch of the final kernel, an odd spatial size and a partial feature block.
TEST(mvn_gpu_test, fsv16_stats_fused_ops_match_unfused) {
    using namespace cldnn;
    auto& engine = get_test_engine();
    const ov::Shape shape = {1, 24, 151, 143};
    const ov::Shape channel_shape = {1, shape[1], 1, 1};
    const size_t max_wg = engine.get_device_info().max_work_group_size;
    ASSERT_GE(shape[2] * shape[3], max_wg / 16 * 16 * 16) << "spatial size is below the multi-stage threshold";

    tests::random_generator rg(GET_SUITE_NAME);
    const auto src = rg.generate_random_1d<float>(ov::shape_size(shape), -2.f, 2.f);
    const auto scale = rg.generate_random_1d<float>(shape[1], 0.5f, 2.f);
    const auto shift = rg.generate_random_1d<float>(shape[1], -1.f, 1.f);

    auto make_mem = [&](const ov::Shape& s, const std::vector<float>& vals) {
        auto mem = engine.allocate_memory({ov::PartialShape(s), data_types::f32, format::bfyx});
        set_values(mem, vals);
        return mem;
    };

    for (auto dt : {data_types::f16, data_types::f32}) {
        for (auto quant_dt : {data_types::f32, data_types::i8, data_types::u8}) {
            const bool quant = quant_dt != data_types::f32;
            auto run = [&](bool fuse) {
                auto input = make_mem(shape, src);
                topology topo;
                topo.add(input_layout("input", input->get_layout()));
                topo.add(data("scale", make_mem(channel_shape, scale)));
                topo.add(data("shift", make_mem(channel_shape, shift)));
                topo.add(reorder("to_fmt", input_info("input"), format::b_fs_yx_fsv16, dt));
                topo.add(mvn("mvn", input_info("to_fmt"), true, 1e-5f, true, {2, 3}));
                topo.add(eltwise("mul", {input_info("mvn"), input_info("scale")}, eltwise_mode::prod, dt));
                topo.add(eltwise("add", {input_info("mul"), input_info("shift")}, eltwise_mode::sum, dt));
                std::vector<std::string> fused = {"mul", "add"};
                if (quant) {
                    const bool is_i8 = quant_dt == data_types::i8;
                    topo.add(data("in_lo", make_mem({1, 1, 1, 1}, {-3.f})));
                    topo.add(data("in_hi", make_mem({1, 1, 1, 1}, {3.f})));
                    topo.add(data("out_lo", make_mem({1, 1, 1, 1}, {is_i8 ? -128.f : 0.f})));
                    topo.add(data("out_hi", make_mem({1, 1, 1, 1}, {is_i8 ? 127.f : 255.f})));
                    topo.add(quantize("quant", input_info("add"), input_info("in_lo"), input_info("in_hi"),
                                      input_info("out_lo"), input_info("out_hi"), 256, quant_dt));
                    fused.push_back("quant");
                }
                topo.add(reorder("out", input_info(fused.back()), format::bfyx, data_types::f32));

                ExecutionConfig config = get_test_default_config(engine);
                config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
                    {"mvn", {format::b_fs_yx_fsv16, "mvn_gpu_b_fs_yx_fsv16", impl_types::ocl}}}));
                config.set_property(ov::intel_gpu::optimize_data(true));
                // Network outputs cannot be fused into the MVN.
                if (!fuse)
                    config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"mvn", "mul", "add", "out"}));
                network net(engine, topo, config);
                net.set_input_data("input", input);

                const auto impl = net.get_primitive("mvn")->get_impl();
                EXPECT_EQ(impl->get_kernel_name().find("mvn_gpu_b_fs_yx_fsv16"), 0u);
                // stats, finalize and the final normalization kernel
                EXPECT_EQ(impl->get_kernels().size(), 3u);
                const auto infos = net.get_primitives_info();
                const auto mvn_info = std::find_if(infos.begin(), infos.end(), [](const primitive_info& info) {
                    return info.original_id == "mvn";
                });
                EXPECT_NE(mvn_info, infos.end());
                if (mvn_info != infos.end()) {
                    for (const auto& id : fused) {
                        const bool found = std::find(mvn_info->c_fused_ids.begin(), mvn_info->c_fused_ids.end(), id) !=
                                           mvn_info->c_fused_ids.end();
                        EXPECT_EQ(found, fuse) << id;
                    }
                }

                mem_lock<float> out(net.execute().at("out").get_memory(), get_test_stream());
                return std::vector<float>(out.begin(), out.end());
            };

            const auto fused_out = run(true);
            const auto unfused_out = run(false);
            ASSERT_FALSE(::testing::Test::HasFailure()) << "dt=" << dt << " quant_dt=" << quant_dt;
            ASSERT_EQ(fused_out.size(), unfused_out.size());
            // A quantized value may land one level apart when the unfused path rounds to f16 first.
            const float tol = quant ? 1.f : dt == data_types::f16 ? 2e-2f : 1e-4f;
            for (size_t i = 0; i < fused_out.size(); ++i)
                ASSERT_NEAR(fused_out[i], unfused_out[i], tol + (quant ? 0.f : tol * std::fabs(unfused_out[i])))
                    << "dt=" << dt << " quant_dt=" << quant_dt << " i=" << i;
        }
    }
}

// An fsv16 input with an fsv32 output must take the per-spatial final path on both the small and the statistics paths.
TEST(mvn_gpu_test, fsv16_input_fsv32_output) {
    using namespace cldnn;
    auto& engine = get_test_engine();
    for (const ov::Shape& shape : {ov::Shape{1, 40, 7, 9}, ov::Shape{1, 40, 160, 128}}) {
        for (auto dt : {data_types::f16, data_types::f32}) {
            const layout in_l{ov::PartialShape(shape), data_types::f32, format::bfyx};
            tests::random_generator rg(GET_SUITE_NAME);
            const auto src = rg.generate_random_1d<float>(ov::shape_size(shape), -2.f, 2.f);
            auto input = engine.allocate_memory(in_l);
            set_values(input, src);

            topology topo;
            topo.add(input_layout("input", in_l));
            topo.add(reorder("to_fmt", input_info("input"), format::b_fs_yx_fsv16, dt));
            topo.add(mvn("mvn", input_info("to_fmt"), true, 1e-5f, true, {2, 3}));
            topo.add(reorder("out", input_info("mvn"), format::bfyx, data_types::f32));

            ExecutionConfig config = get_test_default_config(engine);
            config.set_property(ov::intel_gpu::force_implementations(ov::intel_gpu::ImplForcingMap{
                {"mvn", {format::b_fs_yx_fsv32, "mvn_gpu_b_fs_yx_fsv16", impl_types::ocl}}}));
            config.set_property(ov::intel_gpu::optimize_data(true));
            // Keeps the fsv16 reorder from being retargeted to the MVN's fsv32 format.
            config.set_property(ov::intel_gpu::custom_outputs(std::vector<std::string>{"to_fmt", "out"}));
            network net(engine, topo, config);
            net.set_input_data("input", input);

            const auto mvn_inst = net.get_primitive("mvn");
            ASSERT_EQ(mvn_inst->get_impl()->get_kernel_name().find("mvn_gpu_b_fs_yx_fsv16"), 0u);
            ASSERT_EQ(mvn_inst->get_input_layout(0).format, format::b_fs_yx_fsv16);
            ASSERT_EQ(mvn_inst->get_output_layout().format, format::b_fs_yx_fsv32);

            mem_lock<float> out(net.execute().at("out").get_memory(), get_test_stream());
            const size_t F = shape[1], S = shape[2] * shape[3];
            const float tol = dt == data_types::f16 ? 2e-2f : 1e-4f;
            for (size_t f = 0; f < F; ++f) {
                double mean = 0, var = 0;
                for (size_t s = 0; s < S; ++s)
                    mean += src[f * S + s];
                mean /= S;
                for (size_t s = 0; s < S; ++s)
                    var += (src[f * S + s] - mean) * (src[f * S + s] - mean);
                const double inv = 1.0 / std::sqrt(var / S + 1e-5);
                for (size_t s = 0; s < S; ++s) {
                    const float ref = static_cast<float>((src[f * S + s] - mean) * inv);
                    ASSERT_NEAR(out[f * S + s], ref, tol + tol * std::fabs(ref)) << "dt=" << dt << " S=" << S << " f=" << f << " s=" << s;
                }
            }
        }
    }
}

// bzyxf MVN is only accepted when mvn_gpu_bzyxf can run it; otherwise a reorder to planar must be inserted.
TEST(mvn_gpu_test, bzyxf_validate_mirrors_kernel_limits) {
    using namespace cldnn;
    auto& engine = get_test_engine();
    const auto& impl = ov::intel_gpu::Registry<mvn>::get_implementations().front();
    ASSERT_EQ(impl->get_shape_type(), shape_types::static_shape);

    auto validate = [&](int64_t features, const padding& pad, int64_t batch = 1,
                        std::vector<int64_t> axes = {2, 3, 4}) {
        program prog(engine);
        auto& in_node = prog.get_or_create(std::make_shared<input_layout>(
            "input", layout{ov::PartialShape{batch, features, 4, 4, 4}, data_types::f16, format::bzyxf, pad}));
        auto& mvn_node = prog.get_or_create(
            std::make_shared<mvn>("mvn", input_info("input"), true, 1e-5f, false, axes));
        program_wrapper::add_connection(prog, in_node, mvn_node);
        mvn_node.recalc_output_layout();
        return impl->validate(mvn_node);
    };

    EXPECT_TRUE(validate(32, padding()));
    EXPECT_FALSE(validate(33, padding()));
    EXPECT_FALSE(validate(8, padding({0, 0, 1, 1, 1}, {0, 0, 1, 1, 1})));
    // The kernel never reduces across batches.
    EXPECT_FALSE(validate(8, padding(), 2, {0, 2, 3, 4}));
    EXPECT_FALSE(validate(8, padding(), 2, {-5, 2, 3, 4}));
    EXPECT_TRUE(validate(8, padding(), 1, {0, 2, 3, 4}));
    EXPECT_TRUE(validate(8, padding(), 2));
}
