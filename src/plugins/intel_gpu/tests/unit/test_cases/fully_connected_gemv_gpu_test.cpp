// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// The OCL GEMV of FullyConnected with 8-bit compressed weights (ocl_v2/fc_gemv): a dynamic FC runs it for up to
// fc_gemv_max_rows rows of activations and the oneDNN impls for more. Checked against a host reference over the
// supported formats (u8 / i8 weights, per-channel or 64 / 128 groups, zero point tensor / scalar / none, bias, f16 / f32
// output, behind a dynamic quantization) and the impl switching between row counts; the cases the GEMV leaves to the other
// impls.

#include <algorithm>
#include <cmath>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <string>
#include <vector>

#include "intel_gpu/runtime/compilation_context.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "primitive_inst.h"
#include "random_generator.hpp"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

namespace {

// scalar: decompression_zero_point_scalar plus the one-element tensor the plugin also passes on DPAS devices;
// single: only a one-element tensor; fraction: a scalar zero point that is not an integer (f16 one-element tensor)
enum class GemvZp { none, tensor, scalar, single, fraction };

struct GemvCase {
    int64_t N;
    int64_t K;
    int64_t group;  // 0: per-channel
    data_types wei_dt;
    GemvZp zp;
    data_types out_dt;
    bool bias = false;
    bool rank3 = false;                // input [M, 1, K] instead of [M, K]
    bool scales_groups_first = false;  // grouped scale / zero point given as [G, N] instead of [N, G]
    bool dynamic_k = false;            // the network input has a dynamic K too (e.g. an FC behind a reshape)
    bool dyn_quan = false;             // a per-token i8 dynamic quantization in front of the FC, as the plugin inserts
};

std::string zero_point_name(GemvZp zp) {
    switch (zp) {
    case GemvZp::tensor:
        return "zp";
    case GemvZp::scalar:
        return "zpscalar";
    case GemvZp::single:
        return "zpsingle";
    case GemvZp::fraction:
        return "zpfraction";
    default:
        return "sym";
    }
}

std::string gemv_case_name(const ::testing::TestParamInfo<GemvCase>& info) {
    const auto& c = info.param;
    return ov::element::Type(c.wei_dt).get_type_name() + "_N" + std::to_string(c.N) + "_K" + std::to_string(c.K) +
           (c.group == 0 ? "_ch" : "_g" + std::to_string(c.group)) + "_" + zero_point_name(c.zp) + "_" + ov::element::Type(c.out_dt).get_type_name() +
           (c.bias ? "_bias" : "") + (c.rank3 ? "_3d" : "") + (c.scales_groups_first ? "_GN" : "") + (c.dynamic_k ? "_dynK" : "") + (c.dyn_quan ? "_dq" : "");
}

constexpr const char* gemv_impl = "fully_connected_gemv";

// Devices validate_impl accepts: Intel GPUs with DPAS at the architecture level it checks.
bool gemv_device(engine& engine) {
    const auto& info = engine.get_device_info();
    return info.vendor_id == INTEL_VENDOR_ID && info.arch >= gpu_arch::xe2 && info.supports_immad;
}

// Runs the case for each row count in `rows` through one network and returns the impl name per execution.
std::vector<std::string> run_gemv_case(const GemvCase& c, const std::vector<int64_t>& rows, size_t max_rows = 16) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const int64_t N = c.N;
    const int64_t K = c.K;
    const int64_t G = c.group == 0 ? 1 : K / c.group;
    const bool i8 = c.wei_dt == data_types::i8;

    // weights [N, K], scale / zero point [N, G] (or [G, N]), host copies in float
    auto w_mem = engine.allocate_memory({ov::PartialShape{N, K}, c.wei_dt, format::bfyx});
    std::vector<float> w(N * K);
    if (i8) {
        auto v = rg.generate_random_1d<int8_t>(N * K, -128, 127);
        set_values(w_mem, v);
        std::transform(v.begin(), v.end(), w.begin(), [](int8_t x) {
            return static_cast<float>(x);
        });
    } else {
        auto v = rg.generate_random_1d<uint8_t>(N * K, 0, 255);
        set_values(w_mem, v);
        std::transform(v.begin(), v.end(), w.begin(), [](uint8_t x) {
            return static_cast<float>(x);
        });
    }
    const auto param_shape = c.scales_groups_first ? ov::PartialShape{G, N} : ov::PartialShape{N, G};
    auto at = [&](int64_t n, int64_t g) {
        return c.scales_groups_first ? g * N + n : n * G + g;
    };
    auto s_mem = engine.allocate_memory({param_shape, data_types::f16, format::bfyx});
    auto s_vals = rg.generate_random_1d<ov::float16>(N * G, 0.001F, 0.004F, 4096);
    set_values(s_mem, s_vals);
    std::vector<float> zp(N * G, 0.0F);
    memory::ptr z_mem;
    const float zp_scalar = i8 ? 3.0F : 128.0F;
    if (c.zp == GemvZp::tensor) {
        z_mem = engine.allocate_memory({param_shape, c.wei_dt, format::bfyx});
        if (i8) {
            auto v = rg.generate_random_1d<int8_t>(N * G, -20, 20);
            set_values(z_mem, v);
            std::transform(v.begin(), v.end(), zp.begin(), [](int8_t x) {
                return static_cast<float>(x);
            });
        } else {
            auto v = rg.generate_random_1d<uint8_t>(N * G, 100, 156);
            set_values(z_mem, v);
            std::transform(v.begin(), v.end(), zp.begin(), [](uint8_t x) {
                return static_cast<float>(x);
            });
        }
    } else if (c.zp == GemvZp::fraction) {
        std::fill(zp.begin(), zp.end(), zp_scalar + 0.5F);
        z_mem = engine.allocate_memory({ov::PartialShape{1, 1}, data_types::f16, format::bfyx});
        set_values(z_mem, std::vector<ov::float16>{ov::float16(zp_scalar + 0.5F)});
    } else if (c.zp == GemvZp::scalar || c.zp == GemvZp::single) {
        std::fill(zp.begin(), zp.end(), zp_scalar);
        z_mem = engine.allocate_memory({ov::PartialShape{1, 1}, c.wei_dt, format::bfyx});
        if (i8) {
            set_values(z_mem, std::vector<int8_t>{static_cast<int8_t>(zp_scalar)});
        } else {
            set_values(z_mem, std::vector<uint8_t>{static_cast<uint8_t>(zp_scalar)});
        }
    }
    memory::ptr b_mem;
    std::vector<float> bias(N, 0.0F);
    if (c.bias) {
        b_mem = engine.allocate_memory({ov::PartialShape{1, N}, c.out_dt, format::bfyx});
        auto v = rg.generate_random_1d<float>(N, -1.0F, 1.0F, 256);
        if (c.out_dt == data_types::f32) {
            set_values(b_mem, v);
        } else {
            std::vector<ov::float16> h(v.begin(), v.end());
            set_values(b_mem, h);
            std::transform(h.begin(), h.end(), v.begin(), [](ov::float16 x) {
                return static_cast<float>(x);
            });
        }
        bias = v;
    }

    const auto in_k = c.dynamic_k ? ov::Dimension::dynamic() : ov::Dimension(K);
    const auto in_shape = c.rank3 ? ov::PartialShape{-1, 1, in_k} : ov::PartialShape{-1, in_k};
    topology topo(input_layout("input", layout{in_shape, data_types::f16, format::bfyx}), data("weights", w_mem), data("scale", s_mem));
    if (z_mem) {
        topo.add(data("zp", z_mem));
    }
    if (b_mem) {
        topo.add(data("bias", b_mem));
    }
    // a dynamic quantization in front gives the FC the quantized activations and their scales (skipped for few rows)
    if (c.dyn_quan) {
        ov::op::internal::DynamicQuantize::Attributes dq;
        dq.group_sizes = std::vector<uint64_t>(in_shape.size() - 1, 1);
        dq.group_sizes.push_back(static_cast<uint64_t>(K));
        dq.scale_dt = ov::element::f16;
        dq.quantization_dt = ov::element::i8;
        topo.add(dynamic_quantize("dq", input_info("input"), dq, 2));
    }
    auto fc = fully_connected("fc",
                              c.dyn_quan ? input_info("dq", 0) : input_info("input"),
                              "weights",
                              c.bias ? "bias" : "",
                              "scale",
                              z_mem ? "zp" : "",
                              c.dyn_quan ? input_info("dq", 1) : input_info(""),
                              input_info(""),
                              input_info(""),
                              c.out_dt,
                              in_shape.size(),
                              2,
                              true,
                              !c.scales_groups_first,
                              !c.scales_groups_first);
    if (c.zp == GemvZp::scalar || c.zp == GemvZp::fraction) {
        fc.decompression_zero_point_scalar = zp[0];
    }
    topo.add(fc);

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_property(ov::intel_gpu::fc_gemv_max_rows(max_rows));
    config.set_user_property(ov::hint::dynamic_quantization_group_size(0));
    network net(engine, topo, config);
    if (c.dyn_quan) {
        const auto infos = net.get_primitives_info();
        EXPECT_TRUE(std::any_of(infos.begin(), infos.end(), [](const primitive_info& i) {
            return i.type_id == "dynamic_quantize";
        })) << "no dynamic quantization in front of the FC";
    }

    std::vector<std::string> impls;
    for (const auto M : rows) {
        const auto x = rg.generate_random_1d<ov::float16>(M * K, -1.0F, 1.0F, 256);
        auto x_mem = engine.allocate_memory({c.rank3 ? ov::PartialShape{M, 1, K} : ov::PartialShape{M, K}, data_types::f16, format::bfyx});
        set_values(x_mem, x);
        net.set_input_data("input", x_mem);
        auto outputs = net.execute();
        const auto y = get_output_values_to_float(net, outputs.at("fc"), static_cast<size_t>(M * N));
        impls.push_back(net.get_primitive("fc")->get_impl()->get_kernel_name());
        // finish the static impls compiled in the background, which could take over the next executions from the cache
        net.get_program()->get_compilation_context().wait_all();

        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double ref = bias[n];
                for (int64_t k = 0; k < K; ++k) {
                    const int64_t g = k / (K / G);
                    ref += static_cast<double>(static_cast<float>(x[m * K + k])) * static_cast<float>(s_vals[at(n, g)]) * (w[n * K + k] - zp[at(n, g)]);
                }
                const double tol = 0.05 + 0.02 * std::fabs(ref);
                if (std::fabs(y[m * N + n] - ref) > tol) {
                    ADD_FAILURE() << "M=" << M << " m=" << m << " n=" << n << " impl=" << impls.back() << ": " << y[m * N + n] << " vs reference " << ref;
                    return impls;
                }
            }
        }
    }
    return impls;
}

// GEMV for rows <= max_rows on the devices that support it, another impl otherwise.
void expect_impls(const std::vector<int64_t>& rows, const std::vector<std::string>& impls, size_t max_rows) {
    if (!gemv_device(get_test_engine())) {
        return;
    }
    for (size_t i = 0; i < rows.size(); ++i) {
        EXPECT_EQ(impls[i] == gemv_impl, rows[i] <= static_cast<int64_t>(max_rows)) << "M=" << rows[i] << " impl=" << impls[i];
    }
}

class fully_connected_gemv_gpu : public ::testing::TestWithParam<GemvCase> {};

// Every launch class (1, 2, <= 4, <= 8, <= 16 rows) and the oneDNN impl above, then back to the GEMV.
const std::vector<int64_t> all_rows = {1, 2, 3, 4, 5, 8, 9, 16, 17, 33, 1, 7};

TEST_P(fully_connected_gemv_gpu, matches_reference) {
    // [G, N] scales as given are checked on the GEMV row counts only (the other impls are covered elsewhere)
    const auto rows = GetParam().scales_groups_first ? std::vector<int64_t>{1, 2, 3, 6, 16, 1} : all_rows;
    const auto impls = run_gemv_case(GetParam(), rows);
    expect_impls(rows, impls, 16);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         fully_connected_gemv_gpu,
                         ::testing::Values(
                             // per-channel u8 + u8 zero point (the decode FCs of 8-bit LLMs); N of 200 / 72 / 40 below ends in a
                             // partial 16-column tile
                             GemvCase{272, 2048, 0, data_types::u8, GemvZp::tensor, data_types::f16, false, true},
                             GemvCase{256, 2048, 0, data_types::u8, GemvZp::tensor, data_types::f16},
                             GemvCase{160, 4096, 0, data_types::u8, GemvZp::tensor, data_types::f16, false, true},
                             GemvCase{200, 512, 0, data_types::u8, GemvZp::scalar, data_types::f32},
                             GemvCase{48, 256, 0, data_types::i8, GemvZp::none, data_types::f16, true},
                             // K of one segment: a work-group of one sub-group, no reduction across sub-groups
                             GemvCase{80, 64, 0, data_types::i8, GemvZp::tensor, data_types::f16, true},
                             // groups of 128 / 64: [N, G] scales (reordered to [G, N] by the program) or [G, N] as given
                             GemvCase{128, 1024, 128, data_types::u8, GemvZp::tensor, data_types::f16},
                             GemvCase{96, 512, 64, data_types::i8, GemvZp::tensor, data_types::f32, true},
                             GemvCase{64, 1024, 128, data_types::i8, GemvZp::none, data_types::f16, false, false, true},
                             GemvCase{80, 256, 64, data_types::u8, GemvZp::tensor, data_types::f16, false, true, true},
                             GemvCase{40, 256, 128, data_types::u8, GemvZp::scalar, data_types::f16},
                             GemvCase{112, 4096, 64, data_types::i8, GemvZp::tensor, data_types::f16},
                             GemvCase{72, 512, 0, data_types::i8, GemvZp::single, data_types::f16, false, true},
                             GemvCase{144, 4096, 0, data_types::u8, GemvZp::tensor, data_types::f16, false, true, false, true}),
                         gemv_case_name);

TEST(fully_connected_gemv_gpu_options, max_rows_limits_the_gemv) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1, 4, 5, 2};
    const GemvCase c{128, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16};
    expect_impls(rows, run_gemv_case(c, rows, 4), 4);
}

TEST(fully_connected_gemv_gpu_options, zero_max_rows_disables_the_gemv) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1, 3};
    const auto impls = run_gemv_case(GemvCase{128, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16}, rows, 0);
    for (const auto& impl : impls) {
        EXPECT_NE(impl, gemv_impl);
    }
}

// Group sizes other than 64 / 128 are left to the other impls.
TEST(fully_connected_gemv_gpu_selection, group_32_is_not_selected) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1};
    const auto impls = run_gemv_case(GemvCase{64, 256, 32, data_types::u8, GemvZp::tensor, data_types::f16}, rows);
    EXPECT_NE(impls[0], gemv_impl);
}

// The kernels take 1024 + zp off in f16, exact for integer zero points only: others are left to the other impls.
TEST(fully_connected_gemv_gpu_selection, fractional_scalar_zero_point_is_not_selected) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1, 3};
    const auto impls = run_gemv_case(GemvCase{64, 256, 0, data_types::u8, GemvZp::fraction, data_types::f16}, rows);
    for (const auto& impl : impls) {
        EXPECT_NE(impl, gemv_impl);
    }
}

// A weight load covers 32 k: K must be a multiple of 32.
TEST(fully_connected_gemv_gpu_selection, k_not_multiple_of_32_is_not_selected) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1, 3};
    const auto impls = run_gemv_case(GemvCase{64, 80, 0, data_types::u8, GemvZp::tensor, data_types::f16}, rows);
    for (const auto& impl : impls) {
        EXPECT_NE(impl, gemv_impl);
    }
}

// Many decode steps after a prefill: the GEMV keeps serving the small row counts (no static oneDNN impl compiled in the
// background takes over from the cache; run_gemv_case waits for those compilations after every step).
TEST(fully_connected_gemv_gpu_selection, stays_selected_over_decode_steps) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    std::vector<int64_t> rows = {40};
    rows.insert(rows.end(), 12, 1);
    rows.push_back(3);
    rows.insert(rows.end(), 6, 1);
    const auto impls = run_gemv_case(GemvCase{256, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16}, rows);
    expect_impls(rows, impls, 16);
}

// Behind a dynamic quantization (skipped up to dynamic_quantization_threshold rows) the GEMV takes the f16 input up to 16
// rows, oneDNN the rows above.
TEST(fully_connected_gemv_gpu_selection, runs_behind_a_skipped_dynamic_quantization) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1, 3, 17, 2};
    GemvCase c{144, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16};
    c.dyn_quan = true;
    expect_impls(rows, run_gemv_case(c, rows), 16);
}

}  // namespace
