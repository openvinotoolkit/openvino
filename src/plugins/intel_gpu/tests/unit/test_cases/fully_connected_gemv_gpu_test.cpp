// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// The OCL GEMV of FullyConnected with 8 / 4-bit compressed weights (ocl_v2/fc_gemv): a dynamic FC runs it for up to
// fc_gemv_max_rows rows of activations and the oneDNN impls for more. Checked against a host reference over the
// supported formats (u8 / i8 / u4 / i4 weights, per-channel or 32 / 64 / 96 / 128 groups, f16 / f32 scales, zero point
// tensor of several types / scalar / none, bias, f16 / f32 output, 2D / 3D / 4D input, behind a dynamic quantization),
// fused post ops and the impl switching between row counts; the cases the GEMV leaves to the other impls.

#include <algorithm>
#include <cmath>
#include <intel_gpu/primitives/activation.hpp>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/dynamic_quantize.hpp>
#include <intel_gpu/primitives/eltwise.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/quantize.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <sstream>
#include <string>
#include <utility>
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
    data_types scale_dt = data_types::f16;
    // zero point tensor type; dynamic: like 8-bit weights, u8 / i8 for 4-bit ones (what the plugin passes)
    data_types zp_dt = data_types::dynamic;
    bool rank4 = false;     // input [M, 1, 1, K]
    bool dyn_quan = false;  // a per-token i8 dynamic quantization in front of the FC, as the plugin inserts
};

// Primitives after the FC that the program fuses into it:
//   relu / swish / gelu: an activation; add_full: + a residual network input of the output's shape; mul_channel: * [1, N];
//   div_channel: / [1, N]; sub_scalar: - a single value; chain: gelu, * [1, N], + residual; quantize_u8 / quantize_i8: a
//   per-tensor quantize to u8 / i8; quantize_ranges_2d: a quantize to u8 with per-channel [1, N] input ranges (not lined
//   up with a 3D output); to_f32: a reorder to f32
enum class GemvPost {
    none,
    relu,
    swish,
    gelu,
    add_full,
    mul_channel,
    div_channel,
    sub_scalar,
    chain,
    quantize_u8,
    quantize_i8,
    quantize_ranges_2d,
    mul_quantize,
    to_f32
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

std::string case_name(const GemvCase& c) {
    std::string zp_type;
    if (c.zp_dt != data_types::dynamic) {
        zp_type = ov::element::Type(c.zp_dt).get_type_name();
    }
    std::string rank = c.rank3 ? "_3d" : "";
    if (c.rank4) {
        rank = "_4d";
    }
    return ov::element::Type(c.wei_dt).get_type_name() + "_N" + std::to_string(c.N) + "_K" + std::to_string(c.K) +
           (c.group == 0 ? "_ch" : "_g" + std::to_string(c.group)) + "_" + zero_point_name(c.zp) + zp_type + "_" + ov::element::Type(c.out_dt).get_type_name() +
           (c.bias ? "_bias" : "") + rank + (c.scales_groups_first ? "_GN" : "") + (c.dynamic_k ? "_dynK" : "") +
           (c.scale_dt == data_types::f32 ? "_f32scale" : "") + (c.dyn_quan ? "_dq" : "");
}

std::string gemv_case_name(const ::testing::TestParamInfo<GemvCase>& info) {
    return case_name(info.param);
}

bool is_4bit(data_types dt) {
    return ov::element::Type(dt).bitwidth() == 4;
}

// [lo, hi] of the weights of a type, and of the zero points used with them
std::pair<int, int> weight_range(data_types dt) {
    const bool sgn = ov::element::Type(dt).is_signed();
    if (is_4bit(dt)) {
        return sgn ? std::pair{-8, 7} : std::pair{0, 15};
    }
    return sgn ? std::pair{-128, 127} : std::pair{0, 255};
}

std::pair<int, int> zero_point_range(data_types dt) {
    if (is_4bit(dt)) {
        return weight_range(dt);
    }
    return ov::element::Type(dt).is_signed() ? std::pair{-20, 20} : std::pair{100, 156};
}

// The zero point tensor type the plugin passes with the weights (u8 / i8 for 4-bit ones), and the scalar value used.
data_types default_zero_point_type(data_types dt) {
    if (is_4bit(dt)) {
        return ov::element::Type(dt).is_signed() ? data_types::i8 : data_types::u8;
    }
    return dt;
}

float zero_point_scalar(data_types dt) {
    const bool sgn = ov::element::Type(dt).is_signed();
    if (is_4bit(dt)) {
        return sgn ? -1.0F : 8.0F;
    }
    return sgn ? 3.0F : 128.0F;
}

// Two 4-bit values per byte, element 2i in the low nibble.
std::vector<uint8_t> pack_4bit(const std::vector<int>& v) {
    std::vector<uint8_t> out((v.size() + 1) / 2, 0);
    for (size_t i = 0; i < v.size(); ++i) {
        out[i / 2] |= static_cast<uint8_t>((v[i] & 0xF) << ((i % 2) * 4));
    }
    return out;
}

// Integer values in [lo, hi] stored as `dt` in `mem` (packed for 4-bit types); returns them as float.
std::vector<float> set_int_values(tests::random_generator& rg, const memory::ptr& mem, data_types dt, size_t count, int lo, int hi) {
    const auto r = rg.generate_random_1d<int>(count, lo, hi, 1);
    std::vector<float> f(r.begin(), r.end());
    if (is_4bit(dt)) {
        set_values(mem, pack_4bit(r));
    } else if (dt == data_types::i8) {
        set_values(mem, std::vector<int8_t>(r.begin(), r.end()));
    } else if (dt == data_types::u8) {
        set_values(mem, std::vector<uint8_t>(r.begin(), r.end()));
    } else if (dt == data_types::f16) {
        set_values(mem, std::vector<ov::float16>(f.begin(), f.end()));
    } else {
        set_values(mem, f);
    }
    return f;
}

constexpr const char* gemv_impl = "fully_connected_gemv";

// Devices validate_impl accepts: Intel discrete GPUs of Xe2 or later with DPAS, on the OpenCL or Level Zero runtime.
bool gemv_device(engine& engine) {
    const auto& info = engine.get_device_info();
    return info.vendor_id == INTEL_VENDOR_ID && info.dev_type == device_type::discrete_gpu && info.arch >= gpu_arch::xe2 && info.supports_immad &&
           (engine.runtime_type() == runtime_types::ocl || engine.runtime_type() == runtime_types::ze);
}

// Runs the case for each row count in `rows` through one network and returns the impl name per execution; checks the
// outputs against the host reference unless check_values is false.
std::vector<std::string> run_gemv_case(const GemvCase& c,
                                       const std::vector<int64_t>& rows,
                                       size_t max_rows = 16,
                                       GemvPost post = GemvPost::none,
                                       bool check_values = true) {
    auto& engine = get_test_engine();
    tests::random_generator rg(GET_SUITE_NAME);
    const int64_t N = c.N;
    const int64_t K = c.K;
    const int64_t G = c.group == 0 ? 1 : K / c.group;
    const auto [w_lo, w_hi] = weight_range(c.wei_dt);
    const auto [z_lo, z_hi] = zero_point_range(c.wei_dt);
    // [rows, last] with the rank of the case: [rows, last], [rows, 1, last] or [rows, 1, 1, last]
    const auto rows_shape = [&c](ov::Dimension rows_dim, ov::Dimension last) {
        if (c.rank4) {
            return ov::PartialShape{rows_dim, 1, 1, last};
        }
        return c.rank3 ? ov::PartialShape{rows_dim, 1, last} : ov::PartialShape{rows_dim, last};
    };

    // weights [N, K], scale / zero point [N, G] (or [G, N]), host copies in float
    auto w_mem = engine.allocate_memory({ov::PartialShape{N, K}, c.wei_dt, format::bfyx});
    const auto w = set_int_values(rg, w_mem, c.wei_dt, static_cast<size_t>(N * K), w_lo, w_hi);
    const auto param_shape = c.scales_groups_first ? ov::PartialShape{G, N} : ov::PartialShape{N, G};
    auto at = [&](int64_t n, int64_t g) {
        return c.scales_groups_first ? g * N + n : n * G + g;
    };
    auto s_mem = engine.allocate_memory({param_shape, c.scale_dt, format::bfyx});
    std::vector<float> s_vals(N * G);
    {
        const auto v = rg.generate_random_1d<ov::float16>(N * G, 0.001F, 0.004F, 4096);
        std::transform(v.begin(), v.end(), s_vals.begin(), [](ov::float16 x) {
            return static_cast<float>(x);
        });
        if (c.scale_dt == data_types::f32) {
            set_values(s_mem, s_vals);
        } else {
            set_values(s_mem, v);
        }
    }
    const data_types zp_dt = c.zp_dt != data_types::dynamic ? c.zp_dt : default_zero_point_type(c.wei_dt);
    std::vector<float> zp(N * G, 0.0F);
    memory::ptr z_mem;
    const float zp_scalar = zero_point_scalar(c.wei_dt);
    if (c.zp == GemvZp::tensor) {
        z_mem = engine.allocate_memory({param_shape, zp_dt, format::bfyx});
        zp = set_int_values(rg, z_mem, zp_dt, static_cast<size_t>(N * G), z_lo, z_hi);
    } else if (c.zp == GemvZp::fraction) {
        std::fill(zp.begin(), zp.end(), zp_scalar + 0.5F);
        z_mem = engine.allocate_memory({ov::PartialShape{1, 1}, data_types::f16, format::bfyx});
        set_values(z_mem, std::vector<ov::float16>{ov::float16(zp_scalar + 0.5F)});
    } else if (c.zp == GemvZp::scalar || c.zp == GemvZp::single) {
        std::fill(zp.begin(), zp.end(), zp_scalar);
        z_mem = engine.allocate_memory({ov::PartialShape{1, 1}, zp_dt, format::bfyx});
        set_int_values(rg, z_mem, zp_dt, 1, static_cast<int>(zp_scalar), static_cast<int>(zp_scalar));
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
    const auto in_shape = rows_shape(-1, in_k);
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

    // post ops: per-channel factors, the scalar, the residual input, the primitives fused into the FC
    std::vector<float> mulc(N, 1.0F);
    float subs = 0.0F;
    const bool quantized =
        post == GemvPost::mul_quantize || post == GemvPost::quantize_u8 || post == GemvPost::quantize_i8 || post == GemvPost::quantize_ranges_2d;
    const float q_lo = post == GemvPost::quantize_i8 ? -128.0F : 0.0F;  // output range [q_lo, q_lo + 255] of the quantize
    // input range of the quantize per channel; different per channel for quantize_ranges_2d, so that the program keeps the
    // per-channel inputs instead of folding them into per-tensor values
    std::vector<float> in_lo(N, -2.0F);
    std::vector<float> in_hi(N, 2.0F);
    const bool residual = post == GemvPost::add_full || post == GemvPost::chain;
    std::vector<std::string> fused_ids;
    auto add_f = [&](const std::string& id, const ov::PartialShape& shape, std::vector<float> v) {
        auto mem = engine.allocate_memory({shape, c.out_dt, format::bfyx});
        if (c.out_dt == data_types::f32) {
            set_values(mem, v);
        } else {
            set_values(mem, std::vector<ov::float16>(v.begin(), v.end()));
        }
        topo.add(data(id, mem));
    };
    if (residual) {
        topo.add(input_layout("res", layout{rows_shape(-1, N), c.out_dt, format::bfyx}));
    }
    std::string last = "fc";
    auto then = [&](const std::string& id) {
        fused_ids.push_back(id);
        last = id;
    };
    switch (post) {
    case GemvPost::none:
        break;
    case GemvPost::relu:
        topo.add(activation("post", input_info(last), activation_func::relu));
        then("post");
        break;
    case GemvPost::swish:
        topo.add(activation("post", input_info(last), activation_func::swish, {1.0F, 0.0F}));
        then("post");
        break;
    case GemvPost::gelu:
    case GemvPost::chain:
        topo.add(activation("post", input_info(last), activation_func::gelu));
        then("post");
        if (post == GemvPost::gelu) {
            break;
        }
        [[fallthrough]];
    case GemvPost::mul_channel:
    case GemvPost::div_channel: {
        const auto v = rg.generate_random_1d<float>(N, 0.5F, 2.0F, 16);
        mulc = v;
        add_f("mulc", rows_shape(1, N), v);
        const auto mode = post == GemvPost::div_channel ? eltwise_mode::div : eltwise_mode::prod;
        topo.add(eltwise("mul", {input_info(last), input_info("mulc")}, mode));
        then("mul");
        if (post != GemvPost::chain) {
            break;
        }
        [[fallthrough]];
    }
    case GemvPost::add_full:
        topo.add(eltwise("add", {input_info(last), input_info("res")}, eltwise_mode::sum));
        then("add");
        break;
    case GemvPost::sub_scalar:
        subs = 0.75F;
        add_f("subs", rows_shape(1, 1), {subs});
        topo.add(eltwise("sub", {input_info(last), input_info("subs")}, eltwise_mode::sub));
        then("sub");
        break;
    case GemvPost::quantize_u8:
    case GemvPost::quantize_i8:
    case GemvPost::quantize_ranges_2d: {
        if (post == GemvPost::quantize_ranges_2d) {
            for (int64_t n = 0; n < N; ++n) {
                in_lo[n] = -2.0F - 0.25F * static_cast<float>(n % 4);
                in_hi[n] = 2.0F + 0.25F * static_cast<float>(n % 3);
            }
            add_f("in_lo", ov::PartialShape{1, N}, in_lo);
            add_f("in_hi", ov::PartialShape{1, N}, in_hi);
        } else {
            add_f("in_lo", rows_shape(1, 1), {-2.0F});
            add_f("in_hi", rows_shape(1, 1), {2.0F});
        }
        add_f("out_lo", rows_shape(1, 1), {q_lo});
        add_f("out_hi", rows_shape(1, 1), {q_lo + 255.0F});
        const auto q_dt = post == GemvPost::quantize_i8 ? data_types::i8 : data_types::u8;
        topo.add(quantize("q", input_info(last), input_info("in_lo"), input_info("in_hi"), input_info("out_lo"), input_info("out_hi"), 256, q_dt));
        then("q");
        break;
    }
    case GemvPost::mul_quantize: {
        // * [1, N], then a quantize of the input range [0, 4] (a linear scale without shift in the oneDNN post ops)
        const auto v = rg.generate_random_1d<float>(N, 0.5F, 2.0F, 16);
        mulc = v;
        add_f("mulc", rows_shape(1, N), v);
        topo.add(eltwise("mul", {input_info(last), input_info("mulc")}, eltwise_mode::prod));
        then("mul");
        add_f("in_lo", rows_shape(1, 1), {0.0F});
        add_f("in_hi", rows_shape(1, 1), {4.0F});
        add_f("out_lo", rows_shape(1, 1), {0.0F});
        add_f("out_hi", rows_shape(1, 1), {255.0F});
        topo.add(quantize("q", input_info("mul"), input_info("in_lo"), input_info("in_hi"), input_info("out_lo"), input_info("out_hi"), 256, data_types::u8));
        then("q");
        for (int64_t n = 0; n < N; ++n) {
            in_lo[n] = 0.0F;
            in_hi[n] = 4.0F;
        }
        break;
    }
    case GemvPost::to_f32:
        topo.add(reorder("to_f32", input_info(last), format::bfyx, data_types::f32));
        then("to_f32");
        break;
    }
    // an output is not fused: end with a reorder to f32 (removed again, or run on its own after a quantize to u8)
    if (post != GemvPost::none) {
        topo.add(reorder("out", input_info(last), format::bfyx, data_types::f32));
    }
    auto post_ref = [&](double r, int64_t n, double res) {
        switch (post) {
        case GemvPost::relu:
            return std::max(r, 0.0);
        case GemvPost::swish:
            return r / (1.0 + std::exp(-r));
        case GemvPost::gelu:
            return 0.5 * r * (1.0 + std::erf(r / std::sqrt(2.0)));
        case GemvPost::chain:
            return 0.5 * r * (1.0 + std::erf(r / std::sqrt(2.0))) * mulc[n] + res;
        case GemvPost::mul_channel:
            return r * mulc[n];
        case GemvPost::div_channel:
            return r / mulc[n];
        case GemvPost::add_full:
            return r + res;
        case GemvPost::sub_scalar:
            return r - subs;
        case GemvPost::mul_quantize:
            r *= mulc[n];
            [[fallthrough]];
        case GemvPost::quantize_u8:
        case GemvPost::quantize_i8:
        case GemvPost::quantize_ranges_2d: {
            const double lo = in_lo[n];
            const double hi = in_hi[n];
            if (r <= lo) {
                return static_cast<double>(q_lo);
            }
            return q_lo + (r > hi ? 255.0 : std::round((r - lo) / (hi - lo) * 255.0));
        }
        default:
            return r;
        }
    };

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

    // The program fuses the post ops into the FC: none of them runs on its own. The FC may take over the id of the output
    // reorder that follows it.
    std::string fc_id = "fc";
    {
        const auto infos = net.get_primitives_info();
        std::stringstream prims;
        for (const auto& i : infos) {
            prims << " " << i.original_id << "(" << i.type_id << ")";
            if (i.type_id == "fully_connected") {
                fc_id = i.original_id;
            }
        }
        SCOPED_TRACE("primitives:" + prims.str());
        for (const auto& id : fused_ids) {
            EXPECT_TRUE(id == fc_id || std::none_of(infos.begin(),
                                                    infos.end(),
                                                    [&](const primitive_info& i) {
                                                        return i.original_id == id;
                                                    }))
                << id << " is not fused into the FC";
        }
    }

    std::vector<std::string> impls;
    for (const auto M : rows) {
        const auto x = rg.generate_random_1d<ov::float16>(M * K, -1.0F, 1.0F, 256);
        auto x_mem = engine.allocate_memory({rows_shape(M, K), data_types::f16, format::bfyx});
        set_values(x_mem, x);
        net.set_input_data("input", x_mem);
        std::vector<float> res(M * N, 0.0F);
        if (residual) {
            res = rg.generate_random_1d<float>(M * N, -4.0F, 4.0F, 64);
            auto r_mem = engine.allocate_memory({rows_shape(M, N), c.out_dt, format::bfyx});
            if (c.out_dt == data_types::f32) {
                set_values(r_mem, res);
            } else {
                set_values(r_mem, std::vector<ov::float16>(res.begin(), res.end()));
            }
            net.set_input_data("res", r_mem);
        }
        auto outputs = net.execute();
        EXPECT_EQ(outputs.size(), size_t{1});
        const auto y = get_output_values_to_float(net, outputs.begin()->second, static_cast<size_t>(M * N));
        impls.push_back(net.get_primitive(fc_id)->get_impl()->get_kernel_name());
        // finish the static impls compiled in the background, which could take over the next executions from the cache
        net.get_program()->get_compilation_context().wait_all();
        if (!check_values) {
            continue;
        }

        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double ref = bias[n];
                for (int64_t k = 0; k < K; ++k) {
                    const int64_t g = k / (K / G);
                    ref += static_cast<double>(static_cast<float>(x[m * K + k])) * s_vals[at(n, g)] * (w[n * K + k] - zp[at(n, g)]);
                }
                ref = post_ref(ref, n, res[m * N + n]);
                const double tol = quantized ? 1.01 : 0.05 + 0.02 * std::fabs(ref);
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

INSTANTIATE_TEST_SUITE_P(
    smoke,
    fully_connected_gemv_gpu,
    ::testing::Values(
        // per-channel u8 + u8 zero point (the decode FCs of 8-bit LLMs); N of 200 / 72 / 40 below ends in a partial
        // 16-column tile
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
        GemvCase{144, 4096, 0, data_types::u8, GemvZp::tensor, data_types::f16, false, true, false, true},
        GemvCase{96, 1024, 32, data_types::u8, GemvZp::tensor, data_types::f16},
        GemvCase{64, 512, 64, data_types::u8, GemvZp::tensor, data_types::f16, false, false, false, false, data_types::f32},
        GemvCase{96, 1024, 64, data_types::u8, GemvZp::tensor, data_types::f16, false, false, false, false, data_types::f16, data_types::f16},
        // a scalar zero point that is not an integer: read from its one-element tensor
        GemvCase{64, 256, 0, data_types::u8, GemvZp::fraction, data_types::f16},
        // groups of 96: one 32-k step per load, a group over three steps
        GemvCase{64, 384, 96, data_types::u8, GemvZp::tensor, data_types::f16}),
    gemv_case_name);

// 4-bit weights: u4 with the u8 zero point the plugin makes of a u4 one (per-channel / grouped, tensor / scalar), packed
// u4 / i4 and f16 zero points, symmetric i4, groups of 32 / 64 / 128, f16 / f32 scales.
INSTANTIATE_TEST_SUITE_P(
    smoke_4bit,
    fully_connected_gemv_gpu,
    ::testing::Values(GemvCase{192, 4096, 128, data_types::u4, GemvZp::tensor, data_types::f16, false, true},
                      // K of one segment (128 k); groups of 32 shorter than the 128-k load
                      GemvCase{96, 128, 32, data_types::u4, GemvZp::tensor, data_types::f16},
                      GemvCase{272, 2048, 0, data_types::u4, GemvZp::tensor, data_types::f16, true, true},
                      GemvCase{160, 1024, 32, data_types::u4, GemvZp::tensor, data_types::f16},
                      GemvCase{96, 512, 64, data_types::u4, GemvZp::scalar, data_types::f32},
                      GemvCase{80, 1024, 128, data_types::u4, GemvZp::single, data_types::f16, false, false, true},
                      GemvCase{64, 1024, 0, data_types::u4, GemvZp::tensor, data_types::f16, false, false, false, false, data_types::f16, data_types::u4},
                      GemvCase{48, 512, 64, data_types::u4, GemvZp::tensor, data_types::f16, false, false, true, false, data_types::f16, data_types::u4},
                      GemvCase{112, 1024, 32, data_types::u4, GemvZp::tensor, data_types::f32, false, true, false, false, data_types::f16, data_types::f16},
                      GemvCase{128, 2048, 128, data_types::i4, GemvZp::none, data_types::f16, false, true},
                      GemvCase{144, 512, 32, data_types::i4, GemvZp::none, data_types::f16, true, false, true},
                      GemvCase{56, 1024, 0, data_types::i4, GemvZp::scalar, data_types::f16},
                      GemvCase{64, 512, 128, data_types::i4, GemvZp::tensor, data_types::f16, false, false, true, false, data_types::f16, data_types::i4},
                      GemvCase{200, 1024, 64, data_types::u4, GemvZp::tensor, data_types::f16, false, true, false, true, data_types::f32},
                      GemvCase{96, 3584, 128, data_types::u4, GemvZp::tensor, data_types::f16},
                      // K of 96 / 320: 32-k / 64-k loads; groups of 96
                      GemvCase{96, 96, 0, data_types::u4, GemvZp::tensor, data_types::f16},
                      GemvCase{80, 320, 0, data_types::u4, GemvZp::tensor, data_types::f16, true},
                      GemvCase{64, 384, 96, data_types::u4, GemvZp::tensor, data_types::f16},
                      GemvCase{48, 512, 64, data_types::u4, GemvZp::fraction, data_types::f32}),
    gemv_case_name);

// Post ops fused into the FC: run by the GEMV epilogue up to 16 rows, by the oneDNN post ops above.
struct GemvPostCase {
    GemvCase c;
    GemvPost post;
};

std::string post_name(GemvPost post) {
    switch (post) {
    case GemvPost::relu:
        return "relu";
    case GemvPost::swish:
        return "swish";
    case GemvPost::gelu:
        return "gelu";
    case GemvPost::add_full:
        return "add";
    case GemvPost::mul_channel:
        return "mul";
    case GemvPost::div_channel:
        return "div";
    case GemvPost::sub_scalar:
        return "sub";
    case GemvPost::chain:
        return "chain";
    case GemvPost::quantize_u8:
        return "q_u8";
    case GemvPost::quantize_i8:
        return "q_i8";
    case GemvPost::quantize_ranges_2d:
        return "q_ranges2d";
    case GemvPost::mul_quantize:
        return "mul_q";
    case GemvPost::to_f32:
        return "to_f32";
    default:
        return "none";
    }
}

std::string gemv_post_case_name(const ::testing::TestParamInfo<GemvPostCase>& info) {
    return case_name(info.param.c) + "_" + post_name(info.param.post);
}

class fully_connected_gemv_post_ops_gpu : public ::testing::TestWithParam<GemvPostCase> {};

TEST_P(fully_connected_gemv_post_ops_gpu, matches_reference) {
    const std::vector<int64_t> rows = {1, 3, 9, 17, 2};
    const auto impls = run_gemv_case(GetParam().c, rows, 16, GetParam().post);
    expect_impls(rows, impls, 16);
}

INSTANTIATE_TEST_SUITE_P(
    smoke,
    fully_connected_gemv_post_ops_gpu,
    ::testing::Values(GemvPostCase{GemvCase{200, 1024, 0, data_types::u8, GemvZp::tensor, data_types::f16}, GemvPost::relu},
                      GemvPostCase{GemvCase{96, 1024, 128, data_types::u4, GemvZp::tensor, data_types::f16, true, true}, GemvPost::swish},
                      GemvPostCase{GemvCase{80, 512, 64, data_types::i8, GemvZp::none, data_types::f32}, GemvPost::gelu},
                      GemvPostCase{GemvCase{272, 2048, 0, data_types::u8, GemvZp::tensor, data_types::f16, false, true}, GemvPost::add_full},
                      GemvPostCase{GemvCase{128, 1024, 32, data_types::u4, GemvZp::tensor, data_types::f16}, GemvPost::add_full},
                      GemvPostCase{GemvCase{112, 512, 0, data_types::i4, GemvZp::none, data_types::f16, true, true}, GemvPost::mul_channel},
                      GemvPostCase{GemvCase{96, 1024, 64, data_types::u4, GemvZp::tensor, data_types::f16, false, true}, GemvPost::div_channel},
                      GemvPostCase{GemvCase{64, 1024, 128, data_types::u8, GemvZp::scalar, data_types::f16}, GemvPost::sub_scalar},
                      GemvPostCase{GemvCase{160, 2048, 128, data_types::u4, GemvZp::tensor, data_types::f16, true, true}, GemvPost::chain},
                      GemvPostCase{GemvCase{96, 1024, 0, data_types::u8, GemvZp::tensor, data_types::f16}, GemvPost::chain},
                      GemvPostCase{GemvCase{144, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16}, GemvPost::quantize_u8},
                      GemvPostCase{GemvCase{128, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16, true}, GemvPost::quantize_i8},
                      GemvPostCase{GemvCase{96, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16, false, true}, GemvPost::quantize_u8},
                      GemvPostCase{GemvCase{144, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16}, GemvPost::mul_quantize},
                      GemvPostCase{GemvCase{128, 1024, 64, data_types::u4, GemvZp::tensor, data_types::f16, false, true}, GemvPost::to_f32}),
    gemv_post_case_name);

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

// Groups that are not a multiple of 32 are left to the other impls.
TEST(fully_connected_gemv_gpu_selection, group_16_is_not_selected) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1};
    const auto impls = run_gemv_case(GemvCase{64, 256, 16, data_types::u4, GemvZp::tensor, data_types::f16}, rows);
    EXPECT_NE(impls[0], gemv_impl);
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

// A packed 4-bit [N, G] zero point is reordered to [G, N] (fbyx) by the program, which keeps no 4-bit packing: left to the
// other impls (the same zero point given as [G, N] runs the GEMV, see smoke_4bit).
TEST(fully_connected_gemv_gpu_selection, reordered_packed_zero_point_is_not_selected) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1, 3};
    const GemvCase c{64, 512, 64, data_types::u4, GemvZp::tensor, data_types::f16, false, false, false, false, data_types::f16, data_types::u4};
    const auto impls = run_gemv_case(c, rows);
    for (const auto& impl : impls) {
        EXPECT_NE(impl, gemv_impl);
    }
}

// Fused inputs are indexed with the output coordinates: an input whose dims do not line up with the output's is left to the
// other impls. Here per-channel quantize ranges [1, N] next to a [M, 1, N] output, which the program turns into a
// [1, N, 1] scale and shift along the feature axis (per-tensor ranges run the GEMV, see the post ops cases). The values
// are not checked: the primitive-level ranges are ambiguous for this output, and the reference assumes the last axis.
TEST(fully_connected_gemv_gpu_selection, fused_input_not_lined_up_with_the_output_is_not_selected) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1, 3};
    const GemvCase c{96, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16, false, true};
    const auto impls = run_gemv_case(c, rows, 16, GemvPost::quantize_ranges_2d, false);
    for (const auto& impl : impls) {
        EXPECT_NE(impl, gemv_impl);
    }
}

// A 4D output runs the GEMV, but not with fused primitives (their coordinates are computed for 2D / 3D outputs).
TEST(fully_connected_gemv_gpu_selection, fused_ops_of_a_4d_output_are_not_selected) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1, 3};
    GemvCase c{96, 512, 0, data_types::u8, GemvZp::tensor, data_types::f16};
    c.rank4 = true;
    expect_impls(rows, run_gemv_case(c, rows), 16);
    const auto impls = run_gemv_case(c, rows, 16, GemvPost::relu);
    for (const auto& impl : impls) {
        EXPECT_NE(impl, gemv_impl);
    }
}

// For an FC with oneDNN impls, the oneDNN post ops may fold a fused eltwise into an f32 constant in place (here the quantize
// scale into the [1, N] factors): such fusions are left to the other impls (with f16 constants they run the GEMV, see the
// post ops cases). The values are not checked: the oneDNN post ops fold the scale in again on every impl update, so the
// executions after the first one differ, without the GEMV too.
TEST(fully_connected_gemv_gpu_selection, fused_f32_constant_is_not_selected) {
    if (!gemv_device(get_test_engine())) {
        GTEST_SKIP();
    }
    const std::vector<int64_t> rows = {1, 3};
    const GemvCase c{144, 512, 0, data_types::u8, GemvZp::tensor, data_types::f32};
    const auto impls = run_gemv_case(c, rows, 16, GemvPost::mul_quantize, false);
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
