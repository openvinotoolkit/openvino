// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Conformance tests for the CM u2 weight-only-quantized fully connected implementation
// (impls/cm/fully_connected_woq_u2.cpp, kernel impls/cm/woq_u2_gemm_dual.cm). The kernel takes u8
// per-group zero points, so every case uses those (other zero-point kinds are rejected by validate_impl
// and fall back to the OCL reference); the output is f16 (OUT_F16, what an f16 model uses) or f32.
//
// Every conformance case runs in both of the kernel's weight layouts and both output types (f16 / f32):
//   nmajor : weights [N, K/4], scales / zero points [N, K/64] -- what a compressed FC provides;
//   gmajor : weights [K/64, N, 16 B], scales / zero points [K/64, N] -- the kernel's group-major path,
//            selected through woq_u2_weight_layout_for_tests() with the buffers filled group-major.
// Each case forces the CM implementation, checks that it was actually selected, and compares its output
// with a host reference that uses the kernel's arithmetic (see host_reference(); for f16 output also its
// final rounding to fp16), see compare_values() for the pass criteria.
//
//   smoke_*        : small / edge shapes (M tails, partial column tiles, odd group counts, 3D input,
//                    dynamic M, two u2 layers in one program)
//   perf_shapes_*  : the u2 oneDNN benchdnn matmul cases (bd<n>, numbered as in the benchdnn list), with
//                    their exact input rank, shapes, output type and
//                    post-op (bd2 / bd5: add f32 [M, N]; bd8 / bd11: add f32 per column; bd4: swish x mul f16
//                    [M, N]; bd10: swish x mul f16 per column), in both weight layouts. On M = 512 the
//                    reference computes 8 rows per 256-row tile (all N, all K). Not part of the smoke run;
//                    select them with --gtest_filter=perf_shapes*fully_connected_cm_woq_u2*
//
// Post-ops (Epi): FC bias [N]; a fused eltwise sum with an operand; a fused swish (beta 1) + eltwise prod
// (SwiGLU). The operand has the output's shape and dtype; a per-column operand / bias ([.., 1, N], epi_row)
// only with M = 1, where it is that shape (the kernels do not broadcast). A trailing reorder keeps the post-op from being the network output, so
// prepare_primitive_fusing fuses it into the FC; every post-op case checks it ran inside the CM kernel.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>

#include "common_test_utils/graph_comparator.hpp"
#include "common_utils/device_queries.hpp"
#include "fully_connected_inst.h"
#include "impls/cm/fully_connected_woq_u2.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/op/fully_connected.hpp"
#include "intel_gpu/op/fully_connected_compressed.hpp"
#include "intel_gpu/op/placeholder.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/transformations_pipeline.hpp"
#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/data.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/primitives/input_layout.hpp"
#include "intel_gpu/primitives/quantize.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "intel_gpu/runtime/compilation_context.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/manager.hpp"
#include "pass_manager.h"
#include "plugin/transformations/convert_fc_to_compressed.hpp"
#include "plugin/transformations/fuse_hadamard_fc.hpp"
#include "program_wrapper.h"
#include "random_generator.hpp"
#include "reorder_inst.h"
#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;
using ov::intel_gpu::cm::woq_u2_nk_enabled_for_tests;
using ov::intel_gpu::cm::woq_u2_weight_layout_for_tests;
using ov::intel_gpu::cm::WoqU2WeightLayout;

namespace {

// Enables the NK test path for the lifetime of the scope while keeping the process-wide default false.
struct NkEnabledScope {
    bool saved = woq_u2_nk_enabled_for_tests();
    NkEnabledScope() {
        woq_u2_nk_enabled_for_tests() = true;
    }
    ~NkEnabledScope() {
        woq_u2_nk_enabled_for_tests() = saved;
    }
};

enum class ZpKind { none, tensor_f16, tensor_u8, scalar };

// Post-op of a case: none; FC bias [N] (M = 1 only); fused add (fc + t); fused SwiGLU (swish(fc) * t). t is
// an input shaped like the output, or one row (epi_row, M = 1 only).
enum class Epi { none, bias, add, swiglu };

struct WoqU2Case {
    int64_t M, K, N;
    ZpKind zp;
    int64_t seq = 0;           // > 0: 3D input [M/seq, seq, K]
    bool dynamic = false;      // dynamic M; executed at M and at two more sizes
    bool sample_rows = false;  // reference computes a row sample only (all N columns, all of K)
    Epi epi = Epi::none;
    bool epi_row = false;  // add / SwiGLU operand is one row [.., 1, N] (per column; M = 1 only)
    int bd = 0;            // > 0: number of the benchdnn case it reproduces
};

std::string zp_name(ZpKind z) {
    switch (z) {
    case ZpKind::none:
        return "nozp";
    case ZpKind::tensor_f16:
        return "zpf16";
    case ZpKind::tensor_u8:
        return "zpu8";
    default:
        return "zpscalar";
    }
}

std::string layout_name(WoqU2WeightLayout l) {
    return l == WoqU2WeightLayout::n_major ? "nmajor" : "gmajor";
}

// (case, weight layout, output type): every conformance case runs in all four combinations.
using WoqU2Param = std::tuple<WoqU2Case, WoqU2WeightLayout, data_types>;

std::string case_name(const testing::TestParamInfo<WoqU2Param>& info) {
    const auto& c = std::get<0>(info.param);
    std::string name = (c.bd ? "bd" + std::to_string(c.bd) + "_" : std::string()) + "M" + std::to_string(c.M) + "_K" + std::to_string(c.K) + "_N" +
                       std::to_string(c.N) + "_" + zp_name(c.zp);
    if (c.seq)
        name += "_seq" + std::to_string(c.seq);
    if (c.dynamic)
        name += "_dyn";
    if (c.epi == Epi::bias)
        name += "_bias";
    if (c.epi == Epi::add)
        name += c.epi_row ? "_addrow" : "_add";
    if (c.epi == Epi::swiglu)
        name += c.epi_row ? "_swiglurow" : "_swiglu";
    return name + "_" + layout_name(std::get<1>(info.param)) + (std::get<2>(info.param) == data_types::f32 ? "_f32out" : "_f16out");
}

bool cm_woq_u2_supported(engine& e) {
    const auto& info = e.get_device_info();
    auto config = get_test_default_config(e);
    // The FC registry dereferences the legacy OCL impls, which exist only after this call; a test that runs first in its process would crash.
    program::init_primitives();
    // The device can run CM while this build has no CM backend (ENABLE_CM_FOR_GPU=OFF).
    const auto& impls = fully_connected::type_id()->get_all_implementations();
    const bool cm_registered = std::any_of(impls.begin(), impls.end(), [](const auto& impl) {
        return impl->get_type_info() == ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::get_type_info_static();
    });
    return cm_registered && (info.arch == gpu_arch::xe2 || info.arch == gpu_arch::xe3) && info.max_local_mem_size >= 98304 && check_cm_jit_support(e, config);
}

// Constant inputs of one u2 FC. Host copies are always N-major: packed weights [N, K/4] (4 per byte, LSB
// first along K), scales / zero points [N, K/64]. The device buffers hold them in `layout`.
struct WoqU2Weights {
    memory::ptr weights, scale, zp;
    float zp_scalar = 1.5f;
    int64_t K = 0, N = 0;
    std::vector<uint8_t> packed;
    std::vector<ov::float16> scales;
    std::vector<uint8_t> zp_u8;  // empty: no zero point
};

// Selects the kernel's weight layout for the lifetime of the scope (network build and execution).
struct WeightLayoutScope {
    WoqU2WeightLayout saved;
    explicit WeightLayoutScope(WoqU2WeightLayout l) : saved(woq_u2_weight_layout_for_tests()) {
        woq_u2_weight_layout_for_tests() = l;
    }
    ~WeightLayoutScope() {
        woq_u2_weight_layout_for_tests() = saved;
    }
};

// Fast deterministic 64-bit generator (splitmix64): the perf shapes need ~10^8 random values, which
// per-element std:: distributions make the dominant cost of the whole suite.
struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

// Activations uniform on the grid k/1024 in [-1, 1), generated from a 2048-entry fp16 table.
std::vector<ov::float16> random_activations(size_t count, uint64_t seed) {
    static const std::vector<ov::float16> table = [] {
        std::vector<ov::float16> t(2048);
        for (int i = 0; i < 2048; i++)
            t[static_cast<size_t>(i)] = ov::float16(static_cast<float>(i - 1024) / 1024.0f);
        return t;
    }();
    std::vector<ov::float16> v(count);
    SplitMix64 rng{seed};
    size_t i = 0;
    while (i < count) {
        uint64_t bits = rng.next();
        for (int j = 0; j < 5 && i < count; j++, bits >>= 11)  // five 11-bit indices per draw
            v[i++] = table[static_cast<size_t>(bits & 2047u)];
    }
    return v;
}

WoqU2Weights make_weights(engine& engine,
                          int64_t K,
                          int64_t N,
                          ZpKind zk,
                          tests::random_generator& rg,
                          uint32_t seed,
                          WoqU2WeightLayout layout = WoqU2WeightLayout::n_major) {
    const int64_t KG = K / 64;
    WoqU2Weights r;
    r.K = K;
    r.N = N;
    std::mt19937 gen(seed);
    std::uniform_int_distribution<int> q_dist(0, 3);
    // Uniformly random bytes are uniformly random u2 values (4 per byte, LSB first along K).
    std::vector<uint8_t> packed(static_cast<size_t>(N * K / 4));
    SplitMix64 rng{seed};
    for (size_t i = 0; i < packed.size(); i += 8) {
        const uint64_t bits = rng.next();
        for (size_t j = 0; j < 8 && i + j < packed.size(); j++)
            packed[i + j] = static_cast<uint8_t>(bits >> (8 * j));
    }

    auto scales = rg.generate_random_1d<ov::float16>(N * KG, 0.005f, 0.025f, 10000);
    std::vector<ov::float16> zp_f16;
    std::vector<uint8_t> zp_u8;
    if (zk == ZpKind::tensor_f16)
        zp_f16 = rg.generate_random_1d<ov::float16>(N * KG, 0.0f, 3.0f, 1000);  // non-integer zero points
    if (zk == ZpKind::tensor_u8) {
        zp_u8.resize(static_cast<size_t>(N * KG));
        for (auto& v : zp_u8)
            v = static_cast<uint8_t>(q_dist(gen));
    }

    OPENVINO_ASSERT(layout == WoqU2WeightLayout::n_major || zk == ZpKind::tensor_u8, "group-major weights need u8 zero points");
    r.packed = packed;
    r.scales = scales;
    r.zp_u8 = zp_u8;
    if (layout == WoqU2WeightLayout::group_major) {
        // Same byte count, group-major order: Wq[g][n][16 B], scales / zero points [g][n].
        std::vector<uint8_t> packed_g(packed.size()), zp_g(zp_u8.size());
        std::vector<ov::float16> scales_g(scales.size());
        for (int64_t n = 0; n < N; n++)
            for (int64_t g = 0; g < KG; g++) {
                std::copy_n(packed.begin() + n * (K / 4) + g * 16, 16, packed_g.begin() + (g * N + n) * 16);
                scales_g[static_cast<size_t>(g * N + n)] = scales[static_cast<size_t>(n * KG + g)];
                zp_g[static_cast<size_t>(g * N + n)] = zp_u8[static_cast<size_t>(n * KG + g)];
            }
        packed = packed_g;
        scales = scales_g;
        zp_u8 = zp_g;
    }

    r.weights = engine.allocate_memory({{N, K}, data_types::u2, format::bfyx});
    r.scale = engine.allocate_memory({{N, KG}, data_types::f16, format::bfyx});
    set_values(r.weights, packed);
    set_values(r.scale, scales);
    if (zk == ZpKind::tensor_f16) {
        r.zp = engine.allocate_memory({{N, KG}, data_types::f16, format::bfyx});
        set_values(r.zp, zp_f16);
    } else if (zk == ZpKind::tensor_u8) {
        r.zp = engine.allocate_memory({{N, KG}, data_types::u8, format::bfyx});
        set_values(r.zp, zp_u8);
    }

    return r;
}

void add_weights(topology& topo, const std::string& prefix, const WoqU2Weights& w) {
    topo.add(data(prefix + "weights", w.weights));
    topo.add(data(prefix + "scale", w.scale));
    if (w.zp)
        topo.add(data(prefix + "zp", w.zp));
}

fully_connected make_fc(const std::string& id,
                        const std::string& input,
                        const std::string& prefix,
                        ZpKind zk,
                        data_types out_dt,
                        size_t input_rank,
                        float zp_scalar,
                        bool with_bias = false) {
    const bool zp_tensor = zk == ZpKind::tensor_f16 || zk == ZpKind::tensor_u8;
    auto fc = fully_connected(id,
                              input_info(input),
                              prefix + "weights",
                              with_bias ? prefix + "bias" : "",
                              prefix + "scale",
                              zp_tensor ? prefix + "zp" : "",
                              out_dt,
                              input_rank,
                              2);
    if (zk == ZpKind::scalar)
        fc.decompression_zero_point_scalar = zp_scalar;
    return fc;
}

ExecutionConfig woq_config(engine& engine, const std::vector<std::string>& ids) {
    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    ov::intel_gpu::ImplForcingMap forcing;
    for (const auto& id : ids)
        forcing[id] = ov::intel_gpu::ImplementationDesc{format::bfyx, "", impl_types::cm};
    config.set_property(ov::intel_gpu::force_implementations(forcing));
    config.set_user_property(ov::hint::dynamic_quantization_group_size(0));
    return config;
}

// First `count` elements of an f16 / f32 output (dynamic-shape outputs may be over-allocated).
std::vector<float> read_output(memory::ptr mem, size_t count, bool out_f32) {
    std::vector<float> out(count);
    if (out_f32) {
        cldnn::mem_lock<float, mem_lock_type::read> lk(mem, get_test_stream());
        OPENVINO_ASSERT(lk.size() >= count, "output smaller than expected");
        std::copy(lk.begin(), lk.begin() + count, out.begin());
    } else {
        cldnn::mem_lock<ov::float16, mem_lock_type::read> lk(mem, get_test_stream());
        OPENVINO_ASSERT(lk.size() >= count, "output smaller than expected");
        for (size_t i = 0; i < count; i++)
            out[i] = static_cast<float>(lk[i]);
    }
    return out;
}

// Host reference for the given rows of A ([*, K] f16, row-major), all N columns, with the CM kernel's
// arithmetic: each weight is dequantized to fp16 as the kernel does -- one round-to-nearest-even of
// (q - zp) * scale, where q - zp is a small exact integer -- and the fp16 x fp16 products (exact in f32)
// are summed in double. The only difference left to the kernel is the order of its f32 summation.
std::vector<float> host_reference(const std::vector<ov::float16>& a, const std::vector<int64_t>& rows, const WoqU2Weights& w) {
    const int64_t K = w.K, N = w.N, KG = K / 64, R = static_cast<int64_t>(rows.size());
    std::vector<float> a32(static_cast<size_t>(R * K));
    for (int64_t i = 0; i < R; i++)
        for (int64_t k = 0; k < K; k++)
            a32[static_cast<size_t>(i * K + k)] = static_cast<float>(a[static_cast<size_t>(rows[static_cast<size_t>(i)] * K + k)]);
    std::vector<float> out(static_cast<size_t>(R * N));
    auto columns = [&](int64_t n0, int64_t n1) {
        std::vector<float> deq(static_cast<size_t>(K));
        for (int64_t n = n0; n < n1; n++) {
            for (int64_t k = 0; k < K; k++) {
                const int q = (w.packed[static_cast<size_t>(n * (K / 4) + k / 4)] >> (2 * (k % 4))) & 3;
                const size_t gi = static_cast<size_t>(n * KG + k / 64);
                const int zp = w.zp_u8.empty() ? 0 : w.zp_u8[gi];
                deq[static_cast<size_t>(k)] = static_cast<float>(ov::float16(static_cast<float>(q - zp) * static_cast<float>(w.scales[gi])));
            }
            for (int64_t i = 0; i < R; i++) {
                const float* ar = a32.data() + i * K;
                double acc = 0.0;
                for (int64_t k = 0; k < K; k++)
                    acc += static_cast<double>(ar[k]) * deq[static_cast<size_t>(k)];
                out[static_cast<size_t>(i * N + n)] = static_cast<float>(acc);
            }
        }
    };
    const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(static_cast<int64_t>(std::thread::hardware_concurrency()), N / 32));
    std::vector<std::thread> pool;
    for (int64_t t = 0; t < nt; t++)
        pool.emplace_back(columns, N * t / nt, N * (t + 1) / nt);
    for (auto& th : pool)
        th.join();
    return out;
}

// Pass criterion, CM output vs host reference, the same threshold for both output types:
//   f32 output: |CM - ref| <= max_abs_diff per element. Only the order of the f32 summation differs from
//               the reference (measured <= 1.5e-5 up to K = 17920); 1e-4 is OpenVINO's functional-test
//               f32 threshold.
//   f16 output: the kernel rounds its f32 result to fp16 (nearest even), so the same bound is applied
//               before that rounding: the CM value must be the fp16 rounding of some value within
//               max_abs_diff of ref, i.e. ref must lie within max_abs_diff of the CM value's rounding
//               interval (the reals that round to it). That distance is the smallest f32 error that could
//               have produced the CM value -- the kernel's own f32 result is never visible. A result next to
//               a rounding midpoint may therefore land on either neighbouring fp16 value (the two sides
//               differ only by the summation noise); at most max_midpoint_fraction of the elements may do
//               so (measured <= 0.29 %; a subtle dequant defect measured 9-37 %).
constexpr float max_abs_diff = 1e-4f;
constexpr double max_midpoint_fraction = 0.01;

// Distance from x to the interval of reals that round (to nearest) to the fp16 value h; 0 if x is inside.
float distance_to_fp16_rounding_interval(float x, ov::float16 h) {
    const uint16_t b = h.to_bits();
    const float v = static_cast<float>(h);
    // Neighbouring fp16 values below and above h (sign-magnitude encoding; +-0 neighbours are +-2^-24).
    auto neighbour = [&](bool up) {
        const bool neg = (b & 0x8000) != 0;
        const uint16_t mag = b & 0x7fff;
        if (mag == 0)
            return up ? 1.0f / (1 << 24) : -1.0f / (1 << 24);
        const bool away = up != neg;  // moving away from zero
        return static_cast<float>(ov::float16::from_bits(static_cast<uint16_t>((b & 0x8000) | (away ? mag + 1 : mag - 1))));
    };
    const float lo = 0.5f * (v + neighbour(false)), hi = 0.5f * (v + neighbour(true));
    return x < lo ? lo - x : (x > hi ? x - hi : 0.0f);
}

// CM output vs the host reference, row-major [rows, N]; `row_ids` names the output row of each compared
// row. `ref` is always the unrounded reference.
void compare_values(const std::vector<float>& out,
                    const std::vector<float>& ref,
                    int64_t N,
                    const std::vector<int64_t>* row_ids = nullptr,
                    bool out_f16 = false) {
    size_t bad = 0, first_bad = 0, differing = 0;
    float max_err = 0.0f;
    for (size_t i = 0; i < out.size(); i++) {
        // NaN makes every comparison in the f16 interval distance false, i.e. a zero error.
        ASSERT_TRUE(std::isfinite(out[i])) << "Non-finite CM output at index " << i;
        ASSERT_TRUE(std::isfinite(ref[i])) << "Non-finite reference at index " << i;
        // f32: distance to ref; f16: distance from ref to the values that round to the CM value.
        const float err = out_f16 ? distance_to_fp16_rounding_interval(ref[i], ov::float16(out[i])) : std::fabs(out[i] - ref[i]);
        max_err = std::max(max_err, err);
        if (out_f16 && out[i] != static_cast<float>(ov::float16(ref[i])))
            differing++;
        if (!(err <= max_abs_diff)) {
            if (bad++ == 0)
                first_bad = i;
        }
    }
    if (out_f16)
        std::cout << "        [cm vs host ref, f16] min possible f32 error = " << max_err << " (limit " << max_abs_diff << "), " << differing << " / "
                  << out.size() << " at a rounding midpoint (" << 100.0 * static_cast<double>(differing) / static_cast<double>(out.size())
                  << " %, allowed <= " << 100.0 * max_midpoint_fraction << " %)" << "\n";
    else
        std::cout << "        [cm vs host ref, f32] max|d| = " << max_err << " (limit " << max_abs_diff << ")" << "\n";
    const int64_t bad_row = row_ids ? (*row_ids)[static_cast<size_t>(first_bad / N)] : static_cast<int64_t>(first_bad / N);
    ASSERT_EQ(bad, size_t(0)) << bad << " of " << out.size() << " compared outputs are more than " << max_abs_diff
                              << (out_f16 ? " from any value that rounds to them" : " off") << "; first at row " << bad_row << ", col " << first_bad % N
                              << ": got " << out[first_bad] << ", reference " << ref[first_bad];
    if (out_f16) {
        ASSERT_LE(static_cast<double>(differing), max_midpoint_fraction * static_cast<double>(out.size()))
            << differing << " of " << out.size() << " f16 outputs differ from the fp16-rounded reference (more than " << 100.0 * max_midpoint_fraction
            << " %): too many for rounding-midpoint cases";
    }
}

// CM output rows `rows` of an [m, N] output vs the host reference.
// Host epilogue: kind, operand values (row-major, [m, N] or one row [N] when `row`).
struct HostEpi {
    Epi kind = Epi::none;
    const std::vector<float>* t = nullptr;
    bool row = false;
};

// The reference applies the epilogue in double, in the kernel's order: acc + t, or acc / (1 + exp(-acc)) * t.
void check_rows(memory::ptr out_mem,
                int64_t m,
                const std::vector<ov::float16>& a,
                const std::vector<int64_t>& rows,
                const WoqU2Weights& w,
                bool out_f32,
                const HostEpi& epi = {}) {
    const int64_t N = w.N, R = static_cast<int64_t>(rows.size());
    const auto out_all = read_output(out_mem, static_cast<size_t>(m * N), out_f32);
    std::vector<float> out_rows(static_cast<size_t>(R * N));
    for (int64_t i = 0; i < R; i++)
        std::copy_n(out_all.begin() + rows[static_cast<size_t>(i)] * N, N, out_rows.begin() + i * N);
    auto ref = host_reference(a, rows, w);
    if (epi.kind != Epi::none) {
        for (int64_t i = 0; i < R; i++)
            for (int64_t n = 0; n < N; n++) {
                const int64_t trow = epi.row ? 0 : rows[static_cast<size_t>(i)];
                const double t = (*epi.t)[static_cast<size_t>(trow * N + n)];
                double v = ref[static_cast<size_t>(i * N + n)];
                v = epi.kind == Epi::swiglu ? v / (1.0 + std::exp(-v)) * t : v + t;
                ref[static_cast<size_t>(i * N + n)] = static_cast<float>(v);
            }
    }
    compare_values(out_rows, ref, N, &rows, !out_f32);
}

std::vector<int64_t> all_rows(int64_t M) {
    std::vector<int64_t> rows(static_cast<size_t>(M));
    for (int64_t i = 0; i < M; i++)
        rows[static_cast<size_t>(i)] = i;
    return rows;
}

// Rows compared on the large shapes: 8 per 256-row work-group tile, one in each of the tile's 8
// row-threads (32 rows each) at a different offset inside the thread's 4 x 8-row blocks, plus the last
// row. All N columns and all of K are always checked.
std::vector<int64_t> sample_rows(int64_t M) {
    std::vector<int64_t> rows;
    for (int64_t base = 0; base < M; base += 256)
        for (int64_t t = 0; t < 8; t++) {
            const int64_t r = base + t * 32 + (t * 5) % 32;
            if (r < M)
                rows.push_back(r);
        }
    if (rows.back() != M - 1)
        rows.push_back(M - 1);
    return rows;
}

class fully_connected_cm_woq_u2 : public ::testing::TestWithParam<WoqU2Param> {};

TEST_P(fully_connected_cm_woq_u2, conformance) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";

    const auto p = std::get<0>(GetParam());
    const auto wl = std::get<1>(GetParam());
    const auto out_dt = std::get<2>(GetParam());
    const bool out_f32 = out_dt == data_types::f32;
    const WeightLayoutScope layout_scope(wl);
    const int64_t M = p.M, K = p.K, N = p.N;
    ASSERT_EQ(K % 64, 0);
    ASSERT_EQ(N % 32, 0);
    if (p.seq) {
        ASSERT_EQ(M % p.seq, 0);
    }

    tests::random_generator rg(GET_SUITE_NAME);
    const auto w = make_weights(engine, K, N, p.zp, rg, static_cast<uint32_t>(M * 131 + K * 7 + N), wl);

    const size_t input_rank = p.seq ? 3 : 2;
    auto make_shape = [&](int64_t m) {
        return p.seq ? ov::PartialShape{m / p.seq, p.seq, K} : ov::PartialShape{m, K};
    };
    auto net_in_shape = p.dynamic ? (p.seq ? ov::PartialShape{-1, p.seq, K} : ov::PartialShape{-1, K}) : make_shape(M);

    // The host reference computes a row sample only on the large shapes (all N columns, all of K).
    if (p.sample_rows) {
        ASSERT_FALSE(p.dynamic);
    }
    const bool fused_post_op = p.epi == Epi::add || p.epi == Epi::swiglu;
    auto make_out_shape = [&](int64_t m) {
        return p.seq ? ov::PartialShape{m / p.seq, p.seq, N} : ov::PartialShape{m, N};
    };
    // Shape of the add / SwiGLU operand: the output's, or one row [.., 1, N].
    auto make_epi_shape = [&](int64_t m) {
        if (p.epi_row)
            return p.seq ? ov::PartialShape{1, 1, N} : ov::PartialShape{1, N};
        return make_out_shape(m);
    };
    auto net_epi_shape = p.epi_row ? make_epi_shape(1) : (p.dynamic ? (p.seq ? ov::PartialShape{-1, p.seq, N} : ov::PartialShape{-1, N}) : make_out_shape(M));
    // Operand / bias values: f16-representable, so the same values serve an f16 and an f32 tensor.
    auto make_epi_values = [&](size_t count, uint64_t seed) {
        const auto h = random_activations(count, seed);
        std::vector<float> v(count);
        for (size_t i = 0; i < count; i++)
            v[i] = static_cast<float>(h[i]);
        return v;
    };
    auto upload = [&](const ov::PartialShape& shape, const std::vector<float>& v) {
        auto mem = engine.allocate_memory({shape, out_dt, format::bfyx});
        if (out_dt == data_types::f32) {
            set_values(mem, v);
        } else {
            std::vector<ov::float16> h(v.size());
            for (size_t i = 0; i < v.size(); i++)
                h[i] = ov::float16(v[i]);
            set_values(mem, h);
        }
        return mem;
    };
    std::vector<float> bias_values;
    if (p.epi == Epi::bias)
        bias_values = make_epi_values(static_cast<size_t>(N), static_cast<uint64_t>(N * 31 + K));

    auto build = [&](const ov::PartialShape& in_shape) {
        topology topo(input_layout("input", layout{in_shape, data_types::f16, format::bfyx}));
        add_weights(topo, "", w);
        if (p.epi == Epi::bias)
            topo.add(data("bias", upload(ov::PartialShape{1, N}, bias_values)));
        topo.add(make_fc("fc_prim", "input", "", p.zp, out_dt, input_rank, w.zp_scalar, p.epi == Epi::bias));
        std::string last = "fc_prim";
        if (fused_post_op) {
            topo.add(input_layout("epi", layout{net_epi_shape, out_dt, format::bfyx}));
            if (p.epi == Epi::swiglu) {
                // gate_proj-style SwiGLU: swish(fc) * t.
                topo.add(activation("swish", input_info("fc_prim"), activation_func::swish, {1.0f, 0.0f}));
                topo.add(eltwise("post", input_info("swish"), input_info("epi"), eltwise_mode::prod));
            } else {
                topo.add(eltwise("post", input_info("fc_prim"), input_info("epi"), eltwise_mode::sum));
            }
            last = "post";
        }
        // Keeps the post-op from being the network output (outputs are not fused); removed later as redundant.
        topo.add(reorder("out", input_info(last), format::bfyx, out_dt));
        return topo;
    };
    auto net_topology = build(net_in_shape);
    network::ptr network = get_network(engine, net_topology, woq_config(engine, {"fc_prim"}), get_test_stream_ptr(), false);

    std::vector<int64_t> run_ms = {M};
    if (p.dynamic) {
        const int64_t step = p.seq ? p.seq : 1;
        run_ms.push_back(std::max<int64_t>(step, (M / 3) / step * step));
        run_ms.push_back(M + 8 * step);
    }

    for (const int64_t m : run_ms) {
        SCOPED_TRACE("M = " + std::to_string(m));
        auto a = random_activations(static_cast<size_t>(m * K), static_cast<uint64_t>(m * 1000003 + K));
        auto input_mem = engine.allocate_memory({make_shape(m), data_types::f16, format::bfyx});
        set_values(input_mem, a);
        network->set_input_data("input", input_mem);
        std::vector<float> epi_values;
        if (fused_post_op) {
            const auto shape = make_epi_shape(m);
            epi_values = make_epi_values(static_cast<size_t>(ov::shape_size(shape.to_shape())), static_cast<uint64_t>(m * 7919 + N));
            network->set_input_data("epi", upload(shape, epi_values));
        }
        auto outputs = network->execute();
        ASSERT_EQ(outputs.size(), size_t(1));
        // The CM FC must have run. Its id depends on graph cleanup (with the trailing reorder removed it
        // takes the output's id), so look for it among the executed primitives. A post-op must run inside
        // it (epi_mode 1 / 2), not as a separate kernel.
        bool cm_ran = false;
        for (const auto& id : network->get_executed_primitive_ids()) {
            const auto impl = network->get_primitive(id)->get_impl();
            cm_ran |= impl && impl->get_kernel_name().find("woq_u2") != std::string::npos;
            ASSERT_TRUE(id != "swish" && id != "post") << "post-op was not fused into the CM FC (" << id << " ran separately)";
        }
        ASSERT_TRUE(cm_ran) << "CM u2 FC implementation was not selected";
        HostEpi he;
        he.kind = p.epi;
        he.row = p.epi == Epi::bias || p.epi_row;
        he.t = p.epi == Epi::bias ? &bias_values : &epi_values;
        check_rows(outputs.at("out").get_memory(), m, a, p.sample_rows ? sample_rows(m) : all_rows(m), w, out_f32, he);
    }
}

// Performance of the CM implementation on the benchmark shapes of test_woq_cm.py, measured with GPU
// profiling events (kernel execution time of the FC only), for every weight layout and output type.
// Not a conformance check and disabled by default; run with
//   --gtest_also_run_disabled_tests --gtest_filter=*fully_connected_cm_woq_u2_perf*
// Environment: OV_WOQ_U2_PERF_ITERS (CM runs per shape, default 100); OV_WOQ_U2_PERF_SHAPES replaces the
// built-in shapes with a list of MxKxN, separated by ',' (e.g. "1x5120x7680,128x5120x17920"; K % 64 == 0,
// N % 32 == 0).
// Device-resident copy: test buffers default to the lockable allocation type (host USM on a discrete
// GPU), while a compiled model keeps constants and activations in device memory.
memory::ptr to_device(engine& engine, const memory::ptr& m) {
    if (!m)
        return nullptr;
    auto d = engine.allocate_memory(m->get_layout(), allocation_type::usm_device, false);
    d->copy_from(get_test_stream(), *m, true);
    return d;
}

TEST(fully_connected_cm_woq_u2_perf, DISABLED_benchmark_shapes) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";

    auto env_int = [](const char* name, int def) {
        const char* v = std::getenv(name);
        return v ? std::max(0, std::atoi(v)) : def;
    };
    const int cm_iters = std::max(1, env_int("OV_WOQ_U2_PERF_ITERS", 100));

    // XMX roof: EUs x clock x 256 fp16 flop/clk/EU (Xe2). On Arc B580 this is the 116.7 TFLOP/s measured
    // with a DPAS-only probe.
    const auto& info = engine.get_device_info();
    const double peak_tflops = static_cast<double>(info.execution_units_count) * info.gpu_frequency * 1e-3 * 256.0 * 1e-3;

    struct Shape {
        int64_t M, K, N;
        ZpKind zp;
    };
    std::vector<Shape> shapes = {{512, 5120, 7680, ZpKind::tensor_u8},
                                 {512, 5120, 5120, ZpKind::tensor_u8},
                                 {512, 5120, 17920, ZpKind::tensor_u8},
                                 {512, 17920, 5120, ZpKind::tensor_u8},
                                 {1024, 5120, 7680, ZpKind::tensor_u8},
                                 {1024, 5120, 17920, ZpKind::tensor_u8},
                                 {2048, 5120, 7680, ZpKind::tensor_u8},
                                 {2048, 5120, 17920, ZpKind::tensor_u8},
                                 {2048, 17920, 5120, ZpKind::tensor_u8}};
    if (const char* env = std::getenv("OV_WOQ_U2_PERF_SHAPES")) {
        shapes.clear();
        std::stringstream list(env);
        std::string item;
        while (std::getline(list, item, ',')) {
            int64_t m = 0, k = 0, n = 0;
            char x1 = 0, x2 = 0;
            std::stringstream one(item);
            ASSERT_TRUE((one >> m >> x1 >> k >> x2 >> n) && x1 == 'x' && x2 == 'x' && m > 0 && k > 0 && n > 0)
                << "OV_WOQ_U2_PERF_SHAPES: expected MxKxN, got '" << item << "'";
            ASSERT_TRUE(k % 64 == 0 && n % 32 == 0) << "OV_WOQ_U2_PERF_SHAPES: " << item << " needs K % 64 == 0 and N % 32 == 0";
            shapes.push_back({m, k, n, ZpKind::tensor_u8});
        }
        ASSERT_FALSE(shapes.empty()) << "OV_WOQ_U2_PERF_SHAPES is empty";
    }

    // Kernel execution times (ms) of the FC over `iters` runs after `warmup` runs.
    auto measure = [&](const WoqU2Weights& w,
                       ZpKind zk,
                       data_types out_dt,
                       memory::ptr input_mem,
                       int64_t M,
                       int64_t K,
                       const ExecutionConfig& cfg,
                       int warmup,
                       int iters,
                       std::string& impl_name) {
        topology topo(input_layout("input", layout{ov::PartialShape{M, K}, data_types::f16, format::bfyx}));
        add_weights(topo, "", w);
        topo.add(make_fc("fc_prim", "input", "", zk, out_dt, 2, w.zp_scalar));
        auto config = cfg;
        config.set_property(ov::enable_profiling(true));
        network net(engine, topo, config);
        net.set_input_data("input", input_mem);
        std::vector<double> ms;
        for (int i = 0; i < warmup + iters; i++) {
            auto outputs = net.execute();
            outputs.at("fc_prim").get_memory();  // waits for completion
            if (i < warmup)
                continue;
            auto ev = net.get_executed_primitives().at("fc_prim");
            for (const auto& interval : ev->get_profiling_info())
                if (interval.stage == instrumentation::profiling_stage::executing)
                    ms.push_back(static_cast<double>(interval.value->value().count()) * 1e-6);
        }
        impl_name = net.get_primitive("fc_prim")->get_impl()->get_kernel_name();
        std::sort(ms.begin(), ms.end());
        return ms;
    };

    std::cout << "\n  XMX roof " << std::fixed << std::setprecision(1) << peak_tflops << " TFLOP/s (" << info.execution_units_count << " EUs x "
              << info.gpu_frequency << " MHz x 256). CM: " << cm_iters << " runs/shape.\n"
              << "      M      K      N zp   layout out |  CM best  CM median  TFLOP/s  %roof\n";
    tests::random_generator rg(GET_SUITE_NAME);
    for (const auto& s : shapes) {
        for (const auto wl : {WoqU2WeightLayout::n_major, WoqU2WeightLayout::group_major}) {
            for (const auto out_dt : {data_types::f16, data_types::f32}) {
                const WeightLayoutScope layout_scope(wl);
                auto w = make_weights(engine, s.K, s.N, s.zp, rg, 5, wl);
                w.weights = to_device(engine, w.weights);
                w.scale = to_device(engine, w.scale);
                w.zp = to_device(engine, w.zp);
                auto a = random_activations(static_cast<size_t>(s.M * s.K), 17);
                auto host_input = engine.allocate_memory({ov::PartialShape{s.M, s.K}, data_types::f16, format::bfyx});
                set_values(host_input, a);
                auto input_mem = to_device(engine, host_input);

                std::string cm_impl;
                const auto cm = measure(w, s.zp, out_dt, input_mem, s.M, s.K, woq_config(engine, {"fc_prim"}), 5, cm_iters, cm_impl);
                ASSERT_FALSE(cm.empty()) << "no profiling data";
                ASSERT_NE(cm_impl.find("woq_u2"), std::string::npos) << "CM implementation not selected (got " << cm_impl << ")";
                const double best = cm.front(), median = cm[cm.size() / 2];
                const double tflops = 2.0 * static_cast<double>(s.M) * s.K * s.N / (best * 1e-3) * 1e-12;
                std::cout << std::setw(7) << s.M << std::setw(7) << s.K << std::setw(7) << s.N << " " << std::left << std::setw(4) << zp_name(s.zp).substr(2)
                          << std::setw(7) << layout_name(wl) << std::setw(4) << (out_dt == data_types::f16 ? "f16" : "f32") << std::right << " | "
                          << std::setprecision(4) << std::setw(8) << best << std::setw(11) << median << std::setprecision(1) << std::setw(9) << tflops
                          << std::setw(6) << 100.0 * tflops / peak_tflops << "%\n"
                          << std::flush;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         fully_connected_cm_woq_u2,
                         ::testing::Combine(::testing::Values(
                                                // correctness shapes of test_woq_cm.py (u8 zero points)
                                                WoqU2Case{8, 128, 256, ZpKind::tensor_u8},
                                                WoqU2Case{5, 128, 256, ZpKind::tensor_u8},
                                                WoqU2Case{13, 192, 512, ZpKind::tensor_u8},  // KG = 3 (odd group count)
                                                WoqU2Case{16, 256, 256, ZpKind::tensor_u8},
                                                WoqU2Case{3, 320, 512, ZpKind::tensor_u8},     // KG = 5
                                                WoqU2Case{300, 448, 1024, ZpKind::tensor_u8},  // KG = 7
                                                WoqU2Case{517, 5120, 512, ZpKind::tensor_u8},
                                                // edge cases: tiny, partial column work-group (N % 256 != 0), 3D input
                                                WoqU2Case{1, 64, 32, ZpKind::tensor_u8},
                                                WoqU2Case{64, 256, 288, ZpKind::tensor_u8},
                                                WoqU2Case{33, 1024, 800, ZpKind::tensor_u8},
                                                WoqU2Case{256, 512, 256, ZpKind::tensor_u8},
                                                WoqU2Case{24, 384, 512, ZpKind::tensor_u8, 6},
                                                // dynamic M (shape-agnostic kernel, re-dispatched per shape)
                                                WoqU2Case{96, 512, 512, ZpKind::tensor_u8, 0, true},
                                                WoqU2Case{40, 256, 544, ZpKind::tensor_u8, 8, true},
                                                // post-ops: tiled kernel (M > 8) and GEMV (M <= 8), operand shaped like the output
                                                WoqU2Case{64, 256, 288, ZpKind::tensor_u8, 0, false, false, Epi::add},
                                                WoqU2Case{40, 512, 512, ZpKind::tensor_u8, 0, false, false, Epi::swiglu},
                                                WoqU2Case{24, 384, 512, ZpKind::tensor_u8, 6, false, false, Epi::add},
                                                WoqU2Case{5, 128, 256, ZpKind::tensor_u8, 0, false, false, Epi::add},
                                                WoqU2Case{8, 128, 256, ZpKind::tensor_u8, 0, false, false, Epi::swiglu},
                                                // per-column operand / bias: M = 1 only
                                                WoqU2Case{1, 256, 288, ZpKind::tensor_u8, 0, false, false, Epi::add, true},
                                                WoqU2Case{1, 512, 256, ZpKind::tensor_u8, 0, false, false, Epi::swiglu, true},
                                                WoqU2Case{1, 64, 32, ZpKind::tensor_u8, 0, false, false, Epi::bias},
                                                // post-ops with dynamic M
                                                WoqU2Case{96, 512, 512, ZpKind::tensor_u8, 0, true, false, Epi::add},
                                                WoqU2Case{40, 256, 544, ZpKind::tensor_u8, 8, true, false, Epi::swiglu}),
                                            ::testing::Values(WoqU2WeightLayout::n_major, WoqU2WeightLayout::group_major),
                                            ::testing::Values(data_types::f16, data_types::f32)),
                         case_name);

// The u2 oneDNN benchdnn matmul cases: src BxMxK : wei 1xKxN, --wtag=cab (weights [N, K]), scales f16 /
// zero points u8 per 64 along K, --attr-fpmath=f16. Input rank and shapes as given (BxM flattened by the
// FC), output type fixed per case; both weight layouts each.
std::vector<WoqU2Param> benchdnn_u2_cases() {
    struct BenchCase {
        WoqU2Case c;
        data_types out;
    };
    const auto u8 = ZpKind::tensor_u8;
    const std::vector<BenchCase> cases = {
        // src : wei, post-op (benchdnn mask 6 = full [M, N] tensor, mask 4 = per column)
        {WoqU2Case{512, 5120, 7680, u8, 1, false, true, Epi::none, false, 1}, data_types::f16},       // 512x1x5120:1x5120x7680
        {WoqU2Case{512, 5120, 5120, u8, 512, false, true, Epi::add, false, 2}, data_types::f32},      // 1x512x5120:1x5120x5120, add f32:6
        {WoqU2Case{512, 5120, 17920, u8, 1, false, true, Epi::none, false, 3}, data_types::f16},      // 512x1x5120:1x5120x17920
        {WoqU2Case{512, 5120, 17920, u8, 512, false, true, Epi::swiglu, false, 4}, data_types::f16},  // 1x512x5120:1x5120x17920, swish+mul f16:6
        {WoqU2Case{512, 17920, 5120, u8, 512, false, true, Epi::add, false, 5}, data_types::f32},     // 1x512x17920:1x17920x5120, add f32:6
        {WoqU2Case{1, 5120, 7680, u8, 1, false, false, Epi::none, false, 7}, data_types::f16},        // 1x1x5120:1x5120x7680
        {WoqU2Case{1, 5120, 5120, u8, 1, false, false, Epi::add, true, 8}, data_types::f32},          // 1x1x5120:1x5120x5120, add f32:4
        {WoqU2Case{1, 5120, 17920, u8, 1, false, false, Epi::none, false, 9}, data_types::f16},       // 1x1x5120:1x5120x17920
        {WoqU2Case{1, 5120, 17920, u8, 1, false, false, Epi::swiglu, true, 10}, data_types::f16},     // 1x1x5120:1x5120x17920, swish+mul f16:4
        {WoqU2Case{1, 17920, 5120, u8, 1, false, false, Epi::add, true, 11}, data_types::f32},        // 1x1x17920:1x17920x5120, add f32:4
    };
    std::vector<WoqU2Param> params;
    for (const auto& bc : cases)
        for (const auto wl : {WoqU2WeightLayout::n_major, WoqU2WeightLayout::group_major})
            params.emplace_back(bc.c, wl, bc.out);
    return params;
}

INSTANTIATE_TEST_SUITE_P(perf_shapes, fully_connected_cm_woq_u2, ::testing::ValuesIn(benchdnn_u2_cases()), case_name);

// Kernel time of the 10 u2 benchdnn cases, one row each, exactly as benchdnn runs them: input rank, shapes,
// output type and post-op of benchdnn_u2_cases(), weights N-major (--wtag=cab), the post-op fused into the
// CM FC; measured with GPU profiling events on the CM FC kernel alone. Reports
// TFLOP/s against the XMX peak and the effective weight bandwidth (u2 weights + f16 scales + u8 zero points,
// 0.297 B per K x N element), the meaningful number for M = 1. Disabled by default; run with
//   --gtest_also_run_disabled_tests --gtest_filter=*fully_connected_cm_woq_u2_perf.DISABLED_benchdnn_cases*
// Environment: OV_WOQ_U2_PERF_ITERS (runs per case, default 100).
TEST(fully_connected_cm_woq_u2_perf, DISABLED_benchdnn_cases) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";
    const char* iters_env = std::getenv("OV_WOQ_U2_PERF_ITERS");
    const int iters = std::max(1, iters_env ? std::atoi(iters_env) : 100);
    const int warmup = 5;
    const auto& info = engine.get_device_info();
    const double peak_tflops = static_cast<double>(info.execution_units_count) * info.gpu_frequency * 1e-3 * 256.0 * 1e-3;

    auto post_name = [](const WoqU2Case& c) -> std::string {
        switch (c.epi) {
        case Epi::bias:
            return "bias";
        case Epi::add:
            return c.epi_row ? "add/col" : "add";
        case Epi::swiglu:
            return c.epi_row ? "swiglu/col" : "swiglu";
        default:
            return "-";
        }
    };
    std::cout << "\n  XMX roof " << std::fixed << std::setprecision(1) << peak_tflops << " TFLOP/s. " << iters << " runs per case." << "\n"
              << "  bd      M      K      N  out  post-op     kernel |  CM best  CM median  TFLOP/s  %roof  weight GB/s" << "\n";
    tests::random_generator rg(GET_SUITE_NAME);
    for (const auto& prm : benchdnn_u2_cases()) {
        const auto& c = std::get<0>(prm);
        const auto wl = std::get<1>(prm);
        const auto out_dt = std::get<2>(prm);
        if (wl != WoqU2WeightLayout::n_major)
            continue;  // benchdnn's weights are N-major (--wtag=cab)
        const WeightLayoutScope layout_scope(wl);
        const bool fused_post_op = c.epi == Epi::add || c.epi == Epi::swiglu;

        auto w = make_weights(engine, c.K, c.N, c.zp, rg, 5, wl);
        w.weights = to_device(engine, w.weights);
        w.scale = to_device(engine, w.scale);
        w.zp = to_device(engine, w.zp);
        const auto in_shape = c.seq ? ov::PartialShape{c.M / c.seq, c.seq, c.K} : ov::PartialShape{c.M, c.K};
        const auto out_shape = c.seq ? ov::PartialShape{c.M / c.seq, c.seq, c.N} : ov::PartialShape{c.M, c.N};
        const auto epi_shape = c.epi_row ? (c.seq ? ov::PartialShape{1, 1, c.N} : ov::PartialShape{1, c.N}) : out_shape;
        auto device_tensor = [&](const ov::PartialShape& shape, uint64_t seed) {
            const auto h = random_activations(ov::shape_size(shape.to_shape()), seed);
            auto host = engine.allocate_memory({shape, out_dt, format::bfyx});
            if (out_dt == data_types::f32) {
                std::vector<float> f(h.size());
                for (size_t i = 0; i < h.size(); i++)
                    f[i] = static_cast<float>(h[i]);
                set_values(host, f);
            } else {
                set_values(host, h);
            }
            return to_device(engine, host);
        };

        const size_t input_rank = c.seq ? 3 : 2;
        topology topo(input_layout("input", layout{in_shape, data_types::f16, format::bfyx}));
        add_weights(topo, "", w);
        if (c.epi == Epi::bias)
            topo.add(data("bias", device_tensor(ov::PartialShape{1, c.N}, 3)));
        topo.add(make_fc("fc_prim", "input", "", c.zp, out_dt, input_rank, w.zp_scalar, c.epi == Epi::bias));
        std::string last = "fc_prim";
        if (fused_post_op) {
            topo.add(input_layout("epi", layout{epi_shape, out_dt, format::bfyx}));
            if (c.epi == Epi::swiglu) {
                topo.add(activation("swish", input_info("fc_prim"), activation_func::swish, {1.0f, 0.0f}));
                topo.add(eltwise("post", input_info("swish"), input_info("epi"), eltwise_mode::prod));
            } else {
                topo.add(eltwise("post", input_info("fc_prim"), input_info("epi"), eltwise_mode::sum));
            }
            last = "post";
        }
        topo.add(reorder("out", input_info(last), format::bfyx, out_dt));

        auto config = woq_config(engine, {"fc_prim"});
        config.set_property(ov::enable_profiling(true));
        network net(engine, topo, config);
        auto host_in = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
        set_values(host_in, random_activations(static_cast<size_t>(c.M * c.K), 17));
        net.set_input_data("input", to_device(engine, host_in));
        if (fused_post_op)
            net.set_input_data("epi", device_tensor(epi_shape, 29));

        std::vector<double> ms;
        std::string kernel = "-";
        bool post_op_separate = false;
        for (int i = 0; i < warmup + iters; i++) {
            auto outputs = net.execute();
            outputs.at("out").get_memory();  // waits for completion
            if (i < warmup)
                continue;
            for (const auto& [id, ev] : net.get_executed_primitives()) {
                post_op_separate |= id == "swish" || id == "post";
                const auto impl = net.get_primitive(id)->get_impl();
                if (!impl || impl->get_kernel_name().find("woq_u2") == std::string::npos)
                    continue;
                kernel = impl->get_kernel_name();
                for (const auto& interval : ev->get_profiling_info())
                    if (interval.stage == instrumentation::profiling_stage::executing)
                        ms.push_back(static_cast<double>(interval.value->value().count()) * 1e-6);
            }
        }
        ASSERT_FALSE(ms.empty()) << "bd" << c.bd << ": the CM u2 FC did not run";
        ASSERT_FALSE(post_op_separate) << "bd" << c.bd << ": the post-op was not fused into the CM FC";
        std::sort(ms.begin(), ms.end());
        const double best = ms.front(), median = ms[ms.size() / 2];
        const double tflops = 2.0 * static_cast<double>(c.M) * c.K * c.N / (best * 1e-3) * 1e-12;
        const double weight_gbs = static_cast<double>(c.K) * c.N * (0.25 + 2.0 / 64 + 1.0 / 64) / (best * 1e-3) * 1e-9;
        std::cout << "  " << std::left << std::setw(4) << ("bd" + std::to_string(c.bd)) << std::right << std::setw(5) << c.M << std::setw(7) << c.K
                  << std::setw(7) << c.N << "  " << (out_dt == data_types::f16 ? "f16" : "f32") << "  " << std::left << std::setw(11) << post_name(c)
                  << std::setw(6) << (c.M <= 8 ? "gemv" : "tiled") << std::right << " | " << std::setprecision(4) << std::setw(8) << best << std::setw(11)
                  << median << std::setprecision(1) << std::setw(9) << tflops << std::setw(6) << 100.0 * tflops / peak_tflops << "%" << std::setw(13)
                  << weight_gbs << "\n"
                  << std::flush;
    }
}

// Scale / zero-point reorder decision for a u2 FC: prepare_quantization defers it, select_preferred_formats
// keeps bfyx for CM and otherwise reorders only when weights_transposed and transpose_b_scale / zp are set.
struct U2ReorderResult {
    bool deferred = false;    // no reorder after prepare_quantization
    bool cm_accepts = false;  // CM validate_impl result
    bool scale_reordered = false;
    bool zp_reordered = false;
};

U2ReorderResult run_u2_reorder_passes(engine& engine, int64_t N, int64_t K, bool weights_transposed, bool transpose_b_params) {
    const int64_t G = K / 64;
    const auto w_shape = weights_transposed ? ov::PartialShape{N, K} : ov::PartialShape{K, N};
    const auto p_shape = weights_transposed && transpose_b_params ? ov::PartialShape{N, G} : ov::PartialShape{G, N};
    topology topo(input_layout("input", layout{ov::PartialShape{16, K}, data_types::f16, format::bfyx}));
    topo.add(data("weights", engine.allocate_memory({w_shape, data_types::u2, format::bfyx})));
    topo.add(data("scale", engine.allocate_memory({p_shape, data_types::f16, format::bfyx})));
    topo.add(data("zp", engine.allocate_memory({p_shape, data_types::u8, format::bfyx})));
    topo.add(fully_connected("fc",
                             input_info("input"),
                             "weights",
                             "",
                             "scale",
                             "zp",
                             data_types::f16,
                             2,
                             2,
                             weights_transposed,
                             transpose_b_params,
                             transpose_b_params));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topo, config, false, true);
    auto& fc = prog->get_node("fc").as<fully_connected>();
    fc.get_output_layouts(false);

    U2ReorderResult r;
    program_wrapper::apply_opt_pass<prepare_quantization>(*prog);
    r.deferred = !fc.get_dependency(2).is_type<reorder>() && !fc.get_dependency(3).is_type<reorder>();
    r.cm_accepts = ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::validate_base(fc, true);
    program_wrapper::apply_opt_pass<select_preferred_formats>(*prog);
    r.scale_reordered = fc.get_dependency(2).is_type<reorder>();
    r.zp_reordered = fc.get_dependency(3).is_type<reorder>();
    return r;
}

TEST(smoke_fully_connected_cm_woq_u2_reorder, cm_selected_keeps_scale_zp_bfyx) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";
    const auto r = run_u2_reorder_passes(engine, 64, 128, true, true);
    ASSERT_TRUE(r.deferred);
    ASSERT_TRUE(r.cm_accepts);
    ASSERT_FALSE(r.scale_reordered);
    ASSERT_FALSE(r.zp_reordered);
}

TEST(smoke_fully_connected_woq_u2_reorder, reorders_scale_zp_when_not_selected) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    // N % 32 != 0: CM rejects it.
    const auto r = run_u2_reorder_passes(engine, 48, 128, true, true);
    ASSERT_TRUE(r.deferred);
    ASSERT_FALSE(r.cm_accepts);
    ASSERT_TRUE(r.scale_reordered);
    ASSERT_TRUE(r.zp_reordered);
}

TEST(smoke_fully_connected_woq_u2_reorder, scale_zp_not_transposed_no_reorder) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    // Scale / zp [G, N]; the second case is square (N == G).
    for (const auto& [N, K] : std::vector<std::pair<int64_t, int64_t>>{{64, 128}, {32, 32 * 64}}) {
        SCOPED_TRACE("N=" + std::to_string(N) + " K=" + std::to_string(K));
        const auto r = run_u2_reorder_passes(engine, N, K, true, false);
        ASSERT_FALSE(r.cm_accepts);
        ASSERT_FALSE(r.scale_reordered);
        ASSERT_FALSE(r.zp_reordered);
    }
}

TEST(smoke_fully_connected_woq_u2_reorder, weights_not_transposed_no_reorder) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    // transpose_b_scale / zp left true: only the weights_transposed early return prevents the reorder.
    const auto r = run_u2_reorder_passes(engine, 64, 128, false, true);
    ASSERT_FALSE(r.cm_accepts);
    ASSERT_FALSE(r.scale_reordered);
    ASSERT_FALSE(r.zp_reordered);
}

// A scalar zero point never reaches CM (it needs a per-group tensor); TernOCL, which does use one, checks the scale
// layout in validate_impl, i.e. before select_preferred_formats could reorder it, so it must happen in prepare_quantization.
TEST(smoke_fully_connected_woq_u2_reorder, scalar_zero_point_reorders_in_prepare_quantization) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    const int64_t N = 64, K = 256, G = K / 64;
    topology topo(input_layout("input", layout{ov::PartialShape{16, K}, data_types::f16, format::bfyx}));
    topo.add(data("weights", engine.allocate_memory({ov::PartialShape{N, K}, data_types::u2, format::bfyx})));
    topo.add(data("scale", engine.allocate_memory({ov::PartialShape{N, G}, data_types::f16, format::bfyx})));
    auto fc_prim = fully_connected("fc", input_info("input"), "weights", "", "scale", "", data_types::f16, 2, 2, true, true, true);
    fc_prim.decompression_zero_point_scalar = 1;
    topo.add(fc_prim);

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topo, config, false, true);
    auto& fc = prog->get_node("fc").as<fully_connected>();
    fc.get_output_layouts(false);

    EXPECT_FALSE(defer_u2_decompression_reorder(fc));
    program_wrapper::apply_opt_pass<prepare_quantization>(*prog);
    EXPECT_TRUE(fc.get_dependency(2).is_type<reorder>());
}

// Dynamic M and a dynamic operand pass the static epilogue check (both dims are merely "dynamic"), but at run time the
// operand can have fewer rows than the output: an eltwise broadcast the kernels do not do, they would read past its
// single row. support_shapes() re-runs the check on the concrete layouts, so this is the rule it relies on.
TEST(smoke_fully_connected_woq_u2_epi_operand, runtime_row_broadcast_is_rejected) {
    constexpr int64_t N = 512;
    auto f16 = [](const ov::PartialShape& s) {
        return layout{s, data_types::f16, format::bfyx};
    };
    using ov::intel_gpu::cm::woq_u2_check_epi_operand;

    // Why a runtime check is needed at all: dynamic against dynamic passes.
    EXPECT_TRUE(woq_u2_check_epi_operand(f16({-1, N}), f16({-1, N}), N).empty());

    // Same rows: runs on CM.
    EXPECT_TRUE(woq_u2_check_epi_operand(f16({5, N}), f16({5, N}), N).empty());
    EXPECT_TRUE(woq_u2_check_epi_operand(f16({2, 4, N}), f16({2, 4, N}), N).empty());
    // A single output row may take a single-row operand (bias-like).
    EXPECT_TRUE(woq_u2_check_epi_operand(f16({1, N}), f16({1, N}), N).empty());

    // Fewer operand rows than output rows would be broadcast.
    EXPECT_FALSE(woq_u2_check_epi_operand(f16({1, N}), f16({5, N}), N).empty());
    EXPECT_FALSE(woq_u2_check_epi_operand(f16({1, N}), f16({40, N}), N).empty());
    EXPECT_FALSE(woq_u2_check_epi_operand(f16({3, N}), f16({5, N}), N).empty());
    EXPECT_FALSE(woq_u2_check_epi_operand(f16({1, 1, N}), f16({2, 4, N}), N).empty());
    // Wrong width.
    EXPECT_FALSE(woq_u2_check_epi_operand(f16({5, N / 2}), f16({5, N}), N).empty());
}

// Reproducer for Issue #1:
// A dynamic u2 FC runs WoqU2FCImpl from m_dynamic_impls_cache on the first execution of shape M and
// enqueues an async compilation task into m_static_impls_cache. Once that background task completes,
// executing the same shape M again has SHAPE_CHANGED=false and IMPL_CHANGED=true. Because
// WoqU2FCImpl's constructor never invokes update_dispatch_data_func (leaving kd.params.scalars empty)
// and PrimitiveImplOCL::update_stages_flags clears need_dispatch_data_update when SHAPE_CHANGED=false,
// the second execution fails in set_arguments with CL_INVALID_ARG_VALUE (-50) on scalar arg 6 (M).
// Control: if a different shape (M_other) runs in between so SHAPE_CHANGED=true when returning to M,
// update_stages_flags keeps need_dispatch_data_update=true and the cached static WoqU2FCImpl succeeds.
void run_dynamic_repeated_shape_repro(int64_t M, int64_t M_interleaved = 0) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";

    const int64_t K = 128, N = 256;
    tests::random_generator rg(GET_SUITE_NAME);
    const auto w = make_weights(engine, K, N, ZpKind::tensor_u8, rg, static_cast<uint32_t>(M * 37 + 11));

    topology topo(input_layout("input", layout{ov::PartialShape{-1, K}, data_types::f16, format::bfyx}));
    add_weights(topo, "", w);
    topo.add(make_fc("fc_prim", "input", "", ZpKind::tensor_u8, data_types::f16, 2, w.zp_scalar));
    topo.add(reorder("out", input_info("fc_prim"), format::bfyx, data_types::f16));

    network::ptr net = get_network(engine, topo, woq_config(engine, {"fc_prim"}), get_test_stream_ptr(), false);

    auto exec_and_check = [&](int64_t m) {
        const auto a = random_activations(static_cast<size_t>(m * K), static_cast<uint64_t>(m * 1009 + K));
        auto input_mem = engine.allocate_memory({ov::PartialShape{m, K}, data_types::f16, format::bfyx});
        set_values(input_mem, a);
        net->set_input_data("input", input_mem);
        auto outputs = net->execute();
        check_rows(outputs.at("out").get_memory(), m, a, all_rows(m), w, false);
    };

    // Iteration 1: runs dynamic impl and enqueues background static compilation for shape [M, K].
    ASSERT_NO_FATAL_FAILURE(exec_and_check(M));

    // Wait for the background compilation task to populate m_static_impls_cache for [M, K].
    net->get_program()->get_compilation_context().wait_all();

    if (M_interleaved > 0) {
        // Intervening shape sets SHAPE_CHANGED=true on the subsequent return to M.
        ASSERT_NO_FATAL_FAILURE(exec_and_check(M_interleaved));
    }

    // Re-execute shape [M, K] now that m_static_impls_cache holds the static WoqU2FCImpl.
    exec_and_check(M);
}

TEST(smoke_fully_connected_cm_woq_u2_regression, dynamic_repeated_shape_after_async_compile_gemv) {
    run_dynamic_repeated_shape_repro(1);
}

TEST(smoke_fully_connected_cm_woq_u2_regression, dynamic_repeated_shape_after_async_compile_tiled) {
    run_dynamic_repeated_shape_repro(16);
}

TEST(smoke_fully_connected_cm_woq_u2_regression, dynamic_repeated_shape_control_interleaved_shape) {
    run_dynamic_repeated_shape_repro(16, 32);
}

// Reproducer for Issue #2:
// Dynamic u2 FC with a fused epilogue whose compile-time shapes are both dynamic ([-1, -1, K] and
// [-1, -1, N]) passes validate_impl and selects CM. When runtime shapes require broadcasting the
// epilogue operand (e.g. epi=[1, 1, N] with output=[2, 5, N]), support_shapes() returns false so
// ImplementationsFactory falls back to ImplementationManagerLegacy<fully_connected> (bfyx_ref).
// Because Step 4 in get_primitive_impl_for_params passes the concrete static runtime params to
// find_impl(..., shape_types::dynamic_shape), bfyx_ref is compiled with is_shape_agnostic=false
// (hardcoding S=5 in INPUT0_FEATURE_NUM and OUTPUT_SIZE_Y) and cached in m_dynamic_impls_cache.
// A subsequent broadcast execution at S=8 reuses that S=5 kernel and corrupts the output.
TEST(smoke_fully_connected_cm_woq_u2_regression, runtime_epilogue_broadcast_fallback_corrupts_next_shape) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";

    const int64_t K = 128, N = 64;
    tests::random_generator rg(GET_SUITE_NAME);
    const auto w = make_weights(engine, K, N, ZpKind::tensor_u8, rg, 77);

    topology topo(input_layout("input", layout{ov::PartialShape{-1, -1, K}, data_types::f16, format::bfyx}));
    add_weights(topo, "", w);
    topo.add(make_fc("fc_prim", "input", "", ZpKind::tensor_u8, data_types::f32, 3, w.zp_scalar));
    topo.add(input_layout("epi", layout{ov::PartialShape{-1, -1, N}, data_types::f32, format::bfyx}));
    topo.add(eltwise("post", input_info("fc_prim"), input_info("epi"), eltwise_mode::sum));
    topo.add(reorder("out", input_info("post"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_user_property(ov::hint::dynamic_quantization_group_size(0));
    network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), false);

    auto run_step = [&](int64_t B, int64_t S, bool broadcast_epi, float tol) {
        const int64_t M = B * S;
        const auto a = random_activations(static_cast<size_t>(M * K), static_cast<uint64_t>(M * 101 + 7));
        auto in_mem = engine.allocate_memory({ov::PartialShape{B, S, K}, data_types::f16, format::bfyx});
        set_values(in_mem, a);
        net->set_input_data("input", in_mem);

        const ov::PartialShape epi_shape = broadcast_epi ? ov::PartialShape{1, 1, N} : ov::PartialShape{B, S, N};
        const size_t epi_count = static_cast<size_t>(ov::shape_size(epi_shape.to_shape()));
        std::vector<float> epi_v(epi_count, 0.25f);
        auto epi_mem = engine.allocate_memory({epi_shape, data_types::f32, format::bfyx});
        set_values(epi_mem, epi_v);
        net->set_input_data("epi", epi_mem);

        auto outputs = net->execute();
        const auto rows = all_rows(M);
        const auto out = read_output(outputs.at("out").get_memory(), static_cast<size_t>(M * N), true);
        auto ref = host_reference(a, rows, w);
        for (float& v : ref)
            v += 0.25f;

        float max_err = 0.0f;
        size_t bad = 0, first_bad = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            const float err = std::fabs(out[i] - ref[i]);
            max_err = std::max(max_err, err);
            if (!(err <= tol)) {
                if (bad++ == 0)
                    first_bad = i;
            }
        }
        ASSERT_EQ(bad, size_t(0)) << "B=" << B << " S=" << S << " broadcast_epi=" << broadcast_epi << ": " << bad << " / " << out.size()
                                  << " elements exceed tol=" << tol << " (max|d|=" << max_err << "); first at row " << first_bad / N << ", col "
                                  << first_bad % N << ": got " << out[first_bad] << ", ref " << ref[first_bad];
    };

    // 1. Non-broadcast [2, 5, 128] + [2, 5, 64]: runs on CM u2 kernel.
    ASSERT_NO_FATAL_FAILURE(run_step(2, 5, false, 1e-4f));
    // 2. Broadcast [2, 5, 128] + [1, 1, 64]: support_shapes() rejects CM; falls back to bfyx_ref (1e-2f absorbs f32-vs-f16 dequant).
    ASSERT_NO_FATAL_FAILURE(run_step(2, 5, true, 1e-2f));
    // 3. Broadcast [2, 8, 128] + [1, 1, 64]: reuses cached S=5 bfyx_ref kernel on S=8 tensor and corrupts batch 1 (max|d| ~ 0.74).
    run_step(2, 8, true, 1e-2f);
}

// A one-row epilogue operand needs broadcasting when M > 1: CM rejects it in support_shapes() and the fallback FC must
// run (and be rebuilt for each new M) rather than a kernel cached for another shape.
TEST(smoke_fully_connected_cm_woq_u2_regression, runtime_epilogue_broadcast_2d_falls_back_per_shape) {
    const NkEnabledScope nk_on;
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";

    const int64_t K = 128, N = 256;
    tests::random_generator rg(GET_SUITE_NAME);
    const auto w = make_weights(engine, K, N, ZpKind::tensor_u8, rg, 55);

    topology topo(input_layout("input", layout{ov::PartialShape{-1, K}, data_types::f16, format::bfyx}));
    add_weights(topo, "", w);
    topo.add(make_fc("fc_prim", "input", "", ZpKind::tensor_u8, data_types::f32, 2, w.zp_scalar));
    topo.add(input_layout("epi", layout{ov::PartialShape{-1, N}, data_types::f32, format::bfyx}));
    topo.add(eltwise("post", input_info("fc_prim"), input_info("epi"), eltwise_mode::sum));
    topo.add(reorder("out", input_info("post"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_user_property(ov::hint::dynamic_quantization_group_size(0));
    network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), false);

    for (const int64_t M : {5, 7}) {
        SCOPED_TRACE("M = " + std::to_string(M));
        const auto a = random_activations(static_cast<size_t>(M * K), static_cast<uint64_t>(M * 333));
        auto in_mem = engine.allocate_memory({ov::PartialShape{M, K}, data_types::f16, format::bfyx});
        set_values(in_mem, a);
        net->set_input_data("input", in_mem);

        std::vector<float> epi_v(static_cast<size_t>(N), 0.5f);
        auto epi_mem = engine.allocate_memory({ov::PartialShape{1, N}, data_types::f32, format::bfyx});
        set_values(epi_mem, epi_v);
        net->set_input_data("epi", epi_mem);

        auto outputs = net->execute();
        const auto out = read_output(outputs.at("out").get_memory(), static_cast<size_t>(M * N), true);
        auto ref = host_reference(a, all_rows(M), w);
        for (float& v : ref)
            v += 0.5f;
        size_t bad = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            if (!(std::fabs(out[i] - ref[i]) <= 1e-2f))
                bad++;
        }
        ASSERT_EQ(bad, size_t(0)) << bad << " / " << out.size() << " elements exceed tol=1e-2";
    }
}

// ---- Native group-major (GNK) weights [G, N, 64] ----

using ov::intel_gpu::cm::woq_u2_accepts_gnk;
using ov::intel_gpu::cm::woq_u2_gnk_enabled_for_tests;
using ov::intel_gpu::op::FcWeightsLayout;

TEST(smoke_fully_connected_woq_u2_gnk_check, accepts_only_eligible_gnk) {
    cldnn::device_info info{};
    info.arch = gpu_arch::xe2;
    info.max_local_mem_size = 128 * 1024;
    const ov::PartialShape w{80, 5120, 64}, gn{80, 5120}, gn1{80, 5120, 1};
    const auto u2 = ov::element::u2, u8 = ov::element::u8, f16 = ov::element::f16;

    EXPECT_TRUE(woq_u2_accepts_gnk(info, true, u2, w, f16, gn1, true, u2, gn1));
    EXPECT_TRUE(woq_u2_accepts_gnk(info, true, u2, w, f16, gn, true, u8, gn));

    auto other_arch = info;
    other_arch.arch = gpu_arch::xe_hpg;
    EXPECT_FALSE(woq_u2_accepts_gnk(other_arch, true, u2, w, f16, gn, true, u8, gn));
    auto small_slm = info;
    small_slm.max_local_mem_size = 64 * 1024;
    EXPECT_FALSE(woq_u2_accepts_gnk(small_slm, true, u2, w, f16, gn, true, u8, gn));
    EXPECT_FALSE(woq_u2_accepts_gnk(info, false, u2, w, f16, gn, true, u8, gn));
    EXPECT_FALSE(woq_u2_accepts_gnk(info, true, u2, {160, 5120, 32}, f16, {160, 5120}, true, u8, {160, 5120}));  // gs != 64
    EXPECT_FALSE(woq_u2_accepts_gnk(info, true, u2, {80, 5104, 64}, f16, {80, 5104}, true, u8, {80, 5104}));     // N % 32 != 0
    EXPECT_FALSE(woq_u2_accepts_gnk(info, true, ov::element::u4, w, f16, gn, true, u8, gn));
    EXPECT_FALSE(woq_u2_accepts_gnk(info, true, u2, w, ov::element::f32, gn, true, u8, gn));
    EXPECT_FALSE(woq_u2_accepts_gnk(info, true, u2, w, f16, gn, false, ov::element::dynamic, {}));  // no zp
    EXPECT_FALSE(woq_u2_accepts_gnk(info, true, u2, w, f16, gn, true, f16, gn));
    EXPECT_FALSE(woq_u2_accepts_gnk(info, true, u2, w, f16, gn, true, u8, {1}));  // scalar zp
    EXPECT_FALSE(woq_u2_accepts_gnk(info, true, u2, w, f16, {5120, 80}, true, u8, gn));
}

// MatMulNBits with reordered B, as the ONNX frontend builds it:
// u2 [G, N, gs] -> Convert -> Subtract(zp [G, N, 1]) -> Multiply(scale [G, N, 1]) -> Transpose{1, 0, 2} -> Reshape [N, K] -> MatMul(transpose_b).
struct GnkChain {
    std::string name;
    int64_t G, N, gs;
    bool zp = true;
    bool needs_no_cm = false;  // CM-eligible shape: checked only where the device cannot run CM
};

std::shared_ptr<ov::Model> make_gnk_chain_model(const GnkChain& c) {
    const int64_t K = c.G * c.gs;
    auto random_bytes = [](size_t elements, uint64_t seed) {
        std::vector<uint8_t> v((elements + 3) / 4);
        SplitMix64 rng{seed};
        for (auto& b : v)
            b = static_cast<uint8_t>(rng.next());
        return v;
    };
    const ov::Shape w_shape{static_cast<size_t>(c.G), static_cast<size_t>(c.N), static_cast<size_t>(c.gs)};
    const ov::Shape gn_shape{static_cast<size_t>(c.G), static_cast<size_t>(c.N), 1};

    auto a = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, K});
    const auto w_bytes = random_bytes(ov::shape_size(w_shape), 1);
    auto w = std::make_shared<ov::op::v0::Constant>(ov::element::u2, w_shape, w_bytes.data());
    std::shared_ptr<ov::Node> deq = std::make_shared<ov::op::v0::Convert>(w, ov::element::f16);
    if (c.zp) {
        const auto zp_bytes = random_bytes(ov::shape_size(gn_shape), 2);
        auto zp = std::make_shared<ov::op::v0::Constant>(ov::element::u2, gn_shape, zp_bytes.data());
        deq = std::make_shared<ov::op::v1::Subtract>(deq, std::make_shared<ov::op::v0::Convert>(zp, ov::element::f16));
    }
    std::vector<ov::float16> scales(ov::shape_size(gn_shape));
    SplitMix64 rng{3};
    for (auto& s : scales)
        s = ov::float16(0.005f + static_cast<float>(rng.next() % 1000) * 2e-5f);
    auto scale = std::make_shared<ov::op::v0::Constant>(ov::element::f16, gn_shape, scales);
    auto mul = std::make_shared<ov::op::v1::Multiply>(deq, scale);
    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, 0, 2});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(mul, order);
    auto target = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{c.N, K});
    auto reshape = std::make_shared<ov::op::v1::Reshape>(transpose, target, false);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(a, reshape, false, true);
    return std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{a});
}

std::shared_ptr<ov::Model> run_gpu_pipeline(const std::shared_ptr<ov::Model>& model) {
    auto& engine = get_test_engine();
    auto context = std::make_shared<ov::intel_gpu::RemoteContextImpl>("GPU", std::vector<cldnn::device::ptr>{engine.get_device()});
    auto config = get_test_default_config(engine);
    config.set_user_property(ov::hint::inference_precision(ov::element::f16));
    config.finalize(context.get(), model.get());
    ov::intel_gpu::TransformationsPipeline pipeline(config, context);
    pipeline.apply(model);
    return model;
}

// (a) A CM-eligible chain becomes one GNK FullyConnectedCompressed on the raw u2 constant.
TEST(smoke_fully_connected_cm_woq_u2_gnk_pipeline, eligible_chain_becomes_gnk_fc) {
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";

    const auto model = run_gpu_pipeline(make_gnk_chain_model({"eligible", 80, 5120, 64}));
    std::vector<std::shared_ptr<ov::intel_gpu::op::FullyConnectedCompressed>> fcs;
    for (const auto& op : model->get_ops())
        if (auto fc = ov::as_type_ptr<ov::intel_gpu::op::FullyConnectedCompressed>(op))
            fcs.push_back(fc);
    ASSERT_EQ(fcs.size(), size_t(1));
    const auto& fc = fcs[0];
    EXPECT_EQ(fc->get_weights_layout(), FcWeightsLayout::GNK);
    EXPECT_TRUE(fc->get_transpose_b());
    EXPECT_FALSE(fc->get_transpose_b_scale());
    EXPECT_FALSE(fc->get_transpose_b_zp());
    const auto weights = ov::as_type_ptr<ov::op::v0::Constant>(fc->get_input_node_shared_ptr(1));
    ASSERT_NE(weights, nullptr) << "GNK weights must be the raw constant, without Transpose / Reshape";
    EXPECT_EQ(weights->get_element_type(), ov::element::u2);
    EXPECT_EQ(weights->get_shape(), (ov::Shape{80, 5120, 64}));
    EXPECT_EQ(fc->get_input_element_type(3), ov::element::f16);
    EXPECT_EQ(fc->get_input_shape(3), (ov::Shape{80, 5120}));
    EXPECT_EQ(fc->get_input_element_type(4), ov::element::u8);
    EXPECT_EQ(fc->get_input_shape(4), (ov::Shape{80, 5120}));
    EXPECT_EQ(fc->get_output_partial_shape(0), (ov::PartialShape{-1, 5120}));
    // The CM kernels take f16 activations only, so the GNK FC gets no dynamic quantization
    EXPECT_EQ(fc->get_input_element_type(0), ov::element::f16);
}

// Disables the GNK path (woq_u2_accepts_gnk always false) for the lifetime of the scope.
struct GnkDisabledScope {
    bool saved = woq_u2_gnk_enabled_for_tests();
    GnkDisabledScope() {
        woq_u2_gnk_enabled_for_tests() = false;
    }
    ~GnkDisabledScope() {
        woq_u2_gnk_enabled_for_tests() = saved;
    }
};

class fully_connected_woq_u2_gnk_fold : public ::testing::TestWithParam<GnkChain> {};

// (b) When the check fails, the pipeline output is exactly the one without the GNK path (master's NK conversion) and
// contains no GNK FullyConnectedCompressed.
TEST_P(fully_connected_woq_u2_gnk_fold, matches_pipeline_without_gnk) {
    const auto c = GetParam();
    if (c.needs_no_cm && cm_woq_u2_supported(get_test_engine()))
        GTEST_SKIP() << "the device runs CM; covered by eligible_chain_becomes_gnk_fc";

    const auto with_gnk = run_gpu_pipeline(make_gnk_chain_model(c));
    std::shared_ptr<ov::Model> without_gnk;
    {
        GnkDisabledScope disabled;
        without_gnk = run_gpu_pipeline(make_gnk_chain_model(c));
    }
    const auto res =
        FunctionsComparator::with_default().enable(FunctionsComparator::ATTRIBUTES).enable(FunctionsComparator::CONST_VALUES).compare(with_gnk, without_gnk);
    ASSERT_TRUE(res.valid) << res.message;
    for (const auto& op : with_gnk->get_ops()) {
        if (const auto fc = ov::as_type_ptr<ov::intel_gpu::op::FullyConnectedCompressed>(op)) {
            EXPECT_NE(fc->get_weights_layout(), FcWeightsLayout::GNK) << op->get_friendly_name();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         fully_connected_woq_u2_gnk_fold,
                         ::testing::Values(GnkChain{"gs32", 160, 5120, 32},
                                           GnkChain{"n_not_multiple_of_32", 80, 5104, 64},
                                           GnkChain{"no_zp", 80, 5120, 64, false},
                                           GnkChain{"no_cm_device", 80, 5120, 64, true, true}),  // cm_ token: GNK is still emitted in a no-CM build
                         [](const testing::TestParamInfo<GnkChain>& info) {
                             return info.param.name;
                         });

// Group-major device buffers of the host N-major weights: Wq [G, N, 64], scales / zero points [G, N].
struct GnkBuffers {
    memory::ptr weights, scale, zp;
};

GnkBuffers make_gnk_buffers(engine& engine, const WoqU2Weights& w) {
    const int64_t K = w.K, N = w.N, G = K / 64;
    std::vector<uint8_t> packed(w.packed.size()), zp(w.zp_u8.size());
    std::vector<ov::float16> scales(w.scales.size());
    for (int64_t n = 0; n < N; n++)
        for (int64_t g = 0; g < G; g++) {
            std::copy_n(w.packed.begin() + n * (K / 4) + g * 16, 16, packed.begin() + (g * N + n) * 16);
            scales[static_cast<size_t>(g * N + n)] = w.scales[static_cast<size_t>(n * G + g)];
            zp[static_cast<size_t>(g * N + n)] = w.zp_u8[static_cast<size_t>(n * G + g)];
        }
    GnkBuffers b;
    b.weights = engine.allocate_memory({ov::PartialShape{G, N, 64}, data_types::u2, format::bfyx});
    b.scale = engine.allocate_memory({ov::PartialShape{G, N}, data_types::f16, format::bfyx});
    b.zp = engine.allocate_memory({ov::PartialShape{G, N}, data_types::u8, format::bfyx});
    set_values(b.weights, packed);
    set_values(b.scale, scales);
    set_values(b.zp, zp);
    return b;
}

// Runs the u2 FC "fc_prim" that add_fc adds, without forcing an implementation; checks that CM ran and matches the
// host reference of w. Returns the output values.
std::vector<float> run_u2_fc(engine& engine,
                             const WoqU2Weights& w,
                             int64_t M,
                             const std::vector<ov::float16>& a,
                             data_types out_dt,
                             const std::function<void(topology&)>& add_fc) {
    const bool out_f32 = out_dt == data_types::f32;
    topology topo(input_layout("input", layout{ov::PartialShape{M, w.K}, data_types::f16, format::bfyx}));
    add_fc(topo);
    topo.add(reorder("out", input_info("fc_prim"), format::bfyx, out_dt));
    auto net = get_network(engine, topo, woq_config(engine, {}), get_test_stream_ptr(), false);
    auto input_mem = engine.allocate_memory({ov::PartialShape{M, w.K}, data_types::f16, format::bfyx});
    set_values(input_mem, a);
    net->set_input_data("input", input_mem);
    auto outputs = net->execute();
    bool cm_ran = false;
    for (const auto& id : net->get_executed_primitive_ids()) {
        const auto impl = net->get_primitive(id)->get_impl();
        cm_ran |= impl && impl->get_kernel_name().find("woq_u2") != std::string::npos;
    }
    EXPECT_TRUE(cm_ran) << "CM u2 FC implementation was not selected";
    const auto out_mem = outputs.at("out").get_memory();
    check_rows(out_mem, M, a, all_rows(M), w, out_f32);
    return read_output(out_mem, static_cast<size_t>(M * w.N), out_f32);
}

class fully_connected_cm_woq_u2_gnk : public ::testing::TestWithParam<std::tuple<int64_t, data_types>> {};

// (c) A GNK FC selects CM (not forced). Its buffers are group-major while the test layout override stays n-major,
// so it only matches the reference if the kernel was built with WLAYOUT=0.
// (d) The same logical weights as an NK FC give the same numbers.
TEST_P(fully_connected_cm_woq_u2_gnk, selects_cm_and_matches_nk) {
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";
    ASSERT_EQ(woq_u2_weight_layout_for_tests(), WoqU2WeightLayout::n_major);

    const int64_t M = std::get<0>(GetParam());
    const data_types out_dt = std::get<1>(GetParam());
    const int64_t K = 320, N = 512;
    tests::random_generator rg(GET_SUITE_NAME);
    const auto w = make_weights(engine, K, N, ZpKind::tensor_u8, rg, static_cast<uint32_t>(M * 131 + K));
    const auto gnk = make_gnk_buffers(engine, w);
    const auto a = random_activations(static_cast<size_t>(M * K), static_cast<uint64_t>(M * 1000003 + K));

    SCOPED_TRACE("GNK");
    const auto gnk_out = run_u2_fc(engine, w, M, a, out_dt, [&](topology& topo) {
        topo.add(data("weights", gnk.weights));
        topo.add(data("scale", gnk.scale));
        topo.add(data("zp", gnk.zp));
        topo.add(fully_connected("fc_prim", input_info("input"), "weights", "", "scale", "zp", out_dt, 2, 3, true, false, false, FcWeightsLayout::GNK));
    });
    SCOPED_TRACE("NK");
    const NkEnabledScope nk_on;
    const auto nk_out = run_u2_fc(engine, w, M, a, out_dt, [&](topology& topo) {
        add_weights(topo, "", w);
        topo.add(make_fc("fc_prim", "input", "", ZpKind::tensor_u8, out_dt, 2, w.zp_scalar));
    });
    EXPECT_EQ(gnk_out, nk_out);
}

// (e) GNK with scale / zp as runtime inputs (Parameters in the model, not constants) selects CM and matches the reference.
TEST_P(fully_connected_cm_woq_u2_gnk, runtime_scale_zp_selects_cm_and_matches_reference) {
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";
    ASSERT_EQ(woq_u2_weight_layout_for_tests(), WoqU2WeightLayout::n_major);

    const int64_t M = std::get<0>(GetParam());
    const data_types out_dt = std::get<1>(GetParam());
    const bool out_f32 = out_dt == data_types::f32;
    const int64_t K = 320, N = 512;
    tests::random_generator rg(GET_SUITE_NAME);
    const auto w = make_weights(engine, K, N, ZpKind::tensor_u8, rg, static_cast<uint32_t>(M * 131 + K));
    const auto gnk = make_gnk_buffers(engine, w);
    const auto a = random_activations(static_cast<size_t>(M * K), static_cast<uint64_t>(M * 1000003 + K));

    topology topo(input_layout("input", layout{ov::PartialShape{M, K}, data_types::f16, format::bfyx}),
                  input_layout("scale", gnk.scale->get_layout()),
                  input_layout("zp", gnk.zp->get_layout()));
    topo.add(data("weights", gnk.weights));
    topo.add(fully_connected("fc_prim", input_info("input"), "weights", "", "scale", "zp", out_dt, 2, 3, true, false, false, FcWeightsLayout::GNK));
    topo.add(reorder("out", input_info("fc_prim"), format::bfyx, out_dt));
    auto net = get_network(engine, topo, woq_config(engine, {}), get_test_stream_ptr(), false);
    auto input_mem = engine.allocate_memory({ov::PartialShape{M, K}, data_types::f16, format::bfyx});
    set_values(input_mem, a);
    net->set_input_data("input", input_mem);
    net->set_input_data("scale", gnk.scale);
    net->set_input_data("zp", gnk.zp);
    auto outputs = net->execute();

    bool cm_ran = false;
    for (const auto& id : net->get_executed_primitive_ids()) {
        const auto impl = net->get_primitive(id)->get_impl();
        cm_ran |= impl && impl->get_kernel_name().find("woq_u2") != std::string::npos;
    }
    EXPECT_TRUE(cm_ran) << "CM u2 FC implementation was not selected";
    check_rows(outputs.at("out").get_memory(), M, a, all_rows(M), w, out_f32);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         fully_connected_cm_woq_u2_gnk,
                         ::testing::Combine(::testing::Values(int64_t{5}, int64_t{40}), ::testing::Values(data_types::f16, data_types::f32)),
                         [](const testing::TestParamInfo<std::tuple<int64_t, data_types>>& info) {
                             return "M" + std::to_string(std::get<0>(info.param)) + (std::get<1>(info.param) == data_types::f32 ? "_f32out" : "_f16out");
                         });

// Clears the NK opt-in for the lifetime of the scope, i.e. the plugin's own behavior.
struct NkDisabledScope {
    bool saved = woq_u2_nk_enabled_for_tests();
    NkDisabledScope() {
        woq_u2_nk_enabled_for_tests() = false;
    }
    ~NkDisabledScope() {
        woq_u2_nk_enabled_for_tests() = saved;
    }
};

bool gnk_fc_cm_accepts(engine& engine, int64_t N, int64_t K) {
    const int64_t G = K / 64;
    topology topo(input_layout("input", layout{ov::PartialShape{16, K}, data_types::f16, format::bfyx}));
    topo.add(data("weights", engine.allocate_memory({ov::PartialShape{G, N, 64}, data_types::u2, format::bfyx})));
    topo.add(data("scale", engine.allocate_memory({ov::PartialShape{G, N}, data_types::f16, format::bfyx})));
    topo.add(data("zp", engine.allocate_memory({ov::PartialShape{G, N}, data_types::u8, format::bfyx})));
    topo.add(fully_connected("fc", input_info("input"), "weights", "", "scale", "zp", data_types::f16, 2, 3, true, false, false, FcWeightsLayout::GNK));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topo, config, false, true);
    auto& fc = prog->get_node("fc").as<fully_connected>();
    fc.get_output_layouts(false);
    return ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::validate_base(fc, true);
}

// CM is picked for GNK weights only: the same FC with NK weights is rejected unless a test opts in to NK, and then
// takes the same scale / zp reorder as any other non-CM u2 FC.
TEST(smoke_fully_connected_cm_woq_u2_gnk_only, nk_is_rejected_gnk_is_accepted) {
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";

    {
        const NkEnabledScope nk_on;
        ASSERT_TRUE(run_u2_reorder_passes(engine, 64, 128, true, true).cm_accepts) << "NK must be accepted while the test opt-in is on";
    }

    const NkDisabledScope nk_off;
    const auto nk = run_u2_reorder_passes(engine, 64, 128, true, true);
    EXPECT_FALSE(nk.cm_accepts);
    EXPECT_TRUE(nk.scale_reordered);
    EXPECT_TRUE(nk.zp_reordered);
    EXPECT_TRUE(gnk_fc_cm_accepts(engine, 64, 128));
}

// Reproducer for Finding 1a:
// ConvertFullyConnectedToFullyConnectedCompressed must only emit FcWeightsLayout::GNK when the FC itself satisfies
// the CM u2 kernel's invariants (f16 activations, static K on activations, f16/f32 output, and either no bias or
// static M == 1 with a 1-row f16/f32 bias). Otherwise it must fall back to the NK path so OCL/oneDNN can execute it.
TEST(smoke_fully_connected_woq_u2_regression, gnk_conversion_rejects_unsupported_fc_configs) {
    cldnn::device_info xe2_info{};
    xe2_info.arch = gpu_arch::xe2;
    xe2_info.max_local_mem_size = 128 * 1024;

    auto run_convert = [&](ov::element::Type act_et, const ov::PartialShape& act_ps, ov::element::Type out_et, bool with_bias) -> FcWeightsLayout {
        const size_t G = 2, N = 32, gs = 64;
        const size_t K = G * gs;
        auto a = std::make_shared<ov::op::v0::Parameter>(act_et, act_ps);
        auto w = ov::op::v0::Constant::create(ov::element::u2, ov::Shape{G, N, gs}, {1});
        auto w_conv = std::make_shared<ov::op::v0::Convert>(w, ov::element::f16);
        auto zp = ov::op::v0::Constant::create(ov::element::u2, ov::Shape{G, N, 1}, {1});
        auto zp_conv = std::make_shared<ov::op::v0::Convert>(zp, ov::element::f16);
        auto sub = std::make_shared<ov::op::v1::Subtract>(w_conv, zp_conv);
        auto scale = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{G, N, 1}, {0.5f});
        auto mul = std::make_shared<ov::op::v1::Multiply>(sub, scale);
        auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {1, 0, 2});
        auto tr = std::make_shared<ov::op::v1::Transpose>(mul, order);
        auto target = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {static_cast<int64_t>(N), static_cast<int64_t>(K)});
        auto reshape = std::make_shared<ov::op::v1::Reshape>(tr, target, false);
        std::shared_ptr<ov::Node> bias = with_bias ? std::static_pointer_cast<ov::Node>(ov::op::v0::Constant::create(act_et, ov::Shape{1, N}, {0.1f}))
                                                   : std::make_shared<ov::intel_gpu::op::Placeholder>();
        auto fc = std::make_shared<ov::intel_gpu::op::FullyConnected>(a, reshape, bias, out_et, true);
        auto model = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{a});

        ov::pass::Manager pm;
        pm.register_pass<ov::intel_gpu::ConvertFullyConnectedToFullyConnectedCompressed>(xe2_info, true);
        pm.run_passes(model);

        for (const auto& op : model->get_ops()) {
            if (auto fcc = ov::as_type_ptr<ov::intel_gpu::op::FullyConnectedCompressed>(op)) {
                return fcc->get_weights_layout();
            }
        }
        ADD_FAILURE() << "Expected a FullyConnectedCompressed node";
        return FcWeightsLayout::NK;
    };

    // Eligible: f16 activations with static K, no bias (or M == 1 with bias).
    EXPECT_EQ(run_convert(ov::element::f16, {-1, 128}, ov::element::f16, false), FcWeightsLayout::GNK);
    EXPECT_EQ(run_convert(ov::element::f16, {1, 128}, ov::element::f16, true), FcWeightsLayout::GNK);
    EXPECT_EQ(run_convert(ov::element::f16, {1, 1, 128}, ov::element::f32, true), FcWeightsLayout::GNK);

    // Ineligible for CM u2 FC -> must fall back to NK instead of emitting an un-executable GNK FC.
    EXPECT_EQ(run_convert(ov::element::f32, {-1, 128}, ov::element::f32, false), FcWeightsLayout::NK);
    EXPECT_EQ(run_convert(ov::element::f16, {-1, -1}, ov::element::f16, false), FcWeightsLayout::NK);
    EXPECT_EQ(run_convert(ov::element::f16, {16, 128}, ov::element::f16, true), FcWeightsLayout::NK);
    EXPECT_EQ(run_convert(ov::element::f16, {-1, 128}, ov::element::f16, true), FcWeightsLayout::NK);
}

// Reproducer for Finding 1b:
// prepare_primitive_fusing must not fuse a [1, N] bias (when M != 1) or an unsupported activation / eltwise / quantize
// post-op into a GNK FC: since OCL and oneDNN reject GNK, any fusion rejected by woq_u2_epilogue or
// woq_u2_check_epi_operand leaves the GNK FC with zero supported implementations.
// The guard under test is compiled only with OV_GPU_WITH_CM, so this needs a CM build.
TEST(smoke_fully_connected_cm_woq_u2_regression, gnk_prepare_primitive_fusing_guards_unsupported_epilogues) {
    auto& engine = get_test_engine();
    const int64_t G = 2, N = 64, gs = 64, K = G * gs;

    auto run_fusing = [&](const ov::PartialShape& in_ps, const std::function<void(topology&)>& add_post) {
        topology topo(input_layout("input", layout{in_ps, data_types::f16, format::bfyx}));
        topo.add(data("weights", engine.allocate_memory({ov::PartialShape{G, N, gs}, data_types::u2, format::bfyx})));
        topo.add(data("scale", engine.allocate_memory({ov::PartialShape{G, N}, data_types::f16, format::bfyx})));
        topo.add(data("zp", engine.allocate_memory({ov::PartialShape{G, N}, data_types::u8, format::bfyx})));
        topo.add(fully_connected("fc",
                                 input_info("input"),
                                 "weights",
                                 "",
                                 "scale",
                                 "zp",
                                 data_types::f16,
                                 in_ps.size(),
                                 3,
                                 true,
                                 false,
                                 false,
                                 FcWeightsLayout::GNK));
        add_post(topo);

        auto config = get_test_default_config(engine);
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        config.set_property(ov::intel_gpu::optimize_data(true));
        auto prog = program::build_program(engine, topo, config, false, true);
        program_wrapper::apply_opt_pass<prepare_quantization>(*prog);
        program_wrapper::apply_opt_pass<prepare_primitive_fusing>(*prog);
        for (auto* n : prog->get_processing_order()) {
            if (n->is_type<fully_connected>()) {
                n->get_output_layouts(false);
                const auto& fc_node = n->as<fully_connected>();
                const auto epi = ov::intel_gpu::cm::woq_u2_epilogue(fc_node.get_fused_primitives(), fc_node.bias_term());
                EXPECT_TRUE(epi.ok()) << "Unsupported epilogue fused into GNK FC: " << epi.error;
                if (epi.ok() && epi.dep >= 0) {
                    const auto why =
                        ov::intel_gpu::cm::woq_u2_check_epi_operand(fc_node.get_input_layout(static_cast<size_t>(epi.dep)), fc_node.get_output_layout(0), N);
                    EXPECT_TRUE(why.empty()) << "Invalid epilogue operand fused into GNK FC: " << why;
                }
                return std::make_pair(fc_node.bias_term(), fc_node.get_fused_primitives().size());
            }
        }
        ADD_FAILURE() << "fully_connected node not found";
        return std::make_pair(false, size_t(0));
    };

    // 1. Constant [1, N] bias: fused only when static M == 1; kept unfused for static M > 1 and dynamic M.
    {
        SCOPED_TRACE("M=1 bias");
        const auto [has_bias, fused_cnt] = run_fusing({1, K}, [&](topology& t) {
            t.add(data("bias", engine.allocate_memory({ov::PartialShape{1, N}, data_types::f16, format::bfyx})));
            t.add(eltwise("add_bias", {input_info("fc"), input_info("bias")}, eltwise_mode::sum));
            t.add(reorder("out", input_info("add_bias"), format::bfyx, data_types::f32));
        });
        EXPECT_TRUE(has_bias);
        EXPECT_EQ(fused_cnt, size_t(0));
    }
    {
        SCOPED_TRACE("M=16 bias");
        const auto [has_bias, fused_cnt] = run_fusing({16, K}, [&](topology& t) {
            t.add(data("bias", engine.allocate_memory({ov::PartialShape{1, N}, data_types::f16, format::bfyx})));
            t.add(eltwise("add_bias", {input_info("fc"), input_info("bias")}, eltwise_mode::sum));
            t.add(reorder("out", input_info("add_bias"), format::bfyx, data_types::f32));
        });
        EXPECT_FALSE(has_bias);
        EXPECT_EQ(fused_cnt, size_t(0));
    }
    {
        SCOPED_TRACE("dynamic M bias");
        const auto [has_bias, fused_cnt] = run_fusing({-1, K}, [&](topology& t) {
            t.add(data("bias", engine.allocate_memory({ov::PartialShape{1, N}, data_types::f16, format::bfyx})));
            t.add(eltwise("add_bias", {input_info("fc"), input_info("bias")}, eltwise_mode::sum));
            t.add(reorder("out", input_info("add_bias"), format::bfyx, data_types::f32));
        });
        EXPECT_FALSE(has_bias);
        EXPECT_EQ(fused_cnt, size_t(0));
    }

    // 2. Unsupported activations: relu, standalone swish, and swish followed by a 1-row prod when M > 1.
    {
        SCOPED_TRACE("relu");
        const auto [has_bias, fused_cnt] = run_fusing({16, K}, [&](topology& t) {
            t.add(activation("relu", input_info("fc"), activation_func::relu));
            t.add(reorder("out", input_info("relu"), format::bfyx, data_types::f32));
        });
        EXPECT_EQ(fused_cnt, size_t(0));
    }
    {
        SCOPED_TRACE("standalone swish");
        const auto [has_bias, fused_cnt] = run_fusing({16, K}, [&](topology& t) {
            t.add(activation("swish", input_info("fc"), activation_func::swish, {1.0f, 0.0f}));
            t.add(reorder("out", input_info("swish"), format::bfyx, data_types::f32));
        });
        EXPECT_EQ(fused_cnt, size_t(0));
    }
    {
        SCOPED_TRACE("swish + 1-row prod at M=16");
        const auto [has_bias, fused_cnt] = run_fusing({16, K}, [&](topology& t) {
            t.add(input_layout("gate", layout{ov::PartialShape{1, N}, data_types::f16, format::bfyx}));
            t.add(activation("swish", input_info("fc"), activation_func::swish, {1.0f, 0.0f}));
            t.add(eltwise("prod", {input_info("swish"), input_info("gate")}, eltwise_mode::prod));
            t.add(reorder("out", input_info("prod"), format::bfyx, data_types::f32));
        });
        EXPECT_EQ(fused_cnt, size_t(0));
    }
    {
        SCOPED_TRACE("valid SwiGLU at M=16");
        const auto [has_bias, fused_cnt] = run_fusing({16, K}, [&](topology& t) {
            t.add(input_layout("gate", layout{ov::PartialShape{16, N}, data_types::f16, format::bfyx}));
            t.add(activation("swish", input_info("fc"), activation_func::swish, {1.0f, 0.0f}));
            t.add(eltwise("prod", {input_info("swish"), input_info("gate")}, eltwise_mode::prod));
            t.add(reorder("out", input_info("prod"), format::bfyx, data_types::f32));
        });
        EXPECT_EQ(fused_cnt, size_t(2));
    }

    // 3. Unsupported eltwise modes / chained eltwises: standalone prod, sub, and sum + sum.
    {
        SCOPED_TRACE("standalone prod");
        const auto [has_bias, fused_cnt] = run_fusing({-1, K}, [&](topology& t) {
            t.add(input_layout("mul_in", layout{ov::PartialShape{-1, N}, data_types::f16, format::bfyx}));
            t.add(eltwise("mul", {input_info("fc"), input_info("mul_in")}, eltwise_mode::prod));
            t.add(reorder("out", input_info("mul"), format::bfyx, data_types::f32));
        });
        EXPECT_EQ(fused_cnt, size_t(0));
    }
    {
        SCOPED_TRACE("sum + sum");
        const auto [has_bias, fused_cnt] = run_fusing({16, K}, [&](topology& t) {
            t.add(input_layout("s1", layout{ov::PartialShape{16, N}, data_types::f16, format::bfyx}));
            t.add(input_layout("s2", layout{ov::PartialShape{16, N}, data_types::f16, format::bfyx}));
            t.add(eltwise("sum1", {input_info("fc"), input_info("s1")}, eltwise_mode::sum));
            t.add(eltwise("sum2", {input_info("sum1"), input_info("s2")}, eltwise_mode::sum));
            t.add(reorder("out", input_info("sum2"), format::bfyx, data_types::f32));
        });
        EXPECT_EQ(fused_cnt, size_t(1));
    }
}

// Reproducer for Finding 2:
// When a u2 FC does not select CM (e.g. NK weights in production), select_preferred_formats inserts the deferred
// fbyx reorder on scale/zp after select_formats_for(fc_node). It must update fc_node's preferred_input_fmt for
// scale/zp to fbyx so reorder_inputs does not insert a reverse fbyx -> bfyx reorder when scale/zp is in data_flow.
TEST(smoke_fully_connected_woq_u2_regression, deferred_reorder_data_flow_scale_zp_keeps_fbyx_and_matches_ref) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad)
        GTEST_SKIP();

    const NkDisabledScope nk_off;
    const int64_t M = 4, K = 128, N = 64, G = K / 64;
    auto input_mem = engine.allocate_memory({ov::PartialShape{M, K}, data_types::f16, format::bfyx});
    auto weights_mem = engine.allocate_memory({ov::PartialShape{N, K}, data_types::u2, format::bfyx});
    auto scale_mem = engine.allocate_memory({ov::PartialShape{N, G}, data_types::f16, format::bfyx});
    auto zp_mem = engine.allocate_memory({ov::PartialShape{N, G}, data_types::u8, format::bfyx});

    set_values(input_mem, std::vector<ov::float16>(M * K, ov::float16(1.0f)));
    set_values(weights_mem, std::vector<uint8_t>(N * K / 4, 0x55));
    std::vector<ov::float16> scale_vals(N * G);
    for (int64_t n = 0; n < N; ++n) {
        scale_vals[n * G + 0] = ov::float16(1.0f);
        scale_vals[n * G + 1] = ov::float16(10.0f);
    }
    set_values(scale_mem, scale_vals);
    set_values(zp_mem, std::vector<uint8_t>(N * G, 0));

    topology topo(input_layout("input", input_mem->get_layout()),
                  data("weights", weights_mem),
                  input_layout("scale", scale_mem->get_layout()),
                  input_layout("zp", zp_mem->get_layout()),
                  fully_connected("fc", input_info("input"), "weights", "", "scale", "zp", data_types::f32, 2, 2, true, true, true));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_user_property(ov::hint::dynamic_quantization_group_size(0));
    network net(engine, topo, config);
    const auto& fc_node = net.get_program()->get_node("fc");
    EXPECT_EQ(fc_node.get_preferred_input_fmt(2), format::fbyx);
    EXPECT_EQ(fc_node.get_preferred_input_fmt(3), format::fbyx);
    EXPECT_EQ(fc_node.get_input_layout(2).format, format::fbyx);
    EXPECT_EQ(fc_node.get_input_layout(3).format, format::fbyx);

    net.set_input_data("input", input_mem);
    net.set_input_data("scale", scale_mem);
    net.set_input_data("zp", zp_mem);
    auto outputs = net.execute();
    auto out_mem = outputs.at("fc").get_memory();
    cldnn::mem_lock<float, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
    for (int64_t i = 0; i < M * N; ++i) {
        ASSERT_NEAR(out_ptr[i], 704.0f, 1e-1f) << "index " << i << " (row " << i / N << ", col " << i % N << ")";
    }
}

// Reproducer for Findings 3 & 5:
// woq_u2_check_epi_operand must reject transposed planar formats (fbyx, byfx, yxfb), and
// validate_node must reject FCs with a fused Hadamard input transform (hadamard_block != 0).
TEST(smoke_fully_connected_woq_u2_regression, epi_format_and_hadamard_guards) {
    EXPECT_FALSE(woq_u2_nk_enabled_for_tests()) << "NK test opt-in must not be enabled globally at static init";
    constexpr int64_t N = 64, K = 128, G = K / 64;
    using ov::intel_gpu::cm::woq_u2_check_epi_operand;
    const layout out_bfyx{ov::PartialShape{4, N}, data_types::f16, format::bfyx};
    EXPECT_TRUE(woq_u2_check_epi_operand(out_bfyx, out_bfyx, N).empty());
    EXPECT_FALSE(woq_u2_check_epi_operand(layout{ov::PartialShape{4, N}, data_types::f16, format::fbyx}, out_bfyx, N).empty());
    EXPECT_FALSE(woq_u2_check_epi_operand(layout{ov::PartialShape{4, N}, data_types::f16, format::byfx}, out_bfyx, N).empty());
    EXPECT_FALSE(woq_u2_check_epi_operand(layout{ov::PartialShape{4, N}, data_types::f16, format::yxfb}, out_bfyx, N).empty());

    auto& engine = get_test_engine();
    topology topo(input_layout("input", layout{ov::PartialShape{16, K}, data_types::f16, format::bfyx}));
    topo.add(data("weights", engine.allocate_memory({ov::PartialShape{G, N, 64}, data_types::u2, format::bfyx})));
    topo.add(data("scale", engine.allocate_memory({ov::PartialShape{G, N}, data_types::f16, format::bfyx})));
    topo.add(data("zp", engine.allocate_memory({ov::PartialShape{G, N}, data_types::u8, format::bfyx})));
    auto fc_prim = fully_connected("fc", input_info("input"), "weights", "", "scale", "zp", data_types::f16, 2, 3, true, false, false, FcWeightsLayout::GNK);
    fc_prim.hadamard_block = 1024;
    topo.add(fc_prim);

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    auto prog = program::build_program(engine, topo, config, false, true);
    auto& fc = prog->get_node("fc").as<fully_connected>();
    fc.get_output_layouts(false);
    EXPECT_FALSE(ov::intel_gpu::cm::FullyConnectedWoqU2ImplementationManager::validate_node(fc, true, false));
}

// Reproducer for GNK runtime epilogue broadcast unfusing:
// A dynamic GNK FC with a fused epilogue has no fallback FC implementation when support_shapes() rejects a
// runtime broadcast operand; primitive_inst::is_valid_fusion() must return false so the node executes via
// _unfused_subgraph (running the GNK FC on CM and the broadcasting eltwise separately).
TEST(smoke_fully_connected_cm_woq_u2_regression, gnk_runtime_epilogue_broadcast_unfuses_and_matches_ref) {
    auto& engine = get_test_engine();
    if (!cm_woq_u2_supported(engine))
        GTEST_SKIP() << "CM u2 FC requires Xe2 / Xe3 with CM JIT support and >= 96 KB SLM";

    const NkDisabledScope nk_off;
    const int64_t K = 128, N = 64;
    tests::random_generator rg(GET_SUITE_NAME);
    const auto w = make_weights(engine, K, N, ZpKind::tensor_u8, rg, 91);
    const auto gnk = make_gnk_buffers(engine, w);

    topology topo(input_layout("input", layout{ov::PartialShape{-1, -1, K}, data_types::f16, format::bfyx}));
    topo.add(data("weights", gnk.weights));
    topo.add(data("scale", gnk.scale));
    topo.add(data("zp", gnk.zp));
    topo.add(fully_connected("fc_prim", input_info("input"), "weights", "", "scale", "zp", data_types::f32, 3, 3, true, false, false, FcWeightsLayout::GNK));
    topo.add(input_layout("epi", layout{ov::PartialShape{-1, -1, N}, data_types::f32, format::bfyx}));
    topo.add(eltwise("post", input_info("fc_prim"), input_info("epi"), eltwise_mode::sum));
    topo.add(reorder("out", input_info("post"), format::bfyx, data_types::f32));

    auto config = get_test_default_config(engine);
    config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    config.set_property(ov::intel_gpu::optimize_data(true));
    config.set_user_property(ov::hint::dynamic_quantization_group_size(0));
    network::ptr net = get_network(engine, topo, config, get_test_stream_ptr(), false);

    auto run_step = [&](int64_t B, int64_t S, bool broadcast_epi) {
        const int64_t M = B * S;
        const auto a = random_activations(static_cast<size_t>(M * K), static_cast<uint64_t>(M * 101 + 7));
        auto in_mem = engine.allocate_memory({ov::PartialShape{B, S, K}, data_types::f16, format::bfyx});
        set_values(in_mem, a);
        net->set_input_data("input", in_mem);

        const ov::PartialShape epi_shape = broadcast_epi ? ov::PartialShape{1, 1, N} : ov::PartialShape{B, S, N};
        std::vector<float> epi_v(static_cast<size_t>(ov::shape_size(epi_shape.to_shape())), 0.25f);
        auto epi_mem = engine.allocate_memory({epi_shape, data_types::f32, format::bfyx});
        set_values(epi_mem, epi_v);
        net->set_input_data("epi", epi_mem);

        auto outputs = net->execute();
        HostEpi he{Epi::add, &epi_v, broadcast_epi};
        check_rows(outputs.at("out").get_memory(), M, a, all_rows(M), w, true, he);
    };

    ASSERT_NO_FATAL_FAILURE(run_step(2, 5, false));
    ASSERT_NO_FATAL_FAILURE(run_step(2, 5, true));
    run_step(2, 8, true);
}

}  // namespace
