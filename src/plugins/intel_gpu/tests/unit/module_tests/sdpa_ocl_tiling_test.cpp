// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Host-only checks of sdpa_ocl_describe_tiling(), the base tilings supported() admits head sizes with: their invariants
// and device limits, a tiling for every head on xe_hpg, and the head bounds. No device is needed; the tiling is a pure
// function of the arch.

#include <gtest/gtest.h>

#include <cstdlib>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "test_utils.h"
#ifdef ENABLE_ONEDNN_FOR_GPU
#    include "impls/ocl_v2/sdpa/sdpa_ocl_hpg.hpp"
#endif

#ifdef ENABLE_ONEDNN_FOR_GPU
namespace {
using cldnn::device_type;
using cldnn::gpu_arch;
using namespace ov::intel_gpu::ocl;

const std::vector<size_t> kHeads = {32, 40, 48, 64, 72, 80, 96, 112, 128, 160, 192, 256, 320, 384, 448, 512};

size_t pow2_ceil(size_t h) {
    size_t d = 32;
    while (d < h)
        d *= 2;
    return d;
}

// The tiling invariants ("Tiling" in docs/sdpa_ocl.md), checked per subgroup independently of solve_sv_split(), and the
// device limits: max_slm_bytes of local memory, per-GRF max work-items per group, and exact head-size / GRF metadata.
void expect_valid_tiling(gpu_arch arch, const SDPAOclTilingInfo& t, size_t k_head, size_t v_head, size_t max_slm_bytes) {
    const size_t vd_max = pow2_ceil(v_head);
    EXPECT_EQ(t.k_head_size, k_head);
    EXPECT_EQ(t.v_head_size, v_head);
    EXPECT_EQ(t.sg_per_wg, t.kq_sg_per_wg_keys * t.kq_sg_per_wg_queries);
    EXPECT_EQ(t.sv_sg_per_wg_values * t.sv_sg_per_wg_scores, t.sg_per_wg) << "S*V must use exactly the KQ subgroups";
    EXPECT_EQ(static_cast<size_t>(t.sv_sg_tile_values * t.sv_sg_per_wg_values), vd_max);
    EXPECT_EQ(t.sv_sg_tile_scores * t.sv_sg_per_wg_scores, t.kq_wg_tile_queries);
    EXPECT_EQ(t.sv_sg_tile_values % t.subgroup_size, 0);
    EXPECT_EQ(t.sv_sg_tile_scores % 8, 0);
    for (int sg = 0; sg < t.sg_per_wg; sg++) {  // alpha[] nesting, every subgroup
        const int j0_kq = (sg / t.kq_sg_per_wg_keys) * t.kq_sg_tile_queries;
        const int i0_sv = (sg / t.sv_sg_per_wg_values) * t.sv_sg_tile_scores;
        EXPECT_GE(i0_sv, j0_kq) << "sg " << sg;
        EXPECT_LT(i0_sv + t.sv_sg_tile_scores - 1 - j0_kq, t.kq_sg_tile_queries) << "sg " << sg;
    }
    EXPECT_TRUE(sdpa_ocl_supports_grf_mode(arch, t.grf_mode));
    EXPECT_EQ(t.grf_count, static_cast<int>(t.grf_mode));
    EXPECT_TRUE(t.grf_count == 128 || t.grf_count == 256 || t.grf_count == 512);
    EXPECT_EQ((t.flags & 1U) != 0U, t.grf_mode != SDPAOclGrfMode::grf_128);
    EXPECT_EQ(t.max_wg_size, sdpa_ocl_max_wg_size(arch, t.grf_mode));
    EXPECT_EQ(t.wg_size, t.sg_per_wg * t.subgroup_size);
    EXPECT_LE(static_cast<size_t>(t.wg_size), t.max_wg_size);
    EXPECT_LE(t.wg_size, 1024);
    EXPECT_LE(t.slm_bytes, max_slm_bytes);
    EXPECT_TRUE(sdpa_ocl_tiling_fits_device(arch, k_head, t));
}
}  // namespace

// The Xe2+ table rows (SG16, 128 KiB local memory). Their S*V split is written by hand, and solve_tiling() does not
// re-derive it when k == v.
TEST(SdpaOclTiling, Xe2TableRowsAreValid) {
    for (const auto arch : {gpu_arch::xe2, gpu_arch::xe3, gpu_arch::xe3p}) {
        for (const auto dev_type : {device_type::integrated_gpu, device_type::discrete_gpu}) {
            for (const auto h : kHeads) {
                SCOPED_TRACE("arch " + std::to_string(static_cast<int>(arch)) + " dev " + std::to_string(static_cast<int>(dev_type)) + " head " +
                             std::to_string(h));
                SDPAOclTilingInfo t;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(arch, h, h, t, dev_type));
                EXPECT_EQ(t.subgroup_size, 16);
                EXPECT_EQ(t.dev_type, dev_type);
                EXPECT_EQ(t.tuned_arch, sdpa_ocl_get_tuned_arch(arch, dev_type));
                EXPECT_EQ(t.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(t.grf_count, 128);
                EXPECT_EQ(t.max_wg_size, 1024u);
                expect_valid_tiling(arch, t, h, h, 128u * 1024);
            }
        }
    }
}

// xe_hpg (SG8, 64 KiB local memory): every head with k == v has a tiling, so supported() does not refuse it, and every
// pair that has one is valid.
TEST(SdpaOclTiling, XeHpgCoversEveryHead) {
    for (const auto k : kHeads) {
        for (const auto v : kHeads) {
            SCOPED_TRACE("xe_hpg k " + std::to_string(k) + " v " + std::to_string(v));
            SDPAOclTilingInfo t;
            const bool ok = sdpa_ocl_describe_tiling(gpu_arch::xe_hpg, k, v, t, device_type::discrete_gpu);
            if (k == v) {
                ASSERT_TRUE(ok);
            }
            if (!ok)
                continue;
            EXPECT_EQ(t.subgroup_size, 8);
            EXPECT_EQ(t.tuned_arch, SDPAOclTunedArch::none);
            EXPECT_EQ(t.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(t.grf_count, 256);
            EXPECT_EQ(t.max_wg_size, 512u);
            expect_valid_tiling(gpu_arch::xe_hpg, t, k, v, 64u * 1024);
        }
    }
}

namespace {
bool same_tiling(const SDPAOclTilingInfo& a, const SDPAOclTilingInfo& b) {
    return a.subgroup_size == b.subgroup_size && a.sg_per_wg == b.sg_per_wg && a.wg_size == b.wg_size && a.kq_sg_tile_keys == b.kq_sg_tile_keys &&
           a.kq_sg_tile_queries == b.kq_sg_tile_queries && a.kq_sg_per_wg_keys == b.kq_sg_per_wg_keys && a.kq_sg_per_wg_queries == b.kq_sg_per_wg_queries &&
           a.sv_sg_tile_values == b.sv_sg_tile_values && a.sv_sg_tile_scores == b.sv_sg_tile_scores && a.sv_sg_per_wg_values == b.sv_sg_per_wg_values &&
           a.sv_sg_per_wg_scores == b.sv_sg_per_wg_scores && a.slm_bytes == b.slm_bytes && a.flags == b.flags && a.wide_reads == b.wide_reads &&
           a.k_head_size == b.k_head_size && a.v_head_size == b.v_head_size && a.max_wg_size == b.max_wg_size && a.grf_mode == b.grf_mode &&
           a.grf_count == b.grf_count;
}

std::string describe(const SDPAOclTilingRequest& r) {
    return "stage " + std::to_string(static_cast<int>(r.stage)) + " head " + std::to_string(r.k_head_size) + "/" + std::to_string(r.v_head_size) +
           " few_heads " + std::to_string(r.few_heads) + " many_heads " + std::to_string(r.many_heads) + " static " +
           std::to_string(!r.shape_agnostic) + " f16 " + std::to_string(r.f16_qkv) + " mask " + std::to_string(r.mask_input) + " i8pc " +
           std::to_string(r.i8_per_channel_kv) + " u4pc " + std::to_string(r.u4_per_channel_kv) + " vT " + std::to_string(r.v_transposed);
}

// Every stage at heads 64-512, with the inputs the plain-SDPA tilings read (cache, mask, V order, a static shape the
// mirror tile takes).
std::vector<SDPAOclTilingRequest> stage_requests() {
    std::vector<SDPAOclTilingRequest> out;
    for (const size_t h : {64, 96, 128, 256, 512}) {
        SDPAOclTilingRequest r;
        r.k_head_size = h;
        r.v_head_size = h;
        r.stage = SDPAOclTilingStage::pa_prefill;
        out.push_back(r);
        for (const int heads : {0, 1, 2}) {  // neither, few_heads, many_heads (exclusive)
            r.stage = SDPAOclTilingStage::pa_mixed;
            r.few_heads = heads == 1;
            r.many_heads = heads == 2;
            out.push_back(r);
        }
        r.few_heads = false;
        r.many_heads = false;
        for (const auto stage : {SDPAOclTilingStage::plain_prefill, SDPAOclTilingStage::plain_decode}) {
            r.stage = stage;
            for (int kv = 0; kv < 3; kv++) {  // f16, per-channel i8, per-channel u4
                r.f16_qkv = kv == 0;
                r.i8_per_channel_kv = kv == 1;
                r.u4_per_channel_kv = kv == 2;
                for (const bool mask : {false, true}) {
                    for (const bool vt : {false, true}) {
                        r.mask_input = mask;
                        r.v_transposed = vt;
                        r.shape_agnostic = true;
                        out.push_back(r);
                        if (stage == SDPAOclTilingStage::plain_prefill) {
                            r.shape_agnostic = false;
                            r.q_len = 1024;
                            r.n_keys = 4096;
                            out.push_back(r);
                        }
                    }
                }
            }
        }
    }
    return out;
}

// The requests Xe3 has a setting of its own for ("Tuning by arch" in the docs): plain SDPA at d_max 128, f16 PREFILL
// (except where the mirror tile takes it) and the f16 / per-channel i8 decode.
bool xe3_has_own_setting(const SDPAOclTilingRequest& r) {
    if (pow2_ceil(r.k_head_size) != 128 || pow2_ceil(r.v_head_size) != 128) {
        return false;
    }
    if (r.stage == SDPAOclTilingStage::plain_prefill) {
        return r.f16_qkv && r.shape_agnostic;
    }
    return r.stage == SDPAOclTilingStage::plain_decode && (r.f16_qkv || r.i8_per_channel_kv);
}

// Discrete Xe3p overrides PA PREFILL at exact K/V head sizes 64 (unless SDPA_OCL_XE3P_PA_D64=0 when getenv switches
// are compiled in), 96, 128 and 256 (unless SDPA_OCL_XE3P_PA_D256=0 when getenv switches are compiled in), PA MIXED at
// exact K/V head sizes 96 (unless SDPA_OCL_XE3P_MIXED_D96=0 when getenv switches are compiled in), 128 (unless
// SDPA_OCL_XE3P_MIXED_D128=0 when getenv switches are compiled in) and 256 (unless SDPA_OCL_XE3P_MIXED_D256=0 when
// getenv switches are compiled in), plus plain SDPA
// PREFILL at exact K/V head sizes 64 (unless SDPA_OCL_XE3P_PLAIN_D64=0 when getenv switches are compiled in), 96
// (unless SDPA_OCL_XE3P_PLAIN_D96=0 when getenv switches are compiled in), unmasked 128 (!r.mask_input, unless
// SDPA_OCL_XE3P_PLAIN_D128=0 when getenv switches are compiled in) and 256 (unless SDPA_OCL_XE3P_PLAIN_D256=0 when
// getenv switches are compiled in) with f16 Q/K/V; every other stage (including PA MIXED d=64/512), head size
// and masked plain d=128 request falls through to Xe3.
bool xe3p_discrete_has_own_setting(const SDPAOclTilingRequest& r) {
    if (r.k_head_size != r.v_head_size) {
        return false;
    }
    if (r.stage == SDPAOclTilingStage::pa_prefill) {
        return r.k_head_size == 64 || r.k_head_size == 96 || r.k_head_size == 128 || r.k_head_size == 256;
    }
    if (r.stage == SDPAOclTilingStage::pa_mixed) {
        return r.k_head_size == 96 || r.k_head_size == 128 || r.k_head_size == 256;
    }
    return r.stage == SDPAOclTilingStage::plain_prefill &&
           (r.k_head_size == 64 || r.k_head_size == 96 || (r.k_head_size == 128 && !r.mask_input) || r.k_head_size == 256) &&
           r.f16_qkv && !r.i8_per_channel_kv && !r.u4_per_channel_kv;
}

bool xe3p_has_own_setting(const SDPAOclTilingRequest& r) {
    const size_t d_max = pow2_ceil(r.k_head_size);
    if (pow2_ceil(r.v_head_size) != d_max) {
        return false;
    }
    if (r.stage == SDPAOclTilingStage::pa_prefill) {
        return d_max == 128 || d_max == 256 || d_max == 512;
    }
    return r.stage == SDPAOclTilingStage::pa_mixed &&
           (d_max == 256 || d_max == 512 || ((d_max == 64 || d_max == 128) && r.many_heads));
}

void set_test_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

void unset_test_env_var(const char* name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    ::unsetenv(name);
#endif
}

struct scoped_test_env_var {
    explicit scoped_test_env_var(const char* name, std::optional<std::string> value = std::nullopt) : m_name(name) {
        if (const char* prev = std::getenv(name)) {
            m_prev = prev;
        }
        if (value.has_value()) {
            set_test_env_var(m_name.c_str(), value->c_str());
        } else {
            unset_test_env_var(m_name.c_str());
        }
    }
    ~scoped_test_env_var() {
        if (m_prev.has_value()) {
            set_test_env_var(m_name.c_str(), m_prev->c_str());
        } else {
            unset_test_env_var(m_name.c_str());
        }
    }
    scoped_test_env_var(const scoped_test_env_var&) = delete;
    scoped_test_env_var& operator=(const scoped_test_env_var&) = delete;

private:
    std::string m_name;
    std::optional<std::string> m_prev;
};
}  // namespace

// Integrated Xe3p takes the generic xe3p tier; discrete Xe3p takes a more-specific CRI tier first.
TEST(SdpaOclTiling, TunedArchSeparatesDiscreteXe3pFromGenericXe3p) {
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::unknown, device_type::discrete_gpu), SDPAOclTunedArch::none);
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::xe_hpg, device_type::discrete_gpu), SDPAOclTunedArch::none);
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::xe_hpc, device_type::discrete_gpu), SDPAOclTunedArch::xe2);
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::xe2, device_type::integrated_gpu), SDPAOclTunedArch::xe2);
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::xe2, device_type::discrete_gpu), SDPAOclTunedArch::xe2);
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::xe3, device_type::integrated_gpu), SDPAOclTunedArch::xe3);
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::xe3, device_type::discrete_gpu), SDPAOclTunedArch::xe3);
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::xe3p), SDPAOclTunedArch::xe3p);
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::xe3p, device_type::integrated_gpu), SDPAOclTunedArch::xe3p);
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(gpu_arch::xe3p, device_type::discrete_gpu), SDPAOclTunedArch::xe3p_discrete);

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(cri), SDPAOclTunedArch::xe3p_discrete);

    cldnn::device_info xe3p_igpu{};
    xe3p_igpu.arch = gpu_arch::xe3p;
    xe3p_igpu.dev_type = device_type::integrated_gpu;
    EXPECT_EQ(sdpa_ocl_get_tuned_arch(xe3p_igpu), SDPAOclTunedArch::xe3p);
}

// Integrated xe3p remains on tuned_arch::xe3 across every stage; discrete xe3p diverges from xe3 only at PA PREFILL
// d=64, d=96, d=128, d=256 (16 subgroups, 512 GRF), PA MIXED d=96, d=128, d=256 (16 subgroups, 128 GRF), and f16 plain
// SDPA PREFILL d=64, d=96, unmasked d=128, d=256 (16 subgroups, 512 GRF), and falls back identically to xe3 everywhere
// else (including PA MIXED d=64/512 and masked f16 plain SDPA PREFILL d=128).
TEST(SdpaOclTiling, LaterArchesTakeXe3Tilings) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3_dgpu_dev{};
    xe3_dgpu_dev.arch = gpu_arch::xe3;
    xe3_dgpu_dev.dev_type = device_type::discrete_gpu;

    size_t own = 0;
    for (const auto& r : stage_requests()) {
        SCOPED_TRACE(describe(r));
        SDPAOclTilingInfo xe3, xe3_dgpu, xe3p_igpu, xe3p_dgpu;
        const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, r, xe3);
        ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(xe3_dgpu_dev, r, xe3_dgpu));
        ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(gpu_arch::xe3p, r, xe3p_igpu));
        ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, r, xe3p_dgpu));
        if (ok3) {
            EXPECT_EQ(xe3_dgpu.dev_type, device_type::discrete_gpu);
            EXPECT_EQ(xe3_dgpu.tuned_arch, SDPAOclTunedArch::xe3);
            EXPECT_TRUE(same_tiling(xe3, xe3_dgpu));
            EXPECT_EQ(xe3p_igpu.dev_type, device_type::integrated_gpu);
            EXPECT_EQ(xe3p_igpu.tuned_arch, SDPAOclTunedArch::xe3p);
            EXPECT_EQ(xe3p_dgpu.dev_type, device_type::discrete_gpu);
            EXPECT_EQ(xe3p_dgpu.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
            EXPECT_NE(xe3p_dgpu.tuned_arch, xe3p_igpu.tuned_arch);
            const bool generic_xe3p_own = xe3p_has_own_setting(r);
            if (generic_xe3p_own) {
                EXPECT_FALSE(same_tiling(xe3, xe3p_igpu));
                EXPECT_NE(xe3p_igpu.flags & (1U << 11), 0U);
                EXPECT_LE(xe3p_igpu.sg_per_wg, 16);
            } else {
                EXPECT_TRUE(same_tiling(xe3, xe3p_igpu));
            }
            if (xe3p_discrete_has_own_setting(r)) {
                own++;
                const bool is_mixed = r.stage == SDPAOclTilingStage::pa_mixed;
                const bool is_d64 = r.k_head_size == 64;
                const bool is_d256 = r.k_head_size == 256;
                const bool is_plain = r.stage == SDPAOclTilingStage::plain_prefill;
                EXPECT_FALSE(same_tiling(xe3, xe3p_dgpu));
                EXPECT_EQ(xe3p_dgpu.sg_per_wg, 16);
                EXPECT_EQ(xe3p_dgpu.wg_size, 256);
                if (is_mixed) {
                    const bool mixed_few_256 = is_d256 && r.few_heads;
                    EXPECT_EQ(xe3p_dgpu.max_wg_size, 1024u);
                    EXPECT_EQ(xe3p_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
                    EXPECT_EQ(xe3p_dgpu.grf_count, 128);
                    EXPECT_EQ(xe3p_dgpu.kq_sg_tile_keys, 16);
                    EXPECT_EQ(xe3p_dgpu.kq_sg_tile_queries, 32);
                    EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_keys, mixed_few_256 ? 16 : 8);
                    EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_queries, mixed_few_256 ? 1 : 2);
                    EXPECT_EQ(xe3p_dgpu.kq_wg_tile_keys, mixed_few_256 ? 256 : 128);
                    EXPECT_EQ(xe3p_dgpu.kq_wg_tile_queries, mixed_few_256 ? 32 : 64);
                    EXPECT_EQ(xe3p_dgpu.sv_sg_tile_values, (is_d256 && !r.few_heads) ? 32 : 16);
                    EXPECT_EQ(xe3p_dgpu.sv_sg_tile_scores, 32);
                    EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_values, mixed_few_256 ? 16 : 8);
                    EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_scores, mixed_few_256 ? 1 : 2);
                    EXPECT_EQ(xe3p_dgpu.slm_bytes, is_d256 ? (r.few_heads ? 34944u : 51456u) : 35072u);
                    EXPECT_EQ(xe3p_dgpu.flags, mixed_few_256 ? 0x30u : 0x70u);
                    EXPECT_EQ(xe3p_dgpu.wide_reads, 0);
                } else {
                    EXPECT_EQ(xe3p_dgpu.max_wg_size, 256u);
                    EXPECT_EQ(xe3p_dgpu.grf_mode, SDPAOclGrfMode::grf_512);
                    EXPECT_EQ(xe3p_dgpu.grf_count, 512);
                    EXPECT_EQ(xe3p_dgpu.kq_sg_tile_keys, 32);
                    EXPECT_EQ(xe3p_dgpu.kq_sg_tile_queries, is_d256 ? 32 : 64);
                    EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_keys, 8);
                    EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_queries, 2);
                    EXPECT_EQ(xe3p_dgpu.kq_wg_tile_keys, 256);
                    EXPECT_EQ(xe3p_dgpu.kq_wg_tile_queries, is_d256 ? 64 : 128);
                    EXPECT_EQ(xe3p_dgpu.sv_sg_tile_values, is_d256 ? 32 : 16);
                    EXPECT_EQ(xe3p_dgpu.sv_sg_tile_scores, (is_d64 || is_d256) ? 32 : 64);
                    EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_values, is_d64 ? 4 : 8);
                    EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_scores, is_d64 ? 4 : 2);
                    EXPECT_EQ(xe3p_dgpu.slm_bytes, is_d64 ? 86528u : (is_d256 ? 67840u : 102912u));
                    EXPECT_EQ(xe3p_dgpu.flags, is_plain ? 0x887u : (xe3.flags | 0x800u));
                    EXPECT_EQ(xe3p_dgpu.wide_reads, (is_d64 && !is_plain) ? 5 : 1);
                }
            } else if (generic_xe3p_own) {
                EXPECT_TRUE(same_tiling(xe3p_igpu, xe3p_dgpu));
                EXPECT_FALSE(same_tiling(xe3, xe3p_dgpu));
            } else {
                EXPECT_TRUE(same_tiling(xe3, xe3p_dgpu));
            }
            expect_valid_tiling(gpu_arch::xe3, xe3_dgpu, r.k_head_size, r.v_head_size, 128u * 1024);
            expect_valid_tiling(gpu_arch::xe3p, xe3p_igpu, r.k_head_size, r.v_head_size, 128u * 1024);
            expect_valid_tiling(gpu_arch::xe3p, xe3p_dgpu, r.k_head_size, r.v_head_size, 128u * 1024);
        }
    }
    EXPECT_GT(own, 0u);
}

// Pin exact gating of the discrete Xe3p PA PREFILL d=64, d=96, d=128 and d=256 16-SG / 512-GRF tilings across all kHeads
// (leaving heads 32/40/48, 72/80/112, 160/192 and >=320 untouched), asymmetric head pairs, and d=128 generic / integrated /
// non-pa_prefill stages.
TEST(SdpaOclTiling, DiscreteXe3pPaPrefillD96AndD128) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    for (const auto h : kHeads) {
        SCOPED_TRACE("pa_prefill head " + std::to_string(h));
        SDPAOclTilingRequest r;
        r.stage = SDPAOclTilingStage::pa_prefill;
        r.k_head_size = h;
        r.v_head_size = h;

        SDPAOclTilingInfo xe2_dgpu, xe3_igpu, xe3_dgpu, xe3p_igpu, xe3p_dgpu;
        auto r_dgpu = r;
        r_dgpu.dev_type = device_type::discrete_gpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r_dgpu, xe2_dgpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r, xe3_igpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_dgpu, xe3_dgpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, r, xe3p_igpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r, xe3p_dgpu));

        EXPECT_TRUE(same_tiling(xe3_igpu, xe2_dgpu));
        EXPECT_TRUE(same_tiling(xe3_igpu, xe3_dgpu));
        if (xe3p_has_own_setting(r)) {
            EXPECT_FALSE(same_tiling(xe3_igpu, xe3p_igpu));
            EXPECT_NE(xe3p_igpu.flags & (1U << 11), 0U);
        } else {
            EXPECT_TRUE(same_tiling(xe3_igpu, xe3p_igpu));
        }
        expect_valid_tiling(gpu_arch::xe3p, xe3p_dgpu, h, h, 128u * 1024);

        if (h == 64) {
            // Generic (xe2/xe3) and integrated xe3p stay on the 16-SG / 256-GRF (16x64, 8x2) PA PREFILL tile.
            EXPECT_EQ(xe3p_igpu.sg_per_wg, 16);
            EXPECT_EQ(xe3p_igpu.wg_size, 256);
            EXPECT_EQ(xe3p_igpu.max_wg_size, 512u);
            EXPECT_EQ(xe3p_igpu.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(xe3p_igpu.grf_count, 256);
            EXPECT_EQ(xe3p_igpu.kq_sg_tile_keys, 16);
            EXPECT_EQ(xe3p_igpu.kq_sg_tile_queries, 64);
            EXPECT_EQ(xe3p_igpu.kq_sg_per_wg_keys, 8);
            EXPECT_EQ(xe3p_igpu.kq_sg_per_wg_queries, 2);
            EXPECT_EQ(xe3p_igpu.sv_sg_tile_values, 16);
            EXPECT_EQ(xe3p_igpu.sv_sg_tile_scores, 32);
            EXPECT_EQ(xe3p_igpu.sv_sg_per_wg_values, 4);
            EXPECT_EQ(xe3p_igpu.sv_sg_per_wg_scores, 4);
            EXPECT_EQ(xe3p_igpu.slm_bytes, 53760u);
            EXPECT_EQ(xe3p_igpu.flags, 0x17u);
            EXPECT_EQ(xe3p_igpu.wide_reads, 5);

            // Discrete xe3p takes the 16-SG / 512-GRF (32x64, 8x2) PA PREFILL tile with d=64 SV split and wide_reads=5.
            EXPECT_EQ(xe3p_dgpu.k_head_size, 64u);
            EXPECT_EQ(xe3p_dgpu.v_head_size, 64u);
            EXPECT_EQ(xe3p_dgpu.sg_per_wg, 16);
            EXPECT_EQ(xe3p_dgpu.wg_size, 256);
            EXPECT_EQ(xe3p_dgpu.max_wg_size, 256u);
            EXPECT_EQ(xe3p_dgpu.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_EQ(xe3p_dgpu.grf_count, 512);
            EXPECT_EQ(xe3p_dgpu.kq_sg_tile_keys, 32);
            EXPECT_EQ(xe3p_dgpu.kq_sg_tile_queries, 64);
            EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_keys, 8);
            EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_queries, 2);
            EXPECT_EQ(xe3p_dgpu.kq_wg_tile_keys, 256);
            EXPECT_EQ(xe3p_dgpu.kq_wg_tile_queries, 128);
            EXPECT_EQ(xe3p_dgpu.sv_sg_tile_values, 16);
            EXPECT_EQ(xe3p_dgpu.sv_sg_tile_scores, 32);
            EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_values, 4);
            EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_scores, 4);
            EXPECT_EQ(static_cast<size_t>(xe3p_dgpu.sv_sg_tile_values * xe3p_dgpu.sv_sg_per_wg_values), xe3p_dgpu.v_head_size);
            EXPECT_EQ(xe3p_dgpu.slm_bytes, 86528u);
            EXPECT_EQ(xe3p_dgpu.flags, 0x817u);
            EXPECT_EQ(xe3p_dgpu.wide_reads, 5);
            EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, xe3p_dgpu.grf_mode), " -cl-intel-512-GRF-per-thread");
        } else if (h == 96 || h == 128) {
            // Generic integrated Xe3p takes PR #41074's 16-SG / 512-GRF 32x32 tile.
            EXPECT_EQ(xe3p_igpu.sg_per_wg, 16);
            EXPECT_EQ(xe3p_igpu.wg_size, 256);
            EXPECT_EQ(xe3p_igpu.max_wg_size, 256u);
            EXPECT_EQ(xe3p_igpu.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_EQ(xe3p_igpu.grf_count, 512);
            EXPECT_EQ(xe3p_igpu.kq_sg_tile_keys, 32);
            EXPECT_EQ(xe3p_igpu.kq_sg_tile_queries, 32);
            EXPECT_EQ(xe3p_igpu.kq_sg_per_wg_keys, 4);
            EXPECT_EQ(xe3p_igpu.kq_sg_per_wg_queries, 4);
            EXPECT_EQ(xe3p_igpu.kq_wg_tile_keys, 128);
            EXPECT_EQ(xe3p_igpu.kq_wg_tile_queries, 128);
            EXPECT_NE(xe3p_igpu.flags & (1U << 11), 0U);
            EXPECT_EQ(xe3p_igpu.wide_reads, 1);

            // Discrete xe3p takes the 16-SG / 512-GRF (32x64, 8x2) PA PREFILL tile.
            EXPECT_EQ(xe3p_dgpu.k_head_size, h);
            EXPECT_EQ(xe3p_dgpu.v_head_size, h);
            EXPECT_EQ(xe3p_dgpu.sg_per_wg, 16);
            EXPECT_EQ(xe3p_dgpu.wg_size, 256);
            EXPECT_EQ(xe3p_dgpu.max_wg_size, 256u);
            EXPECT_EQ(xe3p_dgpu.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_EQ(xe3p_dgpu.grf_count, 512);
            EXPECT_EQ(xe3p_dgpu.kq_sg_tile_keys, 32);
            EXPECT_EQ(xe3p_dgpu.kq_sg_tile_queries, 64);
            EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_keys, 8);
            EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_queries, 2);
            EXPECT_EQ(xe3p_dgpu.kq_wg_tile_keys, 256);
            EXPECT_EQ(xe3p_dgpu.kq_wg_tile_queries, 128);
            EXPECT_EQ(xe3p_dgpu.sv_sg_tile_values, 16);
            EXPECT_EQ(xe3p_dgpu.sv_sg_tile_scores, 64);
            EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_values, 8);
            EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_scores, 2);
            EXPECT_EQ(xe3p_dgpu.slm_bytes, 102912u);
            EXPECT_EQ(xe3p_dgpu.flags, 0x817u);
            EXPECT_EQ(xe3p_dgpu.wide_reads, 1);
            EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, xe3p_dgpu.grf_mode), " -cl-intel-512-GRF-per-thread");
            if (h == 128) {
                EXPECT_EQ(static_cast<size_t>(xe3p_dgpu.sv_sg_tile_values * xe3p_dgpu.sv_sg_per_wg_values), xe3p_dgpu.v_head_size);
            }
        } else if (h == 256) {
            // Generic integrated Xe3p takes PR #41074's 16-SG / 512-GRF 32x32 tile.
            EXPECT_EQ(xe3p_igpu.sg_per_wg, 16);
            EXPECT_EQ(xe3p_igpu.wg_size, 256);
            EXPECT_EQ(xe3p_igpu.max_wg_size, 256u);
            EXPECT_EQ(xe3p_igpu.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_EQ(xe3p_igpu.grf_count, 512);
            EXPECT_EQ(xe3p_igpu.kq_sg_tile_keys, 32);
            EXPECT_EQ(xe3p_igpu.kq_sg_tile_queries, 32);
            EXPECT_EQ(xe3p_igpu.kq_sg_per_wg_keys, 4);
            EXPECT_EQ(xe3p_igpu.kq_sg_per_wg_queries, 4);
            EXPECT_EQ(xe3p_igpu.kq_wg_tile_keys, 128);
            EXPECT_EQ(xe3p_igpu.kq_wg_tile_queries, 128);
            EXPECT_NE(xe3p_igpu.flags & (1U << 11), 0U);
            EXPECT_EQ(xe3p_igpu.wide_reads, 1);

            // Discrete xe3p takes the 16-SG / 512-GRF (32x32, 8x2 = 256x64 WG) PA PREFILL tile.
            EXPECT_EQ(xe3p_dgpu.k_head_size, 256u);
            EXPECT_EQ(xe3p_dgpu.v_head_size, 256u);
            EXPECT_EQ(xe3p_dgpu.sg_per_wg, 16);
            EXPECT_EQ(xe3p_dgpu.wg_size, 256);
            EXPECT_EQ(xe3p_dgpu.max_wg_size, 256u);
            EXPECT_EQ(xe3p_dgpu.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_EQ(xe3p_dgpu.grf_count, 512);
            EXPECT_EQ(xe3p_dgpu.kq_sg_tile_keys, 32);
            EXPECT_EQ(xe3p_dgpu.kq_sg_tile_queries, 32);
            EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_keys, 8);
            EXPECT_EQ(xe3p_dgpu.kq_sg_per_wg_queries, 2);
            EXPECT_EQ(xe3p_dgpu.kq_wg_tile_keys, 256);
            EXPECT_EQ(xe3p_dgpu.kq_wg_tile_queries, 64);
            EXPECT_EQ(xe3p_dgpu.sv_sg_tile_values, 32);
            EXPECT_EQ(xe3p_dgpu.sv_sg_tile_scores, 32);
            EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_values, 8);
            EXPECT_EQ(xe3p_dgpu.sv_sg_per_wg_scores, 2);
            EXPECT_EQ(static_cast<size_t>(xe3p_dgpu.sv_sg_tile_values * xe3p_dgpu.sv_sg_per_wg_values), xe3p_dgpu.v_head_size);
            EXPECT_EQ(xe3p_dgpu.slm_bytes, 67840u);
            EXPECT_EQ(xe3p_dgpu.flags, 0x817u);
            EXPECT_EQ(xe3p_dgpu.wide_reads, 1);
            EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, xe3p_dgpu.grf_mode), " -cl-intel-512-GRF-per-thread");
        } else if (xe3p_has_own_setting(r)) {
            EXPECT_TRUE(same_tiling(xe3p_igpu, xe3p_dgpu));
        } else {
            EXPECT_TRUE(same_tiling(xe3_igpu, xe3p_dgpu));
        }
    }

    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{96, 128},
                                                                        {128, 96},
                                                                        {96, 64},
                                                                        {64, 96},
                                                                        {128, 64},
                                                                        {64, 128},
                                                                        {128, 256},
                                                                        {256, 128}}) {
        SCOPED_TRACE("asymmetric pa_prefill " + std::to_string(kh) + "/" + std::to_string(vh));
        SDPAOclTilingRequest r;
        r.stage = SDPAOclTilingStage::pa_prefill;
        r.k_head_size = kh;
        r.v_head_size = vh;

        SDPAOclTilingInfo xe3, xe3p_dgpu;
        const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, r, xe3);
        ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, r, xe3p_dgpu));
        if (ok3) {
            if (xe3p_has_own_setting(r)) {
                EXPECT_FALSE(same_tiling(xe3, xe3p_dgpu));
                EXPECT_EQ(xe3p_dgpu.grf_mode, SDPAOclGrfMode::grf_512);
            } else {
                EXPECT_TRUE(same_tiling(xe3, xe3p_dgpu));
            }
            expect_valid_tiling(gpu_arch::xe3p, xe3p_dgpu, kh, vh, 128u * 1024);
        }
    }

    // Other d=128 stages (base, non-f16/compressed/masked plain PREFILL, plain decode, PA GENERATE decode) remain
    // identical across generic xe3, integrated xe3p and discrete xe3p, while PA MIXED d=128 (128-GRF, flags=0x70) and
    // unmasked f16 plain PREFILL d=128 (512-GRF, flags=0x87) keep integrated xe3p on xe3 (grf_256) and stay isolated from
    // PA PREFILL d=128 (512-GRF, flags=0x17).
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 128, 128, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 128, 128, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 128, 128, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
    }
    for (const bool few_heads : {false, true}) {
        SDPAOclTilingRequest r_mixed;
        r_mixed.stage = SDPAOclTilingStage::pa_mixed;
        r_mixed.k_head_size = 128;
        r_mixed.v_head_size = 128;
        r_mixed.few_heads = few_heads;

        SDPAOclTilingInfo xe3_m, igpu_m, dgpu_m;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_mixed, xe3_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_mixed, igpu_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed, dgpu_m));
        EXPECT_EQ(igpu_m.grf_mode, SDPAOclGrfMode::grf_256);
        EXPECT_TRUE(same_tiling(xe3_m, igpu_m));
        EXPECT_EQ(dgpu_m.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(dgpu_m.flags, 0x70u);
        EXPECT_FALSE(same_tiling(xe3_m, dgpu_m));
    }
    for (const bool static_mirror : {false, true}) {
        for (const bool mask : {false, true}) {
            SDPAOclTilingRequest r_plain;
            r_plain.stage = SDPAOclTilingStage::plain_prefill;
            r_plain.k_head_size = 128;
            r_plain.v_head_size = 128;
            r_plain.f16_qkv = true;
            r_plain.mask_input = mask;
            r_plain.shape_agnostic = !static_mirror;
            r_plain.q_len = static_mirror ? 1024 : 0;
            r_plain.n_keys = static_mirror ? 4096 : 0;

            SDPAOclTilingInfo xe3_p, igpu_p, dgpu_p;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_plain, xe3_p));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_plain, igpu_p));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, dgpu_p));
            EXPECT_EQ(igpu_p.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_TRUE(same_tiling(xe3_p, igpu_p));
            if (!mask) {
                EXPECT_EQ(dgpu_p.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(dgpu_p.flags, 0x887u);
            } else {
                EXPECT_EQ(dgpu_p.grf_mode, SDPAOclGrfMode::grf_256);
                EXPECT_TRUE(same_tiling(xe3_p, dgpu_p));
            }
        }
    }
    {
        SDPAOclTilingRequest r_plain_dec;
        r_plain_dec.stage = SDPAOclTilingStage::plain_decode;
        r_plain_dec.k_head_size = 128;
        r_plain_dec.v_head_size = 128;
        r_plain_dec.f16_qkv = true;

        SDPAOclTilingInfo xe3_d, igpu_d, dgpu_d;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_plain_dec, xe3_d));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_plain_dec, igpu_d));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain_dec, dgpu_d));
        EXPECT_EQ(dgpu_d.grf_mode, SDPAOclGrfMode::grf_256);
        EXPECT_TRUE(same_tiling(xe3_d, igpu_d));
        EXPECT_TRUE(same_tiling(xe3_d, dgpu_d));
    }
    for (const bool kv_u4 : {true, false}) {
        const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 128, 128, 32, 8, device_type::discrete_gpu);
        const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 128, 128, 32, 8);
        const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 128, 128, 32, 8);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_xe3.sg_per_wg);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_igpu.sg_per_wg);
        EXPECT_EQ(dec_dgpu.prefetch_dist, kv_u4 ? 4 : dec_xe3.prefetch_dist);
        EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_FALSE(dec_dgpu.grf_overridden);
    }
}

// Pin discrete Xe3p PA PREFILL exact head 64 (positive / negative gating across integrated/generic arches, other d_max<=64
// heads, asymmetric head pairs, non-f16 plain / MIXED / decode stages, isolation from plain PREFILL d=64, and
// SDPA_OCL_XE3P_PA_D64 env switch behavior when getenv switches are compiled vs default SDPA_OCL_NO_GETENV production build
// where d=64 remains enabled).
TEST(SdpaOclTiling, DiscreteXe3pPaPrefillD64) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    SDPAOclTilingRequest r64;
    r64.stage = SDPAOclTilingStage::pa_prefill;
    r64.k_head_size = 64;
    r64.v_head_size = 64;

    SDPAOclTilingInfo hpc64, xe2_igpu64, xe2_dgpu64, xe3_igpu64, xe3_dgpu64, xe3p_igpu64, cri64;
    auto r64_dgpu = r64;
    r64_dgpu.dev_type = device_type::discrete_gpu;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r64_dgpu, hpc64));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r64, xe2_igpu64));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r64_dgpu, xe2_dgpu64));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r64, xe3_igpu64));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r64_dgpu, xe3_dgpu64));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r64, xe3p_igpu64));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64, cri64));

    // Integrated Xe3p and generic Xe_HPC / Xe2 / Xe3 remain on 256-GRF 16x64 (8x2 SG = 128x128 WG).
    EXPECT_TRUE(same_tiling(xe3_igpu64, hpc64));
    EXPECT_TRUE(same_tiling(xe3_igpu64, xe2_igpu64));
    EXPECT_TRUE(same_tiling(xe3_igpu64, xe2_dgpu64));
    EXPECT_TRUE(same_tiling(xe3_igpu64, xe3_dgpu64));
    EXPECT_TRUE(same_tiling(xe3_igpu64, xe3p_igpu64));
    EXPECT_EQ(xe3p_igpu64.grf_mode, SDPAOclGrfMode::grf_256);
    EXPECT_EQ(xe3p_igpu64.kq_sg_tile_keys, 16);
    EXPECT_EQ(xe3p_igpu64.kq_wg_tile_keys, 128);
    EXPECT_EQ(xe3p_igpu64.slm_bytes, 53760u);
    EXPECT_EQ(xe3p_igpu64.wide_reads, 5);

    // Positive: discrete Xe3p PA PREFILL exact 64/64 selects 512-GRF 32x64 (8x2 SG = 256x128 WG), SV 16x32 (4x4), wide_reads=5.
    EXPECT_FALSE(same_tiling(xe3_igpu64, cri64));
    EXPECT_EQ(cri64.dev_type, device_type::discrete_gpu);
    EXPECT_EQ(cri64.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
    EXPECT_EQ(cri64.k_head_size, 64u);
    EXPECT_EQ(cri64.v_head_size, 64u);
    EXPECT_EQ(cri64.subgroup_size, 16);
    EXPECT_EQ(cri64.sg_per_wg, 16);
    EXPECT_EQ(cri64.wg_size, 256);
    EXPECT_EQ(cri64.max_wg_size, 256u);
    EXPECT_EQ(cri64.grf_mode, SDPAOclGrfMode::grf_512);
    EXPECT_EQ(cri64.grf_count, 512);
    EXPECT_EQ(cri64.kq_sg_tile_keys, 32);
    EXPECT_EQ(cri64.kq_sg_tile_queries, 64);
    EXPECT_EQ(cri64.kq_sg_per_wg_keys, 8);
    EXPECT_EQ(cri64.kq_sg_per_wg_queries, 2);
    EXPECT_EQ(cri64.kq_wg_tile_keys, 256);
    EXPECT_EQ(cri64.kq_wg_tile_queries, 128);
    EXPECT_EQ(cri64.sv_sg_tile_values, 16);
    EXPECT_EQ(cri64.sv_sg_tile_scores, 32);
    EXPECT_EQ(cri64.sv_sg_per_wg_values, 4);
    EXPECT_EQ(cri64.sv_sg_per_wg_scores, 4);
    EXPECT_EQ(cri64.slm_bytes, 86528u);
    // Flags bits: large_grf(0) | prefill_pipeline(1) | v_prefetch(2) | micro_math(4) = 0x17; v_prefetch_l3(3) & mixed_prefetch_*(5,6) off.
    EXPECT_EQ(cri64.flags, 0x817u);
    EXPECT_EQ(cri64.wide_reads, 5);
    EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, cri64.grf_mode), " -cl-intel-512-GRF-per-thread");
    expect_valid_tiling(gpu_arch::xe3p, cri64, 64, 64, 128u * 1024);
    for (const auto older : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3}) {
        EXPECT_FALSE(sdpa_ocl_tiling_fits_device(older, 64, cri64)) << "arch " << static_cast<int>(older);
    }

    // Negative: non-64 d_max<=64 exact heads (32, 40, 48) do not select discrete Xe3p 512-GRF.
    for (const size_t h : {32u, 40u, 48u}) {
        SCOPED_TRACE("non-64 small head " + std::to_string(h));
        SDPAOclTilingRequest rh;
        rh.stage = SDPAOclTilingStage::pa_prefill;
        rh.k_head_size = h;
        rh.v_head_size = h;
        SDPAOclTilingInfo xe3_h, cri_h;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
        EXPECT_TRUE(same_tiling(xe3_h, cri_h));
        EXPECT_NE(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
    }

    // Negative: asymmetric head pairs involving 64 fall through identically to Xe3.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{64, 32},
                                                                        {32, 64},
                                                                        {64, 48},
                                                                        {48, 64},
                                                                        {64, 96},
                                                                        {96, 64},
                                                                        {64, 128},
                                                                        {128, 64},
                                                                        {64, 256},
                                                                        {256, 64}}) {
        SCOPED_TRACE("asymmetric d64 pa_prefill " + std::to_string(kh) + "/" + std::to_string(vh));
        SDPAOclTilingRequest ra;
        ra.stage = SDPAOclTilingStage::pa_prefill;
        ra.k_head_size = kh;
        ra.v_head_size = vh;
        SDPAOclTilingInfo xe3_a, cri_a;
        const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
        ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
        if (ok3) {
            EXPECT_TRUE(same_tiling(xe3_a, cri_a));
            EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
            expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
        }
    }

    // Negative / stage-isolation: d=64 base, PA MIXED, non-f16 plain PREFILL, and plain decode stay identical to Xe3 /
    // integrated Xe3p, PA GENERATE decode stays on 128-GRF (with CRI SG=8 only for exact u4 group-4, leaving prefetch/GRF
    // unset and igpu/Xe3/non-u4 unchanged), while f16 plain PREFILL d=64 (0x87, 32x64, wide_reads=1) remains isolated from
    // PA PREFILL d=64 (0x17, 32x64, wide_reads=5).
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 64, 64, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 64, 64, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 64, 64, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
    }
    for (const bool few_heads : {false, true}) {
        SDPAOclTilingRequest r_mixed;
        r_mixed.stage = SDPAOclTilingStage::pa_mixed;
        r_mixed.k_head_size = 64;
        r_mixed.v_head_size = 64;
        r_mixed.few_heads = few_heads;

        SDPAOclTilingInfo xe3_m, igpu_m, dgpu_m;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_mixed, xe3_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_mixed, igpu_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed, dgpu_m));
        EXPECT_EQ(dgpu_m.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(xe3_m, igpu_m));
        EXPECT_TRUE(same_tiling(xe3_m, dgpu_m));
    }
    for (const auto stage : {SDPAOclTilingStage::plain_prefill, SDPAOclTilingStage::plain_decode}) {
        for (int kv = 0; kv < 3; kv++) {
            for (const bool mask : {false, true}) {
                for (const bool vt : {false, true}) {
                    for (const bool shape_agnostic : {true, false}) {
                        if (!shape_agnostic && stage != SDPAOclTilingStage::plain_prefill) {
                            continue;
                        }
                        SDPAOclTilingRequest r_plain;
                        r_plain.stage = stage;
                        r_plain.k_head_size = 64;
                        r_plain.v_head_size = 64;
                        r_plain.f16_qkv = kv == 0;
                        r_plain.i8_per_channel_kv = kv == 1;
                        r_plain.u4_per_channel_kv = kv == 2;
                        r_plain.mask_input = mask;
                        r_plain.v_transposed = vt;
                        r_plain.shape_agnostic = shape_agnostic;
                        r_plain.q_len = shape_agnostic ? 0 : 1024;
                        r_plain.n_keys = shape_agnostic ? 0 : 4096;

                        SDPAOclTilingInfo xe3_p, igpu_p, dgpu_p;
                        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_plain, xe3_p));
                        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_plain, igpu_p));
                        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, dgpu_p));
                        EXPECT_TRUE(same_tiling(xe3_p, igpu_p));
                        if (stage == SDPAOclTilingStage::plain_prefill && kv == 0) {
                            EXPECT_EQ(dgpu_p.grf_mode, SDPAOclGrfMode::grf_512);
                            EXPECT_EQ(dgpu_p.flags, 0x887u);
                            EXPECT_EQ(dgpu_p.wide_reads, 1);
                        } else {
                            EXPECT_NE(dgpu_p.grf_mode, SDPAOclGrfMode::grf_512);
                            EXPECT_TRUE(same_tiling(xe3_p, dgpu_p));
                        }
                    }
                }
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 64, 64, 32, 8, device_type::discrete_gpu);
        const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 64, 64, 32, 8);
        const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 64, 64, 32, 8);
        EXPECT_EQ(dec_xe3.sg_per_wg, 0u);
        EXPECT_EQ(dec_igpu.sg_per_wg, 0u);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_xe3.sg_per_wg);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_igpu.sg_per_wg);
        EXPECT_EQ(dec_xe3.prefetch_dist, -1);
        EXPECT_EQ(dec_igpu.prefetch_dist, -1);
        EXPECT_EQ(dec_dgpu.prefetch_dist, dec_xe3.prefetch_dist);
        EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_FALSE(dec_dgpu.grf_overridden);
    }

    // SDPA_OCL_XE3P_PA_D64 env switch behavior:
    // - When getenv switches are compiled into the backend (-DSDPA_OCL_NO_GETENV=OFF), SDPA_OCL_XE3P_PA_D64=0 disables only
    //   discrete Xe3p d=64 PA PREFILL (falling back to Xe3's 256-GRF 16x64 8x2 tile while retaining PA d=96/d=128/d=256 and
    //   plain PREFILL d=64 512-GRF), and SDPA_OCL_XE3P_PA_D64=1 / unset enables it.
    // - In the default production build (SDPA_OCL_NO_GETENV=ON), getenv is compiled out and d=64 stays enabled by default.
    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_d64("SDPA_OCL_XE3P_PA_D64", "0");
            SDPAOclTilingInfo cri64_off;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64, cri64_off));
            EXPECT_TRUE(same_tiling(xe3_igpu64, cri64_off));
            EXPECT_EQ(cri64_off.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(cri64_off.kq_sg_tile_keys, 16);
            EXPECT_EQ(cri64_off.wide_reads, 5);

            SDPAOclTilingRequest r_plain64;
            r_plain64.stage = SDPAOclTilingStage::plain_prefill;
            r_plain64.k_head_size = 64;
            r_plain64.v_head_size = 64;
            r_plain64.f16_qkv = true;
            SDPAOclTilingInfo cri_plain64;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain64, cri_plain64));
            EXPECT_EQ(cri_plain64.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_EQ(cri_plain64.kq_sg_tile_keys, 32);
            EXPECT_EQ(cri_plain64.flags, 0x887u);
            EXPECT_EQ(cri_plain64.wide_reads, 1);

            for (const size_t h : {96u, 128u, 256u}) {
                SDPAOclTilingRequest rh;
                rh.stage = SDPAOclTilingStage::pa_prefill;
                rh.k_head_size = h;
                rh.v_head_size = h;
                SDPAOclTilingInfo cri_h;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
                EXPECT_EQ(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_h.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri_h.wide_reads, 1);
            }
        }
        {
            scoped_test_env_var enable_d64("SDPA_OCL_XE3P_PA_D64", "1");
            SDPAOclTilingInfo cri64_on;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64, cri64_on));
            EXPECT_TRUE(same_tiling(cri64, cri64_on));
        }
        SDPAOclTilingInfo cri64_restored;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64, cri64_restored));
        EXPECT_TRUE(same_tiling(cri64, cri64_restored));
    } else {
        scoped_test_env_var ignored_disable_d64("SDPA_OCL_XE3P_PA_D64", "0");
        SDPAOclTilingInfo cri64_prod;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64, cri64_prod));
        EXPECT_TRUE(same_tiling(cri64, cri64_prod));
        EXPECT_EQ(cri64_prod.grf_mode, SDPAOclGrfMode::grf_512);
    }
}

// Pin discrete Xe3p PA PREFILL exact head 256 (positive / negative gating across integrated/generic arches, non-64/96/128/256
// exact heads, asymmetric head pairs, non-f16 plain / MIXED / decode stages, isolation from plain PREFILL d=256,
// and SDPA_OCL_XE3P_PA_D256 env switch behavior when getenv switches are compiled vs default SDPA_OCL_NO_GETENV production
// build where d=256 remains enabled).
TEST(SdpaOclTiling, DiscreteXe3pPaPrefillD256) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    SDPAOclTilingRequest r256;
    r256.stage = SDPAOclTilingStage::pa_prefill;
    r256.k_head_size = 256;
    r256.v_head_size = 256;

    SDPAOclTilingInfo hpc256, xe2_igpu256, xe2_dgpu256, xe3_igpu256, xe3_dgpu256, xe3p_igpu256, cri256;
    auto r256_dgpu = r256;
    r256_dgpu.dev_type = device_type::discrete_gpu;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r256_dgpu, hpc256));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r256, xe2_igpu256));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r256_dgpu, xe2_dgpu256));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256, xe3_igpu256));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256_dgpu, xe3_dgpu256));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r256, xe3p_igpu256));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri256));

    // Integrated Xe3p and generic Xe_HPC / Xe2 / Xe3 remain on 32-SG / 256-GRF 16x32 (8x4 SG = 128x128 WG).
    EXPECT_TRUE(same_tiling(xe3_igpu256, hpc256));
    EXPECT_TRUE(same_tiling(xe3_igpu256, xe2_igpu256));
    EXPECT_TRUE(same_tiling(xe3_igpu256, xe2_dgpu256));
    EXPECT_TRUE(same_tiling(xe3_igpu256, xe3_dgpu256));
    EXPECT_FALSE(same_tiling(xe3_igpu256, xe3p_igpu256));
    EXPECT_EQ(xe3p_igpu256.sg_per_wg, 16);
    EXPECT_EQ(xe3p_igpu256.wg_size, 256);
    EXPECT_EQ(xe3p_igpu256.max_wg_size, 256u);
    EXPECT_EQ(xe3p_igpu256.grf_mode, SDPAOclGrfMode::grf_512);
    EXPECT_EQ(xe3p_igpu256.grf_count, 512);
    EXPECT_EQ(xe3p_igpu256.kq_sg_tile_keys, 32);
    EXPECT_EQ(xe3p_igpu256.kq_sg_tile_queries, 32);
    EXPECT_EQ(xe3p_igpu256.kq_sg_per_wg_keys, 4);
    EXPECT_EQ(xe3p_igpu256.kq_sg_per_wg_queries, 4);
    EXPECT_EQ(xe3p_igpu256.kq_wg_tile_keys, 128);
    EXPECT_EQ(xe3p_igpu256.kq_wg_tile_queries, 128);
    EXPECT_NE(xe3p_igpu256.flags & (1U << 11), 0U);
    EXPECT_EQ(xe3p_igpu256.wide_reads, 1);
    expect_valid_tiling(gpu_arch::xe3p, xe3p_igpu256, 256, 256, 128u * 1024);

    // Positive: discrete Xe3p PA PREFILL exact 256/256 selects 512-GRF 32x32 (8x2 SG = 256x64 WG), SV 32x32 (8x2), wide_reads=1.
    EXPECT_FALSE(same_tiling(xe3_igpu256, cri256));
    EXPECT_EQ(cri256.dev_type, device_type::discrete_gpu);
    EXPECT_EQ(cri256.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
    EXPECT_EQ(cri256.k_head_size, 256u);
    EXPECT_EQ(cri256.v_head_size, 256u);
    EXPECT_EQ(cri256.subgroup_size, 16);
    EXPECT_EQ(cri256.sg_per_wg, 16);
    EXPECT_EQ(cri256.wg_size, 256);
    EXPECT_EQ(cri256.max_wg_size, 256u);
    EXPECT_EQ(cri256.grf_mode, SDPAOclGrfMode::grf_512);
    EXPECT_EQ(cri256.grf_count, 512);
    EXPECT_EQ(cri256.kq_sg_tile_keys, 32);
    EXPECT_EQ(cri256.kq_sg_tile_queries, 32);
    EXPECT_EQ(cri256.kq_sg_per_wg_keys, 8);
    EXPECT_EQ(cri256.kq_sg_per_wg_queries, 2);
    EXPECT_EQ(cri256.kq_wg_tile_keys, 256);
    EXPECT_EQ(cri256.kq_wg_tile_queries, 64);
    EXPECT_EQ(cri256.sv_sg_tile_values, 32);
    EXPECT_EQ(cri256.sv_sg_tile_scores, 32);
    EXPECT_EQ(cri256.sv_sg_per_wg_values, 8);
    EXPECT_EQ(cri256.sv_sg_per_wg_scores, 2);
    EXPECT_EQ(static_cast<size_t>(cri256.sv_sg_tile_values * cri256.sv_sg_per_wg_values), cri256.v_head_size);
    EXPECT_EQ(cri256.slm_bytes, 67840u);
    // Flags bits: large_grf(0) | prefill_pipeline(1) | v_prefetch(2) | micro_math(4) = 0x17; v_prefetch_l3(3) & mixed_prefetch_*(5,6) off.
    EXPECT_EQ(cri256.flags, 0x817u);
    EXPECT_EQ(cri256.wide_reads, 1);
    EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, cri256.grf_mode), " -cl-intel-512-GRF-per-thread");
    expect_valid_tiling(gpu_arch::xe3p, cri256, 256, 256, 128u * 1024);
    for (const auto older : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3}) {
        EXPECT_FALSE(sdpa_ocl_tiling_fits_device(older, 256, cri256)) << "arch " << static_cast<int>(older);
    }

    // Negative: non-256 d_max=256 exact heads (160, 192) and d_max=512 exact heads (320, 384, 448, 512) do not select discrete Xe3p 512-GRF.
    for (const size_t h : {160u, 192u, 320u, 384u, 448u, 512u}) {
        SCOPED_TRACE("non-256 large head " + std::to_string(h));
        SDPAOclTilingRequest rh;
        rh.stage = SDPAOclTilingStage::pa_prefill;
        rh.k_head_size = h;
        rh.v_head_size = h;
        SDPAOclTilingInfo xe3_h, cri_h;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
        EXPECT_EQ(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_FALSE(same_tiling(xe3_h, cri_h));
    }

    // Asymmetric pairs with matching d_max also take the generic Xe3p 512-GRF policy; unequal d_max pairs still fall back to Xe3.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{256, 64},
                                                                        {64, 256},
                                                                        {256, 96},
                                                                        {96, 256},
                                                                        {256, 128},
                                                                        {128, 256},
                                                                        {256, 160},
                                                                        {160, 256},
                                                                        {256, 192},
                                                                        {192, 256},
                                                                        {256, 512},
                                                                        {512, 256}}) {
        SCOPED_TRACE("asymmetric d256 pa_prefill " + std::to_string(kh) + "/" + std::to_string(vh));
        SDPAOclTilingRequest ra;
        ra.stage = SDPAOclTilingStage::pa_prefill;
        ra.k_head_size = kh;
        ra.v_head_size = vh;
        SDPAOclTilingInfo xe3_a, cri_a;
        const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
        ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
        if (ok3) {
            if (xe3p_has_own_setting(ra)) {
                EXPECT_FALSE(same_tiling(xe3_a, cri_a));
                EXPECT_EQ(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
            } else {
                EXPECT_TRUE(same_tiling(xe3_a, cri_a));
                EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
            }
            expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
        }
    }

    // Negative / stage-isolation: d=256 base, non-f16/compressed plain PREFILL, plain decode, and PA GENERATE decode stay
    // identical to Xe3 / integrated Xe3p, while PA MIXED d=256 (128-GRF, flags=0x70/0x30) and f16 plain PREFILL d=256
    // (512-GRF, flags=0x87 != PA's 0x17) keep integrated Xe3p on Xe3 and stay isolated from PA PREFILL d=256.
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 256, 256, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 256, 256, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 256, 256, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
    }
    for (const bool few_heads : {false, true}) {
        SDPAOclTilingRequest r_mixed;
        r_mixed.stage = SDPAOclTilingStage::pa_mixed;
        r_mixed.k_head_size = 256;
        r_mixed.v_head_size = 256;
        r_mixed.few_heads = few_heads;

        SDPAOclTilingInfo xe3_m, igpu_m, dgpu_m;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_mixed, xe3_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_mixed, igpu_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed, dgpu_m));
        EXPECT_EQ(igpu_m.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_NE(igpu_m.flags & (1U << 11), 0U);
        EXPECT_FALSE(same_tiling(xe3_m, igpu_m));
        EXPECT_EQ(dgpu_m.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(dgpu_m.flags, few_heads ? 0x30u : 0x70u);
        EXPECT_FALSE(same_tiling(xe3_m, dgpu_m));
        EXPECT_FALSE(same_tiling(cri256, dgpu_m));
    }
    for (const auto stage : {SDPAOclTilingStage::plain_prefill, SDPAOclTilingStage::plain_decode}) {
        for (int kv = 0; kv < 3; kv++) {
            for (const bool mask : {false, true}) {
                for (const bool vt : {false, true}) {
                    for (const bool shape_agnostic : {true, false}) {
                        if (!shape_agnostic && stage != SDPAOclTilingStage::plain_prefill) {
                            continue;
                        }
                        SDPAOclTilingRequest r_plain;
                        r_plain.stage = stage;
                        r_plain.k_head_size = 256;
                        r_plain.v_head_size = 256;
                        r_plain.f16_qkv = kv == 0;
                        r_plain.i8_per_channel_kv = kv == 1;
                        r_plain.u4_per_channel_kv = kv == 2;
                        r_plain.mask_input = mask;
                        r_plain.v_transposed = vt;
                        r_plain.shape_agnostic = shape_agnostic;
                        r_plain.q_len = shape_agnostic ? 0 : 1024;
                        r_plain.n_keys = shape_agnostic ? 0 : 4096;

                        SDPAOclTilingInfo xe3_p, igpu_p, dgpu_p;
                        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_plain, xe3_p));
                        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_plain, igpu_p));
                        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, dgpu_p));
                        EXPECT_TRUE(same_tiling(xe3_p, igpu_p));
                        if (stage == SDPAOclTilingStage::plain_prefill && kv == 0) {
                            EXPECT_EQ(dgpu_p.grf_mode, SDPAOclGrfMode::grf_512);
                            EXPECT_EQ(dgpu_p.flags, 0x887u);
                            EXPECT_EQ(dgpu_p.wide_reads, 1);
                        } else {
                            EXPECT_NE(dgpu_p.grf_mode, SDPAOclGrfMode::grf_512);
                            EXPECT_TRUE(same_tiling(xe3_p, dgpu_p));
                        }
                    }
                }
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 256, 256, 8, 4, device_type::discrete_gpu);
        const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 256, 256, 8, 4);
        const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 256, 256, 8, 4);
        EXPECT_EQ(dec_dgpu.sg_per_wg, dec_xe3.sg_per_wg);
        EXPECT_EQ(dec_dgpu.sg_per_wg, dec_igpu.sg_per_wg);
        EXPECT_EQ(dec_dgpu.prefetch_dist, dec_xe3.prefetch_dist);
        EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_FALSE(dec_dgpu.grf_overridden);
    }

    // SDPA_OCL_XE3P_PA_D256 env switch behavior:
    // - When getenv switches are compiled into the backend (-DSDPA_OCL_NO_GETENV=OFF), SDPA_OCL_XE3P_PA_D256=0 disables only
    //   discrete Xe3p d=256 PA PREFILL (falling back to Xe3's 256-GRF 16x32 8x4 = 128x128 WG tile while retaining
    //   PA d=64/d=96/d=128, PA MIXED d=256 128-GRF and plain PREFILL d=256 512-GRF), and SDPA_OCL_XE3P_PA_D256=1 / unset enables it.
    // - In the default production build (SDPA_OCL_NO_GETENV=ON), getenv is compiled out and d=256 stays enabled by default.
    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_d256("SDPA_OCL_XE3P_PA_D256", "0");
            SDPAOclTilingInfo cri256_off;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri256_off));
            EXPECT_TRUE(same_tiling(xe3_igpu256, cri256_off));
            EXPECT_EQ(cri256_off.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(cri256_off.sg_per_wg, 32);
            EXPECT_EQ(cri256_off.kq_sg_tile_keys, 16);
            EXPECT_EQ(cri256_off.kq_sg_tile_queries, 32);
            EXPECT_EQ(cri256_off.kq_wg_tile_keys, 128);
            EXPECT_EQ(cri256_off.kq_wg_tile_queries, 128);
            EXPECT_EQ(cri256_off.wide_reads, 1);

            SDPAOclTilingRequest r_plain256;
            r_plain256.stage = SDPAOclTilingStage::plain_prefill;
            r_plain256.k_head_size = 256;
            r_plain256.v_head_size = 256;
            r_plain256.f16_qkv = true;
            SDPAOclTilingInfo cri_plain256;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain256, cri_plain256));
            EXPECT_EQ(cri_plain256.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_EQ(cri_plain256.kq_sg_tile_keys, 32);
            EXPECT_EQ(cri_plain256.kq_sg_tile_queries, 32);
            EXPECT_EQ(cri_plain256.flags, 0x887u);
            EXPECT_EQ(cri_plain256.wide_reads, 1);

            for (const bool few_heads : {false, true}) {
                SDPAOclTilingRequest r_mixed256;
                r_mixed256.stage = SDPAOclTilingStage::pa_mixed;
                r_mixed256.k_head_size = 256;
                r_mixed256.v_head_size = 256;
                r_mixed256.few_heads = few_heads;
                SDPAOclTilingInfo cri_mixed256;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed256, cri_mixed256));
                EXPECT_EQ(cri_mixed256.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_mixed256.flags, few_heads ? 0x30u : 0x70u);
            }

            for (const size_t h : {64u, 96u, 128u}) {
                SDPAOclTilingRequest rh;
                rh.stage = SDPAOclTilingStage::pa_prefill;
                rh.k_head_size = h;
                rh.v_head_size = h;
                SDPAOclTilingInfo cri_h;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
                EXPECT_EQ(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_h.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri_h.kq_sg_tile_queries, 64);
                EXPECT_EQ(cri_h.wide_reads, h == 64u ? 5 : 1);
            }
        }
        {
            scoped_test_env_var enable_d256("SDPA_OCL_XE3P_PA_D256", "1");
            SDPAOclTilingInfo cri256_on;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri256_on));
            EXPECT_TRUE(same_tiling(cri256, cri256_on));
        }
        SDPAOclTilingInfo cri256_restored;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri256_restored));
        EXPECT_TRUE(same_tiling(cri256, cri256_restored));
    } else {
        scoped_test_env_var ignored_disable_d256("SDPA_OCL_XE3P_PA_D256", "0");
        SDPAOclTilingInfo cri256_prod;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri256_prod));
        EXPECT_TRUE(same_tiling(cri256, cri256_prod));
        EXPECT_EQ(cri256_prod.grf_mode, SDPAOclGrfMode::grf_512);
    }
}

// Pin discrete Xe3p plain SDPA PREFILL exact head 64 with f16 Q/K/V (positive / negative gating across static and
// shape-agnostic shapes including 300q/1100kv and 512q/2048kv, mask_input / v_transposed, integrated/generic arches,
// bf16 and compressed K/V, all other non-{64,96,128} exact heads including d_max<=64 siblings 32/40/48/56, asymmetric
// head pairs, PA d=64 / MIXED / decode stages, and SDPA_OCL_XE3P_PLAIN_D64 env switch behavior when getenv switches are
// compiled vs default SDPA_OCL_NO_GETENV production build).
TEST(SdpaOclTiling, DiscreteXe3pPlainPrefillD64) {
    scoped_test_env_var default_xe2_plain_d64_env("SDPA_OCL_PLAIN_D64");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    struct plain_shape_case {
        bool shape_agnostic;
        int64_t q_len;
        int64_t n_keys;
    };
    const std::vector<plain_shape_case> shape_cases = {
        {true, 0, 0},          // shape-agnostic (dynamic)
        {false, 64, 512},      // small static
        {false, 300, 1100},    // unaligned static 300q/1100kv
        {false, 1357, 1357},   // unaligned static 1357seq
        {false, 512, 2048},    // static 512q/2048kv
        {false, 1024, 4096},   // static 1024q/4096kv
    };

    SDPAOclTilingInfo ref_cri_plain64{};
    bool have_ref = false;

    for (const auto& sc : shape_cases) {
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r64;
                r64.stage = SDPAOclTilingStage::plain_prefill;
                r64.k_head_size = 64;
                r64.v_head_size = 64;
                r64.f16_qkv = true;
                r64.mask_input = mask;
                r64.v_transposed = vt;
                r64.shape_agnostic = sc.shape_agnostic;
                r64.q_len = sc.q_len;
                r64.n_keys = sc.n_keys;
                SCOPED_TRACE(describe(r64) + " q=" + std::to_string(sc.q_len) + " k=" + std::to_string(sc.n_keys));

                SDPAOclTilingInfo hpc64, xe2_igpu64, xe2_dgpu64, xe3_igpu64, xe3_dgpu64, xe3p_igpu64, cri64;
                auto r64_dgpu = r64;
                r64_dgpu.dev_type = device_type::discrete_gpu;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r64_dgpu, hpc64));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r64, xe2_igpu64));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r64_dgpu, xe2_dgpu64));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r64, xe3_igpu64));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r64_dgpu, xe3_dgpu64));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r64, xe3p_igpu64));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64, cri64));

                // Integrated Xe3p and generic Xe_HPC / Xe2 / Xe3 remain untouched (no 512 GRF).
                EXPECT_TRUE(same_tiling(xe2_igpu64, hpc64));
                EXPECT_TRUE(same_tiling(xe2_igpu64, xe2_dgpu64));
                EXPECT_TRUE(same_tiling(xe2_igpu64, xe3_igpu64));
                EXPECT_TRUE(same_tiling(xe3_igpu64, xe3_dgpu64));
                EXPECT_TRUE(same_tiling(xe3_igpu64, xe3p_igpu64));
                EXPECT_NE(xe3p_igpu64.grf_mode, SDPAOclGrfMode::grf_512);
                if (!mask) {
                    EXPECT_EQ(xe3p_igpu64.sg_per_wg, 8);
                    EXPECT_EQ(xe3p_igpu64.grf_mode, SDPAOclGrfMode::grf_256);
                    EXPECT_EQ(xe3p_igpu64.kq_sg_tile_keys, 32);
                    EXPECT_EQ(xe3p_igpu64.kq_sg_tile_queries, 32);
                    EXPECT_EQ(xe3p_igpu64.flags, 0x87u);
                    EXPECT_EQ(xe3p_igpu64.wide_reads, 1);
                } else {
                    EXPECT_EQ(xe3p_igpu64.sg_per_wg, 16);
                    EXPECT_EQ(xe3p_igpu64.grf_mode, SDPAOclGrfMode::grf_128);
                    EXPECT_EQ(xe3p_igpu64.kq_sg_tile_keys, 16);
                    EXPECT_EQ(xe3p_igpu64.kq_sg_tile_queries, 32);
                    EXPECT_EQ(xe3p_igpu64.flags, 0x06u);
                    EXPECT_EQ(xe3p_igpu64.wide_reads, 1);
                }

                // Positive: discrete Xe3p plain PREFILL exact 64/64 f16 selects 512-GRF 32x64 (8x2 SG = 16 SG / 256x128 WG),
                // SV solved at vd_max=64 (16x32, 4x4), prefill_pipeline, v_prefetch, wide_reads=1, micro_math=false,
                // noncausal_kq_branch=true.
                EXPECT_FALSE(same_tiling(xe3_igpu64, cri64));
                EXPECT_EQ(cri64.dev_type, device_type::discrete_gpu);
                EXPECT_EQ(cri64.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
                EXPECT_EQ(cri64.k_head_size, 64u);
                EXPECT_EQ(cri64.v_head_size, 64u);
                EXPECT_EQ(cri64.subgroup_size, 16);
                EXPECT_EQ(cri64.sg_per_wg, 16);
                EXPECT_EQ(cri64.wg_size, 256);
                EXPECT_EQ(cri64.max_wg_size, 256u);
                EXPECT_EQ(cri64.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri64.grf_count, 512);
                EXPECT_EQ(cri64.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri64.kq_sg_tile_queries, 64);
                EXPECT_EQ(cri64.kq_sg_per_wg_keys, 8);
                EXPECT_EQ(cri64.kq_sg_per_wg_queries, 2);
                EXPECT_EQ(cri64.kq_wg_tile_keys, 256);
                EXPECT_EQ(cri64.kq_wg_tile_queries, 128);
                EXPECT_EQ(cri64.sv_sg_tile_values, 16);
                EXPECT_EQ(cri64.sv_sg_tile_scores, 32);
                EXPECT_EQ(cri64.sv_sg_per_wg_values, 4);
                EXPECT_EQ(cri64.sv_sg_per_wg_scores, 4);
                EXPECT_EQ(static_cast<size_t>(cri64.sv_sg_tile_values * cri64.sv_sg_per_wg_values), 64u);
                EXPECT_EQ(static_cast<size_t>(cri64.sv_sg_tile_values * cri64.sv_sg_per_wg_values), cri64.v_head_size);
                EXPECT_EQ(cri64.slm_bytes, 86528u);
                // Flags bits: large_grf(0) | prefill_pipeline(1) | v_prefetch(2) | noncausal_kq_branch(7) = 0x87;
                // micro_math(4), v_prefetch_l3(3), mixed_prefetch_*(5,6), plain_decode(8), causal_skip_off(9), v_i8_convert(10) off.
                EXPECT_EQ(cri64.flags, 0x887u);
                EXPECT_EQ(cri64.flags & (1U << 4), 0U) << "plain SDPA must keep micro_math=false";
                EXPECT_NE(cri64.flags & (1U << 7), 0U) << "noncausal_kq_branch must be true";
                EXPECT_EQ(cri64.wide_reads, 1);
                EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, cri64.grf_mode), " -cl-intel-512-GRF-per-thread");
                expect_valid_tiling(gpu_arch::xe3p, cri64, 64, 64, 128u * 1024);
                for (const auto older : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3}) {
                    EXPECT_FALSE(sdpa_ocl_tiling_fits_device(older, 64, cri64)) << "arch " << static_cast<int>(older);
                }

                if (!have_ref) {
                    ref_cri_plain64 = cri64;
                    have_ref = true;
                } else {
                    // Compile-time / runtime agreement: static and shape-agnostic requests produce the exact same tiling.
                    EXPECT_TRUE(same_tiling(ref_cri_plain64, cri64));
                }
            }
        }
    }

    // Negative: bf16 Q/K/V and compressed K/V (per-channel i8 / u4, plus defensive i8/u4 flags even if f16_qkv were left true)
    // at exact 64/64 plain_prefill do not select discrete Xe3p 512-GRF.
    for (const auto& sc : shape_cases) {
        for (int mode = 0; mode < 5; ++mode) {
            // 0: bf16 / planar compressed, 1: per-channel i8, 2: per-channel u4,
            // 3: defensive i8_per_channel_kv with f16_qkv=true, 4: defensive u4_per_channel_kv with f16_qkv=true
            SDPAOclTilingRequest r_non_f16;
            r_non_f16.stage = SDPAOclTilingStage::plain_prefill;
            r_non_f16.k_head_size = 64;
            r_non_f16.v_head_size = 64;
            r_non_f16.f16_qkv = mode >= 3;
            r_non_f16.i8_per_channel_kv = (mode == 1 || mode == 3);
            r_non_f16.u4_per_channel_kv = (mode == 2 || mode == 4);
            r_non_f16.shape_agnostic = sc.shape_agnostic;
            r_non_f16.q_len = sc.q_len;
            r_non_f16.n_keys = sc.n_keys;
            SCOPED_TRACE("non-f16 mode=" + std::to_string(mode) + " " + describe(r_non_f16));

            SDPAOclTilingInfo xe3_nf, igpu_nf, cri_nf;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_non_f16, xe3_nf));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_non_f16, igpu_nf));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_non_f16, cri_nf));
            EXPECT_NE(cri_nf.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_TRUE(same_tiling(xe3_nf, igpu_nf));
            EXPECT_TRUE(same_tiling(xe3_nf, cri_nf));
        }
    }
    // Negative: every non-{64,96,128,256} exact head (including d_max<=64 siblings 32, 40, 48, 56) at plain_prefill f16 stays identical to Xe3.
    std::vector<size_t> non_64_96_128_heads = kHeads;
    non_64_96_128_heads.push_back(56);  // d_max=64, vd_max=64 but k_head_size != 64
    for (const size_t h : non_64_96_128_heads) {
        if (h == 64 || h == 96 || h == 128 || h == 256) {
            continue;
        }
        for (const bool shape_agnostic : {true, false}) {
            SDPAOclTilingRequest rh;
            rh.stage = SDPAOclTilingStage::plain_prefill;
            rh.k_head_size = h;
            rh.v_head_size = h;
            rh.f16_qkv = true;
            rh.shape_agnostic = shape_agnostic;
            rh.q_len = shape_agnostic ? 0 : 512;
            rh.n_keys = shape_agnostic ? 0 : 2048;
            SCOPED_TRACE("non-64/96/128 plain_prefill head=" + std::to_string(h) + " dyn=" + std::to_string(shape_agnostic));

            SDPAOclTilingInfo xe3_h, igpu_h, cri_h;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, rh, igpu_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
            EXPECT_NE(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_TRUE(same_tiling(xe3_h, igpu_h));
            EXPECT_TRUE(same_tiling(xe3_h, cri_h));
        }
    }

    // Negative: asymmetric head pairs involving 64 at plain_prefill fall through identically to Xe3.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{64, 32},
                                                                        {32, 64},
                                                                        {64, 40},
                                                                        {40, 64},
                                                                        {64, 48},
                                                                        {48, 64},
                                                                        {64, 56},
                                                                        {56, 64},
                                                                        {64, 96},
                                                                        {96, 64},
                                                                        {64, 128},
                                                                        {128, 64},
                                                                        {64, 256},
                                                                        {256, 64}}) {
        for (const bool shape_agnostic : {true, false}) {
            SCOPED_TRACE("asymmetric d64 plain_prefill " + std::to_string(kh) + "/" + std::to_string(vh) + " dyn=" + std::to_string(shape_agnostic));
            SDPAOclTilingRequest ra;
            ra.stage = SDPAOclTilingStage::plain_prefill;
            ra.k_head_size = kh;
            ra.v_head_size = vh;
            ra.f16_qkv = true;
            ra.shape_agnostic = shape_agnostic;
            ra.q_len = shape_agnostic ? 0 : 512;
            ra.n_keys = shape_agnostic ? 0 : 2048;

            SDPAOclTilingInfo xe3_a, cri_a;
            const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
            ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
            if (ok3) {
                EXPECT_TRUE(same_tiling(xe3_a, cri_a));
                EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
            }
        }
    }

    // Negative / stage-isolation: d=64 base, PA MIXED, and plain decode stay identical to Xe3 / integrated Xe3p, PA GENERATE
    // decode stays on 128-GRF (CRI SG=8 only for exact u4 group-4, leaving prefetch/GRF unset and igpu/Xe3/non-u4 unchanged),
    // and PA PREFILL d=64 retains its own micro_math=true / noncausal_kq_branch=false flags (0x17) and wide_reads=5.
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 64, 64, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 64, 64, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 64, 64, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
    }
    {
        SDPAOclTilingRequest r_pa64;
        r_pa64.stage = SDPAOclTilingStage::pa_prefill;
        r_pa64.k_head_size = 64;
        r_pa64.v_head_size = 64;
        SDPAOclTilingInfo cri_pa64;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa64, cri_pa64));
        EXPECT_EQ(cri_pa64.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_pa64.flags, 0x817u);
        EXPECT_EQ(cri_pa64.wide_reads, 5);
    }
    for (const bool few_heads : {false, true}) {
        SDPAOclTilingRequest r_mixed;
        r_mixed.stage = SDPAOclTilingStage::pa_mixed;
        r_mixed.k_head_size = 64;
        r_mixed.v_head_size = 64;
        r_mixed.few_heads = few_heads;

        SDPAOclTilingInfo xe3_m, igpu_m, dgpu_m;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_mixed, xe3_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_mixed, igpu_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed, dgpu_m));
        EXPECT_EQ(dgpu_m.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(xe3_m, igpu_m));
        EXPECT_TRUE(same_tiling(xe3_m, dgpu_m));
    }
    for (int mode = 0; mode < 4; ++mode) {  // f16, per-channel i8, per-channel u4, bf16
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r_dec;
                r_dec.stage = SDPAOclTilingStage::plain_decode;
                r_dec.k_head_size = 64;
                r_dec.v_head_size = 64;
                r_dec.f16_qkv = mode == 0;
                r_dec.i8_per_channel_kv = mode == 1;
                r_dec.u4_per_channel_kv = mode == 2;
                r_dec.mask_input = mask;
                r_dec.v_transposed = vt;

                SDPAOclTilingInfo xe3_d, igpu_d, dgpu_d;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_dec, xe3_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_dec, igpu_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_dec, dgpu_d));
                EXPECT_NE(dgpu_d.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_d, igpu_d));
                EXPECT_TRUE(same_tiling(xe3_d, dgpu_d));
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 64, 64, 32, 8, device_type::discrete_gpu);
        const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 64, 64, 32, 8);
        const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 64, 64, 32, 8);
        EXPECT_EQ(dec_xe3.sg_per_wg, 0u);
        EXPECT_EQ(dec_igpu.sg_per_wg, 0u);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_xe3.sg_per_wg);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_igpu.sg_per_wg);
        EXPECT_EQ(dec_xe3.prefetch_dist, -1);
        EXPECT_EQ(dec_igpu.prefetch_dist, -1);
        EXPECT_EQ(dec_dgpu.prefetch_dist, dec_xe3.prefetch_dist);
        EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_FALSE(dec_dgpu.grf_overridden);
    }

    // SDPA_OCL_XE3P_PLAIN_D64 env switch behavior:
    // - When getenv switches are compiled into the backend (-DSDPA_OCL_NO_GETENV=OFF), SDPA_OCL_XE3P_PLAIN_D64=0 disables
    //   only discrete Xe3p d=64 plain PREFILL (falling back to Xe3's 256-GRF 32x32 4x2 unmasked tile and 128-GRF 16x32 8x2
    //   masked table tile while retaining PA PREFILL d=64/d=96/d=128/d=256 and plain PREFILL d=96/unmasked d=128 512-GRF),
    //   and SDPA_OCL_XE3P_PLAIN_D64=1 / unset enables it.
    // - In the default production build (SDPA_OCL_NO_GETENV=ON), getenv is compiled out and plain d=64 stays enabled by default.
    SDPAOclTilingRequest r64_dyn;
    r64_dyn.stage = SDPAOclTilingStage::plain_prefill;
    r64_dyn.k_head_size = 64;
    r64_dyn.v_head_size = 64;
    r64_dyn.f16_qkv = true;
    r64_dyn.shape_agnostic = true;

    SDPAOclTilingRequest r64_static = r64_dyn;
    r64_static.shape_agnostic = false;
    r64_static.q_len = 512;
    r64_static.n_keys = 2048;

    SDPAOclTilingRequest r64_masked_static = r64_static;
    r64_masked_static.mask_input = true;

    SDPAOclTilingInfo xe3_dyn64, xe3_static64, xe3_masked_static64;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r64_dyn, xe3_dyn64));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r64_static, xe3_static64));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r64_masked_static, xe3_masked_static64));

    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_plain_d64("SDPA_OCL_XE3P_PLAIN_D64", "0");
            SDPAOclTilingInfo cri_dyn_off, cri_static_off, cri_masked_static_off;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_dyn, cri_dyn_off));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_static, cri_static_off));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_masked_static, cri_masked_static_off));
            EXPECT_TRUE(same_tiling(xe3_dyn64, cri_dyn_off));
            EXPECT_EQ(cri_dyn_off.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(cri_dyn_off.sg_per_wg, 8);
            EXPECT_EQ(cri_dyn_off.wide_reads, 1);
            EXPECT_TRUE(same_tiling(xe3_static64, cri_static_off));
            EXPECT_EQ(cri_static_off.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(cri_static_off.sg_per_wg, 8);
            EXPECT_TRUE(same_tiling(xe3_masked_static64, cri_masked_static_off));
            EXPECT_EQ(cri_masked_static_off.grf_mode, SDPAOclGrfMode::grf_128);
            EXPECT_EQ(cri_masked_static_off.sg_per_wg, 16);

            for (const size_t h : {64u, 96u, 128u, 256u}) {
                SDPAOclTilingRequest r_pa;
                r_pa.stage = SDPAOclTilingStage::pa_prefill;
                r_pa.k_head_size = h;
                r_pa.v_head_size = h;
                SDPAOclTilingInfo cri_pa;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa, cri_pa));
                EXPECT_EQ(cri_pa.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_pa.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri_pa.flags, 0x817u);
                EXPECT_EQ(cri_pa.wide_reads, h == 64u ? 5 : 1);
            }
            for (const size_t h : {96u, 128u, 256u}) {
                SDPAOclTilingRequest r_plain = r64_dyn;
                r_plain.k_head_size = h;
                r_plain.v_head_size = h;
                SDPAOclTilingInfo cri_plain;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, cri_plain));
                EXPECT_EQ(cri_plain.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_plain.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri_plain.kq_sg_tile_queries, h == 256u ? 32 : 64);
                EXPECT_EQ(cri_plain.flags, 0x887u);
            }
        }
        {
            scoped_test_env_var enable_plain_d64("SDPA_OCL_XE3P_PLAIN_D64", "1");
            SDPAOclTilingInfo cri_dyn_on, cri_static_on, cri_masked_static_on;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_dyn, cri_dyn_on));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_static, cri_static_on));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_masked_static, cri_masked_static_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain64, cri_dyn_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain64, cri_static_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain64, cri_masked_static_on));
        }
        SDPAOclTilingInfo cri_restored;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_dyn, cri_restored));
        EXPECT_TRUE(same_tiling(ref_cri_plain64, cri_restored));
    } else {
        scoped_test_env_var ignored_disable_plain_d64("SDPA_OCL_XE3P_PLAIN_D64", "0");
        SDPAOclTilingInfo cri_prod_dyn, cri_prod_static, cri_prod_masked_static;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_dyn, cri_prod_dyn));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_static, cri_prod_static));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64_masked_static, cri_prod_masked_static));
        EXPECT_TRUE(same_tiling(ref_cri_plain64, cri_prod_dyn));
        EXPECT_TRUE(same_tiling(ref_cri_plain64, cri_prod_static));
        EXPECT_TRUE(same_tiling(ref_cri_plain64, cri_prod_masked_static));
        EXPECT_EQ(cri_prod_dyn.grf_mode, SDPAOclGrfMode::grf_512);
    }
}

// Pin discrete Xe3p plain SDPA PREFILL exact head 96 with f16 Q/K/V (positive / negative gating across static and
// shape-agnostic shapes, mask_input / v_transposed, integrated/generic arches, bf16 and compressed K/V, all other
// non-{64,96,128} exact heads including 72/80/112, asymmetric head pairs, PA / MIXED / decode stages, and
// SDPA_OCL_XE3P_PLAIN_D96 env switch behavior when getenv switches are compiled vs default SDPA_OCL_NO_GETENV production build).
TEST(SdpaOclTiling, DiscreteXe3pPlainPrefillD96) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    struct plain_shape_case {
        bool shape_agnostic;
        int64_t q_len;
        int64_t n_keys;
        bool mirror_on_xe3;
    };
    const std::vector<plain_shape_case> shape_cases = {
        {true, 0, 0, false},          // shape-agnostic
        {false, 64, 512, false},      // static below mirror threshold
        {false, 512, 2048, true},     // static 512q/2048kv (mirror threshold)
        {false, 1024, 4096, true},    // static 1024q/4096kv
    };

    SDPAOclTilingInfo ref_cri_plain96{};
    bool have_ref = false;

    for (const auto& sc : shape_cases) {
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r96;
                r96.stage = SDPAOclTilingStage::plain_prefill;
                r96.k_head_size = 96;
                r96.v_head_size = 96;
                r96.f16_qkv = true;
                r96.mask_input = mask;
                r96.v_transposed = vt;
                r96.shape_agnostic = sc.shape_agnostic;
                r96.q_len = sc.q_len;
                r96.n_keys = sc.n_keys;
                SCOPED_TRACE(describe(r96) + " q=" + std::to_string(sc.q_len) + " k=" + std::to_string(sc.n_keys));

                SDPAOclTilingInfo hpc96, xe2_igpu96, xe2_dgpu96, xe3_igpu96, xe3_dgpu96, xe3p_igpu96, cri96;
                auto r96_dgpu = r96;
                r96_dgpu.dev_type = device_type::discrete_gpu;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r96_dgpu, hpc96));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r96, xe2_igpu96));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r96_dgpu, xe2_dgpu96));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r96, xe3_igpu96));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r96_dgpu, xe3_dgpu96));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r96, xe3p_igpu96));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96, cri96));

                // Integrated Xe3p and generic Xe_HPC / Xe2 / Xe3 remain untouched (no 512 GRF).
                EXPECT_TRUE(same_tiling(xe2_igpu96, hpc96));
                EXPECT_TRUE(same_tiling(xe2_igpu96, xe2_dgpu96));
                EXPECT_TRUE(same_tiling(xe3_igpu96, xe3_dgpu96));
                EXPECT_TRUE(same_tiling(xe3_igpu96, xe3p_igpu96));
                EXPECT_NE(xe3p_igpu96.grf_mode, SDPAOclGrfMode::grf_512);
                if (sc.mirror_on_xe3) {
                    EXPECT_EQ(xe3p_igpu96.sg_per_wg, 32);
                    EXPECT_EQ(xe3p_igpu96.grf_mode, SDPAOclGrfMode::grf_256);
                    EXPECT_EQ(xe3p_igpu96.kq_sg_tile_keys, 16);
                    EXPECT_EQ(xe3p_igpu96.kq_sg_tile_queries, 64);
                    EXPECT_EQ(xe3p_igpu96.flags, 0x07u);
                } else {
                    EXPECT_EQ(xe3p_igpu96.sg_per_wg, 8);
                    EXPECT_EQ(xe3p_igpu96.grf_mode, SDPAOclGrfMode::grf_256);
                    EXPECT_EQ(xe3p_igpu96.kq_sg_tile_keys, 16);
                    EXPECT_EQ(xe3p_igpu96.kq_sg_tile_queries, 32);
                    EXPECT_EQ(xe3p_igpu96.flags, 0x87u);
                }

                // Positive: discrete Xe3p plain PREFILL exact 96/96 f16 selects 512-GRF 32x64 (8x2 SG = 256x128 WG),
                // SV solved at 128 (16x64, 8x2), wide_reads=1, micro_math=false, noncausal_kq_branch=true.
                EXPECT_FALSE(same_tiling(xe3_igpu96, cri96));
                EXPECT_EQ(cri96.dev_type, device_type::discrete_gpu);
                EXPECT_EQ(cri96.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
                EXPECT_EQ(cri96.k_head_size, 96u);
                EXPECT_EQ(cri96.v_head_size, 96u);
                EXPECT_EQ(cri96.subgroup_size, 16);
                EXPECT_EQ(cri96.sg_per_wg, 16);
                EXPECT_EQ(cri96.wg_size, 256);
                EXPECT_EQ(cri96.max_wg_size, 256u);
                EXPECT_EQ(cri96.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri96.grf_count, 512);
                EXPECT_EQ(cri96.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri96.kq_sg_tile_queries, 64);
                EXPECT_EQ(cri96.kq_sg_per_wg_keys, 8);
                EXPECT_EQ(cri96.kq_sg_per_wg_queries, 2);
                EXPECT_EQ(cri96.kq_wg_tile_keys, 256);
                EXPECT_EQ(cri96.kq_wg_tile_queries, 128);
                EXPECT_EQ(cri96.sv_sg_tile_values, 16);
                EXPECT_EQ(cri96.sv_sg_tile_scores, 64);
                EXPECT_EQ(cri96.sv_sg_per_wg_values, 8);
                EXPECT_EQ(cri96.sv_sg_per_wg_scores, 2);
                EXPECT_EQ(static_cast<size_t>(cri96.sv_sg_tile_values * cri96.sv_sg_per_wg_values), 128u);
                EXPECT_EQ(cri96.slm_bytes, 102912u);
                // Flags bits: large_grf(0) | prefill_pipeline(1) | v_prefetch(2) | noncausal_kq_branch(7) = 0x87;
                // micro_math(4), v_prefetch_l3(3), mixed_prefetch_*(5,6), plain_decode(8), causal_skip_off(9), v_i8_convert(10) off.
                EXPECT_EQ(cri96.flags, 0x887u);
                EXPECT_EQ(cri96.flags & (1U << 4), 0U) << "plain SDPA must keep micro_math=false";
                EXPECT_NE(cri96.flags & (1U << 7), 0U) << "noncausal_kq_branch must be true";
                EXPECT_EQ(cri96.wide_reads, 1);
                EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, cri96.grf_mode), " -cl-intel-512-GRF-per-thread");
                expect_valid_tiling(gpu_arch::xe3p, cri96, 96, 96, 128u * 1024);
                for (const auto older : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3}) {
                    EXPECT_FALSE(sdpa_ocl_tiling_fits_device(older, 96, cri96)) << "arch " << static_cast<int>(older);
                }

                if (!have_ref) {
                    ref_cri_plain96 = cri96;
                    have_ref = true;
                } else {
                    // Compile-time / runtime agreement: static and shape-agnostic requests produce the exact same tiling.
                    EXPECT_TRUE(same_tiling(ref_cri_plain96, cri96));
                }
            }
        }
    }

    // Negative: bf16 Q/K/V and compressed K/V (per-channel i8 / u4, plus defensive i8/u4 flags even if f16_qkv were left true)
    // at exact 96/96 plain_prefill do not select discrete Xe3p 512-GRF.
    for (const auto& sc : shape_cases) {
        for (int mode = 0; mode < 3; ++mode) {  // 0: bf16 / planar compressed, 1: per-channel i8, 2: per-channel u4
            SDPAOclTilingRequest r_non_f16;
            r_non_f16.stage = SDPAOclTilingStage::plain_prefill;
            r_non_f16.k_head_size = 96;
            r_non_f16.v_head_size = 96;
            r_non_f16.f16_qkv = false;
            r_non_f16.i8_per_channel_kv = mode == 1;
            r_non_f16.u4_per_channel_kv = mode == 2;
            r_non_f16.shape_agnostic = sc.shape_agnostic;
            r_non_f16.q_len = sc.q_len;
            r_non_f16.n_keys = sc.n_keys;
            SCOPED_TRACE("non-f16 mode=" + std::to_string(mode) + " " + describe(r_non_f16));

            SDPAOclTilingInfo xe3_nf, igpu_nf, cri_nf;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_non_f16, xe3_nf));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_non_f16, igpu_nf));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_non_f16, cri_nf));
            EXPECT_NE(cri_nf.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_TRUE(same_tiling(xe3_nf, igpu_nf));
            EXPECT_TRUE(same_tiling(xe3_nf, cri_nf));
        }
    }

    // Negative: every head in kHeads other than 64, 96, 128 and 256 (including d_max=128 siblings 72, 80, 112) at plain_prefill f16 stays identical to Xe3.
    for (const size_t h : kHeads) {
        if (h == 64 || h == 96 || h == 128 || h == 256) {
            continue;
        }
        for (const bool shape_agnostic : {true, false}) {
            SDPAOclTilingRequest rh;
            rh.stage = SDPAOclTilingStage::plain_prefill;
            rh.k_head_size = h;
            rh.v_head_size = h;
            rh.f16_qkv = true;
            rh.shape_agnostic = shape_agnostic;
            rh.q_len = shape_agnostic ? 0 : 512;
            rh.n_keys = shape_agnostic ? 0 : 2048;
            SCOPED_TRACE("non-64/96/128/256 plain_prefill head=" + std::to_string(h) + " dyn=" + std::to_string(shape_agnostic));

            SDPAOclTilingInfo xe3_h, igpu_h, cri_h;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, rh, igpu_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
            EXPECT_NE(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_TRUE(same_tiling(xe3_h, igpu_h));
            EXPECT_TRUE(same_tiling(xe3_h, cri_h));
        }
    }

    // Negative: asymmetric head pairs involving 96 at plain_prefill fall through identically to Xe3.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{96, 64},
                                                                        {64, 96},
                                                                        {96, 72},
                                                                        {72, 96},
                                                                        {96, 80},
                                                                        {80, 96},
                                                                        {96, 112},
                                                                        {112, 96},
                                                                        {96, 128},
                                                                        {128, 96},
                                                                        {96, 256},
                                                                        {256, 96}}) {
        for (const bool shape_agnostic : {true, false}) {
            SCOPED_TRACE("asymmetric d96 plain_prefill " + std::to_string(kh) + "/" + std::to_string(vh) + " dyn=" + std::to_string(shape_agnostic));
            SDPAOclTilingRequest ra;
            ra.stage = SDPAOclTilingStage::plain_prefill;
            ra.k_head_size = kh;
            ra.v_head_size = vh;
            ra.f16_qkv = true;
            ra.shape_agnostic = shape_agnostic;
            ra.q_len = shape_agnostic ? 0 : 512;
            ra.n_keys = shape_agnostic ? 0 : 2048;

            SDPAOclTilingInfo xe3_a, cri_a;
            const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
            ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
            if (ok3) {
                EXPECT_TRUE(same_tiling(xe3_a, cri_a));
                EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
            }
        }
    }

    // Negative / stage-isolation: d=96 base, plain decode, and PA GENERATE decode stay identical to Xe3 / integrated Xe3p,
    // while PA PREFILL d=96 (512-GRF, flags=0x17) and PA MIXED d=96 (128-GRF, flags=0x70) remain isolated on their own tilings.
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 96, 96, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 96, 96, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 96, 96, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
    }
    {
        SDPAOclTilingRequest r_pa96;
        r_pa96.stage = SDPAOclTilingStage::pa_prefill;
        r_pa96.k_head_size = 96;
        r_pa96.v_head_size = 96;
        SDPAOclTilingInfo cri_pa96;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa96, cri_pa96));
        EXPECT_EQ(cri_pa96.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_pa96.flags, 0x817u);
    }
    for (const bool few_heads : {false, true}) {
        SDPAOclTilingRequest r_mixed;
        r_mixed.stage = SDPAOclTilingStage::pa_mixed;
        r_mixed.k_head_size = 96;
        r_mixed.v_head_size = 96;
        r_mixed.few_heads = few_heads;

        SDPAOclTilingInfo xe3_m, igpu_m, dgpu_m;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_mixed, xe3_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_mixed, igpu_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed, dgpu_m));
        EXPECT_EQ(igpu_m.grf_mode, SDPAOclGrfMode::grf_256);
        EXPECT_TRUE(same_tiling(xe3_m, igpu_m));
        EXPECT_EQ(dgpu_m.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(dgpu_m.flags, 0x70u);
        EXPECT_FALSE(same_tiling(xe3_m, dgpu_m));
        EXPECT_FALSE(same_tiling(ref_cri_plain96, dgpu_m));
    }
    for (int mode = 0; mode < 4; ++mode) {  // f16, per-channel i8, per-channel u4, bf16
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r_dec;
                r_dec.stage = SDPAOclTilingStage::plain_decode;
                r_dec.k_head_size = 96;
                r_dec.v_head_size = 96;
                r_dec.f16_qkv = mode == 0;
                r_dec.i8_per_channel_kv = mode == 1;
                r_dec.u4_per_channel_kv = mode == 2;
                r_dec.mask_input = mask;
                r_dec.v_transposed = vt;

                SDPAOclTilingInfo xe3_d, igpu_d, dgpu_d;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_dec, xe3_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_dec, igpu_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_dec, dgpu_d));
                EXPECT_NE(dgpu_d.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_d, igpu_d));
                EXPECT_TRUE(same_tiling(xe3_d, dgpu_d));
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 96, 96, 32, 8, device_type::discrete_gpu);
        const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 96, 96, 32, 8);
        const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 96, 96, 32, 8);
        EXPECT_EQ(dec_dgpu.sg_per_wg, dec_xe3.sg_per_wg);
        EXPECT_EQ(dec_dgpu.sg_per_wg, dec_igpu.sg_per_wg);
        EXPECT_EQ(dec_dgpu.prefetch_dist, dec_xe3.prefetch_dist);
        EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_FALSE(dec_dgpu.grf_overridden);
    }

    // SDPA_OCL_XE3P_PLAIN_D96 env switch behavior:
    // - When getenv switches are compiled into the backend (-DSDPA_OCL_NO_GETENV=OFF), SDPA_OCL_XE3P_PLAIN_D96=0 disables
    //   only discrete Xe3p d=96 plain PREFILL (falling back to Xe3's 256-GRF 16x32 4x2 shape-agnostic tile and 16x64 16x2
    //   static mirror tile while retaining PA PREFILL d=64/d=96/d=128/d=256 512-GRF), and SDPA_OCL_XE3P_PLAIN_D96=1 / unset
    //   enables it.
    // - In the default production build (SDPA_OCL_NO_GETENV=ON), getenv is compiled out and plain d=96 stays enabled by default.
    SDPAOclTilingRequest r96_dyn;
    r96_dyn.stage = SDPAOclTilingStage::plain_prefill;
    r96_dyn.k_head_size = 96;
    r96_dyn.v_head_size = 96;
    r96_dyn.f16_qkv = true;
    r96_dyn.shape_agnostic = true;

    SDPAOclTilingRequest r96_static = r96_dyn;
    r96_static.shape_agnostic = false;
    r96_static.q_len = 512;
    r96_static.n_keys = 2048;

    SDPAOclTilingInfo xe3_dyn96, xe3_static96;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r96_dyn, xe3_dyn96));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r96_static, xe3_static96));

    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_plain_d96("SDPA_OCL_XE3P_PLAIN_D96", "0");
            SDPAOclTilingInfo cri_dyn_off, cri_static_off;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96_dyn, cri_dyn_off));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96_static, cri_static_off));
            EXPECT_TRUE(same_tiling(xe3_dyn96, cri_dyn_off));
            EXPECT_EQ(cri_dyn_off.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(cri_dyn_off.sg_per_wg, 8);
            EXPECT_TRUE(same_tiling(xe3_static96, cri_static_off));
            EXPECT_EQ(cri_static_off.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(cri_static_off.sg_per_wg, 32);

            for (const size_t h : {64u, 96u, 128u, 256u}) {
                SDPAOclTilingRequest r_pa;
                r_pa.stage = SDPAOclTilingStage::pa_prefill;
                r_pa.k_head_size = h;
                r_pa.v_head_size = h;
                SDPAOclTilingInfo cri_pa;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa, cri_pa));
                EXPECT_EQ(cri_pa.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_pa.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri_pa.flags, 0x817u);
            }
            for (const size_t h : {64u, 128u, 256u}) {
                SDPAOclTilingRequest r_plain = r96_dyn;
                r_plain.k_head_size = h;
                r_plain.v_head_size = h;
                SDPAOclTilingInfo cri_plain;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, cri_plain));
                EXPECT_EQ(cri_plain.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_plain.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri_plain.kq_sg_tile_queries, h == 256u ? 32 : 64);
            for (const bool few_heads : {false, true}) {
                SDPAOclTilingRequest r_mixed96;
                r_mixed96.stage = SDPAOclTilingStage::pa_mixed;
                r_mixed96.k_head_size = 96;
                r_mixed96.v_head_size = 96;
                r_mixed96.few_heads = few_heads;
                SDPAOclTilingInfo cri_mixed96;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed96, cri_mixed96));
                EXPECT_EQ(cri_mixed96.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_mixed96.flags, 0x70u);
            }
                EXPECT_EQ(cri_plain.flags, 0x887u);
            }
        }
        {
            scoped_test_env_var enable_plain_d96("SDPA_OCL_XE3P_PLAIN_D96", "1");
            SDPAOclTilingInfo cri_dyn_on, cri_static_on;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96_dyn, cri_dyn_on));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96_static, cri_static_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain96, cri_dyn_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain96, cri_static_on));
        }
        SDPAOclTilingInfo cri_restored;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96_dyn, cri_restored));
        EXPECT_TRUE(same_tiling(ref_cri_plain96, cri_restored));
    } else {
        scoped_test_env_var ignored_disable_plain_d96("SDPA_OCL_XE3P_PLAIN_D96", "0");
        SDPAOclTilingInfo cri_prod_dyn, cri_prod_static;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96_dyn, cri_prod_dyn));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96_static, cri_prod_static));
        EXPECT_TRUE(same_tiling(ref_cri_plain96, cri_prod_dyn));
        EXPECT_TRUE(same_tiling(ref_cri_plain96, cri_prod_static));
        EXPECT_EQ(cri_prod_dyn.grf_mode, SDPAOclGrfMode::grf_512);
    }
}

// Discrete Xe3p plain SDPA PREFILL at exact head size 128/128: unmasked f16 Q/K/V, separate from plain d=64 and d=96
// (positive / negative gating across static, unaligned static and shape-agnostic shapes, mask_input=true falling back to Xe3
// 256-GRF across both SDPA_OCL_XE3P_PLAIN_D128 ON and OFF, v_transposed, integrated/generic arches, bf16 and compressed K/V,
// all non-{64,96,128} exact heads including d_max=128 siblings 72/80/112, asymmetric head pairs, PA / MIXED / decode
// stages, and SDPA_OCL_XE3P_PLAIN_D128 env switch isolation from SDPA_OCL_XE3P_PLAIN_D64/D96 and PA PREFILL).
TEST(SdpaOclTiling, DiscreteXe3pPlainPrefillD128) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    struct plain_shape_case {
        bool shape_agnostic;
        int64_t q_len;
        int64_t n_keys;
        bool mirror_on_xe3;
    };
    const std::vector<plain_shape_case> shape_cases = {
        {true, 0, 0, false},          // shape-agnostic (dynamic)
        {false, 64, 512, false},      // static below mirror threshold
        {false, 97, 1500, false},     // unaligned static below mirror threshold
        {false, 512, 2048, true},     // static 512q/2048kv (mirror threshold)
        {false, 300, 2500, true},     // unaligned static above mirror threshold
        {false, 1024, 4096, true},    // static 1024q/4096kv
    };

    SDPAOclTilingInfo ref_cri_plain128{};
    bool have_ref = false;

    for (const auto& sc : shape_cases) {
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r128;
                r128.stage = SDPAOclTilingStage::plain_prefill;
                r128.k_head_size = 128;
                r128.v_head_size = 128;
                r128.f16_qkv = true;
                r128.mask_input = mask;
                r128.v_transposed = vt;
                r128.shape_agnostic = sc.shape_agnostic;
                r128.q_len = sc.q_len;
                r128.n_keys = sc.n_keys;
                SCOPED_TRACE(describe(r128) + " q=" + std::to_string(sc.q_len) + " k=" + std::to_string(sc.n_keys));

                SDPAOclTilingInfo hpc128, xe2_igpu128, xe2_dgpu128, xe3_igpu128, xe3_dgpu128, xe3p_igpu128, cri128;
                auto r128_dgpu = r128;
                r128_dgpu.dev_type = device_type::discrete_gpu;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r128_dgpu, hpc128));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r128, xe2_igpu128));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r128_dgpu, xe2_dgpu128));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r128, xe3_igpu128));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r128_dgpu, xe3_dgpu128));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r128, xe3p_igpu128));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128, cri128));

                // Integrated Xe3p and generic Xe_HPC / Xe2 / Xe3 remain untouched (no 512 GRF).
                EXPECT_TRUE(same_tiling(xe2_igpu128, hpc128));
                EXPECT_TRUE(same_tiling(xe2_igpu128, xe2_dgpu128));
                EXPECT_TRUE(same_tiling(xe3_igpu128, xe3_dgpu128));
                EXPECT_TRUE(same_tiling(xe3_igpu128, xe3p_igpu128));
                EXPECT_NE(xe3p_igpu128.grf_mode, SDPAOclGrfMode::grf_512);
                if (sc.mirror_on_xe3) {
                    EXPECT_EQ(xe3p_igpu128.sg_per_wg, 32);
                    EXPECT_EQ(xe3p_igpu128.grf_mode, SDPAOclGrfMode::grf_256);
                    EXPECT_EQ(xe3p_igpu128.kq_sg_tile_keys, 16);
                    EXPECT_EQ(xe3p_igpu128.kq_sg_tile_queries, 64);
                    EXPECT_EQ(xe3p_igpu128.flags, 0x07u);
                } else {
                    EXPECT_EQ(xe3p_igpu128.sg_per_wg, 8);
                    EXPECT_EQ(xe3p_igpu128.grf_mode, SDPAOclGrfMode::grf_256);
                    EXPECT_EQ(xe3p_igpu128.kq_sg_tile_keys, 16);
                    EXPECT_EQ(xe3p_igpu128.kq_sg_tile_queries, 32);
                    EXPECT_EQ(xe3p_igpu128.flags, 0x87u);
                }

                if (!mask) {
                    // Positive: discrete Xe3p plain PREFILL exact 128/128 unmasked f16 selects 512-GRF 32x64 (8x2 SG = 256x128 WG),
                    // SV solved at vd_max=128 (16x64, 8x2), wide_reads=1, micro_math=false, noncausal_kq_branch=true.
                    EXPECT_FALSE(same_tiling(xe3_igpu128, cri128));
                    EXPECT_EQ(cri128.dev_type, device_type::discrete_gpu);
                    EXPECT_EQ(cri128.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
                    EXPECT_EQ(cri128.k_head_size, 128u);
                    EXPECT_EQ(cri128.v_head_size, 128u);
                    EXPECT_EQ(cri128.subgroup_size, 16);
                    EXPECT_EQ(cri128.sg_per_wg, 16);
                    EXPECT_EQ(cri128.wg_size, 256);
                    EXPECT_EQ(cri128.max_wg_size, 256u);
                    EXPECT_EQ(cri128.grf_mode, SDPAOclGrfMode::grf_512);
                    EXPECT_EQ(cri128.grf_count, 512);
                    EXPECT_EQ(cri128.kq_sg_tile_keys, 32);
                    EXPECT_EQ(cri128.kq_sg_tile_queries, 64);
                    EXPECT_EQ(cri128.kq_sg_per_wg_keys, 8);
                    EXPECT_EQ(cri128.kq_sg_per_wg_queries, 2);
                    EXPECT_EQ(cri128.kq_wg_tile_keys, 256);
                    EXPECT_EQ(cri128.kq_wg_tile_queries, 128);
                    EXPECT_EQ(cri128.sv_sg_tile_values, 16);
                    EXPECT_EQ(cri128.sv_sg_tile_scores, 64);
                    EXPECT_EQ(cri128.sv_sg_per_wg_values, 8);
                    EXPECT_EQ(cri128.sv_sg_per_wg_scores, 2);
                    EXPECT_EQ(static_cast<size_t>(cri128.sv_sg_tile_values * cri128.sv_sg_per_wg_values), 128u);
                    EXPECT_EQ(static_cast<size_t>(cri128.sv_sg_tile_values * cri128.sv_sg_per_wg_values), cri128.v_head_size);
                    EXPECT_EQ(cri128.slm_bytes, 102912u);
                    // Flags bits: large_grf(0) | prefill_pipeline(1) | v_prefetch(2) | noncausal_kq_branch(7) = 0x87;
                    // micro_math(4), v_prefetch_l3(3), mixed_prefetch_*(5,6), plain_decode(8), causal_skip_off(9), v_i8_convert(10) off.
                    EXPECT_EQ(cri128.flags, 0x887u);
                    EXPECT_EQ(cri128.flags & (1U << 4), 0U) << "plain SDPA must keep micro_math=false";
                    EXPECT_NE(cri128.flags & (1U << 7), 0U) << "noncausal_kq_branch must be true";
                    EXPECT_EQ(cri128.wide_reads, 1);
                    EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, cri128.grf_mode), " -cl-intel-512-GRF-per-thread");
                    expect_valid_tiling(gpu_arch::xe3p, cri128, 128, 128, 128u * 1024);
                    for (const auto older : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3}) {
                        EXPECT_FALSE(sdpa_ocl_tiling_fits_device(older, 128, cri128)) << "arch " << static_cast<int>(older);
                    }

                    if (!have_ref) {
                        ref_cri_plain128 = cri128;
                        have_ref = true;
                    } else {
                        // Compile-time / runtime agreement: unmasked static and shape-agnostic requests produce the exact same tiling.
                        EXPECT_TRUE(same_tiling(ref_cri_plain128, cri128));
                    }
                } else {
                    // Negative: explicit-mask plain PREFILL exact 128/128 f16 falls through identically to Xe3's 256-GRF fallback
                    // (16x32 4x2 = 8 SG shape-agnostic / small static, or 16x64 16x2 = 32 SG static mirror).
                    EXPECT_EQ(cri128.dev_type, device_type::discrete_gpu);
                    EXPECT_EQ(cri128.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
                    EXPECT_TRUE(same_tiling(xe3_igpu128, cri128));
                    EXPECT_TRUE(same_tiling(xe3_dgpu128, cri128));
                    EXPECT_TRUE(same_tiling(xe3p_igpu128, cri128));
                    EXPECT_EQ(cri128.grf_mode, SDPAOclGrfMode::grf_256);
                    EXPECT_EQ(cri128.grf_count, 256);
                    EXPECT_NE(cri128.grf_mode, SDPAOclGrfMode::grf_512);
                    EXPECT_EQ(cri128.sg_per_wg, sc.mirror_on_xe3 ? 32 : 8);
                    EXPECT_EQ(cri128.flags, sc.mirror_on_xe3 ? 0x07u : 0x87u);
                    expect_valid_tiling(gpu_arch::xe3p, cri128, 128, 128, 128u * 1024);
                }
            }
        }
    }

    // Negative: bf16 Q/K/V and compressed K/V (per-channel i8 / u4, plus defensive i8/u4 flags even if f16_qkv were left true)
    // at exact 128/128 plain_prefill do not select discrete Xe3p 512-GRF.
    for (const auto& sc : shape_cases) {
        for (int mode = 0; mode < 5; ++mode) {
            // 0: bf16 / planar compressed, 1: per-channel i8, 2: per-channel u4,
            // 3: defensive i8_per_channel_kv with f16_qkv=true, 4: defensive u4_per_channel_kv with f16_qkv=true
            SDPAOclTilingRequest r_non_f16;
            r_non_f16.stage = SDPAOclTilingStage::plain_prefill;
            r_non_f16.k_head_size = 128;
            r_non_f16.v_head_size = 128;
            r_non_f16.f16_qkv = mode >= 3;
            r_non_f16.i8_per_channel_kv = (mode == 1 || mode == 3);
            r_non_f16.u4_per_channel_kv = (mode == 2 || mode == 4);
            r_non_f16.shape_agnostic = sc.shape_agnostic;
            r_non_f16.q_len = sc.q_len;
            r_non_f16.n_keys = sc.n_keys;
            SCOPED_TRACE("non-f16 mode=" + std::to_string(mode) + " " + describe(r_non_f16));

            SDPAOclTilingInfo xe3_nf, igpu_nf, cri_nf;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_non_f16, xe3_nf));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_non_f16, igpu_nf));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_non_f16, cri_nf));
            EXPECT_NE(cri_nf.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_TRUE(same_tiling(xe3_nf, igpu_nf));
            EXPECT_TRUE(same_tiling(xe3_nf, cri_nf));
        }
    }

    // Negative: every head in kHeads other than 64, 96, 128 and 256 (including d_max=128 siblings 72, 80, 112) at plain_prefill f16 stays identical to Xe3.
    for (const size_t h : kHeads) {
        if (h == 64 || h == 96 || h == 128 || h == 256) {
            continue;
        }
        for (const bool shape_agnostic : {true, false}) {
            SDPAOclTilingRequest rh;
            rh.stage = SDPAOclTilingStage::plain_prefill;
            rh.k_head_size = h;
            rh.v_head_size = h;
            rh.f16_qkv = true;
            rh.shape_agnostic = shape_agnostic;
            rh.q_len = shape_agnostic ? 0 : 512;
            rh.n_keys = shape_agnostic ? 0 : 2048;
            SCOPED_TRACE("non-64/96/128/256 plain_prefill head=" + std::to_string(h) + " dyn=" + std::to_string(shape_agnostic));

            SDPAOclTilingInfo xe3_h, igpu_h, cri_h;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, rh, igpu_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
            EXPECT_NE(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_TRUE(same_tiling(xe3_h, igpu_h));
            EXPECT_TRUE(same_tiling(xe3_h, cri_h));
        }
    }

    // Negative: asymmetric head pairs involving 128 at plain_prefill fall through identically to Xe3.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{128, 64},
                                                                        {64, 128},
                                                                        {128, 72},
                                                                        {72, 128},
                                                                        {128, 80},
                                                                        {80, 128},
                                                                        {128, 96},
                                                                        {96, 128},
                                                                        {128, 112},
                                                                        {112, 128},
                                                                        {128, 256},
                                                                        {256, 128}}) {
        for (const bool shape_agnostic : {true, false}) {
            SCOPED_TRACE("asymmetric d128 plain_prefill " + std::to_string(kh) + "/" + std::to_string(vh) + " dyn=" + std::to_string(shape_agnostic));
            SDPAOclTilingRequest ra;
            ra.stage = SDPAOclTilingStage::plain_prefill;
            ra.k_head_size = kh;
            ra.v_head_size = vh;
            ra.f16_qkv = true;
            ra.shape_agnostic = shape_agnostic;
            ra.q_len = shape_agnostic ? 0 : 512;
            ra.n_keys = shape_agnostic ? 0 : 2048;

            SDPAOclTilingInfo xe3_a, cri_a;
            const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
            ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
            if (ok3) {
                EXPECT_TRUE(same_tiling(xe3_a, cri_a));
                EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
            }
        }
    }

    // Negative / stage-isolation: d=128 base, plain decode, and PA GENERATE decode stay identical to Xe3 / integrated Xe3p,
    // while PA PREFILL d=128 (512-GRF, flags=0x17) and PA MIXED d=128 (128-GRF, flags=0x70) remain isolated on their own tilings.
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 128, 128, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 128, 128, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 128, 128, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
    }
    {
        SDPAOclTilingRequest r_pa128;
        r_pa128.stage = SDPAOclTilingStage::pa_prefill;
        r_pa128.k_head_size = 128;
        r_pa128.v_head_size = 128;
        SDPAOclTilingInfo cri_pa128;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa128, cri_pa128));
        EXPECT_EQ(cri_pa128.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_pa128.flags, 0x817u);
    }
    for (const bool few_heads : {false, true}) {
        SDPAOclTilingRequest r_mixed;
        r_mixed.stage = SDPAOclTilingStage::pa_mixed;
        r_mixed.k_head_size = 128;
        r_mixed.v_head_size = 128;
        r_mixed.few_heads = few_heads;

        SDPAOclTilingInfo xe3_m, igpu_m, dgpu_m;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_mixed, xe3_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_mixed, igpu_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed, dgpu_m));
        EXPECT_EQ(igpu_m.grf_mode, SDPAOclGrfMode::grf_256);
        EXPECT_TRUE(same_tiling(xe3_m, igpu_m));
        EXPECT_EQ(dgpu_m.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(dgpu_m.flags, 0x70u);
        EXPECT_FALSE(same_tiling(xe3_m, dgpu_m));
        EXPECT_FALSE(same_tiling(ref_cri_plain128, dgpu_m));
    }
    for (int mode = 0; mode < 4; ++mode) {  // f16, per-channel i8, per-channel u4, bf16
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r_dec;
                r_dec.stage = SDPAOclTilingStage::plain_decode;
                r_dec.k_head_size = 128;
                r_dec.v_head_size = 128;
                r_dec.f16_qkv = mode == 0;
                r_dec.i8_per_channel_kv = mode == 1;
                r_dec.u4_per_channel_kv = mode == 2;
                r_dec.mask_input = mask;
                r_dec.v_transposed = vt;

                SDPAOclTilingInfo xe3_d, igpu_d, dgpu_d;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_dec, xe3_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_dec, igpu_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_dec, dgpu_d));
                EXPECT_NE(dgpu_d.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_d, igpu_d));
                EXPECT_TRUE(same_tiling(xe3_d, dgpu_d));
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 128, 128, 32, 8, device_type::discrete_gpu);
        const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 128, 128, 32, 8);
        const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 128, 128, 32, 8);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_xe3.sg_per_wg);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_igpu.sg_per_wg);
        EXPECT_EQ(dec_dgpu.prefetch_dist, kv_u4 ? 4 : dec_xe3.prefetch_dist);
        EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_FALSE(dec_dgpu.grf_overridden);
    }

    // SDPA_OCL_XE3P_PLAIN_D128 env switch behavior:
    // - When getenv switches are compiled into the backend (-DSDPA_OCL_NO_GETENV=OFF), SDPA_OCL_XE3P_PLAIN_D128=0 disables
    //   only discrete Xe3p unmasked d=128 plain PREFILL (falling back to Xe3's 256-GRF 16x32 4x2 shape-agnostic tile and
    //   16x64 16x2 static mirror tile while retaining plain PREFILL d=96 512-GRF and PA PREFILL d=64/d=96/d=128/d=256
    //   512-GRF), and SDPA_OCL_XE3P_PLAIN_D128=1 / unset enables unmasked d=128; masked d=128 plain PREFILL requests
    //   always equal the Xe3 256-GRF fallback with the switch both ON and OFF.
    // - In the default production build (SDPA_OCL_NO_GETENV=ON), getenv is compiled out: unmasked plain d=128 stays enabled
    //   at 512-GRF while masked plain d=128 requests still equal the Xe3 256-GRF fallback regardless of env value.
    SDPAOclTilingRequest r128_dyn;
    r128_dyn.stage = SDPAOclTilingStage::plain_prefill;
    r128_dyn.k_head_size = 128;
    r128_dyn.v_head_size = 128;
    r128_dyn.f16_qkv = true;
    r128_dyn.shape_agnostic = true;

    SDPAOclTilingRequest r128_static = r128_dyn;
    r128_static.shape_agnostic = false;
    r128_static.q_len = 512;
    r128_static.n_keys = 2048;

    SDPAOclTilingInfo xe3_dyn128, xe3_static128;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r128_dyn, xe3_dyn128));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r128_static, xe3_static128));

    const auto expect_masked_d128_equals_xe3_fallback = [&](const char* switch_state) {
        for (const auto& sc : shape_cases) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r_masked;
                r_masked.stage = SDPAOclTilingStage::plain_prefill;
                r_masked.k_head_size = 128;
                r_masked.v_head_size = 128;
                r_masked.f16_qkv = true;
                r_masked.mask_input = true;
                r_masked.v_transposed = vt;
                r_masked.shape_agnostic = sc.shape_agnostic;
                r_masked.q_len = sc.q_len;
                r_masked.n_keys = sc.n_keys;
                SCOPED_TRACE(std::string(switch_state) + " " + describe(r_masked) + " q=" + std::to_string(sc.q_len) +
                             " k=" + std::to_string(sc.n_keys));

                SDPAOclTilingInfo xe3_masked, cri_masked;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_masked, xe3_masked));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_masked, cri_masked));
                EXPECT_TRUE(same_tiling(xe3_masked, cri_masked));
                EXPECT_EQ(cri_masked.grf_mode, SDPAOclGrfMode::grf_256);
                EXPECT_EQ(cri_masked.grf_count, 256);
                EXPECT_EQ(cri_masked.sg_per_wg, sc.mirror_on_xe3 ? 32 : 8);
                EXPECT_EQ(cri_masked.flags, sc.mirror_on_xe3 ? 0x07u : 0x87u);
            }
        }
    };

    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_plain_d128("SDPA_OCL_XE3P_PLAIN_D128", "0");
            SDPAOclTilingInfo cri_dyn_off, cri_static_off;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128_dyn, cri_dyn_off));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128_static, cri_static_off));
            EXPECT_TRUE(same_tiling(xe3_dyn128, cri_dyn_off));
            EXPECT_EQ(cri_dyn_off.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(cri_dyn_off.sg_per_wg, 8);
            EXPECT_TRUE(same_tiling(xe3_static128, cri_static_off));
            EXPECT_EQ(cri_static_off.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_EQ(cri_static_off.sg_per_wg, 32);
            expect_masked_d128_equals_xe3_fallback("SDPA_OCL_XE3P_PLAIN_D128=0");

            for (const size_t h_plain : {64u, 96u, 256u}) {
                for (const bool mask_plain : {false, true}) {
                    SDPAOclTilingRequest r_plain = r128_dyn;
                    r_plain.k_head_size = h_plain;
                    r_plain.v_head_size = h_plain;
                    r_plain.mask_input = mask_plain;
                    SDPAOclTilingInfo cri_plain;
                    ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, cri_plain));
                    EXPECT_EQ(cri_plain.grf_mode, SDPAOclGrfMode::grf_512);
                    EXPECT_EQ(cri_plain.kq_sg_tile_keys, 32);
                    EXPECT_EQ(cri_plain.kq_sg_tile_queries, h_plain == 256u ? 32 : 64);
                    EXPECT_EQ(cri_plain.flags, 0x887u);
                }
            }

            for (const size_t h : {64u, 96u, 128u, 256u}) {
                SDPAOclTilingRequest r_pa;
                r_pa.stage = SDPAOclTilingStage::pa_prefill;
                r_pa.k_head_size = h;
                r_pa.v_head_size = h;
                SDPAOclTilingInfo cri_pa;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa, cri_pa));
                EXPECT_EQ(cri_pa.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_pa.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri_pa.flags, 0x817u);
            }
            for (const size_t h_mixed : {96u, 128u, 256u}) {
                for (const bool few_heads : {false, true}) {
                    SDPAOclTilingRequest r_mixed;
                    r_mixed.stage = SDPAOclTilingStage::pa_mixed;
                    r_mixed.k_head_size = h_mixed;
                    r_mixed.v_head_size = h_mixed;
                    r_mixed.few_heads = few_heads;
                    SDPAOclTilingInfo cri_mixed;
                    ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed, cri_mixed));
                    EXPECT_EQ(cri_mixed.grf_mode, SDPAOclGrfMode::grf_128);
                    EXPECT_EQ(cri_mixed.flags, (h_mixed == 256u && few_heads) ? 0x30u : 0x70u);
                }
            }
        }
        {
            scoped_test_env_var enable_plain_d128("SDPA_OCL_XE3P_PLAIN_D128", "1");
            SDPAOclTilingInfo cri_dyn_on, cri_static_on;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128_dyn, cri_dyn_on));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128_static, cri_static_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain128, cri_dyn_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain128, cri_static_on));
            expect_masked_d128_equals_xe3_fallback("SDPA_OCL_XE3P_PLAIN_D128=1");
        }
        SDPAOclTilingInfo cri_restored;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128_dyn, cri_restored));
        EXPECT_TRUE(same_tiling(ref_cri_plain128, cri_restored));
        expect_masked_d128_equals_xe3_fallback("SDPA_OCL_XE3P_PLAIN_D128 unset");
    } else {
        {
            scoped_test_env_var ignored_disable_plain_d128("SDPA_OCL_XE3P_PLAIN_D128", "0");
            SDPAOclTilingInfo cri_prod_dyn, cri_prod_static;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128_dyn, cri_prod_dyn));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128_static, cri_prod_static));
            EXPECT_TRUE(same_tiling(ref_cri_plain128, cri_prod_dyn));
            EXPECT_TRUE(same_tiling(ref_cri_plain128, cri_prod_static));
            EXPECT_EQ(cri_prod_dyn.grf_mode, SDPAOclGrfMode::grf_512);
            expect_masked_d128_equals_xe3_fallback("NO_GETENV SDPA_OCL_XE3P_PLAIN_D128=0");
        }
        {
            scoped_test_env_var ignored_enable_plain_d128("SDPA_OCL_XE3P_PLAIN_D128", "1");
            SDPAOclTilingInfo cri_prod_dyn_on, cri_prod_static_on;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128_dyn, cri_prod_dyn_on));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128_static, cri_prod_static_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain128, cri_prod_dyn_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain128, cri_prod_static_on));
            EXPECT_EQ(cri_prod_dyn_on.grf_mode, SDPAOclGrfMode::grf_512);
            expect_masked_d128_equals_xe3_fallback("NO_GETENV SDPA_OCL_XE3P_PLAIN_D128=1");
        }
    }
}

// Pin discrete Xe3p plain SDPA PREFILL exact head 256 with f16 Q/K/V (positive / negative gating across static,
// unaligned static and shape-agnostic shapes including 256q/1024kv, mask_input / v_transposed, integrated/generic arches,
// bf16 and compressed K/V, all other non-{64,96,128,256} exact heads including d_max=256 siblings 144/160/192/224 and
// d_max=512 heads, asymmetric head pairs, PA d=256 / MIXED / decode stages, and SDPA_OCL_XE3P_PLAIN_D256 env switch
// isolation from SDPA_OCL_XE3P_PA_D256, SDPA_OCL_XE3P_PLAIN_D64/D96/D128 and default SDPA_OCL_NO_GETENV production build).
TEST(SdpaOclTiling, DiscreteXe3pPlainPrefillD256) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    struct plain_shape_case {
        bool shape_agnostic;
        int64_t q_len;
        int64_t n_keys;
    };
    const std::vector<plain_shape_case> shape_cases = {
        {true, 0, 0},          // shape-agnostic (dynamic)
        {false, 64, 512},      // small static
        {false, 256, 1024},    // static 256q/1024kv
        {false, 200, 1100},    // unaligned static
        {false, 512, 2048},    // static 512q/2048kv
    };

    SDPAOclTilingInfo ref_cri_plain256{};
    bool have_ref = false;

    for (const auto& sc : shape_cases) {
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r256;
                r256.stage = SDPAOclTilingStage::plain_prefill;
                r256.k_head_size = 256;
                r256.v_head_size = 256;
                r256.f16_qkv = true;
                r256.mask_input = mask;
                r256.v_transposed = vt;
                r256.shape_agnostic = sc.shape_agnostic;
                r256.q_len = sc.q_len;
                r256.n_keys = sc.n_keys;
                SCOPED_TRACE(describe(r256) + " q=" + std::to_string(sc.q_len) + " k=" + std::to_string(sc.n_keys));

                SDPAOclTilingInfo hpc256, xe2_igpu256, xe2_dgpu256, xe3_igpu256, xe3_dgpu256, xe3p_igpu256, cri256;
                auto r256_dgpu = r256;
                r256_dgpu.dev_type = device_type::discrete_gpu;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r256_dgpu, hpc256));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r256, xe2_igpu256));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r256_dgpu, xe2_dgpu256));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256, xe3_igpu256));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256_dgpu, xe3_dgpu256));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r256, xe3p_igpu256));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri256));

                // Integrated Xe3p and generic Xe_HPC / Xe2 / Xe3 remain on the 128-GRF 16x16 (8x2 SG = 128x32 WG) table tile.
                EXPECT_TRUE(same_tiling(xe2_igpu256, hpc256));
                EXPECT_TRUE(same_tiling(xe2_igpu256, xe2_dgpu256));
                EXPECT_TRUE(same_tiling(xe2_igpu256, xe3_igpu256));
                EXPECT_TRUE(same_tiling(xe3_igpu256, xe3_dgpu256));
                EXPECT_TRUE(same_tiling(xe3_igpu256, xe3p_igpu256));
                EXPECT_EQ(xe3p_igpu256.sg_per_wg, 16);
                EXPECT_EQ(xe3p_igpu256.wg_size, 256);
                EXPECT_EQ(xe3p_igpu256.max_wg_size, 1024u);
                EXPECT_EQ(xe3p_igpu256.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(xe3p_igpu256.kq_sg_tile_keys, 16);
                EXPECT_EQ(xe3p_igpu256.kq_sg_tile_queries, 16);
                EXPECT_EQ(xe3p_igpu256.kq_wg_tile_keys, 128);
                EXPECT_EQ(xe3p_igpu256.kq_wg_tile_queries, 32);
                EXPECT_EQ(xe3p_igpu256.sv_sg_tile_values, 32);
                EXPECT_EQ(xe3p_igpu256.sv_sg_tile_scores, 16);
                EXPECT_EQ(xe3p_igpu256.sv_sg_per_wg_values, 8);
                EXPECT_EQ(xe3p_igpu256.sv_sg_per_wg_scores, 2);
                EXPECT_EQ(xe3p_igpu256.slm_bytes, 25728u);
                EXPECT_EQ(xe3p_igpu256.flags, 0x10u);
                EXPECT_EQ(xe3p_igpu256.wide_reads, 0);

                // Positive: discrete Xe3p plain PREFILL exact 256/256 f16 selects 512-GRF 32x32 (8x2 SG = 16 SG / 256x64 WG),
                // SV solved at vd_max=256 (32x32, 8x2), prefill_pipeline, v_prefetch, wide_reads=1, micro_math=false,
                // noncausal_kq_branch=true.
                EXPECT_FALSE(same_tiling(xe3_igpu256, cri256));
                EXPECT_EQ(cri256.dev_type, device_type::discrete_gpu);
                EXPECT_EQ(cri256.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
                EXPECT_EQ(cri256.k_head_size, 256u);
                EXPECT_EQ(cri256.v_head_size, 256u);
                EXPECT_EQ(cri256.subgroup_size, 16);
                EXPECT_EQ(cri256.sg_per_wg, 16);
                EXPECT_EQ(cri256.wg_size, 256);
                EXPECT_EQ(cri256.max_wg_size, 256u);
                EXPECT_EQ(cri256.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri256.grf_count, 512);
                EXPECT_EQ(cri256.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri256.kq_sg_tile_queries, 32);
                EXPECT_EQ(cri256.kq_sg_per_wg_keys, 8);
                EXPECT_EQ(cri256.kq_sg_per_wg_queries, 2);
                EXPECT_EQ(cri256.kq_wg_tile_keys, 256);
                EXPECT_EQ(cri256.kq_wg_tile_queries, 64);
                EXPECT_EQ(cri256.sv_sg_tile_values, 32);
                EXPECT_EQ(cri256.sv_sg_tile_scores, 32);
                EXPECT_EQ(cri256.sv_sg_per_wg_values, 8);
                EXPECT_EQ(cri256.sv_sg_per_wg_scores, 2);
                EXPECT_EQ(static_cast<size_t>(cri256.sv_sg_tile_values * cri256.sv_sg_per_wg_values), 256u);
                EXPECT_EQ(static_cast<size_t>(cri256.sv_sg_tile_values * cri256.sv_sg_per_wg_values), cri256.v_head_size);
                EXPECT_EQ(cri256.slm_bytes, 67840u);
                // Flags bits: large_grf(0) | prefill_pipeline(1) | v_prefetch(2) | noncausal_kq_branch(7) = 0x87;
                // micro_math(4), v_prefetch_l3(3), mixed_prefetch_*(5,6), plain_decode(8), causal_skip_off(9), v_i8_convert(10) off.
                EXPECT_EQ(cri256.flags, 0x887u);
                EXPECT_EQ(cri256.flags & (1U << 4), 0U) << "plain SDPA must keep micro_math=false";
                EXPECT_NE(cri256.flags & (1U << 7), 0U) << "noncausal_kq_branch must be true";
                EXPECT_EQ(cri256.wide_reads, 1);
                EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, cri256.grf_mode), " -cl-intel-512-GRF-per-thread");
                expect_valid_tiling(gpu_arch::xe3p, cri256, 256, 256, 128u * 1024);
                for (const auto older : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3}) {
                    EXPECT_FALSE(sdpa_ocl_tiling_fits_device(older, 256, cri256)) << "arch " << static_cast<int>(older);
                }

                if (!have_ref) {
                    ref_cri_plain256 = cri256;
                    have_ref = true;
                } else {
                    // Compile-time / runtime agreement: static and shape-agnostic requests produce the exact same tiling.
                    EXPECT_TRUE(same_tiling(ref_cri_plain256, cri256));
                }
            }
        }
    }

    // Negative: bf16 Q/K/V and compressed K/V (per-channel i8 / u4, plus defensive i8/u4 flags even if f16_qkv were left true)
    // at exact 256/256 plain_prefill do not select discrete Xe3p 512-GRF.
    for (const auto& sc : shape_cases) {
        for (int mode = 0; mode < 5; ++mode) {
            // 0: bf16 / planar compressed, 1: per-channel i8, 2: per-channel u4,
            // 3: defensive i8_per_channel_kv with f16_qkv=true, 4: defensive u4_per_channel_kv with f16_qkv=true
            SDPAOclTilingRequest r_non_f16;
            r_non_f16.stage = SDPAOclTilingStage::plain_prefill;
            r_non_f16.k_head_size = 256;
            r_non_f16.v_head_size = 256;
            r_non_f16.f16_qkv = mode >= 3;
            r_non_f16.i8_per_channel_kv = (mode == 1 || mode == 3);
            r_non_f16.u4_per_channel_kv = (mode == 2 || mode == 4);
            r_non_f16.shape_agnostic = sc.shape_agnostic;
            r_non_f16.q_len = sc.q_len;
            r_non_f16.n_keys = sc.n_keys;
            SCOPED_TRACE("non-f16 mode=" + std::to_string(mode) + " " + describe(r_non_f16));

            SDPAOclTilingInfo xe3_nf, igpu_nf, cri_nf;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_non_f16, xe3_nf));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_non_f16, igpu_nf));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_non_f16, cri_nf));
            EXPECT_NE(cri_nf.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_TRUE(same_tiling(xe3_nf, igpu_nf));
            EXPECT_TRUE(same_tiling(xe3_nf, cri_nf));
        }
    }

    // Negative: every non-{64,96,128,256} exact head (including d_max=256 siblings 144, 160, 192, 224 and d_max=512 heads)
    // at plain_prefill f16 stays identical to Xe3.
    std::vector<size_t> non_tuned_heads = kHeads;
    non_tuned_heads.push_back(144);  // d_max=256, vd_max=256 but k_head_size != 256
    non_tuned_heads.push_back(224);  // d_max=256, vd_max=256 but k_head_size != 256
    for (const size_t h : non_tuned_heads) {
        if (h == 64 || h == 96 || h == 128 || h == 256) {
            continue;
        }
        for (const bool shape_agnostic : {true, false}) {
            SDPAOclTilingRequest rh;
            rh.stage = SDPAOclTilingStage::plain_prefill;
            rh.k_head_size = h;
            rh.v_head_size = h;
            rh.f16_qkv = true;
            rh.shape_agnostic = shape_agnostic;
            rh.q_len = shape_agnostic ? 0 : 256;
            rh.n_keys = shape_agnostic ? 0 : 1024;
            SCOPED_TRACE("non-64/96/128/256 plain_prefill head=" + std::to_string(h) + " dyn=" + std::to_string(shape_agnostic));

            SDPAOclTilingInfo xe3_h, igpu_h, cri_h;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, rh, igpu_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
            EXPECT_NE(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_TRUE(same_tiling(xe3_h, igpu_h));
            EXPECT_TRUE(same_tiling(xe3_h, cri_h));
        }
    }

    // Negative: asymmetric head pairs involving 256 at plain_prefill fall through identically to Xe3.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{256, 64},
                                                                        {64, 256},
                                                                        {256, 96},
                                                                        {96, 256},
                                                                        {256, 128},
                                                                        {128, 256},
                                                                        {256, 144},
                                                                        {144, 256},
                                                                        {256, 160},
                                                                        {160, 256},
                                                                        {256, 192},
                                                                        {192, 256},
                                                                        {256, 224},
                                                                        {224, 256},
                                                                        {256, 512},
                                                                        {512, 256}}) {
        for (const bool shape_agnostic : {true, false}) {
            SCOPED_TRACE("asymmetric d256 plain_prefill " + std::to_string(kh) + "/" + std::to_string(vh) + " dyn=" + std::to_string(shape_agnostic));
            SDPAOclTilingRequest ra;
            ra.stage = SDPAOclTilingStage::plain_prefill;
            ra.k_head_size = kh;
            ra.v_head_size = vh;
            ra.f16_qkv = true;
            ra.shape_agnostic = shape_agnostic;
            ra.q_len = shape_agnostic ? 0 : 256;
            ra.n_keys = shape_agnostic ? 0 : 1024;

            SDPAOclTilingInfo xe3_a, cri_a;
            const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
            ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
            if (ok3) {
                EXPECT_TRUE(same_tiling(xe3_a, cri_a));
                EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
            }
        }
    }

    // Negative / stage-isolation: d=256 base, plain decode, and PA GENERATE decode stay identical to Xe3 / integrated Xe3p,
    // while PA PREFILL d=256 (512-GRF, flags=0x17) and PA MIXED d=256 (128-GRF, flags=0x70/0x30) remain isolated on their own tilings.
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 256, 256, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 256, 256, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 256, 256, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
    }
    {
        SDPAOclTilingRequest r_pa256;
        r_pa256.stage = SDPAOclTilingStage::pa_prefill;
        r_pa256.k_head_size = 256;
        r_pa256.v_head_size = 256;
        SDPAOclTilingInfo cri_pa256;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa256, cri_pa256));
        EXPECT_EQ(cri_pa256.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_pa256.kq_sg_tile_keys, 32);
        EXPECT_EQ(cri_pa256.kq_sg_tile_queries, 32);
        EXPECT_EQ(cri_pa256.flags, 0x817u);
        EXPECT_EQ(cri_pa256.wide_reads, 1);
    }
    for (const bool few_heads : {false, true}) {
        SDPAOclTilingRequest r_mixed;
        r_mixed.stage = SDPAOclTilingStage::pa_mixed;
        r_mixed.k_head_size = 256;
        r_mixed.v_head_size = 256;
        r_mixed.few_heads = few_heads;

        SDPAOclTilingInfo xe3_m, igpu_m, dgpu_m;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_mixed, xe3_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_mixed, igpu_m));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed, dgpu_m));
        EXPECT_EQ(igpu_m.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_NE(igpu_m.flags & (1U << 11), 0U);
        EXPECT_FALSE(same_tiling(xe3_m, igpu_m));
        EXPECT_EQ(dgpu_m.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(dgpu_m.flags, few_heads ? 0x30u : 0x70u);
        EXPECT_FALSE(same_tiling(xe3_m, dgpu_m));
        EXPECT_FALSE(same_tiling(ref_cri_plain256, dgpu_m));
    }
    for (int mode = 0; mode < 4; ++mode) {  // f16, per-channel i8, per-channel u4, bf16
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r_dec;
                r_dec.stage = SDPAOclTilingStage::plain_decode;
                r_dec.k_head_size = 256;
                r_dec.v_head_size = 256;
                r_dec.f16_qkv = mode == 0;
                r_dec.i8_per_channel_kv = mode == 1;
                r_dec.u4_per_channel_kv = mode == 2;
                r_dec.mask_input = mask;
                r_dec.v_transposed = vt;

                SDPAOclTilingInfo xe3_d, igpu_d, dgpu_d;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_dec, xe3_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_dec, igpu_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_dec, dgpu_d));
                EXPECT_NE(dgpu_d.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_d, igpu_d));
                EXPECT_TRUE(same_tiling(xe3_d, dgpu_d));
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 256, 256, 8, 4, device_type::discrete_gpu);
        const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 256, 256, 8, 4);
        const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 256, 256, 8, 4);
        EXPECT_EQ(dec_dgpu.sg_per_wg, dec_xe3.sg_per_wg);
        EXPECT_EQ(dec_dgpu.sg_per_wg, dec_igpu.sg_per_wg);
        EXPECT_EQ(dec_dgpu.prefetch_dist, dec_xe3.prefetch_dist);
        EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_FALSE(dec_dgpu.grf_overridden);
    }

    // SDPA_OCL_XE3P_PLAIN_D256 env switch behavior:
    // - When getenv switches are compiled into the backend (-DSDPA_OCL_NO_GETENV=OFF), SDPA_OCL_XE3P_PLAIN_D256=0 disables
    //   only discrete Xe3p d=256 plain PREFILL (falling back to Xe3's 128-GRF 16x16 8x2 table tile while retaining
    //   PA PREFILL d=64/d=96/d=128/d=256, PA MIXED d=256 128-GRF and plain PREFILL d=64/d=96/unmasked d=128 512-GRF), and
    //   SDPA_OCL_XE3P_PLAIN_D256=1 / unset enables it.
    // - In the default production build (SDPA_OCL_NO_GETENV=ON), getenv is compiled out and plain d=256 stays enabled by default.
    SDPAOclTilingRequest r256_dyn;
    r256_dyn.stage = SDPAOclTilingStage::plain_prefill;
    r256_dyn.k_head_size = 256;
    r256_dyn.v_head_size = 256;
    r256_dyn.f16_qkv = true;
    r256_dyn.shape_agnostic = true;

    SDPAOclTilingRequest r256_static = r256_dyn;
    r256_static.shape_agnostic = false;
    r256_static.q_len = 256;
    r256_static.n_keys = 1024;

    SDPAOclTilingRequest r256_masked_static = r256_static;
    r256_masked_static.mask_input = true;

    SDPAOclTilingInfo xe3_dyn256, xe3_static256, xe3_masked_static256;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256_dyn, xe3_dyn256));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256_static, xe3_static256));
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256_masked_static, xe3_masked_static256));

    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_plain_d256("SDPA_OCL_XE3P_PLAIN_D256", "0");
            SDPAOclTilingInfo cri_dyn_off, cri_static_off, cri_masked_static_off;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_dyn, cri_dyn_off));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_static, cri_static_off));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_masked_static, cri_masked_static_off));
            EXPECT_TRUE(same_tiling(xe3_dyn256, cri_dyn_off));
            EXPECT_EQ(cri_dyn_off.grf_mode, SDPAOclGrfMode::grf_128);
            EXPECT_EQ(cri_dyn_off.sg_per_wg, 16);
            EXPECT_EQ(cri_dyn_off.kq_sg_tile_keys, 16);
            EXPECT_EQ(cri_dyn_off.kq_sg_tile_queries, 16);
            EXPECT_EQ(cri_dyn_off.wide_reads, 0);
            EXPECT_TRUE(same_tiling(xe3_static256, cri_static_off));
            EXPECT_TRUE(same_tiling(xe3_masked_static256, cri_masked_static_off));

            for (const size_t h : {64u, 96u, 128u, 256u}) {
                SDPAOclTilingRequest r_pa;
                r_pa.stage = SDPAOclTilingStage::pa_prefill;
                r_pa.k_head_size = h;
                r_pa.v_head_size = h;
                SDPAOclTilingInfo cri_pa;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa, cri_pa));
                EXPECT_EQ(cri_pa.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_pa.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri_pa.kq_sg_tile_queries, h == 256u ? 32 : 64);
                EXPECT_EQ(cri_pa.flags, 0x817u);
                EXPECT_EQ(cri_pa.wide_reads, h == 64u ? 5 : 1);
            }
            for (const size_t h : {64u, 96u, 128u}) {
                SDPAOclTilingRequest r_plain = r256_dyn;
                r_plain.k_head_size = h;
                r_plain.v_head_size = h;
                SDPAOclTilingInfo cri_plain;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, cri_plain));
                EXPECT_EQ(cri_plain.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_plain.kq_sg_tile_keys, 32);
                EXPECT_EQ(cri_plain.kq_sg_tile_queries, 64);
                EXPECT_EQ(cri_plain.flags, 0x887u);
            }
            for (const bool few_heads : {false, true}) {
                SDPAOclTilingRequest r_mixed256;
                r_mixed256.stage = SDPAOclTilingStage::pa_mixed;
                r_mixed256.k_head_size = 256;
                r_mixed256.v_head_size = 256;
                r_mixed256.few_heads = few_heads;
                SDPAOclTilingInfo cri_mixed256;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed256, cri_mixed256));
                EXPECT_EQ(cri_mixed256.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_mixed256.flags, few_heads ? 0x30u : 0x70u);
            }
        }
        {
            scoped_test_env_var enable_plain_d256("SDPA_OCL_XE3P_PLAIN_D256", "1");
            SDPAOclTilingInfo cri_dyn_on, cri_static_on, cri_masked_static_on;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_dyn, cri_dyn_on));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_static, cri_static_on));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_masked_static, cri_masked_static_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain256, cri_dyn_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain256, cri_static_on));
            EXPECT_TRUE(same_tiling(ref_cri_plain256, cri_masked_static_on));
        }
        SDPAOclTilingInfo cri_restored;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_dyn, cri_restored));
        EXPECT_TRUE(same_tiling(ref_cri_plain256, cri_restored));
    } else {
        scoped_test_env_var ignored_disable_plain_d256("SDPA_OCL_XE3P_PLAIN_D256", "0");
        SDPAOclTilingInfo cri_prod_dyn, cri_prod_static, cri_prod_masked_static;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_dyn, cri_prod_dyn));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_static, cri_prod_static));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256_masked_static, cri_prod_masked_static));
        EXPECT_TRUE(same_tiling(ref_cri_plain256, cri_prod_dyn));
        EXPECT_TRUE(same_tiling(ref_cri_plain256, cri_prod_static));
        EXPECT_TRUE(same_tiling(ref_cri_plain256, cri_prod_masked_static));
        EXPECT_EQ(cri_prod_dyn.grf_mode, SDPAOclGrfMode::grf_512);
    }
}

// Pin discrete Xe3p PA MIXED d=64 (and every other non-{96,128,256} head size and asymmetric head pair across
// few_heads=false/true) falling back identically to the existing Xe3 / Xe2 tiling, while discrete Xe3p PA PREFILL d=64
// and f16 plain PREFILL d=64 remain isolated on their own tilings.
TEST(SdpaOclTiling, DiscreteXe3pPaMixedD64) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    SDPAOclTilingInfo ref_xe3_mixed64{};
    bool have_ref = false;

    for (const bool few_heads : {false, true}) {
        SCOPED_TRACE("pa_mixed d64 few_heads=" + std::to_string(few_heads));
        SDPAOclTilingRequest r64;
        r64.stage = SDPAOclTilingStage::pa_mixed;
        r64.k_head_size = 64;
        r64.v_head_size = 64;
        r64.few_heads = few_heads;

        SDPAOclTilingInfo hpc64, xe2_igpu64, xe2_dgpu64, xe3_igpu64, xe3_dgpu64, xe3p_igpu64, cri64;
        auto r64_dgpu = r64;
        r64_dgpu.dev_type = device_type::discrete_gpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r64_dgpu, hpc64));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r64, xe2_igpu64));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r64_dgpu, xe2_dgpu64));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r64, xe3_igpu64));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r64_dgpu, xe3_dgpu64));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r64, xe3p_igpu64));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r64, cri64));

        // Discrete Xe3p, integrated Xe3p, and generic Xe_HPC / Xe2 / Xe3 all match the existing Xe3 128-GRF
        // 16x32 (8x2 SG = 128x64 WG) table fallback at PA MIXED d=64.
        EXPECT_EQ(cri64.dev_type, device_type::discrete_gpu);
        EXPECT_EQ(cri64.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
        EXPECT_TRUE(same_tiling(xe3_igpu64, hpc64));
        EXPECT_TRUE(same_tiling(xe3_igpu64, xe2_igpu64));
        EXPECT_TRUE(same_tiling(xe3_igpu64, xe2_dgpu64));
        EXPECT_TRUE(same_tiling(xe3_igpu64, xe3_dgpu64));
        EXPECT_TRUE(same_tiling(xe3_igpu64, xe3p_igpu64));
        EXPECT_TRUE(same_tiling(xe3_igpu64, cri64));
        EXPECT_TRUE(same_tiling(xe3_dgpu64, cri64));
        EXPECT_EQ(cri64.sg_per_wg, 16);
        EXPECT_EQ(cri64.wg_size, 256);
        EXPECT_EQ(cri64.max_wg_size, 1024u);
        EXPECT_EQ(cri64.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(cri64.grf_count, 128);
        EXPECT_EQ(cri64.kq_sg_tile_keys, 16);
        EXPECT_EQ(cri64.kq_sg_tile_queries, 32);
        EXPECT_EQ(cri64.kq_sg_per_wg_keys, 8);
        EXPECT_EQ(cri64.kq_sg_per_wg_queries, 2);
        EXPECT_EQ(cri64.kq_wg_tile_keys, 128);
        EXPECT_EQ(cri64.kq_wg_tile_queries, 64);
        EXPECT_EQ(cri64.sv_sg_tile_values, 16);
        EXPECT_EQ(cri64.sv_sg_tile_scores, 16);
        EXPECT_EQ(cri64.sv_sg_per_wg_values, 4);
        EXPECT_EQ(cri64.sv_sg_per_wg_scores, 4);
        EXPECT_EQ(cri64.slm_bytes, 26880u);
        EXPECT_EQ(cri64.flags, 0x10u);
        EXPECT_EQ(cri64.wide_reads, 0);
        expect_valid_tiling(gpu_arch::xe3p, cri64, 64, 64, 128u * 1024);

        if (!have_ref) {
            ref_xe3_mixed64 = cri64;
            have_ref = true;
        } else {
            EXPECT_TRUE(same_tiling(ref_xe3_mixed64, cri64));
        }
    }

    // Every non-{64,96,128,256} exact head (including d_max<=64 siblings 32, 40, 48, 56 and 512) at pa_mixed also stays identical to Xe3.
    std::vector<size_t> non_64_heads = kHeads;
    non_64_heads.push_back(56);  // d_max=64, vd_max=64 but k_head_size != 64
    for (const size_t h : non_64_heads) {
        if (h == 64 || h == 96 || h == 128 || h == 256) {
            continue;
        }
        for (const bool few_heads : {false, true}) {
            SCOPED_TRACE("non-64/96/128/256 pa_mixed head=" + std::to_string(h) + " few_heads=" + std::to_string(few_heads));
            SDPAOclTilingRequest rh;
            rh.stage = SDPAOclTilingStage::pa_mixed;
            rh.k_head_size = h;
            rh.v_head_size = h;
            rh.few_heads = few_heads;

            SDPAOclTilingInfo xe3_h, igpu_h, cri_h;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, rh, igpu_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
            if (xe3p_has_own_setting(rh)) {
                EXPECT_EQ(igpu_h.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(igpu_h, cri_h));
                EXPECT_FALSE(same_tiling(xe3_h, cri_h));
            } else {
                EXPECT_NE(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_h, igpu_h));
                EXPECT_TRUE(same_tiling(xe3_h, cri_h));
            }
        }
    }

    // Asymmetric PA MIXED pairs take generic Xe3p only when their rounded dimensions match a supported 512-GRF case.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{64, 32},
                                                                        {32, 64},
                                                                        {64, 40},
                                                                        {40, 64},
                                                                        {64, 48},
                                                                        {48, 64},
                                                                        {64, 56},
                                                                        {56, 64},
                                                                        {64, 96},
                                                                        {96, 64},
                                                                        {64, 128},
                                                                        {128, 64},
                                                                        {64, 256},
                                                                        {256, 64}}) {
        for (const bool few_heads : {false, true}) {
            SCOPED_TRACE("asymmetric d64 pa_mixed " + std::to_string(kh) + "/" + std::to_string(vh) + " few_heads=" + std::to_string(few_heads));
            SDPAOclTilingRequest ra;
            ra.stage = SDPAOclTilingStage::pa_mixed;
            ra.k_head_size = kh;
            ra.v_head_size = vh;
            ra.few_heads = few_heads;

            SDPAOclTilingInfo xe3_a, cri_a;
            const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
            ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
            if (ok3) {
                if (xe3p_has_own_setting(ra)) {
                    EXPECT_FALSE(same_tiling(xe3_a, cri_a));
                    EXPECT_EQ(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                } else {
                    EXPECT_TRUE(same_tiling(xe3_a, cri_a));
                    EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                }
                expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
            }
        }
    }

    // Stage isolation at d=64: base and plain decode remain identical to Xe3, PA GENERATE decode stays on 128-GRF (CRI SG=8
    // only for exact u4 group-4, leaving prefetch/GRF unset and igpu/Xe3/non-u4 unchanged), while PA PREFILL d=64
    // (32x64, flags=0x17, wide_reads=5) and f16 plain PREFILL d=64 (32x64, flags=0x87, wide_reads=1) remain untouched.
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 64, 64, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 64, 64, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 64, 64, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
    }
    {
        SDPAOclTilingRequest r_pa64;
        r_pa64.stage = SDPAOclTilingStage::pa_prefill;
        r_pa64.k_head_size = 64;
        r_pa64.v_head_size = 64;
        SDPAOclTilingInfo cri_pa64;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa64, cri_pa64));
        EXPECT_EQ(cri_pa64.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_pa64.kq_sg_tile_keys, 32);
        EXPECT_EQ(cri_pa64.kq_sg_tile_queries, 64);
        EXPECT_EQ(cri_pa64.sv_sg_tile_scores, 32);
        EXPECT_EQ(cri_pa64.slm_bytes, 86528u);
        EXPECT_EQ(cri_pa64.flags, 0x817u);
        EXPECT_EQ(cri_pa64.wide_reads, 5);
        EXPECT_FALSE(same_tiling(ref_xe3_mixed64, cri_pa64));
    }
    {
        SDPAOclTilingRequest r_plain64;
        r_plain64.stage = SDPAOclTilingStage::plain_prefill;
        r_plain64.k_head_size = 64;
        r_plain64.v_head_size = 64;
        r_plain64.f16_qkv = true;
        SDPAOclTilingInfo cri_plain64;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain64, cri_plain64));
        EXPECT_EQ(cri_plain64.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_plain64.kq_sg_tile_keys, 32);
        EXPECT_EQ(cri_plain64.kq_sg_tile_queries, 64);
        EXPECT_EQ(cri_plain64.sv_sg_tile_scores, 32);
        EXPECT_EQ(cri_plain64.slm_bytes, 86528u);
        EXPECT_EQ(cri_plain64.flags, 0x887u);
        EXPECT_EQ(cri_plain64.wide_reads, 1);
        EXPECT_FALSE(same_tiling(ref_xe3_mixed64, cri_plain64));
    }
    for (int mode = 0; mode < 4; ++mode) {  // f16, per-channel i8, per-channel u4, bf16
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r_dec;
                r_dec.stage = SDPAOclTilingStage::plain_decode;
                r_dec.k_head_size = 64;
                r_dec.v_head_size = 64;
                r_dec.f16_qkv = mode == 0;
                r_dec.i8_per_channel_kv = mode == 1;
                r_dec.u4_per_channel_kv = mode == 2;
                r_dec.mask_input = mask;
                r_dec.v_transposed = vt;

                SDPAOclTilingInfo xe3_d, igpu_d, dgpu_d;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_dec, xe3_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_dec, igpu_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_dec, dgpu_d));
                EXPECT_NE(dgpu_d.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_d, igpu_d));
                EXPECT_TRUE(same_tiling(xe3_d, dgpu_d));
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 64, 64, 32, 8, device_type::discrete_gpu);
        const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 64, 64, 32, 8);
        const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 64, 64, 32, 8);
        EXPECT_EQ(dec_xe3.sg_per_wg, 0u);
        EXPECT_EQ(dec_igpu.sg_per_wg, 0u);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_xe3.sg_per_wg);
        EXPECT_EQ(dec_dgpu.sg_per_wg, kv_u4 ? 8u : dec_igpu.sg_per_wg);
        EXPECT_EQ(dec_xe3.prefetch_dist, -1);
        EXPECT_EQ(dec_igpu.prefetch_dist, -1);
        EXPECT_EQ(dec_dgpu.prefetch_dist, dec_xe3.prefetch_dist);
        EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_FALSE(dec_dgpu.grf_overridden);
    }
}

// Pin discrete Xe3p PA MIXED exact head 96/96 (d_max/vd_max 128, 16x32 subgroup tile, 8x2 SG = 128x64 WG, 128-GRF intent,
// mixed_prefetch_v/k true, SV solved at 128): positive selection across few_heads=false/true, negative gating across
// generic/integrated arches, all non-{96,128,256} PA MIXED head sizes (including d_max=128 siblings 72/80/88/104/112/120,
// d_max=256 siblings 144/160/192/224 and d=64/d=512), asymmetric head pairs, stage isolation from PA PREFILL / plain
// PREFILL / base / decode, and SDPA_OCL_XE3P_MIXED_D96 env switch behavior (including isolation from
// SDPA_OCL_XE3P_MIXED_D128 and SDPA_OCL_XE3P_MIXED_D256) when getenv switches are compiled vs default SDPA_OCL_NO_GETENV
// production build.
TEST(SdpaOclTiling, DiscreteXe3pPaMixedD96) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    SDPAOclTilingInfo ref_cri_mixed96{};
    SDPAOclTilingInfo ref_xe3_mixed96{};
    bool have_ref = false;

    for (const bool few_heads : {false, true}) {
        SCOPED_TRACE("pa_mixed d96 few_heads=" + std::to_string(few_heads));
        SDPAOclTilingRequest r96;
        r96.stage = SDPAOclTilingStage::pa_mixed;
        r96.k_head_size = 96;
        r96.v_head_size = 96;
        r96.few_heads = few_heads;

        SDPAOclTilingInfo hpc96, xe2_igpu96, xe2_dgpu96, xe3_igpu96, xe3_dgpu96, xe3p_igpu96, cri96;
        auto r96_dgpu = r96;
        r96_dgpu.dev_type = device_type::discrete_gpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r96_dgpu, hpc96));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r96, xe2_igpu96));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r96_dgpu, xe2_dgpu96));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r96, xe3_igpu96));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r96_dgpu, xe3_dgpu96));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r96, xe3p_igpu96));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96, cri96));

        // Integrated Xe3p and generic Xe_HPC / Xe2 / Xe3 remain on 256-GRF 16x32 (8x2 SG = 128x64 WG, flags=0x71).
        EXPECT_TRUE(same_tiling(xe3_igpu96, hpc96));
        EXPECT_TRUE(same_tiling(xe3_igpu96, xe2_igpu96));
        EXPECT_TRUE(same_tiling(xe3_igpu96, xe2_dgpu96));
        EXPECT_TRUE(same_tiling(xe3_igpu96, xe3_dgpu96));
        EXPECT_TRUE(same_tiling(xe3_igpu96, xe3p_igpu96));
        EXPECT_EQ(xe3p_igpu96.sg_per_wg, 16);
        EXPECT_EQ(xe3p_igpu96.wg_size, 256);
        EXPECT_EQ(xe3p_igpu96.max_wg_size, 512u);
        EXPECT_EQ(xe3p_igpu96.grf_mode, SDPAOclGrfMode::grf_256);
        EXPECT_EQ(xe3p_igpu96.grf_count, 256);
        EXPECT_EQ(xe3p_igpu96.kq_sg_tile_keys, 16);
        EXPECT_EQ(xe3p_igpu96.kq_sg_tile_queries, 32);
        EXPECT_EQ(xe3p_igpu96.kq_sg_per_wg_keys, 8);
        EXPECT_EQ(xe3p_igpu96.kq_sg_per_wg_queries, 2);
        EXPECT_EQ(xe3p_igpu96.kq_wg_tile_keys, 128);
        EXPECT_EQ(xe3p_igpu96.kq_wg_tile_queries, 64);
        EXPECT_EQ(xe3p_igpu96.sv_sg_tile_values, 16);
        EXPECT_EQ(xe3p_igpu96.sv_sg_tile_scores, 32);
        EXPECT_EQ(xe3p_igpu96.sv_sg_per_wg_values, 8);
        EXPECT_EQ(xe3p_igpu96.sv_sg_per_wg_scores, 2);
        EXPECT_EQ(xe3p_igpu96.slm_bytes, 35072u);
        EXPECT_EQ(xe3p_igpu96.flags, 0x71u);
        EXPECT_EQ(xe3p_igpu96.wide_reads, 0);
        EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, xe3p_igpu96.grf_mode), " -cl-intel-256-GRF-per-thread");

        // Positive: discrete Xe3p PA MIXED exact 96/96 selects 128-GRF 16x32 (8x2 SG = 128x64 WG), SV solved at 128
        // (16x32, 8x2), mixed_prefetch_v=true, mixed_prefetch_k=true, wide_reads=0.
        EXPECT_FALSE(same_tiling(xe3_igpu96, cri96));
        EXPECT_EQ(cri96.dev_type, device_type::discrete_gpu);
        EXPECT_EQ(cri96.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
        EXPECT_EQ(cri96.k_head_size, 96u);
        EXPECT_EQ(cri96.v_head_size, 96u);
        EXPECT_EQ(cri96.subgroup_size, 16);
        EXPECT_EQ(cri96.sg_per_wg, 16);
        EXPECT_EQ(cri96.wg_size, 256);
        EXPECT_EQ(cri96.max_wg_size, 1024u);
        EXPECT_EQ(cri96.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(cri96.grf_count, 128);
        EXPECT_EQ(cri96.kq_sg_tile_keys, 16);
        EXPECT_EQ(cri96.kq_sg_tile_queries, 32);
        EXPECT_EQ(cri96.kq_sg_per_wg_keys, 8);
        EXPECT_EQ(cri96.kq_sg_per_wg_queries, 2);
        EXPECT_EQ(cri96.kq_wg_tile_keys, 128);
        EXPECT_EQ(cri96.kq_wg_tile_queries, 64);
        EXPECT_EQ(cri96.sv_sg_tile_values, 16);
        EXPECT_EQ(cri96.sv_sg_tile_scores, 32);
        EXPECT_EQ(cri96.sv_sg_per_wg_values, 8);
        EXPECT_EQ(cri96.sv_sg_per_wg_scores, 2);
        EXPECT_EQ(static_cast<size_t>(cri96.sv_sg_tile_values * cri96.sv_sg_per_wg_values), 128u);
        EXPECT_EQ(cri96.slm_bytes, 35072u);
        // Flags bits: micro_math(4) | mixed_prefetch_v(5) | mixed_prefetch_k(6) = 0x70;
        // large_grf(0), prefill_pipeline(1), v_prefetch(2), v_prefetch_l3(3), noncausal_kq_branch(7), plain_decode(8),
        // causal_skip_off(9), v_i8_convert(10) off.
        EXPECT_EQ(cri96.flags, 0x70u);
        EXPECT_EQ(cri96.flags & (1U << 0), 0U) << "128-GRF intent must keep large_grf=false";
        EXPECT_NE(cri96.flags & (1U << 5), 0U) << "mixed_prefetch_v must be true";
        EXPECT_NE(cri96.flags & (1U << 6), 0U) << "mixed_prefetch_k must be true";
        EXPECT_EQ(cri96.wide_reads, 0);
        EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, cri96.grf_mode), "");
        expect_valid_tiling(gpu_arch::xe3p, cri96, 96, 96, 128u * 1024);

        if (!have_ref) {
            ref_cri_mixed96 = cri96;
            ref_xe3_mixed96 = xe3_igpu96;
            have_ref = true;
        } else {
            EXPECT_TRUE(same_tiling(ref_cri_mixed96, cri96));
            EXPECT_TRUE(same_tiling(ref_xe3_mixed96, xe3_igpu96));
        }
    }

    // Negative: every non-{96,128,256} exact head (including d_max=128 siblings 72, 80, 88, 104, 112, 120, d_max=256
    // siblings 144, 160, 192, 224 and d=64/512) at pa_mixed stays identical to Xe3 across few_heads=false/true, while
    // exact heads 128 and 256 also take discrete Xe3p 128-GRF.
    std::vector<size_t> non_96_heads = kHeads;
    for (const size_t extra : {56u, 88u, 104u, 120u, 144u, 224u}) {
        non_96_heads.push_back(extra);
    }
    for (const size_t h : non_96_heads) {
        if (h == 96) {
            continue;
        }
        for (const bool few_heads : {false, true}) {
            SCOPED_TRACE("non-96 pa_mixed head=" + std::to_string(h) + " few_heads=" + std::to_string(few_heads));
            SDPAOclTilingRequest rh;
            rh.stage = SDPAOclTilingStage::pa_mixed;
            rh.k_head_size = h;
            rh.v_head_size = h;
            rh.few_heads = few_heads;

            SDPAOclTilingInfo xe3_h, igpu_h, cri_h;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, rh, igpu_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
            if (h == 128 || h == 256) {
                EXPECT_FALSE(same_tiling(xe3_h, cri_h));
                EXPECT_EQ(cri_h.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_h.kq_sg_per_wg_keys, (h == 256 && few_heads) ? 16 : 8);
                EXPECT_EQ(cri_h.kq_sg_per_wg_queries, (h == 256 && few_heads) ? 1 : 2);
                EXPECT_EQ(cri_h.flags, (h == 256 && few_heads) ? 0x30u : 0x70u);
                EXPECT_TRUE(same_tiling(xe3_h, igpu_h) == !xe3p_has_own_setting(rh));
            } else if (xe3p_has_own_setting(rh)) {
                EXPECT_EQ(igpu_h.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(igpu_h, cri_h));
                EXPECT_FALSE(same_tiling(xe3_h, cri_h));
                EXPECT_NE(cri_h.flags & (1U << 11), 0U);
            } else {
                EXPECT_TRUE(same_tiling(xe3_h, igpu_h));
                EXPECT_TRUE(same_tiling(xe3_h, cri_h));
                EXPECT_NE(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
            }
        }
    }

    // Asymmetric PA MIXED pairs take generic Xe3p only when their rounded dimensions match a supported 512-GRF case.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{96, 64},
                                                                        {64, 96},
                                                                        {96, 72},
                                                                        {72, 96},
                                                                        {96, 80},
                                                                        {80, 96},
                                                                        {96, 88},
                                                                        {88, 96},
                                                                        {96, 104},
                                                                        {104, 96},
                                                                        {96, 112},
                                                                        {112, 96},
                                                                        {96, 128},
                                                                        {128, 96},
                                                                        {96, 256},
                                                                        {256, 96}}) {
        for (const bool few_heads : {false, true}) {
            SCOPED_TRACE("asymmetric d96 pa_mixed " + std::to_string(kh) + "/" + std::to_string(vh) + " few_heads=" + std::to_string(few_heads));
            SDPAOclTilingRequest ra;
            ra.stage = SDPAOclTilingStage::pa_mixed;
            ra.k_head_size = kh;
            ra.v_head_size = vh;
            ra.few_heads = few_heads;

            SDPAOclTilingInfo xe3_a, cri_a;
            const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
            ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
            if (ok3) {
                if (xe3p_has_own_setting(ra)) {
                    EXPECT_FALSE(same_tiling(xe3_a, cri_a));
                    EXPECT_EQ(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                } else {
                    EXPECT_TRUE(same_tiling(xe3_a, cri_a));
                    EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                }
                expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
            }
        }
    }

    // Stage isolation at d=96: base, non-f16 plain PREFILL, plain decode, and PA GENERATE decode stay identical to Xe3,
    // while PA PREFILL d=96 (512-GRF, 32x64, flags=0x17) and f16 plain PREFILL d=96 (512-GRF, 32x64, flags=0x87) remain untouched.
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 96, 96, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 96, 96, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 96, 96, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(base_dgpu.kq_sg_tile_queries, 16);
        EXPECT_EQ(base_dgpu.flags, 0x10u);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
        EXPECT_FALSE(same_tiling(ref_cri_mixed96, base_dgpu));
    }
    {
        SDPAOclTilingRequest r_pa96;
        r_pa96.stage = SDPAOclTilingStage::pa_prefill;
        r_pa96.k_head_size = 96;
        r_pa96.v_head_size = 96;
        SDPAOclTilingInfo cri_pa96;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa96, cri_pa96));
        EXPECT_EQ(cri_pa96.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_pa96.kq_sg_tile_keys, 32);
        EXPECT_EQ(cri_pa96.kq_sg_tile_queries, 64);
        EXPECT_EQ(cri_pa96.flags, 0x817u);
        EXPECT_EQ(cri_pa96.wide_reads, 1);
        EXPECT_FALSE(same_tiling(ref_cri_mixed96, cri_pa96));
    }
    {
        SDPAOclTilingRequest r_plain96;
        r_plain96.stage = SDPAOclTilingStage::plain_prefill;
        r_plain96.k_head_size = 96;
        r_plain96.v_head_size = 96;
        r_plain96.f16_qkv = true;
        SDPAOclTilingInfo cri_plain96;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain96, cri_plain96));
        EXPECT_EQ(cri_plain96.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_plain96.kq_sg_tile_keys, 32);
        EXPECT_EQ(cri_plain96.kq_sg_tile_queries, 64);
        EXPECT_EQ(cri_plain96.flags, 0x887u);
        EXPECT_EQ(cri_plain96.wide_reads, 1);
        EXPECT_FALSE(same_tiling(ref_cri_mixed96, cri_plain96));
    }
    for (int mode = 0; mode < 4; ++mode) {  // f16, per-channel i8, per-channel u4, bf16
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r_dec;
                r_dec.stage = SDPAOclTilingStage::plain_decode;
                r_dec.k_head_size = 96;
                r_dec.v_head_size = 96;
                r_dec.f16_qkv = mode == 0;
                r_dec.i8_per_channel_kv = mode == 1;
                r_dec.u4_per_channel_kv = mode == 2;
                r_dec.mask_input = mask;
                r_dec.v_transposed = vt;

                SDPAOclTilingInfo xe3_d, igpu_d, dgpu_d;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_dec, xe3_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_dec, igpu_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_dec, dgpu_d));
                EXPECT_NE(dgpu_d.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_d, igpu_d));
                EXPECT_TRUE(same_tiling(xe3_d, dgpu_d));
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 96, 96, 32, 8, device_type::discrete_gpu);
        const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 96, 96, 32, 8);
        const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 96, 96, 32, 8);
        EXPECT_EQ(dec_dgpu.sg_per_wg, dec_xe3.sg_per_wg);
        EXPECT_EQ(dec_dgpu.sg_per_wg, dec_igpu.sg_per_wg);
        EXPECT_EQ(dec_dgpu.prefetch_dist, dec_xe3.prefetch_dist);
        EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_FALSE(dec_dgpu.grf_overridden);
    }

    // SDPA_OCL_XE3P_MIXED_D96 env switch behavior:
    // - When getenv switches are compiled into the backend (-DSDPA_OCL_NO_GETENV=OFF), SDPA_OCL_XE3P_MIXED_D96=0 disables
    //   only discrete Xe3p d=96 PA MIXED (falling back to Xe3's 256-GRF 16x32 8x2 = 128x64 WG tile while retaining
    //   PA MIXED d=128 & d=256 128-GRF, PA PREFILL d=64/d=96/d=128/d=256 and plain PREFILL d=64/d=96/unmasked d=128/d=256
    //   512-GRF), and SDPA_OCL_XE3P_MIXED_D96=1 / unset enables it.
    // - In the default production build (SDPA_OCL_NO_GETENV=ON), getenv is compiled out and d=96 PA MIXED stays enabled
    //   at 128 GRF by default.
    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_mixed_d96("SDPA_OCL_XE3P_MIXED_D96", "0");
            for (const bool few_heads : {false, true}) {
                SDPAOclTilingRequest r96;
                r96.stage = SDPAOclTilingStage::pa_mixed;
                r96.k_head_size = 96;
                r96.v_head_size = 96;
                r96.few_heads = few_heads;
                SDPAOclTilingInfo cri_off;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96, cri_off));
                EXPECT_TRUE(same_tiling(ref_xe3_mixed96, cri_off));
                EXPECT_EQ(cri_off.grf_mode, SDPAOclGrfMode::grf_256);
                EXPECT_EQ(cri_off.max_wg_size, 512u);
                EXPECT_EQ(cri_off.flags, 0x71u);

                SDPAOclTilingRequest r128;
                r128.stage = SDPAOclTilingStage::pa_mixed;
                r128.k_head_size = 128;
                r128.v_head_size = 128;
                r128.few_heads = few_heads;
                SDPAOclTilingInfo cri_mixed128;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128, cri_mixed128));
                EXPECT_EQ(cri_mixed128.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_mixed128.max_wg_size, 1024u);
                EXPECT_EQ(cri_mixed128.flags, 0x70u);

                SDPAOclTilingRequest r256;
                r256.stage = SDPAOclTilingStage::pa_mixed;
                r256.k_head_size = 256;
                r256.v_head_size = 256;
                r256.few_heads = few_heads;
                SDPAOclTilingInfo cri_mixed256;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri_mixed256));
                EXPECT_EQ(cri_mixed256.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_mixed256.max_wg_size, 1024u);
                EXPECT_EQ(cri_mixed256.flags, few_heads ? 0x30u : 0x70u);
            }

            for (const size_t h : {64u, 96u, 128u, 256u}) {
                SDPAOclTilingRequest r_pa;
                r_pa.stage = SDPAOclTilingStage::pa_prefill;
                r_pa.k_head_size = h;
                r_pa.v_head_size = h;
                SDPAOclTilingInfo cri_pa;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa, cri_pa));
                EXPECT_EQ(cri_pa.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_pa.flags, 0x817u);

                SDPAOclTilingRequest r_plain;
                r_plain.stage = SDPAOclTilingStage::plain_prefill;
                r_plain.k_head_size = h;
                r_plain.v_head_size = h;
                r_plain.f16_qkv = true;
                SDPAOclTilingInfo cri_plain;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, cri_plain));
                EXPECT_EQ(cri_plain.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_plain.flags, 0x887u);
            }
        }
        {
            scoped_test_env_var enable_mixed_d96("SDPA_OCL_XE3P_MIXED_D96", "1");
            for (const bool few_heads : {false, true}) {
                SDPAOclTilingRequest r96;
                r96.stage = SDPAOclTilingStage::pa_mixed;
                r96.k_head_size = 96;
                r96.v_head_size = 96;
                r96.few_heads = few_heads;
                SDPAOclTilingInfo cri_on;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96, cri_on));
                EXPECT_TRUE(same_tiling(ref_cri_mixed96, cri_on));
            }
        }
        for (const bool few_heads : {false, true}) {
            SDPAOclTilingRequest r96;
            r96.stage = SDPAOclTilingStage::pa_mixed;
            r96.k_head_size = 96;
            r96.v_head_size = 96;
            r96.few_heads = few_heads;
            SDPAOclTilingInfo cri_restored;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96, cri_restored));
            EXPECT_TRUE(same_tiling(ref_cri_mixed96, cri_restored));
        }
    } else {
        scoped_test_env_var ignored_disable_mixed_d96("SDPA_OCL_XE3P_MIXED_D96", "0");
        for (const bool few_heads : {false, true}) {
            SDPAOclTilingRequest r96;
            r96.stage = SDPAOclTilingStage::pa_mixed;
            r96.k_head_size = 96;
            r96.v_head_size = 96;
            r96.few_heads = few_heads;
            SDPAOclTilingInfo cri_prod;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96, cri_prod));
            EXPECT_TRUE(same_tiling(ref_cri_mixed96, cri_prod));
            EXPECT_EQ(cri_prod.grf_mode, SDPAOclGrfMode::grf_128);
            EXPECT_EQ(cri_prod.flags, 0x70u);
        }
    }
}

// Pin discrete Xe3p PA MIXED exact head 128/128 (d_max/vd_max 128, 16x32 subgroup tile, 8x2 SG = 128x64 WG, 128-GRF intent,
// mixed_prefetch_v/k true, SV solved at 128): positive selection across few_heads=false/true, negative gating across
// generic/integrated arches, d=64 fallback, existing d=96 & d=256 128-GRF, d_max=128 siblings 72/80/88/104/112/120,
// d_max=256 siblings 144/160/192/224 and d=512, asymmetric head pairs, stage isolation from PA PREFILL / plain PREFILL
// (masked & unmasked) / base / decode, and SDPA_OCL_XE3P_MIXED_D128 env switch behavior (including isolation from
// SDPA_OCL_XE3P_MIXED_D96 and SDPA_OCL_XE3P_MIXED_D256) when getenv switches are compiled vs default SDPA_OCL_NO_GETENV
// production build.
TEST(SdpaOclTiling, DiscreteXe3pPaMixedD128) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    SDPAOclTilingInfo ref_cri_mixed128{};
    SDPAOclTilingInfo ref_xe3_mixed128{};
    bool have_ref = false;

    for (const bool few_heads : {false, true}) {
        SCOPED_TRACE("pa_mixed d128 few_heads=" + std::to_string(few_heads));
        SDPAOclTilingRequest r128;
        r128.stage = SDPAOclTilingStage::pa_mixed;
        r128.k_head_size = 128;
        r128.v_head_size = 128;
        r128.few_heads = few_heads;

        SDPAOclTilingInfo hpc128, xe2_igpu128, xe2_dgpu128, xe3_igpu128, xe3_dgpu128, xe3p_igpu128, cri128;
        auto r128_dgpu = r128;
        r128_dgpu.dev_type = device_type::discrete_gpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r128_dgpu, hpc128));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r128, xe2_igpu128));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r128_dgpu, xe2_dgpu128));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r128, xe3_igpu128));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r128_dgpu, xe3_dgpu128));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r128, xe3p_igpu128));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128, cri128));

        // Integrated Xe3p and generic Xe_HPC / Xe2 / Xe3 remain on 256-GRF 16x32 (8x2 SG = 128x64 WG, flags=0x71).
        EXPECT_TRUE(same_tiling(xe3_igpu128, hpc128));
        EXPECT_TRUE(same_tiling(xe3_igpu128, xe2_igpu128));
        EXPECT_TRUE(same_tiling(xe3_igpu128, xe2_dgpu128));
        EXPECT_TRUE(same_tiling(xe3_igpu128, xe3_dgpu128));
        EXPECT_TRUE(same_tiling(xe3_igpu128, xe3p_igpu128));
        EXPECT_EQ(xe3p_igpu128.sg_per_wg, 16);
        EXPECT_EQ(xe3p_igpu128.wg_size, 256);
        EXPECT_EQ(xe3p_igpu128.max_wg_size, 512u);
        EXPECT_EQ(xe3p_igpu128.grf_mode, SDPAOclGrfMode::grf_256);
        EXPECT_EQ(xe3p_igpu128.grf_count, 256);
        EXPECT_EQ(xe3p_igpu128.kq_sg_tile_keys, 16);
        EXPECT_EQ(xe3p_igpu128.kq_sg_tile_queries, 32);
        EXPECT_EQ(xe3p_igpu128.kq_sg_per_wg_keys, 8);
        EXPECT_EQ(xe3p_igpu128.kq_sg_per_wg_queries, 2);
        EXPECT_EQ(xe3p_igpu128.kq_wg_tile_keys, 128);
        EXPECT_EQ(xe3p_igpu128.kq_wg_tile_queries, 64);
        EXPECT_EQ(xe3p_igpu128.sv_sg_tile_values, 16);
        EXPECT_EQ(xe3p_igpu128.sv_sg_tile_scores, 32);
        EXPECT_EQ(xe3p_igpu128.sv_sg_per_wg_values, 8);
        EXPECT_EQ(xe3p_igpu128.sv_sg_per_wg_scores, 2);
        EXPECT_EQ(xe3p_igpu128.slm_bytes, 35072u);
        EXPECT_EQ(xe3p_igpu128.flags, 0x71u);
        EXPECT_EQ(xe3p_igpu128.wide_reads, 0);
        EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, xe3p_igpu128.grf_mode), " -cl-intel-256-GRF-per-thread");

        // Positive: discrete Xe3p PA MIXED exact 128/128 selects 128-GRF 16x32 (8x2 SG = 128x64 WG), SV solved at 128
        // (16x32, 8x2), mixed_prefetch_v=true, mixed_prefetch_k=true, wide_reads=0.
        EXPECT_FALSE(same_tiling(xe3_igpu128, cri128));
        EXPECT_EQ(cri128.dev_type, device_type::discrete_gpu);
        EXPECT_EQ(cri128.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
        EXPECT_EQ(cri128.k_head_size, 128u);
        EXPECT_EQ(cri128.v_head_size, 128u);
        EXPECT_EQ(cri128.subgroup_size, 16);
        EXPECT_EQ(cri128.sg_per_wg, 16);
        EXPECT_EQ(cri128.wg_size, 256);
        EXPECT_EQ(cri128.max_wg_size, 1024u);
        EXPECT_EQ(cri128.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(cri128.grf_count, 128);
        EXPECT_EQ(cri128.kq_sg_tile_keys, 16);
        EXPECT_EQ(cri128.kq_sg_tile_queries, 32);
        EXPECT_EQ(cri128.kq_sg_per_wg_keys, 8);
        EXPECT_EQ(cri128.kq_sg_per_wg_queries, 2);
        EXPECT_EQ(cri128.kq_wg_tile_keys, 128);
        EXPECT_EQ(cri128.kq_wg_tile_queries, 64);
        EXPECT_EQ(cri128.sv_sg_tile_values, 16);
        EXPECT_EQ(cri128.sv_sg_tile_scores, 32);
        EXPECT_EQ(cri128.sv_sg_per_wg_values, 8);
        EXPECT_EQ(cri128.sv_sg_per_wg_scores, 2);
        EXPECT_EQ(static_cast<size_t>(cri128.sv_sg_tile_values * cri128.sv_sg_per_wg_values), 128u);
        EXPECT_EQ(static_cast<size_t>(cri128.sv_sg_tile_values * cri128.sv_sg_per_wg_values), cri128.v_head_size);
        EXPECT_EQ(cri128.slm_bytes, 35072u);
        // Flags bits: micro_math(4) | mixed_prefetch_v(5) | mixed_prefetch_k(6) = 0x70;
        // large_grf(0), prefill_pipeline(1), v_prefetch(2), v_prefetch_l3(3), noncausal_kq_branch(7), plain_decode(8),
        // causal_skip_off(9), v_i8_convert(10) off.
        EXPECT_EQ(cri128.flags, 0x70u);
        EXPECT_EQ(cri128.flags & (1U << 0), 0U) << "128-GRF intent must keep large_grf=false";
        EXPECT_NE(cri128.flags & (1U << 5), 0U) << "mixed_prefetch_v must be true";
        EXPECT_NE(cri128.flags & (1U << 6), 0U) << "mixed_prefetch_k must be true";
        EXPECT_EQ(cri128.wide_reads, 0);
        EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, cri128.grf_mode), "");
        expect_valid_tiling(gpu_arch::xe3p, cri128, 128, 128, 128u * 1024);

        if (!have_ref) {
            ref_cri_mixed128 = cri128;
            ref_xe3_mixed128 = xe3_igpu128;
            have_ref = true;
        } else {
            EXPECT_TRUE(same_tiling(ref_cri_mixed128, cri128));
            EXPECT_TRUE(same_tiling(ref_xe3_mixed128, xe3_igpu128));
        }
    }

    // Negative / head-isolation: d=96 and d=256 keep their discrete Xe3p 128-GRF PA MIXED tilings, while every
    // non-{96,128,256} exact head (including d=64 fallback, d_max=128 siblings 72/80/88/104/112/120, d_max=256 siblings
    // 144/160/192/224 and d=512) stays identical to Xe3 across few_heads=false/true.
    std::vector<size_t> other_heads = kHeads;
    for (const size_t extra : {56u, 88u, 104u, 120u, 144u, 224u}) {
        other_heads.push_back(extra);
    }
    for (const size_t h : other_heads) {
        if (h == 128) {
            continue;
        }
        for (const bool few_heads : {false, true}) {
            SCOPED_TRACE("non-128 pa_mixed head=" + std::to_string(h) + " few_heads=" + std::to_string(few_heads));
            SDPAOclTilingRequest rh;
            rh.stage = SDPAOclTilingStage::pa_mixed;
            rh.k_head_size = h;
            rh.v_head_size = h;
            rh.few_heads = few_heads;

            SDPAOclTilingInfo xe3_h, igpu_h, cri_h;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, rh, igpu_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
            if (h == 96 || h == 256) {
                EXPECT_FALSE(same_tiling(xe3_h, cri_h));
                EXPECT_EQ(cri_h.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_h.kq_sg_per_wg_keys, (h == 256 && few_heads) ? 16 : 8);
                EXPECT_EQ(cri_h.kq_sg_per_wg_queries, (h == 256 && few_heads) ? 1 : 2);
                EXPECT_EQ(cri_h.flags, (h == 256 && few_heads) ? 0x30u : 0x70u);
                EXPECT_TRUE(same_tiling(xe3_h, igpu_h) == !xe3p_has_own_setting(rh));
            } else if (xe3p_has_own_setting(rh)) {
                EXPECT_EQ(igpu_h.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(igpu_h, cri_h));
                EXPECT_FALSE(same_tiling(xe3_h, cri_h));
                EXPECT_NE(cri_h.flags & (1U << 11), 0U);
            } else {
                EXPECT_TRUE(same_tiling(xe3_h, igpu_h));
                EXPECT_TRUE(same_tiling(xe3_h, cri_h));
                EXPECT_NE(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
            }
        }
    }

    // Asymmetric PA MIXED pairs take generic Xe3p only when their rounded dimensions match a 512-GRF case.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{128, 64},
                                                                        {64, 128},
                                                                        {128, 72},
                                                                        {72, 128},
                                                                        {128, 80},
                                                                        {80, 128},
                                                                        {128, 88},
                                                                        {88, 128},
                                                                        {128, 96},
                                                                        {96, 128},
                                                                        {128, 104},
                                                                        {104, 128},
                                                                        {128, 112},
                                                                        {112, 128},
                                                                        {128, 120},
                                                                        {120, 128},
                                                                        {128, 256},
                                                                        {256, 128}}) {
        for (const bool few_heads : {false, true}) {
            SCOPED_TRACE("asymmetric d128 pa_mixed " + std::to_string(kh) + "/" + std::to_string(vh) + " few_heads=" + std::to_string(few_heads));
            SDPAOclTilingRequest ra;
            ra.stage = SDPAOclTilingStage::pa_mixed;
            ra.k_head_size = kh;
            ra.v_head_size = vh;
            ra.few_heads = few_heads;

            SDPAOclTilingInfo xe3_a, cri_a;
            const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
            ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
            if (ok3) {
                if (xe3p_has_own_setting(ra)) {
                    EXPECT_FALSE(same_tiling(xe3_a, cri_a));
                    EXPECT_EQ(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                } else {
                    EXPECT_TRUE(same_tiling(xe3_a, cri_a));
                    EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                }
                expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
            }
        }
    }

    // Stage isolation at d=128: base, masked/non-f16 plain PREFILL, plain decode, and PA GENERATE decode stay identical
    // to Xe3, while PA PREFILL d=128 (512-GRF, 32x64, flags=0x17) and unmasked f16 plain PREFILL d=128 (512-GRF, 32x64,
    // flags=0x87) remain untouched.
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 128, 128, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 128, 128, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 128, 128, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(base_dgpu.kq_sg_tile_queries, 16);
        EXPECT_EQ(base_dgpu.flags, 0x10u);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
        EXPECT_FALSE(same_tiling(ref_cri_mixed128, base_dgpu));
    }
    {
        SDPAOclTilingRequest r_pa128;
        r_pa128.stage = SDPAOclTilingStage::pa_prefill;
        r_pa128.k_head_size = 128;
        r_pa128.v_head_size = 128;
        SDPAOclTilingInfo cri_pa128;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa128, cri_pa128));
        EXPECT_EQ(cri_pa128.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_pa128.kq_sg_tile_keys, 32);
        EXPECT_EQ(cri_pa128.kq_sg_tile_queries, 64);
        EXPECT_EQ(cri_pa128.flags, 0x817u);
        EXPECT_EQ(cri_pa128.wide_reads, 1);
        EXPECT_FALSE(same_tiling(ref_cri_mixed128, cri_pa128));
    }
    for (const bool mask : {false, true}) {
        SDPAOclTilingRequest r_plain128;
        r_plain128.stage = SDPAOclTilingStage::plain_prefill;
        r_plain128.k_head_size = 128;
        r_plain128.v_head_size = 128;
        r_plain128.f16_qkv = true;
        r_plain128.mask_input = mask;
        SDPAOclTilingInfo xe3_plain128, cri_plain128;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_plain128, xe3_plain128));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain128, cri_plain128));
        if (!mask) {
            EXPECT_EQ(cri_plain128.grf_mode, SDPAOclGrfMode::grf_512);
            EXPECT_EQ(cri_plain128.kq_sg_tile_keys, 32);
            EXPECT_EQ(cri_plain128.kq_sg_tile_queries, 64);
            EXPECT_EQ(cri_plain128.flags, 0x887u);
            EXPECT_EQ(cri_plain128.wide_reads, 1);
        } else {
            EXPECT_EQ(cri_plain128.grf_mode, SDPAOclGrfMode::grf_256);
            EXPECT_TRUE(same_tiling(xe3_plain128, cri_plain128));
        }
        EXPECT_FALSE(same_tiling(ref_cri_mixed128, cri_plain128));
    }
    for (int mode = 0; mode < 4; ++mode) {  // f16, per-channel i8, per-channel u4, bf16
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r_dec;
                r_dec.stage = SDPAOclTilingStage::plain_decode;
                r_dec.k_head_size = 128;
                r_dec.v_head_size = 128;
                r_dec.f16_qkv = mode == 0;
                r_dec.i8_per_channel_kv = mode == 1;
                r_dec.u4_per_channel_kv = mode == 2;
                r_dec.mask_input = mask;
                r_dec.v_transposed = vt;

                SDPAOclTilingInfo xe3_d, igpu_d, dgpu_d;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_dec, xe3_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_dec, igpu_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_dec, dgpu_d));
                EXPECT_NE(dgpu_d.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_d, igpu_d));
                EXPECT_TRUE(same_tiling(xe3_d, dgpu_d));
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        for (const size_t kv_heads : {8u, 32u}) {
            const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 128, 128, 32, kv_heads, device_type::discrete_gpu);
            const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 128, 128, 32, kv_heads);
            const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 128, 128, 32, kv_heads);
            const bool expect_cri_group4 = kv_u4 && kv_heads == 8;
            EXPECT_EQ(dec_dgpu.sg_per_wg, expect_cri_group4 ? 8u : dec_xe3.sg_per_wg);
            EXPECT_EQ(dec_dgpu.sg_per_wg, expect_cri_group4 ? 8u : dec_igpu.sg_per_wg);
            EXPECT_EQ(dec_dgpu.prefetch_dist, expect_cri_group4 ? 4 : dec_xe3.prefetch_dist);
            EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
            EXPECT_FALSE(dec_dgpu.grf_overridden);
        }
    }

    // SDPA_OCL_XE3P_MIXED_D128 env switch behavior:
    // - When getenv switches are compiled into the backend (-DSDPA_OCL_NO_GETENV=OFF), SDPA_OCL_XE3P_MIXED_D128=0 disables
    //   only discrete Xe3p d=128 PA MIXED (falling back to Xe3's 256-GRF 16x32 8x2 = 128x64 WG tile while retaining
    //   PA MIXED d=96 & d=256 128-GRF, PA MIXED d=64/d=512 fallbacks, PA PREFILL d=64/d=96/d=128/d=256 512-GRF, and plain
    //   PREFILL d=64/d=96/unmasked d=128/d=256 512-GRF), and SDPA_OCL_XE3P_MIXED_D128=1 / unset enables it.
    // - In the default production build (SDPA_OCL_NO_GETENV=ON), getenv is compiled out and d=128 PA MIXED stays enabled
    //   at 128 GRF by default.
    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_mixed_d128("SDPA_OCL_XE3P_MIXED_D128", "0");
            for (const bool few_heads : {false, true}) {
                SDPAOclTilingRequest r128;
                r128.stage = SDPAOclTilingStage::pa_mixed;
                r128.k_head_size = 128;
                r128.v_head_size = 128;
                r128.few_heads = few_heads;
                SDPAOclTilingInfo cri_off;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128, cri_off));
                EXPECT_TRUE(same_tiling(ref_xe3_mixed128, cri_off));
                EXPECT_EQ(cri_off.grf_mode, SDPAOclGrfMode::grf_256);
                EXPECT_EQ(cri_off.max_wg_size, 512u);
                EXPECT_EQ(cri_off.flags, 0x71u);

                SDPAOclTilingRequest r96;
                r96.stage = SDPAOclTilingStage::pa_mixed;
                r96.k_head_size = 96;
                r96.v_head_size = 96;
                r96.few_heads = few_heads;
                SDPAOclTilingInfo cri_mixed96;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96, cri_mixed96));
                EXPECT_EQ(cri_mixed96.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_mixed96.max_wg_size, 1024u);
                EXPECT_EQ(cri_mixed96.flags, 0x70u);

                SDPAOclTilingRequest r256;
                r256.stage = SDPAOclTilingStage::pa_mixed;
                r256.k_head_size = 256;
                r256.v_head_size = 256;
                r256.few_heads = few_heads;
                SDPAOclTilingInfo xe3_256, cri_256;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256, xe3_256));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri_256));
                EXPECT_FALSE(same_tiling(xe3_256, cri_256));
                EXPECT_EQ(cri_256.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_256.max_wg_size, 1024u);
                EXPECT_EQ(cri_256.kq_sg_per_wg_keys, few_heads ? 16 : 8);
                EXPECT_EQ(cri_256.kq_sg_per_wg_queries, few_heads ? 1 : 2);
                EXPECT_EQ(cri_256.flags, few_heads ? 0x30u : 0x70u);
            }

            for (const size_t h : {64u, 96u, 128u, 256u}) {
                SDPAOclTilingRequest r_pa;
                r_pa.stage = SDPAOclTilingStage::pa_prefill;
                r_pa.k_head_size = h;
                r_pa.v_head_size = h;
                SDPAOclTilingInfo cri_pa;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa, cri_pa));
                EXPECT_EQ(cri_pa.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_pa.flags, 0x817u);

                SDPAOclTilingRequest r_plain;
                r_plain.stage = SDPAOclTilingStage::plain_prefill;
                r_plain.k_head_size = h;
                r_plain.v_head_size = h;
                r_plain.f16_qkv = true;
                SDPAOclTilingInfo cri_plain;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, cri_plain));
                EXPECT_EQ(cri_plain.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_plain.flags, 0x887u);
            }
        }
        {
            scoped_test_env_var enable_mixed_d128("SDPA_OCL_XE3P_MIXED_D128", "1");
            for (const bool few_heads : {false, true}) {
                SDPAOclTilingRequest r128;
                r128.stage = SDPAOclTilingStage::pa_mixed;
                r128.k_head_size = 128;
                r128.v_head_size = 128;
                r128.few_heads = few_heads;
                SDPAOclTilingInfo cri_on;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128, cri_on));
                EXPECT_TRUE(same_tiling(ref_cri_mixed128, cri_on));
            }
        }
        for (const bool few_heads : {false, true}) {
            SDPAOclTilingRequest r128;
            r128.stage = SDPAOclTilingStage::pa_mixed;
            r128.k_head_size = 128;
            r128.v_head_size = 128;
            r128.few_heads = few_heads;
            SDPAOclTilingInfo cri_restored;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128, cri_restored));
            EXPECT_TRUE(same_tiling(ref_cri_mixed128, cri_restored));
        }
    } else {
        scoped_test_env_var ignored_disable_mixed_d128("SDPA_OCL_XE3P_MIXED_D128", "0");
        for (const bool few_heads : {false, true}) {
            SDPAOclTilingRequest r128;
            r128.stage = SDPAOclTilingStage::pa_mixed;
            r128.k_head_size = 128;
            r128.v_head_size = 128;
            r128.few_heads = few_heads;
            SDPAOclTilingInfo cri_prod;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r128, cri_prod));
            EXPECT_TRUE(same_tiling(ref_cri_mixed128, cri_prod));
            EXPECT_EQ(cri_prod.grf_mode, SDPAOclGrfMode::grf_128);
            EXPECT_EQ(cri_prod.flags, 0x70u);
        }
    }
}

// Pin discrete Xe3p PA MIXED exact head 256/256 (d_max/vd_max 256, 128-GRF intent with no explicit 256/512 flag,
// preserving few_heads geometry: !few_heads -> 16x32, 8x2 = 128x64 WG, SV 32x32 8x2, mixed_prefetch_v=true,
// mixed_prefetch_k=true, slm=51456, flags=0x70; few_heads -> 16x32, 16x1 = 256x32 WG, SV 16x32 16x1, mixed_prefetch_v=true,
// mixed_prefetch_k=false, slm=34944, flags=0x30): positive selection across few_heads=false/true, negative gating across
// generic/integrated arches, d=64/d=512 fallbacks, d_max=256 non-256 siblings (136/144/160/176/192/208/224/240), existing
// d=96 & d=128 128-GRF isolation, asymmetric head pairs, stage isolation from PA PREFILL / plain PREFILL / base / decode,
// and SDPA_OCL_XE3P_MIXED_D256 env switch behavior when getenv switches are compiled vs default SDPA_OCL_NO_GETENV
// production build.
TEST(SdpaOclTiling, DiscreteXe3pPaMixedD256) {
    scoped_test_env_var default_d64_env("SDPA_OCL_XE3P_PA_D64");
    scoped_test_env_var default_d256_env("SDPA_OCL_XE3P_PA_D256");
    scoped_test_env_var default_mixed_d96_env("SDPA_OCL_XE3P_MIXED_D96");
    scoped_test_env_var default_mixed_d128_env("SDPA_OCL_XE3P_MIXED_D128");
    scoped_test_env_var default_mixed_d256_env("SDPA_OCL_XE3P_MIXED_D256");
    scoped_test_env_var default_plain_d64_env("SDPA_OCL_XE3P_PLAIN_D64");
    scoped_test_env_var default_plain_d96_env("SDPA_OCL_XE3P_PLAIN_D96");
    scoped_test_env_var default_plain_d128_env("SDPA_OCL_XE3P_PLAIN_D128");
    scoped_test_env_var default_plain_d256_env("SDPA_OCL_XE3P_PLAIN_D256");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    SDPAOclTilingInfo ref_cri_mixed256_many{};
    SDPAOclTilingInfo ref_cri_mixed256_few{};
    SDPAOclTilingInfo ref_xe3_mixed256_many{};
    SDPAOclTilingInfo ref_xe3_mixed256_few{};

    for (const bool few_heads : {false, true}) {
        SCOPED_TRACE("pa_mixed d256 few_heads=" + std::to_string(few_heads));
        SDPAOclTilingRequest r256;
        r256.stage = SDPAOclTilingStage::pa_mixed;
        r256.k_head_size = 256;
        r256.v_head_size = 256;
        r256.few_heads = few_heads;

        SDPAOclTilingInfo hpc256, xe2_igpu256, xe2_dgpu256, xe3_igpu256, xe3_dgpu256, xe3p_igpu256, cri256;
        auto r256_dgpu = r256;
        r256_dgpu.dev_type = device_type::discrete_gpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r256_dgpu, hpc256));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r256, xe2_igpu256));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r256_dgpu, xe2_dgpu256));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256, xe3_igpu256));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r256_dgpu, xe3_dgpu256));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r256, xe3p_igpu256));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri256));

        // Integrated Xe3p and generic Xe_HPC / Xe2 / Xe3 remain on 256-GRF (!few_heads: 16x32 8x2 = 128x64 WG, flags=0x71;
        // few_heads: 16x32 16x1 = 256x32 WG, flags=0x31).
        EXPECT_TRUE(same_tiling(xe3_igpu256, hpc256));
        EXPECT_TRUE(same_tiling(xe3_igpu256, xe2_igpu256));
        EXPECT_TRUE(same_tiling(xe3_igpu256, xe2_dgpu256));
        EXPECT_TRUE(same_tiling(xe3_igpu256, xe3_dgpu256));
        EXPECT_FALSE(same_tiling(xe3_igpu256, xe3p_igpu256));
        EXPECT_EQ(xe3p_igpu256.sg_per_wg, 16);
        EXPECT_EQ(xe3p_igpu256.wg_size, 256);
        EXPECT_EQ(xe3p_igpu256.max_wg_size, 256u);
        EXPECT_EQ(xe3p_igpu256.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(xe3p_igpu256.grf_count, 512);
        EXPECT_EQ(xe3p_igpu256.kq_sg_tile_keys, 16);
        EXPECT_EQ(xe3p_igpu256.kq_sg_tile_queries, few_heads ? 32 : 64);
        EXPECT_EQ(xe3p_igpu256.kq_sg_per_wg_keys, 16);
        EXPECT_EQ(xe3p_igpu256.kq_sg_per_wg_queries, 1);
        EXPECT_EQ(xe3p_igpu256.kq_wg_tile_keys, 256);
        EXPECT_EQ(xe3p_igpu256.kq_wg_tile_queries, few_heads ? 32 : 64);
        EXPECT_EQ(xe3p_igpu256.sv_sg_tile_values, 16);
        EXPECT_EQ(xe3p_igpu256.sv_sg_tile_scores, few_heads ? 32 : 64);
        EXPECT_EQ(xe3p_igpu256.sv_sg_per_wg_values, 16);
        EXPECT_EQ(xe3p_igpu256.sv_sg_per_wg_scores, 1);
        EXPECT_EQ(xe3p_igpu256.slm_bytes, few_heads ? 34944u : 69888u);
        EXPECT_EQ(xe3p_igpu256.flags, 0x831u);
        EXPECT_EQ(xe3p_igpu256.wide_reads, 0);
        EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, xe3p_igpu256.grf_mode), " -cl-intel-512-GRF-per-thread");

        // Positive: discrete Xe3p PA MIXED exact 256/256 selects 128-GRF (no explicit 256/512 flag) while preserving the
        // exact few_heads geometry, SV solved at vd_max=256, and mixed_prefetch_v=true / mixed_prefetch_k=!few_heads.
        EXPECT_FALSE(same_tiling(xe3_igpu256, cri256));
        EXPECT_EQ(cri256.dev_type, device_type::discrete_gpu);
        EXPECT_EQ(cri256.tuned_arch, SDPAOclTunedArch::xe3p_discrete);
        EXPECT_EQ(cri256.k_head_size, 256u);
        EXPECT_EQ(cri256.v_head_size, 256u);
        EXPECT_EQ(cri256.subgroup_size, 16);
        EXPECT_EQ(cri256.sg_per_wg, 16);
        EXPECT_EQ(cri256.wg_size, 256);
        EXPECT_EQ(cri256.max_wg_size, 1024u);
        EXPECT_EQ(cri256.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(cri256.grf_count, 128);
        EXPECT_EQ(cri256.kq_sg_tile_keys, 16);
        EXPECT_EQ(cri256.kq_sg_tile_queries, 32);
        EXPECT_EQ(cri256.kq_sg_per_wg_keys, few_heads ? 16 : 8);
        EXPECT_EQ(cri256.kq_sg_per_wg_queries, few_heads ? 1 : 2);
        EXPECT_EQ(cri256.kq_wg_tile_keys, few_heads ? 256 : 128);
        EXPECT_EQ(cri256.kq_wg_tile_queries, few_heads ? 32 : 64);
        EXPECT_EQ(cri256.sv_sg_tile_values, few_heads ? 16 : 32);
        EXPECT_EQ(cri256.sv_sg_tile_scores, 32);
        EXPECT_EQ(cri256.sv_sg_per_wg_values, few_heads ? 16 : 8);
        EXPECT_EQ(cri256.sv_sg_per_wg_scores, few_heads ? 1 : 2);
        EXPECT_EQ(static_cast<size_t>(cri256.sv_sg_tile_values * cri256.sv_sg_per_wg_values), 256u);
        EXPECT_EQ(static_cast<size_t>(cri256.sv_sg_tile_values * cri256.sv_sg_per_wg_values), cri256.v_head_size);
        EXPECT_EQ(cri256.slm_bytes, few_heads ? 34944u : 51456u);
        // Flags bits: !few_heads -> micro_math(4) | mixed_prefetch_v(5) | mixed_prefetch_k(6) = 0x70;
        // few_heads -> micro_math(4) | mixed_prefetch_v(5) = 0x30; large_grf(0) and all prefill/decode bits off.
        EXPECT_EQ(cri256.flags, few_heads ? 0x30u : 0x70u);
        EXPECT_EQ(cri256.flags & (1U << 0), 0U) << "128-GRF intent must keep large_grf=false";
        EXPECT_NE(cri256.flags & (1U << 4), 0U) << "micro_math must be true";
        EXPECT_NE(cri256.flags & (1U << 5), 0U) << "mixed_prefetch_v must be true";
        EXPECT_EQ((cri256.flags & (1U << 6)) != 0U, !few_heads) << "mixed_prefetch_k must match !few_heads";
        EXPECT_EQ(cri256.wide_reads, 0);
        EXPECT_STREQ(sdpa_ocl_grf_build_option(gpu_arch::xe3p, cri256.grf_mode), "");
        expect_valid_tiling(gpu_arch::xe3p, cri256, 256, 256, 128u * 1024);

        if (!few_heads) {
            ref_cri_mixed256_many = cri256;
            ref_xe3_mixed256_many = xe3_igpu256;
        } else {
            ref_cri_mixed256_few = cri256;
            ref_xe3_mixed256_few = xe3_igpu256;
        }
    }
    EXPECT_FALSE(same_tiling(ref_cri_mixed256_many, ref_cri_mixed256_few));

    // Negative / head-isolation: d=96 and d=128 keep their discrete Xe3p 128-GRF 8x2 (flags=0x70) PA MIXED tiling, while
    // every non-{96,128,256} exact head (including d=64 fallback, d_max=128 siblings 72/80/88/104/112/120, d_max=256
    // siblings 136/144/160/176/192/208/224/240, and d_max=512 heads 272/320/384/448/512) stays identical to Xe3 across
    // few_heads=false/true.
    std::vector<size_t> other_heads = kHeads;
    for (const size_t extra : {56u, 88u, 104u, 120u, 136u, 144u, 176u, 208u, 224u, 240u, 272u}) {
        other_heads.push_back(extra);
    }
    for (const size_t h : other_heads) {
        if (h == 256) {
            continue;
        }
        for (const bool few_heads : {false, true}) {
            SCOPED_TRACE("non-256 pa_mixed head=" + std::to_string(h) + " few_heads=" + std::to_string(few_heads));
            SDPAOclTilingRequest rh;
            rh.stage = SDPAOclTilingStage::pa_mixed;
            rh.k_head_size = h;
            rh.v_head_size = h;
            rh.few_heads = few_heads;

            SDPAOclTilingInfo xe3_h, igpu_h, cri_h;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, rh, xe3_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, rh, igpu_h));
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, rh, cri_h));
            if (h == 96 || h == 128) {
                EXPECT_FALSE(same_tiling(xe3_h, cri_h));
                EXPECT_EQ(cri_h.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(cri_h.kq_sg_per_wg_keys, 8);
                EXPECT_EQ(cri_h.kq_sg_per_wg_queries, 2);
                EXPECT_EQ(cri_h.sv_sg_tile_values, 16);
                EXPECT_EQ(cri_h.sv_sg_per_wg_values, 8);
                EXPECT_EQ(cri_h.slm_bytes, 35072u);
                EXPECT_EQ(cri_h.flags, 0x70u);
                EXPECT_TRUE(same_tiling(xe3_h, igpu_h));
            } else if (xe3p_has_own_setting(rh)) {
                EXPECT_FALSE(same_tiling(xe3_h, igpu_h));
                EXPECT_EQ(igpu_h.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(igpu_h, cri_h));
                EXPECT_NE(cri_h.flags & (1U << 11), 0U);
            } else {
                EXPECT_NE(cri_h.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_h, igpu_h));
                EXPECT_TRUE(same_tiling(xe3_h, cri_h));
            }
        }
    }

    // Negative: asymmetric head pairs involving 256 at pa_mixed fall through identically to Xe3.
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{256, 64},
                                                                        {64, 256},
                                                                        {256, 96},
                                                                        {96, 256},
                                                                        {256, 128},
                                                                        {128, 256},
                                                                        {256, 144},
                                                                        {144, 256},
                                                                        {256, 160},
                                                                        {160, 256},
                                                                        {256, 192},
                                                                        {192, 256},
                                                                        {256, 224},
                                                                        {224, 256},
                                                                        {256, 512},
                                                                        {512, 256}}) {
        for (const bool few_heads : {false, true}) {
            SCOPED_TRACE("asymmetric d256 pa_mixed " + std::to_string(kh) + "/" + std::to_string(vh) + " few_heads=" + std::to_string(few_heads));
            SDPAOclTilingRequest ra;
            ra.stage = SDPAOclTilingStage::pa_mixed;
            ra.k_head_size = kh;
            ra.v_head_size = vh;
            ra.few_heads = few_heads;

            SDPAOclTilingInfo xe3_a, cri_a;
            const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, ra, xe3_a);
            ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(cri, ra, cri_a));
            if (ok3) {
                if (xe3p_has_own_setting(ra)) {
                    EXPECT_FALSE(same_tiling(xe3_a, cri_a));
                    EXPECT_EQ(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                } else {
                    EXPECT_TRUE(same_tiling(xe3_a, cri_a));
                    EXPECT_NE(cri_a.grf_mode, SDPAOclGrfMode::grf_512);
                }
                expect_valid_tiling(gpu_arch::xe3p, cri_a, kh, vh, 128u * 1024);
            }
        }
    }

    // Stage isolation at d=256: base, non-f16/compressed plain PREFILL, plain decode, and PA GENERATE decode stay identical
    // to Xe3, while PA PREFILL d=256 (512-GRF, 32x32, flags=0x17) and f16 plain PREFILL d=256 (512-GRF, 32x32, flags=0x87)
    // remain untouched.
    {
        SDPAOclTilingInfo base_xe3, base_igpu, base_dgpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, 256, 256, base_xe3, device_type::discrete_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 256, 256, base_igpu, device_type::integrated_gpu));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, 256, 256, base_dgpu, device_type::discrete_gpu));
        EXPECT_EQ(base_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
        EXPECT_EQ(base_dgpu.kq_sg_tile_queries, 16);
        EXPECT_EQ(base_dgpu.flags, 0x10u);
        EXPECT_TRUE(same_tiling(base_xe3, base_igpu));
        EXPECT_TRUE(same_tiling(base_xe3, base_dgpu));
        EXPECT_FALSE(same_tiling(ref_cri_mixed256_many, base_dgpu));
        EXPECT_FALSE(same_tiling(ref_cri_mixed256_few, base_dgpu));
    }
    {
        SDPAOclTilingRequest r_pa256;
        r_pa256.stage = SDPAOclTilingStage::pa_prefill;
        r_pa256.k_head_size = 256;
        r_pa256.v_head_size = 256;
        SDPAOclTilingInfo cri_pa256;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa256, cri_pa256));
        EXPECT_EQ(cri_pa256.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_pa256.kq_sg_tile_keys, 32);
        EXPECT_EQ(cri_pa256.kq_sg_tile_queries, 32);
        EXPECT_EQ(cri_pa256.flags, 0x817u);
        EXPECT_EQ(cri_pa256.wide_reads, 1);
        EXPECT_FALSE(same_tiling(ref_cri_mixed256_many, cri_pa256));
        EXPECT_FALSE(same_tiling(ref_cri_mixed256_few, cri_pa256));
    }
    for (const bool mask : {false, true}) {
        SDPAOclTilingRequest r_plain256;
        r_plain256.stage = SDPAOclTilingStage::plain_prefill;
        r_plain256.k_head_size = 256;
        r_plain256.v_head_size = 256;
        r_plain256.f16_qkv = true;
        r_plain256.mask_input = mask;
        SDPAOclTilingInfo cri_plain256;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain256, cri_plain256));
        EXPECT_EQ(cri_plain256.grf_mode, SDPAOclGrfMode::grf_512);
        EXPECT_EQ(cri_plain256.kq_sg_tile_keys, 32);
        EXPECT_EQ(cri_plain256.kq_sg_tile_queries, 32);
        EXPECT_EQ(cri_plain256.flags, 0x887u);
        EXPECT_EQ(cri_plain256.wide_reads, 1);
        EXPECT_FALSE(same_tiling(ref_cri_mixed256_many, cri_plain256));
        EXPECT_FALSE(same_tiling(ref_cri_mixed256_few, cri_plain256));
    }
    for (int mode = 0; mode < 4; ++mode) {  // f16, per-channel i8, per-channel u4, bf16
        for (const bool mask : {false, true}) {
            for (const bool vt : {false, true}) {
                SDPAOclTilingRequest r_dec;
                r_dec.stage = SDPAOclTilingStage::plain_decode;
                r_dec.k_head_size = 256;
                r_dec.v_head_size = 256;
                r_dec.f16_qkv = mode == 0;
                r_dec.i8_per_channel_kv = mode == 1;
                r_dec.u4_per_channel_kv = mode == 2;
                r_dec.mask_input = mask;
                r_dec.v_transposed = vt;

                SDPAOclTilingInfo xe3_d, igpu_d, dgpu_d;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r_dec, xe3_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r_dec, igpu_d));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_dec, dgpu_d));
                EXPECT_NE(dgpu_d.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_TRUE(same_tiling(xe3_d, igpu_d));
                EXPECT_TRUE(same_tiling(xe3_d, dgpu_d));
            }
        }
    }
    for (const bool kv_u4 : {true, false}) {
        for (const auto& [heads, kv_heads] : std::vector<std::pair<size_t, size_t>>{{8u, 4u}, {32u, 8u}}) {
            const auto dec_xe3 = sdpa_ocl_describe_decode_tuning(gpu_arch::xe3, kv_u4, 256, 256, heads, kv_heads, device_type::discrete_gpu);
            const auto dec_igpu = sdpa_ocl_describe_decode_tuning(xe3p_igpu_dev, kv_u4, 256, 256, heads, kv_heads);
            const auto dec_dgpu = sdpa_ocl_describe_decode_tuning(cri, kv_u4, 256, 256, heads, kv_heads);
            EXPECT_EQ(dec_dgpu.sg_per_wg, dec_xe3.sg_per_wg);
            EXPECT_EQ(dec_dgpu.sg_per_wg, dec_igpu.sg_per_wg);
            EXPECT_EQ(dec_dgpu.prefetch_dist, dec_xe3.prefetch_dist);
            EXPECT_EQ(dec_dgpu.grf_mode, SDPAOclGrfMode::grf_128);
            EXPECT_FALSE(dec_dgpu.grf_overridden);
        }
    }

    // SDPA_OCL_XE3P_MIXED_D256 env switch behavior:
    // - When getenv switches are compiled into the backend (-DSDPA_OCL_NO_GETENV=OFF), SDPA_OCL_XE3P_MIXED_D256=0 disables
    //   only discrete Xe3p d=256 PA MIXED (falling back to Xe3's 256-GRF 16x32 8x2 / 16x1 tilings across few_heads=false/true
    //   while retaining PA MIXED d=96 & d=128 128-GRF, PA MIXED d=64/d=512 fallbacks, PA PREFILL d=64/d=96/d=128/d=256
    //   512-GRF, and plain PREFILL d=64/d=96/unmasked d=128/d=256 512-GRF), and SDPA_OCL_XE3P_MIXED_D256=1 / unset enables it.
    // - In the default production build (SDPA_OCL_NO_GETENV=ON), getenv is compiled out and d=256 PA MIXED stays enabled
    //   at 128 GRF across few_heads=false/true by default.
    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_mixed_d256("SDPA_OCL_XE3P_MIXED_D256", "0");
            for (const bool few_heads : {false, true}) {
                SDPAOclTilingRequest r256;
                r256.stage = SDPAOclTilingStage::pa_mixed;
                r256.k_head_size = 256;
                r256.v_head_size = 256;
                r256.few_heads = few_heads;
                SDPAOclTilingInfo cri_off;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri_off));
                EXPECT_TRUE(same_tiling(few_heads ? ref_xe3_mixed256_few : ref_xe3_mixed256_many, cri_off));
                EXPECT_EQ(cri_off.grf_mode, SDPAOclGrfMode::grf_256);
                EXPECT_EQ(cri_off.max_wg_size, 512u);
                EXPECT_EQ(cri_off.kq_sg_per_wg_keys, few_heads ? 16 : 8);
                EXPECT_EQ(cri_off.kq_sg_per_wg_queries, few_heads ? 1 : 2);
                EXPECT_EQ(cri_off.flags, few_heads ? 0x31u : 0x71u);

                for (const size_t h_mixed : {96u, 128u}) {
                    SDPAOclTilingRequest r_mixed;
                    r_mixed.stage = SDPAOclTilingStage::pa_mixed;
                    r_mixed.k_head_size = h_mixed;
                    r_mixed.v_head_size = h_mixed;
                    r_mixed.few_heads = few_heads;
                    SDPAOclTilingInfo cri_mixed;
                    ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_mixed, cri_mixed));
                    EXPECT_EQ(cri_mixed.grf_mode, SDPAOclGrfMode::grf_128);
                    EXPECT_EQ(cri_mixed.max_wg_size, 1024u);
                    EXPECT_EQ(cri_mixed.flags, 0x70u);
                }

                SDPAOclTilingRequest r512;
                r512.stage = SDPAOclTilingStage::pa_mixed;
                r512.k_head_size = 512;
                r512.v_head_size = 512;
                r512.few_heads = few_heads;
                SDPAOclTilingInfo xe3_512, cri_512;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3, r512, xe3_512));
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r512, cri_512));
                EXPECT_TRUE(same_tiling(xe3_512, cri_512));
                EXPECT_EQ(cri_512.grf_mode, SDPAOclGrfMode::grf_256);
                EXPECT_EQ(cri_512.flags, 0x31u);
            }

            for (const size_t h : {64u, 96u, 128u, 256u}) {
                SDPAOclTilingRequest r_pa;
                r_pa.stage = SDPAOclTilingStage::pa_prefill;
                r_pa.k_head_size = h;
                r_pa.v_head_size = h;
                SDPAOclTilingInfo cri_pa;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_pa, cri_pa));
                EXPECT_EQ(cri_pa.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_pa.flags, 0x817u);

                SDPAOclTilingRequest r_plain;
                r_plain.stage = SDPAOclTilingStage::plain_prefill;
                r_plain.k_head_size = h;
                r_plain.v_head_size = h;
                r_plain.f16_qkv = true;
                SDPAOclTilingInfo cri_plain;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r_plain, cri_plain));
                EXPECT_EQ(cri_plain.grf_mode, SDPAOclGrfMode::grf_512);
                EXPECT_EQ(cri_plain.flags, 0x887u);
            }
        }
        {
            scoped_test_env_var enable_mixed_d256("SDPA_OCL_XE3P_MIXED_D256", "1");
            for (const bool few_heads : {false, true}) {
                SDPAOclTilingRequest r256;
                r256.stage = SDPAOclTilingStage::pa_mixed;
                r256.k_head_size = 256;
                r256.v_head_size = 256;
                r256.few_heads = few_heads;
                SDPAOclTilingInfo cri_on;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri_on));
                EXPECT_TRUE(same_tiling(few_heads ? ref_cri_mixed256_few : ref_cri_mixed256_many, cri_on));
            }
        }
        for (const bool few_heads : {false, true}) {
            SDPAOclTilingRequest r256;
            r256.stage = SDPAOclTilingStage::pa_mixed;
            r256.k_head_size = 256;
            r256.v_head_size = 256;
            r256.few_heads = few_heads;
            SDPAOclTilingInfo cri_restored;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri_restored));
            EXPECT_TRUE(same_tiling(few_heads ? ref_cri_mixed256_few : ref_cri_mixed256_many, cri_restored));
        }
    } else {
        scoped_test_env_var ignored_disable_mixed_d256("SDPA_OCL_XE3P_MIXED_D256", "0");
        for (const bool few_heads : {false, true}) {
            SDPAOclTilingRequest r256;
            r256.stage = SDPAOclTilingStage::pa_mixed;
            r256.k_head_size = 256;
            r256.v_head_size = 256;
            r256.few_heads = few_heads;
            SDPAOclTilingInfo cri_prod;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r256, cri_prod));
            EXPECT_TRUE(same_tiling(few_heads ? ref_cri_mixed256_few : ref_cri_mixed256_many, cri_prod));
            EXPECT_EQ(cri_prod.grf_mode, SDPAOclGrfMode::grf_128);
            EXPECT_EQ(cri_prod.flags, few_heads ? 0x30u : 0x70u);
        }
    }
}

// Xe3 falls back to Xe2's tiling wherever it has none of its own, and xe_hpc takes Xe2's throughout.
TEST(SdpaOclTiling, Xe3FallsBackToXe2Tilings) {
    size_t own = 0;
    for (const auto& r : stage_requests()) {
        SCOPED_TRACE(describe(r));
        SDPAOclTilingInfo xe2, xe3, hpc;
        const bool ok2 = sdpa_ocl_describe_tiling(gpu_arch::xe2, r, xe2);
        ASSERT_EQ(ok2, sdpa_ocl_describe_tiling(gpu_arch::xe3, r, xe3));
        ASSERT_EQ(ok2, sdpa_ocl_describe_tiling(gpu_arch::xe_hpc, r, hpc));
        if (!ok2) {
            continue;
        }
        expect_valid_tiling(gpu_arch::xe2, xe2, r.k_head_size, r.v_head_size, 128u * 1024);
        expect_valid_tiling(gpu_arch::xe3, xe3, r.k_head_size, r.v_head_size, 128u * 1024);
        expect_valid_tiling(gpu_arch::xe_hpc, hpc, r.k_head_size, r.v_head_size, 128u * 1024);
        EXPECT_TRUE(same_tiling(xe2, hpc));
        if (xe3_has_own_setting(r)) {
            own++;
            EXPECT_FALSE(same_tiling(xe2, xe3)) << "Xe3's own tiling should differ from Xe2's here";
        } else {
            EXPECT_TRUE(same_tiling(xe2, xe3));
        }
    }
    EXPECT_GT(own, 0u);
}

// 128 / 256 / 512 GRF workgroup-fit bounds and build-option gating: 512 GRF is supported only on arch >= xe3p and caps
// work-items per group at 256 (16 SG16 subgroups).
TEST(SdpaOclTiling, Grf512CapsWorkItemsAndBuildOptions) {
    for (const auto arch : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3, gpu_arch::xe3p}) {
        EXPECT_TRUE(sdpa_ocl_supports_grf_mode(arch, SDPAOclGrfMode::grf_128));
        EXPECT_TRUE(sdpa_ocl_supports_grf_mode(arch, SDPAOclGrfMode::grf_256));
        EXPECT_EQ(sdpa_ocl_supports_grf_mode(arch, SDPAOclGrfMode::grf_512), arch >= gpu_arch::xe3p);

        EXPECT_EQ(sdpa_ocl_max_wg_size(arch, SDPAOclGrfMode::grf_128), 1024u);
        EXPECT_EQ(sdpa_ocl_max_wg_size(arch, SDPAOclGrfMode::grf_256), 512u);
        EXPECT_EQ(sdpa_ocl_max_wg_size(arch, SDPAOclGrfMode::grf_512), arch >= gpu_arch::xe3p ? 256u : 0u);

        EXPECT_STREQ(sdpa_ocl_grf_build_option(arch, SDPAOclGrfMode::grf_128), "");
        EXPECT_STREQ(sdpa_ocl_grf_build_option(arch, SDPAOclGrfMode::grf_256), " -cl-intel-256-GRF-per-thread");
        if (arch >= gpu_arch::xe3p) {
            EXPECT_STREQ(sdpa_ocl_grf_build_option(arch, SDPAOclGrfMode::grf_512), " -cl-intel-512-GRF-per-thread");
        } else {
            EXPECT_STREQ(sdpa_ocl_grf_build_option(arch, SDPAOclGrfMode::grf_512), " -cl-intel-256-GRF-per-thread");
            EXPECT_EQ(std::string(sdpa_ocl_grf_build_option(arch, SDPAOclGrfMode::grf_512)).find("512-GRF"), std::string::npos);
        }
    }

    // Integrated xe3p PA PREFILL at head 128 now uses PR #41074's 16-subgroup / 512-GRF tile.
    SDPAOclTilingRequest r128_igpu;
    r128_igpu.stage = SDPAOclTilingStage::pa_prefill;
    r128_igpu.k_head_size = 128;
    r128_igpu.v_head_size = 128;
    r128_igpu.dev_type = device_type::integrated_gpu;

    SDPAOclTilingInfo dflt128_igpu;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, r128_igpu, dflt128_igpu));
    EXPECT_EQ(dflt128_igpu.grf_mode, SDPAOclGrfMode::grf_512);
    EXPECT_EQ(dflt128_igpu.wg_size, 256);
    EXPECT_TRUE(sdpa_ocl_tiling_fits_device(gpu_arch::xe3p, 128, dflt128_igpu));

    auto as_512 = dflt128_igpu;
    as_512.sg_per_wg = 32;
    as_512.wg_size = 512;
    EXPECT_FALSE(sdpa_ocl_tiling_fits_device(gpu_arch::xe3p, 128, as_512));

    r128_igpu.grf_mode = SDPAOclGrfMode::grf_512;
    SDPAOclTilingInfo capped128_igpu;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, r128_igpu, capped128_igpu));
    EXPECT_EQ(capped128_igpu.grf_mode, SDPAOclGrfMode::grf_512);
    EXPECT_EQ(capped128_igpu.grf_count, 512);
    EXPECT_EQ(capped128_igpu.max_wg_size, 256u);
    EXPECT_LE(capped128_igpu.wg_size, 256);
    expect_valid_tiling(gpu_arch::xe3p, capped128_igpu, 128, 128, 128u * 1024);

    // Discrete xe3p PA PREFILL at head 128 natively selects 8 x 2 subgroups = 256 work-items at 512 GRF, while pre-xe3p
    // arches reject the 512-GRF tile.
    SDPAOclTilingRequest r128_dgpu;
    r128_dgpu.stage = SDPAOclTilingStage::pa_prefill;
    r128_dgpu.k_head_size = 128;
    r128_dgpu.v_head_size = 128;
    r128_dgpu.dev_type = device_type::discrete_gpu;

    SDPAOclTilingInfo dflt128_dgpu;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, r128_dgpu, dflt128_dgpu));
    EXPECT_EQ(dflt128_dgpu.grf_mode, SDPAOclGrfMode::grf_512);
    EXPECT_EQ(dflt128_dgpu.grf_count, 512);
    EXPECT_EQ(dflt128_dgpu.wg_size, 256);
    EXPECT_EQ(dflt128_dgpu.max_wg_size, 256u);
    EXPECT_TRUE(sdpa_ocl_tiling_fits_device(gpu_arch::xe3p, 128, dflt128_dgpu));
    for (const auto older : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3}) {
        EXPECT_FALSE(sdpa_ocl_tiling_fits_device(older, 128, dflt128_dgpu)) << "arch " << static_cast<int>(older);
    }

    // PA PREFILL at head 64 (8 x 2 = 256 work-items) fits 512 GRF on xe3p, and is rejected on every pre-xe3p arch.
    SDPAOclTilingRequest r64;
    r64.stage = SDPAOclTilingStage::pa_prefill;
    r64.k_head_size = 64;
    r64.v_head_size = 64;
    r64.dev_type = device_type::discrete_gpu;
    r64.grf_mode = SDPAOclGrfMode::grf_512;

    SDPAOclTilingInfo fit64;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, r64, fit64));
    EXPECT_EQ(fit64.wg_size, 256);
    EXPECT_EQ(fit64.grf_mode, SDPAOclGrfMode::grf_512);
    expect_valid_tiling(gpu_arch::xe3p, fit64, 64, 64, 128u * 1024);

    for (const auto older : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3}) {
        SDPAOclTilingInfo rejected;
        EXPECT_FALSE(sdpa_ocl_describe_tiling(older, r64, rejected)) << "arch " << static_cast<int>(older);
    }
}

// sdpa_ocl_decode: discrete xe3p overrides (u4: head 64 kv group 4 -> SG 8; head 96 kv group 1 -> SG 8; head 128 kv
// group 4 -> SG 8, prefetch 4) and Xe3's overrides (u4, head 128, kv group 3 / 4 -> SG 4, prefetch 0) on integrated xe3p
// and discrete xe3p (via fallthrough from xe3p_discrete), none on Xe2 / xe_hpc (the Xe2 heuristic) or for other shapes;
// exact head sizes, dev_type, tuned_arch and GRF metadata are exposed.
TEST(SdpaOclTiling, DecodeTuningByArch) {
    struct shape {
        bool u4;
        size_t k_head, v_head, heads, kv_heads;
        bool xe3_tuned;
    };
    const std::vector<shape> shapes = {
        {true, 128, 128, 32, 8, true},    // kv group 4 (qwen3, llama-3.1)
        {true, 128, 128, 24, 8, true},    // kv group 3 (phi-4-mini)
        {true, 128, 128, 8, 2, true},     // kv group 4
        {true, 128, 128, 16, 8, false},   // kv group 2
        {true, 128, 128, 32, 32, false},  // MHA
        {true, 96, 96, 32, 32, false},    // phi-3.5-mini MHA
        {true, 96, 96, 32, 8, false},     // head 96 GQA
        {true, 128, 64, 32, 8, false},    // asymmetric k != v head sizes
        {true, 64, 128, 32, 8, false},    // asymmetric k != v head sizes
        {true, 64, 48, 32, 8, false},     // asymmetric k != v head sizes
        {true, 48, 64, 32, 8, false},     // asymmetric k != v head sizes
        {true, 64, 64, 32, 8, false},     // head 64 kv group 4 (llama-3.2-1b, minicpm4-8b)
        {true, 64, 64, 16, 4, false},     // head 64 kv group 4 (minicpm4-0.5b)
        {true, 64, 64, 24, 8, false},     // head 64 kv group 3
        {true, 64, 64, 16, 8, false},     // head 64 kv group 2
        {true, 64, 64, 32, 32, false},    // head 64 MHA
        {true, 64, 64, 64, 8, false},     // head 64 kv group 8
        {true, 48, 48, 32, 8, false},     // head 48 kv group 4
        {true, 256, 256, 8, 4, false},
        {false, 64, 64, 32, 8, false},    // head 64 i8 / f16 kv group 4
        {false, 128, 128, 32, 8, false},  // i8 / f16
    };
    for (const auto& s : shapes) {
        SCOPED_TRACE("u4 " + std::to_string(s.u4) + " head " + std::to_string(s.k_head) + "/" + std::to_string(s.v_head) + " heads " +
                     std::to_string(s.heads) + "/" + std::to_string(s.kv_heads));
        for (const auto arch : {gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3, gpu_arch::xe3p}) {
            for (const auto dev_type : {device_type::integrated_gpu, device_type::discrete_gpu}) {
                cldnn::device_info dev{};
                dev.arch = arch;
                dev.dev_type = dev_type;
                const auto t = sdpa_ocl_describe_decode_tuning(dev, s.u4, s.k_head, s.v_head, s.heads, s.kv_heads);
                const bool expect_xe3 = s.xe3_tuned && arch >= gpu_arch::xe3;
                const bool expect_xe3p_d64_g4 = arch >= gpu_arch::xe3p && dev_type == device_type::discrete_gpu && s.u4 &&
                                                s.k_head == 64 && s.v_head == 64 && s.heads == 4 * s.kv_heads;
                const bool expect_xe3p_d96 = arch >= gpu_arch::xe3p && dev_type == device_type::discrete_gpu && s.u4 && s.k_head == 96 &&
                                             s.v_head == 96 && s.heads == s.kv_heads;
                const bool expect_xe3p_d128_g4 = arch >= gpu_arch::xe3p && dev_type == device_type::discrete_gpu && s.u4 &&
                                                 s.k_head == 128 && s.v_head == 128 && s.heads == 4 * s.kv_heads;
                const size_t expected_sg_per_wg =
                    expect_xe3p_d64_g4 || expect_xe3p_d96 || expect_xe3p_d128_g4 ? 8u : (expect_xe3 ? 4u : 0u);
                EXPECT_EQ(t.sg_per_wg, expected_sg_per_wg) << "arch " << static_cast<int>(arch) << " dev " << static_cast<int>(dev_type);
                const int expected_prefetch = expect_xe3p_d128_g4 ? 4 : (expect_xe3 ? 0 : -1);
                EXPECT_EQ(t.prefetch_dist, expected_prefetch) << "arch " << static_cast<int>(arch) << " dev " << static_cast<int>(dev_type);
                EXPECT_EQ(t.grf_mode, SDPAOclGrfMode::grf_128);
                EXPECT_EQ(t.grf_count, 128);
                EXPECT_FALSE(t.grf_overridden);
                EXPECT_EQ(t.k_head_size, s.k_head);
                EXPECT_EQ(t.v_head_size, s.v_head);
                EXPECT_EQ(t.dev_type, dev_type);
                EXPECT_EQ(t.tuned_arch, sdpa_ocl_get_tuned_arch(arch, dev_type));
            }
        }
    }
}

TEST(SdpaOclTiling, DiscreteXe3pGateInactiveSvSgD96) {
    scoped_test_env_var default_d96_gate_sv("SDPA_OCL_D96_GATE_INACTIVE_SV");

    cldnn::device_info cri{};
    cri.arch = gpu_arch::xe3p;
    cri.dev_type = device_type::discrete_gpu;

    cldnn::device_info xe3p_igpu_dev{};
    xe3p_igpu_dev.arch = gpu_arch::xe3p;
    xe3p_igpu_dev.dev_type = device_type::integrated_gpu;

    // Direct helper checks: only xe3p_discrete + SG16 + exact v_head_size == 96 + sv_coverage > 96 is enabled.
    EXPECT_TRUE(sdpa_ocl_gate_inactive_sv_sg(SDPAOclTunedArch::xe3p_discrete, 96, 16, 8, 16));
    EXPECT_TRUE(sdpa_ocl_gate_inactive_sv_sg(SDPAOclTunedArch::xe3p_discrete, 96, 32, 4, 16));
    EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(SDPAOclTunedArch::xe3p_discrete, 96, 16, 6, 16));  // exact coverage == 96
    EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(SDPAOclTunedArch::xe3p_discrete, 96, 16, 5, 16));  // coverage < 96
    EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(SDPAOclTunedArch::xe3p_discrete, 96, 0, 8, 16));
    EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(SDPAOclTunedArch::xe3p_discrete, 96, 16, 0, 16));
    EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(SDPAOclTunedArch::xe3p_discrete, 96, 16, 8, 8));   // SG8 excluded
    for (const auto tier : {SDPAOclTunedArch::none, SDPAOclTunedArch::xe2, SDPAOclTunedArch::xe3}) {
        EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(tier, 96, 16, 8, 16));
    }

    // Described tilings across stages, arches, and head sizes (including asymmetric k != v).
    for (const auto& r : stage_requests()) {
        SCOPED_TRACE(describe(r));
        for (const auto arch : {gpu_arch::xe_hpg, gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3, gpu_arch::xe3p}) {
            for (const auto dev_type : {device_type::integrated_gpu, device_type::discrete_gpu}) {
                if (arch == gpu_arch::xe_hpg && dev_type != device_type::discrete_gpu) {
                    continue;
                }
                cldnn::device_info dev{};
                dev.arch = arch;
                dev.dev_type = dev_type;
                SDPAOclTilingInfo t;
                if (!sdpa_ocl_describe_tiling(dev, r, t)) {
                    continue;
                }
                const bool want = arch == gpu_arch::xe3p && dev_type == device_type::discrete_gpu && r.v_head_size == 96 &&
                                  static_cast<size_t>(t.sv_sg_tile_values * t.sv_sg_per_wg_values) > 96u;
                EXPECT_EQ(sdpa_ocl_gate_inactive_sv_sg(t), want) << "arch " << static_cast<int>(arch) << " dev " << static_cast<int>(dev_type);
            }
        }
    }

    // Non-96 v_head_size siblings inside vd_max == 128 (72, 80, 88, 104, 112, 120, 128) and asymmetric pairs stay off,
    // while asymmetric k != 96 with exact v_head_size == 96 on discrete Xe3p turns on iff sv_coverage > 96.
    for (const size_t vh : {32u, 48u, 64u, 72u, 80u, 88u, 104u, 112u, 120u, 128u, 160u, 256u, 512u}) {
        SDPAOclTilingRequest r;
        r.stage = SDPAOclTilingStage::pa_prefill;
        r.k_head_size = vh;
        r.v_head_size = vh;
        SDPAOclTilingInfo t;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r, t));
        EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(t)) << "vh " << vh;
    }
    for (const auto& [kh, vh] : std::vector<std::pair<size_t, size_t>>{{96, 64}, {96, 128}, {64, 96}, {128, 96}}) {
        SDPAOclTilingRequest r;
        r.stage = SDPAOclTilingStage::pa_prefill;
        r.k_head_size = kh;
        r.v_head_size = vh;
        SDPAOclTilingInfo t_cri, t_igpu;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r, t_cri));
        ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r, t_igpu));
        EXPECT_EQ(sdpa_ocl_gate_inactive_sv_sg(t_cri), vh == 96u);
        EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(t_igpu));
    }

    // SDPA_OCL_D96_GATE_INACTIVE_SV=0 reversible override (when getenv switches are compiled in) vs SDPA_OCL_NO_GETENV default.
    SDPAOclTilingRequest r96_pa;
    r96_pa.stage = SDPAOclTilingStage::pa_prefill;
    r96_pa.k_head_size = 96;
    r96_pa.v_head_size = 96;
    SDPAOclTilingInfo cri_pa96;
    ASSERT_TRUE(sdpa_ocl_describe_tiling(cri, r96_pa, cri_pa96));
    EXPECT_TRUE(sdpa_ocl_gate_inactive_sv_sg(cri_pa96));

    if (sdpa_ocl_env_switches_enabled()) {
        {
            scoped_test_env_var disable_gate("SDPA_OCL_D96_GATE_INACTIVE_SV", "0");
            EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(cri_pa96));
        }
        {
            scoped_test_env_var enable_gate("SDPA_OCL_D96_GATE_INACTIVE_SV", "1");
            EXPECT_TRUE(sdpa_ocl_gate_inactive_sv_sg(cri_pa96));
            SDPAOclTilingInfo igpu_pa96;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(xe3p_igpu_dev, r96_pa, igpu_pa96));
            EXPECT_FALSE(sdpa_ocl_gate_inactive_sv_sg(igpu_pa96));
        }
        EXPECT_TRUE(sdpa_ocl_gate_inactive_sv_sg(cri_pa96));
    } else {
        scoped_test_env_var ignored_disable_gate("SDPA_OCL_D96_GATE_INACTIVE_SV", "0");
        EXPECT_TRUE(sdpa_ocl_gate_inactive_sv_sg(cri_pa96));
    }
}

TEST(SdpaOclTiling, HeadSizeBounds) {
    SDPAOclTilingInfo t;
    for (const auto arch : {gpu_arch::xe_hpg, gpu_arch::xe2, gpu_arch::xe3, gpu_arch::xe3p}) {
        for (const auto dev_type : {device_type::integrated_gpu, device_type::discrete_gpu}) {
            EXPECT_FALSE(sdpa_ocl_describe_tiling(arch, 0, 64, t, dev_type));
            EXPECT_FALSE(sdpa_ocl_describe_tiling(arch, 64, 0, t, dev_type));
            EXPECT_FALSE(sdpa_ocl_describe_tiling(arch, 576, 576, t, dev_type));  // must return false, not assert
            EXPECT_FALSE(sdpa_ocl_describe_tiling(arch, 64, 1024, t, dev_type));
        }
    }
}
#endif  // ENABLE_ONEDNN_FOR_GPU
