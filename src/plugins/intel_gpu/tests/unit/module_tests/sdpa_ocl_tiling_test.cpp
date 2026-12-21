// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Host-only checks of sdpa_ocl_describe_tiling(), the base tilings supported() admits head sizes with: their invariants
// and device limits, a tiling for every head on xe_hpg, and the head bounds. No device is needed; the tiling is a pure
// function of the arch.

#include <gtest/gtest.h>

#include <string>
#include <utility>
#include <vector>

#include "test_utils.h"
#ifdef ENABLE_ONEDNN_FOR_GPU
#    include "impls/ocl_v2/sdpa/sdpa_ocl_hpg.hpp"
#endif

#ifdef ENABLE_ONEDNN_FOR_GPU
namespace {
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
// device limits: max_slm_bytes of local memory, 1024 work-items per group.
void expect_valid_tiling(const SDPAOclTilingInfo& t, size_t vd_max, size_t max_slm_bytes) {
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
    EXPECT_EQ(t.wg_size, t.sg_per_wg * t.subgroup_size);
    EXPECT_LE(t.wg_size, 1024);
    EXPECT_LE(t.slm_bytes, max_slm_bytes);
}
}  // namespace

// The Xe2+ table rows (SG16, 128 KiB local memory). Their S*V split is written by hand, and solve_tiling() does not
// re-derive it when k == v.
TEST(SdpaOclTiling, Xe2TableRowsAreValid) {
    for (const auto arch : {gpu_arch::xe2, gpu_arch::xe3, gpu_arch::xe3p}) {
        for (const auto h : kHeads) {
            SCOPED_TRACE("arch " + std::to_string(static_cast<int>(arch)) + " head " + std::to_string(h));
            SDPAOclTilingInfo t;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(arch, h, h, t));
            EXPECT_EQ(t.subgroup_size, 16);
            expect_valid_tiling(t, pow2_ceil(h), 128u * 1024);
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
            const bool ok = sdpa_ocl_describe_tiling(gpu_arch::xe_hpg, k, v, t);
            if (k == v) {
                ASSERT_TRUE(ok);
            }
            if (!ok)
                continue;
            EXPECT_EQ(t.subgroup_size, 8);
            expect_valid_tiling(t, pow2_ceil(v), 64u * 1024);
        }
    }
}

namespace {
bool same_tiling(const SDPAOclTilingInfo& a, const SDPAOclTilingInfo& b) {
    return a.subgroup_size == b.subgroup_size && a.sg_per_wg == b.sg_per_wg && a.wg_size == b.wg_size && a.kq_sg_tile_keys == b.kq_sg_tile_keys &&
           a.kq_sg_tile_queries == b.kq_sg_tile_queries && a.kq_sg_per_wg_keys == b.kq_sg_per_wg_keys && a.kq_sg_per_wg_queries == b.kq_sg_per_wg_queries &&
           a.sv_sg_tile_values == b.sv_sg_tile_values && a.sv_sg_tile_scores == b.sv_sg_tile_scores && a.sv_sg_per_wg_values == b.sv_sg_per_wg_values &&
           a.sv_sg_per_wg_scores == b.sv_sg_per_wg_scores && a.slm_bytes == b.slm_bytes && a.flags == b.flags && a.wide_reads == b.wide_reads;
}

std::string describe(const SDPAOclTilingRequest& r) {
    return "stage " + std::to_string(static_cast<int>(r.stage)) + " head " + std::to_string(r.k_head_size) + "/" + std::to_string(r.v_head_size) +
           " few_heads " + std::to_string(r.few_heads) + " many_heads " + std::to_string(r.many_heads) + " static " + std::to_string(!r.shape_agnostic) +
           " f16 " + std::to_string(r.f16_qkv) + " mask " + std::to_string(r.mask_input) + " i8pc " + std::to_string(r.i8_per_channel_kv) + " u4pc " +
           std::to_string(r.u4_per_channel_kv) + " vT " + std::to_string(r.v_transposed);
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
        for (const int heads : {0, 1, 2}) {  // neither, few_heads, many_heads (exclusive: make_problem())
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

// The requests Xe3p has a setting of its own for: PA PREFILL at d_max 128 / 256 / 512, PA MIXED at d_max 256 / 512, and
// at 64 / 128 with many_heads.
bool xe3p_has_own_setting(const SDPAOclTilingRequest& r) {
    const size_t d_max = pow2_ceil(r.k_head_size);
    if (pow2_ceil(r.v_head_size) != d_max) {
        return false;
    }
    if (r.stage == SDPAOclTilingStage::pa_prefill) {
        return d_max == 128 || d_max == 256 || d_max == 512;
    }
    if (r.stage == SDPAOclTilingStage::pa_mixed) {
        return d_max == 256 || d_max == 512 || ((d_max == 64 || d_max == 128) && r.many_heads);
    }
    return false;
}
}  // namespace

// Xe3p takes Xe3's tilings except for its own PA PREFILL and MIXED ones (at most 16 subgroups, 512 GRF); its MIXED
// query tile follows the head count. d_max 32 and k != v keep Xe3's.
TEST(SdpaOclTiling, Xe3pTakesXe3TilingsExceptPaPrefillAndMixed) {
    constexpr uint32_t grf512_bit = 1U << 11;
    auto requests = stage_requests();
    for (const auto& [k, v] : std::vector<std::pair<size_t, size_t>>{{32, 32}, {128, 64}, {64, 128}, {256, 128}, {512, 256}}) {
        SDPAOclTilingRequest r;
        r.k_head_size = k;
        r.v_head_size = v;
        r.stage = SDPAOclTilingStage::pa_prefill;
        requests.push_back(r);
        for (const int heads : {0, 1, 2}) {
            r.stage = SDPAOclTilingStage::pa_mixed;
            r.few_heads = heads == 1;
            r.many_heads = heads == 2;
            requests.push_back(r);
        }
    }
    size_t own = 0;
    for (const auto& r : requests) {
        SCOPED_TRACE(describe(r));
        SDPAOclTilingInfo xe3, xe3p;
        const bool ok3 = sdpa_ocl_describe_tiling(gpu_arch::xe3, r, xe3);
        ASSERT_EQ(ok3, sdpa_ocl_describe_tiling(gpu_arch::xe3p, r, xe3p));
        if (!ok3) {
            continue;
        }
        const size_t d_max = pow2_ceil(r.k_head_size);
        if (xe3p_has_own_setting(r)) {
            own++;
            EXPECT_FALSE(same_tiling(xe3, xe3p)) << "Xe3p's own tiling should differ from Xe3's here";
            EXPECT_NE(xe3p.flags & grf512_bit, 0U);
            EXPECT_LE(xe3p.sg_per_wg, 16);
            expect_valid_tiling(xe3p, d_max, 128u * 1024);
            if (r.stage == SDPAOclTilingStage::pa_mixed) {
                EXPECT_EQ(xe3p.kq_wg_tile_queries, d_max <= 128 ? 128 : (r.few_heads ? 32 : 64));
            }
        } else {
            EXPECT_TRUE(same_tiling(xe3, xe3p));
            EXPECT_EQ(xe3p.flags & grf512_bit, 0U);
        }
    }
    EXPECT_GT(own, 0u);
}

// make_problem()'s PA MIXED head-count rules at their boundaries and one head above, and the Xe3p MIXED query tile they
// give: few_heads while a 256-token chunk in 32-query workgroups of 16 subgroups is at most EUs * 4 threads, many_heads
// once one in 128-query workgroups is more than EUs * 2.
TEST(SdpaOclTiling, PaMixedHeadRuleBoundaries) {
    struct boundary {
        size_t eus, few_max, many_min;
    };
    for (const auto& b : std::vector<boundary>{{64, 2, 5}, {160, 5, 11}, {512, 16, 33}}) {
        for (const size_t heads : {b.few_max, b.few_max + 1, b.many_min - 1, b.many_min}) {
            SCOPED_TRACE("eus " + std::to_string(b.eus) + " heads " + std::to_string(heads));
            SDPAOclTilingRequest r;
            r.stage = SDPAOclTilingStage::pa_mixed;
            r.few_heads = sdpa_ocl_pa_mixed_few_heads(heads, b.eus);
            r.many_heads = sdpa_ocl_pa_mixed_many_heads(heads, b.eus);
            EXPECT_EQ(r.few_heads, heads <= b.few_max);
            EXPECT_EQ(r.many_heads, heads >= b.many_min);
            for (const size_t h : {128, 256}) {
                r.k_head_size = h;
                r.v_head_size = h;
                SDPAOclTilingInfo t;
                ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe3p, r, t));
                if (h == 128) {
                    EXPECT_EQ(t.kq_wg_tile_queries, heads >= b.many_min ? 128 : 64);
                } else {
                    EXPECT_EQ(t.kq_wg_tile_queries, heads <= b.few_max ? 32 : 64);
                }
            }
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

// sdpa_ocl_decode: Xe3's overrides (u4, head 128, kv group 3 / 4) on every arch from xe3 on, none on Xe2 / xe_hpc (the
// Xe2 heuristic) or for other shapes.
TEST(SdpaOclTiling, DecodeTuningByArch) {
    struct shape {
        bool u4;
        size_t head, heads, kv_heads;
        bool xe3_tuned;
    };
    const std::vector<shape> shapes = {
        {true, 128, 32, 8, true},    // kv group 4 (qwen3, llama-3.1)
        {true, 128, 24, 8, true},    // kv group 3 (phi-4-mini)
        {true, 128, 8, 2, true},     // kv group 4
        {true, 128, 16, 8, false},   // kv group 2
        {true, 128, 32, 32, false},  // MHA
        {true, 64, 32, 8, false},
        {true, 256, 8, 4, false},
        {false, 128, 32, 8, false},  // i8 / f16
    };
    for (const auto& s : shapes) {
        SCOPED_TRACE("u4 " + std::to_string(s.u4) + " head " + std::to_string(s.head) + " heads " + std::to_string(s.heads) + "/" + std::to_string(s.kv_heads));
        for (const auto arch : {gpu_arch::xe_hpc, gpu_arch::xe2, gpu_arch::xe3, gpu_arch::xe3p}) {
            const auto t = sdpa_ocl_describe_decode_tuning(arch, s.u4, s.head, s.head, s.heads, s.kv_heads);
            const bool expect = s.xe3_tuned && arch >= gpu_arch::xe3;
            EXPECT_EQ(t.sg_per_wg, expect ? 4u : 0u) << "arch " << static_cast<int>(arch);
            EXPECT_EQ(t.prefetch_dist, expect ? 0 : -1) << "arch " << static_cast<int>(arch);
        }
    }
}

TEST(SdpaOclTiling, Xe2PlainPrefillD64AndD128Tilings) {
    constexpr uint32_t large_grf_bit = 1U << 0;
    for (const bool mask : {false, true}) {
        SDPAOclTilingRequest r64;
        r64.k_head_size = 64;
        r64.v_head_size = 64;
        r64.stage = SDPAOclTilingStage::plain_prefill;
        r64.shape_agnostic = true;
        r64.f16_qkv = true;
        r64.mask_input = mask;
        SDPAOclTilingInfo t64;
        ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r64, t64));
        expect_valid_tiling(t64, 64, 128u * 1024);
        EXPECT_EQ(t64.kq_wg_tile_keys, 128);
        EXPECT_EQ(t64.kq_wg_tile_queries, 64);
        EXPECT_EQ(t64.sg_per_wg, 8);
        EXPECT_NE(t64.flags & large_grf_bit, 0U);

        for (const size_t h : {72, 128}) {
            SDPAOclTilingRequest r128;
            r128.k_head_size = h;
            r128.v_head_size = h;
            r128.stage = SDPAOclTilingStage::plain_prefill;
            r128.shape_agnostic = true;
            r128.f16_qkv = true;
            r128.mask_input = mask;
            SDPAOclTilingInfo t128;
            ASSERT_TRUE(sdpa_ocl_describe_tiling(gpu_arch::xe2, r128, t128));
            expect_valid_tiling(t128, 128, 128u * 1024);
            EXPECT_EQ(t128.kq_wg_tile_keys, 128);
            EXPECT_EQ(t128.kq_wg_tile_queries, 64);
            EXPECT_EQ(t128.sv_sg_per_wg_values, 8);
            EXPECT_EQ(t128.sg_per_wg, 16);
            EXPECT_NE(t128.flags & large_grf_bit, 0U);
        }
    }
}

TEST(SdpaOclTiling, HeadSizeBounds) {
    SDPAOclTilingInfo t;
    for (const auto arch : {gpu_arch::xe_hpg, gpu_arch::xe2}) {
        EXPECT_FALSE(sdpa_ocl_describe_tiling(arch, 0, 64, t));
        EXPECT_FALSE(sdpa_ocl_describe_tiling(arch, 64, 0, t));
        EXPECT_FALSE(sdpa_ocl_describe_tiling(arch, 576, 576, t));  // must return false, not assert
        EXPECT_FALSE(sdpa_ocl_describe_tiling(arch, 64, 1024, t));
    }
}
#endif  // ENABLE_ONEDNN_FOR_GPU
