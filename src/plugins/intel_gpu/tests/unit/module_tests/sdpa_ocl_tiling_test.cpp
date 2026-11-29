// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Host-only checks of sdpa_ocl_describe_tiling(), the base tilings supported() admits head sizes with: their invariants
// and device limits, a tiling for every head on xe_hpg, and the head bounds. No device is needed; the tiling is a pure
// function of the arch.

#include <gtest/gtest.h>

#include <string>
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
