// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Host-only truth tables of the sdpa_ocl lane predicates (paged_attention.hpp) and of the test mirror built on them.
// Every device is a fake device_info, so xe_hpg rows run on any machine. The oracles spell the architecture sets out
// instead of using '>=' (the implementation's comparison), so a wrong comparison cannot be shared with its oracle.

#include <gtest/gtest.h>

#include <vector>

#include "dpas_backend_test_helper.h"

namespace {
using cldnn::gpu_arch;
using pa = cldnn::paged_attention;

const std::vector<gpu_arch> kArchs = {gpu_arch::unknown,
                                      gpu_arch::gen9,
                                      gpu_arch::gen11,
                                      gpu_arch::xe_lp,
                                      gpu_arch::xe_hp,
                                      gpu_arch::xe_hpg,
                                      gpu_arch::xe_hpc,
                                      gpu_arch::xe2,
                                      gpu_arch::xe3,
                                      gpu_arch::xe3p};
const std::vector<bool> kBools = {false, true};
const std::vector<cldnn::device_type> kDevTypes = {cldnn::device_type::integrated_gpu, cldnn::device_type::discrete_gpu};

// The SG16 arms: xe_hpc and Xe2+. Not unknown or xe_hp, which have no SG16 DPAS / 2D block IO arch to stand on.
bool sg16_arch(gpu_arch a) {
    return a == gpu_arch::xe_hpc || a == gpu_arch::xe2 || a == gpu_arch::xe3 || a == gpu_arch::xe3p;  // spelled out, NOT '>='
}
cldnn::device_info make_info(gpu_arch a, bool immad) {
    cldnn::device_info i{};
    i.arch = a;
    i.supports_immad = immad;
    return i;
}
constexpr bool kOneDnn =
#ifdef ENABLE_ONEDNN_FOR_GPU
    true;
#else
    false;
#endif
}  // namespace

TEST(SdpaOclPredicates, SelectedTruthTable) {
    for (auto a : kArchs) {
        for (bool immad : kBools) {
            SCOPED_TRACE(testing::Message() << "arch=" << static_cast<int>(a) << " immad=" << immad);
            const bool want = kOneDnn && immad && (sg16_arch(a) || a == gpu_arch::xe_hpg);
            EXPECT_EQ(pa::sdpa_ocl_selected(make_info(a, immad)), want);
        }
    }
}

TEST(SdpaOclPredicates, Plain3dOkTruthTable) {
    for (auto a : kArchs) {
        for (bool immad : kBools) {
            for (auto t : kDevTypes) {
                SCOPED_TRACE(testing::Message() << "arch=" << static_cast<int>(a) << " immad=" << immad << " dev_type=" << static_cast<int>(t));
                auto info = make_info(a, immad);
                info.dev_type = t;
                // The SG16 arms (xe_hpc and Xe2+), discrete or integrated, on the lane's oneDNN / XMX term; not xe_hpg.
                const bool want = kOneDnn && immad && sg16_arch(a);
                EXPECT_EQ(pa::sdpa_ocl_plain_3d_ok(info), want);
            }
        }
    }
}

TEST(SdpaOclPredicates, Plain3dHeadOkTruthTable) {
    for (int64_t h = 0; h <= 512; h += 4) {
        SCOPED_TRACE(testing::Message() << "head_size=" << h);
        const bool want = h >= 64 && h <= 256 && h % 8 == 0;
        EXPECT_EQ(pa::sdpa_ocl_plain_3d_head_ok(h), want);
    }
    EXPECT_TRUE(pa::sdpa_ocl_plain_3d_head_ok(72));
    EXPECT_TRUE(pa::sdpa_ocl_plain_3d_head_ok(80));
    EXPECT_TRUE(pa::sdpa_ocl_plain_3d_head_ok(128));
    EXPECT_FALSE(pa::sdpa_ocl_plain_3d_head_ok(56));
    EXPECT_FALSE(pa::sdpa_ocl_plain_3d_head_ok(68));
    EXPECT_FALSE(pa::sdpa_ocl_plain_3d_head_ok(76));
    EXPECT_FALSE(pa::sdpa_ocl_plain_3d_head_ok(264));
}

TEST(SdpaOclPredicates, DecodeReaderAvailableTruthTable) {
    for (auto a : kArchs) {
        for (bool immad : kBools) {
            SCOPED_TRACE(testing::Message() << "arch=" << static_cast<int>(a) << " immad=" << immad);
            // The SG16 arms only, not xe_hpg (SG8); the lane's oneDNN term.
            const bool want = kOneDnn && immad && sg16_arch(a);
            EXPECT_EQ(pa::sdpa_ocl_decode_reader_available(make_info(a, immad)), want);
        }
    }
}

TEST(SdpaOclPredicates, ExpectedDpasBackendTruthTable) {
    using tests::dpas_backend;
    // sdpa_ocl on its lane, the opt kernels everywhere else.
    const auto oracle = [](gpu_arch a, bool immad) {
        if (!kOneDnn || !immad)
            return dpas_backend::none;
        if (sg16_arch(a) || a == gpu_arch::xe_hpg)
            return dpas_backend::ocl;
        return dpas_backend::none;
    };
    for (auto a : kArchs) {
        for (bool immad : kBools) {
            SCOPED_TRACE(testing::Message() << "arch=" << static_cast<int>(a) << " immad=" << immad);
            EXPECT_EQ(tests::expected_dpas_backend_for(make_info(a, immad)), oracle(a, immad));
        }
    }
    if (!kOneDnn)
        return;
    // Named rows, for readers.
    const auto fn = [](gpu_arch a, bool immad = true) {
        return tests::expected_dpas_backend_for(make_info(a, immad));
    };
    EXPECT_EQ(fn(gpu_arch::xe_hpg), dpas_backend::ocl);          // DG2
    EXPECT_EQ(fn(gpu_arch::xe_hpg, false), dpas_backend::none);  // xe_hpg without XMX
    EXPECT_EQ(fn(gpu_arch::xe_hpc), dpas_backend::ocl);          // PVC
    EXPECT_EQ(fn(gpu_arch::xe_hp), dpas_backend::none);          // XeHP SDV: SIMD8 DPAS, no 2D block IO
    EXPECT_EQ(fn(gpu_arch::unknown), dpas_backend::none);        // arch not detected
    EXPECT_EQ(fn(gpu_arch::xe2), dpas_backend::ocl);             // BMG
    EXPECT_EQ(fn(gpu_arch::xe3p), dpas_backend::ocl);            // xe3p
}
