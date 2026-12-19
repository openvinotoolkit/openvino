// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/runtime/device.hpp"

namespace cldnn {

inline gpu_arch arch_from_gfx_ver(uint32_t vendor_id, const gfx_version& gfx_ver) {
    if (vendor_id != INTEL_VENDOR_ID) {
        return gpu_arch::unknown;
    }
    switch (gfx_ver.major) {
    case 9:
        return gpu_arch::gen9;
    case 11:
        return gpu_arch::gen11;
    case 12:
        if (gfx_ver.minor <= 10) {
            return gpu_arch::xe_lp;
        }
        if (gfx_ver.minor == 50) {
            return gpu_arch::xe_hp;
        }
        if ((gfx_ver.minor > 50 && gfx_ver.minor <= 59) ||
            (gfx_ver.minor >= 70 && gfx_ver.minor <= 71) ||
            (gfx_ver.minor >= 73 && gfx_ver.minor <= 74)) {
            return gpu_arch::xe_hpg;
        }
        if (gfx_ver.minor == 60 || gfx_ver.minor == 61) {
            return gpu_arch::xe_hpc;
        }
        return gpu_arch::unknown;
    case 20:
        return gpu_arch::xe2;
    case 30:
        return gpu_arch::xe3;
    case 35:
        return gpu_arch::xe3p;
    default:
        return gpu_arch::unknown;
    }
}

}  // namespace cldnn
