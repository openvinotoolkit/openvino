// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "intel_gpu/runtime/device_info.hpp"

namespace ov::intel_gpu::ocl::gated_delta_net_jit {

// Round between tokens only for short verification calls. Longer calls keep
// their FP32 accumulator until the cache write to avoid a prefill penalty.
inline constexpr int max_round_state_tokens = 4;

inline size_t get_subgroup_size(cldnn::gpu_arch arch) {
    switch (arch) {
    case cldnn::gpu_arch::gen9:
    case cldnn::gpu_arch::gen11:
    case cldnn::gpu_arch::xe_lp:
    case cldnn::gpu_arch::xe_hp:
    case cldnn::gpu_arch::xe_hpg:
        return 8;
    case cldnn::gpu_arch::xe2:
    case cldnn::gpu_arch::xe3:
    default:
        return 16;
    }
}

}  // namespace ov::intel_gpu::ocl::gated_delta_net_jit
