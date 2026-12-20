// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

#include "intel_gpu/runtime/device_info.hpp"

namespace ov::intel_gpu::ocl::gated_delta_net_jit {

// Round an f16 or bf16 state between tokens only for calls of up to this many
// tokens per subsequence: decode and verification of up to 3 draft tokens.
// Longer calls, prefill and longer drafts among them, keep their FP32
// accumulator until the cache write to avoid a prefill penalty, so they match
// chained single-token calls only within rounding. With the default f32 state
// nothing is rounded.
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
