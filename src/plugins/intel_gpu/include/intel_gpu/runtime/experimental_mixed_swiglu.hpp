// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "intel_gpu/runtime/device_info.hpp"

namespace ov::intel_gpu {

inline constexpr const char* experimental_mixed_swiglu_marker = "experimental_gpu_mixed_swiglu";

inline bool experimental_mixed_swiglu_shape_supported(size_t reduction_width, size_t outputs) {
    // Keep the logical weight span within 32 bits; padded physical indices may still need a wider type.
    const auto max_index = std::numeric_limits<uint32_t>::max();
    if (reduction_width == 0 || outputs == 0 || outputs > max_index / 2 || reduction_width > max_index / 2 / outputs) {
        return false;
    }
    // Long reductions need enough output workgroups to amortize their serial FMA loop.
    return reduction_width % 32 == 0 && (reduction_width <= 512 || outputs >= 128);
}

inline bool experimental_mixed_swiglu_attributes_supported(size_t outputs,
                                                           size_t stride,
                                                           size_t gate_index,
                                                           float beta,
                                                           float up_add,
                                                           float scale,
                                                           float clamp_min,
                                                           float clamp_max) {
    return stride == outputs && gate_index <= 1 && beta == 1.0F && up_add == 0.0F && scale == -1.0F && clamp_min == std::numeric_limits<float>::lowest() &&
           clamp_max == std::numeric_limits<float>::max();
}

inline bool experimental_mixed_swiglu_supported(const cldnn::device_info& info) {
    return info.max_work_group_size >= 32 && info.supports_fp16 && info.supports_fp16_denorms && info.supports_khr_subgroups && info.supports_intel_subgroups &&
           info.supports_intel_required_subgroup_size &&
           std::find(info.supported_simd_sizes.begin(), info.supported_simd_sizes.end(), 32) != info.supported_simd_sizes.end();
}

}  // namespace ov::intel_gpu
