// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstddef>

#include "intel_gpu/runtime/device_info.hpp"

namespace ov::intel_gpu {

inline constexpr const char* experimental_mixed_swiglu_marker = "experimental_gpu_mixed_swiglu";

inline bool experimental_mixed_swiglu_shape_supported(size_t reduction_width, size_t outputs) {
    // Long reductions need enough output workgroups to amortize their serial FMA loop.
    return reduction_width > 0 && reduction_width % 32 == 0 && outputs > 0 && (reduction_width <= 512 || outputs >= 128);
}

inline bool experimental_mixed_swiglu_supported(const cldnn::device_info& info) {
    return info.max_work_group_size >= 32 && info.supports_fp16 && info.supports_fp16_denorms && info.supports_khr_subgroups && info.supports_intel_subgroups &&
           info.supports_intel_required_subgroup_size &&
           std::find(info.supported_simd_sizes.begin(), info.supported_simd_sizes.end(), 32) != info.supported_simd_sizes.end();
}

}  // namespace ov::intel_gpu
