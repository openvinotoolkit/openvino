// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>

namespace ov::intel_cpu::kernel {

// Normalizes one row: dst = src * 1/Sqrt(ReduceMean(src^2) + eps) * scale, accumulated in f32.
// T is float or ov::float16; scale is always f32 and holds either data_size values or a single one.
template <typename T>
void rms_norm_row(const T* src, T* dst, const float* scale, size_t data_size, size_t scale_size, float eps);

}  // namespace ov::intel_cpu::kernel
