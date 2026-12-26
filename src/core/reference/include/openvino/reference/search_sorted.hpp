// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <functional>

#include "openvino/core/parallel.hpp"
#include "openvino/core/shape.hpp"

namespace ov {
namespace reference {
template <typename T, typename TOut = int64_t>
void search_sorted(const T* sorted,
                   const T* values,
                   TOut* out,
                   const Shape& sorted_shape,
                   const Shape& values_shape,
                   bool right_mode) {
    const size_t size = shape_size(values_shape);
    const size_t sorted_inner_dim = sorted_shape.back();
    // A 1D sorted sequence is shared by all values, otherwise each innermost row of values has its own sequence.
    const bool is_sorted_shared = sorted_shape.size() == 1;

    auto func = [&](size_t i) {
        const T value = values[i];
        const T* sorted_begin_ptr = is_sorted_shared ? sorted : sorted + i / values_shape.back() * sorted_inner_dim;
        const T* sorted_end_ptr = sorted_begin_ptr + sorted_inner_dim;
        const T* idx_ptr = right_mode ? std::lower_bound(sorted_begin_ptr, sorted_end_ptr, value, std::less_equal<T>())
                                      : std::lower_bound(sorted_begin_ptr, sorted_end_ptr, value, std::less<T>());

        out[i] = static_cast<TOut>(idx_ptr - sorted_begin_ptr);
    };

    ov::parallel_for(size, func);
}

}  // namespace reference
}  // namespace ov