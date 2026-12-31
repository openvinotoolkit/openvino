// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <iterator>
#include <numeric>

#include "openvino/core/except.hpp"
#include "openvino/core/shape.hpp"

namespace ov {
namespace reference {
template <typename T, typename U>
void gather(const T* const data,
            const U* const indices,
            T* out,
            const Shape& data_shape,
            const Shape& indices_shape,
            const Shape& out_shape,
            size_t axis,
            size_t batch_dims = 0) {
    OPENVINO_ASSERT(batch_dims <= axis && axis < data_shape.size() && batch_dims <= indices_shape.size(),
                    "Gather: invalid axis or batch_dims");
    // flattened shapes
    const auto dims = data_shape.begin();
    int64_t batch_size = shape_size(dims, dims + batch_dims);
    int64_t outer_size = shape_size(dims + batch_dims, dims + axis);
    int64_t indices_size = shape_size(indices_shape.begin() + batch_dims, indices_shape.end());
    int64_t inner_size = shape_size(dims + axis + 1, data_shape.end());

    int64_t batch_data_mul = shape_size(dims + batch_dims, data_shape.end());
    int64_t batch_out_mul = shape_size(out_shape.begin() + batch_dims, out_shape.end());

    int64_t axis_size = data_shape[axis];
    int64_t data_offset, out_offset, idx;
    // for out of bound indices is filled with zeros
    std::fill(out, out + shape_size(out_shape), T{0});

    for (int64_t batch = 0; batch < batch_size; batch++)
        for (int64_t outer_idx = 0; outer_idx < outer_size; outer_idx++) {
            data_offset = batch_data_mul * batch + inner_size * axis_size * outer_idx;
            out_offset = batch_out_mul * batch + indices_size * inner_size * outer_idx;
            for (int64_t i = 0; i < indices_size; i++) {
                idx = indices[i + indices_size * batch];
                if (idx < 0)
                    idx += axis_size;
                // for out of bound values have to be filled with zeros
                if (idx >= axis_size || idx < 0)
                    continue;

                const auto src_begin = std::next(data, data_offset + inner_size * idx);
                const auto out_ptr = std::next(out, out_offset + inner_size * i);
                std::copy_n(src_begin, inner_size, out_ptr);
            }
        }
}

}  // namespace reference
}  // namespace ov
