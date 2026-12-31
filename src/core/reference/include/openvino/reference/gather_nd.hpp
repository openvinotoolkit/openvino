// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>

#include "openvino/core/except.hpp"
#include "openvino/core/shape_util.hpp"
#include "openvino/reference/utils/coordinate_transform.hpp"
#include "openvino/util/math_util.hpp"
#include "utils/span.hpp"

namespace ov {
namespace reference {
namespace details {
/**
 * @brief Multiplies two element or offset counts with overflow check.
 *
 * @param x  First factor.
 * @param y  Second factor.
 * @return The product x * y.
 * @throws ov::Exception when x * y does not fit into size_t.
 */
inline size_t checked_mul(const size_t x, const size_t y) {
    size_t result = 0;
    if (ov::util::mul_overflow(x, y, result)) {
        OPENVINO_THROW("Element count does not fit into size_t");
    }
    return result;
}

/**
 * @brief Number of elements in a shape calculated with overflow check.
 *
 * Unlike shape_size, a product of dimensions which does not fit into size_t is rejected instead of being
 * wrapped around, so a wrapped zero element count can neither skip nor satisfy a shape consistency check.
 *
 * @param shape  Input shape.
 * @return Number of elements in the shape.
 * @throws ov::Exception when the product of the shape dimensions does not fit into size_t.
 */
template <typename ShapeType>
inline size_t checked_shape_size(const ShapeType& shape) {
    size_t size = 1;
    for (const auto& d : shape) {
        size = checked_mul(size, static_cast<size_t>(d));
    }
    return size;
}

template <typename Iterator>
std::vector<size_t> get_indices_offsets(const Iterator beg, const Iterator end, size_t last_slice_size) {
    auto next_e = beg;
    auto i = std::distance(beg, end);
    std::vector<size_t> offsets(i + 1, last_slice_size);
    while (i-- > 0) {
        offsets[i] = checked_mul(*next_e, offsets[i + 1]);
        ++next_e;
    }

    return offsets;
}
}  // namespace details

///
/// Implementation find maximum length of *slice* of input *params* which might be
/// copied to *out* index by index.
/// +-------+--------------+-------+
/// | batch | indices[:-1] | slice |
/// | shape |   shape      | shape |
/// +-------+--------------+-------+
///
template <typename T, typename U>
void gather_nd(const T* const params,
               const U* const indices,
               T* const out,
               const Shape& params_shape,
               const Shape& indices_shape,
               const Shape& out_shape,
               const int batch_dims = 0) {
    using std::begin;
    using std::next;
    const auto rbegin = [](const Shape& s) {  // generic since C++14
        return s.rbegin();
    };

    if (batch_dims < 0 || static_cast<size_t>(batch_dims) >= params_shape.size() ||
        static_cast<size_t>(batch_dims) >= indices_shape.size()) {
        throw std::domain_error{"batch_dims must be non-negative and less than params and indices ranks"};
    }

    const auto batch_dims_size = static_cast<size_t>(batch_dims);
    const Shape batch_shape(begin(params_shape), next(begin(params_shape), batch_dims_size));
    const auto batch_size = details::checked_shape_size(batch_shape);

    if (!std::equal(begin(params_shape), next(begin(params_shape), batch_dims_size), begin(indices_shape))) {
        throw std::domain_error{"dimensions in params and indices have to be equal on batch dimensions"};
    }

    const auto coordinates_size = indices_shape.back();
    if (coordinates_size > params_shape.size() - batch_dims_size) {
        throw std::domain_error{"params_shape should have enough rank to be index by indices"};
    }

    const auto first_slice_index_in_params = batch_dims_size + coordinates_size;

    const auto slice_shape = span(params_shape).subspan(first_slice_index_in_params);
    const auto slice_size = details::checked_shape_size(slice_shape);

    std::vector<size_t> indices_offsets;
    size_t batch_offset = slice_size;
    if (coordinates_size > 0) {
        const auto dims_begin = next(rbegin(params_shape), slice_shape.size());
        const auto dims_end = next(dims_begin, coordinates_size - 1);
        indices_offsets = details::get_indices_offsets(dims_begin, dims_end, slice_size);
        batch_offset = details::checked_mul(indices_offsets.front(), params_shape[batch_dims_size]);
    }
    // batch_size * batch_offset is the element count of params_shape and bounds every input offset below.
    static_cast<void>(details::checked_mul(batch_size, batch_offset));

    const auto k_1_indices = span(indices_shape).subspan(batch_dims_size, indices_shape.size() - batch_dims_size - 1);
    const auto k_1_params = span(params_shape).subspan(batch_dims_size, coordinates_size);

    const auto number_of_slices_to_copy_in_one_batch = details::checked_shape_size(k_1_indices);

    // All counts are exact now. The divisions in both checks below bound batch_size *
    // number_of_slices_to_copy_in_one_batch before it is multiplied by the last factor, so a comparison
    // can neither wrap nor be skipped by a wrapped zero count.
    const auto indices_el_number = details::checked_shape_size(indices_shape);
    if (batch_size > 0 && number_of_slices_to_copy_in_one_batch > 0 && coordinates_size > 0) {
        if (batch_size > indices_el_number / coordinates_size ||
            number_of_slices_to_copy_in_one_batch > (indices_el_number / coordinates_size) / batch_size ||
            batch_size * number_of_slices_to_copy_in_one_batch * coordinates_size != indices_el_number) {
            throw std::domain_error{"indices_shape element count mismatch"};
        }
    }

    const auto out_el_number = details::checked_shape_size(out_shape);
    if (batch_size > 0 && number_of_slices_to_copy_in_one_batch > 0 && slice_size > 0) {
        if (batch_size > out_el_number / slice_size ||
            number_of_slices_to_copy_in_one_batch > (out_el_number / slice_size) / batch_size ||
            batch_size * number_of_slices_to_copy_in_one_batch * slice_size != out_el_number) {
            throw std::domain_error{"out_shape element count does not match params_shape and indices_shape"};
        }
    } else if (out_el_number != 0) {
        throw std::domain_error{"out_shape element count does not match params_shape and indices_shape"};
    }

    for (size_t batch = 0; batch != batch_size; ++batch) {
        const auto input_batch_offset = batch * batch_offset;
        const auto output_batch_offset = batch * number_of_slices_to_copy_in_one_batch * slice_size;
        const auto coordinates_batch_offset = batch * number_of_slices_to_copy_in_one_batch * coordinates_size;
        for (size_t slice = 0; slice != number_of_slices_to_copy_in_one_batch; ++slice) {
            const auto slice_coordinates = next(indices, coordinates_batch_offset + slice * coordinates_size);

            size_t input_slice_offset = input_batch_offset;
            for (size_t c = 0; c != coordinates_size; ++c) {
                const auto i_c = slice_coordinates[c];
                const auto index = ov::util::normalize_shape_index(static_cast<std::ptrdiff_t>(i_c), k_1_params.at(c));
                input_slice_offset += static_cast<size_t>(index) * indices_offsets[c];
            }
            if (slice_size > 0) {
                const auto output_slice_offset = output_batch_offset + slice * slice_size;
                std::copy(next(params, input_slice_offset),
                          next(params, input_slice_offset + slice_size),
                          next(out, output_slice_offset));
            }
        }
    }
}

}  // namespace reference
}  // namespace ov
