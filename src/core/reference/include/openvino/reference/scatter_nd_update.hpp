// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <cstring>
#include <numeric>
#include <type_traits>

#include "openvino/core/except.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/reference/add.hpp"
#include "openvino/reference/and.hpp"
#include "openvino/reference/maximum.hpp"
#include "openvino/reference/minimum.hpp"
#include "openvino/reference/multiply.hpp"
#include "openvino/reference/or.hpp"
#include "openvino/reference/subtract.hpp"
#include "openvino/reference/xor.hpp"
#include "openvino/util/math_util.hpp"
#include "utils/span.hpp"

namespace ov {
namespace reference {
namespace scatter_nd_update {
template <typename T>
using reduction_function = T (*)(const T, const T);

/**
 * @brief Multiplies two element or stride counts with overflow check.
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

template <typename T,
          typename std::enable_if<!std::is_same<typename std::decay<T>::type, char>::value>::type* = nullptr>
reduction_function<T> reduction_functor_for(const ov::op::v15::ScatterNDUpdate::Reduction reduction_type) {
    using U = typename std::decay<T>::type;
    switch (reduction_type) {
    case ov::op::v15::ScatterNDUpdate::Reduction::MAX:
        return func::max<U>;
    case ov::op::v15::ScatterNDUpdate::Reduction::MIN:
        return func::min<U>;
    case ov::op::v15::ScatterNDUpdate::Reduction::PROD:
        return func::multiply<U>;
    case ov::op::v15::ScatterNDUpdate::Reduction::SUM:
        return func::add<U>;
    case ov::op::v15::ScatterNDUpdate::Reduction::SUB:
        return func::subtract<U>;
    case ov::op::v15::ScatterNDUpdate::Reduction::NONE:
    default:
        return nullptr;
    }
}

template <typename T, typename std::enable_if<std::is_same<typename std::decay<T>::type, char>::value>::type* = nullptr>
reduction_function<T> reduction_functor_for(const ov::op::v15::ScatterNDUpdate::Reduction reduction_type) {
    using U = typename std::decay<T>::type;
    switch (reduction_type) {
    case ov::op::v15::ScatterNDUpdate::Reduction::MIN:
    case ov::op::v15::ScatterNDUpdate::Reduction::PROD:
        return func::logical_and<U>;
    case ov::op::v15::ScatterNDUpdate::Reduction::SUM:
    case ov::op::v15::ScatterNDUpdate::Reduction::MAX:
        return func::logical_or<U>;
    case ov::op::v15::ScatterNDUpdate::Reduction::SUB:
        return func::logical_xor<U>;
    case ov::op::v15::ScatterNDUpdate::Reduction::NONE:
    default:
        return nullptr;
    }
}
}  // namespace scatter_nd_update
template <typename dataType, typename indicesType>
void scatterNdUpdate(
    const dataType* const inputData,
    const indicesType* const indices,
    const dataType* const updates,
    dataType* const outBuf,
    const Shape& dataShape,
    const Shape& indicesShape,
    const Shape& updatesShape,
    const ov::op::v15::ScatterNDUpdate::Reduction reduction_type = ov::op::v15::ScatterNDUpdate::Reduction::NONE) {
    OPENVINO_ASSERT(!indicesShape.empty(), "Indices rank is expected to be at least 1");
    const auto last_idx_dim = indicesShape.back();
    OPENVINO_ASSERT(last_idx_dim <= dataShape.size(), "Last dimension of indices can be at most the rank of inputs");

    // All element counts are calculated with checked multiplication: a product which does not fit into size_t
    // is rejected before it is compared or used for indexing, so a wrapped zero count can neither skip nor
    // satisfy the checks below.
    const auto update_chunk_shape = span(dataShape).drop_front(last_idx_dim);
    const auto update_el_number = scatter_nd_update::checked_shape_size(update_chunk_shape);
    const auto data_el_number = scatter_nd_update::checked_shape_size(dataShape);
    const auto num_of_updates = scatter_nd_update::checked_shape_size(span(indicesShape).drop_back(1));
    const auto indices_el_number = scatter_nd_update::checked_shape_size(indicesShape);
    const auto updates_el_number = scatter_nd_update::checked_shape_size(updatesShape);

    OPENVINO_ASSERT(last_idx_dim == 0 ? indices_el_number == 0
                                      : (num_of_updates <= indices_el_number / last_idx_dim &&
                                         num_of_updates * last_idx_dim == indices_el_number),
                    "Indices element count must match indices shape");
    OPENVINO_ASSERT(update_el_number == 0 ? updates_el_number == 0
                                          : (num_of_updates <= updates_el_number / update_el_number &&
                                             num_of_updates * update_el_number == updates_el_number),
                    "Updates element count must match indices and data shapes");

    if (data_el_number > 0) {
        std::memcpy(outBuf, inputData, sizeof(dataType) * data_el_number);
    }

    const auto input_data_dim_pading = [&] {
        std::vector<size_t> padding(dataShape.size(), 1);
        for (size_t i = dataShape.size(); i > 1;) {
            --i;
            padding[i - 1] = scatter_nd_update::checked_mul(padding[i], dataShape[i]);
        }
        return padding;
    }();
    const auto reduction = scatter_nd_update::reduction_functor_for<dataType>(reduction_type);
    std::vector<indicesType> indicesCopy;
    if (indices_el_number > 0) {
        indicesCopy.assign(indices, indices + indices_el_number);
    }
    for (size_t i = 0; i != num_of_updates; ++i) {
        const auto* const indices_coord = last_idx_dim > 0 ? (indicesCopy.data() + i * last_idx_dim) : nullptr;
        const auto coord = span(indices_coord, last_idx_dim);

        // Negative value for indices means counting backwards from the end.
        uint64_t out_index = 0;
        for (size_t j = 0; j != last_idx_dim; ++j) {
            const auto c = coord[j];
            size_t idx = 0;
            if constexpr (std::is_signed_v<indicesType>) {
                if (c < 0) {
                    const auto neg_mag = static_cast<uint64_t>(-(c + 1)) + 1;
                    OPENVINO_ASSERT(neg_mag <= dataShape[j], "Index is out of bounds");
                    idx = dataShape[j] - static_cast<size_t>(neg_mag);
                } else {
                    OPENVINO_ASSERT(static_cast<size_t>(c) < dataShape[j], "Index is out of bounds");
                    idx = static_cast<size_t>(c);
                }
            } else {
                OPENVINO_ASSERT(static_cast<size_t>(c) < dataShape[j], "Index is out of bounds");
                idx = static_cast<size_t>(c);
            }
            out_index += static_cast<uint64_t>(idx) * input_data_dim_pading[j];
        }

        const auto update_data = updates + i * update_el_number;
        OPENVINO_ASSERT(out_index <= data_el_number && update_el_number <= data_el_number - out_index,
                        "Index is out of bounds");
        if (update_el_number == 0) {
            continue;
        }
        if (reduction) {
            std::transform(outBuf + out_index,
                           outBuf + out_index + update_el_number,
                           update_data,
                           outBuf + out_index,
                           reduction);
        } else {
            std::memcpy(outBuf + out_index, update_data, update_el_number * sizeof(dataType));
        }
    }
}
}  // namespace reference
}  // namespace ov
