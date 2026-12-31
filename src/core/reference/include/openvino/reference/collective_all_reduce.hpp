// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <type_traits>
#include <vector>

namespace ov::reference {

/**
 * @brief Reference implementation of the SUM of CollectiveAllReduce: element i of `out` is the sum of element i of the
 * inputs of all ranks, added in rank order and in at least f32, so that every rank gets the same bits.
 *
 * @param inputs  Input pointers of all ranks in rank order, `count` elements each.
 * @param out     Output pointer to results.
 * @param count   Number of elements.
 */
template <class T>
void collective_all_reduce_sum(const std::vector<const T*>& inputs, T* out, size_t count) {
    using Accumulator = std::conditional_t<std::is_same_v<T, double>, double, float>;
    for (size_t i = 0; i < count; ++i) {
        Accumulator sum = 0;
        for (const auto* input : inputs)
            sum += static_cast<Accumulator>(input[i]);
        out[i] = static_cast<T>(sum);
    }
}

}  // namespace ov::reference
