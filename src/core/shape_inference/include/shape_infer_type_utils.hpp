// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <limits>
#include <type_traits>
#include <utility>

#include "compare.hpp"
#include "openvino/core/except.hpp"

namespace ov {
namespace util {

/**
 * \brief Transform tensor data by cast them to type T
 *
 * \tparam T Type of returned value.
 */
template <class T>
struct Cast {
    constexpr Cast() = default;

    template <
        class U,
        typename std::enable_if<!std::is_integral<T>::value || !std::is_floating_point<U>::value>::type* = nullptr>
    constexpr T operator()(const U u) const {
        return static_cast<T>(u);
    }

    template <class U,
              typename std::enable_if<std::is_integral<T>::value && std::is_floating_point<U>::value>::type* = nullptr>
    constexpr T operator()(const U u) const {
        return u < static_cast<U>(std::numeric_limits<T>::max()) ? u < static_cast<U>(std::numeric_limits<T>::min())
                                                                       ? std::numeric_limits<T>::min()
                                                                       : static_cast<T>(u)
                                                                 : std::numeric_limits<T>::max();
    }
};

/**
 * \brief Check if input data is in [T::min(), T::max()] and then cast it to T.
 *
 * \tparam T Type of returned value and used to specified min, max of valid value range.
 *
 * \throws ov::AssertFailure if input value not in type range.
 */
template <class T>
struct InTypeRange {
    const T m_min{std::numeric_limits<T>::lowest()}, m_max{std::numeric_limits<T>::max()};

    constexpr InTypeRange() = default;
    constexpr InTypeRange(const T& min, const T& max) : m_min{min}, m_max{max} {};

    template <class U>
    T operator()(const U u) const {
        bool in_range;
        if constexpr (std::is_integral_v<T> && std::is_integral_v<U>) {
            in_range = std::cmp_less_equal(m_min, u) && std::cmp_less_equal(u, m_max);
        } else {
            in_range = m_min <= u && u <= m_max;
        }
        OPENVINO_ASSERT(in_range, "Value ", u, " not in range [", m_min, ":", m_max, "]");
        return static_cast<T>(u);
    }
};

}  // namespace util
}  // namespace ov
