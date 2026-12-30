// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>

namespace ov::util::bit {

/**
 * @brief Make empty bit mask, non of bit is set.
 *
 * @return 64-bit mask with none of bits set (0).
 */
template <class = void>
constexpr uint64_t mask() {
    return 0;
}

/**
 * @brief Makes bit mask with bits set at input positions.
 *
 * @tparam T          Type of bit position.
 * @tparam Args       Type of other bit positions.
 *
 * @param bit_pos     Bit position to set.
 * @param other_bits  Other bit positions to set.
 * @return 64-bit mask.
 */
template <class T, class... Args>
constexpr uint64_t mask(T bit_pos, Args... other_bits) {
    return mask(other_bits...) | (static_cast<uint64_t>(1) << bit_pos);
}

/**
 * @brief Reads one element of a tightly packed u3 stream (8 elements in 3 bytes, LSB first).
 *
 * Element @p idx occupies bits [3 * idx, 3 * idx + 3) and may straddle two bytes.
 *
 * @param src  Pointer to the first byte of the stream.
 * @param idx  Element index.
 * @return Element value in [0, 7].
 */
inline uint8_t get_u3(const uint8_t* src, size_t idx) {
    const size_t bit = 3 * idx;
    const size_t byte = bit >> 3U;
    const size_t shift = bit & 7U;
    auto bits = static_cast<uint16_t>(src[byte]);
    if (shift > 5U) {
        bits |= static_cast<uint16_t>(src[byte + 1]) << 8U;
    }
    return static_cast<uint8_t>((bits >> shift) & 0x7U);
}

}  // namespace ov::util::bit
