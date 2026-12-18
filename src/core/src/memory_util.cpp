// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/memory_util.hpp"

#include "openvino/core/shape_util.hpp"
#include "openvino/core/type/element_iterator.hpp"
#include "openvino/core/type/element_type_info.hpp"
#include "openvino/util/math_util.hpp"

namespace ov::util {
namespace {
constexpr size_t bits_per_byte = 8;

size_t get_bit_memory_size(const element::Type& type, const size_t elements_count) {
    const auto bit_width = type.bitwidth();
    // Any 8 elements occupy exactly bit_width bytes, so ceil(elements_count * bit_width / 8) is taken in two steps
    const auto full_bytes = (elements_count / 8) * bit_width;
    const auto tail_bytes = ((elements_count % 8) * bit_width + 7) / 8;
    return full_bytes + tail_bytes;
}

size_t get_bit_elements_count(const element::Type& type, const size_t memory_size) {
    const auto bit_width = type.bitwidth();
    // Any bit_width bytes hold exactly 8 elements, so memory_size * 8 / bit_width is taken in two steps
    size_t elements_count;
    const auto tail_elements = ((memory_size % bit_width) * 8) / bit_width;
    OPENVINO_ASSERT(!mul_overflow<size_t>(memory_size / bit_width, 8, elements_count) &&
                    !add_overflow<size_t>(elements_count, tail_elements, elements_count));
    return elements_count;
}
}  // namespace

size_t get_memory_size(const element::Type& type, const size_t n) {
    if (n == 0) {
        return n;
    } else if (element::is_gguf_block(type)) {
        const auto bytes = get_memory_size_safe(type, n);
        OPENVINO_ASSERT(bytes.has_value(), "GGUF memory size overflows size_t");
        return *bytes;
    } else if (element::is_bit_type(type) || element::is_nibble_type(type)) {
        return get_bit_memory_size(type, n);
    } else {
        return (type.bitwidth() / 8) * n;
    }
}

std::optional<size_t> get_memory_size_safe(const element::Type& type, const size_t n) {
    if (element::is_gguf_block(type)) {
        const auto block_elements = element::gguf_block_elem_count(type);
        const auto blocks = n / block_elements + static_cast<size_t>(n % block_elements != 0);
        const auto block_bytes = element::gguf_block_byte_size(type);
        size_t bytes;
        return mul_overflow(blocks, block_bytes, bytes) ? std::nullopt : std::make_optional(bytes);
    } else if (auto s = type.bitwidth(); s >= 8) {
        return mul_overflow<size_t>(s / 8, n, s) ? std::nullopt : std::make_optional(s);
    } else {
        return std::make_optional(ov::util::get_memory_size(type, n));
    }
}

std::optional<size_t> get_memory_size_safe(const element::Type& type, const ov::Shape& shape) {
    auto byte_size = shape_size_safe(shape);
    return byte_size ? get_memory_size_safe(type, *byte_size) : byte_size;
}

size_t get_elements_capacity(const element::Type& type, const size_t memory_size) {
    if (element::is_gguf_block(type)) {
        size_t elements;
        OPENVINO_ASSERT(!mul_overflow(memory_size / element::gguf_block_byte_size(type),
                                      element::gguf_block_elem_count(type),
                                      elements),
                        "GGUF element capacity overflows size_t");
        return elements;
    } else if (type.bitwidth() == 0) {
        return 0;
    } else if (element::is_bit_type(type) || element::is_nibble_type(type)) {
        return get_bit_elements_count(type, memory_size);
    } else {
        const size_t bytes_per_element = type.bitwidth() / 8;
        return memory_size / bytes_per_element;
    }
}

bool can_compute_byte_strides(const element::Type& type, const Shape& shape) {
    if (element::is_gguf_block(type)) {
        return false;
    }
    const auto bitwidth = type.bitwidth();
    size_t row_bits;
    return bitwidth >= bits_per_byte ||
           (bitwidth > 0 && (bits_per_byte % bitwidth) == 0 && !shape.empty() &&
            !mul_overflow<size_t>(shape.back(), bitwidth, row_bits) && row_bits % bits_per_byte == 0);
}

Strides get_dense_byte_strides(const element::Type& type, const Shape& shape) {
    Strides strides(shape.size());
    if (!strides.empty()) {
        const auto bitwidth = type.bitwidth();
        strides.back() = shape.back() == 0 ? 0 : type.size();

        if (strides.size() > 1) {
            auto& row_byte_size = strides[strides.size() - 2];
            const auto is_sub_byte = bitwidth < bits_per_byte;
            OPENVINO_ASSERT(!mul_overflow<size_t>(shape.back(), is_sub_byte ? bitwidth : type.size(), row_byte_size));
            if (is_sub_byte) {
                row_byte_size /= bits_per_byte;
            }
            for (auto i = strides.size() - 2; i > 0; --i) {
                OPENVINO_ASSERT(!mul_overflow<size_t>(strides[i], shape[i], strides[i - 1]));
            }
        }
    }
    return strides;
}

Shape get_byte_memory_shape(const element::Type& type, const Shape& shape) {
    auto byte_shape = shape;
    const auto bitwidth = type.bitwidth();
    if (bitwidth < bits_per_byte && !byte_shape.empty()) {
        auto& last_dim = byte_shape.back();
        OPENVINO_ASSERT(!mul_overflow<size_t>(last_dim, bitwidth, last_dim));
        last_dim /= bits_per_byte;
    }
    return byte_shape;
}
}  // namespace ov::util
