// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

#include "openvino/core/type/element_type.hpp"

namespace ov::element {

struct TypeInfo {
    size_t m_bitwidth;
    bool m_is_real;
    bool m_is_signed;
    bool m_is_quantized;
    const char* m_cname;
    const char* m_type_name;
    const char* const* m_aliases;
    size_t m_alias_count;

    bool has_name(const std::string& type) const {
        if (type == m_type_name) {
            return true;
        } else {
            const auto last = m_aliases + m_alias_count;
            return std::find(m_aliases, last, type) != last;
        }
    }

    constexpr bool is_valid() const {
        return m_cname != nullptr && m_type_name != nullptr;
    }
};

/**
 * @brief Get TypeInfo of given element type.
 *
 * @param type Openvino element type to get its description.
 * @return Reference to TypeInfo.
 */
OPENVINO_API const TypeInfo& get_type_info(Type_t type);

constexpr size_t gguf_block_elem_count(Type_t type) noexcept {
    switch (type) {
    case Type_t::ggufq20:
        return 64;
    case Type_t::ggufq10:
    case Type_t::ggufpq20:
    case Type_t::ggufptq10:
        return 128;
    case Type_t::ggufq2k:
    case Type_t::ggufq8k:
    case Type_t::ggufq4k:
    case Type_t::ggufq5k:
    case Type_t::ggufq6k:
    case Type_t::ggufq3k:
        return 256;
    case Type_t::ggufq50:
    case Type_t::ggufq51:
    case Type_t::ggufq81:
    case Type_t::ggufmxfp4:
    case Type_t::ggufq40:
    case Type_t::ggufq41:
    case Type_t::ggufq80:
        return 32;
    default:
        return 0;
    }
}

constexpr size_t gguf_block_byte_size(Type_t type) noexcept {
    switch (type) {
    case Type_t::ggufq2k:
        return 84;
    case Type_t::ggufq50:
        return 22;
    case Type_t::ggufq51:
        return 24;
    case Type_t::ggufq81:
        return 36;
    case Type_t::ggufq8k:
        return 292;
    case Type_t::ggufq10:
    case Type_t::ggufq20:
        return 18;
    case Type_t::ggufpq20:
        return 34;
    case Type_t::ggufptq10:
        return 28;
    case Type_t::ggufmxfp4:
        return 17;
    case Type_t::ggufq40:
        return 18;
    case Type_t::ggufq41:
        return 20;
    case Type_t::ggufq80:
        return 34;
    case Type_t::ggufq3k:
        return 110;
    case Type_t::ggufq4k:
        return 144;
    case Type_t::ggufq5k:
        return 176;
    case Type_t::ggufq6k:
        return 210;
    default:
        return 0;
    }
}

constexpr bool is_gguf_block(Type_t type) noexcept {
    return gguf_block_elem_count(type) != 0;
}

}  // namespace ov::element
