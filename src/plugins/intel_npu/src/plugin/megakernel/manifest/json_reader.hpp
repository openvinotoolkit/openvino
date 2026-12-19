// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>

#include "openvino/core/except.hpp"

// Readers of the model.json parts: each checks the JSON type it reads and throws a "Megakernel: model.json: <field>:"
// error naming the field.

namespace intel_npu::megakernel::manifest_detail {

using value = nlohmann::json;

[[noreturn]] inline void bad(const std::string& field, const std::string& what) {
    OPENVINO_THROW("Megakernel: model.json: ", field, ": ", what);
}

inline const value& key(const value& v, const char* name, const std::string& field) {
    if (!v.is_object() || !v.contains(name)) {
        bad(field, std::string("missing \"") + name + "\"");
    }
    return v.at(name);
}

inline const value& array(const value& v, const std::string& field) {
    if (!v.is_array()) {
        bad(field, "must be an array");
    }
    return v;
}

inline const value& object(const value& v, const std::string& field) {
    if (!v.is_object()) {
        bad(field, "must be an object");
    }
    return v;
}

inline std::string text(const value& v, const std::string& field) {
    if (!v.is_string()) {
        bad(field, "must be a string");
    }
    return v.get<std::string>();
}

// An exact unsigned integer: a fraction, an exponent, a negative number or an overflow is not one.
inline std::uint64_t u64(const value& v, const std::string& field) {
    if (!v.is_number_unsigned()) {
        bad(field, "must be an unsigned integer");
    }
    return v.get<std::uint64_t>();
}

inline std::uint32_t u32(const value& v, const std::string& field) {
    const auto n = u64(v, field);
    if (n > UINT32_MAX) {
        bad(field, "exceeds 32 bits");
    }
    return static_cast<std::uint32_t>(n);
}

inline bool safeFileName(const std::string& name) {
    return !name.empty() && name != "." && name != ".." && name.find_first_of("/\\:") == std::string::npos;
}

}  // namespace intel_npu::megakernel::manifest_detail
