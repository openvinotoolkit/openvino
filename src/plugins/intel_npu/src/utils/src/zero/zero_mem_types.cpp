// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_mem_types.hpp"

#include <algorithm>
#include <utility>

#include "intel_npu/utils/logger/logger.hpp"

namespace intel_npu {

namespace {

bool is_reported() {
    return Logger::global().isActive(ov::log::Level::INFO);
}

bool is_label_character(const char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' ||
           c == '/' || c == '-';
}

void append_label(std::string& name, const std::string_view label) {
    if (label.empty()) {
        name += '-';
        return;
    }

    const size_t length = std::min(label.size(), AllocationName::MAX_LABEL_LENGTH);
    for (size_t i = 0; i < length; ++i) {
        name += is_label_character(label[i]) ? label[i] : '_';
    }
}

void append_type_and_shape(std::string& name, const std::string_view type_name, const std::span<const size_t> shape) {
    name += ':';
    name += type_name;
    name += '[';
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            name += ',';
        }
        name += std::to_string(shape[i]);
    }
    name += ']';
}

void append_index(std::string& name, const std::optional<size_t> index) {
    if (index.has_value()) {
        name += '#';
        name += std::to_string(index.value());
    }
}

}  // namespace

const char* memory_purpose_to_string(const memory_purpose purpose) {
    switch (purpose) {
    case memory_purpose::input:
        return "input";
    case memory_purpose::output:
        return "output";
    case memory_purpose::input_output:
        return "input_output";
    case memory_purpose::user_tensor:
        return "user_tensor";
    case memory_purpose::unknown:
    default:
        return "unknown";
    }
}

const char* name_origin_to_string(const name_origin origin) {
    switch (origin) {
    case name_origin::port:
        return "port";
    case name_origin::port_list:
        return "port_list";
    case name_origin::variable_state:
        return "variable_state";
    case name_origin::weightless_init:
        return "weightless_init";
    case name_origin::remote_l0:
        return "remote_l0";
    case name_origin::remote_shared:
        return "remote_shared";
    case name_origin::remote_mmap:
        return "remote_mmap";
    case name_origin::remote_cpu_va:
        return "remote_cpu_va";
    case name_origin::remote_file:
        return "remote_file";
    case name_origin::other:
    default:
        return "other";
    }
}

AllocationName::AllocationName() : _value("other:-") {}

bool AllocationName::is_enabled() {
    return is_reported();
}

AllocationName::AllocationName(std::string value) : _value(std::move(value)) {}

AllocationName AllocationName::make(const name_origin origin,
                                    const std::string_view label,
                                    const std::optional<size_t> index) {
    if (!is_reported()) {
        return AllocationName(std::string());
    }

    std::string name = name_origin_to_string(origin);
    name += ':';
    append_label(name, label);
    append_index(name, index);

    return AllocationName(std::move(name));
}

AllocationName AllocationName::make(const name_origin origin,
                                    const std::string_view label,
                                    const std::string_view type_name,
                                    const std::span<const size_t> shape,
                                    const std::optional<size_t> index) {
    if (!is_reported()) {
        return AllocationName(std::string());
    }

    std::string name = name_origin_to_string(origin);
    name += ':';
    append_label(name, label);
    append_type_and_shape(name, type_name, shape);
    append_index(name, index);

    return AllocationName(std::move(name));
}

void AllocationName::set_type_and_shape(const std::string_view type_name, const std::span<const size_t> shape) {
    // the label never contains ':' or '#', so the type starts at the second ':' and the index at the '#' after it
    const size_t origin_end = _value.find(':');
    const size_t type_start = origin_end == std::string::npos ? std::string::npos : _value.find(':', origin_end + 1);
    if (type_start == std::string::npos) {
        return;
    }

    const size_t index_start = _value.find('#', type_start);
    std::string name = _value.substr(0, type_start);
    append_type_and_shape(name, type_name, shape);
    if (index_start != std::string::npos) {
        name.append(_value, index_start, std::string::npos);
    }
    _value = std::move(name);
}

const std::string& AllocationName::str() const {
    return _value;
}

bool AllocationName::empty() const {
    return _value.empty();
}

}  // namespace intel_npu
