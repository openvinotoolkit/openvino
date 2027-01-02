// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <optional>
#include <string>

#include "openvino/core/except.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::util {

/// Key of the model name in ov::trace_model_info.
constexpr const char* trace_model_name_key = "model_name";

/**
 * @brief Converts a value of ov::trace_model_info to its property type.
 *
 * @param value Property value. Python dictionaries arrive as ov::AnyMap, C strings as "{model_name:<name>}".
 * @return Trace model information.
 */
inline std::map<std::string, std::string> to_trace_model_info(const ov::Any& value) {
    // Not parsed by ov::Any: its map parser hangs on ',' in a value and drops spaces.
    if (value.is<std::string>()) {
        const auto& text = value.as<std::string>();
        if (text.empty() || text == "{}") {
            return {};
        }
        const auto prefix = std::string{"{"} + trace_model_name_key + ":";
        OPENVINO_ASSERT(
            text.size() > prefix.size() && text.compare(0, prefix.size(), prefix) == 0 && text.back() == '}',
            "Invalid ",
            ov::trace_model_info.name(),
            " value, expected ",
            prefix,
            "<name>}: ",
            text);
        return {{trace_model_name_key, text.substr(prefix.size(), text.size() - prefix.size() - 1)}};
    }
    if (!value.is<ov::AnyMap>()) {
        return value.as<std::map<std::string, std::string>>();
    }
    auto info = std::map<std::string, std::string>{};
    for (const auto& [key, item] : value.as<ov::AnyMap>()) {
        info.emplace(key, item.as<std::string>());
    }
    return info;
}

/**
 * @brief Gets the model name from ov::trace_model_info in the configuration.
 *
 * @param config Input configuration to examine.
 * @return Model name or std::nullopt if the property or the key is not set, or the name is empty.
 */
inline std::optional<std::string> get_trace_model_name(const ov::AnyMap& config) {
    const auto info_it = config.find(ov::trace_model_info.name());
    if (info_it == config.end()) {
        return std::nullopt;
    }
    const auto info = to_trace_model_info(info_it->second);
    const auto name_it = info.find(trace_model_name_key);
    return name_it == info.end() || name_it->second.empty() ? std::nullopt : std::make_optional(name_it->second);
}

/**
 * @brief Puts the model name into ov::trace_model_info of the configuration.
 *
 * @param config Configuration to update. Other keys of ov::trace_model_info are kept.
 * @param model_name Model name.
 */
inline void set_trace_model_name(ov::AnyMap& config, const std::string& model_name) {
    auto info = std::map<std::string, std::string>{};
    if (const auto info_it = config.find(ov::trace_model_info.name()); info_it != config.end()) {
        info = to_trace_model_info(info_it->second);
    }
    info[trace_model_name_key] = model_name;
    config[ov::trace_model_info.name()] = std::move(info);
}

}  // namespace ov::util
