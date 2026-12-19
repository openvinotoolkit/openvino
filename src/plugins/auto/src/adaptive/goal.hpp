// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cctype>
#include <optional>
#include <string>

#include "openvino/runtime/properties.hpp"

#ifdef MULTIUNITTEST
#define auto_plugin mock_auto_plugin
#endif

namespace ov {
namespace auto_plugin {

// Off keeps the current behavior; On re-selects the device for every inference from the measured per-device latency.
// Private to the AUTO plugin: not part of the public API and not listed in the supported properties.
inline constexpr ov::Property<std::string> dynamic_adaptive{"AUTO_DYNAMIC_ADAPTIVE"};

inline std::optional<bool> parse_dynamic_adaptive(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    if (value == "OFF")
        return false;
    if (value == "ON")
        return true;
    return std::nullopt;
}

}  // namespace auto_plugin
}  // namespace ov
