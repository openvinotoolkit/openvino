// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "shared_weights_types.hpp"

#include <map>
#include <sstream>

namespace ov {
namespace intel_npu {
namespace transformations {

std::string StatisticsView::to_string() const {
    // Sorted by name: a stable output
    const std::map<std::string, std::size_t> sorted_values(values.begin(), values.end());
    std::ostringstream oss;
    for (const auto& [name, value] : sorted_values) {
        oss << name << ": ";
        if (name.find("bytes") != std::string::npos) {
            oss << (value >> 20) << " MiB\n";
        } else {
            oss << value << "\n";
        }
    }
    return oss.str();
}

}  // namespace transformations
}  // namespace intel_npu
}  // namespace ov
