// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <string>

namespace ov::intel_gpu {

class GpuExtensionRegistry;

/// @brief Runtime extension state of one compilation: the registry snapshot and why binding failed (empty if it
/// succeeded or nothing is loaded). Passed explicitly through the plugin and graph instead of living in ExecutionConfig.
struct ExtensionContext {
    std::shared_ptr<const GpuExtensionRegistry> registry;
    // Every binding diagnostic: reported once per extension epoch and never fatal on its own.
    std::string error;
    // Non-empty when the registered pass set may be incomplete (an extension failed to bind or a pass name is claimed by
    // several extensions): only a compilation that enables the extension passes fails because of it.
    std::string pass_error;

    bool empty() const {
        return !registry && error.empty();
    }
};

}  // namespace ov::intel_gpu
