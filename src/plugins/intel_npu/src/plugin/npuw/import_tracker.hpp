// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "openvino/core/any.hpp"

namespace ov {
namespace npuw {
namespace import_props {

// Remembers which of the properties a submodel was asked to be imported with it really got. A
// submodel which refuses them is imported again without them (see import_with_fallback()), and the
// compiled model must not keep reporting and saving what no submodel uses. Submodels may be imported
// concurrently, so recording is thread safe.
class ImportTracker {
public:
    // 'require_sequential': NPUW itself needs NPU_RUN_INFERENCES_SEQUENTIALLY (NPUW_UNFOLD_IREQS), so
    // the fallback must not drop it. Otherwise it is a saved value like any other.
    explicit ImportTracker(bool require_sequential = true) : m_require_sequential(require_sequential) {}

    bool require_sequential() const {
        return m_require_sequential;
    }

    // What happened to the properties of the imports on one device
    struct DeviceOutcome {
        std::unordered_set<std::string> kept;     // given to at least one import, and applied by it
        std::unordered_set<std::string> dropped;  // given to at least one import, which didn't get it
    };

    // 'requested' is the config the import was attempted with, 'applied' the one it succeeded with
    void record(const std::string& device, const ov::AnyMap& requested, const ov::AnyMap& applied) {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto& outcome = m_devices[device];
        for (const auto& entry : requested) {
            (applied.count(entry.first) != 0 ? outcome.kept : outcome.dropped).insert(entry.first);
        }
    }

    // The properties which imports on 'device' were refused, and none got
    std::unordered_set<std::string> refused(const std::string& device) const {
        std::lock_guard<std::mutex> lock(m_mutex);
        std::unordered_set<std::string> result;
        const auto outcome = m_devices.find(device);
        if (outcome != m_devices.end()) {
            for (const auto& key : outcome->second.dropped) {
                if (outcome->second.kept.count(key) == 0) {
                    result.insert(key);
                }
            }
        }
        return result;
    }

    std::unordered_map<std::string, DeviceOutcome> outcomes() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_devices;
    }

private:
    const bool m_require_sequential;
    mutable std::mutex m_mutex;
    std::unordered_map<std::string, DeviceOutcome> m_devices;
};

}  // namespace import_props
}  // namespace npuw
}  // namespace ov
