// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <map>
#include <optional>
#include <vector>

#include "common.hpp"

namespace ov {
namespace auto_plugin {

/**
 * @brief Keeps a device that failed to compile out of the selection for a while, longer after each failure, and for
 * good after too many of them.
 *
 * Not thread safe, the dynamic dispatch thread is its only user.
 */
class FailurePolicy {
public:
    explicit FailurePolicy(std::chrono::milliseconds initial_backoff = std::chrono::seconds(1),
                           size_t max_failures = 3);
    // returns true if the device must not be selected anymore
    bool record_failure(const DeviceName& device, Time now);
    void record_success(const DeviceName& device);
    bool is_available(const DeviceName& device, Time now) const;

private:
    struct Failures {
        size_t count = 0;
        Time retry_after{};
    };
    std::chrono::milliseconds m_initial_backoff;
    size_t m_max_failures;
    std::map<DeviceName, Failures> m_failures;
};

}  // namespace auto_plugin
}  // namespace ov
