// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <map>
#include <mutex>
#include <string>

#include "instance_stats.hpp"

namespace ov {
namespace auto_plugin {

/**
 * @brief What the dynamic device selection decided, counted for the summary logged when the compiled model is
 * destroyed. Counting is cheap, so the summary is also available when the per-decision logs are off.
 */
class DecisionLog {
public:
    void count_inference() {
        m_inferences++;
    }
    // the reason is counted for the summary when given
    void count_switch(const char* reason = nullptr) {
        m_switches++;
        if (reason) {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_switch_reasons[reason]++;
        }
    }
    // a switch the switch policy kept from happening
    void count_suppressed() {
        m_suppressed++;
    }
    size_t inferences() const {
        return m_inferences.load();
    }
    size_t switches() const {
        return m_switches.load();
    }
    size_t suppressed() const {
        return m_suppressed.load();
    }
    // one line per instance after the totals, then the adaptive details if any
    std::string summary(const InstanceStatsSnapshot& stats, const std::string& adaptive = {}) const;

private:
    mutable std::mutex m_mutex;
    std::map<std::string, size_t> m_switch_reasons;
    std::atomic<size_t> m_inferences = {0};
    std::atomic<size_t> m_switches = {0};
    std::atomic<size_t> m_suppressed = {0};
};

}  // namespace auto_plugin
}  // namespace ov
