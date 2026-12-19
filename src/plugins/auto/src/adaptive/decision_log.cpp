// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "decision_log.hpp"

#include <sstream>

namespace ov {
namespace auto_plugin {

std::string DecisionLog::summary(const InstanceStatsSnapshot& stats, const std::string& adaptive) const {
    std::ostringstream out;
    out << "total inference:" << inferences() << ", device switch:" << switches();
    if (suppressed() > 0) {
        out << ", switch kept:" << suppressed();
    }
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto& [reason, count] : m_switch_reasons) {
            out << "\n  switch because " << reason << ": " << count;
        }
    }
    for (const auto& [instance, latency] : stats.instances) {
        out << "\n  " << instance.to_string() << ": inference:" << latency.total
            << ", baseline:" << latency.baseline.count() << " us, recent:" << latency.recent.count() << " us";
    }
    if (!adaptive.empty()) {
        out << "\n  " << adaptive;
    }
    return out.str();
}

}  // namespace auto_plugin
}  // namespace ov
