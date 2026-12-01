// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "schedule_policies.hpp"

#include <algorithm>

namespace ov {
namespace auto_plugin {

ReloadablePolicy::ReloadablePolicy(size_t max_inactive, std::chrono::milliseconds min_idle)
    : m_max_inactive(max_inactive),
      m_min_idle(min_idle) {}

EvictionDecision ReloadablePolicy::decide(const std::vector<InstanceUsage>& inactive, Time now) const {
    EvictionDecision decision;
    std::vector<const InstanceUsage*> evictable;
    for (const auto& usage : inactive) {
        const bool recompiled_without_cache = usage.stats && usage.stats->compile_count > 1 &&
                                              usage.stats->last_loaded_from_cache.value_or(true) == false;
        if (!usage.reloadable || recompiled_without_cache) {
            decision.keep_resident.push_back(usage.instance);
        } else if (now >= usage.keep_until) {  // past the grace a background load gets for its probe
            evictable.push_back(&usage);
        }
    }
    std::sort(evictable.begin(), evictable.end(), [](const InstanceUsage* lhs, const InstanceUsage* rhs) {
        return lhs->last_used > rhs->last_used;
    });
    for (size_t i = m_max_inactive; i < evictable.size(); i++) {
        if (now - evictable[i]->last_used >= m_min_idle) {
            decision.release.push_back(evictable[i]->instance);
        }
    }
    return decision;
}

LoadChurnPolicy::LoadChurnPolicy(std::chrono::milliseconds ready_hold,
                                 size_t max_churn,
                                 std::chrono::milliseconds initial_backoff,
                                 std::chrono::milliseconds max_backoff)
    : m_ready_hold(ready_hold),
      m_max_churn(max_churn),
      m_initial_backoff(initial_backoff),
      m_max_backoff(max_backoff) {}

void LoadChurnPolicy::record_ready(const DeviceName& device, Time now) {
    m_loads[device].ready = now;
}

std::optional<std::chrono::milliseconds> LoadChurnPolicy::record_release(const DeviceName& device,
                                                                         Time now,
                                                                         Time last_used) {
    const auto iter = m_loads.find(device);
    if (iter == m_loads.end() || iter->second.ready == Time{}) {
        return std::nullopt;  // compiled for a switch rather than for a probe, nothing learned
    }
    auto& loads = iter->second;
    const auto ready = loads.ready;
    loads.ready = Time{};
    if (last_used > ready) {
        loads.churn = 0;  // it served the probe, so the load was worth its price
        return std::nullopt;
    }
    m_churn++;
    if (++loads.churn < m_max_churn) {
        return std::nullopt;
    }
    // 1x, 2x, 4x ... of the initial backoff, so a device that is busy for real is looked at again,
    // but not on every dispatch
    const auto backoff =
        std::min(m_max_backoff, m_initial_backoff * (1u << std::min<size_t>(loads.churn - m_max_churn, 16)));
    loads.retry_after = now + backoff;
    return backoff;
}

bool LoadChurnPolicy::is_available(const DeviceName& device, Time now) const {
    const auto iter = m_loads.find(device);
    return iter == m_loads.end() || now >= iter->second.retry_after;
}

Time LoadChurnPolicy::keep_until(const DeviceName& device, Time now) const {
    const auto iter = m_loads.find(device);
    if (iter == m_loads.end() || iter->second.ready == Time{} || now - iter->second.ready >= m_ready_hold) {
        return Time{};
    }
    return iter->second.ready + m_ready_hold;
}

FailurePolicy::FailurePolicy(std::chrono::milliseconds initial_backoff, size_t max_failures)
    : m_initial_backoff(initial_backoff),
      m_max_failures(max_failures) {}

bool FailurePolicy::record_failure(const DeviceName& device, Time now) {
    auto& failures = m_failures[device];
    failures.count++;
    // 1x, 2x, 4x ... of the initial backoff
    failures.retry_after = now + m_initial_backoff * (1u << std::min<size_t>(failures.count - 1, 16));
    return failures.count >= m_max_failures;
}

void FailurePolicy::record_success(const DeviceName& device) {
    m_failures.erase(device);
}

bool FailurePolicy::is_available(const DeviceName& device, Time now) const {
    const auto iter = m_failures.find(device);
    return iter == m_failures.end() || now >= iter->second.retry_after;
}

}  // namespace auto_plugin
}  // namespace ov
