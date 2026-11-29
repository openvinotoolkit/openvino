// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "device_estimates.hpp"

#include <algorithm>
#include <cstdio>

namespace ov {
namespace auto_plugin {

DeviceEstimates::DeviceEstimates(size_t window, size_t min_samples)
    : m_window(std::max<size_t>(window, 1)),
      m_min_samples(std::clamp<size_t>(min_samples, 1, std::max<size_t>(window, 1))) {}

void DeviceEstimates::record(const DeviceName& device,
                             std::chrono::microseconds latency,
                             Time now,
                             std::optional<float> utilization) {
    auto& entry = m_entries[device];
    if (device != m_last_device) {
        m_last_device = device;
        entry.samples.clear();
        entry.next = 0;
        entry.run = 0;
        return;
    }
    if (entry.samples.size() < m_window) {
        entry.samples.push_back(latency.count());
    } else {
        entry.samples[entry.next] = latency.count();
    }
    entry.next = (entry.next + 1) % m_window;
    entry.run++;
    entry.updated = now;
    entry.utilization = utilization;
    entry.invalid = false;
}

std::optional<DeviceEstimate> DeviceEstimates::estimate(const Entry& entry) const {
    if (entry.invalid || entry.samples.size() < m_min_samples) {
        return std::nullopt;
    }
    auto sorted = entry.samples;
    const auto middle = sorted.begin() + sorted.size() / 2;
    std::nth_element(sorted.begin(), middle, sorted.end());
    DeviceEstimate result;
    result.latency = std::chrono::microseconds(*middle);
    result.updated = entry.updated;
    result.samples = entry.samples.size();
    result.utilization = entry.utilization;
    return result;
}

std::optional<DeviceEstimate> DeviceEstimates::fresh(const DeviceName& device,
                                                     Time now,
                                                     std::chrono::milliseconds validity) const {
    const auto it = m_entries.find(device);
    if (it == m_entries.end()) {
        return std::nullopt;
    }
    auto result = estimate(it->second);
    if (!result || now - result->updated > validity) {
        return std::nullopt;
    }
    return result;
}

std::optional<DeviceEstimate> DeviceEstimates::latest(const DeviceName& device) const {
    const auto it = m_entries.find(device);
    return it == m_entries.end() ? std::nullopt : estimate(it->second);
}

void DeviceEstimates::invalidate(const DeviceName& device) {
    const auto it = m_entries.find(device);
    if (it != m_entries.end()) {
        it->second.invalid = true;
    }
}

size_t DeviceEstimates::run_length(const DeviceName& device) const {
    const auto it = m_entries.find(device);
    return it == m_entries.end() || device != m_last_device ? 0 : it->second.run;
}

std::string DeviceEstimates::describe(const std::vector<DeviceName>& devices, Time now) const {
    std::string out;
    for (const auto& device : devices) {
        if (!out.empty()) {
            out += ", ";
        }
        out += device;
        const auto it = m_entries.find(device);
        const auto value = it == m_entries.end() ? std::nullopt : estimate(it->second);
        if (!value) {
            out += it != m_entries.end() && it->second.invalid ? " invalidated" : " -";
            continue;
        }
        char text[64];
        std::snprintf(text,
                      sizeof(text),
                      " %.2f ms/%zu %.1f s ago",
                      static_cast<double>(value->latency.count()) / 1000.0,
                      value->samples,
                      std::chrono::duration<double>(now - value->updated).count());
        out += text;
    }
    return out;
}

}  // namespace auto_plugin
}  // namespace ov
