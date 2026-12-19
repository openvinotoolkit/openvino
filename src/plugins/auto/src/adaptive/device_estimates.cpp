// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "device_estimates.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ov {
namespace auto_plugin {

namespace {
long long newest(const std::vector<long long>& samples, size_t next, size_t index) {
    return samples[(next + samples.size() - 1 - index) % samples.size()];
}
}  // namespace

DeviceEstimates::DeviceEstimates(size_t window, size_t min_samples, double agreement, size_t max_weight)
    : m_window(std::max<size_t>(window, 1)),
      m_min_samples(std::clamp<size_t>(min_samples, 1, std::max<size_t>(window, 1))),
      m_agreement(agreement),
      m_max_weight(std::max<size_t>(max_weight, 1)) {}

void DeviceEstimates::close_stay(Entry& entry) {
    if (const auto result = current(entry)) {
        const auto& previous = entry.previous;
        const auto agree =
            previous && std::abs(static_cast<double>(result->latency.count() - previous->latency.count())) <=
                            m_agreement * static_cast<double>(previous->latency.count());
        if (agree) {
            const auto old_weight = static_cast<double>(std::min(previous->samples, m_max_weight));
            const auto new_weight = static_cast<double>(result->samples);
            auto merged = *result;
            merged.latency = std::chrono::microseconds(
                static_cast<long long>((static_cast<double>(previous->latency.count()) * old_weight +
                                        static_cast<double>(result->latency.count()) * new_weight) /
                                       (old_weight + new_weight)));
            merged.samples = std::min(previous->samples + result->samples, m_max_weight);
            entry.previous = merged;
        } else {
            entry.previous = result;
        }
    }
    entry.samples.clear();
    entry.next = 0;
    entry.run = 0;
}

void DeviceEstimates::record(const DeviceName& device,
                             std::chrono::microseconds latency,
                             Time now,
                             std::optional<float> utilization) {
    if (device != m_last_device) {
        if (const auto left = m_entries.find(m_last_device); left != m_entries.end()) {
            close_stay(left->second);
        }
        m_last_device = device;
        close_stay(m_entries[device]);
        return;
    }
    auto& entry = m_entries[device];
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

std::optional<DeviceEstimate> DeviceEstimates::current(const Entry& entry) const {
    if (entry.samples.size() < m_min_samples) {
        return std::nullopt;
    }
    auto sorted = entry.samples;
    const auto middle = sorted.begin() + sorted.size() / 2;
    std::nth_element(sorted.begin(), middle, sorted.end());
    DeviceEstimate result;
    result.latency = std::chrono::microseconds(*middle);
    result.updated = entry.updated;
    result.samples = entry.run;
    result.utilization = entry.utilization;
    return result;
}

std::optional<DeviceEstimate> DeviceEstimates::estimate(const Entry& entry) const {
    if (entry.invalid) {
        return std::nullopt;
    }
    if (auto result = current(entry)) {
        return result;
    }
    return entry.previous;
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
        if (const auto known = estimate(it->second)) {
            it->second.stale = known->latency;
        }
        it->second.invalid = true;
        it->second.previous.reset();
    }
}

std::optional<std::chrono::microseconds> DeviceEstimates::stale(const DeviceName& device) const {
    const auto it = m_entries.find(device);
    return it == m_entries.end() || !it->second.invalid ? std::nullopt : it->second.stale;
}

size_t DeviceEstimates::run_length(const DeviceName& device) const {
    const auto it = m_entries.find(device);
    return it == m_entries.end() || device != m_last_device ? 0 : it->second.run;
}

bool DeviceEstimates::settled(const DeviceName& device, const SettleConfig& config) const {
    const auto it = m_entries.find(device);
    if (it == m_entries.end() || device != m_last_device || config.samples == 0 ||
        it->second.samples.size() < config.samples) {
        return false;
    }
    const auto& entry = it->second;
    long long low = newest(entry.samples, entry.next, 0);
    long long high = low;
    for (size_t i = 1; i < config.samples; i++) {
        const auto sample = newest(entry.samples, entry.next, i);
        low = std::min(low, sample);
        high = std::max(high, sample);
    }
    const auto latest_sample = static_cast<double>(newest(entry.samples, entry.next, 0));
    const auto oldest_sample = static_cast<double>(newest(entry.samples, entry.next, config.samples - 1));
    return static_cast<double>(high - low) <= config.spread * static_cast<double>(low) &&
           latest_sample >= (1.0 - config.trend) * oldest_sample;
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
                      " %.2f ms/%u %.1f s ago",
                      static_cast<double>(value->latency.count()) / 1000.0,
                      static_cast<unsigned>(value->samples),
                      std::chrono::duration<double>(now - value->updated).count());
        out += text;
    }
    return out;
}

}  // namespace auto_plugin
}  // namespace ov
