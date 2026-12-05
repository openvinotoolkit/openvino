// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "../common.hpp"

namespace ov {
namespace auto_plugin {

struct DeviceEstimate {
    std::chrono::microseconds latency{};
    Time updated{};
    // samples behind the estimate, a merged estimate counts those of every stay it merged
    size_t samples = 0;
    // the utilization read when the estimate was last updated, to notice a change of the load
    std::optional<float> utilization;
};

struct SettleConfig {
    size_t samples = 3;
    // the last samples differ by at most this share
    double spread = 0.10;
    // the newest of them is not lower than the oldest by more than this share: the device is not speeding up anymore
    double trend = 0.05;
};

/**
 * @brief How fast every device runs this model, from the inferences it served: as the home device or for a probe.
 *
 * The samples are kept per stay on a device, the first one of a stay is cold and left out. When the requests leave a
 * device, the result of the stay is merged with the previous one if both agree, and replaces it otherwise, so that the
 * estimate gets more precise while the load stays the same and follows a change of the load at once.
 * Not thread safe, the dynamic dispatch thread is its only user.
 */
class DeviceEstimates {
public:
    explicit DeviceEstimates(size_t window = 5,
                             size_t min_samples = 3,
                             double agreement = 0.15,
                             size_t max_weight = 16);
    void record(const DeviceName& device,
                std::chrono::microseconds latency,
                Time now,
                std::optional<float> utilization);
    // the current stay once it has enough samples, else the previous result; empty when older than validity
    std::optional<DeviceEstimate> fresh(const DeviceName& device, Time now, std::chrono::milliseconds validity) const;
    // the estimate unless it was invalidated, whatever its age
    std::optional<DeviceEstimate> latest(const DeviceName& device) const;
    // the load changed: the device has to be measured again
    void invalidate(const DeviceName& device);
    // the latency the estimate had when it was invalidated, until the device is measured again
    std::optional<std::chrono::microseconds> stale(const DeviceName& device) const;
    // warm samples of the device since the requests moved onto it
    size_t run_length(const DeviceName& device) const;
    // the last samples of the current stay agree and no longer drop
    bool settled(const DeviceName& device, const SettleConfig& config = {}) const;
    // "GPU.0 3.10 ms/5 0.4 s ago, NPU -"
    std::string describe(const std::vector<DeviceName>& devices, Time now) const;

private:
    struct Entry {
        std::vector<long long> samples;
        size_t next = 0;
        size_t run = 0;
        Time updated{};
        std::optional<float> utilization;
        std::optional<DeviceEstimate> previous;
        bool invalid = false;
        std::optional<std::chrono::microseconds> stale;
    };
    std::optional<DeviceEstimate> current(const Entry& entry) const;
    std::optional<DeviceEstimate> estimate(const Entry& entry) const;
    void close_stay(Entry& entry);
    const size_t m_window;
    const size_t m_min_samples;
    const double m_agreement;
    const size_t m_max_weight;
    std::map<DeviceName, Entry> m_entries;
    DeviceName m_last_device;
};

}  // namespace auto_plugin
}  // namespace ov
