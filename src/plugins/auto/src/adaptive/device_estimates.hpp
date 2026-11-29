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
    // median of the last warm samples
    std::chrono::microseconds latency{};
    Time updated{};
    size_t samples = 0;
    // the utilization read when the estimate was last updated, to notice a change of the load
    std::optional<float> utilization;
};

/**
 * @brief How fast every device runs this model, from the inferences it served: as the home device or for a probe.
 *
 * The first sample after the requests move onto a device is cold and left out, and it starts the estimate of the
 * device over, so that an estimate only holds samples of one stay on the device.
 * Not thread safe, the dynamic dispatch thread is its only user.
 */
class DeviceEstimates {
public:
    explicit DeviceEstimates(size_t window = 5, size_t min_samples = 3);
    void record(const DeviceName& device,
                std::chrono::microseconds latency,
                Time now,
                std::optional<float> utilization);
    // empty if the device has too few samples, the estimate is older than validity or it was invalidated
    std::optional<DeviceEstimate> fresh(const DeviceName& device, Time now, std::chrono::milliseconds validity) const;
    // the estimate unless it was invalidated, whatever its age
    std::optional<DeviceEstimate> latest(const DeviceName& device) const;
    void invalidate(const DeviceName& device);
    // warm samples of the device since the requests moved onto it
    size_t run_length(const DeviceName& device) const;
    // "GPU.0 3.10 ms/5 0.4 s ago, NPU -"
    std::string describe(const std::vector<DeviceName>& devices, Time now) const;

private:
    struct Entry {
        std::vector<long long> samples;
        size_t next = 0;
        size_t run = 0;
        Time updated{};
        std::optional<float> utilization;
        bool invalid = false;
    };
    std::optional<DeviceEstimate> estimate(const Entry& entry) const;
    const size_t m_window;
    const size_t m_min_samples;
    std::map<DeviceName, Entry> m_entries;
    DeviceName m_last_device;
};

}  // namespace auto_plugin
}  // namespace ov
