// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

#include "../common.hpp"

namespace ov {
namespace auto_plugin {

struct InstanceLatency {
    // low percentile of the recent window, what the instance does when nothing disturbs it
    std::chrono::microseconds baseline{};
    std::chrono::microseconds recent{};
    // mean of the last few samples, steadier than recent
    std::chrono::microseconds recent_mean{};
    // the best mean of the last few samples seen so far, what the instance does when nothing disturbs it; unlike the
    // baseline it does not follow the instance into a long disturbance. Zero until there are enough samples
    std::chrono::microseconds floor{};
    // samples in the window
    size_t samples = 0;
    // every sample since the compiled model was created
    size_t total = 0;
};

// The instance runs clearly slower than it did at its best: something else is using the device.
inline bool is_slow(const InstanceLatency& latency, double factor = 1.3, size_t min_samples = 16) {
    return latency.floor.count() > 0 && latency.samples >= min_samples &&
           static_cast<double>(latency.recent_mean.count()) > factor * static_cast<double>(latency.floor.count());
}

// is_slow() that held for a while, so that a short disturbance, e.g. the first inference back on the device, is not
// taken for the load of another application
class SlowConfirmation {
public:
    explicit SlowConfirmation(std::chrono::milliseconds hold = std::chrono::milliseconds(250)) : m_hold(hold) {}
    bool update(bool slow, Time now) {
        if (!slow) {
            m_since.reset();
            return false;
        }
        if (!m_since) {
            m_since = now;
        }
        return now - *m_since >= m_hold;
    }
    void reset() {
        m_since.reset();
    }

private:
    std::chrono::milliseconds m_hold;
    std::optional<Time> m_since;
};

struct InstanceStatsSnapshot {
    std::map<ModelInstanceKey, InstanceLatency> instances;
    ModelInstanceKey active;
};

/**
 * @brief Inference latency of every instance of one compiled model, over a sliding window.
 *
 * Written by the device completion callback, read by the dispatch thread and the destructor. One lock: it is only
 * written by the dynamic device selection, which runs one inference at a time.
 */
class InstanceStats {
public:
    explicit InstanceStats(size_t window = 64);
    void record_inference(const ModelInstanceKey& instance, std::chrono::microseconds elapsed);
    void set_active(const ModelInstanceKey& instance);
    std::optional<std::chrono::microseconds> last_inference(const ModelInstanceKey& instance) const;
    std::optional<InstanceLatency> latency(const ModelInstanceKey& instance) const;
    InstanceStatsSnapshot snapshot() const;

private:
    struct Window {
        std::vector<long long> samples;
        size_t next = 0;
        size_t total = 0;
        // best mean of the last few samples, once the window holds enough of them
        long long floor = 0;
    };
    static InstanceLatency describe(const Window& window);
    const size_t m_window;
    mutable std::mutex m_mutex;
    std::map<ModelInstanceKey, Window> m_windows;
    ModelInstanceKey m_active;
};

}  // namespace auto_plugin
}  // namespace ov
