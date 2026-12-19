// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common.hpp"

namespace ov {
namespace auto_plugin {

class Plugin;

// Gate for the background inference selection mode: an inference is deferred until the platform offers an idle
// window, which is the case when the platform is not in low power mode (EPO gear >= 4) and at least one of the
// candidate devices reports an utilization below its configured threshold. Devices without a threshold entry are
// never gated, the same rule the utilization filter of the regular selection applies.
//
// A dedicated thread samples the telemetry (Plugin::get_device_utilizations / Plugin::get_low_power_mode) at a
// fixed interval, but only while a wait is in progress. A platform change notification of the telemetry client
// makes it sample at once, so that a window opening between two samples is picked up without waiting for the
// next poll. When the timeout expires the wait fails with an ov::Exception; an inference which has already been
// dispatched is never cancelled, the timeout only bounds the wait for the idle window.
class BackgroundGate {
public:
    struct Config {
        // device name (exact, or base name like "GPU") -> utilization threshold in percent
        std::unordered_map<std::string, unsigned> thresholds;
        // interval between two telemetry samples of the polling thread
        std::chrono::milliseconds poll_interval{100};
        // how long an inference may wait for an idle window; 0 waits until the condition is met.
        unsigned timeout_ms = 0;
    };

    BackgroundGate(Plugin& plugin, Config config);
    ~BackgroundGate();

    BackgroundGate(const BackgroundGate&) = delete;
    BackgroundGate& operator=(const BackgroundGate&) = delete;

    // Blocks until the platform offers an idle window for the device the inference is going to run on:
    // the pinned device when the request is pinned by a remote tensor, otherwise any candidate.
    // @param deadline_override bounds this particular wait instead of the configured timeout. The schedule
    //        spreads the timeout budget of a request across the retries of a selection which keeps missing the
    //        window; the timeout message always reports the configured timeout, the total a request may wait.
    // @throws ov::Exception if the idle window does not open before the deadline, or the gate was
    //         aborted by the teardown of the schedule.
    void wait_for_idle(const std::vector<DeviceInformation>& candidates,
                       const DeviceName& pinned_device,
                       std::optional<std::chrono::steady_clock::time_point> deadline_override = {});

    // Asks the poller for an immediate sample while a wait is in progress; the waiters re-evaluate the
    // condition once it is published.
    void notify_platform_changed();

    // Ends every wait with an exception, without joining the polling thread (callers holding other locks must
    // not block on the join). The destructor joins.
    void abort();

private:
    struct Sample {
        std::unordered_map<std::string, float> utilizations;
        std::optional<bool> low_power_mode;
        // when the telemetry query started: the values are at least as recent as this instant
        std::chrono::steady_clock::time_point taken_at{};
    };

    void poll_loop();
    // Adds a device to the poller watch list, once per name. The list is cumulative for the lifetime of the
    // gate: waiters pinned to different devices must all keep being sampled. @mutex must be held.
    void track_locked(const DeviceName& device_name);
    Sample take_sample(const std::vector<DeviceInformation>& devices) const;
    void publish_sample(Sample sample);
    // @param gating_devices the devices the wait is about; empty means nothing is gated
    bool is_idle_locked(const Sample& sample, const std::vector<std::string>& gating_devices) const;
    // exact device name first, then the base device name, mirroring the utilization threshold filter
    std::optional<unsigned> find_threshold(const std::string& device_name) const;
    static std::string describe_locked(const Sample& sample);

    Plugin& m_plugin;
    const Config m_config;
    std::mutex m_mutex;
    std::condition_variable m_cv;
    // guarded by m_mutex: the most recent telemetry sample, refreshed by the polling thread and by the cold path
    Sample m_latest;
    bool m_has_sample = false;
    bool m_stopped = false;
    // guarded by m_mutex: the wait_for_idle() calls in progress, the poller sleeps while there is none
    unsigned m_waiters = 0;
    // guarded by m_mutex: set by a platform change notification, consumed by the poller
    bool m_sample_requested = false;
    // guarded by m_mutex: the devices the polling thread samples, grown by every wait_for_idle() and
    // read by the polling thread; cumulative because concurrent waiters may pin different devices
    std::vector<DeviceInformation> m_tracked;
    std::set<std::string> m_tracked_names;
    std::thread m_poll_thread;
    uint64_t m_observer_id = 0;
};

}  // namespace auto_plugin
}  // namespace ov
