// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "background_gate.hpp"

#include <list>
#include <utility>

#include "openvino/runtime/device_id_parser.hpp"
#include "plugin.hpp"
#include "utils/log_util.hpp"

namespace ov {
namespace auto_plugin {

namespace {
// the LOG_*_TAG macros resolve the tag through get_log_tag()
std::string get_log_tag() {
    return "AUTO";
}

constexpr unsigned k_max_described_devices = 16;
constexpr const char* k_aborted_message =
    "The AUTO compiled model is being destroyed, the waiting background inference request is cancelled";

std::list<DeviceInformation> to_device_list(const std::vector<DeviceInformation>& devices) {
    std::list<DeviceInformation> device_list;
    for (const auto& device : devices) {
        DeviceInformation entry;
        entry.device_name = device.device_name;
        device_list.push_back(entry);
    }
    return device_list;
}
}  // namespace

BackgroundGate::BackgroundGate(Plugin& plugin, Config config) : m_plugin(plugin), m_config(std::move(config)) {
    m_poll_thread = std::thread(&BackgroundGate::poll_loop, this);
    // Platform events (EPO gear changes, AI selector updates) open or close idle windows between two polls;
    // without a telemetry backend nothing is notified and only the polling still moves the condition.
    m_observer_id = m_plugin.subscribe_telemetry_changes([this]() {
        notify_platform_changed();
    });
    LOG_INFO_TAG("[background] inference gate started, poll interval:%ld ms, timeout:%u ms",
                 static_cast<long>(m_config.poll_interval.count()),
                 m_config.timeout_ms);
}

BackgroundGate::~BackgroundGate() {
    if (m_observer_id != 0) {
        m_plugin.unsubscribe_telemetry_changes(m_observer_id);
        m_observer_id = 0;
    }
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stopped = true;
    }
    m_cv.notify_all();
    if (m_poll_thread.joinable()) {
        m_poll_thread.join();
    }
}

std::optional<unsigned> BackgroundGate::find_threshold(const std::string& device_name) const {
    if (m_config.thresholds.empty()) {
        return std::nullopt;
    }
    const auto exact_it = m_config.thresholds.find(device_name);
    if (exact_it != m_config.thresholds.end()) {
        return exact_it->second;
    }
    const auto base_name = ov::DeviceIDParser(device_name).get_device_name();
    const auto base_it = m_config.thresholds.find(base_name);
    if (base_it != m_config.thresholds.end()) {
        return base_it->second;
    }
    return std::nullopt;
}

bool BackgroundGate::is_idle_locked(const Sample& sample, const std::vector<std::string>& gating_devices) const {
    // a low power platform must not be given background work; an unknown mode follows the existing AUTO policy
    // of treating the platform as not being in low power mode
    if (sample.low_power_mode.value_or(false)) {
        return false;
    }
    if (gating_devices.empty()) {
        // no candidate carries a threshold: nothing is gated
        return true;
    }
    for (const auto& device_name : gating_devices) {
        const auto threshold = find_threshold(device_name);
        if (!threshold.has_value()) {
            // devices without a threshold are never gated, as in the utilization filter of the regular selection
            return true;
        }
        const auto utilization_it = sample.utilizations.find(device_name);
        if (utilization_it == sample.utilizations.end()) {
            // an unknown utilization keeps the device runnable, as in the utilization filter
            return true;
        }
        if (utilization_it->second < static_cast<float>(*threshold)) {
            return true;
        }
    }
    return false;
}

std::string BackgroundGate::describe_locked(const Sample& sample) {
    std::string state;
    size_t described = 0;
    for (const auto& [device_name, utilization] : sample.utilizations) {
        if (described++ == k_max_described_devices) {
            state += ", ...";
            break;
        }
        if (!state.empty()) {
            state += ", ";
        }
        state += device_name + "=" + std::to_string(utilization) + "%";
    }
    if (sample.low_power_mode.has_value()) {
        if (!state.empty()) {
            state += ", ";
        }
        state += *sample.low_power_mode ? "low power mode" : "normal power mode";
    }
    return state;
}

BackgroundGate::Sample BackgroundGate::take_sample(const std::vector<DeviceInformation>& devices) const {
    Sample sample;
    if (!devices.empty()) {
        sample.utilizations = m_plugin.get_device_utilizations(to_device_list(devices));
    }
    sample.low_power_mode = m_plugin.get_low_power_mode();
    return sample;
}

void BackgroundGate::track_locked(const DeviceName& device_name) {
    if (m_tracked_names.insert(device_name).second) {
        DeviceInformation entry;
        entry.device_name = device_name;
        m_tracked.push_back(entry);
    }
}

void BackgroundGate::publish_sample(Sample sample) {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_latest = std::move(sample);
        m_has_sample = true;
    }
    m_cv.notify_all();
}

void BackgroundGate::poll_loop() {
    while (true) {
        std::vector<DeviceInformation> tracked;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (m_stopped) {
                return;
            }
            tracked = m_tracked;
        }
        if (!tracked.empty()) {
            publish_sample(take_sample(tracked));
        }
        std::unique_lock<std::mutex> lock(m_mutex);
        if (m_stopped) {
            return;
        }
        m_cv.wait_for(lock, m_config.poll_interval, [this] {
            return m_stopped;
        });
    }
}

void BackgroundGate::wait_for_idle(const std::vector<DeviceInformation>& candidates,
                                   const DeviceName& pinned_device,
                                   std::optional<std::chrono::steady_clock::time_point> deadline_override) {
    const auto deadline = deadline_override.value_or(m_config.timeout_ms == 0
                                                         ? std::chrono::steady_clock::time_point::max()
                                                         : std::chrono::steady_clock::now() +
                                                               std::chrono::milliseconds(m_config.timeout_ms));
    const bool has_deadline = deadline != std::chrono::steady_clock::time_point::max();
    std::vector<std::string> gating_devices;
    if (!pinned_device.empty()) {
        gating_devices.push_back(pinned_device);
    } else {
        for (const auto& device : candidates) {
            gating_devices.push_back(device.device_name);
        }
    }
    std::unique_lock<std::mutex> lock(m_mutex);
    for (const auto& device : candidates) {
        track_locked(device.device_name);
    }
    if (!pinned_device.empty()) {
        track_locked(pinned_device);
    }
    if (m_stopped) {
        OPENVINO_THROW("[AUTO] ", k_aborted_message);
    }
    if (gating_devices.empty()) {
        // nothing to wait for: the inferences of this model are never gated
        return;
    }
    const std::vector<DeviceInformation> sample_devices = m_tracked;
    // every wait re-observes the platform on entry: a cold schedule must not pay a full poll interval when the
    // platform is already idle, and the retry of a background request whose selection just missed the window
    // must not be released by the stale sample of the attempt which closed it
    lock.unlock();
    auto sample = take_sample(sample_devices);
    lock.lock();
    if (m_stopped) {
        OPENVINO_THROW("[AUTO] ", k_aborted_message);
    }
    m_latest = std::move(sample);
    m_has_sample = true;
    while (true) {
        if (is_idle_locked(m_latest, gating_devices)) {
            LOG_DEBUG_TAG("[background] idle window open, %s", describe_locked(m_latest).c_str());
            return;
        }
        if (!has_deadline) {
            m_cv.wait(lock);
        } else if (m_cv.wait_until(lock, deadline) != std::cv_status::timeout) {
            // woken by the poller or a platform event: re-evaluate
            continue;
        } else {
            // one last fresh look before failing, the condition may have opened while this thread was delayed
            lock.unlock();
            auto final_sample = take_sample(sample_devices);
            lock.lock();
            if (m_stopped) {
                OPENVINO_THROW("[AUTO] ", k_aborted_message);
            }
            m_latest = std::move(final_sample);
            m_has_sample = true;
            if (is_idle_locked(m_latest, gating_devices)) {
                LOG_DEBUG_TAG("[background] idle window opened at the deadline, %s", describe_locked(m_latest).c_str());
                return;
            }
            std::string thresholds;
            for (const auto& device_name : gating_devices) {
                const auto threshold = find_threshold(device_name);
                if (!threshold.has_value()) {
                    continue;
                }
                if (!thresholds.empty()) {
                    thresholds += ", ";
                }
                thresholds += device_name + "<" + std::to_string(*threshold) + "%";
            }
            OPENVINO_THROW("[AUTO] Background inference timed out after ",
                           std::to_string(m_config.timeout_ms),
                           " ms waiting for an idle window (thresholds: ",
                           thresholds,
                           ", platform state: ",
                           describe_locked(m_latest),
                           "). The request was not started on any device.");
        }
        if (m_stopped) {
            OPENVINO_THROW("[AUTO] ", k_aborted_message);
        }
    }
}

void BackgroundGate::notify_platform_changed() {
    m_cv.notify_all();
}

void BackgroundGate::abort() {
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stopped = true;
    }
    m_cv.notify_all();
}

}  // namespace auto_plugin
}  // namespace ov
