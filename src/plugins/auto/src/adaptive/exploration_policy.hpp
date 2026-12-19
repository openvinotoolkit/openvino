// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "../common.hpp"
#include "device_estimates.hpp"

namespace ov {
namespace auto_plugin {

struct ExplorationConfig {
    // real requests routed to the probed device in a row, the first one is cold and not used; a probe goes on
    // until the device has settled, within these bounds
    size_t probe_min_requests = 4;
    size_t probe_max_requests = 16;
    std::chrono::milliseconds probe_min_duration{200};
    SettleConfig settle;
    // warm samples the home device serves before any probe
    size_t stable_samples = 16;
    std::chrono::milliseconds min_interval{2000};
    std::chrono::milliseconds max_interval{30000};
    // share of the time probes may take, one probe ahead of it is allowed; the first round of an evaluation does not
    // keep to it for a device that has no estimate
    double budget = 0.02;
};

struct ProbeCandidate {
    DeviceName name;
    // never measured, or the estimate was invalidated
    bool unknown = false;
    Time updated{};
};

struct ExplorationInput {
    Time now{};
    size_t home_run = 0;
    size_t inferences = 0;
    // the devices that may be probed: allowed, compiled, not the home device; in priority order
    std::vector<ProbeCandidate> candidates;
    // devices of the evaluation that are still being compiled, to be probed once ready
    size_t waiting = 0;
};

struct ProbeChoice {
    DeviceName device;
    const char* reason = "";
};

/**
 * @brief Decides when a few real requests go to another device, so that its estimate stays fresh: right away for a
 * device that has no estimate, on an event, and otherwise at an interval that doubles while the probes do not change
 * the conclusion.
 */
class ExplorationPolicy {
public:
    explicit ExplorationPolicy(ExplorationConfig config = {}) : m_config(config) {}
    std::optional<ProbeChoice> next(const ExplorationInput& input);
    void on_probe_request() {
        m_probe_requests++;
    }
    // the probe changed what the selection knows (a device is faster, or no longer): look again soon
    void on_probe_done(bool changed, Time now, std::chrono::microseconds took = {});
    // the home device is in trouble: probe every other device once, in priority order, waiting for the ones being
    // compiled; `forced` lets the round run over the budget
    void start_round(Time now, const char* reason, bool forced);
    bool in_round() const {
        return m_round;
    }
    // the home device changed: the others are looked at again soon
    void restart(Time now) {
        on_probe_done(true, now);
    }
    // something happened that may make another device faster
    void request(Time now, const char* reason);
    std::chrono::milliseconds interval() const {
        return m_interval;
    }
    size_t probes() const {
        return m_probes;
    }
    size_t probe_requests() const {
        return m_probe_requests;
    }
    const ExplorationConfig& config() const {
        return m_config;
    }

private:
    bool within_budget(Time now) const;
    ExplorationConfig m_config;
    Time m_start{};
    std::chrono::microseconds m_probe_time{};
    bool m_round = false;
    bool m_round_forced = false;
    const char* m_round_reason = "";
    std::set<DeviceName> m_round_probed;
    std::chrono::milliseconds m_interval = m_config.min_interval;
    Time m_due{};
    const char* m_due_reason = "periodic";
    size_t m_probes = 0;
    size_t m_probe_requests = 0;
};

}  // namespace auto_plugin
}  // namespace ov
