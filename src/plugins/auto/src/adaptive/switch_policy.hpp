// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <vector>

#include "../common.hpp"
#include "observation.hpp"

namespace ov {
namespace auto_plugin {

/**
 * @brief Whether a candidate may be used now: it did not fail recently and its utilization is under its threshold.
 * The reading of the home device includes the load of this model, so it is left out unless the device runs slower.
 */
struct CandidateState {
    DeviceName name;
    bool available = true;
    std::optional<float> utilization;
    std::optional<unsigned> threshold;
    // the reading of the home device was left out: it is the load of this model
    bool own_reading_dropped = false;
    bool over_threshold() const {
        return threshold && utilization && *utilization >= static_cast<float>(*threshold);
    }
    bool allowed() const {
        return available && !over_threshold();
    }
};

struct CandidateConstraints {
    // in the priority order of the user
    std::vector<CandidateState> candidates;
    // the readings after the own load of the home device was left out
    Utilizations readings;
    const CandidateState* find(const DeviceName& device) const;
    // "NPU 12.0/80, GPU.0 95.0/80 over, CPU unavailable"
    std::string describe() const;
};

/**
 * @param candidates the candidates in priority order, available_candidates the ones that did not fail recently
 * @param home_is_slow the home device is confirmed to run slower than at its best, so its reading is kept
 */
CandidateConstraints evaluate_constraints(const std::vector<DeviceName>& candidates,
                                          const std::vector<DeviceName>& available_candidates,
                                          Utilizations readings,
                                          const std::unordered_map<std::string, unsigned>& thresholds,
                                          const DeviceName& home,
                                          bool home_is_slow);

struct SwitchConfig {
    // a device left because of a constraint is not chosen again for this long, unless the home device has to be left
    std::chrono::milliseconds cooldown{3000};
    // another device is faster when its latency times this is at most the one of the home device
    double margin = 1.25;
    // probes in a row that found another device faster before the selection moves to it
    size_t confirmations = 2;
    // a settled probe that finds another device this much faster is enough on its own
    double strong_margin = 1.5;
};

struct SwitchCandidate {
    DeviceName name;
    // it did not fail recently
    bool available = true;
    // available and under its utilization threshold; a device over it is only a target with a fresh estimate
    bool allowed = true;
    // the model is compiled for it, so it can serve without waiting
    bool ready = true;
    bool cooling_down = false;
    // empty unless fresh
    std::optional<std::chrono::microseconds> estimate;
    // the last latency measured before the estimate was invalidated
    std::optional<std::chrono::microseconds> stale_estimate;
    // probes in a row that found it faster than the home device
    size_t faster_streak = 0;
};

struct SwitchInput {
    DeviceName current;
    // what Plugin::select_device() proposes: the allowed device of the highest priority, or the low power device
    DeviceName proposed;
    // the low power device is proposed because the system is in low power mode: it is followed
    bool proposed_forced = false;
    // the current device can still be selected: it is a candidate and did not fail
    bool current_available = true;
    // the current device is at or over its threshold, once its own load is left out
    bool current_over_threshold = false;
    std::optional<std::chrono::microseconds> current_estimate;
    // every candidate but the current device, in priority order
    std::vector<SwitchCandidate> others;
    // the order of the others is the preference of the user: a device after the current one is only chosen for a
    // constraint, never for being faster
    bool honor_priorities = false;
    // how many of the others come before the current device in the priority order
    size_t current_rank = 0;
};

enum class SwitchReason {
    Unchanged,
    FirstSelection,
    NoFasterDevice,
    NothingElseAllowed,
    LowPower,
    Unavailable,
    OverThreshold,
    OverThresholdStillFaster,
    Faster,
    PreferredAsFast,
    PreferredAvailable,
};

const char* to_string(SwitchReason reason);

struct SwitchDecision {
    bool stay = false;
    DeviceName target;
    SwitchReason reason = SwitchReason::Unchanged;
    // the home device is left because of a constraint, so it cools down
    bool constrained() const {
        return !stay && (reason == SwitchReason::Unavailable || reason == SwitchReason::OverThreshold);
    }
};

/**
 * @brief Keeps the home device unless it has to be left, or another allowed device is clearly faster, or a device the
 * user prefers is about as fast. Leaving because of a constraint goes to the fastest allowed device.
 */
class SwitchPolicy {
public:
    explicit SwitchPolicy(SwitchConfig config = {}) : m_config(config) {}
    SwitchDecision decide(const SwitchInput& input) const;
    const SwitchConfig& config() const {
        return m_config;
    }

private:
    SwitchConfig m_config;
};

}  // namespace auto_plugin
}  // namespace ov
