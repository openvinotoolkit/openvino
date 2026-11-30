// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "switch_policy.hpp"

#include <algorithm>
#include <cstdio>

#include "headroom.hpp"

namespace ov {
namespace auto_plugin {

const CandidateState* CandidateConstraints::find(const DeviceName& device) const {
    const auto it = std::find_if(candidates.begin(), candidates.end(), [&](const CandidateState& c) {
        return c.name == device;
    });
    return it == candidates.end() ? nullptr : &*it;
}

std::string CandidateConstraints::describe() const {
    std::string out;
    for (const auto& c : candidates) {
        if (!out.empty()) {
            out += ", ";
        }
        out += c.name;
        if (!c.available) {
            out += " unavailable";
            continue;
        }
        char text[48];
        if (c.own_reading_dropped) {
            out += " own load";
        } else if (c.utilization) {
            std::snprintf(text, sizeof(text), " %.1f", *c.utilization);
            out += text;
        } else {
            out += " n/a";
        }
        if (c.threshold) {
            out += "/" + std::to_string(*c.threshold);
        }
        if (c.over_threshold()) {
            out += " over";
        }
    }
    return out;
}

CandidateConstraints evaluate_constraints(const std::vector<DeviceName>& candidates,
                                          const std::vector<DeviceName>& available_candidates,
                                          Utilizations readings,
                                          const std::unordered_map<std::string, unsigned>& thresholds,
                                          const DeviceName& home,
                                          bool home_is_slow) {
    CandidateConstraints result;
    const bool dropped = !home.empty() && !home_is_slow && readings.erase(home) > 0;
    result.readings = std::move(readings);
    for (const auto& name : candidates) {
        CandidateState state;
        state.name = name;
        state.available =
            std::find(available_candidates.begin(), available_candidates.end(), name) != available_candidates.end();
        state.threshold = find_utilization_threshold(thresholds, name);
        if (const auto it = result.readings.find(name); it != result.readings.end()) {
            state.utilization = it->second;
        }
        state.own_reading_dropped = dropped && name == home;
        result.candidates.push_back(std::move(state));
    }
    return result;
}

const char* to_string(SwitchReason reason) {
    switch (reason) {
    case SwitchReason::Unchanged:
        return "unchanged";
    case SwitchReason::FirstSelection:
        return "first selection";
    case SwitchReason::NoFasterDevice:
        return "no device known to be faster";
    case SwitchReason::NothingElseAllowed:
        return "no other device is allowed";
    case SwitchReason::LowPower:
        return "low power device";
    case SwitchReason::Unavailable:
        return "current device is not available";
    case SwitchReason::OverThreshold:
        return "current device is over its threshold";
    case SwitchReason::OverThresholdStillFaster:
        return "current device is over its threshold but no device is known to be faster";
    case SwitchReason::Faster:
        return "another device is faster";
    case SwitchReason::PreferredAsFast:
        return "a preferred device is about as fast";
    case SwitchReason::PreferredAvailable:
        return "a preferred device is available again";
    }
    return "";
}

SwitchDecision SwitchPolicy::decide(const SwitchInput& input) const {
    if (input.current.empty()) {
        return {false, input.proposed, SwitchReason::FirstSelection};
    }
    // a device may be chosen without a measurement only while it is under its threshold; with a fresh estimate any
    // device that did not fail may be chosen. None is chosen before the model is ready on it, so that no request
    // waits for a compilation; only a home device that cannot serve any more is left for one that is not ready
    const auto blind_usable = [](const SwitchCandidate& c) {
        return c.allowed && c.ready && !c.cooling_down;
    };
    const auto measured_usable = [](const SwitchCandidate& c) {
        return c.available && c.ready && !c.cooling_down && c.estimate.has_value();
    };
    const SwitchCandidate* fastest = nullptr;
    for (const auto& c : input.others) {
        if (measured_usable(c) && (!fastest || *c.estimate < *fastest->estimate)) {
            fastest = &c;
        }
    }
    // a device that was measured clearly slower than the home device is not tried again for want of a fresh estimate
    const auto known_slower = [&](const SwitchCandidate& c) {
        return input.current_estimate && c.stale_estimate &&
               static_cast<double>(c.stale_estimate->count()) >
                   static_cast<double>(input.current_estimate->count()) * m_config.margin;
    };
    const auto leave_blindly = [&](SwitchReason reason) -> SwitchDecision {
        const bool skip_slower = reason == SwitchReason::OverThreshold;
        const auto usable = [&](const SwitchCandidate& c) {
            return blind_usable(c) && !(skip_slower && known_slower(c));
        };
        const auto proposed = std::find_if(input.others.begin(), input.others.end(), [&](const SwitchCandidate& c) {
            return c.name == input.proposed;
        });
        if (proposed != input.others.end() && usable(*proposed)) {
            return {false, proposed->name, reason};
        }
        const auto first = std::find_if(input.others.begin(), input.others.end(), usable);
        if (first != input.others.end()) {
            return {false, first->name, reason};
        }
        if (!input.current_available && input.proposed != input.current) {
            return {false, input.proposed, reason};
        }
        return {true, input.current, SwitchReason::NothingElseAllowed};
    };
    if (!input.current_available) {
        return fastest ? SwitchDecision{false, fastest->name, SwitchReason::Unavailable}
                       : leave_blindly(SwitchReason::Unavailable);
    }
    // the utilization over the threshold only says that the device is probably getting slower: what decides is the
    // measured latency, so the device is left only for one known to be faster, or for one to be measured
    bool over_threshold_stays = false;
    bool nothing_to_try = false;
    if (input.current_over_threshold) {
        if (!fastest) {
            const auto decision = leave_blindly(SwitchReason::OverThreshold);
            if (!decision.stay) {
                return decision;
            }
            nothing_to_try = true;
        } else if (!input.current_estimate || *fastest->estimate < *input.current_estimate) {
            return {false, fastest->name, SwitchReason::OverThreshold};
        } else {
            over_threshold_stays = true;
        }
    }
    if (input.proposed_forced && input.proposed != input.current) {
        return {false, input.proposed, SwitchReason::LowPower};
    }
    if (input.current_estimate) {
        const auto current = static_cast<double>(input.current_estimate->count());
        const SwitchCandidate* faster = nullptr;
        for (size_t i = 0; i < input.others.size(); i++) {
            const auto& c = input.others[i];
            // with the devices listed by the user, a device they ranked lower is never taken for being faster
            if (input.honor_priorities && i >= input.current_rank) {
                continue;
            }
            if (measured_usable(c) && c.faster_streak >= m_config.confirmations &&
                static_cast<double>(c.estimate->count()) * m_config.margin <= current &&
                (!faster || *c.estimate < *faster->estimate)) {
                faster = &c;
            }
        }
        if (faster) {
            return {false, faster->name, SwitchReason::Faster};
        }
        for (size_t i = 0; i < input.current_rank && i < input.others.size(); i++) {
            const auto& c = input.others[i];
            if (c.allowed && measured_usable(c) &&
                static_cast<double>(c.estimate->count()) < current * m_config.margin) {
                return {false, c.name, SwitchReason::PreferredAsFast};
            }
        }
    }
    if (input.honor_priorities) {
        // back to a device the user prefers once it may be used again, unless it is known to be slower
        for (size_t i = 0; i < input.current_rank && i < input.others.size(); i++) {
            const auto& c = input.others[i];
            if (c.allowed && c.ready && !c.cooling_down && !c.estimate) {
                return {false, c.name, SwitchReason::PreferredAvailable};
            }
        }
    }
    if (over_threshold_stays) {
        return {true, input.current, SwitchReason::OverThresholdStillFaster};
    }
    if (nothing_to_try) {
        return {true, input.current, SwitchReason::NothingElseAllowed};
    }
    return {true,
            input.current,
            input.proposed == input.current ? SwitchReason::Unchanged : SwitchReason::NoFasterDevice};
}

}  // namespace auto_plugin
}  // namespace ov
