// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "exploration_policy.hpp"

#include <algorithm>

namespace ov {
namespace auto_plugin {

bool ExplorationPolicy::within_budget(Time now) const {
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(now - m_start);
    return static_cast<double>(m_probe_time.count()) <= m_config.budget * static_cast<double>(elapsed.count());
}

std::optional<ProbeChoice> ExplorationPolicy::next(const ExplorationInput& input) {
    if (m_start == Time{}) {
        m_start = input.now;
    }
    if (m_round) {
        if (input.home_run < m_config.stable_samples) {
            return std::nullopt;
        }
        // the first round of an evaluation measures a device that has no estimate whatever the budget; the others,
        // and the later rounds, keep to it
        const bool over_budget = !within_budget(input.now);
        const auto next = std::find_if(input.candidates.begin(), input.candidates.end(), [&](const ProbeCandidate& c) {
            return m_round_probed.count(c.name) == 0 && (!over_budget || (m_round_forced && c.unknown));
        });
        if (next != input.candidates.end()) {
            m_round_probed.insert(next->name);
            m_probes++;
            m_due = input.now + m_interval;
            return ProbeChoice{next->name, m_round_reason};
        }
        if (input.waiting > 0) {
            return std::nullopt;
        }
        m_round = false;
    }
    if (input.candidates.empty() || input.home_run < m_config.stable_samples || !within_budget(input.now)) {
        return std::nullopt;
    }
    std::optional<ProbeChoice> choice;
    const auto unknown = std::find_if(input.candidates.begin(), input.candidates.end(), [](const ProbeCandidate& c) {
        return c.unknown;
    });
    if (unknown != input.candidates.end()) {
        choice = ProbeChoice{unknown->name, "no estimate"};
    } else if (m_due == Time{} || input.now >= m_due) {
        // the first time, m_due is not set yet: every candidate is known, so it is due after one interval
        if (m_due == Time{}) {
            m_due = input.now + m_interval;
            return std::nullopt;
        }
        const auto oldest = std::min_element(input.candidates.begin(),
                                             input.candidates.end(),
                                             [](const ProbeCandidate& a, const ProbeCandidate& b) {
                                                 return a.updated < b.updated;
                                             });
        choice = ProbeChoice{oldest->name, m_due_reason};
    }
    if (choice) {
        m_probes++;
        // pushed back so that the probe that is now running is not chosen again before it is done
        m_due = input.now + m_interval;
        m_due_reason = "periodic";
    }
    return choice;
}

void ExplorationPolicy::on_probe_done(bool changed, Time now, std::chrono::microseconds took) {
    m_probe_time += took;
    m_interval = changed ? m_config.min_interval : std::min(m_config.max_interval, m_interval * 2);
    m_due = now + m_interval;
}

void ExplorationPolicy::start_round(Time now, const char* reason, bool forced) {
    m_round = true;
    m_round_forced = forced;
    m_round_reason = reason;
    m_round_probed.clear();
    request(now, reason);
}

void ExplorationPolicy::request(Time now, const char* reason) {
    m_interval = m_config.min_interval;
    m_due = now;
    m_due_reason = reason;
}

}  // namespace auto_plugin
}  // namespace ov
