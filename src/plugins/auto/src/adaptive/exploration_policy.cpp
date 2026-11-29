// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "exploration_policy.hpp"

#include <algorithm>

namespace ov {
namespace auto_plugin {

bool ExplorationPolicy::within_budget(size_t inferences) const {
    return static_cast<double>(m_probe_requests) <= m_config.budget * static_cast<double>(inferences);
}

std::optional<ProbeChoice> ExplorationPolicy::next(const ExplorationInput& input) {
    if (input.candidates.empty() || input.home_run < m_config.stable_samples || !within_budget(input.inferences)) {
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

void ExplorationPolicy::on_probe_done(bool changed, Time now) {
    m_interval = changed ? m_config.min_interval : std::min(m_config.max_interval, m_interval * 2);
    m_due = now + m_interval;
}

void ExplorationPolicy::request(Time now, const char* reason) {
    m_interval = m_config.min_interval;
    m_due = now;
    m_due_reason = reason;
}

}  // namespace auto_plugin
}  // namespace ov
