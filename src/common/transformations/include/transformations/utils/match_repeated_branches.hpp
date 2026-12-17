// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <set>

#include "openvino/pass/pattern/matcher.hpp"

namespace ov::pass::pattern {

/**
 * @brief Match a branch pattern independently at candidate outputs that share an anchor.
 *
 * The anchor pattern must be a required Label in the branch pattern. It is bound to the same graph output
 * in every match; all other captures are independent. Matching candidates are returned once in input order.
 * The caller selects the candidate roots and decides how many matches are needed to rewrite the group.
 */
inline PatternValueMaps match_repeated_branches(Output<Node> branch_pattern,
                                                const std::shared_ptr<Node>& anchor_pattern,
                                                const Output<Node>& anchor,
                                                const OutputVector& candidates) {
    Matcher matcher(branch_pattern, "match_repeated_branches");
    const PatternValueMap bindings{{anchor_pattern, anchor}};
    std::set<Output<Node>> visited;
    PatternValueMaps matches;
    for (const auto& candidate : candidates) {
        if (visited.insert(candidate).second && matcher.match(candidate, bindings)) {
            matches.push_back(matcher.get_pattern_value_map());
        }
    }
    return matches;
}

}  // namespace ov::pass::pattern
