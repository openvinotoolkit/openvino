// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/pass/pattern/matcher.hpp"

namespace ov::pass::pattern {

/// \brief Matches of one branch pattern that consume the same graph output.
struct RepeatedBranches {
    Output<Node> anchor;
    PatternValueMaps matches;
};

/**
 * @brief Find all matches of a branch pattern in a model and group them by the output bound to an anchor.
 *
 * The branch pattern is tried at every node of the model in topological order, like Matcher::match(node).
 * Each match must bind the anchor pattern, a required label of the branch pattern; matches are grouped by the exact
 * graph output (node and port) bound to it. All other captures are independent per match.
 * The anchor has to be distinguishable from the other inputs of its consumer: inputs of commutative ops are matched in
 * any order, so in Multiply(any_input(), any_input()) the anchor may bind to either input.
 *
 * Groups are returned in the order of their first match, matches inside a group in topological order. Groups with
 * a single match are returned too: the caller decides how many matches are needed and performs the rewrite.
 *
 *     data ──┬─ Multiply(W0) ── ReduceSum      branch pattern: ReduceSum(Multiply(data_m, w_m))
 *            ├─ Multiply(W1) ── ReduceSum      anchor pattern: data_m
 *            └─ Relu                           result: {data: [match_0, match_1]}
 */
inline std::vector<RepeatedBranches> match_repeated_branches(const std::shared_ptr<Model>& model,
                                                             Output<Node> branch_pattern,
                                                             const std::shared_ptr<Node>& anchor_pattern) {
    OPENVINO_ASSERT(model, "match_repeated_branches: model is null");
    Matcher matcher(branch_pattern, "match_repeated_branches");
    std::vector<RepeatedBranches> groups;
    std::map<Output<Node>, size_t> group_index;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_output_size() == 0 || !matcher.match(node->output(0))) {
            continue;
        }
        const auto& pattern_map = matcher.get_pattern_value_map();
        const auto anchor_it = pattern_map.find(anchor_pattern);
        OPENVINO_ASSERT(anchor_it != pattern_map.end(),
                        "match_repeated_branches: the anchor must be a required node of the branch pattern");
        const auto [it, inserted] = group_index.emplace(anchor_it->second, groups.size());
        if (inserted) {
            groups.push_back({anchor_it->second, {}});
        }
        groups[it->second].matches.push_back(pattern_map);
    }
    return groups;
}

}  // namespace ov::pass::pattern
