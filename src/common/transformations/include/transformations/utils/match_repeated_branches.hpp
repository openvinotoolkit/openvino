// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <map>
#include <optional>
#include <queue>
#include <set>

#include "openvino/core/except.hpp"
#include "openvino/pass/pattern/matcher.hpp"

namespace ov::pass::pattern {

/**
 * @brief Find branches matching the same pattern and consuming the output bound to an anchor in the current match.
 *
 * Call from a MatcherPass callback. The current match is included in the returned matches; all other matches are found
 * by traversing consumers reachable from the anchor output, bounded by the maximum pattern depth from the anchor to
 * the branch root. The anchor must be a required label in the branch pattern. The helper only matches and does not
 * modify the graph.
 *
 * Each match has independent captures other than the anchor. Inputs of commutative operations are matched in any
 * order, so constrain the anchor's sibling inputs when needed (e.g. use wrap_const() for weights).
 *
 * @param matcher Matcher whose current match invokes the callback.
 * @param branch_pattern Pattern describing one branch.
 * @param anchor_pattern Required label in the branch pattern bound to the shared input.
 * @return Pattern maps for all matching branches that share the current match's anchor output.
 */
inline PatternValueMaps match_repeated_branches(Matcher& matcher,
                                                Output<Node> branch_pattern,
                                                const std::shared_ptr<Node>& anchor_pattern) {
    const auto& current_match = matcher.get_pattern_value_map();
    const auto anchor_it = current_match.find(anchor_pattern);
    OPENVINO_ASSERT(anchor_it != current_match.end(),
                    "match_repeated_branches: the anchor must be a required node of the branch pattern");
    const auto anchor = anchor_it->second;
    const auto current_match_root = matcher.get_match_value();

    std::map<Node*, std::optional<size_t>> pattern_depths;
    std::set<Node*> visiting_pattern_nodes;
    const auto get_pattern_depth = [&](const auto& self, const std::shared_ptr<Node>& node) -> std::optional<size_t> {
        if (node == anchor_pattern) {
            return 0;
        }
        if (const auto it = pattern_depths.find(node.get()); it != pattern_depths.end()) {
            return it->second;
        }
        if (!visiting_pattern_nodes.insert(node.get()).second) {
            return std::nullopt;
        }

        std::optional<size_t> max_depth;
        for (const auto& input : node->input_values()) {
            if (const auto child_depth = self(self, input.get_node_shared_ptr())) {
                max_depth = std::max(max_depth.value_or(0), *child_depth + 1);
            }
        }
        visiting_pattern_nodes.erase(node.get());
        pattern_depths.emplace(node.get(), max_depth);
        return max_depth;
    };
    const auto max_pattern_depth = get_pattern_depth(get_pattern_depth, branch_pattern.get_node_shared_ptr());
    OPENVINO_ASSERT(max_pattern_depth,
                    "match_repeated_branches: the anchor must be reachable from the branch pattern root");

    PatternValueMaps matches{current_match};
    std::queue<std::pair<Output<Node>, size_t>> pending_outputs;
    std::set<Output<Node>> visited_outputs{anchor};
    pending_outputs.emplace(anchor, 0);

    Matcher branch_matcher(branch_pattern, "match_repeated_branches");
    const PatternValueMap anchor_match{{anchor_pattern, anchor}};
    while (!pending_outputs.empty()) {
        const auto [output, depth] = pending_outputs.front();
        pending_outputs.pop();
        if (depth == *max_pattern_depth) {
            continue;
        }

        for (const auto& target_input : output.get_target_inputs()) {
            const auto node = target_input.get_node()->shared_from_this();
            for (const auto& candidate_output : node->outputs()) {
                if (!visited_outputs.insert(candidate_output).second) {
                    continue;
                }
                if (candidate_output != current_match_root && branch_matcher.match(candidate_output, anchor_match)) {
                    matches.push_back(branch_matcher.get_pattern_value_map());
                }
                pending_outputs.emplace(candidate_output, depth + 1);
            }
        }
    }

    return matches;
}

}  // namespace ov::pass::pattern
