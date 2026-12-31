// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/pass/pattern/op/repeat_branches.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <utility>

#include "openvino/core/except.hpp"
#include "openvino/pass/pattern/matcher.hpp"

namespace {
using namespace ov;
using namespace ov::pass::pattern;

std::optional<size_t> depth_to_anchor(const Output<Node>& branch_pattern, const std::shared_ptr<Node>& anchor_pattern) {
    std::map<Node*, std::optional<size_t>> depths;
    std::set<Node*> visiting;
    const auto visit = [&](const auto& self, const std::shared_ptr<Node>& node) -> std::optional<size_t> {
        if (node == anchor_pattern) {
            return 0;
        }
        if (const auto it = depths.find(node.get()); it != depths.end()) {
            return it->second;
        }
        if (!visiting.insert(node.get()).second) {
            return std::nullopt;
        }

        std::optional<size_t> max_depth;
        for (const auto& input : node->input_values()) {
            if (const auto child_depth = self(self, input.get_node_shared_ptr())) {
                max_depth = std::max(max_depth.value_or(0), *child_depth + 1);
            }
        }
        visiting.erase(node.get());
        depths.emplace(node.get(), max_depth);
        return max_depth;
    };

    return visit(visit, branch_pattern.get_node_shared_ptr());
}
}  // namespace

ov::pass::pattern::op::RepeatBranches::RepeatBranches(const Output<Node>& branch_pattern,
                                                      const std::shared_ptr<Node>& anchor_pattern,
                                                      size_t min_count)
    : Pattern(),
      m_branch_pattern(branch_pattern),
      m_anchor_pattern(anchor_pattern),
      m_min_count(min_count) {
    OPENVINO_ASSERT(m_branch_pattern.get_node_shared_ptr(), "repeat_branches: branch pattern is null");
    OPENVINO_ASSERT(m_anchor_pattern, "repeat_branches: anchor pattern is null");
    OPENVINO_ASSERT(m_min_count >= 2, "repeat_branches: min_count must be at least 2");
    set_output_type(0, element::dynamic, PartialShape::dynamic());
}

bool ov::pass::pattern::op::RepeatBranches::match_value(Matcher* matcher,
                                                        const Output<Node>& /* pattern_value */,
                                                        const Output<Node>& graph_value) {
    OPENVINO_ASSERT(matcher->get_pattern_value().get_node_shared_ptr() == shared_from_this(),
                    "repeat_branches must be used as the root of a Matcher pattern");
    Matcher branch_matcher(m_branch_pattern, matcher->get_name());
    if (!branch_matcher.match(graph_value)) {
        return false;
    }

    const auto initial_map = branch_matcher.get_pattern_value_map();
    const auto anchor_it = initial_map.find(m_anchor_pattern);
    OPENVINO_ASSERT(anchor_it != initial_map.end(),
                    "repeat_branches: anchor must be a required label in the branch pattern");
    const auto anchor = anchor_it->second;
    const auto initial_symbols = branch_matcher.get_symbols();
    const auto branch_depth = depth_to_anchor(m_branch_pattern, m_anchor_pattern);
    OPENVINO_ASSERT(branch_depth && *branch_depth > 0,
                    "repeat_branches: anchor must be reachable below the branch pattern root");

    PatternValueMaps matches{initial_map};
    std::vector<OutputVector> matched_values{branch_matcher.get_matched_values()};
    OutputVector branch_roots{graph_value};
    std::queue<std::pair<Output<Node>, size_t>> pending_outputs;
    std::set<Output<Node>> visited_outputs{anchor};
    pending_outputs.emplace(anchor, 0);

    const PatternValueMap anchor_match{{m_anchor_pattern, anchor}};
    while (!pending_outputs.empty()) {
        const auto [output, depth] = pending_outputs.front();
        pending_outputs.pop();
        if (depth == *branch_depth) {
            continue;
        }

        for (const auto& target_input : output.get_target_inputs()) {
            const auto node = target_input.get_node()->shared_from_this();
            for (const auto& candidate_output : node->outputs()) {
                if (!visited_outputs.insert(candidate_output).second) {
                    continue;
                }

                if (candidate_output != graph_value && branch_matcher.match(candidate_output, anchor_match)) {
                    matches.push_back(branch_matcher.get_pattern_value_map());
                    matched_values.push_back(branch_matcher.get_matched_values());
                    branch_roots.push_back(candidate_output);
                }
                pending_outputs.emplace(candidate_output, depth + 1);
            }
        }
    }

    if (matches.size() < m_min_count) {
        return false;
    }

    const auto canonical_root = *std::min_element(branch_roots.begin(), branch_roots.end());
    if (graph_value != canonical_root) {
        return false;
    }

    const auto canonical_index = std::find(branch_roots.begin(), branch_roots.end(), canonical_root);
    std::rotate(matches.begin(), matches.begin() + std::distance(branch_roots.begin(), canonical_index), matches.end());
    std::rotate(matched_values.begin(),
                matched_values.begin() + std::distance(branch_roots.begin(), canonical_index),
                matched_values.end());

    auto& pattern_map = matcher->get_pattern_value_map();
    pattern_map.insert(initial_map.begin(), initial_map.end());
    pattern_map[shared_from_this()] = graph_value;
    matcher->get_pattern_value_maps() = std::move(matches);
    matcher->get_symbols() = initial_symbols;

    std::set<Output<Node>> unique_matched_values;
    for (const auto& values : matched_values) {
        for (const auto& value : values) {
            if (unique_matched_values.insert(value).second) {
                matcher->add_node(value);
            }
        }
    }
    return true;
}

std::shared_ptr<ov::Node> ov::pass::pattern::op::repeat_branches(const Output<Node>& branch_pattern,
                                                                 const std::shared_ptr<Node>& anchor_pattern,
                                                                 size_t min_count) {
    return std::make_shared<RepeatBranches>(branch_pattern, anchor_pattern, min_count);
}
