// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <memory>

#include "openvino/pass/pattern/op/pattern.hpp"

namespace ov::pass::pattern::op {

/// A root pattern that matches multiple branches sharing the output bound to an anchor label.
/// Only the branch with the lowest graph output is accepted as the match root, preventing duplicate matches in
/// GraphRewrite when every branch is visited.
class OPENVINO_API RepeatBranches : public Pattern {
public:
    OPENVINO_RTTI("patternRepeatBranches");

    RepeatBranches(const Output<Node>& branch_pattern,
                   const std::shared_ptr<Node>& anchor_pattern,
                   size_t min_count = 2);

    bool match_value(Matcher* matcher, const Output<Node>& pattern_value, const Output<Node>& graph_value) override;

    const Output<Node>& get_branch_pattern() const {
        return m_branch_pattern;
    }

private:
    Output<Node> m_branch_pattern;
    std::shared_ptr<Node> m_anchor_pattern;
    size_t m_min_count;
};

/// Matches at least two branches by default; must be used as the root of a Matcher pattern.
/// The resulting Matcher exposes per-branch captures through get_pattern_value_maps().
/// @param branch_pattern Pattern describing one branch.
/// @param anchor_pattern Required label in the branch pattern bound to the shared input.
/// @param min_count Minimum number of matching branches. Must be at least two.
OPENVINO_API std::shared_ptr<Node> repeat_branches(const Output<Node>& branch_pattern,
                                                   const std::shared_ptr<Node>& anchor_pattern,
                                                   size_t min_count = 2);

}  // namespace ov::pass::pattern::op

namespace ov::pass::pattern {
using op::repeat_branches;
}  // namespace ov::pass::pattern
