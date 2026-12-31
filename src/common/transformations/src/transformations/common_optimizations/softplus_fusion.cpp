// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/softplus_fusion.hpp"

#include <memory>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace v0 = ov::op::v0;

namespace ov::pass {

SoftPlusFusion::SoftPlusFusion() {
    MATCHER_SCOPE(SoftPlusFusion);
    // fuses ln(exp(x) + 1.0) operations into SoftPlus(x)
    auto input = pattern::any_input();
    auto exp = std::make_shared<v0::Exp>(input);
    auto add_constant = pattern::wrap_type<v0::Constant>(pattern::type_matches_any({element::f32, element::f16}));
    auto add = std::make_shared<ov::op::v1::Add>(exp, add_constant);
    auto log = std::make_shared<v0::Log>(add);

    matcher_pass_callback callback = [=](pattern::Matcher& m) {
        const auto& pattern_to_output = m.get_pattern_value_map();
        auto exp_input = pattern_to_output.at(input);

        auto constant = ov::as_type_ptr<v0::Constant>(pattern_to_output.at(add_constant).get_node_shared_ptr());
        if (!constant)
            return false;

        auto data = constant->cast_vector<float>();
        if (data.size() != 1 || data[0] != 1.0) {
            return false;
        }

        // SoftPlus(x) keeps the shape of x, while Add broadcasts x against the constant. A single-element
        // constant changes the output shape only when its rank exceeds the rank of x, so skip such cases.
        // The check compares two matched nodes, so it cannot be expressed as a pattern predicate.
        const auto& input_rank = exp_input.get_partial_shape().rank();
        const auto constant_rank = static_cast<int64_t>(constant->get_shape().size());
        if (constant_rank > 0 && (input_rank.is_dynamic() || input_rank.get_length() < constant_rank)) {
            return false;
        }

        auto softplus = std::make_shared<ov::op::v4::SoftPlus>(exp_input);

        softplus->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info({pattern_to_output.at(log).get_node_shared_ptr(),
                               pattern_to_output.at(add).get_node_shared_ptr(),
                               pattern_to_output.at(exp).get_node_shared_ptr()},
                              softplus);
        ov::replace_node(m.get_match_root(), softplus);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(log, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass
