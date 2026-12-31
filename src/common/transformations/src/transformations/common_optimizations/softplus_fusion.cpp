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
    const auto preserves_input_shape = pattern::op::Predicate(
        [](const Output<Node>& output) {
            const auto* add_node = output.get_node();
            auto exp_node = ov::as_type_ptr<v0::Exp>(add_node->input_value(0).get_node_shared_ptr());
            auto constant = ov::as_type_ptr<v0::Constant>(add_node->input_value(1).get_node_shared_ptr());
            if (!exp_node || !constant) {
                exp_node = ov::as_type_ptr<v0::Exp>(add_node->input_value(1).get_node_shared_ptr());
                constant = ov::as_type_ptr<v0::Constant>(add_node->input_value(0).get_node_shared_ptr());
            }
            if (!exp_node || !constant)
                return false;

            // A single-element tensor can still introduce leading broadcast dimensions.
            const auto& input_shape = exp_node->get_input_partial_shape(0);
            const auto input_rank = input_shape.rank();
            const auto constant_rank = constant->get_shape().size();
            if (constant_rank != 0 &&
                (input_rank.is_dynamic() || static_cast<size_t>(input_rank.get_length()) < constant_rank)) {
                return false;
            }

            // Non-NUMPY broadcasting can also refine the inferred input shape.
            return input_shape == output.get_partial_shape();
        },
        "preserves_softplus_input_shape");
    auto add = pattern::wrap_type<ov::op::v1::Add>({exp, add_constant}, preserves_input_shape);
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
