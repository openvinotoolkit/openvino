// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/subtract_fusion.hpp"

#include <memory>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;

namespace ov::pass {

SubtractFusion::SubtractFusion() {
    MATCHER_SCOPE(SubtractFusion);
    auto p_input = pattern::any_input();

    auto p_mul_const = pattern::wrap_type<v0::Constant>();
    auto p_mul = pattern::wrap_type<v1::Multiply>({p_input, p_mul_const});

    auto p_neg = pattern::wrap_type<v0::Negative>({p_input});

    auto p_mul_or_neg = std::make_shared<pattern::op::Or>(OutputVector({p_mul, p_neg}));

    auto p_add_input = pattern::any_input();
    auto p_add = pattern::wrap_type<v1::Add>({p_add_input, p_mul_or_neg});
    auto p_add_input_reversed = pattern::any_input();
    auto p_add_reversed = pattern::wrap_type<v1::Add>({p_mul_or_neg, p_add_input_reversed});
    auto p_add_or_reversed = std::make_shared<pattern::op::Or>(OutputVector({p_add, p_add_reversed}));

    matcher_pass_callback callback = [OV_CAPTURE_CPY_AND_THIS](pattern::Matcher& m) {
        const auto& pattern_to_output = m.get_pattern_value_map();
        const bool is_reversed = pattern_to_output.count(p_add_input_reversed) != 0;
        const auto& minuend_input =
            is_reversed ? pattern_to_output.at(p_add_input_reversed) : pattern_to_output.at(p_add_input);
        const auto& subtrahend_input = pattern_to_output.at(p_input);

        const auto& add = pattern_to_output.at(p_add_or_reversed).get_node_shared_ptr();

        NodeVector nodes_to_replace{add};

        if (pattern_to_output.count(p_mul_const)) {
            auto minus_one_const =
                ov::as_type_ptr<v0::Constant>(pattern_to_output.at(p_mul_const).get_node_shared_ptr());
            if (!ov::op::util::has_constant_value<float>(minus_one_const, -1.)) {
                return false;
            }
            nodes_to_replace.emplace_back(pattern_to_output.at(p_mul).get_node_shared_ptr());
        } else {
            nodes_to_replace.emplace_back(pattern_to_output.at(p_neg).get_node_shared_ptr());
        }

        auto sub = register_new_node<v1::Subtract>(minuend_input, subtrahend_input);
        // Fusing can drop dimensions introduced by broadcasting the Multiply or Negative.
        if (sub->get_output_partial_shape(0) != add->get_output_partial_shape(0)) {
            return false;
        }
        sub->set_friendly_name(add->get_friendly_name());
        copy_runtime_info(nodes_to_replace, sub);
        replace_node(add, sub);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(p_add_or_reversed, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass
