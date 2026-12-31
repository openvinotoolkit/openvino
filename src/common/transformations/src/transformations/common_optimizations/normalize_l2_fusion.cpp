// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/normalize_l2_fusion.hpp"

#include <algorithm>
#include <memory>
#include <vector>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/normalize_l2.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/pass/pattern/op/or.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace op_util = ov::op::util;

namespace ov::pass {

NormalizeL2Fusion::NormalizeL2Fusion() {
    MATCHER_SCOPE(NormalizeL2Fusion);
    auto input = pattern::any_input();

    auto exp = pattern::wrap_type<v0::Constant>();
    auto pow = std::make_shared<v1::Power>(input, exp);
    auto axes = pattern::wrap_type<v0::Constant>();
    auto reduce_sum = std::make_shared<v1::ReduceSum>(pow, axes);

    auto eps_const = pattern::wrap_type<v0::Constant>();
    auto max = std::make_shared<v1::Maximum>(reduce_sum, eps_const);
    auto add = std::make_shared<v1::Add>(reduce_sum, eps_const);
    auto max_or_add = std::make_shared<pattern::op::Or>(OutputVector{max, add});

    // Sqrt can be represented by Sqrt node or as Power node with exponent 0.5
    auto sqrt = std::make_shared<v0::Sqrt>(max_or_add);
    auto exp2 = pattern::wrap_type<v0::Constant>();
    auto pow_as_sqrt = std::make_shared<v1::Power>(max_or_add, exp2);
    auto power_or_sqrt = std::make_shared<pattern::op::Or>(OutputVector{sqrt, pow_as_sqrt});

    // divide(input,sqrt(..)) can be represented as mul(input, power(..., -0.5f))
    auto divide = std::make_shared<v1::Divide>(input, power_or_sqrt);
    auto exp3 = pattern::wrap_type<v0::Constant>();
    auto reversed_pow_as_sqrt = std::make_shared<v1::Power>(max_or_add, exp3);
    auto mul = std::make_shared<v1::Multiply>(input, reversed_pow_as_sqrt);
    auto divide_or_mul = std::make_shared<pattern::op::Or>(OutputVector{divide, mul});

    ov::matcher_pass_callback callback = [=, this](pattern::Matcher& m) {
        const auto& pattern_to_output = m.get_pattern_value_map();

        const auto data_input = pattern_to_output.at(input);
        const auto exp_input = ov::as_type_ptr<v0::Constant>(pattern_to_output.at(exp).get_node_shared_ptr());
        const auto axes_input = ov::as_type_ptr<v0::Constant>(pattern_to_output.at(axes).get_node_shared_ptr());
        const auto eps_attr = ov::as_type_ptr<v0::Constant>(pattern_to_output.at(eps_const).get_node_shared_ptr());
        const auto exp2_input = pattern_to_output.count(exp2)
                                    ? ov::as_type_ptr<v0::Constant>(pattern_to_output.at(exp2).get_node_shared_ptr())
                                    : nullptr;
        const auto exp3_input = pattern_to_output.count(exp3)
                                    ? ov::as_type_ptr<v0::Constant>(pattern_to_output.at(exp3).get_node_shared_ptr())
                                    : nullptr;

        if (exp_input && !op_util::has_constant_value<float>(exp_input, 2.0f)) {
            return false;
        }

        if (exp2_input && !op_util::has_constant_value<float>(exp2_input, 0.5f)) {
            return false;
        }

        if (exp3_input && !op_util::has_constant_value<float>(exp3_input, -0.5f)) {
            return false;
        }

        if (!eps_attr || shape_size(eps_attr->get_shape()) > 1) {
            return false;
        }

        // NormalizeL2 always produces a tensor with the shape of its data input, and normalizes along `axes`
        // as if the reduction kept the reduced dimensions. The matched subgraph is equivalent only if the
        // final Divide/Multiply does not change the shape (e.g. due to a broadcasting eps constant) and the
        // reduced tensor lines up with `data` after numpy broadcasting.
        const auto& data_shape = data_input.get_partial_shape();
        const auto& root_shape = m.get_match_root()->get_output_partial_shape(0);
        if (data_shape.rank().is_dynamic() || root_shape.rank().is_dynamic() || !data_shape.compatible(root_shape)) {
            return false;
        }

        const auto reduce_node = ov::as_type_ptr<v1::ReduceSum>(pattern_to_output.at(reduce_sum).get_node_shared_ptr());
        OPENVINO_ASSERT(reduce_node, "NormalizeL2Fusion: matched reduce_sum is not a ReduceSum");
        if (!reduce_node->get_keep_dims()) {
            // Without keep_dims the reduced tensor is broadcast against the trailing dimensions of `data`,
            // which matches the keep_dims semantics only when the leading axes 0..k-1 were reduced.
            const auto rank = data_shape.rank().get_length();
            auto axes_values = axes_input->cast_vector<int64_t>();
            for (auto& axis : axes_values) {
                if (axis < -rank || axis >= rank) {
                    return false;
                }
                if (axis < 0) {
                    axis += rank;
                }
            }
            std::sort(axes_values.begin(), axes_values.end());
            for (size_t i = 0; i < axes_values.size(); ++i) {
                if (axes_values[i] != static_cast<int64_t>(i)) {
                    return false;
                }
            }
        }

        const auto eps_attr_value = eps_attr->cast_vector<float>()[0];
        ov::op::EpsMode mode;
        Output<Node> eps_node;
        if (pattern_to_output.count(max)) {
            mode = ov::op::EpsMode::MAX;
            eps_node = pattern_to_output.at(max);
        } else if (pattern_to_output.count(add)) {
            mode = ov::op::EpsMode::ADD;
            eps_node = pattern_to_output.at(add);
        } else {
            return false;
        }

        auto normalize_l2 = std::make_shared<v0::NormalizeL2>(data_input, axes_input, eps_attr_value, mode);
        if (transformation_callback(normalize_l2)) {
            return false;
        }
        normalize_l2->set_friendly_name(m.get_match_root()->get_friendly_name());

        OutputVector outputs_to_replace{pattern_to_output.at(pow), pattern_to_output.at(reduce_sum), eps_node};
        if (pattern_to_output.count(mul)) {
            outputs_to_replace.emplace_back(pattern_to_output.at(mul));
        }
        if (pattern_to_output.count(divide)) {
            outputs_to_replace.emplace_back(pattern_to_output.at(divide));
        }
        if (pattern_to_output.count(sqrt)) {
            outputs_to_replace.emplace_back(pattern_to_output.at(sqrt));
        }
        if (pattern_to_output.count(pow_as_sqrt)) {
            outputs_to_replace.emplace_back(pattern_to_output.at(pow_as_sqrt));
        }
        if (pattern_to_output.count(reversed_pow_as_sqrt)) {
            outputs_to_replace.emplace_back(pattern_to_output.at(reversed_pow_as_sqrt));
        }
        if (pattern_to_output.count(max)) {
            outputs_to_replace.emplace_back(pattern_to_output.at(max));
        }
        if (pattern_to_output.count(add)) {
            outputs_to_replace.emplace_back(pattern_to_output.at(add));
        }

        ov::copy_runtime_info(as_node_vector(outputs_to_replace), normalize_l2);
        ov::replace_node(m.get_match_root(), normalize_l2);
        return true;
    };

    auto m = std::make_shared<pattern::Matcher>(divide_or_mul, matcher_name);
    register_matcher(m, callback);
}

}  // namespace ov::pass
