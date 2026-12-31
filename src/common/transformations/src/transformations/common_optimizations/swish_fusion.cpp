// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/swish_fusion.hpp"

#include <algorithm>
#include <memory>

#include "itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "transformations/utils/utils.hpp"

using ov::pass::pattern::any_input;
using ov::pass::pattern::Matcher;
using ov::pass::pattern::wrap_type;

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v4 = ov::op::v4;
namespace op_util = ov::op::util;
namespace {

bool check_beta_value(const std::shared_ptr<v0::Constant>& constant) {
    // check that the constant for beta contains only one distinct element
    if (!constant) {
        return false;
    }
    if (constant->get_element_type() == ov::element::f32 || constant->get_element_type() == ov::element::f16) {
        auto data = constant->cast_vector<float>();
        if (!std::equal(data.begin() + 1, data.end(), data.begin())) {
            return false;
        }
    } else {
        return false;
    }
    return true;
}

// Swish has the shape of its first input, while the matched sub-graph broadcasts that input against the operands
// (beta, the constant 1). An operand can change the shape, e.g. x [64,2,16] * beta [1,1,1,1] is [1,64,2,16], or
// x [1,16] * beta [8,1] is [8,16]. The check compares several matched nodes, so it is done in the callbacks.
bool keeps_input_shape(const ov::Output<ov::Node>& input,
                       const ov::Output<ov::Node>& root,
                       const ov::OutputVector& operands) {
    const auto& input_shape = input.get_partial_shape();
    if (input_shape != root.get_partial_shape()) {
        return false;
    }
    // Two dynamic ranks compare equal, but an operand that is not a scalar can still add dimensions at runtime.
    if (input_shape.rank().is_dynamic()) {
        return std::all_of(operands.begin(), operands.end(), [](const ov::Output<ov::Node>& operand) {
            const auto rank = operand.get_partial_shape().rank();
            return rank.is_static() && rank.get_length() == 0;
        });
    }
    return true;
}

}  // namespace

ov::pass::SwishFusionWithSigmoid::SwishFusionWithSigmoid() {
    MATCHER_SCOPE(SwishFusionWithSigmoid);
    // replaces a sub-graphs x * Sigmoid(x) with a Swish op.
    auto input = any_input();
    auto sigmoid = std::make_shared<v0::Sigmoid>(input);
    auto mul = std::make_shared<v1::Multiply>(input, sigmoid);

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        auto& pattern_to_output = m.get_pattern_value_map();
        auto exp_input = pattern_to_output.at(input);

        auto swish = std::make_shared<v4::Swish>(exp_input);

        swish->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info(
            {pattern_to_output.at(sigmoid).get_node_shared_ptr(), pattern_to_output.at(mul).get_node_shared_ptr()},
            swish);
        ov::replace_node(m.get_match_root(), swish);
        return true;
    };

    auto m = std::make_shared<Matcher>(mul, matcher_name);
    register_matcher(m, callback);
}

ov::pass::SwishFusionWithSigmoidWithBeta::SwishFusionWithSigmoidWithBeta() {
    MATCHER_SCOPE(SwishFusionWithSigmoidWithBeta);
    // replaces a sub-graphs x * Sigmoid(x * beta) with a Swish op.
    auto input = any_input();
    auto beta = any_input();
    auto mul_beta = std::make_shared<v1::Multiply>(input, beta);
    auto sigmoid = std::make_shared<v0::Sigmoid>(mul_beta);
    auto mul = std::make_shared<v1::Multiply>(input, sigmoid);

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        auto& pattern_to_output = m.get_pattern_value_map();
        auto exp_input = pattern_to_output.at(input);
        auto beta_input = pattern_to_output.at(beta);
        if (!keeps_input_shape(exp_input, m.get_match_value(), {beta_input})) {
            return false;
        }

        auto beta_constant = ov::as_type_ptr<v0::Constant>(beta_input.get_node_shared_ptr());
        Output<Node> new_beta;
        if (beta_constant) {
            if (check_beta_value(beta_constant)) {
                new_beta = v0::Constant::create(beta_input.get_element_type(),
                                                Shape{},
                                                {beta_constant->cast_vector<float>()[0]});
            } else {
                return false;
            }
        } else {
            // if the input is not constant and number of elements is not equal to 1 then we cannot perform fusing
            if (beta_input.get_partial_shape().is_dynamic() || ov::shape_size(beta_input.get_shape()) != 1) {
                return false;
            }
            new_beta = beta_input;
        }

        auto swish = std::make_shared<v4::Swish>(exp_input, new_beta);

        swish->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info(
            {pattern_to_output.at(sigmoid).get_node_shared_ptr(), pattern_to_output.at(mul).get_node_shared_ptr()},
            swish);
        ov::replace_node(m.get_match_root(), swish);
        return true;
    };

    auto m = std::make_shared<Matcher>(mul, matcher_name);
    register_matcher(m, callback);
}

ov::pass::SwishFusionWithBeta::SwishFusionWithBeta() {
    MATCHER_SCOPE(SwishFusionWithBeta);
    // replaces a sub-graphs x / (1.0 + exp(-x * beta)) with a Swish op.
    auto input = any_input();
    auto beta = any_input();
    auto mul = std::make_shared<v1::Multiply>(input, beta);
    auto neg = std::make_shared<v0::Negative>(mul);
    auto exp = std::make_shared<v0::Exp>(neg);
    auto add_constant = wrap_type<v0::Constant>();
    auto add = std::make_shared<v1::Add>(exp, add_constant);
    auto div = std::make_shared<v1::Divide>(input, add);

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        auto& pattern_to_output = m.get_pattern_value_map();
        auto exp_input = pattern_to_output.at(input);

        auto constant = ov::as_type_ptr<v0::Constant>(pattern_to_output.at(add_constant).get_node_shared_ptr());
        if (!op_util::has_constant_value<float>(constant, 1.0f)) {
            return false;
        }
        if (!keeps_input_shape(exp_input,
                               m.get_match_value(),
                               {pattern_to_output.at(beta), pattern_to_output.at(add_constant)})) {
            return false;
        }

        auto swish = std::make_shared<v4::Swish>(exp_input, pattern_to_output.at(beta));

        swish->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info({pattern_to_output.at(beta).get_node_shared_ptr(),
                               pattern_to_output.at(mul).get_node_shared_ptr(),
                               pattern_to_output.at(neg).get_node_shared_ptr(),
                               pattern_to_output.at(exp).get_node_shared_ptr(),
                               pattern_to_output.at(add_constant).get_node_shared_ptr(),
                               pattern_to_output.at(add).get_node_shared_ptr(),
                               pattern_to_output.at(div).get_node_shared_ptr()},
                              swish);
        ov::replace_node(m.get_match_root(), swish);
        return true;
    };

    auto m = std::make_shared<Matcher>(div, matcher_name);
    register_matcher(m, callback);
}

ov::pass::SwishFusionWithoutBeta::SwishFusionWithoutBeta() {
    MATCHER_SCOPE(SwishFusionWithoutBeta);
    // replaces a sub-graphs x / (1.0 + exp(-x)) with a Swish op.
    auto input = any_input();
    auto neg = std::make_shared<v0::Negative>(input);
    auto exp = std::make_shared<v0::Exp>(neg);
    auto add_constant = wrap_type<v0::Constant>();
    auto add = std::make_shared<v1::Add>(exp, add_constant);
    auto div = std::make_shared<v1::Divide>(input, add);

    ov::matcher_pass_callback callback = [=](Matcher& m) {
        auto& pattern_to_output = m.get_pattern_value_map();
        auto exp_input = pattern_to_output.at(input);

        auto constant = ov::as_type_ptr<v0::Constant>(pattern_to_output.at(add_constant).get_node_shared_ptr());
        if (!op_util::has_constant_value<float>(constant, 1.0f)) {
            return false;
        }
        if (!keeps_input_shape(exp_input, m.get_match_value(), {pattern_to_output.at(add_constant)})) {
            return false;
        }

        auto swish = std::make_shared<v4::Swish>(exp_input);

        swish->set_friendly_name(m.get_match_root()->get_friendly_name());
        ov::copy_runtime_info({pattern_to_output.at(neg).get_node_shared_ptr(),
                               pattern_to_output.at(exp).get_node_shared_ptr(),
                               pattern_to_output.at(add_constant).get_node_shared_ptr(),
                               pattern_to_output.at(add).get_node_shared_ptr(),
                               pattern_to_output.at(div).get_node_shared_ptr()},
                              swish);
        ov::replace_node(m.get_match_root(), swish);
        return true;
    };

    auto m = std::make_shared<Matcher>(div, matcher_name);
    register_matcher(m, callback);
}
