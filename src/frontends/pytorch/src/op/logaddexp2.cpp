// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include <limits>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {
using namespace ov::op;

OutputVector translate_logaddexp2(const NodeContext& context) {
    // aten::logaddexp2(Tensor self, Tensor other, *, Tensor? out=None) -> Tensor
    num_inputs_check(context, 2, 3);
    Output<Node> input1;
    Output<Node> input2;
    std::tie(input1, input2) = get_inputs_with_promoted_types(context, 0, 1);
    const auto input_type = input1.get_element_type();
    if (input_type.is_static() && !input_type.is_real()) {
        input1 = context.mark_node(std::make_shared<v0::Convert>(input1, element::f32));
        input2 = context.mark_node(std::make_shared<v0::Convert>(input2, element::f32));
    }

    // log2(2^x + 2^y) = max(x, y) + log1p(exp(-abs(x - y) * ln2)) / ln2.
    // Compensate the rounding error of s = 1 + u as log(s) * (u / (s - 1)), and return u where s rounds to 1,
    // preserving small contributions such as float32 inputs (0, -30).
    auto ln2 = context.mark_node(v0::Constant::create(element::f64, Shape{}, {0.69314718055994530942}));
    ln2 = context.mark_node(std::make_shared<v1::ConvertLike>(ln2, input1));
    auto one = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1}));
    one = context.mark_node(std::make_shared<v1::ConvertLike>(one, input1));
    auto max_val = context.mark_node(std::make_shared<v1::Maximum>(input1, input2));
    auto diff = context.mark_node(std::make_shared<v1::Subtract>(input1, input2));
    auto abs_diff = context.mark_node(std::make_shared<v0::Abs>(diff));
    auto neg_abs_diff = context.mark_node(std::make_shared<v0::Negative>(abs_diff));
    auto scaled_diff = context.mark_node(std::make_shared<v1::Multiply>(neg_abs_diff, ln2));
    auto exp_diff = context.mark_node(std::make_shared<v0::Exp>(scaled_diff));
    auto exp_plus_one = context.mark_node(std::make_shared<v1::Add>(exp_diff, one));
    auto log_u = context.mark_node(std::make_shared<v0::Log>(exp_plus_one));
    auto u_minus_one = context.mark_node(std::make_shared<v1::Subtract>(exp_plus_one, one));
    auto scale = context.mark_node(std::make_shared<v1::Divide>(exp_diff, u_minus_one));
    Output<Node> log1p = context.mark_node(std::make_shared<v1::Multiply>(log_u, scale));
    auto u_is_one = context.mark_node(std::make_shared<v1::Equal>(exp_plus_one, one));
    log1p = context.mark_node(std::make_shared<v1::Select>(u_is_one, exp_diff, log1p));
    auto log2_sum = context.mark_node(std::make_shared<v1::Divide>(log1p, ln2));
    auto finite_result = context.mark_node(std::make_shared<v1::Add>(log2_sum, max_val));

    // Avoid inf - inf for equal infinite operands, and preserve NaN propagation.
    // Compare Abs(max_val) against +inf instead of v10::IsInf to avoid an intel_cpu fusion bug dropping max_val.
    auto inf = context.mark_node(v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::infinity()}));
    inf = context.mark_node(std::make_shared<v1::ConvertLike>(inf, input1));
    auto abs_max = context.mark_node(std::make_shared<v0::Abs>(max_val));
    auto max_is_inf = context.mark_node(std::make_shared<v1::Equal>(abs_max, inf));
    auto infinite_result = context.mark_node(std::make_shared<v1::Select>(max_is_inf, max_val, finite_result));
    // Use NotEqual(x, x) instead of v10::IsNaN to avoid an intel_cpu fusion bug zeroing fp16 scalar inputs.
    auto input1_is_nan = context.mark_node(std::make_shared<v1::NotEqual>(input1, input1));
    auto input2_is_nan = context.mark_node(std::make_shared<v1::NotEqual>(input2, input2));
    auto input_has_nan = context.mark_node(std::make_shared<v1::LogicalOr>(input1_is_nan, input2_is_nan));
    auto result = context.mark_node(std::make_shared<v1::Select>(input_has_nan, diff, infinite_result));

    if (!context.input_is_none(2)) {
        result = context.mark_node(std::make_shared<v1::ConvertLike>(result, context.get_input(2)));
        context.mutate_input(2, result);
    }
    return {result};
}
}  // namespace ov::frontend::pytorch::op
