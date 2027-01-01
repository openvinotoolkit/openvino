// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_logaddexp(const NodeContext& context) {
    // "aten::logaddexp(Tensor self, Tensor other, out=None) -> Tensor"
    num_inputs_check(context, 2, 3);
    Output<Node> input1;
    Output<Node> input2;
    std::tie(input1, input2) = get_inputs_with_promoted_types(context, 0, 1);
    // Find maximum of inputs
    auto max_val = context.mark_node(std::make_shared<v1::Maximum>(input1, input2));

    // Avoid inf - inf -> NaN by using a difference of 0 when an input equals max
    auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0}));
    auto zero_like_max = context.mark_node(std::make_shared<v1::ConvertLike>(zero, max_val));
    auto raw_diff1 = context.mark_node(std::make_shared<v1::Subtract>(input1, max_val));
    auto raw_diff2 = context.mark_node(std::make_shared<v1::Subtract>(input2, max_val));
    auto is_max1 = context.mark_node(std::make_shared<v1::Equal>(input1, max_val));
    auto is_max2 = context.mark_node(std::make_shared<v1::Equal>(input2, max_val));
    auto diff1 = context.mark_node(std::make_shared<v1::Select>(is_max1, zero_like_max, raw_diff1));
    auto diff2 = context.mark_node(std::make_shared<v1::Select>(is_max2, zero_like_max, raw_diff2));

    // Calculate exp(x1 - max) and exp(x2 - max)
    auto exp1 = context.mark_node(std::make_shared<v0::Exp>(diff1));
    auto exp2 = context.mark_node(std::make_shared<v0::Exp>(diff2));

    // Add the scaled exponentials
    auto sum = context.mark_node(std::make_shared<v1::Add>(exp1, exp2));

    // Take the log and add back the maximum
    auto log_sum = context.mark_node(std::make_shared<v0::Log>(sum));
    auto result = context.mark_node(std::make_shared<v1::Add>(log_sum, max_val));

    if (!context.input_is_none(2)) {
        context.mutate_input(2, result);
    }

    return {result};
};

}  // namespace ov::frontend::pytorch::op
