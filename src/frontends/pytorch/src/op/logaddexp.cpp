// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/negative.hpp"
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
    auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.f}));
    zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero, input1));
    auto one = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1.f}));
    one = context.mark_node(std::make_shared<v1::ConvertLike>(one, input1));

    // logaddexp(x, y) = max(x, y) + log(1 + exp(-|x - y|))
    // Equal inputs are handled separately, because x - y is NaN when both are the same infinity.
    auto is_equal = context.mark_node(std::make_shared<v1::Equal>(input1, input2));
    Output<Node> diff = context.mark_node(std::make_shared<v1::Subtract>(input1, input2));
    diff = context.mark_node(std::make_shared<v1::Select>(is_equal, zero, diff));
    auto abs_diff = context.mark_node(std::make_shared<v0::Abs>(diff));
    auto neg_abs_diff = context.mark_node(std::make_shared<v0::Negative>(abs_diff));
    auto exp = context.mark_node(std::make_shared<v0::Exp>(neg_abs_diff));
    auto sum = context.mark_node(std::make_shared<v1::Add>(one, exp));
    auto log_sum = context.mark_node(std::make_shared<v0::Log>(sum));
    auto max_val = context.mark_node(std::make_shared<v1::Maximum>(input1, input2));
    auto result = context.mark_node(std::make_shared<v1::Add>(max_val, log_sum));

    if (!context.input_is_none(2)) {
        context.mutate_input(2, result);
    }

    return {result};
};

}  // namespace ov::frontend::pytorch::op