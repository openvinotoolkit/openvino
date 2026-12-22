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
    auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.f}));
    zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero, input1));

    // logaddexp(x, y) = max + log(exp(x - max) + exp(y - max)), where max = max(x, y)
    // An input equal to max gets a difference of 0, because inf - inf is NaN.
    // A Log(Add(1, Exp(...))) form is avoided here: SoftPlusFusion would turn it into SoftPlus.
    auto max_val = context.mark_node(std::make_shared<v1::Maximum>(input1, input2));
    auto get_exp_diff = [&](const Output<Node>& input) {
        auto is_max = context.mark_node(std::make_shared<v1::Equal>(input, max_val));
        auto diff = context.mark_node(std::make_shared<v1::Subtract>(input, max_val));
        auto safe_diff = context.mark_node(std::make_shared<v1::Select>(is_max, zero, diff));
        return context.mark_node(std::make_shared<v0::Exp>(safe_diff));
    };
    auto sum = context.mark_node(std::make_shared<v1::Add>(get_exp_diff(input1), get_exp_diff(input2)));
    auto log_sum = context.mark_node(std::make_shared<v0::Log>(sum));
    auto result = context.mark_node(std::make_shared<v1::Add>(log_sum, max_val));

    if (!context.input_is_none(2)) {
        context.mutate_input(2, result);
    }

    return {result};
};

}  // namespace ov::frontend::pytorch::op