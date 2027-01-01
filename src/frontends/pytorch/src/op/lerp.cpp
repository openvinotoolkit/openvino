// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_lerp(const NodeContext& context) {
    // Tensor = aten::lerp(%lhs.1, %rhs.1, %self.weight)
    num_inputs_check(context, 3, 3);
    Output<Node> start;
    Output<Node> end;
    std::tie(start, end) = get_inputs_with_promoted_types(context, 0, 1);

    Output<Node> weight = context.get_input(2);
    auto scale = context.mark_node(std::make_shared<v1::Subtract>(end, start));
    weight = context.mark_node(std::make_shared<v1::ConvertLike>(weight, scale));

    // Compute from the end for large weights to avoid cancellation near weight 1.
    auto scalar_like_weight = [&](float value) {
        auto scalar = context.mark_node(v0::Constant::create(element::f32, Shape{}, {value}));
        return context.mark_node(std::make_shared<v1::ConvertLike>(scalar, weight));
    };
    auto abs_weight = context.mark_node(std::make_shared<v0::Abs>(weight));
    auto small_weight = context.mark_node(std::make_shared<v1::Less>(abs_weight, scalar_like_weight(0.5f)));

    auto remaining = context.mark_node(std::make_shared<v1::Subtract>(scalar_like_weight(1.0f), weight));
    auto remaining_delta = context.mark_node(std::make_shared<v1::Multiply>(remaining, scale));
    auto from_end = context.mark_node(std::make_shared<v1::Subtract>(end, remaining_delta));

    auto delta = context.mark_node(std::make_shared<v1::Multiply>(scale, weight));
    auto from_start = context.mark_node(std::make_shared<v1::Add>(start, delta));
    return {context.mark_node(std::make_shared<v1::Select>(small_weight, from_start, from_end))};
};

}  // namespace ov::frontend::pytorch::op
