// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_or.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_signbit(const NodeContext& context) {
    num_inputs_check(context, 1, 2);
    auto x = context.get_input(0);
    auto zero_i32 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    auto zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero_i32, x));
    Output<Node> res = context.mark_node(std::make_shared<v1::Less>(x, zero));

    if (x.get_element_type().is_real()) {
        // Detect -0.0 via 1.0 / x < 0 (yields -inf < 0 for -0.0, +inf > 0 for +0.0).
        auto one_i32 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {1}));
        auto one = context.mark_node(std::make_shared<v1::ConvertLike>(one_i32, x));
        auto is_zero = context.mark_node(std::make_shared<v1::Equal>(x, zero));
        auto inv = context.mark_node(std::make_shared<v1::Divide>(one, x));
        auto is_neg_inf = context.mark_node(std::make_shared<v1::Less>(inv, zero));
        auto is_neg_zero = context.mark_node(std::make_shared<v1::LogicalAnd>(is_zero, is_neg_inf));
        res = context.mark_node(std::make_shared<v1::LogicalOr>(res, is_neg_zero));
    }

    if (!context.input_is_none(1)) {
        context.mutate_input(1, res);
    }
    return {res};
}

}  // namespace ov::frontend::pytorch::op
