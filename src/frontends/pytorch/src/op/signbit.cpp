// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/less.hpp"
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

    if (x.get_element_type().is_dynamic() || x.get_element_type().is_real()) {
        // Detect -0.0 via 1.0 / x < 0; the existing comparison already covers negative nonzero inputs.
        // For dynamic types, evaluate the reciprocal in f32 so integral inputs avoid integer division by zero.
        auto x_f =
            x.get_element_type().is_real() ? x : context.mark_node(std::make_shared<v0::Convert>(x, element::f32));
        auto one_i32 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {1}));
        auto one_f = context.mark_node(std::make_shared<v1::ConvertLike>(one_i32, x_f));
        auto zero_f = context.mark_node(std::make_shared<v1::ConvertLike>(zero_i32, x_f));
        auto inv = context.mark_node(std::make_shared<v1::Divide>(one_f, x_f));
        auto inv_is_neg = context.mark_node(std::make_shared<v1::Less>(inv, zero_f));
        res = context.mark_node(std::make_shared<v1::LogicalOr>(res, inv_is_neg));
    }

    if (!context.input_is_none(1)) {
        auto out = context.get_input(1);
        res = context.mark_node(std::make_shared<v1::ConvertLike>(res, out));
        context.mutate_input(1, res);
    }
    return {res};
}

}  // namespace ov::frontend::pytorch::op
