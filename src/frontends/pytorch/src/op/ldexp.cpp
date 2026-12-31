// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_ldexp(const NodeContext& context) {
    num_inputs_check(context, 2, 3);
    auto x = context.get_input(0);
    auto i = context.get_input(1);

    if (!x.get_element_type().is_real()) {
        x = context.mark_node(std::make_shared<v0::Convert>(x, element::f32));
    }

    // Split integer exponent into three parts (i1, i2, i3) so intermediate 2^i_k factors
    // remain representable across subnormal-to-normal transitions without overflow/underflow.
    auto i_i64 = context.mark_node(std::make_shared<v0::Convert>(i, element::i64));
    auto three_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {3}));
    auto two_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {2}));
    auto i1 = context.mark_node(std::make_shared<v1::Divide>(i_i64, three_i64));
    auto rem = context.mark_node(std::make_shared<v1::Subtract>(i_i64, i1));
    auto i2 = context.mark_node(std::make_shared<v1::Divide>(rem, two_i64));
    auto i3 = context.mark_node(std::make_shared<v1::Subtract>(rem, i2));

    auto exp1 = context.mark_node(std::make_shared<v1::ConvertLike>(i1, x));
    auto exp2 = context.mark_node(std::make_shared<v1::ConvertLike>(i2, x));
    auto exp3 = context.mark_node(std::make_shared<v1::ConvertLike>(i3, x));

    auto two_f32 = context.mark_node(v0::Constant::create(element::f32, Shape{}, {2.0f}));
    auto two = context.mark_node(std::make_shared<v1::ConvertLike>(two_f32, x));
    auto zero_f32 = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.0f}));
    auto zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero_f32, x));

    auto scale1 = context.mark_node(std::make_shared<v1::Power>(two, exp1));
    auto scale2 = context.mark_node(std::make_shared<v1::Power>(two, exp2));
    auto scale3 = context.mark_node(std::make_shared<v1::Power>(two, exp3));

    auto step1 = context.mark_node(std::make_shared<v1::Multiply>(x, scale1));
    auto step2 = context.mark_node(std::make_shared<v1::Multiply>(step1, scale2));
    auto scaled = context.mark_node(std::make_shared<v1::Multiply>(step2, scale3));

    // Preserve x when x == 0 (including -0.0) so large exponents don't turn 0 * inf into NaN.
    auto x_is_zero = context.mark_node(std::make_shared<v1::Equal>(x, zero));
    auto res = context.mark_node(std::make_shared<v1::Select>(x_is_zero, x, scaled));

    if (!context.input_is_none(2)) {
        context.mutate_input(2, res);
    }
    return {res};
}

}  // namespace ov::frontend::pytorch::op
