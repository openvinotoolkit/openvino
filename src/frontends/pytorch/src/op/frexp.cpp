// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_frexp(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    auto x = context.get_input(0);

    auto zero_f32 = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.0f}));
    auto one_f32 = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1.0f}));
    auto two_f32 = context.mark_node(v0::Constant::create(element::f32, Shape{}, {2.0f}));
    auto half_f32 = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.5f}));

    auto zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero_f32, x));
    auto one = context.mark_node(std::make_shared<v1::ConvertLike>(one_f32, x));
    auto two = context.mark_node(std::make_shared<v1::ConvertLike>(two_f32, x));
    auto half = context.mark_node(std::make_shared<v1::ConvertLike>(half_f32, x));

    auto ax = context.mark_node(std::make_shared<v0::Abs>(x));
    auto is_zero = context.mark_node(std::make_shared<v1::Equal>(x, zero));
    auto is_inf = context.mark_node(std::make_shared<v10::IsInf>(x));
    auto is_nan = context.mark_node(std::make_shared<v10::IsNaN>(x));
    auto not_finite = context.mark_node(std::make_shared<v1::LogicalOr>(is_inf, is_nan));
    auto special = context.mark_node(std::make_shared<v1::LogicalOr>(is_zero, not_finite));
    auto safe = context.mark_node(std::make_shared<v1::Select>(special, one, ax));

    auto log_safe = context.mark_node(std::make_shared<v0::Log>(safe));
    auto log_two = context.mark_node(std::make_shared<v0::Log>(two));
    auto log2_safe = context.mark_node(std::make_shared<v1::Divide>(log_safe, log_two));
    auto floor_log2 = context.mark_node(std::make_shared<v0::Floor>(log2_safe));
    Output<Node> e = context.mark_node(std::make_shared<v1::Add>(floor_log2, one));

    auto h = context.mark_node(std::make_shared<v0::Floor>(context.mark_node(std::make_shared<v1::Divide>(e, two))));
    auto neg_h = context.mark_node(std::make_shared<v0::Negative>(h));
    auto e_minus_h = context.mark_node(std::make_shared<v1::Subtract>(e, h));
    auto neg_e_minus_h = context.mark_node(std::make_shared<v0::Negative>(e_minus_h));
    auto p1 = context.mark_node(std::make_shared<v1::Power>(two, neg_h));
    auto p2 = context.mark_node(std::make_shared<v1::Power>(two, neg_e_minus_h));
    auto ax_p1 = context.mark_node(std::make_shared<v1::Multiply>(ax, p1));
    Output<Node> m = context.mark_node(std::make_shared<v1::Multiply>(ax_p1, p2));

    auto ge1 = context.mark_node(std::make_shared<v1::GreaterEqual>(m, one));
    auto m_half = context.mark_node(std::make_shared<v1::Multiply>(m, half));
    auto e_plus_one = context.mark_node(std::make_shared<v1::Add>(e, one));
    m = context.mark_node(std::make_shared<v1::Select>(ge1, m_half, m));
    e = context.mark_node(std::make_shared<v1::Select>(ge1, e_plus_one, e));

    auto lt = context.mark_node(std::make_shared<v1::Less>(m, half));
    auto m_two = context.mark_node(std::make_shared<v1::Multiply>(m, two));
    auto e_minus_one = context.mark_node(std::make_shared<v1::Subtract>(e, one));
    m = context.mark_node(std::make_shared<v1::Select>(lt, m_two, m));
    e = context.mark_node(std::make_shared<v1::Select>(lt, e_minus_one, e));

    auto is_neg = context.mark_node(std::make_shared<v1::Less>(x, zero));
    auto neg_m = context.mark_node(std::make_shared<v0::Negative>(m));
    m = context.mark_node(std::make_shared<v1::Select>(is_neg, neg_m, m));

    m = context.mark_node(std::make_shared<v1::Select>(special, x, m));
    e = context.mark_node(std::make_shared<v1::Select>(special, zero, e));

    auto e_i32 = context.mark_node(std::make_shared<v0::Convert>(e, element::i32));
    return {m, e_i32};
}

}  // namespace ov::frontend::pytorch::op
