// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/mod.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_logical_or.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/openvino.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
Output<Node> compute_gcd(const NodeContext& context, const Output<Node>& x, const Output<Node>& y) {
    auto zero_i32 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    auto one_i32 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {1}));

    auto trip_count = context.mark_node(std::make_shared<v0::Constant>(element::i32, Shape{}, 1000));
    auto exec_condition = context.mark_node(std::make_shared<v0::Constant>(element::boolean, Shape{}, true));

    auto loop = std::make_shared<op::v5::Loop>(trip_count, exec_condition);
    context.mark_node(loop);

    auto x_input = std::make_shared<v0::Parameter>(x.get_element_type(), x.get_partial_shape());
    auto y_input = std::make_shared<v0::Parameter>(y.get_element_type(), y.get_partial_shape());

    x_input->set_element_type(x.get_element_type());
    y_input->set_element_type(y.get_element_type());
    auto zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero_i32, x_input));
    auto one = context.mark_node(std::make_shared<v1::ConvertLike>(one_i32, x_input));
    auto condition = context.mark_node(std::make_shared<v1::NotEqual>(y_input, zero));
    // Guard against integer modulo by zero for zero operands or already-converged lanes.
    auto safe_y = context.mark_node(std::make_shared<v1::Select>(condition, y_input, one));
    auto mod = context.mark_node(std::make_shared<v1::Mod>(x_input, safe_y));
    auto new_x = context.mark_node(std::make_shared<v1::Select>(condition, y_input, x_input));
    auto new_y = context.mark_node(std::make_shared<v1::Select>(condition, mod, zero));

    auto flat_shape = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {-1}));
    auto reshaped_condition = context.mark_node(std::make_shared<v1::Reshape>(condition, flat_shape, false));
    auto axis = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto reduced_condition = context.mark_node(std::make_shared<v1::ReduceLogicalOr>(reshaped_condition, axis));

    auto body =
        std::make_shared<Model>(OutputVector{new_x, new_y, reduced_condition}, ParameterVector{x_input, y_input});
    loop->set_function(body);

    loop->set_special_body_ports({-1, 2});

    loop->set_merged_input(x_input, x, new_x);
    loop->set_merged_input(y_input, y, new_y);

    auto gcd_output = loop->get_iter_value(new_x, -1);
    return context.mark_node(std::make_shared<v0::Abs>(gcd_output));
}
}  // namespace

OutputVector translate_gcd(const NodeContext& context) {
    num_inputs_check(context, 2, 2);
    Output<Node> x;
    Output<Node> y;
    std::tie(x, y) = get_inputs_with_promoted_types(context, 0, 1);
    return {compute_gcd(context, x, y)};
}

OutputVector translate_lcm(const NodeContext& context) {
    num_inputs_check(context, 2, 3);
    Output<Node> x;
    Output<Node> y;
    std::tie(x, y) = get_inputs_with_promoted_types(context, 0, 1);
    if (x.get_element_type().is_dynamic() || x.get_element_type().is_signed()) {
        x = context.mark_node(std::make_shared<v0::Abs>(x));
        y = context.mark_node(std::make_shared<v0::Abs>(y));
    }
    auto g = compute_gcd(context, x, y);
    auto zero_i32 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    auto zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero_i32, x));
    auto one_i32 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {1}));
    auto one = context.mark_node(std::make_shared<v1::ConvertLike>(one_i32, x));
    auto g_is_zero = context.mark_node(std::make_shared<v1::Equal>(g, zero));
    auto safe_g = context.mark_node(std::make_shared<v1::Select>(g_is_zero, one, g));
    auto div = context.mark_node(std::make_shared<v1::Divide>(x, safe_g));
    Output<Node> res = context.mark_node(std::make_shared<v1::Multiply>(div, y));
    if (!context.input_is_none(2)) {
        auto out = context.get_input(2);
        res = context.mark_node(std::make_shared<v1::ConvertLike>(res, out));
        context.mutate_input(2, res);
    }
    return {res};
}

}  // namespace ov::frontend::pytorch::op
