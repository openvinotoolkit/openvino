// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_erfcx(const NodeContext& context) {
    // aten::special_erfcx(Tensor self) -> Tensor
    // aten::special_erfcx.out(Tensor self, Tensor(!a) out) -> Tensor(!a)
    num_inputs_check(context, 1, 2);

    auto x = get_input_with_floating_type(context, 0);

    const auto constant = [&](double value) {
        return scalar_of_same_type(context, x, value);
    };

    // For z = |x| (Numerical Recipes erfc fit with exp(-z^2) removed):
    // erfcx(z) = t * exp(P(t)), t = 1 / (1 + 0.5 * z)
    auto z = context.mark_node(std::make_shared<v0::Abs>(x));
    auto half = constant(0.5);
    auto one = constant(1.0);
    auto half_z = context.mark_node(std::make_shared<v1::Multiply>(half, z));
    auto denom = context.mark_node(std::make_shared<v1::Add>(one, half_z));
    auto t = context.mark_node(std::make_shared<v1::Divide>(one, denom));

    // Horner evaluation, highest order coefficient first
    Output<Node> poly = constant(0.17087277);
    for (const double c : {-0.82215223,
                           1.48851587,
                           -1.13520398,
                           0.27886807,
                           -0.18628806,
                           0.09678418,
                           0.37409196,
                           1.00002368,
                           -1.26551223}) {
        auto product = context.mark_node(std::make_shared<v1::Multiply>(poly, t));
        auto coefficient = constant(c);
        poly = context.mark_node(std::make_shared<v1::Add>(product, coefficient));
    }
    auto exp_poly = context.mark_node(std::make_shared<v0::Exp>(poly));
    auto positive = context.mark_node(std::make_shared<v1::Multiply>(t, exp_poly));

    // Reflection for x < 0: erfcx(x) = 2 * exp(x^2) - erfcx(-x)
    auto square = context.mark_node(std::make_shared<v1::Multiply>(x, x));
    auto exp_square = context.mark_node(std::make_shared<v0::Exp>(square));
    auto two = constant(2.0);
    auto twice = context.mark_node(std::make_shared<v1::Multiply>(two, exp_square));
    auto negative = context.mark_node(std::make_shared<v1::Subtract>(twice, positive));

    auto zero = constant(0.0);
    auto is_non_negative = context.mark_node(std::make_shared<v1::GreaterEqual>(x, zero));
    auto y = context.mark_node(std::make_shared<v1::Select>(is_non_negative, positive, negative));

    if (!context.input_is_none(1)) {
        context.mutate_input(1, y);
    }
    return {y};
}

}  // namespace ov::frontend::pytorch::op
