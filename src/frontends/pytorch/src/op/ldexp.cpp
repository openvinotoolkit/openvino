// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_ldexp(const NodeContext& context) {
    num_inputs_check(context, 2, 3);
    auto x = get_input_with_floating_type(context, 0);
    auto i = context.get_input(1);

    Output<Node> res;
    if (i.get_element_type().is_real()) {
        std::tie(x, i) = get_inputs_with_promoted_types(context, 0, 1);
        auto two_f32 = context.mark_node(v0::Constant::create(element::f32, Shape{}, {2.0f}));
        auto two = context.mark_node(std::make_shared<v1::ConvertLike>(two_f32, x));
        auto scale = context.mark_node(std::make_shared<v1::Power>(two, i));
        res = context.mark_node(std::make_shared<v1::Multiply>(x, scale));
    } else {
        // Compute in f64 (unless x is already f64) so subnormal scaling rounds only once
        // when converting back to x's dtype.
        auto orig_type = x.get_element_type();
        auto work_type = (orig_type == element::f64) ? element::f64 : element::f32;
        if (orig_type.is_static() && orig_type != element::f64) {
            work_type = element::f64;
        }
        auto x_w = context.mark_node(std::make_shared<v0::Convert>(x, work_type));

        // Split integer exponent into three parts (i1, i2, i3) so intermediate 2^i_k factors
        // remain representable without overflow/underflow.
        auto i_i64 = context.mark_node(std::make_shared<v0::Convert>(i, element::i64));
        auto three_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {3}));
        auto two_i64 = context.mark_node(v0::Constant::create(element::i64, Shape{}, {2}));
        auto i1 = context.mark_node(std::make_shared<v1::Divide>(i_i64, three_i64));
        auto rem = context.mark_node(std::make_shared<v1::Subtract>(i_i64, i1));
        auto i2 = context.mark_node(std::make_shared<v1::Divide>(rem, two_i64));
        auto i3 = context.mark_node(std::make_shared<v1::Subtract>(rem, i2));

        auto exp1 = context.mark_node(std::make_shared<v0::Convert>(i1, work_type));
        auto exp2 = context.mark_node(std::make_shared<v0::Convert>(i2, work_type));
        auto exp3 = context.mark_node(std::make_shared<v0::Convert>(i3, work_type));

        auto two_w = context.mark_node(v0::Constant::create(work_type, Shape{}, {2.0}));
        auto zero_w = context.mark_node(v0::Constant::create(work_type, Shape{}, {0.0}));
        auto inf_w = context.mark_node(
            v0::Constant::create(work_type, Shape{}, {std::numeric_limits<double>::infinity()}));

        auto scale1 = context.mark_node(std::make_shared<v1::Power>(two_w, exp1));
        auto scale2 = context.mark_node(std::make_shared<v1::Power>(two_w, exp2));
        auto scale3 = context.mark_node(std::make_shared<v1::Power>(two_w, exp3));

        auto step1 = context.mark_node(std::make_shared<v1::Multiply>(x_w, scale1));
        auto step2 = context.mark_node(std::make_shared<v1::Multiply>(step1, scale2));
        auto scaled = context.mark_node(std::make_shared<v1::Multiply>(step2, scale3));

        // Preserve x for 0 (+/-0.0), +/-inf, and NaN so large exponents never turn them into NaN.
        auto x_is_zero = context.mark_node(std::make_shared<v1::Equal>(x_w, zero_w));
        auto abs_x = context.mark_node(std::make_shared<v0::Abs>(x_w));
        auto x_is_inf = context.mark_node(std::make_shared<v1::Equal>(abs_x, inf_w));
        auto x_is_nan = context.mark_node(std::make_shared<v10::IsNaN>(x_w));
        auto zero_or_inf = context.mark_node(std::make_shared<v1::LogicalOr>(x_is_zero, x_is_inf));
        auto preserve_x = context.mark_node(std::make_shared<v1::LogicalOr>(zero_or_inf, x_is_nan));
        auto res_w = context.mark_node(std::make_shared<v1::Select>(preserve_x, x_w, scaled));

        res = context.mark_node(std::make_shared<v1::ConvertLike>(res_w, x));
    }

    if (!context.input_is_none(2)) {
        auto out = context.get_input(2);
        res = context.mark_node(std::make_shared<v1::ConvertLike>(res, out));
        context.mutate_input(2, res);
    }
    return {res};
}

}  // namespace ov::frontend::pytorch::op
