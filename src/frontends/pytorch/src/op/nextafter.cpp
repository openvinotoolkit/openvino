// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>
#include <limits>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_nextafter(const NodeContext& context) {
    num_inputs_check(context, 2, 3);
    Output<Node> x;
    Output<Node> y;
    std::tie(x, y) = get_inputs_with_promoted_types(context, 0, 1);

    auto orig_type = get_input_element_type(context, 0);
    if (orig_type.is_dynamic() || !orig_type.is_real()) {
        if (orig_type.is_dynamic()) {
            orig_type = element::f32;
        } else {
            orig_type = element::f32;
            x = context.mark_node(std::make_shared<v0::Convert>(x, orig_type));
            y = context.mark_node(std::make_shared<v0::Convert>(y, orig_type));
        }
    }

    double mantissa_bits = 23.0;
    double min_subnormal_val = std::ldexp(1.0, -149);
    double max_finite_val = static_cast<double>(std::numeric_limits<float>::max());
    if (orig_type == element::f64) {
        mantissa_bits = 52.0;
        min_subnormal_val = std::ldexp(1.0, -1074);
        max_finite_val = std::numeric_limits<double>::max();
    } else if (orig_type == element::f16) {
        mantissa_bits = 10.0;
        min_subnormal_val = std::ldexp(1.0, -24);
        max_finite_val = 65504.0;
    } else if (orig_type == element::bf16) {
        mantissa_bits = 7.0;
        min_subnormal_val = std::ldexp(1.0, -133);
        max_finite_val = std::ldexp(255.0, 120);
    }

    // Compute in f64 (or orig_type when f64) so exp/power math stays exact even for f16/bf16.
    auto work_type = (orig_type == element::f64) ? element::f64 : element::f32;
    auto x_w = (orig_type == work_type) ? x : context.mark_node(std::make_shared<v0::Convert>(x, work_type));
    auto y_w = (orig_type == work_type) ? y : context.mark_node(std::make_shared<v0::Convert>(y, work_type));

    auto zero = context.mark_node(v0::Constant::create(work_type, Shape{}, {0.0}));
    auto neg_zero = context.mark_node(v0::Constant::create(work_type, Shape{}, {-0.0}));
    auto one = context.mark_node(v0::Constant::create(work_type, Shape{}, {1.0}));
    auto two = context.mark_node(v0::Constant::create(work_type, Shape{}, {2.0}));
    auto half = context.mark_node(v0::Constant::create(work_type, Shape{}, {0.5}));
    auto neg_one = context.mark_node(v0::Constant::create(work_type, Shape{}, {-1.0}));
    auto ln2 = context.mark_node(v0::Constant::create(work_type, Shape{}, {std::log(2.0)}));
    auto mantissa = context.mark_node(v0::Constant::create(work_type, Shape{}, {mantissa_bits}));
    auto min_sub = context.mark_node(v0::Constant::create(work_type, Shape{}, {min_subnormal_val}));
    auto pos_max = context.mark_node(v0::Constant::create(work_type, Shape{}, {max_finite_val}));
    auto neg_max = context.mark_node(v0::Constant::create(work_type, Shape{}, {-max_finite_val}));
    auto pos_inf =
        context.mark_node(v0::Constant::create(work_type, Shape{}, {std::numeric_limits<double>::infinity()}));
    auto neg_inf =
        context.mark_node(v0::Constant::create(work_type, Shape{}, {-std::numeric_limits<double>::infinity()}));

    auto abs_x = context.mark_node(std::make_shared<v0::Abs>(x_w));
    auto safe_abs_x = context.mark_node(std::make_shared<v1::Maximum>(abs_x, min_sub));
    auto log_safe_abs_x = context.mark_node(std::make_shared<v0::Log>(safe_abs_x));
    auto log2_x = context.mark_node(std::make_shared<v1::Divide>(log_safe_abs_x, ln2));
    auto exp_val = context.mark_node(std::make_shared<v0::Floor>(log2_x));

    // Correct any rounding error in log2(abs_x) at exact powers of two.
    auto pow2_exp = context.mark_node(std::make_shared<v1::Power>(two, exp_val));
    auto pow2_next = context.mark_node(std::make_shared<v1::Multiply>(pow2_exp, two));
    auto ge_pow2_next = context.mark_node(std::make_shared<v1::GreaterEqual>(safe_abs_x, pow2_next));
    auto exp_plus_one = context.mark_node(std::make_shared<v1::Add>(exp_val, one));
    exp_val = context.mark_node(std::make_shared<v1::Select>(ge_pow2_next, exp_plus_one, exp_val));

    auto lt_pow2_exp = context.mark_node(std::make_shared<v1::Less>(safe_abs_x, pow2_exp));
    auto exp_minus_one = context.mark_node(std::make_shared<v1::Subtract>(exp_val, one));
    exp_val = context.mark_node(std::make_shared<v1::Select>(lt_pow2_exp, exp_minus_one, exp_val));

    auto ulp_exp = context.mark_node(std::make_shared<v1::Subtract>(exp_val, mantissa));
    auto raw_ulp = context.mark_node(std::make_shared<v1::Power>(two, ulp_exp));
    auto ulp = context.mark_node(std::make_shared<v1::Maximum>(raw_ulp, min_sub));

    // At an exact power of 2 moving toward 0, the representable step is ulp / 2.
    auto pow2_exact = context.mark_node(std::make_shared<v1::Power>(two, exp_val));
    auto is_pow2 = context.mark_node(std::make_shared<v1::Equal>(abs_x, pow2_exact));
    auto x_gt_zero = context.mark_node(std::make_shared<v1::Greater>(x_w, zero));
    auto y_lt_x = context.mark_node(std::make_shared<v1::Less>(y_w, x_w));
    auto pos_toward_zero = context.mark_node(std::make_shared<v1::LogicalAnd>(x_gt_zero, y_lt_x));
    auto x_lt_zero = context.mark_node(std::make_shared<v1::Less>(x_w, zero));
    auto y_gt_x = context.mark_node(std::make_shared<v1::Greater>(y_w, x_w));
    auto neg_toward_zero = context.mark_node(std::make_shared<v1::LogicalAnd>(x_lt_zero, y_gt_x));
    auto moving_toward_zero = context.mark_node(std::make_shared<v1::LogicalOr>(pos_toward_zero, neg_toward_zero));

    auto ulp_times_half = context.mark_node(std::make_shared<v1::Multiply>(ulp, half));
    auto half_ulp = context.mark_node(std::make_shared<v1::Maximum>(ulp_times_half, min_sub));
    auto pow2_and_toward_zero = context.mark_node(std::make_shared<v1::LogicalAnd>(is_pow2, moving_toward_zero));
    auto step = context.mark_node(std::make_shared<v1::Select>(pow2_and_toward_zero, half_ulp, ulp));

    auto x_lt_y = context.mark_node(std::make_shared<v1::Less>(x_w, y_w));
    auto dir = context.mark_node(std::make_shared<v1::Select>(x_lt_y, one, neg_one));
    auto signed_step = context.mark_node(std::make_shared<v1::Multiply>(dir, step));
    auto moved = context.mark_node(std::make_shared<v1::Add>(x_w, signed_step));

    // Preserve -0.0 when stepping from the smallest negative subnormal toward 0.
    auto moved_is_zero = context.mark_node(std::make_shared<v1::Equal>(moved, zero));
    auto is_neg_sub_to_zero = context.mark_node(std::make_shared<v1::LogicalAnd>(x_lt_zero, moved_is_zero));
    moved = context.mark_node(std::make_shared<v1::Select>(is_neg_sub_to_zero, neg_zero, moved));

    auto from_zero = context.mark_node(std::make_shared<v1::Multiply>(dir, min_sub));
    auto x_is_zero = context.mark_node(std::make_shared<v1::Equal>(x_w, zero));
    auto res_w = context.mark_node(std::make_shared<v1::Select>(x_is_zero, from_zero, moved));

    // Stepping away from +/-inf yields +/-max_finite.
    auto is_pos_inf = context.mark_node(std::make_shared<v1::Equal>(x_w, pos_inf));
    auto pos_inf_step = context.mark_node(std::make_shared<v1::LogicalAnd>(is_pos_inf, y_lt_x));
    res_w = context.mark_node(std::make_shared<v1::Select>(pos_inf_step, pos_max, res_w));

    auto is_neg_inf = context.mark_node(std::make_shared<v1::Equal>(x_w, neg_inf));
    auto neg_inf_step = context.mark_node(std::make_shared<v1::LogicalAnd>(is_neg_inf, y_gt_x));
    res_w = context.mark_node(std::make_shared<v1::Select>(neg_inf_step, neg_max, res_w));

    auto x_eq_y = context.mark_node(std::make_shared<v1::Equal>(x_w, y_w));
    res_w = context.mark_node(std::make_shared<v1::Select>(x_eq_y, y_w, res_w));

    auto y_is_nan = context.mark_node(std::make_shared<v10::IsNaN>(y_w));
    res_w = context.mark_node(std::make_shared<v1::Select>(y_is_nan, y_w, res_w));

    auto x_is_nan = context.mark_node(std::make_shared<v10::IsNaN>(x_w));
    res_w = context.mark_node(std::make_shared<v1::Select>(x_is_nan, x_w, res_w));

    Output<Node> res =
        (orig_type == work_type) ? res_w : context.mark_node(std::make_shared<v0::Convert>(res_w, orig_type));
    if (!context.input_is_none(2)) {
        auto out = context.get_input(2);
        res = context.mark_node(std::make_shared<v1::ConvertLike>(res, out));
        context.mutate_input(2, res);
    }
    return {res};
}

}  // namespace ov::frontend::pytorch::op
