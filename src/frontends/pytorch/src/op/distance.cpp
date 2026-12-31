// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
Output<Node> pairwise_distance(const NodeContext& context,
                               Output<Node> x,
                               Output<Node> y,
                               Output<Node> p,
                               Output<Node> eps,
                               bool keepdim) {
    align_eltwise_input_types(context, x, y, is_python_scalar_input(context, 0), is_python_scalar_input(context, 1));
    auto diff = context.mark_node(std::make_shared<v1::Subtract>(x, y));
    auto eps_like = context.mark_node(std::make_shared<v1::ConvertLike>(eps, diff));
    auto diff_with_eps = context.mark_node(std::make_shared<v1::Add>(diff, eps_like));
    auto abs_diff = context.mark_node(std::make_shared<v0::Abs>(diff_with_eps));

    Output<Node> result;
    auto p_const = ov::util::get_constant_from_source(p);
    auto minus_one = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {-1}));

    if (p_const) {
        auto p_val = p_const->cast_vector<double>()[0];
        if (std::isinf(p_val)) {
            result = context.mark_node(std::make_shared<v1::ReduceMax>(abs_diff, minus_one, keepdim));
        } else if (p_val == 0.0) {
            auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.0f}));
            auto zero_like = context.mark_node(std::make_shared<v1::ConvertLike>(zero, abs_diff));
            auto ne = context.mark_node(std::make_shared<v1::NotEqual>(abs_diff, zero_like));
            auto cast = context.mark_node(std::make_shared<v1::ConvertLike>(ne, abs_diff));
            result = context.mark_node(std::make_shared<v1::ReduceSum>(cast, minus_one, keepdim));
        }
    }

    if (!result.get_node()) {
        auto one = context.mark_node(v0::Constant::create(p.get_element_type(), Shape{}, {1}));
        auto inv_p = context.mark_node(std::make_shared<v1::Divide>(one, p));
        auto powered = context.mark_node(std::make_shared<v1::Power>(abs_diff, p));
        auto summed = context.mark_node(std::make_shared<v1::ReduceSum>(powered, minus_one, keepdim));
        result = context.mark_node(std::make_shared<v1::Power>(summed, inv_p));
    }

    return result;
}
}  // namespace

OutputVector translate_cdist(const NodeContext& context) {
    // aten::cdist(Tensor x1, Tensor x2, float p=2., int? compute_mode=None) -> Tensor
    // compute_mode can be ignored as we will always use matrix multiplication for euclidean distance computation
    num_inputs_check(context, 2, 4);
    auto x = context.get_input(0);
    auto y = context.get_input(1);
    Output<Node> p = context.mark_node(v0::Constant::create(element::f32, Shape{}, {2.0}));
    if (!context.input_is_none(2)) {
        p = context.get_input(2);
        p = context.mark_node(std::make_shared<v0::Convert>(p, element::f32));
    }
    auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i32));
    auto input_rank = context.mark_node(std::make_shared<v3::ShapeOf>(input_shape, element::i32));
    auto one = context.mark_node(v0::Constant::create(element::i32, Shape{}, {1}));
    auto two = context.mark_node(v0::Constant::create(element::i32, Shape{}, {2}));
    auto x_unsqueeze_ax = context.mark_node(std::make_shared<v1::Subtract>(input_rank, one));
    auto y_unsqueeze_ax = context.mark_node(std::make_shared<v1::Subtract>(input_rank, two));
    auto x_unsqueeze = context.mark_node(std::make_shared<v0::Unsqueeze>(x, x_unsqueeze_ax));
    auto y_unsqueeze = context.mark_node(std::make_shared<v0::Unsqueeze>(y, y_unsqueeze_ax));
    auto eps = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.0f}));
    auto result = pairwise_distance(context, x_unsqueeze, y_unsqueeze, p, eps, false);
    return {result};
};

OutputVector translate_pairwise_distance(const NodeContext& context) {
    // aten::pairwise_distance(Tensor x1, Tensor x2, float p=2., float eps=9.9999999999999995e-07, bool keepdim=False)
    num_inputs_check(context, 2, 5);
    auto x = context.get_input(0);
    auto y = context.get_input(1);
    Output<Node> p = context.mark_node(v0::Constant::create(element::f32, Shape{}, {2.0}));
    Output<Node> eps = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1e-06}));
    bool keepdims = false;
    if (!context.input_is_none(2)) {
        p = context.get_input(2);
        p = context.mark_node(std::make_shared<v0::Convert>(p, element::f32));
    }
    if (!context.input_is_none(3)) {
        eps = context.get_input(3);
        eps = context.mark_node(std::make_shared<v0::Convert>(eps, element::f32));
    }
    if (!context.input_is_none(4)) {
        keepdims = context.const_input<bool>(4);
    }
    return {pairwise_distance(context, x, y, p, eps, keepdims)};
}

}  // namespace ov::frontend::pytorch::op
