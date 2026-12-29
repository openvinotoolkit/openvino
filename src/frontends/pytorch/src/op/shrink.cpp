// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/is_nan.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_hardshrink(const NodeContext& context) {
    // aten::hardshrink(Tensor self, Scalar lambd=0.5) -> Tensor
    // aten::hardshrink.out(Tensor self, Scalar lambd=0.5, *, Tensor(a!) out) -> Tensor(a!)
    num_inputs_check(context, 1, 3);
    auto x = context.get_input(0);
    Output<Node> lambd;
    if (context.input_is_none(1)) {
        lambd = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.5f}));
    } else {
        lambd = context.get_input(1);
    }

    auto x_type = x.get_element_type();
    Output<Node> x_cmp = x;
    Output<Node> lambd_cmp;
    if (x_type == element::f16 || x_type == element::bf16) {
        x_cmp = context.mark_node(std::make_shared<v0::Convert>(x, element::f32));
        lambd_cmp = context.mark_node(std::make_shared<v0::Convert>(lambd, element::f32));
    } else {
        lambd_cmp = context.mark_node(std::make_shared<v1::ConvertLike>(lambd, x));
    }

    auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.0f}));
    zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero, x));

    auto abs_x = context.mark_node(std::make_shared<v0::Abs>(x_cmp));
    auto gt = context.mark_node(std::make_shared<v1::Greater>(abs_x, lambd_cmp));
    auto is_nan_x = context.mark_node(std::make_shared<v10::IsNaN>(x_cmp));
    auto is_nan_lambd = context.mark_node(std::make_shared<v10::IsNaN>(lambd_cmp));
    auto is_nan = context.mark_node(std::make_shared<v1::LogicalOr>(is_nan_x, is_nan_lambd));
    auto mask = context.mark_node(std::make_shared<v1::LogicalOr>(gt, is_nan));
    auto res = context.mark_node(std::make_shared<v1::Select>(mask, x, zero));

    return {res};
}

OutputVector translate_softshrink(const NodeContext& context) {
    // aten::softshrink(Tensor self, Scalar lambd=0.5) -> Tensor
    // aten::softshrink.out(Tensor self, Scalar lambd=0.5, *, Tensor(a!) out) -> Tensor(a!)
    num_inputs_check(context, 1, 3);
    auto x = context.get_input(0);
    Output<Node> lambd;
    if (context.input_is_none(1)) {
        lambd = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.5f}));
    } else {
        lambd = context.get_input(1);
        if (auto const_lambd = ov::as_type_ptr<v0::Constant>(lambd.get_node_shared_ptr())) {
            auto val = const_lambd->cast_vector<double>();
            if (!val.empty()) {
                PYTORCH_OP_CONVERSION_CHECK(val[0] >= 0.0, "lambda for aten::softshrink must be non-negative");
            }
        }
    }

    auto x_type = x.get_element_type();
    bool upcast = (x_type == element::f16 || x_type == element::bf16);
    Output<Node> x_cmp = upcast ? context.mark_node(std::make_shared<v0::Convert>(x, element::f32)) : x;
    Output<Node> lambd_cmp = upcast ? context.mark_node(std::make_shared<v0::Convert>(lambd, element::f32))
                                    : context.mark_node(std::make_shared<v1::ConvertLike>(lambd, x));

    auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.0f}));
    zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero, x_cmp));

    auto neg_lambd = context.mark_node(std::make_shared<v0::Negative>(lambd_cmp));
    auto sub = context.mark_node(std::make_shared<v1::Subtract>(x_cmp, lambd_cmp));
    auto add = context.mark_node(std::make_shared<v1::Add>(x_cmp, lambd_cmp));

    auto gt = context.mark_node(std::make_shared<v1::Greater>(x_cmp, lambd_cmp));
    auto lt = context.mark_node(std::make_shared<v1::Less>(x_cmp, neg_lambd));

    auto select_pos = context.mark_node(std::make_shared<v1::Select>(gt, sub, zero));
    auto select_neg = context.mark_node(std::make_shared<v1::Select>(lt, add, select_pos));

    auto is_nan = context.mark_node(std::make_shared<v10::IsNaN>(x_cmp));
    auto res = context.mark_node(std::make_shared<v1::Select>(is_nan, x_cmp, select_neg));
    if (upcast) {
        res = context.mark_node(std::make_shared<v1::ConvertLike>(res, x));
    }

    return {res};
}

}  // namespace ov::frontend::pytorch::op
