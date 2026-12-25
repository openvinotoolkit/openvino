// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
OutputVector translate_addmm_common(const NodeContext& context, const Output<Node> beta, const Output<Node> alpha) {
    auto input = context.get_input(0);
    auto m1 = context.get_input(1);
    auto m2 = context.get_input(2);
    auto mm = context.mark_node(std::make_shared<v0::MatMul>(m1, m2));
    auto beta_converted = context.mark_node(std::make_shared<v1::ConvertLike>(beta, input));
    auto alpha_converted = context.mark_node(std::make_shared<v1::ConvertLike>(alpha, mm));

    auto masked_term = [&](const Output<Node>& x, const Output<Node>& coef) -> Output<Node> {
        auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.0f}));
        auto zero_like = context.mark_node(std::make_shared<v1::ConvertLike>(zero, coef));
        auto is_zero = context.mark_node(std::make_shared<v1::Equal>(coef, zero_like));
        auto zero_x = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0.0f}));
        auto zero_x_like = context.mark_node(std::make_shared<v1::ConvertLike>(zero_x, x));
        auto scaled = context.mark_node(std::make_shared<v1::Multiply>(x, coef));
        return context.mark_node(std::make_shared<v1::Select>(is_zero, zero_x_like, scaled));
    };

    auto input_beta = masked_term(input, beta_converted);
    Output<Node> mm_alpha;
    if (normalize_op_type(context.get_op_type()) == "aten::addmm") {
        mm_alpha = masked_term(mm, alpha_converted);
    } else {
        mm_alpha = context.mark_node(std::make_shared<v1::Multiply>(mm, alpha_converted));
    }
    return {context.mark_node(std::make_shared<v1::Add>(input_beta, mm_alpha))};
};
}  // namespace

OutputVector translate_addmm(const NodeContext& context) {
    num_inputs_check(context, 3, 5);
    auto one = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1}));
    ov::Output<Node> alpha = one;
    ov::Output<Node> beta = one;
    if (!context.input_is_none(3)) {
        beta = context.get_input(3);
    }
    if (!context.input_is_none(4)) {
        alpha = context.get_input(4);
    }
    return translate_addmm_common(context, std::move(beta), std::move(alpha));
};

OutputVector translate_addmm_fx(const NodeContext& context) {
    num_inputs_check(context, 3, 3);
    auto one = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1}));
    ov::Output<Node> alpha = one;
    ov::Output<Node> beta = one;
    if (context.has_attribute("beta")) {
        beta = context.get_input("beta");
    }
    if (context.has_attribute("alpha")) {
        alpha = context.get_input("alpha");
    }
    return translate_addmm_common(context, std::move(beta), std::move(alpha));
};

OutputVector translate_conv1d_ext(const NodeContext& context) {
    // not really a convolution, implemented based on
    // https://github.com/huggingface/transformers/blob/0ed3ffcb4461a244b87781a24e5ebd0a78f98142/src/transformers/pytorch_utils.py#L84
    num_inputs_check(context, 3, 3);
    auto x = context.get_input(0);
    auto weight = context.get_input(1);
    weight = context.mark_node(std::make_shared<ov::op::v1::ConvertLike>(weight, x));
    auto bias = context.get_input(2);
    bias = context.mark_node(std::make_shared<ov::op::v1::ConvertLike>(bias, x));

    auto mm = context.mark_node(std::make_shared<v0::MatMul>(x, weight));
    return {context.mark_node(std::make_shared<v1::Add>(mm, bias))};
};

}  // namespace ov::frontend::pytorch::op
