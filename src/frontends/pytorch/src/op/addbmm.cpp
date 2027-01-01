// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/select.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
// Multiplies x by a scalar. PyTorch ignores the content of x when the scalar is 0, so NaN and inf in it must not reach
// the result.
Output<Node> scale(const NodeContext& context, const Output<Node>& x, const Output<Node>& scalar) {
    auto scalar_converted = context.mark_node(std::make_shared<v1::ConvertLike>(scalar, x));
    auto scaled = context.mark_node(std::make_shared<v1::Multiply>(x, scalar_converted));
    const auto scalar_const = ov::util::get_constant_from_source(scalar);
    if (scalar_const && scalar_const->cast_vector<float>()[0] != 0.0f) {
        return scaled;
    }
    auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0}));
    auto zero_converted = context.mark_node(std::make_shared<v1::ConvertLike>(zero, x));
    auto is_zero = context.mark_node(std::make_shared<v1::Equal>(scalar_converted, zero_converted));
    return context.mark_node(std::make_shared<v1::Select>(is_zero, zero_converted, scaled));
}

OutputVector translate_addbmm_common(const NodeContext& context, const Output<Node>& beta, const Output<Node>& alpha) {
    auto input = context.get_input(0);
    auto batch1 = context.get_input(1);
    auto batch2 = context.get_input(2);

    auto bmm = context.mark_node(std::make_shared<v0::MatMul>(batch1, batch2));
    auto batch_axis = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    auto sum = context.mark_node(std::make_shared<v1::ReduceSum>(bmm, batch_axis, false));
    auto input_beta = scale(context, input, beta);
    auto sum_alpha = scale(context, sum, alpha);
    return {context.mark_node(std::make_shared<v1::Add>(input_beta, sum_alpha))};
}
}  // namespace

OutputVector translate_addbmm(const NodeContext& context) {
    // aten::addbmm(Tensor self, Tensor batch1, Tensor batch2, *, Scalar beta=1, Scalar alpha=1) -> Tensor
    // aten::addbmm.out(Tensor self, Tensor batch1, Tensor batch2, *, Scalar beta=1, Scalar alpha=1, Tensor(a!) out) ->
    // Tensor(a!)
    num_inputs_check(context, 3, 6);
    Output<Node> beta = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1}));
    Output<Node> alpha = beta;
    if (!context.input_is_none(3)) {
        beta = context.get_input(3);
    }
    if (!context.input_is_none(4)) {
        alpha = context.get_input(4);
    }
    return translate_addbmm_common(context, beta, alpha);
}

OutputVector translate_addbmm_fx(const NodeContext& context) {
    num_inputs_check(context, 3, 3);
    Output<Node> beta = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1}));
    Output<Node> alpha = beta;
    if (context.has_attribute("beta")) {
        beta = context.get_input("beta");
    }
    if (context.has_attribute("alpha")) {
        alpha = context.get_input("alpha");
    }
    return translate_addbmm_common(context, beta, alpha);
}

}  // namespace ov::frontend::pytorch::op
