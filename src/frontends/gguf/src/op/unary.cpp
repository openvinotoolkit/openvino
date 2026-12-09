// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/hard_sigmoid.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

namespace {

Output<Node> scalar(const ov::element::Type& type, float value) {
    return ov::op::v0::Constant::create(type, ov::Shape{}, {value});
}

// The ggml reference evaluates these in f32; f16/bf16 would lose small-x digits.
template <typename Body>
OutputVector translate_in_f32(const NodeContext& context, Body body) {
    num_inputs_check(context, 1, 1);
    Output<Node> x = context.get_input(0);
    const auto type = x.get_element_type();
    if (type != ov::element::f32) {
        x = std::make_shared<ov::op::v0::Convert>(x, ov::element::f32);
    }
    Output<Node> res = body(x);
    if (type != ov::element::f32) {
        res = std::make_shared<ov::op::v0::Convert>(res, type);
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace

// ggml softplus is log1p(exp(x)); v4::SoftPlus evaluates log(exp(x) + 1), which rounds to 0 below
// x ~ -17 in f32. relu(x) + log1p(exp(-|x|)) keeps the tail, with a series for log1p of small y.
OutputVector translate_unary_softplus(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    auto x = context.get_input(0);
    const auto type = x.get_element_type();
    auto y =
        std::make_shared<ov::op::v0::Exp>(std::make_shared<ov::op::v0::Negative>(std::make_shared<ov::op::v0::Abs>(x)));
    // y - y^2/2 + y^3/3 - y^4/4: relative error below 2e-9 for y < 0.01.
    Output<Node> series = std::make_shared<ov::op::v1::Multiply>(y, scalar(type, 0.25f));
    series = std::make_shared<ov::op::v1::Subtract>(scalar(type, 1.0f / 3), series);
    series =
        std::make_shared<ov::op::v1::Subtract>(scalar(type, 0.5f), std::make_shared<ov::op::v1::Multiply>(y, series));
    series =
        std::make_shared<ov::op::v1::Subtract>(scalar(type, 1.0f), std::make_shared<ov::op::v1::Multiply>(y, series));
    series = std::make_shared<ov::op::v1::Multiply>(y, series);
    auto direct = std::make_shared<ov::op::v0::Log>(std::make_shared<ov::op::v1::Add>(scalar(type, 1.0f), y));
    auto log1p = std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Less>(y, scalar(type, 0.01f)),
                                                      series,
                                                      direct);
    auto res = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v0::Relu>(x), log1p);
    return rename_outputs_with_suffix({res}, context.get_name());
}

// ggml_vec_expm1_f32 uses expm1f; exp(x) - 1 loses a small x, so |x| <= 0.5 takes the Taylor series.
OutputVector translate_unary_expm1(const NodeContext& context) {
    return translate_in_f32(context, [](const Output<Node>& x) -> Output<Node> {
        const auto type = x.get_element_type();
        Output<Node> p = scalar(type, 1.0f / 40320.0f);
        for (float k : {1.0f / 5040.0f, 1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f}) {
            p = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(p, x), scalar(type, k));
        }
        auto series = std::make_shared<ov::op::v1::Multiply>(x, p);
        auto direct = std::make_shared<ov::op::v1::Subtract>(std::make_shared<ov::op::v0::Exp>(x), scalar(type, 1.0f));
        auto small = std::make_shared<ov::op::v1::LessEqual>(std::make_shared<ov::op::v0::Abs>(x), scalar(type, 0.5f));
        return std::make_shared<ov::op::v1::Select>(small, series, direct);
    });
}

// ggml hardsigmoid: min(1, max(0, (x + 3) / 6)).
OutputVector translate_unary_hardsigmoid(const NodeContext& context) {
    return translate_in_f32(context, [](const Output<Node>& x) -> Output<Node> {
        return std::make_shared<ov::op::v0::HardSigmoid>(x,
                                                         scalar(ov::element::f32, 1.0f / 6.0f),
                                                         scalar(ov::element::f32, 0.5f));
    });
}

// ggml round is roundf: halves round away from zero.
OutputVector translate_unary_round(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    auto res =
        std::make_shared<ov::op::v5::Round>(context.get_input(0), ov::op::v5::Round::RoundMode::HALF_AWAY_FROM_ZERO);
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
