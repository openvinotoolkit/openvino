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

// ggml_vec_expm1_f32 uses expm1f.
OutputVector translate_unary_expm1(const NodeContext& context) {
    return translate_in_f32(context, [](const Output<Node>& x) -> Output<Node> {
        return accurate_expm1(x);
    });
}

// ggml softplus: log1p(exp(x)), computed as max(x, 0) + log1p(exp(-|x|)). log(1 + y) loses a small y to rounding in
// 1 + y (all of it below x = -16 in f32), so y < 0.01 takes the series y - y^2/2 + y^3/3 - y^4/4.
OutputVector translate_unary_softplus(const NodeContext& context) {
    return translate_in_f32(context, [](const Output<Node>& x) -> Output<Node> {
        const auto type = x.get_element_type();
        auto y = std::make_shared<ov::op::v0::Exp>(
            std::make_shared<ov::op::v0::Negative>(std::make_shared<ov::op::v0::Abs>(x)));
        Output<Node> series = std::make_shared<ov::op::v1::Multiply>(y, scalar(type, 0.25f));
        series = std::make_shared<ov::op::v1::Subtract>(scalar(type, 1.0f / 3), series);
        series = std::make_shared<ov::op::v1::Subtract>(scalar(type, 0.5f),
                                                        std::make_shared<ov::op::v1::Multiply>(y, series));
        series = std::make_shared<ov::op::v1::Subtract>(scalar(type, 1.0f),
                                                        std::make_shared<ov::op::v1::Multiply>(y, series));
        series = std::make_shared<ov::op::v1::Multiply>(y, series);
        auto direct = std::make_shared<ov::op::v0::Log>(std::make_shared<ov::op::v1::Add>(scalar(type, 1.0f), y));
        auto small = std::make_shared<ov::op::v1::Less>(y, scalar(type, 0.01f));
        auto log1p = std::make_shared<ov::op::v1::Select>(small, series, direct);
        return std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v0::Relu>(x), log1p);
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
