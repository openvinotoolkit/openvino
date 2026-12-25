// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_ldexp(const NodeContext& context) {
    num_inputs_check(context, 2, 3);
    auto x = context.get_input(0);
    auto i = context.get_input(1);

    if (!x.get_element_type().is_real()) {
        x = context.mark_node(std::make_shared<v0::Convert>(x, element::f32));
    }

    auto exp_f = context.mark_node(std::make_shared<v1::ConvertLike>(i, x));
    auto two = context.mark_node(std::make_shared<v1::ConvertLike>(v0::Constant::create(element::f32, Shape{}, {2.0f}), x));
    auto scale = context.mark_node(std::make_shared<v1::Power>(two, exp_f));
    auto res = context.mark_node(std::make_shared<v1::Multiply>(x, scale));

    if (!context.input_is_none(2)) {
        context.mutate_input(2, res);
    }
    return {res};
}

}  // namespace ov::frontend::pytorch::op
