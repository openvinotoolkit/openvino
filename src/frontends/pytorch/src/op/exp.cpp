// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/exp.hpp"

#include "openvino/frontend/complex_type_mark.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/power.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_exp(const NodeContext& context) {
    num_inputs_check(context, 1, 2, true);

    auto x = context.get_input(0);
    // This const only needed for type alignment
    auto dummy_const = context.mark_node(v0::Constant::create(element::f32, Shape({}), {0.5}))->output(0);
    align_eltwise_input_types(context, x, dummy_const, false, true);

    auto exp = ComplexTypeMark::exp(context, x);

    return {exp};
}

OutputVector translate_exp2(const NodeContext& context) {
    // torch.exp2 returns a tensor with 2 raised to the power of the elements of input.
    num_inputs_check(context, 1, 2);
    auto x = get_input_with_floating_type(context, 0);
    auto two = context.mark_node(v0::Constant::create(element::f32, Shape{}, {2}));
    two = context.mark_node(std::make_shared<v1::ConvertLike>(two, x));
    auto exp2 = context.mark_node(std::make_shared<v1::Power>(two, x));
    if (!context.input_is_none(1)) {
        // The result has the type of the out tensor, which can differ from the type of input.
        exp2 = context.mark_node(std::make_shared<v1::ConvertLike>(exp2, context.get_input(1)));
    }
    return {exp2};
}

}  // namespace ov::frontend::pytorch::op