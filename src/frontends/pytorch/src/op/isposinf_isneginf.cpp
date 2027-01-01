// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/is_inf.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_isneginf(const NodeContext& context) {
    // aten::isneginf(input, *, out=None)
    num_inputs_check(context, 1, 2);
    auto input = get_input_with_floating_type(context, 0);
    auto result = context.mark_node(std::make_shared<v10::IsInf>(input, v10::IsInf::Attributes(true, false)));
    if (!context.input_is_none(1)) {
        context.mutate_input(1, result);
    }
    return {result};
}

OutputVector translate_isposinf(const NodeContext& context) {
    // aten::isposinf(input, *, out=None)
    num_inputs_check(context, 1, 2);
    auto input = get_input_with_floating_type(context, 0);
    auto result = context.mark_node(std::make_shared<v10::IsInf>(input, v10::IsInf::Attributes(false, true)));
    if (!context.input_is_none(1)) {
        context.mutate_input(1, result);
    }
    return {result};
}

}  // namespace ov::frontend::pytorch::op
