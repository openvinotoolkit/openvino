// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/power.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

OutputVector translate_pow(const NodeContext& context) {
    num_inputs_check(context, 2, 2);
    auto lhs = context.get_input(0);
    auto rhs = context.get_input(1);
    auto inplace = normalize_op_type(context.get_op_type()) == "aten::pow_";
    if (inplace) {
        rhs = context.mark_node(std::make_shared<ov::op::v1::ConvertLike>(rhs, lhs));
    } else {
        std::tie(lhs, rhs) = get_inputs_with_promoted_types(context, 0, 1);
    }
    auto res = context.mark_node(std::make_shared<ov::op::v1::Power>(lhs, rhs));
    if (inplace) {
        context.mutate_input(0, res);
    }
    return {res};
}

}  // namespace ov::frontend::pytorch::op
