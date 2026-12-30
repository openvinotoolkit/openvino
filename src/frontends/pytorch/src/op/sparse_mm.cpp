// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "pt_framework_node.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_sparse_mm(const NodeContext& context) {
    // aten::_sparse_mm(Tensor sparse, Tensor dense) -> Tensor
    //
    // For the dense-input, dense-output export pattern
    // torch.sparse.mm(lhs.to_sparse(), rhs), both operands are dense OpenVINO
    // tensors (aten::to_sparse is identity). Implicit zeros in lhs must not
    // evaluate 0 * rhs, which is NaN when rhs is Inf/NaN; skip those products
    // the same way sparse multiplication does.
    num_inputs_check(context, 2, 2);
    PYTORCH_OP_CONVERSION_CHECK(!context.input_is_none(0) && !context.input_is_none(1),
                                "aten::_sparse_mm inputs should not be None.");
    auto lhs = context.get_input(0);
    auto rhs = context.get_input(1);
    PYTORCH_OP_CONVERSION_CHECK(!ov::as_type_ptr<PtFrameworkNode>(lhs.get_node_shared_ptr()) &&
                                    !ov::as_type_ptr<PtFrameworkNode>(rhs.get_node_shared_ptr()),
                                "aten::_sparse_mm on unconverted sparse tensors is not supported.");

    auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0}));
    zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero, lhs));
    const auto lhs_is_zero = context.mark_node(std::make_shared<v1::Equal>(lhs, zero));
    const auto axis_0 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    const auto axis_1 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {1}));
    const auto axis_2 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {2}));
    const auto lhs_u = context.mark_node(std::make_shared<v0::Unsqueeze>(lhs, axis_2));
    const auto rhs_u = context.mark_node(std::make_shared<v0::Unsqueeze>(rhs, axis_0));
    auto prod = context.mark_node(std::make_shared<v1::Multiply>(lhs_u, rhs_u));
    const auto zero_mask = context.mark_node(std::make_shared<v0::Unsqueeze>(lhs_is_zero, axis_2));
    prod = context.mark_node(std::make_shared<v1::Select>(zero_mask, zero, prod));
    return {context.mark_node(std::make_shared<v1::ReduceSum>(prod, axis_1, false))};
}

}  // namespace ov::frontend::pytorch::op
