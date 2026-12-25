// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/matmul.hpp"
#include "pt_framework_node.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_sparse_mm(const NodeContext& context) {
    // aten::_sparse_mm(Tensor sparse, Tensor dense) -> Tensor
    //
    // For the dense-input, dense-output export pattern
    // torch.sparse.mm(lhs.to_sparse(), rhs), both operands are dense OpenVINO
    // tensors (aten::to_sparse is identity), so this is equivalent to MatMul.
    num_inputs_check(context, 2, 2);
    PYTORCH_OP_CONVERSION_CHECK(!context.input_is_none(0) && !context.input_is_none(1),
                                "aten::_sparse_mm inputs should not be None.");
    auto lhs = context.get_input(0);
    auto rhs = context.get_input(1);
    PYTORCH_OP_CONVERSION_CHECK(!ov::as_type_ptr<PtFrameworkNode>(lhs.get_node_shared_ptr()) &&
                                    !ov::as_type_ptr<PtFrameworkNode>(rhs.get_node_shared_ptr()),
                                "aten::_sparse_mm on unconverted sparse tensors is not supported.");
    return {context.mark_node(std::make_shared<v0::MatMul>(lhs, rhs))};
}

}  // namespace ov::frontend::pytorch::op
