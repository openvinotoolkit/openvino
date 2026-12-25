// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "pt_framework_node.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

OutputVector translate_to_sparse(const NodeContext& context) {
    // aten::to_sparse(Tensor self) -> Tensor
    // aten::to_sparse.sparse_dim(Tensor self, int sparse_dim) -> Tensor
    // aten.to_sparse.default(Tensor self, *, Layout? layout=None) -> Tensor
    //
    // Identity only for a dense OpenVINO tensor with the default layout, which is
    // the torch.sparse.mm(lhs.to_sparse(), rhs) export pattern. Layout / sparse_dim
    // arguments that would change the conversion are rejected so this is not a
    // global dense passthrough of arbitrary to_sparse() uses.
    num_inputs_check(context, 1, 1);
    PYTORCH_OP_CONVERSION_CHECK(!context.has_attribute("layout"),
                                "aten::to_sparse with a layout argument is not supported. "
                                "Only the dense default-layout pattern is converted.");

    auto data = context.get_input(0);
    PYTORCH_OP_CONVERSION_CHECK(!ov::as_type_ptr<PtFrameworkNode>(data.get_node_shared_ptr()),
                                "aten::to_sparse on an unconverted (sparse) input is not supported.");
    return {data};
}

}  // namespace ov::frontend::pytorch::op
