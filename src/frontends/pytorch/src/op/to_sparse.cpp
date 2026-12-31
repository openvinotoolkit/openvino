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
    // Identity only for the torch.export pattern torch.sparse.mm(lhs.to_sparse(), rhs):
    // a dense OpenVINO tensor, default layout, every FX consumer is aten::_sparse_mm
    // with this node as the sparse (first) operand, and a dense RHS/output.
    // Standalone, returned, or sparse-sparse uses are rejected so this is not a
    // global dense passthrough of arbitrary to_sparse() uses.
    num_inputs_check(context, 1, 1);
    PYTORCH_OP_CONVERSION_CHECK(!context.has_attribute("layout"),
                                "aten::to_sparse with a layout argument is not supported. "
                                "Only the dense default-layout pattern is converted.");

    const auto consumed_only_by_sparse_mm =
        context.get_decoder()->get_attribute("__openvino_consumed_only_by_sparse_mm");
    PYTORCH_OP_CONVERSION_CHECK(
        consumed_only_by_sparse_mm.is<std::string>() && consumed_only_by_sparse_mm.as<std::string>() == "true",
        "aten::to_sparse is converted only when every consumer is "
        "aten::_sparse_mm with a dense RHS and dense output. Standalone, "
        "returned, or sparse-sparse uses are not supported.");

    auto data = context.get_input(0);
    PYTORCH_OP_CONVERSION_CHECK(!ov::as_type_ptr<PtFrameworkNode>(data.get_node_shared_ptr()),
                                "aten::to_sparse on an unconverted (sparse) input is not supported.");
    return {data};
}

}  // namespace ov::frontend::pytorch::op
