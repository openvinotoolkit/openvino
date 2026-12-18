// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/core/validation_util.hpp"
#include "openvino/op/collective_gather.hpp"
#include "utils.hpp"

namespace ov::op::internal {
template <class TShape, class TRShape = result_shape_t<TShape>>
std::vector<TRShape> shape_infer(const CollectiveGather* op, const std::vector<TShape>& input_shapes) {
    NODE_SHAPE_INFER_CHECK(op, input_shapes, input_shapes.size() == 1);

    auto output_shape = TRShape(input_shapes[0]);
    const auto& input_rank = output_shape.rank();
    if (input_rank.is_dynamic()) {
        return {std::move(output_shape)};
    }
    NODE_SHAPE_INFER_CHECK(op, input_shapes, input_rank.get_length() > 0, "A scalar has no axis to gather along.");
    const auto axis = ov::util::try_normalize_axis(op->get_axis(), input_rank, *op);
    // Only the root holds every slice; the others would otherwise each allocate the full tensor.
    if (op->get_group_rank() == 0) {
        using TDimValue = typename TRShape::value_type::value_type;
        output_shape[axis] *= static_cast<TDimValue>(op->get_group_size());
    }
    return {std::move(output_shape)};
}
}  // namespace ov::op::internal
