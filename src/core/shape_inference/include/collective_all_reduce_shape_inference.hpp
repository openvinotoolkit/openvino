// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/collective_all_reduce.hpp"
#include "utils.hpp"

namespace ov::op::internal {
template <class TShape, class TRShape = result_shape_t<TShape>>
std::vector<TRShape> shape_infer(const CollectiveAllReduce* op, const std::vector<TShape>& input_shapes) {
    NODE_SHAPE_INFER_CHECK(op, input_shapes, input_shapes.size() == 1);
    return {TRShape(input_shapes[0])};
}
}  // namespace ov::op::internal
