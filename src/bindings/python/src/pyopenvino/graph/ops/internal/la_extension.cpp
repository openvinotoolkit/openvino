// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pyopenvino/graph/ops/internal/la_extension.hpp"

#include "openvino/core/op_extension.hpp"
#include "openvino/op/linear_attention.hpp"
#include "pyopenvino/core/common.hpp"

namespace py = pybind11;

void regclass_graph_op_LinearAttention(py::module m) {
    using ov::op::internal::LinearAttention;
    py::class_<ov::OpExtension<LinearAttention>, std::shared_ptr<ov::OpExtension<LinearAttention>>, ov::Extension>(
        m,
        "_LinearAttentionExtension")
        .def(py::init<>())
        .doc() = "Extension that registers LinearAttention for IR deserialization. "
                 "Pass an instance to core.add_extension() before reading an IR that contains this op.";
}
