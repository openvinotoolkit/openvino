// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pyopenvino/graph/ops/internal/mla_extension.hpp"

#include "openvino/core/op_extension.hpp"
#include "openvino/op/multi_head_latent_attention.hpp"
#include "pyopenvino/core/common.hpp"

namespace py = pybind11;

void regclass_graph_op_MultiHeadLatentAttention(py::module m) {
    using ov::op::internal::MultiHeadLatentAttention;
    py::class_<ov::OpExtension<MultiHeadLatentAttention>,
               std::shared_ptr<ov::OpExtension<MultiHeadLatentAttention>>,
               ov::Extension>(m, "_MultiHeadLatentAttentionExtension")
        .def(py::init<>())
        .doc() = "Extension that registers MultiHeadLatentAttention for IR deserialization. "
                 "Pass an instance to core.add_extension() before reading an IR that contains this op.";
}
