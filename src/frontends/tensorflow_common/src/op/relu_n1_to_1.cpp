// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_op_table.hpp"
#include "openvino/op/clamp.hpp"

namespace ov::frontend::tensorflow::op {
OutputVector translate_relu_n1_to_1_op(const NodeContext& node) {
    default_op_checks(node, 1, {});

    auto data = node.get_input(0);
    auto res = std::make_shared<ov::op::v0::Clamp>(data, -1.0, 1.0);
    set_node_name(node.get_name(), res);
    return res->outputs();
}
}  // namespace ov::frontend::tensorflow::op
