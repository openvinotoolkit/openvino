// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>
#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

// GGML defaults to the last dimension with rank preserved. Native builders
// may select another OpenVINO axis, e.g. the residual stream dimension.
OutputVector translate_mean(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    const auto axes = context.get_attribute<std::vector<int64_t>>("axes", {-1});
    const auto keep_dims = context.get_attribute<bool>("keep_dims", true);
    auto res = std::make_shared<ov::op::v1::ReduceMean>(
        context.get_input(0),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes),
        keep_dims);

    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
