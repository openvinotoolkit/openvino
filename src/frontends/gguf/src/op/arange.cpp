// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

// GGML_OP_ARANGE: f32 [start, stop) with step, as a rank-4 [1, 1, 1, n] tensor.
OutputVector translate_arange(const NodeContext& context) {
    num_inputs_check(context, 0, 0);
    const auto params = context.get_attribute<std::vector<float>>("arange_params");
    FRONT_END_OP_CONVERSION_CHECK(params.size() == 3 && params[2] != 0.0f,
                                  "ARANGE requires start, stop and a nonzero step");
    auto scalar = [](float v) {
        return ov::op::v0::Constant::create(ov::element::f32, {}, {v});
    };
    auto range =
        std::make_shared<ov::op::v4::Range>(scalar(params[0]), scalar(params[1]), scalar(params[2]), ov::element::f32);
    auto res =
        std::make_shared<ov::op::v0::Unsqueeze>(range, ov::op::v0::Constant::create(ov::element::i64, {3}, {0, 1, 2}));
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
