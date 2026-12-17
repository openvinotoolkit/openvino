// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <memory>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

// GGML_OP_ARGMAX: i32 index of each row's maximum, [.., rows, n] -> [1, .., rows]. ggml_vec_argmax_f32
// keeps the last index on ties, which TopK cannot express, so take the largest index equal to the max.
OutputVector translate_argmax(const NodeContext& context) {
    num_inputs_check(context, 1, 1);
    auto x = context.get_input(0);
    auto last_axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    auto row_max = std::make_shared<ov::op::v1::ReduceMax>(x, last_axis, true);
    auto n = std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(x, ov::element::i32),
                                                  ov::op::v0::Constant::create(ov::element::i32, {}, {-1}),
                                                  ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
    auto index = std::make_shared<ov::op::v4::Range>(ov::op::v0::Constant::create(ov::element::i32, {}, {0}),
                                                     n,
                                                     ov::op::v0::Constant::create(ov::element::i32, {}, {1}),
                                                     ov::element::i32);
    auto candidates = std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Equal>(x, row_max),
                                                           index,
                                                           ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
    auto rows = std::make_shared<ov::op::v1::ReduceMax>(candidates, last_axis, false);
    auto res = std::make_shared<ov::op::v0::Unsqueeze>(rows, ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
