// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/select.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

OutputVector translate_unary_elu(const NodeContext& context) {
    num_inputs_check(context, 1, 1);

    // ggml's op_elu is `x > 0 ? x : expm1f(x)` in f32, i.e. ELU with alpha fixed at 1; it takes no param.
    // v0::Elu computes exp(x) - 1, which loses the digits of a small x.
    const auto input = context.get_input(0);
    const auto type = input.get_element_type();
    ov::Output<ov::Node> x = input;
    if (type != ov::element::f32) {
        x = std::make_shared<ov::op::v0::Convert>(x, ov::element::f32);
    }
    auto zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
    ov::Output<ov::Node> res =
        std::make_shared<ov::op::v1::Select>(std::make_shared<ov::op::v1::Greater>(x, zero), x, accurate_expm1(x));
    if (type != ov::element::f32) {
        res = std::make_shared<ov::op::v0::Convert>(res, type);
    }
    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
