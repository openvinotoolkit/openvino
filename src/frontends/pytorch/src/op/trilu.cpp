// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
OutputVector translate_base_triu_tril(const NodeContext& context, bool upper) {
    num_inputs_check(context, 1, 2);
    auto input_tensor = context.get_input(0);
    auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(input_tensor, element::i32));
    auto zero = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    auto one = context.mark_node(v0::Constant::create(element::i32, Shape{}, {1}));
    auto minus_one = context.mark_node(v0::Constant::create(element::i32, Shape{}, {-1}));
    auto minus_two = context.mark_node(v0::Constant::create(element::i32, Shape{}, {-2}));
    const auto m = context.mark_node(std::make_shared<v7::Gather>(input_shape, minus_one, zero));
    const auto n = context.mark_node(std::make_shared<v7::Gather>(input_shape, minus_two, zero));
    auto horizontal_range = context.mark_node(std::make_shared<v4::Range>(zero, m, one, element::i32));
    horizontal_range = context.mark_node(std::make_shared<v0::Unsqueeze>(horizontal_range, zero));
    Output<Node> vertical_range;
    if (!context.input_is_none(1)) {
        auto diagonal = context.get_input(1);
        diagonal = context.mark_node(std::make_shared<v0::Convert>(diagonal, element::i64));
        auto n_i64 = context.mark_node(std::make_shared<v0::Convert>(n, element::i64));
        auto m_i64 = context.mark_node(std::make_shared<v0::Convert>(m, element::i64));
        // Offsets outside [-n, m] are equivalent to the nearest boundary diagonal.
        auto min_diagonal = context.mark_node(std::make_shared<v0::Negative>(n_i64));
        diagonal = context.mark_node(std::make_shared<v1::Maximum>(diagonal, min_diagonal));
        diagonal = context.mark_node(std::make_shared<v1::Minimum>(diagonal, m_i64));
        diagonal = context.mark_node(std::make_shared<v0::Convert>(diagonal, element::i32));
        auto stop = context.mark_node(std::make_shared<v1::Add>(n, diagonal));
        vertical_range = context.mark_node(std::make_shared<v4::Range>(diagonal, stop, one, element::i32));
    } else {
        vertical_range = context.mark_node(std::make_shared<v4::Range>(zero, n, one, element::i32));
    }
    vertical_range = context.mark_node(std::make_shared<v0::Unsqueeze>(vertical_range, one));

    Output<Node> mask;
    if (upper) {
        mask = context.mark_node(std::make_shared<v1::GreaterEqual>(horizontal_range, vertical_range));
    } else {
        mask = context.mark_node(std::make_shared<v1::LessEqual>(horizontal_range, vertical_range));
    }

    zero = context.mark_node(std::make_shared<v1::ConvertLike>(zero, input_tensor));

    return {context.mark_node(std::make_shared<v1::Select>(mask, input_tensor, zero))};
}

OutputVector translate_base_trilu_indices(const NodeContext& context, bool upper) {
    // aten::tril_indices(int row, int col, int? offset=0, *, ScalarType? dtype=4, Layout? layout=None, Device?
    // device=None, bool? pin_memory=None)
    num_inputs_check(context, 2, 7);
    auto row = context.mark_node(std::make_shared<v0::Convert>(context.get_input(0), element::i64));
    auto col = context.mark_node(std::make_shared<v0::Convert>(context.get_input(1), element::i64));
    auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));

    auto row_range_1d = context.mark_node(std::make_shared<v4::Range>(zero, row, one, element::i64));
    auto row_range = context.mark_node(std::make_shared<v0::Unsqueeze>(row_range_1d, one));
    auto col_range_1d = context.mark_node(std::make_shared<v4::Range>(zero, col, one, element::i64));
    auto col_range = context.mark_node(std::make_shared<v0::Unsqueeze>(col_range_1d, zero));

    auto col_minus_row = context.mark_node(std::make_shared<v1::Subtract>(col_range, row_range));
    Output<Node> offset = zero;
    if (!context.input_is_none(2)) {
        offset = context.mark_node(std::make_shared<v0::Convert>(context.get_input(2), element::i64));
    }

    Output<Node> mask;
    if (upper) {
        mask = context.mark_node(std::make_shared<v1::GreaterEqual>(col_minus_row, offset));
    } else {
        mask = context.mark_node(std::make_shared<v1::LessEqual>(col_minus_row, offset));
    }

    auto target_type = element::i64;
    if (context.has_attribute("dtype")) {
        target_type = context.get_attribute<element::Type>("dtype");
    } else if (!context.input_is_none(3)) {
        auto dtype_val = context.const_input<int64_t>(3);
        target_type = convert_dtype(dtype_val);
    }
    auto indices = context.mark_node(std::make_shared<v3::NonZero>(mask, target_type));
    return {indices};
}
}  // namespace

OutputVector translate_triu(const NodeContext& context) {
    return translate_base_triu_tril(context, true);
}

OutputVector translate_tril(const NodeContext& context) {
    return translate_base_triu_tril(context, false);
}

OutputVector translate_triu_indices(const NodeContext& context) {
    return translate_base_trilu_indices(context, true);
}

OutputVector translate_tril_indices(const NodeContext& context) {
    return translate_base_trilu_indices(context, false);
}

}  // namespace ov::frontend::pytorch::op
