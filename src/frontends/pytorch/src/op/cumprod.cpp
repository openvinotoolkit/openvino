// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>
#include <numeric>

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/convert_promote_types.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/openvino.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {

Output<Node> promote_cumprod_input(const NodeContext& context, Output<Node> x) {
    const auto type = get_input_element_type(context, 0);
    if (type == element::boolean || (type.is_static() && type.is_integral_number())) {
        return context.mark_node(std::make_shared<v0::Convert>(x, element::i64));
    }
    if (type.is_dynamic()) {
        auto i64_scalar = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
        return context.mark_node(std::make_shared<v14::ConvertPromoteTypes>(x, i64_scalar, true, false))->output(0);
    }
    return x;
}

Output<Node> scan_product(const NodeContext& context, const Output<Node>& x, int64_t axis) {
    auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto one_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
    auto axis_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {axis}));

    auto shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
    auto ones_shape = context.mark_node(std::make_shared<v3::ScatterUpdate>(shape, axis_1d, one_1d, zero));
    auto one = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1.0f}));
    auto typed_one = context.mark_node(std::make_shared<v1::ConvertLike>(one, x));
    auto ones = context.mark_node(std::make_shared<v3::Broadcast>(typed_one, ones_shape));
    auto padded = context.mark_node(std::make_shared<v0::Concat>(OutputVector{ones, x}, axis));

    Output<Node> scanned = padded;
    Output<Node> initial = ones;
    Output<Node> order;
    if (axis != 0) {
        std::vector<int64_t> order_values(x.get_partial_shape().size());
        std::iota(order_values.begin(), order_values.end(), 0);
        std::swap(order_values[0], order_values[axis]);
        order = context.mark_node(v0::Constant::create(element::i64, Shape{order_values.size()}, order_values));
        scanned = context.mark_node(std::make_shared<v1::Transpose>(padded, order));
        initial = context.mark_node(std::make_shared<v1::Transpose>(ones, order));
    }
    auto scanned_shape = context.mark_node(std::make_shared<v3::ShapeOf>(scanned, element::i64));
    auto trip_count = context.mark_node(std::make_shared<v8::Gather>(scanned_shape, zero, zero));

    auto element_shape = scanned.get_partial_shape();
    element_shape[0] = 1;
    auto acc = std::make_shared<v0::Parameter>(x.get_element_type(), element_shape);
    context.mark_node(acc);
    auto current = std::make_shared<v0::Parameter>(x.get_element_type(), element_shape);
    context.mark_node(current);
    auto next_acc = context.mark_node(std::make_shared<v1::Multiply>(acc, current));
    auto body_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{1}, {true}));
    auto body = std::make_shared<Model>(OutputVector{next_acc, body_condition}, ParameterVector{acc, current});

    auto exec_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));
    auto loop = std::make_shared<v5::Loop>(trip_count, exec_condition);
    loop->set_function(body);
    loop->set_special_body_ports({-1, 1});
    loop->set_merged_input(acc, initial, next_acc);
    loop->set_sliced_input(current, scanned, 0, 1, 1, -1, 0);
    auto result = loop->get_concatenated_slices(next_acc, 0, 1, 1, -1, 0);
    context.mark_node(loop);
    if (axis != 0) {
        result = context.mark_node(std::make_shared<v1::Transpose>(result, order));
    }

    auto max_1d =
        context.mark_node(v0::Constant::create(element::i64, Shape{1}, {std::numeric_limits<int64_t>::max()}));
    return context.mark_node(std::make_shared<v8::Slice>(result, one_1d, max_1d, one_1d, axis_1d));
}

Output<Node> cumulative_product(const NodeContext& context, const Output<Node>& x, int64_t dim) {
    const auto rank = x.get_partial_shape().rank();
    if (rank.is_static()) {
        const auto axis = static_cast<int64_t>(ov::util::try_normalize_axis(dim, rank));
        if (rank.get_length() == 0) {
            return x;
        }
        return scan_product(context, x, axis);
    }

    auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto zero_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {0}));
    auto one_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
    auto max_1d =
        context.mark_node(v0::Constant::create(element::i64, Shape{1}, {std::numeric_limits<int64_t>::max()}));
    auto dim_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {dim}));
    Output<Node> next_dim = max_1d;
    if (dim != -1) {
        next_dim = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {dim + 1}));
    }

    auto shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
    auto input_rank = context.mark_node(std::make_shared<v3::ShapeOf>(shape, element::i64));
    auto extended_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{one_1d, shape}, 0));
    auto shape_begin = context.mark_node(std::make_shared<v1::Minimum>(input_rank, one_1d));
    auto shape_1d =
        context.mark_node(std::make_shared<v8::Slice>(extended_shape, shape_begin, max_1d, one_1d, zero_1d));
    auto axis_dim = context.mark_node(std::make_shared<v8::Slice>(shape_1d, dim_1d, next_dim, one_1d, zero_1d));
    auto length = context.mark_node(std::make_shared<v1::Reshape>(axis_dim, one_1d, false));
    auto outer_dims = context.mark_node(std::make_shared<v8::Slice>(shape_1d, zero_1d, dim_1d, one_1d, zero_1d));
    auto outer = context.mark_node(std::make_shared<v1::ReduceProd>(outer_dims, zero, true));
    Output<Node> inner = one_1d;
    if (dim != -1) {
        auto inner_dims = context.mark_node(std::make_shared<v8::Slice>(shape_1d, next_dim, max_1d, one_1d, zero_1d));
        inner = context.mark_node(std::make_shared<v1::ReduceProd>(inner_dims, zero, true));
    }
    auto flat_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{outer, length, inner}, 0));
    auto flat = context.mark_node(std::make_shared<v1::Reshape>(x, flat_shape, false));
    auto result = scan_product(context, flat, 1);
    return context.mark_node(std::make_shared<v1::Reshape>(result, shape, false));
}

}  // namespace

OutputVector translate_cumprod(const NodeContext& context) {
    num_inputs_check(context, 2, 4);
    auto x = context.get_input(0);
    auto dim = context.const_input<int64_t>(1);
    if (!context.input_is_none(2)) {
        x = apply_dtype(context, 2, x);
    } else if (!context.input_is_none(3)) {
        x = context.mark_node(std::make_shared<v1::ConvertLike>(x, context.get_input(3)));
    } else {
        x = promote_cumprod_input(context, x);
    }
    auto result = cumulative_product(context, x, dim);
    if (normalize_op_type(context.get_op_type()) == "aten::cumprod_") {
        result = context.mark_node(std::make_shared<v1::ConvertLike>(result, context.get_input(0)));
    }
    if (!context.input_is_none(3)) {
        context.mutate_input(3, result);
    }
    return {result};
};

OutputVector translate_cumprod_fx(const NodeContext& context) {
    num_inputs_check(context, 2, 2);
    auto x = context.get_input(0);
    auto dim = context.const_input<int64_t>(1);
    if (context.has_attribute("dtype")) {
        auto dtype = context.get_attribute<element::Type>("dtype");
        x = context.mark_node(std::make_shared<v0::Convert>(x, dtype));
    } else if (context.has_attribute("out")) {
        x = context.mark_node(std::make_shared<v1::ConvertLike>(x, context.get_input("out")));
    } else {
        x = promote_cumprod_input(context, x);
    }
    return {cumulative_product(context, x, dim)};
};

}  // namespace ov::frontend::pytorch::op
