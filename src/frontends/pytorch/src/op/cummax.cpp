// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_min.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {

// Running maximum (or minimum) along `dim` and the index of the element that holds it, following PyTorch:
// on ties the latest index wins, and once a NaN is seen the value stays NaN and the index points to the latest NaN.
//
// OpenVINO has no scan operation for max/min, so this is an inclusive prefix scan (Hillis-Steele) in a Loop: after the
// step with shift k, position i covers x[i - 2k + 1 .. i], so about log2(n) steps give the full prefix. Values are only
// compared and selected, never recomputed, so infinities and large integers stay exact.
OutputVector translate_cummax_common(const NodeContext& context, bool is_max) {
    // aten::cummax(Tensor self, int dim) -> (Tensor values, Tensor indices)
    // aten::cummin(Tensor self, int dim) -> (Tensor values, Tensor indices)
    num_inputs_check(context, 2, 2);
    auto x = context.get_input(0);
    const auto input_type = x.get_element_type();
    const auto rank = x.get_partial_shape().rank();

    // `dim` can also be a runtime value in a scripted model.
    const auto dim_const = ov::util::get_constant_from_source(context.get_input_from_visible_context(1));
    const bool is_dim_checked = rank.is_static() && dim_const;
    if (is_dim_checked) {
        const auto dim = dim_const->cast_vector<int64_t>()[0];
        // PyTorch accepts dim 0 and -1 for a 0-d input.
        const auto r = std::max<int64_t>(rank.get_length(), 1);
        PYTORCH_OP_CONVERSION_CHECK(dim >= -r && dim < r, "aten::cummax/cummin: dim is out of range.");
    }
    if (is_dim_checked && rank.get_length() == 0) {
        // A 0-d input is returned as is, with index 0, but as a node of its own, so that it does not share tensor names with the
        // input.
        auto scalar_shape = context.mark_node(v0::Constant::create(element::i64, Shape{0}, std::vector<int64_t>{}));
        auto zero_index = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
        return {context.mark_node(std::make_shared<v1::Reshape>(x, scalar_shape, false)), zero_index};
    }

    // Compare booleans as u8 and convert back.
    const bool is_bool = input_type == element::boolean;
    if (is_bool) {
        x = context.mark_node(std::make_shared<v0::Convert>(x, element::u8));
    }

    // The scan runs on x reshaped to [before, n, after], where n = x.shape[dim]. This keeps the scan axis fixed for
    // any rank and for a runtime dim, and a 0-d input becomes [1, 1, 1]. The input shape is restored at the end.
    auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    auto zero_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {0}));
    auto one_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
    auto end_1d =
        context.mark_node(v0::Constant::create(element::i64, Shape{1}, {std::numeric_limits<int64_t>::max()}));
    auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
    auto input_rank = context.mark_node(std::make_shared<v3::ShapeOf>(input_shape, element::i64));
    // [1][rank:] is [1] for a 0-d input and empty otherwise.
    auto extra_dim = context.mark_node(std::make_shared<v8::Slice>(one_1d, input_rank, one_1d, one_1d));
    auto shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{input_shape, extra_dim}, 0));
    auto rank_1d = context.mark_node(std::make_shared<v3::ShapeOf>(shape, element::i64));

    Output<Node> axis = context.mark_node(std::make_shared<v0::Convert>(context.get_input(1), element::i64));
    axis = context.mark_node(std::make_shared<v1::Reshape>(axis, one_1d, false));
    const auto dim = axis;
    auto is_negative = context.mark_node(std::make_shared<v1::Less>(axis, zero_1d));
    auto axis_from_end = context.mark_node(std::make_shared<v1::Add>(axis, rank_1d));
    axis = context.mark_node(std::make_shared<v1::Select>(is_negative, axis_from_end, axis));
    auto next_axis = context.mark_node(std::make_shared<v1::Add>(axis, one_1d));
    auto dims_before = context.mark_node(std::make_shared<v8::Slice>(shape, zero_1d, axis, one_1d));
    auto dims_after = context.mark_node(std::make_shared<v8::Slice>(shape, next_axis, end_1d, one_1d));
    auto before = context.mark_node(std::make_shared<v1::ReduceProd>(dims_before, zero, true));
    auto after = context.mark_node(std::make_shared<v1::ReduceProd>(dims_after, zero, true));
    // If any dimension is 0, there is nothing to scan: n = 0 then avoids allocating positions for a long axis.
    auto axis_size = context.mark_node(std::make_shared<v8::Gather>(shape, axis, zero));
    auto min_size = context.mark_node(std::make_shared<v1::ReduceMin>(shape, zero, true));
    auto is_not_empty = context.mark_node(std::make_shared<v1::Minimum>(min_size, one_1d));
    auto n_1d = context.mark_node(std::make_shared<v1::Multiply>(axis_size, is_not_empty));
    auto n = context.mark_node(std::make_shared<v0::Squeeze>(n_1d, zero));
    Output<Node> scan_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{before, n_1d, after}, 0));
    if (!is_dim_checked) {
        // Nothing reports an out of range `dim` at runtime: Gather may return any value for it. Make it an error with a
        // scan shape of one element more than x has, which the Reshape below rejects.
        auto min_dim = context.mark_node(std::make_shared<v0::Negative>(rank_1d));
        auto is_above_min = context.mark_node(std::make_shared<v1::GreaterEqual>(dim, min_dim));
        auto is_below_max = context.mark_node(std::make_shared<v1::Less>(dim, rank_1d));
        auto is_valid = context.mark_node(std::make_shared<v1::LogicalAnd>(is_above_min, is_below_max));
        auto size = context.mark_node(std::make_shared<v1::ReduceProd>(shape, zero, true));
        auto wrong_size = context.mark_node(std::make_shared<v1::Add>(size, one_1d));
        auto wrong_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{wrong_size, one_1d, one_1d}, 0));
        scan_shape = context.mark_node(std::make_shared<v1::Select>(is_valid, scan_shape, wrong_shape));
    }
    x = context.mark_node(std::make_shared<v1::Reshape>(x, scan_shape, false));
    auto positions = context.mark_node(std::make_shared<v4::Range>(zero, n, one, element::i64));

    // Every element starts as the extreme of its own one-element window. Shape [n, 1] broadcasts to [before, n, after].
    auto positions_2d = context.mark_node(std::make_shared<v0::Unsqueeze>(positions, one));
    auto initial_indices = context.mark_node(std::make_shared<v3::Broadcast>(positions_2d, scan_shape));

    // Number of scan steps: ceil(log2(n)), counted exactly as the number of shifts 1, 2, 4, ... below n (a float
    // log2 rounds down for n just above a large power of two and would skip the last step). At least one step
    // is made; for n <= 1 it changes nothing.
    std::vector<int64_t> shift_values;
    for (int bit = 0; bit < 63; ++bit) {
        shift_values.push_back(int64_t{1} << bit);
    }
    auto shifts = context.mark_node(v0::Constant::create(element::i64, Shape{shift_values.size()}, shift_values));
    auto is_needed = context.mark_node(std::make_shared<v1::Less>(shifts, n));
    auto is_needed_i64 = context.mark_node(std::make_shared<v0::Convert>(is_needed, element::i64));
    auto steps = context.mark_node(std::make_shared<v1::ReduceSum>(is_needed_i64, zero, false));
    steps = context.mark_node(std::make_shared<v1::Maximum>(steps, one));

    // Loop body: position i takes the value and index of position i - k if that one is more extreme, where k is the
    // shift of the current step.
    auto values_param = std::make_shared<v0::Parameter>(x.get_element_type(), PartialShape::dynamic(3));
    auto indices_param = std::make_shared<v0::Parameter>(element::i64, PartialShape::dynamic(3));
    auto step_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
    auto shifts_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{Dimension::dynamic()});
    context.mark_nodes({values_param, indices_param, step_param, shifts_param});

    auto body_zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto body_axis = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    auto body_one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    // The positions are computed from the shape inside of the body. As an input of the body they would be replaced with
    // a constant when the shape is static, and the model could not be reshaped anymore.
    auto body_shape = context.mark_node(std::make_shared<v3::ShapeOf>(values_param, element::i64));
    auto body_n = context.mark_node(std::make_shared<v8::Gather>(body_shape, body_axis, body_zero));
    auto body_positions = context.mark_node(std::make_shared<v4::Range>(body_zero, body_n, body_one, element::i64));
    auto k = context.mark_node(std::make_shared<v8::Gather>(shifts_param, step_param, body_zero));
    auto source = context.mark_node(std::make_shared<v1::Subtract>(body_positions, k));
    auto has_source = context.mark_node(std::make_shared<v1::GreaterEqual>(source, body_zero));
    // Shape [n, 1] broadcasts against [before, n, after].
    auto has_source_2d = context.mark_node(std::make_shared<v0::Unsqueeze>(has_source, body_axis));
    auto source_index = context.mark_node(std::make_shared<v1::Maximum>(source, body_zero));
    auto earlier_values = context.mark_node(std::make_shared<v8::Gather>(values_param, source_index, body_axis));
    auto earlier_indices = context.mark_node(std::make_shared<v8::Gather>(indices_param, source_index, body_axis));

    // The comparison is strict, so the later element wins on ties.
    Output<Node> take_earlier;
    if (is_max) {
        take_earlier = context.mark_node(std::make_shared<v1::Greater>(earlier_values, values_param));
    } else {
        take_earlier = context.mark_node(std::make_shared<v1::Less>(earlier_values, values_param));
    }
    if (input_type.is_real() || input_type.is_dynamic()) {
        // A NaN wins over any number, and a later NaN over an earlier one. x != x is used instead of IsNaN so that this
        // also works when the type is only known later (TorchScript).
        auto earlier_is_nan = context.mark_node(std::make_shared<v1::NotEqual>(earlier_values, earlier_values));
        auto current_is_nan = context.mark_node(std::make_shared<v1::NotEqual>(values_param, values_param));
        auto current_is_number = context.mark_node(std::make_shared<v1::LogicalNot>(current_is_nan));
        take_earlier = context.mark_node(std::make_shared<v1::LogicalOr>(take_earlier, earlier_is_nan));
        take_earlier = context.mark_node(std::make_shared<v1::LogicalAnd>(take_earlier, current_is_number));
    }
    take_earlier = context.mark_node(std::make_shared<v1::LogicalAnd>(take_earlier, has_source_2d));

    auto new_values = context.mark_node(std::make_shared<v1::Select>(take_earlier, earlier_values, values_param));
    auto new_indices = context.mark_node(std::make_shared<v1::Select>(take_earlier, earlier_indices, indices_param));
    auto body_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));

    auto body = std::make_shared<Model>(OutputVector{new_values, new_indices, body_condition},
                                        ParameterVector{values_param, indices_param, step_param, shifts_param});
    for (const auto& body_result : body->get_results()) {
        context.mark_node(body_result);
    }
    auto exec_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));
    auto loop = std::make_shared<v5::Loop>(steps, exec_condition);
    loop->set_function(body);
    loop->set_special_body_ports({2, 2});
    loop->set_merged_input(values_param, x, new_values);
    loop->set_merged_input(indices_param, initial_indices, new_indices);
    loop->set_invariant_input(shifts_param, shifts);
    auto values = loop->get_iter_value(new_values, -1);
    auto indices = loop->get_iter_value(new_indices, -1);
    context.mark_node(loop);

    values = context.mark_node(std::make_shared<v1::Reshape>(values, input_shape, false));
    indices = context.mark_node(std::make_shared<v1::Reshape>(indices, input_shape, false));
    if (is_bool) {
        values = context.mark_node(std::make_shared<v0::Convert>(values, element::boolean));
    }
    return {values, indices};
}

}  // namespace

OutputVector translate_cummax(const NodeContext& context) {
    return translate_cummax_common(context, true);
}

OutputVector translate_cummin(const NodeContext& context) {
    return translate_cummax_common(context, false);
}

}  // namespace ov::frontend::pytorch::op
