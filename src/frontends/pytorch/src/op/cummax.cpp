// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <vector>

#include "openvino/frontend/pytorch/node_context.hpp"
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
#include "openvino/op/not_equal.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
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
    auto dim = context.const_input<int64_t>(1);

    if (rank.is_static()) {
        const auto r = rank.get_length();
        if (r == 0) {
            // A 0-d tensor accepts dim 0 or -1 and is returned as is, with index 0.
            PYTORCH_OP_CONVERSION_CHECK(dim == 0 || dim == -1,
                                        "aten::cummax/cummin: dim is out of range for a 0-d input.");
            auto zero_index = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
            return {x, zero_index};
        }
        PYTORCH_OP_CONVERSION_CHECK(dim >= -r && dim < r, "aten::cummax/cummin: dim is out of range.");
    }

    // Compare booleans as u8 and convert back.
    const bool is_bool = input_type == element::boolean;
    if (is_bool) {
        x = context.mark_node(std::make_shared<v0::Convert>(x, element::u8));
    }

    // The shape to scan. An input of unknown rank can still turn out to be 0-d: it is scanned as one element of shape
    // [1], and the original shape is restored at the end.
    auto one_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
    auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
    auto shape = input_shape;
    if (rank.is_dynamic()) {
        auto input_rank = context.mark_node(std::make_shared<v3::ShapeOf>(input_shape, element::i64));
        // [1][rank:] is [1] for a 0-d input and empty otherwise.
        auto extra_dim = context.mark_node(std::make_shared<v8::Slice>(one_1d, input_rank, one_1d, one_1d));
        shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{input_shape, extra_dim}, 0));
        x = context.mark_node(std::make_shared<v1::Reshape>(x, shape, false));
    }

    // n = x.shape[dim]; positions = [0, 1, ..., n - 1]
    auto dim_const = context.mark_node(v0::Constant::create(element::i64, Shape{}, {dim}));
    auto dim_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {dim}));
    auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    auto n = context.mark_node(std::make_shared<v8::Gather>(shape, dim_const, zero));
    auto n_1d = context.mark_node(std::make_shared<v8::Gather>(shape, dim_1d, zero));
    auto positions = context.mark_node(std::make_shared<v4::Range>(zero, n, one, element::i64));

    // Values given per position along `dim` broadcast against x in the shape [1, ..., n, ..., 1], with n at `dim`. It
    // is built from the runtime rank, so an out of range `dim` cannot affect the size of any tensor.
    auto scan_rank = context.mark_node(std::make_shared<v3::ShapeOf>(shape, element::i64));
    auto ones = context.mark_node(std::make_shared<v3::Broadcast>(one, scan_rank));
    auto position_shape = context.mark_node(std::make_shared<v12::ScatterElementsUpdate>(ones, dim_1d, n_1d, zero));

    // Every element starts as the extreme of its own one-element window.
    auto positions_nd = context.mark_node(std::make_shared<v1::Reshape>(positions, position_shape, false));
    auto initial_indices = context.mark_node(std::make_shared<v3::Broadcast>(positions_nd, shape));

    // Number of scan steps: ceil(log2(n)), counted exactly as the number of shifts 1, 2, 4, ... below n. At least one
    // step is made; for n <= 1 it changes nothing.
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
    auto values_param = std::make_shared<v0::Parameter>(x.get_element_type(), x.get_partial_shape());
    auto indices_param = std::make_shared<v0::Parameter>(element::i64, x.get_partial_shape());
    auto step_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
    auto shifts_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{Dimension::dynamic()});
    auto positions_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{Dimension::dynamic()});
    auto position_shape_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{Dimension::dynamic()});
    context.mark_nodes({values_param, indices_param, step_param, shifts_param, positions_param, position_shape_param});

    auto body_zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto body_axis = context.mark_node(v0::Constant::create(element::i64, Shape{}, {dim}));
    auto k = context.mark_node(std::make_shared<v8::Gather>(shifts_param, step_param, body_zero));
    auto source = context.mark_node(std::make_shared<v1::Subtract>(positions_param, k));
    auto has_source = context.mark_node(std::make_shared<v1::GreaterEqual>(source, body_zero));
    auto has_source_nd = context.mark_node(std::make_shared<v1::Reshape>(has_source, position_shape_param, false));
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
    take_earlier = context.mark_node(std::make_shared<v1::LogicalAnd>(take_earlier, has_source_nd));

    auto new_values = context.mark_node(std::make_shared<v1::Select>(take_earlier, earlier_values, values_param));
    auto new_indices = context.mark_node(std::make_shared<v1::Select>(take_earlier, earlier_indices, indices_param));
    auto body_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));

    auto body = std::make_shared<Model>(
        OutputVector{new_values, new_indices, body_condition},
        ParameterVector{values_param, indices_param, step_param, shifts_param, positions_param, position_shape_param});
    auto exec_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));
    auto loop = std::make_shared<v5::Loop>(steps, exec_condition);
    loop->set_function(body);
    loop->set_special_body_ports({2, 2});
    loop->set_merged_input(values_param, x, new_values);
    loop->set_merged_input(indices_param, initial_indices, new_indices);
    loop->set_invariant_input(shifts_param, shifts);
    loop->set_invariant_input(positions_param, positions);
    loop->set_invariant_input(position_shape_param, position_shape);
    auto values = loop->get_iter_value(new_values, -1);
    auto indices = loop->get_iter_value(new_indices, -1);
    context.mark_node(loop);

    if (rank.is_dynamic()) {
        values = context.mark_node(std::make_shared<v1::Reshape>(values, input_shape, false));
        indices = context.mark_node(std::make_shared<v1::Reshape>(indices, input_shape, false));
    }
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
