// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>
#include <numeric>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_min.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {

// Running maximum (or minimum) along `dim` and the index of the element that holds it, following PyTorch:
// on ties the latest index wins, and once a NaN is seen the value stays NaN and the index points to the latest NaN.
//
// OpenVINO has no scan operation for max/min, so every position i is compared against the window x[0..i]:
// the window is materialized as an [n, n] slice along `dim` (j > i masked out), then reduced over j.
// Memory is O(n^2) in the size of `dim`, which is fine for the sequence lengths these ops are used with.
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
            auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
            return {x, zero};
        }
        PYTORCH_OP_CONVERSION_CHECK(dim >= -r && dim < r, "aten::cummax/cummin: dim is out of range.");
        // With a known rank use the negative form, which needs no shape computations below.
        if (dim >= 0) {
            dim -= r;
        }
    }

    // Reduce ops are not defined for boolean, compute on u8 and convert back.
    const bool is_bool = input_type == element::boolean;
    if (is_bool) {
        x = context.mark_node(std::make_shared<v0::Convert>(x, element::u8));
    }

    // n = x.shape[dim]; positions = [0, 1, ..., n - 1]
    auto shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
    auto dim_const = context.mark_node(v0::Constant::create(element::i64, Shape{}, {dim}));
    auto axis_zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto n = context.mark_node(std::make_shared<v8::Gather>(shape, dim_const, axis_zero));
    auto start = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto step = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    auto positions = context.mark_node(std::make_shared<v4::Range>(start, n, step, element::i64));

    // The [n, n] tensors below are broadcast against x with two axes (i, j) in place of `dim`,
    // so they need one trailing unit dimension per axis after `dim`.
    auto expand_trailing = [&](const Output<Node>& node) -> Output<Node> {
        if (dim < 0) {
            // -dim - 1 axes follow `dim`, known without the rank.
            std::vector<int64_t> axes(-dim - 1);
            std::iota(axes.begin(), axes.end(), 2);
            if (axes.empty()) {
                return node;
            }
            auto axes_const = context.mark_node(v0::Constant::create(element::i64, Shape{axes.size()}, axes));
            return context.mark_node(std::make_shared<v0::Unsqueeze>(node, axes_const));
        }
        // Unknown rank and non-negative dim: take as many ones as x has axes after `dim`.
        auto one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
        auto rank_1d = context.mark_node(std::make_shared<v3::ShapeOf>(shape, element::i64));
        auto ones = context.mark_node(std::make_shared<v3::Broadcast>(one, rank_1d));
        auto slice_start = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {dim + 1}));
        auto slice_stop =
            context.mark_node(v0::Constant::create(element::i64, Shape{1}, {std::numeric_limits<int64_t>::max()}));
        auto slice_step = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
        auto trailing = context.mark_node(std::make_shared<v8::Slice>(ones, slice_start, slice_stop, slice_step));
        auto node_shape = context.mark_node(std::make_shared<v3::ShapeOf>(node, element::i64));
        auto new_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{node_shape, trailing}, 0));
        return context.mark_node(std::make_shared<v1::Reshape>(node, new_shape, false));
    };

    // window[i, j] = j <= i
    auto axis_one = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
    auto positions_i = context.mark_node(std::make_shared<v0::Unsqueeze>(positions, axis_one));
    auto window = expand_trailing(context.mark_node(std::make_shared<v1::LessEqual>(positions, positions_i)));
    // index_j[0, j] = j, used to recover the position of the selected element
    auto index_j = expand_trailing(context.mark_node(std::make_shared<v0::Unsqueeze>(positions, axis_zero)));

    // x_j[..., i, j, ...] = x[j] and x_i[..., i, j, ...] = x[i]: insert the i axis before `dim`, or the j axis after
    // it. For a negative dim the axes count from the end of the (rank + 1)-d result, so j sits at `dim` itself.
    const int64_t i_insert = dim < 0 ? dim - 1 : dim;
    const int64_t j_insert = dim < 0 ? dim : dim + 1;
    auto i_axis = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {i_insert}));
    auto j_axis = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {j_insert}));
    auto x_j = context.mark_node(std::make_shared<v0::Unsqueeze>(x, i_axis));
    auto x_i = context.mark_node(std::make_shared<v0::Unsqueeze>(x, j_axis));
    // Outside the window use x[i] itself: it is always inside the window, so it never changes the result.
    auto candidates = context.mark_node(std::make_shared<v1::Select>(window, x_j, x_i));

    Output<Node> values;
    if (is_max) {
        values = context.mark_node(std::make_shared<v1::ReduceMax>(candidates, j_axis, false));
    } else {
        values = context.mark_node(std::make_shared<v1::ReduceMin>(candidates, j_axis, false));
    }

    // Latest position in the window that holds the selected value.
    auto minus_one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {-1}));
    auto values_j = context.mark_node(std::make_shared<v0::Unsqueeze>(values, j_axis));
    auto is_selected = context.mark_node(std::make_shared<v1::Equal>(candidates, values_j));
    is_selected = context.mark_node(std::make_shared<v1::LogicalAnd>(is_selected, window));
    auto selected_index = context.mark_node(std::make_shared<v1::Select>(is_selected, index_j, minus_one));
    Output<Node> indices = context.mark_node(std::make_shared<v1::ReduceMax>(selected_index, j_axis, false));

    if (input_type.is_real() || input_type.is_dynamic()) {
        // A NaN in the window wins over any number (NaN never compares equal, so handle it separately).
        // x != x is used instead of IsNaN so that this also works when the type is only known later (TorchScript).
        auto is_nan = context.mark_node(std::make_shared<v1::NotEqual>(x_j, x_j));
        is_nan = context.mark_node(std::make_shared<v1::LogicalAnd>(is_nan, window));
        auto nan_index = context.mark_node(std::make_shared<v1::Select>(is_nan, index_j, minus_one));
        nan_index = context.mark_node(std::make_shared<v1::ReduceMax>(nan_index, j_axis, false));
        auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
        auto has_nan = context.mark_node(std::make_shared<v1::GreaterEqual>(nan_index, zero));
        auto nan =
            context.mark_node(v0::Constant::create(element::f32, Shape{}, {std::numeric_limits<float>::quiet_NaN()}));
        auto nan_like = context.mark_node(std::make_shared<v1::ConvertLike>(nan, values));
        values = context.mark_node(std::make_shared<v1::Select>(has_nan, nan_like, values));
        indices = context.mark_node(std::make_shared<v1::Select>(has_nan, nan_index, indices));
    }

    if (is_bool) {
        values = context.mark_node(std::make_shared<v0::Convert>(values, element::boolean));
    }
    return {values, indices};
}

}  // namespace

OutputVector translate_cummax(const NodeContext& context) {
    return translate_cummax_common(context, true);
};

OutputVector translate_cummin(const NodeContext& context) {
    return translate_cummax_common(context, false);
};

}  // namespace ov::frontend::pytorch::op
