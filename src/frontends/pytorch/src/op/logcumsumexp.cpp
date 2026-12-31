// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/convert_promote_types.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/logical_and.hpp"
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

// log(exp(a) + exp(b)) without overflow, and exact for infinities: -inf + -inf gives -inf, +inf gives +inf.
Output<Node> log_add_exp(const NodeContext& context, const Output<Node>& a, const Output<Node>& b) {
    auto max_val = context.mark_node(std::make_shared<v1::Maximum>(a, b));
    auto diff = context.mark_node(std::make_shared<v1::Subtract>(a, b));
    auto abs_diff = context.mark_node(std::make_shared<v0::Abs>(diff));
    auto neg_abs_diff = context.mark_node(std::make_shared<v0::Negative>(abs_diff));
    auto exp_val = context.mark_node(std::make_shared<v0::Exp>(neg_abs_diff));
    auto log_val = compensated_log1p(context, exp_val);
    auto result = context.mark_node(std::make_shared<v1::Add>(max_val, log_val));
    // With both inputs infinite of the same sign, a - b is NaN; the result is that infinity.
    auto max_is_inf = context.mark_node(std::make_shared<v10::IsInf>(max_val));
    result = context.mark_node(std::make_shared<v1::Select>(max_is_inf, max_val, result));
    // NaN propagates, regardless of how Maximum treats it.
    auto a_is_nan = context.mark_node(std::make_shared<v1::NotEqual>(a, a));
    auto b_is_nan = context.mark_node(std::make_shared<v1::NotEqual>(b, b));
    auto is_nan = context.mark_node(std::make_shared<v1::LogicalOr>(a_is_nan, b_is_nan));
    auto nan_val = context.mark_node(std::make_shared<v1::Add>(a, b));
    return context.mark_node(std::make_shared<v1::Select>(is_nan, nan_val, result));
}

}  // namespace

OutputVector translate_logcumsumexp(const NodeContext& context) {
    // aten::logcumsumexp(Tensor self, int dim) -> Tensor
    // aten::logcumsumexp.out(Tensor self, int dim, *, Tensor(a!) out) -> Tensor(a!)
    //
    // y[i] = log(sum_{j <= i} exp(x[j])) along dim, computed as an inclusive prefix scan with log_add_exp
    // (Hillis-Steele): after the step with shift k, y[i] covers x[i - 2k + 1 .. i]. ceil(log2(n)) steps give the
    // full prefix. Every step combines two values with log_add_exp, so the result stays exact even when early
    // elements are far below later ones (e.g. [-104, 0] -> [-104, 0]), where shifting by the max would underflow.
    num_inputs_check(context, 2, 3);
    auto x = context.get_input(0);
    const auto rank = x.get_partial_shape().rank();

    // `dim` can also be a runtime value in a scripted model.
    const auto dim_const = ov::util::get_constant_from_source(context.get_input_from_visible_context(1));
    const bool is_dim_checked = rank.is_static() && dim_const;
    if (is_dim_checked) {
        const auto dim = dim_const->cast_vector<int64_t>()[0];
        // PyTorch accepts dim 0 and -1 for a 0-d input.
        const auto r = std::max<int64_t>(rank.get_length(), 1);
        PYTORCH_OP_CONVERSION_CHECK(dim >= -r && dim < r, "aten::logcumsumexp: dim is out of range.");
    }

    Output<Node> result;
    if (is_dim_checked && rank.get_length() == 0) {
        // A 0-d input is returned as is, but as a node of its own, so that it does not share tensor names with the
        // input.
        auto scalar_shape = context.mark_node(v0::Constant::create(element::i64, Shape{0}, std::vector<int64_t>{}));
        result = context.mark_node(std::make_shared<v1::Reshape>(x, scalar_shape, false));
    } else {
        // Accumulate f16 and bf16 in f32, like PyTorch, because the rounding errors of the steps would add up. The type
        // can still be unknown here, so it is promoted against an f32 value, which keeps f64 as it is.
        const auto result_like = x;
        const auto result_type = x.get_element_type();
        const bool is_promoted = result_type != element::f32 && result_type != element::f64;
        if (is_promoted) {
            auto anchor = context.mark_node(v0::Constant::create(element::f32, Shape{1}, {0}));
            x = context.mark_node(std::make_shared<v14::ConvertPromoteTypes>(x, anchor))->output(0);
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
            // Nothing reports an out of range `dim` at runtime: Gather may return any value for it. Make it an error
            // with a scan shape of one element more than x has, which the Reshape below rejects.
            auto min_dim = context.mark_node(std::make_shared<v0::Negative>(rank_1d));
            auto is_above_min = context.mark_node(std::make_shared<v1::GreaterEqual>(dim, min_dim));
            auto is_below_max = context.mark_node(std::make_shared<v1::Less>(dim, rank_1d));
            auto is_valid = context.mark_node(std::make_shared<v1::LogicalAnd>(is_above_min, is_below_max));
            auto size = context.mark_node(std::make_shared<v1::ReduceProd>(shape, zero, true));
            auto wrong_size = context.mark_node(std::make_shared<v1::Add>(size, one_1d));
            auto wrong_shape =
                context.mark_node(std::make_shared<v0::Concat>(OutputVector{wrong_size, one_1d, one_1d}, 0));
            scan_shape = context.mark_node(std::make_shared<v1::Select>(is_valid, scan_shape, wrong_shape));
        }
        x = context.mark_node(std::make_shared<v1::Reshape>(x, scan_shape, false));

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

        // Loop body: y_new[i] = log_add_exp(y[i], y[i - k]), where y[i - k] is -inf for i < k and k is the shift of the
        // current step.
        auto y_param = std::make_shared<v0::Parameter>(x.get_element_type(), PartialShape::dynamic(3));
        auto step_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto shifts_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{Dimension::dynamic()});
        context.mark_nodes({y_param, step_param, shifts_param});

        auto body_zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
        auto body_axis = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
        auto body_one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
        // The positions are computed from the shape inside of the body. As an input of the body they would be replaced
        // with a constant when the shape is static, and the model could not be reshaped anymore.
        auto body_shape = context.mark_node(std::make_shared<v3::ShapeOf>(y_param, element::i64));
        auto body_n = context.mark_node(std::make_shared<v8::Gather>(body_shape, body_axis, body_zero));
        auto body_positions = context.mark_node(std::make_shared<v4::Range>(body_zero, body_n, body_one, element::i64));
        auto k = context.mark_node(std::make_shared<v8::Gather>(shifts_param, step_param, body_zero));
        auto source = context.mark_node(std::make_shared<v1::Subtract>(body_positions, k));
        auto has_source = context.mark_node(std::make_shared<v1::GreaterEqual>(source, body_zero));
        // Shape [n, 1] broadcasts against [before, n, after].
        auto has_source_2d = context.mark_node(std::make_shared<v0::Unsqueeze>(has_source, body_axis));
        auto source_index = context.mark_node(std::make_shared<v1::Maximum>(source, body_zero));
        auto shifted = context.mark_node(std::make_shared<v8::Gather>(y_param, source_index, body_axis));
        auto neg_inf =
            context.mark_node(v0::Constant::create(element::f32, Shape{}, {-std::numeric_limits<float>::infinity()}));
        auto neg_inf_like = context.mark_node(std::make_shared<v1::ConvertLike>(neg_inf, y_param));
        shifted = context.mark_node(std::make_shared<v1::Select>(has_source_2d, shifted, neg_inf_like));
        auto y_new = log_add_exp(context, y_param, shifted);
        auto body_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));

        auto body = std::make_shared<Model>(OutputVector{y_new, body_condition},
                                            ParameterVector{y_param, step_param, shifts_param});
        for (const auto& body_result : body->get_results()) {
            context.mark_node(body_result);
        }
        auto exec_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));
        auto loop = std::make_shared<v5::Loop>(steps, exec_condition);
        loop->set_function(body);
        loop->set_special_body_ports({1, 1});
        loop->set_merged_input(y_param, x, y_new);
        loop->set_invariant_input(shifts_param, shifts);
        result = loop->get_iter_value(y_new, -1);
        context.mark_node(loop);

        if (rank.is_dynamic() || rank.get_length() == 0) {
            // PyTorch returns a 0-d input as is, while the scan would turn -0.0 into 0.0.
            auto is_scalar = context.mark_node(std::make_shared<v1::Equal>(input_rank, zero_1d));
            result = context.mark_node(std::make_shared<v1::Select>(is_scalar, x, result));
        }
        result = context.mark_node(std::make_shared<v1::Reshape>(result, input_shape, false));
        if (is_promoted) {
            result = context.mark_node(std::make_shared<v1::ConvertLike>(result, result_like));
        }
    }

    if (!context.input_is_none(2)) {
        context.mutate_input(2, result);
    }
    return {result};
}

}  // namespace ov::frontend::pytorch::op
