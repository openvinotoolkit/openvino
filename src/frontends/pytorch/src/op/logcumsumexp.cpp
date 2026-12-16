// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>
#include <vector>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/exp.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/log.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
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
    auto one = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1}));
    auto one_like = context.mark_node(std::make_shared<v1::ConvertLike>(one, a));
    auto one_plus_exp = context.mark_node(std::make_shared<v1::Add>(one_like, exp_val));
    auto log_val = context.mark_node(std::make_shared<v0::Log>(one_plus_exp));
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
    auto dim = context.const_input<int64_t>(1);
    const auto rank = x.get_partial_shape().rank();

    Output<Node> result;
    if (rank.is_static() && rank.get_length() == 0) {
        PYTORCH_OP_CONVERSION_CHECK(dim == 0 || dim == -1, "aten::logcumsumexp: dim is out of range for a 0-d input.");
        result = x;
    } else {
        if (rank.is_static()) {
            const auto r = rank.get_length();
            PYTORCH_OP_CONVERSION_CHECK(dim >= -r && dim < r, "aten::logcumsumexp: dim is out of range.");
            // The negative form needs no rank to place the mask below.
            if (dim >= 0) {
                dim -= r;
            }
        }

        // n = x.shape[dim], positions = [0, 1, ..., n - 1]
        auto shape = context.mark_node(std::make_shared<v3::ShapeOf>(x, element::i64));
        auto dim_scalar = context.mark_node(v0::Constant::create(element::i64, Shape{}, {dim}));
        auto zero_axis = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
        auto n = context.mark_node(std::make_shared<v8::Gather>(shape, dim_scalar, zero_axis));
        auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
        auto one = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
        auto positions = context.mark_node(std::make_shared<v4::Range>(zero, n, one, element::i64));

        // A per-position mask along dim must broadcast against x: shape [n, 1, ..., 1] with one unit dimension per
        // axis after dim.
        auto dim_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {dim}));
        auto n_1d = context.mark_node(std::make_shared<v8::Gather>(shape, dim_1d, zero_axis));
        Output<Node> trailing_ones;
        if (dim < 0) {
            trailing_ones = context.mark_node(v0::Constant::create(element::i64,
                                                                   Shape{static_cast<size_t>(-dim - 1)},
                                                                   std::vector<int64_t>(-dim - 1, 1)));
        } else {
            // Unknown rank and non-negative dim: as many ones as x has axes after dim.
            auto rank_1d = context.mark_node(std::make_shared<v3::ShapeOf>(shape, element::i64));
            auto ones = context.mark_node(std::make_shared<v3::Broadcast>(one, rank_1d));
            auto start = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {dim + 1}));
            auto stop =
                context.mark_node(v0::Constant::create(element::i64, Shape{1}, {std::numeric_limits<int64_t>::max()}));
            auto step = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
            trailing_ones = context.mark_node(std::make_shared<v8::Slice>(ones, start, stop, step));
        }
        auto mask_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{n_1d, trailing_ones}, 0));

        // Number of scan steps: ceil(log2(n)), counted exactly as the number of shifts 1, 2, 4, ... below n (a float
        // log2 rounds down for n just above a large power of two and would skip the last step). At least one step
        // is made; for n <= 1 it only adds -inf terms.
        std::vector<int64_t> shift_values;
        for (int64_t shift = 1; shift < std::numeric_limits<int32_t>::max(); shift *= 2) {
            shift_values.push_back(shift);
        }
        auto shifts = context.mark_node(v0::Constant::create(element::i64, Shape{shift_values.size()}, shift_values));
        auto is_needed = context.mark_node(std::make_shared<v1::Less>(shifts, n));
        auto is_needed_i64 = context.mark_node(std::make_shared<v0::Convert>(is_needed, element::i64));
        auto steps = context.mark_node(std::make_shared<v1::ReduceSum>(is_needed_i64, zero_axis, false));
        steps = context.mark_node(std::make_shared<v1::Maximum>(steps, one));

        // Loop body: y_new[i] = log_add_exp(y[i], y[i - k]), where y[i - k] is -inf for i < k; then k *= 2.
        auto y_param = std::make_shared<v0::Parameter>(x.get_element_type(), x.get_partial_shape());
        auto k_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{});
        auto positions_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{Dimension::dynamic()});
        auto mask_shape_param = std::make_shared<v0::Parameter>(element::i64, PartialShape{Dimension::dynamic()});

        context.mark_nodes({y_param, k_param, positions_param, mask_shape_param});

        auto source = context.mark_node(std::make_shared<v1::Subtract>(positions_param, k_param));
        auto body_zero = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
        auto has_source = context.mark_node(std::make_shared<v1::GreaterEqual>(source, body_zero));
        auto source_index = context.mark_node(std::make_shared<v1::Maximum>(source, body_zero));
        auto gather_axis = context.mark_node(v0::Constant::create(element::i64, Shape{}, {dim}));
        auto shifted = context.mark_node(std::make_shared<v8::Gather>(y_param, source_index, gather_axis));
        auto has_source_b = context.mark_node(std::make_shared<v1::Reshape>(has_source, mask_shape_param, false));
        auto neg_inf =
            context.mark_node(v0::Constant::create(element::f32, Shape{}, {-std::numeric_limits<float>::infinity()}));
        auto neg_inf_like = context.mark_node(std::make_shared<v1::ConvertLike>(neg_inf, y_param));
        shifted = context.mark_node(std::make_shared<v1::Select>(has_source_b, shifted, neg_inf_like));
        auto y_new = log_add_exp(context, y_param, shifted);
        auto two = context.mark_node(v0::Constant::create(element::i64, Shape{}, {2}));
        auto k_new = context.mark_node(std::make_shared<v1::Multiply>(k_param, two));
        auto body_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));

        auto body = std::make_shared<Model>(OutputVector{y_new, k_new, body_condition},
                                            ParameterVector{y_param, k_param, positions_param, mask_shape_param});
        auto exec_condition = context.mark_node(v0::Constant::create(element::boolean, Shape{}, {true}));
        auto loop = std::make_shared<v5::Loop>(steps, exec_condition);
        loop->set_function(body);
        loop->set_special_body_ports({-1, 2});
        loop->set_merged_input(y_param, x, y_new);
        loop->set_merged_input(k_param, one, k_new);
        loop->set_invariant_input(positions_param, positions);
        loop->set_invariant_input(mask_shape_param, mask_shape);
        result = loop->get_iter_value(y_new, -1);
        context.mark_node(loop);
    }

    if (!context.input_is_none(2)) {
        context.mutate_input(2, result);
    }
    return {result};
}

}  // namespace ov::frontend::pytorch::op
