// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_min.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/util/framework_node.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

// Returns true when the output is an empty list
static bool is_empty_axes(const Output<Node>& dims_input) {
    if (is_empty_list(dims_input)) {
        return true;
    }
    if (const auto constant_src = ov::util::get_constant_from_source(dims_input)) {
        return constant_src->get_shape() == Shape{0};
    }
    return false;
}

OutputVector translate_max(const NodeContext& context) {
    // torch.max (same for torch.min) actually has two interfaces smashed together:
    // torch.max(x, dim, keepdim) and torch.max(x, y)
    num_inputs_check(context, 1, 3);
    auto x = context.get_input(0);
    // torch.max(input)
    if (context.input_is_none(1) && context.input_is_none(2)) {
        auto axes = get_axes_range(context, 0);
        return {context.mark_node(std::make_shared<v1::ReduceMax>(x, axes, false))};
    }
    // torch.max(input, other)
    if (context.input_is_none(2)) {
        Output<Node> y;
        std::tie(x, y) = get_inputs_with_promoted_types(context, 0, 1);
        return {context.mark_node(std::make_shared<v1::Maximum>(x, y))};
    }
    // torch.max(input, dim, keepdim), returns values and indices
    auto axes_node = context.get_input(1);
    auto axis_const = context.const_input<int64_t>(1);
    auto keepdims = context.const_input<bool>(2);
    auto values = context.mark_node(std::make_shared<v1::ReduceMax>(x, axes_node, keepdims));
    auto k = context.mark_node(std::make_shared<v0::Constant>(element::i32, Shape{}, 1));
    auto topk = context.mark_node(
        std::make_shared<v11::TopK>(x, k, axis_const, TopKMode::MAX, TopKSortType::NONE, element::i64));
    auto indices = topk->output(1);
    if (!keepdims) {
        indices = context.mark_node(std::make_shared<v0::Squeeze>(indices, axes_node));
    }
    return {values, indices};
};

OutputVector translate_min(const NodeContext& context) {
    // torch.min (same for torch.max) actually has two interfaces smashed together:
    // torch.min(x, dim, keepdim) and torch.min(x, y)
    num_inputs_check(context, 1, 3);
    auto x = context.get_input(0);
    // torch.min(input)
    if (context.input_is_none(1) && context.input_is_none(2)) {
        auto axes = get_axes_range(context, 0);
        return {context.mark_node(std::make_shared<v1::ReduceMin>(x, axes, false))};
    }
    // torch.min(input, other)
    if (context.input_is_none(2)) {
        Output<Node> y;
        std::tie(x, y) = get_inputs_with_promoted_types(context, 0, 1);
        return {context.mark_node(std::make_shared<v1::Minimum>(x, y))};
    }
    // torch.min(input, dim, keepdim), returns values and indices
    auto axes_node = context.get_input(1);
    auto axis_const = context.const_input<int64_t>(1);
    auto keepdims = context.const_input<bool>(2);
    auto values = context.mark_node(std::make_shared<v1::ReduceMin>(x, axes_node, keepdims));
    auto k = context.mark_node(std::make_shared<v0::Constant>(element::i32, Shape{}, 1));
    auto topk = context.mark_node(
        std::make_shared<v11::TopK>(x, k, axis_const, TopKMode::MIN, TopKSortType::NONE, element::i64));
    auto indices = topk->output(1);
    if (!keepdims) {
        indices = context.mark_node(std::make_shared<v0::Squeeze>(indices, axes_node));
    }
    return {values, indices};
};

OutputVector translate_maximum(const NodeContext& context) {
    // aten::maximum(Tensor self, Tensor other) -> Tensor

    //  aten::maximum.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)

    num_inputs_check(context, 2, 3);
    Output<Node> x;
    Output<Node> y;
    std::tie(x, y) = get_inputs_with_promoted_types(context, 0, 1);
    auto res = context.mark_node(std::make_shared<v1::Maximum>(x, y));
    if (!context.input_is_none(2)) {
        context.mutate_input(2, res);
    }
    return {res};
}

OutputVector translate_minimum(const NodeContext& context) {
    // aten::minimum(Tensor self, Tensor other) -> Tensor

    //  aten::minimum.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)

    num_inputs_check(context, 2, 3);
    Output<Node> x;
    Output<Node> y;
    std::tie(x, y) = get_inputs_with_promoted_types(context, 0, 1);
    auto res = context.mark_node(std::make_shared<v1::Minimum>(x, y));
    if (!context.input_is_none(2)) {
        context.mutate_input(2, res);
    }
    return {res};
}

static OutputVector translate_fmin_fmax(const NodeContext& context, bool is_max) {
    num_inputs_check(context, 2, 3);
    const auto [x, y] = get_inputs_with_promoted_types(context, 0, 1);
    const auto& type = x.get_element_type();
    Output<Node> result;
    if (type == element::boolean) {
        result = is_max ? context.mark_node(std::make_shared<v1::LogicalOr>(x, y))
                        : context.mark_node(std::make_shared<v1::LogicalAnd>(x, y));
    } else if (type.is_static() && type.is_integral_number()) {
        result = is_max ? context.mark_node(std::make_shared<v1::Maximum>(x, y))
                        : context.mark_node(std::make_shared<v1::Minimum>(x, y));
    } else {
        // Self-comparison also works when a scripted graph later resolves to an integer type.
        const auto y_nan = context.mark_node(std::make_shared<v1::NotEqual>(y, y));
        const auto better = context.mark_node(std::make_shared<v1::Less>(is_max ? y : x, is_max ? x : y));
        auto take_x = context.mark_node(std::make_shared<v1::LogicalOr>(better, y_nan));

        // Equal operands can differ only in the sign of zero. Its reciprocal preserves that sign.
        const auto one = context.mark_node(v0::Constant::create(element::f32, Shape{}, {1}));
        const auto zero = context.mark_node(v0::Constant::create(element::f32, Shape{}, {0}));
        const auto xf = context.mark_node(std::make_shared<v0::Convert>(x, element::f32));
        const auto inv = context.mark_node(std::make_shared<v1::Divide>(one, xf));
        const auto sign = context.mark_node(std::make_shared<v1::Less>(is_max ? zero : inv, is_max ? inv : zero));
        const auto equal = context.mark_node(std::make_shared<v1::Equal>(x, y));
        const auto tie = context.mark_node(std::make_shared<v1::LogicalAnd>(equal, sign));
        take_x = context.mark_node(std::make_shared<v1::LogicalOr>(take_x, tie));
        result = context.mark_node(std::make_shared<v1::Select>(take_x, x, y));
    }
    if (!context.input_is_none(2)) {
        result = context.mark_node(std::make_shared<v1::ConvertLike>(result, context.get_input(2)));
        context.mutate_input(2, result);
    }
    return {result};
}

OutputVector translate_fmax(const NodeContext& context) {
    return translate_fmin_fmax(context, true);
}

OutputVector translate_fmin(const NodeContext& context) {
    return translate_fmin_fmax(context, false);
}

OutputVector translate_amin(const NodeContext& context) {
    // aten::amin(Tensor self, int[1] dim=[], bool keepdim=False) -> Tensor

    // aten::amin.out(Tensor self, int[1] dim=[], bool keepdim=False, *, Tensor(a!) out) -> Tensor(a!)
    num_inputs_check(context, 1, 4);
    auto x = context.get_input(0);
    // From torch 2.8, amin dim input is optional; an empty list also means reduce all dims
    auto dim_input = !context.input_is_none(1) ? context.get_input(1) : Output<Node>{};
    auto dim = (dim_input.get_node() == nullptr || is_empty_axes(dim_input)) ? get_axes_range(context, 0) : dim_input;
    bool keep_dims = false;
    if (!context.input_is_none(2)) {
        keep_dims = context.const_input<bool>(2);
    }
    auto res = context.mark_node(std::make_shared<v1::ReduceMin>(x, dim, keep_dims));
    if (!context.input_is_none(3)) {
        context.mutate_input(3, res);
    }
    return {res};
}

OutputVector translate_amax(const NodeContext& context) {
    // aten::amax(Tensor self, int[1] dim=[], bool keepdim=False) -> Tensor

    // aten::amax.out(Tensor self, int[1] dim=[], bool keepdim=False, *, Tensor(a!) out) -> Tensor(a!)
    num_inputs_check(context, 1, 4);
    auto x = context.get_input(0);
    // From torch 2.8, amax dim input is optional; an empty list also means reduce all dims
    auto dim_input = !context.input_is_none(1) ? context.get_input(1) : Output<Node>{};
    auto dim = (dim_input.get_node() == nullptr || is_empty_axes(dim_input)) ? get_axes_range(context, 0) : dim_input;
    bool keep_dims = false;
    if (!context.input_is_none(2)) {
        keep_dims = context.const_input<bool>(2);
    }
    auto res = context.mark_node(std::make_shared<v1::ReduceMax>(x, dim, keep_dims));
    if (!context.input_is_none(3)) {
        context.mutate_input(3, res);
    }
    return {res};
}

OutputVector translate_aminmax(const NodeContext& context) {
    num_inputs_check(context, 1, 4);  // Expect between 1 and 4 inputs
                                      // (input tensor, dim = none, keepdim = false, out = none)

    auto input = context.get_input(0);

    // From torch 2.8, amax dim input is optional; an empty list also means reduce all dims
    auto dim_input = context.has_attribute("dim") ? context.get_input("dim")
                                                  : (!context.input_is_none(1) ? context.get_input(1) : Output<Node>{});
    auto dim = (dim_input.get_node() == nullptr || is_empty_axes(dim_input)) ? get_axes_range(context, 0) : dim_input;

    // check if keepdim is provided, if not, set it to false like PyTorch
    bool keep_dims = get_const_input_or_attribute(context, 2, "keepdim", false);

    auto amin = context.mark_node(std::make_shared<v1::ReduceMin>(input, dim, keep_dims));
    auto amax = context.mark_node(std::make_shared<v1::ReduceMax>(input, dim, keep_dims));

    PYTORCH_OP_CONVERSION_CHECK(context.input_is_none(3), "out argument is not supported for aten::aminmax");

    return {amin, amax};
}

}  // namespace ov::frontend::pytorch::op
