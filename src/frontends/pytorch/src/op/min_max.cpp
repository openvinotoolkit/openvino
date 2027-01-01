// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/reduce_logical_or.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_min.hpp"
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

// OpenVINO min/max operations do not support boolean inputs. For boolean values, max is logical OR and min is logical
// AND.
static bool is_boolean(const Output<Node>& x) {
    return x.get_element_type() == element::boolean;
}

static Output<Node> reduce_max(const NodeContext& context,
                               const Output<Node>& x,
                               const Output<Node>& axes,
                               bool keep_dims) {
    if (is_boolean(x)) {
        return context.mark_node(std::make_shared<v1::ReduceLogicalOr>(x, axes, keep_dims));
    }
    return context.mark_node(std::make_shared<v1::ReduceMax>(x, axes, keep_dims));
}

static Output<Node> reduce_min(const NodeContext& context,
                               const Output<Node>& x,
                               const Output<Node>& axes,
                               bool keep_dims) {
    if (is_boolean(x)) {
        return context.mark_node(std::make_shared<v1::ReduceLogicalAnd>(x, axes, keep_dims));
    }
    return context.mark_node(std::make_shared<v1::ReduceMin>(x, axes, keep_dims));
}

static Output<Node> elementwise_max(const NodeContext& context, const Output<Node>& x, const Output<Node>& y) {
    if (is_boolean(x) && is_boolean(y)) {
        return context.mark_node(std::make_shared<v1::LogicalOr>(x, y));
    }
    return context.mark_node(std::make_shared<v1::Maximum>(x, y));
}

static Output<Node> elementwise_min(const NodeContext& context, const Output<Node>& x, const Output<Node>& y) {
    if (is_boolean(x) && is_boolean(y)) {
        return context.mark_node(std::make_shared<v1::LogicalAnd>(x, y));
    }
    return context.mark_node(std::make_shared<v1::Minimum>(x, y));
}

// TopK does not support boolean inputs
static Output<Node> to_topk_input(const NodeContext& context, const Output<Node>& x) {
    if (is_boolean(x)) {
        return context.mark_node(std::make_shared<v0::Convert>(x, element::i32));
    }
    return x;
}

OutputVector translate_max(const NodeContext& context) {
    // torch.max (same for torch.min) actually has two interfaces smashed together:
    // torch.max(x, dim, keepdim) and torch.max(x, y)
    num_inputs_check(context, 1, 3);
    auto x = context.get_input(0);
    // torch.max(input)
    if (context.input_is_none(1) && context.input_is_none(2)) {
        auto axes = get_axes_range(context, 0);
        return {reduce_max(context, x, axes, false)};
    }
    // torch.max(input, other)
    if (context.input_is_none(2)) {
        Output<Node> y;
        std::tie(x, y) = get_inputs_with_promoted_types(context, 0, 1);
        return {elementwise_max(context, x, y)};
    }
    // torch.max(input, dim, keepdim), returns values and indices
    auto axes_node = context.get_input(1);
    auto axis_const = context.const_input<int64_t>(1);
    auto keepdims = context.const_input<bool>(2);
    auto values = reduce_max(context, x, axes_node, keepdims);
    auto k = context.mark_node(std::make_shared<v0::Constant>(element::i32, Shape{}, 1));
    auto topk = context.mark_node(std::make_shared<v11::TopK>(to_topk_input(context, x),
                                                              k,
                                                              axis_const,
                                                              TopKMode::MAX,
                                                              TopKSortType::NONE,
                                                              element::i64));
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
        return {reduce_min(context, x, axes, false)};
    }
    // torch.min(input, other)
    if (context.input_is_none(2)) {
        Output<Node> y;
        std::tie(x, y) = get_inputs_with_promoted_types(context, 0, 1);
        return {elementwise_min(context, x, y)};
    }
    // torch.min(input, dim, keepdim), returns values and indices
    auto axes_node = context.get_input(1);
    auto axis_const = context.const_input<int64_t>(1);
    auto keepdims = context.const_input<bool>(2);
    auto values = reduce_min(context, x, axes_node, keepdims);
    auto k = context.mark_node(std::make_shared<v0::Constant>(element::i32, Shape{}, 1));
    auto topk = context.mark_node(std::make_shared<v11::TopK>(to_topk_input(context, x),
                                                              k,
                                                              axis_const,
                                                              TopKMode::MIN,
                                                              TopKSortType::NONE,
                                                              element::i64));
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
    auto res = elementwise_max(context, x, y);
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
    auto res = elementwise_min(context, x, y);
    if (!context.input_is_none(2)) {
        context.mutate_input(2, res);
    }
    return {res};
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
    auto res = reduce_min(context, x, dim, keep_dims);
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
    auto res = reduce_max(context, x, dim, keep_dims);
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

    auto amin = reduce_min(context, input, dim, keep_dims);
    auto amax = reduce_max(context, input, dim, keep_dims);

    PYTORCH_OP_CONVERSION_CHECK(context.input_is_none(3), "out argument is not supported for aten::aminmax");

    return {amin, amax};
}

}  // namespace ov::frontend::pytorch::op
