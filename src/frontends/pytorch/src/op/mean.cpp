// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
// PyTorch reduces over all dimensions if dim is None or an empty list,
// while ReduceMean with empty axes returns its input unchanged.
Output<Node> get_mean_axes(const NodeContext& context, size_t dim_idx, const Output<Node>& x) {
    if (!context.input_is_none(dim_idx)) {
        const auto dims = get_input_concat_if_list(context, dim_idx);
        if (!ov::util::is_empty_constant_tensor(dims)) {
            return dims;
        }
    }
    return get_node_axes_range(context, x);
}
}  // namespace

OutputVector translate_mean(const NodeContext& context) {
    num_inputs_check(context, 2, 5);
    auto x = context.get_input(0);
    auto num_inputs = context.get_input_size();
    bool keep_dims = false;
    Output<Node> axes;
    // aten::mean(Tensor self, *, ScalarType? dtype=None) -> Tensor
    if (num_inputs == 2) {
        axes = get_axes_range(context, 0);
        if (!context.input_is_none(1)) {
            x = apply_dtype(context, 1, x);
        }
    } else {
        // aten::mean.dim(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor
        // aten::mean.out(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None, Tensor(a!) out) ->
        // Tensor(a!)

        axes = get_mean_axes(context, 1, x);
        if (!context.input_is_none(2)) {
            keep_dims = context.const_input<bool>(2);
        }
        if (!context.input_is_none(3)) {
            x = apply_dtype(context, 3, x);
        }
    }
    auto mean = context.mark_node(std::make_shared<v1::ReduceMean>(x, axes, keep_dims));
    if (num_inputs == 5 && !context.input_is_none(4)) {
        context.mutate_input(4, mean);
    }
    return {mean};
};

OutputVector translate_mean_fx(const NodeContext& context) {
    num_inputs_check(context, 1, 5);
    auto x = context.get_input(0);
    auto num_inputs = context.get_input_size();
    bool keep_dims = false;
    if (context.has_attribute("dtype")) {
        auto dtype = context.get_attribute<element::Type>("dtype");
        x = context.mark_node(std::make_shared<v0::Convert>(x, dtype));
    }
    const auto axes = get_mean_axes(context, 1, x);
    if (num_inputs > 2) {
        if (!context.input_is_none(2)) {
            keep_dims = context.const_input<bool>(2);
        }
        if (!context.input_is_none(3)) {
            x = apply_dtype(context, 3, x);
        }
    }
    auto mean = context.mark_node(std::make_shared<v1::ReduceMean>(x, axes, keep_dims));
    if (num_inputs == 5 && !context.input_is_none(4)) {
        context.mutate_input(4, mean);
    }
    return {mean};
};

}  // namespace ov::frontend::pytorch::op
