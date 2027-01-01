// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

namespace {
// PyTorch reduces over all dimensions if dim is None or an empty list,
// while ReduceSum with empty axes returns its input unchanged.
Output<Node> get_sum_axes(const NodeContext& context, size_t dim_idx) {
    if (!context.input_is_none(dim_idx)) {
        const auto dims = get_input_concat_if_list(context, dim_idx);
        if (!ov::util::is_empty_constant_tensor(dims)) {
            return dims;
        }
    }
    return get_axes_range(context, 0);
}
}  // namespace

OutputVector translate_sum(const NodeContext& context) {
    // aten::sum.dim_IntList(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None) -> Tensor
    // aten::sum(Tensor self, *, ScalarType? dtype=None) -> Tensor
    // aten::sum.IntList_out(Tensor self, int[1]? dim, bool keepdim=False, *, ScalarType? dtype=None, Tensor(a!) out)
    // aten::sum.out(Tensor self, *, ScalarType? dtype=None, Tensor(a!) out) -> Tensor(a!)
    // aten::sum.int(int[] self) -> int
    // aten::sum.float(float[] self) -> float
    // aten::sum.bool(bool[] self) -> int
    num_inputs_check(context, 1, 5);
    bool keep_dims = false;
    auto num_inputs = context.get_input_size();
    size_t axis_idx;
    size_t dtype_idx;
    size_t keep_dims_idx;
    size_t out_idx;
    if (num_inputs < 4) {
        // move parameters that not in signature out of number of inputs range
        keep_dims_idx = 4;
        axis_idx = 3;
        dtype_idx = 1;
        out_idx = 2;
    } else {
        axis_idx = 1;
        keep_dims_idx = 2;
        dtype_idx = 3;
        out_idx = 4;
    }
    auto data = context.get_input(0);
    auto data_dtype = simplified_type_interpret(context.get_input_type(0));
    // PyTorch sum converts any integer type or bool to i64 for preventing overflow
    if ((data.get_element_type().is_static() && data.get_element_type().is_integral()) ||
        (data_dtype.is<element::Type>() && data_dtype.as<element::Type>().is_static() &&
         data_dtype.as<element::Type>().is_integral())) {
        data = context.mark_node(std::make_shared<ov::op::v0::Convert>(data, element::i64));
    }
    const auto axes = get_sum_axes(context, axis_idx);
    if (!context.input_is_none(keep_dims_idx)) {
        keep_dims = context.const_input<bool>(keep_dims_idx);
    }

    auto reduce = std::make_shared<ov::op::v1::ReduceSum>(data, axes, keep_dims);
    Output<Node> sum = context.mark_node(reduce);

    if (!context.input_is_none(dtype_idx)) {
        sum = apply_dtype(context, dtype_idx, sum);
    }

    if (!context.input_is_none(out_idx)) {
        context.mutate_input(out_idx, sum);
    }
    return {sum};
};

OutputVector translate_sum_fx(const NodeContext& context) {
    num_inputs_check(context, 1, 3);
    bool keep_dims = false;
    auto data = context.get_input(0);
    auto data_dtype = simplified_type_interpret(context.get_input_type(0));
    if (context.has_attribute("dtype")) {
        auto dtype = context.get_attribute<element::Type>("dtype");
        data = context.mark_node(std::make_shared<ov::op::v0::Convert>(data, dtype));
    } else if ((data.get_element_type().is_static() && data.get_element_type().is_integral()) ||
               (data_dtype.is<element::Type>() && data_dtype.as<element::Type>().is_static() &&
                data_dtype.as<element::Type>().is_integral())) {
        // PyTorch sum converts any integer type or bool to i64 for preventing overflow
        data = context.mark_node(std::make_shared<ov::op::v0::Convert>(data, element::i64));
    }
    const auto axes = get_sum_axes(context, 1);
    if (!context.input_is_none(2)) {
        keep_dims = context.const_input<bool>(2);
    }

    return {context.mark_node(std::make_shared<ov::op::v1::ReduceSum>(data, axes, keep_dims))};
};

}  // namespace ov::frontend::pytorch::op