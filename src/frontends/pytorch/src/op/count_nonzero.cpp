// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

OutputVector translate_count_nonzero(const NodeContext& context) {
    // aten::count_nonzero(Tensor self, int? dim=None) -> Tensor
    // aten::count_nonzero.dim_IntList(Tensor self, int[] dim) -> Tensor
    // The result is always int64, like in PyTorch.
    num_inputs_check(context, 1, 2);
    auto data = context.get_input(0);
    auto zero = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    auto zero_like_data = context.mark_node(std::make_shared<v1::ConvertLike>(zero, data));
    auto is_nonzero = context.mark_node(std::make_shared<v1::NotEqual>(data, zero_like_data));
    auto ones = context.mark_node(std::make_shared<v0::Convert>(is_nonzero, element::i64));

    Output<Node> axes;
    if (context.input_is_none(1)) {
        axes = get_axes_range(context, 0);
    } else {
        axes = get_input_concat_if_list(context, 1);
        // An empty list of dimensions means all of them.
        const auto axes_const = ov::as_type_ptr<v0::Constant>(axes.get_node_shared_ptr());
        if (axes_const && axes_const->get_byte_size() == 0) {
            axes = get_axes_range(context, 0);
        }
    }
    return {context.mark_node(std::make_shared<v1::ReduceSum>(ones, axes, false))};
};

}  // namespace ov::frontend::pytorch::op
