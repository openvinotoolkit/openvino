// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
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
        if (axes_const) {
            if (axes_const->get_byte_size() == 0) {
                axes = get_axes_range(context, 0);
            }
        } else {
            // The list can still turn out to be empty when shapes become known, e.g. dim=y.size() with a 0-d y. Append
            // all dimensions in that case and nothing otherwise.
            auto zero_1d = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {0}));
            auto one_1d = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {1}));
            auto minus_one = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {-1}));
            axes = context.mark_node(std::make_shared<v0::Convert>(axes, element::i32));
            axes = context.mark_node(std::make_shared<v1::Reshape>(axes, minus_one, false));
            auto all_axes = get_axes_range(context, 0);
            auto rank = context.mark_node(std::make_shared<v3::ShapeOf>(all_axes, element::i32));
            auto axes_count = context.mark_node(std::make_shared<v3::ShapeOf>(axes, element::i32));
            auto is_empty = context.mark_node(std::make_shared<v1::Equal>(axes_count, zero_1d));
            auto extra_count = context.mark_node(std::make_shared<v1::Select>(is_empty, rank, zero_1d));
            auto extra_axes = context.mark_node(std::make_shared<v8::Slice>(all_axes, zero_1d, extra_count, one_1d));
            axes = context.mark_node(std::make_shared<v0::Concat>(OutputVector{axes, extra_axes}, 0));
        }
    }
    return {context.mark_node(std::make_shared<v1::ReduceSum>(ones, axes, false))};
};

}  // namespace ov::frontend::pytorch::op
