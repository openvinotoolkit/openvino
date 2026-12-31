// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/slice.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

namespace {
bool non_gather_dims_equal(const PartialShape& data_shape, const PartialShape& index_shape, int64_t axis) {
    if (data_shape.rank().is_dynamic() || data_shape.rank() != index_shape.rank())
        return false;
    const auto rank = data_shape.rank().get_length();
    if (!ov::util::is_axis_valid(axis, rank))
        return false;
    axis = static_cast<int64_t>(ov::util::normalize_axis(axis, rank));
    for (int64_t i = 0; i < rank; ++i) {
        if (i != axis && (data_shape[i].is_dynamic() || data_shape[i] != index_shape[i]))
            return false;
    }
    return true;
}
}  // namespace

OutputVector translate_gather(const NodeContext& context) {
    // aten::gather(Tensor self, int dim, Tensor index, *, bool sparse_grad=False) -> Tensor
    // aten::gather.out(Tensor self, int dim, Tensor index, *, bool sparse_grad=False, Tensor(a!) out) -> Tensor(a!)
    num_inputs_check(context, 3, 5);
    auto x = context.get_input(0);
    auto axis = context.const_input<int64_t>(1);
    auto index = context.get_input(2);
    index = context.mark_node(std::make_shared<ov::op::v0::Convert>(index, element::i32));
    if (!non_gather_dims_equal(x.get_partial_shape(), index.get_partial_shape(), axis)) {
        // PyTorch allows smaller indices on non-gathered dimensions. Keep the full data extent on the gather axis.
        auto index_shape_rank = get_shape_rank(context, index, false, element::i64);
        auto index_shape = std::get<0>(index_shape_rank);
        auto index_rank = std::get<1>(index_shape_rank);
        auto zero = context.mark_node(ov::op::v0::Constant::create(element::i64, Shape{}, {0}));
        auto one = context.mark_node(ov::op::v0::Constant::create(element::i64, Shape{}, {1}));
        Output<Node> axis_node = context.mark_node(ov::op::v0::Constant::create(element::i64, Shape{1}, {axis}));
        axis_node = normalize_axis(context, axis_node, index_rank);
        auto max_stop = context.mark_node(
            ov::op::v0::Constant::create(element::i64, Shape{1}, {std::numeric_limits<int64_t>::max()}));
        auto stop =
            context.mark_node(std::make_shared<ov::op::v3::ScatterUpdate>(index_shape, axis_node, max_stop, zero));
        auto starts = context.mark_node(std::make_shared<ov::op::v3::Broadcast>(zero, index_rank));
        auto steps = context.mark_node(std::make_shared<ov::op::v3::Broadcast>(one, index_rank));
        auto axes = get_node_axes_range(context, index);
        x = context.mark_node(std::make_shared<ov::op::v8::Slice>(x, starts, stop, steps, axes));
    }
    // input 3 sparse_grad if True, gradient w.r.t. input will be a sparse tensor, used only for training, skip
    auto gather_elements = context.mark_node(std::make_shared<ov::op::v6::GatherElements>(x, index, axis));
    if (!context.input_is_none(4)) {
        context.mutate_input(4, gather_elements);
    }
    return {gather_elements};
};

}  // namespace ov::frontend::pytorch::op
