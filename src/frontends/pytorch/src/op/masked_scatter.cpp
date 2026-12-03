// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
// Mask without a trailing same-type Convert (device-only .to()) and expand/expand_as Broadcast.
Output<Node> get_unexpanded_mask(const Output<Node>& mask) {
    auto producer = mask;
    if (const auto convert = ov::as_type_ptr<v0::Convert>(producer.get_node_shared_ptr());
        convert && convert->get_input_element_type(0) == convert->get_output_element_type(0)) {
        producer = convert->input_value(0);
    }
    if (const auto broadcast = ov::as_type_ptr<v3::Broadcast>(producer.get_node_shared_ptr())) {
        const auto broadcast_type = broadcast->get_broadcast_spec().m_type;
        if (broadcast_type == BroadcastType::BIDIRECTIONAL || broadcast_type == BroadcastType::NUMPY) {
            return broadcast->input_value(0);
        }
    }
    return producer;
}

// Number of trailing data dims over which the mask is constant (static 1 in mask); 0 if unknown or rows are scalars.
int64_t get_row_rank(const Output<Node>& data, const Output<Node>& mask) {
    const auto& data_shape = data.get_partial_shape();
    const auto& mask_shape = mask.get_partial_shape();
    if (data_shape.rank().is_dynamic() || mask_shape.rank().is_dynamic()) {
        return 0;
    }
    const auto data_rank = data_shape.rank().get_length();
    const auto mask_rank = mask_shape.rank().get_length();
    if (mask_rank > data_rank) {
        return 0;
    }
    const auto is_static_one = [](const Dimension& dim) {
        return dim.is_static() && dim.get_length() == 1;
    };
    int64_t row_rank = 0;
    while (row_rank < mask_rank && is_static_one(mask_shape[mask_rank - 1 - row_rank])) {
        ++row_rank;
    }
    const bool scalar_rows = std::all_of(data_shape.begin() + (data_rank - row_rank), data_shape.end(), is_static_one);
    return scalar_rows ? 0 : row_rank;
}

// Copies source rows, in order, into the rows of data selected by a row mask (static shapes, no NonZero).
Output<Node> scatter_rows(const NodeContext& context,
                          const Output<Node>& data,
                          const Output<Node>& mask,
                          const Output<Node>& source,
                          int64_t row_rank) {
    const auto data_rank = data.get_partial_shape().rank().get_length();
    auto zero = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {0}));
    auto one = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
    auto minus_one = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {-1}));
    auto zero_scalar = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto one_scalar = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));
    auto lead_end = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {data_rank - row_rank}));
    auto row_end = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {data_rank}));

    auto data_shape = context.mark_node(std::make_shared<v3::ShapeOf>(data, element::i64));
    auto lead_shape = context.mark_node(std::make_shared<v8::Slice>(data_shape, zero, lead_end, one));
    auto row_shape = context.mark_node(std::make_shared<v8::Slice>(data_shape, lead_end, row_end, one));
    auto num_rows = context.mark_node(std::make_shared<v1::ReduceProd>(lead_shape, zero, true));
    auto row_size = context.mark_node(std::make_shared<v1::ReduceProd>(row_shape, zero, true));

    auto unit_row_shape = context.mark_node(
        v0::Constant::create(element::i64, Shape{static_cast<size_t>(row_rank)}, std::vector<int64_t>(row_rank, 1)));
    auto row_mask_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{lead_shape, unit_row_shape}, 0));
    auto row_mask =
        context.mark_node(std::make_shared<v3::Broadcast>(mask, row_mask_shape, BroadcastType::BIDIRECTIONAL));
    row_mask = context.mark_node(std::make_shared<v1::Reshape>(row_mask, num_rows, false));
    if (row_mask->get_output_element_type(0) != element::boolean) {
        row_mask = context.mark_node(std::make_shared<v0::Convert>(row_mask, element::boolean));
    }

    // Row index into concat(data_rows, source_rows): selected row r -> num_rows + selected_count[r] - 1, else r.
    auto row_mask_i64 = context.mark_node(std::make_shared<v0::Convert>(row_mask, element::i64));
    auto selected_count = context.mark_node(std::make_shared<v0::CumSum>(row_mask_i64, zero_scalar));
    auto source_row_offset = context.mark_node(std::make_shared<v1::Add>(num_rows, minus_one));
    auto source_row_index = context.mark_node(std::make_shared<v1::Add>(selected_count, source_row_offset));
    auto num_rows_scalar = context.mark_node(std::make_shared<v0::Squeeze>(num_rows, zero_scalar));
    auto data_row_index =
        context.mark_node(std::make_shared<v4::Range>(zero_scalar, num_rows_scalar, one_scalar, element::i64));
    auto row_index = context.mark_node(std::make_shared<v1::Select>(row_mask, source_row_index, data_row_index));

    auto data_rows_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{num_rows, row_size}, 0));
    auto data_rows = context.mark_node(std::make_shared<v1::Reshape>(data, data_rows_shape, false));
    // Source is read in whole rows; a trailing partial row is dropped.
    auto flat_source = context.mark_node(std::make_shared<v1::Reshape>(source, minus_one, false));
    auto source_numel = context.mark_node(std::make_shared<v3::ShapeOf>(flat_source, element::i64));
    // row_size is 0 when data is empty.
    auto nonzero_row_size = context.mark_node(std::make_shared<v1::Maximum>(row_size, one));
    auto num_source_rows = context.mark_node(std::make_shared<v1::Divide>(source_numel, nonzero_row_size, true));
    auto used_source_numel = context.mark_node(std::make_shared<v1::Multiply>(num_source_rows, row_size));
    flat_source = context.mark_node(std::make_shared<v8::Slice>(flat_source, zero, used_source_numel, one));
    auto source_rows_shape =
        context.mark_node(std::make_shared<v0::Concat>(OutputVector{num_source_rows, row_size}, 0));
    auto source_rows = context.mark_node(std::make_shared<v1::Reshape>(flat_source, source_rows_shape, false));

    auto data_and_source_rows =
        context.mark_node(std::make_shared<v0::Concat>(OutputVector{data_rows, source_rows}, 0));
    // If source has too few rows (torch raises), Gather-8 fills the rows it can't read with zeros.
    auto result_rows = context.mark_node(std::make_shared<v8::Gather>(data_and_source_rows, row_index, zero_scalar));
    return context.mark_node(std::make_shared<v1::Reshape>(result_rows, data_shape, false));
}

// Copies source elements, in order, into the elements of data selected by mask.
Output<Node> scatter_elements(const NodeContext& context,
                              const Output<Node>& data,
                              const Output<Node>& mask,
                              const Output<Node>& source) {
    // mask should be broadcastable to data shape
    auto data_shape = context.mark_node(std::make_shared<v3::ShapeOf>(data, element::i32));
    auto expanded_mask =
        context.mark_node(std::make_shared<v3::Broadcast>(mask, data_shape, BroadcastType::BIDIRECTIONAL));
    auto index = context.mark_node(std::make_shared<v3::NonZero>(expanded_mask));
    auto input_order = context.mark_node(v0::Constant::create(element::i32, Shape{2}, {1, 0}));
    index = context.mark_node(std::make_shared<v1::Transpose>(index, input_order));
    // source can be arbitrary shape, select only relevant data
    auto const_minus_one = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {-1}));
    auto flatten_source = context.mark_node(std::make_shared<v1::Reshape>(source, const_minus_one, false));
    auto const_zero = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {0}));
    auto index_shape = context.mark_node(std::make_shared<v3::ShapeOf>(index, element::i32));
    auto index_dim_zero = context.mark_node(std::make_shared<v8::Gather>(index_shape, const_zero, const_zero));
    auto slice_steps = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {1}));
    auto sliced_source = context.mark_node(
        std::make_shared<v8::Slice>(flatten_source, const_zero, index_dim_zero, slice_steps, const_zero));
    return context.mark_node(std::make_shared<v3::ScatterNDUpdate>(data, index, sliced_source));
}
}  // namespace

OutputVector translate_masked_scatter(const NodeContext& context) {
    // aten::masked_scatter(Tensor self, Tensor mask, Tensor source) -> Tensor
    // aten::masked_scatter.out(Tensor self, Tensor mask, Tensor source, *, Tensor(a!) out) -> Tensor(a!)
    // aten::masked_scatter_(Tensor(a!) self, Tensor mask, Tensor source) -> Tensor(a!)
    num_inputs_check(context, 3, 4);
    auto data = context.get_input(0);
    auto mask = context.get_input(1);
    auto source = context.get_input(2);
    const auto unexpanded_mask = get_unexpanded_mask(mask);
    const auto row_rank = get_row_rank(data, unexpanded_mask);
    const auto update = row_rank > 0 ? scatter_rows(context, data, unexpanded_mask, source, row_rank)
                                     : scatter_elements(context, data, mask, source);
    if (!context.input_is_none(3)) {
        context.mutate_input(3, update);
    }
    return {update};
}

}  // namespace ov::frontend::pytorch::op
