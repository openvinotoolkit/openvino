// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <vector>

#include "openvino/core/validation_util.hpp"
#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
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
#include "openvino/op/util/shape_of_base.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
bool is_broadcast_to_data_shape(const std::shared_ptr<v3::Broadcast>& broadcast, const Output<Node>& data) {
    const auto broadcast_type = broadcast->get_broadcast_spec().m_type;
    if (broadcast_type != BroadcastType::BIDIRECTIONAL && broadcast_type != BroadcastType::NUMPY) {
        return false;
    }
    const auto& data_shape = data.get_partial_shape();
    const auto& out_shape = broadcast->get_output_partial_shape(0);
    if (data_shape.rank().is_static() && out_shape.rank().is_static()) {
        if (data_shape.rank().get_length() != out_shape.rank().get_length()) {
            return false;
        }
        for (int64_t dim_idx = 0; dim_idx < data_shape.rank().get_length(); ++dim_idx) {
            if (data_shape[dim_idx].is_static() && out_shape[dim_idx].is_static() &&
                data_shape[dim_idx].get_length() != out_shape[dim_idx].get_length()) {
                return false;
            }
        }
    }
    if (data_shape.is_static() && out_shape.is_static() && data_shape == out_shape) {
        return true;
    }
    const auto is_shape_of_data = [&data](const Output<Node>& output) {
        const auto shape_of = ov::as_type_ptr<ov::op::util::ShapeOfBase>(output.get_node_shared_ptr());
        return shape_of && shape_of->input_value(0) == data;
    };
    auto target_shape = broadcast->input_value(1);
    if (const auto abs_op = ov::as_type_ptr<v0::Abs>(target_shape.get_node_shared_ptr())) {
        target_shape = abs_op->input_value(0);
    }
    if (is_shape_of_data(target_shape)) {
        return true;
    }
    if (const auto concat = ov::as_type_ptr<v0::Concat>(target_shape.get_node_shared_ptr());
        concat && data_shape.rank().is_static() && concat->get_axis() == 0 &&
        static_cast<int64_t>(concat->get_input_size()) == data_shape.rank().get_length()) {
        for (size_t input_idx = 0; input_idx < concat->get_input_size(); ++input_idx) {
            const auto shape_part = concat->input_value(input_idx);
            if (const auto dim_constant = ov::util::get_constant_from_source(shape_part)) {
                const auto dim_values = dim_constant->cast_vector<int64_t>();
                if (dim_values.size() == 1 && data_shape[input_idx].is_static() &&
                    dim_values[0] == data_shape[input_idx].get_length()) {
                    continue;
                }
                return false;
            }
            if (const auto gather = ov::as_type_ptr<v8::Gather>(shape_part.get_node_shared_ptr())) {
                const auto idx_const = ov::util::get_constant_from_source(gather->input_value(1));
                if (is_shape_of_data(gather->input_value(0)) && idx_const) {
                    const auto gather_indices = idx_const->cast_vector<int64_t>();
                    if (gather_indices.size() == 1 && gather_indices[0] == static_cast<int64_t>(input_idx)) {
                        continue;
                    }
                }
            }
            return false;
        }
        return true;
    }
    return false;
}

Output<Node> peel_mask_convert(const Output<Node>& mask_input) {
    if (const auto convert = ov::as_type_ptr<v0::Convert>(mask_input.get_node_shared_ptr())) {
        const auto& in_type = convert->get_input_element_type(0);
        const auto& out_type = convert->get_output_element_type(0);
        if (in_type == out_type || (out_type == element::boolean && in_type.is_integral())) {
            return convert->input_value(0);
        }
    }
    return mask_input;
}

struct UnexpandedMask {
    Output<Node> mask;
    bool peeled_broadcast;
};

UnexpandedMask get_unexpanded_mask(const Output<Node>& data, const Output<Node>& mask_input) {
    auto mask_producer = peel_mask_convert(mask_input);
    if (const auto broadcast = ov::as_type_ptr<v3::Broadcast>(mask_producer.get_node_shared_ptr());
        broadcast && is_broadcast_to_data_shape(broadcast, data)) {
        return {peel_mask_convert(broadcast->input_value(0)), true};
    }
    return {mask_producer, false};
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

bool may_mask_expand_data(const PartialShape& data_shape, const PartialShape& mask_shape) {
    if (data_shape.rank().is_dynamic() || mask_shape.rank().is_dynamic()) {
        return true;
    }
    const auto mask_rank = mask_shape.rank().get_length();
    const auto rank_offset = data_shape.rank().get_length() - mask_rank;
    if (rank_offset < 0) {
        return true;
    }
    for (int64_t dim_idx = 0; dim_idx < mask_rank; ++dim_idx) {
        const auto& data_dim = data_shape[rank_offset + dim_idx];
        const auto& mask_dim = mask_shape[dim_idx];
        const bool mask_is_one = mask_dim.is_static() && mask_dim.get_length() == 1;
        const bool data_not_one = data_dim.is_static() && data_dim.get_length() != 1;
        if (!mask_is_one && !data_not_one) {
            return true;
        }
    }
    return false;
}

// Copies source rows, in order, into the rows of data selected by a row mask.
Output<Node> scatter_rows(const NodeContext& context,
                          const Output<Node>& data,
                          const Output<Node>& mask,
                          const Output<Node>& source,
                          int64_t row_rank,
                          bool expand_data) {
    const auto data_rank = data.get_partial_shape().rank().get_length();
    const bool has_lead_dims = row_rank < data_rank;

    auto zero_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {0}));
    auto one_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {1}));
    auto minus_one_1d = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {-1}));
    auto zero_scalar = context.mark_node(v0::Constant::create(element::i64, Shape{}, {0}));
    auto one_scalar = context.mark_node(v0::Constant::create(element::i64, Shape{}, {1}));

    auto data_shape = context.mark_node(std::make_shared<v3::ShapeOf>(data, element::i64));
    auto unit_row_shape = context.mark_node(
        v0::Constant::create(element::i64, Shape{static_cast<size_t>(row_rank)}, std::vector<int64_t>(row_rank, 1)));

    Output<Node> row_shape = data_shape;
    Output<Node> row_mask_shape = unit_row_shape;
    Output<Node> lead_end;
    Output<Node> lead_shape;
    if (has_lead_dims) {
        lead_end = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {data_rank - row_rank}));
        auto row_end = context.mark_node(v0::Constant::create(element::i64, Shape{1}, {data_rank}));
        lead_shape = context.mark_node(std::make_shared<v8::Slice>(data_shape, zero_1d, lead_end, one_1d));
        row_shape = context.mark_node(std::make_shared<v8::Slice>(data_shape, lead_end, row_end, one_1d));
        row_mask_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{lead_shape, unit_row_shape}, 0));
    }

    const auto mask_bcast_type = expand_data ? BroadcastType::BIDIRECTIONAL : BroadcastType::NUMPY;
    auto row_mask = context.mark_node(std::make_shared<v3::Broadcast>(mask, row_mask_shape, mask_bcast_type));

    Output<Node> work_data = data;
    Output<Node> out_shape = data_shape;
    if (expand_data) {
        auto mask_out_shape = context.mark_node(std::make_shared<v3::ShapeOf>(row_mask, element::i64));
        lead_shape = context.mark_node(std::make_shared<v8::Slice>(mask_out_shape, zero_1d, lead_end, one_1d));
        out_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{lead_shape, row_shape}, 0));
        work_data = context.mark_node(std::make_shared<v3::Broadcast>(data, out_shape, BroadcastType::NUMPY));
    }

    Output<Node> num_rows = one_1d;
    if (has_lead_dims) {
        num_rows = context.mark_node(std::make_shared<v1::ReduceProd>(lead_shape, zero_1d, true));
    }
    auto row_size = context.mark_node(std::make_shared<v1::ReduceProd>(row_shape, zero_1d, true));

    row_mask = context.mark_node(std::make_shared<v1::Reshape>(row_mask, num_rows, false));
    if (row_mask->get_output_element_type(0) != element::boolean) {
        row_mask = context.mark_node(std::make_shared<v0::Convert>(row_mask, element::boolean));
    }

    // Row index into concat(data_rows, source_rows): selected row r -> num_rows + selected_count[r] - 1, else r.
    auto row_mask_i64 = context.mark_node(std::make_shared<v0::Convert>(row_mask, element::i64));
    auto selected_count = context.mark_node(std::make_shared<v0::CumSum>(row_mask_i64, zero_scalar));
    auto source_row_offset = context.mark_node(std::make_shared<v1::Add>(num_rows, minus_one_1d));
    auto source_row_index = context.mark_node(std::make_shared<v1::Add>(selected_count, source_row_offset));
    auto num_rows_scalar = context.mark_node(std::make_shared<v0::Squeeze>(num_rows, zero_scalar));
    auto data_row_index =
        context.mark_node(std::make_shared<v4::Range>(zero_scalar, num_rows_scalar, one_scalar, element::i64));
    auto row_index = context.mark_node(std::make_shared<v1::Select>(row_mask, source_row_index, data_row_index));

    auto data_rows_shape = context.mark_node(std::make_shared<v0::Concat>(OutputVector{num_rows, row_size}, 0));
    auto data_rows = context.mark_node(std::make_shared<v1::Reshape>(work_data, data_rows_shape, false));
    // Source is read in whole rows, at most num_rows of them; a trailing partial row is dropped.
    auto flat_source = context.mark_node(std::make_shared<v1::Reshape>(source, minus_one_1d, false));
    auto data_numel = context.mark_node(std::make_shared<v1::Multiply>(num_rows, row_size));
    auto source_numel = context.mark_node(
        std::make_shared<v1::Minimum>(context.mark_node(std::make_shared<v3::ShapeOf>(flat_source, element::i64)),
                                      data_numel));
    auto nonzero_row_size = context.mark_node(std::make_shared<v1::Maximum>(row_size, one_1d));
    auto num_source_rows = context.mark_node(std::make_shared<v1::Divide>(source_numel, nonzero_row_size, true));
    auto used_source_numel = context.mark_node(std::make_shared<v1::Multiply>(num_source_rows, row_size));
    flat_source = context.mark_node(std::make_shared<v8::Slice>(flat_source, zero_1d, used_source_numel, one_1d));
    auto source_rows_shape =
        context.mark_node(std::make_shared<v0::Concat>(OutputVector{num_source_rows, row_size}, 0));
    auto source_rows = context.mark_node(std::make_shared<v1::Reshape>(flat_source, source_rows_shape, false));

    auto data_and_source_rows =
        context.mark_node(std::make_shared<v0::Concat>(OutputVector{data_rows, source_rows}, 0));
    // When source has fewer rows than selected, Gather-8 fills out-of-range rows with zeros.
    auto result_rows = context.mark_node(std::make_shared<v8::Gather>(data_and_source_rows, row_index, zero_scalar));
    return context.mark_node(std::make_shared<v1::Reshape>(result_rows, out_shape, false));
}

// Copies source elements, in order, into the elements of data selected by mask.
Output<Node> scatter_elements(const NodeContext& context,
                              const Output<Node>& data,
                              const Output<Node>& mask,
                              const Output<Node>& source,
                              bool expand_data) {
    auto data_shape = context.mark_node(std::make_shared<v3::ShapeOf>(data, element::i32));
    auto expanded_mask =
        context.mark_node(std::make_shared<v3::Broadcast>(mask, data_shape, BroadcastType::BIDIRECTIONAL));
    Output<Node> target_data = data;
    if (expand_data) {
        auto out_shape = context.mark_node(std::make_shared<v3::ShapeOf>(expanded_mask, element::i32));
        target_data = context.mark_node(std::make_shared<v3::Broadcast>(data, out_shape, BroadcastType::NUMPY));
    }
    auto index = context.mark_node(std::make_shared<v3::NonZero>(expanded_mask));
    auto input_order = context.mark_node(v0::Constant::create(element::i32, Shape{2}, {1, 0}));
    index = context.mark_node(std::make_shared<v1::Transpose>(index, input_order));
    auto const_minus_one = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {-1}));
    auto flatten_source = context.mark_node(std::make_shared<v1::Reshape>(source, const_minus_one, false));
    auto const_zero = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {0}));
    auto index_shape = context.mark_node(std::make_shared<v3::ShapeOf>(index, element::i32));
    auto index_dim_zero = context.mark_node(std::make_shared<v8::Gather>(index_shape, const_zero, const_zero));
    auto slice_steps = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {1}));
    auto sliced_source = context.mark_node(
        std::make_shared<v8::Slice>(flatten_source, const_zero, index_dim_zero, slice_steps, const_zero));
    return context.mark_node(std::make_shared<v3::ScatterNDUpdate>(target_data, index, sliced_source));
}

PartialShape get_result_shape(const NodeContext& context,
                              const PartialShape& data_shape,
                              const PartialShape& mask_shape,
                              bool is_inplace) {
    PartialShape result_shape = data_shape;
    bool compatible = PartialShape::broadcast_merge_into(result_shape, mask_shape, AutoBroadcastType::NUMPY);
    if (compatible && is_inplace) {
        compatible = result_shape.rank() == data_shape.rank();
        for (int64_t dim_idx = 0; compatible && dim_idx < data_shape.rank().get_length(); ++dim_idx) {
            compatible = data_shape[dim_idx].is_dynamic() || result_shape[dim_idx].is_dynamic() ||
                         data_shape[dim_idx] == result_shape[dim_idx];
        }
    }
    PYTORCH_OP_CONVERSION_CHECK(compatible, "Incompatible shapes of self and mask in ", context.get_op_type());
    return result_shape;
}

Output<Node> make_empty_result(const NodeContext& context, const Output<Node>& data, const Shape& result_shape) {
    if (data.get_shape() == result_shape) {
        return data;
    }
    auto target_shape = context.mark_node(v0::Constant::create(element::i64, Shape{result_shape.size()}, result_shape));
    return context.mark_node(std::make_shared<v3::Broadcast>(data, target_shape, BroadcastType::NUMPY));
}

Output<Node> make_update(const NodeContext& context,
                         const Output<Node>& data,
                         const Output<Node>& mask,
                         const Output<Node>& source,
                         bool is_inplace) {
    const auto& data_shape = data.get_partial_shape();
    const auto& mask_shape = mask.get_partial_shape();
    if (data_shape.rank().is_static() && mask_shape.rank().is_static()) {
        const auto result_shape = get_result_shape(context, data_shape, mask_shape, is_inplace);
        if (data_shape.is_static() && result_shape.is_static() && ov::shape_size(result_shape.to_shape()) == 0) {
            return make_empty_result(context, data, result_shape.to_shape());
        }
    }

    const auto unexpanded_mask = get_unexpanded_mask(data, mask);
    const bool expand_data = !is_inplace && !unexpanded_mask.peeled_broadcast &&
                             may_mask_expand_data(data_shape, unexpanded_mask.mask.get_partial_shape());
    const auto row_rank = get_row_rank(data, unexpanded_mask.mask);
    if (row_rank == 0) {
        return scatter_elements(context, data, mask, source, expand_data);
    }
    return scatter_rows(context, data, unexpanded_mask.mask, source, row_rank, expand_data);
}
}  // namespace

OutputVector translate_masked_scatter(const NodeContext& context) {
    // aten::masked_scatter(Tensor self, Tensor mask, Tensor source) -> Tensor
    // aten::masked_scatter.out(Tensor self, Tensor mask, Tensor source, *, Tensor(a!) out) -> Tensor(a!)
    // aten::masked_scatter_(Tensor(a!) self, Tensor mask, Tensor source) -> Tensor(a!)
    num_inputs_check(context, 3, 4);
    const bool is_inplace = normalize_op_type(context.get_op_type()) == "aten::masked_scatter_";
    const auto update =
        make_update(context, context.get_input(0), context.get_input(1), context.get_input(2), is_inplace);
    if (!context.input_is_none(3)) {
        context.mutate_input(3, update);
    }
    return {update};
}

}  // namespace ov::frontend::pytorch::op
