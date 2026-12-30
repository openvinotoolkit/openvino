// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/bucketize.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cum_sum.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/non_zero.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scatter_elements_update.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

using namespace ov::op;

namespace {
Output<Node> generate_indices_from_repeats_tensor(const NodeContext& context, const std::vector<int32_t>& repeats) {
    std::vector<int32_t> result;
    for (size_t i = 0; i < repeats.size(); ++i) {
        for (int32_t j = 0; j < repeats[i]; ++j) {
            result.push_back(static_cast<int32_t>(i));
        }
    }
    return context.mark_node(v0::Constant::create(element::i32, Shape{result.size()}, result));
};
}  // namespace

OutputVector translate_repeat_interleave(const NodeContext& context) {
    // aten::repeat_interleave.self_Tensor(Tensor self, Tensor repeats, int? dim=None, *, SymInt? output_size=None)
    // output_size  - Total output size for the given axis (e.g. sum of repeats), serves as hint and can be ignored
    num_inputs_check(context, 2, 4);
    // constants
    auto const_0 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {0}));
    auto const_1 = context.mark_node(v0::Constant::create(element::i32, Shape{}, {1}));
    auto const_1_list = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {1}));
    auto const_neg_1 = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {-1}));
    auto empty_shape = context.mark_node(v0::Constant::create(element::i32, Shape{0}, {}));

    // inputs
    auto input = context.get_input(0);
    auto repeats = context.get_input(1);
    std::shared_ptr<ov::Node> result;

    auto repeats_ext = context.get_input_from_visible_context(1);
    if (!is_python_scalar_input(context, 1)) {
        // Same requirements as in PyTorch. Unknown rank or type can't be checked here and is accepted
        const auto repeats_rank = repeats_ext.get_partial_shape().rank();
        const auto repeats_type = repeats_ext.get_element_type();
        PYTORCH_OP_CONVERSION_CHECK(repeats_rank.is_dynamic() || repeats_rank.get_length() <= 1,
                                    "repeats must be a scalar or a 1D tensor, got rank ",
                                    repeats_rank);
        PYTORCH_OP_CONVERSION_CHECK(
            repeats_type.is_dynamic() || repeats_type == element::i32 || repeats_type == element::i64,
            "repeats must have int32 or int64 type, got ",
            repeats_type);
    }
    auto repeats_const = ov::as_type_ptr<v0::Constant>(repeats_ext.get_node_shared_ptr());
    if (repeats_const && repeats_const->cast_vector<int32_t>().size() > 1) {
        // repeats is Constant with more than 1 element
        auto repeats = repeats_const->cast_vector<int32_t>();
        if (context.input_is_none(2)) {
            // case (repeats=tensor, dim=None)
            auto flat_shape = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {-1}));
            auto reshape = context.mark_node(std::make_shared<v1::Reshape>(input, flat_shape, false));
            auto all_indices = generate_indices_from_repeats_tensor(context, repeats);
            result = std::make_shared<v8::Gather>(reshape, all_indices, const_0);
        } else {
            // case (repeats=tensor, dim=number)
            auto dimension = context.mark_node(std::make_shared<v1::Reshape>(context.get_input(2), empty_shape, false));
            auto all_indices = generate_indices_from_repeats_tensor(context, repeats);
            result = std::make_shared<v8::Gather>(input, all_indices, dimension);
        }
    } else {
        repeats = context.mark_node(std::make_shared<v0::Convert>(repeats, element::i32));
        repeats = context.mark_node(std::make_shared<v1::Reshape>(repeats, const_neg_1, false));
        if (context.input_is_none(2)) {
            // case (repeats=number, dim=None)
            // Prepare the input and determine the maximum repeat value
            input = context.mark_node(std::make_shared<v1::Reshape>(input, const_neg_1, false));
            auto new_input = context.mark_node(std::make_shared<v0::Unsqueeze>(input, const_1));
            auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(input, element::i32));
            auto repeats_bc = context.mark_node(std::make_shared<v3::Broadcast>(repeats, input_shape));
            auto repeat_max = context.mark_node(std::make_shared<v1::ReduceMax>(repeats_bc, const_0, true));

            // Tile the input based on the maximum repeat value
            auto max_repeat_for_tile =
                context.mark_node(std::make_shared<v0::Concat>(OutputVector{const_1_list, repeat_max}, 0));
            auto tile = context.mark_node(std::make_shared<v0::Tile>(new_input, max_repeat_for_tile));
            auto tile_flat = context.mark_node(std::make_shared<v1::Reshape>(tile, const_neg_1, false));

            // Generate a range and compare to determine valid indices
            auto stop = context.mark_node(std::make_shared<v15::Squeeze>(repeat_max, const_0));
            auto range = context.mark_node(std::make_shared<v4::Range>(const_0, stop, const_1, element::i32));
            auto repeats_1 = context.mark_node(std::make_shared<v0::Unsqueeze>(repeats_bc, const_neg_1));
            auto less = context.mark_node(std::make_shared<v1::Less>(range, repeats_1));
            auto less_flat = context.mark_node(std::make_shared<v1::Reshape>(less, const_neg_1, false));

            // Identify non-zero indices from the comparison result
            auto non_zero = context.mark_node(std::make_shared<v3::NonZero>(less_flat));
            auto indices = context.mark_node(std::make_shared<v15::Squeeze>(non_zero, const_0));
            // Gather the final result using valid indices
            result = std::make_shared<v8::Gather>(tile_flat, indices, const_0);
        } else if (is_python_scalar_input(context, 1) || repeats.get_partial_shape() == PartialShape{1}) {
            // case (repeats=number, dim=number)
            repeats = context.mark_node(std::make_shared<v0::Concat>(OutputVector{repeats, const_1_list}, 0));
            auto shape_perm = context.mark_node(v0::Constant::create(element::i32, Shape{2}, {1, 0}));
            auto dimension = context.mark_node(std::make_shared<v1::Reshape>(context.get_input(2), empty_shape, false));
            auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(input, element::i32));
            auto input_dim_size = context.mark_node(std::make_shared<v8::Gather>(input_shape, dimension, const_0));
            auto range = context.mark_node(std::make_shared<v4::Range>(const_0, input_dim_size, const_1, element::i32));
            auto range_unsqeezed = context.mark_node(std::make_shared<v0::Unsqueeze>(range, const_0));
            auto tile = context.mark_node(std::make_shared<v0::Tile>(range_unsqeezed, repeats));
            auto transpose = context.mark_node(std::make_shared<v1::Transpose>(tile, shape_perm));
            auto flatten = context.mark_node(std::make_shared<v1::Reshape>(transpose, const_neg_1, false));
            result = std::make_shared<v8::Gather>(input, flatten, dimension);
        } else {
            // case (repeats=tensor, dim=number)
            // The number of repeats may be unknown here, a single value is broadcasted to the whole dimension
            auto dimension = context.mark_node(std::make_shared<v1::Reshape>(context.get_input(2), empty_shape, false));
            auto input_shape = context.mark_node(std::make_shared<v3::ShapeOf>(input, element::i32));
            auto input_dim_size = context.mark_node(std::make_shared<v8::Gather>(input_shape, dimension, const_0));
            auto repeats_shape = context.mark_node(std::make_shared<v0::Unsqueeze>(input_dim_size, const_0));
            // Cumulative repeats must not decrease, so negative repeats are treated as 0
            repeats = context.mark_node(std::make_shared<v1::Maximum>(repeats, const_0));
            auto repeats_bc = context.mark_node(std::make_shared<v3::Broadcast>(repeats, repeats_shape));

            // Output position p comes from the first input index whose cumulative repeats are greater than p.
            // Zero repeats give equal boundaries, Bucketize skips them as it searches for the upper bound
            auto cumsum = context.mark_node(std::make_shared<v0::CumSum>(repeats_bc, const_0));
            // Sum repeats with ScatterElementsUpdate: ReduceSum may be calculated in f32, and integer CumSum can't be
            // folded, which leaves the output length unknown for constant repeats
            auto const_0_list = context.mark_node(v0::Constant::create(element::i32, Shape{1}, {0}));
            auto zeros = context.mark_node(std::make_shared<v3::Broadcast>(const_0, repeats_shape));
            auto total = context.mark_node(
                std::make_shared<v12::ScatterElementsUpdate>(const_0_list,
                                                             zeros,
                                                             repeats_bc,
                                                             const_0,
                                                             v12::ScatterElementsUpdate::Reduction::SUM));
            total = context.mark_node(std::make_shared<v15::Squeeze>(total, const_0));
            auto range = context.mark_node(std::make_shared<v4::Range>(const_0, total, const_1, element::i32));
            auto indices = context.mark_node(std::make_shared<v3::Bucketize>(range, cumsum, element::i32, false));
            result = std::make_shared<v8::Gather>(input, indices, dimension);
        }
    }

    return {context.mark_node(result)};
};

}  // namespace ov::frontend::pytorch::op
