// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/frontend/pytorch/node_context.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/embeddingbag_offsets.hpp"
#include "openvino/op/embeddingbag_packed.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/not_equal.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "utils.hpp"

namespace ov::frontend::pytorch::op {

namespace {

OutputVector translate_embedding_bag_common(const NodeContext& context, bool has_padding_idx) {
    num_inputs_check(context, 3, 9);
    // aten::embedding_bag(weight, input, offsets=None, scale_grad_by_freq=False, mode_enum=1, sparse=False,
    // per_sample_weights=None, include_last_offset=False, padding_idx=None)
    // we have only EmbeddingBag case support, check it before translation

    int64_t mode = 0;
    if (!context.input_is_none(4)) {
        mode = context.const_input<int64_t>(4);
    }
    PYTORCH_OP_CONVERSION_CHECK(mode == 0 || mode == 1,
                                "Only sum and mean mode supported for aten::embedding_bag translation");
    auto weight = context.get_input(0);
    auto indices = context.get_input(1);
    indices = context.mark_node(std::make_shared<ov::op::v0::Convert>(indices, element::i32));
    auto zero = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{}, {0}));
    Output<Node> result;

    // padding_idx is relevant to inference as well: padded entries must not
    // contribute to either the reduction or the mean denominator.
    if (!has_padding_idx) {
        // Preserve the original translation when no padding index is supplied.
        if (context.input_is_none(2)) {
            using Reduction = ov::op::v15::EmbeddingBagPacked::Reduction;
            Reduction reduction = Reduction(mode);

            if (context.input_is_none(6)) {
                result =
                    context.mark_node(std::make_shared<ov::op::v15::EmbeddingBagPacked>(weight, indices, reduction));
            } else {
                auto per_sample_weight = context.get_input(6);
                per_sample_weight =
                    context.mark_node(std::make_shared<ov::op::v1::ConvertLike>(per_sample_weight, weight));
                result = context.mark_node(
                    std::make_shared<ov::op::v15::EmbeddingBagPacked>(weight, indices, per_sample_weight, reduction));
            }
        } else {
            using Reduction = ov::op::v15::EmbeddingBagOffsets::Reduction;
            Reduction reduction = Reduction(mode);
            auto offsets = context.get_input(2);
            offsets = context.mark_node(std::make_shared<ov::op::v0::Convert>(offsets, element::i32));

            bool include_last_offset = false;
            if (!context.input_is_none(7))
                include_last_offset = context.const_input<bool>(7);
            PYTORCH_OP_CONVERSION_CHECK(!include_last_offset, "Inclusion last offset is not supported");

            if (context.input_is_none(6)) {
                result = context.mark_node(
                    std::make_shared<ov::op::v15::EmbeddingBagOffsets>(weight, indices, offsets, reduction));
            } else {
                auto per_sample_weight = context.get_input(6);
                per_sample_weight =
                    context.mark_node(std::make_shared<ov::op::v1::ConvertLike>(per_sample_weight, weight));
                auto neg_one = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{}, {-1}));
                result = context.mark_node(std::make_shared<ov::op::v15::EmbeddingBagOffsets>(weight,
                                                                                              indices,
                                                                                              offsets,
                                                                                              neg_one,
                                                                                              per_sample_weight,
                                                                                              reduction));
            }
        }
    } else {
        const int64_t padding_idx_value = context.const_input<int64_t>(8);

        // Validate padding_idx when the embedding table row count is known.
        const auto weight_partial_shape = weight.get_partial_shape();
        if (weight_partial_shape.rank().is_static() && weight_partial_shape.rank().get_length() > 0) {
            const auto& num_embeddings_dim = weight_partial_shape[0];
            if (num_embeddings_dim.is_static()) {
                const auto num_embeddings = num_embeddings_dim.get_length();
                PYTORCH_OP_CONVERSION_CHECK(padding_idx_value >= -num_embeddings && padding_idx_value < num_embeddings,
                                            "padding_idx must be within the number of embeddings");
            }
        }

        // Normalize negative padding indices relative to the number of rows.
        auto weight_shape = context.mark_node(std::make_shared<ov::op::v3::ShapeOf>(weight, element::i32));
        auto zero_index = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{}, {0}));
        auto num_embeddings =
            context.mark_node(std::make_shared<ov::op::v8::Gather>(weight_shape, zero_index, zero_index));

        auto padding_idx = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{}, {padding_idx_value}));
        auto is_negative = context.mark_node(std::make_shared<ov::op::v1::Less>(padding_idx, zero));
        auto shifted_padding_idx = context.mark_node(std::make_shared<ov::op::v1::Add>(padding_idx, num_embeddings));
        auto normalized_padding_idx =
            context.mark_node(std::make_shared<ov::op::v1::Select>(is_negative, shifted_padding_idx, padding_idx));

        auto valid_mask = context.mark_node(std::make_shared<ov::op::v1::NotEqual>(indices, normalized_padding_idx));
        auto valid_mask_i32 = context.mark_node(std::make_shared<ov::op::v0::Convert>(valid_mask, element::i32));
        auto valid_mask_weight_type = context.mark_node(std::make_shared<ov::op::v1::ConvertLike>(valid_mask, weight));

        // Combine the padding mask with optional per-sample weights.
        Output<Node> masked_weights = valid_mask_weight_type;
        if (!context.input_is_none(6)) {
            auto per_sample_weight = context.get_input(6);
            per_sample_weight = context.mark_node(std::make_shared<ov::op::v1::ConvertLike>(per_sample_weight, weight));
            masked_weights =
                context.mark_node(std::make_shared<ov::op::v1::Multiply>(per_sample_weight, valid_mask_weight_type));
        }

        using PackedReduction = ov::op::v15::EmbeddingBagPacked::Reduction;
        using OffsetsReduction = ov::op::v15::EmbeddingBagOffsets::Reduction;

        Output<Node> valid_count;
        if (context.input_is_none(2)) {
            // Packed input: count valid indices along the bag dimension.
            auto axes = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{1}, {1}));
            valid_count = context.mark_node(std::make_shared<ov::op::v1::ReduceSum>(valid_mask_i32, axes, true));

            auto sum = context.mark_node(std::make_shared<ov::op::v15::EmbeddingBagPacked>(weight,
                                                                                           indices,
                                                                                           masked_weights,
                                                                                           PackedReduction::SUM));

            if (mode == 0) {
                result = sum;
            } else {
                auto one = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{}, {1}));
                auto denominator = context.mark_node(std::make_shared<ov::op::v1::Maximum>(valid_count, one));
                denominator = context.mark_node(std::make_shared<ov::op::v1::ConvertLike>(denominator, sum));
                result = context.mark_node(std::make_shared<ov::op::v1::Divide>(sum, denominator));
            }
        } else {
            // Offsets input: preserve the existing include_last_offset restriction.
            auto offsets = context.get_input(2);
            offsets = context.mark_node(std::make_shared<ov::op::v0::Convert>(offsets, element::i32));

            bool include_last_offset = false;
            if (!context.input_is_none(7))
                include_last_offset = context.const_input<bool>(7);
            PYTORCH_OP_CONVERSION_CHECK(!include_last_offset, "Inclusion last offset is not supported");

            // Construct an integer [num_embeddings, 1] table of ones. Its
            // embedding-bag sum gives the number of non-padding indices per bag.
            auto unsqueeze_axis = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{1}, {0}));
            auto num_embeddings_vector =
                context.mark_node(std::make_shared<ov::op::v0::Unsqueeze>(num_embeddings, unsqueeze_axis));
            auto one_dimension = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{1}, {1}));
            auto count_shape = context.mark_node(
                std::make_shared<ov::op::v0::Concat>(OutputVector{num_embeddings_vector, one_dimension}, 0));
            auto integer_one = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{}, {1}));
            auto count_table = context.mark_node(std::make_shared<ov::op::v3::Broadcast>(integer_one, count_shape));

            auto neg_one = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{}, {-1}));
            valid_count = context.mark_node(std::make_shared<ov::op::v15::EmbeddingBagOffsets>(count_table,
                                                                                               indices,
                                                                                               offsets,
                                                                                               neg_one,
                                                                                               valid_mask_i32,
                                                                                               OffsetsReduction::SUM));

            auto sum = context.mark_node(std::make_shared<ov::op::v15::EmbeddingBagOffsets>(weight,
                                                                                            indices,
                                                                                            offsets,
                                                                                            neg_one,
                                                                                            masked_weights,
                                                                                            OffsetsReduction::SUM));

            if (mode == 0) {
                result = sum;
            } else {
                auto one = context.mark_node(ov::op::v0::Constant::create(element::i32, Shape{}, {1}));
                auto denominator = context.mark_node(std::make_shared<ov::op::v1::Maximum>(valid_count, one));
                denominator = context.mark_node(std::make_shared<ov::op::v1::ConvertLike>(denominator, sum));
                result = context.mark_node(std::make_shared<ov::op::v1::Divide>(sum, denominator));
            }
        }
    }
    // aten::embedding_bag returns a tuple of 4 elements: output, offset2bag, bag_size, max_indices.
    // The last three outputs are not used in torch.nn.EmbeddingBag or torch.nn.functional.embedding_bag.
    return {result, zero, zero, zero};
}

}  // namespace

OutputVector translate_embedding_bag(const NodeContext& context) {
    // A negative padding_idx counts from the last row, None means that there is no padding.
    return translate_embedding_bag_common(context, !context.input_is_none(8));
}

OutputVector translate_embedding_bag_fx(const NodeContext& context) {
    // aten._embedding_bag has "int padding_idx=-1", where a negative value means that there is no padding.
    // PyTorch has already converted negative indices provided by the user to non-negative ones.
    const bool has_padding_idx = !context.input_is_none(8) && context.const_input<int64_t>(8) >= 0;
    return translate_embedding_bag_common(context, has_padding_idx);
}

}  // namespace ov::frontend::pytorch::op
