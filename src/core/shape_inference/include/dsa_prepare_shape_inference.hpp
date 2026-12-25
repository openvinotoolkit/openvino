// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "dimension_util.hpp"
#include "openvino/op/dsa_prepare.hpp"
#include "utils.hpp"

namespace ov::op::internal {

template <class TShape, class TRShape = result_shape_t<TShape>>
std::vector<TRShape> shape_infer(const DSAPrepare* op,
                                 const std::vector<TShape>& input_shapes,
                                 const ITensorAccessor& ta = make_tensor_accessor()) {
    using TDim = typename TShape::value_type;
    using In = DSAPrepare::InputIdx;

    NODE_VALIDATION_CHECK(op, input_shapes.size() == In::COUNT);

    const auto key_block_size = op->get_key_block_size();
    const auto& raw_shape = input_shapes[In::RAW_INDEX_KEYS];
    const auto& past_blocks_shape = input_shapes[In::PAST_BLOCK_INDEX_KEYS];
    const auto& key_length_shape = input_shapes[In::KEY_LENGTH];
    const auto& past_raw_shape = input_shapes[In::PAST_INCOMPLETE_RAW_KEYS];
    const auto& bias_shape = input_shapes[In::POOL_BIAS];

    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           raw_shape.rank().compatible(3),
                           "DSAPrepare expects raw_index_keys shaped [N, L, 2*Di], got ",
                           raw_shape);
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           past_blocks_shape.rank().compatible(3),
                           "DSAPrepare expects past_block_index_keys shaped [N, Bp, Di], got ",
                           past_blocks_shape);
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           key_length_shape.rank().compatible(1),
                           "DSAPrepare expects key_length shaped [N] or [1], got ",
                           key_length_shape);
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           past_raw_shape.rank().is_dynamic() ||
                               (past_raw_shape.size() == 3 && past_raw_shape[1].compatible(TDim(key_block_size - 1))),
                           "DSAPrepare expects past_incomplete_raw_keys shaped [N, key_block_size-1, 2*Di], got ",
                           past_raw_shape);
    NODE_SHAPE_INFER_CHECK(
        op,
        input_shapes,
        bias_shape.rank().is_dynamic() || (bias_shape.size() == 2 && bias_shape[1].compatible(TDim(key_block_size))),
        "DSAPrepare expects pool_bias shaped [Di, key_block_size], got ",
        bias_shape);

    // The batch, the row width 2*Di and the head size Di are each merged over every input that carries them, and
    // the two widths are reconciled only afterwards: either one may be known from a state or the bias alone.
    TDim batch{}, raw_width{}, head_size{};
    if (raw_shape.rank().is_static()) {
        batch = raw_shape[0];
        raw_width = raw_shape[2];
    }
    if (past_blocks_shape.rank().is_static()) {
        head_size = past_blocks_shape[2];
    }
    const auto merge = [&](TDim& dst, const TShape& shape, size_t axis, const char* what) {
        if (shape.rank().is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   TDim::merge(dst, dst, shape[axis]),
                                   "DSAPrepare: the inputs disagree on ",
                                   what,
                                   ", got ",
                                   shape[axis],
                                   " after ",
                                   dst);
        }
    };
    merge(batch, past_blocks_shape, 0, "the batch");
    merge(batch, past_raw_shape, 0, "the batch");
    merge(raw_width, past_raw_shape, 2, "the [key | gate] row width");
    merge(head_size, bias_shape, 0, "the head size");
    if (raw_width.is_static()) {
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               raw_width.get_length() % 2 == 0,
                               "DSAPrepare expects [key | gate] rows of an even width, got ",
                               raw_width);
        NODE_SHAPE_INFER_CHECK(op,
                               input_shapes,
                               TDim::merge(head_size, head_size, TDim(raw_width.get_length() / 2)),
                               "DSAPrepare expects rows of width 2*Di, got a row width of ",
                               raw_width,
                               " for the head size ",
                               head_size);
    } else {
        NODE_SHAPE_INFER_CHECK(
            op,
            input_shapes,
            TDim::merge(head_size, head_size, raw_width / 2) && TDim::merge(raw_width, raw_width, head_size * TDim(2)),
            "DSAPrepare expects rows of width 2*Di, got a row width of ",
            raw_width,
            " for the head size ",
            head_size);
    }
    NODE_SHAPE_INFER_CHECK(op,
                           input_shapes,
                           key_length_shape.rank().is_dynamic() || key_length_shape[0].compatible(TDim(1)) ||
                               key_length_shape[0].compatible(batch),
                           "DSAPrepare expects key_length of size 1 or the batch, got ",
                           key_length_shape);

    // The number of complete blocks of the longest sequence is known only from the key_length values.
    auto num_blocks = TDim(ov::util::dim::inf_bound);
    if (const auto key_lengths = get_input_const_data_as<TRShape, int64_t>(op, In::KEY_LENGTH, ta)) {
        int64_t longest = 0;
        int64_t cached = 0;
        const bool new_tokens_known = raw_shape.rank().is_static() && raw_shape[1].is_static();
        for (const auto length : *key_lengths) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   length >= 0,
                                   "DSAPrepare expects non-negative key_length values, got ",
                                   length);
            NODE_SHAPE_INFER_CHECK(
                op,
                input_shapes,
                raw_shape.rank().is_dynamic() || length >= static_cast<int64_t>(raw_shape[1].get_min_length()),
                "DSAPrepare expects key_length at least the number of new rows, got ",
                length,
                " for ",
                raw_shape);
            longest = std::max<int64_t>(longest, length / key_block_size);
            if (new_tokens_known) {
                const auto past = length - static_cast<int64_t>(raw_shape[1].get_length());
                cached = std::max<int64_t>(cached, past > 0 ? past / key_block_size : 0);
            }
        }
        num_blocks = TDim(longest);
        if (new_tokens_known && past_blocks_shape.rank().is_static() && past_blocks_shape[1].is_static()) {
            NODE_SHAPE_INFER_CHECK(op,
                                   input_shapes,
                                   static_cast<int64_t>(past_blocks_shape[1].get_length()) >= cached,
                                   "DSAPrepare expects past_block_index_keys to cover the complete blocks of the "
                                   "past tokens, at least ",
                                   cached,
                                   ", got ",
                                   past_blocks_shape[1]);
        }
    }

    return {TRShape{batch, std::move(num_blocks), head_size}, TRShape{batch, TDim(key_block_size - 1), raw_width}};
}
}  // namespace ov::op::internal
