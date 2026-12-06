// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/split.hpp"

#include "openvino/frontend/exception.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/variadic_split.hpp"

namespace ov::op::util {
OutputVector make_split(const Output<ov::Node>& value, const std::vector<int64_t>& split_lengths, int64_t axis) {
    const auto axis_node = ov::op::v0::Constant::create(ov::element::i64, Shape{}, {axis});
    const auto split_lengths_node =
        ov::op::v0::Constant::create(ov::element::i64, Shape{split_lengths.size()}, split_lengths);
    const auto variadic_split = std::make_shared<ov::op::v1::VariadicSplit>(value, axis_node, split_lengths_node);

    return variadic_split->outputs();
}

OutputVector make_split(const Output<ov::Node>& value, int64_t num_splits, int64_t axis) {
    const auto& value_shape = value.get_partial_shape();
    const auto axis_node = ov::op::v0::Constant::create(ov::element::i64, Shape{}, {axis});

    if (value_shape.rank().is_static()) {
        const auto rank = value_shape.rank().get_length();
        // ONNX allows a negative axis, counted from the last dimension.
        const auto norm_axis = axis < 0 ? axis + rank : axis;
        if (norm_axis >= 0 && norm_axis < rank && value_shape[norm_axis].is_static()) {
            const auto axis_len = value_shape[norm_axis].get_length();
            if (axis_len % num_splits == 0) {
                return std::make_shared<ov::op::v1::Split>(value, axis_node, num_splits)->outputs();
            }
            // In ONNX definition, if the tensor is not evenly splittable the last chunk will be smaller.
            const auto chunk_len = (axis_len + num_splits - 1) / num_splits;  // Round up division
            const auto last_chunk_len = axis_len - chunk_len * (num_splits - 1);
            if (last_chunk_len <= 0) {
                FRONT_END_THROW("The split number is invalid");
            }
            std::vector<int64_t> split_lengths(num_splits, chunk_len);
            split_lengths.back() = last_chunk_len;
            return make_split(value, split_lengths, norm_axis);
        }
    }

    // The length along the axis is unknown at conversion time, so compute the chunk lengths in the graph:
    // ceil(len / num_splits) for every chunk except the last one, which gets the remainder.
    const auto shape = std::make_shared<ov::op::v3::ShapeOf>(value, ov::element::i64);
    const auto axis_len =
        std::make_shared<ov::op::v8::Gather>(shape,
                                             ov::op::v0::Constant::create(ov::element::i64, Shape{1}, {axis}),
                                             ov::op::v0::Constant::create(ov::element::i64, Shape{}, {0}));
    const auto num_splits_node = ov::op::v0::Constant::create(ov::element::i64, Shape{1}, {num_splits});
    const auto num_splits_minus_one = ov::op::v0::Constant::create(ov::element::i64, Shape{1}, {num_splits - 1});
    const auto chunk_len =
        std::make_shared<ov::op::v1::Divide>(std::make_shared<ov::op::v1::Add>(axis_len, num_splits_minus_one),
                                             num_splits_node);
    const auto last_chunk_len =
        std::make_shared<ov::op::v1::Subtract>(axis_len,
                                               std::make_shared<ov::op::v1::Multiply>(chunk_len, num_splits_minus_one));

    OutputVector lengths(static_cast<size_t>(num_splits - 1), chunk_len->output(0));
    lengths.push_back(last_chunk_len->output(0));
    const auto split_lengths = std::make_shared<ov::op::v0::Concat>(lengths, 0);

    return std::make_shared<ov::op::v1::VariadicSplit>(value, axis_node, split_lengths)->outputs();
}
}  // namespace ov::op::util
