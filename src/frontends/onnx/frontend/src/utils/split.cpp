// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/split.hpp"

#include "openvino/frontend/exception.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/split.hpp"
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
    if (value_shape.rank().is_static()) {
        const auto rank = value_shape.rank().get_length();
        // ONNX allows a negative axis, counted from the last dimension.
        const auto norm_axis = axis < 0 ? axis + rank : axis;
        if (norm_axis >= 0 && norm_axis < rank && value_shape[norm_axis].is_static()) {
            const auto axis_len = value_shape[norm_axis].get_length();
            // In ONNX definition, if the tensor is not evenly splittable the last chunk will be smaller.
            if (axis_len % num_splits) {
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
    }
    const auto axis_node = ov::op::v0::Constant::create(ov::element::i64, Shape{}, {axis});
    const auto split = std::make_shared<ov::op::v1::Split>(value, axis_node, num_splits);

    return split->outputs();
}
}  // namespace ov::op::util
