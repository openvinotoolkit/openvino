// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/split.hpp"

#include <vector>

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/variadic_split.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx {
namespace opset_1 {
ov::OutputVector split(const ov::frontend::onnx::Node& node) {
    const auto input = node.get_ov_inputs().at(0);
    const auto axis = node.get_attribute_value<int64_t>("axis", 0);

    if (node.has_attribute("split")) {
        const auto splits = node.get_attribute_value<std::vector<int64_t>>("split");
        return ov::op::util::make_split(input, splits, axis);
    } else {
        const auto outputs_number = node.get_output_names().size();
        return ov::op::util::make_split(input, outputs_number, axis);
    }
}

ONNX_OP("Split", OPSET_RANGE(1, 12), ai_onnx::opset_1::split);
}  // namespace opset_1

namespace opset_13 {
ov::OutputVector split(const ov::frontend::onnx::Node& node) {
    const auto inputs = node.get_ov_inputs();
    const auto axis = node.get_attribute_value<int64_t>("axis", 0);

    if (inputs.size() < 2 || ov::op::util::is_null(inputs.at(1))) {
        const auto outputs_number = node.get_output_names().size();
        return ov::op::util::make_split(inputs.at(0), outputs_number, axis);
    } else {
        const auto axis_node = v0::Constant::create(ov::element::Type_t::i64, ov::Shape{}, {axis});
        return {std::make_shared<v1::VariadicSplit>(inputs.at(0), axis_node, inputs.at(1))->outputs()};
    }
}

ONNX_OP("Split", OPSET_RANGE(13, 18), ai_onnx::opset_13::split);
}  // namespace opset_13

namespace opset_18 {
namespace {
// The length along the axis is only known at inference, so compute the chunk lengths in the graph:
// ceil(len / num_outputs) for every chunk except the last one, which gets the remainder.
ov::OutputVector split_dynamic_length(const ov::Output<ov::Node>& value, int64_t num_outputs, int64_t axis) {
    const auto axis_node = v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
    const auto shape = std::make_shared<v3::ShapeOf>(value, ov::element::i64);
    const auto axis_len = std::make_shared<v8::Gather>(shape,
                                                       v0::Constant::create(ov::element::i64, ov::Shape{1}, {axis}),
                                                       v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    const auto num_outputs_node = v0::Constant::create(ov::element::i64, ov::Shape{1}, {num_outputs});
    const auto num_outputs_minus_one = v0::Constant::create(ov::element::i64, ov::Shape{1}, {num_outputs - 1});
    const auto chunk_len =
        std::make_shared<v1::Divide>(std::make_shared<v1::Add>(axis_len, num_outputs_minus_one), num_outputs_node);
    const auto last_chunk_len =
        std::make_shared<v1::Subtract>(axis_len, std::make_shared<v1::Multiply>(chunk_len, num_outputs_minus_one));

    ov::OutputVector lengths(static_cast<size_t>(num_outputs - 1), chunk_len->output(0));
    lengths.push_back(last_chunk_len->output(0));
    const auto split_lengths = std::make_shared<v0::Concat>(lengths, 0);

    return std::make_shared<v1::VariadicSplit>(value, axis_node, split_lengths)->outputs();
}
}  // namespace

ov::OutputVector split(const ov::frontend::onnx::Node& node) {
    if (node.has_attribute("num_outputs")) {
        const auto inputs = node.get_ov_inputs();
        const auto outputs_number = node.get_attribute_value<int64_t>("num_outputs", 0);
        CHECK_VALID_NODE(node, outputs_number > 0, "'num_outputs' must be greater than zero, got: ", outputs_number);
        const auto axis = node.get_attribute_value<int64_t>("axis", 0);
        const auto& value = inputs.at(0);
        const auto& value_shape = value.get_partial_shape();
        if (value_shape.rank().is_static()) {
            const auto rank = value_shape.rank().get_length();
            const auto norm_axis = axis < 0 ? axis + rank : axis;
            if (norm_axis >= 0 && norm_axis < rank && value_shape[norm_axis].is_static()) {
                const auto axis_len = value_shape[norm_axis].get_length();
                if (axis_len % outputs_number) {
                    const auto chunk_len = (axis_len + outputs_number - 1) / outputs_number;
                    const auto last_chunk_len = axis_len - chunk_len * (outputs_number - 1);
                    CHECK_VALID_NODE(node, last_chunk_len > 0, "The split number is invalid");
                    std::vector<int64_t> split_lengths(static_cast<size_t>(outputs_number), chunk_len);
                    split_lengths.back() = last_chunk_len;
                    return ov::op::util::make_split(value, split_lengths, norm_axis);
                }
                return ov::op::util::make_split(value, outputs_number, axis);
            }
        }
        // If the input is not evenly splittable, the last chunk is smaller. When the length along the axis is only
        // known at inference, the chunk lengths have to be computed in the graph.
        return split_dynamic_length(value, outputs_number, axis);
    }
    return ai_onnx::opset_13::split(node);
}

ONNX_OP("Split", OPSET_SINCE(18), ai_onnx::opset_18::split);
}  // namespace opset_18
}  // namespace ov::frontend::onnx::ai_onnx
