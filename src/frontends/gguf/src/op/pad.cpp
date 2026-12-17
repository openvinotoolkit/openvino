// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/pad.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/subtract.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

namespace {
ov::Output<ov::Node> translate_circular_pad(ov::Output<ov::Node> input,
                                            const std::array<int32_t, 8>& pads,
                                            const ov::Shape& input_shape) {
    ov::Output<ov::Node> result = input;
    const std::array<int32_t, 4> pads_begin = {pads[6], pads[4], pads[2], pads[0]};
    const std::array<int32_t, 4> pads_end = {pads[7], pads[5], pads[3], pads[1]};

    for (size_t axis = 0; axis < input_shape.size(); ++axis) {
        const int64_t input_dim = static_cast<int64_t>(input_shape[axis]);
        const int64_t pad_begin = pads_begin[axis];
        const int64_t pad_end = pads_end[axis];
        if (pad_begin == 0 && pad_end == 0) {
            continue;
        }
        FRONT_END_CHECK_IMPLEMENTED(input_dim > 0, "Circular PAD requires static non-zero input dimensions");

        std::vector<int64_t> indices(static_cast<size_t>(input_dim + pad_begin + pad_end));
        for (int64_t index = 0; index < static_cast<int64_t>(indices.size()); ++index) {
            int64_t wrapped = (index - pad_begin) % input_dim;
            if (wrapped < 0) {
                wrapped += input_dim;
            }
            indices[static_cast<size_t>(index)] = wrapped;
        }
        auto gather_indices = ov::op::v0::Constant::create(ov::element::i64, {indices.size()}, indices);
        auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
        result = std::make_shared<ov::op::v8::Gather>(result, gather_indices, gather_axis);
    }
    return result;
}
}  // namespace

// GGML_OP_PAD: constant (zero) pad, or circular pad. The 8 per-edge pad extents and the circular
// flag are exposed by the decoder as typed attributes ("pad_params" / "pad_circular").
OutputVector translate_pad(const NodeContext& context) {
    num_inputs_check(context, 1, 1);

    auto input = context.get_input(0);
    const auto reflect = context.get_attribute<int64_t>("reflect_last_axis", 0);
    if (reflect) {
        FRONT_END_OP_CONVERSION_CHECK(reflect > 0 && input.get_partial_shape().rank().is_static(),
                                      "Reflect padding requires a positive extent and static rank");
        std::vector<int64_t> extents(input.get_partial_shape().size(), 0);
        extents.back() = reflect;
        auto pads = ov::op::v0::Constant::create(ov::element::i64, {extents.size()}, extents);
        auto result = std::make_shared<ov::op::v1::Pad>(input, pads, pads, ov::op::PadMode::REFLECT);
        return rename_outputs_with_suffix({result}, context.get_name());
    }
    const auto multiple = context.get_attribute<int64_t>("pad_tokens_to_multiple", 0);
    if (multiple) {
        FRONT_END_OP_CONVERSION_CHECK(multiple > 0 && input.get_partial_shape().rank() == 4,
                                      "Token padding requires rank four and a positive multiple");
        auto length = get_dimensions(input, {2});
        auto divisor = ov::op::v0::Constant::create(ov::element::i64, {1}, {multiple});
        auto remainder = std::make_shared<ov::op::v1::FloorMod>(length, divisor);
        auto count =
            std::make_shared<ov::op::v1::FloorMod>(std::make_shared<ov::op::v1::Subtract>(divisor, remainder), divisor);
        auto pads = std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{ov::op::v0::Constant::create(ov::element::i64, {2}, {0, 0}),
                             count,
                             ov::op::v0::Constant::create(ov::element::i64, {1}, {0})},
            0);
        auto result =
            std::make_shared<ov::op::v1::Pad>(input,
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 0, 0, 0}),
                                              pads,
                                              ov::op::PadMode::CONSTANT);
        return rename_outputs_with_suffix({result}, context.get_name());
    }
    // Native builders may give OpenVINO-order extents for any rank; the padding value is zero.
    if (context.has_attribute("pads_begin")) {
        const auto begin = context.get_attribute<std::vector<int64_t>>("pads_begin");
        const auto end = context.get_attribute<std::vector<int64_t>>("pads_end");
        FRONT_END_OP_CONVERSION_CHECK(
            begin.size() == end.size() && input.get_partial_shape().rank() == ov::Dimension(begin.size()),
            "PAD extents must match the input rank");
        auto res =
            std::make_shared<ov::op::v12::Pad>(input,
                                               ov::op::v0::Constant::create(ov::element::i64, {begin.size()}, begin),
                                               ov::op::v0::Constant::create(ov::element::i64, {end.size()}, end),
                                               ov::op::PadMode::CONSTANT);
        return rename_outputs_with_suffix({std::move(res)}, context.get_name());
    }
    // "pad_end_to" names a reference tensor and "pad_end_to_axes" = {reference axis, padded axis}: the end of the
    // padded axis grows to the reference extent at run time, e.g. no-cache attention K/V padded to the KQ-mask
    // width, which changes with the token count. Checked first because dynamic shapes compare equal.
    const auto pad_end_to = context.get_attribute<std::string>("pad_end_to", "");
    if (!pad_end_to.empty()) {
        const auto pad_params = context.get_attribute<std::vector<int32_t>>("pad_params");
        FRONT_END_CHECK_IMPLEMENTED(pad_params.size() >= 8, "PAD requires 8 pad extents");
        const auto axes = context.get_attribute<std::vector<int64_t>>("pad_end_to_axes");
        FRONT_END_OP_CONVERSION_CHECK(
            axes.size() == 2 && axes[1] >= 0 && axes[1] < 4 && input.get_partial_shape().rank() == 4,
            "PAD \"pad_end_to_axes\" requires a reference axis and a rank-4 input axis");
        const auto reference = context.get_input(pad_end_to);
        const int64_t reference_axis = axes[0];
        const int64_t axis = axes[1];
        auto dim = [](const ov::Output<ov::Node>& tensor, int64_t index) {
            return std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(tensor),
                                                        ov::op::v0::Constant::create(ov::element::i64, {1}, {index}),
                                                        ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
        };
        const std::vector<int64_t> pads_begin = {pad_params[6], pad_params[4], pad_params[2], pad_params[0]};
        std::vector<int64_t> pads_end = {pad_params[7], pad_params[5], pad_params[3], pad_params[1]};
        ov::OutputVector end_parts;
        for (int64_t i = 0; i < 4; ++i) {
            if (i == axis) {
                auto extent_without_begin =
                    std::make_shared<ov::op::v1::Subtract>(dim(reference, reference_axis), dim(input, axis));
                end_parts.push_back(std::make_shared<ov::op::v1::Subtract>(
                    extent_without_begin,
                    ov::op::v0::Constant::create(ov::element::i64, {1}, {pads_begin[i]})));
            } else {
                end_parts.push_back(ov::op::v0::Constant::create(ov::element::i64, {1}, {pads_end[i]}));
            }
        }
        auto res =
            std::make_shared<ov::op::v1::Pad>(input,
                                              ov::op::v0::Constant::create(ov::element::i64, {4}, pads_begin),
                                              std::make_shared<ov::op::v0::Concat>(end_parts, 0),
                                              ov::op::v0::Constant::create(input.get_element_type(), ov::Shape{}, {0}),
                                              ov::op::PadMode::CONSTANT);
        return rename_outputs_with_suffix({std::move(res)}, context.get_name());
    }
    if (context.get_input_shape(0) == context.get_output_shape()) {
        auto input_shape = std::make_shared<ov::op::v3::ShapeOf>(input);
        auto res = std::make_shared<ov::op::v1::Reshape>(input, input_shape, false);
        return rename_outputs_with_suffix({std::move(res)}, context.get_name());
    }

    auto pad_params = context.get_attribute<std::vector<int32_t>>("pad_params");
    FRONT_END_CHECK_IMPLEMENTED(pad_params.size() >= 8, "PAD requires 8 pad extents");
    const std::array<int32_t, 8> pads = {pad_params[0],
                                         pad_params[1],
                                         pad_params[2],
                                         pad_params[3],
                                         pad_params[4],
                                         pad_params[5],
                                         pad_params[6],
                                         pad_params[7]};
    const bool circular = context.get_attribute<bool>("pad_circular", false);

    if (circular) {
        auto res = translate_circular_pad(input, pads, context.get_input_shape(0).to_shape());
        return rename_outputs_with_suffix({std::move(res)}, context.get_name());
    }

    const std::vector<int64_t> pads_begin = {pads[6], pads[4], pads[2], pads[0]};
    const std::vector<int64_t> pads_end = {pads[7], pads[5], pads[3], pads[1]};
    auto pads_begin_node = ov::op::v0::Constant::create(ov::element::i64, {pads_begin.size()}, pads_begin);
    auto pads_end_node = ov::op::v0::Constant::create(ov::element::i64, {pads_end.size()}, pads_end);
    auto pad_value = ov::op::v0::Constant::create(input.get_element_type(), ov::Shape{}, {0});
    auto res =
        std::make_shared<ov::op::v1::Pad>(input, pads_begin_node, pads_end_node, pad_value, ov::op::PadMode::CONSTANT);

    return rename_outputs_with_suffix({std::move(res)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
