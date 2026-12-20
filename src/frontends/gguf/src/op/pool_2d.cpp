// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstdint>
#include <memory>
#include <vector>

#include "node_context.hpp"
#include "op_table.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/shape_of.hpp"
#include "utils.hpp"

namespace ov::frontend::gguf::op {

OutputVector translate_pool_2d(const NodeContext& context) {
    num_inputs_check(context, 1, 1);

    const auto params = context.get_attribute<std::vector<int32_t>>("pool_params");
    FRONT_END_OP_CONVERSION_CHECK(params.size() == 6, "POOL_2D requires 6 params");
    FRONT_END_OP_CONVERSION_CHECK(params[0] > 0 && params[1] > 0, "POOL_2D kernel dimensions must be positive");
    FRONT_END_OP_CONVERSION_CHECK(params[2] > 0 && params[3] > 0, "POOL_2D strides must be positive");
    FRONT_END_OP_CONVERSION_CHECK(params[4] >= 0 && params[5] >= 0, "POOL_2D padding must be nonnegative");

    const auto kernel_width = static_cast<size_t>(params[0]);
    const auto kernel_height = static_cast<size_t>(params[1]);
    const auto stride_x = static_cast<size_t>(params[2]);
    const auto stride_y = static_cast<size_t>(params[3]);
    const auto padding_x = static_cast<size_t>(params[4]);
    const auto padding_y = static_cast<size_t>(params[5]);

    const ov::Shape kernel{kernel_height, kernel_width};
    const ov::Strides strides{stride_y, stride_x};
    const ov::Shape pads_begin{padding_y, padding_x};
    const ov::Shape pads_end = pads_begin;

    auto input = context.get_input(0);
    if (input.get_element_type() != ov::element::f32) {
        input = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
    }

    ov::Output<Node> result;
    switch (context.get_op_case()) {
    case 1:
        result = std::make_shared<ov::op::v1::MaxPool>(input, strides, pads_begin, pads_end, kernel);
        break;
    case 2:
        result = std::make_shared<ov::op::v1::AvgPool>(input, strides, pads_begin, pads_end, kernel, false);
        break;
    default:
        FRONT_END_OP_CONVERSION_CHECK(false, "Unsupported POOL_2D mode");
    }

    return rename_outputs_with_suffix({std::move(result)}, context.get_name());
}

// GGML_OP_POOL_1D: "pool_params" = {k0, s0, p0} over the innermost axis; op_case 1 = max, 2 = avg.
// The ggml average divides by the count of cells inside the input, so padding is excluded,
// and a window without input cells yields zero.
OutputVector translate_pool_1d(const NodeContext& context) {
    num_inputs_check(context, 1, 1);

    const auto params = context.get_attribute<std::vector<int32_t>>("pool_params");
    FRONT_END_OP_CONVERSION_CHECK(params.size() == 3 && params[0] > 0 && params[1] > 0 && params[2] >= 0,
                                  "POOL_1D requires a positive kernel and stride and nonnegative padding");
    const ov::Shape kernel{1, static_cast<size_t>(params[0])};
    const ov::Strides strides{1, static_cast<size_t>(params[1])};
    const ov::Shape pads{0, static_cast<size_t>(params[2])};

    auto input = context.get_input(0);
    if (input.get_element_type() != ov::element::f32) {
        input = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
    }

    ov::Output<Node> result;
    switch (context.get_op_case()) {
    case 1:
        result = std::make_shared<ov::op::v1::MaxPool>(input, strides, pads, pads, kernel);
        break;
    case 2:
        if (params[2] < params[0]) {
            result = std::make_shared<ov::op::v1::AvgPool>(input, strides, pads, pads, kernel, true);
        } else {
            // AvgPool needs kernel > pad; windows lying entirely in the padding average to zero.
            FRONT_END_OP_CONVERSION_CHECK(input.get_partial_shape().rank().compatible(4),
                                          "POOL_1D average with padding >= kernel requires a rank-4 input");
            const auto zero_pads = ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 0, 0, params[2]});
            const auto pad = [&](const ov::Output<Node>& value) {
                return std::make_shared<ov::op::v1::Pad>(value,
                                                         zero_pads,
                                                         zero_pads,
                                                         ov::op::v0::Constant::create(ov::element::f32, {}, {0.0f}),
                                                         ov::op::PadMode::CONSTANT);
            };
            const auto mean = [&](const ov::Output<Node>& value) {
                return std::make_shared<ov::op::v1::AvgPool>(pad(value),
                                                             strides,
                                                             ov::Shape{0, 0},
                                                             ov::Shape{0, 0},
                                                             kernel,
                                                             false);
            };
            auto ones =
                std::make_shared<ov::op::v3::Broadcast>(ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f}),
                                                        std::make_shared<ov::op::v3::ShapeOf>(input));
            auto in_bounds = std::make_shared<ov::op::v1::Maximum>(
                mean(ones),
                ov::op::v0::Constant::create(ov::element::f32, {}, {1.0f / static_cast<float>(params[0])}));
            result = std::make_shared<ov::op::v1::Divide>(mean(input), in_bounds);
        }
        break;
    default:
        FRONT_END_OP_CONVERSION_CHECK(false, "Unsupported POOL_1D mode");
    }

    return rename_outputs_with_suffix({std::move(result)}, context.get_name());
}

}  // namespace ov::frontend::gguf::op
