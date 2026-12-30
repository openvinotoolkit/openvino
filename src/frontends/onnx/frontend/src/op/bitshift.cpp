// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/op/bitwise_left_shift.hpp"
#include "openvino/op/bitwise_right_shift.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/select.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx::opset_1 {
ov::OutputVector bitshift(const ov::frontend::onnx::Node& node) {
    const ov::Output<ov::Node> input_x = node.get_ov_inputs().at(0);
    const ov::Output<ov::Node> input_y = node.get_ov_inputs().at(1);

    std::string direction = node.get_attribute_value<std::string>("direction", "");

    CHECK_VALID_NODE(node, !direction.empty(), "Required attribute 'direction' is not specified.");

    CHECK_VALID_NODE(node,
                     direction == "LEFT" || direction == "RIGHT",
                     "Only values 'LEFT' and 'RIGHT' are supported for 'direction' "
                     "attribute. Given: ",
                     direction);

    const auto& et = input_x.get_element_type();
    CHECK_VALID_NODE(node,
                     et.is_static() && et.is_integral_number(),
                     "BitShift supports only integer inputs. Given: ",
                     et);

    // A shift amount that is negative or >= the bit width is out of range: the native shift ops leave it
    // implementation-defined, while ONNX requires the sign fill alone (-1 for RIGHT on negative X, else 0).
    // Compare in i64: comparisons lack reference kernels for narrow integer types. A u64 value >= 2^63
    // either wraps negative or saturates, and is classified as out of range in both cases.
    const auto zero = v0::Constant::create(et, {}, {0});
    const auto zero_i64 = v0::Constant::create(ov::element::i64, {}, {0});
    const auto bit_width = v0::Constant::create(ov::element::i64, {}, {et.bitwidth()});
    const auto y_i64 = std::make_shared<v0::Convert>(input_y, ov::element::i64);
    const auto out_of_range = std::make_shared<v1::LogicalOr>(std::make_shared<v1::Less>(y_i64, zero_i64),
                                                              std::make_shared<v1::GreaterEqual>(y_i64, bit_width));
    const auto safe_y = std::make_shared<v1::Select>(out_of_range, zero, input_y);

    // Use the native bitwise shift operations so that results wrap around on overflow
    // exactly like the ONNX BitShift specification requires. The previous decomposition into
    // Power + Multiply/Divide saturated overflowed values on some plugins (e.g. u8 on CPU).
    ov::Output<ov::Node> shifted;
    ov::Output<ov::Node> fill = zero;
    if (direction == "RIGHT") {
        shifted = std::make_shared<v15::BitwiseRightShift>(input_x, safe_y);
        if (et.is_signed()) {
            const auto minus_one = v0::Constant::create(et, {}, {-1});
            const auto x_negative =
                std::make_shared<v1::Less>(std::make_shared<v0::Convert>(input_x, ov::element::i64), zero_i64);
            fill = std::make_shared<v1::Select>(x_negative, minus_one, zero);
        }
    } else {
        shifted = std::make_shared<v15::BitwiseLeftShift>(input_x, safe_y);
    }
    return {std::make_shared<v1::Select>(out_of_range, fill, shifted)};
}

ONNX_OP("BitShift", OPSET_SINCE(1), ai_onnx::opset_1::bitshift);
}  // namespace ov::frontend::onnx::ai_onnx::opset_1
