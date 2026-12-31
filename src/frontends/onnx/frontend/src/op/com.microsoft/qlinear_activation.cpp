// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/decompositions/low_precision_dequantize.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/util/op_types.hpp"
#include "utils/common.hpp"
#include "utils/reshape.hpp"

using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx::detail {
// Link with an existing translator
extern std::shared_ptr<ov::Node> make_fake_quantize(const ov::Output<ov::Node>& y_scale,
                                                    const ov::Output<ov::Node>& y_zero_point,
                                                    const ov::Output<ov::Node>& data);
extern std::shared_ptr<ov::Node> make_requantize(const ov::Output<ov::Node>& y_scale,
                                                 const ov::Output<ov::Node>& y_zero_point,
                                                 const ov::Output<ov::Node>& data);
}  // namespace ov::frontend::onnx::ai_onnx::detail

namespace ov::frontend::onnx::com_microsoft::opset_1 {

template <typename ActivationType>
ov::OutputVector qlinear_activation(
    const ov::frontend::onnx::Node& node,
    const ActivationType& activation_fn,
    decltype(ai_onnx::detail::make_requantize)* quantize_fn = ai_onnx::detail::make_requantize) {
    common::default_op_checks(node, 5);

    const auto inputs = node.get_ov_inputs();
    auto input_tensor = inputs[0];
    auto input_scale = inputs[1];
    auto input_zero_point =
        ov::op::util::is_null(inputs[2]) ? v0::Constant::create(input_tensor.get_element_type(), {}, {0}) : inputs[2];
    auto output_scale = inputs[3];
    auto output_zero_point =
        (common::is_input_valid(node, 4)) ? inputs[4] : v0::Constant::create(input_tensor.get_element_type(), {}, {0});

    CHECK_VALID_NODE(node,
                     (input_tensor.get_element_type() == element::i8 || input_tensor.get_element_type() == element::u8),
                     "Input tensor must be either int8 or uint8. Got: ",
                     input_tensor.get_element_type());

    auto input_dequantized = ov::decomposition::low_precision_dequantize(input_tensor, input_scale, input_zero_point);

    auto activation_result = activation_fn(input_dequantized.get_node_shared_ptr());

    return {quantize_fn(output_scale, output_zero_point, activation_result)};
}

ov::OutputVector qlinear_sigmoid(const ov::frontend::onnx::Node& node) {
    return qlinear_activation(node, [](const std::shared_ptr<ov::Node>& input_dequantized) {
        return std::make_shared<v0::Sigmoid>(input_dequantized);
    });
}

ov::OutputVector qlinear_leaky_relu(const ov::frontend::onnx::Node& node) {
    return qlinear_activation(node, [&](const std::shared_ptr<ov::Node>& input_dequantized) {
        auto alpha =
            v0::Constant::create(input_dequantized->get_element_type(), {}, {node.get_attribute_value<float>("alpha")});
        return std::make_shared<v1::Maximum>(input_dequantized,
                                             std::make_shared<v1::Multiply>(input_dequantized, alpha));
    });
}

ov::OutputVector qlinear_avg_pool(const ov::frontend::onnx::Node& node) {
    const auto avg_pool_fn = [&](const std::shared_ptr<ov::Node>& input_dequantized) {
        const auto kernel_shape = node.get_attribute_value<std::vector<int64_t>>("kernel_shape");
        auto strides = node.get_attribute_value<std::vector<int64_t>>("strides", std::vector<int64_t>{1});
        auto pads = node.get_attribute_value<std::vector<int64_t>>("pads", std::vector<int64_t>{0});
        const auto ceil_mode = node.get_attribute_value<int64_t>("ceil_mode", 0);
        const auto count_include_pad = node.get_attribute_value<int64_t>("count_include_pad", 0);
        const auto auto_pad = node.get_attribute_value<std::string>("auto_pad", "NOTSET");

        const auto input_rank = input_dequantized->get_output_partial_shape(0).rank();
        CHECK_VALID_NODE(node, input_rank.is_static(), "Input rank must be static for QLinearAveragePool");
        const size_t num_spatial_dims = input_rank.get_length() - 2;

        pads.resize(num_spatial_dims * 2, pads.size() == 1 ? pads[0] : 0);
        strides.resize(num_spatial_dims, strides.size() == 1 ? strides[0] : 1);

        auto avg_pool = std::make_shared<v1::AvgPool>(input_dequantized,
                                                      Strides(strides.begin(), strides.end()),
                                                      Shape(pads.begin(), pads.begin() + num_spatial_dims),
                                                      Shape(pads.begin() + num_spatial_dims, pads.end()),
                                                      Shape(kernel_shape.begin(), kernel_shape.end()),
                                                      count_include_pad == 0,
                                                      ceil_mode != 0 ? RoundingType::CEIL : RoundingType::FLOOR,
                                                      auto_pad == "SAME_UPPER"   ? PadType::SAME_UPPER
                                                      : auto_pad == "SAME_LOWER" ? PadType::SAME_LOWER
                                                                                 : PadType::EXPLICIT);

        return avg_pool;
    };
    // For average pooling ONNX Runtime adds the zero point before rounding
    return qlinear_activation(node, avg_pool_fn, ai_onnx::detail::make_fake_quantize);
}

ov::OutputVector qlinear_reduce_mean(const ov::frontend::onnx::Node& node) {
    return qlinear_activation(node, [&](const std::shared_ptr<ov::Node>& input_dequantized) {
        auto axes = node.get_attribute_value<std::vector<int64_t>>("axes");
        auto keepdims = node.get_attribute_value<int64_t>("keepdims");
        return std::make_shared<v1::ReduceMean>(input_dequantized,
                                                v0::Constant::create(element::i64, {axes.size()}, axes),
                                                keepdims);
    });
}

ov::OutputVector qlinear_softmax(const ov::frontend::onnx::Node& node) {
    return qlinear_activation(node, [&](const std::shared_ptr<ov::Node>& input_dequantized) {
        auto axis = node.get_attribute_value<int64_t>("axis", -1);
        auto opset = node.get_attribute_value<int64_t>("opset");

        auto shape = std::make_shared<v3::ShapeOf>(input_dequantized);

        std::shared_ptr<ov::Node> softmax_result;
        if (opset <= 12) {
            const auto coerced_data = ov::op::util::flatten(input_dequantized, static_cast<int>(axis));
            softmax_result = std::make_shared<v8::Softmax>(coerced_data, 1);
            softmax_result = std::make_shared<v1::Reshape>(softmax_result, shape, false);
        } else {
            softmax_result = std::make_shared<v8::Softmax>(input_dequantized, axis);
        }

        return softmax_result;
    });
}

bool register_multiple_operators(void) {
    ONNX_OP_M("QLinearSigmoid", OPSET_SINCE(1), com_microsoft::opset_1::qlinear_sigmoid, MICROSOFT_DOMAIN);
    ONNX_OP_M("QLinearLeakyRelu", OPSET_SINCE(1), com_microsoft::opset_1::qlinear_leaky_relu, MICROSOFT_DOMAIN);
    ONNX_OP_M("QLinearAveragePool", OPSET_SINCE(1), com_microsoft::opset_1::qlinear_avg_pool, MICROSOFT_DOMAIN);
    ONNX_OP_M("QLinearReduceMean", OPSET_SINCE(1), com_microsoft::opset_1::qlinear_reduce_mean, MICROSOFT_DOMAIN);
    ONNX_OP_M("QLinearSoftmax", OPSET_SINCE(1), com_microsoft::opset_1::qlinear_softmax, MICROSOFT_DOMAIN);

    return true;
}

static bool registered = register_multiple_operators();

}  // namespace ov::frontend::onnx::com_microsoft::opset_1
