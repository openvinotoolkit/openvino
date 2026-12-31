// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Disabled in CMakeList
// Update to higher opset required

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"

using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx {
// Link with an existing translator
namespace opset_13::detail {
extern ov::OutputVector dequantize_linear(const ov::Output<ov::Node>& x,
                                          const ov::Output<ov::Node>& scale,
                                          const std::shared_ptr<ov::Node>& zero_point,
                                          int64_t axis,
                                          const Node& node,
                                          const ov::element::Type& precision = ov::element::dynamic);
}  // namespace opset_13::detail
namespace opset_1::detail {
ov::OutputVector conv(const ov::frontend::onnx::Node& node,
                      ov::Output<ov::Node> data,
                      ov::Output<ov::Node> filters,
                      ov::Output<ov::Node> bias);
}  // namespace opset_1::detail
namespace detail {
extern ov::OutputVector matmul(const ov::Output<ov::Node>& a, const ov::Output<ov::Node>& b);
extern std::shared_ptr<ov::Node> make_fake_quantize(const ov::Output<ov::Node>& y_scale,
                                                    const ov::Output<ov::Node>& y_zero_point,
                                                    const ov::Output<ov::Node>& data);
}  // namespace detail

namespace opset_1 {
namespace {
ov::Output<ov::Node> normalize_weight_param(const ov::Output<ov::Node>& param, const ov::Output<ov::Node>& weights) {
    const auto& shape = param.get_partial_shape();
    if (shape.rank() == 1) {
        if (shape[0] == 1) {
            const auto target = std::make_shared<v0::Constant>(ov::element::i64, ov::Shape{0});
            return std::make_shared<v1::Reshape>(param, target, false)->output(0);
        }
        if (shape[0].is_dynamic()) {
            // A runtime singleton vector broadcasts to all output channels.
            // A per-channel vector must already match the output-channel count.
            const auto weight_shape = std::make_shared<v3::ShapeOf>(weights);
            const auto index = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
            const auto axis = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
            const auto channels = std::make_shared<v8::Gather>(weight_shape, index, axis);
            return std::make_shared<v3::Broadcast>(param, channels)->output(0);
        }
    }
    return param;
}
}  // namespace

ov::OutputVector qlinear_conv(const ov::frontend::onnx::Node& node) {
    const ov::OutputVector& inputs = node.get_ov_inputs();

    auto x = inputs.at(0);
    auto x_scale = inputs.at(1);
    auto x_zero_point = inputs.at(2);
    auto w = inputs.at(3);
    auto w_scale = inputs.at(4);
    auto w_zero_point = inputs.at(5);
    auto y_scale = inputs.at(6);
    auto y_zero_point = inputs.at(7);
    ov::Output<ov::Node> B = inputs.size() > 8 ? inputs.at(8) : std::make_shared<NullNode>()->output(0);

    x = ai_onnx::opset_13::detail::dequantize_linear(x,
                                                     x_scale,
                                                     std::make_shared<v0::Convert>(x_zero_point, ov::element::f32),
                                                     1,
                                                     node)[0];
    // QLinearConv weight parameters are indexed by output channel (axis 0).
    // Preserve singleton broadcasting, including vectors whose length is known only at runtime.
    const auto w_scale_for_dq = normalize_weight_param(w_scale, w);
    const auto w_zero_point_for_dq =
        std::make_shared<v0::Convert>(normalize_weight_param(w_zero_point, w), ov::element::f32);
    w = ai_onnx::opset_13::detail::dequantize_linear(w, w_scale_for_dq, w_zero_point_for_dq, 0, node)[0];

    if (!ov::op::util::is_null(B)) {
        B = std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(B, x_scale.get_element_type()),
                                           std::make_shared<v1::Multiply>(x_scale, w_scale))
                ->output(0);
    }

    auto result = detail::conv(node, x, w, B)[0];

    result = ai_onnx::detail::make_fake_quantize(y_scale, y_zero_point, result);

    return {result};
}

ONNX_OP("QLinearConv", OPSET_SINCE(1), ai_onnx::opset_1::qlinear_conv);
}  // namespace opset_1
}  // namespace ov::frontend::onnx::ai_onnx
