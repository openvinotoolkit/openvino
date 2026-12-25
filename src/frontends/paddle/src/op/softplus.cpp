// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "default_opset.hpp"
#include "openvino/frontend/paddle/node_context.hpp"
#include "transformations/rt_info/nonconvertible_divide.hpp"

namespace ov::frontend::paddle::op {
NamedOutputs softplus(const NodeContext& node) {
    auto data = node.get_input("X");
    auto beta = node.get_attribute<float>("beta");
    auto threshold = node.get_attribute<float>("threshold");
    float supported_beta = 1.0;
    float supported_threshold = 20.0;
    const float EPSINON = 1e-6f;

    // Fast path: the only (beta, threshold) pair OpenVINO SoftPlus can express directly.
    if (std::fabs(beta - supported_beta) <= EPSINON && std::fabs(threshold - supported_threshold) <= EPSINON) {
        return node.default_single_output_mapping({std::make_shared<default_opset::SoftPlus>(data)}, {"Out"});
    }

    // General form (Paddle):
    //   softplus(x) = x                          if beta*x >  threshold
    //                (1/beta)*log(1+exp(beta*x)) otherwise
    const auto et = data.get_element_type();
    PADDLE_OP_CHECK(node, et.is_dynamic() || et.is_real(), "softplus: X must have a floating-point data type");

    // Paddle promotes low-precision inputs to f32 before evaluating the (beta, threshold)
    // branch. Narrowing the attributes to f16/bf16 can round them across the saturation
    // boundary and select the wrong branch, so keep the attributes and intermediates in
    // f32 for such inputs and convert the result back to the original type.
    const bool promote_to_f32 = et.is_static() && (et == ov::element::f16 || et == ov::element::bf16);
    ov::Output<ov::Node> compute_data = data;
    if (promote_to_f32) {
        compute_data = std::make_shared<default_opset::Convert>(data, ov::element::f32);
    }

    // The element type of X may not be resolved yet, so build the scalars in f32 and convert them to X.
    const auto f32_scalar = [](float value) {
        return default_opset::Constant::create(ov::element::f32, ov::Shape{}, {value});
    };
    const auto make_scalar = [&](float value) -> ov::Output<ov::Node> {
        const auto scalar = f32_scalar(value);
        if (promote_to_f32 || et == ov::element::f32) {
            return scalar;
        }
        return std::make_shared<default_opset::ConvertLike>(scalar, data);
    };
    const auto beta_c = make_scalar(beta);
    const auto threshold_c = make_scalar(threshold);

    auto scaled = std::make_shared<default_opset::Multiply>(compute_data, beta_c);
    // Clamp the exp() argument at `threshold` for numerical stability; the saturated
    // elements are replaced by `x` below and never consume this value.
    auto clamped = std::make_shared<default_opset::Minimum>(scaled, threshold_c);
    auto sp = std::make_shared<default_opset::SoftPlus>(clamped);
    auto out = std::make_shared<default_opset::Divide>(sp, beta_c);
    // Keep the division from being rewritten into a reciprocal multiplication,
    // which can overflow when 1 / beta is not representable.
    disable_divide_conversion(out);
    auto saturated = std::make_shared<default_opset::Greater>(scaled, threshold_c);
    std::shared_ptr<ov::Node> result = std::make_shared<default_opset::Select>(saturated, compute_data, out);
    if (promote_to_f32) {
        result = std::make_shared<default_opset::Convert>(result, et);
    }
    return node.default_single_output_mapping({result}, {"Out"});
}
}  // namespace ov::frontend::paddle::op
