// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/select.hpp"
#include "utils/common.hpp"
#include "utils/norm.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx::opset_1 {
ov::OutputVector lp_norm(const ov::frontend::onnx::Node& node) {
    const ov::Output<ov::Node> data{node.get_ov_inputs().at(0)};
    const auto data_shape = data.get_partial_shape();
    const auto data_rank = data_shape.rank();
    const std::int64_t p_norm{node.get_attribute_value<std::int64_t>("p", 2)};
    const std::int64_t axis{node.get_attribute_value<std::int64_t>("axis", -1)};
    const auto normalize_axis = common::normalize_axis(node.get_description(), axis, data_rank);

    CHECK_VALID_NODE(node,
                     p_norm == 1 || p_norm == 2,
                     "Invalid `p` attribute value: ",
                     p_norm,
                     " Only normalization of 1st or 2nd order is supported.");

    const auto normalize_axis_const = v0::Constant::create(ov::element::i64, {}, {normalize_axis});
    const auto& data_type = data.get_element_type();

    if (p_norm == 2) {
        // Keep the Add(eps) form so NormalizeL2Fusion and GPU L2NormToRMS still match.
        // 1e-30 is 0 in f16, so f16 keeps FLT_EPSILON.
        const bool small_eps_fits =
            data_type == ov::element::f32 || data_type == ov::element::f64 || data_type == ov::element::bf16;
        const float eps = small_eps_fits ? 1e-30f : std::numeric_limits<float>::epsilon();
        const auto norm = ov::op::util::lp_norm(data, normalize_axis_const, 2, eps, true);
        return {std::make_shared<v1::Divide>(data, norm)};
    }

    // ONNX: output is 0 where the norm is 0. The Add(..., 0) in the norm keeps MarkDivWithEps matching.
    const auto norm = ov::op::util::lp_norm(data, normalize_axis_const, 1, 0.0f, true);
    const auto zero = v0::Constant::create(data_type, {}, {0});
    const auto norm_is_zero = std::make_shared<v1::Equal>(norm, zero);
    const auto normalized = std::make_shared<v1::Divide>(data, norm);
    return {std::make_shared<v1::Select>(norm_is_zero, zero, normalized)};
}

ONNX_OP("LpNormalization", OPSET_SINCE(1), ai_onnx::opset_1::lp_norm);
}  // namespace ov::frontend::onnx::ai_onnx::opset_1
