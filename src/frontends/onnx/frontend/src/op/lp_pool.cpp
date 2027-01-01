// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/frontend/exception.hpp"
#include "utils/common.hpp"
#include "utils/norm.hpp"
#include "utils/pooling_factory.hpp"

namespace ov::frontend::onnx::ai_onnx {
namespace opset_1 {
ov::OutputVector global_lp_pool(const ov::frontend::onnx::Node& node) {
    const ov::Output<ov::Node> data{node.get_ov_inputs().at(0)};
    const auto rank = data.get_partial_shape().rank();
    FRONT_END_GENERAL_CHECK(rank.is_static(), "Rank of input data must be static");
    FRONT_END_GENERAL_CHECK(rank.get_length() >= 2, "Rank of input data must be greater or equal to 2");

    const std::int64_t p_norm{node.get_attribute_value<std::int64_t>("p", 2)};
    CHECK_VALID_NODE(node, p_norm >= 0, "Only positive (including zero) values are supported for 'p' attribute.");

    const auto spatial_axes = common::get_monotonic_range_along_node_rank(data, 2);
    return {ov::op::util::lp_norm(data, spatial_axes, static_cast<std::size_t>(p_norm), 0.f, /*keep_dims=*/true)};
}

ov::OutputVector lp_pool(const ov::frontend::onnx::Node& node) {
    // In opset 1 the 'p' attribute is a float, since opset 2 it is an integer.
    const auto p_norm = node.get_attribute_value<float>("p", 2.f);
    return pooling::PoolingFactory(node).make_lp_pool(p_norm);
}

static bool register_multiple_translators(void) {
    ONNX_OP_M("GlobalLpPool", OPSET_SINCE(1), ai_onnx::opset_1::global_lp_pool);
    ONNX_OP_M("LpPool", OPSET_IN(1), ai_onnx::opset_1::lp_pool);
    return true;
}

static bool registered = register_multiple_translators();
}  // namespace opset_1

namespace opset_2 {
ov::OutputVector lp_pool(const ov::frontend::onnx::Node& node) {
    const auto p_norm = node.get_attribute_value<std::int64_t>("p", 2);
    return pooling::PoolingFactory(node).make_lp_pool(static_cast<float>(p_norm));
}

ONNX_OP("LpPool", OPSET_SINCE(2), ai_onnx::opset_2::lp_pool);
}  // namespace opset_2
}  // namespace ov::frontend::onnx::ai_onnx
