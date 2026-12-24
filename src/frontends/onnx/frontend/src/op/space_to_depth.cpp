// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/space_to_depth.hpp"

#include "core/operator_set.hpp"
#include "openvino/frontend/exception.hpp"
using namespace ov::op;

namespace ov::frontend::onnx::ai_onnx::opset_1 {
ov::OutputVector space_to_depth(const ov::frontend::onnx::Node& node) {
    auto data = node.get_ov_inputs().at(0);
    const auto& shape = data.get_partial_shape();
    FRONT_END_GENERAL_CHECK(shape.rank().is_static() && shape.rank().get_length() == 4, "Input must be 4-dimensional");
    std::size_t block_size = node.get_attribute_value<std::int64_t>("blocksize");

    // "mode" was added in SpaceToDepth-28; earlier opsets have DCR semantics only.
    const auto mode = node.get_attribute_value<std::string>("mode", "DCR");
    v0::SpaceToDepth::SpaceToDepthMode ov_mode;
    if (mode == "DCR")
        ov_mode = v0::SpaceToDepth::SpaceToDepthMode::BLOCKS_FIRST;
    else if (mode == "CRD")
        ov_mode = v0::SpaceToDepth::SpaceToDepthMode::DEPTH_FIRST;
    else
        FRONT_END_GENERAL_CHECK(false, "only 'DCR' and 'CRD' modes are supported");

    return {std::make_shared<v0::SpaceToDepth>(data, ov_mode, block_size)};
}
ONNX_OP("SpaceToDepth", OPSET_SINCE(1), ai_onnx::opset_1::space_to_depth);
}  // namespace ov::frontend::onnx::ai_onnx::opset_1
