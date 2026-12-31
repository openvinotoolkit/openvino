// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <map>
#include <string>

#include "common_op_table.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/frontend/tensorflow_lite/node_context.hpp"
#include "openvino/opsets/opset10.hpp"
#include "utils.hpp"

namespace ov::frontend::tensorflow_lite::op {
using CreatorFunction = std::function<OutputVector(const ov::frontend::tensorflow_lite::NodeContext&)>;

std::map<std::string, CreatorFunction> get_supported_ops();

#define TFL_OP_CONVERTER(op) OutputVector op(const ov::frontend::tensorflow_lite::NodeContext& node)

/// built-in ops
TFL_OP_CONVERTER(avg_pool_2d);
TFL_OP_CONVERTER(complex_abs);
TFL_OP_CONVERTER(concatenation);
TFL_OP_CONVERTER(conv2d);
TFL_OP_CONVERTER(conv3d);
TFL_OP_CONVERTER(depthwise_conv2d);
TFL_OP_CONVERTER(dequantize);
TFL_OP_CONVERTER(embedding_lookup);
TFL_OP_CONVERTER(fully_connected);
TFL_OP_CONVERTER(gather);
TFL_OP_CONVERTER(l2_normalization);
TFL_OP_CONVERTER(max_pool_2d);
TFL_OP_CONVERTER(quantize);
TFL_OP_CONVERTER(reshape);
TFL_OP_CONVERTER(rfft2d);
TFL_OP_CONVERTER(softmax);
TFL_OP_CONVERTER(stablehlo_composite);
TFL_OP_CONVERTER(transpose_conv);
TFL_OP_CONVERTER(unique);
TFL_OP_CONVERTER(while_op);

/// opt-in custom ops: not part of get_supported_ops(), enabled per loaded model by a load option
/// (see FrontEnd::load documentation in frontend.hpp)
TFL_OP_CONVERTER(gated_delta_update);
inline constexpr char GATED_DELTA_UPDATE_CUSTOM_CODE[] = "gated_delta_update";
inline constexpr char ENABLE_GATED_DELTA_UPDATE_OPTION[] = "enable_gated_delta_update";

template <typename OV_TYPE>
OutputVector translate_binary_op_with_activation(const ov::frontend::tensorflow_lite::NodeContext& node);

template <typename OV_TYPE>
OutputVector translate_reduce_op(const ov::frontend::tensorflow_lite::NodeContext& node);

template <typename OV_TYPE>
OutputVector translate_unary(const ov::frontend::tensorflow_lite::NodeContext& node) {
    auto inputs = node.get_inputs();
    ov::frontend::tensorflow_lite::dequantize_inputs(inputs, node.get_decoder());
    auto context = ov::frontend::tensorflow_lite::NodeContext(node.get_decoder(), inputs);
    return ov::frontend::tensorflow::op::translate_unary_op<OV_TYPE>(context);
}

template <typename OV_TYPE>
OutputVector translate_binary(const ov::frontend::tensorflow_lite::NodeContext& node) {
    auto inputs = node.get_inputs();
    ov::frontend::tensorflow_lite::dequantize_inputs(inputs, node.get_decoder());
    auto context = ov::frontend::tensorflow_lite::NodeContext(node.get_decoder(), inputs);
    return ov::frontend::tensorflow::op::translate_binary_op<OV_TYPE>(context);
}

}  // namespace ov::frontend::tensorflow_lite::op
