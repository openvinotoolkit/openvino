// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "intel_gpu/runtime/experimental_mixed_swiglu.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/variadic_split.hpp"

namespace ov::intel_gpu {

inline bool is_experimental_mixed_swiglu(const std::shared_ptr<ov::op::v0::MatMul>& matmul) {
    if (!matmul || matmul->get_transpose_a() || !matmul->get_transpose_b() || matmul->get_input_element_type(0) != ov::element::f32) {
        return false;
    }
    const auto input_shape = matmul->get_input_partial_shape(0);
    if (!input_shape.is_static() || input_shape.size() != 3 || input_shape[0] != 1 || input_shape[1] != 1) {
        return false;
    }
    auto convert = ov::as_type_ptr<ov::op::v0::Convert>(matmul->get_input_node_shared_ptr(1));
    if (!convert || convert->get_output_element_type(0) != ov::element::f32) {
        return false;
    }
    auto weights = ov::as_type_ptr<ov::op::v0::Constant>(convert->get_input_node_shared_ptr(0));
    if (!weights || weights->get_element_type() != ov::element::f16 || weights->get_shape().size() != 2) {
        return false;
    }
    const auto& weight_shape = weights->get_shape();
    if (weight_shape[0] % 2 != 0 || weight_shape[1] != static_cast<size_t>(input_shape[2].get_length()) ||
        !experimental_mixed_swiglu_shape_supported(weight_shape[1], weight_shape[0] / 2)) {
        return false;
    }
    const auto projection_users = matmul->output(0).get_target_inputs();
    if (projection_users.size() != 1) {
        return false;
    }
    auto split = ov::as_type_ptr<ov::op::v1::VariadicSplit>(projection_users.begin()->get_node()->shared_from_this());
    if (!split || split->get_output_size() != 2) {
        return false;
    }
    auto axis = ov::as_type_ptr<ov::op::v0::Constant>(split->get_input_node_shared_ptr(1));
    auto lengths = ov::as_type_ptr<ov::op::v0::Constant>(split->get_input_node_shared_ptr(2));
    if (!axis || !lengths) {
        return false;
    }
    const auto axis_values = axis->cast_vector<int64_t>();
    const auto split_lengths = lengths->cast_vector<int64_t>();
    const auto half = static_cast<int64_t>(weight_shape[0] / 2);
    if (axis_values.size() != 1 || (axis_values[0] != -1 && axis_values[0] != 2) || split_lengths.size() != 2 || split_lengths[0] != half ||
        (split_lengths[1] != half && split_lengths[1] != -1)) {
        return false;
    }
    for (size_t gate_index = 0; gate_index < 2; ++gate_index) {
        const auto gate_users = split->output(gate_index).get_target_inputs();
        const auto up_users = split->output(1 - gate_index).get_target_inputs();
        if (gate_users.size() != 1 || up_users.size() != 1) {
            continue;
        }
        auto swish = ov::as_type_ptr<ov::op::v4::Swish>(gate_users.begin()->get_node()->shared_from_this());
        if (!swish || swish->output(0).get_target_inputs().size() != 1) {
            continue;
        }
        if (swish->get_input_size() == 2) {
            auto beta = ov::as_type_ptr<ov::op::v0::Constant>(swish->get_input_node_shared_ptr(1));
            if (!beta || ov::shape_size(beta->get_shape()) != 1 || beta->cast_vector<float>()[0] != 1.0F) {
                continue;
            }
        } else if (swish->get_input_size() != 1) {
            continue;
        }
        auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(up_users.begin()->get_node()->shared_from_this());
        if (!multiply || swish->output(0).get_target_inputs().begin()->get_node() != multiply.get()) {
            continue;
        }
        if ((multiply->input_value(0) == swish->output(0) && multiply->input_value(1) == split->output(1 - gate_index)) ||
            (multiply->input_value(1) == swish->output(0) && multiply->input_value(0) == split->output(1 - gate_index))) {
            return true;
        }
    }
    return false;
}

}  // namespace ov::intel_gpu
