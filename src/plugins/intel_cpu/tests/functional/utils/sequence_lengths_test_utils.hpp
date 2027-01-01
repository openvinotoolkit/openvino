// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/tensor.hpp"

namespace CPUTestUtils {

// Sets the lengths to T, T - 1, T - 2, ..., so that only the first sequence has the full length. The minimum is 1.
inline void fill_short_sequence_lengths(ov::Tensor& lengths, int64_t max_length) {
    auto* data = lengths.data<int64_t>();
    for (size_t i = 0; i < lengths.get_size(); i++) {
        data[i] = std::max<int64_t>(1, max_length - static_cast<int64_t>(i));
    }
}

inline void scale_f32_tensor(ov::Tensor& tensor, float factor) {
    auto* data = tensor.data<float>();
    std::transform(data, data + tensor.get_size(), data, [factor](float value) {
        return value * factor;
    });
}

// The default weights saturate sigmoid and tanh, which hides wrong states: the output is close to 1 for any state.
inline void scale_f32_constants(const std::shared_ptr<ov::Model>& model, float factor) {
    for (const auto& op : model->get_ordered_ops()) {
        const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op);
        if (!constant || constant->get_element_type() != ov::element::f32) {
            continue;
        }
        ov::Tensor tensor(ov::element::f32, constant->get_shape());
        constant->get_tensor_view().copy_to(tensor);
        scale_f32_tensor(tensor, factor);
        ov::replace_node(constant, std::make_shared<ov::op::v0::Constant>(tensor));
    }
}

}  // namespace CPUTestUtils
