// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <initializer_list>

#include "openvino/core/node.hpp"
#include "openvino/core/validation_util.hpp"

namespace ov::op::internal::dsv4 {

inline element::Type merged_real_type(const Node* node, std::initializer_list<size_t> inputs) {
    auto type = element::Type(element::dynamic);
    for (const auto i : inputs) {
        NODE_VALIDATION_CHECK(node,
                              element::Type::merge(type, type, node->get_input_element_type(i)),
                              "Input ",
                              i,
                              " element type does not match the other floating-point inputs");
    }
    NODE_VALIDATION_CHECK(node, type.is_dynamic() || type.is_real(), "Inputs must be floating-point, got ", type);
    return type;
}

inline element::Type check_real_type(const Node* node, size_t i) {
    const auto type = node->get_input_element_type(i);
    NODE_VALIDATION_CHECK(node,
                          type.is_dynamic() || type.is_real(),
                          "Input ",
                          i,
                          " must be floating-point, got ",
                          type);
    return type;
}

inline void check_index_type(const Node* node, size_t i) {
    NODE_VALIDATION_CHECK(node,
                          node->get_input_element_type(i).compatible(element::i32),
                          "Input ",
                          i,
                          " must be i32, got ",
                          node->get_input_element_type(i));
}

// The input shape with its rank checked; a dynamic rank yields `rank` dynamic dimensions.
inline PartialShape ranked(const Node* node, size_t i, int64_t rank) {
    const auto& shape = node->get_input_partial_shape(i);
    NODE_VALIDATION_CHECK(node, shape.rank().compatible(rank), "Input ", i, " must have rank ", rank, ", got ", shape);
    return shape.rank().is_static() ? shape : PartialShape::dynamic(rank);
}

}  // namespace ov::op::internal::dsv4
