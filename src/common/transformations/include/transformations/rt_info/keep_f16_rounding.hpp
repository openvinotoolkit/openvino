// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/core/node.hpp"
#include "openvino/core/runtime_attribute.hpp"
#include "transformations_visibility.hpp"

namespace ov {

TRANSFORMATIONS_API void mark_keep_f16_rounding(const std::shared_ptr<Node>& node);

TRANSFORMATIONS_API bool is_keep_f16_rounding(const std::shared_ptr<const Node>& node);

/**
 * @ingroup ov_runtime_attr_api
 * @brief KeepF16Rounding marks a node whose output the model computes in f16. A plugin that runs the node in f32
 * should round its output to f16, so that the next operation sees the same value as in the original f16 model.
 */
class TRANSFORMATIONS_API KeepF16Rounding : public RuntimeAttribute {
public:
    OPENVINO_RTTI("keep_f16_rounding", "0", RuntimeAttribute);

    KeepF16Rounding() = default;

    bool is_copyable() const override {
        return false;
    }
};

}  // namespace ov
