// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/core/node.hpp"
#include "openvino/core/runtime_attribute.hpp"
#include "transformations_visibility.hpp"

namespace ov {

TRANSFORMATIONS_API void mark_as_precision_boundary(const std::shared_ptr<Node>& node);

TRANSFORMATIONS_API bool is_precision_boundary(const std::shared_ptr<const Node>& node);

/**
 * @ingroup ov_runtime_attr_api
 * @brief PrecisionBoundary class represents runtime info attribute that marks a Convert which keeps the element type
 * as the boundary of a subgraph kept in f32 by a marking pass (e.g. DisableFP16CompForRopeAngles).
 *
 * Apart from a Convert of a Constant, MarkSugraphsToKeepInMixedPrecision propagates the marks up only through such a
 * Convert: a precision sensitive consumer of the boundary keeps reading the f32 output of the marked subgraph, while
 * the marks are not propagated down through the boundary. The attribute is not copied to other nodes and is not
 * serialized.
 */
class TRANSFORMATIONS_API PrecisionBoundary : public RuntimeAttribute {
public:
    OPENVINO_RTTI("precision_boundary", "0", RuntimeAttribute);

    PrecisionBoundary() = default;

    bool is_copyable() const override {
        return false;
    }
};

}  // namespace ov
