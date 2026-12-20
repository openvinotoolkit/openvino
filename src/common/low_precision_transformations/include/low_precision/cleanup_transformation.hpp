// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <vector>

#include "layer_transformation.hpp"
#include "low_precision/lpt_visibility.hpp"
#include "openvino/core/node.hpp"

namespace ov {
namespace element {
class Type;
}  // namespace element

namespace pass {
namespace low_precision {

/**
 * @ingroup ov_transformation_common_api
 * @brief Base class for cleanup low precision transformation.
 */
class LP_TRANSFORMATIONS_API CleanupTransformation : public LayerTransformation {
public:
    CleanupTransformation(const Params& params);

    bool canBeTransformed(const std::shared_ptr<Node>& layer) const override;
    static bool canBeTransformedStatic(
        const std::shared_ptr<Node>& layer,
        const std::vector<ov::element::Type>& defaultPrecisions = precision_set::get_int8_support());
};

}  // namespace low_precision
}  // namespace pass
}  // namespace ov
