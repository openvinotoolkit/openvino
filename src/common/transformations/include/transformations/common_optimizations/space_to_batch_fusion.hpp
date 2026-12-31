// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <vector>

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API SpaceToBatchFusion;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief SpaceToBatchFusion transformation replaces following graph:
 * Transpose (or Reshape) -> Pad -> SpaceToDepth -> Transpose (or Reshape)
 * to SpaceToBatch
 * Restrictions:
 * - input rank must be 4 and its shape static
 * - Transpose permutation must be [1, 0, 2, 3]; a Reshape is accepted instead only when it swaps the two leading
 *   dimensions and one of them is 1
 * - pad value is 0, PadMode is CONSTANT
 * - pads must be non-negative and may only pad the spatial dimensions: the two leading dimensions are swapped
 *   between the Pad and the SpaceToBatch input
 * - SpaceToDepthMode must be BLOCKS_FIRST
 */

class ov::pass::SpaceToBatchFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("SpaceToBatchFusion");
    SpaceToBatchFusion();
};
