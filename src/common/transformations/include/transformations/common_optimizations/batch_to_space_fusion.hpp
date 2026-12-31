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

class TRANSFORMATIONS_API BatchToSpaceFusion;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief BatchToSpaceFusion transformation replaces following graph:
 * Transpose (or Reshape) -> DepthToSpace -> StridedSlice -> Transpose (or Reshape)
 * to BatchToSpace
 * Restrictions:
 * - input rank must be 4 and its shape static
 * - Transpose permutation must be [1, 0, 2, 3]; a Reshape is accepted instead only when it swaps the two leading
 *   dimensions and one of them is 1
 * - DepthToSpaceMode must be BLOCKS_FIRST
 * - StridedSlice strides must be 1 and its masks unset, and it may only crop the spatial dimensions: the two
 *   leading dimensions are swapped between the StridedSlice and the BatchToSpace output
 */

class ov::pass::BatchToSpaceFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("BatchToSpaceFusion");
    BatchToSpaceFusion();
};
