// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov::pass {

/**
 * @ingroup ov_transformation_common_api
 * @brief Removes the flatten/Concat/Slice/Reshape round-trip used to pack and unpack Loop outputs.
 *
 * Matches Loop outputs 0 and 1 independently of the Loop inputs and without named shape symbols.
 * Each restored output is reconnected to its corresponding Loop output when its shape is unchanged.
 *
 * Before:
 *   Loop:0 -> Reshape([-1]) --+
 *                               Concat(axis=0) -> Slice -> Reshape(original shape)
 *   Loop:1 -> Reshape([-1]) --+
 * After:
 *   Loop:0 / Loop:1 -> original consumers
 */
class TRANSFORMATIONS_API RemoveConcatSliceAfterLoop : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("RemoveConcatSliceAfterLoop");
    RemoveConcatSliceAfterLoop();
};

}  // namespace ov::pass
