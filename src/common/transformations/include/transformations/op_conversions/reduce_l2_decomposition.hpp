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

class TRANSFORMATIONS_API ReduceL2Decomposition;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief Decomposes ReduceL2 into sqrt(ReduceSum(x * x)).
 *
 * For plugins without a ReduceL2 implementation. The squares of integers and their sum can be out of the range of the
 * input type although the norm is not, so integer inputs are computed in f32 and the norm is rounded:
 *
 *   floating point: x -> ReduceL2   =>   x -> Power(2) -> ReduceSum -> Sqrt
 *   integer:        x -> ReduceL2   =>   x -> Convert(f32) -> Power(2) -> ReduceSum -> Sqrt -> Round -> Convert(type)
 */
class ov::pass::ReduceL2Decomposition : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("ReduceL2Decomposition");
    ReduceL2Decomposition();
};
