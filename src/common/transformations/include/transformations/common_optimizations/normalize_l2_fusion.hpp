// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API NormalizeL2Fusion;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief NormalizeL2Fusion transformation replaces sub-graphs:
 * x/(sqrt(max(reduce_sum(x[j0, ..., jN]**2, axes), eps))
 * x/(sqrt(add(reduce_sum(x[j0, ..., jN]**2, axes), eps))
 * x/(pow(max(reduce_sum(x[j0, ..., jN]**2, axes), eps), 0.5)
 * x/(pow(add(reduce_sum(x[j0, ..., jN]**2, axes), eps), 0.5)
 * x*(pow(max(reduce_sum(x[j0, ..., jN]**2, axes), eps), -0.5)
 * x*(pow(add(reduce_sum(x[j0, ..., jN]**2, axes), eps), -0.5)
 * with a NormalizeL2(x, axes, eps, eps_mode[MAX|ADD]) op
 *
 * The replacement is applied only if it does not change the output shape or the values:
 * - the rank of x and of the matched output must be static, and the output shape must be compatible with the shape
 *   of x (e.g. a high-rank eps constant that broadcasts the result is rejected);
 * - if reduce_sum has keep_dims=false, axes must be the leading axes 0..k-1, so that the reduced tensor broadcasts
 *   against the trailing dimensions of x exactly as NormalizeL2 does.
 */
class ov::pass::NormalizeL2Fusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("NormalizeL2Fusion");
    NormalizeL2Fusion();
};
