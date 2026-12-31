// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov::pass {
class TRANSFORMATIONS_API AvgPoolToReduce;
}  // namespace ov::pass

/**
 * @ingroup ov_transformation_common_api
 * @brief Replaces an AvgPool whose single window covers the whole input with an oversized kernel by ReduceMean.
 *
 * Targets graphs where excluded end padding already makes a kernel larger than the input fit, which is how a
 * clipped oversized kernel (e.g. PyTorch ceil-mode pooling) can be expressed with AvgPool. With static spatial
 * dimensions the result is one window averaging every input element, which ReduceMean computes without scanning
 * kernel positions that only cover padding. The replacement holds only for the current input shape, so MOC applies
 * it only with use_shapes.
 *
 * Before:                                      After:
 *
 *         Data [N, C, L1, ..., Ln]                     Data [N, C, L1, ..., Ln]
 *                    │                                            │
 *   ┌────────────────┴───────────────┐             ┌──────────────┴─────────────┐
 *   │ AvgPool (v1, v14)              │             │ ReduceMean                 │
 *   │ exclude_pad = true             │             │ axes = [2, ..., n + 1]     │
 *   └────────────────┬───────────────┘             │ keep_dims = true           │
 *                    │                             └──────────────┬─────────────┘
 *           [N, C, 1, ..., 1]                            [N, C, 1, ..., 1]
 *
 * Applied when:
 *  - the input element type is f32, f16 or bf16, since ReduceMean casts its divisor to integer input types and
 *    has no f64 reference evaluator;
 *  - exclude_pad is true, so the divisor is the number of input elements in the window;
 *  - auto_pad is not SAME_UPPER or SAME_LOWER;
 *  - every spatial input dimension Li is static and every spatial output dimension is 1;
 *  - kernel[i] >= pads_begin[i] + Li on every spatial axis, so the only window covers the whole input;
 *  - kernel[i] > Li on at least one spatial axis. Pools with a kernel equal to the input are left to plugins.
 */
class ov::pass::AvgPoolToReduce : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("AvgPoolToReduce");
    AvgPoolToReduce();
};
