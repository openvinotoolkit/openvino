// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API SoftmaxFusion;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief Fuses exponential normalization, with or without a maximum shift, into a single Softmax.
 *
 * Subtracting the maximum improves numerical stability without changing the normalized result.
 * The pass recognizes both forms below:
 *
 *            +---------------+
 *            │               │
 *            │     input     │
 *            │               │
 *            +---------------+
 *                │      │
 *                │      v
 *                │ +-----------+
 *                │ │           │
 *                │ │ ReduceMax │
 *                │ │           │
 *                │ +-----------+
 *                │      │
 *                │      │
 *                v      v
 *            +---------------+
 *            │               │
 *            │      Sub      │
 *            │               │
 *            +---------------+
 *                    |
 *                    |
 *                    v
 *            +---------------+
 *            │               │
 *            │      Exp      │
 *            │               │
 *            +---------------+
 *                │      │
 *                │      v
 *                │ +-----------+
 *                │ │           │
 *                │ │ ReduceSum │
 *                │ │           │
 *                │ +-----------+
 *                │      │
 *                │      │
 *                v      v
 *             +-------------+
 *             |             │
 *             |     Div     │
 *             │             │
 *             +-------------+
 *
 *  and
 *            +---------------+
 *            │               │
 *            │     input     │
 *            │               │
 *            +---------------+
 *                    |
 *                    |
 *                    |
 *                    v
 *            +---------------+
 *            │               │
 *            │      Exp      │
 *            │               │
 *            +---------------+
 *                │      │
 *                │      v
 *                │ +-----------+
 *                │ │           │
 *                │ │ ReduceSum │
 *                │ │           │
 *                │ +-----------+
 *                │      │
 *                │      │
 *                v      v
 *             +-------------+
 *             |             │
 *             |     Div     │
 *             │             │
 *             +-------------+
 *
 * The ONNX frontend can also guard the maximum against an empty reduction axis:
 * @code
 *   length = Gather(ShapeOf(x), axes, 0)
 *   empty  = ReduceLogicalOr(Equal(length, 0), 0)
 *   max    = ReduceMax(x, axes, keep_dims=true)
 *   shift  = Select(empty, scalar_fallback, max)
 *   e      = Exp(Subtract(x, shift))
 *   Divide(e, ReduceSum(e, sum_axes))  ->  Softmax(x, axis)
 * @endcode
 *
 * In all three forms, the input rank must be static. ReduceSum and, when present,
 * ReduceMax each take a one-element constant identifying the same axis after
 * normalization of negative axes.
 *
 * The guard must test the length of that axis on the same input x. Gather shares
 * its indices constant with ReduceMax. For rank-one inputs, ShapeOf(x) alone can
 * supply the length if the identity Gather was folded. The condition and fallback
 * must be scalars, and the guarded ReduceMax must keep dimensions. The fallback
 * is selected only when the Softmax output has no elements, so its value is immaterial.
 */

class ov::pass::SoftmaxFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("SoftmaxFusion");
    SoftmaxFusion();
};
