// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/pass.hpp"
#include "transformations_visibility.hpp"

namespace ov::pass {
class TRANSFORMATIONS_API StackedWeightedSumToMatMul;
}  // namespace ov::pass

/**
 * @ingroup ov_transformation_common_api
 * @brief Computes all weighted sums of one stacked tensor with a single MatMul.
 *
 * Some models (e.g. diffusion ControlNets) build every output as a weighted sum of the same n tensors x_i:
 * they stack them on a new leading axis, multiply the stack by per-part weights and reduce that axis. Each such
 * sum reads and writes the whole stack twice (broadcast multiply, then reduce). All K sums of one stack are rows
 * of one matrix product, which reads the stack once:
 *
 * Before (one of K sums):                              After (all K sums):
 *
 *   x_0 .. x_n-1 [d...]                                  x_0 .. x_n-1 [d...]
 *        │                                                    │
 *   ┌────┴─────────┐                                     ┌────┴─────────┐
 *   │Unsqueeze(0)  │ x n                                 │Unsqueeze(0)  │ x n
 *   └────┬─────────┘                                     └────┬─────────┘
 *   ┌────┴─────────┐                                     ┌────┴─────────┐
 *   │Concat(0)     │ stack [n, d...]                     │Concat(0)     │ stack [n, d...]
 *   └────┬─────────┘                                     └────┬─────────┘
 *   ┌────┴─────────┐  W_k [n, 1, ..., 1]                 ┌────┴─────────┐
 *   │Multiply      ├──── (constant)                      │Reshape       │ [n, D]
 *   └────┬─────────┘                                     └────┬─────────┘
 *   ┌────┴─────────┐                         W [K, n] ── ┌────┴─────────┐
 *   │ReduceSum(0)  │ [d...]                  (rows W_k)  │MatMul        │ [K, D]
 *   └──────────────┘                                     └────┬─────────┘
 *                                                        ┌────┴─────────┐
 *                                                        │Split(0)      │ K x [1, D] (if K > 1)
 *                                                        └────┬─────────┘
 *                                                        ┌────┴─────────┐
 *                                                        │Reshape       │ K x [d...]
 *                                                        └──────────────┘
 *
 * A weighted sum is rewritten when:
 *  - the stack is a floating-point Concat on axis 0 of tensors unsqueezed on axis 0,
 *    so it is a contiguous [n, D] matrix;
 *  - W_k is constant and has one value per part (it varies along axis 0 only), so it is one row of W;
 *  - the Multiply only feeds the ReduceSum, otherwise the broadcast product would still be computed;
 *  - ReduceSum reduces axis 0 with keep_dims = false.
 * The part shape may be dynamic. The stack stays for its other consumers.
 */
class ov::pass::StackedWeightedSumToMatMul : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("StackedWeightedSumToMatMul");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};
