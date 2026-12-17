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
 * @brief Computes all weighted sums over the first axis of one tensor with a single MatMul.
 *
 * Some models (e.g. diffusion ControlNets) build several outputs as weighted sums of the same n tensors stacked on
 * the first axis: each multiplies the stack by its own per-part weights W_k and reduces that axis. Each such sum reads
 * and writes the whole stack twice (broadcast multiply, then reduce). The K sums of one stack are the rows of one
 * matrix product, which reads the stack once (K = 3 below):
 *
 * Before:
 *                  ┌─────────────┐
 *                  │     Data    │ [n, d...]
 *                  └──────┬──────┘
 *         ┌───────────────┼───────────────┐
 *  ┌──────┴──────┐ ┌──────┴──────┐ ┌──────┴──────┐
 *  │Multiply(W_k)│ │Multiply(W_k)│ │Multiply(W_k)│
 *  └──────┬──────┘ └──────┬──────┘ └──────┬──────┘
 *  ┌──────┴──────┐ ┌──────┴──────┐ ┌──────┴──────┐
 *  │ ReduceSum(0)│ │ ReduceSum(0)│ │ ReduceSum(0)│
 *  └─────────────┘ └─────────────┘ └─────────────┘
 *      [d...]          [d...]          [d...]
 *
 * After:
 *  ┌─────────────┐
 *  │     Data    │ [n, d...]
 *  └──────┬──────┘
 *  ┌──────┴──────┐                 ┌─────────────┐
 *  │   Reshape   │ [n, D]          │   W [K, n]  │ rows W_k, constant
 *  └──────┬──────┘                 └──────┬──────┘
 *         └───────────────┬───────────────┘
 *                  ┌──────┴──────┐
 *                  │    MatMul   │ [K, D]
 *                  └──────┬──────┘
 *                  ┌──────┴──────┐
 *                  │   Split(0)  │ K x [1, D]
 *                  └──────┬──────┘
 *         ┌───────────────┼───────────────┐
 *  ┌──────┴──────┐ ┌──────┴──────┐ ┌──────┴──────┐
 *  │   Reshape   │ │   Reshape   │ │   Reshape   │
 *  └─────────────┘ └─────────────┘ └─────────────┘
 *      [d...]          [d...]          [d...]
 *
 * Applicability conditions:
 * - Data is a floating-point tensor (f32, f16, or bf16) with static rank and static non-zero first dimension n > 0
 *   (remaining dimensions d... may be dynamic).
 * - Each W_k has a static shape, lies on a constant path (e.g. a Constant or constant-derived/dequantization subgraph),
 *   and provides either one value per part ([n, 1, ..., 1] matching Data's rank) or a single broadcast value (scalar or
 *   all-ones shape with rank <= rank(Data)).
 * - Each Multiply has a single consumer (its ReduceSum over axis 0); the output of a sum is [d...], or [1, d...] with
 *   keep_dims = true.
 *
 * It is a ModelPass because all the weighted sums of a stack are collected before one MatMul replaces them.
 */
class ov::pass::StackedWeightedSumToMatMul : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("StackedWeightedSumToMatMul");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};