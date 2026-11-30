// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/**
 * @brief Fuses the combine tail of a GroupedMatMul MoE block into MoEScatterReduce.
 *
 * The generic grouped experts forward (transformers `grouped_mm_experts_forward`,
 * optimum-intel `ov_grouped_mm`) gathers the expert-sorted rows back to the (token, slot) order,
 * weights them by the router weights and sums the top-k rows of each token:
 *
 *   rows     = Gather(data [S, H], row_lut [T*K], axis 0)                 back to the (token, slot) order
 *   weighted = Multiply(rows, Unsqueeze(Reshape(weights [T, K], [-1]), -1))
 *   out      = ReduceSum(Reshape(weighted, [T, K, H]), axis 1)            [T, H]
 *
 * Before:
 *
 *     data [S, H]    row_lut [T*K]        weights [T, K]
 *          │               │                    │
 *          └───────┬───────┘               ┌────┴────┐
 *             ┌────┴────┐                  │ Reshape │
 *             │ Gather  │                  └────┬────┘
 *             └────┬────┘                 ┌─────┴─────┐
 *                  │                      │ Unsqueeze │
 *                  │                      └─────┬─────┘
 *                  └──────────┬─────────────────┘
 *                       ┌─────┴────┐
 *                       │ Multiply │
 *                       └─────┬────┘
 *                        ┌────┴────┐
 *                        │ Reshape │ [T, K, H]
 *                        └────┬────┘
 *                       ┌─────┴─────┐
 *                       │ ReduceSum │ axis 1
 *                       └─────┬─────┘
 *                             │
 *                          [T, H]
 *
 * After:
 *
 *     data [S, H]    weights [T, K]    row_lut [T*K]
 *          │               │                │
 *          └───────────────┼────────────────┘
 *                 ┌────────┴─────────┐
 *                 │ MoEScatterReduce │
 *                 └────────┬─────────┘
 *                          │
 *                       [T, H]
 *
 * For K = 1 the Multiply can broadcast one weight to all the rows, so then the weights must have the rows of row_lut.
 */
class FuseMoEScatterReduce : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseMoEScatterReduce");
    FuseMoEScatterReduce();
};

}  // namespace ov::intel_gpu
