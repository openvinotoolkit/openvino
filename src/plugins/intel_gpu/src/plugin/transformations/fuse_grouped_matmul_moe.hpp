// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <vector>

#include "openvino/core/type/element_type.hpp"
#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/**
 * @brief Fuses a GroupedMatMul MoE block into MOECompressed, to run it on the moe_3gemm_fused_compressed primitive.
 *
 * The block is matched in the form that FuseMoEExpertSort and FuseMoEScatterReduce leave it in, so the exporter variations
 * (argsort, counting and combine forms) are already normalized. The fused gate_up projection (gate first, up second, as
 * `chunk(2)` in the HF experts forward) is split in two constants, as MOECompressed has a weight input for each of
 * the gate, up and down projections.
 *
 * Before:
 *
 *     topk_ids [T, K]
 *          │
 *   ┌──────┴───────┐
 *   │ MoEExpertSort│── token_index ──┐       hidden [T, H]
 *   └─┬──────┬─────┘                 └────┐       │
 *     │      │ offsets                 ┌──┴───────┴──┐
 *     │      │                         │   Gather    │
 *     │      │                         └──────┬──────┘
 *     │      ├────────────────────────────────┤
 *     │      │              ┌─────────────────┴───────────┐
 *     │      │              │ GroupedMatMulCompressed     │ gate_up [E, 2I, H]
 *     │      │              └─────────────────┬───────────┘
 *     │      │                       ┌────────┴───────┐
 *     │      │                       │ VariadicSplit  │ I | I
 *     │      │                       └──┬──────────┬──┘
 *     │      │                 ┌────────┴──┐       │
 *     │      │                 │Swish/Gelu │       │
 *     │      │                 └────────┬──┘       │
 *     │      │                       ┌──┴──────────┴──┐
 *     │      │                       │    Multiply    │
 *     │      │                       └────────┬───────┘
 *     │      │              ┌─────────────────┴───────────┐
 *     │      └──────────────┤ GroupedMatMulCompressed     │ down [E, H, I]
 *     │                     └─────────────────┬───────────┘
 *     │ row_lut                                │         weights [T, K]
 *     │      │                                 │               │
 *     │      └──────────────────┬──────────────┴───────────────┘
 *     │                  ┌──────┴───────────┐
 *     │                  │ MoEScatterReduce │
 *     │                  └──────┬───────────┘
 *                               │
 *                            [T, H]
 *
 * After:
 *
 *     hidden [T, H]   weights [T, K]   topk_ids [T, K]   gate, up, down: weights, scales, zero points
 *           └──────────────┴────────────────┴──────────────────┘
 *                          ┌──────┴───────┐
 *                          │ MOECompressed│ GEMM3_SWIGLU
 *                          └──────┬───────┘
 *                              [T, H]
 *
 * The pass declines the blocks that the moe_3gemm kernels cannot run: weights that are not constants of the supported types,
 * group sizes that differ between the projections, a gate_up that is not the plain `chunk(2)` split, hidden states that are not
 * provably the tokens of the router ids, and the shapes that the batched GEMV kernels reject. Such blocks keep running on
 * the grouped GEMMs.
 */
class FuseGroupedMatMulMoE : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseGroupedMatMulMoE");
    /// @param supported_activation_types  element types of the hidden states MOECompressed accepts
    /// @param subgroup_size               SIMD size of the device, the batched GEMV kernels depend on it
    /// @param group_size_alignment         quantization groups that are not a multiple of it keep the grouped GEMMs (oneDNN prefill)
    FuseGroupedMatMulMoE(const std::vector<ov::element::Type>& supported_activation_types, size_t subgroup_size, size_t group_size_alignment);
};

}  // namespace ov::intel_gpu
