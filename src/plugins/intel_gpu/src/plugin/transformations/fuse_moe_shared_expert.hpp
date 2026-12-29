// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "ov_ops/moe_compressed.hpp"

namespace ov::intel_gpu {

/**
 * @brief Fuses a shared expert into a plain MOE (uncompressed experts), absorbing the Add of both outputs.
 *
 * Before:                                        After:
 *
 *      x                   x'                         x
 *      │                   │                          │
 *   ┌──┴──┐       ┌────────┴───────┐       ┌──────────┴──────────┐
 *   │ MOE │       │ shared expert  │       │ MOE (+ sh_gate,     │
 *   └──┬──┘       └────────┬───────┘       │  sh_up, sh_down,    │
 *      │               [Reshape]           │  gate_gate)         │
 *      └─────────┬─────────┘               └─────────────────────┘
 *             ┌──┴──┐
 *             │ Add │
 *             └─────┘
 *
 * shared expert = MatMul(Swish(MatMul(x', sh_gate)) * MatMul(x', sh_up), sh_down) [* Sigmoid(MatMul(x', gate_gate))]
 *
 * [ ] marks optional nodes. Without the sigmoid gate a zero gate_gate weight is added. The pass runs before
 * ConvertMOEToMOECompressed, which extracts the compressed weights of all the MOE inputs.
 */
class FuseMOEUncompressedSharedExpert : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseMOEUncompressedSharedExpert");
    FuseMOEUncompressedSharedExpert();
};

/**
 * @brief Fuses a gated shared expert into an MOECompressed (compressed experts), absorbing the Add of both outputs.
 *
 * Before:                                            After:
 *
 *              x                                              x
 *      ┌───────┴──────────┐                                   │
 *      │              [Reshape]                   ┌───────────┴───────────┐
 *   ┌──┴────────────┐ ┌───┴────────────┐          │ MOECompressed         │
 *   │ MOECompressed │ │ gated shared   │          │ (+ sh_gate, sh_up,    │
 *   └──┬────────────┘ │ expert         │          │  sh_down weights /    │
 *  [Convert]          └───┬────────────┘          │  scale / zp,          │
 *  [Reshape]          [Reshape]                   │  gate_gate)           │
 *      └────────┬─────────┘                       └───────────┬───────────┘
 *            ┌──┴──┐                                      [Convert]
 *            │ Add │                                      [Reshape]
 *            └─────┘
 *
 * gated shared expert = Sigmoid(MatMul(x, gate_gate)) * MatMul(Swish(MatMul(x, sh_gate)) * MatMul(x, sh_up), sh_down)
 *
 * [ ] marks optional nodes; the Convert / Reshape after the MOE stay in the graph. sh_gate, sh_up and sh_down are
 * group-compressed or per-channel compressed decompression chains: their constants are passed as
 * [1, N, groups, group_size] weights and [1, N, groups, 1] scale / zp (one group for per-channel, and a [1, 1, 1, 1] zp for
 * one zero point of all the weights), and gate_gate is
 * folded into a dense f16 [hidden] vector. The fused primitive computes the shared expert next to the routed ones,
 * which removes four FullyConnected and the eltwise ops per layer. The rewrite requires:
 *  - the shared expert reads the MOE input x: the fused node feeds it the same tensor;
 *  - no other consumer of the MOE and the nodes up to the Add: it would keep the routed-only MOE alive and compute the
 *    experts twice, or would receive the shared expert contribution;
 *  - the sigmoid gate, which the kernels always apply to the shared expert;
 *  - an Add that does not broadcast, as the fused node replaces it;
 *  - a routed and a shared expert compression the primitive takes (ocl::is_supported_expert_compression: the weight, scale
 *    and zero point types, at most one grouped group size optionally mixed with per-channel projections for non-u3 experts
 *    (or one group size / all per-channel for u3), of a multiple of 32 values for OneDNN, and a scalar zero point for u3
 *    weights only), weights without a Transpose (it would change the [N, groups, group_size] layout), and u3 for all the
 *    shared GEMMs or none, next to u3 routed experts only.
 * u3 zero points of the shared expert become u8, as OneDNN takes no u3 zero points.
 */
class FuseMOECompressedSharedExpert : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FuseMOECompressedSharedExpert");
    FuseMOECompressedSharedExpert();
};

/**
 * @brief Fuses the shared expert into MOE or MOECompressed, see FuseMOEUncompressedSharedExpert and
 * FuseMOECompressedSharedExpert.
 */
class FuseMOESharedExpert : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("FuseMOESharedExpert");
    FuseMOESharedExpert();
};

}  // namespace ov::intel_gpu
