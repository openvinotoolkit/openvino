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
 * @brief Fuses a gated shared expert into an MOECompressed (group-compressed experts), absorbing the Add of both outputs.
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
 * [1, N, groups, group_size] weights and [1, N, groups, 1] scale / zp (one group for per-channel), and gate_gate is
 * folded into a dense f16 [hidden] vector. The fused primitive computes the shared expert next to the routed ones,
 * which removes four FullyConnected and the eltwise ops per layer. The rewrite is applied when:
 *  - the shared expert reads the MOE input x, optionally reshaped, and the Add does not broadcast (the fused node
 *    produces the MOE output shape);
 *  - the MOE and the nodes between it and the Add have no other consumer (another consumer would keep the routed-only
 *    MOE alive and compute the experts twice, or would receive the shared expert contribution);
 *  - the routed experts are u3, 4 or 8-bit SwiGLU experts without a shared expert, which the primitive takes (the kernels
 *    apply the routed activation to the shared expert);
 *  - the shared expert is one the primitive takes too, whatever its weight types and zero point forms are: the routed and the
 *    shared experts are validated independently (is_supported_expert_compression). A shared expert compressed otherwise than
 *    the routed ones decodes on GEMV dispatches of its own, or on OneDNN if no GEMV kernel takes it;
 *  - a u3 shared expert is u3 in all its GEMMs, next to u3 routed experts; its u3 zero points become u8 (OneDNN takes no
 *    u3 zero points), as MoeOpFusion makes them for the routed experts;
 *  - each shared GEMM has the shape of the routed GEMM, and the shared GEMMs have one group size, or one group per row
 *    (per-channel);
 *  - the shared expert is scaled by the sigmoid gate, one value per token, which the kernels always apply.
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
