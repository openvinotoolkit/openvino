// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "openvino/pass/pass.hpp"

namespace ov::intel_gpu {

/// @brief Recognizes the Gated Residual READ / MIX pattern and replaces
/// it with ov::intel_gpu::op::GatedResidual.
///
/// Canonical sub-graph (all activations are token-major [T, C*D]):
///   r3    = Reshape(R,   [T, C, D])
///   n3    = RMS(r3, gamma, eps)                 // branch-wise grouped RMSNorm, width D
///   rbar  = Reshape(n3,  [T, C*D])
///   low   = MatMul(rbar, W_down, transpose_b)   // W_down: [L, C*D]
///   act   = Swish(low * 1/C)
///   up    = MatMul(act,  W_up,   transpose_b)   // W_up:   [C*D, L]
///   wm    = Sigmoid(up) * rbar
///   mixed = ReduceSum(Reshape(wm, [T, C, D]), axis=1) * 1/C
///
/// The pass refuses to fuse (and leaves the generic graph untouched) unless it can prove:
///   * C is static and equal to 4 (first supported branch count);
///   * the grouped-norm width is exactly D, i.e. the norm is per branch, not over C*D;
///   * the reduce axis is the branch axis;
///   * both 1/C scalings are present;
///   * no other consumer would observe a semantic change.
class GatedResidualReadFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("GatedResidualReadFusion");
    /// @param systolic the device runs the dpas READ kernels: lifts the geometry limits of the scalar kernel. Compressed
    ///        decompression subgraphs of W_down / W_up / W_inject are fused into the compressed forms on either kernel.
    explicit GatedResidualReadFusion(bool systolic = false);
};

/// @brief Recognizes the Gated Residual WRITE / COMBINE pattern.
///
/// Canonical sub-graph:
///   inj  = MatMul(rbar, W_inject, transpose_b)  // W_inject: [C, C*D]
///   S    = 2 * Sigmoid(inj * 1/C)               // per-branch scalar gate in (0, 2)
///   R'   = Reshape(Reshape(R, [T,C,D]) + Reshape(S,[T,C,1]) * Reshape(Y,[T,1,D]), [T, C*D])
///
/// The gate `S` is consumed as an opaque [*, C] input; the `2 * Sigmoid(...)` that produces
/// it stays outside the fused op.
///
/// Y and S are read as [*, D] and [*, C] with the leading dimensions of R. When a source has another rank (e.g. [T, D] tokens
/// reshaped straight to [B, L, 1, D] once L is static), the op takes a Squeeze of the broadcast view instead: the same rows.
/// The pass refuses to fuse when a static dimension shows that Y or S broadcasts over the rows of R. Dynamic dimensions are assumed
/// equal: the WRITE kernel checks the row counts at run time.
class GatedResidualWriteFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("GatedResidualWriteFusion");
    GatedResidualWriteFusion();
};

/// @brief Convenience container running both Gated Residual pattern transformations.
class GatedResidualFusion : public ov::pass::GraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("GatedResidualFusion");
    explicit GatedResidualFusion(bool systolic = false) {
        add_matcher<GatedResidualReadFusion>(systolic);
        add_matcher<GatedResidualWriteFusion>();
    }
};

/// @brief Merges the WRITE of one sub-layer with the READ that consumes its result into one WRITE_READ node.
/// Saves one primitive (host-side scheduling) per sub-layer. Runs after ConvertGatedResidualScaleLayout, which converts READ nodes only.
///
///   before:                                 after:
///   +---------------------+                 +-------------------------------+
///   | WRITE(R, Y, S_prev) |                 | WRITE_READ(R, ..., Y, S_prev) |--> mixed [, S], R'
///   +---------------------+                 +-------------------------------+
///             | R'
///             v
///   +---------------------+
///   | READ(R', ...)       |--> mixed [, S]
///   +---------------------+
///
/// The node has the inputs of the READ (its residual input is R) followed by Y and S_prev, and the outputs of the READ followed by R'.
/// Other consumers of the WRITE's result read R' from the merged node.
///
/// The pass fuses only when:
///   * the READ's residual input is output 0 of a WRITE (the only output of a WRITE);
///   * both have the same branch count C and hidden size D, so the merged node has one geometry;
///   * no other input of the READ depends on the WRITE's result (the merged node would feed itself);
///   * the merged node's READ and R' output shapes are compatible with the replaced nodes' shapes.
///
/// It is a ModelPass because the rewrite changes nodes outside the matched READ: the other consumers of the WRITE.
class GatedResidualWriteReadFusion : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("GatedResidualWriteReadFusion");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::intel_gpu
