// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/backward_graph_rewrite.hpp"
#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

// rt_info key that L2NormToRMSLastAxis sets on the RMS with f16 inference precision; DisableFP16CompForL2NormRMS reads
// and erases it.
inline constexpr const char* fused_l2_norm_key = "fused_l2_norm";

/**
 * @brief Fuses an L2 normalization over the last axis, as ONNX LpNormalization(p=2) decomposes it, into
 * ov::op::internal::RMS.
 *
 * Over N elements ReduceSum = N * ReduceMean, so
 *     x / Sqrt(ReduceSum(x^2) + eps) * gamma == RMS(x, gamma / sqrt(N), eps / N).
 * RMSFusion does not take this form: it looks for ReduceMean and requires gamma to be a Constant, while here gamma
 * may be computed at run time (e.g. a dequantized weight fed as a model input).
 *
 * Before:                                           After:
 *
 *     x ──────────────┬──────┐                          x      gamma
 *     │ [Convert]     │      │                          │        │
 *   Power(2)          │      │                          │   Multiply(1/sqrt(N))
 *     │               │      │                          │        │
 *   ReduceSum(-1, keep_dims) │                          └───┬────┘
 *     │               │      │                             RMS(eps / N, axis = -1)
 *   Add(eps)          │      │
 *     │               │      │
 *   Sqrt              │      │
 *     └─────► Divide ◄┘      │
 *               │            │
 *            Multiply ◄── gamma
 *               │
 *           [Convert]   (absorbed only when it is the sole consumer; RMS then writes its type)
 *
 * Applied when:
 *  - the reduction is over the last axis of a rank <= 5 input (the GPU RMS kernel has bfyx/bfzyx implementations
 *    only) and that axis is static, since N goes into gamma and eps;
 *  - N / 8 <= max_work_group_size, the limit RMSFusion applies on GPU (one work group per row);
 *  - gamma has a static shape {..., 1, N} with no more dims than x, so it scales the normalized axis only;
 *  - eps is a uniform Constant within the finite f32 range and every binary eltwise op uses numpy auto_broadcast.
 * With f16 inference precision (before an f32 -> f16 ConvertPrecision), x^2 must have no other consumer (an FP32 mark
 * on the RMS could not reach a Power that stays), and the RMS is tagged in rt_info (fused_l2_norm_key) for
 * DisableFP16CompForL2NormRMS.
 */
class L2NormToRMSLastAxis : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("L2NormToRMSLastAxis");
    explicit L2NormToRMSLastAxis(size_t max_work_group_size, const ov::element::Type& inference_precision = ov::element::dynamic);
};

/**
 * @brief Fuses an L2 normalization over the channel axis, as torch's F.normalize(x, dim=1) followed by an affine
 * scale exports it into ov::op::internal::RMS on axis 1.
 *
 * With C channels ||x||_2 = sqrt(C) * rms(x) and max(||x||_2, eps) = sqrt(C * max(mean(x^2), eps^2 / C)), so
 *     x / max(||x||_2, eps) * s * gamma ~= RMS(x, s * gamma / sqrt(C), eps^2 / C, axis = 1).
 * The only difference is how eps enters (a floor instead of an addend): the results differ by a relative
 * ~eps^2 / (2 ||x||_2^2), which matters only for ||x||_2 near eps or below it (with torch's default eps = 1e-12, an
 * error above 5e-5 needs ||x||_2 below ~1e-10); ||x||_2 == 0 gives 0 either way. A negative or infinite eps is
 * left alone.
 * This replaces the reduction + several full-tensor eltwise ops with one kernel that reads x once.
 *
 * Before:                                                  After:
 *
 *     x ─────────────────────────────┐                         x      [s] [gamma]
 *     │                              │                         │        │    │
 *   ReduceL2(axis 1, keep_dims)      │                         │    gamma' = Broadcast(Reshape(
 *     │                              │                         │      1/sqrt(C) [* s] [* gamma], [-1]), {C})
 *   Clamp(eps, clip)                 │                         │        │   (constant-folded when possible)
 *     | Maximum(eps) -> [Minimum(clip)]                        └───┬────┘
 *     │                              │                            RMS(eps^2 / C, axis = 1)
 *   [Broadcast]                      │
 *     │                              │
 *     └──────────► Divide(x, norm) ◄─┘   | Multiply(x, Power(norm, -1))
 *                    │
 *                 [Multiply(s)]          s:     scalar or per-channel
 *                    │
 *                 [Multiply(gamma)]      gamma: scalar or per-channel, not necessarily a Constant
 *                    │
 *                 [Add(0)]               all-zero Constant
 *
 * [..] marks optional nodes; Constants may sit behind a (decompression) Convert.
 *
 * Applied when:
 *  - x has rank 4 or 5 (RMS maps axis 1 to the GPU feature axis for those ranks only) and a static channel
 *    dimension C (it goes into gamma and eps); other dimensions may be dynamic;
 *  - the reduction is over axis 1 only, with keep_dims, and every matched node but the last feeds nothing else
 *    (otherwise it would stay alive next to RMS);
 *  - eps is a scalar;
 *  - the clip, if any, is not below the largest finite value of the element type it is applied in, so it cannot
 *    change a finite result (f16, bf16 and f32 only);
 *  - every binary eltwise op of the chain uses numpy auto_broadcast;
 *  - per-channel factors broadcast along axis 1 only and no op of the chain changes the shape of x.
 */
class L2NormToRMSChannelAxis : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("L2NormToRMSChannelAxis");
    L2NormToRMSChannelAxis();
};

/**
 * @brief Runs L2NormToRMSLastAxis and L2NormToRMSChannelAxis bottom-up: both patterns end in optional nodes, and
 * backward traversal reaches the outermost of them first, so the longest chain is fused.
 * Registered before an f32 -> f16 ConvertPrecision, followed by DisableFP16CompForL2NormRMS
 * (disable_fp16_comp_l2_norm_rms.hpp). Channel-axis RMS stay
 * unmarked, also for a bare Maximum floor that MarkDivWithEps would keep in FP32: the GPU RMS kernels accumulate in f32
 * and the output is bounded by gamma.
 */
class L2NormToRMS : public ov::pass::BackwardGraphRewrite {
public:
    OPENVINO_GRAPH_REWRITE_RTTI("L2NormToRMS");
    explicit L2NormToRMS(size_t max_work_group_size, const ov::element::Type& inference_precision = ov::element::dynamic) {
        add_matcher<L2NormToRMSLastAxis>(max_work_group_size, inference_precision);
        add_matcher<L2NormToRMSChannelAxis>();
    }
};

}  // namespace ov::intel_gpu
