// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API DisableFP16CompForRopeAngles;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief Keeps the RoPE angles computed at run time in f32 when the model is compressed to f16.
 *
 * Decoder and encoder exports compute the rotary cos/sin inputs at run time from integer positions. In f16 the angle
 * position * inv_freq is quantized (the f16 step is 2 at 2048 and 16 at 16384), so the high-frequency angles are off by
 * up to 1 rad from position 2048 and cos/sin are meaningless beyond a few thousand positions.
 * MarkSugraphsToKeepInMixedPrecision, run inside ConvertPrecision, does not reach these
 * angles: the positions are a Parameter or an integer Range, and none of the nodes below is one of its seeds.
 *
 * Before:
 *
 *     int positions
 *           │
 *   ┌───────┴──────┐
 *   │ Convert(f32) │
 *   └───────┬──────┘
 *   ┌───────┴──────┐
 *   │ Broadcast    │
 *   │ (optional)   │
 *   └───────┬──────┘
 *   ┌───────┴───────────┐
 *   │ Reshape|Unsqueeze │      f32 frequencies
 *   │ (optional)        │             │
 *   └───────┬───────────┘             │
 *           └───────────┬─────────────┘
 *               ┌───────┴─────────┐
 *               │ MatMul|Multiply │
 *               │ (either order)  │
 *               └───────┬─────────┘
 *               ┌───────┴────────┐
 *               │ Reshape        │
 *               │ (optional)     │
 *               └───────┬────────┘
 *               ┌───────┴────────┐
 *               │ Transpose      │
 *               │ (optional)     │
 *               └───────┬────────┘
 *               ┌───────┴────────┐
 *               │ Concat(x, x)   │
 *               │ (optional)     │
 *               └───────┬────────┘
 *              ┌────────┴────────┐
 *           ┌──┴──┐           ┌──┴──┐
 *           │ Sin │           │ Cos │
 *           └──┬──┘           └──┬──┘
 *          consumers         consumers
 *
 * After: the nodes from the position Convert to Sin/Cos are marked with disable_conversion(f16), and a Convert that
 * keeps the type, marked as a precision boundary, is inserted between each of Sin/Cos and each of its consumers:
 *
 *           ┌──┴──┐                     ┌──┴──┐
 *           │ Sin │                     │ Cos │
 *           └──┬──┘                     └──┬──┘
 *       ┌──────┴───────┐            ┌──────┴───────┐
 *       │ Convert(f32) │ ...        │ Convert(f32) │ ...   (one per consumer)
 *       └──────┬───────┘            └──────┬───────┘
 *          consumer                     consumer
 *
 * The inserted Converts stop the downward propagation of the marks, so the rotation of q/k, the fused RoPE and SDPA
 * keep the inference precision. The upward propagation of the marks goes through a precision boundary: a consumer that
 * ConvertPrecision keeps in f32 (e.g. 1 / Maximum(1 - cos, eps)) reads the f32 cos/sin through its own Convert, and
 * the other consumers are not reached. Inside ConvertPrecision, AlignMixedFP32FP16Types inserts a Convert, f32 -> f16
 * after the conversion, between Sin/Cos and each unmarked boundary; the boundaries become no-op Converts, which
 * ConvertPrecision removes at the top level.
 *
 * The producers of the frequencies are marked with the chain when their floating-point inputs come from Constants only
 * (e.g. the long or short scaling factors selected at run time by Phi-3 LongRoPE), as the upward propagation of the
 * marks stops at a Select or a Gather. The Constants themselves are left to that propagation. The producers are left
 * out, and only the chain is marked, when the bounded walk meets another operation or a producer other than a Constant
 * has a consumer outside of the matched chains and their producers.
 *
 * Applied only when:
 *  - the position Convert converts an integer output of a non-Constant node to f32;
 *  - the frequencies and the Sin/Cos are f32;
 *  - the Concat, if any, concatenates the same angles twice;
 *  - the angles (or their Concat) feed both a Sin and a Cos;
 *  - every node of the chain, apart from Sin/Cos, has only consumers that belong to a matched chain (or ShapeOf
 *    consumers); a chain that shares nodes with a rejected chain is rejected too;
 *  - the transformation callback does not reject the Sin/Cos.
 * No Convert is inserted in front of a Result, a Convert or a consumer already kept in f32.
 *
 * The bodies of If, Loop and TensorIterator that allow transformations are processed as separate models: a chain is
 * matched only when it lies entirely in one body. A frequency input that enters a body as a body Parameter is converted
 * to f16 with the body inputs by ConvertPrecision, so only its product with the positions is kept in f32. In a body,
 * ConvertPrecision does not remove the inserted Converts: they are left to EliminateConvert.
 *
 * The pass reports a change only when it inserts a boundary Convert: the marks are rt_info.
 *
 * A ModelPass rather than a MatcherPass: the chains matched on the whole model are filtered together (a chain is kept
 * only if the consumers of its nodes belong to the matched chains, to a fixpoint) before anything is marked, and the
 * Converts are inserted after the Sin/Cos, i.e. after the match root.
 *
 * The GPU plugin keeps the direct Multiply -> Sin/Cos angles (float inputs) in f32 with
 * ov::intel_gpu::DisableFP16CompForDirectMultiplySinCos, with the same disable_conversion(f16) marks, and
 * https://github.com/openvinotoolkit/openvino/pull/38368 proposes a similar boundary for it (one untagged Convert per
 * Sin/Cos, plus a restore pass). The two passes should be merged into one common pass.
 */
class ov::pass::DisableFP16CompForRopeAngles : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("DisableFP16CompForRopeAngles");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};
