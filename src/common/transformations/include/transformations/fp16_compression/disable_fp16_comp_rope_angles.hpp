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
 * up to 1 rad from position 2048 and cos/sin are meaningless beyond a few thousand positions. Float positions (the
 * LTX-Video and Flux grids, diffusion timesteps, Fourier features) are quantized in the same way.
 * MarkSugraphsToKeepInMixedPrecision, run inside ConvertPrecision, does not reach these angles: the positions are a
 * Parameter or an integer Range, and none of the nodes below is one of its seeds.
 *
 *     int positions                 float positions
 *           │                             │
 *   ┌───────┴──────┐                      │
 *   │ Convert(f32) │                      │
 *   └───────┬──────┘                      │
 *           └───────────────┬─────────────┘
 *               ┌───────────┴────────────┐
 *               │ shape operations       │
 *               │ (any number)           │      frequencies
 *               └───────────┬────────────┘            │
 *                           └────────────┬────────────┘
 *                        ┌───────────────┴────────────────┐
 *                        │ MatMul|Multiply|Einsum         │
 *                        │ (either order)                 │
 *                        └───────────────┬────────────────┘
 *                        ┌───────────────┴────────────────┐
 *                        │ shape operations, constant     │
 *                        │ scales/offsets, Concat         │
 *                        └───────────────┬────────────────┘
 *                               ┌────────┴────────┐
 *                            ┌──┴──┐           ┌──┴──┐
 *                            │ Sin │           │ Cos │
 *                            └──┬──┘           └──┬──┘
 *                           consumers         consumers
 *
 * The shape operations are Reshape, Unsqueeze, Squeeze, Transpose, Broadcast and Converts that keep the type. The
 * constant scales and offsets are Add, Subtract, Multiply and Divide with a Constant (e.g. 2 * pi * (coords @ G) in
 * SAM, the LTX-Video offset). A Concat is followed through each of its inputs, which must all lead to angles. The angle
 * operation is the first two-input f32 MatMul, Multiply or Einsum met going up from the Sin/Cos that is not a constant
 * scale: a Multiply with a Constant is a constant scale when its other input leads to angles, and the angle operation
 * otherwise (positions * inv_freq). The positions are integer when an input of the angle operation is a Convert of
 * integers to f32 behind shape operations, the other input being the frequencies; otherwise they are float.
 *
 * Kept in f32: the nodes from the position Convert (or from the angle operation for float positions) to the Sin/Cos,
 * and the producers of the frequencies and of float positions when their floating-point inputs come from leaves
 * (Constants, Parameters, ReadValues) through Converts, Selects, data movement (Gathers, Slices, StridedSlices, Splits,
 * VariadicSplits, Tiles, Concats, shape operations), float Ranges and elementwise operations (e.g. the long or short
 * scaling factors selected at run time by Phi-3 LongRoPE). The floating-point Constant inputs of these nodes, with
 * their decompression Converts, are kept too.
 *
 * The nodes are marked with disable_conversion(node, f32, f16). ConvertPrecision does not convert them, and
 * AlignMixedFP32FP16Types inserts the Converts at the border with the converted nodes.
 * MarkSugraphsToKeepInMixedPrecision reads only the disable_conversion(node, f16) form, so it neither propagates these
 * marks nor sees anything this pass changes: the nodes kept in f32 are its own set plus the marked nodes, and the
 * rotation of q/k keeps the precision it has without this pass. The pass changes rt_info only and reports no change.
 *
 * Applied only when:
 *  - the Sin/Cos is f32, and its input leads to angle operations with an f32 output as above;
 *  - when an angle operation it reaches has float positions (no Convert of integers to f32 on its inputs), the table
 *    root (the node reached from the input of the Sin/Cos through shape operations) feeds both a Sin and a Cos: a Sin
 *    alone of float values is an activation (e.g. Snake: x + sin(a * x)^2 / a);
 *  - the transformation callback does not reject the Sin/Cos (a rejected Sin/Cos still counts for the pair above, and
 *    the table nodes it shares with a kept Sin/Cos are kept).
 * The bodies of If, Loop and TensorIterator that allow transformations are processed as separate models, up to the
 * body Parameters, which ConvertPrecision converts with the body inputs. A MultiSubGraphOp is never marked.
 * Limitation: under f16, positions converted to float outside a body reach it already rounded to f16.
 *
 * Registration: under f16, right before ConvertPrecision with keep_precision_sensitive_in_fp32, so that no pass
 * replaces a marked node in between (the marks are not copied by copy_runtime_info). The CPU plugin also runs it under
 * bf16, for the marks only (a CPU node whose f32 -> f16 conversion is disabled keeps its original precision); the
 * passes that replace a marked node later there copy the (f32, f16) mark with copy_disabled_conversion
 * (TransposeToReshape, ConvertMatMulToFC, FullyConnectedBiasFusion, AlignMatMulInputRanks,
 * ConvertFullyConnectedToFullyConnectedCompressed) or the whole attribute (ConvertToPowerStatic).
 *
 * The GPU plugin keeps the direct Multiply -> Sin/Cos angles in f32 with
 * ov::intel_gpu::DisableFP16CompForDirectMultiplySinCos.
 */
class ov::pass::DisableFP16CompForRopeAngles : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("DisableFP16CompForRopeAngles");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};
