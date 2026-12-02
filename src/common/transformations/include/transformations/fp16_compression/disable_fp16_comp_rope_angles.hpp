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
 * MarkSugraphsToKeepInMixedPrecision, run inside ConvertPrecision, does not reach these
 * angles: the positions are a Parameter or an integer Range, and none of the nodes below is one of its seeds.
 *
 * Before:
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
 * operation is the first f32 MatMul, Multiply or Einsum met going up from the Sin/Cos that is not a constant scale: a
 * Multiply with a Constant is a constant scale when its other input leads to angles, and the angle operation otherwise
 * (positions * inv_freq). The positions are
 * integer when an input of the angle operation is a Convert of integers to f32 behind shape operations, the other
 * input being the frequencies; otherwise they are float.
 *
 * After: the nodes from the position Convert (or from the angle operation for float positions) to Sin/Cos are marked
 * with disable_conversion(f16), and a Convert that keeps the type, marked as a precision boundary, is inserted between
 * each marked node and each of its consumers that is not marked, e.g. after Sin/Cos:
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
 * keep the inference precision, as do the other consumers of the positions or of the frequencies. The upward
 * propagation of the marks goes through a precision boundary: a consumer that ConvertPrecision keeps in f32 (e.g.
 * 1 / Maximum(1 - cos, eps)) reads the f32 cos/sin through its own Convert, and the other consumers are not reached.
 * Inside ConvertPrecision, AlignMixedFP32FP16Types inserts a Convert, f32 -> f16 after the conversion, between a marked
 * node and each unmarked boundary; the boundaries become no-op Converts, which ConvertPrecision removes at the top
 * level.
 *
 * The producers of the frequencies, and of float positions, are marked with the chain when their floating-point inputs
 * come from leaves only, as the upward propagation of the marks stops at a Select or a Gather (e.g. the long or short
 * scaling factors selected at run time by Phi-3 LongRoPE). The walk goes through Converts, Selects, Gathers (their
 * data input), Concats, shape and elementwise operations. A Convert of integers is marked and ends the walk. The
 * leaves are not marked by the pass: Constants and their decompression Converts (left to the upward propagation, which
 * keeps them in f32: a large Constant table gathered to build the frequencies would stay f32 too), Parameters,
 * ReadValues, precision boundaries and float Ranges (marked by MarkFloatingPointRange). The producers of an input are
 * left out, and only the chain is marked, when the walk meets another operation.
 *
 * Every other floating-point producer of a marked node, i.e. an operation of the network such as a LayerNorm feeding
 * the angle MatMul of float positions, is read through a Convert that keeps the type and is not marked: the upward
 * propagation of the marks stops at a Convert that does not read a Constant, so that it does not go up to the residual
 * stream of the network. The producers that get none are the marked ones (by this pass or before it), those kept in
 * f32 from a float Range (see below), Constants (kept in f32 with their consumer by that propagation), Converts, and
 * the producers that propagation does not go up to (propagates_marks_up), e.g. Parameters, ReadValues or MatMuls.
 * A producer marked later, inside ConvertPrecision (e.g. by MarkDivWithEps on a decomposed RMSNorm feeding float
 * positions), then reads f32 -> f16 -> f32 through its Convert, as the downward propagation stops at a Convert; no such
 * model is known.
 *
 * Applied only when:
 *  - the Sin/Cos is f32, and its input leads to angle operations with an f32 output as above;
 *  - with float positions only (no Convert of integers to f32 on an input of an angle operation), the table root
 *    (the node reached from the input of the Sin/Cos through shape operations) feeds both a Sin and a Cos: a Sin alone
 *    of float values is an activation (e.g. Snake: x + sin(a * x)^2 / a);
 *  - the transformation callback does not reject the Sin/Cos.
 * No boundary is inserted in front of a consumer already kept in f32 or that the downward propagation of the marks
 * does not reach (propagates_marks_down), e.g. a Result, a Convert, a ShapeOf or a MatMul, nor after a node that
 * MarkSugraphsToKeepInMixedPrecision keeps in f32 from a float Range, as computed with the rules of
 * MarkFloatingPointRange (is_floating_point_range, propagates_range_path: the Range, the producers of its inputs and
 * the range path) and of the downward propagation (propagates_marks_down), e.g. torch.arange(dtype=float) * inv_freq ->
 * Sin/Cos, or a length feeding both a Range and the angles: that propagation keeps the rotation of q/k in f32 as
 * without this pass, and the chain itself is still marked (e.g. integer positions with frequencies computed from a
 * float Range).
 *
 * The bodies of If, Loop and TensorIterator that allow transformations are processed as separate models: a chain is
 * matched in the body that holds the Sin/Cos, up to the body Parameters. A body Parameter is converted to f16 with the
 * body inputs by ConvertPrecision, so integer positions converted to f32 outside of a body are float positions there,
 * already rounded to f16. In a body, ConvertPrecision does not remove the inserted Converts: they are left to
 * EliminateConvert.
 *
 * The pass reports a change only when it inserts a Convert: the marks are rt_info.
 *
 * A ModelPass rather than a MatcherPass: the chains are collected on the whole model before anything is marked, so
 * that a node shared by several chains is not bounded, and the Converts are inserted after the Sin/Cos, i.e. after
 * the match root.
 *
 * With bound_marks = false, the pass only marks the chains. The CPU plugin runs it so under bf16 inference, late in
 * its pipeline. A CPU node built from an operation whose conversion to f16 is disabled keeps its original precision,
 * and Graph::EnforceInferencePrecision skips such a node: all its ports stay f32, and nothing propagates the mark, so
 * only the marked nodes stay f32 (a disabled f32 -> bf16 conversion would instead seed an f32 region growing up to the
 * nearest nodes it executes in bf16 for performance, e.g. MatMul, Convolution, RoPE or attention, the rotation of q/k
 * included). MarkRopeInputsToKeepInMixedPrecision and DisableBF16CompForLtxVideoRopePattern use the same mark under
 * bf16. The marks are not copied by copy_runtime_info: the late run marks again the nodes that replace marked ones
 * earlier in the pipeline (e.g. EinsumDecomposition, ConvertBroadcast3), and ConvertMatMulToFC,
 * FullyConnectedBiasFusion, AlignMatMulInputRanks, TransposeToReshape and ConvertToPowerStatic, which run later, copy
 * them to the nodes that replace a marked one with copy_disabled_conversions.
 *
 * The GPU plugin keeps the direct Multiply -> Sin/Cos angles (float inputs) in f32 with
 * ov::intel_gpu::DisableFP16CompForDirectMultiplySinCos, with the same disable_conversion(f16) marks, and
 * https://github.com/openvinotoolkit/openvino/pull/38368 proposes a similar boundary for it (one untagged Convert per
 * Sin/Cos, plus a restore pass). The two passes should be merged into one common pass.
 */
class ov::pass::DisableFP16CompForRopeAngles : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("DisableFP16CompForRopeAngles");
    /// @param bound_marks inserts the Converts that bound the marks, needed when ConvertPrecision propagates them
    explicit DisableFP16CompForRopeAngles(bool bound_marks = true);
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    bool m_bound_marks;
};
