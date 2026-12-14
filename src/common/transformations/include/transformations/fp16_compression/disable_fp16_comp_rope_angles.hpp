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
 * LTX-Video and Flux grids, diffusion timesteps, Fourier features) are quantized in the same way, and so are angles
 * given as a model input (rotary_pos_emb of the Qwen2-VL vision towers exported by optimum-intel).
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
 *                        │ data movement, constant        │
 *                        │ scales/offsets, Concat,        │
 *                        │ scatters                       │
 *                        └───────────────┬────────────────┘
 *                               ┌────────┴────────┐
 *                            ┌──┴──┐           ┌──┴──┐
 *                            │ Sin │           │ Cos │
 *                            └──┬──┘           └──┬──┘
 *                           consumers         consumers
 *
 * The shape operations are Reshape, Unsqueeze, Squeeze, Transpose, Broadcast and Converts that keep the type. The data
 * movements are the shape operations, Gathers (also GatherND and GatherElements), Slices, StridedSlices, Splits,
 * VariadicSplits and Tiles, followed through their data (e.g. the Qwen2-VL vision table gathered by patch position).
 * The constant scales and offsets are Add, Subtract, Multiply and Divide with a Constant (e.g. 2 * pi * (coords @ G) in
 * SAM, the LTX-Video offset). A Concat or a scatter without reduction (ScatterUpdate, ScatterNDUpdate,
 * ScatterElementsUpdate, SliceScatter) is followed through each floating-point input, which must all lead to angles
 * (e.g. the interleaved M-RoPE of Qwen3-VL writes the height and width angles into the temporal ones). The angle
 * operation is the first two-input f32 MatMul, Multiply or Einsum met going up from the Sin/Cos that is not a constant
 * scale: a Multiply with a Constant is a constant scale when its other input leads to angles, and the angle operation
 * otherwise (positions * inv_freq). The positions are integer when an input of the angle operation is a Convert of
 * integers to f32 behind shape operations, the other input being the frequencies; otherwise they are float. An f32
 * Parameter also leads to angles, as float positions (angles given as a model input); it is not marked.
 *
 * Kept in f32: the nodes from the position Convert (or from the angle operation, or after the Parameter of angles, for
 * float positions) to the Sin/Cos, and the producers of the frequencies and of float positions when their
 * floating-point inputs come from leaves (Constants, Parameters), float Ranges or ReadValues through Converts, Selects,
 * data movement, Concats, scatters and elementwise operations (e.g. the long or short scaling factors selected at run
 * time by Phi-3 LongRoPE). The floating-point Constant inputs of these nodes, with their decompression Converts, are
 * kept too. A state read by a kept ReadValue is kept in f32 from end to end: every ReadValue of its variable with its
 * initializer (the first inference) and every Assign of its variable (the next ones) are kept with the producers of
 * their input, as above (a state initialized with 2049 reads 2048 in f16, and a state written in f16 is rounded at each
 * inference). The type of the state stays f32; a value written by a producer that is not followed is computed in f16
 * and converted to f32 at the border.
 *
 * The nodes are marked with disable_conversion(node, f32, f16). ConvertPrecision does not convert them, and
 * AlignMixedFP32FP16Types inserts the Converts at the border with the converted nodes.
 * MarkSugraphsToKeepInMixedPrecision reads only the disable_conversion(node, f16) form, so it does not propagate these
 * marks, and the copies are unmarked as the originals were (the precision sensitive and shape-only consumers still read
 * the originals): the nodes kept in f32 are its own set plus the marked nodes, and the rotation of q/k keeps the
 * precision it has without this pass.
 *
 * The other consumers of a kept node read a copy of it as it was before the pass (unmarked, unless it was already kept
 * in f32), so that ConvertPrecision converts what they read as without the pass. These are the consumers that
 * AlignMixedFP32FP16Types would read through a Convert to f16: a floating-point input, not precision sensitive, of a
 * node neither kept nor already kept in f32 (Results included). The copy is made once per node, reads the copies of its
 * copied inputs and the original of its other inputs (the kept nodes that are not copied), takes the rt_info of the
 * original (so a node already kept in f32 before the pass is copied with its mark) and the tensor names of each output
 * its consumers now read from the copy, and takes the friendly name of the original, which gets the suffix "_f32"; a
 * copied Constant shares the data. ConvertPrecision then converts the copies as without the pass: a Constant is clamped
 * to the f16 range, a Convert of integers to f16 saturates, and a Constant input stays a Constant. A run-time Convert
 * to f16 instead gives inf from 65520 (0 * 1e5 is then NaN, not 0). Not copied: the kept Sin/Cos (the f32 -> f16
 * boundary of the angles, in [-1, 1], read through the Convert to f16 of AlignMixedFP32FP16Types), Assign (a copy would
 * be a second writer of the variable) and ReadValue (a copy would be a second reader of a variable kept in f32). The
 * other consumers of a kept ReadValue, the copies included, read a Clamp of the state to the f16 range, kept in f32 and
 * followed by the Convert to f16 of AlignMixedFP32FP16Types: together the clamped conversion of ConvertPrecision bit
 * for bit, so a Constant initializer reads as without the pass (1e5 is 65504), and a state above the f16 range reads
 * 65504 where a Convert to f16 gives inf (a copy of a node already kept in f32 reads the Clamp without a Convert: the
 * f32 state in the f16 range, not rounded to f16). At the model level, a Result or a Convert (not a copy) reading a
 * kept ReadValue is marked instead: this assumes ConvertPrecision without convert_input_output_precision and
 * store_original_precision_as_rt_attribute (the CPU), which gives them the f32 state without the pass
 * (wrap_into_original_type). A consumer that reads only the shape (a ShapeOf, or data movements up to ShapeOfs only)
 * reads the original instead, and is marked so that it reads it without a Convert: its values are not used, so no table
 * is computed twice for a shape.
 *
 * A second run changes nothing: the kept nodes are the same, and their other consumers are the Clamps, the marked
 * readers or consumers already kept in f32, none of which AlignMixedFP32FP16Types reads through a Convert to f16 (the
 * copies read copies or the Clamps, and their consumers were not kept). The pass reports a change when it copies
 * or clamps, in the model or in a body; the marks alone are rt_info and are not reported.
 *
 * Applied only when:
 *  - the Sin/Cos is f32, and its input leads to angle operations with an f32 output as above;
 *  - when it reaches float positions (an angle operation with no Convert of integers to f32 on its inputs, or a
 *    Parameter of angles), the table root (the node reached from the input of the Sin/Cos through data movement)
 *    feeds both a Sin and a Cos: a Sin alone of float values is an activation (e.g. Snake: x + sin(a * x)^2 / a);
 *  - the transformation callback does not reject the Sin/Cos (a rejected Sin/Cos still counts for the pair above, and
 *    the table nodes it shares with a kept Sin/Cos are kept).
 * The bodies of If, Loop and TensorIterator that allow transformations are processed as separate models, up to the
 * body Parameters, which ConvertPrecision converts with the body inputs (and with convert_input_output_precision, so a
 * Result or a Convert reading a kept ReadValue there reads the Clamp). A MultiSubGraphOp is never marked.
 * Limitation: under f16, positions converted to float outside a body reach it already rounded to f16.
 *
 * Registration: under f16, right before ConvertPrecision with keep_precision_sensitive_in_fp32, so that no pass
 * replaces a marked node in between (the marks are not copied by copy_runtime_info). At the model level, the readers of
 * a ReadValue above assume a ConvertPrecision without convert_input_output_precision and
 * store_original_precision_as_rt_attribute (the CPU flags). When ConvertPrecision converts the variables, it keeps the
 * type of a variable whose ReadValue or Assign has the (f32, f16) mark. The CPU plugin also runs it under bf16 with
 * marks_only, for the marks only: no ConvertPrecision to f16 follows there, the bf16 boundary cannot overflow (bf16 has
 * the exponent range of f32), and a CPU node whose f32 -> f16 conversion is disabled keeps its original precision; the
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
    /// @param marks_only  Only mark the kept nodes, without the copies for their other consumers, the Clamps of the
    ///                    ReadValues and the marks of the readers of the shape or of a ReadValue: for a pipeline that
    ///                    runs no ConvertPrecision(f32 -> f16) and AlignMixedFP32FP16Types after the pass (the CPU bf16
    ///                    path).
    explicit DisableFP16CompForRopeAngles(bool marks_only = false) : m_marks_only(marks_only) {}
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    // in_body: whether the model is the body of a MultiSubGraphOp, which ConvertPrecision converts with
    // convert_input_output_precision (see the readers of a ReadValue)
    bool run(const std::shared_ptr<ov::Model>& model, bool in_body);

    bool m_marks_only;
};
