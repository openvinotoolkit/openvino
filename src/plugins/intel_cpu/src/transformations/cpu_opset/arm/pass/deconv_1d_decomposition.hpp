// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Decompose 1D ConvolutionBackpropData (3D tensors) into ACL-optimized 2D operations
 *
 * Matches v1::ConvolutionBackpropData with rank 3 data and weights, with or without output_shape.
 *
 * Before:
 *
 *    +----------------+    +-------------------+
 *    | Input[N,C,L]   |    | Weights[C,C',K]   |
 *    +--------+-------+    +---------+---------+
 *             |                      |
 *        +----v----------------------v-----+
 *        | ConvolutionBackpropData1D       |
 *        | (stride, pad, dilation)         |
 *        +----------------+----------------+
 *                         |
 *                +--------v----------+
 *                | Output[N,C',L']   |
 *                +-------------------+
 *
 * After:
 *
 *    +----------------+    +-------------------+
 *    | Input[N,C,L]   |    | Weights[C,C',K]   |
 *    +--------+-------+    +---------+---------+
 *             |                      |
 *      +------v--------+      +------v--------+
 *      | Reshape to 4D |      | Reshape to 4D |
 *      | [N,C,L,1]     |      | [C,C',K,1]    |
 *      +------+--------+      +------+--------+
 *             |                      |
 *             |               +------v--------+
 *             |               | Transpose     |
 *             |               | [C',C,K,1]    |
 *             |               +------+--------+
 *             |                      |
 *             |               +------v--------+
 *             |               | Reverse K     |
 *             |               +------+--------+
 *             |                      |
 *      +------v--------+             |
 *      | ScatterUpdate |             |
 *      | (if stride>1) |             |
 *      +------+--------+             |
 *             |                      |
 *      +------v--------+             |
 *      | Pad           |             |
 *      | (adds or      |             |
 *      |  crops)       |             |
 *      +------+--------+             |
 *             |                      |
 *        +----v----------------------v-----+
 *        | Convolution2D                   |
 *        | (stride=1, pad=0, dilation)     |
 *        +----------------+----------------+
 *                         |
 *                  +------v--------+
 *                  | Reshape to 3D |
 *                  | [N,C',L']     |
 *                  +------+--------+
 *                         |
 *                  +------v--------+
 *                  | Slice         |
 *                  | (if L' may    |
 *                  |  be 0)        |
 *                  +------+--------+
 *                         |
 *                +--------v----------+
 *                | Output[N,C',L']   |
 *                +-------------------+
 *
 * This transformation enables ACL optimization for 1D deconvolution by converting
 * it into supported 2D operations. The upsampling is done via ScatterUpdate to
 * insert zeros between input elements when stride > 1.
 *
 * The output is full[begin : begin + L'], where full is the unpadded transposed convolution. begin and L' come from
 * the pads, or from output_shape when it is given.
 *
 * The pattern rejects the node, which then stays a ConvolutionBackpropData, if:
 *  - data or weights don't have rank 3;
 *  - a pad is outside (-2^30, 2^30), or a stride, dilation or output_padding outside [0, 2^30);
 *  - |pads_begin| + |pads_end| + output_padding reaches 2^30;
 *  - (L - 1) * stride + 1 + (K - 1) * dilation reaches 2^30, with a dynamic L or K counted as 1;
 *  - there is no output_shape, L and K are static and the pads make L' negative. Compiling such a node fails.
 *
 * The callback fails compilation for a constant output_shape outside [0, 2^30). This is not left to the pattern,
 * because the ConvolutionBackpropData node would then try to allocate that output.
 *
 * The inserted nodes fail the inference for:
 *  - a non-constant output_shape outside [0, 2^30) (the last 32 values below 2^30 are rejected too);
 *  - a non-constant output_shape without exactly one element;
 *  - pads that make L' negative for the current input.
 *
 * The limits are 2^30 and not INT32_MAX because the decomposition computes in i32 and adds two such values
 * (unpadded length + padding, begin + L'). A dynamic L or K is not checked at inference, so sizes derived from it can
 * overflow once the unpadded length reaches 2^30. N * C is not checked either. output_shape is checked as the
 * deconvolution gets it: the plugin lowers i64 to i32 before this pass, so a non-constant value that doesn't fit in i32
 * is checked after it wraps.
 */
class Deconv1DDecomposition : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("Deconv1DDecomposition");
    Deconv1DDecomposition();
};

}  // namespace ov::intel_cpu
