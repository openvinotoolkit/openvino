// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

/*
 * Description:
 *     FallbackUnsupportedLPConvToFloat detects quantized Convolution patterns with
 *     Convolution -> Multiply -> Add -> (Swish) -> FakeQuantize that cannot execute as int8.
 *
 *     The pass fires when either:
 *       1. The Convolution activation comes from a Subtract with a zero point that ACL cannot fuse.
 *          A 4D convolution with a uniform u8 zero point and u8 input and output remains in int8
 *          when there is no Swish.
 *       2. There is no Subtract, and the FakeQuantize output precision differs from the activation precision.
 *
 *     The pass moves DQ scaling from Convolution output path to Convolution weights:
 *     post-conv DQ Multiply is removed, and equivalent scaling is applied on weights
 *     before Convolution.
 *     This avoids fp16 overflow on large post-conv values that would otherwise be scaled
 *     in the output path.
 *
 * Before (case 1 - Subtract on activation):
 *
 *  +--------+     +----------+
 *  |Convert | --> | Subtract | (zero-point)    +---------------+
 *  +--------+     +-----+----+                 | Weights (i8)  |
 *                       |                      +-------+-------+
 *                       +----------+-----------+
 *                                  |
 *                            +-----v------+
 *                            | Convolution |
 *                            +------+------+
 *                                   |
 *                                   v
 *                            +-------------+
 *                            |  Multiply   |
 *                            +------+------+
 *                                   |
 *                                   v
 *                            +-------------+
 *                            |     Add     |
 *                            +------+------+
 *                                   |
 *                                   v
 *                            +-------------+
 *                            | FakeQuantize|
 *                            +------+------+
 *                                   |
 *                                   v
 *                            +-------------+
 *                            |   Result    |
 *                            +-------------+
 *
 * Before (case 2 - type mismatch, no Subtract):
 *
 * +--------------+      +---------------+
 * | Input (u8/i8)|      | Weights (i8)  |
 * +------+-------+      +-------+-------+
 *        |                      |
 *        +----------+-----------+
 *                   |
 *             +-----v------+
 *             | Convolution |
 *             +------+------+
 *                    |
 *                    v
 *             +-------------+
 *             |  Multiply   |
 *             +------+------+
 *                    |
 *                    v
 *             +-------------+
 *             |     Add     |
 *             +------+------+
 *                    |
 *                    v
 *             +-------------+
 *             | FakeQuantize|  (output precision != Conv activation precision)
 *             +------+------+
 *                    |
 *                    v
 *             +-------------+
 *             |   Result    |
 *             +-------------+
 *
 * After:
 *
 * +--------------+      +----------------+                             +--------------+
 * | Input (u8/i8)| ---> | Convert (T)    | --------------------------> |              |
 * +--------------+      +----------------+                             | Convolution  |
 *                                                                      |              |
 * +---------------+      +----------------+      +------------------+  | (T act,      |
 * | Weights (i8)  | ---> | Convert (T)    | ---> |     Multiply     |->| scaled T     |
 * +---------------+      +----------------+      +--------+---------+  | weights)     |
 *                                                         ^            +------+-------+
 *                                                         |                   |
 * +--------------+      +----------------+      +---------+--------+          v
 * | DQ Scales    | ---> | Convert (T)    | ---> |    Reshape       |   +------+------+
 * +--------------+      +----------------+      +------------------+   |     Add     |
 *                                                                      +------+------+
 *                                                                             |
 *                                                                             v
 *                                                                      +------+------+
 *                                                                      | FakeQuantize|
 *                                                                      +------+------+
 *                                                                             |
 *                                                                             v
 *                                                                      +------+------+
 *                                                                      |   Result    |
 *                                                                      +-------------+
 *
 * Note:
 *     T is the floating Add output type: f16 or f32. Convert(T) is inserted only
 *     when needed; the type-relaxed Conv output is also set to T to avoid reference
 *     execution for mixed f16 inputs and f32 output. Activation Subtract is preserved;
 *     optional Swish remains between Add and FakeQuantize.
 */

namespace ov::intel_cpu {

class FallbackUnsupportedLPConvToFloat : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FallbackUnsupportedLPConvToFloat");
    FallbackUnsupportedLPConvToFloat();
};

}  // namespace ov::intel_cpu
