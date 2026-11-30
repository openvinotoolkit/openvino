// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Feeds the static fp8 activation quantization of a model (a decomposed FakeConvert) to a native f8 x f8
 * FullyConnectedCompressed, or drops it in favour of the runtime (dynamic) quantization of the FC.
 *
 * Matched pattern, a decomposed FakeConvert with scalar scale s, optionally followed by scalar Multiplies (e.g. the
 * scale-down of ActivationsScaling) and float Converts, with d = (1 / s) * <product of the scalar Multiplies>:
 *
 *   x -> Multiply(s) -> Clamp -> Convert(f8) -> Convert(f8 -> T) -> Multiply(1 / s) [-> Multiply(c)] -> FC(fp8 W)
 *
 * Static (useStaticScale = true): the fp8 tensor goes directly to the FC, the dequantization moves after it
 *   (and the bias, if any, is divided by d):
 *
 *   x -> Multiply(s) -> Clamp -> Convert(f8) -> FC(fp8 W, bias / d) -> Multiply(d)
 *
 * Dynamic (useStaticScale = false): the static quantization is removed, the FC quantizes its src at runtime:
 *
 *   x -> Multiply(s * d) -> FC(fp8 W)          (no Multiply when s * d == 1)
 */
class Fp8ActivationQuantizationFC : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("Fp8ActivationQuantizationFC");
    explicit Fp8ActivationQuantizationFC(bool useStaticScale);
};

}  // namespace ov::intel_cpu
