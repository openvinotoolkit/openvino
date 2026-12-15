// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <optional>

#include "openvino/core/node.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Static fp8 quantization of the src done inside a native f8 x f8 FC: q = fp8_rne_satfinite(src * scale) of
 * the given fp8 type, the matmul result is multiplied by dequantScale. Kept in the FC rt_info as a string, so it
 * survives the model cache. Only the native fp8 FC executor applies it: the FC src is the unquantized x, so the FC
 * must not lose it (FullyConnected::canFuse keeps the output of such an FC out of fp8, which that executor rejects).
 */
struct Fp8StaticSrcQuantization {
    ov::element::Type type;
    float scale;
    float dequantScale;
};

void setFp8StaticSrcQuantization(const std::shared_ptr<ov::Node>& fc, const Fp8StaticSrcQuantization& quantization);
std::optional<Fp8StaticSrcQuantization> getFp8StaticSrcQuantization(const std::shared_ptr<const ov::Node>& fc);

/**
 * @brief Feeds the static fp8 activation quantization of a model (a decomposed FakeConvert) to a native f8 x f8
 * FullyConnectedCompressed, or drops it in favour of the runtime (dynamic) quantization of the FC.
 *
 * Matched pattern, a decomposed FakeConvert with scalar scale s, optionally followed by scalar Multiplies (e.g. the
 * scale-down of ActivationsScaling) and float Converts, with d = (1 / s) * <product of the scalar Multiplies>:
 *
 *   x -> Multiply(s) -> Clamp -> Convert(f8) -> Convert(f8 -> T) -> Multiply(1 / s) [-> Multiply(c)] -> FC(fp8 W)
 *
 * Static (useStaticScale = true): the static quantization moves into the FC, which keeps the scales in its rt_info
 *   (Fp8StaticSrcQuantization: the multiplier s and dequantScale d), so the scalar chain is not executed at all:
 *
 *   x -> FC(fp8 W, bias)
 *
 * Dynamic (useStaticScale = false, or s / d not representable in f32): the static quantization is removed, the FC
 *   quantizes its src at runtime:
 *
 *   x -> Multiply(s * d) -> FC(fp8 W)          (no Multiply when s * d == 1 up to the src precision)
 *
 * The Clamp of a decomposed FakeConvert is the fp8 range, i.e. the saturation done by the quantization of the FC. A
 * Clamp inside the fp8 range (lo, hi) also clips outliers: it stays on x as Clamp(x, lo / s, hi / s), for s > 0, in
 * both modes. A Clamp beyond the fp8 range is not matched.
 *
 * A not shared Slice / StridedSlice between the chain and the FC stays on the unquantized src (x -> Slice -> FC).
 */
class Fp8ActivationQuantizationFC : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("Fp8ActivationQuantizationFC");
    explicit Fp8ActivationQuantizationFC(bool useStaticScale);
};

}  // namespace ov::intel_cpu
