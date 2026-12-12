// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief Keeps ScaledDotProductAttention in f32 when the CPU plugin infers in f16.
 *
 * The CPU plugin decomposes a stateless SDPA into MatMul(Q, K^T) -> Multiply(scale) -> Softmax -> MatMul.
 * After the f32 -> f16 conversion of the model the attention scores Q*K^T are stored in f16, and some
 * models produce scores above the f16 maximum (about 2.5e6 in the first block of DINOv3 ViT-S/16).
 * One inf in a row turns that Softmax row into NaN, and the next attention spreads it to every token.
 *
 * The pass marks the SDPA with @ref ov::disable_conversion(node, f16), so ConvertPrecision keeps it in f32
 * and puts Converts on its inputs and output. The projections around the SDPA stay in f16.
 */
class DisableFP16CompSDPA : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("DisableFP16CompSDPA");
    DisableFP16CompSDPA();
};

}  // namespace ov::intel_cpu
