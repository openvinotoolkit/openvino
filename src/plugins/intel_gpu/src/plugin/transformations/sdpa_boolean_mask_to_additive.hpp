// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"

namespace ov::intel_gpu {

/// @brief Turns a boolean SDPA attention mask into the additive mask the GPU kernels consume.
///
/// The pass changes the following graph:
///
///     ScaledDotProductAttention(Q, K, V, mask:boolean[, scale[, sink]])
///
/// to:
///
///     ScaledDotProductAttention(Q, K, V, Select(mask, 0, -inf)[, scale[, sink]])
///
/// The SDPA kernels add the mask to the scores, so an additive mask keeps the node fused, while a
/// boolean mask makes the plugin decompose the node into MatMul + SoftMax + Add.
/// The replacement mask is created in the scores precision, which is what the kernels read.
///
/// Applied when:
///  - the mask input (4th) is boolean with static rank 2 or more;
///  - the scores (output) type is f16 or bf16, the only precisions the kernels keep the node fused for;
///  - the op is non-causal, because a causal SDPA applies the causal mask in the kernel and its
///    mask input is a placeholder;
///  - the mask does not broadcast the scores beyond the query rows (or batch dims), since the output shape is taken from the query;
///  - a scale input (5th), if any, is a Constant with positive values whose f32 inverse is finite, since the kernels divide the mask by the scale;
///  - a sink input (6th), if any, is f16 with static shape {1,H,1,1} for a rank-4 query with H heads.
class SDPABooleanMaskToAdditive : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("SDPABooleanMaskToAdditive");
    SDPABooleanMaskToAdditive();
};

}  // namespace ov::intel_gpu
