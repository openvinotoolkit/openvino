// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API SplitSDPAConcatFusion;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief Fuses attention computed separately on N equal sequence chunks into one batched SDPA.
 *
 *   Q, K, V  -> Split/VariadicSplit(seq axis, N equal chunks)
 *   chunk i  -> SDPA_i(q_i, k_i, v_i[, mask, scale, sink]) -> [Transpose_i] -> Concat(seq axis)
 *
 * is replaced with
 *
 *   Reshape + Transpose(Q|K|V -> [N, prod(batch), L, E]) -> SDPA -> Transpose + Reshape -> consumers of Concat
 *
 * The chunks become the SDPA batch dimension, so the result is exact. The Transposes sit next to the SDPA,
 * where the GPU plugin folds them into the kernel; a head transpose that produced Q|K|V is absorbed.
 * Shapes must be static; the mask and sink (if any) must be shared by all chunks and have unit dims before
 * the last two, so they broadcast over the fused batch (the sink must also have rank 4, and a causal SDPA
 * ignores its mask).
 */
class ov::pass::SplitSDPAConcatFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("SplitSDPAConcatFusion");
    SplitSDPAConcatFusion();
};
