// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/graph_rewrite.hpp"

namespace ov::intel_gpu {

/**
 * @brief Horizontally merges parallel FullyConnectedCompressed nodes sharing one dynamic input.
 *
 * Concatenates weights, decompression scales, optional zero points, and optional biases along the
 * output-channel (N) axis and splits the merged output back with a VariadicSplit:
 *
 *   Before:                              After:
 *
 *          Input                                Input
 *         /  |  \                                 |
 *       FC0 FC1 [FC2]                       FusedFC([N0+N1+...])
 *        |   |    |                               |
 *     [Add][Add][Add]  (optional bias)       [Multiply]  (hoisted matching scalar)
 *        |   |    |                               |
 *     [Mul][Mul][Mul]  (optional scalar)    VariadicSplit
 *                                            /    |    \
 *
 * Fusion applies when all sibling FCs share compatible attributes (static 2D constant weights,
 * matching K, weight dtype, output_type, transpose flags, and non-GNK layout) and either:
 *  - 3 parallel FCs (default, e.g. QKV projections);
 *  - 2 parallel FCs when @p fuse_mlp_swiglu is true (non-XMX cldnn FC+SwiGLU or TernOCL int2);
 *  - 2 parallel FCs when @p fuse_2fc_gated_mlp is true (XMX/oneDNN GPUs) and the pair forms a
 *    GLUFusion-compatible gated MLP (Multiply(Swish/Gelu(gate), up), optionally preceded by
 *    absorbable bias Adds and matching hoistable scalar Multiplies) with equal N and rank <= 5.
 *
 * When @p evict_folded_weights is true, hints the OS to evict file-backed weight/scale/zp/bias
 * Constants after constant-folding the concatenated tensors.
 */
class FullyConnectedHorizontalFusion : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("FullyConnectedHorizontalFusion");
    FullyConnectedHorizontalFusion(bool fuse_mlp_swiglu = false,
                                   bool evict_folded_weights = false,
                                   bool fuse_2fc_gated_mlp = false);
};

}  // namespace ov::intel_gpu
