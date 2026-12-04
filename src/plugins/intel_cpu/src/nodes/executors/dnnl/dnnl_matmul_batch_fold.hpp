// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <oneapi/dnnl/dnnl.hpp>
#include <optional>

namespace ov::intel_cpu {

/**
 * @brief MatMul memory descriptors after their batch dimensions were folded: [B, M, K] x [B, K, N] -> [B, M, N] (or
 * [B, N, K] weights when transposed, [B, K, M] src when transposed), with B = 1 for a tensor that broadcasts.
 */
struct MatMulBatchFold {
    dnnl::memory::desc src;
    dnnl::memory::desc wei;
    dnnl::memory::desc dst;
};

/**
 * @brief Rewrites a MatMul with more than four dimensions, or with a partial batch broadcast, as an equivalent
 * MatMul with at most one batch dimension, over the same memory.
 *
 * Each batch dimension is classified by which inputs carry it: both (equal sizes), only src (weights broadcast)
 * or only weights (src broadcast). Size-1 dimensions are dropped. Trailing src-only dimensions are folded into M,
 * which needs a non-transposed src: [..., G, M, K] x [..., 1, K, N] becomes [..., G * M, K] x [..., K, N]; when
 * they cannot be (transposed src, or a gap before M in src or dst), they must form the whole batch. The remaining
 * dimensions must then all have the same class and are merged into one.
 *
 * Grouped-query attention produces this pattern: [B, Hk, G, M, K] x [B, Hk, 1, K, N] becomes
 * [B * Hk, G * M, K] x [B * Hk, K, N], which oneDNN's ACL matmul accepts while it rejects the original problem.
 *
 * @param src plain (strided) descriptor of the first input as stored in memory: [..., M, K], or [..., K, M] when
 * transposeA is set.
 * @param wei plain descriptor of the second input, same rank: [..., K, N], or [..., N, K] when transposed (the fold
 * keeps its last two dims as they are).
 * @param dst plain descriptor of the output, same rank: [..., M, N].
 * @param transposeA whether src is stored transposed; trailing src-only axes are then not folded into M, which is no
 * longer adjacent to them, and are merged as a batch only when they form the whole batch.
 * @return the folded descriptors, or std::nullopt when the problem has at most four dimensions and no partial
 * broadcast (nothing to do), or when it cannot be folded without copying data (layout, strides, dynamic or zero
 * dimensions, or a broadcast pattern no single batch dimension can express). The folded descriptors keep the
 * offsets of the original ones.
 */
std::optional<MatMulBatchFold> foldMatMulBatchDims(const dnnl::memory::desc& src,
                                                   const dnnl::memory::desc& wei,
                                                   const dnnl::memory::desc& dst,
                                                   bool transposeA);

}  // namespace ov::intel_cpu
