// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/multi_head_latent_attention.hpp"
#include "openvino/pass/matcher_pass.hpp"
#include "transformations_visibility.hpp"

namespace ov {
namespace pass {

class TRANSFORMATIONS_API MultiHeadLatentAttentionDecomposition;

}  // namespace pass
}  // namespace ov

/**
 * @ingroup ov_transformation_common_api
 * @brief Lowers MultiHeadLatentAttention to a single-KV-head ScaledDotProductAttention over the latent cache.
 *
 * All heads share one cache row per token: K is the whole row and V is its [v_offset, v_offset + v_head_size)
 * channel view, so no second cache exists. Row bookkeeping follows the ORT kernel: total_rows = seqlens_k + 1, a
 * first prompt (S == total_sequence_length) starts at row 0, otherwise past_rows = total_rows - S.
 *
 * Before:
 *   query, key, past_kv, seqlens_k, total_sequence_length
 *       -> MultiHeadLatentAttention -> output, present_kv
 *
 * After:
 *   present_kv = ScatterUpdate (batch == 1) or ScatterNDUpdate (batch > 1)
 *                    (Concat(past_kv, zero tail), rows [past_rows, past_rows + S), key)
 *   rows       = Slice(present_kv, [0, total_rows)); for batch > 1 rows >= total_rows[b] are zeroed
 *   output     = Reshape(Transpose(SDPA(Transpose(Reshape(query)), rows, Slice(rows, v window), mask)))
 *
 * The mask is [B | 1, 1, S, T] with -inf where key j >= min(past_rows + i + 1, total_rows) for query row i.
 * The rewrite applies to every MultiHeadLatentAttention node; a plugin that implements the op natively disables
 * it through the transformation callback. The Concat tail is omitted when total_sequence_length is a constant
 * that fits the preallocated cache.
 */
class ov::pass::MultiHeadLatentAttentionDecomposition : public ov::pass::MatcherPass {
public:
    OPENVINO_MATCHER_PASS_RTTI("MultiHeadLatentAttentionDecomposition");
    MultiHeadLatentAttentionDecomposition();

protected:
    ov::OutputVector decompose(const std::shared_ptr<ov::op::internal::MultiHeadLatentAttention>& node);

    // Writes the S new rows of key [B, 1, S, D] into past [B, 1, L, D] at rows [past_rows[b], past_rows[b] + S),
    // padding the cache to max(total, L) rows first. past_rows is [1] when single_batch, else [B].
    virtual ov::Output<ov::Node> construct_kvcache(const ov::Output<ov::Node>& past,
                                                   const ov::Output<ov::Node>& key,
                                                   const ov::Output<ov::Node>& past_rows,
                                                   const ov::Output<ov::Node>& total,
                                                   bool single_batch);

    // Attention of query [B, N, S, D] over key [B, 1, T, D] / value [B, 1, T, Dv] with an additive mask.
    virtual ov::Output<ov::Node> make_sdpa(const ov::Output<ov::Node>& query,
                                           const ov::Output<ov::Node>& key,
                                           const ov::Output<ov::Node>& value,
                                           const ov::Output<ov::Node>& mask,
                                           float scale);
};
