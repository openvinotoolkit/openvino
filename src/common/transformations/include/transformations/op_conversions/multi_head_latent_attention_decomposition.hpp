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
 *   rows       = Slice(present_kv, [0, max(total_rows))); for batch > 1 rows >= total_rows[b] are zeroed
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

    struct KVCacheOutputs {
        ov::Output<ov::Node> present_kv;  // [B, 1, max(total, L), D]: the cache after the write
        ov::Output<ov::Node> sdpa_kv;     // [B, 1, T, D]: the rows SDPA attends over (key, and value via its window)
    };

    // Writes the S new rows of key [B, 1, S, D] into past [B, 1, L, D] (a null output when there is no past) and
    // derives the rows to attend over. past_rows and total_rows are [1] when single_batch, else [B].
    virtual KVCacheOutputs construct_kvcache(const ov::Output<ov::Node>& past,
                                             const ov::Output<ov::Node>& key,
                                             const ov::Output<ov::Node>& past_rows,
                                             const ov::Output<ov::Node>& total,
                                             const ov::Output<ov::Node>& total_rows,
                                             bool single_batch);

    // Writes key rows at [past_rows[b], past_rows[b] + S), growing the cache to max(total, L) rows first.
    ov::Output<ov::Node> write_kvcache(const ov::Output<ov::Node>& past,
                                       const ov::Output<ov::Node>& key,
                                       const ov::Output<ov::Node>& past_rows,
                                       const ov::Output<ov::Node>& total,
                                       bool single_batch);

    // Additive mask [B | 1, 1, S, T]: -inf where key j >= min(past_rows + i + 1, total_rows) for query row i.
    virtual ov::Output<ov::Node> make_attention_mask(const ov::Output<ov::Node>& key_pos,
                                                     const ov::Output<ov::Node>& seq_len,
                                                     const ov::Output<ov::Node>& past_rows,
                                                     const ov::Output<ov::Node>& total_rows,
                                                     const ov::element::Type& type,
                                                     bool single_batch);

    virtual ov::Output<ov::Node> make_sdpa(const ov::Output<ov::Node>& query,
                                           const ov::Output<ov::Node>& key,
                                           const ov::Output<ov::Node>& value,
                                           const ov::Output<ov::Node>& mask,
                                           float scale);

    // Override just the device op when Q, K, V, mask and scale use the common precision policy.
    virtual ov::Output<ov::Node> create_sdpa(const ov::OutputVector& inputs, bool causal);

private:
    ov::Output<ov::Node> sequence_length(const ov::Output<ov::Node>& tensor, int64_t axis, bool scalar);
};
