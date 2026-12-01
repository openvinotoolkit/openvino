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

// Lowers MultiHeadLatentAttention to a single-KV-head ScaledDotProductAttention over the latent cache:
// K is the cache row and V is its [v_offset, v_offset + v_head_size) channel view (no duplicated value cache).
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
