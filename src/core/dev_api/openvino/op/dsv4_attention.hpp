// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"

namespace ov::op::internal {

/// \brief DeepSeek-V4 attention over a sliding window of raw keys and selected compressed rows.
///
/// One key/value head shared by all query heads; values equal keys. The query at position p attends
/// raw keys j with j <= p and p - j < window, and the compressed rows c listed in its `selected` row
/// that are visible ((c + 1) * ratio - 1 <= p), using comp[c, 0 : D]. Per head h,
///   out = sum_k softmax_k(scale * q . k_k) * k_k,
/// where the softmax denominator also includes exp(sinks[h]). ratio 0 uses raw keys only.
struct DSV4AttentionConfig {
    float scale = 1.f;
    int64_t window = 0;
    int64_t ratio = 0;
};

/// Inputs: query [B, T, H, D], kv [B, T, D], raw_cache [B, P, D] (P = position of the first query),
/// comp [B, C, W], selected [B, T, K] (i32), sinks [H], positions [B, T] (i32).
/// Outputs: out [B, T, H, D], raw_cache [B, P + T, D].
class OPENVINO_API DSV4Attention : public Op {
public:
    OPENVINO_OP("DSV4Attention");

    DSV4Attention() = default;
    DSV4Attention(const OutputVector& inputs, const DSV4AttentionConfig& config);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;

    const DSV4AttentionConfig& get_config() const {
        return m_config;
    }

private:
    DSV4AttentionConfig m_config;
};

/// \brief Paged form of DSV4Attention.
///
/// Inputs: query [N, H, D], kv [N, D], past_lens [S], subsequence_begins [S + 1], block_indices,
/// block_indices_begins [S + 1] (i32), raw_cache (backend-owned, kv is written in place),
/// comp_cache (backend-owned, ratio rows per page of tokens), new_rows [R, W] (rows completed by
/// this call, in sequence order; written to comp_cache after use when non-empty), selected [N, K]
/// (i32), sinks [H].
/// Output: out [N, H, D].
class OPENVINO_API PagedDSV4Attention : public Op {
public:
    OPENVINO_OP("PagedDSV4Attention");

    PagedDSV4Attention() = default;
    PagedDSV4Attention(const OutputVector& inputs, const DSV4AttentionConfig& config);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;

    const DSV4AttentionConfig& get_config() const {
        return m_config;
    }

private:
    DSV4AttentionConfig m_config;
};

}  // namespace ov::op::internal
