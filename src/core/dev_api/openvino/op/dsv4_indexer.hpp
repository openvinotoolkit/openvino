// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"

namespace ov::op::internal {

/// \brief Selection of compressed rows by the DeepSeek-V4 lightning indexer.
///
/// Row c of the compressed cache covers tokens [c * ratio, (c + 1) * ratio) and is visible to the
/// query at position p when (c + 1) * ratio - 1 <= p. For visible rows
///   score[t, c] = sum_h weights[t, h] * relu(query[t, h] . key[c]),
/// with key[c] = comp[c, key_offset : key_offset + D_idx]. `selected` holds the rows of the top_k
/// largest scores, -1 where fewer rows are eligible.
/// Candidate modes:
/// - select: also returns the candidate_top_k blocks of candidate_block rows with the largest
///   block score (the best visible row score), the block of the newest visible row first; -1 pads.
/// - restrict: only rows of the given candidate blocks are eligible.
struct DSV4IndexerConfig {
    enum class CandidateMode { none, select, restrict };
    int64_t key_offset = 0;
    int64_t ratio = 1;
    int64_t top_k = 1;
    CandidateMode candidate_mode = CandidateMode::none;
    int64_t candidate_block = 1;
    int64_t candidate_top_k = 0;
};

/// Inputs: query [B, T, H_i, D_idx], weights [B, T, H_i], comp [B, C, W], positions [B, T] (i32),
/// candidates [B, T, K_c] (i32, restrict mode only).
/// Outputs: selected [B, T, top_k] (i32), candidates [B, T, candidate_top_k] (select mode only).
class OPENVINO_API DSV4Indexer : public Op {
public:
    OPENVINO_OP("DSV4Indexer");

    DSV4Indexer() = default;
    DSV4Indexer(const OutputVector& inputs, const DSV4IndexerConfig& config);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;

    const DSV4IndexerConfig& get_config() const {
        return m_config;
    }

private:
    DSV4IndexerConfig m_config;
};

/// \brief Paged form of DSV4Indexer.
///
/// Inputs: query [N, H_i, D_idx], weights [N, H_i], past_lens [S], subsequence_begins [S + 1],
/// block_indices, block_indices_begins [S + 1] (i32), comp_cache (backend-owned, ratio rows per
/// page of tokens), new_rows [R, W] (rows completed by this call, in sequence order, not yet in the
/// cache; may be empty), candidates [N, K_c] (i32, restrict mode only).
/// Outputs: selected [N, top_k], candidates [N, candidate_top_k] (select mode only).
class OPENVINO_API PagedDSV4Indexer : public Op {
public:
    OPENVINO_OP("PagedDSV4Indexer");

    PagedDSV4Indexer() = default;
    PagedDSV4Indexer(const OutputVector& inputs, const DSV4IndexerConfig& config);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;

    const DSV4IndexerConfig& get_config() const {
        return m_config;
    }

private:
    DSV4IndexerConfig m_config;
};

}  // namespace ov::op::internal
