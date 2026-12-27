// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/op/op.hpp"

namespace ov::op::internal {

/// \brief DeepSeek-V4 key/value compressor with a functional carry state.
///
/// Every complete block of `ratio` consecutive tokens is pooled per channel with softmax(score)
/// weights over the block. Tokens of an incomplete block are returned as the carry and prepended on
/// the next call.
/// Inputs: kv [B, T, D], score [B, T, D], positions [B, T] (i32, contiguous), carry [B, C, 2 * D]
/// (kv | score of the C < ratio carried tokens).
/// Outputs: rows [B, R, D] with R = (C + T) / ratio, row_positions [B, R] (i32, the position of the
/// first token of each block), carry [B, (C + T) % ratio, 2 * D].
class OPENVINO_API DSV4Compressor : public Op {
public:
    OPENVINO_OP("DSV4Compressor");

    DSV4Compressor() = default;
    DSV4Compressor(const OutputVector& inputs, int64_t ratio);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;

    int64_t get_ratio() const {
        return m_ratio;
    }

private:
    int64_t m_ratio = 2;
};

/// \brief Paged form of DSV4Compressor.
///
/// Inputs: kv [N, D], score [N, D], past_lens [S], subsequence_begins [S + 1], block_indices,
/// block_indices_begins [S + 1] (all i32), compress_cache (backend-owned, written in place with the
/// kv | score of every new token). Positions are past_lens[s] + t.
/// Outputs: rows [R, D] of the blocks completed by this call, in sequence order, and row_positions [R].
class OPENVINO_API PagedDSV4Compressor : public Op {
public:
    OPENVINO_OP("PagedDSV4Compressor");

    PagedDSV4Compressor() = default;
    PagedDSV4Compressor(const OutputVector& inputs, int64_t ratio);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;

    int64_t get_ratio() const {
        return m_ratio;
    }

private:
    int64_t m_ratio = 2;
};

}  // namespace ov::op::internal
