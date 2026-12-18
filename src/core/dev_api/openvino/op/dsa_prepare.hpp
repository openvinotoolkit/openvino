// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "openvino/core/node.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::internal {

/// \brief Block index keys of DeepSeek-style sparse attention (DSA), pooled with a per-channel softmax gate.
///
/// The DSA counterpart of QSAPrepare-17: it feeds input 1 (`block_index_keys`) of SparseAttentionIndexer-17 and
/// keeps the same functional state interface, without normalization or rotation.
///
/// Every raw row carries the index key and its gate side by side, [key | gate] of width 2 * Di. The key of a
/// complete block is, per channel c,
///     sum_s softmax_s(gate[s][c] + pool_bias[c][s]) * key[s][c]
/// over the `key_block_size` tokens s of the block. Tokens of an incomplete block are returned as raw rows.
///
/// The op is an intermediate form: it is fused with SparseAttentionIndexer into QSAIndexer (dsa_kpool) by
/// FuseDSAIndexer and has a TEMPLATE f32 reference.
class OPENVINO_API DSAPrepare : public ov::op::Op {
public:
    OPENVINO_OP("DSAPrepare");

    /// @brief Fixed input order of the DSAPrepare op.
    struct InputIdx {
        static constexpr size_t RAW_INDEX_KEYS = 0;            ///< [N, L, 2*Di], rows [key | gate] of the new tokens
        static constexpr size_t PAST_BLOCK_INDEX_KEYS = 1;     ///< [N, Bp, Di], keys of the cached complete blocks
        static constexpr size_t KEY_LENGTH = 2;                ///< [N] or [1], valid tokens after the call (i32, i64)
        static constexpr size_t PAST_INCOMPLETE_RAW_KEYS = 3;  ///< [N, key_block_size-1, 2*Di]
        static constexpr size_t POOL_BIAS = 4;                 ///< [Di, key_block_size]

        static constexpr size_t COUNT = 5;
    };

    /// @brief Fixed output order of the DSAPrepare op.
    struct OutputIdx {
        static constexpr size_t BLOCK_INDEX_KEYS = 0;     ///< [N, max(key_length) / key_block_size, Di]
        static constexpr size_t INCOMPLETE_RAW_KEYS = 1;  ///< [N, key_block_size-1, 2*Di]

        static constexpr size_t COUNT = 2;
    };

    DSAPrepare() = default;
    DSAPrepare(const ov::OutputVector& args, int64_t key_block_size);

    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    std::vector<PartialShape> infer_output_shapes(const std::vector<PartialShape>& shapes,
                                                  const std::optional<std::vector<int64_t>>& lengths) const;

    int64_t get_key_block_size() const {
        return m_key_block_size;
    }

private:
    int64_t m_key_block_size = 0;
};

}  // namespace ov::op::internal
