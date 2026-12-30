// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cstddef>

#include "openvino/op/op.hpp"

namespace ov::op::internal {

// Input order matches com.microsoft.MultiHeadLatentAttention; new inputs are appended only.
enum class MultiHeadLatentAttentionInputs : size_t {
    QUERY = 0,                  // [B, S, num_heads * head_size], absorbed and rotated (mandatory)
    KEY = 1,                    // [B, S, head_size], new latent rows, rotated (mandatory)
    PAST_KV = 2,                // [B, 1, L, head_size] latent cache (optional, an empty Constant when absent)
    SEQLENS_K = 3,              // [B], total valid rows minus one (mandatory)
    TOTAL_SEQUENCE_LENGTH = 4,  // scalar or [1], max(past + new) over the batch (mandatory)
};

// Absorbed multi-head latent attention (DeepSeek MLA): all heads attend causally over one shared latent cache row;
// the key is the whole row and the value is row[v_offset : v_offset + v_head_size].
// Internal operation: decomposed to existing ops by MultiHeadLatentAttentionDecomposition in CommonOptimizations.
class OPENVINO_API MultiHeadLatentAttention : public Op {
public:
    OPENVINO_OP("MultiHeadLatentAttention");

    struct Config {
        int64_t num_heads = 0;
        int64_t v_head_size = 0;
        int64_t v_offset = 0;
        float scale = 0.0f;
    };

    MultiHeadLatentAttention() = default;
    MultiHeadLatentAttention(const ov::OutputVector& args, const Config& config);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    const Config& get_config() const {
        return m_config;
    }
    int64_t get_num_heads() const {
        return m_config.num_heads;
    }
    int64_t get_v_head_size() const {
        return m_config.v_head_size;
    }
    int64_t get_v_offset() const {
        return m_config.v_offset;
    }
    float get_scale() const {
        return m_config.scale;
    }
    // False when past_kv is an empty Constant (first prompt without a cache).
    bool has_past() const;

private:
    Config m_config;
};

}  // namespace ov::op::internal
