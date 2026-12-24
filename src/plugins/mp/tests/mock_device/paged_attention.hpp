// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/op.hpp"
#include "openvino/runtime/attention_cache.hpp"

namespace ov::test::mp_mock {

/// Tokens per block of the KV cache.
inline constexpr size_t cache_block_size = 16;

/// KV heads and head sizes of one paged attention.
struct HeadLayout {
    size_t k_heads = 0;
    size_t k_head_size = 0;
    size_t v_heads = 0;
    size_t v_head_size = 0;
};

/// Settles the cache inputs of the paged attentions of `model`: `precision`, [blocks, heads, block size, head size].
void settle_caches(ov::Model& model, const ov::element::Type& precision);

/// The KV cache group of `model` after settle_caches(), empty without paged attention.
std::vector<ov::AttentionCache::GroupInfo> cache_groups(const ov::Model& model);

/// Replaces the paged attentions of `model` with PagedAttentionOp.
void bind_paged_attention(ov::Model& model);

/// Paged attention over the cache tensors the caller allocates: writes the keys and values of the new tokens into
/// their blocks, then attends causally over everything the sequence has cached.
class PagedAttentionOp : public ov::op::Op {
public:
    OPENVINO_OP("PagedAttentionOp", "mp_mock");

    PagedAttentionOp() = default;
    /// `inputs`: query, key, value, key cache, value cache, past lens, subsequence begins, block indices,
    /// block indices begins, scale, sliding window, alibi slopes.
    PagedAttentionOp(const ov::OutputVector& inputs, const HeadLayout& layout, bool write_cache);

    void validate_and_infer_types() override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& inputs) const override;
    bool evaluate(ov::TensorVector& outputs, const ov::TensorVector& inputs) const override;
    bool has_evaluate() const override;

private:
    HeadLayout m_layout;
    bool m_write_cache = true;
};

}  // namespace ov::test::mp_mock
