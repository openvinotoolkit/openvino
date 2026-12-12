// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "transformations/op_conversions/multi_head_latent_attention_decomposition.hpp"

namespace ov::npuw {

// Compile-time specialization plan for a single MultiHeadLatentAttention node.
// Only produced when all inputs/outputs satisfy strict wrapper-validation invariants
// (direct exclusive past Parameter or absent past, value/order-preserving length views,
// result-only or unused present output, and compatible inner capacity).
struct MLANodePlan {
    std::string op_name;
    std::string seqlens_k_param_name;
    std::optional<std::vector<int64_t>> const_seqlens_k;
    std::string total_seq_len_param_name;
    std::optional<int64_t> const_total_seq_len;
    std::optional<std::string> past_kv_param_name;
    bool has_past = false;
    bool past_is_dynamic = false;
    bool needs_past_reshape = false;
    size_t outer_past_len = 0;
    size_t batch_size = 0;
    size_t seq_len = 0;
    size_t target_capacity = 0;
};

// Returns a specialization plan for `mla` if and only if it can be safely lowered to
// fixed-capacity static form and validated before device execution; otherwise returns nullopt
// so the node remains unreshaped and retains common growing-cache semantics.
std::optional<MLANodePlan> analyze_mla_node(const std::shared_ptr<ov::op::internal::MultiHeadLatentAttention>& mla,
                                            std::optional<size_t> explicit_max_context_len,
                                            size_t default_max_context_len);

// Fixed-capacity specialization of MultiHeadLatentAttentionDecomposition for NPUW.
// Keeps present_kv and sdpa_kv statically shaped at capacity L (or S when absent),
// omitting the dynamic growth Concat and attention Slice while zeroing rows >= total_rows
// on sdpa_kv so unwritten capacity and right-padded keys cannot leak into attention.
class MultiHeadLatentAttentionDecomposition : public ov::pass::MultiHeadLatentAttentionDecomposition {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::npuw::MultiHeadLatentAttentionDecomposition");

protected:
    KVCacheOutputs construct_kvcache(const ov::Output<ov::Node>& past,
                                     const ov::Output<ov::Node>& key,
                                     const ov::Output<ov::Node>& past_rows,
                                     const ov::Output<ov::Node>& total,
                                     const ov::Output<ov::Node>& total_rows,
                                     bool single_batch) override;
};

}  // namespace ov::npuw
