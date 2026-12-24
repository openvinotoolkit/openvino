// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "transformations/op_conversions/multi_head_latent_attention_decomposition.hpp"

namespace ov::intel_gpu {

class MultiHeadLatentAttentionDecomposition : public ov::pass::MultiHeadLatentAttentionDecomposition {
public:
    OPENVINO_MATCHER_PASS_RTTI("ov::intel_gpu::MultiHeadLatentAttentionDecomposition");
    explicit MultiHeadLatentAttentionDecomposition(bool enable_sdpa_optimization = true) : m_enable_sdpa_optimization(enable_sdpa_optimization) {}

protected:
    KVCacheOutputs construct_kvcache(const ov::Output<ov::Node>& past,
                                     const ov::Output<ov::Node>& key,
                                     const ov::Output<ov::Node>& past_rows,
                                     const ov::Output<ov::Node>& total,
                                     const ov::Output<ov::Node>& total_rows,
                                     bool single_batch) override;

    ov::Output<ov::Node> make_attention_mask(const ov::Output<ov::Node>& key_pos,
                                             const ov::Output<ov::Node>& seq_len,
                                             const ov::Output<ov::Node>& past_rows,
                                             const ov::Output<ov::Node>& total_rows,
                                             const ov::element::Type& type,
                                             bool single_batch) override;

    ov::Output<ov::Node> create_sdpa(const ov::OutputVector& inputs, bool causal) override;

private:
    bool m_enable_sdpa_optimization = true;
};

}  // namespace ov::intel_gpu
