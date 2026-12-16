// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <cstddef>

#include "openvino/op/op.hpp"

namespace ov::op::internal {

// Input order matches com.microsoft.LinearAttention; new inputs are appended only.
enum class LinearAttentionInputs : size_t {
    QUERY = 0,       // [B, T, q_num_heads * dk] (mandatory)
    KEY = 1,         // [B, T, n_k * dk], n_k divides kv_num_heads (mandatory)
    VALUE = 2,       // [B, T, kv_num_heads * dv] (mandatory)
    PAST_STATE = 3,  // [B, kv_num_heads, dk, dv] (optional, an empty Constant selects a zero state)
    DECAY = 4,       // log-space decay [B, T, kv_num_heads * dk] or [B, T, kv_num_heads] (gated rules only)
    BETA = 5,        // update rate [B, T, kv_num_heads] or [B, T, 1] (delta rules only)
};

enum class LinearAttentionUpdateRule {
    LINEAR,       // S = S + k (x) v
    GATED,        // S = exp(g) S + k (x) v
    DELTA,        // S = S + beta k (x) (v - S^T k)
    GATED_DELTA,  // S = exp(g) S + beta k (x) (v - exp(g) S^T k)
};

OPENVINO_API
std::ostream& operator<<(std::ostream& s, const LinearAttentionUpdateRule& rule);

}  // namespace ov::op::internal

namespace ov {

template <>
class OPENVINO_API AttributeAdapter<op::internal::LinearAttentionUpdateRule>
    : public EnumAttributeAdapterBase<op::internal::LinearAttentionUpdateRule> {
public:
    AttributeAdapter(op::internal::LinearAttentionUpdateRule& value)
        : EnumAttributeAdapterBase<op::internal::LinearAttentionUpdateRule>(value) {}

    ~AttributeAdapter() override;

    OPENVINO_RTTI("AttributeAdapter<ov::op::internal::LinearAttentionUpdateRule>");
};

}  // namespace ov

namespace ov::op::internal {

// Recurrent linear attention: per kv head a [dk, dv] state is decayed, updated with k (x) v (or the delta rule)
// for every token, and read out as scale * q^T S. Query heads share kv states in groups (GQA), or kv heads share
// query heads (inverse GQA, output per kv head); key heads may be shared by several kv heads.
// Outputs: [B, T, max(q_num_heads, kv_num_heads) * dv] and the final state [B, kv_num_heads, dk, dv].
// Internal operation: decomposed to existing ops by LinearAttentionDecomposition in CommonOptimizations.
class OPENVINO_API LinearAttention : public Op {
public:
    OPENVINO_OP("LinearAttention");

    struct Config {
        int64_t q_num_heads = 0;
        int64_t kv_num_heads = 0;
        LinearAttentionUpdateRule update_rule = LinearAttentionUpdateRule::GATED_DELTA;
        float scale = 0.0f;  // 0 selects 1 / sqrt(dk)
    };

    LinearAttention() = default;
    LinearAttention(const ov::OutputVector& args, const Config& config);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    const Config& get_config() const {
        return m_config;
    }
    int64_t get_q_num_heads() const {
        return m_config.q_num_heads;
    }
    int64_t get_kv_num_heads() const {
        return m_config.kv_num_heads;
    }
    LinearAttentionUpdateRule get_update_rule() const {
        return m_config.update_rule;
    }
    float get_scale() const {
        return m_config.scale;
    }
    bool uses_decay() const;
    bool uses_beta() const;
    // False for an empty Constant input.
    bool has_past_state() const;
    bool has_decay() const;
    bool has_beta() const;

private:
    bool is_present(LinearAttentionInputs input) const;

    Config m_config;
};

}  // namespace ov::op::internal
