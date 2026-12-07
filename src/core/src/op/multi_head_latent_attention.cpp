// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/multi_head_latent_attention.hpp"

#include <algorithm>
#include <limits>

#include "itt.hpp"
#include "openvino/core/validation_util.hpp"

namespace ov::op::internal {

using Inputs = MultiHeadLatentAttentionInputs;

MultiHeadLatentAttention::MultiHeadLatentAttention(const ov::OutputVector& args, const Config& config)
    : Op(args),
      m_config(config) {
    constructor_validate_and_infer_types();
}

bool MultiHeadLatentAttention::has_past() const {
    const auto pos = static_cast<size_t>(Inputs::PAST_KV);
    return pos < get_input_size() && !ov::util::is_empty_constant_tensor(input_value(pos));
}

void MultiHeadLatentAttention::validate_and_infer_types() {
    OV_OP_SCOPE(MultiHeadLatentAttention_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this,
                          get_input_size() == 5,
                          "MultiHeadLatentAttention expects 5 inputs, got ",
                          get_input_size());
    NODE_VALIDATION_CHECK(
        this,
        m_config.num_heads > 0 && m_config.v_head_size > 0 && m_config.v_offset >= 0 && m_config.scale > 0.0f,
        "MultiHeadLatentAttention requires num_heads, v_head_size and scale to be positive and "
        "v_offset to be non-negative");
    // Signed overflow would wrap past the later size checks.
    NODE_VALIDATION_CHECK(
        this,
        m_config.v_offset <= std::numeric_limits<int64_t>::max() - m_config.v_head_size &&
            m_config.num_heads <= std::numeric_limits<int64_t>::max() / m_config.v_head_size,
        "MultiHeadLatentAttention v_offset + v_head_size and num_heads * v_head_size must fit in int64");

    const auto port = [](Inputs input) {
        return static_cast<size_t>(input);
    };
    const auto check_rank = [&](Inputs input, std::initializer_list<Rank> ranks, const char* name) {
        const auto& rank = get_input_partial_shape(port(input)).rank();
        NODE_VALIDATION_CHECK(this,
                              rank.is_dynamic() || ov::util::is_rank_compatible_any_of(rank, ranks),
                              "Rank of `",
                              name,
                              "` input is not compatible with allowed ranks; got ",
                              rank,
                              ".");
    };
    const auto check_integral = [&](Inputs input, const char* name) {
        const auto& type = get_input_element_type(port(input));
        NODE_VALIDATION_CHECK(this,
                              type.is_dynamic() || type.is_integral_number(),
                              "Element type of `",
                              name,
                              "` input must be integral; got ",
                              type,
                              ".");
    };

    const auto& q_type = get_input_element_type(port(Inputs::QUERY));
    NODE_VALIDATION_CHECK(
        this,
        q_type.is_dynamic() || q_type == element::f32 || q_type == element::f16 || q_type == element::bf16,
        "Element type of `query` input must be f32, f16 or bf16; got ",
        q_type,
        ".");
    auto kv_type = q_type;
    NODE_VALIDATION_CHECK(this,
                          element::Type::merge(kv_type, kv_type, get_input_element_type(port(Inputs::KEY))),
                          "`key` element type must match `query`");
    // The merged type can still be dynamic here, so every later merge re-checks the whitelist.
    const auto check_data_type = [&] {
        NODE_VALIDATION_CHECK(
            this,
            kv_type.is_dynamic() || kv_type == element::f32 || kv_type == element::f16 || kv_type == element::bf16,
            "Element type of `query`, `key` and `past_kv` must be f32, f16 or bf16; got ",
            kv_type,
            ".");
    };
    check_data_type();

    check_rank(Inputs::QUERY, {3}, "query");
    check_rank(Inputs::KEY, {3}, "key");
    check_rank(Inputs::SEQLENS_K, {1}, "seqlens_k");
    check_rank(Inputs::TOTAL_SEQUENCE_LENGTH, {0, 1}, "total_sequence_length");
    const auto& total_ps = get_input_partial_shape(port(Inputs::TOTAL_SEQUENCE_LENGTH));
    NODE_VALIDATION_CHECK(
        this,
        total_ps.rank().is_dynamic() || total_ps.rank().get_length() == 0 || total_ps[0].compatible(1),
        "`total_sequence_length` must be a scalar or hold one element; got shape ",
        total_ps,
        ".");
    check_integral(Inputs::SEQLENS_K, "seqlens_k");
    check_integral(Inputs::TOTAL_SEQUENCE_LENGTH, "total_sequence_length");

    const auto& q_ps = get_input_partial_shape(port(Inputs::QUERY));
    const auto& k_ps = get_input_partial_shape(port(Inputs::KEY));
    Dimension batch = Dimension::dynamic(), seq_len = Dimension::dynamic(), head_size = Dimension::dynamic();
    if (q_ps.rank().is_static()) {
        batch = q_ps[0];
        seq_len = q_ps[1];
        if (q_ps[2].is_static()) {
            NODE_VALIDATION_CHECK(this,
                                  q_ps[2].get_length() % m_config.num_heads == 0,
                                  "`query` hidden size (",
                                  q_ps[2],
                                  ") must be divisible by num_heads (",
                                  m_config.num_heads,
                                  ")");
            head_size = q_ps[2].get_length() / m_config.num_heads;
        }
    }
    if (k_ps.rank().is_static()) {
        NODE_VALIDATION_CHECK(this,
                              Dimension::merge(batch, batch, k_ps[0]) && Dimension::merge(seq_len, seq_len, k_ps[1]) &&
                                  Dimension::merge(head_size, head_size, k_ps[2]),
                              "`key` shape ",
                              k_ps,
                              " must be [batch, sequence_length, head_size] of `query` ",
                              q_ps);
    }

    const auto& seqlens_ps = get_input_partial_shape(port(Inputs::SEQLENS_K));
    if (seqlens_ps.rank().is_static()) {
        NODE_VALIDATION_CHECK(this,
                              Dimension::merge(batch, batch, seqlens_ps[0]),
                              "`seqlens_k` shape ",
                              seqlens_ps,
                              " must hold one length per batch entry of `query` ",
                              q_ps);
    }

    Dimension past_len = 0;
    if (has_past()) {
        check_rank(Inputs::PAST_KV, {4}, "past_kv");
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(kv_type, kv_type, get_input_element_type(port(Inputs::PAST_KV))),
                              "`past_kv` element type must match `query`");
        check_data_type();
        const auto& past_ps = get_input_partial_shape(port(Inputs::PAST_KV));
        past_len = Dimension::dynamic();
        if (past_ps.rank().is_static()) {
            NODE_VALIDATION_CHECK(this,
                                  Dimension::merge(batch, batch, past_ps[0]) && past_ps[1].compatible(1) &&
                                      Dimension::merge(head_size, head_size, past_ps[3]),
                                  "`past_kv` shape ",
                                  past_ps,
                                  " must be [batch, 1, past_sequence_length, head_size]");
            past_len = past_ps[2];
        }
    }

    if (head_size.is_static()) {
        NODE_VALIDATION_CHECK(this,
                              m_config.v_offset + m_config.v_head_size <= head_size.get_length(),
                              "v_offset + v_head_size (",
                              m_config.v_offset + m_config.v_head_size,
                              ") must not exceed head_size (",
                              head_size,
                              ")");
    }

    // present length is max(total_sequence_length, past length); a growing cache grows by exactly S.
    Dimension present_len;
    const auto total_const = ov::util::get_constant_from_source(input_value(port(Inputs::TOTAL_SEQUENCE_LENGTH)));
    if (past_len.is_static() && past_len.get_length() == 0) {
        present_len = seq_len;
    } else if (total_const && past_len.is_static()) {
        const auto total = total_const->cast_vector<int64_t>().at(0);
        NODE_VALIDATION_CHECK(
            this,
            total <= past_len.get_length() || seq_len.is_dynamic() || Dimension(total).compatible(past_len + seq_len),
            "total_sequence_length (",
            total,
            ") must equal past_sequence_length + sequence_length when it exceeds the cache");
        present_len = std::max(total, past_len.get_length());
    } else if (past_len.is_static() && seq_len.is_static()) {
        present_len = Dimension(past_len.get_length(), (past_len + seq_len).get_max_length());
    } else {
        present_len = Dimension::dynamic();
    }

    const auto out_hidden = Dimension(m_config.num_heads * m_config.v_head_size);
    set_output_type(0, kv_type, PartialShape{batch, seq_len, out_hidden});
    set_output_type(1, kv_type, PartialShape{batch, 1, present_len, head_size});
}

bool MultiHeadLatentAttention::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(MultiHeadLatentAttention_visit_attributes);
    visitor.on_attribute("num_heads", m_config.num_heads);
    visitor.on_attribute("scale", m_config.scale);
    visitor.on_attribute("v_head_size", m_config.v_head_size);
    visitor.on_attribute("v_offset", m_config.v_offset);
    return true;
}

std::shared_ptr<ov::Node> MultiHeadLatentAttention::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(MultiHeadLatentAttention_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<MultiHeadLatentAttention>(new_args, m_config);
}

}  // namespace ov::op::internal
