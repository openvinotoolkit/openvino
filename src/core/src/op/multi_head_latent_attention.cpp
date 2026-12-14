// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/multi_head_latent_attention.hpp"

#include <algorithm>
#include <limits>

#include "itt.hpp"
#include "multi_head_latent_attention_shape_inference.hpp"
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

    check_integral(Inputs::SEQLENS_K, "seqlens_k");
    check_integral(Inputs::TOTAL_SEQUENCE_LENGTH, "total_sequence_length");

    if (has_past()) {
        NODE_VALIDATION_CHECK(this,
                              element::Type::merge(kv_type, kv_type, get_input_element_type(port(Inputs::PAST_KV))),
                              "`past_kv` element type must match `query`");
        check_data_type();
    }

    const auto output_shapes = shape_infer(this, ov::util::get_node_input_partial_shapes(*this));
    set_output_type(0, kv_type, output_shapes[0]);
    set_output_type(1, kv_type, output_shapes[1]);
    set_input_is_relevant_to_shape(port(Inputs::TOTAL_SEQUENCE_LENGTH));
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
