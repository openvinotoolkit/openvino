// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/linear_attention.hpp"

#include <cmath>

#include "itt.hpp"
#include "linear_attention_shape_inference.hpp"
#include "openvino/op/constant.hpp"

namespace ov::op::internal {

std::ostream& operator<<(std::ostream& s, const LinearAttentionUpdateRule& rule) {
    return s << as_string(rule);
}

}  // namespace ov::op::internal

namespace ov {

template <>
OPENVINO_API EnumNames<op::internal::LinearAttentionUpdateRule>&
EnumNames<op::internal::LinearAttentionUpdateRule>::get() {
    static auto enum_names = EnumNames<op::internal::LinearAttentionUpdateRule>(
        "op::internal::LinearAttentionUpdateRule",
        {{"linear", op::internal::LinearAttentionUpdateRule::LINEAR},
         {"gated", op::internal::LinearAttentionUpdateRule::GATED},
         {"delta", op::internal::LinearAttentionUpdateRule::DELTA},
         {"gated_delta", op::internal::LinearAttentionUpdateRule::GATED_DELTA}});
    return enum_names;
}

AttributeAdapter<op::internal::LinearAttentionUpdateRule>::~AttributeAdapter() = default;

}  // namespace ov

namespace ov::op::internal {

using Inputs = LinearAttentionInputs;
using Rule = LinearAttentionUpdateRule;

LinearAttention::LinearAttention(const ov::OutputVector& args, const Config& config) : Op(args), m_config(config) {
    constructor_validate_and_infer_types();
}

bool LinearAttention::is_present(Inputs input) const {
    const auto pos = static_cast<size_t>(input);
    if (pos >= get_input_size()) {
        return false;
    }
    // Only the Shape{0} placeholder marks an absent input; an empty [B, 0, H] tensor is present.
    const auto constant = ov::as_type<const ov::op::v0::Constant>(get_input_node_ptr(pos));
    return constant == nullptr || constant->get_shape() != ov::Shape{0};
}

bool LinearAttention::has_past_state() const {
    return is_present(Inputs::PAST_STATE);
}

bool LinearAttention::has_decay() const {
    return is_present(Inputs::DECAY);
}

bool LinearAttention::has_beta() const {
    return is_present(Inputs::BETA);
}

bool LinearAttention::uses_decay() const {
    return m_config.update_rule == Rule::GATED || m_config.update_rule == Rule::GATED_DELTA;
}

bool LinearAttention::uses_beta() const {
    return m_config.update_rule == Rule::DELTA || m_config.update_rule == Rule::GATED_DELTA;
}

void LinearAttention::validate_and_infer_types() {
    OV_OP_SCOPE(LinearAttention_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this, get_input_size() == 6, "LinearAttention expects 6 inputs, got ", get_input_size());

    const auto q_heads = m_config.q_num_heads;
    const auto kv_heads = m_config.kv_num_heads;
    NODE_VALIDATION_CHECK(this,
                          q_heads > 0 && kv_heads > 0,
                          "LinearAttention requires positive q_num_heads and kv_num_heads; got ",
                          q_heads,
                          " and ",
                          kv_heads);
    NODE_VALIDATION_CHECK(this,
                          q_heads % kv_heads == 0 || kv_heads % q_heads == 0,
                          "q_num_heads (",
                          q_heads,
                          ") and kv_num_heads (",
                          kv_heads,
                          ") must divide one another");
    NODE_VALIDATION_CHECK(this,
                          std::isfinite(m_config.scale),
                          "LinearAttention scale must be finite; got ",
                          m_config.scale);
    NODE_VALIDATION_CHECK(this,
                          has_decay() == uses_decay(),
                          "`decay` must be provided exactly for the gated update rules; update_rule is ",
                          m_config.update_rule);
    NODE_VALIDATION_CHECK(this,
                          has_beta() == uses_beta(),
                          "`beta` must be provided exactly for the delta update rules; update_rule is ",
                          m_config.update_rule);

    const auto is_float = [](const element::Type& type) {
        return type.is_dynamic() || type == element::f32 || type == element::f16 || type == element::bf16;
    };

    // query, key, value, decay and beta share one type; the state type may differ (ONNX type constraint S).
    auto data_type = element::dynamic;
    const auto merge_data = [&](Inputs input, const char* name) {
        NODE_VALIDATION_CHECK(
            this,
            element::Type::merge(data_type, data_type, get_input_element_type(static_cast<size_t>(input))),
            "`",
            name,
            "` element type must match `query`");
        // The merged type can still be dynamic, so every merge re-checks the whitelist.
        NODE_VALIDATION_CHECK(this,
                              is_float(data_type),
                              "Element type of `",
                              name,
                              "` must be f32, f16 or bf16; got ",
                              data_type);
    };
    merge_data(Inputs::QUERY, "query");
    merge_data(Inputs::KEY, "key");
    merge_data(Inputs::VALUE, "value");
    if (has_decay()) {
        merge_data(Inputs::DECAY, "decay");
    }
    if (has_beta()) {
        merge_data(Inputs::BETA, "beta");
    }

    auto state_type = data_type;
    if (has_past_state()) {
        state_type = get_input_element_type(static_cast<size_t>(Inputs::PAST_STATE));
        NODE_VALIDATION_CHECK(this,
                              is_float(state_type),
                              "Element type of `past_state` must be f32, f16 or bf16; got ",
                              state_type);
    }

    const auto output_shapes = shape_infer(this, ov::util::get_node_input_partial_shapes(*this));
    set_output_type(0, data_type, output_shapes[0]);
    set_output_type(1, state_type, output_shapes[1]);
}

bool LinearAttention::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(LinearAttention_visit_attributes);
    visitor.on_attribute("q_num_heads", m_config.q_num_heads);
    visitor.on_attribute("kv_num_heads", m_config.kv_num_heads);
    visitor.on_attribute("update_rule", m_config.update_rule);
    visitor.on_attribute("scale", m_config.scale);
    return true;
}

std::shared_ptr<ov::Node> LinearAttention::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(LinearAttention_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<LinearAttention>(new_args, m_config);
}

}  // namespace ov::op::internal
