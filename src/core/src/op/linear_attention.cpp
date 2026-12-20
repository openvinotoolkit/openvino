// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/linear_attention.hpp"

#include <cmath>

#include "itt.hpp"
#include "linear_attention_shape_inference.hpp"
#include "openvino/op/constant.hpp"

namespace ov {

template <>
OPENVINO_API EnumNames<op::v17::LinearAttention::UpdateRule>& EnumNames<op::v17::LinearAttention::UpdateRule>::get() {
    static auto enum_names = EnumNames<op::v17::LinearAttention::UpdateRule>(
        "op::v17::LinearAttention::UpdateRule",
        {{"linear", op::v17::LinearAttention::UpdateRule::LINEAR},
         {"gated", op::v17::LinearAttention::UpdateRule::GATED},
         {"delta", op::v17::LinearAttention::UpdateRule::DELTA},
         {"gated_delta", op::v17::LinearAttention::UpdateRule::GATED_DELTA}});
    return enum_names;
}

std::ostream& operator<<(std::ostream& s, const op::v17::LinearAttention::UpdateRule& rule) {
    return s << as_string(rule);
}

AttributeAdapter<op::v17::LinearAttention::UpdateRule>::~AttributeAdapter() = default;

}  // namespace ov

namespace ov::op::v17 {

LinearAttention::LinearAttention(const OutputVector& inputs, UpdateRule update_rule, float scale)
    : Op(inputs),
      m_update_rule(update_rule),
      m_scale(scale) {
    OV_OP_SCOPE(v17_LinearAttention_LinearAttention);
    constructor_validate_and_infer_types();
}

bool LinearAttention::is_present(Inputs input) const {
    const auto pos = static_cast<size_t>(input);
    if (pos >= get_input_size()) {
        return false;
    }
    // Only the Shape{0} placeholder marks an absent input; an empty [B, 0, H] tensor is a present input.
    const auto constant = ov::as_type<const v0::Constant>(get_input_node_ptr(pos));
    return constant == nullptr || constant->get_shape() != Shape{0};
}

bool LinearAttention::uses_decay() const {
    return m_update_rule == UpdateRule::GATED || m_update_rule == UpdateRule::GATED_DELTA;
}

bool LinearAttention::uses_beta() const {
    return m_update_rule == UpdateRule::DELTA || m_update_rule == UpdateRule::GATED_DELTA;
}

void LinearAttention::validate_and_infer_types() {
    OV_OP_SCOPE(v17_LinearAttention_validate_and_infer_types);
    const auto input_size = get_input_size();
    NODE_VALIDATION_CHECK(this,
                          input_size >= 3 && input_size <= 6,
                          "LinearAttention expects 3 to 6 inputs, got ",
                          input_size);
    NODE_VALIDATION_CHECK(this, std::isfinite(m_scale), "LinearAttention scale must be finite; got ", m_scale);
    NODE_VALIDATION_CHECK(this,
                          is_present(Inputs::DECAY) == uses_decay(),
                          "`decay` must be provided exactly for the gated update rules; update_rule is ",
                          as_string(m_update_rule));
    NODE_VALIDATION_CHECK(this,
                          is_present(Inputs::BETA) == uses_beta(),
                          "`beta` must be provided exactly for the delta update rules; update_rule is ",
                          as_string(m_update_rule));

    const auto is_float = [](const element::Type& type) {
        return type.is_dynamic() || type == element::f32 || type == element::f16 || type == element::bf16;
    };

    // query, key, value, decay and beta share one type T; the state type S may differ (e.g. f32 state with f16 data).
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
    if (uses_decay()) {
        merge_data(Inputs::DECAY, "decay");
    }
    if (uses_beta()) {
        merge_data(Inputs::BETA, "beta");
    }

    auto state_type = data_type;
    if (is_present(Inputs::PAST_STATE)) {
        state_type = get_input_element_type(static_cast<size_t>(Inputs::PAST_STATE));
        NODE_VALIDATION_CHECK(this,
                              is_float(state_type),
                              "Element type of `past_state` must be f32, f16 or bf16; got ",
                              state_type);
    }

    const auto output_shapes = shape_infer(this, ov::util::get_node_input_partial_shapes(*this));
    for (const auto output : {Outputs::OUTPUT, Outputs::PRESENT_STATE, Outputs::STATES}) {
        const auto pos = static_cast<size_t>(output);
        set_output_type(pos, output == Outputs::OUTPUT ? data_type : state_type, output_shapes[pos]);
    }
}

bool LinearAttention::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(v17_LinearAttention_visit_attributes);
    visitor.on_attribute("update_rule", m_update_rule);
    visitor.on_attribute("scale", m_scale);
    return true;
}

std::shared_ptr<Node> LinearAttention::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(v17_LinearAttention_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<LinearAttention>(new_args, m_update_rule, m_scale);
}

}  // namespace ov::op::v17
