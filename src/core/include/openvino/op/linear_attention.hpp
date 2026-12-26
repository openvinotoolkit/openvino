// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <ostream>

#include "openvino/core/attribute_adapter.hpp"
#include "openvino/op/op.hpp"

namespace ov::op::v17 {
/// \brief LinearAttention - recurrent linear attention for prefill and autoregressive decoding.
///
/// Every value head keeps a [dk, dv] state. Tokens are processed in order: the state is decayed by exp(decay)
/// (gated rules), the value is replaced by beta * (v - D^T k) (delta rules), the state is updated with k (x) v and
/// read out as scale * q^T S. Heads are derived from the input shapes: key heads are shared by adjacent value heads,
/// query heads and value heads are shared in adjacent groups (GQA when Hq > Hv, otherwise one output per value head).
/// The recurrence is computed in f32. Absent optional inputs are omitted or passed as a Constant of Shape{0}.
///
/// \ingroup ov_ops_cpp_api
class OPENVINO_API LinearAttention : public Op {
public:
    OPENVINO_OP("LinearAttention", "opset17", Op);

    /// \brief State update rule.
    enum class UpdateRule {
        LINEAR,       ///< S = S + k (x) v
        GATED,        ///< S = exp(g) S + k (x) v
        DELTA,        ///< S = S + k (x) beta (v - S^T k)
        GATED_DELTA,  ///< S = exp(g) S + k (x) beta (v - (exp(g) S)^T k)
    };

    /// \brief Input positions (match the ONNX LinearAttention input order). New inputs are only appended.
    enum class Inputs : size_t {
        QUERY = 0,       ///< [B, T, Hq, dk]
        KEY = 1,         ///< [B, T, Hk, dk]
        VALUE = 2,       ///< [B, T, Hv, dv]
        PAST_STATE = 3,  ///< [B, Hv, dk, dv], optional: zeros of the query type
        DECAY = 4,       ///< [B, T, Hv] or [B, T, Hv, dk], log-space, gated rules only
        BETA = 5,        ///< [B, T, Hv] or [B, T, 1], delta rules only
    };

    /// \brief Output positions.
    enum class Outputs : size_t {
        OUTPUT = 0,         ///< [B, T, max(Hq, Hv), dv]
        PRESENT_STATE = 1,  ///< [B, Hv, dk, dv]
        STATES = 2,         ///< [B, T, Hv, dk, dv], the state after every token
    };

    LinearAttention() = default;

    /// \brief Constructs a LinearAttention operation.
    ///
    /// \param inputs      query, key, value and optionally past_state, decay and beta (see Inputs). An absent
    ///                    optional input before a present one is a Constant of Shape{0}.
    /// \param update_rule State update rule; decay is required exactly for the gated rules, beta for the delta rules.
    /// \param scale       Readout scale; 0 selects 1 / sqrt(dk).
    LinearAttention(const OutputVector& inputs, UpdateRule update_rule = UpdateRule::GATED_DELTA, float scale = 0.0f);

    void validate_and_infer_types() override;
    bool visit_attributes(AttributeVisitor& visitor) override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;

    UpdateRule get_update_rule() const {
        return m_update_rule;
    }
    void set_update_rule(UpdateRule update_rule) {
        m_update_rule = update_rule;
    }
    float get_scale() const {
        return m_scale;
    }
    void set_scale(float scale) {
        m_scale = scale;
    }

    /// \brief True for the gated rules, which read decay.
    bool uses_decay() const;
    /// \brief True for the delta rules, which read beta.
    bool uses_beta() const;
    /// \brief False when the input is not connected or is a Constant of Shape{0}.
    bool is_present(Inputs input) const;

private:
    UpdateRule m_update_rule = UpdateRule::GATED_DELTA;
    float m_scale = 0.0f;
};
}  // namespace ov::op::v17

namespace ov {
OPENVINO_API
std::ostream& operator<<(std::ostream& s, const op::v17::LinearAttention::UpdateRule& rule);

template <>
class OPENVINO_API AttributeAdapter<op::v17::LinearAttention::UpdateRule>
    : public EnumAttributeAdapterBase<op::v17::LinearAttention::UpdateRule> {
public:
    AttributeAdapter(op::v17::LinearAttention::UpdateRule& value)
        : EnumAttributeAdapterBase<op::v17::LinearAttention::UpdateRule>(value) {}

    ~AttributeAdapter() override;

    OPENVINO_RTTI("AttributeAdapter<ov::op::v17::LinearAttention::UpdateRule>");
};
}  // namespace ov
