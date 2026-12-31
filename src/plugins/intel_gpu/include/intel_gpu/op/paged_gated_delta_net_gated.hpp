// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

/// \brief ov::op::internal::PagedGatedDeltaNet that computes its gate and beta from the raw projections a and b:
/// gate = gate_scale * softplus(a + gate_bias) and beta = sigmoid(b), so they need no kernels of their own.
///
/// Inputs: those of PagedGatedDeltaNet with a at the gate input (4) and b at the beta input (5), then
///   11: gate_bias  num_v_heads values on the last axis ([num_v_heads], or with leading axes of 1)
///   12: gate_scale num_v_heads values on the last axis
/// a, b, gate_bias and gate_scale have the type of query, key and value.
///
/// With fused_norm the op also applies the gated RMS norm of the linear attention layer to its output o of each value head:
/// out = o * rsqrt(mean(o^2) + norm_eps) * norm_gamma * sigmoid(z), the norm taken over the head size. Two more inputs:
///   13: norm_gamma head_size values on the last axis ([head_size], or with leading axes of 1)
///   14: z          [tokens, ..., num_v_heads * head_size] (a view of a wider projection is read through its pitch and offset)
class PagedGatedDeltaNetGated : public ov::op::Op {
public:
    OPENVINO_OP("PagedGatedDeltaNetGated", "gpu_opset");

    PagedGatedDeltaNetGated() = default;
    PagedGatedDeltaNetGated(const ov::OutputVector& args,
                            bool use_qk_l2norm,
                            float q_l2_norm_eps,
                            float k_l2_norm_eps,
                            bool fused_norm = false,
                            float norm_eps = 1e-6F);

    void validate_and_infer_types() override;
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;
    bool visit_attributes(ov::AttributeVisitor& visitor) override;

    bool get_use_qk_l2norm() const {
        return m_use_qk_l2norm;
    }
    float get_q_l2_norm_eps() const {
        return m_q_l2_norm_eps;
    }
    float get_k_l2_norm_eps() const {
        return m_k_l2_norm_eps;
    }
    bool get_fused_norm() const {
        return m_fused_norm;
    }
    float get_norm_eps() const {
        return m_norm_eps;
    }

private:
    bool m_use_qk_l2norm = false;
    float m_q_l2_norm_eps = 1e-6F;
    float m_k_l2_norm_eps = 1e-6F;
    bool m_fused_norm = false;
    float m_norm_eps = 1e-6F;
};

}  // namespace ov::intel_gpu::op
