// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "intel_gpu/op/sdpa.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/op.hpp"

namespace ov::intel_gpu::op {

class IndirectSDPA : public ov::intel_gpu::op::SDPA {
public:
    OPENVINO_OP("IndirectSDPA", "gpu_opset", ov::intel_gpu::op::SDPA);

    IndirectSDPA() = default;

    IndirectSDPA(const OutputVector& data_inputs,
                 const ov::Output<Node>& beam_table,
                 bool is_causal,
                 int64_t indirect_axis,
                 const std::vector<int64_t>& order_q,
                 const std::vector<int64_t>& order_k,
                 const std::vector<int64_t>& order_v,
                 const std::vector<int64_t>& order_out,
                 ov::element::Type output_type = ov::element::dynamic,
                 CausalMaskAlignment causal_mask_alignment = CausalMaskAlignment::UPPER_LEFT,
                 int64_t sliding_window_size = 0);

    IndirectSDPA(const OutputVector& data_inputs,
                 const ov::Output<Node>& beam_table,
                 bool is_causal,
                 int64_t indirect_axis,
                 const std::vector<int64_t>& order_q,
                 const std::vector<int64_t>& order_k,
                 const std::vector<int64_t>& order_v,
                 const std::vector<int64_t>& order_out,
                 const QuantizationAttribute& quantization_attribute,
                 ov::element::Type output_type = ov::element::dynamic,
                 CausalMaskAlignment causal_mask_alignment = CausalMaskAlignment::UPPER_LEFT,
                 int64_t sliding_window_size = 0);

    bool visit_attributes(ov::AttributeVisitor &visitor) override;
    void validate_and_infer_types() override;

    std::shared_ptr<Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;

    ov::element::Type get_output_type() const { return m_output_type; }

    int64_t get_indirect_axis() const { return m_indirect_axis; }

    using ov::intel_gpu::op::SDPA::default_order;

protected:
    int64_t m_indirect_axis = -1;
};

}   // namespace ov::intel_gpu::op
