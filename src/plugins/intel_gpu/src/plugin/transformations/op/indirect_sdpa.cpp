// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/indirect_sdpa.hpp"
#include "openvino/core/partial_shape.hpp"

namespace ov::intel_gpu::op {

IndirectSDPA::IndirectSDPA(const OutputVector& data_inputs,
                           const ov::Output<Node>& beam_table,
                           const bool is_causal,
                           const int64_t indirect_axis,
                           const std::vector<int64_t>& order_q,
                           const std::vector<int64_t>& order_k,
                           const std::vector<int64_t>& order_v,
                           const std::vector<int64_t>& order_out,
                           const ov::element::Type output_type,
                           const CausalMaskAlignment causal_mask_alignment,
                           const int64_t sliding_window_size)
    : ov::intel_gpu::op::SDPA(data_inputs, is_causal, order_q, order_k, order_v, order_out, output_type, causal_mask_alignment, sliding_window_size),
      m_indirect_axis(indirect_axis) {
    auto beam_table_idx = data_inputs.size();
    set_argument(beam_table_idx, beam_table);
    validate_and_infer_types();
}

IndirectSDPA::IndirectSDPA(const OutputVector& data_inputs,
                           const ov::Output<Node>& beam_table,
                           const bool is_causal,
                           const int64_t indirect_axis,
                           const std::vector<int64_t>& order_q,
                           const std::vector<int64_t>& order_k,
                           const std::vector<int64_t>& order_v,
                           const std::vector<int64_t>& order_out,
                           const QuantizationAttribute& quantization_attribute,
                           const ov::element::Type output_type,
                           const CausalMaskAlignment causal_mask_alignment,
                           const int64_t sliding_window_size)
    : ov::intel_gpu::op::SDPA(data_inputs,
                              is_causal,
                              order_q,
                              order_k,
                              order_v,
                              order_out,
                              quantization_attribute,
                              output_type,
                              causal_mask_alignment,
                              sliding_window_size),
      m_indirect_axis(indirect_axis) {
    auto beam_table_idx = data_inputs.size();
    set_argument(beam_table_idx, beam_table);
    validate_and_infer_types();
}

std::shared_ptr<ov::Node> IndirectSDPA::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);

    // Exclude beam_table input
    OutputVector data_inputs(new_args.begin(), new_args.end() - 1);

    if (m_compressed) {
        return std::make_shared<IndirectSDPA>(data_inputs,
                                              new_args.back(),
                                              m_is_causal,
                                              m_indirect_axis,
                                              m_order_q,
                                              m_order_k,
                                              m_order_v,
                                              m_order_out,
                                              m_quantization_attrs,
                                              m_output_type,
                                              m_causal_mask_alignment,
                                              m_sliding_window_size);
    }
    return std::make_shared<IndirectSDPA>(data_inputs,
                                          new_args.back(),
                                          m_is_causal,
                                          m_indirect_axis,
                                          m_order_q,
                                          m_order_k,
                                          m_order_v,
                                          m_order_out,
                                          m_output_type,
                                          m_causal_mask_alignment,
                                          m_sliding_window_size);
}

void IndirectSDPA::validate_and_infer_types() {
    const auto input_size = get_input_size();

    const auto compression_inputs = get_compression_inputs_num();
    NODE_VALIDATION_CHECK(this,
                          input_size >= 4 + compression_inputs && input_size <= 7 + compression_inputs,
                          "Number of inputs is incorrect. Current value is: ",
                          input_size,
                          ", expected 4, 5, 6 or 7 data+beam_table inputs and ",
                          compression_inputs,
                          " KV-cache compression related inputs");

    std::vector<ov::PartialShape> input_shapes;
    for (size_t i = 0; i < input_size - 1; i++) {
        input_shapes.push_back(get_input_partial_shape(i));
    }

    auto out_shapes = shape_infer(this,
                                  input_shapes,
                                  m_order_q,
                                  m_order_k,
                                  m_order_v,
                                  m_order_out);

    auto output_type = m_output_type == ov::element::dynamic ? get_input_element_type(0) : m_output_type;
    set_output_type(0, output_type, out_shapes[0]);
}

bool IndirectSDPA::visit_attributes(ov::AttributeVisitor &visitor) {
    SDPA::visit_attributes(visitor);
    visitor.on_attribute("indirect_axis", m_indirect_axis);
    return true;
}

}  // namespace ov::intel_gpu::op
