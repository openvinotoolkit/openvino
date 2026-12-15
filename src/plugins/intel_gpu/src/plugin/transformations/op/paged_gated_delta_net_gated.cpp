// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/op/paged_gated_delta_net_gated.hpp"

#include "openvino/core/validation_util.hpp"
#include "paged_gated_delta_net_shape_inference.hpp"

namespace ov::intel_gpu::op {

PagedGatedDeltaNetGated::PagedGatedDeltaNetGated(const ov::OutputVector& args, bool use_qk_l2norm, float q_l2_norm_eps, float k_l2_norm_eps)
    : ov::op::Op(args),
      m_use_qk_l2norm(use_qk_l2norm),
      m_q_l2_norm_eps(q_l2_norm_eps),
      m_k_l2_norm_eps(k_l2_norm_eps) {
    constructor_validate_and_infer_types();
}

void PagedGatedDeltaNetGated::validate_and_infer_types() {
    NODE_VALIDATION_CHECK(this, get_input_size() == 13, "PagedGatedDeltaNetGated: expected 13 inputs, got ", get_input_size());
    auto input_shapes = ov::util::get_node_input_partial_shapes(*this);
    // the raw gate and beta projections take the place of the activations, which are floating-point
    for (const size_t i : {4, 5}) {
        const auto& type = get_input_element_type(i);
        NODE_VALIDATION_CHECK(this, type.is_dynamic() || type.is_real(), "PagedGatedDeltaNetGated: gate and beta inputs must be floating-point, got ", type);
    }
    const auto& value_shape = input_shapes[2];
    NODE_VALIDATION_CHECK(this,
                          value_shape.rank().is_dynamic() || value_shape.size() >= 2,
                          "PagedGatedDeltaNetGated: value input must have at least 2 dimensions");
    for (size_t i = 11; i < 13; ++i) {
        NODE_VALIDATION_CHECK(this,
                              input_shapes[i].is_dynamic() || value_shape.rank().is_dynamic() || value_shape[1].is_dynamic() ||
                                  static_cast<int64_t>(ov::shape_size(input_shapes[i].to_shape())) == value_shape[1].get_length(),
                              "PagedGatedDeltaNetGated: gate_bias and gate_scale need one value per value head");
    }
    input_shapes.resize(11);
    ov::op::internal::PagedGatedDeltaNet core_op;
    const auto output_shapes = ov::op::internal::shape_infer(&core_op, input_shapes);
    set_output_type(0, get_input_element_type(0), output_shapes[0]);
}

std::shared_ptr<ov::Node> PagedGatedDeltaNetGated::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    check_new_args_count(this, new_args);
    return std::make_shared<PagedGatedDeltaNetGated>(new_args, m_use_qk_l2norm, m_q_l2_norm_eps, m_k_l2_norm_eps);
}

bool PagedGatedDeltaNetGated::visit_attributes(ov::AttributeVisitor& visitor) {
    visitor.on_attribute("use_qk_l2norm", m_use_qk_l2norm);
    visitor.on_attribute("q_l2_norm_eps", m_q_l2_norm_eps);
    visitor.on_attribute("k_l2_norm_eps", m_k_l2_norm_eps);
    return true;
}

}  // namespace ov::intel_gpu::op
