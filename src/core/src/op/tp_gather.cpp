// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/tp_gather.hpp"

#include "itt.hpp"
#include "openvino/core/validation_util.hpp"
#include "tp_gather_shape_inference.hpp"

namespace ov::op::internal {

TPGather::TPGather(const Output<Node>& input,
                   uint32_t group_rank,
                   uint32_t group_size,
                   uint32_t group_id,
                   uint64_t collective_id,
                   int64_t axis)
    : MPCollectiveBase({input}, group_rank, group_size, group_id, collective_id),
      m_axis(axis) {
    constructor_validate_and_infer_types();
}

bool TPGather::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(internal_TPGather_visit_attributes);
    MPCollectiveBase::visit_attributes(visitor);
    visitor.on_attribute("axis", m_axis);
    return true;
}

void TPGather::validate_and_infer_types() {
    OV_OP_SCOPE(internal_TPGather_validate_and_infer_types);
    MPCollectiveBase::validate_and_infer_types();
    const auto output_shapes = shape_infer(this, ov::util::get_node_input_partial_shapes(*this));
    set_output_type(0, get_input_element_type(0), output_shapes[0]);
}

std::shared_ptr<Node> TPGather::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(internal_TPGather_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<TPGather>(new_args.at(0), m_group_rank, m_group_size, m_group_id, m_collective_id, m_axis);
}

}  // namespace ov::op::internal
