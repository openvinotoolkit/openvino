// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/collective_gather.hpp"

#include "collective_gather_shape_inference.hpp"
#include "itt.hpp"
#include "openvino/core/validation_util.hpp"

namespace ov::op::internal {

CollectiveGather::CollectiveGather(const Output<Node>& input,
                                   uint32_t group_rank,
                                   uint32_t group_size,
                                   uint32_t group_id,
                                   uint64_t collective_id,
                                   int64_t axis)
    : MPCollectiveBase({input}, group_rank, group_size, group_id, collective_id),
      m_axis(axis) {
    constructor_validate_and_infer_types();
}

bool CollectiveGather::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(internal_CollectiveGather_visit_attributes);
    MPCollectiveBase::visit_attributes(visitor);
    visitor.on_attribute("axis", m_axis);
    return true;
}

void CollectiveGather::validate_and_infer_types() {
    OV_OP_SCOPE(internal_CollectiveGather_validate_and_infer_types);
    MPCollectiveBase::validate_and_infer_types();
    const auto output_shapes = shape_infer(this, ov::util::get_node_input_partial_shapes(*this));
    set_output_type(0, get_input_element_type(0), output_shapes[0]);
}

std::shared_ptr<Node> CollectiveGather::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(internal_CollectiveGather_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<CollectiveGather>(new_args.at(0),
                                              m_group_rank,
                                              m_group_size,
                                              m_group_id,
                                              m_collective_id,
                                              m_axis);
}

}  // namespace ov::op::internal
