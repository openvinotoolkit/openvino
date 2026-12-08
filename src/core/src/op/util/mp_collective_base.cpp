// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/util/mp_collective_base.hpp"

#include "itt.hpp"

namespace ov::op::util {

MPCollectiveBase::MPCollectiveBase(const OutputVector& arguments,
                                   uint32_t group_rank,
                                   uint32_t group_size,
                                   uint32_t group_id,
                                   uint64_t collective_id)
    : Op(arguments),
      m_group_rank(group_rank),
      m_group_size(group_size),
      m_group_id(group_id),
      m_collective_id(collective_id) {}

bool MPCollectiveBase::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(util_MPCollectiveBase_visit_attributes);
    visitor.on_attribute("group_rank", m_group_rank);
    visitor.on_attribute("group_size", m_group_size);
    visitor.on_attribute("group_id", m_group_id);
    visitor.on_attribute("collective_id", m_collective_id);
    return true;
}

void MPCollectiveBase::validate_and_infer_types() {
    OV_OP_SCOPE(util_MPCollectiveBase_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this,
                          m_group_rank < m_group_size,
                          "group rank ",
                          m_group_rank,
                          " is outside of a group of ",
                          m_group_size);
}

}  // namespace ov::op::util
