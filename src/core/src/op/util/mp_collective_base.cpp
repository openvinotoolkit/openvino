// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/util/mp_collective_base.hpp"

#include "itt.hpp"

namespace ov::op::util {

CollectiveRendezvous::~CollectiveRendezvous() = default;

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

void MPCollectiveBase::evaluate_collective(const Tensor& input,
                                           const EvaluationContext& context,
                                           const CollectiveRendezvous::Compute& compute) const {
    const auto found = context.find(CollectiveRendezvous::context_key);
    const auto rendezvous =
        found == context.end() ? nullptr : found->second.as<std::shared_ptr<CollectiveRendezvous>>();
    NODE_VALIDATION_CHECK(this, rendezvous, "CollectiveRendezvous not found.");
    rendezvous->meet(*this, input, [&](const TensorVector& inputs) {
        NODE_VALIDATION_CHECK(this,
                              inputs.size() == m_group_size,
                              "Got the inputs of ",
                              inputs.size(),
                              " ranks for a group of ",
                              m_group_size,
                              ".");
        for (size_t rank = 0; rank < inputs.size(); ++rank) {
            const auto& other = inputs[rank];
            NODE_VALIDATION_CHECK(
                this,
                other.get_element_type() == input.get_element_type() && other.get_shape() == input.get_shape(),
                "Rank ",
                rank,
                " has an input of ",
                other.get_element_type(),
                other.get_shape(),
                ", rank ",
                m_group_rank,
                " one of ",
                input.get_element_type(),
                input.get_shape(),
                ".");
        }
        compute(inputs);
    });
}

}  // namespace ov::op::util
