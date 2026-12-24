// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

#include "openvino/op/util/mp_collective_base.hpp"

namespace ov::op::internal {

/// \brief Gather in the collective-communication sense (MPI_Gather), not ov::op::v8::Gather: rank 0 receives the
/// concatenation of the inputs of all ranks along `axis`, in rank order.
///
/// The other ranks' output has their input's shape and unspecified contents.
class OPENVINO_API CollectiveGather : public ov::op::util::MPCollectiveBase {
public:
    OPENVINO_OP("CollectiveGather", "ie_internal_opset", ov::op::util::MPCollectiveBase);

    CollectiveGather() = default;
    CollectiveGather(const Output<Node>& input,
                     uint32_t group_rank,
                     uint32_t group_size,
                     uint32_t group_id,
                     uint64_t collective_id,
                     int64_t axis);

    bool visit_attributes(AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;
    bool evaluate(TensorVector& outputs, const TensorVector& inputs, const EvaluationContext& context) const override;
    bool has_evaluate() const override;

    int64_t get_axis() const {
        return m_axis;
    }
    void set_axis(int64_t axis) {
        m_axis = axis;
    }

private:
    int64_t m_axis = -1;
};

}  // namespace ov::op::internal
