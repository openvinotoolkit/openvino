// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <ostream>

#include "openvino/core/attribute_adapter.hpp"
#include "openvino/op/util/mp_collective_base.hpp"

namespace ov::op::internal {

enum class ReduceOp { SUM };

/// \brief Element-wise reduction of the inputs of all ranks of the group; every rank gets the result.
class OPENVINO_API CollectiveAllReduce : public ov::op::util::MPCollectiveBase {
public:
    OPENVINO_OP("CollectiveAllReduce", "ie_internal_opset", ov::op::util::MPCollectiveBase);

    CollectiveAllReduce() = default;
    CollectiveAllReduce(const Output<Node>& input,
                        uint32_t group_rank,
                        uint32_t group_size,
                        uint32_t group_id,
                        uint64_t collective_id,
                        ReduceOp reduce_op);

    bool visit_attributes(AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;
    std::shared_ptr<Node> clone_with_new_inputs(const OutputVector& new_args) const override;
    bool evaluate(TensorVector& outputs, const TensorVector& inputs, const EvaluationContext& context) const override;
    bool has_evaluate() const override;

    ReduceOp get_reduce_op() const {
        return m_reduce_op;
    }

private:
    ReduceOp m_reduce_op = ReduceOp::SUM;
};

}  // namespace ov::op::internal

namespace ov {
OPENVINO_API
std::ostream& operator<<(std::ostream& s, const ov::op::internal::ReduceOp& reduce_op);

template <>
class AttributeAdapter<ov::op::internal::ReduceOp> : public EnumAttributeAdapterBase<ov::op::internal::ReduceOp> {
public:
    AttributeAdapter(ov::op::internal::ReduceOp& value) : EnumAttributeAdapterBase<ov::op::internal::ReduceOp>(value) {}

    OPENVINO_RTTI("AttributeAdapter<ov::op::internal::ReduceOp>");
    ~AttributeAdapter() override = default;
};
}  // namespace ov
