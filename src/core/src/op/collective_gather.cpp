// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/collective_gather.hpp"

#include "collective_gather_shape_inference.hpp"
#include "itt.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/reference/concat.hpp"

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

bool CollectiveGather::evaluate(TensorVector& outputs,
                                const TensorVector& inputs,
                                const EvaluationContext& context) const {
    OV_OP_SCOPE(internal_CollectiveGather_evaluate);
    OPENVINO_ASSERT(inputs.size() == 1);
    OPENVINO_ASSERT(outputs.size() == 1);
    if (!has_evaluate())
        return false;
    const auto& in = inputs[0];
    auto& out = outputs[0];
    evaluate_collective(in, context, [&](const TensorVector& group_inputs) {
        const auto out_shape = shape_infer(this, ov::util::get_tensors_partial_shapes(inputs)).front().to_shape();
        out.set_shape(out_shape);
        if (m_group_rank != 0) {
            in.copy_to(out);
            return;
        }
        const auto& shape = in.get_shape();
        std::vector<const char*> data;
        data.reserve(group_inputs.size());
        for (const auto& input : group_inputs)
            data.push_back(static_cast<const char*>(input.data()));
        reference::concat(data,
                          static_cast<char*>(out.data()),
                          std::vector<Shape>(group_inputs.size(), shape),
                          out_shape,
                          ov::util::normalize(m_axis, shape.size()),
                          in.get_element_type().bitwidth());
    });
    return true;
}

bool CollectiveGather::has_evaluate() const {
    OV_OP_SCOPE(internal_CollectiveGather_has_evaluate);
    const auto& type = get_input_element_type(0);
    // Sub-byte slices of a rank may start inside a byte.
    return type.is_static() && type != element::string && type.bitwidth() >= 8;
}

}  // namespace ov::op::internal
