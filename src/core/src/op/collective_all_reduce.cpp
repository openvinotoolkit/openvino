// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/collective_all_reduce.hpp"

#include "collective_all_reduce_shape_inference.hpp"
#include "element_visitor.hpp"
#include "itt.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/reference/collective_all_reduce.hpp"

namespace ov::op::internal {
namespace all_reduce {

struct Evaluate : element::NoAction<bool> {
    using element::NoAction<bool>::visit;

    template <element::Type_t ET, class T = fundamental_type_for<ET>>
    static result_type visit(const TensorVector& inputs, Tensor& out) {
        std::vector<const T*> data;
        data.reserve(inputs.size());
        for (const auto& input : inputs)
            data.push_back(input.data<const T>());
        reference::collective_all_reduce_sum(data, out.data<T>(), out.get_size());
        return true;
    }
};

}  // namespace all_reduce

CollectiveAllReduce::CollectiveAllReduce(const Output<Node>& input,
                                         uint32_t group_rank,
                                         uint32_t group_size,
                                         uint32_t group_id,
                                         uint64_t collective_id,
                                         ReduceOp reduce_op)
    : MPCollectiveBase({input}, group_rank, group_size, group_id, collective_id),
      m_reduce_op(reduce_op) {
    constructor_validate_and_infer_types();
}

bool CollectiveAllReduce::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(internal_CollectiveAllReduce_visit_attributes);
    MPCollectiveBase::visit_attributes(visitor);
    visitor.on_attribute("reduce_op", m_reduce_op);
    return true;
}

void CollectiveAllReduce::validate_and_infer_types() {
    OV_OP_SCOPE(internal_CollectiveAllReduce_validate_and_infer_types);
    MPCollectiveBase::validate_and_infer_types();
    const auto output_shapes = shape_infer(this, ov::util::get_node_input_partial_shapes(*this));
    set_output_type(0, get_input_element_type(0), output_shapes[0]);
}

std::shared_ptr<Node> CollectiveAllReduce::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(internal_CollectiveAllReduce_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<CollectiveAllReduce>(new_args.at(0),
                                                 m_group_rank,
                                                 m_group_size,
                                                 m_group_id,
                                                 m_collective_id,
                                                 m_reduce_op);
}

bool CollectiveAllReduce::evaluate(TensorVector& outputs,
                                   const TensorVector& inputs,
                                   const EvaluationContext& context) const {
    OV_OP_SCOPE(internal_CollectiveAllReduce_evaluate);
    OPENVINO_ASSERT(inputs.size() == 1);
    OPENVINO_ASSERT(outputs.size() == 1);
    if (!has_evaluate())
        return false;
    const auto& in = inputs[0];
    auto& out = outputs[0];
    bool computed = false;
    evaluate_collective(in, context, [&](const TensorVector& group_inputs) {
        using namespace ov::element;
        out.set_shape(in.get_shape());
        computed = IF_TYPE_OF(internal_CollectiveAllReduce_evaluate,
                              OV_PP_ET_LIST(bf16, f16, f32, f64),
                              all_reduce::Evaluate,
                              in.get_element_type(),
                              group_inputs,
                              out);
    });
    return computed;
}

bool CollectiveAllReduce::has_evaluate() const {
    OV_OP_SCOPE(internal_CollectiveAllReduce_has_evaluate);
    switch (get_input_element_type(0)) {
    case element::bf16:
    case element::f16:
    case element::f32:
    case element::f64:
        return m_reduce_op == ReduceOp::SUM;
    default:
        return false;
    }
}

}  // namespace ov::op::internal

namespace ov {

std::ostream& operator<<(std::ostream& s, const ov::op::internal::ReduceOp& reduce_op) {
    return s << as_string(reduce_op);
}

template <>
OPENVINO_API EnumNames<ov::op::internal::ReduceOp>& EnumNames<ov::op::internal::ReduceOp>::get() {
    static auto enum_names = EnumNames<ov::op::internal::ReduceOp>("ov::op::internal::ReduceOp",
                                                                   {
                                                                       {"sum", ov::op::internal::ReduceOp::SUM},
                                                                   });
    return enum_names;
}

}  // namespace ov
