// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/elu.hpp"

#include "element_visitor.hpp"
#include "itt.hpp"
#include "openvino/reference/elu.hpp"

namespace ov::op::elu {
struct Evaluate : element::NoAction<bool> {
    using element::NoAction<bool>::visit;

    template <element::Type_t ET, class T = fundamental_type_for<ET>>
    static result_type visit(const Tensor& arg, Tensor& out, const size_t count, const double alpha) {
        reference::elu(arg.data<const T>(), out.data<T>(), count, alpha);
        return true;
    }
};
}  // namespace ov::op::elu

ov::op::v0::Elu::Elu(const Output<Node>& data, const double alpha)
    : util::UnaryElementwiseArithmetic(data),
      m_alpha{alpha} {
    constructor_validate_and_infer_types();
}

bool ov::op::v0::Elu::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(v0_Elu_visit_attributes);
    visitor.on_attribute("alpha", m_alpha);
    return true;
}

void ov::op::v0::Elu::validate_and_infer_types() {
    OV_OP_SCOPE(v0_Elu_validate_and_infer_types);
    set_output_size(1);
    set_output_type(0, get_input_element_type(0), get_input_partial_shape(0));
}

std::shared_ptr<ov::Node> ov::op::v0::Elu::clone_with_new_inputs(const OutputVector& new_args) const {
    OV_OP_SCOPE(v0_Elu_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<Elu>(new_args.at(0), m_alpha);
}

bool ov::op::v0::Elu::evaluate(TensorVector& outputs, const TensorVector& inputs) const {
    OV_OP_SCOPE(v0_Elu_evaluate);
    OPENVINO_ASSERT(outputs.size() == 1);
    OPENVINO_ASSERT(inputs.size() == 1);

    const auto& in_shape = inputs[0].get_shape();
    outputs[0].set_shape(in_shape);

    using namespace ov::element;
    return IF_TYPE_OF_CONVERT_TENSORS(v0_Elu_evaluate,
                                      this,
                                      outputs,
                                      inputs,
                                      OV_PP_ET_LIST(f32, f64),
                                      elu::Evaluate,
                                      inputs[0].get_element_type(),
                                      inputs[0],
                                      outputs[0],
                                      shape_size(in_shape),
                                      m_alpha);
}

bool ov::op::v0::Elu::has_evaluate() const {
    OV_OP_SCOPE(v0_Elu_has_evaluate);
    switch (get_input_element_type(0)) {
    case element::bf16:
    case element::f16:
    case element::f32:
    case element::f64:
        return true;
    default:
        return false;
    }
}
