// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/reference/gated_residual.hpp"

#include "evaluate_node.hpp"
#include "gated_residual_shape_inference.hpp"
#include "openvino/core/type/element_type_traits.hpp"
#include "openvino/op/gated_residual.hpp"

template <ov::element::Type_t ET>
bool evaluate(const std::shared_ptr<ov::op::internal::GatedResidual>& op,
              ov::TensorVector& outputs,
              const ov::TensorVector& inputs) {
    const auto shapes = ov::op::internal::shape_infer(op.get(), ov::util::get_tensors_partial_shapes(inputs));
    for (size_t i = 0; i < shapes.size(); ++i) {
        outputs[i].set_shape(shapes[i].to_shape());
    }
    ov::reference::gated_residual<ov::fundamental_type_for<ET>>(op->get_config(), inputs, outputs);
    return true;
}

template <>
bool evaluate_node<ov::op::internal::GatedResidual>(std::shared_ptr<ov::Node> node,
                                                    ov::TensorVector& outputs,
                                                    const ov::TensorVector& inputs) {
    const auto op = ov::as_type_ptr<ov::op::internal::GatedResidual>(node);
    switch (inputs[0].get_element_type()) {
    case ov::element::f16:
        return evaluate<ov::element::f16>(op, outputs, inputs);
    case ov::element::bf16:
        return evaluate<ov::element::bf16>(op, outputs, inputs);
    case ov::element::f32:
        return evaluate<ov::element::f32>(op, outputs, inputs);
    default:
        OPENVINO_THROW("GatedResidual: unsupported residual type ", inputs[0].get_element_type());
    }
}
