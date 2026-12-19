// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/reference/gated_residual.hpp"

#include "evaluate_node.hpp"
#include "gated_residual_shape_inference.hpp"
#include "openvino/core/type/element_type_traits.hpp"
#include "openvino/op/gated_residual.hpp"

namespace {

using GatedResidual = ov::op::internal::GatedResidual;

size_t row_count(const ov::Shape& shape, size_t trailing) {
    size_t rows = 1;
    for (size_t i = 0; i + trailing < shape.size(); ++i) {
        rows *= shape[i];
    }
    return rows;
}

template <ov::element::Type_t ET>
bool evaluate_manifold(const std::shared_ptr<GatedResidual>& op,
                       ov::TensorVector& outputs,
                       const ov::TensorVector& inputs) {
    using T = typename ov::element_type_traits<ET>::value_type;
    const auto& config = op->get_config();
    const auto output_shapes = ov::op::internal::shape_infer(op.get(), ov::util::get_tensors_partial_shapes(inputs));
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        outputs[i].set_shape(output_shapes[i].to_shape());
    }

    using Input = GatedResidual::ManifoldWriteInput;
    ov::reference::gated_residual_manifold_write<T>(inputs[Input::RESIDUAL].data<const T>(),
                                                    inputs[Input::SUBLAYER_Y].data<const T>(),
                                                    inputs[Input::POST].data<const T>(),
                                                    inputs[Input::COMB].data<const T>(),
                                                    outputs[0].data<T>(),
                                                    row_count(inputs[Input::RESIDUAL].get_shape(), 1),
                                                    config.hc_count,
                                                    config.hidden_size);
    return true;
}

}  // namespace

template <>
bool evaluate_node<GatedResidual>(std::shared_ptr<ov::Node> node,
                                  ov::TensorVector& outputs,
                                  const ov::TensorVector& inputs) {
    const auto op = ov::as_type_ptr<GatedResidual>(node);
    OPENVINO_ASSERT(op->get_config().kind == GatedResidual::Kind::MANIFOLD,
                    "GatedResidual: the Template plugin implements the MANIFOLD kind only, got kind ",
                    static_cast<int>(op->get_config().kind));
    const auto& element_type = node->get_input_element_type(0);
    switch (element_type) {
    case ov::element::f32:
        return evaluate_manifold<ov::element::f32>(op, outputs, inputs);
    case ov::element::f16:
        return evaluate_manifold<ov::element::f16>(op, outputs, inputs);
    case ov::element::bf16:
        return evaluate_manifold<ov::element::bf16>(op, outputs, inputs);
    default:
        OPENVINO_THROW("Unhandled data type ", element_type, " in evaluate_node()");
    }
}
