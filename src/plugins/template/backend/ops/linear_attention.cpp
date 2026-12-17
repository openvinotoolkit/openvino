// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/reference/linear_attention.hpp"

#include <cmath>

#include "element_visitor.hpp"
#include "evaluate_node.hpp"
#include "linear_attention_shape_inference.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/linear_attention.hpp"

// Named so that unity builds do not merge it with the Evaluate of other ops.
namespace linear_attention {
namespace {

using ov::op::v17::LinearAttention;

constexpr size_t idx(LinearAttention::Inputs input) {
    return static_cast<size_t>(input);
}

template <class T>
const T* optional_data(const LinearAttention& op, const ov::TensorVector& inputs, LinearAttention::Inputs input) {
    return op.is_present(input) ? inputs[idx(input)].data<const T>() : nullptr;
}

// Dispatches on the data type T; the state type S is f32, f16 or bf16 independently.
struct Evaluate : ov::element::NoAction<bool> {
    using ov::element::NoAction<bool>::visit;

    template <ov::element::Type_t ET, class T = ov::fundamental_type_for<ET>>
    static result_type visit(const LinearAttention& op,
                             const ov::TensorVector& inputs,
                             ov::TensorVector& outputs,
                             const ov::reference::LinearAttentionArgs& args) {
        switch (outputs[1].get_element_type()) {
        case ov::element::f32:
            return run<T, float>(op, inputs, outputs, args);
        case ov::element::f16:
            return run<T, ov::float16>(op, inputs, outputs, args);
        case ov::element::bf16:
            return run<T, ov::bfloat16>(op, inputs, outputs, args);
        default:
            return false;
        }
    }

    template <class T, class S>
    static bool run(const LinearAttention& op,
                    const ov::TensorVector& inputs,
                    ov::TensorVector& outputs,
                    const ov::reference::LinearAttentionArgs& args) {
        ov::reference::linear_attention<T, S>(
            inputs[idx(LinearAttention::Inputs::QUERY)].data<const T>(),
            inputs[idx(LinearAttention::Inputs::KEY)].data<const T>(),
            inputs[idx(LinearAttention::Inputs::VALUE)].data<const T>(),
            optional_data<S>(op, inputs, LinearAttention::Inputs::PAST_STATE),
            op.uses_decay() ? inputs[idx(LinearAttention::Inputs::DECAY)].data<const T>() : nullptr,
            op.uses_beta() ? inputs[idx(LinearAttention::Inputs::BETA)].data<const T>() : nullptr,
            outputs[0].data<T>(),
            outputs[1].data<S>(),
            outputs.size() > 2 ? outputs[2].data<S>() : nullptr,
            args);
        return true;
    }
};

}  // namespace
}  // namespace linear_attention

using ov::op::v17::LinearAttention;

template <>
bool evaluate_node<LinearAttention>(std::shared_ptr<ov::Node> node,
                                    ov::TensorVector& outputs,
                                    const ov::TensorVector& inputs) {
    const auto op = ov::as_type_ptr<LinearAttention>(node);
    OPENVINO_ASSERT(op && outputs.size() >= 2);

    const auto output_shapes = ov::op::v17::shape_infer(op.get(), ov::util::get_tensors_partial_shapes(inputs));
    for (size_t i = 0; i < outputs.size(); ++i) {
        outputs[i].set_shape(output_shapes[i].to_shape());
    }

    const auto& q = inputs[linear_attention::idx(LinearAttention::Inputs::QUERY)].get_shape();
    const auto& k = inputs[linear_attention::idx(LinearAttention::Inputs::KEY)].get_shape();
    const auto& present = outputs[1].get_shape();
    const auto dk = q[3];
    ov::reference::LinearAttentionArgs args{
        q[0],
        q[1],
        q[2],
        k[2],
        present[1],
        dk,
        present[3],
        op->uses_decay(),
        op->uses_beta(),
        op->uses_decay() && inputs[linear_attention::idx(LinearAttention::Inputs::DECAY)].get_shape().size() == 4,
        op->uses_beta() && inputs[linear_attention::idx(LinearAttention::Inputs::BETA)].get_shape()[2] == 1 &&
            present[1] != 1,
        op->get_scale() == 0.0f ? 1.0f / std::sqrt(static_cast<float>(dk)) : op->get_scale()};

    using namespace ov::element;
    return IF_TYPE_OF(v17_LinearAttention_evaluate,
                      OV_PP_ET_LIST(f32, f16, bf16),
                      linear_attention::Evaluate,
                      inputs[linear_attention::idx(LinearAttention::Inputs::QUERY)].get_element_type(),
                      *op,
                      inputs,
                      outputs,
                      args);
}
