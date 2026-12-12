// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/reference/gated_residual.hpp"

#include <algorithm>
#include <vector>

#include "evaluate_node.hpp"
#include "gated_residual_shape_inference.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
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

// MANIFOLD READ lets its parameters (norm, fn, scale, base) have their own floating-point types, so it runs on float
// copies of every input.
std::vector<float> to_float(const ov::Tensor& tensor) {
    std::vector<float> values(tensor.get_size());
    const auto copy = [&](auto tag) {
        using T = decltype(tag);
        const T* data = tensor.data<const T>();
        std::transform(data, data + values.size(), values.begin(), [](T v) {
            return static_cast<float>(v);
        });
    };
    switch (tensor.get_element_type()) {
    case ov::element::f32:
        copy(float{});
        break;
    case ov::element::f16:
        copy(ov::float16{});
        break;
    case ov::element::bf16:
        copy(ov::bfloat16{});
        break;
    default:
        OPENVINO_THROW("GatedResidual: unhandled element type ", tensor.get_element_type());
    }
    return values;
}

void from_float(const std::vector<float>& values, ov::Tensor& tensor) {
    const auto copy = [&](auto tag) {
        using T = decltype(tag);
        std::transform(values.begin(), values.end(), tensor.data<T>(), [](float v) {
            return static_cast<T>(v);
        });
    };
    switch (tensor.get_element_type()) {
    case ov::element::f32:
        copy(float{});
        break;
    case ov::element::f16:
        copy(ov::float16{});
        break;
    case ov::element::bf16:
        copy(ov::bfloat16{});
        break;
    default:
        OPENVINO_THROW("GatedResidual: unhandled element type ", tensor.get_element_type());
    }
}

bool evaluate_manifold(const std::shared_ptr<GatedResidual>& op,
                       ov::TensorVector& outputs,
                       const ov::TensorVector& inputs) {
    const auto& config = op->get_config();
    const auto output_shapes = ov::op::internal::shape_infer(op.get(), ov::util::get_tensors_partial_shapes(inputs));
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        outputs[i].set_shape(output_shapes[i].to_shape());
    }
    std::vector<std::vector<float>> in;
    for (const auto& input : inputs) {
        in.push_back(to_float(input));
    }
    std::vector<std::vector<float>> out;
    for (const auto& output : outputs) {
        out.emplace_back(output.get_size());
    }
    const size_t rows = row_count(inputs[0].get_shape(), 1);

    if (config.mode == GatedResidual::Mode::WRITE) {
        using Input = GatedResidual::ManifoldWriteInput;
        ov::reference::gated_residual_manifold_write<float>(in[Input::RESIDUAL].data(),
                                                            in[Input::SUBLAYER_Y].data(),
                                                            in[Input::POST].data(),
                                                            in[Input::COMB].data(),
                                                            out[0].data(),
                                                            rows,
                                                            config.hc_count,
                                                            config.hidden_size);
    } else {
        using Input = GatedResidual::ManifoldReadInput;
        ov::reference::gated_residual_manifold_read<float>(in[Input::RESIDUAL].data(),
                                                           in[Input::NORM_WEIGHT].data(),
                                                           in[Input::FN].data(),
                                                           in[Input::SCALE].data(),
                                                           in[Input::BASE].data(),
                                                           out[0].data(),
                                                           out[1].data(),
                                                           out[2].data(),
                                                           rows,
                                                           config.hc_count,
                                                           config.hidden_size,
                                                           config.sinkhorn_iterations,
                                                           config.epsilon,
                                                           config.mix_eps);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        from_float(out[i], outputs[i]);
    }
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
    return evaluate_manifold(op, outputs, inputs);
}
