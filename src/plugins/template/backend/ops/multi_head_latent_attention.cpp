// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/reference/multi_head_latent_attention.hpp"

#include "element_visitor.hpp"
#include "evaluate_node.hpp"
#include "multi_head_latent_attention_shape_inference.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/op/multi_head_latent_attention.hpp"

namespace {

using ov::op::internal::MultiHeadLatentAttention;
using ov::op::internal::MultiHeadLatentAttentionInputs;

struct Evaluate : ov::element::NoAction<bool> {
    using ov::element::NoAction<bool>::visit;

    template <ov::element::Type_t ET, class T = ov::fundamental_type_for<ET>>
    static result_type visit(const MultiHeadLatentAttention& op,
                             const ov::TensorVector& inputs,
                             ov::TensorVector& outputs) {
        const auto& query_shape = inputs[0].get_shape();
        const auto& present_shape = outputs[1].get_shape();
        const size_t batch = query_shape[0];
        const size_t seq = query_shape[1];
        const size_t head_size = present_shape[3];
        const size_t past_len =
            op.has_past() ? inputs[static_cast<size_t>(MultiHeadLatentAttentionInputs::PAST_KV)].get_shape()[2] : 0;
        const ov::reference::MultiHeadLatentAttentionArgs args{batch,
                                                               seq,
                                                               past_len,
                                                               present_shape[2],
                                                               static_cast<size_t>(op.get_num_heads()),
                                                               head_size,
                                                               static_cast<size_t>(op.get_v_head_size()),
                                                               static_cast<size_t>(op.get_v_offset()),
                                                               op.get_scale()};

        const auto& seqlens = inputs[static_cast<size_t>(MultiHeadLatentAttentionInputs::SEQLENS_K)];
        const auto& total_tensor = inputs[static_cast<size_t>(MultiHeadLatentAttentionInputs::TOTAL_SEQUENCE_LENGTH)];
        const T* past =
            past_len ? inputs[static_cast<size_t>(MultiHeadLatentAttentionInputs::PAST_KV)].data<const T>() : nullptr;
        if (seqlens.get_element_type() == ov::element::i32) {
            ov::reference::multi_head_latent_attention(inputs[0].data<const T>(),
                                                       inputs[1].data<const T>(),
                                                       past,
                                                       seqlens.data<const int32_t>(),
                                                       static_cast<int32_t>(read_total(total_tensor)),
                                                       outputs[0].data<T>(),
                                                       outputs[1].data<T>(),
                                                       args);
        } else {
            ov::reference::multi_head_latent_attention(inputs[0].data<const T>(),
                                                       inputs[1].data<const T>(),
                                                       past,
                                                       seqlens.data<const int64_t>(),
                                                       read_total(total_tensor),
                                                       outputs[0].data<T>(),
                                                       outputs[1].data<T>(),
                                                       args);
        }
        return true;
    }

    static int64_t read_total(const ov::Tensor& total) {
        return total.get_element_type() == ov::element::i32 ? total.data<const int32_t>()[0]
                                                            : total.data<const int64_t>()[0];
    }
};

}  // namespace

template <>
bool evaluate_node<MultiHeadLatentAttention>(std::shared_ptr<ov::Node> node,
                                             ov::TensorVector& outputs,
                                             const ov::TensorVector& inputs) {
    const auto op = ov::as_type_ptr<MultiHeadLatentAttention>(node);
    OPENVINO_ASSERT(outputs.size() == 2);

    const auto output_shapes = ov::op::internal::shape_infer(op.get(),
                                                             ov::util::get_tensors_partial_shapes(inputs),
                                                             ov::make_tensor_accessor(inputs));
    outputs[0].set_shape(output_shapes[0].to_shape());
    outputs[1].set_shape(output_shapes[1].to_shape());

    using namespace ov::element;
    return IF_TYPE_OF(v0_MultiHeadLatentAttention_evaluate,
                      OV_PP_ET_LIST(f32, f16, bf16),
                      Evaluate,
                      inputs[0].get_element_type(),
                      *op,
                      inputs,
                      outputs);
}
