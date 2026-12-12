// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "openvino/op/sparse_attention_indexer.hpp"

#include <limits>

#include "evaluate_node.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/reference/sparse_attention_indexer.hpp"
#include "sparse_attention_indexer_shape_inference.hpp"
using namespace ov;
// Named (not anonymous) so the helpers of the two ops do not collide in unity builds.
namespace ov::op::sparse_attention_indexer {
std::vector<int64_t> key_lengths(const ov::Tensor& t) {
    std::vector<int64_t> v(t.get_size());
    for (size_t i = 0; i < v.size(); i++)
        v[i] = t.get_element_type() == ov::element::i32 ? t.data<const int32_t>()[i] : t.data<const int64_t>()[i];
    return v;
}
}  // namespace ov::op::sparse_attention_indexer

template <>
bool evaluate_node<ov::op::v17::SparseAttentionIndexer>(std::shared_ptr<ov::Node> node,
                                                        ov::TensorVector& outputs,
                                                        const ov::TensorVector& inputs) {
    const auto op = ov::as_type_ptr<ov::op::v17::SparseAttentionIndexer>(node);

    const auto data_type = inputs[0].get_element_type();
    if (data_type != ov::element::f32 && data_type != ov::element::f16 && data_type != ov::element::bf16)
        return false;
    // The reference scores one selection per query token from all index heads; how several selection heads
    // would split the index heads is not defined here, so reject that mode before any output shape is set.
    OPENVINO_ASSERT(op->get_num_selection_heads() == 1,
                    "SparseAttentionIndexer: the Template reference supports num_selection_heads = 1 only. Got: ",
                    op->get_num_selection_heads());
    // Validates the actual input shapes and key_length values, which may be unknown when the op is created.
    const auto input_shapes = ov::util::get_tensors_partial_shapes(inputs);
    const auto output_shapes = ov::op::v17::shape_infer(op.get(), input_shapes, ov::make_tensor_accessor(inputs));
    outputs[0].set_shape(output_shapes[0].to_shape());  // [N, 1, L, KB]
    outputs[1].set_shape(output_shapes[1].to_shape());  // [N, 1, L]
    const auto& qs = inputs[0].get_shape();             // [N, Hi, L, Di]
    const auto& ks = inputs[1].get_shape();             // [N, B, Di]
    const size_t N = qs[0], Hi = qs[1], L = qs[2], Di = qs[3], B = ks[1];
    const size_t R = static_cast<size_t>(op->get_key_block_size());
    const size_t KB = outputs[0].get_shape()[3];
    const auto kl = ov::op::sparse_attention_indexer::key_lengths(inputs[2]);
    auto run = [&](auto tag) {
        using T = decltype(tag);
        ov::reference::sparse_attention_indexer<T>(inputs[0].data<const T>(),
                                                   inputs[1].data<const T>(),
                                                   kl.data(),
                                                   kl.size(),
                                                   inputs.size() > 3 ? inputs[3].data<const T>() : nullptr,
                                                   outputs[0].data<int32_t>(),
                                                   outputs[1].data<int32_t>(),
                                                   N,
                                                   Hi,
                                                   L,
                                                   Di,
                                                   B,
                                                   R,
                                                   KB);
    };
    switch (data_type) {
    case element::f32:
        run(float{});
        break;
    case element::f16:
        run(ov::float16{});
        break;
    default:
        run(ov::bfloat16{});
        break;
    }
    return true;
}
