// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "openvino/op/sparse_attention.hpp"

#include <limits>

#include "evaluate_node.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/reference/sparse_attention.hpp"
#include "sparse_attention_shape_inference.hpp"
using namespace ov;
// Named (not anonymous) so the helpers of the two ops do not collide in unity builds.
namespace ov::op::sparse_attention {
std::vector<int64_t> key_lengths(const ov::Tensor& t) {
    std::vector<int64_t> v(t.get_size());
    for (size_t i = 0; i < v.size(); i++)
        v[i] = t.get_element_type() == ov::element::i32 ? t.data<const int32_t>()[i] : t.data<const int64_t>()[i];
    return v;
}
}  // namespace ov::op::sparse_attention

template <>
bool evaluate_node<ov::op::v17::SparseAttention>(std::shared_ptr<ov::Node> node,
                                                 ov::TensorVector& outputs,
                                                 const ov::TensorVector& inputs) {
    const auto op = ov::as_type_ptr<ov::op::v17::SparseAttention>(node);

    const auto data_type = inputs[0].get_element_type();
    if (data_type != ov::element::f32 && data_type != ov::element::f16 && data_type != ov::element::bf16)
        return false;
    // Validates the actual input shapes and key_length values, which may be unknown when the op is created.
    const auto input_shapes = ov::util::get_tensors_partial_shapes(inputs);
    outputs[0].set_shape(
        ov::op::v17::shape_infer(op.get(), input_shapes, ov::make_tensor_accessor(inputs)).front().to_shape());
    const auto& qs = inputs[0].get_shape();      // [N, H, L, E]
    const auto& kshape = inputs[1].get_shape();  // [N, Hkv, S, E]
    const auto& vs = inputs[2].get_shape();      // [N, Hkv, S, Ev]
    const auto& is = inputs[3].get_shape();      // [N, Hs, Lq, KB]
    const size_t N = qs[0], H = qs[1], L = qs[2], E = qs[3], Hkv = kshape[1], S = kshape[2], Ev = vs[3];
    const size_t Hs = is[1], Lq = is[2], KB = is[3];
    // Block ids stay i64: narrowing first could turn an out-of-range id into a valid one.
    std::vector<int64_t> idx(inputs[3].get_size());
    std::vector<int32_t> cnt(inputs[4].get_size());
    for (size_t i = 0; i < idx.size(); i++)
        idx[i] = inputs[3].get_element_type() == element::i32 ? inputs[3].data<const int32_t>()[i]
                                                              : inputs[3].data<const int64_t>()[i];
    for (size_t i = 0; i < cnt.size(); i++) {
        const int64_t count = inputs[4].get_element_type() == element::i32 ? inputs[4].data<const int32_t>()[i]
                                                                           : inputs[4].data<const int64_t>()[i];
        OPENVINO_ASSERT(
            count >= 0 && static_cast<uint64_t>(count) <= KB && count <= std::numeric_limits<int32_t>::max(),
            "SparseAttention: block_count must be in [0, KB] and fit i32");
        cnt[i] = static_cast<int32_t>(count);
    }
    const auto kl = inputs.size() > 5 ? ov::op::sparse_attention::key_lengths(inputs[5]) : std::vector<int64_t>{};
    auto run = [&](auto tag, auto sink_tag) {
        using T = decltype(tag);
        using TSink = decltype(sink_tag);
        ov::reference::sparse_attention<T, TSink>(inputs[0].data<const T>(),
                                                  inputs[1].data<const T>(),
                                                  inputs[2].data<const T>(),
                                                  idx.data(),
                                                  cnt.data(),
                                                  kl.empty() ? nullptr : kl.data(),
                                                  kl.size(),
                                                  inputs.size() > 6 ? inputs[6].data<const T>() : nullptr,
                                                  inputs.size() > 7 ? inputs[7].data<const TSink>() : nullptr,
                                                  outputs[0].data<T>(),
                                                  N,
                                                  H,
                                                  Hkv,
                                                  L,
                                                  S,
                                                  E,
                                                  Ev,
                                                  Hs,
                                                  Lq,
                                                  KB,
                                                  static_cast<size_t>(op->get_key_block_size()),
                                                  static_cast<size_t>(op->get_query_block_size()),
                                                  op->get_causal());
    };
    auto dispatch_sink = [&](auto tag) {
        const auto sink_type = inputs.size() > 7 ? inputs[7].get_element_type() : element::f32;
        switch (sink_type) {
        case element::f16:
            run(tag, ov::float16{});
            break;
        case element::bf16:
            run(tag, ov::bfloat16{});
            break;
        case element::f32:
            run(tag, float{});
            break;
        case element::f64:
            run(tag, double{});
            break;
        default:
            return false;
        }
        return true;
    };
    switch (data_type) {
    case element::f32:
        return dispatch_sink(float{});
    case element::f16:
        return dispatch_sink(ov::float16{});
    default:
        return dispatch_sink(ov::bfloat16{});
    }
}
