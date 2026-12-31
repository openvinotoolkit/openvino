// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cmath>

#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/decompositions/rope.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"
#include "utils/common.hpp"
#include "utils/reshape.hpp"

using namespace ov::op;

namespace ov::frontend::onnx::com_microsoft::opset_1 {

std::shared_ptr<ov::Node> get_dimensions(const std::shared_ptr<v3::ShapeOf>& shape, const std::vector<int>& dims) {
    static const auto zero = v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    const auto dims_const = v0::Constant::create(ov::element::i32, ov::Shape{dims.size()}, dims);
    return std::make_shared<v8::Gather>(shape, dims_const, zero);
}

ov::OutputVector rotary_embedding(const ov::frontend::onnx::Node& node) {
    common::default_op_checks(node, 4);
    // Original documentation:
    // https://github.com/microsoft/onnxruntime/blob/main/docs/ContribOperators.md#com.microsoft.RotaryEmbedding
    const auto inputs = node.get_ov_inputs();
    const auto& input = inputs[0];         // [bs,seqlen,hidden] or [bs,num_heads,seqlen,head_size]
    const auto& position_ids = inputs[1];  // [seqlen] or [bs, seqlen]
    const auto& cos_cache = inputs[2];     // [max_seqlen, head_size/2]
    const auto& sin_cache = inputs[3];     // [max_seqlen, head_size/2]

    const auto interleaved = node.get_attribute_value<int64_t>("interleaved");  // required
    const auto rotary_dim = node.get_attribute_value<int64_t>("rotary_embedding_dim", 0);
    const auto num_heads = node.get_attribute_value<int64_t>("num_heads", 0);
    const bool partial = rotary_dim > 0;
    if (partial) {
        CHECK_VALID_NODE(node, rotary_dim % 2 == 0, "rotary_embedding_dim must be even, got: ", rotary_dim);
    }
    const auto minus_one = v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    const auto zero = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});

    const auto cos = std::make_shared<v8::Gather>(cos_cache,
                                                  position_ids,
                                                  zero);  // [seqlen, head_size/2] or [bs, seqlen, head_size/2]
    const auto sin = std::make_shared<v8::Gather>(sin_cache,
                                                  position_ids,
                                                  zero);  // [seqlen, head_size/2] or [bs, seqlen, head_size/2]

    const auto cos_cache_shape = cos_cache.get_partial_shape();
    const auto cos_cache_rank = cos_cache_shape.rank();
    CHECK_VALID_NODE(node,
                     cos_cache_rank.is_static() && cos_cache_rank.get_length() >= 1,
                     "cos_cache must have static rank with at least one dimension, got: ",
                     cos_cache_shape);
    const auto last_dim = cos_cache_shape[cos_cache_rank.get_length() - 1];
    CHECK_VALID_NODE(node,
                     last_dim.is_static(),
                     "cos_cache last dimension must be static to derive head size, got: ",
                     cos_cache_shape);
    const auto cos_last_dim = static_cast<int64_t>(last_dim.get_length());
    // For partial rotation only the first rotary_embedding_dim values of each head are rotated,
    // so the cache holds rotary_embedding_dim/2 columns (or more if sized for the full head).
    const auto half_head_size_val = partial ? rotary_dim / 2 : cos_last_dim;
    CHECK_VALID_NODE(node,
                     half_head_size_val <= cos_last_dim,
                     "cos_cache last dimension (",
                     cos_last_dim,
                     ") must be >= rotary_embedding_dim/2 (",
                     half_head_size_val,
                     ").");
    const auto head_size_val = cos_last_dim * 2;

    const auto input_shape = std::make_shared<v3::ShapeOf>(input);
    const auto input_rank = input.get_partial_shape().rank();
    const bool input_is_3d = input_rank.is_static() && input_rank.get_length() == 3;
    const auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});

    ov::Output<ov::Node> input_4d = input;
    if (input_is_3d) {
        const auto input_shape_prev_2 = get_dimensions(input_shape, {0, 1});
        ov::Output<ov::Node> new_input_shape;
        if (num_heads > 0) {
            const auto headsize = v0::Constant::create(ov::element::i64, ov::Shape{1}, {num_heads});
            new_input_shape = std::make_shared<v0::Concat>(ov::NodeVector{input_shape_prev_2, headsize, minus_one}, 0);
        } else {
            // Without num_heads the head size can only be derived from the cache, which holds
            // rotary_embedding_dim/2 columns for partial rotation.
            CHECK_VALID_NODE(node,
                             !partial,
                             "num_heads attribute is required for 3D input with partial rotary_embedding_dim.");
            const auto headsize = v0::Constant::create(ov::element::i64, ov::Shape{1}, {head_size_val});
            new_input_shape = std::make_shared<v0::Concat>(ov::NodeVector{input_shape_prev_2, minus_one, headsize}, 0);
        }
        auto input_reshaped =
            std::make_shared<v1::Reshape>(input, new_input_shape, false);  // [bs,seqlen,num_heads,head_size]
        input_4d = std::make_shared<v1::Transpose>(input_reshaped, perm);  // [bs,num_heads,seqlen,head_size]
    }

    // Slice the cache down when it was sized for a larger rotary width than requested.
    ov::Output<ov::Node> cos_sliced = cos;
    ov::Output<ov::Node> sin_sliced = sin;
    if (cos_last_dim > half_head_size_val) {
        const auto start = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        const auto stop = v0::Constant::create(ov::element::i64, ov::Shape{1}, {half_head_size_val});
        const auto step = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        const auto axes = v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        cos_sliced = std::make_shared<v8::Slice>(cos, start, stop, step, axes);
        sin_sliced = std::make_shared<v8::Slice>(sin, start, stop, step, axes);
    }

    // Unsqueeze cos/sin to 4D [?, 1, ?, head_size/2] to match RoPE fusion pattern
    ov::Output<ov::Node> cos_4d, sin_4d;
    const auto cos_out_rank = cos_sliced.get_partial_shape().rank();
    if (cos_out_rank.is_static() && cos_out_rank.get_length() == 2) {
        // cos is [seqlen, head_size/2] → [1, 1, seqlen, head_size/2]
        auto axes = v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 1});
        cos_4d = std::make_shared<v0::Unsqueeze>(cos_sliced, axes);
        sin_4d = std::make_shared<v0::Unsqueeze>(sin_sliced, axes);
    } else {
        // cos is [bs, seqlen, head_size/2] → [bs, 1, seqlen, head_size/2]
        auto axes = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        cos_4d = std::make_shared<v0::Unsqueeze>(cos_sliced, axes);
        sin_4d = std::make_shared<v0::Unsqueeze>(sin_sliced, axes);
    }

    // For partial rotation, split off the no-rotate tail of the head dimension.
    ov::Output<ov::Node> x_rotate = input_4d;
    ov::Output<ov::Node> x_no_rotate;
    if (partial) {
        const auto split_axis = v0::Constant::create(ov::element::i64, ov::Shape{}, {-1});
        const auto lengths = v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{rotary_dim, -1});
        auto split = std::make_shared<v1::VariadicSplit>(input_4d, split_axis, lengths);
        x_rotate = split->output(0);
        x_no_rotate = split->output(1);
    }

    // For interleaved mode, deinterleave first so the core RoPE formula is identical
    ov::Output<ov::Node> rope_input = x_rotate;
    std::shared_ptr<v0::Constant> perm_5d;
    if (interleaved) {
        perm_5d = v0::Constant::create(ov::element::i64, ov::Shape{5}, {0, 1, 2, 4, 3});
        const auto merge_4d = v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 0, 0, -1});
        const auto deinterleave_5d =
            v0::Constant::create(ov::element::i64, ov::Shape{5}, std::vector<int64_t>{0, 0, 0, half_head_size_val, 2});

        // Deinterleave: [bs,num_heads,seqlen,rot]
        //   → reshape [bs,num_heads,seqlen,rot/2,2]
        //   → transpose [bs,num_heads,seqlen,2,rot/2]
        //   → reshape [bs,num_heads,seqlen,rot]  (now [first_half, second_half])
        auto reshaped_5d = std::make_shared<v1::Reshape>(x_rotate, deinterleave_5d, true);
        auto transposed_5d = std::make_shared<v1::Transpose>(reshaped_5d, perm_5d);
        rope_input = std::make_shared<v1::Reshape>(transposed_5d, merge_4d, true);
    }

    // Core RoPE formula via shared decomposition helper.
    ov::pass::NodeRegistry rope_reg;
    ov::Output<ov::Node> output = ov::decomposition::rope(rope_reg, rope_input, cos_4d, sin_4d, half_head_size_val);

    // For interleaved mode, re-interleave the result
    if (interleaved) {
        // Re-interleave: [bs,num_heads,seqlen,rot]
        //   → reshape [bs,num_heads,seqlen,2,rot/2]
        //   → transpose [bs,num_heads,seqlen,rot/2,2]
        //   → reshape [bs,num_heads,seqlen,rot]
        const auto merge_4d = v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 0, 0, -1});
        const auto reinterleave_5d =
            v0::Constant::create(ov::element::i64, ov::Shape{5}, std::vector<int64_t>{0, 0, 0, 2, half_head_size_val});
        auto result_5d = std::make_shared<v1::Reshape>(output, reinterleave_5d, true);
        auto result_transposed = std::make_shared<v1::Transpose>(result_5d, perm_5d);
        output = std::make_shared<v1::Reshape>(result_transposed, merge_4d, true);  // [bs,num_heads,seqlen,rot]
    }

    // Append the unrotated tail back along the head dimension.
    if (partial) {
        output = std::make_shared<v0::Concat>(ov::OutputVector{output, x_no_rotate}, -1);
    }

    if (input_is_3d) {
        output = std::make_shared<v1::Transpose>(output, perm);  // [bs,seqlen,num_heads,headsize]
        output = std::make_shared<v1::Reshape>(output, input_shape,
                                               false);  // [bs,seqlen,hidden]
    }

    return {output};
}

ONNX_OP("RotaryEmbedding", OPSET_SINCE(1), com_microsoft::opset_1::rotary_embedding, MICROSOFT_DOMAIN);

}  // namespace ov::frontend::onnx::com_microsoft::opset_1
