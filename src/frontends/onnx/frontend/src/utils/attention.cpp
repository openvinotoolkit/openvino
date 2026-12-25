// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "utils/attention.hpp"

#include <cmath>
#include <limits>

#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/is_inf.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_not.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/power.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_logical_and.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/sqrt.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"

using namespace ov::op;

namespace ov::frontend::onnx::attention {

std::shared_ptr<ov::Node> get_dimensions(const std::shared_ptr<v3::ShapeOf>& shape, const std::vector<int>& dims) {
    static const auto zero = v0::Constant::create(ov::element::i32, ov::Shape{}, {0});
    const auto dims_const = v0::Constant::create(ov::element::i32, ov::Shape{dims.size()}, dims);
    return std::make_shared<v8::Gather>(shape, dims_const, zero);
}

std::shared_ptr<ov::Node> get_dimensions(const std::shared_ptr<ov::Node>& node, const std::vector<int>& dims) {
    return get_dimensions(std::make_shared<v3::ShapeOf>(node), dims);
}

// Reshape 3D input (batch, seq, num_heads * head_size) to 4D (batch, num_heads, seq, head_size).
ov::Output<ov::Node> reshape_3d_to_4d(const ov::Output<ov::Node>& input, int64_t num_heads) {
    auto reshape_pattern =
        v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 0, num_heads, -1});
    auto reshaped = std::make_shared<v1::Reshape>(input, reshape_pattern, true);
    auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
    return std::make_shared<v1::Transpose>(reshaped, perm);
}

// Reshape 4D output (batch, num_heads, seq, head_size) back to 3D (batch, seq, num_heads * head_size).
ov::Output<ov::Node> reshape_4d_to_3d(const ov::Output<ov::Node>& output) {
    auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
    auto transposed = std::make_shared<v1::Transpose>(output, perm);
    auto reshape_pattern = v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 0, -1});
    return std::make_shared<v1::Reshape>(transposed, reshape_pattern, true);
}

// Convert boolean mask to float additive mask: true -> 0.0, false -> mask_filter_value (default -inf).
ov::Output<ov::Node> convert_boolean_mask(const ov::Output<ov::Node>& mask,
                                          const ov::element::Type& type,
                                          float mask_filter_value) {
    auto zero = v0::Constant::create(type, ov::Shape{}, {0.0f});
    auto neg_large = v0::Constant::create(ov::element::f32, ov::Shape{}, {mask_filter_value});
    auto conv_neg_large = std::make_shared<v1::ConvertLike>(neg_large, zero);
    return std::make_shared<v1::Select>(mask, zero, conv_neg_large);
}

ov::Output<ov::Node> get_sequence_length(const ov::Output<ov::Node>& input) {
    auto zero = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    return std::make_shared<v0::Squeeze>(get_dimensions(std::make_shared<v3::ShapeOf>(input), {2}), zero);
}

ov::Output<ov::Node> build_fully_masked_rows(const ov::Output<ov::Node>& attn_mask) {
    ov::Output<ov::Node> masked;
    if (attn_mask.get_element_type() == ov::element::boolean) {
        masked = std::make_shared<v1::LogicalNot>(attn_mask);
    } else {
        masked = std::make_shared<v10::IsInf>(attn_mask, v10::IsInf::Attributes{true, false});
    }
    const auto rank = attn_mask.get_partial_shape().rank();
    if (rank.is_static() && rank.get_length() == 0) {
        return masked;
    }
    auto last_axis = v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
    if (rank.is_static()) {
        return std::make_shared<v1::ReduceLogicalAnd>(masked, last_axis, true);
    }
    // A rank-dynamic mask may be reshaped to a scalar later; a leading axis keeps the reduction valid for it.
    auto first_axis = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto expanded = std::make_shared<v0::Unsqueeze>(masked, first_axis);
    auto reduced = std::make_shared<v1::ReduceLogicalAnd>(expanded, last_axis, true);
    return std::make_shared<v0::Squeeze>(reduced, first_axis);
}

// Build an additive band mask: query i attends key j iff offset - left <= j - i <= offset + right, a negative
// window size leaving that side open. A scalar (or absent) offset yields (seq_q, seq_kv); a per-batch (B,) offset
// yields (B, 1, seq_q, seq_kv).
ov::Output<ov::Node> build_window_mask(const ov::Output<ov::Node>& Q,
                                       const ov::Output<ov::Node>& K,
                                       const ov::Output<ov::Node>& offset,
                                       int64_t left,
                                       int64_t right,
                                       float mask_filter_value) {
    OPENVINO_ASSERT(left >= 0 || right >= 0, "Attention window mask requires at least one bounded side");

    auto zero = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto one = v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    auto col = std::make_shared<v4::Range>(zero, get_sequence_length(K), one, ov::element::i64);  // (seq_kv,)
    auto row = std::make_shared<v4::Range>(zero, get_sequence_length(Q), one, ov::element::i64);  // (seq_q,)

    // diff[i, j] = col[j] - row[i]  -> (seq_q, seq_kv)
    auto axis1 = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto row_2d = std::make_shared<v0::Unsqueeze>(row, axis1);
    ov::Output<ov::Node> diff = std::make_shared<v1::Subtract>(col, row_2d);

    // rel[i, j] = j - (offset + i) is compared against the window sizes directly: adding a large window size to
    // the offset would overflow on plugins that lower i64 arithmetic to i32.
    ov::Output<ov::Node> rel = diff;
    const bool per_batch = offset.get_node() && offset.get_partial_shape().rank() != ov::Rank(0);
    if (per_batch) {
        auto offset_shape = v0::Constant::create(ov::element::i64, ov::Shape{3}, {-1, 1, 1});
        auto offset_3d = std::make_shared<v1::Reshape>(offset, offset_shape, false);  // (B, 1, 1)
        auto axis0 = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto diff_3d = std::make_shared<v0::Unsqueeze>(diff, axis0);  // (1, seq_q, seq_kv)
        rel = std::make_shared<v1::Subtract>(diff_3d, offset_3d);     // (B, seq_q, seq_kv)
    } else if (offset.get_node()) {
        rel = std::make_shared<v1::Subtract>(diff, offset);
    }

    ov::Output<ov::Node> allowed;
    if (right >= 0) {
        auto right_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {right});
        allowed = std::make_shared<v1::LessEqual>(rel, right_const);
    }
    if (left >= 0) {
        auto left_const = v0::Constant::create(ov::element::i64, ov::Shape{}, {-left});
        auto lower = std::make_shared<v1::GreaterEqual>(rel, left_const);
        allowed = allowed.get_node() ? std::make_shared<v1::LogicalAnd>(allowed, lower)->output(0) : lower->output(0);
    }
    if (per_batch) {
        allowed = std::make_shared<v0::Unsqueeze>(allowed, axis1);  // (B, 1, seq_q, seq_kv)
    }

    return convert_boolean_mask(allowed, Q.get_element_type(), mask_filter_value);
}

// Build an additive causal mask with bottom-right alignment. The result is (seq_q, seq_kv) and broadcasts over batch
// and heads.
ov::Output<ov::Node> build_causal_mask(const ov::Output<ov::Node>& Q,
                                       const ov::Output<ov::Node>& K,
                                       CausalKind kind,
                                       float mask_filter_value) {
    ov::Output<ov::Node> offset;
    if (kind == CausalKind::PAST) {
        offset = std::make_shared<v1::Subtract>(get_sequence_length(K), get_sequence_length(Q));  // scalar
    }
    return build_window_mask(Q, K, offset, /*left=*/-1, /*right=*/0, mask_filter_value);
}

// Build manual attention decomposition following ONNX opset-24 semantics.
// The mask passed in is already merged (attention + causal + padding) using -inf for disallowed
// positions. Order of operations: scale -> softcap -> mask -> softmax. When include_safe_softmax is
// true the fully-masked-row guard is applied (opset-23/-24); MultiHeadAttention passes false.
ov::OutputVector build_manual_attention(const ov::Output<ov::Node>& Q,
                                        const ov::Output<ov::Node>& K,
                                        const ov::Output<ov::Node>& V,
                                        const ov::Output<ov::Node>& attn_mask,
                                        float scale_attr,
                                        float softcap,
                                        int64_t qk_matmul_output_mode,
                                        bool include_safe_softmax,
                                        const ov::element::Type& softmax_precision,
                                        bool scale_inputs) {
    // 1-2. Scaled scores Q @ K^T * scale.
    std::shared_ptr<ov::Node> scaled_qk;
    if (scale_inputs) {
        // Scale Q and K by sqrt(scale) before the MatMul, as the ONNX reference does, so the unscaled product
        // cannot overflow low-precision types when the scaled scores are finite.
        ov::Output<ov::Node> q_factor;
        ov::Output<ov::Node> k_factor;
        if (scale_attr != 0.0f) {
            const float sqrt_scale = std::sqrt(std::abs(scale_attr));
            auto k_factor_f32 = v0::Constant::create(ov::element::f32, ov::Shape{}, {sqrt_scale});
            auto q_factor_f32 =
                v0::Constant::create(ov::element::f32, ov::Shape{}, {scale_attr < 0.0f ? -sqrt_scale : sqrt_scale});
            k_factor = std::make_shared<v1::ConvertLike>(k_factor_f32, K);
            q_factor = std::make_shared<v1::ConvertLike>(q_factor_f32, Q);
        } else {
            // sqrt(1 / sqrt(head_size)) = head_size ^ -0.25
            auto head_size = get_dimensions(std::make_shared<v3::ShapeOf>(Q), {3});
            auto head_size_f32 = std::make_shared<v0::Convert>(head_size, ov::element::f32);
            auto exponent = v0::Constant::create(ov::element::f32, ov::Shape{}, {-0.25f});
            auto factor_f32 = std::make_shared<v1::Power>(head_size_f32, exponent);
            q_factor = std::make_shared<v1::ConvertLike>(factor_f32, Q);
            k_factor = q_factor;
        }
        auto scaled_q = std::make_shared<v1::Multiply>(Q, q_factor);
        auto scaled_k = std::make_shared<v1::Multiply>(K, k_factor);
        scaled_qk = std::make_shared<v0::MatMul>(scaled_q, scaled_k, false, true);
    } else {
        auto qk = std::make_shared<v0::MatMul>(Q, K, false, true);
        if (scale_attr != 0.0f) {
            auto scale_f32 = v0::Constant::create(ov::element::f32, ov::Shape{}, {scale_attr});
            auto scale_node = std::make_shared<v1::ConvertLike>(scale_f32, qk);
            scaled_qk = std::make_shared<v1::Multiply>(qk, scale_node);
        } else {
            auto head_size = get_dimensions(std::make_shared<v3::ShapeOf>(Q), {3});
            auto head_size_f = std::make_shared<v1::ConvertLike>(head_size, Q);
            auto sqrt_head = std::make_shared<v0::Sqrt>(head_size_f);
            scaled_qk = std::make_shared<v1::Divide>(qk, sqrt_head);
        }
    }

    // 3. Apply softcap: softcap * tanh(scores / softcap)
    std::shared_ptr<ov::Node> capped = scaled_qk;
    if (softcap > 0.0f) {
        auto cap_f32 = v0::Constant::create(ov::element::f32, ov::Shape{}, {softcap});
        auto cap = std::make_shared<v1::ConvertLike>(cap_f32, scaled_qk);
        auto divided = std::make_shared<v1::Divide>(scaled_qk, cap);
        auto tanh_out = std::make_shared<v0::Tanh>(divided);
        capped = std::make_shared<v1::Multiply>(tanh_out, cap);
    }

    // 4. Apply the (already merged) additive attention mask
    std::shared_ptr<ov::Node> masked = std::make_shared<v1::Add>(capped, attn_mask);

    // 5. Softmax with an optional fully-masked-row guard: rows whose keys are all masked out (additive
    // mask of -inf) would yield NaN after softmax; opset-24 requires a zero output row instead.
    const bool cast_softmax = softmax_precision.is_static() && softmax_precision != masked->get_element_type();
    ov::Output<ov::Node> softmax_in = masked;
    if (cast_softmax)
        softmax_in = std::make_shared<v0::Convert>(masked, softmax_precision);
    std::shared_ptr<ov::Node> softmax_out = std::make_shared<v8::Softmax>(softmax_in, -1);

    if (include_safe_softmax) {
        // Zero rows without an attendable key, as the ONNX reference does: all softmax inputs or all additive
        // bias values are -inf. A NaN from overflowing scores of visible keys is kept.
        auto last_axis = v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto all_inputs_neg_inf = std::make_shared<v1::ReduceLogicalAnd>(
            std::make_shared<v10::IsInf>(softmax_in, v10::IsInf::Attributes{true, false}),
            last_axis,
            true);
        auto no_key = std::make_shared<v1::LogicalOr>(all_inputs_neg_inf, build_fully_masked_rows(attn_mask));
        auto zero_f32 = v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
        auto zero = std::make_shared<v1::ConvertLike>(zero_f32, softmax_out);
        softmax_out = std::make_shared<v1::Select>(no_key, zero, softmax_out);
    }

    if (cast_softmax)
        softmax_out = std::make_shared<v1::ConvertLike>(softmax_out, masked);

    ov::Output<ov::Node> qk_debug_output;
    switch (qk_matmul_output_mode) {
    case 0:
        qk_debug_output = scaled_qk->output(0);
        break;
    case 1:
        qk_debug_output = capped->output(0);
        break;
    case 2:
        qk_debug_output = masked->output(0);
        break;
    case 3:
        qk_debug_output = softmax_out->output(0);
        break;
    default:
        break;
    }

    // 6. softmax @ V
    auto output = std::make_shared<v0::MatMul>(softmax_out, V);

    return {output, qk_debug_output};
}

}  // namespace ov::frontend::onnx::attention
