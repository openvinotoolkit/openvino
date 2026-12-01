// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <limits>
#include <tuple>

#include "core/null_node.hpp"
#include "core/operator_set.hpp"
#include "exceptions.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/frontend/exception.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convert_like.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"
#include "utils/attention.hpp"
#include "utils/common.hpp"
#include "utils/split.hpp"

using namespace ov::op;
using namespace ov::frontend::onnx::attention;

namespace ov::frontend::onnx::com_microsoft {
namespace detail {
namespace {

// Split bias into Q, K, V parts and reshape each to (1, num_heads, 1, head_size) for broadcasting.
OutputVector split_bias(const Output<ov::Node>& bias,
                        const Output<ov::Node>& Q,
                        const Output<ov::Node>& K,
                        const Output<ov::Node>& V,
                        int64_t num_heads) {
    auto Q_shape = std::make_shared<v3::ShapeOf>(Q);
    auto K_shape = std::make_shared<v3::ShapeOf>(K);
    auto V_shape = std::make_shared<v3::ShapeOf>(V);
    auto Q_head_depth = get_dimensions(Q_shape, {3});
    auto K_head_depth = get_dimensions(K_shape, {3});
    auto V_head_depth = get_dimensions(V_shape, {3});
    auto num_heads_node = ov::op::v0::Constant::create(ov::element::i64, Shape{1}, {num_heads});
    auto Q_hidden_dim = std::make_shared<v1::Multiply>(Q_head_depth, num_heads_node);
    auto K_hidden_dim = std::make_shared<v1::Multiply>(K_head_depth, num_heads_node);
    auto V_hidden_dim = std::make_shared<v1::Multiply>(V_head_depth, num_heads_node);

    auto axis_node = v0::Constant::create(ov::element::i64, Shape{}, {0});
    auto split_lengths_node = std::make_shared<v0::Concat>(ov::NodeVector{Q_hidden_dim, K_hidden_dim, V_hidden_dim}, 0);
    auto variadic_split = std::make_shared<v1::VariadicSplit>(bias, axis_node, split_lengths_node);

    auto outputs = variadic_split->outputs();
    auto reshape_pattern = v0::Constant::create<int64_t>(ov::element::i64, ov::Shape{4}, {1, num_heads, 1, -1});
    outputs[0] = std::make_shared<v1::Reshape>(outputs[0], reshape_pattern, false);
    outputs[1] = std::make_shared<v1::Reshape>(outputs[1], reshape_pattern, false);
    outputs[2] = std::make_shared<v1::Reshape>(outputs[2], reshape_pattern, false);
    return outputs;
}

// Build 4D attention mask from key_padding_mask input, which can have rank 1, 2 or 3.
ov::Output<ov::Node> build_mask(const ov::Output<ov::Node>& key_padding_mask,
                                const ov::Output<ov::Node>& Q,
                                const ov::Output<ov::Node>& K,
                                float mask_filter_value) {
    auto q_shape = std::make_shared<v3::ShapeOf>(Q);
    auto k_shape = std::make_shared<v3::ShapeOf>(K);
    // Q is 4D: (B, heads, seq_q, head_size), K is 4D: (B, heads, seq_kv, head_size)
    auto seq_q = get_dimensions(q_shape, {2});
    auto seq_kv = get_dimensions(k_shape, {2});
    auto batch = get_dimensions(q_shape, {0});

    auto zero = v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto zero_1d = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto one = v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    auto one_1d = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});

    auto seq_q_scalar = std::make_shared<v0::Squeeze>(seq_q, zero);
    auto seq_kv_scalar = std::make_shared<v0::Squeeze>(seq_kv, zero);

    auto key_padding_rank = key_padding_mask.get_partial_shape().rank();
    FRONT_END_GENERAL_CHECK(key_padding_rank.is_static(), "'key_padding_mask' rank must be static");
    ov::Output<ov::Node> output_mask_3d;
    if (key_padding_rank.get_length() == 1) {
        // Column indices: [0, 1, ..., seq_kv-1]
        auto col_indices = std::make_shared<v4::Range>(zero, seq_kv_scalar, one, ov::element::i64);

        // Rank-1 mask may be the plain (B) key-length form or the packed (3*B+2) form
        // [key_len(B), cu_seqlen_q(B+1), cu_seqlen_k(B+1)] used by ORT's CUDA varlen fused kernels. ORT's own
        // CPU kernel (attention_helper.h PrepareMask/PreparePaddingMask) never reads past the first B elements
        // either -- the cu_seqlen_* tail only drives CUDA's flash/memory-efficient ragged-batch path, which has
        // no CPU-equivalent semantics to decompose. Matching CPU behavior: treat the first B values as per-batch
        // valid-key counts and ignore the rest.
        auto sliced = std::make_shared<v8::Slice>(key_padding_mask, zero_1d, batch, one_1d, zero_1d);
        // Unsqueeze mask to (B, 1)
        auto converted = std::make_shared<v0::Convert>(sliced, ov::element::i64);
        auto batch_indices = std::make_shared<v0::Unsqueeze>(converted, one_1d);

        auto is_allowed = std::make_shared<v1::Greater>(batch_indices, col_indices);

        auto mask_3d = std::make_shared<v0::Unsqueeze>(is_allowed, one_1d);  // (B, 1, seq_kv)

        auto broadcast_shape = std::make_shared<v0::Concat>(ov::NodeVector{batch, seq_q, seq_kv}, 0);
        output_mask_3d = std::make_shared<v1::Broadcast>(mask_3d, broadcast_shape);
    } else if (key_padding_rank.get_length() == 2) {
        auto mask_3d = std::make_shared<v0::Unsqueeze>(key_padding_mask, one_1d);  // (B, 1, seq_kv)
        auto converted = std::make_shared<v0::Convert>(mask_3d, ov::element::boolean);
        auto broadcast_shape = std::make_shared<v0::Concat>(ov::NodeVector{batch, seq_q, seq_kv}, 0);
        output_mask_3d = std::make_shared<v1::Broadcast>(converted, broadcast_shape);
    } else {
        FRONT_END_GENERAL_CHECK(key_padding_rank.get_length() == 3,
                                "Expected 'key_padding_mask' to have a rank of 1, 2 or 3, got: ",
                                key_padding_rank.get_length());
        output_mask_3d = std::make_shared<v0::Convert>(key_padding_mask, ov::element::boolean);
    }
    // Convert boolean to additive float mask: true -> 0.0, false -> -10000.0
    auto output_mask_4d = std::make_shared<v0::Unsqueeze>(output_mask_3d, one_1d);  // (B, 1, seq_q, seq_kv)
    return convert_boolean_mask(output_mask_4d, Q.get_element_type(), mask_filter_value);
}

// QKV input packing mode, mirrors ORT's AttentionQkvFormat subset reachable by MultiHeadAttention
// (Q_K_V_BSNH, Q_K_V_BSNH_BNSH_BNSH, Q_KV_BSNH_BSN2H, QKV_BSN3H -- QKV_BS3NH is DecoderMaskedMultiHeadAttention-only
// and never reached here).
enum class QkvFormat {
    REGULAR,          // Q, K, V all separate, K/V 3D (B, L, D)
    CROSS_ATTENTION,  // Q separate, K/V pre-transposed 4D (B, N, L, H), no bias/cache on K/V
    PACKED_QKV,       // Q holds concatenated Q/K/V, rank 5 (B, S, N, 3, H)
    PACKED_KV,        // K holds concatenated K/V, rank 5 (B, L, N, 2, H)
};

// Handle different input formats for Q, K, V: separate vs packed. Returns {Q, K, V} in (batch, num_heads, seq_len,
// head_size) and the detected QkvFormat.
std::tuple<ov::OutputVector, QkvFormat> prepare_qkv(const ov::frontend::onnx::Node& node,
                                                    const ov::OutputVector& inputs,
                                                    int64_t num_heads) {
    ov::Output<ov::Node> Q, K, V;
    bool key_valid = common::is_input_valid(node, 1);
    bool value_valid = common::is_input_valid(node, 2);
    CHECK_VALID_NODE(node, key_valid || !value_valid, "'value' input requires 'key' input to also be present");

    bool is_packed_QKV = !key_valid && !value_valid;
    bool is_packed_KV = !value_valid && !is_packed_QKV;
    bool is_cross_attn = false;

    if (is_packed_QKV) {
        // Packed QKV: split input 0 into Q, K, V
        // In this case input[0] should have shape (batch_size, kv_sequence_length, num_heads, 3, head_size)
        auto q_rank = inputs[0].get_partial_shape().rank();
        CHECK_VALID_NODE(node,
                         q_rank.is_dynamic() || q_rank.get_length() == 5,
                         "Packed QKV format requires 'query' of rank 5 (batch, seq, num_heads, 3, head_size), got "
                         "rank: ",
                         q_rank);
        auto split = ov::op::util::make_split(inputs[0], 3, 3);
        auto reshape_pattern = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 0, -1});
        auto reshaped_Q = std::make_shared<v1::Reshape>(split[0], reshape_pattern, true);
        auto reshaped_K = std::make_shared<v1::Reshape>(split[1], reshape_pattern, true);
        auto reshaped_V = std::make_shared<v1::Reshape>(split[2], reshape_pattern, true);
        auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        Q = std::make_shared<v1::Transpose>(reshaped_Q, perm);
        K = std::make_shared<v1::Transpose>(reshaped_K, perm);
        V = std::make_shared<v1::Transpose>(reshaped_V, perm);
    } else if (is_packed_KV) {
        // Packed KV: input 1 is K/V concatenated; split into K and V
        // Q should be 3D in this case
        Q = reshape_3d_to_4d(inputs[0], num_heads);
        // In this case input[1] should have shape (batch_size, kv_sequence_length, num_heads, 2, head_size)
        auto kv_rank = inputs[1].get_partial_shape().rank();
        CHECK_VALID_NODE(node,
                         kv_rank.is_dynamic() || kv_rank.get_length() == 5,
                         "Packed KV format requires 'key' of rank 5 (batch, kv_seq, num_heads, 2, head_size), got "
                         "rank: ",
                         kv_rank);
        auto split = ov::op::util::make_split(inputs[1], 2, 3);
        auto reshape_pattern = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 0, 0, -1});
        auto reshaped_K = std::make_shared<v1::Reshape>(split[0], reshape_pattern, true);
        auto reshaped_V = std::make_shared<v1::Reshape>(split[1], reshape_pattern, true);
        auto perm = v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        K = std::make_shared<v1::Transpose>(reshaped_K, perm);
        V = std::make_shared<v1::Transpose>(reshaped_V, perm);
    } else {
        Q = reshape_3d_to_4d(inputs[0], num_heads);

        K = inputs[1];
        V = inputs[2];
        // Check if this is cross-attention: K and V are 4D in this case
        auto k_rank = K.get_partial_shape().rank();
        auto v_rank = V.get_partial_shape().rank();
        if (k_rank.is_static() && v_rank.is_static()) {
            bool kv_is_3d = (k_rank.get_length() == 3) && (v_rank.get_length() == 3);
            is_cross_attn = (k_rank.get_length() == 4) && (v_rank.get_length() == 4);
            CHECK_VALID_NODE(node,
                             kv_is_3d || is_cross_attn,
                             "KV input rank must be 3 or 4, got: ",
                             k_rank.get_length(),
                             v_rank.get_length());
        }
        if (!is_cross_attn) {
            // For self-attention, reshape K and V to 4D
            K = reshape_3d_to_4d(K, num_heads);
            V = reshape_3d_to_4d(V, num_heads);
        }
    }
    QkvFormat format = is_packed_QKV   ? QkvFormat::PACKED_QKV
                       : is_packed_KV  ? QkvFormat::PACKED_KV
                       : is_cross_attn ? QkvFormat::CROSS_ATTENTION
                                       : QkvFormat::REGULAR;
    return {{Q, K, V}, format};
}

// Apply beam search cache indirection to reorder cached K/V by beam indices.
ov::OutputVector apply_cache_indirection(const ov::Output<ov::Node>& cache_K,
                                         const ov::Output<ov::Node>& cache_V,
                                         const ov::Output<ov::Node>& indirection_input,
                                         const ov::Output<ov::Node>& past_seq_len_1d) {
    auto zero_1d = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto one_1d = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto axis_2 = v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});

    ov::Output<ov::Node> cache_indirection =
        std::make_shared<v8::Slice>(indirection_input, zero_1d, past_seq_len_1d, one_1d, axis_2);
    auto indirection_shape = std::make_shared<v3::ShapeOf>(cache_indirection);
    auto cache_shape = std::make_shared<v3::ShapeOf>(cache_K);
    auto num_beams = get_dimensions(indirection_shape, {1});
    auto indirection_batch = get_dimensions(indirection_shape, {0});
    auto cache_num_heads = get_dimensions(cache_shape, {1});
    auto cache_head_size = get_dimensions(cache_shape, {3});
    auto reshape_pattern = std::make_shared<v0::Concat>(
        ov::OutputVector{indirection_batch, num_beams, cache_num_heads, past_seq_len_1d, cache_head_size},
        0);
    ov::Output<ov::Node> cache_K_out = std::make_shared<v1::Reshape>(cache_K, reshape_pattern, false);
    ov::Output<ov::Node> cache_V_out = std::make_shared<v1::Reshape>(cache_V, reshape_pattern, false);

    auto indirection_reshape_pattern =
        std::make_shared<v0::Concat>(ov::OutputVector{indirection_batch, num_beams, one_1d, past_seq_len_1d, one_1d},
                                     0);
    cache_indirection = std::make_shared<v1::Reshape>(cache_indirection, indirection_reshape_pattern, false);
    cache_indirection = std::make_shared<v1::Broadcast>(cache_indirection, reshape_pattern);

    // Gather with indirection: (B * beam_num, seq_kv)
    cache_K_out = std::make_shared<v6::GatherElements>(cache_K_out, cache_indirection, 1);
    cache_V_out = std::make_shared<v6::GatherElements>(cache_V_out, cache_indirection, 1);

    cache_K_out = std::make_shared<v1::Reshape>(cache_K_out, cache_shape, false);
    cache_V_out = std::make_shared<v1::Reshape>(cache_V_out, cache_shape, false);
    return {cache_K_out, cache_V_out};
}

// Handle KV cache: buffer sharing, cache indirection, and concatenation with current K/V.
// Modifies K, V by prepending cached values. Returns {present_key, present_value}.
ov::OutputVector apply_kv_cache(const ov::Output<ov::Node>& K,
                                const ov::Output<ov::Node>& V,
                                const ov::OutputVector& inputs,
                                bool has_buffer_sharing,
                                bool has_cache_indirection) {
    ov::Output<ov::Node> present_key, present_value;
    ov::Output<ov::Node> cache_K = inputs[6];
    ov::Output<ov::Node> cache_V = inputs[7];
    if (has_buffer_sharing) {
        auto past_seq_len_converted = std::make_shared<v0::Convert>(inputs[8], ov::element::i64);
        auto new_shape = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto past_seq_len_1d = std::make_shared<v1::Reshape>(past_seq_len_converted, new_shape, false);

        auto k_shape = std::make_shared<v3::ShapeOf>(K);
        auto seq_kv = get_dimensions(k_shape, {2});

        // First, update the present values
        auto start = std::make_shared<v0::Squeeze>(past_seq_len_1d);
        auto end = std::make_shared<v0::Squeeze>(std::make_shared<v1::Add>(past_seq_len_1d, seq_kv));
        auto step = v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
        auto axis_2 = v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto indices = std::make_shared<v4::Range>(start, end, step, ov::element::i64);
        present_key = std::make_shared<v3::ScatterUpdate>(cache_K, indices, K, axis_2);
        present_value = std::make_shared<v3::ScatterUpdate>(cache_V, indices, V, axis_2);

        // Then slice the past values
        auto zero_1d = v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto one_1d = v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        cache_K = std::make_shared<v8::Slice>(cache_K, zero_1d, past_seq_len_1d, one_1d, axis_2);
        cache_V = std::make_shared<v8::Slice>(cache_V, zero_1d, past_seq_len_1d, one_1d, axis_2);
        if (has_cache_indirection) {
            auto kv_cache_with_indirection = apply_cache_indirection(cache_K, cache_V, inputs[9], past_seq_len_1d);
            cache_K = kv_cache_with_indirection[0];
            cache_V = kv_cache_with_indirection[1];
        }
    }

    auto K_out = std::make_shared<v0::Concat>(ov::OutputVector{cache_K, K}, 2);
    auto V_out = std::make_shared<v0::Concat>(ov::OutputVector{cache_V, V}, 2);
    // If buffer sharing is disabled, present_key and present_value are K and V after concatenation
    if (!has_buffer_sharing) {
        present_key = K_out;
        present_value = V_out;
    }
    return {K_out, V_out, present_key, present_value};
}

}  // namespace
}  // namespace detail

namespace opset_1 {
ov::OutputVector multi_head_attention(const ov::frontend::onnx::Node& node) {
    auto inputs = node.get_ov_inputs();
    const auto num_inputs = inputs.size();
    CHECK_VALID_NODE(node, num_inputs >= 1, "MultiHeadAttention expects at least 1 input, got: ", num_inputs);

    int64_t num_heads = node.get_attribute_value<int64_t>("num_heads");
    float mask_filter_value = node.get_attribute_value<float>("mask_filter_value", -10000.0f);
    bool unidirectional = static_cast<bool>(node.get_attribute_value<int64_t>("unidirectional", 0));
    float scale_attr = node.get_attribute_value<float>("scale", 0);

    // Required inputs
    CHECK_VALID_NODE(node, num_heads > 0, "num_heads attribute should be > 0");
    auto [qkv, qkv_format] = detail::prepare_qkv(node, inputs, num_heads);
    auto Q = qkv[0], K = qkv[1], V = qkv[2];
    bool is_regular_QKV = qkv_format == detail::QkvFormat::REGULAR;

    size_t num_outputs = node.get_outputs_size();
    const auto& output_names = node.get_output_names();
    bool wants_present_key = num_outputs > 1 && !output_names[1].get().empty();
    bool wants_present_value = num_outputs > 2 && !output_names[2].get().empty();
    // ORT (CUDA) rejects present_key/present_value outputs for packed QKV/KV and cross-attention formats
    // outright, even without a past_key/past_value input -- those formats never own a KV cache.
    CHECK_VALID_NODE(node,
                     !(wants_present_key || wants_present_value) || is_regular_QKV,
                     "'present_key'/'present_value' outputs are not supported with packed QKV/KV or "
                     "cross-attention input formats");

    // Optional inputs
    bool has_bias = common::is_input_valid(node, 3);
    bool has_key_padding_mask = common::is_input_valid(node, 4);
    bool has_attention_bias = common::is_input_valid(node, 5);
    bool has_past_key = common::is_input_valid(node, 6);
    bool has_past_value = common::is_input_valid(node, 7);
    bool has_buffer_sharing = common::is_input_valid(node, 8);
    bool has_cache_indirection = common::is_input_valid(node, 9);

    CHECK_VALID_NODE(node,
                     !has_cache_indirection || has_buffer_sharing,
                     "cache_indirection is only supported in buffer_sharing mode");

    CHECK_VALID_NODE(node,
                     !has_buffer_sharing || has_past_key,
                     "buffer_sharing is supported when past key/value are present");

    CHECK_VALID_NODE(node,
                     has_past_key == has_past_value,
                     "past_key and past_value must be both present or both absent");
    CHECK_VALID_NODE(node,
                     !has_past_key || is_regular_QKV,
                     "past_key and past_value are only supported in unpacked 3D case");

    CHECK_VALID_NODE(node,
                     !has_bias || qkv_format != detail::QkvFormat::PACKED_KV,
                     "'bias' input is not supported together with packed key/value (packed KV format)");
    if (has_bias) {
        auto bias_splits = detail::split_bias(inputs[3], Q, K, V, num_heads);
        Q = std::make_shared<v1::Add>(Q, bias_splits[0]);
        // Cross-attention K/V are pre-transposed cache tensors (ORT assumes their bias is already folded in,
        // i.e. zero here) -- only Q gets a bias add in that mode.
        if (qkv_format != detail::QkvFormat::CROSS_ATTENTION) {
            K = std::make_shared<v1::Add>(K, bias_splits[1]);
            V = std::make_shared<v1::Add>(V, bias_splits[2]);
        }
    }

    ov::Output<ov::Node> present_key = K;
    ov::Output<ov::Node> present_value = V;
    if (has_past_key) {
        auto kv_cache_result = detail::apply_kv_cache(K, V, inputs, has_buffer_sharing, has_cache_indirection);
        K = kv_cache_result[0];
        V = kv_cache_result[1];
        present_key = kv_cache_result[2];
        present_value = kv_cache_result[3];
    }

    ov::Output<ov::Node> attn_mask;
    if (has_key_padding_mask) {
        attn_mask = inputs[4];
        auto attn_rank = attn_mask.get_partial_shape().rank();
        CHECK_VALID_NODE(node, attn_rank.is_static(), "Attention rank must be static, got rank: ", attn_rank);

        attn_mask = detail::build_mask(attn_mask, Q, K, mask_filter_value);
    } else {
        auto zero_f32 = v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
        attn_mask = std::make_shared<v1::ConvertLike>(zero_f32, Q);
    }

    // Build an explicit unidirectional mask rather than using the SDPA op's is_causal flag, because the flag
    // is implemented inconsistently across backends (CPU: bottom-right offset, GPU: top-left).
    // An explicit additive mask gives identical results on every backend. The mask uses
    // offset = past_sequence_length when a KV cache is present and 0 otherwise — the bottom-right
    // alignment according to the ONNX Attention spec (confirmed by onnx/onnx#8068).
    if (unidirectional) {
        auto kind = has_past_key ? CausalKind::PAST : CausalKind::NONE;
        const auto type = Q.get_element_type();
        const float lowest = type == ov::element::f16 ? static_cast<float>(std::numeric_limits<ov::float16>::lowest())
                             : type == ov::element::bf16
                                 ? static_cast<float>(std::numeric_limits<ov::bfloat16>::lowest())
                                 : std::numeric_limits<float>::lowest();
        auto unidirectional_mask = build_causal_mask(Q, K, kind, lowest);
        if (has_key_padding_mask) {
            const auto zero = v0::Constant::create(type, ov::Shape{}, {0});
            const auto allowed = std::make_shared<v1::Equal>(unidirectional_mask, zero);
            attn_mask = std::make_shared<v1::Select>(allowed, attn_mask, unidirectional_mask);
        } else {
            attn_mask = unidirectional_mask;
        }
        has_key_padding_mask = true;
    }

    if (has_attention_bias) {
        auto attention_bias = inputs[5];
        auto bias_rank = attention_bias.get_partial_shape().rank();
        CHECK_VALID_NODE(node,
                         bias_rank.is_static() && bias_rank.get_length() == 4,
                         "attention_bias must have rank 4, got: ",
                         bias_rank);
        // ORT only allows broadcasting attention_bias on batch (dim 0) and heads (dim 1); seq_q (dim 2) and
        // total_seq_kv (dim 3, K here already includes any past cache) must match exactly. Only checked when
        // both sides are statically known -- real ONNX exports mostly carry dynamic batch/seq dims, where this
        // is left to runtime broadcasting.
        const auto& bias_shape = attention_bias.get_partial_shape();
        const auto& q_shape = Q.get_partial_shape();
        const auto& k_shape = K.get_partial_shape();
        if (bias_shape[0].is_static() && q_shape[0].is_static()) {
            CHECK_VALID_NODE(node,
                             bias_shape[0].get_length() == 1 || bias_shape[0].get_length() == q_shape[0].get_length(),
                             "attention_bias dimension 0 must be batch_size or 1, got: ",
                             bias_shape[0].get_length());
        }
        if (bias_shape[1].is_static()) {
            CHECK_VALID_NODE(node,
                             bias_shape[1].get_length() == 1 || bias_shape[1].get_length() == num_heads,
                             "attention_bias dimension 1 must be num_heads or 1, got: ",
                             bias_shape[1].get_length());
        }
        if (bias_shape[2].is_static() && q_shape[2].is_static()) {
            CHECK_VALID_NODE(node,
                             bias_shape[2].get_length() == q_shape[2].get_length(),
                             "attention_bias dimension 2 must equal sequence_length (",
                             q_shape[2].get_length(),
                             "), got: ",
                             bias_shape[2].get_length());
        }
        if (bias_shape[3].is_static() && k_shape[2].is_static()) {
            CHECK_VALID_NODE(node,
                             bias_shape[3].get_length() == k_shape[2].get_length(),
                             "attention_bias dimension 3 must equal total_sequence_length (",
                             k_shape[2].get_length(),
                             "), got: ",
                             bias_shape[3].get_length());
        }
        if (has_key_padding_mask) {
            attn_mask = std::make_shared<v1::Add>(attn_mask, attention_bias);
        } else {
            attn_mask = attention_bias;
        }
        has_key_padding_mask = true;
    }

    ov::Output<ov::Node> Y;
    ov::Output<ov::Node> qk_debug_output;

    bool needs_qk_output = output_names.size() > 3 && !output_names[3].get().empty();

    if (needs_qk_output) {
        // Manual decomposition path. Use ONNX Runtime MHA semantics: no fully-masked-row guard
        // (masked positions carry a finite mask_filter_value, so softmax stays finite).
        auto results = build_manual_attention(Q,
                                              K,
                                              V,
                                              attn_mask,
                                              scale_attr,
                                              0.0f /*softcap*/,
                                              2 /*qk_matmul_output_mode*/,
                                              false /*include_safe_softmax*/);
        Y = results[0];
        qk_debug_output = results[1];
    } else {
        ov::OutputVector inputs{Q, K, V, attn_mask};
        if (scale_attr != 0.0f) {
            auto scale_f32 = v0::Constant::create(ov::element::f32, ov::Shape{}, {scale_attr});
            inputs.push_back(std::make_shared<v1::ConvertLike>(scale_f32, Q));
        }

        Y = std::make_shared<v13::ScaledDotProductAttention>(inputs, false)->output(0);
    }

    Y = reshape_4d_to_3d(Y);

    // Output names from the ONNX graph determine which outputs are actually requested.
    // Empty names indicate unused optional outputs — push NullNode for those to avoid
    // creating shared input/output parameters that confuse port resolution.
    ov::OutputVector results{Y};

    if (num_outputs > 1) {
        results.push_back(wants_present_key ? present_key : std::make_shared<NullNode>()->output(0));
    }
    if (num_outputs > 2) {
        results.push_back(wants_present_value ? present_value : std::make_shared<NullNode>()->output(0));
    }
    if (num_outputs > 3) {
        if (qk_debug_output.get_node() && !output_names[3].get().empty()) {
            results.push_back(qk_debug_output);
        } else {
            results.push_back(std::make_shared<NullNode>()->output(0));
        }
    }

    return results;
}

ONNX_OP("MultiHeadAttention", OPSET_SINCE(1), com_microsoft::opset_1::multi_head_attention, MICROSOFT_DOMAIN);
}  // namespace opset_1

}  // namespace ov::frontend::onnx::com_microsoft
