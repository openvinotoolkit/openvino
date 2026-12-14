// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/op/group_query_attention.hpp"

#include <algorithm>
#include <cmath>

#include "itt.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/validation_util.hpp"

namespace ov::op::internal {

std::ostream& operator<<(std::ostream& s, const GroupQueryAttentionQuantType& quant_type) {
    return s << as_string(quant_type);
}

std::ostream& operator<<(std::ostream& s, const GroupQueryAttentionQKOutput& qk_output) {
    return s << as_string(qk_output);
}

std::ostream& operator<<(std::ostream& s, const GroupQueryAttentionPresentKV& present_kv) {
    return s << as_string(present_kv);
}

}  // namespace ov::op::internal

namespace ov {

template <>
OPENVINO_API EnumNames<op::internal::GroupQueryAttentionQuantType>&
EnumNames<op::internal::GroupQueryAttentionQuantType>::get() {
    static auto enum_names = EnumNames<op::internal::GroupQueryAttentionQuantType>(
        "op::internal::GroupQueryAttentionQuantType",
        {{"NONE", op::internal::GroupQueryAttentionQuantType::NONE},
         {"PER_TENSOR", op::internal::GroupQueryAttentionQuantType::PER_TENSOR},
         {"PER_CHANNEL", op::internal::GroupQueryAttentionQuantType::PER_CHANNEL}});
    return enum_names;
}

AttributeAdapter<op::internal::GroupQueryAttentionQuantType>::~AttributeAdapter() = default;

template <>
OPENVINO_API EnumNames<op::internal::GroupQueryAttentionQKOutput>&
EnumNames<op::internal::GroupQueryAttentionQKOutput>::get() {
    static auto enum_names = EnumNames<op::internal::GroupQueryAttentionQKOutput>(
        "op::internal::GroupQueryAttentionQKOutput",
        {{"NONE", op::internal::GroupQueryAttentionQKOutput::NONE},
         {"BEFORE_SOFTMAX", op::internal::GroupQueryAttentionQKOutput::BEFORE_SOFTMAX},
         {"AFTER_SOFTMAX", op::internal::GroupQueryAttentionQKOutput::AFTER_SOFTMAX}});
    return enum_names;
}

AttributeAdapter<op::internal::GroupQueryAttentionQKOutput>::~AttributeAdapter() = default;

template <>
OPENVINO_API EnumNames<op::internal::GroupQueryAttentionPresentKV>&
EnumNames<op::internal::GroupQueryAttentionPresentKV>::get() {
    static auto enum_names = EnumNames<op::internal::GroupQueryAttentionPresentKV>(
        "op::internal::GroupQueryAttentionPresentKV",
        {{"AUTO", op::internal::GroupQueryAttentionPresentKV::AUTO},
         {"GROWING", op::internal::GroupQueryAttentionPresentKV::GROWING},
         {"RUNTIME", op::internal::GroupQueryAttentionPresentKV::RUNTIME}});
    return enum_names;
}

AttributeAdapter<op::internal::GroupQueryAttentionPresentKV>::~AttributeAdapter() = default;

}  // namespace ov

namespace ov::op::internal {

GroupQueryAttention::GroupQueryAttention(const OutputVector& args,
                                         int64_t num_heads,
                                         int64_t kv_num_heads,
                                         float scale,
                                         bool do_rotary,
                                         bool rotary_interleaved,
                                         int64_t kv_cache_bit_width,
                                         GroupQueryAttentionQuantType k_quant_type,
                                         GroupQueryAttentionQuantType v_quant_type,
                                         int64_t local_window_size,
                                         bool sliding_window_cache,
                                         bool smooth_softmax,
                                         bool causal,
                                         float softcap,
                                         float qk_norm_epsilon,
                                         GroupQueryAttentionQKOutput qk_output,
                                         GroupQueryAttentionPresentKV present_kv)
    : Op(args),
      m_num_heads(num_heads),
      m_kv_num_heads(kv_num_heads),
      m_scale(scale),
      m_do_rotary(do_rotary),
      m_rotary_interleaved(rotary_interleaved),
      m_kv_cache_bit_width(kv_cache_bit_width),
      m_k_quant_type(k_quant_type),
      m_v_quant_type(v_quant_type),
      m_local_window_size(local_window_size),
      m_sliding_window_cache(sliding_window_cache),
      m_smooth_softmax(smooth_softmax),
      m_causal(causal),
      m_softcap(softcap),
      m_qk_norm_epsilon(qk_norm_epsilon),
      m_qk_output(qk_output),
      m_present_kv(present_kv) {
    constructor_validate_and_infer_types();
}

void GroupQueryAttention::validate_and_infer_types() {
    OV_OP_SCOPE(GroupQueryAttention_validate_and_infer_types);
    // GroupQueryAttention expects the following inputs:
    // query, key, value, past_key, past_value, seqlens_k, total_sequence_length.
    // In the rotary embedding case, following inputs are also required: cos_cache, sin_cache.
    // All qkv tensors should have the shape [batch, num_heads, seq_len, head_size] ([B, N, S, H]).
    // The operation produces three outputs:
    // 1. Output tensor of shape [B, S, N * H].
    // 2. Present_key tensor of shape [B, N, S, H].
    // 3. Present_value tensor of shape [B, N, S, H].
    // Note: seqlens_k represents the number of 1's in the attention_mask minus 1.

    const auto input_name = [](GroupQueryAttentionInputs input) -> const char* {
        switch (input) {
        case GroupQueryAttentionInputs::QUERY:
            return "query";
        case GroupQueryAttentionInputs::KEY:
            return "key";
        case GroupQueryAttentionInputs::VALUE:
            return "value";
        case GroupQueryAttentionInputs::PAST_KEY:
            return "past_key";
        case GroupQueryAttentionInputs::PAST_VALUE:
            return "past_value";
        case GroupQueryAttentionInputs::SEQLENS_K:
            return "seqlens_k";
        case GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH:
            return "total_sequence_length";
        case GroupQueryAttentionInputs::COS_CACHE:
            return "cos_cache";
        case GroupQueryAttentionInputs::SIN_CACHE:
            return "sin_cache";
        case GroupQueryAttentionInputs::POSITION_IDS:
            return "position_ids";
        case GroupQueryAttentionInputs::ATTENTION_BIAS:
            return "attention_bias";
        case GroupQueryAttentionInputs::HEAD_SINK:
            return "head_sink";
        case GroupQueryAttentionInputs::K_SCALE:
            return "k_scale";
        case GroupQueryAttentionInputs::V_SCALE:
            return "v_scale";
        case GroupQueryAttentionInputs::Q_NORM_WEIGHT:
            return "q_norm_weight";
        case GroupQueryAttentionInputs::K_NORM_WEIGHT:
            return "k_norm_weight";
        case GroupQueryAttentionInputs::QUERY_SEQLENS:
            return "query_seqlens";
        }
        return "unknown";
    };

    const auto is_present = [&](GroupQueryAttentionInputs input) {
        const auto pos = static_cast<size_t>(input);
        if (pos >= get_input_size())
            return false;
        if (!ov::util::is_empty_constant_tensor(input_value(pos)))
            return true;
        // A zero-row key or value is data in shared-KV mode, even after constant folding.
        const auto& shape = get_input_partial_shape(pos);
        return (input == GroupQueryAttentionInputs::KEY || input == GroupQueryAttentionInputs::VALUE) &&
               shape.rank() == 4 && shape[2] == 0;
    };
    const auto is_typed_empty_past = [&](GroupQueryAttentionInputs input) {
        const auto pos = static_cast<size_t>(input);
        if (pos >= get_input_size() || !ov::util::is_empty_constant_tensor(input_value(pos))) {
            return false;
        }
        const auto& shape = get_input_partial_shape(pos);
        return shape.rank().is_static() && shape.rank().get_length() == 4 && get_input_element_type(pos).is_static();
    };

    const auto check_input = [&](GroupQueryAttentionInputs input,
                                 std::initializer_list<Rank> allowed_ranks,
                                 const std::vector<element::Type>& allowed_types,
                                 bool required = true) {
        const auto pos = static_cast<size_t>(input);
        const bool present = is_present(input);
        NODE_VALIDATION_CHECK(this,
                              !required || present,
                              "GroupQueryAttention requires ",
                              input_name(input),
                              " (ONNX input ",
                              pos,
                              ") to be present");

        if (!present) {
            return;
        }

        const auto& rank = get_input_partial_shape(pos).rank();
        const auto& type = get_input_element_type(pos);

        NODE_VALIDATION_CHECK(
            this,
            rank.is_dynamic() || allowed_ranks.size() == 0 || ov::util::is_rank_compatible_any_of(rank, allowed_ranks),
            "Rank of `",
            input_name(input),
            "` input is not compatible with allowed ranks; got ",
            rank,
            ".");

        NODE_VALIDATION_CHECK(this,
                              type.is_dynamic() || allowed_types.empty() ||
                                  std::find(allowed_types.begin(), allowed_types.end(), type) != allowed_types.end(),
                              "Element type of `",
                              input_name(input),
                              "` input is not compatible with allowed element types; got ",
                              type,
                              ".");
    };

    const auto integral_types = []() {
        std::vector<element::Type> types;
        for (const auto& type_info : element::Type::get_known_types()) {
            if (type_info->is_integral_number()) {
                types.push_back(*type_info);
            }
        }
        return types;
    }();

    NODE_VALIDATION_CHECK(this,
                          m_softcap >= 0.0f,
                          "GroupQueryAttention expects softcap >= 0 (0 disables it), got: ",
                          m_softcap);
    NODE_VALIDATION_CHECK(this, m_num_heads > 0, "GroupQueryAttention expects num_heads > 0, got: ", m_num_heads);
    NODE_VALIDATION_CHECK(this,
                          m_kv_num_heads > 0,
                          "GroupQueryAttention expects kv_num_heads > 0, got: ",
                          m_kv_num_heads);
    NODE_VALIDATION_CHECK(this,
                          m_num_heads % m_kv_num_heads == 0,
                          "GroupQueryAttention expects num_heads to be divisible by kv_num_heads, got ",
                          m_num_heads,
                          " and ",
                          m_kv_num_heads);

    // Base input checks in input_check-style form: required + rank/type whitelist.
    // Activations: the ONNX spec type T (f32, f16, bf16).
    const std::vector<element::Type> float_types{element::f32, element::f16, element::bf16};
    check_input(GroupQueryAttentionInputs::QUERY, {4}, float_types);
    check_input(GroupQueryAttentionInputs::KEY, {4}, float_types);
    check_input(GroupQueryAttentionInputs::VALUE, {4}, float_types);
    // An absent past (empty Constant) is an empty KV cache; past_key and past_value come as a pair.
    check_input(GroupQueryAttentionInputs::PAST_KEY,
                {4},
                {element::f32, element::f16, element::bf16, element::i8, element::u8, element::f8e4m3},
                false);
    check_input(GroupQueryAttentionInputs::PAST_VALUE,
                {4},
                {element::f32, element::f16, element::bf16, element::i8, element::u8, element::f8e4m3},
                false);
    // RemoveEmptyKVInputs replaces a zero-sized past Parameter with a rank-4 Constant of the same type and shape.
    // The frontend uses a rank-1 {0} Constant when ONNX omits past; infer its layout from KEY, but reject quantization
    // because the floating-point KEY cannot identify the cache type.
    const bool has_past = is_present(GroupQueryAttentionInputs::PAST_KEY);
    const bool has_past_value = is_present(GroupQueryAttentionInputs::PAST_VALUE);
    NODE_VALIDATION_CHECK(this,
                          has_past == has_past_value,
                          "GroupQueryAttention expects past_key and past_value to be both present or both absent");
    const bool has_past_layout = has_past || is_typed_empty_past(GroupQueryAttentionInputs::PAST_KEY);
    const bool has_past_value_layout = has_past_value || is_typed_empty_past(GroupQueryAttentionInputs::PAST_VALUE);
    NODE_VALIDATION_CHECK(this,
                          has_past_layout == has_past_value_layout,
                          "GroupQueryAttention expects past_key and past_value to both provide cache layout "
                          "information or neither");
    check_input(GroupQueryAttentionInputs::SEQLENS_K, {1, 2}, integral_types);
    // output_qk is laid out over total_sequence_length (ORT), so qk_output needs it.
    check_input(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH,
                {0, 1},
                integral_types,
                m_qk_output != GroupQueryAttentionQKOutput::NONE);

    if (m_do_rotary) {
        check_input(GroupQueryAttentionInputs::COS_CACHE, {2}, {}, true);
        check_input(GroupQueryAttentionInputs::SIN_CACHE, {2}, {}, true);
        check_input(GroupQueryAttentionInputs::POSITION_IDS, {1, 2}, integral_types, false);
    }
    check_input(GroupQueryAttentionInputs::ATTENTION_BIAS, {4}, {}, false);
    check_input(GroupQueryAttentionInputs::HEAD_SINK, {1}, float_types, false);
    // head_sink holds one softmax-sink logit per query head (ONNX spec shape [num_heads]).
    // Only the internal empty-constant placeholder means "absent"; a real zero-length sink is rejected.
    const auto sink_pos = static_cast<size_t>(GroupQueryAttentionInputs::HEAD_SINK);
    if (sink_pos < get_input_size() && !ov::util::is_empty_constant_tensor(input_value(sink_pos))) {
        const auto& sink_ps = get_input_partial_shape(sink_pos);
        NODE_VALIDATION_CHECK(this,
                              sink_ps.rank().is_dynamic() || sink_ps.rank().get_length() != 1 ||
                                  sink_ps[0].is_dynamic() || sink_ps[0].get_length() == m_num_heads,
                              "GroupQueryAttention: head_sink must have num_heads (",
                              m_num_heads,
                              ") elements, got shape ",
                              sink_ps);
    }

    const auto q_shape = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::QUERY));
    // QK-Norm weights (ONNX spec shape [head_size], type T) must be provided together, as in ONNX Runtime.
    check_input(GroupQueryAttentionInputs::Q_NORM_WEIGHT, {1}, float_types, false);
    check_input(GroupQueryAttentionInputs::K_NORM_WEIGHT, {1}, float_types, false);
    const auto k_norm_pos = static_cast<size_t>(GroupQueryAttentionInputs::K_NORM_WEIGHT);
    NODE_VALIDATION_CHECK(this,
                          has_qk_norm() == (k_norm_pos < get_input_size() &&
                                            !ov::util::is_empty_constant_tensor(input_value(k_norm_pos))),
                          "GroupQueryAttention: q_norm_weight and k_norm_weight must be provided together.");
    // Validated with or without QK-Norm weights, as ONNX Runtime does.
    NODE_VALIDATION_CHECK(this,
                          std::isfinite(m_qk_norm_epsilon) && m_qk_norm_epsilon > 0.0f,
                          "GroupQueryAttention expects a finite qk_norm_epsilon > 0, got: ",
                          m_qk_norm_epsilon);
    if (has_qk_norm()) {
        for (const auto input : {GroupQueryAttentionInputs::Q_NORM_WEIGHT, GroupQueryAttentionInputs::K_NORM_WEIGHT}) {
            const auto pos = static_cast<size_t>(input);
            const auto& weight_ps = get_input_partial_shape(pos);
            NODE_VALIDATION_CHECK(
                this,
                weight_ps.rank().is_dynamic() || q_shape.rank().is_dynamic() || weight_ps[0].compatible(q_shape[3]),
                "GroupQueryAttention: ",
                input_name(input),
                " must have head_size (",
                q_shape.rank().is_static() ? q_shape[3] : Dimension::dynamic(),
                ") elements, got shape ",
                weight_ps);
            NODE_VALIDATION_CHECK(this,
                                  get_input_element_type(pos).compatible(
                                      get_input_element_type(static_cast<size_t>(GroupQueryAttentionInputs::QUERY))),
                                  "GroupQueryAttention: ",
                                  input_name(input),
                                  " element type must match query, got ",
                                  get_input_element_type(pos));
        }
    }
    const auto& q_type = get_input_element_type(static_cast<size_t>(GroupQueryAttentionInputs::QUERY));

    const auto& batch_size = q_shape[0];
    const auto& sequence_len = q_shape[2];
    const auto& head_size = q_shape[3];

    // seqlens_k holds one length per batch entry (ORT: batch_size elements, e.g. [B] or [B, 1]).
    const auto& seqlens_ps = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::SEQLENS_K));
    if (seqlens_ps.is_static() && batch_size.is_static()) {
        NODE_VALIDATION_CHECK(this,
                              static_cast<int64_t>(shape_size(seqlens_ps.to_shape())) == batch_size.get_length(),
                              "GroupQueryAttention: seqlens_k must have batch_size (",
                              batch_size.get_length(),
                              ") elements, got shape ",
                              seqlens_ps,
                              ".");
    }

    // query_seqlens (ONNX input 16): valid rows of a right-padded chunk appended to an existing cache, so it needs the
    // past, causal attention and new keys (ORT rejects shared KV), and one length per batch entry.
    check_input(GroupQueryAttentionInputs::QUERY_SEQLENS, {1}, integral_types, false);
    if (has_query_seqlens()) {
        NODE_VALIDATION_CHECK(this,
                              has_past_layout,
                              "GroupQueryAttention: query_seqlens requires past_key and past_value.");
        NODE_VALIDATION_CHECK(this, m_causal, "GroupQueryAttention: query_seqlens requires causal=1.");
        NODE_VALIDATION_CHECK(this,
                              !is_shared_kv(),
                              "GroupQueryAttention: query_seqlens is not supported with shared KV.");
        const auto& qsl_ps = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::QUERY_SEQLENS));
        NODE_VALIDATION_CHECK(this,
                              qsl_ps.rank().is_dynamic() || qsl_ps[0].compatible(batch_size),
                              "GroupQueryAttention: query_seqlens must have batch_size (",
                              batch_size,
                              ") elements, got shape ",
                              qsl_ps,
                              ".");
        // ORT's CheckQuerySeqlens requires the new key/value chunk to have the same row count as the query (the
        // padded chunk writes all S rows); a mismatched static key length would apply the query's S rotary/mask
        // positions to a differently-sized key chunk in the decomposition instead of being rejected here.
        const auto& key_ps_for_qsl = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::KEY));
        NODE_VALIDATION_CHECK(this,
                              key_ps_for_qsl.rank().is_dynamic() || key_ps_for_qsl[2].compatible(sequence_len),
                              "GroupQueryAttention: query_seqlens requires key/value sequence_length to equal "
                              "query's, got key shape ",
                              key_ps_for_qsl,
                              " and query sequence_length ",
                              sequence_len,
                              ".");
        const auto& value_ps_for_qsl = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::VALUE));
        NODE_VALIDATION_CHECK(this,
                              value_ps_for_qsl.rank().is_dynamic() || value_ps_for_qsl[2].compatible(sequence_len),
                              "GroupQueryAttention: query_seqlens requires key/value sequence_length to equal "
                              "query's, got value shape ",
                              value_ps_for_qsl,
                              " and query sequence_length ",
                              sequence_len,
                              ".");
    }

    if (m_do_rotary) {
        // Partial RoPE (GPT-NeoX/Phi-style): rotary_dim = 2 * cos_cache.shape[-1] may be smaller than
        // head_size; only the leading rotary_dim channels are rotated (see
        // GroupQueryAttentionDecomposition::rotaryEmbedding). Bound-check it here so an invalid model
        // fails with a diagnostic instead of a raw shape-inference crash inside the decomposition.
        auto table_shape = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::COS_CACHE));
        NODE_VALIDATION_CHECK(this,
                              PartialShape::merge_into(
                                  table_shape,
                                  get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::SIN_CACHE))),
                              "GroupQueryAttention: cos_cache and sin_cache must have compatible shapes.");
        if (table_shape.rank().is_static() && head_size.get_interval().has_upper_bound()) {
            NODE_VALIDATION_CHECK(this,
                                  table_shape[1].get_min_length() <= head_size.get_max_length() / 2,
                                  "GroupQueryAttention: rotary_dim (2 * rotary cache width) must not exceed head_size ",
                                  head_size);
        }
    }

    // The op is reachable directly from a loaded IR, so mirror the ONNX frontend's sliding-window
    // preconditions here as well: local_window_size must be -1 (disabled) or >= 1, and a windowed cache
    // (sliding_window_cache) requires a real window (>= 1). This keeps the op and the frontend in agreement.
    NODE_VALIDATION_CHECK(this,
                          m_local_window_size == -1 || m_local_window_size >= 1,
                          "GroupQueryAttention: local_window_size must be -1 (disabled) or >= 1, got ",
                          m_local_window_size);
    NODE_VALIDATION_CHECK(this,
                          !m_sliding_window_cache || m_local_window_size >= 1,
                          "GroupQueryAttention: sliding_window_cache requires local_window_size >= 1, got ",
                          m_local_window_size);
    // causal=0 (bidirectional) is mutually exclusive with a sliding window, matching the ONNX Runtime
    // precondition (gqa_attention_base.h: causal_ || local_window_size_ == -1).
    // ONNX Runtime CPU (the only provider of qk_output) rejects it with a windowed cache.
    NODE_VALIDATION_CHECK(this,
                          m_qk_output == GroupQueryAttentionQKOutput::NONE || !m_sliding_window_cache,
                          "GroupQueryAttention: qk_output is not supported with sliding_window_cache.");
    NODE_VALIDATION_CHECK(this,
                          m_causal || m_local_window_size == -1,
                          "GroupQueryAttention: local_window_size requires causal=1, got causal=0 and "
                          "local_window_size=",
                          m_local_window_size);
    // Windowed cache: single-token decode (sequence_length == 1) always fits inside the window and is handled
    // by the in-place Gather + ScatterUpdate assembly. Any other step (a multi-token prefill/staging chunk,
    // whether or not it actually crosses a window eviction at runtime) is handled by the staging branch, which
    // seeds a temporary over-sized buffer with the resident survivors, appends the new tokens, runs attention
    // against it, and writes back only the surviving tail - the same math ONNX Runtime's own
    // PlanWindowedKvCache/staging path uses, verified against it. That branch is chosen from whether
    // sequence_length is provably 1, not from whether it is statically known: a *statically* known
    // sequence_length > 1 takes the identical staging branch a dynamic sequence_length resolving to the same
    // runtime value would, so it is not rejected here.

    // Any batch size is supported with per-batch seqlens_k, except the windowed cache (single-batch rolling
    // arithmetic): a statically known batch_size > 1 is rejected there; a dynamic batch resolving to > 1 fails at
    // inference (seqlens_k cannot be reshaped to the single past length), so it never produces silently wrong results.
    if (m_sliding_window_cache && batch_size.is_static()) {
        NODE_VALIDATION_CHECK(this,
                              batch_size.get_length() == 1,
                              "GroupQueryAttention sliding_window_cache is only supported for batch_size == 1, got "
                              "batch_size = ",
                              batch_size.get_length(),
                              ".");
    }

    // The KV cache (past_key/past_value, input 3/4) may be quantized. present_key/present_value inherit the
    // cache element type so a quantized (i8/u8/f8e4m3) cache round-trips from past to present, matching the ONNX spec.
    NODE_VALIDATION_CHECK(this,
                          !m_sliding_window_cache || has_past || has_past_layout,
                          "GroupQueryAttention requires past_key and past_value with a known layout for a windowed "
                          "KV cache");
    NODE_VALIDATION_CHECK(this,
                          !is_shared_kv() || has_past,
                          "GroupQueryAttention requires non-empty past_key and past_value for shared KV");
    NODE_VALIDATION_CHECK(this,
                          has_past_layout || !is_kv_quantized(),
                          "GroupQueryAttention with a quantized KV cache and no past requires a typed rank-4 empty "
                          "past_key and past_value");
    const auto kv_cache_type = get_input_element_type(
        static_cast<size_t>(has_past_layout ? GroupQueryAttentionInputs::PAST_KEY : GroupQueryAttentionInputs::KEY));
    if (has_past_layout) {
        const auto& past_value_type =
            get_input_element_type(static_cast<size_t>(GroupQueryAttentionInputs::PAST_VALUE));
        NODE_VALIDATION_CHECK(this,
                              kv_cache_type.compatible(past_value_type),
                              "GroupQueryAttention expects past_key and past_value element types to match, got ",
                              kv_cache_type,
                              " and ",
                              past_value_type);
    }
    if (is_kv_quantized()) {
        NODE_VALIDATION_CHECK(
            this,
            kv_cache_type == element::i8 || kv_cache_type == element::u8 || kv_cache_type == element::f8e4m3,
            "GroupQueryAttention expects quantized KV cache element type to be one of ",
            "{i8, u8, f8e4m3}, got ",
            kv_cache_type);
        // Quantized KV cache: i8 (8-bit), u8 (4-bit values packed two per byte), or f8e4m3 (8-bit float).
        NODE_VALIDATION_CHECK(this,
                              m_kv_cache_bit_width == 8 || m_kv_cache_bit_width == 4,
                              "GroupQueryAttention supports kv_cache_bit_width of 8 or 4, got: ",
                              m_kv_cache_bit_width);
        NODE_VALIDATION_CHECK(this,
                              m_k_quant_type == m_v_quant_type,
                              "GroupQueryAttention requires matching k_quant_type and v_quant_type, got: ",
                              as_string(m_k_quant_type),
                              " and ",
                              as_string(m_v_quant_type));
        NODE_VALIDATION_CHECK(this,
                              m_k_quant_type == GroupQueryAttentionQuantType::PER_TENSOR ||
                                  m_k_quant_type == GroupQueryAttentionQuantType::PER_CHANNEL,
                              "GroupQueryAttention supports k/v quant types: {PER_TENSOR, PER_CHANNEL}, got: ",
                              as_string(m_k_quant_type));

        check_input(GroupQueryAttentionInputs::K_SCALE, {0, 1, 2, 3, 4}, {element::f32, element::f16}, true);
        check_input(GroupQueryAttentionInputs::V_SCALE, {0, 1, 2, 3, 4}, {element::f32, element::f16}, true);
    }

    // The frontend picks a non-AUTO mode only where a preallocated past is written in place.
    NODE_VALIDATION_CHECK(
        this,
        m_present_kv == GroupQueryAttentionPresentKV::AUTO ||
            (!m_sliding_window_cache && !has_query_seqlens() && !is_shared_kv() && has_static_kv_inputs()),
        "GroupQueryAttention: present_kv ",
        m_present_kv,
        " requires a static non-windowed past without query_seqlens.");

    // present_key/present_value keep the past KV layout: kv head size may differ from query head size
    // when the cache is quantized (e.g. 4-bit values packed two per byte).
    const auto& key_ps = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::KEY));
    NODE_VALIDATION_CHECK(
        this,
        key_ps.compatible(get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::VALUE))),
        "GroupQueryAttention expects key and value shapes to match.");
    const auto past_key_pos = static_cast<size_t>(GroupQueryAttentionInputs::PAST_KEY);
    const auto past_k_shape = has_past_layout
                                  ? get_input_partial_shape(past_key_pos)
                                  : PartialShape{Dimension::dynamic(),
                                                 m_kv_num_heads,
                                                 0,
                                                 key_ps.rank().is_static() ? key_ps[3] : Dimension::dynamic()};
    auto kv_shape = PartialShape{batch_size, m_kv_num_heads, past_k_shape[2], past_k_shape[3]};
    auto& output_kv_len = kv_shape[2];
    // A windowed KV cache keeps the past buffer's own (capacity) sequence dimension: it rolls in place
    // with front eviction instead of growing. Otherwise present = past + current.
    // A zero-capacity past (absent/empty cache) cannot be written in place either, so present grows by the step.
    // Shared KV (statically empty key, kv_sequence_length == 0) appends nothing: present is the past as is.
    // A key/value of dynamic length cannot be written in place, so present grows by its own length.
    const bool empty_past = output_kv_len.is_static() && output_kv_len.get_length() == 0;
    const bool dynamic_kv_len = key_ps.rank().is_static() && key_ps[2].is_dynamic();
    // A fixed capacity still grows for query_seqlens if total_sequence_length exceeds it.
    if ((!m_sliding_window_cache || empty_past) && !is_shared_kv() &&
        (!has_static_kv_inputs() || m_present_kv == GroupQueryAttentionPresentKV::GROWING ||
         (!m_sliding_window_cache && has_query_seqlens()))) {
        if (!m_sliding_window_cache && has_query_seqlens()) {
            // present capacity is max(past_rows, total_sequence_length) for a padded chunk (CheckInputs in
            // onnxruntime/contrib_ops/cpu/bert/group_query_attention_helper.h), including an empty (0-row) past --
            // total_sequence_length can pre-allocate headroom beyond the current chunk either way, so
            // past_rows + sequence_len no longer bounds it. A windowed cache keeps the plain past_rows rule above
            // instead (ORT never grows it to total_sequence_length). Fold a constant total_sequence_length for a
            // tight static bound; it's optional (required only for qk_output), so an absent input is an empty
            // Constant.
            const auto total_len_input =
                input_value(static_cast<size_t>(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH));
            const auto total_len_const = ov::util::is_empty_constant_tensor(total_len_input)
                                             ? nullptr
                                             : ov::util::get_constant_from_source(total_len_input);
            if (total_len_const && output_kv_len.is_static()) {
                output_kv_len =
                    Dimension(std::max(output_kv_len.get_length(), total_len_const->cast_vector<int64_t>().at(0)));
            } else {
                output_kv_len = Dimension::dynamic();
            }
        } else {
            const bool use_key_len =
                dynamic_kv_len || (m_present_kv == GroupQueryAttentionPresentKV::GROWING && key_ps.rank().is_static());
            output_kv_len += use_key_len ? key_ps[2] : sequence_len;
        }
    } else if (m_present_kv == GroupQueryAttentionPresentKV::RUNTIME) {
        // ONNX Runtime's total_sequence_length is either <= past_rows or past_rows + kv_sequence_length here
        // (CheckInputs in group_query_attention_helper.h), so past_rows + kv_sequence_length bounds the runtime length.
        NODE_VALIDATION_CHECK(this,
                              !ov::util::is_empty_constant_tensor(
                                  input_value(static_cast<size_t>(GroupQueryAttentionInputs::TOTAL_SEQUENCE_LENGTH))),
                              "GroupQueryAttention: a runtime-sized present requires total_sequence_length.");
        const auto past_rows = output_kv_len.get_length();
        const auto grown = past_rows + (key_ps.rank().is_static() ? key_ps[2] : sequence_len).get_length();
        output_kv_len = Dimension(past_rows, grown);
    }
    // ORT's CheckQuerySeqlens: a non-windowed cache must hold the whole padded chunk (output_kv_len is this op's
    // present/cache_capacity at this point).
    if (!m_sliding_window_cache && has_query_seqlens() && sequence_len.is_static() && output_kv_len.is_static()) {
        NODE_VALIDATION_CHECK(this,
                              sequence_len.get_length() <= output_kv_len.get_length(),
                              "GroupQueryAttention: query_seqlens requires the KV cache capacity (",
                              output_kv_len,
                              ") to hold a whole query chunk (sequence_length=",
                              sequence_len,
                              ").");
    }

    set_output_type(0, q_type, PartialShape{batch_size, sequence_len, head_size * m_num_heads});
    for (auto&& port : {1, 2}) {
        set_output_type(port, kv_cache_type, kv_shape);
    }
    if (m_qk_output != GroupQueryAttentionQKOutput::NONE) {
        // The last dim is the runtime total_sequence_length.
        set_output_type(3, q_type, PartialShape{batch_size, m_num_heads, sequence_len, Dimension::dynamic()});
    }
}

bool GroupQueryAttention::is_shared_kv() const {
    const auto& key_ps = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::KEY));
    return key_ps.rank().is_static() && key_ps.rank().get_length() == 4 && key_ps[2].is_static() &&
           key_ps[2].get_length() == 0;
}

bool GroupQueryAttention::has_independent_kv_length() const {
    const auto key_idx = static_cast<size_t>(GroupQueryAttentionInputs::KEY);
    const auto& key_ps = get_input_partial_shape(key_idx);
    const bool packed_qkv = input_value(static_cast<size_t>(GroupQueryAttentionInputs::QUERY)).get_node() ==
                            input_value(key_idx).get_node();
    return !packed_qkv && key_ps.rank().is_static() && key_ps.rank().get_length() == 4 && key_ps[2].is_dynamic();
}

bool GroupQueryAttention::has_static_kv_inputs() const {
    const auto& past_ps = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::PAST_KEY));
    const auto& query_ps = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::QUERY));
    const auto& key_ps = get_input_partial_shape(static_cast<size_t>(GroupQueryAttentionInputs::KEY));
    if (past_ps.rank().is_dynamic() || past_ps.rank().get_length() != 4 || query_ps.rank().is_dynamic() ||
        query_ps.rank().get_length() != 4) {
        return false;
    }
    const bool static_key_len = key_ps.rank().is_dynamic() || key_ps[2].is_static();
    return past_ps[2].is_static() && past_ps[2].get_length() > 0 && query_ps[2].is_static() && static_key_len;
}

bool GroupQueryAttention::has_qk_norm() const {
    const auto pos = static_cast<size_t>(GroupQueryAttentionInputs::Q_NORM_WEIGHT);
    return pos < get_input_size() && !ov::util::is_empty_constant_tensor(input_value(pos));
}

bool GroupQueryAttention::has_query_seqlens() const {
    const auto pos = static_cast<size_t>(GroupQueryAttentionInputs::QUERY_SEQLENS);
    return pos < get_input_size() && !ov::util::is_empty_constant_tensor(input_value(pos));
}

bool GroupQueryAttention::visit_attributes(AttributeVisitor& visitor) {
    OV_OP_SCOPE(GroupQueryAttention_visit_attributes);
    visitor.on_attribute("causal", m_causal);
    visitor.on_attribute("do_rotary", m_do_rotary);
    visitor.on_attribute("k_quant_type", m_k_quant_type);
    visitor.on_attribute("kv_cache_bit_width", m_kv_cache_bit_width);
    visitor.on_attribute("kv_num_heads", m_kv_num_heads);
    visitor.on_attribute("local_window_size", m_local_window_size);
    visitor.on_attribute("num_heads", m_num_heads);
    visitor.on_attribute("qk_norm_epsilon", m_qk_norm_epsilon);
    visitor.on_attribute("qk_output", m_qk_output);
    visitor.on_attribute("rotary_interleaved", m_rotary_interleaved);
    visitor.on_attribute("scale", m_scale);
    visitor.on_attribute("sliding_window_cache", m_sliding_window_cache);
    visitor.on_attribute("smooth_softmax", m_smooth_softmax);
    visitor.on_attribute("softcap", m_softcap);
    visitor.on_attribute("v_quant_type", m_v_quant_type);
    visitor.on_attribute("present_kv", m_present_kv);
    return true;
}

std::shared_ptr<ov::Node> GroupQueryAttention::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    OV_OP_SCOPE(GroupQueryAttention_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<GroupQueryAttention>(new_args,
                                                 m_num_heads,
                                                 m_kv_num_heads,
                                                 m_scale,
                                                 m_do_rotary,
                                                 m_rotary_interleaved,
                                                 m_kv_cache_bit_width,
                                                 m_k_quant_type,
                                                 m_v_quant_type,
                                                 m_local_window_size,
                                                 m_sliding_window_cache,
                                                 m_smooth_softmax,
                                                 m_causal,
                                                 m_softcap,
                                                 m_qk_norm_epsilon,
                                                 m_qk_output,
                                                 m_present_kv);
}

}  // namespace ov::op::internal
