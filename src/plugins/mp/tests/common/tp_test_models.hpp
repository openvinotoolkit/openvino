// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Synthetic transformer blocks shared by the unit and functional suites, so
// that what the analysis is checked against structurally is the same thing the
// accuracy tests run on hardware.

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/weights_decompression_builders.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/paged_selective_ssm.hpp"
#include "openvino/op/gated_delta_net.hpp"

namespace ov::mp::tp::tests {

/// How a fused projection's output is split into its parts, the way checkpoints export them.
enum class Fused {
    NONE,            ///< separate projections
    SPLIT,           ///< equal chunks: torch.chunk
    VARIADIC_SPLIT,  ///< torch.split with sizes
    SLICES,          ///< x[..., a:b] per part, the last one open-ended (Phi-3's qkv)
};

/// How the [..., heads, 2 * head_dim] query+gate tensor is split along the last axis.
enum class GateSplit {
    VARIADIC_CONSTANT,  ///< VariadicSplit with constant lengths [head_dim, head_dim]
    VARIADIC_DYNAMIC,   ///< VariadicSplit with ShapeOf -> Gather(last) -> Divide/Mod/Greater/Add/Concat
    SPLIT,              ///< Split into 2 equal parts
};

/// Geometry of the synthetic transformer block.
///
/// Every split divides evenly over the world sizes under test (2, 3 and 4):
/// 12 KV heads of two query heads each, and an MLP of 12 quantization groups.
/// The grouped-query pairing is exercised on every rank.
struct BlockConfig {
    size_t hidden = 256;
    size_t num_heads = 24;
    size_t num_kv_heads = 12;
    size_t head_dim = 32;
    size_t intermediate = 384;
    int group_size = 32;  ///< quantization group; -1 disables grouping
    ov::element::Type weights_precision = ov::element::u4;
    bool with_bias = false;
    /// Weight laid out as [out, in] and consumed with `transpose_b`, the way
    /// PyTorch exports it.  Set to false to exercise the [in, out] layout.
    bool transpose_b = true;
    /// down(act(gate(x)) * up(x)) when true, down(act(up(x))) otherwise.
    bool gated_mlp = true;
    /// Wrap K and V in a ReadValue/Assign KV cache.
    bool stateful = false;
    /// One qkv_proj split into Q, K and V (VARIADIC_SPLIT or SLICES).
    Fused qkv = Fused::NONE;
    /// One gate_up_proj split into gate and up (SPLIT or VARIADIC_SPLIT).
    Fused gate_up = Fused::NONE;
    /// Head Reshapes write -1 for the head count and let it be inferred from the features.
    bool infer_heads = false;
    /// Gated Output Attention (Qwen3.5): q_proj packs (Q, gate) per head as [..., heads, 2 * head_dim].
    bool attn_output_gate = false;
    /// How (Q, gate) is split along the last axis when `attn_output_gate` is true.
    GateSplit gate_split = GateSplit::VARIADIC_CONSTANT;
    /// Insert an optional [..., heads, head_dim] Reshape on the Q branch after the (Q, gate) split.
    bool q_branch_reshape = false;
    /// Apply decomposed per-head RMSNorm to Q and K before head transpose (q_norm / k_norm).
    bool qk_norm = false;
};

/// A linear layer with a decompressed weight, matching how PyTorch exports one:
/// `MatMul(x, W, transpose_b=true)` over a `Constant -> Convert -> Subtract ->
/// Multiply -> Reshape` chain, with per-group scales and zero-points.
inline std::shared_ptr<ov::Node> make_projection(const ov::Output<ov::Node>& input,
                                                 size_t in_features,
                                                 size_t out_features,
                                                 const BlockConfig& config,
                                                 bool with_bias,
                                                 size_t seed) {
    auto weights = ov::test::utils::initMatMulDecompressionSubgraph(
        ov::Shape{in_features, out_features},
        config.group_size,
        ov::element::f32,                          // data precision
        config.weights_precision,                  // stored weight precision
        ov::element::f32,                          // decompression precision
        ov::element::f32,                          // scale precision
        config.transpose_b,                        // weight layout
        ov::test::utils::DecompressionType::full,  // per-group scales
        ov::test::utils::DecompressionType::full,  // per-group zero-points
        /*reshape_on_decompression_constant=*/true,
        /*insert_transpose_node=*/false,  // transpose_b on the MatMul instead
        seed);

    std::shared_ptr<ov::Node> projection =
        std::make_shared<ov::op::v0::MatMul>(input, weights, /*transpose_a=*/false, config.transpose_b);

    if (with_bias) {
        auto bias = ov::op::v0::Constant::create(ov::element::f32,
                                                 ov::Shape{1, 1, out_features},
                                                 std::vector<float>(out_features, 0.1f));
        projection = std::make_shared<ov::op::v1::Add>(projection, bias);
    }
    return projection;
}

inline std::shared_ptr<ov::Node> reshape_to_heads(const ov::Output<ov::Node>& input,
                                                  size_t heads,
                                                  size_t head_dim,
                                                  bool infer_heads) {
    auto shape = ov::op::v0::Constant::create(
        ov::element::i64,
        ov::Shape{4},
        std::vector<int64_t>{0, 0, infer_heads ? -1 : static_cast<int64_t>(heads), static_cast<int64_t>(head_dim)});
    return std::make_shared<ov::op::v1::Reshape>(input, shape, /*special_zero=*/true);
}

inline std::shared_ptr<ov::Node> transpose_heads(const ov::Output<ov::Node>& input) {
    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<int64_t>{0, 2, 1, 3});
    return std::make_shared<ov::op::v1::Transpose>(input, order);
}

/// Splits the last axis of `x` into parts of `lengths`, the way `how` says.
inline ov::OutputVector split_features(const ov::Output<ov::Node>& x, const std::vector<int64_t>& lengths, Fused how) {
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1});
    switch (how) {
    case Fused::SPLIT:
        return std::make_shared<ov::op::v1::Split>(x, axis, lengths.size())->outputs();
    case Fused::VARIADIC_SPLIT:
        return std::make_shared<ov::op::v1::VariadicSplit>(
                   x, axis, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{lengths.size()}, lengths))
            ->outputs();
    case Fused::SLICES: {
        ov::OutputVector parts;
        int64_t start = 0;
        for (size_t i = 0; i < lengths.size(); ++i) {
            const int64_t stop = i + 1 == lengths.size() ? std::numeric_limits<int64_t>::max() : start + lengths[i];
            auto bound = [](int64_t v) {
                return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{v});
            };
            parts.push_back(std::make_shared<ov::op::v8::Slice>(x, bound(start), bound(stop), bound(1), bound(-1)));
            start += lengths[i];
        }
        return parts;
    }
    case Fused::NONE:
        break;
    }
    return {x};
}

/// Decomposed per-head RMSNorm over the last axis (`head_dim`), matching exported q_norm / k_norm.
inline std::shared_ptr<ov::Node> apply_head_rms_norm(const ov::Output<ov::Node>& x, size_t head_dim) {
    const auto et = x.get_element_type();
    auto sq = std::make_shared<ov::op::v1::Multiply>(x, x);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(sq, axis, /*keep_dims=*/true);
    auto eps = ov::op::v0::Constant::create(et, ov::Shape{}, std::vector<float>{1e-6f});
    auto denom = std::make_shared<ov::op::v0::Sqrt>(std::make_shared<ov::op::v1::Add>(mean, eps));
    auto normed = std::make_shared<ov::op::v1::Divide>(x, denom);
    std::vector<float> scale_vals(head_dim);
    for (size_t i = 0; i < head_dim; ++i)
        scale_vals[i] = 0.8f + 0.4f * static_cast<float>(i % 7) / 6.0f;
    auto scale = ov::op::v0::Constant::create(et, ov::Shape{head_dim}, scale_vals);
    return std::make_shared<ov::op::v1::Multiply>(normed, scale);
}

/// Splits a [..., heads, 2 * head_dim] tensor along its last axis into (query, gate).
inline std::pair<ov::Output<ov::Node>, ov::Output<ov::Node>> split_query_and_gate(const ov::Output<ov::Node>& qg,
                                                                                   size_t head_dim,
                                                                                   GateSplit how) {
    const auto last_axis = qg.get_partial_shape().rank().get_length() - 1;
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{last_axis});
    if (how == GateSplit::SPLIT) {
        auto split = std::make_shared<ov::op::v1::Split>(qg, axis, 2);
        return {split->output(0), split->output(1)};
    }
    ov::Output<ov::Node> lengths;
    if (how == GateSplit::VARIADIC_CONSTANT) {
        const auto hd = static_cast<int64_t>(head_dim);
        lengths = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{hd, hd});
    } else {
        auto shape = std::make_shared<ov::op::v3::ShapeOf>(qg, ov::element::i64);
        auto idx = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{last_axis});
        auto g_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
        auto dim = std::make_shared<ov::op::v8::Gather>(shape, idx, g_axis);
        auto two = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2});
        auto zero = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0});
        auto half = std::make_shared<ov::op::v1::Divide>(dim, two);
        auto rem = std::make_shared<ov::op::v1::Mod>(dim, two);
        auto gt = std::make_shared<ov::op::v0::Convert>(std::make_shared<ov::op::v1::Greater>(rem, zero),
                                                        ov::element::i64);
        auto first = std::make_shared<ov::op::v1::Add>(half, gt);
        lengths = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{first, half}, 0);
    }
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(qg, axis, lengths);
    return {split->output(0), split->output(1)};
}

/// The Q, K and V projections of `data`: three MatMuls, or one qkv_proj split as `config.qkv` says.
inline std::array<ov::Output<ov::Node>, 3> make_qkv(const ov::Output<ov::Node>& data, const BlockConfig& config) {
    const auto q_features = config.num_heads * config.head_dim * (config.attn_output_gate ? 2 : 1);
    const auto kv_features = config.num_kv_heads * config.head_dim;
    if (config.qkv == Fused::NONE) {
        return {make_projection(data, config.hidden, q_features, config, config.with_bias, 1)->output(0),
                make_projection(data, config.hidden, kv_features, config, config.with_bias, 2)->output(0),
                make_projection(data, config.hidden, kv_features, config, config.with_bias, 3)->output(0)};
    }
    auto qkv = make_projection(data, config.hidden, q_features + 2 * kv_features, config, config.with_bias, 1);
    qkv->set_friendly_name("qkv_proj");
    const auto parts = split_features(
        qkv,
        {static_cast<int64_t>(q_features), static_cast<int64_t>(kv_features), static_cast<int64_t>(kv_features)},
        config.qkv);
    return {parts[0], parts[1], parts[2]};
}

/// What the down projection reads: act(up(x)), act(gate(x)) * up(x), or the same with one gate_up_proj.
inline ov::Output<ov::Node> make_mlp_body(const ov::Output<ov::Node>& x, const BlockConfig& config) {
    if (config.gate_up != Fused::NONE) {
        auto gate_up = make_projection(x, config.hidden, 2 * config.intermediate, config, false, 5);
        gate_up->set_friendly_name("gate_up_proj");
        const auto size = static_cast<int64_t>(config.intermediate);
        const auto parts = split_features(gate_up, {size, size}, config.gate_up);
        return std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(parts[0]), parts[1]);
    }
    auto up = make_projection(x, config.hidden, config.intermediate, config, false, 6);
    if (!config.gated_mlp)
        return std::make_shared<ov::op::v4::Swish>(up);
    auto gate = make_projection(x, config.hidden, config.intermediate, config, false, 5);
    return std::make_shared<ov::op::v1::Multiply>(std::make_shared<ov::op::v4::Swish>(gate), up);
}

/// Expands KV heads up to the query head count the way exported models do:
/// Unsqueeze -> multiply by a tensor of ones -> Reshape. The ones constant
/// broadcasts over the KV dimension, so the subgraph keeps working after the
/// rank passes split it -- exactly like the ShapeOf-driven form real exports use.
inline std::shared_ptr<ov::Node> expand_kv_heads(const ov::Output<ov::Node>& kv, const BlockConfig& config) {
    const auto group = config.num_heads / config.num_kv_heads;

    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2});
    auto unsqueezed = std::make_shared<ov::op::v0::Unsqueeze>(kv, axis);

    auto ones =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1, group, 1, 1}, std::vector<float>(group, 1.0f));
    auto expanded = std::make_shared<ov::op::v1::Multiply>(unsqueezed, ones);

    auto merged = ov::op::v0::Constant::create(
        ov::element::i64,
        ov::Shape{4},
        std::vector<int64_t>{0, static_cast<int64_t>(config.num_heads), -1, static_cast<int64_t>(config.head_dim)});
    return std::make_shared<ov::op::v1::Reshape>(expanded, merged, /*special_zero=*/true);
}

/// Wraps a projection output in a ReadValue/Assign KV cache, including the
/// initializer subgraph exported models carry:
/// `Constant(0) -> Broadcast(Concat([batch, kv_heads, 0, head_dim])) -> ReadValue`.
/// The KV head count in that Concat is one of the things the rank passes localize.
inline std::shared_ptr<ov::Node> make_kv_cache(const ov::Output<ov::Node>& current,
                                               const std::string& variable_id,
                                               const BlockConfig& config,
                                               ov::SinkVector& sinks) {
    auto variable = std::make_shared<ov::op::util::Variable>(
        ov::op::util::VariableInfo{ov::PartialShape{1,
                                                    static_cast<int64_t>(config.num_kv_heads),
                                                    ov::Dimension::dynamic(),
                                                    static_cast<int64_t>(config.head_dim)},
                                   ov::element::f32,
                                   variable_id});

    auto zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, std::vector<float>{0.0f});
    auto batch = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1});
    auto heads = ov::op::v0::Constant::create(ov::element::i64,
                                              ov::Shape{1},
                                              std::vector<int64_t>{static_cast<int64_t>(config.num_kv_heads)});
    auto length = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0});
    auto features = ov::op::v0::Constant::create(ov::element::i64,
                                                 ov::Shape{1},
                                                 std::vector<int64_t>{static_cast<int64_t>(config.head_dim)});
    auto target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{batch, heads, length, features}, 0);
    auto init = std::make_shared<ov::op::v3::Broadcast>(zero, target);

    auto past = std::make_shared<ov::op::v6::ReadValue>(init, variable);
    auto present = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, current}, 2);
    sinks.push_back(std::make_shared<ov::op::v6::Assign>(present, variable));
    return present;
}

/// One transformer block: grouped-query attention followed by an MLP.
inline std::shared_ptr<ov::Model> make_transformer_block(const BlockConfig& config) {
    const auto q_features = config.num_heads * config.head_dim;

    auto data = std::make_shared<ov::op::v0::Parameter>(
        ov::element::f32,
        ov::PartialShape{1, ov::Dimension::dynamic(), static_cast<int64_t>(config.hidden)});
    data->set_friendly_name("input");

    const auto [q, k, v] = make_qkv(data, config);

    ov::Output<ov::Node> q_reshaped;
    ov::Output<ov::Node> gate_part;
    if (config.attn_output_gate) {
        auto qg = reshape_to_heads(q, config.num_heads, 2 * config.head_dim, config.infer_heads);
        std::tie(q_reshaped, gate_part) = split_query_and_gate(qg, config.head_dim, config.gate_split);
        if (config.q_branch_reshape)
            q_reshaped = reshape_to_heads(q_reshaped, config.num_heads, config.head_dim, /*infer_heads=*/false);
    } else {
        q_reshaped = reshape_to_heads(q, config.num_heads, config.head_dim, config.infer_heads);
    }
    ov::Output<ov::Node> k_reshaped = reshape_to_heads(k, config.num_kv_heads, config.head_dim, config.infer_heads);
    if (config.qk_norm) {
        q_reshaped = apply_head_rms_norm(q_reshaped, config.head_dim);
        k_reshaped = apply_head_rms_norm(k_reshaped, config.head_dim);
    }

    auto q_heads = transpose_heads(q_reshaped);
    std::shared_ptr<ov::Node> k_heads = transpose_heads(k_reshaped);
    std::shared_ptr<ov::Node> v_heads =
        transpose_heads(reshape_to_heads(v, config.num_kv_heads, config.head_dim, config.infer_heads));

    ov::SinkVector sinks;
    if (config.stateful) {
        k_heads = make_kv_cache(k_heads, "past_key_values.0.key", config, sinks);
        v_heads = make_kv_cache(v_heads, "past_key_values.0.value", config, sinks);
    }

    auto attention = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q_heads,
                                                                              expand_kv_heads(k_heads, config),
                                                                              expand_kv_heads(v_heads, config),
                                                                              /*causal=*/true);

    auto merged = ov::op::v0::Constant::create(ov::element::i64,
                                               ov::Shape{3},
                                               std::vector<int64_t>{0, 0, static_cast<int64_t>(q_features)});
    std::shared_ptr<ov::Node> attention_out =
        std::make_shared<ov::op::v1::Reshape>(transpose_heads(attention), merged, /*special_zero=*/true);
    if (config.attn_output_gate) {
        auto gate_shape = ov::op::v0::Constant::create(ov::element::i64,
                                                       ov::Shape{3},
                                                       std::vector<int64_t>{0, 0, static_cast<int64_t>(q_features)});
        auto gate_flat = std::make_shared<ov::op::v1::Reshape>(gate_part, gate_shape, /*special_zero=*/true);
        gate_flat->set_friendly_name("gate_reshape");
        auto gate_sig = std::make_shared<ov::op::v0::Sigmoid>(gate_flat);
        attention_out = std::make_shared<ov::op::v1::Multiply>(attention_out, gate_sig);
    }

    auto out_proj = make_projection(attention_out, q_features, config.hidden, config, false, 4);
    auto residual = std::make_shared<ov::op::v1::Add>(data, out_proj);
    auto down = make_projection(make_mlp_body(residual, config), config.intermediate, config.hidden, config, false, 7);

    auto result = std::make_shared<ov::op::v1::Add>(residual, down);
    return std::make_shared<ov::Model>(ov::OutputVector{result}, sinks, ov::ParameterVector{data}, "TPTestBlock");
}

/// The same block, ending the way a full language model ends: the last hidden
/// state goes straight into a projection over the vocabulary and from there
/// into the only Result. Nothing sits in between, which is the shape the
/// TPVocabParallelBlock accepts for splitting the projection across ranks.
inline std::shared_ptr<ov::Model> make_block_with_lm_head(const BlockConfig& config, size_t vocab) {
    auto block = make_transformer_block(config);
    auto hidden = block->get_results()[0]->input_value(0);
    auto logits = make_projection(hidden, config.hidden, vocab, config, /*with_bias=*/false, /*seed=*/8);
    logits->set_friendly_name("lm_head");
    return std::make_shared<ov::Model>(ov::OutputVector{logits},
                                       block->get_sinks(),
                                       block->get_parameters(),
                                       "TPTestBlockWithLMHead");
}

/// The same block with PagedAttention in place of SDPA, laid out the way
/// `SDPAToPagedAttention` leaves a converted model.
///
/// Two things about that layout matter to the analysis and are reproduced
/// faithfully here, because assuming otherwise has already cost a debugging
/// round:
///   * the operands are flattened with a fully relative `[0, -1]` and the
///     result is restored with `[0, 1, -1, ShapeOf(key)[-1]]`, so no head count
///     is written in the graph;
///   * the head counts live in the op's rt_info instead, and the GPU plugin
///     reads them from there.
///
/// The cache parameters are left open in shape and precision, as the converted
/// model leaves them: whoever allocates the cache decides both.
inline std::shared_ptr<ov::Model> make_paged_attention_block(const BlockConfig& config) {
    const auto q_features = config.num_heads * config.head_dim;

    // Tokens come first and the batch axis sits second, which is the layout a
    // converted model carries: continuous batching flattens every sequence of
    // a step into one token run. It also makes the `[0, -1]` flattening below
    // produce a static head dimension, which is what the GPU plugin reads the
    // query head count from.
    auto data = std::make_shared<ov::op::v0::Parameter>(
        ov::element::f32,
        ov::PartialShape{ov::Dimension::dynamic(), 1, static_cast<int64_t>(config.hidden)});
    data->set_friendly_name("input");
    // Named, because a paged-attention model is driven by name: the metadata
    // ports have no meaningful order to a caller.
    data->output(0).set_names({"input"});

    const auto [q, k, v] = make_qkv(data, config);

    // Heads are formed and transposed exactly as in the SDPA block -- that is
    // where rotary embeddings would sit -- and only then flattened for the op.
    ov::Output<ov::Node> q_reshaped;
    ov::Output<ov::Node> gate_part;
    if (config.attn_output_gate) {
        auto qg = reshape_to_heads(q, config.num_heads, 2 * config.head_dim, config.infer_heads);
        std::tie(q_reshaped, gate_part) = split_query_and_gate(qg, config.head_dim, config.gate_split);
        if (config.q_branch_reshape)
            q_reshaped = reshape_to_heads(q_reshaped, config.num_heads, config.head_dim, /*infer_heads=*/false);
    } else {
        q_reshaped = reshape_to_heads(q, config.num_heads, config.head_dim, config.infer_heads);
    }
    ov::Output<ov::Node> k_reshaped = reshape_to_heads(k, config.num_kv_heads, config.head_dim, config.infer_heads);
    if (config.qk_norm) {
        q_reshaped = apply_head_rms_norm(q_reshaped, config.head_dim);
        k_reshaped = apply_head_rms_norm(k_reshaped, config.head_dim);
    }
    auto q_heads = transpose_heads(q_reshaped);
    auto k_heads = transpose_heads(k_reshaped);
    auto v_heads = transpose_heads(reshape_to_heads(v, config.num_kv_heads, config.head_dim, config.infer_heads));

    auto flatten = [](const ov::Output<ov::Node>& heads) {
        auto shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, -1});
        return std::make_shared<ov::op::v1::Reshape>(transpose_heads(heads), shape, /*special_zero=*/true);
    };

    auto cache_parameter = [](const std::string& name) {
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::dynamic, ov::PartialShape::dynamic(4));
        parameter->set_friendly_name(name);
        parameter->output(0).set_names({name});
        return parameter;
    };
    auto metadata_parameter = [](const std::string& name, const ov::PartialShape& shape) {
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, shape);
        parameter->set_friendly_name(name);
        parameter->output(0).set_names({name});
        return parameter;
    };

    auto key_cache = cache_parameter("key_cache.0");
    auto value_cache = cache_parameter("value_cache.0");
    auto past_lens = metadata_parameter("past_lens", ov::PartialShape{ov::Dimension::dynamic()});
    auto subsequence_begins = metadata_parameter("subsequence_begins", ov::PartialShape{ov::Dimension::dynamic()});
    auto block_indices = metadata_parameter("block_indices", ov::PartialShape{ov::Dimension::dynamic()});
    auto block_indices_begins = metadata_parameter("block_indices_begins", ov::PartialShape{ov::Dimension::dynamic()});
    auto max_context_len = metadata_parameter("max_context_len", ov::PartialShape{});

    auto scalar_i32 = [](int32_t value) {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, std::vector<int32_t>{value});
    };
    auto empty_i32 = []() {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});
    };
    auto empty_f32 = []() {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, std::vector<float>{});
    };

    ov::OutputVector arguments{
        flatten(q_heads),      // 0  query
        flatten(k_heads),      // 1  key
        flatten(v_heads),      // 2  value
        key_cache,             // 3
        value_cache,           // 4
        past_lens,             // 5
        subsequence_begins,    // 6
        block_indices,         // 7
        block_indices_begins,  // 8
        ov::op::v0::Constant::create(ov::element::f32,
                                     ov::Shape{},
                                     std::vector<float>{1.0f / std::sqrt(static_cast<float>(config.head_dim))}),
        scalar_i32(0),    // 10 sliding_window
        empty_f32(),      // 11 alibi_slopes
        max_context_len,  // 12
        empty_i32(),      // 13 score_aggregation_window
        empty_i32(),      // 14 rotated_block_indices
        empty_i32(),      // 15 rotation_deltas
        empty_f32(),      // 16 rotation_trig_lut
        empty_f32(),      // 17 xattention_threshold
        scalar_i32(0),    // 18 xattention_block_size
        scalar_i32(0),    // 19 xattention_stride
        empty_f32(),      // 20 sinks
        scalar_i32(0),    // 21 adaptive_rkv_start_size
        empty_i32(),      // 22 adaptive_rkv_evictable_sizes
        empty_i32(),      // 23 diversity_block_set_indices
        empty_i32(),      // 24 diversity_block_set_indices_begins
        empty_i32(),      // 25 token_type_ids
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{0}, std::vector<uint8_t>{}),  // 26 qq_bias
        empty_i32(),                                                                          // 27 qq_bias_begins
    };

    auto attention = std::make_shared<ov::op::PagedAttentionExtension>(arguments);
    // All four entries the conversion records: the pass that sizes the cache
    // needs every one of them, and it sizes the value cache from num_v_heads.
    attention->get_rt_info()["num_k_heads"] = static_cast<size_t>(config.num_kv_heads);
    attention->get_rt_info()["num_v_heads"] = static_cast<size_t>(config.num_kv_heads);
    attention->get_rt_info()["k_head_size"] = static_cast<size_t>(config.head_dim);
    attention->get_rt_info()["v_head_size"] = static_cast<size_t>(config.head_dim);

    // [tokens, heads * head_dim] -> [tokens, 1, heads, head_dim], with the head
    // dimension left to -1 and head_dim taken off the key operand, which is how
    // the conversion writes it.
    auto key_shape = std::make_shared<ov::op::v3::ShapeOf>(k_heads, ov::element::i64);
    auto last_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1});
    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0});
    auto head_dim = std::make_shared<ov::op::v0::Unsqueeze>(
        std::make_shared<ov::op::v8::Gather>(key_shape, last_axis, gather_axis),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));

    auto restored = std::make_shared<ov::op::v1::Reshape>(
        attention->output(0),
        std::make_shared<ov::op::v0::Concat>(
            ov::OutputVector{ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}),
                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}),
                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}),
                             head_dim},
            0),
        /*special_zero=*/true);

    // Back to [tokens, batch, hidden] for the out projection. Dimension 1 is
    // the batch axis, which stays put, so the head and head_dim axes are the
    // ones folded together.
    auto merged = ov::op::v0::Constant::create(ov::element::i64,
                                               ov::Shape{3},
                                               std::vector<int64_t>{0, 1, static_cast<int64_t>(q_features)});
    std::shared_ptr<ov::Node> attention_out =
        std::make_shared<ov::op::v1::Reshape>(transpose_heads(restored), merged, /*special_zero=*/true);
    if (config.attn_output_gate) {
        auto gate_shape = ov::op::v0::Constant::create(ov::element::i64,
                                                       ov::Shape{3},
                                                       std::vector<int64_t>{0, 1, static_cast<int64_t>(q_features)});
        auto gate_flat = std::make_shared<ov::op::v1::Reshape>(gate_part, gate_shape, /*special_zero=*/true);
        gate_flat->set_friendly_name("gate_reshape");
        auto gate_sig = std::make_shared<ov::op::v0::Sigmoid>(gate_flat);
        attention_out = std::make_shared<ov::op::v1::Multiply>(attention_out, gate_sig);
    }

    auto out_proj = make_projection(attention_out, q_features, config.hidden, config, false, 4);
    auto residual = std::make_shared<ov::op::v1::Add>(data, out_proj);
    auto down = make_projection(make_mlp_body(residual, config), config.intermediate, config.hidden, config, false, 7);

    auto result = std::make_shared<ov::op::v1::Add>(residual, down);
    return std::make_shared<ov::Model>(ov::OutputVector{result},
                                       ov::ParameterVector{data,
                                                           key_cache,
                                                           value_cache,
                                                           past_lens,
                                                           subsequence_begins,
                                                           block_indices,
                                                           block_indices_begins,
                                                           max_context_len},
                                       "TPTestPagedAttentionBlock");
}

/// An f32 input of `shape` for the blocks above.
///
/// A narrow range keeps the u4 weights from saturating the activations, so a
/// real mismatch is not masked by both sides producing garbage.
inline ov::Tensor make_block_input(const ov::Shape& shape, int32_t seed = 7) {
    ov::test::utils::InputGenerateData data(-1, 2, 32, seed);
    return ov::test::utils::create_and_fill_tensor(ov::element::f32, shape, data);
}

/// `tokens` positions of one sequence for make_transformer_block() and
/// make_block_with_lm_head(): [1, tokens, hidden].
inline ov::Tensor make_block_input(const BlockConfig& config, size_t tokens, int32_t seed = 7) {
    return make_block_input(ov::Shape{1, tokens, config.hidden}, seed);
}

/// `tokens` positions for make_paged_attention_block(): [tokens, 1, hidden].
inline ov::Tensor make_paged_block_input(const BlockConfig& config, size_t tokens, int32_t seed = 7) {
    return make_block_input(ov::Shape{tokens, 1, config.hidden}, seed);
}

/// Flattened 3D-head PagedAttention block ([tokens, hidden] -> [tokens, heads, 2 * head_dim]) for
/// Gated Output Attention, exercising 3D head Reshapes and direct [tokens, heads * head_dim] gating.
inline std::shared_ptr<ov::Model> make_3d_gated_paged_attention_block(const BlockConfig& config) {
    const auto q_features = config.num_heads * config.head_dim;

    auto data = std::make_shared<ov::op::v0::Parameter>(
        ov::element::f32,
        ov::PartialShape{ov::Dimension::dynamic(), static_cast<int64_t>(config.hidden)});
    data->set_friendly_name("input");
    data->output(0).set_names({"input"});

    BlockConfig gated = config;
    gated.attn_output_gate = true;
    const auto [q, k, v] = make_qkv(data, gated);

    auto reshape_3d = [](const ov::Output<ov::Node>& input, size_t heads, size_t dim, bool infer_heads) {
        auto shape = ov::op::v0::Constant::create(
            ov::element::i64,
            ov::Shape{3},
            std::vector<int64_t>{0, infer_heads ? -1 : static_cast<int64_t>(heads), static_cast<int64_t>(dim)});
        return std::make_shared<ov::op::v1::Reshape>(input, shape, /*special_zero=*/true);
    };

    auto qg = reshape_3d(q, gated.num_heads, 2 * gated.head_dim, gated.infer_heads);
    auto [q_part, gate_part] = split_query_and_gate(qg, gated.head_dim, gated.gate_split);
    if (gated.q_branch_reshape)
        q_part = reshape_3d(q_part, gated.num_heads, gated.head_dim, /*infer_heads=*/false);
    ov::Output<ov::Node> k_part = reshape_3d(k, gated.num_kv_heads, gated.head_dim, gated.infer_heads);
    ov::Output<ov::Node> v_part = reshape_3d(v, gated.num_kv_heads, gated.head_dim, gated.infer_heads);
    if (gated.qk_norm) {
        q_part = apply_head_rms_norm(q_part, gated.head_dim);
        k_part = apply_head_rms_norm(k_part, gated.head_dim);
    }

    auto flatten_2d = [](const ov::Output<ov::Node>& x) {
        auto shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, -1});
        return std::make_shared<ov::op::v1::Reshape>(x, shape, /*special_zero=*/true);
    };

    auto cache_parameter = [](const std::string& name) {
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::dynamic, ov::PartialShape::dynamic(4));
        parameter->set_friendly_name(name);
        parameter->output(0).set_names({name});
        return parameter;
    };
    auto metadata_parameter = [](const std::string& name, const ov::PartialShape& shape) {
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, shape);
        parameter->set_friendly_name(name);
        parameter->output(0).set_names({name});
        return parameter;
    };

    auto key_cache = cache_parameter("key_cache.0");
    auto value_cache = cache_parameter("value_cache.0");
    auto past_lens = metadata_parameter("past_lens", ov::PartialShape{ov::Dimension::dynamic()});
    auto subsequence_begins = metadata_parameter("subsequence_begins", ov::PartialShape{ov::Dimension::dynamic()});
    auto block_indices = metadata_parameter("block_indices", ov::PartialShape{ov::Dimension::dynamic()});
    auto block_indices_begins = metadata_parameter("block_indices_begins", ov::PartialShape{ov::Dimension::dynamic()});
    auto max_context_len = metadata_parameter("max_context_len", ov::PartialShape{});

    auto scalar_i32 = [](int32_t value) {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, std::vector<int32_t>{value});
    };
    auto empty_i32 = []() {
        return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});
    };
    auto empty_f32 = []() {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, std::vector<float>{});
    };

    ov::OutputVector arguments{
        flatten_2d(q_part),
        flatten_2d(k_part),
        flatten_2d(v_part),
        key_cache,
        value_cache,
        past_lens,
        subsequence_begins,
        block_indices,
        block_indices_begins,
        ov::op::v0::Constant::create(ov::element::f32,
                                     ov::Shape{},
                                     std::vector<float>{1.0f / std::sqrt(static_cast<float>(gated.head_dim))}),
        scalar_i32(0),
        empty_f32(),
        max_context_len,
        empty_i32(),
        empty_i32(),
        empty_i32(),
        empty_f32(),
        empty_f32(),
        scalar_i32(0),
        scalar_i32(0),
        empty_f32(),
        scalar_i32(0),
        empty_i32(),
        empty_i32(),
        empty_i32(),
        empty_i32(),
        ov::op::v0::Constant::create(ov::element::u8, ov::Shape{0}, std::vector<uint8_t>{}),
        empty_i32(),
    };

    auto attention = std::make_shared<ov::op::PagedAttentionExtension>(arguments);
    attention->get_rt_info()["num_k_heads"] = static_cast<size_t>(gated.num_kv_heads);
    attention->get_rt_info()["num_v_heads"] = static_cast<size_t>(gated.num_kv_heads);
    attention->get_rt_info()["k_head_size"] = static_cast<size_t>(gated.head_dim);
    attention->get_rt_info()["v_head_size"] = static_cast<size_t>(gated.head_dim);

    auto gate_shape = ov::op::v0::Constant::create(ov::element::i64,
                                                   ov::Shape{2},
                                                   std::vector<int64_t>{0, static_cast<int64_t>(q_features)});
    auto gate_flat = std::make_shared<ov::op::v1::Reshape>(gate_part, gate_shape, /*special_zero=*/true);
    gate_flat->set_friendly_name("gate_reshape");
    auto gate_sig = std::make_shared<ov::op::v0::Sigmoid>(gate_flat);
    auto attention_out = std::make_shared<ov::op::v1::Multiply>(attention->output(0), gate_sig);

    auto out_proj = make_projection(attention_out, q_features, gated.hidden, gated, false, 4);
    auto residual = std::make_shared<ov::op::v1::Add>(data, out_proj);
    auto down = make_projection(make_mlp_body(residual, gated), gated.intermediate, gated.hidden, gated, false, 7);
    auto result = std::make_shared<ov::op::v1::Add>(residual, down);
    return std::make_shared<ov::Model>(ov::OutputVector{result},
                                       ov::ParameterVector{data,
                                                           key_cache,
                                                           value_cache,
                                                           past_lens,
                                                           subsequence_begins,
                                                           block_indices,
                                                           block_indices_begins,
                                                           max_context_len},
                                       "TPTest3DGatedPagedAttentionBlock");
}

/// Configuration for synthetic tiled 3-GEMM MoE (+ optional shared expert) blocks matching Qwen3.5 IR.
struct MoEConfig {
    size_t hidden = 256;
    size_t num_heads = 16;
    size_t num_kv_heads = 4;
    size_t head_dim = 16;
    size_t num_experts = 8;
    size_t top_k = 2;
    size_t moe_intermediate = 256;
    size_t shared_intermediate = 0;  ///< 0 means same as moe_intermediate
    int group_size = 32;             ///< quantization group; -1 disables compression
    int shared_group_size = 0;       ///< 0 means same as group_size; -1 disables compression
    ov::element::Type weights_precision = ov::element::u4;
    ov::element::Type activation_precision = ov::element::f32;
    bool transpose_b = true;
    bool shared_expert = true;
    bool shared_expert_gated = true;
    bool commute_add = false;
    bool keep_dims_squeeze = false;
    bool shared_end_reshape = true;
    bool with_attention = true;
};

/// Builds a deterministic 2D or 3D weight (plain f16/f32 or compressed u4/i4 decompression chain).
inline ov::Output<ov::Node> make_moe_weight(const ov::Shape& logical_shape,
                                            int group_size,
                                            ov::element::Type weights_precision,
                                            ov::element::Type activation_precision,
                                            bool transpose_b,
                                            size_t seed) {
    const size_t rank = logical_shape.size();
    OPENVINO_ASSERT(rank == 2 || rank == 3);
    const size_t leading = rank == 3 ? logical_shape[0] : 1;
    const size_t rows = logical_shape[rank - 2];
    const size_t cols = logical_shape[rank - 1];

    if (group_size <= 0 || weights_precision.is_real()) {
        const size_t total = ov::shape_size(logical_shape);
        std::vector<float> vals(total);
        for (size_t i = 0; i < total; ++i) {
            const int32_t v = static_cast<int32_t>((i * 131 + seed * 17 + 7) % 19) - 9;
            vals[i] = static_cast<float>(v) * 0.03f;
        }
        auto c = ov::op::v0::Constant::create(weights_precision, logical_shape, vals);
        if (weights_precision != activation_precision)
            return std::make_shared<ov::op::v0::Convert>(c, activation_precision);
        return c;
    }

    const size_t gs = static_cast<size_t>(group_size);
    const size_t k_dim = transpose_b ? cols : rows;
    OPENVINO_ASSERT(k_dim % gs == 0);
    const size_t groups = k_dim / gs;

    ov::Shape wei_shape;
    ov::Shape param_shape;
    if (rank == 3) {
        if (transpose_b) {
            wei_shape = {leading, rows, groups, gs};
            param_shape = {leading, rows, groups, 1};
        } else {
            wei_shape = {leading, groups, gs, cols};
            param_shape = {leading, groups, 1, cols};
        }
    } else {
        if (transpose_b) {
            wei_shape = {rows, groups, gs};
            param_shape = {rows, groups, 1};
        } else {
            wei_shape = {groups, gs, cols};
            param_shape = {groups, 1, cols};
        }
    }

    const size_t w_elems = ov::shape_size(wei_shape);
    const size_t p_elems = ov::shape_size(param_shape);
    std::vector<int32_t> w_vals(w_elems);
    std::vector<int32_t> zp_vals(p_elems);
    std::vector<float> sc_vals(p_elems);
    const bool is_signed = weights_precision.is_signed();
    for (size_t i = 0; i < w_elems; ++i) {
        const int32_t r = static_cast<int32_t>((i * 37 + seed * 13 + 3) % 11);
        w_vals[i] = is_signed ? (r - 5) : (r + 2);
    }
    for (size_t i = 0; i < p_elems; ++i) {
        zp_vals[i] = is_signed ? 0 : static_cast<int32_t>(5 + ((i + seed) % 3));
        sc_vals[i] = 0.02f + 0.005f * static_cast<float>((i + seed) % 5);
    }

    auto wei = ov::op::v0::Constant::create(weights_precision, wei_shape, w_vals);
    auto zp = ov::op::v0::Constant::create(weights_precision, param_shape, zp_vals);
    auto scale = ov::op::v0::Constant::create(ov::element::f16, param_shape, sc_vals);

    auto w_f16 = std::make_shared<ov::op::v0::Convert>(wei, ov::element::f16);
    auto zp_f16 = std::make_shared<ov::op::v0::Convert>(zp, ov::element::f16);
    auto sub = std::make_shared<ov::op::v1::Subtract>(w_f16, zp_f16);
    auto mul = std::make_shared<ov::op::v1::Multiply>(sub, scale);

    std::vector<int64_t> target(logical_shape.begin(), logical_shape.end());
    auto reshape = std::make_shared<ov::op::v1::Reshape>(
        mul,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{target.size()}, target),
        /*special_zero=*/false);
    if (activation_precision != ov::element::f16)
        return std::make_shared<ov::op::v0::Convert>(reshape, activation_precision);
    return reshape;
}

/// Builds the tiled 3-GEMM MoE (+ optional gated/ungated shared expert) subgraph over `input` ([B, S, H] or [T, H]).
inline ov::Output<ov::Node> make_tiled_3gemm_moe_subgraph(const ov::Output<ov::Node>& input,
                                                          const MoEConfig& config,
                                                          const std::string& prefix = "") {
    const auto H = static_cast<int64_t>(config.hidden);
    const auto E = static_cast<int64_t>(config.num_experts);
    const auto K = static_cast<int64_t>(config.top_k);
    const auto sh_inter = static_cast<int64_t>(config.shared_intermediate > 0 ? config.shared_intermediate : config.moe_intermediate);
    const int sh_gs = config.shared_group_size == 0 ? config.group_size : config.shared_group_size;
    const auto act_et = config.activation_precision;
    const bool is_3d_in = input.get_partial_shape().rank().get_length() == 3;

    // Flatten to [-1, H] for router and tiled expert dispatch.
    auto flat_x = std::make_shared<ov::op::v1::Reshape>(
        input,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, H}),
        /*special_zero=*/false);

    // Router: MatMul([-1, H], [E, H], tb=true) -> SoftMax -> TopK -> ReduceSum -> Divide -> ScatterElementsUpdate -> Transpose -> Reshape -> [Unsqueeze]
    auto router_w = make_moe_weight({config.num_experts, config.hidden}, -1, act_et, act_et, true, 101);
    auto router_mm = std::make_shared<ov::op::v0::MatMul>(flat_x, router_w, false, true);
    router_mm->set_friendly_name(prefix + "moe_router");

    auto probs = std::make_shared<ov::op::v8::Softmax>(router_mm, -1);
    auto topk = std::make_shared<ov::op::v11::TopK>(
        probs,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{K}),
        -1,
        ov::op::v11::TopK::Mode::MAX,
        ov::op::v11::TopK::SortType::SORT_VALUES);
    auto topk_sum = std::make_shared<ov::op::v1::ReduceSum>(
        topk->output(0),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}),
        /*keep_dims=*/true);
    auto norm_weights = std::make_shared<ov::op::v1::Divide>(topk->output(0), topk_sum);

    auto router_shape = std::make_shared<ov::op::v3::ShapeOf>(router_mm, ov::element::i64);
    auto zero = ov::op::v0::Constant::create(act_et, ov::Shape{}, std::vector<float>{0.0f});
    auto zeros = std::make_shared<ov::op::v3::Broadcast>(zero, router_shape);
    auto scatter = std::make_shared<ov::op::v12::ScatterElementsUpdate>(
        zeros,
        topk->output(1),
        norm_weights,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}));
    auto r_trans = std::make_shared<ov::op::v1::Transpose>(
        scatter,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{1, 0}));

    ov::Output<ov::Node> router_weights;
    if (is_3d_in) {
        auto r_reshape = std::make_shared<ov::op::v1::Reshape>(
            r_trans,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{E, 1, -1}),
            /*special_zero=*/false);
        router_weights = std::make_shared<ov::op::v0::Unsqueeze>(
            r_reshape,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}));
    } else {
        auto r_reshape = std::make_shared<ov::op::v1::Reshape>(
            r_trans,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{E, -1}),
            /*special_zero=*/false);
        router_weights = std::make_shared<ov::op::v0::Unsqueeze>(
            r_reshape,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}));
    }

    // Routed experts: Tile -> Reshape([E, -1, H]) -> gate/up/down 3D MatMuls -> Reshape -> Multiply -> ReduceSum
    auto tile = std::make_shared<ov::op::v0::Tile>(
        flat_x,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{E, 1}));
    auto tiled_3d = std::make_shared<ov::op::v1::Reshape>(
        tile,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{E, -1, H}),
        /*special_zero=*/false);

    const ov::Shape gu_shape =
        config.transpose_b ? ov::Shape{config.num_experts, config.moe_intermediate, config.hidden}
                           : ov::Shape{config.num_experts, config.hidden, config.moe_intermediate};
    const ov::Shape down_shape =
        config.transpose_b ? ov::Shape{config.num_experts, config.hidden, config.moe_intermediate}
                           : ov::Shape{config.num_experts, config.moe_intermediate, config.hidden};

    auto gate_w = make_moe_weight(gu_shape, config.group_size, config.weights_precision, act_et, config.transpose_b, 201);
    auto up_w = make_moe_weight(gu_shape, config.group_size, config.weights_precision, act_et, config.transpose_b, 202);
    auto down_w = make_moe_weight(down_shape, config.group_size, config.weights_precision, act_et, config.transpose_b, 203);

    auto gate_mm = std::make_shared<ov::op::v0::MatMul>(tiled_3d, gate_w, false, config.transpose_b);
    gate_mm->set_friendly_name(prefix + "moe_gate");
    auto swish = std::make_shared<ov::op::v4::Swish>(gate_mm);

    auto up_mm = std::make_shared<ov::op::v0::MatMul>(tiled_3d, up_w, false, config.transpose_b);
    up_mm->set_friendly_name(prefix + "moe_up");

    auto swiglu = std::make_shared<ov::op::v1::Multiply>(swish, up_mm);
    auto down_mm = std::make_shared<ov::op::v0::MatMul>(swiglu, down_w, false, config.transpose_b);
    down_mm->set_friendly_name(prefix + "moe_down");

    std::vector<int64_t> end_target = is_3d_in ? std::vector<int64_t>{E, 1, -1, H} : std::vector<int64_t>{E, -1, H};
    auto end_reshape = std::make_shared<ov::op::v1::Reshape>(
        down_mm,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{end_target.size()}, end_target),
        /*special_zero=*/false);

    auto weighted = std::make_shared<ov::op::v1::Multiply>(end_reshape, router_weights);
    auto axis0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0});

    std::shared_ptr<ov::Node> routed_out;
    if (config.keep_dims_squeeze) {
        auto red = std::make_shared<ov::op::v1::ReduceSum>(weighted, axis0, /*keep_dims=*/true);
        red->set_friendly_name(prefix + "moe_reduce_sum");
        routed_out = std::make_shared<ov::op::v0::Squeeze>(red, axis0);
        routed_out->set_friendly_name(prefix + "moe_reduce_squeeze");
    } else {
        routed_out = std::make_shared<ov::op::v1::ReduceSum>(weighted, axis0, /*keep_dims=*/false);
        routed_out->set_friendly_name(prefix + "moe_reduce_sum");
    }

    if (!config.shared_expert)
        return routed_out;

    // Shared expert: gate -> Swish, up -> Multiply -> down -> [Sigmoid(gate_gate) * down] -> [Reshape] -> Add
    const ov::Shape sh_gu_shape =
        config.transpose_b ? ov::Shape{static_cast<size_t>(sh_inter), config.hidden}
                           : ov::Shape{config.hidden, static_cast<size_t>(sh_inter)};
    const ov::Shape sh_down_shape =
        config.transpose_b ? ov::Shape{config.hidden, static_cast<size_t>(sh_inter)}
                           : ov::Shape{static_cast<size_t>(sh_inter), config.hidden};

    auto sh_gate_w = make_moe_weight(sh_gu_shape, sh_gs, config.weights_precision, act_et, config.transpose_b, 301);
    auto sh_up_w = make_moe_weight(sh_gu_shape, sh_gs, config.weights_precision, act_et, config.transpose_b, 302);
    auto sh_down_w = make_moe_weight(sh_down_shape, sh_gs, config.weights_precision, act_et, config.transpose_b, 303);

    auto sh_gate = std::make_shared<ov::op::v0::MatMul>(flat_x, sh_gate_w, false, config.transpose_b);
    sh_gate->set_friendly_name(prefix + "shared_gate");
    auto sh_swish = std::make_shared<ov::op::v4::Swish>(sh_gate);

    auto sh_up = std::make_shared<ov::op::v0::MatMul>(flat_x, sh_up_w, false, config.transpose_b);
    sh_up->set_friendly_name(prefix + "shared_up");

    auto sh_mul = std::make_shared<ov::op::v1::Multiply>(sh_swish, sh_up);
    auto sh_down = std::make_shared<ov::op::v0::MatMul>(sh_mul, sh_down_w, false, config.transpose_b);
    sh_down->set_friendly_name(prefix + "shared_down");

    ov::Output<ov::Node> sh_out = sh_down;
    if (config.shared_expert_gated) {
        auto gg_w = make_moe_weight({1, config.hidden}, -1, act_et, act_et, true, 304);
        auto gg_mm = std::make_shared<ov::op::v0::MatMul>(flat_x, gg_w, false, true);
        gg_mm->set_friendly_name(prefix + "shared_expert_gate");
        auto gg_sig = std::make_shared<ov::op::v0::Sigmoid>(gg_mm);
        sh_out = std::make_shared<ov::op::v1::Multiply>(gg_sig, sh_down);
    }

    if (config.shared_end_reshape) {
        std::vector<int64_t> sh_target = is_3d_in ? std::vector<int64_t>{1, -1, H} : std::vector<int64_t>{-1, H};
        sh_out = std::make_shared<ov::op::v1::Reshape>(
            sh_out,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{sh_target.size()}, sh_target),
            /*special_zero=*/false);
    } else if (is_3d_in) {
        sh_out = std::make_shared<ov::op::v1::Reshape>(
            sh_out,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, -1, H}),
            /*special_zero=*/false);
    }

    auto combine = config.commute_add ? std::make_shared<ov::op::v1::Add>(sh_out, routed_out)
                                      : std::make_shared<ov::op::v1::Add>(routed_out, sh_out);
    combine->set_friendly_name(prefix + "moe_combine_add");
    return combine;
}

/// Full transformer block: GQA attention (optional, enabled by default so TPLayerAnalyzer runs) + Tiled 3-GEMM MoE.
inline std::shared_ptr<ov::Model> make_tiled_3gemm_moe_block(const MoEConfig& config) {
    const auto act_et = config.activation_precision;
    auto data = std::make_shared<ov::op::v0::Parameter>(
        act_et,
        ov::PartialShape{1, ov::Dimension::dynamic(), static_cast<int64_t>(config.hidden)});
    data->set_friendly_name("input");
    data->output(0).set_names({"input"});

    ov::Output<ov::Node> mlp_in = data;
    if (config.with_attention) {
        BlockConfig attn;
        attn.hidden = config.hidden;
        attn.num_heads = config.num_heads;
        attn.num_kv_heads = config.num_kv_heads;
        attn.head_dim = config.head_dim;
        attn.group_size = -1;
        attn.weights_precision = act_et;

        auto make_attn_proj = [&](const ov::Output<ov::Node>& x, size_t in_f, size_t out_f, size_t seed) {
            auto w = make_moe_weight({out_f, in_f}, -1, act_et, act_et, true, seed);
            return std::make_shared<ov::op::v0::MatMul>(x, w, false, true);
        };
        const size_t q_f = config.num_heads * config.head_dim;
        const size_t kv_f = config.num_kv_heads * config.head_dim;
        auto q = transpose_heads(reshape_to_heads(make_attn_proj(data, config.hidden, q_f, 1), config.num_heads, config.head_dim, false));
        auto k = transpose_heads(reshape_to_heads(make_attn_proj(data, config.hidden, kv_f, 2), config.num_kv_heads, config.head_dim, false));
        auto v = transpose_heads(reshape_to_heads(make_attn_proj(data, config.hidden, kv_f, 3), config.num_kv_heads, config.head_dim, false));

        auto expand_typed = [&](const ov::Output<ov::Node>& kv) {
            const auto group = config.num_heads / config.num_kv_heads;
            auto ax = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2});
            auto unsq = std::make_shared<ov::op::v0::Unsqueeze>(kv, ax);
            auto ones = ov::op::v0::Constant::create(act_et, ov::Shape{1, 1, group, 1, 1}, std::vector<float>(group, 1.0f));
            auto exp = std::make_shared<ov::op::v1::Multiply>(unsq, ones);
            auto merged = ov::op::v0::Constant::create(
                ov::element::i64,
                ov::Shape{4},
                std::vector<int64_t>{0, static_cast<int64_t>(config.num_heads), -1, static_cast<int64_t>(config.head_dim)});
            return std::make_shared<ov::op::v1::Reshape>(exp, merged, true);
        };

        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, expand_typed(k), expand_typed(v), true);
        auto merged = ov::op::v0::Constant::create(
            ov::element::i64,
            ov::Shape{3},
            std::vector<int64_t>{0, 0, static_cast<int64_t>(q_f)});
        auto attn_out = std::make_shared<ov::op::v1::Reshape>(transpose_heads(sdpa), merged, true);
        auto o_proj = make_attn_proj(attn_out, q_f, config.hidden, 4);
        mlp_in = std::make_shared<ov::op::v1::Add>(data, o_proj);
    }

    auto moe_out = make_tiled_3gemm_moe_subgraph(mlp_in, config);
    auto res = std::make_shared<ov::op::v1::Add>(mlp_in, moe_out);
    res->set_friendly_name("layer_out");
    return std::make_shared<ov::Model>(ov::OutputVector{res}, ov::ParameterVector{data}, "TPTestTiled3GemmMoEBlock");
}

/// Hybrid model combining one full-attention + MoE layer with a replicated linear-attention layer
/// (PagedCausalConv1D + PagedGatedDeltaNet with in_proj_qkv/a/b/z + out_proj, and optional PagedSelectiveSSM
/// and optional unrelated linear layer for negative unclaimed verification).
inline std::shared_ptr<ov::Model> make_hybrid_linear_attention_model(const MoEConfig& config,
                                                                     bool include_ssm = true,
                                                                     bool include_unclaimed = false) {
    const auto act_et = config.activation_precision;
    const auto H = static_cast<int64_t>(config.hidden);
    const size_t la_heads = 4;
    const size_t la_k_dim = 8;
    const size_t la_v_dim = 16;
    const size_t qkv_dim = la_heads * (2 * la_k_dim + la_v_dim);
    const size_t z_dim = la_heads * la_v_dim;

    auto base = make_tiled_3gemm_moe_block(config);
    ov::ParameterVector params = base->get_parameters();
    ov::Output<ov::Node> x = base->get_results()[0]->input_value(0);

    // Flatten [1, T, H] -> [T, H] for paged linear-attention ops.
    auto flat_x = std::make_shared<ov::op::v1::Reshape>(
        x,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, H}),
        /*special_zero=*/false);

    auto make_lin = [&](const ov::Output<ov::Node>& in, size_t in_f, size_t out_f, size_t seed, const std::string& name) {
        auto w = make_moe_weight({out_f, in_f}, -1, act_et, act_et, true, seed);
        auto mm = std::make_shared<ov::op::v0::MatMul>(in, w, false, true);
        mm->set_friendly_name(name);
        return mm;
    };

    auto meta_param = [&](const std::string& name) {
        auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
        p->set_friendly_name(name);
        params.push_back(p);
        return p;
    };
    auto subseq = meta_param("subsequence_begins");
    auto block_idx = meta_param("la.block_indices");
    auto block_begins = meta_param("la.block_indices_begins");
    auto past_lens = meta_param("la.past_lens");
    auto cache_interval = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    cache_interval->set_friendly_name("la.cache_interval");
    params.push_back(cache_interval);

    // 1. PagedCausalConv1D + PagedGatedDeltaNet layer
    auto in_proj_qkv = make_lin(flat_x, config.hidden, qkv_dim, 401, "la_in_proj_qkv");
    auto in_proj_a = make_lin(flat_x, config.hidden, la_heads, 402, "la_in_proj_a");
    auto in_proj_b = make_lin(flat_x, config.hidden, la_heads, 403, "la_in_proj_b");
    auto in_proj_z = make_lin(flat_x, config.hidden, z_dim, 404, "la_in_proj_z");

    auto conv_state = std::make_shared<ov::op::v0::Parameter>(
        act_et,
        ov::PartialShape{ov::Dimension::dynamic(), static_cast<int64_t>(qkv_dim), 4});
    conv_state->set_friendly_name("conv_state_table.0");
    params.push_back(conv_state);
    auto conv_w = ov::op::v0::Constant::create(act_et, ov::Shape{qkv_dim, 1, 4}, std::vector<float>(qkv_dim * 4, 0.05f));
    auto conv_b = ov::op::v0::Constant::create(act_et, ov::Shape{qkv_dim}, std::vector<float>(qkv_dim, 0.0f));
    auto conv_out = std::make_shared<ov::op::internal::PagedCausalConv1D>(
        ov::OutputVector{in_proj_qkv, conv_state, conv_w, conv_b, subseq, block_idx, block_begins, past_lens, cache_interval});
    auto conv_act = std::make_shared<ov::op::v4::Swish>(conv_out);

    auto qkv_split = std::make_shared<ov::op::v1::VariadicSplit>(
        conv_act,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
        ov::op::v0::Constant::create(
            ov::element::i64,
            ov::Shape{3},
            std::vector<int64_t>{static_cast<int64_t>(la_heads * la_k_dim),
                                 static_cast<int64_t>(la_heads * la_k_dim),
                                 static_cast<int64_t>(la_heads * la_v_dim)}));
    auto reshape_3d = [&](const ov::Output<ov::Node>& t, size_t d) {
        return std::make_shared<ov::op::v1::Reshape>(
            t,
            ov::op::v0::Constant::create(
                ov::element::i64,
                ov::Shape{3},
                std::vector<int64_t>{-1, static_cast<int64_t>(la_heads), static_cast<int64_t>(d)}),
            false);
    };
    auto q_la = reshape_3d(qkv_split->output(0), la_k_dim);
    auto k_la = reshape_3d(qkv_split->output(1), la_k_dim);
    auto v_la = reshape_3d(qkv_split->output(2), la_v_dim);

    auto dt_bias = ov::op::v0::Constant::create(act_et, ov::Shape{la_heads}, std::vector<float>(la_heads, 0.1f));
    auto a_scale = ov::op::v0::Constant::create(act_et, ov::Shape{la_heads}, std::vector<float>(la_heads, -0.5f));
    auto gate_la = std::make_shared<ov::op::v1::Multiply>(
        std::make_shared<ov::op::v4::SoftPlus>(std::make_shared<ov::op::v1::Add>(in_proj_a, dt_bias)),
        a_scale);
    auto beta_la = std::make_shared<ov::op::v0::Sigmoid>(in_proj_b);

    auto gdn_state = std::make_shared<ov::op::v0::Parameter>(
        act_et,
        ov::PartialShape{ov::Dimension::dynamic(),
                         static_cast<int64_t>(la_heads),
                         static_cast<int64_t>(la_v_dim),
                         static_cast<int64_t>(la_k_dim)});
    gdn_state->set_friendly_name("gated_delta_state_table.0");
    params.push_back(gdn_state);

    auto gdn = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(
        ov::OutputVector{q_la, k_la, v_la, gdn_state, gate_la, beta_la, subseq, block_idx, block_begins, past_lens, cache_interval});
    auto gdn_flat = std::make_shared<ov::op::v1::Reshape>(
        gdn->output(0),
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, static_cast<int64_t>(z_dim)}),
        false);
    auto z_gated = std::make_shared<ov::op::v1::Multiply>(gdn_flat, std::make_shared<ov::op::v4::Swish>(in_proj_z));
    auto la_out_proj = make_lin(z_gated, z_dim, config.hidden, 405, "la_out_proj");

    ov::Output<ov::Node> cur = std::make_shared<ov::op::v1::Add>(flat_x, la_out_proj);

    // 2. Optional PagedSelectiveSSM layer
    if (include_ssm) {
        const size_t ssm_heads = 4;
        const size_t ssm_dim = 8;
        const size_t ssm_groups = 2;
        auto ssm_in = make_lin(cur, config.hidden, ssm_heads * ssm_dim, 411, "ssm_in_proj");
        auto ssm_dt = make_lin(cur, config.hidden, ssm_heads, 412, "ssm_dt_proj");
        auto ssm_b = make_lin(cur, config.hidden, ssm_groups * ssm_dim, 413, "ssm_b_proj");
        auto ssm_c = make_lin(cur, config.hidden, ssm_groups * ssm_dim, 414, "ssm_c_proj");

        auto ssm_A = ov::op::v0::Constant::create(act_et, ov::Shape{ssm_heads}, std::vector<float>(ssm_heads, -0.5f));
        auto ssm_state = std::make_shared<ov::op::v0::Parameter>(
            act_et,
            ov::PartialShape{ov::Dimension::dynamic(),
                             static_cast<int64_t>(ssm_heads),
                             static_cast<int64_t>(ssm_dim),
                             static_cast<int64_t>(ssm_dim)});
        ssm_state->set_friendly_name("ssm_state_table.0");
        params.push_back(ssm_state);

        auto r_x = std::make_shared<ov::op::v1::Reshape>(
            ssm_in,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{-1, static_cast<int64_t>(ssm_heads), static_cast<int64_t>(ssm_dim)}),
            false);
        auto r_b = std::make_shared<ov::op::v1::Reshape>(
            ssm_b,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{-1, static_cast<int64_t>(ssm_groups), static_cast<int64_t>(ssm_dim)}),
            false);
        auto r_c = std::make_shared<ov::op::v1::Reshape>(
            ssm_c,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{-1, static_cast<int64_t>(ssm_groups), static_cast<int64_t>(ssm_dim)}),
            false);

        auto ssm = std::make_shared<ov::op::internal::PagedSelectiveSSM>(
            ov::OutputVector{ssm_A, ssm_dt, r_b, r_x, r_c, ssm_state, subseq, block_idx, block_begins, past_lens, cache_interval});
        auto ssm_flat = std::make_shared<ov::op::v1::Reshape>(
            ssm->output(0),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, static_cast<int64_t>(ssm_heads * ssm_dim)}),
            false);
        auto ssm_out = make_lin(ssm_flat, ssm_heads * ssm_dim, config.hidden, 415, "ssm_out_proj");
        cur = std::make_shared<ov::op::v1::Add>(cur, ssm_out);
    }

    // 3. Optional unrelated projection to verify unclaimed stays accurate.
    if (include_unclaimed) {
        auto unrelated = make_lin(cur, config.hidden, config.hidden, 499, "unrecognized_proj");
        cur = std::make_shared<ov::op::v1::Add>(cur, unrelated);
    }

    return std::make_shared<ov::Model>(ov::OutputVector{cur}, params, "TPTestHybridLinearAttentionModel");
}

/// Configuration for a synthetic 4-layer Qwen3.5 hybrid MoE model (3 replicated linear-attention
/// layers + 1 Gated Output Attention layer + 4 tiled 3-GEMM MoE + gated shared expert layers + lm_head).
struct Qwen35HybridConfig {
    size_t num_linear_layers = 3;
    size_t hidden = 256;
    size_t num_heads = 32;
    size_t num_kv_heads = 2;
    size_t head_dim = 32;
    size_t la_heads = 4;
    size_t la_k_dim = 8;
    size_t la_v_dim = 16;
    size_t num_experts = 8;
    size_t top_k = 2;
    size_t moe_intermediate = 1024;
    int group_size = 128;
    size_t vocab_size = 256;
    ov::element::Type weights_precision = ov::element::u4;
    ov::element::Type activation_precision = ov::element::f32;
    bool paged = true;
    bool gather_before_lm_head = false;
};

/// Builds a 4-layer Qwen3.5-topology hybrid MoE model:
///   - `num_linear_layers` (default 3) replicated linear-attention layers (`PagedCausalConv1D` +
///     `PagedGatedDeltaNet` in paged mode, or stateful `GroupConvolution` + `GatedDeltaNet` in
///     stateful mode), each followed by a tiled 3-GEMM MoE + gated shared-expert block;
///   - 1 Gated Output Attention full-attention layer (`num_heads` Q, `num_kv_heads` KV,
///     `VARIADIC_DYNAMIC` Q/gate split, `q_norm`/`k_norm`, `Sigmoid` output gate before `o_proj`),
///     followed by a tiled 3-GEMM MoE + gated shared-expert block;
///   - `lm_head` vocabulary projection (with optional `Gather` before `lm_head` matching GenAI's
///     `apply_gather_before_matmul_transformation` when `paged && gather_before_lm_head`).
inline std::shared_ptr<ov::Model> make_qwen35_hybrid_block(const Qwen35HybridConfig& config = {}) {
    const auto act_et = config.activation_precision;
    const auto H = static_cast<int64_t>(config.hidden);
    const size_t qkv_dim = config.la_heads * (2 * config.la_k_dim + config.la_v_dim);
    const size_t z_dim = config.la_heads * config.la_v_dim;
    const size_t q_features = config.num_heads * config.head_dim;
    const size_t kv_features = config.num_kv_heads * config.head_dim;

    ov::ParameterVector params;
    ov::SinkVector sinks;

    auto add_param = [&](const std::string& name, ov::element::Type et, const ov::PartialShape& ps) {
        auto param = std::make_shared<ov::op::v0::Parameter>(et, ps);
        param->set_friendly_name(name);
        param->output(0).set_names({name});
        params.push_back(param);
        return param;
    };

    auto make_lin = [&](const ov::Output<ov::Node>& in,
                        size_t in_f,
                        size_t out_f,
                        int gs,
                        ov::element::Type w_et,
                        size_t seed,
                        const std::string& name) {
        auto w = make_moe_weight({out_f, in_f}, gs, w_et, act_et, true, seed);
        auto mm = std::make_shared<ov::op::v0::MatMul>(in, w, false, true);
        mm->set_friendly_name(name);
        return mm;
    };

    auto data = add_param(
        "input",
        act_et,
        config.paged ? ov::PartialShape{ov::Dimension::dynamic(), 1, H}
                     : ov::PartialShape{1, ov::Dimension::dynamic(), H});

    std::shared_ptr<ov::op::v0::Parameter> key_cache, value_cache;
    std::shared_ptr<ov::op::v0::Parameter> past_lens, subsequence_begins, block_indices, block_indices_begins, max_context_len;
    std::shared_ptr<ov::op::v0::Parameter> la_block_indices, la_block_begins, la_past_lens, la_cache_interval;

    if (config.paged) {
        key_cache = add_param("key_cache.0", ov::element::dynamic, ov::PartialShape::dynamic(4));
        value_cache = add_param("value_cache.0", ov::element::dynamic, ov::PartialShape::dynamic(4));
        past_lens = add_param("past_lens", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
        subsequence_begins = add_param("subsequence_begins", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
        block_indices = add_param("block_indices", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
        block_indices_begins = add_param("block_indices_begins", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
        max_context_len = add_param("max_context_len", ov::element::i32, ov::PartialShape{});
        la_block_indices = add_param("la.block_indices", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
        la_block_begins = add_param("la.block_indices_begins", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
        la_past_lens = add_param("la.past_lens", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
        la_cache_interval = add_param("la.cache_interval", ov::element::i32, ov::PartialShape{ov::Dimension::dynamic()});
    }

    MoEConfig moe_cfg;
    moe_cfg.hidden = config.hidden;
    moe_cfg.num_heads = config.num_heads;
    moe_cfg.num_kv_heads = config.num_kv_heads;
    moe_cfg.head_dim = config.head_dim;
    moe_cfg.num_experts = config.num_experts;
    moe_cfg.top_k = config.top_k;
    moe_cfg.moe_intermediate = config.moe_intermediate;
    moe_cfg.group_size = config.group_size;
    moe_cfg.weights_precision = config.weights_precision;
    moe_cfg.activation_precision = act_et;
    moe_cfg.shared_expert = true;
    moe_cfg.shared_expert_gated = true;
    moe_cfg.with_attention = false;

    auto append_moe_layer = [&](const ov::Output<ov::Node>& x, size_t layer_idx) -> ov::Output<ov::Node> {
        const std::string prefix = "layer" + std::to_string(layer_idx) + "_";
        auto normed = apply_head_rms_norm(x, config.hidden);
        if (config.paged) {
            auto flat = std::make_shared<ov::op::v1::Reshape>(
                normed,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, H}),
                false);
            auto moe_2d = make_tiled_3gemm_moe_subgraph(flat, moe_cfg, prefix);
            auto moe_3d = std::make_shared<ov::op::v0::Unsqueeze>(
                moe_2d,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}));
            return std::make_shared<ov::op::v1::Add>(x, moe_3d);
        }
        auto moe_3d = make_tiled_3gemm_moe_subgraph(normed, moe_cfg, prefix);
        return std::make_shared<ov::op::v1::Add>(x, moe_3d);
    };

    ov::Output<ov::Node> cur = data;

    // 1. Replicated linear-attention layers + tiled 3-GEMM MoE layers.
    for (size_t layer = 0; layer < config.num_linear_layers; ++layer) {
        const std::string pfx = "layer" + std::to_string(layer) + "_la_";
        const size_t seed_base = 1000 + layer * 20;
        auto la_in = apply_head_rms_norm(cur, config.hidden);

        if (config.paged) {
            auto flat = std::make_shared<ov::op::v1::Reshape>(
                la_in,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, H}),
                false);
            auto in_qkv = make_lin(flat, config.hidden, qkv_dim, -1, act_et, seed_base + 1, pfx + "in_proj_qkv");
            auto in_a = make_lin(flat, config.hidden, config.la_heads, -1, act_et, seed_base + 2, pfx + "in_proj_a");
            auto in_b = make_lin(flat, config.hidden, config.la_heads, -1, act_et, seed_base + 3, pfx + "in_proj_b");
            auto in_z = make_lin(flat, config.hidden, z_dim, -1, act_et, seed_base + 4, pfx + "in_proj_z");

            auto conv_state = add_param(
                "conv_state_table." + std::to_string(layer),
                ov::element::dynamic,
                ov::PartialShape{ov::Dimension::dynamic(), static_cast<int64_t>(qkv_dim), 4});
            auto conv_w = ov::op::v0::Constant::create(act_et, ov::Shape{qkv_dim, 1, 4}, std::vector<float>(qkv_dim * 4, 0.02f));
            auto conv_b = ov::op::v0::Constant::create(act_et, ov::Shape{qkv_dim}, std::vector<float>(qkv_dim, 0.0f));
            auto conv = std::make_shared<ov::op::internal::PagedCausalConv1D>(
                ov::OutputVector{in_qkv, conv_state, conv_w, conv_b, subsequence_begins, la_block_indices, la_block_begins, la_past_lens, la_cache_interval});
            auto conv_act = std::make_shared<ov::op::v4::Swish>(conv);

            auto qkv_split = std::make_shared<ov::op::v1::VariadicSplit>(
                conv_act,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
                ov::op::v0::Constant::create(
                    ov::element::i64,
                    ov::Shape{3},
                    std::vector<int64_t>{static_cast<int64_t>(config.la_heads * config.la_k_dim),
                                         static_cast<int64_t>(config.la_heads * config.la_k_dim),
                                         static_cast<int64_t>(config.la_heads * config.la_v_dim)}));
            auto reshape_la = [&](const ov::Output<ov::Node>& t, size_t d) {
                return std::make_shared<ov::op::v1::Reshape>(
                    t,
                    ov::op::v0::Constant::create(
                        ov::element::i64,
                        ov::Shape{3},
                        std::vector<int64_t>{-1, static_cast<int64_t>(config.la_heads), static_cast<int64_t>(d)}),
                    false);
            };
            auto dt_bias = ov::op::v0::Constant::create(act_et, ov::Shape{config.la_heads}, std::vector<float>(config.la_heads, 0.1f));
            auto a_scale = ov::op::v0::Constant::create(act_et, ov::Shape{config.la_heads}, std::vector<float>(config.la_heads, -0.5f));
            auto gate_la = std::make_shared<ov::op::v1::Multiply>(
                std::make_shared<ov::op::v4::SoftPlus>(std::make_shared<ov::op::v1::Add>(in_a, dt_bias)),
                a_scale);
            auto beta_la = std::make_shared<ov::op::v0::Sigmoid>(in_b);

            auto gdn_state = add_param(
                "gated_delta_state_table." + std::to_string(layer),
                ov::element::dynamic,
                ov::PartialShape{ov::Dimension::dynamic(),
                                 static_cast<int64_t>(config.la_heads),
                                 static_cast<int64_t>(config.la_v_dim),
                                 static_cast<int64_t>(config.la_k_dim)});
            auto gdn = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(
                ov::OutputVector{reshape_la(qkv_split->output(0), config.la_k_dim),
                                 reshape_la(qkv_split->output(1), config.la_k_dim),
                                 reshape_la(qkv_split->output(2), config.la_v_dim),
                                 gdn_state,
                                 gate_la,
                                 beta_la,
                                 subsequence_begins,
                                 la_block_indices,
                                 la_block_begins,
                                 la_past_lens,
                                 la_cache_interval});
            auto gdn_flat = std::make_shared<ov::op::v1::Reshape>(
                gdn->output(0),
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, static_cast<int64_t>(z_dim)}),
                false);
            auto gated = std::make_shared<ov::op::v1::Multiply>(gdn_flat, std::make_shared<ov::op::v4::Swish>(in_z));
            auto out_proj = make_lin(gated, z_dim, config.hidden, -1, act_et, seed_base + 5, pfx + "out_proj");
            auto out_3d = std::make_shared<ov::op::v0::Unsqueeze>(
                out_proj,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}));
            cur = std::make_shared<ov::op::v1::Add>(cur, out_3d);
        } else {
            auto in_qkv = make_lin(la_in, config.hidden, qkv_dim, -1, act_et, seed_base + 1, pfx + "in_proj_qkv");
            auto in_a = make_lin(la_in, config.hidden, config.la_heads, -1, act_et, seed_base + 2, pfx + "in_proj_a");
            auto in_b = make_lin(la_in, config.hidden, config.la_heads, -1, act_et, seed_base + 3, pfx + "in_proj_b");
            auto in_z = make_lin(la_in, config.hidden, z_dim, -1, act_et, seed_base + 4, pfx + "in_proj_z");

            auto conv_var = std::make_shared<ov::op::util::Variable>(
                ov::op::util::VariableInfo{ov::PartialShape{1, static_cast<int64_t>(qkv_dim), 3},
                                           act_et,
                                           pfx + "conv_state"});
            auto conv_init = ov::op::v0::Constant::create(act_et, ov::Shape{1, qkv_dim, 3}, {0.0f});
            auto conv_rv = std::make_shared<ov::op::v6::ReadValue>(conv_init, conv_var);
            auto qkv_t = std::make_shared<ov::op::v1::Transpose>(
                in_qkv,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1}));
            auto conv_in = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{conv_rv, qkv_t}, 2);
            auto conv_next = std::make_shared<ov::op::v8::Slice>(
                conv_in,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-3}),
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{std::numeric_limits<int64_t>::max()}),
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}),
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2}));
            sinks.push_back(std::make_shared<ov::op::v6::Assign>(conv_next, conv_var));
            auto conv_w = ov::op::v0::Constant::create(act_et, ov::Shape{qkv_dim, 1, 1, 4}, {0.02f});
            auto gconv = std::make_shared<ov::op::v1::GroupConvolution>(
                conv_in, conv_w, ov::Strides{1}, ov::CoordinateDiff{0}, ov::CoordinateDiff{0}, ov::Strides{1});
            auto conv_act = std::make_shared<ov::op::v1::Transpose>(
                std::make_shared<ov::op::v4::Swish>(gconv),
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1}));

            auto qkv_split = std::make_shared<ov::op::v1::VariadicSplit>(
                conv_act,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
                ov::op::v0::Constant::create(
                    ov::element::i64,
                    ov::Shape{3},
                    std::vector<int64_t>{static_cast<int64_t>(config.la_heads * config.la_k_dim),
                                         static_cast<int64_t>(config.la_heads * config.la_k_dim),
                                         static_cast<int64_t>(config.la_heads * config.la_v_dim)}));
            auto to_4d = [&](const ov::Output<ov::Node>& t, size_t d) {
                return std::make_shared<ov::op::v1::Reshape>(
                    t,
                    ov::op::v0::Constant::create(
                        ov::element::i64,
                        ov::Shape{4},
                        std::vector<int64_t>{1, -1, static_cast<int64_t>(config.la_heads), static_cast<int64_t>(d)}),
                    false);
            };
            auto gdn_var = std::make_shared<ov::op::util::Variable>(
                ov::op::util::VariableInfo{ov::PartialShape{1,
                                                            static_cast<int64_t>(config.la_heads),
                                                            static_cast<int64_t>(config.la_k_dim),
                                                            static_cast<int64_t>(config.la_v_dim)},
                                           act_et,
                                           pfx + "gdn_state"});
            auto gdn_init = ov::op::v0::Constant::create(act_et, ov::Shape{1, config.la_heads, config.la_k_dim, config.la_v_dim}, {0.0f});
            auto gdn_rv = std::make_shared<ov::op::v6::ReadValue>(gdn_init, gdn_var);
            auto dt_bias = ov::op::v0::Constant::create(act_et, ov::Shape{config.la_heads}, std::vector<float>(config.la_heads, 0.1f));
            auto a_scale = ov::op::v0::Constant::create(act_et, ov::Shape{config.la_heads}, std::vector<float>(config.la_heads, -0.5f));
            auto gate_la = std::make_shared<ov::op::v1::Multiply>(
                std::make_shared<ov::op::v4::SoftPlus>(std::make_shared<ov::op::v1::Add>(in_a, dt_bias)),
                a_scale);
            auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(
                ov::OutputVector{to_4d(qkv_split->output(0), config.la_k_dim),
                                 to_4d(qkv_split->output(1), config.la_k_dim),
                                 to_4d(qkv_split->output(2), config.la_v_dim),
                                 gdn_rv,
                                 gate_la,
                                 std::make_shared<ov::op::v0::Sigmoid>(in_b)});
            sinks.push_back(std::make_shared<ov::op::v6::Assign>(gdn->output(1), gdn_var));
            auto gdn_flat = std::make_shared<ov::op::v1::Reshape>(
                gdn->output(0),
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{1, -1, static_cast<int64_t>(z_dim)}),
                false);
            auto gated = std::make_shared<ov::op::v1::Multiply>(gdn_flat, std::make_shared<ov::op::v4::Swish>(in_z));
            auto out_proj = make_lin(gated, z_dim, config.hidden, -1, act_et, seed_base + 5, pfx + "out_proj");
            cur = std::make_shared<ov::op::v1::Add>(cur, out_proj);
        }

        cur = append_moe_layer(cur, layer);
    }

    // 2. Gated Output Attention full-attention layer + tiled 3-GEMM MoE layer.
    const size_t full_layer = config.num_linear_layers;
    const std::string attn_pfx = "layer" + std::to_string(full_layer) + "_attn_";
    auto attn_in = apply_head_rms_norm(cur, config.hidden);
    auto q_proj = make_lin(attn_in, config.hidden, 2 * q_features, config.group_size, config.weights_precision, 2001, attn_pfx + "q_proj");
    auto k_proj = make_lin(attn_in, config.hidden, kv_features, config.group_size, config.weights_precision, 2002, attn_pfx + "k_proj");
    auto v_proj = make_lin(attn_in, config.hidden, kv_features, config.group_size, config.weights_precision, 2003, attn_pfx + "v_proj");

    auto qg = reshape_to_heads(q_proj, config.num_heads, 2 * config.head_dim, /*infer_heads=*/false);
    auto [q_part, gate_part] = split_query_and_gate(qg, config.head_dim, GateSplit::VARIADIC_DYNAMIC);
    ov::Output<ov::Node> q_reshaped = reshape_to_heads(q_part, config.num_heads, config.head_dim, /*infer_heads=*/false);
    ov::Output<ov::Node> k_reshaped = reshape_to_heads(k_proj, config.num_kv_heads, config.head_dim, /*infer_heads=*/false);
    auto v_reshaped = reshape_to_heads(v_proj, config.num_kv_heads, config.head_dim, /*infer_heads=*/false);
    q_reshaped = apply_head_rms_norm(q_reshaped, config.head_dim);
    k_reshaped = apply_head_rms_norm(k_reshaped, config.head_dim);

    auto q_heads = transpose_heads(q_reshaped);
    auto k_heads = transpose_heads(k_reshaped);
    auto v_heads = transpose_heads(v_reshaped);

    std::shared_ptr<ov::Node> attn_flat;
    if (config.paged) {
        auto flatten_pa = [](const ov::Output<ov::Node>& heads) {
            auto shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{0, -1});
            return std::make_shared<ov::op::v1::Reshape>(transpose_heads(heads), shape, /*special_zero=*/true);
        };
        auto scalar_i32 = [](int32_t value) {
            return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, std::vector<int32_t>{value});
        };
        auto empty_i32 = []() {
            return ov::op::v0::Constant::create(ov::element::i32, ov::Shape{0}, std::vector<int32_t>{});
        };
        auto empty_f32 = []() {
            return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, std::vector<float>{});
        };
        ov::OutputVector arguments{
            flatten_pa(q_heads),
            flatten_pa(k_heads),
            flatten_pa(v_heads),
            key_cache,
            value_cache,
            past_lens,
            subsequence_begins,
            block_indices,
            block_indices_begins,
            ov::op::v0::Constant::create(ov::element::f32,
                                         ov::Shape{},
                                         std::vector<float>{1.0f / std::sqrt(static_cast<float>(config.head_dim))}),
            scalar_i32(0),
            empty_f32(),
            max_context_len,
            empty_i32(),
            empty_i32(),
            empty_i32(),
            empty_f32(),
            empty_f32(),
            scalar_i32(0),
            scalar_i32(0),
            empty_f32(),
            scalar_i32(0),
            empty_i32(),
            empty_i32(),
            empty_i32(),
            empty_i32(),
            ov::op::v0::Constant::create(ov::element::u8, ov::Shape{0}, std::vector<uint8_t>{}),
            empty_i32(),
        };
        auto pa = std::make_shared<ov::op::PagedAttentionExtension>(arguments);
        pa->get_rt_info()["num_k_heads"] = static_cast<size_t>(config.num_kv_heads);
        pa->get_rt_info()["num_v_heads"] = static_cast<size_t>(config.num_kv_heads);
        pa->get_rt_info()["k_head_size"] = static_cast<size_t>(config.head_dim);
        pa->get_rt_info()["v_head_size"] = static_cast<size_t>(config.head_dim);

        auto key_shape = std::make_shared<ov::op::v3::ShapeOf>(k_heads, ov::element::i64);
        auto head_dim_v = std::make_shared<ov::op::v0::Unsqueeze>(
            std::make_shared<ov::op::v8::Gather>(
                key_shape,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{-1}),
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0})),
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, std::vector<int64_t>{0}));
        auto restored = std::make_shared<ov::op::v1::Reshape>(
            pa->output(0),
            std::make_shared<ov::op::v0::Concat>(
                ov::OutputVector{ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0}),
                                 ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{1}),
                                 ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1}),
                                 head_dim_v},
                0),
            /*special_zero=*/true);
        auto merged = ov::op::v0::Constant::create(
            ov::element::i64,
            ov::Shape{3},
            std::vector<int64_t>{0, 1, static_cast<int64_t>(q_features)});
        attn_flat = std::make_shared<ov::op::v1::Reshape>(transpose_heads(restored), merged, /*special_zero=*/true);
    } else {
        auto add_kv_cache = [&](const ov::Output<ov::Node>& kv, const std::string& id) {
            auto var = std::make_shared<ov::op::util::Variable>(
                ov::op::util::VariableInfo{ov::PartialShape{1,
                                                            static_cast<int64_t>(config.num_kv_heads),
                                                            ov::Dimension::dynamic(),
                                                            static_cast<int64_t>(config.head_dim)},
                                           act_et,
                                           id});
            auto zero = ov::op::v0::Constant::create(act_et, ov::Shape{}, {0.0f});
            auto init_shape = ov::op::v0::Constant::create(
                ov::element::i64,
                ov::Shape{4},
                std::vector<int64_t>{1, static_cast<int64_t>(config.num_kv_heads), 0, static_cast<int64_t>(config.head_dim)});
            auto init = std::make_shared<ov::op::v3::Broadcast>(zero, init_shape);
            auto read = std::make_shared<ov::op::v6::ReadValue>(init, var);
            auto cat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{read, kv}, 2);
            sinks.push_back(std::make_shared<ov::op::v6::Assign>(cat, var));
            return cat;
        };
        auto k_cached = add_kv_cache(k_heads, "kv_k_0");
        auto v_cached = add_kv_cache(v_heads, "kv_v_0");

        auto expand_gqa = [&](const ov::Output<ov::Node>& kv) {
            const size_t group = config.num_heads / config.num_kv_heads;
            auto unsq = std::make_shared<ov::op::v0::Unsqueeze>(
                kv,
                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{2}));
            auto ones = ov::op::v0::Constant::create(act_et, ov::Shape{1, 1, group, 1, 1}, std::vector<float>(group, 1.0f));
            auto mul = std::make_shared<ov::op::v1::Multiply>(unsq, ones);
            auto target = ov::op::v0::Constant::create(
                ov::element::i64,
                ov::Shape{4},
                std::vector<int64_t>{0, static_cast<int64_t>(config.num_heads), -1, static_cast<int64_t>(config.head_dim)});
            return std::make_shared<ov::op::v1::Reshape>(mul, target, /*special_zero=*/true);
        };
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(
            q_heads, expand_gqa(k_cached), expand_gqa(v_cached), true);
        auto merged = ov::op::v0::Constant::create(
            ov::element::i64,
            ov::Shape{3},
            std::vector<int64_t>{0, 0, static_cast<int64_t>(q_features)});
        attn_flat = std::make_shared<ov::op::v1::Reshape>(transpose_heads(sdpa), merged, /*special_zero=*/true);
    }

    auto gate_shape = ov::op::v0::Constant::create(
        ov::element::i64,
        ov::Shape{3},
        std::vector<int64_t>{0, config.paged ? 1 : 0, static_cast<int64_t>(q_features)});
    auto gate_flat = std::make_shared<ov::op::v1::Reshape>(gate_part, gate_shape, /*special_zero=*/true);
    gate_flat->set_friendly_name(attn_pfx + "gate_reshape");
    auto gated_attn = std::make_shared<ov::op::v1::Multiply>(attn_flat, std::make_shared<ov::op::v0::Sigmoid>(gate_flat));
    auto o_proj = make_lin(gated_attn, q_features, config.hidden, config.group_size, config.weights_precision, 2004, attn_pfx + "o_proj");
    cur = std::make_shared<ov::op::v1::Add>(cur, o_proj);

    cur = append_moe_layer(cur, full_layer);

    // 3. Vocabulary projection (`lm_head`), with optional GenAI Gather before MatMul.
    ov::Output<ov::Node> lm_in = apply_head_rms_norm(cur, config.hidden);
    if (config.paged && config.gather_before_lm_head) {
        auto sampled_indices = add_param("sampled_tokens_indices", ov::element::i64, ov::PartialShape{ov::Dimension::dynamic()});
        auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{0});
        auto gather = std::make_shared<ov::op::v8::Gather>(lm_in, sampled_indices, axis);
        gather->set_friendly_name("sampled_tokens_gather");
        lm_in = gather;
    }
    auto lm_head = make_lin(lm_in, config.hidden, config.vocab_size, config.group_size, config.weights_precision, 3001, "lm_head");
    lm_head->output(0).set_names({"logits"});

    return std::make_shared<ov::Model>(
        ov::OutputVector{lm_head},
        sinks,
        params,
        config.paged ? "TPTestQwen35HybridPaged" : "TPTestQwen35HybridStateful");
}

}  // namespace ov::mp::tp::tests
