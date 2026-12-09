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
    auto sq = std::make_shared<ov::op::v1::Multiply>(x, x);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
    auto mean = std::make_shared<ov::op::v1::ReduceMean>(sq, axis, /*keep_dims=*/true);
    auto eps = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, std::vector<float>{1e-6f});
    auto denom = std::make_shared<ov::op::v0::Sqrt>(std::make_shared<ov::op::v1::Add>(mean, eps));
    auto normed = std::make_shared<ov::op::v1::Divide>(x, denom);
    std::vector<float> scale_vals(head_dim);
    for (size_t i = 0; i < head_dim; ++i)
        scale_vals[i] = 0.8f + 0.4f * static_cast<float>(i % 7) / 6.0f;
    auto scale = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{head_dim}, scale_vals);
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

}  // namespace ov::mp::tp::tests
