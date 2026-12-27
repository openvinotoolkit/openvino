// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// DeepSeek-V4.1 (llama.cpp "deepseek41"): four manifold hyper-connection (mHC) streams with
// Sinkhorn-normalized mixing, one shared K=V head with RoPE on its tail channels, a sliding raw
// window plus compressed rows (pairs pooled for ratio 2, single tokens for ratio 1) that layers
// share by source, a lightning indexer that keeps the top-k compressed rows of every query with an
// optional two-level candidate-block selection, Engram n-gram rows and sqrt-softplus MoE with
// clamped SwiGLU experts. The compressor, the indexer and the attention are the internal DSV4Compressor,
// DSV4Indexer and DSV4Attention, which own the raw and carry states and have paged forms.

#include "deepseek41_builder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>

#include "openvino/core/except.hpp"

namespace ov::frontend::gguf {
namespace {

using ov::element::f16;
using ov::element::f32;
using ov::element::i32;
using ov::element::i64;

constexpr float inf = std::numeric_limits<float>::infinity();

class DeepSeek41Builder : public ModelBuilder {
public:
    explicit DeepSeek41Builder(const BuildContext& context) : g(context) {}

    std::shared_ptr<GgufGraph> build() override {
        read_config();
        weights = std::make_unique<GgufTensors>(g.tensors());
        validate_tensors();

        RopeConfig contract = rope_config(false);
        contract.per_op = true;
        g.configure_rope(contract);
        g.set_sliding_window(window);
        auto model_contract = g.model_contract();
        model_contract.batchable_recurrent = false;
        g.configure_model_contract(model_contract);

        positions = g.build_inp_pos();
        const auto embeddings = g.build_inp_embd(weights->require("token_embd.weight"));
        const auto out_ids = g.build_inp_out_ids();
        std::vector<GgufValue> engram_rows;
        if (!engram.layers.empty())
            engram_rows = build_engram_rows();

        auto stream = reshape(embeddings, {0, -1, 1, n_embd});
        auto streams = stream;
        for (int64_t s = 1; s < hc; ++s)
            streams = concat(streams, stream, 1);

        comp_rows.assign(layers, {});
        topk_rows.assign(layers, {});
        GgufValue pre_prev;
        for (int il = 0; il < layers; ++il) {
            const auto p = "blk." + std::to_string(il) + ".";
            const auto engram_slot = std::find(engram.layers.begin(), engram.layers.end(), il);
            if (engram_slot != engram.layers.end())
                streams = build_engram(p, streams, engram_rows[engram_slot - engram.layers.begin()]);

            auto residual = streams;
            const auto attn_mix = mixes(streams, p + "hc_attn_");
            // The first layer collapses with the identity pre-mix: stream 0.
            auto cur = pre_prev ? collapse(streams, pre_prev) : reshape(slice(streams, 2, 0, 1), {0, 1, -1, n_embd});
            cur = g.build_norm(cur, weights->require(p + "attn_norm.weight"), eps);
            cur = attention(il, p, cur);
            streams = g.node("GGML_OP_DSV4_HC_POST", {cur, residual, attn_mix.post, attn_mix.comb});

            residual = streams;
            const auto ffn_mix = mixes(streams, p + "hc_ffn_");
            // Single-pass mHC: each sublayer collapses with the pre-mix of the previous one.
            pre_prev = ffn_mix.pre;
            cur = collapse(streams, attn_mix.pre);
            cur = g.build_norm(cur, weights->require(p + "ffn_norm.weight"), eps);
            cur = feed_forward(il, p, cur);
            streams = g.node("GGML_OP_DSV4_HC_POST", {cur, residual, ffn_mix.post, ffn_mix.comb});
        }

        auto rows = g.node("GGML_OP_GET_ROWS", {reshape(streams, {0, 1, -1, hc * n_embd}), out_ids});
        auto weights_out = g.node("GGML_OP_GET_ROWS", {pre_prev, out_ids});
        auto cur = collapse(reshape(rows, {0, -1, hc, n_embd}), weights_out);
        cur = g.build_norm(cur, weights->require("output_norm.weight"), eps);
        g.set_primary_output(g.node("GGML_OP_MUL_MAT", {weights->require("output.weight"), cur}));
        return g.finish();
    }

private:
    struct Mixes {
        GgufValue pre, post, comb;
    };

    struct EngramConfig {
        std::vector<int64_t> layers;
        int64_t ngram = 0, per_ngram = 0, head_dim = 0, pad = 0, columns = 0;
        std::vector<int64_t> multipliers, offsets, vocab_sizes, token_map;
    };

    int64_t require_int(const std::string& key, int64_t minimum = 1) const {
        const auto value = g.metadata().get_int(a + key);
        OPENVINO_ASSERT(value && *value >= minimum, "[GGUF] deepseek41 requires ", a + key, " >= ", minimum);
        return *value;
    }

    float require_float(const std::string& key) const {
        const auto value = g.metadata().get_float(a + key);
        OPENVINO_ASSERT(value && std::isfinite(*value), "[GGUF] deepseek41 requires ", a + key);
        return static_cast<float>(*value);
    }

    void read_config() {
        const auto& m = g.metadata();
        a = g.arch() + ".";
        layers = static_cast<int>(require_int("block_count"));
        n_embd = require_int("embedding_length");
        heads = require_int("attention.head_count");
        OPENVINO_ASSERT(m.get_int(a + "attention.head_count_kv").value_or(1) == 1,
                        "[GGUF] deepseek41 uses a single KV head");
        head = require_int("attention.key_length");
        OPENVINO_ASSERT(m.get_int(a + "attention.value_length").value_or(head) == head,
                        "[GGUF] deepseek41 requires equal key and value lengths");
        rot = require_int("rope.dimension_count");
        q_rank = require_int("attention.q_lora_rank");
        window = require_int("attention.sliding_window");
        groups = require_int("attention.output_group_count");
        o_rank = require_int("attention.output_lora_rank");
        index_heads = require_int("attention.indexer.head_count");
        index_dim = require_int("attention.indexer.key_length");
        index_top_k = require_int("attention.indexer.top_k");
        hc = require_int("hyper_connection.count", 2);
        sinkhorn = require_int("hyper_connection.sinkhorn_iterations");
        hc_eps = require_float("hyper_connection.epsilon");
        eps = require_float("attention.layer_norm_rms_epsilon");
        experts = require_int("expert_count");
        used = require_int("expert_used_count");
        shared = require_int("expert_shared_count");
        expert_scale = require_float("expert_weights_scale");
        const auto norm = m.get_bool(a + "expert_weights_norm");
        OPENVINO_ASSERT(norm, "[GGUF] deepseek41 requires ", a, "expert_weights_norm");
        expert_norm = *norm;
        OPENVINO_ASSERT(rot % 2 == 0 && rot <= head && rot <= index_dim && heads % groups == 0 && used <= experts,
                        "[GGUF] invalid deepseek41 attention or expert dimensions");
        OPENVINO_ASSERT(require_int("expert_gating_func") == 4,
                        "[GGUF] deepseek41 requires sqrt-softplus expert gating (expert_gating_func 4)");
        OPENVINO_ASSERT(m.get_int(a + "hash_layer_count").value_or(0) == 0,
                        "[GGUF] deepseek41 hash-routed layers are not supported");
        OPENVINO_ASSERT(m.get_int(a + "nextn_predict_layers").value_or(0) == 0,
                        "[GGUF] deepseek41 NextN layers are not supported");
        freq_base = static_cast<float>(m.get_float(a + "rope.freq_base").value_or(10000.0));
        compress_freq_base = require_float("attention.compress_rope_freq_base");
        if (m.get_str(a + "rope.scaling.type").value_or("none") == "yarn") {
            const auto factor = require_float("rope.scaling.factor");
            OPENVINO_ASSERT(factor > 0.f, "[GGUF] deepseek41 YaRN factor must be positive");
            freq_scale = 1.f / factor;
            ext_factor = 1.f;
            n_ctx_orig = static_cast<int>(require_int("rope.scaling.original_context_length"));
            beta_fast = static_cast<float>(m.get_float(a + "rope.scaling.yarn_beta_fast").value_or(32.0));
            beta_slow = static_cast<float>(m.get_float(a + "rope.scaling.yarn_beta_slow").value_or(1.0));
        }

        const auto per_layer = [&](const std::string& key) {
            auto values = m.get_float_array(a + key);
            if (values.size() <= 1)
                values.assign(layers, values.empty() ? m.get_float(a + key).value_or(0.0) : values[0]);
            OPENVINO_ASSERT(values.size() >= static_cast<size_t>(layers), "[GGUF] ", a + key, " is too short");
            return values;
        };
        clamp_experts = per_layer("swiglu_clamp_exp");
        clamp_shared = m.has(a + "swiglu_clamp_shexp") ? per_layer("swiglu_clamp_shexp") : clamp_experts;

        ratios = m.get_int_array(a + "attention.compress_ratios");
        OPENVINO_ASSERT(ratios.size() >= static_cast<size_t>(layers),
                        "[GGUF] deepseek41 compress_ratios is shorter than block_count");
        ratios.resize(layers);
        // Each compressed layer reads the cache and the top-k of the latest source layer at or before it.
        const auto sources = [&](const std::string& key) {
            const auto values = m.get_int_array(a + key);
            OPENVINO_ASSERT(std::all_of(values.begin(),
                                        values.end(),
                                        [&](int64_t layer) {
                                            return layer >= 0 && layer < layers;
                                        }),
                            "[GGUF] deepseek41 ",
                            key,
                            " is out of range");
            return values;
        };
        const auto kv_sources = sources("attention.kv_source_layers");
        const auto index_sources = sources("attention.indexer.source_layers");
        kv_source.assign(layers, -1);
        topk_source.assign(layers, -1);
        int last_kv = -1, last_index = -1;
        for (int il = 0; il < layers; ++il) {
            const auto ratio = ratios[il];
            const bool is_kv = std::count(kv_sources.begin(), kv_sources.end(), il) > 0;
            const bool is_index = std::count(index_sources.begin(), index_sources.end(), il) > 0;
            OPENVINO_ASSERT(ratio >= 0 && ratio <= 2 && (!(is_kv || is_index) || ratio != 0),
                            "[GGUF] deepseek41 layer ",
                            il,
                            " has an invalid compress ratio for its role");
            last_kv = is_kv ? il : last_kv;
            last_index = is_index ? il : last_index;
            if (ratio == 0)
                continue;
            OPENVINO_ASSERT(
                last_kv >= 0 && last_index >= last_kv && ratios[last_kv] == ratio && ratios[last_index] == ratio,
                "[GGUF] deepseek41 layer ",
                il,
                " has no matching kv/index source");
            kv_source[il] = last_kv;
            topk_source[il] = last_index;
        }
        candidate = static_cast<int>(m.get_int(a + "attention.indexer.candidate_source_layer").value_or(-1));
        if (candidate >= 0) {
            candidate_blocks = require_int("attention.indexer.candidate_top_k_blocks");
            candidate_block = require_int("attention.indexer.candidate_block_size");
            OPENVINO_ASSERT(candidate < layers && topk_source[candidate] == candidate,
                            "[GGUF] deepseek41 candidate source must be an index source");
            for (int il = candidate + 1; il < layers; ++il)
                OPENVINO_ASSERT(topk_source[il] != il || ratios[il] == ratios[candidate],
                                "[GGUF] deepseek41 candidate consumers must share the source's compress ratio");
        }
        read_engram();
    }

    void read_engram() {
        const auto& m = g.metadata();
        engram.layers = m.get_int_array(a + "ple.layers");
        if (engram.layers.empty())
            return;
        engram.ngram = require_int("ple.ngram_size", 2);
        engram.per_ngram = require_int("ple.heads_per_ngram");
        engram.head_dim = require_int("embedding_length_per_layer_input");
        engram.pad = require_int("engram.pad_token_id", 0);
        engram.multipliers = m.get_int_array(a + "ple.layer_multipliers");
        engram.offsets = m.get_int_array(a + "ple.head_offsets");
        engram.vocab_sizes = m.get_int_array(a + "ple.head_vocab_sizes");
        engram.token_map = m.get_int_array(a + "engram.token_map");
        engram.columns = (engram.ngram - 1) * engram.per_ngram;
        const auto modules = engram.layers.size();
        OPENVINO_ASSERT(engram.multipliers.size() == modules * engram.ngram &&
                            engram.offsets.size() == modules * engram.columns &&
                            engram.vocab_sizes.size() == modules * engram.columns &&
                            engram.pad < static_cast<int64_t>(engram.token_map.size()),
                        "[GGUF] deepseek41 engram metadata is inconsistent");
        for (size_t e = 0; e < modules; ++e)
            OPENVINO_ASSERT(engram.layers[e] >= 0 && engram.layers[e] < layers &&
                                (e == 0 || engram.layers[e] > engram.layers[e - 1]),
                            "[GGUF] deepseek41 engram layers are out of range or out of order");
        for (size_t c = 0; c < engram.vocab_sizes.size(); ++c)
            OPENVINO_ASSERT(engram.vocab_sizes[c] >= 2 && engram.offsets[c] >= 0 &&
                                engram.offsets[c] + engram.vocab_sizes[c] <= std::numeric_limits<int32_t>::max(),
                            "[GGUF] deepseek41 engram bucket range is out of range");
        OPENVINO_ASSERT(std::all_of(engram.token_map.begin(),
                                    engram.token_map.end(),
                                    [](int64_t id) {
                                        return id >= 0 && id < std::numeric_limits<int32_t>::max();
                                    }),
                        "[GGUF] deepseek41 engram token map entries must be non-negative int32 values");
    }

    void validate_tensors() {
        const auto require_shape = [&](const std::string& name, const ov::PartialShape& shape) {
            const auto value = weights->require(name);
            OPENVINO_ASSERT(value.shape().compatible(shape), "[GGUF] unexpected shape of ", name, ": ", value.shape());
        };
        for (int il = 0; il < layers; ++il) {
            const auto p = "blk." + std::to_string(il) + ".";
            require_shape(p + "attn_q_b.weight", {heads * head, q_rank});
            require_shape(p + "attn_kv.weight", {head, n_embd});
            require_shape(p + "attn_output_b.weight", {n_embd, groups * o_rank});
            require_shape(p + "hc_attn_fn.weight", {(2 + hc) * hc, hc * n_embd});
            require_shape(p + "hc_ffn_fn.weight", {(2 + hc) * hc, hc * n_embd});
        }
    }

    RopeConfig rope_config(bool compressed) const {
        RopeConfig config;
        config.n_dims = static_cast<int>(rot);
        config.freq_base = compressed ? compress_freq_base : freq_base;
        config.freq_scale = compressed ? freq_scale : 1.f;
        config.ext_factor = compressed ? ext_factor : 0.f;
        // The YaRN magnitude correction is cancelled, so rotations keep unit norm.
        config.attn_factor = config.ext_factor == 0.f ? 1.f : 1.f / (1.f + 0.1f * std::log(1.f / config.freq_scale));
        config.beta_fast = compressed ? beta_fast : 0.f;
        config.beta_slow = compressed ? beta_slow : 0.f;
        config.n_ctx_orig = compressed ? n_ctx_orig : 0;
        config.per_op = true;
        return config;
    }

    // Graph helpers. Shapes are OpenVINO order; CONCAT takes a GGML axis.
    GgufValue reshape(const GgufValue& value, std::vector<int64_t> target, bool special_zero = true) {
        return g.node("GGML_OP_RESHAPE", {value}, 6, {{"reshape_target", target}, {"special_zero", special_zero}});
    }
    GgufValue slice(const GgufValue& value, int64_t axis, int64_t start, int64_t length) {
        return g.node("GGML_OP_VIEW", {value}, 3, {{"view_slice", std::vector<int64_t>{axis, start, length}}});
    }
    GgufValue concat(const GgufValue& a, const GgufValue& b, int ggml_axis) {
        return g.node("GGML_OP_CONCAT", {a, b}, 0, {{"concat_axis", ggml_axis}});
    }
    GgufValue scale(const GgufValue& value, float factor, float bias = 0.f) {
        return g.node("GGML_OP_SCALE", {value}, 0, {{"scale", factor}, {"bias", bias}});
    }
    GgufValue unary(const std::string& type, const GgufValue& value) {
        return g.node("GGML_UNARY_OP_" + type, {value});
    }
    GgufValue mul(const GgufValue& a, const GgufValue& b) {
        return g.node("GGML_OP_MUL", {a, b});
    }
    GgufValue add(const GgufValue& a, const GgufValue& b) {
        return g.node("GGML_OP_ADD", {a, b});
    }
    GgufValue mm(const std::string& weight, const GgufValue& x) {
        return g.node("GGML_OP_MUL_MAT", {weights->require(weight), x});
    }
    GgufValue permute(const GgufValue& value, std::vector<int64_t> order) {
        return g.node("GGML_OP_PERMUTE", {value}, 1, {{"perm", order}});
    }
    GgufValue cast(const GgufValue& value, ov::element::Type type) {
        return g.node("GGML_OP_CPY", {value}, 0, {{"dst_type", type}});
    }
    GgufValue sum_rows(const GgufValue& value, int64_t axis, bool keep_dims = true) {
        return g.node("GGML_OP_SUM_ROWS", {value}, 0, {{"axes", std::vector<int64_t>{axis}}, {"keep_dims", keep_dims}});
    }
    // ROPE of the `rot` channels after `offset` on [1, T, heads, width]; negative positions invert it.
    GgufValue rope(const GgufValue& value, const GgufValue& pos, int64_t offset, bool compressed) {
        return g.node("GGML_OP_ROPE",
                      {value, pos},
                      0,
                      {{"rope_config", rope_config(compressed)}, {"rope_offset", offset}});
    }
    // Per-token mixes [1, 1, T, hc] (pre, post) and [1, T, hc_src, hc_dst] (comb) of the flattened
    // RMS-normalized streams.
    Mixes mixes(const GgufValue& streams, const std::string& prefix) {
        const auto flat = g.build_norm(reshape(streams, {0, 1, -1, hc * n_embd}), {}, eps);
        const auto mix = mm(prefix + "fn.weight", flat);
        const auto scales = weights->require(prefix + "scale.weight");
        const auto base = weights->require(prefix + "base.weight");
        const auto affine = [&](int64_t start, int64_t count, int64_t index) {
            return add(mul(slice(mix, 3, start, count), slice(scales, 0, index, 1)), slice(base, 0, start, count));
        };
        Mixes result;
        result.pre = scale(unary("SIGMOID", affine(0, hc, 0)), 1.f, hc_eps);
        result.post = scale(unary("SIGMOID", affine(hc, hc, 1)), 2.f);
        // Rows are destinations: softmax over them, then alternate column and row normalization.
        auto comb = g.node("GGML_OP_SOFT_MAX",
                           {reshape(affine(2 * hc, hc * hc, 2), {0, -1, hc, hc})},
                           0,
                           {{"softmax_axis", int64_t(-1)}});
        comb = scale(comb, 1.f, hc_eps);
        const auto normalize = [&](int64_t axis) {
            comb = g.node("GGML_OP_DIV", {comb, scale(sum_rows(comb, axis), 1.f, hc_eps)});
        };
        normalize(-2);
        for (int64_t i = 1; i < sinkhorn; ++i) {
            normalize(-1);
            normalize(-2);
        }
        result.comb = comb;
        return result;
    }

    GgufValue collapse(const GgufValue& streams, const GgufValue& pre) {
        return g.node("GGML_OP_DSV4_HC_PRE", {streams, pre});
    }

    // Hashed Engram rows [1, 1, T, columns * head_dim] of every Engram layer. The previous
    // ngram - 1 tokens are a state stored relative to the pad token, so a reset starts a sequence.
    std::vector<GgufValue> build_engram_rows() {
        const auto context = engram.ngram - 1;
        const auto history = g.add_input("ngram_history", i32, {1, context});
        const auto tokens = g.add_input("inp_tokens", i32, ov::PartialShape({1, 1, 1, -1}));
        ov::Tensor map(i32, {engram.token_map.size()});
        std::transform(engram.token_map.begin(), engram.token_map.end(), map.data<int32_t>(), [](int64_t id) {
            return static_cast<int32_t>(id);
        });
        const auto token_map = g.add_constant("engram.token_map", map);
        const auto table = weights->require("per_layer_token_embd.weight");
        OPENVINO_ASSERT(table.ne(0) == engram.head_dim, "[GGUF] Engram table rows do not match their head dimension");
        int64_t table_rows = 0;
        for (size_t c = 0; c < engram.offsets.size(); ++c)
            table_rows = std::max<int64_t>(table_rows, engram.offsets[c] + engram.vocab_sizes[c]);
        OPENVINO_ASSERT(static_cast<int64_t>(table.ne(1)) >= table_rows,
                        "[GGUF] Engram table has fewer rows than its hash heads address");
        const auto limit = *std::max_element(engram.token_map.begin(), engram.token_map.end()) + 1;
        std::vector<GgufValue> rows;
        for (size_t e = 0; e < engram.layers.size(); ++e) {
            const auto range = [&](const std::vector<int64_t>& values, int64_t count) {
                return std::vector<int64_t>(values.begin() + e * count, values.begin() + (e + 1) * count);
            };
            auto hashed = g.node_outputs("GGUF_OP_NGRAM_HASH",
                                         {tokens, history, token_map},
                                         2,
                                         0,
                                         {{"ngram_size", engram.ngram},
                                          {"heads_per_ngram", engram.per_ngram},
                                          {"multipliers", range(engram.multipliers, engram.ngram)},
                                          {"head_vocab_sizes", range(engram.vocab_sizes, engram.columns)},
                                          {"head_offsets", range(engram.offsets, engram.columns)},
                                          {"eos_token_id", engram.pad},
                                          {"history_offset", engram.pad},
                                          {"block_on_eos", false},
                                          {"token_limit", limit}});
            if (e == 0)
                g.add_recurrent_state(history, hashed[1]);
            rows.push_back(
                reshape(g.node("GGML_OP_GET_ROWS", {table, hashed[0]}), {0, 1, -1, engram.columns * engram.head_dim}));
        }
        return rows;
    }

    // streams += value * sigmoid(signed sqrt(<rms(stream), rms(key)> * gate / sqrt(n))) per stream.
    GgufValue build_engram(const std::string& p, const GgufValue& streams, const GgufValue& rows) {
        const auto kv = mm(p + "engram_kv.weight", rows);
        const auto key = reshape(slice(kv, 3, 0, hc * n_embd), {0, -1, hc, n_embd});
        const auto value = reshape(slice(kv, 3, hc * n_embd, n_embd), {0, -1, 1, n_embd});
        auto dot = mul(mul(g.build_norm(streams, {}, eps), g.build_norm(key, {}, eps)),
                       weights->require(p + "engram_gate.weight"));
        dot = scale(sum_rows(dot, -1), 1.f / std::sqrt(static_cast<float>(n_embd)));
        const auto magnitude =
            g.node("GGML_OP_SQRT",
                   {g.node("GGML_OP_CLAMP", {unary("ABS", dot)}, 0, {{"clamp_min", 1e-6f}, {"clamp_max", inf}})});
        // copysign: zero counts as positive.
        const auto sign = scale(unary("STEP", unary("NEG", dot)), -2.f, 1.f);
        const auto gate = unary("SIGMOID", mul(magnitude, sign));
        return add(streams, mul(value, gate));
    }

    // Compressed rows [1, rows, 1, head + index_dim] of a kv source layer: RMS-normalized pooled
    // rows and their index keys, both rotated at the first token of the row.
    void build_compressor(int il, const std::string& p, const GgufValue& cur) {
        const auto ratio = ratios[il];
        const auto kv = mm(p + "attn_compressor_kv.weight", cur);
        const auto l = "_l" + std::to_string(il);
        GgufValue pooled = kv, row_positions = positions;
        if (ratio > 1) {
            const auto carry = g.add_input("dsv4_carry" + l, f32, {1, 1, -1, 2 * head});
            auto outputs = g.node_outputs("GGUF_OP_DSV4_COMPRESS",
                                          {kv, mm(p + "attn_compressor_gate.weight", cur), positions, carry},
                                          3,
                                          0,
                                          {{"ratio", ratio}});
            g.add_recurrent_state(carry, outputs[2]);
            pooled = outputs[0];
            row_positions = outputs[1];
        }
        pooled = g.build_norm(pooled, weights->require(p + "attn_compressor_norm.weight"), eps);
        auto index_key =
            g.build_norm(mm(p + "indexer.attn_k.weight", pooled), weights->require(p + "indexer.k_norm.weight"), eps);
        index_key = rope(reshape(index_key, {0, -1, 1, index_dim}), row_positions, index_dim - rot, true);
        const auto latent = rope(reshape(pooled, {0, -1, 1, head}), row_positions, head - rot, true);
        const auto state = g.add_input("dsv4_comp" + l, f16, {1, -1, 1, head + index_dim});
        comp_rows[il] = concat(state, cast(concat(latent, index_key, 0), f16), 2);
        g.add_recurrent_state(state, comp_rows[il]);
    }

    // Top-k compressed rows of every query [1, 1, T, k] from the lightning indexer.
    GgufValue build_indexer(int il,
                            const std::string& p,
                            const GgufValue& cur,
                            const GgufValue& qr,
                            const GgufValue& rows) {
        auto queries = reshape(mm(p + "indexer.attn_q_b.weight", qr), {0, -1, index_heads, index_dim});
        queries = rope(queries, positions, index_dim - rot, true);
        const auto head_weights =
            scale(mm(p + "indexer.proj.weight", cur), 1.f / std::sqrt(static_cast<float>(index_dim * index_heads)));
        std::vector<GgufValue> inputs{queries, head_weights, rows, positions};
        std::string mode = "none";
        if (candidate == il) {
            mode = "select";
        } else if (candidate >= 0 && candidate < il && candidates) {
            mode = "restrict";
            inputs.push_back(candidates);
        }
        auto outputs = g.node_outputs("GGUF_OP_DSV4_INDEXER",
                                      inputs,
                                      mode == "select" ? 2 : 1,
                                      0,
                                      {{"key_offset", head},
                                       {"ratio", ratios[il]},
                                       {"top_k", index_top_k},
                                       {"candidate_mode", mode},
                                       {"candidate_block", candidate_block},
                                       {"candidate_top_k", candidate_blocks}});
        if (mode == "select")
            candidates = outputs[1];
        return outputs[0];
    }

    GgufValue attention(int il, const std::string& p, const GgufValue& cur) {
        const auto qr = g.build_norm(mm(p + "attn_q_a.weight", cur), weights->require(p + "attn_q_a_norm.weight"), eps);
        const auto ratio = ratios[il];
        const bool compressed = ratio != 0;
        const auto nope = head - rot;
        auto q = rope(reshape(mm(p + "attn_q_b.weight", qr), {0, -1, heads, head}), positions, nope, compressed);
        auto kv = g.build_norm(mm(p + "attn_kv.weight", cur), weights->require(p + "attn_kv_a_norm.weight"), eps);
        kv = rope(reshape(kv, {0, -1, 1, head}), positions, nope, compressed);
        const auto cache = g.add_input("cache_k_l" + std::to_string(il), f16, {1, -1, 1, head});

        GgufValue rows, selected;
        if (compressed) {
            if (kv_source[il] == il)
                build_compressor(il, p, cur);
            rows = comp_rows[kv_source[il]];
            if (topk_source[il] == il)
                topk_rows[il] = build_indexer(il, p, cur, qr, rows);
            selected = topk_rows[topk_source[il]];
        } else {
            if (!no_rows) {
                no_rows = g.add_constant("dsv4_no_rows", ov::Tensor(f16, {1, 0, 1, static_cast<size_t>(head)}));
                no_selection = g.add_constant("dsv4_no_selection", ov::Tensor(i32, {1, 1, 1, 0}));
            }
            rows = no_rows;
            selected = no_selection;
        }
        auto outputs = g.node_outputs(
            "GGUF_OP_DSV4_ATTENTION",
            {q, kv, cache, rows, selected, weights->require(p + "attn_sinks.weight"), positions},
            2,
            0,
            {{"scale", 1.f / std::sqrt(static_cast<float>(head))}, {"window", window}, {"ratio", ratio}});
        g.add_recurrent_state(cache, outputs[1]);
        auto out = outputs[0];
        // Rotating back by the negated positions removes the RoPE carried by the values.
        if (!negated_positions)
            negated_positions = unary("NEG", positions);
        out = rope(out, negated_positions, nope, compressed);
        // Grouped low-rank output: per group [T, heads / groups * head] -> o_rank, then wo_b.
        const auto group_width = heads / groups * head;
        out = permute(reshape(out, {0, -1, groups, group_width}), {0, 2, 1, 3});
        const auto wo_a =
            reshape(weights->require(p + "attn_output_a.weight"), {1, groups, o_rank, group_width}, false);
        out = g.node("GGML_OP_MUL_MAT", {wo_a, out});
        out = reshape(permute(out, {0, 2, 1, 3}), {0, 1, -1, groups * o_rank});
        return mm(p + "attn_output_b.weight", out);
    }

    // A limit at or below 1e-6 disables the clamp, as in the reference.
    GgufValue swiglu(const GgufValue& gate, const GgufValue& up, double limit) {
        if (limit <= 1e-6)
            return g.node("GGML_GLU_OP_SWIGLU", {gate, up}, 0, {{"swapped", false}});
        return g.node("GGML_GLU_OP_SWIGLU_CLAMP",
                      {gate, up},
                      0,
                      {{"swapped", false}, {"glu_limit", static_cast<float>(limit)}});
    }

    GgufValue feed_forward(int il, const std::string& p, const GgufValue& cur) {
        const auto logits =
            g.node("GGML_OP_MUL_MAT", {weights->require(p + "ffn_gate_inp.weight"), cur}, 0, {{"prec_f32", 1}});
        const auto probs = g.node("GGML_OP_SQRT", {unary("SOFTPLUS", logits)});
        const auto selection = add(probs, weights->require(p + "exp_probs_b.bias"));
        const auto selected = g.node("GGML_OP_TOP_K", {selection}, 0, {{"k", used}});
        auto expert_weights = g.node("GGML_OP_GET_ROWS", {probs, selected}, 10);
        // The reference normalizes only when it routes to more than one expert.
        if (expert_norm && used > 1)
            expert_weights = g.node("GGML_OP_DIV", {expert_weights, scale(sum_rows(expert_weights, 2), 1.f, 1e-20f)});
        if (expert_scale != 0.f && expert_scale != 1.f)
            expert_weights = scale(expert_weights, expert_scale);

        const auto ids = cast(reshape(selected, {-1, used}, false), i32);
        const auto x = reshape(cur, {1, -1, n_embd}, false);
        const auto experts_value = [&](const std::string& name) {
            auto w = weights->require(name);
            if (w.shape().size() == 4)
                w = reshape(w,
                            {w.shape()[1].get_length(), w.shape()[2].get_length(), w.shape()[3].get_length()},
                            false);
            return w;
        };
        const auto expert_mm = [&](const std::string& name, const GgufValue& value) {
            return g.node("GGML_OP_MUL_MAT_ID", {experts_value(name), value, ids}, 100);
        };
        auto act =
            swiglu(expert_mm(p + "ffn_gate_exps.weight", x), expert_mm(p + "ffn_up_exps.weight", x), clamp_experts[il]);
        const auto down = expert_mm(p + "ffn_down_exps.weight", act);
        const auto slot_weights = reshape(permute(reshape(expert_weights, {-1, used}, false), {1, 0}), {0, -1, 1});
        auto routed = sum_rows(mul(down, slot_weights), 0, false);
        // Back to the layout of the input, whose leading axis holds the tokens under PagedAttention.
        routed = g.node("GGML_OP_RESHAPE", {routed, cur});

        const auto shared_act =
            swiglu(mm(p + "ffn_gate_shexp.weight", cur), mm(p + "ffn_up_shexp.weight", cur), clamp_shared[il]);
        return add(routed, mm(p + "ffn_down_shexp.weight", shared_act));
    }

    GgufGraphContext g;
    std::unique_ptr<GgufTensors> weights;
    std::string a;
    int layers = 0, candidate = -1, n_ctx_orig = 0;
    int64_t n_embd = 0, heads = 0, head = 0, rot = 0, q_rank = 0, window = 0, groups = 0, o_rank = 0;
    int64_t index_heads = 0, index_dim = 0, index_top_k = 0, hc = 0, sinkhorn = 0;
    int64_t experts = 0, used = 0, shared = 0, candidate_blocks = 0, candidate_block = 0;
    float hc_eps = 0.f, eps = 0.f, expert_scale = 0.f, freq_base = 0.f, compress_freq_base = 0.f;
    float freq_scale = 1.f, ext_factor = 0.f, beta_fast = 0.f, beta_slow = 0.f;
    bool expert_norm = false;
    std::vector<double> clamp_experts, clamp_shared;
    std::vector<int64_t> ratios;
    std::vector<int> kv_source, topk_source;
    EngramConfig engram;
    GgufValue positions, negated_positions, candidates, no_rows, no_selection;
    std::vector<GgufValue> comp_rows, topk_rows;
};

}  // namespace

std::shared_ptr<ModelBuilder> make_deepseek41_builder(const BuildContext& context) {
    return std::make_shared<DeepSeek41Builder>(context);
}

}  // namespace ov::frontend::gguf
