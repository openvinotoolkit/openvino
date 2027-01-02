// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// GLM5-Next (GLM-5.3-Flash) decoder. Reference: the public GLM-5.3-Flash architecture (zai-org/GLM-5.3-Flash config):
//   embeddings repeated into hc = 4 residual streams (mHC)
//   per layer:  hc_pre -> RMSNorm -> KDA (linear) or nope MLA with k-pool DSA selection -> hc_post
//               hc_pre -> RMSNorm -> dense SwiGLU (lead layers) or sigmoid MoE + shared expert -> hc_post
//   head:       mean over streams -> RMSNorm -> lm_head
// The NextN (MTP) block is not built. Keep computations in the shared converters so that
// conversion extensions can override them, including the stream mixing and attention paths.

#include "glm5next_builder.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "builder/api/metadata_store.hpp"
#include "builder/blocks/common.hpp"
#include "builder/blocks/ffn.hpp"
#include "builder/decoder_config.hpp"
#include "builder/decoder_metadata.hpp"
#include "builder/graph_emitter.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::frontend::gguf {
namespace {

using ov::element::f32;
using ov::element::i32;
using ov::element::i64;
constexpr int64_t D = -1;

class Glm5NextBuilder : public ModelBuilder {
public:
    Glm5NextBuilder(const BuildContext& context, const DecoderParameters& parameters)
        : m_meta(context.metadata),
          m_arch(context.arch),
          m_cfg(parameters, context.weights->weights),
          m_emit(context.weights->weights, context.arch, context.weights->translators) {
        m_cfg.configure_graph(m_emit, context.metadata);
        // Stream mixing folds the batch into tokens and the indexer uses a single cache length.
        // Keep one sequence until both the recurrent states and sparse lengths are per sequence.
        m_emit.graph()->model_contract.batchable_recurrent = false;
        read_hparams();
        // every SwiGLU (routed, shared, dense lead) is clamped; llama.cpp reads one limit per layer
        auto exp = m_meta.get_float_array(m_arch + ".swiglu_clamp_exp");
        auto shexp = m_meta.get_float_array(m_arch + ".swiglu_clamp_shexp");
        if (shexp.empty())
            shexp = exp;
        std::optional<float> limit;
        for (const auto* arr : {&exp, &shexp})
            for (size_t il = 0; il < arr->size() && il < static_cast<size_t>(m_cfg.n_layer); ++il) {
                const auto v = static_cast<float>((*arr)[il]);
                OPENVINO_ASSERT(!limit || v == *limit,
                                "[GGUF] glm5next: per-layer or per-kind SwiGLU clamp limits are not supported");
                limit = v;
            }
        m_cfg.swiglu_clamp = limit && *limit > 1e-6f ? *limit : 0.0f;
    }

    std::shared_ptr<GgufGraph> build() override {
        build_inputs();
        m_emit.add_weight("token_embd.weight");
        auto embd = m_emit.add_op("GGML_OP_GET_ROWS", "embd", {"token_embd.weight", "inp_tokens"});
        m_emit.value(embd).get_node_shared_ptr()->get_rt_info()["gguf.token_embedding"] = true;

        // streams h [1, T, hc * E]
        const auto rows = blocks::reshape(m_emit, embd, {1, -1, m_cfg.n_embd}, "hc_rows");
        auto h =
            m_emit.add_op("GGML_OP_REPEAT", "hc_streams", {rows}, 0, {{"repeats", std::vector<int64_t>{1, 1, m_hc}}});

        for (int il = 0; il < m_cfg.n_layer; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            Mix mix = hc_pre(h, p, "attn");
            auto x = blocks::rms_norm(m_emit, mix.y, p + "attn_norm.weight", p + "attn_norm", m_cfg.rms_eps);
            const auto sub = m_is_mla[il] ? mla(il, x) : kda(il, x);
            h = hc_post(sub, h, mix);

            mix = hc_pre(h, p, "ffn");
            x = blocks::rms_norm(m_emit, mix.y, p + "ffn_norm.weight", p + "ffn_norm", m_cfg.rms_eps);
            const auto ffn =
                m_cfg.layer_is_moe(il) ? blocks::moe_ffn(m_emit, m_cfg, p, x) : blocks::dense_ffn(m_emit, m_cfg, p, x);
            h = hc_post(ffn, h, mix);
        }

        const auto streams = blocks::reshape(m_emit, h, {1, -1, m_hc, m_cfg.n_embd}, "hc_head_streams");
        const auto mean = m_emit.add_op("GGML_OP_MEAN",
                                        "hc_mean",
                                        {streams},
                                        0,
                                        {{"axes", std::vector<int64_t>{2}}, {"keep_dims", false}});
        auto cur = blocks::reshape(m_emit, mean, {1, 1, -1, m_cfg.n_embd}, "hc_head");
        cur = m_emit.add_op("GGML_OP_GET_ROWS", "hc_head_rows", {cur, "inp_out_ids"});
        cur = blocks::rms_norm(m_emit, cur, "output_norm.weight", "result_norm", m_cfg.rms_eps);
        m_emit.add_weight("output.weight");
        const auto logits = m_emit.add_op("GGML_OP_MUL_MAT", "result_output", {"output.weight", cur});

        auto graph = m_emit.graph();
        graph->model_output_names.insert(graph->model_output_names.begin(), logits);
        return graph;
    }

private:
    struct Mix {
        std::string y;     // [1, 1, T, E] pre-weighted sum of the streams
        std::string post;  // [1, T, hc]
        std::string comb;  // [1, T, hc(src), hc(dst)]
    };

    void read_hparams() {
        const auto key = [&](const std::string& k) {
            return m_arch + "." + k;
        };
        const auto get_int = [&](const std::string& k) {
            const auto v = m_meta.get_int(key(k));
            OPENVINO_ASSERT(v, "[GGUF] glm5next: missing ", key(k));
            return static_cast<int64_t>(*v);
        };
        const auto get_float = [&](const std::string& k, float dflt) {
            const auto v = m_meta.get_float(key(k));
            return v ? static_cast<float>(*v) : dflt;
        };
        m_hc = get_int("hyper_connection.count");
        OPENVINO_ASSERT(m_hc == 4, "[GGUF] glm5next: mHC with hc != 4 is not supported");
        m_sk_iters = get_int("hyper_connection.sinkhorn_iterations");
        OPENVINO_ASSERT(m_sk_iters > 0, "[GGUF] glm5next: expected a positive Sinkhorn iteration count");
        m_hc_eps = get_float("hyper_connection.epsilon", 1e-6f);
        // An entire Sinkhorn column can underflow to zero before the first column normalization.
        OPENVINO_ASSERT(std::isfinite(m_hc_eps) && m_hc_eps > 0.f,
                        "[GGUF] glm5next: hyper_connection.epsilon must be finite and positive");
        m_n_head = get_int("attention.head_count");
        m_kda_hd = get_int("kda.head_dim");
        m_kda_lb = get_float("kda.gate_lower_bound", -std::numeric_limits<float>::infinity());
        m_d_conv = get_int("ssm.conv_kernel");
        m_q_lora = get_int("attention.q_lora_rank");
        m_kv_lora = get_int("attention.kv_lora_rank");
        m_hd_mla = get_int("attention.key_length_mla");
        m_hd_v_mla = get_int("attention.value_length_mla");
        m_idx_h = get_int("attention.indexer.head_count");
        m_idx_d = get_int("attention.indexer.key_length");
        m_idx_topk = get_int("attention.indexer.top_k");
        m_kpool = get_int("attention.indexer.kpool");
        if (const auto t = m_meta.get_bool(key("attention.indexer.kpool_select_tail")))
            m_tail = *t;
        m_ln_eps = get_float("attention.layer_norm_epsilon", 1e-6f);
        // per-layer attention kind: head_count_kv == 0 marks a KDA layer
        const auto kv = m_meta.get_int_array(key("attention.head_count_kv"));
        m_is_mla.resize(m_cfg.n_layer);
        for (int il = 0; il < m_cfg.n_layer; ++il)
            m_is_mla[il] = static_cast<size_t>(il) < kv.size() ? kv[il] != 0 : true;
    }

    std::string weight(const std::string& name, std::vector<int64_t> shape, const std::string& result) {
        m_emit.add_weight(name);
        auto input = name;
        if (m_emit.value(name).get_element_type() != f32)
            input = m_emit.add_op("GGML_OP_CPY", result + "_f32", {name}, 0, {{"dst_type", f32}});
        return blocks::reshape(m_emit, input, std::move(shape), result);
    }

    std::string permute(const std::string& input, std::vector<int64_t> order, const std::string& name) {
        return m_emit.add_op("GGML_OP_PERMUTE", name, {input}, 1, {{"perm", std::move(order)}});
    }

    std::string mm(const std::string& w, const std::string& x, const std::string& name) {
        m_emit.add_weight(w);
        return m_emit.add_op("GGML_OP_MUL_MAT", name, {w, x});
    }

    void build_inputs() {
        m_emit.add_input("inp_tokens", i32, ps({1, 1, 1, D}));
        m_emit.add_input("inp_pos", i32, ps({1, 1, 1, D}));
        m_emit.add_input("inp_out_ids", i32, ps({1, 1, 1, D}));
        m_emit.add_input("self_kq_mask", f32, ps({1, 1, D, D}));
        m_emit.add_input("inp_kv_idx", i32, ps({1, 1, 1, D}));
        auto p = std::make_shared<ov::op::v0::Parameter>(i64, ps({1}));
        p->set_friendly_name("token_len_per_seq");
        p->output(0).set_names({"token_len_per_seq"});
        m_emit.add_extra_input_node("token_len_per_seq", p);
    }

    // ---- mHC ------------------------------------------------------------------------------------------------
    std::map<std::string, ov::Any> manifold_attributes() const {
        return {{"hidden_size", static_cast<int64_t>(m_cfg.n_embd)},
                {"streams", m_hc},
                {"eps", m_cfg.rms_eps},
                {"mix_eps", m_hc_eps},
                {"sinkhorn_iterations", m_sk_iters}};
    }

    Mix hc_pre(const std::string& h, const std::string& p, const std::string& kind) {
        const auto tag = p + "hc_" + kind;
        const auto fn = tag + "_fn.weight";
        m_emit.add_weight(fn);
        const auto scale = weight(tag + "_scale.weight", {3}, tag + "_scale");
        const auto base = weight(tag + "_base.weight", {(2 + m_hc) * m_hc}, tag + "_base");
        const auto post = tag + "_post";
        const auto comb = tag + "_comb";
        const auto mixed = m_emit.add_op("GGML_OP_DSV4_HC_PRE",
                                         tag + "_mixed",
                                         {h, fn, scale, base},
                                         106,
                                         manifold_attributes(),
                                         {post, comb});
        return {blocks::reshape(m_emit, mixed, {1, 1, -1, m_cfg.n_embd}, tag + "_pre"), post, comb};
    }

    std::string hc_post(const std::string& y, const std::string& h, const Mix& mix) {
        // Paged prefill changes the residual prefix from [1, T] to [T, 1].
        const auto update = m_emit.add_op("GGML_OP_RESHAPE",
                                          mix.y + "_update",
                                          {y, h},
                                          0,
                                          {{"reshape_target", std::vector<int64_t>{0, 0, m_cfg.n_embd}},
                                           {"shape_axes", std::vector<int64_t>{0, 1, -1}}});
        return m_emit.add_op("GGML_OP_DSV4_HC_POST",
                             mix.y + "_out",
                             {h, update, mix.post, mix.comb},
                             106,
                             manifold_attributes());
    }

    // ---- KDA (Kimi Delta Attention) ---------------------------------------------------------------------------
    std::string kda(int il, const std::string& x) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t H = m_n_head, Dh = m_kda_hd, d_inner = H * Dh, K = m_d_conv;
        auto& graph = *m_emit.graph();

        auto conv = [&](const std::string& c) {
            const auto lin = mm(p + "attn_" + c + ".weight", x, p + "kda_" + c);
            const std::string cs = "conv_state_" + c + "_l" + std::to_string(il);
            m_emit.add_input(cs, f32, ps({1, 1, d_inner, K - 1}));
            auto t = m_emit.add_op("GGML_OP_TRANSPOSE", p + "kda_" + c + "_t", {lin});
            auto window =
                m_emit.add_op("GGML_OP_CONCAT", p + "kda_" + c + "_window", {cs, t}, 0, {{"concat_axis", int{0}}});
            auto cs_out = m_emit.add_op("GGML_OP_VIEW",
                                        cs + "_out",
                                        {window},
                                        3,
                                        {{"view_slice", std::vector<int64_t>{3, -(K - 1), K - 1}}});
            graph.model_output_names.push_back(cs_out);
            graph.recurrent_states.emplace_back(cs, cs_out);
            // conv weight [d_inner, 1, K] -> [d_inner, K]
            const auto cw = weight(p + "ssm_conv1d_" + c + ".weight", {d_inner, K}, p + "ssm_conv1d_" + c + "_2d");
            auto out = m_emit.add_op("GGML_OP_SSM_CONV",
                                     p + "kda_" + c + "_conv",
                                     {window, cw},
                                     0,
                                     {{"batch_major", true}, {"fuse_silu", true}});
            return m_emit.add_op("GGML_OP_RESHAPE",
                                 p + "kda_" + c + "_heads",
                                 {out},
                                 6,
                                 {{"reshape_target", std::vector<int64_t>{0, -1, H, Dh}}, {"special_zero", true}});
        };
        const auto q = conv("q");
        const auto k = conv("k");
        const auto v = conv("v");

        // decay gate: g = lb * sigmoid(-(f_b f_a x + dt_bias) * A), per key dimension; ssm_a holds -exp(A_log)
        // f_a, g_a and beta read the same x
        blocks::grouped_projections(m_emit,
                                    {p + "ssm_f_a.weight", p + "ssm_g_a.weight", p + "ssm_beta.weight"},
                                    x,
                                    {p + "kda_f_a", p + "kda_g_a", p + "kda_beta_lin"});
        OPENVINO_ASSERT(std::isfinite(m_kda_lb), "[GGUF] glm5next: KDA without a gate lower bound is not supported");
        const auto f = mm(p + "ssm_f_b.weight", p + "kda_f_a", p + "kda_f_b");
        const auto bias = weight(p + "ssm_dt.bias", {d_inner}, p + "kda_bias");
        const auto biased = m_emit.add_op("GGML_OP_ADD", p + "kda_biased", {f, bias});
        const auto heads = blocks::reshape(m_emit, biased, {1, -1, H, Dh}, p + "kda_f_heads");
        const auto a = weight(p + "ssm_a", {1, 1, H, 1}, p + "kda_a");
        const auto decay = m_emit.add_op("GGML_OP_MUL", p + "kda_decay", {heads, a});
        const auto neg = blocks::scale(m_emit, decay, -1.f, p + "kda_negative");
        const auto sig = m_emit.add_op("GGML_UNARY_OP_SIGMOID", p + "kda_sigmoid", {neg});
        const auto gate = blocks::scale(m_emit, sig, m_kda_lb, p + "kda_gate");

        std::string beta = p + "kda_beta_lin";
        beta = m_emit.add_op("GGML_UNARY_OP_SIGMOID", p + "kda_beta_sig", {beta});
        beta = m_emit.add_op("GGML_OP_RESHAPE",
                             p + "kda_beta",
                             {beta},
                             6,
                             {{"reshape_target", std::vector<int64_t>{0, -1, H, 1}}, {"special_zero", true}});

        const std::string ss = "ssm_state_l" + std::to_string(il);
        m_emit.add_input(ss, f32, ps({1, H, Dh, Dh}));
        const auto new_state = ss + "_out";
        auto attn = m_emit.add_op("GGML_OP_GATED_DELTA_NET",
                                  p + "kda_scan",
                                  {q, k, v, gate, beta, ss},
                                  0,
                                  {{"gdn_state_slots", int64_t{1}},
                                   {"fuse_qk_l2norm", true},
                                   {"qk_l2_norm_eps", 1e-6f},
                                   {"split_outputs", true}},
                                  {new_state});
        graph.model_output_names.push_back(new_state);
        graph.recurrent_states.emplace_back(ss, new_state);

        // RMSNorm(o) * sigmoid(g_b g_a x), per head
        auto normed = blocks::rms_norm(m_emit, attn, p + "ssm_norm.weight", p + "kda_normed", m_cfg.rms_eps);
        const auto g2 = mm(p + "ssm_g_b.weight", p + "kda_g_a", p + "kda_g_b");
        // the gate takes the scan output's own [B, T, H, Dh] shape: [1, T, ...] as built, [tokens, 1, ...] after
        // SDPAToPagedAttention (a fixed {1, -1, H, Dh} would broadcast to [T, T, H, Dh] there)
        const auto g2_like = m_emit.add_op("GGML_OP_RESHAPE", p + "kda_like", {g2, normed});
        const auto output_gate = m_emit.add_op("GGML_UNARY_OP_SIGMOID", p + "kda_output_gate", {g2_like});
        const auto gated = m_emit.add_op("GGML_OP_MUL", p + "kda_product", {normed, output_gate});
        const auto merged = blocks::reshape(m_emit, gated, {1, 1, -1, d_inner}, p + "kda_gated");
        return mm(p + "attn_output.weight", merged, p + "kda_out");
    }

    // ---- nope MLA + k-pool DSA --------------------------------------------------------------------------------
    // Rows write into a per-layer cache Parameter through SET_ROWS, the KV-cache pattern MakeStateful turns into a
    // growing state. The cache has the [1, heads = 1, Tc, width] layout SparseAttention takes: MakeStateful grows it
    // along axis 2 with Concat(past, current), the form PagedSparseAttentionFusion matches.
    // rows_b1t: this call's rows as [B, 1, T, width] (B = 1 except after SDPAToPagedAttention, where B = tokens).
    std::string cache_rows_bhsd(int il, const std::string& kind, const std::string& rows_b1t, int64_t width) {
        const std::string c = "cache_" + kind + "_l" + std::to_string(il);
        m_emit.add_input(c, f32, ps({1, 1, D, width}));
        auto written = m_emit.add_op("GGML_OP_SET_ROWS", c + "_w", {rows_b1t, "inp_kv_idx", c});
        m_emit.graph()->model_output_names.push_back(written);
        return written;
    }

    // MLA + k-pool DSA: the internal DSAPrepare builds the gated pooled block keys and carries them (and the
    // incomplete block's rows) as recurrent state, SparseAttentionIndexer picks the top blocks, SparseAttention
    // attends to them plus the incomplete tail over the latent cache (k = v = latent). FuseDSAIndexer fuses the first
    // two into QSAIndexer, and CB conversion turns that into PagedQSAIndexer + PagedSparseAttention
    // (PagedDSAIndexerFusion, PagedSparseAttentionFusion).
    // (B, T) of this call, from the positions: [1, 1, 1, T] as built, [B, 1, 1, T] after adapt_to_genai, and
    // [tokens, 1, 1, 1] after SDPAToPagedAttention. The builder's activations fold B * T into one row axis; the
    // attention ops need B and T apart so that the paged fusions see tokens on the batch axis.
    std::string reshape_from_positions(const std::string& rows,
                                       std::vector<int64_t> target,
                                       std::vector<int64_t> axes,
                                       const std::string& name) {
        return m_emit.add_op("GGML_OP_RESHAPE",
                             name,
                             {rows, "inp_pos"},
                             0,
                             {{"reshape_target", std::move(target)}, {"shape_axes", std::move(axes)}});
    }

    std::string mla_public_dsa(int il,
                               const std::string& x,
                               const std::string& qr,
                               const std::string& q_abs,
                               const std::string& kv) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t H = m_n_head, Dh = m_hd_mla, Dv = m_hd_v_mla, L = m_kv_lora;
        const int64_t R = m_kpool, Di = m_idx_d, Hi = m_idx_h;
        OPENVINO_ASSERT(m_tail, "[GGUF] glm5next: DSA without the incomplete tail pool is not supported");
        auto& graph = *m_emit.graph();

        const auto projected = mm(p + "indexer.attn_q_b.weight", qr, p + "indexer_q");
        const auto iq = reshape_from_positions(projected, {0, 0, Hi, Di}, {0, 3, -1, -1}, p + "indexer_heads");
        const auto q_idx = permute(iq, {0, 2, 1, 3}, p + "index_query");
        blocks::grouped_projections(
            m_emit,
            {p + "indexer.attn_k.weight", p + "indexer_compressor_gate.weight", p + "indexer.proj.weight"},
            x,
            {p + "indexer_k_lin", p + "indexer_gate", p + "indexer_w"});
        auto ik = m_emit.add_op("GGML_OP_NORM", p + "indexer_k_ln", {p + "indexer_k_lin"}, 0, {{"eps", m_ln_eps}});
        const auto gain = weight(p + "indexer.k_norm.weight", {Di}, p + "indexer_gain");
        const auto offset = weight(p + "indexer.k_norm.bias", {Di}, p + "indexer_offset");
        const auto scaled = m_emit.add_op("GGML_OP_MUL", p + "indexer_scaled", {ik, gain});
        const auto ikn = m_emit.add_op("GGML_OP_ADD", p + "indexer_normalized", {scaled, offset});
        const auto joined =
            m_emit.add_op("GGML_OP_CONCAT", p + "indexer_joined", {ikn, p + "indexer_gate"}, 0, {{"concat_axis", 0}});
        const auto raw = reshape_from_positions(joined, {0, 0, 2 * Di}, {0, 3, -1}, p + "index_raw");
        const auto scores =
            blocks::scale(m_emit, p + "indexer_w", 1.0f / std::sqrt(static_cast<float>(Di * Hi)), p + "indexer_scores");
        const auto wts = reshape_from_positions(scores, {0, 0, Hi}, {0, 3, -1}, p + "index_weights");
        const auto lengths =
            m_emit.add_op("GGUF_OP_ATTENTION_KEY_LENGTH", p + "key_length", {"inp_pos"}, 0, {{"from_positions", true}});
        const std::string sb = "idx_blocks_l" + std::to_string(il), si = "idx_incomplete_l" + std::to_string(il);
        m_emit.add_input(sb, f32, ps({1, D, Di}));
        m_emit.add_input(si, f32, ps({1, R - 1, 2 * Di}));
        // GGUF ape is ne [Di, R], i.e. an OV [R, Di] tensor; DSAPrepare takes pool_bias [Di, R]
        const auto ape = weight(p + "indexer_compressor_ape.weight", {R, Di}, p + "pool_ape");
        const auto bias = permute(ape, {1, 0}, p + "pool_bias");
        const auto count = p + "block_count";
        const auto indices = m_emit.add_op("GGUF_OP_QSA_INDEXER",
                                           p + "block_indices",
                                           {q_idx, raw, lengths, sb, si, bias, wts},
                                           106,
                                           {{"key_block_size", R}, {"token_budget", m_idx_topk}},
                                           {count, sb + "_out", si + "_out"});
        for (const auto& st : {sb, si}) {
            graph.model_output_names.push_back(st + "_out");
            graph.recurrent_states.emplace_back(st, st + "_out");
        }
        // The sparse attention converter consumes and returns token-major activations.
        const auto heads = reshape_from_positions(q_abs, {H, 0, 0, L}, {-1, 0, 3, -1}, p + "mla_heads");
        const auto query = permute(heads, {1, 2, 0, 3}, p + "mla_query");
        const auto att = m_emit.add_op("GGUF_OP_SPARSE_ATTENTION",
                                       p + "mla_attention",
                                       {query, kv, kv, indices, count, lengths},
                                       0,
                                       {{"key_block_size", R}, {"scale", 1.0f / std::sqrt(static_cast<float>(Dh))}});
        const auto per_head = permute(att, {2, 0, 1, 3}, p + "mla_per_head");
        const auto o_lat = blocks::reshape(m_emit, per_head, {H, -1, L}, p + "mla_latent");
        const auto wv_b = weight(p + "attn_v_b.weight", {H, Dv, L}, p + "mla_wv");
        const auto o = m_emit.add_op("GGML_OP_MUL_MAT", p + "mla_values", {wv_b, o_lat});
        const auto tokens = permute(o, {1, 0, 2}, p + "mla_tokens");
        const auto merged = blocks::reshape(m_emit, tokens, {1, 1, -1, H * Dv}, p + "kqv_out");
        return mm(p + "attn_output.weight", merged, p + "attn_out");
    }

    std::string mla(int il, const std::string& x) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t H = m_n_head, Dh = m_hd_mla, L = m_kv_lora;

        auto qr = blocks::rms_norm(m_emit,
                                   mm(p + "attn_q_a.weight", x, p + "q_a"),
                                   p + "attn_q_a_norm.weight",
                                   p + "q_resid",
                                   m_cfg.rms_eps);
        const auto projection = mm(p + "attn_q_b.weight", qr, p + "q");
        const auto heads = blocks::reshape(m_emit, projection, {-1, H, Dh}, p + "q_heads");
        const auto q = permute(heads, {1, 0, 2}, p + "q_per_head");
        auto lat = blocks::rms_norm(m_emit,
                                    mm(p + "attn_kv_a_mqa.weight", x, p + "kv_a"),
                                    p + "attn_kv_a_norm.weight",
                                    p + "kv_cmpr",
                                    m_cfg.rms_eps);
        const auto rows = reshape_from_positions(lat, {0, 1, 0, L}, {0, -1, 3, -1}, p + "latent_rows");
        const auto C = cache_rows_bhsd(il, "k", rows, L);
        // Absorb wk_b: q_abs[h] = q[h] wk_b[h]^T (wk_b [H, L, Dh]).
        const auto wk_b = weight(p + "attn_k_b.weight", {H, L, Dh}, p + "mla_wk");
        const auto q_abs = m_emit.add_op("GGML_OP_MUL_MAT", p + "q_abs", {wk_b, q});
        return mla_public_dsa(il, x, qr, q_abs, C);
    }

    GgufMetadata m_meta;
    std::string m_arch;
    DecoderConfig m_cfg;
    GraphEmitter m_emit;

    int64_t m_hc = 4, m_sk_iters = 20, m_n_head = 0, m_kda_hd = 0, m_d_conv = 4;
    int64_t m_q_lora = 0, m_kv_lora = 0, m_hd_mla = 0, m_hd_v_mla = 0;
    int64_t m_idx_h = 0, m_idx_d = 0, m_idx_topk = 0, m_kpool = 4;
    float m_hc_eps = 1e-6f, m_kda_lb = -5.0f, m_ln_eps = 1e-6f;
    bool m_tail = true;
    std::vector<bool> m_is_mla;
};

DecoderParameters glm5next_parameters(const GgufMetadata& metadata) {
    return resolve_decoder_parameters(metadata, RopeMode::Normal, {});
}

}  // namespace

std::shared_ptr<ModelBuilder> make_glm5next_builder(const BuildContext& context) {
    OPENVINO_ASSERT(context.weights, "[GGUF] glm5next builder requires a weight table");
    return std::make_shared<Glm5NextBuilder>(context, glm5next_parameters(context.metadata));
}

}  // namespace ov::frontend::gguf
