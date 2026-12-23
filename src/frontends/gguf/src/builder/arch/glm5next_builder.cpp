// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// GLM5-Next (GLM-5.3-Flash) decoder. Reference: the public GLM-5.3-Flash architecture (zai-org/GLM-5.3-Flash config):
//   embeddings repeated into hc = 4 residual streams (mHC)
//   per layer:  hc_pre -> RMSNorm -> KDA (linear) or nope MLA with k-pool DSA selection -> hc_post
//               hc_pre -> RMSNorm -> dense SwiGLU (lead layers) or sigmoid MoE + shared expert -> hc_post
//   head:       mean over streams -> RMSNorm -> lm_head
// With LoadOptions::include_mtp_draft (BuildContext::component "mtp") the target also outputs its post-norm hidden
// state as last_hidden_state, and the NextN block becomes an MTP draft (GgufGraph::mtp_draft) that shares the
// target's weight leaves; see build_draft(). Weight matmuls, norms, the short convs, the delta-rule scan and the FFN
// blocks go through the shared GGML-op translators; the stream mixing, the KDA gate algebra, MLA attention and
// the DSA selection mask are emitted as OpenVINO ops directly.

#include "glm5next_builder.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>

#include "builder/api/metadata_store.hpp"
#include "builder/blocks/common.hpp"
#include "builder/blocks/ffn.hpp"
#include "builder/decoder_config.hpp"
#include "builder/decoder_metadata.hpp"
#include "builder/graph_emitter.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less_eq.hpp"
#include "openvino/op/logical_and.hpp"
#include "openvino/op/logical_or.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/one_hot.hpp"
#include "openvino/op/pad.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_mean.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/op_types.hpp"

namespace ov::frontend::gguf {
namespace {

using ov::element::f32;
using ov::element::i32;
using ov::element::i64;
using Out = ov::Output<ov::Node>;
constexpr int64_t D = -1;

Out ci64(const std::vector<int64_t>& v) {
    return ov::op::v0::Constant::create(i64, {v.size()}, v);
}
Out cf32(float v) {
    return ov::op::v0::Constant::create(f32, {}, {v});
}
Out reshape(const Out& x, const std::vector<int64_t>& shape) {
    return std::make_shared<ov::op::v1::Reshape>(x, ci64(shape), true);
}
Out transpose(const Out& x, const std::vector<int64_t>& order) {
    return std::make_shared<ov::op::v1::Transpose>(x, ci64(order));
}
Out to_f32(const Out& x) {
    return x.get_element_type() == f32 ? x : Out(std::make_shared<ov::op::v0::Convert>(x, f32));
}

class Glm5NextBuilder : public ModelBuilder {
public:
    // `target` is null for the main model; the MTP draft passes the target's emitter to reuse its weight leaves.
    Glm5NextBuilder(const BuildContext& context,
                    const DecoderParameters& parameters,
                    const GraphEmitter* target = nullptr)
        : m_context(context),
          m_parameters(parameters),
          m_meta(context.metadata),
          m_arch(context.arch),
          m_cfg(parameters, context.weights->weights),
          m_emit(context.weights->weights, context.arch, context.weights->translators),
          m_draft(target != nullptr),
          m_export_hidden(!context.component.empty()) {
        OPENVINO_ASSERT(context.component.empty() || context.component == "mtp",
                        "[GGUF] glm5next: unknown decoder component: ",
                        context.component);
        if (m_export_hidden) {
            // The draft would need the target's Hadamard metadata split by weight, as DecoderBuilder does.
            OPENVINO_ASSERT(!m_meta.get_int("prism.hadamard.version"),
                            "[GGUF] glm5next: MTP with Hadamard-rotated weights is not supported");
        }
        if (m_draft) {
            OPENVINO_ASSERT(parameters.hybrid.nextn_layers == 1,
                            "[GGUF] glm5next: MTP requires exactly one NextN block, got ",
                            parameters.hybrid.nextn_layers);
            m_emit.share_weights_from(*target);
        }
        m_cfg.configure_graph(m_emit, context.metadata);
        auto& graph = *m_emit.graph();
        // Stream mixing folds the batch into tokens and the indexer uses a single cache length.
        // Keep one sequence until both the recurrent states and sparse lengths are per sequence.
        graph.model_contract.batchable_recurrent = false;
        graph.component = context.component;
        if (m_export_hidden)
            graph.model_contract.sequence_outputs.push_back("last_hidden_state");
        if (m_draft)
            graph.model_contract.sequence_inputs = {"hidden_states"};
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
        if (m_draft)
            return build_draft();
        build_inputs();
        m_emit.add_weight("token_embd.weight");
        auto embd = m_emit.add_op("GGML_OP_GET_ROWS", "embd", {"token_embd.weight", "inp_tokens"});
        m_emit.value(embd).get_node_shared_ptr()->get_rt_info()["gguf.token_embedding"] = true;

        // streams h [1, T, hc * E]
        Out h = std::make_shared<ov::op::v0::Tile>(reshape(val(embd), {1, -1, m_cfg.n_embd}), ci64({1, 1, m_hc}));

        for (int il = 0; il < m_cfg.n_layer; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            Mix mix = hc_pre(h, p, "attn");
            auto x = blocks::rms_norm(m_emit, mix.y, p + "attn_norm.weight", p + "attn_norm", m_cfg.rms_eps);
            const auto sub = m_is_mla[il] ? mla(il, x) : kda(il, x);
            h = hc_post(val(sub), h, mix);

            mix = hc_pre(h, p, "ffn");
            x = blocks::rms_norm(m_emit, mix.y, p + "ffn_norm.weight", p + "ffn_norm", m_cfg.rms_eps);
            const auto ffn =
                m_cfg.layer_is_moe(il) ? blocks::moe_ffn(m_emit, m_cfg, p, x) : blocks::dense_ffn(m_emit, m_cfg, p, x);
            h = hc_post(val(ffn), h, mix);
        }

        auto streams = reshape(h, {1, -1, m_hc, m_cfg.n_embd});
        auto mean = std::make_shared<ov::op::v1::ReduceMean>(streams, ci64({2}), false);  // [1, T, E]
        auto cur = reg("hc_head", reshape(mean, {1, 1, -1, m_cfg.n_embd}));
        const auto logits = build_head(cur, "output_norm.weight", "output.weight");

        auto graph = m_emit.graph();
        graph->model_output_names.insert(graph->model_output_names.begin(), logits);
        if (m_export_hidden && m_parameters.hybrid.nextn_layers > 0)
            graph->mtp_draft = Glm5NextBuilder(m_context, m_parameters, &m_emit).build();
        return graph;
    }

    // NextN (MTP) draft, as llama.cpp's GLM MTP graph: each token's embedding paired with the target's post-norm
    // hidden state for that row (input "hidden_states", from the target's last_hidden_state);
    // eh_proj on [enorm(emb), hnorm(h)], then one MLA + DSA layer with its own caches and the MoE + shared expert, no
    // mHC; then shared_head_norm and the head. Outputs logits and its own post-norm hidden state.
    std::shared_ptr<GgufGraph> build_draft() {
        build_inputs();
        const int il = m_cfg.n_layer;  // the NextN block follows the trunk
        const std::string p = "blk." + std::to_string(il) + ".";
        auto hidden = m_emit.add_input("hidden_states", f32, ps({D, D, m_cfg.n_embd}));
        reg("mtp_hidden", std::make_shared<ov::op::v0::Unsqueeze>(hidden, ci64({1})));  // [B, 1, T, E]
        m_emit.add_weight("token_embd.weight");
        auto embd = m_emit.add_op("GGML_OP_GET_ROWS", "embd", {"token_embd.weight", "inp_tokens"});
        m_emit.value(embd).get_node_shared_ptr()->get_rt_info()["gguf.token_embedding"] = true;
        auto e = blocks::rms_norm(m_emit, embd, p + "nextn.enorm.weight", p + "mtp_enorm", m_cfg.rms_eps);
        auto hn = blocks::rms_norm(m_emit, "mtp_hidden", p + "nextn.hnorm.weight", p + "mtp_hnorm", m_cfg.rms_eps);
        auto cat = reg(p + "mtp_cat", std::make_shared<ov::op::v0::Concat>(ov::OutputVector{val(e), val(hn)}, -1));
        const auto cur0 = mm(p + "nextn.eh_proj.weight", cat, p + "mtp_eh_proj");
        auto x = blocks::rms_norm(m_emit, cur0, p + "attn_norm.weight", p + "attn_norm", m_cfg.rms_eps);
        // After SDPAToPagedAttention the draft's residual stream is token-major ([T, 1, 1, E]) while mla() returns
        // [1, 1, T, E]: give the attention output the residual's shape, or the Add broadcasts to [T, 1, T, E].
        const auto sub = reg(
            p + "mtp_attn_out",
            std::make_shared<ov::op::v1::Reshape>(val(mla(il, x)),
                                                  std::make_shared<ov::op::v3::ShapeOf>(val(cur0), ov::element::i64),
                                                  false));
        auto ffn_inp = m_emit.add_op("GGML_OP_ADD", p + "mtp_ffn_inp", {sub, cur0});
        x = blocks::rms_norm(m_emit, ffn_inp, p + "ffn_norm.weight", p + "ffn_norm", m_cfg.rms_eps);
        const auto ffn = blocks::moe_ffn(m_emit, m_cfg, p, x);
        auto out = m_emit.add_op("GGML_OP_ADD", p + "mtp_post_ffn", {ffn, ffn_inp});
        const auto norm = m_emit.has_weight(p + "nextn.shared_head_norm.weight") ? p + "nextn.shared_head_norm.weight"
                                                                                 : std::string("output_norm.weight");
        const auto head = m_emit.has_weight(p + "nextn.shared_head_head.weight") ? p + "nextn.shared_head_head.weight"
                                                                                 : std::string("output.weight");
        const auto logits = build_head(out, norm, head);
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

    std::string reg(const std::string& name, const Out& v) {
        OPENVINO_ASSERT(!m_emit.graph()->values->count(name), "[GGUF] glm5next: duplicate value ", name);
        (*m_emit.graph()->values)[name] = v;
        return name;
    }
    Out val(const std::string& name) {
        return m_emit.value(name);
    }
    Out weight(const std::string& name) {
        m_emit.add_weight(name);
        return to_f32(m_emit.value(name));
    }
    std::string mm(const std::string& w, const std::string& x, const std::string& name) {
        m_emit.add_weight(w);
        return m_emit.add_op("GGML_OP_MUL_MAT", name, {w, x});
    }

    // Final norm and LM head on the rows in inp_out_ids. With the MTP component the norm runs on every row first and
    // is exported as last_hidden_state (the draft's hidden_states input); RMSNorm is per row, so the selected rows
    // are unchanged.
    std::string build_head(std::string cur, const std::string& norm_weight, const std::string& head_weight) {
        if (m_export_hidden) {
            cur = blocks::rms_norm(m_emit, cur, norm_weight, "result_norm", m_cfg.rms_eps);
            (*m_emit.graph()->values)["last_hidden_state"] = m_emit.value(cur);
            m_emit.graph()->model_output_names.push_back("last_hidden_state");
            cur = m_emit.add_op("GGML_OP_GET_ROWS", "result_norm_selected", {cur, "inp_out_ids"});
        } else {
            cur = m_emit.add_op("GGML_OP_GET_ROWS", "hc_head_rows", {cur, "inp_out_ids"});
            cur = blocks::rms_norm(m_emit, cur, norm_weight, "result_norm", m_cfg.rms_eps);
        }
        m_emit.add_weight(head_weight);
        return m_emit.add_op("GGML_OP_MUL_MAT", "result_output", {head_weight, cur});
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

    Mix hc_pre(const Out& h, const std::string& p, const std::string& kind) {
        const auto tag = p + "hc_" + kind;
        const auto fn = tag + "_fn.weight";
        m_emit.add_weight(fn);
        const auto scale = reg(tag + "_scale", reshape(weight(tag + "_scale.weight"), {3}));
        const auto base = reg(tag + "_base", reshape(weight(tag + "_base.weight"), {(2 + m_hc) * m_hc}));
        const auto post = tag + "_post";
        const auto comb = tag + "_comb";
        const auto mixed = m_emit.add_op("GGML_OP_DSV4_HC_PRE",
                                         tag + "_mixed",
                                         {reg(tag + "_streams", h), fn, scale, base},
                                         106,
                                         manifold_attributes(),
                                         {post, comb});
        return {blocks::reshape(m_emit, mixed, {1, 1, -1, m_cfg.n_embd}, tag + "_pre"), post, comb};
    }

    Out hc_post(const Out& y, const Out& h, const Mix& mix) {
        // Paged prefill changes the residual prefix from [1, T] to [T, 1].
        const auto shape = std::make_shared<ov::op::v3::ShapeOf>(h, ov::element::i64);
        const auto prefix = std::make_shared<ov::op::v8::Gather>(shape, ci64({0, 1}), ci64({0}));
        const auto target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{prefix, ci64({m_cfg.n_embd})}, 0);
        const auto update = reg(mix.y + "_update", std::make_shared<ov::op::v1::Reshape>(y, target, false));
        return val(m_emit.add_op("GGML_OP_DSV4_HC_POST",
                                 mix.y + "_out",
                                 {reg(mix.y + "_residual", h), update, mix.post, mix.comb},
                                 106,
                                 manifold_attributes()));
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
            const auto cw =
                reg(p + "ssm_conv1d_" + c + "_2d", reshape(weight(p + "ssm_conv1d_" + c + ".weight"), {d_inner, K}));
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
        mm(p + "ssm_f_a.weight", x, p + "kda_f_a");
        mm(p + "ssm_g_a.weight", x, p + "kda_g_a");
        mm(p + "ssm_beta.weight", x, p + "kda_beta_lin");
        OPENVINO_ASSERT(std::isfinite(m_kda_lb), "[GGUF] glm5next: KDA without a gate lower bound is not supported");
        const auto f = mm(p + "ssm_f_b.weight", p + "kda_f_a", p + "kda_f_b");
        const auto bias = reg(p + "kda_bias", reshape(weight(p + "ssm_dt.bias"), {d_inner}));
        const auto biased = m_emit.add_op("GGML_OP_ADD", p + "kda_biased", {f, bias});
        const auto heads = blocks::reshape(m_emit, biased, {1, -1, H, Dh}, p + "kda_f_heads");
        const auto a = reg(p + "kda_a", reshape(weight(p + "ssm_a"), {1, 1, H, 1}));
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
        auto g2 = val(mm(p + "ssm_g_b.weight", p + "kda_g_a", p + "kda_g_b"));
        // the gate takes the scan output's own [B, T, H, Dh] shape: [1, T, ...] as built, [tokens, 1, ...] after
        // SDPAToPagedAttention (a fixed {1, -1, H, Dh} would broadcast to [T, T, H, Dh] there)
        auto g2_like =
            std::make_shared<ov::op::v1::Reshape>(g2,
                                                  std::make_shared<ov::op::v3::ShapeOf>(val(normed), ov::element::i64),
                                                  false);
        const auto output_gate =
            m_emit.add_op("GGML_UNARY_OP_SIGMOID", p + "kda_output_gate", {reg(p + "kda_like", g2_like)});
        const auto gated = m_emit.add_op("GGML_OP_MUL", p + "kda_product", {normed, output_gate});
        const auto merged = blocks::reshape(m_emit, gated, {1, 1, -1, d_inner}, p + "kda_gated");
        return mm(p + "attn_output.weight", merged, p + "kda_out");
    }

    // ---- nope MLA + k-pool DSA --------------------------------------------------------------------------------
    // Rows write into a per-layer cache Parameter through SET_ROWS, the KV-cache pattern MakeStateful turns into a
    // growing state. The cache has the [1, heads = 1, Tc, width] layout SparseAttention takes: MakeStateful grows it
    // along axis 2 with Concat(past, current), the form PagedSparseAttentionFusion matches.
    // rows_b1t: this call's rows as [B, 1, T, width] (B = 1 except after SDPAToPagedAttention, where B = tokens).
    Out cache_rows_bhsd(int il, const std::string& kind, const Out& rows_b1t, int64_t width) {
        const std::string c = "cache_" + kind + "_l" + std::to_string(il);
        m_emit.add_input(c, f32, ps({1, 1, D, width}));
        const auto r = reg(c + "_rows", rows_b1t);
        auto written = m_emit.add_op("GGML_OP_SET_ROWS", c + "_w", {r, "inp_kv_idx", c});
        m_emit.graph()->model_output_names.push_back(written);
        return val(written);
    }

    // MLA + k-pool DSA: the internal DSAPrepare builds the gated pooled block keys and carries them (and the
    // incomplete block's rows) as recurrent state, SparseAttentionIndexer picks the top blocks, SparseAttention
    // attends to them plus the incomplete tail over the latent cache (k = v = latent). FuseDSAIndexer fuses the first
    // two into QSAIndexer, and CB conversion turns that into PagedQSAIndexer + PagedSparseAttention
    // (PagedDSAIndexerFusion, PagedSparseAttentionFusion).
    // (B, T) of this call, from the positions: [1, 1, 1, T] as built, [B, 1, 1, T] after adapt_to_genai, and
    // [tokens, 1, 1, 1] after SDPAToPagedAttention. The builder's activations fold B * T into one row axis; the
    // attention ops need B and T apart so that the paged fusions see tokens on the batch axis.
    Out batch_tokens() {
        auto s = std::make_shared<ov::op::v3::ShapeOf>(val("inp_pos"), ov::element::i64);
        return std::make_shared<ov::op::v8::Gather>(s, ci64({0, 3}), ci64({0}));
    }
    // rows [.., B * T, w...] -> [B, T, tail...] (or [B, tail0, T, tail1...] with t_second)
    Out to_bt(const Out& rows, const std::vector<int64_t>& tail, bool t_second = false) {
        auto bt = batch_tokens();
        auto b = std::make_shared<ov::op::v8::Gather>(bt, ci64({0}), ci64({0}));
        auto t = std::make_shared<ov::op::v8::Gather>(bt, ci64({1}), ci64({0}));
        ov::OutputVector parts{b};
        if (t_second) {
            parts.push_back(ci64({tail[0]}));
            parts.push_back(t);
            for (size_t i = 1; i < tail.size(); i++)
                parts.push_back(ci64({tail[i]}));
        } else {
            parts.push_back(t);
            for (auto d : tail)
                parts.push_back(ci64({d}));
        }
        return std::make_shared<ov::op::v1::Reshape>(rows, std::make_shared<ov::op::v0::Concat>(parts, 0), false);
    }

    // [H, B*T, L] -> [H, B, T, L]
    Out to_bt_heads(const Out& x, int64_t H, int64_t L) {
        auto bt = batch_tokens();
        return std::make_shared<ov::op::v1::Reshape>(
            x,
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{ci64({H}), bt, ci64({L})}, 0),
            false);
    }

    std::string mla_public_dsa(int il, const std::string& x, const std::string& qr, const Out& q_abs, const Out& C) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t H = m_n_head, Dh = m_hd_mla, Dv = m_hd_v_mla, L = m_kv_lora;
        const int64_t R = m_kpool, Di = m_idx_d, Hi = m_idx_h;
        OPENVINO_ASSERT(m_tail, "[GGUF] glm5next: DSA without the incomplete tail pool is not supported");
        auto& graph = *m_emit.graph();

        auto iq = to_bt(val(mm(p + "indexer.attn_q_b.weight", qr, p + "indexer_q")), {Hi, Di});  // [B, T, Hi, Di]
        auto q_idx = transpose(iq, {0, 2, 1, 3});                                                // [B, Hi, T, Di]
        mm(p + "indexer.attn_k.weight", x, p + "indexer_k_lin");
        mm(p + "indexer_compressor_gate.weight", x, p + "indexer_gate");
        mm(p + "indexer.proj.weight", x, p + "indexer_w");
        auto ik = m_emit.add_op("GGML_OP_NORM", p + "indexer_k_ln", {p + "indexer_k_lin"}, 0, {{"eps", m_ln_eps}});
        Out ikn = std::make_shared<ov::op::v1::Add>(
            std::make_shared<ov::op::v1::Multiply>(val(ik), reshape(weight(p + "indexer.k_norm.weight"), {Di})),
            reshape(weight(p + "indexer.k_norm.bias"), {Di}));
        auto ig = val(p + "indexer_gate");
        auto raw = to_bt(std::make_shared<ov::op::v0::Concat>(ov::OutputVector{ikn, ig}, -1), {2 * Di});  // [B, T, 2Di]
        auto wts = to_bt(std::make_shared<ov::op::v1::Multiply>(val(p + "indexer_w"),
                                                                cf32(1.0f / std::sqrt(static_cast<float>(Di * Hi)))),
                         {Hi});  // [B, T, Hi]
        // key_length: tokens in the cache after this call = max position + 1
        auto pos = std::make_shared<ov::op::v0::Convert>(reshape(val("inp_pos"), {-1}), i32);
        auto key_length =
            std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::ReduceMax>(pos, ci64({0}), true),
                                              ov::op::v0::Constant::create(i32, {1}, {1}));
        const std::string sb = "idx_blocks_l" + std::to_string(il), si = "idx_incomplete_l" + std::to_string(il);
        m_emit.add_input(sb, f32, ps({1, D, Di}));
        m_emit.add_input(si, f32, ps({1, R - 1, 2 * Di}));
        // GGUF ape is ne [Di, R], i.e. an OV [R, Di] tensor; DSAPrepare takes pool_bias [Di, R]
        auto bias = transpose(reshape(weight(p + "indexer_compressor_ape.weight"), {R, Di}), {1, 0});
        const auto lengths = reg(p + "key_length", key_length);
        const auto count = p + "block_count";
        const auto indices = m_emit.add_op("GGUF_OP_QSA_INDEXER",
                                           p + "block_indices",
                                           {reg(p + "index_query", q_idx),
                                            reg(p + "index_raw", raw),
                                            lengths,
                                            sb,
                                            si,
                                            reg(p + "pool_bias", bias),
                                            reg(p + "index_weights", wts)},
                                           106,
                                           {{"key_block_size", R}, {"token_budget", m_idx_topk}},
                                           {count, sb + "_out", si + "_out"});
        for (const auto& st : {sb, si}) {
            graph.model_output_names.push_back(st + "_out");
            graph.recurrent_states.emplace_back(st, st + "_out");
        }
        // The sparse attention converter consumes and returns token-major activations.
        const auto query = reg(p + "mla_query", transpose(to_bt_heads(q_abs, H, L), {1, 2, 0, 3}));
        const auto kv = reg(p + "latent_cache", C);
        const auto att = m_emit.add_op("GGUF_OP_SPARSE_ATTENTION",
                                       p + "mla_attention",
                                       {query, kv, kv, indices, count, lengths},
                                       0,
                                       {{"key_block_size", R}, {"scale", 1.0f / std::sqrt(static_cast<float>(Dh))}});
        auto o_lat = reshape(transpose(val(att), {2, 0, 1, 3}), {H, -1, L});
        auto wv_b = reshape(weight(p + "attn_v_b.weight"), {H, Dv, L});
        auto o = std::make_shared<ov::op::v0::MatMul>(o_lat, wv_b, false, true);  // [H, T, Dv]
        const auto merged = reg(p + "kqv_out", reshape(transpose(o, {1, 0, 2}), {1, 1, -1, H * Dv}));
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
        auto q = transpose(reshape(val(mm(p + "attn_q_b.weight", qr, p + "q")), {-1, H, Dh}), {1, 0, 2});  // [H, T, Dh]
        auto lat = blocks::rms_norm(m_emit,
                                    mm(p + "attn_kv_a_mqa.weight", x, p + "kv_a"),
                                    p + "attn_kv_a_norm.weight",
                                    p + "kv_cmpr",
                                    m_cfg.rms_eps);
        const auto C = cache_rows_bhsd(il, "k", to_bt(val(lat), {1, L}, true), L);  // [B, 1, Tc, L]

        // absorb wk_b: q_abs[h] = q[h] wk_b[h]^T   (wk_b [H, L, Dh])
        auto wk_b = reshape(weight(p + "attn_k_b.weight"), {H, L, Dh});
        auto q_abs = std::make_shared<ov::op::v0::MatMul>(q, wk_b, false, true);  // [H, T, L]
        return mla_public_dsa(il, x, qr, q_abs, C);
    }

    BuildContext m_context;
    DecoderParameters m_parameters;
    GgufMetadata m_meta;
    std::string m_arch;
    DecoderConfig m_cfg;
    GraphEmitter m_emit;
    bool m_draft = false;
    bool m_export_hidden = false;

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
