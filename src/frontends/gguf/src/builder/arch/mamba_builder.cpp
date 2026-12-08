// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mamba_builder.hpp"

#include <cmath>
#include <limits>

#include "builder/decoder_metadata.hpp"
#include "builder/metadata_checks.hpp"
#include "openvino/frontend/gguf/builder/graph_context.hpp"

namespace ov::frontend::gguf {
namespace {

// Mamba2 has a norm/mixer/residual stack, without attention or a feed-forward sublayer.
// Dense Nemotron-H interleaves those mixers with attention and ReLU-squared FFN layers.
// Reference: llama.cpp models/mamba.cpp and mamba-base.cpp::build_mamba2_layer.
class Mamba2Builder : public ModelBuilder {
public:
    explicit Mamba2Builder(const BuildContext& context) : g(context) {}

    std::shared_ptr<GgufGraph> build() override {
        const auto positive = [&](const std::string& suffix) {
            return require_positive_int(g.metadata(), g.arch() + "." + suffix, "Mamba2");
        };
        const auto block_count = positive("block_count");
        const auto draft_layers = g.metadata().get_int(g.arch() + ".nextn_predict_layers").value_or(0);
        OPENVINO_ASSERT(draft_layers >= 0 && draft_layers < block_count, "[GGUF] invalid Nemotron NextN layer count");
        const auto layers = block_count - draft_layers;
        const auto inner = positive("ssm.inner_size");
        const auto heads = positive("ssm.time_step_rank");
        const auto groups = positive("ssm.group_count");
        const auto state_size = positive("ssm.state_size");
        const auto kernel = positive("ssm.conv_kernel");
        OPENVINO_ASSERT(inner % heads == 0 && heads % groups == 0 && kernel > 1,
                        "[GGUF] Mamba2 requires inner_size divisible by heads, heads divisible by groups, "
                        "and conv_kernel > 1");
        const auto head_dim = inner / heads;
        const auto conv_dim = inner + 2 * groups * state_size;
        auto eps_key = g.arch() + ".attention.layer_norm_rms_epsilon";
        if ((g.arch() == "nemotron_h" || g.arch() == "nemotron_h_moe") && !g.metadata().get_float(eps_key))
            eps_key = g.arch() + ".attention.layer_norm_epsilon";
        const auto eps = require_positive_float(g.metadata(), eps_key, "Mamba2");
        auto weights = g.tensors();
        const bool hybrid = g.arch() == "nemotron_h" || g.arch() == "nemotron_h_moe";
        if (hybrid) {
            DecoderOptions options;
            options.rope_skip_period = 1;  // Nemotron-H attention has no positional embedding.
            options.norm_epsilon = eps;
            auto parameters = resolve_decoder_parameters(g.metadata(), RopeMode::Normal, options);
            parameters.activation = FfnActivation::ReluSquared;
            parameters.experts.routing = ExpertRouting::Sigmoid;
            // Nemotron-H interleaves MoE and Mamba/attention layers without a fixed stride.
            if (parameters.layers.empty())
                parameters.layers.resize(static_cast<size_t>(block_count));
            for (size_t layer = 0; layer < parameters.layers.size(); ++layer)
                parameters.layers[layer].experts = weights.has("blk." + std::to_string(layer) + ".ffn_gate_inp.weight");
            g.configure_decoder(parameters);
            g.build_attn_inp_kv();
        }
        auto cur = g.build_inp_embd(weights.require("token_embd.weight"));
        const auto out_ids = g.build_inp_out_ids();
        ov::Tensor ids_tensor(ov::element::i32, {1, 1, 1, 1});
        ids_tensor.data<int32_t>()[0] = 0;
        const auto ids = g.add_constant("ssm_sequence_ids", ids_tensor);

        for (int64_t layer = 0; layer < layers; ++layer) {
            const auto prefix = "blk." + std::to_string(layer) + ".";
            const auto w = [&](const std::string& name) {
                return weights.require(prefix + name);
            };
            auto residual = cur;
            cur = g.build_norm(cur, w("attn_norm.weight"), eps);
            if (hybrid && !weights.has(prefix + "ssm_in.weight")) {
                if (weights.has(prefix + "attn_q.weight") || weights.has(prefix + "attn_qkv.weight")) {
                    cur = g.decoder_attention(static_cast<int>(layer), cur);
                } else {
                    cur = g.decoder_ffn(static_cast<int>(layer), cur);
                }
            } else {
                auto projected = g.node("GGML_OP_MUL_MAT", {w("ssm_in.weight"), cur});
                if (weights.has(prefix + "ssm_in.scale"))
                    projected = g.node("GGML_OP_MUL", {projected, w("ssm_in.scale")});
                const auto z = reshape(slice(projected, 0, inner), {0, -1, heads, head_dim});
                auto xbc = slice(projected, inner, conv_dim);
                const auto xbc_layout = xbc;
                auto dt = slice(projected, inner + conv_dim, heads);
                dt = g.node("GGML_OP_ADD", {dt, w("ssm_dt.bias")});

                const auto conv_state =
                    g.add_input("conv_state_l" + std::to_string(layer), ov::element::f32, {1, 1, conv_dim, kernel - 1});
                const auto window =
                    g.node("GGML_OP_CONCAT", {conv_state, g.node("GGML_OP_TRANSPOSE", {xbc})}, 0, {{"concat_axis", 0}});
                g.add_recurrent_state(conv_state, slice(window, -(kernel - 1), kernel - 1));
                xbc = g.node("GGML_OP_SSM_CONV", {window, w("ssm_conv1d.weight")});
                if (weights.has(prefix + "ssm_conv1d.bias"))
                    xbc = g.node("GGML_OP_ADD", {xbc, w("ssm_conv1d.bias")});
                xbc = g.node("GGML_UNARY_OP_SILU", {xbc});
                xbc = g.node("GGML_OP_VIEW", {xbc, xbc_layout}, 3);
                const auto x = reshape(slice(xbc, 0, inner), {0, -1, heads, head_dim});
                const auto b = reshape(slice(xbc, inner, groups * state_size), {0, -1, groups, state_size});
                const auto c =
                    reshape(slice(xbc, inner + groups * state_size, groups * state_size), {0, -1, groups, state_size});
                const auto state = g.add_input("ssm_state_l" + std::to_string(layer),
                                               ov::element::f32,
                                               {1, heads, head_dim, state_size});
                const auto scan = g.node("GGML_OP_SSM_SCAN", {state, x, dt, w("ssm_a"), b, c, ids});
                const auto state_elements = inner * state_size;
                g.add_recurrent_state(
                    state,
                    reshape(slice(scan, -state_elements, state_elements), {1, heads, head_dim, state_size}));
                auto y =
                    g.node("GGML_OP_VIEW", {scan, x}, 3, {{"view_slice", std::vector<int64_t>{3, 0, -state_elements}}});
                y = g.node("GGML_OP_ADD", {y, g.node("GGML_OP_MUL", {x, w("ssm_d")})});
                y = g.node("GGML_OP_MUL", {y, g.node("GGML_UNARY_OP_SILU", {z})});
                y = reshape(y, {0, -1, groups, inner / groups});
                y = g.build_norm(y, w("ssm_norm.weight"), eps);
                y = reshape(y, {0, 1, -1, inner});
                cur = g.node("GGML_OP_MUL_MAT", {w("ssm_out.weight"), y});
                if (weights.has(prefix + "ssm_out.scale"))
                    cur = g.node("GGML_OP_MUL", {cur, w("ssm_out.scale")});
            }
            if (layer == layers - 1) {
                cur = g.node("GGML_OP_GET_ROWS", {cur, out_ids});
                residual = g.node("GGML_OP_GET_ROWS", {residual, out_ids});
            }
            cur = g.node("GGML_OP_ADD", {cur, residual});
        }
        cur = g.build_norm(cur, weights.require("output_norm.weight"), eps);
        const auto output =
            weights.has("output.weight") ? weights.require("output.weight") : weights.require("token_embd.weight");
        g.set_primary_output(g.node("GGML_OP_MUL_MAT", {output, cur}));
        return g.finish();
    }

private:
    GgufValue reshape(const GgufValue& value, const std::vector<int64_t>& shape) {
        return g.node("GGML_OP_RESHAPE", {value}, 6, {{"reshape_target", shape}, {"special_zero", true}});
    }

    GgufValue slice(const GgufValue& value, int64_t start, int64_t length) {
        return g.node("GGML_OP_VIEW", {value}, 3, {{"view_slice", std::vector<int64_t>{3, start, length}}});
    }

    GgufGraphContext g;
};

}  // namespace

std::shared_ptr<ModelBuilder> make_mamba2_builder(const BuildContext& context) {
    return std::make_shared<Mamba2Builder>(context);
}

}  // namespace ov::frontend::gguf
