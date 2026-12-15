// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <functional>
#include <optional>
#include <string>

#include "builder/decoder_config.hpp"
#include "builder/graph_emitter.hpp"

namespace ov::frontend::gguf::blocks {

// Builds the down input from the gate and up GatherMatmul outputs; may rescale the [K, T, 1] slot weights.
using OptimumGlu = std::function<ov::Output<ov::Node>(const ov::Output<ov::Node>& gate,
                                                      const ov::Output<ov::Node>& up,
                                                      ov::Output<ov::Node>& slot_weights)>;

// Routed experts in the layout of Optimum MoE IRs (see ConvertTiledMoeBlockTo3GatherMatmuls), so plugins fuse them as
// they do for Optimum models. experts are the [E, out, in] gate, up and down weights; returns [T, width], or nullopt
// when the expert ids may be negative.
std::optional<ov::Output<ov::Node>> optimum_moe(const ov::Output<ov::Node>& x,
                                                int64_t width,
                                                const std::array<ov::Output<ov::Node>, 3>& experts,
                                                ov::Output<ov::Node> ids,
                                                const ov::Output<ov::Node>& weights,
                                                int64_t used,
                                                const OptimumGlu& glu);

// Feed-forward sublayers of the decoder block, mirroring llm_graph_context::build_ffn /
// build_moe_ffn. `prefix` is the layer prefix ("blk.<il>."), `ffn_norm` the pre-FFN normed hidden,
// Each returns the sublayer output tensor name,
// before the residual add.

std::string swiglu_gate_up(GraphEmitter& e,
                           const std::string& gate_w,
                           const std::string& up_w,
                           const std::string& ffn_norm,
                           const std::string& gate_name,
                           const std::string& up_name,
                           const std::string& glu_name,
                           bool has_bias);

// Dense SwiGLU FFN (llama/qwen/phi3/minicpm). Supports the fused gate+up projection (phi-3, no
// ffn_gate.weight) and optional per-projection biases (pangu-embedded), both auto-detected from
// the weight table.
std::string dense_ffn(GraphEmitter& e,
                      const DecoderConfig& cfg,
                      const std::string& prefix,
                      const std::string& ffn_norm);

// Dense GeGLU FFN (Gemma/Gemma2). Same layout as SwiGLU but uses GELU activation.
std::string geglu_ffn(GraphEmitter& e,
                      const DecoderConfig& cfg,
                      const std::string& prefix,
                      const std::string& ffn_norm);

// Mixture-of-experts FFN (OLMoE / gpt-oss / qwen3moe), mirroring llm_graph_context::build_moe_ffn.
// Routing: logits = gate_inp·x; probs = softmax/identity; pick top-k experts; per-token expert
// matmuls via MUL_MAT_ID; gated activation; weighted sum over the used experts; plus the optional
// always-active shared experts.
std::string moe_ffn(GraphEmitter& e,
                    const DecoderConfig& cfg,
                    const std::string& prefix,
                    const std::string& input,
                    const std::string& router_input = "");

// Gemma4 uses separately normalized dense and routed experts and a scaled router.
std::string gemma4_moe_ffn(GraphEmitter& e,
                           const DecoderConfig& cfg,
                           const std::string& prefix,
                           const std::string& input,
                           const std::string& dense_norm);

}  // namespace ov::frontend::gguf::blocks
