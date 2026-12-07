// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "node_context.hpp"
#include "openvino/core/any.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/frontend/gguf/decoder.hpp"

namespace ov::frontend::gguf {

// One operation node in the GGUF-built graph, expressed in the GGML op vocabulary
// ("GGML_OP_MUL_MAT", "GGML_OP_ROPE", ...). It mirrors exactly what the GgufDecoder
// interface exposes per node, so GgufBuilderDecoder is a thin accessor over it. The arch
// builder fills these by construction, so all per-op parameters are typed attributes (no
// raw gguf op_params layout).
struct GgufOp {
    std::string op_type;                          // e.g. "GGML_OP_MUL_MAT"
    std::string name;                             // unique node/op name
    std::vector<std::string> input_names;         // producer tensor names (weights / inputs / other nodes)
    std::string output_name;                      // this node's output tensor name
    std::vector<std::string> extra_output_names;  // further outputs of multi-output ops
    int op_case = 0;

    // Typed scalar/struct op attributes consumed by translators via get_attribute<T>
    // (e.g. "eps", "scale", "bias", "max_bias", "swapped", "rope_config").
    std::map<std::string, ov::Any> attributes;
};

// The whole model as a flat, topologically-ordered list of GgufOp nodes plus the
// model-level I/O the decoder reports. Built by an architecture builder (e.g. qwen3) from
// a parsed GGUF file; consumed by GgufBuilderDecoder.
struct GgufGraph {
    std::string architecture;
    std::optional<std::vector<int64_t>> file_quantized_types;
    std::string component;
    ov::AnyMap model_rt_info;
    ModelContract model_contract;
    ModelAdapters model_adapters;
    std::vector<GgufOp> nodes;
    std::shared_ptr<TensorMap> values = std::make_shared<TensorMap>();

    // Model inputs (Parameters) and extra inputs (e.g. attention_size; Parameter or Constant).
    // Same semantics as the corresponding GgufDecoder getters. Weights are not here: they are
    // emitted into `nodes` as GGML_OP_NONE leaves (see add_weight).
    std::map<std::string, std::shared_ptr<ov::Node>> model_inputs;
    std::map<std::string, std::shared_ptr<ov::Node>> model_extra_inputs;
    std::vector<std::string> model_output_names;

    // Recurrent (overwritten, non-appending) states as {input name, output name} pairs; see
    // GgufDecoder::get_recurrent_states. Empty for every architecture without linear attention.
    std::vector<std::pair<std::string, std::string>> recurrent_states;

    bool has_rope = false;
    RopeConfig rope_config;

    // When true, each ROPE op builds its own sin/cos table from its per-op rope_config
    // (useful when different layers need different n_dims, e.g. gemma4 SWA vs global).
    // TranslateSession::add_rope_sin_cos skips the shared table when this is set.
    bool use_per_op_rope = false;

    // Sliding-window length in tokens, from the GGUF metadata (0 -> not configured: either the
    // model has no SWA, or its SWA is described only by sinks / a per-layer boolean pattern with
    // no explicit token count). TranslateSession records this in rt_info (see
    // pass::gguf_swa_window_key) so AdaptToGenAI can build a correctly windowed self_kq_mask_swa
    // instead of reusing the full causal mask.
    int swa_window_size = 0;

    // GGUF tokenizer metadata (the `tokenizer.*` keys), keyed by the sub-key after the last
    // dot (e.g. "model", "tokens", "merges", "scores", "token_type", "pre", "bos_token_id",
    // "chat_template"). Values are std::string / std::vector<std::string> / ov::Tensor,
    // mirroring the GGUF metadata variant. Attached to the model's (non-serializable) rt_info
    // by TranslateSession so a downstream consumer can build the tokenizer without re-reading
    // the .gguf. Empty if the file carries no tokenizer metadata.
    ov::AnyMap tokenizer_config;
    // Serializable strings containing the full clip.* keys and resolved graph contracts.
    ov::AnyMap mmproj_config;

    // MTP draft built with this graph. It reuses this graph's weight leaves, which
    // TranslateSession materializes once for both models.
    std::shared_ptr<GgufGraph> mtp_draft;
};

}  // namespace ov::frontend::gguf
