// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include <memory>
#include <optional>
#include <string>

#include "openvino/openvino.hpp"
#include "openvino/runtime/iplugin.hpp"

namespace ov ::npuw ::util {

/*
 * special mark on nodes to be remain in high-precision for optimal processing
 */
class HighPrecisionAttr : public RuntimeAttribute {
public:
    OPENVINO_RTTI("HighPrecisionAttr", "0", RuntimeAttribute);
    ov::element::Type compute_precision_type;

    bool visit_attributes(AttributeVisitor& visitor) override {
        visitor.on_attribute("compute_precision", compute_precision_type);
        return true;
    }
};

constexpr const char* kVisualPosMasksParamName = "visual_pos_masks";
constexpr const char* kDeepstackVisualEmbedsParamName = "deepstack_visual_embeds";
constexpr const char* kTokenTypeIdsParamName = "token_type_ids";
constexpr const char* kSlidingWindowAttentionMaskParamName = "sliding_window_attention_mask";

bool has_input(const std::shared_ptr<ov::Model>& model, const std::string& name);

// Adds the isolation tag to NPUW_ONLINE_KEEP_BLOCKS_TAGGED, keeping the tags already listed there.
void add_keep_block_tag(ov::AnyMap& config, const std::string& tag);

// Returns the KV-cache Concat that feeds an SDPA's key input through the autoregressive
// Concat->Broadcast->Reshape chain, or nullptr if the key input does not have that shape.
// Classification and reconstruction both key on this pattern, so they share one predicate
// instead of two that have to be kept in step by hand.
std::shared_ptr<ov::Node> find_kv_cache_concat(const std::shared_ptr<ov::Node>& sdpa);

// Returns true for a non-autoregressive (bidirectional encoder, e.g. BERT) text-embedding
// model: one that has ScaledDotProductAttention but none of the KV-cache concat pattern that
// the Qwen3-Embedding-style path needs in order to reconstruct a prefill/KV model.
// Used to route encoder embedders to the dedicated, KV/RoPE-free embedding path.
bool is_encoder_embedding_model(const std::shared_ptr<ov::Model>& model);

// Sanity-checks a model routed to the encoder embedding path. A bidirectional encoder is
// self-contained: it builds its own non-causal mask from `attention_mask`, works out its own
// positions and has no KV cache. Unlike the autoregressive path there is nothing to inject into
// the graph, so the only thing left to establish is that no autoregressive KV-cache input slipped
// through the classification. Throws if one did.
void validate_encoder_embedding_model(const std::shared_ptr<ov::Model>& model);

// Returns the learned absolute position-embedding table size (max_position_embeddings) of an
// encoder embedding model, found from the position_embeddings Gather's weight constant
// ([max_position_embeddings, hidden]). Returns nullopt if it can't be determined (e.g. the model
// uses a different positional scheme). The static sequence length must not exceed this, or the
// position embedding (clamped to the table) won't broadcast against the token embedding.
std::optional<uint32_t> get_max_position_embeddings(const std::shared_ptr<ov::Model>& model);

// What the NPU behind the plugin supports, for the default NPUW configs.
struct NPUDesc {
    std::string arch;
    int64_t max_tiles = 0;
    bool compiler_dq = false;
    bool compiler_matmul_gate = false;
    int64_t compiler_ver = 0;
    bool support_flash_attention_tile = false;
};

// Version of the compiler selected by NPU_COMPILER_TYPE in the config (the default compiler if it is not set).
int64_t query_compiler_version(const std::shared_ptr<const ov::IPlugin>& plugin, const ov::AnyMap& config);

// Returns nullopt when there is no NPU device to query.
std::optional<NPUDesc> extract_npu_descriptor(const std::shared_ptr<const ov::IPlugin>& plugin,
                                              const ov::AnyMap& config);

// The NPU defaults every NPUW LLM submodel config starts from.
ov::AnyMap get_default_common_config(const std::optional<NPUDesc>& npudesc);

// clang-format off
}  // namespace ov
// clang-format on
