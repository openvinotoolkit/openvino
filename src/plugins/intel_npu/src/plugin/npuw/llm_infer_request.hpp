// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <optional>
#include <unordered_map>

#include "base_sync_infer_request.hpp"
#include "llm_compiled_model.hpp"
#include "llm_continuation.hpp"
#include "llm_eagle3_extension.hpp"
#include "llm_infer_base_request.hpp"
#include "llm_kvcache_strategy.hpp"
#include "llm_lora_states.hpp"
#include "llm_prefix_caching.hpp"
#include "llm_stored_tokens_state.hpp"
#include "llm_swa_cache.hpp"
#include "openvino/core/descriptor/output.hpp"
#include "perf.hpp"

template <>
struct std::hash<ov::Output<const ov::Node>> {
    std::size_t operator()(const ov::Output<const ov::Node>& port) const {
        return ((hash<string>()(port.get_node()->get_name())) ^ (hash<std::size_t>()(port.get_index()) << 1));
    }
};

namespace ov {
namespace test {
namespace npuw {
struct LLMVariantSwitchTestAccess;
struct LLMTrimKVCacheTestAccess;
struct LLMPortNameRegistrationTestAccess;
struct LLMContinuedPrefillTestAccess;
struct LLMLongRopeModeTestAccess;
struct LLMSwaCacheTestAccess;
struct LLMNoPositionIdsTestAccess;
struct LLMBlockKvTestAccess;
}  // namespace npuw
}  // namespace test
}  // namespace ov

namespace ov {
namespace npuw {

namespace util {
size_t scatter_deepstack_visual_embeds(const ov::SoPtr<ov::ITensor>& src,
                                       const ov::SoPtr<ov::ITensor>& mask,
                                       const ov::SoPtr<ov::ITensor>& dst,
                                       size_t src_row_offset = 0);
}  // namespace util

class LLMInferRequest : public ov::npuw::LLMInferBaseRequest {
public:
    explicit LLMInferRequest(const std::shared_ptr<ov::npuw::LLMCompiledModel>& compiled_model);

    void infer() override;

    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override;
    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;

protected:
    virtual void prepare_for_new_conversation();
    void prepare_for_new_conversation(int64_t prompt_length);
    void apply_lora();
    void clear_chunk_prefill_kv_cache();
    int64_t get_external_stored_tokens() const;
    void publish_stored_tokens(int64_t num_tokens);
    void copy_kvcache();
    void update_kvcache_for(std::shared_ptr<ov::IAsyncInferRequest> request,
                            const PortsMap& in_ports,
                            const PortsMap& out_ports,
                            uint32_t num_tokens,
                            bool v_transposed) override;
    void copy_lincache(std::shared_ptr<ov::IAsyncInferRequest> from_request,
                       std::shared_ptr<ov::IAsyncInferRequest> to_request,
                       const std::unordered_map<std::string, ov::Output<const ov::Node>>& from_ports,
                       const std::unordered_map<std::string, ov::Output<const ov::Node>>& to_ports);
    // Share lincache tensors from the largest generate variant to all smaller variants so
    // that a variant switch requires no explicit lincache migration. Called once after
    // m_kvcache_strategy->on_initialize() and is strategy-independent.
    void share_lincache_across_generate_variants();

    // Classifies each generate model input into m_kvcache_past_names / m_lincache_past_names /
    // m_swa_past_names.
    void init_past_name_lists();
    // Zeroes the prefill model's inputs named in `past_names` on a new conversation.
    void zero_prefill_past_tensors(const std::vector<std::string>& past_names);
    // Select appropriate generate request variant based on prompt length
    // Internally calculates expected total tokens (prompt + min_response_len) to ensure
    // sufficient capacity for both input prompt and minimum response generation
    std::shared_ptr<ov::IAsyncInferRequest> select_generate_request(int64_t prompt_length);

    void trim_kvcache_for_speculative_decoding(ov::SoPtr<ov::ITensor> position_ids);

    // Returns the KV cache capacity (max storable tokens) of the currently active variant.
    uint32_t get_current_variant_capacity() const;

    // Switches to the next larger generate variant mid-decode when the current variant's
    // KV cache is full. Updates m_kvcache_request, ports, m_kvcache_variant_idx, and
    // delegates KV rebinding to the strategy. Returns false if already at the largest variant.
    bool try_switch_to_larger_variant();

    void infer_chunked_prefill(ov::SoPtr<ov::ITensor> input_ids,
                               ov::SoPtr<ov::ITensor> attention_mask,
                               ov::SoPtr<ov::ITensor> position_ids,
                               ov::SoPtr<ov::ITensor> token_type_ids,
                               ov::SoPtr<ov::ITensor> per_layer_inputs,
                               ov::SoPtr<ov::ITensor> visual_pos_masks,
                               ov::SoPtr<ov::ITensor> deepstack_visual_embeds);
    PrefixCachingHelper* get_prefix_caching_helper(const ov::SoPtr<ov::ITensor>& position_ids);
    bool use_longrope_prefix_cache(const ov::SoPtr<ov::ITensor>& position_ids) const;

    void accumulate_other_chunked_outputs(uint32_t start_offset,
                                          uint32_t chunk_token_count,
                                          uint32_t processed_token_count,
                                          uint32_t max_seq_len);

    void infer_whole_prefill(ov::SoPtr<ov::ITensor> input_ids,
                             ov::SoPtr<ov::ITensor> attention_mask,
                             ov::SoPtr<ov::ITensor> position_ids,
                             ov::SoPtr<ov::ITensor> token_type_ids,
                             ov::SoPtr<ov::ITensor> per_layer_inputs,
                             ov::SoPtr<ov::ITensor> visual_pos_masks,
                             ov::SoPtr<ov::ITensor> deepstack_visual_embeds);

    void infer_prefill(ov::SoPtr<ov::ITensor> input_ids,
                       ov::SoPtr<ov::ITensor> attention_mask,
                       ov::SoPtr<ov::ITensor> position_ids,
                       ov::SoPtr<ov::ITensor> token_type_ids,
                       ov::SoPtr<ov::ITensor> per_layer_inputs,
                       ov::SoPtr<ov::ITensor> visual_pos_masks,
                       ov::SoPtr<ov::ITensor> deepstack_visual_embeds);

    void infer_generate(ov::SoPtr<ov::ITensor> input_ids,
                        ov::SoPtr<ov::ITensor> attention_mask,
                        ov::SoPtr<ov::ITensor> position_ids,
                        ov::SoPtr<ov::ITensor> per_layer_inputs);

    void set_logits_selection_indices(const std::shared_ptr<ov::IAsyncInferRequest>& request,
                                      const std::optional<ov::Output<const ov::Node>>& selection_port,
                                      uint32_t valid_token_count) const;

    // Picks the LongRoPE mode for this call from position_ids, points the stage's
    // npuw_lr_cos/npuw_lr_sin inputs at that mode's coefficients, and - when the choice
    // flipped mid-conversation - turns the num_cached_tokens keys already in `request` by
    // the angle difference between the modes instead of dropping them; see
    // llm_longrope_kv.hpp. A no-op for models without those inputs.
    //
    // The two halves are never done separately: coefficients bound without the cache
    // turned to match is exactly the corruption this path exists to prevent. That also
    // fixes where it can be called from - each stage must first have the conversation's
    // KV in `request`, which only happens inside infer_prefill()/infer_generate().
    //
    // Throws if the flip cannot be carried out in full, leaving m_longrope_long_mode
    // describing the mode the cache is actually in.
    void sync_longrope_mode(const std::shared_ptr<ov::IAsyncInferRequest>& request,
                            const PortsMap& in_ports,
                            const ov::SoPtr<ov::ITensor>& position_ids,
                            uint32_t num_cached_tokens);

    // Continuation counterpart of prepare_for_new_conversation(), run by
    // infer_prefill() when a granted keep is armed. Validates the delta inputs,
    // repacks the preserved prefix through the strategy, restores the history
    // attention mask and selects the generate variant. The KV state and the
    // lincache are left alone.
    void prepare_for_continued_prefill(uint32_t keep,
                                       ov::SoPtr<ov::ITensor> input_ids,
                                       ov::SoPtr<ov::ITensor> attention_mask,
                                       ov::SoPtr<ov::ITensor> position_ids);
    // Validates the delta position ids as a sequence against the latched baseline
    // and the delta length.
    void validate_continued_position_ids(const ov::SoPtr<ov::ITensor>& position_ids,
                                         uint32_t keep,
                                         uint32_t delta_len) const;

    // Zeroes the prefill model's staging inputs (input ids, token type ids,
    // attention mask, position ids, per-layer inputs), leaving KV state alone.
    void zero_prefill_staging();
    // Selects the generate variant for the given prompt length and rebinds the
    // request, its port maps and the variant index together.
    void bind_generate_variant(int64_t prompt_length);
    void refresh_kvcache_logits_selection_port();

    // Multiple generate inference request variants, each with a different KV cache size
    std::vector<std::shared_ptr<ov::IAsyncInferRequest>> m_generate_requests;

    // Currently selected generate inference request variant (selected in prepare_for_new_conversation based on prompt
    // length)
    std::shared_ptr<ov::IAsyncInferRequest> m_kvcache_request;

    std::shared_ptr<ov::IAsyncInferRequest> m_prefill_request;
    // Base infer request for prefill, used to update history size for dynamic context.
    // NOTE: This is just a casted pointer for convenience. In fact it points to the
    // same object as m_prefill_request.
    std::shared_ptr<ov::npuw::IBaseInferRequest> m_prefill_base_request;
    // Base infer requests for all generate variants, parallel to m_generate_requests.
    // Used to propagate dummy tensors to sub-requests on conversation reset, ensuring that
    // sub-requests also release stale block tensor refs.
    std::vector<std::shared_ptr<ov::npuw::IBaseInferRequest>> m_generate_base_requests;
    // This infer request is optional, so can be null.
    std::shared_ptr<ov::IAsyncInferRequest> m_lm_head_request;
    ov::SoPtr<ov::ITensor> m_logits;
    std::unordered_map<std::string, ov::SoPtr<ov::ITensor>> m_other_outputs;
    std::map<ov::Output<const ov::Node>, std::size_t> m_prefill_other_outs_seqdims;
    std::unordered_map<ov::Output<const ov::Node>, ov::SoPtr<ov::ITensor>> m_prefill_other_outs_accum;

    PortsMap m_prefill_in_ports;
    PortsMap m_prefill_out_ports;

    // Ports for the currently selected generate model variant (set once per conversation in
    // prepare_for_new_conversation)
    PortsMap m_kvcache_in_ports;
    PortsMap m_kvcache_out_ports;

    // Ports for all generate model variants - maps from request pointer to its input/output ports
    std::unordered_map<std::shared_ptr<ov::IAsyncInferRequest>, PortsMap> m_generate_variant_in_ports;
    std::unordered_map<std::shared_ptr<ov::IAsyncInferRequest>, PortsMap> m_generate_variant_out_ports;
    std::unordered_map<std::shared_ptr<ov::IAsyncInferRequest>, ov::Output<const ov::Node>>
        m_generate_variant_logits_selection_ports;
    std::optional<ov::Output<const ov::Node>> m_prefill_logits_selection_port;
    std::optional<ov::Output<const ov::Node>> m_kvcache_logits_selection_port;

    ov::Output<const ov::Node> m_lm_head_embed_port;
    ov::Output<const ov::Node> m_lm_head_logits_port;

    std::vector<std::string> m_kvcache_past_names;
    std::vector<std::string> m_lincache_past_names;
    std::vector<std::string> m_swa_past_names;

    // QSA key block size, 0 without QSA states. Read from the incomplete_index_key state, [N, r - 1, Di].
    uint32_t m_qsa_key_block_size = 0u;

    // NB: It can be either input_ids(LLM) or inputs_embeds(VLM)
    std::string m_input_ids_name;

    bool m_generate_initialized = false;

    // Index into m_generate_requests / m_kvcache_sizes for the currently active variant.
    // Updated in prepare_for_new_conversation() and try_switch_to_larger_variant().
    size_t m_kvcache_variant_idx = 0;

    bool m_first_run = true;

    // Whether the currently cached keys were rotated with the long-factor LongRoPE
    // coefficients. Meaningless for models without LongRoPE, where it stays false.
    bool m_longrope_long_mode = false;

    bool m_position_ids_present = true;
    int64_t m_first_position_id = 0;

    uint64_t m_tokens_in_present_chunk = 0;

    // Support Eagle3 speculative decoding
    Eagle3Extension m_eagle3_ext;

    // Support reset of stored tokens to 0 from external pipeline
    ov::SoPtr<ov::npuw::StoredTokensState> m_stored_tokens_state;

    // Continuous prefill transaction coordinator, disabled unless continuous prefill
    // is enabled for the compiled model.
    ContinuationCoordinator m_continuation;
    // Absolute KV position the current chunked prefill started at. Non-zero only while
    // a continued prefill is running, where the caller tensors hold just the delta and
    // must be indexed relative to this base.
    uint32_t m_continued_prefill_base = 0u;

    // Support LoRA
    std::vector<ov::SoPtr<ov::IVariableState>> m_variableStates;
    void init_lora_states();

    // To share kvcache between prefill and generate
    bool m_past_kv_bound = false;
    void bind_past_kv();

    std::string m_pre_alloc_device = "CPU";
    std::string init_pre_alloc_device();

    // Support prefix caching
    std::vector<std::unique_ptr<PrefixCachingHelper>> m_prefix_caching_helpers;

    // Support Sliding Window Attention
    std::unique_ptr<SwaKVCacheHelper> m_swa_cache;

    // LLM-level profiling for 1st token generation analysis
    using MS = ov::npuw::perf::metric<ov::npuw::perf::MSec>;
    ov::npuw::perf::Profile<MS> m_llm_profile;

    // KV cache management strategy (set once in the constructor, valid for the object's lifetime)
    std::unique_ptr<LLMKVCacheStrategy> m_kvcache_strategy;

    // Friend declarations: strategies, PrefixCachingHelper and SwaKVCacheHelper need access to
    // protected members
    friend class LLMContinuousKVCacheStrategy;
    friend class LLMBlockKVCacheStrategy;
    friend class PrefixCachingHelper;
    friend class SwaKVCacheHelper;
    friend struct ov::test::npuw::LLMVariantSwitchTestAccess;
    friend struct ov::test::npuw::LLMTrimKVCacheTestAccess;
    friend struct ov::test::npuw::LLMPortNameRegistrationTestAccess;
    friend struct ov::test::npuw::LLMContinuedPrefillTestAccess;
    friend struct ov::test::npuw::LLMLongRopeModeTestAccess;
    friend struct ov::test::npuw::LLMSwaCacheTestAccess;
    friend struct ov::test::npuw::LLMNoPositionIdsTestAccess;
    friend struct ov::test::npuw::LLMBlockKvTestAccess;
};

}  // namespace npuw
}  // namespace ov
