// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <mutex>

#include "compiled_model.hpp"
#include "npuw_transformations/kv_axes_position.hpp"
#include "partitioning/patterns/pre_compute.hpp"

namespace ov {
namespace test {
namespace npuw {
struct LLMVariantSwitchTestAccess;
struct LLMTrimKVCacheTestAccess;
struct LLMContinuedPrefillTestAccess;
struct LLMLongRopeModeTestAccess;
struct LLMSwaCacheTestAccess;
}  // namespace npuw
}  // namespace test
}  // namespace ov

namespace ov {
namespace npuw {

class LLMInferRequest;
class WhisperInferRequest;
class LLMBlockKVCacheStrategy;
class LLMContinuousKVCacheStrategy;
struct PrefixCacheRestorationContext;
class LLMCompiledModel : public ov::npuw::ICompiledModel {
    using GetPropertiesMap =
        std::map<std::string, std::tuple<ov::PropertyMutability, std::function<ov::Any(const ::intel_npu::Config&)>>>;

public:
    struct layer_names {
        static constexpr const char* output_embeds = "npuw_output_embed";
        static constexpr const char* logits = "logits";
    };

    static constexpr uint32_t whisper_batch_dim = 0u;
    static constexpr uint32_t whisper_seq_len_dim = 2u;
    static constexpr uint32_t whisper_max_prompt_size = 4u;
    static constexpr uint32_t whisper_kvcache_size = 448u;

    struct KVCacheDesc {
        uint32_t max_prompt_size = 0u;
        uint32_t total_size = 0u;
        uint32_t num_stored_tokens = 0u;
        uint32_t dim = 0u;
        uint32_t max_generation_token_len = 0u;
        bool v_tensors_transposed_pre = false;  // prefill
        bool v_tensors_transposed_gen = false;  // generate
    };

    // Factory type for creating sub-compiled-models (prefill / generate / lm_head).
    // The default builds an ov::npuw::CompiledModel via ICompiledModel::create().
    // Tests may inject a custom factory to inspect the transformed IR or stub the
    // compilation stage entirely.
    using CompiledModelFactory =
        std::function<std::shared_ptr<ov::npuw::ICompiledModel_v0>(const std::shared_ptr<ov::Model>&,
                                                                   const std::shared_ptr<const ov::IPlugin>&,
                                                                   const ov::AnyMap&)>;

    static std::shared_ptr<ov::npuw::ICompiledModel_v0> make_compiled_model(
        const std::shared_ptr<ov::Model>& model,
        const std::shared_ptr<const ov::IPlugin>& plugin,
        const ov::AnyMap& properties);

    LLMCompiledModel(const std::shared_ptr<ov::Model>& model,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     const ov::AnyMap& properties,
                     CompiledModelFactory factory = make_compiled_model);
    LLMCompiledModel(const std::shared_ptr<ov::Model>& model,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     const bool serialized);
    LLMCompiledModel() = delete;
    ~LLMCompiledModel() = default;

    void export_model(std::ostream& model) const override;
    static std::shared_ptr<LLMCompiledModel> import_model(std::istream& stream,
                                                          const std::shared_ptr<const ov::IPlugin>& plugin,
                                                          const ov::AnyMap& properties);

    std::shared_ptr<const ov::Model> get_runtime_model() const override;

    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name) const override;

protected:
    friend class LLMInferBaseRequest;
    friend class LLMInferRequest;
    friend class WhisperInferRequest;
    friend class EmbeddingInferRequest;
    friend class LLMBlockKVCacheStrategy;
    friend class LLMContinuousKVCacheStrategy;
    friend class SwaKVCacheHelper;
    friend struct ov::test::npuw::LLMVariantSwitchTestAccess;
    friend struct ov::test::npuw::LLMTrimKVCacheTestAccess;
    friend struct ov::test::npuw::LLMContinuedPrefillTestAccess;
    friend struct ov::test::npuw::LLMLongRopeModeTestAccess;
    friend struct ov::test::npuw::LLMSwaCacheTestAccess;
    friend class EncoderEmbeddingInferRequest;

    std::shared_ptr<ov::ISyncInferRequest> create_llm_infer_request();
    std::shared_ptr<ov::ISyncInferRequest> create_whisper_infer_request();
    std::shared_ptr<ov::ISyncInferRequest> create_embedding_infer_request();
    std::shared_ptr<ov::ISyncInferRequest> create_encoder_embedding_infer_request();
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;
    void implement_properties();

    void serialize(std::ostream& stream, const ov::npuw::s11n::CompiledContext& ctx) const;
    static std::shared_ptr<LLMCompiledModel> deserialize(std::istream& stream,
                                                         const std::shared_ptr<const ov::IPlugin>& plugin,
                                                         const ov::AnyMap& properties,
                                                         const ov::npuw::s11n::CompiledContext& ctx);

    std::map<std::string, std::size_t> serialize_prefill_other_outs_seqdims() const;
    void deserialize_prefill_other_outs_seqdims(const std::map<std::string, std::size_t>& by_name);

    // Trust-boundary check for imported blobs: KVCacheDesc::dim and the V-transposed flags are read
    // from the stream and select the axis used to subscript shape vectors in the KV-slice helpers.
    // Reject them unless that axis is valid for every KV input/output of the restored prefill and
    // generate models.
    void validate_imported_kvcache_dim() const;

    // Trust-boundary check for imported blobs: the request classes look up the token input
    // (input_ids or inputs_embeds) and attention_mask of every stage, plus Whisper's
    // encoder_hidden_states (prefill) and cache_position (last generate variant), by name. Reject
    // the blob unless the restored stages carry them, so import can't succeed and then fail on
    // the first inference.
    void validate_imported_required_ports() const;

    // Trust-boundary check for imported blobs: m_prefill_chunk_size, max_prompt_size and
    // m_kvcache_desc.max_generation_token_len are read from the stream and used by the runtime
    // staging copies to compute a right-aligned destination offset into the (independently
    // deserialized) prefill/generate port tensors. Reject the blob unless the scalars and ports
    // agree, so that offset can never underflow:
    //  - prefill sequence ports must match exactly: the chunk size (chunked) or max_prompt_size
    //    (whole), with attention_mask always matching max_prompt_size;
    //  - generate sequence ports are only bounded below by max_generation_token_len, and each
    //    variant's attention_mask by its KV window (Whisper's last variant by total_size + 1),
    //    which must itself be at least max_generation_token_len;
    //  - chunk size, max_prompt_size and total_size must be mutually consistent.
    // Ports absent from a stage are skipped here; validate_imported_required_ports() covers them.
    void validate_imported_sequence_extents() const;

    std::string m_name;
    std::shared_ptr<::intel_npu::OptionsDesc> m_options_desc;
    ::intel_npu::Config m_cfg;
    GetPropertiesMap m_prop_to_opt;
    ov::AnyMap m_non_llm_props;

    // Cache bf16 constants for weightless deserialization
    ov::npuw::s11n::BF16Cache m_bf16_consts;

    KVCacheDesc m_kvcache_desc;
    uint64_t m_prefill_chunk_size = 0;
    bool m_use_chunk_prefill = false;
    bool m_is_block_kv_cache = false;
    std::shared_ptr<ov::npuw::ICompiledModel_v0> m_kvcache_compiled;
    std::shared_ptr<ov::npuw::ICompiledModel_v0> m_prefill_compiled;
    std::map<ov::Output<const ov::Node>, std::size_t> m_prefill_other_outs_seqdims;
    // This model is optional, so can be null.
    std::shared_ptr<ov::npuw::ICompiledModel_v0> m_lm_head_compiled;

    // Each stage serializes only its own update, so set_property() holds this for the whole
    // propagation: concurrent calls can't leave the stages with different values
    std::mutex m_set_property_mutex;

    CompiledModelFactory m_compiled_model_factory;

    // Multiple generate models with different static KV cache shapes (1K, 2K, 4K, 8K stepping)
    std::vector<std::shared_ptr<ov::npuw::ICompiledModel_v0>> m_generate_compiled_variants;
    std::vector<uint32_t> m_kvcache_sizes;  // Corresponding KV cache sizes for each variant

    // Support LoRA
    uint32_t m_max_lora_rank = 32;

    // Support prefix caching
    bool m_enable_prefix_caching = false;
    uint64_t m_prefix_caching_block_size = 0;
    uint64_t m_prefix_caching_max_num_blocks = 0;
    uint64_t m_longrope_context_limit = 0;

    // Host-side LongRoPE cos/sin coefficient tables used to fill the npuw_lr_cos/
    // npuw_lr_sin model inputs at runtime (see LongRopeCosSin, pre_compute.hpp) -
    // only valid (is_valid() == true) when the model matched LongRopePatternPhi_v5.
    // Sized to the longest LUT in the model; prefill and the smaller generate
    // variants take its leading rows. Part of the exported blob (see serialize()).
    ov::npuw::patterns::pre_compute::LongRopeCosSin m_longrope_tables;

    // Continuous prefill is on whenever this compiled model can serve it, unless
    // NPUW_LLM_ENABLE_CONTINUOUS_PREFILL is set to NO. Resolved once after compilation
    // or import and written back, so the option reports the effective state.
    bool m_enable_continuous_prefill = false;
    void resolve_continuous_prefill();
    bool can_continue_prefill() const;

    // Friend declarations for PrefixCachingHelper to access protected members
    friend class PrefixCachingHelper;

    bool m_is_whisper = false;
    uint64_t m_eos_token_id = 0;
    size_t m_decomposed_sdpa_size = 0;

    bool m_is_embedding = false;
    // True when the model expects additive attention_mask in [B, 1, Q, K] float layout.
    bool m_attention_mask_is_4d_float = false;
    // True when the embedding model is a non-autoregressive bidirectional encoder (e.g. BERT):
    // routed to the dedicated KV/RoPE-free encoder embedding path.
    bool m_is_encoder_embedding = false;

    // SWA (sliding-window attention) window size, 0 if none.
    uint32_t m_swa_window_size = 0;

    // Create generate model variants with different sizes
    std::vector<std::shared_ptr<ov::Model>> create_generate_model_variants(
        const std::shared_ptr<ov::Model>& generate_model,
        const KVAxesPosition& axes,
        const uint32_t whisper_lhs_seq_size);

    // Compile multiple generate model variants
    void compile_generate_model_variants(const std::vector<std::shared_ptr<ov::Model>>& generate_model_variants,
                                         const std::shared_ptr<const ov::IPlugin>& plugin,
                                         const ov::AnyMap& generate_config);

    bool m_is_eagle = false;
};

}  // namespace npuw
}  // namespace ov
