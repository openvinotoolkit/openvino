// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "npuw/compiled_model.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::npuw {

class GQACompiledModel;

class GQAInferRequest final : public ov::ISyncInferRequest {
public:
    explicit GQAInferRequest(std::shared_ptr<const GQACompiledModel> compiled_model);

    void infer() override;

    ov::SoPtr<ov::ITensor> get_tensor(const ov::Output<const ov::Node>& port) const override;
    void set_tensor(const ov::Output<const ov::Node>& port, const ov::SoPtr<ov::ITensor>& tensor) override;
    void check_tensors() const override;

    std::vector<ov::SoPtr<ov::IVariableState>> query_state() const override;
    std::vector<ov::ProfilingInfo> get_profiling_info() const override;

    // Copies the valid prefix of a smaller rank-4 tensor into a larger static one,
    // left-aligned along `axis` (2 for [N,H,S,E], 3 for transposed [N,H,E,S]).
    static void copy_kv_cache_prefix(const ov::SoPtr<ov::ITensor>& src, const ov::SoPtr<ov::ITensor>& dst, size_t axis);

private:
    void ensure_inner_request_locked() const;
    const ov::Output<const ov::Node>& map_port_locked(const ov::Output<const ov::Node>& port) const;

    std::shared_ptr<const GQACompiledModel> m_compiled_model;
    mutable std::mutex m_mutex;
    mutable std::shared_ptr<ov::IAsyncInferRequest> m_inner_request;
    // A dynamic-axis input: where it lives on the inner request, and its tensors.
    struct DynamicInput {
        ov::Output<const ov::Node> inner_port;
        size_t axis = 0;
        ov::Shape static_shape;
        // The caller's tensor or the placeholder returned by get_tensor().
        ov::SoPtr<ov::ITensor> tensor;
        // The zero-initialized static buffer behind a shorter or absent caller tensor.
        // Created when first needed, released once the caller's tensor is bound directly.
        ov::SoPtr<ov::ITensor> padded_tensor;
        // Highest copied row count along `axis` in `padded_tensor` (used to zero shrunk MLA tails).
        size_t padded_valid_len = 0;
    };
    // A dynamic-axis present output: where it lives on the inner request, the past input
    // it continues (if known), and its tensor.
    struct PresentOutput {
        ov::Output<const ov::Node> inner_port;
        size_t axis = 0;
        ov::Shape static_shape;
        const DynamicInput* past = nullptr;
        // Fallback past length when the paired past input is static or unbound.
        std::optional<size_t> static_past_len;
        // Per-output TOTAL_SEQUENCE_LENGTH inner port or constant (keeps hybrid/multi-layer models isolated).
        std::optional<ov::Output<const ov::Node>> total_seq_len_port;
        std::optional<size_t> const_total_seq_len;
        bool is_mla_present = false;
        bool mla_present_statically_capacity = false;
        struct DenseResult {
            ov::SoPtr<ov::ITensor> tensor;
        };
        struct BoundDirectly {};
        struct CopyToCaller {
            ov::SoPtr<ov::ITensor> tensor;
        };
        // Empty means the inner buffer is the result. Neither direct state needs
        // another handle: the inner request already holds the tensor.
        std::variant<std::monostate, DenseResult, BoundDirectly, CopyToCaller> storage;
    };
    struct ResolvedMLALayer {
        std::optional<ov::Output<const ov::Node>> seqlens_port;
        std::optional<ov::Output<const ov::Node>> total_port;
        std::optional<ov::Output<const ov::Node>> static_past_port;
        const DynamicInput* dynamic_past = nullptr;
    };
    // Filled once, when the inner request is created.
    mutable std::map<ov::Output<const ov::Node>, DynamicInput> m_dynamic_inputs;
    mutable std::map<ov::Output<const ov::Node>, PresentOutput> m_present_outputs;
    // Inner port of the GQA op's TOTAL_SEQUENCE_LENGTH Parameter, if resolved.
    mutable std::optional<ov::Output<const ov::Node>> m_total_seq_len_inner_port;
    mutable std::vector<ResolvedMLALayer> m_resolved_mla_layers;

    void init_dynamic_ports_locked(const ov::ICompiledModel& inner_model) const;
    // Reads a live scalar/1-element TOTAL_SEQUENCE_LENGTH Parameter value; see gqa_compiled_model.cpp.
    std::optional<size_t> read_total_sequence_length_locked(
        const std::optional<ov::Output<const ov::Node>>& inner_port) const;
    void refresh_present_tensors_locked() const;
    // Copies each dynamic-axis input into the inner request's static buffer right before
    // infer(). No-op for ports already aliased.
    void sync_dynamic_kv_cache_tensors_locked() const;
    // Validates runtime MLA sequence lengths and past-cache bounds strictly before inner
    // device execution so capacity overflows and missing-past rows never run silently.
    void validate_mla_inputs_locked() const;
    // Diagnostic-only: traces sequence-length-style inputs before infer().
    void trace_sequence_length_inputs_locked() const;
    // Diagnostic-only: traces attention bias/mask stats before infer().
    void trace_attention_mask_stats_locked() const;
};

class GQACompiledModel final : public ov::npuw::ICompiledModel {
public:
    using CompiledModelFactory =
        std::function<std::shared_ptr<ov::npuw::ICompiledModel>(const std::shared_ptr<ov::Model>&,
                                                                const std::shared_ptr<const ov::IPlugin>&,
                                                                const ov::AnyMap&)>;

    enum class Case {
        Unknown,
        V0,
        V1,
        V2,
    };

    struct MLALayerSpec {
        std::string op_name;
        std::string seqlens_k_param_name;
        std::optional<std::vector<int64_t>> const_seqlens_k;
        std::string total_seq_len_param_name;
        std::optional<int64_t> const_total_seq_len;
        std::optional<std::string> past_kv_param_name;
        std::vector<std::string> present_kv_result_names;
        bool has_past = false;
        bool past_is_dynamic = false;
        size_t outer_past_len = 0;
        size_t batch_size = 0;
        size_t seq_len = 0;
        size_t capacity = 0;

        void serialize(ov::npuw::orc::Stream& stream) {
            stream & op_name & seqlens_k_param_name & const_seqlens_k & total_seq_len_param_name & const_total_seq_len &
                past_kv_param_name & present_kv_result_names & has_past & past_is_dynamic & outer_past_len &
                batch_size & seq_len & capacity;
        }
    };

    static constexpr ov::npuw::orc::TypeId kOrcType =
        static_cast<ov::npuw::orc::TypeId>(ov::npuw::orc::schema_npuw::GQAModel::ID);
    static constexpr ov::npuw::orc::Version kOrcVersion = 1u;

    static std::shared_ptr<ov::npuw::ICompiledModel> make_compiled_model(
        const std::shared_ptr<ov::Model>& model,
        const std::shared_ptr<const ov::IPlugin>& plugin,
        const ov::AnyMap& properties);

    // Classifies `model`'s GQA family, independent of dynamic shapes.
    static Case identify_case(const std::shared_ptr<const ov::Model>& model);

    // True if `model` should auto-dispatch to GQACompiledModel: a known GQA family with
    // an actually dynamic max_seq_len.
    static bool supports(const std::shared_ptr<const ov::Model>& model);

    // True if any GQA op's KV-cache/bias input has a dynamic max_seq_len dimension.
    static bool has_dynamic_max_seq_len(const std::shared_ptr<const ov::Model>& model);

    // Scans `outer_outputs` for present_key/present_value ports with a single dynamic
    // axis (output-side mirror of m_dynamic_kv_cache_axes). Exposed for testing.
    static std::unordered_map<std::string, size_t> find_dynamic_kv_cache_output_axes(
        const std::vector<ov::Output<const ov::Node>>& outer_outputs);

    // Maps each present_key/present_value/present_kv Result's name to its past
    // Parameter's name, derived from each GQA/MLA op's own graph connections (not string
    // rewriting, which breaks for dot-style or arbitrary user naming). Exposed for testing.
    static std::unordered_map<std::string, std::string> find_present_to_past_param_names(
        const std::shared_ptr<const ov::Model>& model);

    // Maps each present Result's name to its owning GQA/MLA op's TOTAL_SEQUENCE_LENGTH
    // Parameter name so hybrid or multi-layer models with independent lengths never share
    // one global total. Exposed for testing.
    static std::unordered_map<std::string, std::string> find_present_to_total_seq_len_param_names(
        const std::shared_ptr<const ov::Model>& model);

    // Writes/reads outer-facing port metadata for export_model()/import_model(), keyed by
    // friendly name (GQAInferRequest's dynamic-axis lookups key off it too).
    static void write_port_list(ov::npuw::orc::Stream& stream, const std::vector<ov::Output<const ov::Node>>& ports);
    static ov::ParameterVector read_input_port_list(ov::npuw::orc::Stream& stream);
    static ov::NodeVector read_output_port_list(ov::npuw::orc::Stream& stream);

    GQACompiledModel(const std::shared_ptr<ov::Model>& model,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     const ov::AnyMap& properties,
                     CompiledModelFactory factory = make_compiled_model);

    static std::shared_ptr<ov::npuw::ICompiledModel> import_model(std::istream& stream,
                                                                  const std::shared_ptr<const ov::IPlugin>& plugin,
                                                                  const ov::AnyMap& properties);

    void export_model(std::ostream& stream) const override;
    std::shared_ptr<const ov::Model> get_runtime_model() const override;
    bool is_mla_present_output(const std::string& name) const;
    bool mla_present_is_statically_capacity(const std::string& name, size_t capacity) const;

    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name) const override;

private:
    struct PreparedState {
        std::shared_ptr<ov::Model> model;
        std::shared_ptr<ov::Model> compiled_model;
        ov::AnyMap properties;
        // KV-cache/attention-bias Parameter name -> axis pinned to kMaxSeqLen.
        std::unordered_map<std::string, size_t> dynamic_kv_cache_axes;
        // Static KV-cache capacity actually used to reshape the model; stripped from the
        // inner CompiledModel's properties, so this is the only way to read it back.
        uint32_t effective_max_context_len = 0;
        // Resolved sliding-window fallback length (see resolve_default_sliding_window_size()),
        // 0 if NPUW_LLM_SWA_LEN wasn't configured. Also stripped from the inner
        // CompiledModel's properties.
        uint32_t effective_sliding_window_length = 0;
        // NPUW_LLM_SWA_HEADROOM as configured, 0 if unset. Also stripped from the inner properties.
        uint32_t effective_sliding_window_headroom = 0;
        // Per-MLA-op validation specs for the exact MLA nodes lowered to fixed capacity in compiled_model.
        std::vector<MLALayerSpec> mla_layer_specs;
    };

    static PreparedState prepare(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& properties);

    GQACompiledModel(PreparedState prepared,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     CompiledModelFactory factory);

    // Used by import_model() to reconstruct a GQACompiledModel from a deserialized inner
    // compiled model. Per-op metadata is passed in (not re-derived from outer_model): on
    // import, outer_model is a dummy carcass with no actual GQA/MLA ops, so the
    // graph-walking find_*() helpers would silently find nothing.
    GQACompiledModel(const std::shared_ptr<ov::Model>& outer_model,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     std::shared_ptr<ov::npuw::ICompiledModel> inner_compiled_model,
                     std::unordered_map<std::string, size_t> dynamic_kv_cache_axes,
                     std::unordered_map<std::string, size_t> dynamic_kv_cache_output_axes,
                     uint32_t effective_max_context_len,
                     uint32_t effective_sliding_window_length,
                     uint32_t effective_sliding_window_headroom,
                     std::optional<std::string> total_seq_len_param_name,
                     std::unordered_map<std::string, std::string> present_to_past_param_names,
                     std::unordered_map<std::string, std::string> present_to_total_seq_len_param_names,
                     std::unordered_map<std::string, size_t> present_to_const_total_seq_len,
                     std::vector<MLALayerSpec> mla_layer_specs);

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

    friend class GQAInferRequest;

    std::shared_ptr<ov::npuw::ICompiledModel> m_inner_compiled_model;
    // The outer-facing model (as seen by the caller, pre-reshape-to-static). Returned
    // as-is from get_runtime_model(); callers care about the outer contract.
    std::shared_ptr<const ov::Model> m_outer_model;
    std::unordered_map<std::string, size_t> m_dynamic_kv_cache_axes;
    // Dynamic present_key/present_value/present_kv outer output name -> axis. Serialized
    // in ORC v1 so arbitrary user Result names survive export_model()/import_model().
    std::unordered_map<std::string, size_t> m_dynamic_kv_cache_output_axes;
    // Legacy single TOTAL_SEQUENCE_LENGTH Parameter name (v0 fallback when
    // m_present_to_total_seq_len_param_names has no entry for an output).
    std::optional<std::string> m_total_seq_len_param_name;
    // present Result name -> its past Parameter name (see find_present_to_past_param_names()).
    std::unordered_map<std::string, std::string> m_present_to_past_param_names;
    // present Result name -> its owning op's TOTAL_SEQUENCE_LENGTH Parameter name.
    std::unordered_map<std::string, std::string> m_present_to_total_seq_len_param_names;
    // present Result name -> constant TOTAL_SEQUENCE_LENGTH when not fed by a Parameter.
    std::unordered_map<std::string, size_t> m_present_to_const_total_seq_len;
    // Per-MLA-op runtime validation descriptors; serialized across export/import.
    std::vector<MLALayerSpec> m_mla_layer_specs;
    // Effective static KV-cache capacity; returned from get_property(NPUW_LLM_MAX_CONTEXT_LEN)
    // since the inner CompiledModel no longer carries this property. Serialized across
    // export_model()/import_model().
    uint32_t m_effective_max_context_len = 0;
    // Effective sliding-window fallback capacity (0 if unconfigured); returned from
    // get_property(NPUW_LLM_SWA_LEN) for the same reason. Serialized across
    // export_model()/import_model().
    uint32_t m_effective_sliding_window_length = 0;
    // Returned from get_property(NPUW_LLM_SWA_HEADROOM); serialized like the two above.
    uint32_t m_effective_sliding_window_headroom = 0;
};

}  // namespace ov::npuw
