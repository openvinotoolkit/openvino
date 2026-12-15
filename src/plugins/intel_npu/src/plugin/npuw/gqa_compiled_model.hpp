// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
    static void zero_kv_cache_range(const ov::SoPtr<ov::ITensor>& dst, size_t axis, size_t start_idx, size_t end_idx);
    void ensure_inner_request_locked() const;
    const ov::Output<const ov::Node>& map_port_locked(const ov::Output<const ov::Node>& port) const;

    std::shared_ptr<const GQACompiledModel> m_compiled_model;
    mutable std::mutex m_mutex;
    mutable std::shared_ptr<ov::IAsyncInferRequest> m_inner_request;
    mutable std::unordered_map<const ov::Node*, size_t> m_outer_input_indices;
    mutable std::unordered_map<const ov::Node*, size_t> m_outer_output_indices;
    mutable std::unordered_map<std::string, size_t> m_outer_input_indices_by_name;
    mutable std::unordered_map<std::string, size_t> m_outer_output_indices_by_name;
    // Outer-facing tensor for dynamic KV-cache/attention-bias ports, keyed by port name.
    mutable std::unordered_map<std::string, ov::SoPtr<ov::ITensor>> m_dynamic_kv_cache_tensors;
    // Static-capacity fallback buffers, allocated only when inference needs padding.
    // Released when a full-capacity caller tensor replaces the fallback.
    mutable std::unordered_map<std::string, ov::SoPtr<ov::ITensor>> m_dynamic_kv_cache_private_buffers;
    // Valid sequence length copied into each private buffer on the previous infer() call;
    // used to zero only the stale [src_len, dirty_len) tail when src_len shrinks.
    mutable std::unordered_map<std::string, size_t> m_dynamic_kv_cache_private_dirty_lens;
    // Outer-facing tensors for dynamic present_key/present_value outputs; allocated
    // lazily and refreshed from the inner static buffer after every infer().
    mutable std::unordered_map<std::string, ov::SoPtr<ov::ITensor>> m_dynamic_kv_cache_output_tensors;
    // Names currently aliased directly onto the inner tensor (no copy needed because the
    // whole buffer is valid); never set_shape() these.
    mutable std::unordered_set<std::string> m_dynamic_kv_cache_output_aliased;
    // Present-output names the caller explicitly set_tensor()'d with a tensor of exactly
    // the compiled capacity (forwarded straight to the inner request -- see
    // set_tensor()); refresh_present_tensors_locked() must not republish a
    // separately-copied valid prefix under these names.
    mutable std::unordered_set<std::string> m_dynamic_kv_cache_output_externally_set;
    // Present-output names the caller set_tensor()'d with a tensor shorter than the
    // compiled capacity. The inner request keeps its own static buffer; the caller's
    // tensor is filled from it after every infer().
    mutable std::unordered_set<std::string> m_dynamic_kv_cache_output_caller_sized;

    ov::SoPtr<ov::ITensor> get_present_tensor_locked(const std::string& name) const;
    // Reads the live value of a specific TOTAL_SEQUENCE_LENGTH Parameter; see gqa_compiled_model.cpp.
    std::optional<size_t> read_total_sequence_length_locked(const std::string& param_name) const;
    void refresh_present_tensors_locked() const;
    // Copies each dynamic-axis input into the inner request's static buffer right before
    // infer(). No-op for ports already aliased.
    void sync_dynamic_kv_cache_tensors_locked() const;
    // Rejects runtime total_sequence_length values that exceed the compiled static KV
    // capacity of non-rolling caches.
    void validate_total_sequence_length_capacity_locked() const;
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

    // Maps each present_key/present_value Result's name to its past_key/past_value
    // Parameter's name, derived from each GQA op's own graph connections (not string
    // rewriting, which breaks for dot-style naming). Exposed for testing.
    static std::unordered_map<std::string, std::string> find_present_to_past_param_names(
        const std::shared_ptr<const ov::Model>& model);

    // Maps each present_key/present_value Result's name to its owning GQA op's
    // TOTAL_SEQUENCE_LENGTH Parameter's name. Exposed for testing.
    static std::unordered_map<std::string, std::string> find_present_to_total_seq_len_param_names(
        const std::shared_ptr<const ov::Model>& model);

    // Collects present_key/present_value Result names owned by rolling
    // (sliding_window_cache=true) GQA ops. Exposed for testing.
    static std::unordered_set<std::string> find_rolling_kv_cache_output_names(
        const std::shared_ptr<const ov::Model>& model);

    // Exposed for testing ORC export/import round-trip of per-present/per-layer metadata.
    const std::unordered_map<std::string, std::string>& present_to_total_seq_len_param_names() const {
        return m_present_to_total_seq_len_param_names;
    }
    const std::unordered_set<std::string>& rolling_kv_cache_output_names() const {
        return m_rolling_kv_cache_outputs;
    }
    const std::unordered_set<std::string>& rolling_kv_cache_input_names() const {
        return m_rolling_kv_cache_inputs;
    }
    const std::unordered_map<std::string, uint64_t>& total_seq_len_max_capacities() const {
        return m_total_seq_len_max_capacities;
    }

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
        // Rolling (sliding_window_cache=true) past KV Parameter names & present Result names.
        std::unordered_set<std::string> rolling_kv_cache_inputs;
        std::unordered_set<std::string> rolling_kv_cache_outputs;
        // Resolved scalar TOTAL_SEQUENCE_LENGTH Parameter name -> minimum compiled static
        // KV capacity across non-rolling GQA ops consuming it.
        std::unordered_map<std::string, uint64_t> total_seq_len_max_capacities;
    };

    static PreparedState prepare(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& properties);

    GQACompiledModel(PreparedState prepared,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     CompiledModelFactory factory);

    // Used by import_model() to reconstruct a GQACompiledModel from a deserialized inner
    // compiled model. total_seq_len_param_name/present_to_past_param_names are passed in
    // (not re-derived from outer_model): on import, outer_model is a dummy carcass with
    // no actual GroupQueryAttention ops, so the graph-walking find_*() helpers would
    // silently find nothing.
    GQACompiledModel(const std::shared_ptr<ov::Model>& outer_model,
                     const std::shared_ptr<const ov::IPlugin>& plugin,
                     std::shared_ptr<ov::npuw::ICompiledModel> inner_compiled_model,
                     std::unordered_map<std::string, size_t> dynamic_kv_cache_axes,
                     uint32_t effective_max_context_len,
                     uint32_t effective_sliding_window_length,
                     uint32_t effective_sliding_window_headroom,
                     std::optional<std::string> total_seq_len_param_name,
                     std::unordered_map<std::string, std::string> present_to_past_param_names,
                     std::unordered_map<std::string, std::string> present_to_total_seq_len_param_names,
                     std::unordered_set<std::string> rolling_kv_cache_outputs,
                     std::unordered_set<std::string> rolling_kv_cache_inputs,
                     std::unordered_map<std::string, uint64_t> total_seq_len_max_capacities,
                     bool imported_v0_meta);

    bool needs_v1_meta() const;
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

    friend class GQAInferRequest;

    std::shared_ptr<ov::npuw::ICompiledModel> m_inner_compiled_model;
    // The outer-facing model (as seen by the caller, pre-reshape-to-static). Returned
    // as-is from get_runtime_model(); callers care about the outer contract.
    std::shared_ptr<const ov::Model> m_outer_model;
    std::unordered_map<std::string, size_t> m_dynamic_kv_cache_axes;
    // present_key/present_value outer output name -> axis. Not serialized: cheaply
    // re-derivable from the outer output ports on both compile and import paths.
    std::unordered_map<std::string, size_t> m_dynamic_kv_cache_output_axes;
    // Legacy fallback TOTAL_SEQUENCE_LENGTH Parameter name (from the first valid GQA op).
    // Used when m_present_to_total_seq_len_param_names has no entry (e.g. v0 blobs).
    // Derived from the real model on first compile and serialized across
    // export_model()/import_model() -- NOT re-derivable from m_outer_model on import,
    // since the import path's outer_model is a dummy carcass with no real GQA ops.
    std::optional<std::string> m_total_seq_len_param_name;
    // present_key/present_value outer Result name -> its past_key/past_value Parameter
    // name (see find_present_to_past_param_names()). Same as above: derived once from the
    // real model, serialized, and passed through on import rather than re-derived.
    std::unordered_map<std::string, std::string> m_present_to_past_param_names;
    // present_key/present_value outer Result name -> its owning GQA op's
    // TOTAL_SEQUENCE_LENGTH Parameter name. Serialized in ORC v1+ when needed.
    std::unordered_map<std::string, std::string> m_present_to_total_seq_len_param_names;
    // present_key/present_value outer Result names owned by rolling
    // (sliding_window_cache=true) GQA ops whose logical total_sequence_length can
    // legitimately exceed physical ring capacity. Serialized in ORC v1+ when needed.
    std::unordered_set<std::string> m_rolling_kv_cache_outputs;
    // past_key/past_value Parameter names owned by rolling (sliding_window_cache=true)
    // GQA ops whose runtime ring length must exactly match compiled capacity.
    std::unordered_set<std::string> m_rolling_kv_cache_inputs;
    // Resolved scalar TOTAL_SEQUENCE_LENGTH Parameter name -> minimum compiled static KV
    // capacity across non-rolling GQA ops consuming it. Discovered directly from GQA ops
    // (independently of output publication) and serialized in ORC v1+ when needed.
    std::unordered_map<std::string, uint64_t> m_total_seq_len_max_capacities;
    // True when reconstructed from a legacy ORC v0 blob (which lacked v1 rolling-cache
    // and per-layer capacity metadata); preserves old-v0 behavior without guessing.
    bool m_imported_v0_meta = false;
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
