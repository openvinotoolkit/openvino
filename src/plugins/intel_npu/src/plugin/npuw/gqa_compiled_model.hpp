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
#include <variant>
#include <vector>

#include "npuw/compiled_model.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::npuw {

// The tensors of a dynamic-shape GQA request, as data.
//
// The inner model is static, so every dynamic-axis port has two sides: the tensor the
// caller sees, and what stands behind it on the inner request. Each type below is one
// case of that relation and holds exactly the tensors that case needs; what to do about
// a case before or after infer() is computed by the plan_*() functions, which touch
// nothing. GQAInferRequest then carries the plan out.
namespace gqa {

using TensorPtr = ov::SoPtr<ov::ITensor>;

// --- A dynamic-axis input (past_key/past_value/attention bias) as the caller sees it.
// Neither set_tensor() nor get_tensor() was called for it.
struct InputUnset {};
// The caller's own tensor, given to set_tensor().
struct InputFromCaller {
    TensorPtr tensor;
};
// Ours: a tensor with a zero-length dynamic axis, handed out by get_tensor() before any
// set_tensor(), for the caller to size and fill.
struct InputPlaceholder {
    TensorPtr tensor;
};
using InputTensor = std::variant<InputUnset, InputFromCaller, InputPlaceholder>;

// The caller-facing tensor of `input`; empty for InputUnset.
TensorPtr tensor_of(const InputTensor& input);

// --- How such an input gets its static backing on the inner request before infer().
// It already has exactly the static shape: bind it as is. Nothing is copied.
struct BindDirectly {
    TensorPtr tensor;
};
// It is shorter than the capacity, or absent (`source` empty): the inner port is backed
// by a zero-initialized buffer of the static shape, and the prefix is copied into it.
struct CopyIntoPadding {
    TensorPtr source;
};
using InputSyncPlan = std::variant<BindDirectly, CopyIntoPadding>;

// Throws if the tensor does not fit the static port: wrong element type, a wrong
// non-capacity dimension, or longer than the capacity.
InputSyncPlan plan_input_sync(const InputTensor& input,
                              const std::string& name,
                              const ov::element::Type& static_type,
                              const ov::Shape& static_shape,
                              size_t axis);

// --- A dynamic-axis present_key/present_value output as the caller sees it.
// Nothing was bound and nothing was asked for yet.
struct PresentUnpublished {};
// The caller sees the inner request's own static buffer: all of it is valid, or the
// caller asked before the first infer().
struct PresentInnerBuffer {
    TensorPtr tensor;
};
// An NPUW-owned dense tensor holding the valid prefix of the inner buffer.
struct PresentPrivateCopy {
    TensorPtr tensor;
};
// Caller-bound and exactly the static shape: it is the inner request's output tensor.
struct PresentCallerFull {
    TensorPtr tensor;
};
// Caller-bound and shorter than the capacity: the inner request keeps its own buffer.
struct PresentCallerSized {
    TensorPtr tensor;
};
using PresentTensor =
    std::variant<PresentUnpublished, PresentInnerBuffer, PresentPrivateCopy, PresentCallerFull, PresentCallerSized>;

// --- What to do with such an output after infer().
// The inner model already wrote into the caller's tensor. Nothing is copied.
struct LeaveAsIs {};
// The whole capacity is valid: show the inner buffer itself. Nothing is copied.
struct ExposeInnerBuffer {};
// Copy the first `length` positions into the NPUW-owned dense tensor.
struct CopyToPrivate {
    size_t length;
};
// Give the caller's tensor that length, as any dynamic output takes the shape of its
// result, and copy the first `length` positions into it.
struct CopyToCaller {
    TensorPtr tensor;
    size_t length;
};
using PresentRefreshPlan = std::variant<LeaveAsIs, ExposeInnerBuffer, CopyToPrivate, CopyToCaller>;

// How much of a present buffer is valid: max(past length, total_sequence_length), capped
// by the capacity; the whole capacity when neither is known.
size_t valid_present_length(size_t capacity, std::optional<size_t> past_length, std::optional<size_t> total_length);

// `past_length` is the length of the paired past input's caller-facing tensor, if any.
// A caller-bound shorter tensor takes the valid length only when that is known;
// total_sequence_length alone may describe another layer group in models with separate
// sliding/full lengths, so without it the bound length is kept.
PresentRefreshPlan plan_present_refresh(const PresentTensor& present,
                                        size_t capacity,
                                        size_t axis,
                                        std::optional<size_t> past_length,
                                        std::optional<size_t> total_length);

}  // namespace gqa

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
        gqa::InputTensor tensor;
        // The zero-initialized static buffer behind a shorter or absent caller tensor.
        // Created when first needed, released once the caller's tensor is bound directly.
        gqa::TensorPtr padding;
    };
    // A dynamic-axis present output: where it lives on the inner request, the past input
    // it continues (if known), and its tensor.
    struct PresentOutput {
        ov::Output<const ov::Node> inner_port;
        size_t axis = 0;
        ov::Shape static_shape;
        const DynamicInput* past = nullptr;
        gqa::PresentTensor tensor;
    };
    // Every dynamic-axis port by name. Filled once, when the inner request is created.
    mutable std::unordered_map<std::string, DynamicInput> m_dynamic_inputs;
    mutable std::unordered_map<std::string, PresentOutput> m_present_outputs;
    // Inner port of the GQA op's TOTAL_SEQUENCE_LENGTH Parameter, if resolved.
    mutable std::optional<ov::Output<const ov::Node>> m_total_seq_len_inner_port;

    void init_dynamic_ports_locked() const;
    // Reads the live TOTAL_SEQUENCE_LENGTH Parameter value; see gqa_compiled_model.cpp.
    std::optional<size_t> read_total_sequence_length_locked() const;
    void refresh_present_tensors_locked() const;
    // Copies each dynamic-axis input into the inner request's static buffer right before
    // infer(). No-op for ports already aliased.
    void sync_dynamic_kv_cache_tensors_locked() const;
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
    static constexpr ov::npuw::orc::Version kOrcVersion = 0u;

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
                     std::unordered_map<std::string, std::string> present_to_past_param_names);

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
    // TOTAL_SEQUENCE_LENGTH Parameter name, if resolved. Used to compute an accurate
    // present_key/present_value length instead of mirroring past_key/past_value's own
    // (stale) length. Derived from the real model on first compile and serialized across
    // export_model()/import_model() -- NOT re-derivable from m_outer_model on import,
    // since the import path's outer_model is a dummy carcass with no real GQA ops.
    std::optional<std::string> m_total_seq_len_param_name;
    // present_key/present_value outer Result name -> its past_key/past_value Parameter
    // name (see find_present_to_past_param_names()). Same as above: derived once from the
    // real model, serialized, and passed through on import rather than re-derived.
    std::unordered_map<std::string, std::string> m_present_to_past_param_names;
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
