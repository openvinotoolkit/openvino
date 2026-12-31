// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <mutex>
#include <optional>
#include <set>

#include "attention.hpp"
#include "base_sync_infer_request.hpp"
#include "common.hpp"
#include "host_flash_attention.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "moe_transformations/moe_transformation.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/openvino.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/runtime/so_ptr.hpp"
#include "openvino/util/mmap_object.hpp"
#include "orc/schema_npuw.hpp"
#include "partitioning/partitioning.hpp"
#include "perf.hpp"
#include "pyramid_attention.hpp"
#include "serialization.hpp"
#include "spatial.hpp"
#include "v1/subgraph_pipeline.hpp"
#include "weights_bank.hpp"
#include "weights_context.hpp"

namespace intel_npu {
class Plugin;
}

namespace ov {
namespace npuw {
class ICompiledModel : public ov::ICompiledModel {
public:
    static std::shared_ptr<ov::npuw::ICompiledModel> create(const std::shared_ptr<ov::Model>& model,
                                                            const std::shared_ptr<const ov::IPlugin>& plugin,
                                                            const ov::AnyMap& properties);
    // True when the stream holds an NPUW blob: a partitioned ORC container or an
    // indicator-headed blob. The stream position is left where it was.
    static bool is_npuw_blob(std::istream& stream);
    // Imports any NPUW blob, routing it to the matching implementation's
    // import_model(). The import counterpart of create().
    static std::shared_ptr<ov::npuw::ICompiledModel> import_model(std::istream& stream,
                                                                  const std::shared_ptr<const ov::IPlugin>& plugin,
                                                                  const ov::AnyMap& properties);
    ICompiledModel(const std::shared_ptr<ov::Model>& model, const std::shared_ptr<const ov::IPlugin>& plugin);
    // For a model whose tensors the caller allocates in the context of another device
    ICompiledModel(const std::shared_ptr<ov::Model>& model,
                   const std::shared_ptr<const ov::IPlugin>& plugin,
                   const ov::SoPtr<ov::IRemoteContext>& context)
        : ov::ICompiledModel(model, plugin, context) {}
};

// Minimum interface consumed by LLMCompiledModel from its sub-compiled models
// (prefill / generate variants / lm_head). CompiledModel implements this in
// production; tests can inject a lightweight mock that only overrides what it
// actually needs.
class ICompiledModel_v0 : public ov::npuw::ICompiledModel {
public:
    ICompiledModel_v0(const std::shared_ptr<ov::Model>& model, const std::shared_ptr<const ov::IPlugin>& plugin)
        : ov::npuw::ICompiledModel(model, plugin) {}

    // Infer-request lifecycle
    virtual std::shared_ptr<IBaseInferRequest> create_base_infer_request() const = 0;
    virtual std::shared_ptr<ov::IAsyncInferRequest> wrap_async_infer_request(
        std::shared_ptr<IBaseInferRequest> internal_request) const = 0;
    virtual std::string submodel_device(std::size_t idx) const = 0;
    virtual std::size_t num_submodels() const = 0;

    // Weights-bank management (model sharing / weightless serialization)
    virtual std::shared_ptr<weights::Bank> get_weights_bank() const = 0;
    virtual void set_weights_bank(std::shared_ptr<weights::Bank> bank) = 0;
    virtual void finalize_weights_bank() = 0;
    virtual void reconstruct_closure() = 0;

    // Serialization
    virtual void serialize(std::ostream& stream, const s11n::CompiledContext& ctx) const = 0;
    // A wrapper that writes the weights bank itself (LLMCompiledModel) calls this on its stages before a full-weight
    // export, so a stage that wrote an unimportable bank reference can tell the user. Nothing to report by default.
    virtual void warn_offline_weights_unimportable() const {}

    virtual ~ICompiledModel_v0() = default;
};

// Forward declarations
class InferRequest;
struct CompiledModelDescTestAccessor;

namespace v1::subgraphs {
class Context;
}

namespace moe {
class MoEExecutor;
}

class CompiledModel : public ov::npuw::ICompiledModel_v0 {
    using DevList = std::vector<std::string>;
    using GetPropertiesMap =
        std::map<std::string, std::tuple<ov::PropertyMutability, std::function<ov::Any(const ::intel_npu::Config&)>>>;

public:
    static constexpr ov::npuw::orc::TypeId kOrcType =
        static_cast<ov::npuw::orc::TypeId>(ov::npuw::orc::schema_npuw::PartitionedModel::ID);
    // Version 1 introduced an explicit META leaf child section for the model's
    // own serialized fields, making the PartitionedModel container fully
    // navigable without schema knowledge.  Version 0 (pre-release only) wrote
    // those fields as raw s11n bytes at the start of the container body.
    static constexpr ov::npuw::orc::Version kOrcVersion = 1u;

    CompiledModel(const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  const ov::AnyMap& properties);
    CompiledModel(const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  const ov::AnyMap& properties,
                  const ov::npuw::v1::subgraphs::PatternRegistry* subgraph_patterns);
    CompiledModel(const std::shared_ptr<ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  const bool serialized);

    void export_model(std::ostream& model) const override;
    // Describes the first subgraph whose weights were banked off-device (compiled without a physical device), that
    // references the bank and now runs on a non-NPU device (failover): the blob names an NPU bank the child cannot
    // resolve. Empty when there is none. Export is not blocked, as for a model compiled on a device.
    std::string offline_weights_failover_warning() const;
    // Logs offline_weights_failover_warning() (if any) through the plugin logger
    void warn_offline_weights_unimportable() const override;
    static std::shared_ptr<CompiledModel> import_model(std::istream& stream,
                                                       const std::shared_ptr<const ov::IPlugin>& plugin,
                                                       const ov::AnyMap& properties);
    static void validate_import_routing_tables(const std::shared_ptr<CompiledModel>& compiled);
    std::shared_ptr<const ov::Model> get_runtime_model() const override;

    void set_property(const ov::AnyMap& properties) override;
    ov::Any get_property(const std::string& name) const override;

    std::shared_ptr<ov::IAsyncInferRequest> create_infer_request() const override;

    // Custom destructor to wait for Delayed
    ~CompiledModel();

    // ICompiledModel_v0 overrides
    std::shared_ptr<IBaseInferRequest> create_base_infer_request() const override;
    std::shared_ptr<ov::IAsyncInferRequest> wrap_async_infer_request(
        std::shared_ptr<IBaseInferRequest> internal_request) const override;
    std::string submodel_device(std::size_t idx) const override;
    std::size_t num_submodels() const override;
    bool attention_dynamic_enabled() const;
    bool attention_no_copy() const;
    std::shared_ptr<weights::Bank> get_weights_bank() const override;
    void set_weights_bank(std::shared_ptr<weights::Bank> bank) override;
    void finalize_weights_bank() override;
    void reconstruct_closure() override;
    void serialize(std::ostream& stream, const s11n::CompiledContext& ctx) const override;

private:
    // FIXME: This class has many friends..
    friend struct CompiledModelDescTestAccessor;
    friend class IBaseInferRequest;
    friend class JustInferRequest;
    friend class UnfoldInferRequest;
    friend class MemAccessSim;
    friend class FuncMemMgr;
    friend class LLMCompiledModel;
    friend class LLMInferRequest;
    friend class moe::MoEExecutor;
    friend class CompiledModelDescSerializationAccess;
    friend class GQACompiledModel;

    bool compile_for_success(std::size_t id, const std::vector<std::string>& devices);
    ov::SoPtr<ov::ICompiledModel> compile_submodel(const std::shared_ptr<ov::Model>& submodel,
                                                   const std::string& device);

    void dump_on_fail(std::size_t id, const std::string& device_to_stry, const char* extra);
    std::string format_subgraph_name(std::size_t id, const std::string& funcall) const;
    void dump_subgraph_model(std::size_t id, const std::string& funcall, const std::string& dump_sub_opt);
    void dump_subgraph_composition(const std::vector<ov::npuw::Subgraph>& orderedSubgraphs) const;

    void report_io() const;

    static std::shared_ptr<CompiledModel> deserialize(std::istream& stream,
                                                      const std::shared_ptr<const ov::IPlugin>& plugin,
                                                      const ov::AnyMap& properties,
                                                      const ov::npuw::s11n::CompiledContext& ctx);
    static std::shared_ptr<CompiledModel> deserialize_orc(std::istream& stream,
                                                          const std::shared_ptr<const ov::IPlugin>& plugin,
                                                          const ov::AnyMap& properties);
    void serialize_orc(std::ostream& stream) const;
    static std::shared_ptr<CompiledModel> deserialize_orc_container(
        std::istream& stream,
        const std::shared_ptr<const ov::IPlugin>& plugin,
        const ov::AnyMap& properties,
        bool require_weights_bank,
        const std::function<std::string(const std::string&)>& decrypt);
    void serialize_orc_container(std::ostream& stream,
                                 bool include_weights_bank,
                                 const std::function<std::string(const std::string&)>& encrypt,
                                 // Nested serializers may need to preserve BF16 metadata
                                 // collected by a parent model (e.g. LLMCompiledModel)
                                 // rather than this object's local snapshot.
                                 const ov::npuw::s11n::BF16Cache* bf16_consts = nullptr) const;
    void ensure_phase0_compatibility() const;

    // This is used for removing too long output tensor names to fix some compilation issues
    // NB: These two methods has nothing to do with this particular class and should be
    // moved elsewhere
    void remove_long_output_names(const std::shared_ptr<ov::Model>& model);
    void fill_empty_tensor_names(const std::shared_ptr<ov::Model>& model);

    std::shared_ptr<const ov::IPlugin> get_npuw_plugin() const;
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

    // API for easily create and manage NPUW infer-requests (promoted to ICompiledModel_v0)

    bool is_read_by_host(const std::size_t idx, const std::size_t cidx) const;
    bool is_host_write_gather_closure(const std::size_t idx, const std::size_t cidx) const;
    bool unpack_required(const std::size_t idx) const;
    bool unpack_required(const std::size_t idx, const std::size_t cidx) const;

    void log_device_dist() const;
    void implement_properties();

    bool should_use_quantized_host_gather(const std::shared_ptr<ov::Model>& model, const ov::AnyMap& properties) const;

    // finalize_weights_bank() promoted to ICompiledModel_v0
    void detach_memory();
    std::string global_mem_device() const;
    // Serialization-only device of a submodel (see the definition); submodel_device() stays the execution device
    std::string target_device(const std::size_t idx) const;
    // Index of a device in NPUW_DEVICES: exact name first (if asked for), then the un-indexed name
    static std::size_t find_device_index(const DevList& devices,
                                         const std::string& device_name,
                                         bool exact_first = true);
    // NPUW_DEVICES index written to the blob for a subgraph
    std::size_t serialization_device_index(const std::size_t idx) const;
    // NPU_PLATFORM of this compile: the per-call value, else the plugin's
    std::string compile_platform() const;
    // Offline compile: the compile target comes from NPU_PLATFORM, not from the "NPU.<id>" label of the candidate, so
    // the first candidate "compiles" even when it names another architecture (NPU.4000 with NPU_PLATFORM=5010). Returns
    // a warning text when `device` names an architecture that differs from `platform`, else an empty string.
    // Only a diagnostic: it never changes which device is recorded.
    static std::string offline_target_warning(const std::string& device, const std::string& platform);
    // True the first time it is called for `device`: the offline-target warning is logged once per device, not once
    // per subgraph (compile_for_success() runs for many subgraphs, possibly concurrently).
    bool first_offline_warning_for(const std::string& device);
    std::string weights_bank_device(const std::size_t idx) const;
    std::string funcall_mem_device(const std::size_t idx) const;

    std::shared_ptr<::intel_npu::OptionsDesc> m_options_desc;
    ::intel_npu::Config m_cfg;
    GetPropertiesMap m_prop_to_opt;
    std::vector<ov::PropertyName> m_all_supported_props;
    ov::AnyMap m_non_npuw_props;

    std::string m_name;
    const bool m_loaded_from_cache;

    using ToSubmodel = std::pair<size_t /* submodel_idx */
                                 ,
                                 size_t /* port_idx     */
                                 >;
    static const constexpr auto NO_LINK = ToSubmodel{-1, -1};

    // In the below vector, index == compiled model's input/output port idex.
    std::vector<ToSubmodel> m_inputs_to_submodels_inputs;
    std::vector<ToSubmodel> m_outputs_to_submodels_outputs;

    std::map<std::size_t, std::vector<ToSubmodel>> m_param_subscribers;

    std::map<std::pair<size_t /*submodel_idx*/, size_t /*node_idx*/>,  // input ("to")
             std::pair<size_t /*submodel_idx*/, size_t /*node_idx*/>>  // output ("from")
        m_submodels_input_to_prev_output;

    DeviceProperties m_meta_devices;

    // set_property() updates m_meta_devices and m_non_npuw_props at runtime, while failsafe
    // fallback compilation, infer request creation, get_property() and export may read them
    // concurrently. m_props_mutex guards both maps and is held only for short map accesses, never
    // while calling into the submodels: failsafe calls back into compile_submodel() under its own
    // lock, so the lock order is m_set_property_mutex -> failsafe lock -> m_props_mutex.
    mutable std::mutex m_props_mutex;
    // Serializes set_property() calls so the submodels and the configs end up with the same values
    std::mutex m_set_property_mutex;
    ov::AnyMap non_npuw_props() const;
    // The NPU_PROFILING_TYPE the submodels use when none was given explicitly
    std::string effective_profiling_type() const;
    // The plugin's values of the reported runtime properties when this model was created, which the
    // submodels were compiled or imported with (see get_plugin_defaults()). Explicit values are in
    // m_non_npuw_props.
    ov::AnyMap m_plugin_defaults_at_creation;

    DevList m_dev_list;

    struct execution_stats {
        float gflops{};
        std::size_t ops{};
    };

    // Shouldn't this be counter instead? There's nothing much to
    // average across compilation processes per model (it's a single
    // process).
    using MS = ov::npuw::perf::metric<ov::npuw::perf::MSec>;
    ov::npuw::perf::Profile<MS> m_profile;

    std::mutex m_offline_warning_mutex;
    std::set<std::string> m_offline_warned_devices;

    void init_profiling();

    struct CompiledModelDesc {
        static constexpr ov::npuw::orc::TypeId kOrcType =
            static_cast<ov::npuw::orc::TypeId>(ov::npuw::orc::schema_npuw::Subgraph::ID);
        // Version 0 is the frozen baseline on the wire. Any further layout
        // changes must be introduced through a new versioned payload.
        static constexpr ov::npuw::orc::Version kOrcVersion = 0u;

        std::set<std::string> devices_to_avoid;
        std::shared_ptr<ov::Model> model;
        ov::SoPtr<ov::ICompiledModel> compiled_model;

        std::optional<std::size_t> replaced_by;

        // NPUW device this subgraph was compiled for (or imported on). Not serialized itself: the blob stores an
        // index into NPUW_DEVICES. Used when the compiled model reports no execution device (off-device compile).
        std::string compile_device;
        // Weights of this subgraph were banked off-device (no execution device at finalize time). Runtime only.
        bool off_device_weights = false;
        // This subgraph was restored from a blob, so compile_device is the selector recorded in it. Runtime only.
        bool device_from_blob = false;

        Subgraph::Gather host_gather;
        Subgraph::QuantUnpackGather quant_unpack_gather;

        bool is_host_read_gather_closure(int64_t closure_id) const;
        bool is_host_read_quantized_gather_closure(int64_t closure_id) const;
        std::optional<ov::npuw::compiled::Spatial> spatial;
        ov::npuw::v1::subgraphs::CompiledPipeline pipeline;

        // Infer requests for MoE expert models with different chunk sizes (if MoE expert state is present)
        // Map: chunk_size -> infer_request
        std::map<size_t, ov::SoPtr<ov::IAsyncInferRequest>> moe_infer_requests;

        // FIXME: This is a 1:1 copy of the ov::npuw::Subgraph structure
        // w.r.t. function calls
        std::size_t param_base = 0;

        std::size_t get_closure_param_id(std::size_t closure_id) const {
            return param_base + closure_id;
        }

        struct Closure {
            std::vector<ov::Tensor> closure;
            std::vector<int64_t> closure_uid;  // Note: value -1 is considered uninitialized
            std::vector<bool> is_remote;
        };

        // Need to wrap closure, since finalize_weights_bank() will
        // asynchronously evaluate weights and put them in closure.
        // Other functions of CompiledModel as well as InferRequest and
        // other entities need to wait for the closure to be populated first
        // (meaning to wait for async weights processing to end).
        ov::npuw::util::Delayed<Closure> closure;

        // NB: closure and lazy_closure are of the same size - to preserve proper indexing.
        //     closure is responsible for host-side tensors (DCOFF, Gather, etc) while
        //     lazy_closure is used for weights sharing and allocating device memory.
        std::vector<weights::LazyTensor> lazy_closure;
        std::vector<ov::Tensor> scales;
        std::vector<ov::Tensor> zerops;

        bool forced_to_fcall = false;

        // Metrics
        execution_stats stat;

        void serialize(ov::npuw::s11n::Stream& stream,
                       const ov::npuw::s11n::ExportWeightsContext& ctx,
                       std::optional<std::size_t> orc_device_index = std::nullopt);
        void deserialize(ov::npuw::s11n::Stream& stream,
                         const ov::npuw::s11n::ImportWeightsContext& ctx,
                         const ov::npuw::s11n::SubmodelDeserializeCtx* submodel_ctx = nullptr);

    private:
        template <typename WeightsCtx>
        void serialize_impl(ov::npuw::s11n::Stream& stream,
                            const WeightsCtx& ctx,
                            std::optional<std::size_t> orc_device_index,
                            const ov::npuw::s11n::SubmodelDeserializeCtx* submodel_ctx);
    };
    std::vector<CompiledModelDesc> m_compiled_submodels;

    std::function<bool(const ov::SoPtr<ov::ITensor>&, const ov::SoPtr<ov::ITensor>&)> m_acc_check;
    std::string m_ref_device;

    execution_stats m_total_stat;

    std::shared_ptr<weights::Bank> m_weights_bank = nullptr;

    std::unordered_map<const void*, std::size_t> m_const_to_offset;
    ov::npuw::s11n::BF16Cache m_bf16_consts;
    ov::npuw::s11n::ImportWeightsContext m_import_weights_ctx;

    std::shared_future<void> m_eval_future;

    static void validate_submodels(const std::vector<CompiledModelDesc>& submodels);

    std::shared_ptr<ov::weight_sharing::Context> m_shared_ctx_ptr;
};

struct CompiledModelDescTestAccessor {
    using SubmodelDesc = CompiledModel::CompiledModelDesc;
    using SubmodelVec = std::vector<CompiledModel::CompiledModelDesc>;

    static SubmodelDesc make() {
        return {};
    }
    static auto& compiled_model(SubmodelDesc& desc) {
        return desc.compiled_model;
    }
    static auto& host_gather(SubmodelDesc& desc) {
        return desc.host_gather;
    }
    static auto& quant_unpack_gather(SubmodelDesc& desc) {
        return desc.quant_unpack_gather;
    }
    static auto& param_base(SubmodelDesc& desc) {
        return desc.param_base;
    }
    static auto& closure(SubmodelDesc& desc) {
        return desc.closure;
    }
    static void validate_submodels(const SubmodelVec& submodels) {
        CompiledModel::validate_submodels(submodels);
    }
};

// Validates that submodel routing indices are in bounds. Runs on both export and import.
// Throws ov::Exception when an index would cause an out-of-bounds vector access
// in bind_global_params / unpack_closure at inference time.
// has_compiled_model: true when a compiled_model was loaded (enables input-bounds checks).
// skip_param_base_bound_check: true when a runtime behavior (e.g. HostFlashAttention) owns the
// function prologue and substitutes its own, differently-shaped compiled model, making the
// generic param_base/closure_size vs n_model_inputs invariant inapplicable.
void validate_submodel_indices(const Subgraph::Gather& host_gather,
                               const Subgraph::QuantUnpackGather& quant_unpack_gather,
                               std::size_t param_base,
                               std::size_t closure_size,
                               bool has_compiled_model,
                               std::size_t n_model_inputs,
                               bool skip_param_base_bound_check = false);

}  // namespace npuw
}  // namespace ov
