// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "intel_gpu/plugin/graph.hpp"
#include "intel_gpu/plugin/plugin.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/icompiled_model.hpp"

namespace ov::intel_gpu {

class CompiledModel : public ov::ICompiledModel {
public:
    using Ptr = std::shared_ptr<CompiledModel>;

    CompiledModel(std::shared_ptr<ov::Model> model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  RemoteContextImpl::Ptr context,
                  const ExecutionConfig& config,
                  ov::internal::WeightSharingCtxPtr weightSharingContext = nullptr);
    CompiledModel(cldnn::BinaryInputBuffer& ib,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  RemoteContextImpl::Ptr context,
                  const ExecutionConfig& config,
                  bool loaded_from_cache,
                  ov::internal::WeightSharingCtxPtr weightSharingContext = nullptr);
    ~CompiledModel() override {
        auto streams_executor = std::dynamic_pointer_cast<ov::threading::IStreamsExecutor>(get_task_executor());
        streams_executor->cpu_reset();
    }

    std::shared_ptr<ov::IAsyncInferRequest> create_infer_request() const override;
    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

    void export_model(std::ostream& model) const override;

    std::shared_ptr<const ov::Model> get_runtime_model() const override;

    ov::Any get_property(const std::string& name) const override;

    // Builds the simplified v1 GPU compatibility descriptor.
    // Format: meta=<ver>;ov=<ov>;desc=[<driver/hw features>]
    static std::string build_runtime_requirements(const cldnn::device_info& info);

    // Single source of truth for the GPU compatibility policy: returns true if the persisted
    // descriptor 'requirements' can run on the device described by 'info'. Shared by import_model()
    // and the ov::compatibility_check property so the two never diverge if the policy changes.
    static bool is_runtime_requirements_compatible(const std::string& requirements, const cldnn::device_info& info);

    // Version of the runtime requirements descriptor persisted in the blob. Bump this whenever
    // build_runtime_requirements() changes (its format or the fields it emits) so the importer
    // can detect and reject descriptors produced by a different build.
    // v2: added the compile-time runtime tag (rt=) to partition OCL/ZE blobs.
    // v3: program_node blob gained the P1-B-S class-level pool flags (pool_class_root, alias_pool_root_uid), written right after share_buffer.
    //     Other serialized changes since v2 that were not accompanied by a bump (per git diff of program_node.cpp since 891ebb895f):
    //     memory_dependencies stored through get_memory_dependencies(), fused-op output layouts stored as a vector, dynamic-quantize
    //     attributes of oneDNN fused primitives. The version only gates blob compatibility; it does not encode the
    //     memory_optimization_mode (not part of the cache key).
    // v4: UIA-2a persists per-node _exec_mode and port_binding_specs, and deterministically rebuilds exec_axis + _storage_graph in program::load().
    // v5: UIA-3a-i persists program_node::output_ports_mask and the program output endpoint table (program::_output_endpoints).
    // v6: UIA-3b unified class admission (storage_graph based, C11 deferral); pool_class_root / alias_pool_root_uid stay serialized as the carrier of
    //     the promoted classes (the central allocation that would replace them is UIA-1c). Blobs of v5 are rejected.
    // v7: the release-internal options enable_concat_holder_pool, enable_dynamic_concat_holder_pool, enable_sum_root_pool,
    //     enable_inorder_lifetime_restrictions, enable_scatter_inplace_nocopy and enable_inplace_conflict_resolution were removed; the serialized
    //     configuration layout changed. Blobs of v6 are rejected.
    static constexpr uint32_t runtime_requirements_version = 7;

    // Magic marker that prefixes the compatibility-descriptor block in the exported blob, letting
    // the importer reject blobs that lack it (e.g. produced by an OpenVINO build predating this
    // feature) instead of misreading their input count. Chosen far larger than any realistic input
    // count so such a blob's first post-cache_mode word can never collide with it ("OVEP_RRQ" in ASCII).
    // [DO NOT CHANGE THIS CONSTANT] changing it breaks import of every previously exported blob.
    static constexpr uint64_t runtime_requirements_magic = 0x4F5645505F525251ULL;

    // Upper bound on descriptor bytes before allocation, independent of memory alignment.
    static constexpr size_t runtime_requirements_max_size = 4096;

    void set_property(const ov::AnyMap& properties) override {
        OPENVINO_THROW_NOT_IMPLEMENTED("It's not possible to set property of an already compiled model. Set property "
                                       "to Core::compile_model during compilation");
    };

    const std::vector<ov::Output<const ov::Node>>& outputs() const override {
        return m_outputs;
    }
    const std::vector<ov::Output<const ov::Node>>& inputs() const override {
        return m_inputs;
    }

    RemoteContextImpl::Ptr get_context_impl() const {
        return m_context;
    }

    // Helper function to return the model name for ITT tracing
    std::string_view get_model_name() const {
        return m_model_name;
    }

    const std::vector<std::shared_ptr<Graph>>& get_graphs() const;
    std::shared_ptr<Graph> get_graph(size_t n) const;

    void release_memory() override;
    void set_backing_tensor(const std::shared_ptr<ov::Tensor>& tensor) {
        _backing_tensor = tensor;
    }

private:
    void export_payload(cldnn::BinaryOutputBuffer& ob) const;

    RemoteContextImpl::Ptr m_context;
    ExecutionConfig m_config;
    std::shared_ptr<ov::threading::ITaskExecutor> m_wait_executor;
    std::string m_model_name;
    std::vector<ov::Output<const ov::Node>> m_inputs;
    std::vector<ov::Output<const ov::Node>> m_outputs;
    // Must outlive m_graphs, whose host-USM buffers can reference this storage.
    std::shared_ptr<ov::Tensor> _backing_tensor;
    std::vector<std::shared_ptr<Graph>> m_graphs;
    bool m_loaded_from_cache;
    std::string m_runtime_requirements;

    // The member m_weight_sharing_context holds the context for weight sharing currently used by cross-plugin sharing.
    // That context consists of the necessary information as source_id, constant_id, and the non-owning view of the source buffer, where the weights are stored.
    // As in the general case the view may not own the underlying storage,
    // the source buffer's must be kept alive by each plugin adhering to the weight-sharing contract.
    // Whenever the plugin is a consumer or the producer of
    // weight-sharing context, the source buffer track held on the plugin side. That means each consumer must retain
    // a strong reference to the source buffer for as long as the imported constant may still be used.
    // m_weight_sharing_source_buffers holds strong references to the source buffers, ensuring they remain valid even if
    // the original weight-sharing producer is destroyed.
    ov::internal::WeightSharingCtxPtr m_weight_sharing_context;
    std::set<std::shared_ptr<ov::AlignedBuffer>> m_weight_sharing_source_buffers;
};

}  // namespace ov::intel_gpu
