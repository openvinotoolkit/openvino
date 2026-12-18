// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <mutex>
#include <optional>
#include <vector>

#include "compiled_model_property_manager.hpp"
#include "intel_npu/common/icompiled_model.hpp"
#include "intel_npu/common/npu.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/so_ptr.hpp"

namespace intel_npu {

class CompiledModel final : public ICompiledModel {
public:
    /**
     * @brief The constructor used by the "Plugin::compile_model" method.
     * @note The compilation step has been placed inside this constructor instead of the originating call. This choice
     * was motivated by the possibility of modifying the I/O identifiers via these passes which could potentially lead
     * to bugs.
     * @param model The IR of the model to be compiled
     * @param plugin Pointer towards the NPU plugin instance
     * @param device Backend specific object through which inference requests can be created
     * @param graph Object holding the graph handle along with distinct fields for metadata
     * @param config Custom configuration object
     * @param batchSize Optional batch size value.
     * @param additionalGraphs Graphs compiled for the other device variants (e.g. other SKUs of the same platform) of
     * an ov::compilation_target. If there are any, `export_model` writes a container holding a complete blob for
     * `graph` and for each of them, unless a raw blob export is requested, which writes `graph` alone. Such a compiled
     * model is never loaded onto the attached device, so it runs no inference: import picks the blob to run.
     */
    CompiledModel(const std::shared_ptr<const ov::Model>& model,
                  const std::shared_ptr<const ov::IPlugin>& plugin,
                  const std::shared_ptr<IEngineDevice>& device,
                  const std::shared_ptr<IGraph>& graph,
                  const Config& config,
                  const ov::AnyMap& properties,
                  const std::optional<int64_t>& batchSize,
                  const std::vector<std::shared_ptr<IGraph>>& additionalGraphs = {});

    CompiledModel(const CompiledModel&) = delete;

    CompiledModel& operator=(const CompiledModel&) = delete;

    ~CompiledModel() override = default;

    std::shared_ptr<ov::IAsyncInferRequest> create_infer_request() const override;

    std::shared_ptr<ov::ISyncInferRequest> create_sync_infer_request() const override;

    void export_model(std::ostream& stream) const override;

    std::shared_ptr<const ov::Model> get_runtime_model() const override;

    void set_property(const ov::AnyMap& properties) override;

    ov::Any get_property(const std::string& name) const override;

    const std::shared_ptr<IGraph>& get_graph() const override;

    void release_memory() override;

private:
    /**
     * @brief Exports the given graph as a complete NPU blob: the compiler payload followed by the metadata, or the
     * compiler payload alone if a raw blob export is requested.
     */
    void export_entry(const std::shared_ptr<IGraph>& graph, std::ostream& stream, const Config& localConfig) const;

    // For special config, stream executors must be set accordingly to ensure correct behavior.
    void configure_stream_executors(ov::streams::Num numStreams,
                                    bool runInferencesSequentially,
                                    bool useSharedExecutors,
                                    uint64_t sharedExecutorsId);

    Logger _logger;

    const std::shared_ptr<IEngineDevice> _device;
    std::shared_ptr<IGraph> _graph;
    std::vector<std::shared_ptr<IGraph>> _additionalGraphs;
    std::optional<int64_t> _batchSize;

    std::unique_ptr<CompiledModelPropertyManager> _propertiesManager;

    std::shared_ptr<ov::threading::ITaskExecutor> _resultExecutor = nullptr;
    mutable std::once_flag _streamExecutorsInitFlag;
};

}  //  namespace intel_npu
