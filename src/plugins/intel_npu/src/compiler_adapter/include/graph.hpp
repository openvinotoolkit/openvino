// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Compiler Interface

#pragma once

#include <ze_graph_ext.h>

#include <mutex>

#include "intel_npu/common/command_queue_params.hpp"
#include "intel_npu/common/igraph.hpp"
#include "intel_npu/common/iprofiling_decoder.hpp"
#include "intel_npu/utils/zero/zero_graph_ext_wrappers.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "intel_npu/utils/zero/zero_wrappers.hpp"

namespace intel_npu {

class Graph : public IGraph {
public:
    Graph(const std::shared_ptr<ZeroGraphExtWrappers>& zeGraphExt,
          const std::shared_ptr<ZeroInitStructsHolder>& zeroInitStruct,
          const GraphDescriptor& graphDesc,
          NetworkMetadata metadata,
          std::optional<ov::Tensor> blob,
          const std::optional<std::string>& compatibilityDescriptor = std::nullopt,
          const bool blobIsPersistent = false,
          const std::shared_ptr<IProfilingDecoder>& profilingDecoder = nullptr);

    std::pair<uint64_t, std::optional<std::vector<uint64_t>>> export_blob(std::ostream& stream) const override;

    std::vector<ov::ProfilingInfo> process_profiling_output(const std::vector<uint8_t>& profData) const override;

    bool has_profiling_decoder() const override;

    void set_argument_value(uint32_t id, const void* data) const override;
    void set_argument_value_with_strides(uint32_t id,
                                         const void* data,
                                         const std::vector<size_t>& strides) const override;

    const NetworkMetadata& get_metadata() const override;
    void* get_handle() const override;

    void update_network_name(std::string_view name) override;

    CommandQueueDesc get_command_queue_desc() const override;
    void set_workload_type(const ov::WorkloadType workloadType) override;
    void set_qos(const ov::QoS qos) override;
    ov::QoSInfo get_qos_info() const override;
    void set_model_priority(const ov::hint::Priority modelPriority) override;

    void set_last_submitted_event(const std::shared_ptr<Event>& event, size_t indexOfCommandList) override;
    const std::shared_ptr<Event>& get_last_submitted_event(size_t indexOfCommandList) const override;
    void resize_last_submitted_event(size_t batch) override;
    void set_batch_size(std::size_t batch) override;

    const std::optional<std::size_t> get_batch_size() const override;

    uint32_t get_unique_id() override;
    void set_last_submitted_id(uint32_t id_index) override;
    uint32_t get_last_submitted_id() const override;

    std::optional<bool> is_profiling_blob() const override;

    void evict_memory() override;

    std::optional<std::string_view> get_compatibility_descriptor() const override;

    ~Graph() override;

protected:
    void initialize_impl(const Config& config) override;

    CommandQueueDesc create_command_queue_desc(const CommandQueueParams& commandQueueParams) const;

    bool release_blob(const Config& config);
    std::optional<size_t> determine_batch_size();

    std::shared_ptr<ZeroGraphExtWrappers> _zeGraphExt;

    std::shared_ptr<ZeroInitStructsHolder> _zeroInitStruct;
    // Kept next to the holder, they are what the command queues and the command lists are created on
    std::shared_ptr<IContext> _context;
    std::shared_ptr<IDevice> _device;

    GraphDescriptor _graphDesc;
    NetworkMetadata _metadata;

    // Preserve previous behavior: when shared common queue is disabled and a new queue is created due to a priority
    // change, keep the same workload type to avoid creating a queue with an unexpected workload.
    std::optional<ov::WorkloadType> _workloadType = std::nullopt;
    std::shared_ptr<CommandQueue> _commandQueue = nullptr;

    mutable std::mutex _commandQueueDescMutex;
    CommandQueueDesc _commandQueueDesc;
    std::vector<std::shared_ptr<Event>> _lastSubmittedEvent;

    std::optional<ov::Tensor> _blob;
    std::optional<std::string> _compatibilityDescriptor;

    std::shared_ptr<IProfilingDecoder> _profilingDecoder;

    // In the case of the import path, the blob is released after graph initialization so it can not be any longer
    // exported
    bool _blobIsReleased = false;
    bool _blobIsPersistent = false;

    uint32_t _uniqueId = 0;
    uint32_t _lastSubmittedId = 0;

    /**
     * @brief The batch size used by the corresponding model.
     * @details The attribute contains a value only if the plugin performs the batches splitting operation.
     */
    std::optional<std::size_t> _batchSize = std::nullopt;

    Logger _logger;
};

}  // namespace intel_npu
