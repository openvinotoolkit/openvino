// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vm_runtime/npu_vm_runtime.hpp"

#include <ze_command_queue_npu_ext.h>
#include <ze_graph_ext.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <openvino/core/except.hpp>
#include <openvino/core/layout.hpp>
#include <type_traits>
#include <utility>
#include <vector>

#include "intel_npu/config/config.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "npu_bytecode_utils/logger.hpp"
#include "openvino/zero_api.hpp"
#include "utils/network_metadata.hpp"
#include "utils/parameters.hpp"
#include "vm_runtime/virtual_machine.h"

namespace intel_npu::vm {

namespace {
constexpr uint32_t MAX_COMMAND_QUEUE_PRIORITIES = 3;

bool isValidQueuePriority(ze_command_queue_priority_t priority) {
    return static_cast<uint32_t>(priority) < MAX_COMMAND_QUEUE_PRIORITIES;
}

std::pair<npu_vm_batch_mode, uint64_t> getBatchMode(const NetworkMetadata& metadata) {
    uint64_t batchSize = 1;
    npu_vm_batch_mode batchMode = npu_vm_batch_mode_none;
    auto updateBatchMode = [&](const auto& descriptors) {
        for (const auto& descriptor : descriptors) {
            if (!descriptor.shapeFromIRModel.has_value()) {
                continue;
            }

            const auto& shape = descriptor.shapeFromIRModel.value();
            if (!descriptor.layout.empty()) {
                const ov::Layout layout(descriptor.layout);
                if (!ov::layout::has_batch(layout)) {
                    continue;
                }
                const auto batchIndex = ov::layout::batch_idx(layout);

                const auto& batchDim = shape[batchIndex];
                if (batchDim.is_dynamic()) {
                    return true;
                }
                if (batchDim.get_length() > 1) {
                    batchMode = npu_vm_batch_mode_static;
                    batchSize = std::max(batchSize, static_cast<uint64_t>(batchDim.get_length()));
                }
            }
        }
        return false;
    };

    if (updateBatchMode(metadata.inputs) || updateBatchMode(metadata.outputs)) {
        return {npu_vm_batch_mode_dynamic, std::numeric_limits<uint64_t>::max()};
    }

    return {batchMode, batchSize};
}

void collectMemRefHandles(Span<MemRef> memRefs, std::vector<npu_vm_runtime_mem_ref_handle_t>& handles) {
    handles.clear();
    handles.reserve(memRefs.size());
    for (auto& memRef : memRefs) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        handles.push_back(reinterpret_cast<npu_vm_runtime_mem_ref_handle_t>(&memRef));
    }
}

class RuntimeImpl;

class ExecutionContextImpl final : public IExecutionContext {
public:
    ExecutionContextImpl(std::shared_ptr<RuntimeImpl> runtime, npu_vm_engine* engine)
        : _runtime(std::move(runtime)),
          _engine(engine) {}

    ~ExecutionContextImpl() override {
        if (_engine != nullptr) {
            if (npu_vm_destroy_engine(_engine) != NPU_VM_SUCCESS) {
                NPU_VM_LOG_ERROR("Failed to destroy VM engine");
            }
            _engine = nullptr;
        }
    }

    ExecutionContextImpl(const ExecutionContextImpl&) = delete;
    ExecutionContextImpl& operator=(const ExecutionContextImpl&) = delete;

    void predictOutputShape(Span<MemRef> inputs, Span<MemRef> outputs) override {
        OPENVINO_ASSERT(_engine != nullptr, "ExecutionContext is not initialized");

        collectMemRefHandles(inputs, _inputHandles);
        collectMemRefHandles(outputs, _outputHandles);

        npu_vm_runtime_predict_output_shape_params_t2 params = {};
        params.pInputs = _inputHandles.data();
        params.numOfInputs = static_cast<uint32_t>(_inputHandles.size());
        params.pOutputs = _outputHandles.data();
        params.numOfOutputs = static_cast<uint32_t>(_outputHandles.size());
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        params.executionContext = reinterpret_cast<npu_vm_runtime_execution_context_handle_t>(_engine);

        // The execution context state is intentionally preserved here because it will be reset when execute() runs.
        const auto resetResult = npu_vm_reset_state(_engine, /*resetExecutionContext=*/false);
        OPENVINO_ASSERT(resetResult == NPU_VM_SUCCESS,
                        "Failed to reset VM engine state before output shape prediction, error code: ",
                        resetResult);
        const auto predictResult = npu_vm_predict_output_shape(_engine, &params);
        OPENVINO_ASSERT(predictResult == NPU_VM_SUCCESS,
                        "VM output shape prediction failed, error code: ",
                        predictResult);
    }

    void execute(Span<MemRef> inputs,
                 Span<MemRef> outputs,
                 ze_command_queue_handle_t commandQueue,
                 const QueueConfigUpdate& queueConfig) override;

    void hostSync() override {
        OPENVINO_ASSERT(_engine != nullptr, "ExecutionContext is not initialized");

        const auto result = npu_vm_host_sync(_engine);
        OPENVINO_ASSERT(result == NPU_VM_SUCCESS, "VM host sync failed, error code: ", result);
    }

private:
    std::shared_ptr<RuntimeImpl> _runtime;
    npu_vm_engine* _engine = nullptr;
    std::vector<npu_vm_runtime_mem_ref_handle_t> _inputHandles;
    std::vector<npu_vm_runtime_mem_ref_handle_t> _outputHandles;
};

class RuntimeImpl final : public IRuntime, public std::enable_shared_from_this<RuntimeImpl> {
public:
    RuntimeImpl(Span<const uint8_t> blob, const RuntimeConfig& config) {
        OPENVINO_ASSERT(!blob.empty() && blob.data() != nullptr, "Bytecode blob must not be empty");
        OPENVINO_ASSERT(blob.size() <= std::numeric_limits<uint32_t>::max(),
                        "Bytecode blob size exceeds 32-bit limit: ",
                        blob.size());
        OPENVINO_ASSERT(isValidQueuePriority(config.queuePriority),
                        "Invalid queue priority value: ",
                        static_cast<uint32_t>(config.queuePriority));

        _commandQueues.resize(MAX_COMMAND_QUEUE_PRIORITIES, nullptr);
        _commandQueueDesc.priority = config.queuePriority;
        _commandQueueDesc.workload_type = config.workloadType;
        _commandQueueDesc.option_flags = config.queueOptions;

        const auto parseResult = npu_vm_parse_module(blob.data(), static_cast<uint32_t>(blob.size()), &_module);
        OPENVINO_ASSERT(parseResult == NPU_VM_SUCCESS && _module != nullptr,
                        "Failed to parse NPU bytecode module, error code: ",
                        parseResult);

        auto parsedMetadata = getNetworkMetadata(_module);
        if (parsedMetadata.has_value()) {
            const auto& meta = parsedMetadata.value();
            if (meta.numCmdLists == 0 || (meta.inputs.size() + meta.outputs.size()) == 0) {
                npu_vm_destroy_module(_module);
                _module = nullptr;
                OPENVINO_THROW("Metadata section is present but contains invalid data (numCmdLists or inputs/outputs)");
            }
            _numSubGraphs = static_cast<uint32_t>(meta.numCmdLists);
            _numGraphArgs = static_cast<uint32_t>(meta.inputs.size() + meta.outputs.size());
            const auto [batchMode, batchSize] = getBatchMode(meta);
            _batchMode = batchMode;
            _batchSize = batchSize;
            _metadata = std::move(parsedMetadata);
        } else {
            NPU_VM_LOG_WARN("Bytecode blob does not contain metadata section. Set conservatively "
                            "numGraphArgs=2 and numSubGraphs=1 to allow for basic functionality.");
            // If metadata is missing, assume a single subgraph with at least one input and one output.
            _numSubGraphs = 1;
            _numGraphArgs = 2;
            _batchMode = npu_vm_batch_mode_none;
            _batchSize = 1;
        }
    }

    ~RuntimeImpl() override {
        if (_module != nullptr) {
            if (npu_vm_destroy_module(_module) != NPU_VM_SUCCESS) {
                NPU_VM_LOG_ERROR("Failed to destroy module");
            }
            _module = nullptr;
        }

        for (auto& queue : _commandQueues) {
            if (queue != nullptr) {
                const auto result = ::intel_npu::zeCommandQueueDestroy(queue);
                if (result != ZE_RESULT_SUCCESS) {
                    NPU_VM_LOG_ERROR("Failed to destroy command queue: {}", result);
                }
                queue = nullptr;
            }
        }
    }

    RuntimeImpl(const RuntimeImpl&) = delete;
    RuntimeImpl& operator=(const RuntimeImpl&) = delete;

    const std::optional<NetworkMetadata>& metadata() const noexcept override {
        return _metadata;
    }

    uint32_t numSubGraphs() const noexcept override {
        return _numSubGraphs;
    }

    uint32_t numGraphArgs() const noexcept override {
        return _numGraphArgs;
    }

    std::shared_ptr<IExecutionContext> createExecutionContext(const ExecutionContextConfig& config) override {
        OPENVINO_ASSERT(_module != nullptr, "VM runtime is not initialized");
        OPENVINO_ASSERT(config.context != nullptr && config.device != nullptr,
                        "ExecutionContextConfig requires non-null Level Zero context and device");

        ze_command_queue_handle_t initialQueue = config.commandQueue;
        {
            std::lock_guard<std::mutex> lock(_mutex);
            _device = config.device;
            _context = config.context;
            _commandQueueDdiTableExt = config.commandQueueDdiTableExt;

            if (initialQueue == nullptr) {
                if (_commandQueue == nullptr) {
                    ze_command_queue_handle_t createdQueue = nullptr;
                    const auto result = createCmdQueueLocked(&createdQueue);
                    OPENVINO_ASSERT(result == ZE_RESULT_SUCCESS,
                                    "Failed to create internal VM command queue, ze_result_t: ",
                                    result);
                    _commandQueues[static_cast<uint32_t>(_commandQueueDesc.priority)] = createdQueue;
                    _commandQueue = createdQueue;
                }
                initialQueue = _commandQueue;
            }
        }

        bool counterBasedEventSupported = false;
        // The counter based event is supported only on Windows platform for now.
        // Once all function calls are replaced with openvino::zero_loader functions,
        // the counter based event will be supported on Linux platform as well.
        if (config.graphDdiTableExt != nullptr && config.graphDdiTableExt->pfnCompilerIsOptionSupported != nullptr) {
            counterBasedEventSupported =
                config.graphDdiTableExt->pfnCompilerIsOptionSupported(config.device,
                                                                      ZE_NPU_DRIVER_OPTIONS,
                                                                      "COUNTER_BASED_EVENTS",
                                                                      nullptr) == ZE_RESULT_SUCCESS;
        }

#if defined(NPU_PLUGIN_DEVELOPER_BUILD)
        const char* envVar = std::getenv("NPU_VM_RUNTIME_DISABLE_COUNTER_BASED_EVENT");
        if (envVar != nullptr && counterBasedEventSupported) {
            counterBasedEventSupported = !::intel_npu::OptionParser<bool>::parse(envVar);
        }
#endif

        npu_vm_engine* engine = nullptr;
        const auto newEngineResult = npu_vm_new_engine(&engine);
        OPENVINO_ASSERT(newEngineResult == NPU_VM_SUCCESS && engine != nullptr,
                        "Failed to create VM engine, error code: ",
                        newEngineResult);

        npu_vm_module_load_params moduleLoadParams = {};
        moduleLoadParams.concurrentJobCount = 1;
        // Guard against legacy metadata with numStreams == 0; valid values are 1 (single tile) or >1 (multi-tile).
        if (_metadata.has_value() && _metadata->numStreams != 0) {
            ze_device_properties_t deviceProperties{};
            ::intel_npu::zeDeviceGetProperties(config.device, &deviceProperties);
            if (deviceProperties.numSlices > 1 && _metadata->numStreams == 1) {
                moduleLoadParams.concurrentJobCount = deviceProperties.numSlices;
                NPU_VM_LOG_INFO("Concurrent job count: {}", moduleLoadParams.concurrentJobCount);
            }
        }

        npu_vm_runtime_create_execution_context_params_t loadCtxParams = {};
        loadCtxParams.ctx = config.context;
        loadCtxParams.device = config.device;
        loadCtxParams.commandQueue = initialQueue;
        loadCtxParams.graphDdiTableExt = config.graphDdiTableExt;
        loadCtxParams.commandQueueDdiTableExt = config.commandQueueDdiTableExt;

        moduleLoadParams.create_execution_context_params = &loadCtxParams;
        moduleLoadParams.internalCommandQueue = (config.commandQueue == nullptr);
        moduleLoadParams.counterBasedEventSupported = counterBasedEventSupported;
        moduleLoadParams.batchMode = _batchMode;
        moduleLoadParams.batchSize = _batchSize;

        const auto loadResult = npu_vm_load_module(engine, &moduleLoadParams, _module);
        if (loadResult != NPU_VM_SUCCESS) {
            npu_vm_destroy_engine(engine);
            OPENVINO_THROW("Failed to load VM module into engine, error code: ", loadResult);
        }

        return std::make_shared<ExecutionContextImpl>(shared_from_this(), engine);
    }

    ze_command_queue_handle_t resolveInternalCmdQueue(const QueueConfigUpdate& update) {
        std::lock_guard<std::mutex> lock(_mutex);

        ze_command_queue_priority_t targetPriority = _commandQueueDesc.priority;
        ze_command_queue_workload_type_t targetWorkload = _commandQueueDesc.workload_type;

        if (update.queuePriority.has_value()) {
            OPENVINO_ASSERT(isValidQueuePriority(update.queuePriority.value()),
                            "Invalid queue priority value: ",
                            static_cast<uint32_t>(update.queuePriority.value()));
            targetPriority = update.queuePriority.value();
        }
        if (update.workloadType.has_value()) {
            targetWorkload = update.workloadType.value();
        }

        if (targetPriority != _commandQueueDesc.priority) {
            const auto priorityIndex = static_cast<uint32_t>(targetPriority);
            const auto previousPriority = _commandQueueDesc.priority;
            _commandQueueDesc.priority = targetPriority;
            if (_commandQueues[priorityIndex] != nullptr) {
                _commandQueue = _commandQueues[priorityIndex];
            } else {
                ze_command_queue_handle_t createdQueue = nullptr;
                const auto result = createCmdQueueLocked(&createdQueue);
                if (result != ZE_RESULT_SUCCESS) {
                    _commandQueueDesc.priority = previousPriority;
                    OPENVINO_THROW("Failed to create internal VM command queue, ze_result_t: ", result);
                }
                _commandQueues[priorityIndex] = createdQueue;
                _commandQueue = createdQueue;
            }
        }

        OPENVINO_ASSERT(_commandQueue != nullptr, "Internal VM command queue is not initialized");

        if (targetWorkload != _commandQueueDesc.workload_type) {
            OPENVINO_ASSERT(
                _commandQueueDdiTableExt != nullptr && _commandQueueDdiTableExt->pfnSetWorkloadType != nullptr,
                "pfnSetWorkloadType is not supported");
            const auto result = _commandQueueDdiTableExt->pfnSetWorkloadType(_commandQueue, targetWorkload);
            OPENVINO_ASSERT(result == ZE_RESULT_SUCCESS,
                            "Failed to set internal VM command queue workload type, ze_result_t: ",
                            result);
            _commandQueueDesc.workload_type = targetWorkload;
        }

        return _commandQueue;
    }

private:
    ze_result_t createCmdQueueLocked(ze_command_queue_handle_t* outQueue) {
        if (_context == nullptr || _device == nullptr) {
            return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
        }

        if (_commandQueueDesc.workload_type != ZE_WORKLOAD_TYPE_DEFAULT) {
            if (_commandQueueDdiTableExt == nullptr || _commandQueueDdiTableExt->pfnSetWorkloadType == nullptr) {
                return ZE_RESULT_ERROR_INVALID_NULL_POINTER;
            }
        }

        const auto groupOrdinal =
            intel_npu::zeroUtils::findCommandQueueGroupOrdinal(_device, ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE);

        ze_command_queue_desc_t zeQueueDesc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                                               nullptr,
                                               groupOrdinal,
                                               0,
                                               0,
                                               ZE_COMMAND_QUEUE_MODE_DEFAULT,
                                               _commandQueueDesc.priority};
        ze_command_queue_desc_npu_ext_2_t npuQueueDesc = {};

        if (_commandQueueDesc.option_flags != 0) {
            npuQueueDesc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT_2;
            npuQueueDesc.options = _commandQueueDesc.option_flags;
            zeQueueDesc.pNext = &npuQueueDesc;
        }

        const auto result = ::intel_npu::zeCommandQueueCreate(_context, _device, &zeQueueDesc, outQueue);
        if (result != ZE_RESULT_SUCCESS) {
            return result;
        }

        if (_commandQueueDesc.workload_type != ZE_WORKLOAD_TYPE_DEFAULT) {
            const auto workloadResult =
                _commandQueueDdiTableExt->pfnSetWorkloadType(*outQueue, _commandQueueDesc.workload_type);
            if (workloadResult != ZE_RESULT_SUCCESS) {
                ::intel_npu::zeCommandQueueDestroy(*outQueue);
                *outQueue = nullptr;
                return workloadResult;
            }
        }

        return ZE_RESULT_SUCCESS;
    }

    std::optional<NetworkMetadata> _metadata;
    uint32_t _numSubGraphs = 1;
    uint32_t _numGraphArgs = 2;
    npu_vm_module* _module = nullptr;

    // Level Zero handles used when creating internal command queues.
    ze_device_handle_t _device = nullptr;
    ze_context_handle_t _context = nullptr;
    npu_vm_command_queue_desc _commandQueueDesc = {};
    ze_command_queue_handle_t _commandQueue = nullptr;
    std::vector<ze_command_queue_handle_t> _commandQueues;
    ze_command_queue_npu_dditable_ext_t* _commandQueueDdiTableExt = nullptr;

    npu_vm_batch_mode _batchMode = npu_vm_batch_mode_none;
    uint64_t _batchSize = 1;
    std::mutex _mutex;
};

void ExecutionContextImpl::execute(Span<MemRef> inputs,
                                   Span<MemRef> outputs,
                                   ze_command_queue_handle_t commandQueue,
                                   const QueueConfigUpdate& queueConfig) {
    OPENVINO_ASSERT(_engine != nullptr && _runtime != nullptr, "ExecutionContext is not initialized");

    const ze_command_queue_handle_t effectiveQueue =
        (commandQueue != nullptr) ? commandQueue : _runtime->resolveInternalCmdQueue(queueConfig);

    collectMemRefHandles(inputs, _inputHandles);
    collectMemRefHandles(outputs, _outputHandles);

    npu_vm_runtime_execute_params2_t params = {};
    params.commandQueue = effectiveQueue;
    params.pInputs = _inputHandles.data();
    params.numOfInputs = static_cast<uint32_t>(_inputHandles.size());
    params.pOutputs = _outputHandles.data();
    params.numOfOutputs = static_cast<uint32_t>(_outputHandles.size());
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    params.executionContext = reinterpret_cast<npu_vm_runtime_execution_context_handle_t>(_engine);

    const bool recordingRequired = npu_vm_host_code_execution_required(_engine, &params);
    if (recordingRequired) {
        const auto resetResult = npu_vm_reset_state(_engine, /*resetExecutionContext=*/true);
        OPENVINO_ASSERT(resetResult == NPU_VM_SUCCESS,
                        "Failed to reset VM engine state before inference, error code: ",
                        resetResult);
        const auto inferResult = npu_vm_infer2(_engine, &params);
        OPENVINO_ASSERT(inferResult == NPU_VM_SUCCESS, "VM inference failed, error code: ", inferResult);
        for (auto& memRef : inputs) {
            memRef.resetDirtyBits();
        }
        for (auto& memRef : outputs) {
            memRef.resetDirtyBits();
        }
    } else {
        const auto submitResult = npu_vm_submit_recorded_command_lists(_engine, &params);
        OPENVINO_ASSERT(submitResult == NPU_VM_SUCCESS,
                        "Failed to submit recorded VM command lists, error code: ",
                        submitResult);
    }
}

}  // namespace
}  // namespace intel_npu::vm

#if defined(_WIN32)
#    define NPU_VM_RUNTIME_APIEXPORT __declspec(dllexport)
#else
#    define NPU_VM_RUNTIME_APIEXPORT __attribute__((visibility("default")))
#endif

extern "C" NPU_VM_RUNTIME_APIEXPORT void create_npu_vm_runtime(intel_npu::vm::Span<const uint8_t> blob,
                                                               const intel_npu::vm::RuntimeConfig& config,
                                                               std::shared_ptr<intel_npu::vm::IRuntime>& out) {
    out = std::make_shared<intel_npu::vm::RuntimeImpl>(blob, config);
}

static_assert(std::is_same_v<decltype(&create_npu_vm_runtime), intel_npu::vm::CreateRuntimeFn>,
              "create_npu_vm_runtime signature must match intel_npu::vm::CreateRuntimeFn");
