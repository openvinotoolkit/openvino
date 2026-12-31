// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vm_runtime/npu_vm_runtime.hpp"
#include "intel_npu/config/config.hpp"
#include "npu_bytecode_utils/logger.hpp"
#include "npu_bytecode_utils/network_description.hpp"
#include "utils/network_metadata.hpp"
#include "utils/parameters.hpp"
#include "vm_runtime/virtual_machine.h"

#include <ze_command_queue_npu_ext.h>
#include <openvino/core/layout.hpp>

#include <intel_npu/utils/zero/iext_tables.hpp>
#include <intel_npu/utils/zero/zero_utils.hpp>
#include <intel_npu/utils/zero/zero_wrappers.hpp>
#include <openvino/zero_api.hpp>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <utility>
#include <vector>

namespace {
struct EngineDeleter {
    void operator()(npu_vm_engine* engine) const noexcept {
        if (engine != nullptr && npu_vm_destroy_engine(engine) != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("Failed to destroy VM execution engine");
        }
    }
};

using EnginePtr = std::unique_ptr<npu_vm_engine, EngineDeleter>;
}  // namespace

/// Opaque runtime object holding the VirtualMachine instance.
struct _npu_vm_runtime_handle_t {
    intel_npu::vm::NetworkMetadata metadata;
    npu_vm_module* module{};
    // Bound on the first successful npuVMRuntimeCreateExecutionContext2 call.
    std::shared_ptr<intel_npu::IContext> context;
    std::shared_ptr<intel_npu::IDevice> device;
    npu_vm_command_queue_desc commandQueueDesc{};
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
    std::vector<std::shared_ptr<intel_npu::CommandQueue>> commandQueues;
    npu_vm_batch_mode batchMode = npu_vm_batch_mode_none;
    uint64_t batchSize = 1;
    std::mutex mutex;
};

namespace {
constexpr uint32_t MAX_COMMAND_QUEUE_PRIORITIES = 3;

std::shared_ptr<intel_npu::CommandQueue> createCmdQueue(const std::shared_ptr<intel_npu::IContext>& context,
                                                        const std::shared_ptr<intel_npu::IDevice>& device,
                                                        const npu_vm_command_queue_desc& desc,
                                                        const void* ownerTag) {
    const auto workload = desc.workload_type == ZE_WORKLOAD_TYPE_DEFAULT
                                  ? std::nullopt
                                  : std::make_optional(desc.workload_type);
    const intel_npu::CommandQueueDesc queueDesc(desc.priority, workload, std::nullopt, desc.option_flags, ownerTag,
                                                false);
    return std::make_shared<intel_npu::CommandQueue>(context, device, queueDesc);
}

npu_vm_runtime_result_t configCmdQueue(npu_vm_runtime_handle_t hRuntime, const npu_vm_runtime_config_desc_t* pConfig) {
    const npu_vm_runtime_config_desc_t* config = pConfig;
    auto& desc = hRuntime->commandQueueDesc;

    ze_command_queue_priority_t priority = desc.priority;
    auto workloadType = desc.workload_type;
    while (config) {
        if (config->type == NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY) {
            if (config->value >= MAX_COMMAND_QUEUE_PRIORITIES) {
                NPU_VM_LOG_ERROR("Invalid queue priority value: {}", config->value);
                return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
            }
            priority = static_cast<ze_command_queue_priority_t>(config->value);
        } else if (config->type == NPU_VM_RUNTIME_CONFIG_TYPE_WORKLOAD_TYPE) {
            workloadType = static_cast<ze_command_queue_workload_type_t>(config->value);
        } else if (config->type == NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_OPTIONS) {
            NPU_VM_LOG_ERROR("NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_OPTIONS is not supported");
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
        } else {
            NPU_VM_LOG_WARN("Unknown config type: {}", config->type);
        }

        config = config->pNext;
    }

    if (priority != desc.priority || workloadType != desc.workload_type) {
        if (priority != desc.priority) {
            auto& queue = hRuntime->commandQueues.at(static_cast<size_t>(priority));
            if (queue == nullptr) {
                if (hRuntime->context == nullptr || hRuntime->device == nullptr) {
                    NPU_VM_LOG_ERROR("Cannot create internal command queue without a context and device");
                    return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
                }
                auto nextDesc = desc;
                nextDesc.priority = priority;
                try {
                    queue = createCmdQueue(hRuntime->context, hRuntime->device, nextDesc, hRuntime);
                } catch (const std::exception& e) {
                    NPU_VM_LOG_ERROR("Failed to create internal command queue: {}", e.what());
                    return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
                }
            }
            desc.priority = priority;
            hRuntime->commandQueue = queue;
        }
        if (hRuntime->commandQueue == nullptr) {
            NPU_VM_LOG_ERROR("Invalid null command queue pointer");
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
        }
        if (workloadType != desc.workload_type) {
            try {
                hRuntime->commandQueue->setWorkloadType(workloadType);
            } catch (const std::exception& e) {
                NPU_VM_LOG_ERROR("Failed to set workload type: {}", e.what());
                return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
            }
            desc.workload_type = workloadType;
        }
    }

    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

std::pair<npu_vm_batch_mode, uint64_t> getBatchMode(const npu_vm_runtime_handle_t hRuntime) {
    if (hRuntime == nullptr) {
        return {npu_vm_batch_mode_none, 1};
    }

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
                auto batchIndex = ov::layout::batch_idx(layout);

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

    if (updateBatchMode(hRuntime->metadata.inputs) || updateBatchMode(hRuntime->metadata.outputs)) {
        return {npu_vm_batch_mode_dynamic, std::numeric_limits<uint64_t>::max()};
    }

    return {batchMode, batchSize};
}
}  // namespace

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define DLLEXPORT __declspec(dllexport)
#else
#define DLLEXPORT __attribute__((visibility("default")))
#endif

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeGetAPIVersion(npu_vm_runtime_version_t* pVersion) {
    if (pVersion == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    npu_vm_runtime_version_t version = NPU_VM_RUNTIME_VERSION_CURRENT;
    NPU_VM_LOG_INFO("VMRuntime APIVersion {}_{}", NPU_VM_RUNTIME_MAJOR_VERSION(version),
                    NPU_VM_RUNTIME_MINOR_VERSION(version));

    *pVersion = version;

    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeCreate(const npu_vm_runtime_blob_desc_t* desc,
                                                                            npu_vm_runtime_handle_t* phRuntime,
                                                                            npu_vm_runtime_properties_t* pProperties) {
    if (desc == nullptr || phRuntime == nullptr || pProperties == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    if (desc->pInput == nullptr || desc->inputSize == 0) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    try {
        const auto bytecodePtr = desc->pInput;
        const auto bytecodeSize = desc->inputSize;

        auto handle = std::make_unique<_npu_vm_runtime_handle_t>();

        if (npu_vm_parse_module(bytecodePtr, static_cast<uint32_t>(bytecodeSize), &handle->module) != NPU_VM_SUCCESS) {
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
        auto metadata = intel_npu::vm::getNetworkMetadata(handle->module);
        if (metadata.has_value()) {
            handle->metadata = std::move(metadata.value());
            if (handle->metadata.numCmdLists == 0 ||
                (handle->metadata.inputs.size() + handle->metadata.outputs.size()) == 0) {
                npu_vm_destroy_module(handle->module);
                handle->module = nullptr;
                NPU_VM_LOG_ERROR(
                        "Metadata section is present but contains invalid data (numCmdLists or inputs/outputs)");
                return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
            }
            pProperties->numOfSubGraphs = static_cast<uint32_t>(handle->metadata.numCmdLists);
            pProperties->numOfGraphArgs =
                    static_cast<uint32_t>(handle->metadata.inputs.size() + handle->metadata.outputs.size());
            const auto [batchMode, batchSize] = getBatchMode(handle.get());
            handle->batchMode = batchMode;
            handle->batchSize = batchSize;
        } else {
            NPU_VM_LOG_WARN("Bytecode blob does not contain metadata section. Set conservatively "
                            "numOfGraphArgs=2 and numOfSubGraphs=1 to allow for basic functionality.");
            // if metadata is missing, assume a single subgraph with all inputs and outputs
            pProperties->numOfSubGraphs = 1;
            pProperties->numOfGraphArgs = 2;  // at least one input and one output
            handle->batchMode = npu_vm_batch_mode_none;
            handle->batchSize = 1;
        }
        *phRuntime = handle.release();
    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while creating runtime: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }

    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeDestroy(npu_vm_runtime_handle_t hRuntime) {
    if (hRuntime == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    auto result = NPU_VM_RUNTIME_RESULT_SUCCESS;
    if (hRuntime->module != nullptr) {
        if (npu_vm_destroy_module(hRuntime->module) != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("Failed to destroy module");
            result = NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        } else {
            hRuntime->module = nullptr;
        }
    }

    // Release command queues before the context and device.
    hRuntime->commandQueue.reset();
    hRuntime->commandQueues.clear();

    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    delete hRuntime;
    return result;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeGetMetadata(npu_vm_runtime_handle_t hRuntime, intel_npu::vm::NetworkMetadata& metadata) {
    if (hRuntime == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    if (hRuntime->metadata.inputs.empty() && hRuntime->metadata.outputs.empty()) {
        NPU_VM_LOG_ERROR("Network metadata is not available in VM runtime");
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }

    try {
        metadata = hRuntime->metadata;
    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while getting metadata: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    } catch (...) {
        NPU_VM_LOG_ERROR("Unknown exception while getting metadata");
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }

    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimePredictOutputShape2(
        npu_vm_runtime_handle_t hRuntime, npu_vm_runtime_predict_output_shape_params_t2* pParams) {
    if (hRuntime == nullptr || pParams == nullptr || pParams->executionContext == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    try {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        auto* engine = reinterpret_cast<npu_vm_engine*>(pParams->executionContext);
        // Note: The execution context state is not reset, as it will be reset when the main inference takes place (i.e.
        // when npuVMRuntimeExecute2 is called)
        if (npu_vm_reset_state(engine, /*resetExecutionContext=*/false) != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("Failed to reset engine state before output shape prediction");
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
        if (npu_vm_predict_output_shape(engine, pParams) != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("Output shape prediction failed for the given parameters");
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while executing output shape prediction: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }

    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeCreateMemRef(int64_t dimsCount, npu_vm_runtime_mem_ref_handle_t* phMemRef) {
    if (phMemRef == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    // dimsCount 0 is a rank-0 tensor: one element, no sizes or strides.
    if (dimsCount < 0) {
        return NPU_VM_RUNTIME_RESULT_ERROR_UNSUPPORTED_DIM_COUNT;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    auto handle = new (std::nothrow) npu_vm_runtime_mem_ref(dimsCount);
    if (handle == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    *phMemRef = reinterpret_cast<npu_vm_runtime_mem_ref_handle_t>(handle);
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeDestroyMemRef(npu_vm_runtime_mem_ref_handle_t hMemRef) {
    if (hMemRef == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    auto memRef = reinterpret_cast<npu_vm_runtime_mem_ref*>(hMemRef);
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory)
    delete memRef;
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeSetMemRef(npu_vm_runtime_mem_ref_handle_t hMemRef,
                                                                               const void* basePtr, const void* data,
                                                                               int64_t offset, int64_t* pSizes,
                                                                               int64_t* pStrides, int64_t dimsCount) {
    if (hMemRef == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    auto memRef = reinterpret_cast<npu_vm_runtime_mem_ref*>(hMemRef);
    if (dimsCount != memRef->dimsCount) {
        return NPU_VM_RUNTIME_RESULT_ERROR_UNSUPPORTED_DIM_COUNT;
    }

    memRef->dirtyFlags = static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::NONE);
    if (memRef->basePtr != basePtr || memRef->data != data) {
        memRef->basePtr = basePtr;
        memRef->data = data;
        memRef->dirtyFlags |= static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::BUFFER_PTR);
    }

    if (memRef->offset != offset) {
        memRef->offset = offset;
        memRef->dirtyFlags |= static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::OFFSET);
    }

    // NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    if (pSizes == nullptr) {
        if (memRef->sizes.size() != static_cast<size_t>(dimsCount)) {
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
        }
    } else {
        std::copy(pSizes, pSizes + dimsCount, memRef->sizes.begin());
        memRef->dirtyFlags |= static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::SIZES);
    }

    if (pStrides == nullptr) {
        if (memRef->strides.size() != static_cast<size_t>(dimsCount)) {
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
        }
    } else {
        std::copy(pStrides, pStrides + dimsCount, memRef->strides.begin());
        memRef->dirtyFlags |= static_cast<uint32_t>(intel_npu::vm::MemRef::DirtyFlag::STRIDES);
    }
    // NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeParseMemRef(npu_vm_runtime_mem_ref_handle_t hMemRef, const void** pBasePtr, const void** pData,
                        int64_t* pOffset, int64_t* pSizes, int64_t* pStrides, int64_t* pDimsCount) {
    if (hMemRef == nullptr || pBasePtr == nullptr || pData == nullptr || pOffset == nullptr || pDimsCount == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    auto memRef = reinterpret_cast<npu_vm_runtime_mem_ref*>(hMemRef);
    // A rank-0 memref has no sizes or strides to copy out, so the caller may pass the null data() of an empty vector
    if ((pSizes == nullptr && !memRef->sizes.empty()) || (pStrides == nullptr && !memRef->strides.empty())) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    *pBasePtr = memRef->basePtr;
    *pData = memRef->data;
    *pOffset = memRef->offset;
    if (pSizes != nullptr) {
        std::copy(memRef->sizes.begin(), memRef->sizes.end(), pSizes);
    }
    if (pStrides != nullptr) {
        std::copy(memRef->strides.begin(), memRef->strides.end(), pStrides);
    }
    *pDimsCount = memRef->dimsCount;
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeDestroyExecutionContext(npu_vm_runtime_execution_context_handle_t phExecutionHandle) {
    if (phExecutionHandle == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    auto engine = reinterpret_cast<npu_vm_engine*>(phExecutionHandle);
    if (npu_vm_destroy_engine(engine) != NPU_VM_SUCCESS) {
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeCreate2(const npu_vm_runtime_blob_desc_t* desc, const npu_vm_runtime_config_desc_t* pConfig,
                    npu_vm_runtime_handle_t* phRuntime, npu_vm_runtime_properties_t* pProperties) {
    if (desc == nullptr || phRuntime == nullptr || pProperties == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    npu_vm_command_queue_desc cmdQueueDesc{};
    const npu_vm_runtime_config_desc_t* curConfig = pConfig;
    while (curConfig) {
        switch (curConfig->type) {
        case NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY: {
            if (curConfig->value >= MAX_COMMAND_QUEUE_PRIORITIES) {
                NPU_VM_LOG_ERROR("Invalid queue priority value: {}", curConfig->value);
                return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
            }
            cmdQueueDesc.priority = static_cast<ze_command_queue_priority_t>(curConfig->value);
            break;
        };
        case NPU_VM_RUNTIME_CONFIG_TYPE_WORKLOAD_TYPE: {
            cmdQueueDesc.workload_type = static_cast<ze_command_queue_workload_type_t>(curConfig->value);
            break;
        };
        case NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_OPTIONS: {
            cmdQueueDesc.option_flags = static_cast<uint32_t>(curConfig->value);
            break;
        };
        default:
            NPU_VM_LOG_WARN("Unknown config type: {}", curConfig->type);
            break;
        }
        curConfig = curConfig->pNext;
    }

    const auto createResult = npuVMRuntimeCreate(desc, phRuntime, pProperties);
    if (createResult != NPU_VM_RUNTIME_RESULT_SUCCESS) {
        return createResult;
    }

    (*phRuntime)->commandQueues.resize(MAX_COMMAND_QUEUE_PRIORITIES);
    (*phRuntime)->commandQueueDesc = cmdQueueDesc;
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL npuVMRuntimeCreateExecutionContext2(
        npu_vm_runtime_handle_t hRuntime, npu_vm_runtime_create_execution_context_params_t* pParams,
        npu_vm_runtime_execution_context_handle_t* phExecutionHandle) {
    if (hRuntime == nullptr || hRuntime->module == nullptr || pParams == nullptr || pParams->context == nullptr ||
        pParams->device == nullptr || phExecutionHandle == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    try {
        std::lock_guard<std::mutex> lock(hRuntime->mutex);
        if (hRuntime->context != nullptr &&
            (hRuntime->context != pParams->context || hRuntime->device != pParams->device)) {
            NPU_VM_LOG_ERROR("VM runtime is bound to a different context or device; recreate the runtime");
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
        }

        const auto driver = pParams->device->getDriver();
        const auto device = static_cast<ze_device_handle_t>(pParams->device->getHandle());
        if (pParams->context->getHandle() == nullptr || device == nullptr || driver == nullptr ||
            pParams->context->getDriver() != driver) {
            NPU_VM_LOG_ERROR("Invalid context or device, or mismatched drivers");
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
        }
        const auto tables = driver->getExtTables();
        if (tables == nullptr) {
            NPU_VM_LOG_ERROR("Missing Level Zero extension tables");
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
        }

        const bool useInternalQueue = pParams->commandQueue == nullptr;
        auto queue = useInternalQueue ? hRuntime->commandQueue : pParams->commandQueue;
        std::shared_ptr<intel_npu::CommandQueue> createdQueue;
        if (useInternalQueue && queue == nullptr) {
            createdQueue = createCmdQueue(pParams->context, pParams->device, hRuntime->commandQueueDesc, hRuntime);
            queue = createdQueue;
        }

        auto* const graphDdiTableExt = tables->getGraphExt()->getImpl();

        bool counterBasedEventSupported = false;
        // The counter based event is supported only on Windows platform for now.
        // Once all function calls replaced with openvino::zero_loader functions,
        // the counter based event will be supported on Linux platform as well.
        if (graphDdiTableExt != nullptr && graphDdiTableExt->pfnCompilerIsOptionSupported != nullptr) {
            counterBasedEventSupported =
                    graphDdiTableExt->pfnCompilerIsOptionSupported(device, ZE_NPU_DRIVER_OPTIONS,
                                                                   "COUNTER_BASED_EVENTS", nullptr) == ZE_RESULT_SUCCESS;
        }

#if defined(NPU_PLUGIN_DEVELOPER_BUILD)
        const char* envVar = std::getenv("NPU_VM_RUNTIME_DISABLE_COUNTER_BASED_EVENT");
        if (envVar != nullptr && counterBasedEventSupported) {
            counterBasedEventSupported = !::intel_npu::OptionParser<bool>::parse(envVar);
        }
#endif

        // The execution context is represented by an instance of the VM engine, whose lifetime is managed by the
        // npuVMRuntimeCreateExecutionContext2 and npuVMRuntimeDestroyExecutionContext functions. In the end-to-end flow,
        // the engine is created once per inference request, then reused for subsequent inferences
        npu_vm_engine* rawEngine = nullptr;
        if (npu_vm_new_engine(&rawEngine) != NPU_VM_SUCCESS) {
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
        EnginePtr engine(rawEngine);

        npu_vm_module_load_params module_load_params = {};
        module_load_params.concurrentJobCount = 1;
        ze_device_properties_t deviceProperties{};
        ::intel_npu::zeDeviceGetProperties(device, &deviceProperties);
        module_load_params.tileCount = deviceProperties.numSlices;
        // The reason for checking numStream != 0, there was a bug to set numStream to 0 in the metadata,
        // which is not correct. The correct value should be 1 for single tile and >1 for multi-tile.
        if (hRuntime->metadata.numStreams != 0) {
            // Checks whether a blob is compiled for single tile.
            if (deviceProperties.numSlices > 1 && hRuntime->metadata.numStreams == 1) {
                // The blob is compiled for single tile, but the device has multiple slices.
                // In this case, we need to set the number of tiles to concurrentJobCount
                // for concurrent execution.
                module_load_params.concurrentJobCount = deviceProperties.numSlices;

                NPU_VM_LOG_INFO("Concurrent job count: {}", module_load_params.concurrentJobCount);
            }
        }

        npu_vm_runtime_create_execution_context_params_t executionParams = *pParams;
        executionParams.commandQueue = std::move(queue);

        module_load_params.counterBasedEventSupported = counterBasedEventSupported;
        module_load_params.batchMode = hRuntime->batchMode;
        module_load_params.batchSize = hRuntime->batchSize;
        module_load_params.create_execution_context_params = &executionParams;
        module_load_params.internalCommandQueue = useInternalQueue;

        if (npu_vm_load_module(engine.get(), &module_load_params, hRuntime->module) != NPU_VM_SUCCESS) {
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }

        // Commit the binding and any newly created internal queue only after context setup succeeds.
        if (hRuntime->context == nullptr) {
            hRuntime->context = pParams->context;
            hRuntime->device = pParams->device;
        }
        if (createdQueue != nullptr) {
            hRuntime->commandQueues.at(static_cast<size_t>(hRuntime->commandQueueDesc.priority)) = createdQueue;
            hRuntime->commandQueue = std::move(createdQueue);
        }

        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        *phExecutionHandle = reinterpret_cast<npu_vm_runtime_execution_context_handle_t>(engine.release());
    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while creating execution context: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeExecute2(npu_vm_runtime_handle_t hRuntime, npu_vm_runtime_execute_params2_t* pParams) {
    if (hRuntime == nullptr || pParams == nullptr || pParams->executionContext == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    bool recordingRequired = true;
    try {
        npu_vm_runtime_execute_params2_t execParams = *pParams;
        if (execParams.commandQueue == nullptr) {
            std::lock_guard<std::mutex> lock(hRuntime->mutex);
            if (execParams.pConfig != nullptr) {
                const auto configResult = configCmdQueue(hRuntime, execParams.pConfig);
                if (configResult != NPU_VM_RUNTIME_RESULT_SUCCESS) {
                    return configResult;
                }
            }
            execParams.commandQueue = hRuntime->commandQueue;
        }

        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
        auto* engine = reinterpret_cast<npu_vm_engine*>(pParams->executionContext);
        // checks whether the command list needs to be recorded or not.
        // If the command list is already recorded, we can skip the recording step
        // and directly submit the recorded command list for execution.
        recordingRequired = npu_vm_host_code_execution_required(engine, &execParams);
        auto result = NPU_VM_RUNTIME_RESULT_SUCCESS;
        if (recordingRequired) {
            if (npu_vm_reset_state(engine, /*resetExecutionContext=*/true) == NPU_VM_SUCCESS) {
                if (npu_vm_infer2(engine, &execParams) != NPU_VM_SUCCESS) {
                    NPU_VM_LOG_ERROR("Inference failed for the given parameters");
                    result = NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
                }
            } else {
                NPU_VM_LOG_ERROR("Failed to reset engine state before inference");
                result = NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
            }
        } else {
            // submit recorded command lists
            if (npu_vm_submit_recorded_command_lists(engine, &execParams) != NPU_VM_SUCCESS) {
                NPU_VM_LOG_ERROR("Failed to submit recorded command lists for the given parameters");
                result = NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
            }
        }

        if (result != NPU_VM_RUNTIME_RESULT_SUCCESS) {
            return result;
        }

    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while executing model: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }

    if (recordingRequired) {
        // Reset dirty bits for all input and output memrefs after execution
        // for avoiding unnecessary commandlist recording
        for (uint32_t i = 0; i < pParams->numOfInputs; ++i) {
            auto memRef = reinterpret_cast<npu_vm_runtime_mem_ref*>(pParams->pInputs[i]);
            memRef->resetDirtyBits();
        }

        for (uint32_t i = 0; i < pParams->numOfOutputs; ++i) {
            auto memRef = reinterpret_cast<npu_vm_runtime_mem_ref*>(pParams->pOutputs[i]);
            memRef->resetDirtyBits();
        }
    }

    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

DLLEXPORT npu_vm_runtime_result_t NPU_VM_RUNTIME_APICALL
npuVMRuntimeHostSync(npu_vm_runtime_handle_t hRuntime, npu_vm_runtime_execute_params2_t* pParams) {
    if (hRuntime == nullptr || pParams == nullptr || pParams->executionContext == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    auto engine = reinterpret_cast<npu_vm_engine*>(pParams->executionContext);

    const auto result = npu_vm_host_sync(engine);
    if (result != NPU_VM_SUCCESS) {
        NPU_VM_LOG_ERROR("Host sync failed for the given parameters: {}", result);
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }

    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

#ifdef __cplusplus
}
#endif
