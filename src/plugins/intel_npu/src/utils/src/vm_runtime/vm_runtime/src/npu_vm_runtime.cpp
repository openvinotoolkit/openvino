// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "vm_runtime/npu_vm_runtime.hpp"

#include "intel_npu/config/config.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "intel_npu/utils/zero/zero_wrappers.hpp"
#include "npu_bytecode_utils/logger.hpp"
#include "npu_bytecode_utils/network_description.hpp"
#include "utils/network_metadata.hpp"
#include "utils/parameters.hpp"
#include "vm_runtime/virtual_machine.h"

#include <openvino/core/layout.hpp>
#include <openvino/core/type/element_type.hpp>
#include <openvino/zero_api.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr uint32_t MAX_COMMAND_QUEUE_PRIORITIES = 3;
constexpr uint32_t MAX_GRAPH_ARG_DIMS = ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE;
constexpr uint32_t MAX_GRAPH_TENSOR_REF_DIMS = ZE_MAX_GRAPH_TENSOR_REF_DIMS;

struct ModuleDeleter {
    void operator()(npu_vm_module* module) const noexcept {
        if (module != nullptr && npu_vm_destroy_module(module) != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("Failed to destroy bytecode module");
        }
    }
};

struct EngineDeleter {
    void operator()(npu_vm_engine* engine) const noexcept {
        if (engine != nullptr && npu_vm_destroy_engine(engine) != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("Failed to destroy VM execution engine");
        }
    }
};

using ModulePtr = std::unique_ptr<npu_vm_module, ModuleDeleter>;
using EnginePtr = std::unique_ptr<npu_vm_engine, EngineDeleter>;

ze_graph_argument_precision_t toZeGraphPrecision(const ov::element::Type& precision) {
    static const std::vector<std::pair<ov::element::Type, ze_graph_argument_precision_t>> precisions = {
            {ov::element::f64, ZE_GRAPH_ARGUMENT_PRECISION_FP64},
            {ov::element::f32, ZE_GRAPH_ARGUMENT_PRECISION_FP32},
            {ov::element::f16, ZE_GRAPH_ARGUMENT_PRECISION_FP16},
            {ov::element::bf16, ZE_GRAPH_ARGUMENT_PRECISION_BF16},
            {ov::element::u64, ZE_GRAPH_ARGUMENT_PRECISION_UINT64},
            {ov::element::u32, ZE_GRAPH_ARGUMENT_PRECISION_UINT32},
            {ov::element::u16, ZE_GRAPH_ARGUMENT_PRECISION_UINT16},
            {ov::element::u8, ZE_GRAPH_ARGUMENT_PRECISION_UINT8},
            {ov::element::u4, ZE_GRAPH_ARGUMENT_PRECISION_UINT4},
            {ov::element::u1, ZE_GRAPH_ARGUMENT_PRECISION_BIN},
            {ov::element::i64, ZE_GRAPH_ARGUMENT_PRECISION_INT64},
            {ov::element::i32, ZE_GRAPH_ARGUMENT_PRECISION_INT32},
            {ov::element::i16, ZE_GRAPH_ARGUMENT_PRECISION_INT16},
            {ov::element::i8, ZE_GRAPH_ARGUMENT_PRECISION_INT8},
            {ov::element::i4, ZE_GRAPH_ARGUMENT_PRECISION_INT4},
            {ov::element::nf4, ZE_GRAPH_ARGUMENT_PRECISION_NF4},
            {ov::element::boolean, ZE_GRAPH_ARGUMENT_PRECISION_BOOLEAN},
    };

    const auto it = std::find_if(precisions.begin(), precisions.end(), [&](const auto& entry) {
        return entry.first == precision;
    });
    return it != precisions.end() ? it->second : ZE_GRAPH_ARGUMENT_PRECISION_UNKNOWN;
}

void copyString(char* dst, size_t dstSize, const std::string& src) {
    if (dst == nullptr || dstSize == 0) {
        return;
    }
    std::strncpy(dst, src.c_str(), dstSize - 1);
    dst[dstSize - 1] = '\0';  // NOLINT(cppcoreguidelines-pro-bounds-pointer-arithmetic)
}

std::pair<npu_vm_batch_mode, uint64_t> getBatchMode(const intel_npu::vm::NetworkMetadata& metadata) {
    uint64_t batchSize = 1;
    npu_vm_batch_mode batchMode = npu_vm_batch_mode_none;
    const auto updateBatchMode = [&](const auto& descriptors) {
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

std::shared_ptr<intel_npu::CommandQueue> createCommandQueue(
        const std::shared_ptr<intel_npu::ZeroInitStructsHolder>& initStructs,
        const npu_vm_command_queue_desc& desc,
        const void* ownerTag) {
    OPENVINO_ASSERT(initStructs != nullptr, "VM runtime requires initialized Level Zero structures");
    const auto workload = desc.workload_type == ZE_WORKLOAD_TYPE_DEFAULT
                                  ? std::nullopt
                                  : std::make_optional(desc.workload_type);
    auto queueDesc = intel_npu::CommandQueueDesc(desc.priority, workload, desc.option_flags, ownerTag, false);
    return std::make_shared<intel_npu::CommandQueue>(initStructs, queueDesc);
}

npu_vm_runtime_result_t configCommandQueue(_npu_vm_runtime_handle_t& runtime,
                                           const npu_vm_runtime_config_desc_t* config);
}  // namespace

struct _npu_vm_runtime_handle_t {
    ov::Tensor blob;
    intel_npu::vm::NetworkMetadata metadata;
    ModulePtr module{nullptr};
    npu_vm_command_queue_desc commandQueueDesc{};
    std::shared_ptr<intel_npu::ZeroInitStructsHolder> initStructs;
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
    std::vector<std::shared_ptr<intel_npu::CommandQueue>> commandQueues;
    npu_vm_batch_mode batchMode = npu_vm_batch_mode_none;
    uint64_t batchSize = 1;
    std::mutex mutex;
};

struct _npu_vm_runtime_execution_context_t {
    npu_vm_runtime_handle_t runtime;
    std::shared_ptr<intel_npu::ZeroInitStructsHolder> initStructs;
    std::shared_ptr<intel_npu::CommandQueue> commandQueue;
    EnginePtr engine{nullptr};
};

namespace {
npu_vm_runtime_result_t configCommandQueue(_npu_vm_runtime_handle_t& runtime,
                                           const npu_vm_runtime_config_desc_t* config) {
    auto priority = runtime.commandQueueDesc.priority;
    auto workloadType = runtime.commandQueueDesc.workload_type;
    while (config != nullptr) {
        if (config->type == NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY) {
            if (config->value >= MAX_COMMAND_QUEUE_PRIORITIES) {
                NPU_VM_LOG_ERROR("Invalid queue priority value: {}", config->value);
                return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
            }
            priority = static_cast<ze_command_queue_priority_t>(config->value);
        } else if (config->type == NPU_VM_RUNTIME_CONFIG_TYPE_WORKLOAD_TYPE) {
            workloadType = static_cast<ze_command_queue_workload_type_t>(config->value);
        } else if (config->type == NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_OPTIONS) {
            NPU_VM_LOG_ERROR("NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_OPTIONS is not supported for queue updates");
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
        } else {
            NPU_VM_LOG_WARN("Unknown config type: {}", config->type);
        }
        config = config->pNext;
    }

    if (priority == runtime.commandQueueDesc.priority && workloadType == runtime.commandQueueDesc.workload_type) {
        return NPU_VM_RUNTIME_RESULT_SUCCESS;
    }

    std::lock_guard<std::mutex> lock(runtime.mutex);
    if (priority != runtime.commandQueueDesc.priority) {
        runtime.commandQueueDesc.priority = priority;
        auto& queue = runtime.commandQueues.at(static_cast<size_t>(priority));
        if (queue == nullptr) {
            try {
                queue = createCommandQueue(runtime.initStructs, runtime.commandQueueDesc, &runtime);
            } catch (const std::exception& e) {
                NPU_VM_LOG_ERROR("Failed to create internal command queue: {}", e.what());
                return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
            }
        }
        runtime.commandQueue = queue;
    }

    if (workloadType != runtime.commandQueueDesc.workload_type) {
        if (runtime.commandQueue == nullptr) {
            NPU_VM_LOG_ERROR("Cannot update workload type before an internal queue is created");
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
        }
        try {
            runtime.commandQueue->setWorkloadType(workloadType);
        } catch (const std::exception& e) {
            NPU_VM_LOG_ERROR("Failed to set command queue workload type: {}", e.what());
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
        runtime.commandQueueDesc.workload_type = workloadType;
    }
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

}  // namespace

npu_vm_runtime_result_t npuVMRuntimeGetAPIVersion(npu_vm_runtime_version_t& version) {
    version = NPU_VM_RUNTIME_VERSION_CURRENT;
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

npu_vm_runtime_result_t npuVMRuntimeCreate2(const npu_vm_runtime_blob_desc_t& blob,
                                            const npu_vm_runtime_config_desc_t* config,
                                            npu_vm_runtime_handle_t& runtime,
                                            npu_vm_runtime_properties_t& properties) {
    if (blob.data() == nullptr || blob.get_byte_size() == 0) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    if (blob.get_byte_size() > std::numeric_limits<uint32_t>::max()) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
    }

    try {
        auto createdRuntime = std::make_shared<_npu_vm_runtime_handle_t>();
        createdRuntime->blob = blob;
        npu_vm_module* module = nullptr;
        if (npu_vm_parse_module(reinterpret_cast<const uint8_t*>(createdRuntime->blob.data()),
                                static_cast<uint32_t>(createdRuntime->blob.get_byte_size()),
                                &module) != NPU_VM_SUCCESS) {
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
        createdRuntime->module.reset(module);

        auto metadata = intel_npu::vm::getNetworkMetadata(createdRuntime->module.get());
        if (metadata.has_value()) {
            createdRuntime->metadata = std::move(metadata.value());
            if (createdRuntime->metadata.numCmdLists == 0 ||
                (createdRuntime->metadata.inputs.size() + createdRuntime->metadata.outputs.size()) == 0) {
                NPU_VM_LOG_ERROR("Metadata section is present but contains invalid data (numCmdLists or inputs/outputs)");
                return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
            }
            properties.numOfSubGraphs = static_cast<uint32_t>(createdRuntime->metadata.numCmdLists);
            properties.numOfGraphArgs =
                    static_cast<uint32_t>(createdRuntime->metadata.inputs.size() + createdRuntime->metadata.outputs.size());
            const auto [batchMode, batchSize] = getBatchMode(createdRuntime->metadata);
            createdRuntime->batchMode = batchMode;
            createdRuntime->batchSize = batchSize;
        } else {
            NPU_VM_LOG_WARN("Bytecode blob does not contain metadata section. Set conservatively "
                            "numOfGraphArgs=2 and numOfSubGraphs=1 to allow for basic functionality.");
            properties.numOfSubGraphs = 1;
            properties.numOfGraphArgs = 2;
        }

        createdRuntime->commandQueues.resize(MAX_COMMAND_QUEUE_PRIORITIES);
        for (auto current = config; current != nullptr; current = current->pNext) {
            switch (current->type) {
            case NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY:
                if (current->value >= MAX_COMMAND_QUEUE_PRIORITIES) {
                    NPU_VM_LOG_ERROR("Invalid queue priority value: {}", current->value);
                    return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
                }
                createdRuntime->commandQueueDesc.priority = static_cast<ze_command_queue_priority_t>(current->value);
                break;
            case NPU_VM_RUNTIME_CONFIG_TYPE_WORKLOAD_TYPE:
                createdRuntime->commandQueueDesc.workload_type =
                        static_cast<ze_command_queue_workload_type_t>(current->value);
                break;
            case NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_OPTIONS:
                createdRuntime->commandQueueDesc.option_flags = static_cast<uint32_t>(current->value);
                break;
            default:
                NPU_VM_LOG_WARN("Unknown config type: {}", current->type);
                break;
            }
        }
        runtime = std::move(createdRuntime);
    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while creating runtime: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

npu_vm_runtime_result_t npuVMRuntimeGetMetadata(const npu_vm_runtime_handle_t& runtime,
                                                uint32_t argIndex,
                                                ze_graph_argument_properties_3_t& graphArgumentProperties,
                                                ze_graph_argument_metadata_t& graphArgumentMetadata,
                                                std::vector<int64_t>& upperBound) {
    if (runtime == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    try {
        const intel_npu::vm::IODescriptor* descriptor = nullptr;
        const auto inputCount = runtime->metadata.inputs.size();
        const auto outputCount = runtime->metadata.outputs.size();
        ze_graph_argument_type_t argType = ZE_GRAPH_ARGUMENT_TYPE_INPUT;
        if (argIndex < inputCount) {
            descriptor = &runtime->metadata.inputs.at(argIndex);
        } else if (argIndex < inputCount + outputCount) {
            descriptor = &runtime->metadata.outputs.at(argIndex - inputCount);
            argType = ZE_GRAPH_ARGUMENT_TYPE_OUTPUT;
        } else {
            return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_VALUE;
        }

        upperBound.resize(MAX_GRAPH_ARG_DIMS);
        graphArgumentProperties = {};
        graphArgumentProperties.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3;
        graphArgumentProperties.type = argType;
        graphArgumentProperties.networkPrecision = toZeGraphPrecision(descriptor->precision);
        graphArgumentProperties.devicePrecision = toZeGraphPrecision(descriptor->precision);
        graphArgumentProperties.networkLayout = ZE_GRAPH_ARGUMENT_LAYOUT_ANY;
        graphArgumentProperties.deviceLayout = ZE_GRAPH_ARGUMENT_LAYOUT_ANY;
        graphArgumentProperties.quantReverseScale = 1.0f;
        graphArgumentProperties.quantZeroPoint = 0;
        copyString(graphArgumentProperties.name, ZE_MAX_GRAPH_ARGUMENT_NAME, descriptor->nameFromCompiler);
        copyString(graphArgumentProperties.debug_friendly_name,
                   ZE_MAX_GRAPH_ARGUMENT_NAME,
                   descriptor->nodeFriendlyName.empty() ? descriptor->nameFromCompiler : descriptor->nodeFriendlyName);
        std::fill(std::begin(graphArgumentProperties.dims), std::end(graphArgumentProperties.dims), 0);
        std::fill(upperBound.begin(), upperBound.end(), 0);

        const auto rank = descriptor->shapeFromCompiler.rank();
        if (rank.is_static()) {
            const auto rankLength = static_cast<size_t>(rank.get_length());
            graphArgumentProperties.dims_count = static_cast<uint32_t>(
                    std::min(rankLength, static_cast<size_t>(MAX_GRAPH_ARG_DIMS)));
            uint32_t dimIndex = 0;
            for (const auto& dim : descriptor->shapeFromCompiler) {
                if (dimIndex >= graphArgumentProperties.dims_count) {
                    break;
                }
                if (!dim.is_dynamic() && dim.get_length() >= 0 &&
                    static_cast<uint64_t>(dim.get_length()) <= std::numeric_limits<uint32_t>::max()) {
                    graphArgumentProperties.dims[dimIndex] = static_cast<uint32_t>(dim.get_length());
                    upperBound[dimIndex] = dim.get_length();
                }
                ++dimIndex;
            }
        }

        graphArgumentMetadata = {};
        graphArgumentMetadata.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA;
        graphArgumentMetadata.type = argType;
        graphArgumentMetadata.data_type = ZE_GRAPH_METADATA_TYPE_UNDEFINED;
        std::vector<std::string> tensorNames(descriptor->outputTensorNames.begin(), descriptor->outputTensorNames.end());
        std::sort(tensorNames.begin(), tensorNames.end());
        const auto tensorNameCount = static_cast<uint32_t>(
                std::min(tensorNames.size(), static_cast<size_t>(ZE_MAX_GRAPH_TENSOR_NAMES_SIZE)));
        graphArgumentMetadata.tensor_names_count = tensorNameCount;
        graphArgumentProperties.associated_tensor_names_count = tensorNameCount;
        for (uint32_t i = 0; i < tensorNameCount; ++i) {
            copyString(graphArgumentMetadata.tensor_names[i], ZE_MAX_GRAPH_ARGUMENT_NAME, tensorNames.at(i));
            copyString(graphArgumentProperties.associated_tensor_names[i], ZE_MAX_GRAPH_ARGUMENT_NAME,
                       tensorNames.at(i));
        }
        const auto friendlyName =
                descriptor->nodeFriendlyName.empty() ? descriptor->nameFromCompiler : descriptor->nodeFriendlyName;
        copyString(graphArgumentMetadata.friendly_name, ZE_MAX_GRAPH_ARGUMENT_NAME, friendlyName);
        copyString(graphArgumentMetadata.input_name, ZE_MAX_GRAPH_ARGUMENT_NAME, descriptor->nameFromCompiler);
        std::fill(std::begin(graphArgumentMetadata.shape), std::end(graphArgumentMetadata.shape), 0);

        const auto& metadataShape = descriptor->shapeFromIRModel.has_value() ? descriptor->shapeFromIRModel.value()
                                                                             : descriptor->shapeFromCompiler;
        const auto metadataRank = metadataShape.rank();
        if (metadataRank.is_static()) {
            graphArgumentMetadata.shape_size = static_cast<uint32_t>(
                    std::min(static_cast<size_t>(metadataRank.get_length()), static_cast<size_t>(MAX_GRAPH_TENSOR_REF_DIMS)));
            uint32_t shapeIndex = 0;
            for (const auto& dim : metadataShape) {
                if (shapeIndex >= graphArgumentMetadata.shape_size) {
                    break;
                }
                graphArgumentMetadata.shape[shapeIndex++] =
                        dim.is_dynamic() ? std::numeric_limits<uint64_t>::max() : static_cast<uint64_t>(dim.get_length());
            }
        }
    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while getting metadata: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    } catch (...) {
        NPU_VM_LOG_ERROR("Unknown exception while getting metadata");
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

npu_vm_runtime_mem_ref_handle_t npuVMRuntimeCreateMemRef(int64_t dimsCount) {
    if (dimsCount < 0) {
        return nullptr;
    }
    return std::make_shared<intel_npu::vm::MemRef>(dimsCount);
}

npu_vm_runtime_result_t npuVMRuntimeCreateExecutionContext2(
        const npu_vm_runtime_handle_t& runtime,
        const npu_vm_runtime_create_execution_context_params_t& params,
        npu_vm_runtime_execution_context_handle_t& executionContext) {
    if (runtime == nullptr || runtime->module == nullptr || params.initStructs == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    try {
        runtime->initStructs = params.initStructs;
        auto queue = params.commandQueue;
        if (queue == nullptr && runtime->commandQueue == nullptr) {
            std::lock_guard<std::mutex> lock(runtime->mutex);
            if (runtime->commandQueue == nullptr) {
                runtime->commandQueue = createCommandQueue(runtime->initStructs, runtime->commandQueueDesc, runtime.get());
                runtime->commandQueues.at(static_cast<size_t>(runtime->commandQueueDesc.priority)) =
                        runtime->commandQueue;
            }
        }
        if (queue == nullptr) {
            queue = runtime->commandQueue;
        }

        bool counterBasedEventSupported = false;
        auto* graphDdiTable = runtime->initStructs->getGraphDdiTable().getImpl();
        if (graphDdiTable != nullptr && graphDdiTable->pfnCompilerIsOptionSupported != nullptr) {
            counterBasedEventSupported = graphDdiTable->pfnCompilerIsOptionSupported(
                                                 runtime->initStructs->getDevice(),
                                                 ZE_NPU_DRIVER_OPTIONS,
                                                 "COUNTER_BASED_EVENTS",
                                                 nullptr) == ZE_RESULT_SUCCESS;
        }
#if defined(NPU_PLUGIN_DEVELOPER_BUILD)
        const char* envVar = std::getenv("NPU_VM_RUNTIME_DISABLE_COUNTER_BASED_EVENT");
        if (envVar != nullptr && counterBasedEventSupported) {
            counterBasedEventSupported = !intel_npu::OptionParser<bool>::parse(envVar);
        }
#endif

        npu_vm_engine* rawEngine = nullptr;
        if (npu_vm_new_engine(&rawEngine) != NPU_VM_SUCCESS) {
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
        EnginePtr engine(rawEngine);

        npu_vm_module_load_params loadParams{};
        loadParams.concurrentJobCount = 1;
        if (runtime->metadata.numStreams != 0) {
            ze_device_properties_t deviceProperties{};
            intel_npu::zeDeviceGetProperties(runtime->initStructs->getDevice(), &deviceProperties);
            if (deviceProperties.numSlices > 1 && runtime->metadata.numStreams == 1) {
                loadParams.concurrentJobCount = deviceProperties.numSlices;
                NPU_VM_LOG_INFO("Concurrent job count: {}", loadParams.concurrentJobCount);
            }
        }

        npu_vm_execution_context_params executionParams{};
        executionParams.ctx = runtime->initStructs->getContext();
        executionParams.device = runtime->initStructs->getDevice();
        executionParams.commandQueue = queue == nullptr ? nullptr : queue->handle();
        executionParams.graphDdiTableExt = graphDdiTable;
        executionParams.commandQueueDdiTableExt = runtime->initStructs->getCommandQueueDdiTable().getImpl();
        loadParams.counterBasedEventSupported = counterBasedEventSupported;
        loadParams.batchMode = runtime->batchMode;
        loadParams.batchSize = runtime->batchSize;
        loadParams.create_execution_context_params = &executionParams;
        loadParams.internalCommandQueue = params.commandQueue == nullptr;

        const auto result = npu_vm_load_module(engine.get(), &loadParams, runtime->module.get());
        if (result != NPU_VM_SUCCESS) {
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }

        auto context = std::make_shared<_npu_vm_runtime_execution_context_t>();
        context->engine = std::move(engine);
        context->runtime = runtime;
        context->initStructs = params.initStructs;
        context->commandQueue = std::move(queue);
        executionContext = std::move(context);
    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while creating execution context: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

npu_vm_runtime_result_t npuVMRuntimePredictOutputShape2(
        const npu_vm_runtime_handle_t& runtime,
        npu_vm_runtime_predict_output_shape_params_t2& params) {
    if (runtime == nullptr || params.executionContext == nullptr || params.executionContext->engine == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    try {
        std::vector<intel_npu::vm::MemRef*> inputs;
        std::vector<intel_npu::vm::MemRef*> outputs;
        inputs.reserve(params.inputs.size());
        outputs.reserve(params.outputs.size());
        for (const auto& input : params.inputs) {
            inputs.push_back(input.get());
        }
        for (const auto& output : params.outputs) {
            outputs.push_back(output.get());
        }
        npu_vm_predict_output_shape_params2 internalParams{inputs.data(),
                                                           static_cast<uint32_t>(inputs.size()),
                                                           outputs.data(),
                                                           static_cast<uint32_t>(outputs.size())};
        if (npu_vm_reset_state(params.executionContext->engine.get(), /*resetExecutionContext=*/false) != NPU_VM_SUCCESS ||
            npu_vm_predict_output_shape(params.executionContext->engine.get(), &internalParams) != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("Output shape prediction failed for the given parameters");
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while executing output shape prediction: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

npu_vm_runtime_result_t npuVMRuntimeExecute2(const npu_vm_runtime_handle_t& runtime,
                                             npu_vm_runtime_execute_params2_t& params) {
    if (runtime == nullptr || params.executionContext == nullptr || params.executionContext->engine == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }

    try {
        auto queue = params.commandQueue;
        if (queue == nullptr) {
            const auto configResult = configCommandQueue(*runtime, params.pConfig);
            if (configResult != NPU_VM_RUNTIME_RESULT_SUCCESS) {
                return configResult;
            }
            queue = runtime->commandQueue;
        }

        std::vector<intel_npu::vm::MemRef*> inputs;
        std::vector<intel_npu::vm::MemRef*> outputs;
        inputs.reserve(params.inputs.size());
        outputs.reserve(params.outputs.size());
        for (const auto& input : params.inputs) {
            inputs.push_back(input.get());
        }
        for (const auto& output : params.outputs) {
            outputs.push_back(output.get());
        }
        npu_vm_execute_params2 internalParams{queue == nullptr ? nullptr : queue->handle(),
                                               params.pConfig,
                                               inputs.data(),
                                               static_cast<uint32_t>(inputs.size()),
                                               outputs.data(),
                                               static_cast<uint32_t>(outputs.size())};

        auto* engine = params.executionContext->engine.get();
        const bool recordingRequired = npu_vm_host_code_execution_required(engine, &internalParams);
        const auto result = recordingRequired
                                    ? (npu_vm_reset_state(engine, /*resetExecutionContext=*/true) == NPU_VM_SUCCESS
                                               ? npu_vm_infer2(engine, &internalParams)
                                               : NPU_VM_ERROR_UNKNOWN)
                                    : npu_vm_submit_recorded_command_lists(engine, &internalParams);
        if (result != NPU_VM_SUCCESS) {
            NPU_VM_LOG_ERROR("VM inference execution failed: {}", result);
            return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
        }
        params.executionContext->commandQueue = std::move(queue);
    } catch (const std::exception& e) {
        NPU_VM_LOG_ERROR("Exception while executing model: {}", e.what());
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}

npu_vm_runtime_result_t npuVMRuntimeHostSync(const npu_vm_runtime_handle_t& runtime,
                                             npu_vm_runtime_execute_params2_t& params) {
    if (runtime == nullptr || params.executionContext == nullptr || params.executionContext->engine == nullptr) {
        return NPU_VM_RUNTIME_RESULT_ERROR_INVALID_NULL_POINTER;
    }
    const auto result = npu_vm_host_sync(params.executionContext->engine.get());
    if (result != NPU_VM_SUCCESS) {
        NPU_VM_LOG_ERROR("Host sync failed for the given parameters: {}", result);
        return NPU_VM_RUNTIME_RESULT_ERROR_UNKNOWN;
    }
    return NPU_VM_RUNTIME_RESULT_SUCCESS;
}