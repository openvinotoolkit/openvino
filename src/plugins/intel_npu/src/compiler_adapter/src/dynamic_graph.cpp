// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dynamic_graph.hpp"

#include <cstdint>
#include <iterator>
#include <limits>
#include <ostream>
#include <string>
#include <utility>

#include "intel_npu/common/compiler_adapter_factory.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/prefix.hpp"
#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/vm/npu_vm_runtime_utils.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_cmd_queue_pool.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "npu_bytecode_utils/network_description.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/partial_shape.hpp"

namespace intel_npu {

namespace {
IODescriptor convertVMIODescriptor(const uint32_t indexUsedByDriver,
                                   const bool isInput,
                                   const vm::IODescriptor& vmDesc,
                                   const Logger& logger) {
    ov::Shape shapeFromCompiler;
    if (vmDesc.shapeFromCompiler.rank().is_static()) {
        shapeFromCompiler.reserve(vmDesc.shapeFromCompiler.rank().get_length());
        for (const auto& dim : vmDesc.shapeFromCompiler) {
            if (!dim.is_dynamic() && dim.get_length() >= 0 &&
                static_cast<uint64_t>(dim.get_length()) <= std::numeric_limits<uint32_t>::max()) {
                shapeFromCompiler.push_back(static_cast<size_t>(dim.get_length()));
            } else {
                // Unbounded dynamic dimensions are encoded as 0 in the static shapeFromCompiler,
                // matching the Level Zero dims convention expected by DynamicPipeline / ZeroDynamicInferRequest.
                shapeFromCompiler.push_back(0);
            }
        }
    }

    const auto& sourceIRShape =
        vmDesc.shapeFromIRModel.has_value() ? vmDesc.shapeFromIRModel.value() : vmDesc.shapeFromCompiler;
    ov::PartialShape shapeFromIRModel;
    if (sourceIRShape.rank().is_static()) {
        const auto irRank = static_cast<size_t>(sourceIRShape.rank().get_length());
        if (irRank != shapeFromCompiler.size()) {
            OPENVINO_THROW("Invalid VM runtime metadata for argument index ",
                           indexUsedByDriver,
                           ": metadata shape rank ",
                           irRank,
                           " does not match compiler shape rank ",
                           shapeFromCompiler.size());
        }

        const auto dynamicDim = std::numeric_limits<uint64_t>::max();
        shapeFromIRModel.reserve(irRank);
        for (size_t id = 0; id < irRank; ++id) {
            const auto& dim = sourceIRShape[id];
            if (!dim.is_dynamic()) {
                const auto staticDim = static_cast<uint64_t>(dim.get_length());
                const bool isPluginBatchingDimension =
                    id == utils::BATCH_AXIS && shapeFromCompiler[id] == utils::DEFAULT_BATCH_SIZE;
                if ((staticDim != shapeFromCompiler[id] && !isPluginBatchingDimension) ||
                    (isPluginBatchingDimension && staticDim < shapeFromCompiler[id])) {
                    OPENVINO_THROW("Invalid VM runtime metadata for argument index ",
                                   indexUsedByDriver,
                                   ": static metadata dimension ",
                                   id,
                                   " value ",
                                   staticDim,
                                   " does not match compiler argument dimension ",
                                   shapeFromCompiler[id]);
                }
                shapeFromIRModel.push_back(staticDim);
            } else if (id == utils::BATCH_AXIS && shapeFromCompiler[id] == utils::DEFAULT_BATCH_SIZE) {
                logger.info("Ignore dynamic batch size upper limit, but keep the dimension dynamic as a metadata "
                            "from compiler has been lost.");
                shapeFromIRModel.push_back(ov::Dimension(1, dynamicDim));
            } else if (shapeFromCompiler[id] == 0) {
                shapeFromIRModel.push_back(ov::Dimension::dynamic());
            } else {
                shapeFromIRModel.push_back(ov::Dimension(1, shapeFromCompiler[id]));
            }
        }
    }

    std::string nameFromCompiler = vmDesc.nameFromCompiler;
    bool isStateInput = false;
    bool isStateOutput = false;
    bool isShapeTensor = false;
    bool isInitInputWeights = false;
    bool isInitOutputWeights = false;
    bool isMainInputWeights = false;
    if (isInput && isStateInputName(nameFromCompiler)) {
        nameFromCompiler = nameFromCompiler.substr(READVALUE_PREFIX.length());
        isStateInput = true;
    } else if (!isInput && isStateOutputName(nameFromCompiler)) {
        nameFromCompiler = nameFromCompiler.substr(ASSIGN_PREFIX.length());
        isStateOutput = true;
    } else if (isShapeTensorName(nameFromCompiler)) {
        nameFromCompiler = nameFromCompiler.substr(SHAPE_TENSOR_PREFIX.length());
        isShapeTensor = true;
    } else if (isInput && isInitInputWeightsName(nameFromCompiler)) {
        nameFromCompiler = nameFromCompiler.substr(INIT_INPUT_WEIGHTS_PREFIX.length());
        isInitInputWeights = true;
    } else if (!isInput && isInitOutputWeightsName(nameFromCompiler)) {
        nameFromCompiler = nameFromCompiler.substr(INIT_OUTPUT_WEIGHTS_PREFIX.length());
        isInitOutputWeights = true;
    } else if (isInput && isMainInputWeightsName(nameFromCompiler)) {
        nameFromCompiler = nameFromCompiler.substr(MAIN_INPUT_WEIGHTS_PREFIX.length());
        isMainInputWeights = true;
    }

    std::string nodeFriendlyName = vmDesc.nodeFriendlyName.empty() ? vmDesc.nameFromCompiler : vmDesc.nodeFriendlyName;

    return {std::move(nameFromCompiler),
            vmDesc.precision,
            shapeFromCompiler,
            isStateInput,
            isStateOutput,
            isShapeTensor,
            isInitInputWeights,
            isInitOutputWeights,
            isMainInputWeights,
            std::nullopt,
            std::move(nodeFriendlyName),
            vmDesc.outputTensorNames,
            std::optional<ov::PartialShape>(std::move(shapeFromIRModel)),
            indexUsedByDriver,
            true};
}

void populateRuntimeConfigChain(NpuVMRuntimeConfigChain& configChain, const Config& config) {
    configChain.append(
        NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_PRIORITY,
        static_cast<npu_vm_runtime_config_value_t>(zeroUtils::toZeQueuePriority(config.get<MODEL_PRIORITY>())));
    if (config.has<WORKLOAD_TYPE>()) {
        const auto workloadType = zeroUtils::toZeQueueWorkloadType(config.get<WORKLOAD_TYPE>());
        if (workloadType.has_value()) {
            configChain.append(NPU_VM_RUNTIME_CONFIG_TYPE_WORKLOAD_TYPE,
                               static_cast<npu_vm_runtime_config_value_t>(workloadType.value()));
        }
    }
    uint32_t commandQueueOptions = 0;
    if (config.has<TURBO>() && config.get<TURBO>()) {
        commandQueueOptions = commandQueueOptions | ZE_NPU_COMMAND_QUEUE_OPTION_TURBO;
    }
    if (config.has<RUN_INFERENCES_SEQUENTIALLY>() && config.get<RUN_INFERENCES_SEQUENTIALLY>()) {
        commandQueueOptions = commandQueueOptions | ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC;
    }
    configChain.append(NPU_VM_RUNTIME_CONFIG_TYPE_QUEUE_OPTIONS, commandQueueOptions);
}

}  // namespace

void DynamicGraph::create_execution_engine(const Config& config) {
    npu_vm_runtime_blob_desc_t blobDesc;
    // The blob may be a read-only view tensor (e.g. when imported from an ov::Tensor), use the const accessor
    blobDesc.pInput = reinterpret_cast<const uint8_t*>(std::as_const(_blob.value()).data());
    blobDesc.inputSize = _blob.value().get_byte_size();

    if (npuVMRuntimeGetAPIVersion(&_apiVersion) != NPU_VM_RUNTIME_RESULT_SUCCESS) {
        OPENVINO_THROW("Failed to get VM runtime API version");
    }
    _logger.debug("DynamicGraph: using VM runtime API %u.%u",
                  ZE_MAJOR_VERSION(_apiVersion),
                  ZE_MINOR_VERSION(_apiVersion));

    NpuVMRuntimeConfigChain runtimeConfig;
    populateRuntimeConfigChain(runtimeConfig, config);
    const auto result = npuVMRuntimeCreate2(&blobDesc, runtimeConfig.head(), &_engine, &_engineProperties);

    if (result != NPU_VM_RUNTIME_RESULT_SUCCESS) {
        OPENVINO_THROW("Failed to create VM runtime engine");
    }
}

void DynamicGraph::prepare_metadata() {
    vm::NetworkMetadata vmMetadata;
    if (npuVMRuntimeGetMetadata(_engine, vmMetadata) != NPU_VM_RUNTIME_RESULT_SUCCESS) {
        OPENVINO_THROW("Failed to get VM runtime metadata");
    }

    _metadata.inputs.clear();
    _metadata.outputs.clear();
    _metadata.inputs.reserve(vmMetadata.inputs.size());
    _metadata.outputs.reserve(vmMetadata.outputs.size());

    uint32_t driverIndex = 0;
    for (const auto& input : vmMetadata.inputs) {
        _metadata.inputs.push_back(convertVMIODescriptor(driverIndex++, /*isInput=*/true, input, _logger));
    }
    for (const auto& output : vmMetadata.outputs) {
        _metadata.outputs.push_back(convertVMIODescriptor(driverIndex++, /*isInput=*/false, output, _logger));
    }
    _metadata.bindRelatedDescriptors();
}

void DynamicGraph::initialize_engine(const Config& config) {
    create_execution_engine(config);
    prepare_metadata();
    _metadata.numberOfSubgraphs = _engineProperties.numOfSubGraphs;
    _metadataInitialized.store(true, std::memory_order_release);

    _logger.debug("num of subgraphs: %d inputs: %d outputs: %d",
                  _engineProperties.numOfSubGraphs,
                  _metadata.inputs.size(),
                  _metadata.outputs.size());

    if (_logger.level() >= ov::log::Level::DEBUG) {
        _logger.debug("Dump metadata info from blob");
        _logger.debug("Metadata inputs: %d", _metadata.inputs.size());
        for (const auto& input : _metadata.inputs) {
            _logger.debug("Input compiler name: %s input node name: %s shapeFromCompiler: %s shapeFromIRModel: %s",
                          input.nameFromCompiler.c_str(),
                          input.nodeFriendlyName.c_str(),
                          input.shapeFromCompiler.to_string().c_str(),
                          input.shapeFromIRModel.has_value() ? input.shapeFromIRModel->to_string().c_str() : "N/A");
        }
        _logger.debug("Metadata outputs: %d", _metadata.outputs.size());
        for (const auto& output : _metadata.outputs) {
            _logger.debug("Output compiler name: %s output node name: %s shapeFromCompiler: %s shapeFromIRModel: %s",
                          output.nameFromCompiler.c_str(),
                          output.nodeFriendlyName.c_str(),
                          output.shapeFromCompiler.to_string().c_str(),
                          output.shapeFromIRModel.has_value() ? output.shapeFromIRModel->to_string().c_str() : "N/A");
        }
    }
}

DynamicGraph::DynamicGraph(const std::shared_ptr<ZeroInitStructsHolder>& zeroInitStruct,
                           ov::Tensor blob,
                           BlobType blobType)
    : _zeroInitStruct(zeroInitStruct),
      // there is no init struct when there is no driver, then the graph is only exported
      _context(zeroInitStruct ? zeroInitStruct->getZeroContext() : nullptr),
      _device(zeroInitStruct ? zeroInitStruct->getZeroDevice() : nullptr),
      _blob(std::move(blob)),
      _blobType(blobType),
      _logger("DynamicGraph", Logger::global().level()) {
    _logger.info("Create DynamicGraph");
}

uint64_t DynamicGraph::export_main_blob(const ov::runtime::hsm::SectionSink& sink) const {
    const uint8_t* blobPtr = nullptr;
    size_t blobSize = 0;

    std::vector<uint8_t> blobVec;  // plugin needs to keep a copy of the blob for older drivers

    if (_blobIsReleased) {
        OPENVINO_THROW("Model was optimized away. Try importing it using `ov::hint::compiled_blob` property to extend "
                       "its lifetime.");
    }

    if (_blob ==
        std::nullopt) {  // when compiling the model using Compiler in Driver, the blob is handled by the driver
        OPENVINO_THROW("No CiD is supported yet!");
    } else {  // in all other cases, the blob is handled by the plugin
        blobPtr = static_cast<const uint8_t*>(_blob->data());
        blobSize = _blob->get_byte_size();
    }

    if (blobSize > static_cast<decltype(blobSize)>(std::numeric_limits<std::streamsize>::max())) {
        OPENVINO_THROW("Blob size is too large to be represented on a std::streamsize!");
    }
    sink(ov::util::MemoryView(reinterpret_cast<const std::byte*>(blobPtr), blobSize));

    if (_logger.level() >= ov::log::Level::INFO) {
        std::uint32_t result = 1171117u;
        for (const uint8_t* it = blobPtr; it != blobPtr + blobSize; ++it) {
            result = ((result << 7) + result) + static_cast<uint32_t>(*it);
        }

        _logger.info("Blob size: %zu, hash: %x", blobSize, result);
    }

    size_t size = utils::align_size_to_standard_page_size(blobSize);
    size_t paddingSize = size - blobSize;
    if (paddingSize > 0) {
        const std::vector<uint8_t> padding(paddingSize, 0);
        sink(ov::util::as_memory_view(padding));
        _logger.info("Blob size with padding: %zu", size);
    }
    _logger.info("Write blob to stream successfully.");
    return size;
}

const NetworkMetadata& DynamicGraph::get_metadata() const {
    OPENVINO_ASSERT(_metadataInitialized.load(std::memory_order_acquire),
                    "DynamicGraph metadata is not initialized yet. The graph must be initialized first.");
    return _metadata;
}

void DynamicGraph::update_network_name(std::string_view name) {
    _metadata.name = name;
}

CommandQueueDesc DynamicGraph::get_command_queue_desc() const {
    std::lock_guard<std::mutex> lock(_commandQueueDescMutex);
    return _commandQueueDesc;
}

void DynamicGraph::set_workload_type(const ov::WorkloadType workloadType) {
    OPENVINO_ASSERT(_zeroInitStruct, "Driver is not initialized");

    std::lock_guard<std::mutex> lock(_commandQueueDescMutex);
    auto zeWorkloadType = zeroUtils::toZeQueueWorkloadType(workloadType);

    // If the graph already holds a command queue, that queue is the one used for execution,
    // so the workload type must be applied directly on it.
    if (_commandQueue && zeWorkloadType.has_value()) {
        // When shared common queue is disabled, workload type is set per command queue.
        // Update the existing queue if it has already been created.
        _commandQueue->setWorkloadType(zeWorkloadType.value());
        _workloadType = workloadType;
        return;
    }

    // Otherwise, the command queue is not created yet. Update the command queue descriptor,
    // since it will be used to create the command queue later.
    _commandQueueDesc.setWorkload(zeWorkloadType);
}

void DynamicGraph::set_model_priority(const ov::hint::Priority modelPriority) {
    OPENVINO_ASSERT(_zeroInitStruct, "Driver is not initialized");

    std::lock_guard<std::mutex> lock(_commandQueueDescMutex);
    auto zeModelPriority = zeroUtils::toZeQueuePriority(modelPriority);

    // If the graph already holds a command queue, that queue is the one used for execution,
    // so the priority must be applied on it (directly, or by recreating it on legacy drivers).
    if (_commandQueue) {
        if (_zeroInitStruct->isCommandQueueSetPrioritySupported()) {
            _commandQueue->setPriority(zeModelPriority);
            return;
        }

        // Legacy behavior: Create new command queue if setPriority is not supported.
        // When shared common queue is disabled, workload type is set per command queue.
        // Recreate the queue with the new priority while preserving the current workload type.
        if (_workloadType.has_value()) {
            auto zeWorkloadType = zeroUtils::toZeQueueWorkloadType(_workloadType.value());
            _commandQueueDesc.setWorkload(zeWorkloadType);
            _workloadType = std::nullopt;  // Clear the cached workload type after applying it to the new queue
        }

        _commandQueueDesc.setPriority(zeModelPriority);
        _commandQueue = ZeroCmdQueuePool::getInstance().getCommandQueue(_context, _device, _commandQueueDesc);
    }

    // Otherwise, the command queue is not created yet. Update the command queue descriptor,
    // since it will be used to create the command queue later.
    _commandQueueDesc.setPriority(zeModelPriority);
}

void* DynamicGraph::get_handle() const {
    return _engine;
}

CommandQueueDesc DynamicGraph::create_command_queue_desc(const CommandQueueParams& commandQueueParams) const {
    uint32_t commandQueueOptions = 0;
    if (commandQueueParams.turbo) {
        OPENVINO_ASSERT(_zeroInitStruct->getCommandQueueDdiTable().version() >= ZE_MAKE_VERSION(1, 0),
                        "Turbo is not supported by the current driver");
        _logger.debug("Set ZE_NPU_COMMAND_QUEUE_OPTION_TURBO in command queue options");
        commandQueueOptions = commandQueueOptions | ZE_NPU_COMMAND_QUEUE_OPTION_TURBO;
    }
    if (commandQueueParams.runInferencesSequentially) {
        OPENVINO_ASSERT(_zeroInitStruct->getCommandQueueDdiTable().version() >= ZE_MAKE_VERSION(1, 1),
                        "Running inferences sequentially is not supported by the current driver");
        _logger.debug("Set ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC in command queue options");
        commandQueueOptions = commandQueueOptions | ZE_NPU_COMMAND_QUEUE_OPTION_DEVICE_SYNC;
    }
    if (commandQueueParams.qos.has_value()) {
        _logger.warning("QOS is not supported yet for dynamic graphs, the value will be ignored");
    }

    return CommandQueueDesc{zeroUtils::toZeQueuePriority(commandQueueParams.modelPriority),
                            commandQueueParams.workloadType.has_value()
                                ? zeroUtils::toZeQueueWorkloadType(commandQueueParams.workloadType.value())
                                : std::nullopt,
                            std::nullopt,  // QoS is not supported yet for dynamic graphs
                            commandQueueOptions,
                            this,
                            commandQueueParams.sharedCommonQueue};
}

void DynamicGraph::initialize_impl(const Config& runtimeConfig) {
    _logger.debug("Graph initialize start");

    if (!_zeroInitStruct) {
        _logger.warning("Zero device is not available, skip graph initialize!");
        return;
    }

    // initialize VM execution engine, metadata, input&output descriptors
    initialize_engine(runtimeConfig);

    {
        std::lock_guard<std::mutex> lock(_commandQueueDescMutex);
        _commandQueueDesc = create_command_queue_desc(CommandQueueParams::from_config(runtimeConfig));

        if (!_commandQueueDesc.sharedCommonQueue()) {
            // Keep it alive per compiled model when the shared common queue feature is disabled.
            _commandQueue = ZeroCmdQueuePool::getInstance().getCommandQueue(_context, _device, _commandQueueDesc);
        }
    }

    _logger.debug("Graph initialize finish");

    // To ensure that the initialization of the graph does not exit prematurely due to nullptrs
    _init_completed.store(true, std::memory_order_release);
}

bool DynamicGraph::release_blob() {
    _logger.warning("Release blob is skipped, no handle for DynamicGraph");
    return false;
}

uint32_t DynamicGraph::get_unique_id() {
    return _uniqueId++;
}

void DynamicGraph::set_last_submitted_id(uint32_t id_index) {
    OPENVINO_THROW("Setting last submitted ID is not supported for DynamicGraph");
}

uint32_t DynamicGraph::get_last_submitted_id() const {
    OPENVINO_THROW("Getting last submitted ID is not supported for DynamicGraph");
}

DynamicGraph::~DynamicGraph() {
    if (_engine != nullptr) {
        npuVMRuntimeDestroy(_engine);
        _engine = nullptr;
    }
}

std::optional<bool> DynamicGraph::is_profiling_blob() const {
    _logger.warning("Profiling is not supported for DynamicGraph");
    return std::nullopt;
}

std::optional<std::string_view> DynamicGraph::get_compatibility_descriptor() const {
    _logger.warning("Compatibility descriptor is not supported for DynamicGraph");
    return std::nullopt;
}

BlobType DynamicGraph::get_blob_type() const {
    return _blobType;
}

}  // namespace intel_npu
