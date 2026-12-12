// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "zero_dynamic_pipeline.hpp"

#include <level_zero/ze_api.h>
#include <ze_graph_ext.h>

#include <algorithm>
#include <sstream>

#include "intel_npu/common/itt.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/prefix.hpp"
#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_cmd_queue_pool.hpp"
#include "intel_npu/utils/zero/zero_remote_tensor.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"
#include "zero_infer_request.hpp"

namespace intel_npu {

// Init _inputsMemRef and _outputsMemRef vectors
void DynamicArguments::setArgumentProperties(uint32_t argi,
                                             const void* argv,
                                             const ov::Shape& sizes,
                                             const std::vector<size_t>& strides) {
    auto assign_slot = [&](vm::MemRef& slot) {
        OPENVINO_ASSERT(strides.size() == sizes.size(),
                        "Updated shape and stride count mismatch: shape rank and stride count differ. Shape rank: ",
                        sizes.size(),
                        ", stride count: ",
                        strides.size());
        slot.setArg(argv);
        slot.setSize(sizes);
        slot.setStrides(ov::Strides(strides));
    };

    if (argi < _inputsMemRef.size()) {
        assign_slot(_inputsMemRef[argi]);
    } else {
        auto idx = argi - _inputsMemRef.size();
        if (idx < _outputsMemRef.size()) {
            assign_slot(_outputsMemRef[idx]);
        }
    }
}

DynamicPipeline::DynamicPipeline(const std::shared_ptr<ZeroInitStructsHolder>& init_structs,
                                 const std::shared_ptr<IGraph>& graph,
                                 const Config& config,
                                 const std::vector<std::vector<std::shared_ptr<ZeroTensor>>>& input_tensors,
                                 const std::vector<std::shared_ptr<ZeroTensor>>& output_tensors)
    : IPipeline(init_structs, graph, utils::DEFAULT_BATCH_SIZE, config, "DynamicPipeline") {
    OV_ITT_SCOPED_TASK(itt::domains::LevelZeroBackend, "Zero_infer_request::DynamicPipeline::DynamicPipeline");

    OPENVINO_ASSERT(!_run_inferences_sequentially, "In-order execution doesn't work for dynamic pipeline");

    _logger.debug("Initialization started");

    auto* vmRuntime = static_cast<vm::IRuntime*>(_graph->get_handle());
    OPENVINO_ASSERT(vmRuntime != nullptr, "DynamicPipeline requires a valid VM runtime");

    const auto commandQueueDesc = _graph->get_command_queue_desc();
    vm::ExecutionContextConfig ctxConfig{};
    ctxConfig.context = init_structs->getContext();
    ctxConfig.device = init_structs->getDevice();
    ctxConfig.commandQueue = commandQueueDesc.sharedCommonQueue() ? _command_queue->handle() : nullptr;
    ctxConfig.graphDdiTableExt = _init_structs->getGraphDdiTable().getImpl();
    ctxConfig.commandQueueDdiTableExt = _init_structs->getCommandQueueDdiTable().getImpl();
    _executionContext = vmRuntime->createExecutionContext(ctxConfig);
    if (commandQueueDesc.sharedCommonQueue()) {
        _vm_referenced_command_queues.push_back(_command_queue);
    }
    _runtime_config_command_queue_desc = commandQueueDesc;
    _runtime_config_command_queue_desc_valid = true;

    _logger.debug("Event pool and command queue setup completed");

    _command_list_group = std::make_unique<PipelinedCommandLists>();

    auto& commandLists = _command_list_group;
    commandLists->initArguments(_graph->get_metadata());
    auto& dynamicArguments = commandLists->getArguments();

    size_t io_index = 0;
    for (const auto& desc : _graph->get_metadata().inputs) {
        // DynamicPipeline does not currently support weightless model, just thrown exception.
        OPENVINO_ASSERT(!desc.isMainInputWeights,
                        "DynamicPipeline does not support weightless graphs (input '",
                        desc.nameFromCompiler,
                        "' is a main-input weight)");
        OPENVINO_ASSERT(input_tensors.at(io_index).size() == 1,
                        "DynamicPipeline requires one full-batch tensor per input");

        _logger.debug("Update tensor property for input desc index: %u", desc.indexUsedByDriver);
        const auto& tensor = input_tensors.at(io_index).at(SINGLE_TENSOR);
        dynamicArguments.setArgumentProperties(desc.indexUsedByDriver,
                                               tensor->data(),
                                               tensor->get_shape(),
                                               get_strides(*tensor));
        ++io_index;
    }

    io_index = 0;
    for (const auto& desc : _graph->get_metadata().outputs) {
        _logger.debug("Update tensor property for output desc index: %u", desc.indexUsedByDriver);
        const auto& tensor = output_tensors.at(io_index);
        dynamicArguments.setArgumentProperties(desc.indexUsedByDriver,
                                               tensor->data(),
                                               tensor->get_shape(),
                                               get_strides(*tensor));
        ++io_index;
    }
    _logger.debug("Initialization completed");
}

void DynamicPipeline::push() {
    _logger.debug("push - started");

    OPENVINO_ASSERT(_executionContext != nullptr, "DynamicPipeline requires a valid VM execution context");

    const auto commandQueueDesc = _graph->get_command_queue_desc();
    const bool commandQueueVersionChanged = (commandQueueDesc.key() != _command_queue->desc().key());

    vm::QueueConfigUpdate queueConfig{};

    if (commandQueueVersionChanged && commandQueueDesc.sharedCommonQueue()) {
        // The outgoing queue stays alive in _vm_referenced_command_queues until execute() rebinds off it.
        _command_queue = ZeroCmdQueuePool::getInstance().getCommandQueue(_init_structs, commandQueueDesc);
    }

    if (_runtime_config_command_queue_desc_valid) {
        queueConfig = build_queue_config_update(_runtime_config_command_queue_desc, commandQueueDesc);
    } else {
        _runtime_config_command_queue_desc = commandQueueDesc;
        _runtime_config_command_queue_desc_valid = true;
    }

    const auto commandQueueHandle = commandQueueDesc.sharedCommonQueue() ? _command_queue->handle() : nullptr;
    OV_ITT_TASK_CHAIN(ZERO_PIPELINE_IP_PUSH, itt::domains::LevelZeroBackend, "Pipeline", "push");
    auto& commandLists = _command_list_group;
    auto& dynamicArguments = commandLists->getArguments();
    if (_logger.level() >= ov::log::Level::DEBUG) {
        _logger.debug("push - inputs info for dynamic graph:");
        for (auto& memType : dynamicArguments._inputsMemRef) {
            _logger.debug("push - input: %s", memType.toString().c_str());
        }
        _logger.debug("push - outputs info for dynamic graph:");
        for (auto& memType : dynamicArguments._outputsMemRef) {
            _logger.debug("push - output: %s", memType.toString().c_str());
        }
    }

    execute_vm_runtime(dynamicArguments, commandQueueHandle, queueConfig);
    _runtime_config_command_queue_desc = commandQueueDesc;
    _runtime_config_command_queue_desc_valid = true;

    _logger.debug("push - completed");
}

vm::QueueConfigUpdate DynamicPipeline::build_queue_config_update(const CommandQueueDesc& previousCommandQueueDesc,
                                                                 const CommandQueueDesc& currentCommandQueueDesc) {
    vm::QueueConfigUpdate update{};
    if (previousCommandQueueDesc.priority() != currentCommandQueueDesc.priority()) {
        update.queuePriority = currentCommandQueueDesc.priority();
    }
    if (previousCommandQueueDesc.workload() != currentCommandQueueDesc.workload() &&
        currentCommandQueueDesc.workload().has_value()) {
        update.workloadType = currentCommandQueueDesc.workload().value();
    }
    return update;
}

void DynamicPipeline::execute_vm_runtime(DynamicArguments& args,
                                         ze_command_queue_handle_t commandQueue,
                                         const vm::QueueConfigUpdate& queueConfig) {
    _logger.debug("execute_vm_runtime - started");
    _logger.debug("execute_vm_runtime - calling VM execution context execute");

    try {
        _executionContext->execute(vm::Span<vm::MemRef>(args._inputsMemRef.data(), args._inputsMemRef.size()),
                                   vm::Span<vm::MemRef>(args._outputsMemRef.data(), args._outputsMemRef.size()),
                                   commandQueue,
                                   queueConfig);
    } catch (...) {
        if (commandQueue != nullptr) {
            auto& queues = _vm_referenced_command_queues;
            if (std::find(queues.begin(), queues.end(), _command_queue) == queues.end()) {
                queues.push_back(_command_queue);
            }
        }
        throw;
    }

    if (commandQueue != nullptr) {
        _vm_referenced_command_queues.assign(1, _command_queue);
    }

    _logger.debug("execute_vm_runtime - completed");
}

std::vector<ov::Shape> DynamicPipeline::predict_output_shapes(
    const std::vector<std::shared_ptr<ov::ITensor>>& inputTensors,
    const std::vector<std::shared_ptr<ov::ITensor>>& outputTensors) {
    _logger.debug("predict_output_shapes - started");

    OPENVINO_ASSERT(_executionContext != nullptr, "predict_output_shapes requires a valid VM execution context");

    // Convert OV tensors/metadata into MemRef descriptors. A nullptr tensor falls back to the graph metadata
    // max shape. This keeps MemRef/DynamicArguments knowledge confined to the pipeline layer.
    const auto& metadata = _graph->get_metadata();
    auto buildMemRefs = [](const std::vector<std::shared_ptr<ov::ITensor>>& tensors,
                           const std::vector<IODescriptor>& descriptors) {
        OPENVINO_ASSERT(tensors.size() == descriptors.size(),
                        "Tensor count does not match descriptor count: ",
                        tensors.size(),
                        " vs ",
                        descriptors.size());
        std::vector<vm::MemRef> memRefs(descriptors.size());
        for (size_t i = 0; i < memRefs.size(); ++i) {
            const auto& tensor = tensors.at(i);
            if (tensor != nullptr) {
                // Use userTensor or levelzero Tensor to update memref handle
                memRefs[i].set(get_tensor_data_ptr(tensor), 0, tensor);
            } else {
                // If all tensors are not set, use metadata
                memRefs[i].setArg(nullptr);
                memRefs[i].setOffset(0);
                // TODO : BatchSize not checked here
                memRefs[i].setSize(descriptors.at(i).shapeFromCompiler.get_max_shape());
                memRefs[i].updateStride();
            }
        }
        return memRefs;
    };

    std::vector<vm::MemRef> inputsMemRefs = buildMemRefs(inputTensors, metadata.inputs);
    std::vector<vm::MemRef> outputsMemRefs = buildMemRefs(outputTensors, metadata.outputs);

    // Snapshot the pre-prediction (input-derived) output shapes to detect shape changes after prediction.
    const std::vector<vm::MemRef> originalOutputMemRefs(outputsMemRefs);

    _executionContext->predictOutputShape(vm::Span<vm::MemRef>(inputsMemRefs.data(), inputsMemRefs.size()),
                                          vm::Span<vm::MemRef>(outputsMemRefs.data(), outputsMemRefs.size()));
    _logger.debug("Output shape prediction is done successfully.");

    // Build predicted output shapes (OV shapes) and detect whether prediction changed any
    // output shape vs the pre-prediction (input-derived) shapes. MemRef stays internal to the pipeline layer.
    std::vector<ov::Shape> predictedShapes(outputsMemRefs.size());
    bool outputShapeChanged = false;
    for (size_t i = 0; i < outputsMemRefs.size(); ++i) {
        ov::Shape shape;
        shape.reserve(static_cast<size_t>(outputsMemRefs[i].dimsCount));
        for (int64_t j = 0; j < outputsMemRefs[i].dimsCount; ++j) {
            shape.push_back(static_cast<size_t>(outputsMemRefs[i].sizes[j]));
        }

        predictedShapes[i] = std::move(shape);

        if (!outputShapeChanged && !outputsMemRefs[i].hasSameLayout(originalOutputMemRefs[i])) {
            outputShapeChanged = true;
        }
    }
    if (outputShapeChanged) {
        _logger.debug("predict_output_shapes - output shape change detected");
    }

    if (_logger.level() >= ov::log::Level::DEBUG) {
        for (size_t i = 0; i < predictedShapes.size(); ++i) {
            _logger.debug("predict_output_shapes - output %zu predicted shape: %s",
                          i,
                          predictedShapes[i].to_string().c_str());
        }
    }
    return predictedShapes;
}

void DynamicPipeline::pull() {
    _logger.debug("pull - started");
    OV_ITT_TASK_CHAIN(ZERO_PIPELINE_IP_PULL, itt::domains::LevelZeroBackend, "DynamicPipeline", "pull");

    OPENVINO_ASSERT(_executionContext != nullptr, "DynamicPipeline requires a valid VM execution context");
    _executionContext->hostSync();

    _logger.debug("pull - completed");
}

std::vector<ov::ProfilingInfo> DynamicPipeline::get_profiling_info() const {
    if (_config.has<PERF_COUNT>() && _config.get<PERF_COUNT>()) {
        _logger.warning("get_profiling_info - profiling is not supported for dynamic graphs");
    }
    return {};
}

void DynamicPipeline::reset() const {
    // No-op for the dynamic pipeline reset path.
}

void DynamicPipeline::update_graph_arguments(uint32_t index,
                                             const std::shared_ptr<ZeroTensor>& zeroTensor,
                                             const std::shared_ptr<ov::ITensor>& userTensor) {
    OV_ITT_TASK_CHAIN(ZERO_EXECUTOR_IP_UMCL, itt::domains::LevelZeroBackend, "DynamicPipeline", "updateCommandList");
    _logger.debug("update_graph_arguments - started");
    // This is the tensor with right shape and strides
    // The required check is already done in inferRequest
    const std::shared_ptr<ov::ITensor>& tensor = userTensor ? userTensor : zeroTensor;
    _command_list_group->updateMutableCommandList(index, zeroTensor->data(), get_strides(*tensor), tensor->get_shape());
    _logger.debug("update_graph_arguments - completed");
}

void DynamicPipeline::update_graph_arguments(uint32_t index,
                                             const std::shared_ptr<ZeroTensor>& zeroTensor,
                                             size_t batch_index,
                                             const std::shared_ptr<ov::ITensor>& userTensor) {
    OV_ITT_TASK_CHAIN(ZERO_EXECUTOR_IP_UMCL,
                      itt::domains::LevelZeroBackend,
                      "DynamicPipeline",
                      "updateCommandListIndex");
    _logger.debug("update_graph_arguments - update command list by index");
    // This is the tensor with right shape and strides
    // The required check is already done in inferRequest
    const std::shared_ptr<ov::ITensor>& tensor = userTensor ? userTensor : zeroTensor;
    OPENVINO_ASSERT(batch_index == 0, "DynamicPipeline owns only one command-list group");

    _command_list_group->updateMutableCommandList(index, zeroTensor->data(), get_strides(*tensor), tensor->get_shape());
}

}  // namespace intel_npu
