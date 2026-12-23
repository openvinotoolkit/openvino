// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "zero_dynamic_infer_request.hpp"

#include <algorithm>

#include "intel_npu/common/itt.hpp"
#include "intel_npu/prefix.hpp"
#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/zero/zero_cmd_queue_pool.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "zero_variable_state.hpp"

using namespace intel_npu;

ZeroDynamicInferRequest::ZeroDynamicInferRequest(const std::shared_ptr<ZeroInitStructsHolder>& initStructs,
                                                 const std::shared_ptr<const ICompiledModel>& compiledModel,
                                                 const Config& config)
    : ZeroInferRequest(initStructs, compiledModel, config) {
    _logger.setName("ZeroDynamicInferRequest");
}

void ZeroDynamicInferRequest::create_pipeline_impl() {
    _logger.debug("create_pipeline_impl - constructing pipeline");
    // Outputs were already allocated and predicted by the base class's setup_pipeline()/allocate_tensor(), so the
    // pipeline constructor wires them into the graph arguments directly; no post-construction
    // update_graph_arguments() loop is needed.
    _pipeline = std::make_unique<DynamicPipeline>(_initStructs,
                                                  _graph,
                                                  _config,
                                                  _levelZeroInputTensors,
                                                  _levelZeroOutputTensors,
                                                  _executionContext);

    _logger.debug("create_pipeline_impl - completed");
}

npu_vm_runtime_execution_context_handle_t ZeroDynamicInferRequest::ensure_execution_context() {
    if (_executionContext->handle() == nullptr) {
        // Serialize against concurrent first inferences from other requests sharing this graph: ensure() calls
        // npuVMRuntimeCreateExecutionContext2(), which writes shared runtime fields without locking. Use the same
        // mutex that prepare_inputs() holds while calling setup_pipeline()/create_pipeline_impl().
        std::lock_guard<std::mutex> lock(_graph->get_mutex());

        const auto commandQueueDesc = _graph->get_command_queue_desc();
        // The pool hands the same queue to the pipeline created later, as long as the context keeps it alive.
        const auto commandQueue = commandQueueDesc.sharedCommonQueue()
                                      ? ZeroCmdQueuePool::getInstance().getCommandQueue(_initStructs->getZeroContext(),
                                                                                        _initStructs->getZeroDevice(),
                                                                                        commandQueueDesc)
                                      : nullptr;
        _executionContext->ensure(static_cast<npu_vm_runtime_handle_t>(_graph->get_handle()),
                                  _initStructs->getContext(),
                                  _initStructs->getDevice(),
                                  commandQueue,
                                  commandQueueDesc,
                                  _initStructs->getGraphDdiTable().getImpl(),
                                  _initStructs->getCommandQueueDdiTable().getImpl());
    }
    return _executionContext->handle();
}

void ZeroDynamicInferRequest::sync_zero_tensor_with_graph(const ZeroInferRequest::FoundPort& foundPort,
                                                          const ov::SoPtr<ov::ITensor>& tensor) {
    OV_ITT_TASK_CHAIN(ZERO_SET_TENSOR,
                      itt::domains::LevelZeroBackend,
                      "ZeroDynamicInferRequest",
                      "sync_zero_tensor_with_graph");
    if (_initStructs->getMutableCommandListExtVersion() >= ZE_MAKE_VERSION(1, 0)) {
        auto& levelZeroTensor =
            foundPort.is_input() ? get_level_zero_input(foundPort.idx) : _levelZeroOutputTensors.at(foundPort.idx);

        const auto originalShape =
            levelZeroTensor != nullptr ? std::make_optional(levelZeroTensor->get_shape()) : std::nullopt;

        try {
            _logger.debug("sync_zero_tensor_with_graph - create zero tensor");
            OV_ITT_TASK_NEXT(ZERO_SET_TENSOR, "create zero tensor");
            // Try to use the user tensor directly if its underlying data is already allocated in the same Level Zero
            // context.
            const auto& metadata = foundPort.is_input() ? _metadata.inputs : _metadata.outputs;
            const AllocationInfo importInfo(memory_purpose::unknown,
                                            make_allocation_name(name_origin::port,
                                                                 metadata.at(foundPort.idx).nameFromCompiler,
                                                                 tensor->get_element_type(),
                                                                 tensor->get_shape()));
            levelZeroTensor = std::make_shared<ZeroTensor>(_initStructs, tensor, importInfo);
        } catch (const ZeroMemException& exception) {
            _logger.debug("sync_zero_tensor_with_graph - exception caught while trying to create a Level Zero tensor "
                          "from the user tensor: %s",
                          exception.what());

            // Check if the current Level Zero tensor was previously shared with the user. If so, it cannot be reused;
            // allocate a new tensor to back up the user tensor (which cannot be imported or used directly).
            if (levelZeroTensor == nullptr || !levelZeroTensor->can_be_reused() ||
                (levelZeroTensor != nullptr && (levelZeroTensor->get_byte_size() < tensor->get_byte_size()))) {
                _logger.debug("sync_zero_tensor_with_graph - allocate locally L0 tensor");
                OV_ITT_TASK_NEXT(ZERO_SET_TENSOR, "allocate tensor");

                levelZeroTensor = allocate_tensor(foundPort.idx, foundPort.is_input());
            } else {
                _logger.debug("sync_zero_tensor_with_graph - reusing the level zero tensor since it is not shared with "
                              "the user, and old L0 tensor is large enough");
                levelZeroTensor->set_shape(tensor->get_shape());
            }
        }

        if (_pipelineIsCreated) {
            _logger.debug("sync_zero_tensor_with_graph - update graph arguments");

            OPENVINO_ASSERT(levelZeroTensor->data(), "Empty buffer");

            OV_ITT_TASK_NEXT(ZERO_SET_TENSOR, "update_graph_arguments");
            if (originalShape.has_value() && originalShape.value() != tensor->get_shape()) {
                _logger.debug("sync_zero_tensor_with_graph - update graph arguments with user tensor pointer since "
                              "shape is changed");
                _pipeline->update_graph_arguments(foundPort.is_input()
                                                      ? _metadata.inputs.at(foundPort.idx).indexUsedByDriver
                                                      : _metadata.outputs.at(foundPort.idx).indexUsedByDriver,
                                                  levelZeroTensor,
                                                  tensor._ptr);
                _isTensorChanged = true;
            } else {
                // This L0 tensor shall have same info with user tensor
                _logger.debug("sync_zero_tensor_with_graph - update graph arguments without user tensor pointer since "
                              "shape is not changed");
                _pipeline->update_graph_arguments(foundPort.is_input()
                                                      ? _metadata.inputs.at(foundPort.idx).indexUsedByDriver
                                                      : _metadata.outputs.at(foundPort.idx).indexUsedByDriver,
                                                  levelZeroTensor);
            }
        }
    }
    if (!_pipelineIsCreated) {
        // If pipeline is not created, need to predict real output shape
        _isTensorChanged = true;
    }
    // If command list updates are not supported, fallback to copying tensors every time.
}

void ZeroDynamicInferRequest::sync_zero_tensors_with_graph(const ZeroInferRequest::FoundPort& foundPort,
                                                           const std::vector<ov::SoPtr<ov::ITensor>>& tensors,
                                                           const std::optional<size_t>&) {
    OV_ITT_TASK_CHAIN(ZERO_SET_TENSORS,
                      itt::domains::LevelZeroBackend,
                      "ZeroDynamicInferRequest",
                      "sync_zero_tensors_with_graph");
    auto& levelZeroTensors = get_level_zero_inputs(foundPort.idx);
    levelZeroTensors.resize(1);
    auto& levelZeroTensor = get_level_zero_input(foundPort.idx);

    ov::Shape batchedShape = tensors.at(SINGLE_TENSOR)->get_shape();
    batchedShape[utils::BATCH_AXIS] = tensors.size();
    const bool inputShapeChanged = levelZeroTensor == nullptr || levelZeroTensor->get_shape() != batchedShape;

    if (levelZeroTensor == nullptr || !levelZeroTensor->can_be_reused()) {
        levelZeroTensor = allocate_tensor(foundPort.idx, INPUT);
    } else {
        levelZeroTensor->set_shape(batchedShape);
    }

    const auto& userTensorElementType = tensors.at(SINGLE_TENSOR)->get_element_type();
    if (userTensorElementType == ov::element::boolean && levelZeroTensor->get_element_type() == ov::element::u8) {
        levelZeroTensor->set_element_type(userTensorElementType);
    }

    if (_pipelineIsCreated) {
        OPENVINO_ASSERT(levelZeroTensor->data(), "Empty buffer");
        OV_ITT_TASK_NEXT(ZERO_SET_TENSORS, "update_graph_arguments");
        _pipeline->update_graph_arguments(_metadata.inputs.at(foundPort.idx).indexUsedByDriver, levelZeroTensor);
    }

    // Preserve shape changes from other inputs until the next inference predicts all output shapes.
    _isTensorChanged = _isTensorChanged || !_pipelineIsCreated || inputShapeChanged;
}

std::shared_ptr<ZeroTensor> ZeroDynamicInferRequest::allocate_tensor(const size_t index,
                                                                     const bool isInput,
                                                                     const std::optional<std::size_t>&) const {
    IODescriptor descriptor = isInput ? _metadata.inputs.at(index) : _metadata.outputs.at(index);
    // Create new IODescriptor based on user input|output and descriptor
    if (isInput && get_user_input(index) != nullptr) {
        // Input tensor: a user-provided tensor already exists for this input, so use its shape instead of the
        // compiler's absolute max shape.
        _logger.debug("allocate_tensor - update input descriptor with shape from user input: %s instead of %s",
                      get_user_input(index)->get_shape().to_string().c_str(),
                      descriptor.shapeFromCompiler.to_string().c_str());
        descriptor.shapeFromCompiler = get_user_input(index)->get_shape();
    } else if (!isInput && _userOutputTensors.at(index) != nullptr) {
        // Output tensor: a user-provided tensor already exists for this output, so use its shape instead of the
        // compiler's absolute max shape.
        _logger.debug("allocate_tensor - update output descriptor with shape from user output: %s instead of %s",
                      _userOutputTensors.at(index)->get_shape().to_string().c_str(),
                      descriptor.shapeFromCompiler.to_string().c_str());
        descriptor.shapeFromCompiler = _userOutputTensors.at(index)->get_shape();
    } else if (!isInput && _predictedShapes.size() != 0) {
        // No user-provided output tensor yet: use the shape predicted by the VM runtime instead of the compiler's
        // absolute max shape, to avoid allocating a tensor far larger than what is actually needed.
        _logger.debug("allocate_tensor - update output descriptor with predicted shape: %s instead of %s",
                      _predictedShapes.at(index).to_string().c_str(),
                      descriptor.shapeFromCompiler.to_string().c_str());
        descriptor.shapeFromCompiler = _predictedShapes.at(index);
    }

    check_network_precision(descriptor.precision);

    ov::Shape allocatedTensorShape = descriptor.shapeFromCompiler.get_max_shape();

    if (isInput && is_batched_input(index)) {
        allocatedTensorShape[utils::BATCH_AXIS] = get_user_inputs(index).size();
    }

    auto tensor = std::make_shared<ZeroTensor>(_initStructs,
                                               descriptor.precision,
                                               allocatedTensorShape,
                                               isInput,
                                               AllocationInfo(isInput ? memory_purpose::input : memory_purpose::output,
                                                              make_allocation_name(name_origin::port,
                                                                                   descriptor.nameFromCompiler,
                                                                                   descriptor.precision,
                                                                                   allocatedTensorShape)));

    if (isInput) {
        if (get_user_input(index) == nullptr) {
            get_user_input(index) = tensor;
        }
    } else if (_userOutputTensors.at(index) == nullptr) {
        _userOutputTensors.at(index) = tensor;
    }

    return tensor;
}

void ZeroDynamicInferRequest::infer_async() {
    _logger.debug("infer_async - started");
    OV_ITT_TASK_CHAIN(ZERO_INFER, itt::domains::LevelZeroBackend, "infer_async", "start");

    const bool requiresOutputShapePrediction =
        std::any_of(_metadata.outputs.begin(), _metadata.outputs.end(), [](const IODescriptor& output) {
            // Compiler metadata may contain static allocation maxima for dynamic IR outputs.
            return !output.shapeFromIRModel.has_value() || output.shapeFromIRModel->is_dynamic();
        });
    // Only outputs known to be static in IR metadata can skip the optional VM output_shape entrypoint.
    _logger.debug("infer_async - requiresOutputShapePrediction: %d", requiresOutputShapePrediction);

    if (requiresOutputShapePrediction) {
        // Runs before prepare_inputs(), and therefore before setup_pipeline() (which allocates outputs using the
        // predicted shapes via allocate_tensor()), so an undersized user output is rejected before any input is
        // copied or the pipeline is created. prepare_outputs() then resizes the Level Zero output buffers to the
        // predicted shapes.
        allocate_default_inputs();
        predict_output_shapes(_predictedShapes);
        check_tensor_and_predicted_shapes(_predictedShapes);
    }
    prepare_inputs();
    prepare_outputs();

    OV_ITT_TASK_NEXT(ZERO_INFER, "push");
    _pipeline->push();
}

void ZeroDynamicInferRequest::allocate_default_inputs() {
    for (size_t inputIndex = 0; inputIndex < _metadata.inputs.size(); ++inputIndex) {
        const IODescriptor& inputDescriptor = _metadata.inputs.at(inputIndex);

        if (inputDescriptor.isMainInputWeights || inputDescriptor.isShapeTensor || inputDescriptor.isStateInput ||
            is_batched_input(inputIndex)) {
            // Main input weights are set during "WeightlessGraph::init"; shape tensors and states are allocated in
            // the constructor; batched inputs require an explicit set_tensors() call. None of these can be left at
            // a "default" with no buffer at this point.
            continue;
        }

        if (get_user_input(inputIndex) == nullptr && get_level_zero_input(inputIndex) == nullptr) {
            _logger.debug("allocate_default_inputs - allocating default buffer for input left at its default: %s",
                          inputDescriptor.nodeFriendlyName.c_str());
            // allocate_tensor() also assigns the new tensor to get_user_input(inputIndex) since it is null, so both
            // the user-facing and Level Zero input point to the same buffer, same as setup_pipeline() would do
            // later for a default input.
            get_level_zero_input(inputIndex) = allocate_tensor(inputIndex, INPUT);
        }
    }
}

void ZeroDynamicInferRequest::predict_output_shapes(std::vector<ov::Shape>& predictedShapes) {
    // TODO: If current output tensor is not large enough to be compatible with input tensor, need recreate pipeline
    // But reshape ZeroTensor can be used to avoid recreate pipeline now

    // Predict output shapes based on current inputs. The infer request only deals with tensors/OV shapes;
    // MemRef packing is done inside the pipeline layer.
    predictedShapes.clear();

    if (_graph->get_handle() != nullptr && _isTensorChanged) {
        std::vector<std::shared_ptr<ov::ITensor>> inputTensors(_metadata.inputs.size());
        std::vector<std::shared_ptr<ov::ITensor>> outputTensors(_metadata.outputs.size());

        // TODO: Support Batch later
        // Update input Info
        // A null entry lets the pipeline fall back to the graph metadata max shape.
        for (size_t i = 0; i < inputTensors.size(); ++i) {
            const auto& userTensor = get_user_input(i);
            if (is_batched_input(i)) {
                inputTensors[i] = get_level_zero_input(i);
            } else if (userTensor != nullptr) {
                // If userTensor is set, use userTensor to update memref handle in prediction
                inputTensors[i] = userTensor._ptr;
            } else {
                // If userTensor is not set, use levelZeroTensor
                inputTensors[i] = get_level_zero_input(i);
            }
        }
        // Update output Info
        for (size_t i = 0; i < outputTensors.size(); ++i) {
            const auto& userTensor = _userOutputTensors.at(i);
            if (userTensor != nullptr) {
                // If userTensor is set, use userTensor to update memref handle in prediction
                outputTensors[i] = userTensor._ptr;
            } else {
                // If userTensor is not set, use levelZeroTensor
                outputTensors[i] = _levelZeroOutputTensors.at(i);
            }
        }

        predictedShapes = predict_vm_output_shapes(static_cast<npu_vm_runtime_handle_t>(_graph->get_handle()),
                                                   ensure_execution_context(),
                                                   _metadata,
                                                   inputTensors,
                                                   outputTensors,
                                                   _logger);
    }
}

void ZeroDynamicInferRequest::check_tensor_and_predicted_shapes(const std::vector<ov::Shape>& predictedShapes) {
    if (predictedShapes.empty()) {
        _logger.debug("check_tensor_and_predicted_shapes - no output props to check, skip check");
        return;
    }
    // check_tensor in set_tensor already checked the input tensor and output tensor with metadata
    // Check again here to see if the shape is right compared with predicted shape
    // If user set output tensor, need check if the tensor is large enough
    for (size_t i = 0; i < _userOutputTensors.size(); i++) {
        auto& userTensor = _userOutputTensors.at(i);
        auto zeroTensor = std::dynamic_pointer_cast<ZeroTensor>(userTensor._ptr);
        auto& levelZeroTensor = _levelZeroOutputTensors.at(i);
        if (levelZeroTensor != nullptr && zeroTensor != nullptr && zeroTensor == levelZeroTensor) {
            // If user output tensor is ZeroTensor, no need check size here
            // These tensors are allocated by plugin and reshape will used later to resize tensor
            _logger.debug("check_tensor_and_predicted_shapes - output tensor %zu is ZeroTensor, skip size check", i);
            continue;
        }

        const ov::Shape& predictedShape = predictedShapes[i];
        if (userTensor != nullptr) {
            // User set output tensor, need check size and throw exception if not large enough
            if (shape_size(userTensor->get_shape()) < shape_size(predictedShape)) {
                _logger.error("check_tensor_and_predicted_shapes - user output tensor %zu shape %s is different from "
                              "predicted shape %s, can not run inference",
                              i,
                              userTensor->get_shape().to_string().c_str(),
                              predictedShape.to_string().c_str());
                OPENVINO_THROW("User output tensor shape is smaller than predicted shape.");
            }
        }

        if (levelZeroTensor != nullptr) {
            if (shape_size(levelZeroTensor->get_shape()) < shape_size(predictedShape)) {
                // Local levelZero output tensor is not large enough, reshape will solve issue
                _logger.debug("check_tensor_and_predicted_shapes - LevelZero output tensor %zu shape %s is smaller "
                              "than predicted shape %s, need recreate pipeline",
                              i,
                              levelZeroTensor->get_shape().to_string().c_str(),
                              predictedShape.to_string().c_str());
            }
        }
    }
}

void ZeroDynamicInferRequest::prepare_outputs() {
    OV_ITT_TASK_CHAIN(ZERO_INFER, itt::domains::LevelZeroBackend, "infer_async", "prepare_outputs");
    // Resize outputs to the predicted shapes only when a tensor change triggered a fresh prediction.
    const bool reshapeToPredicted = !_predictedShapes.empty() && _isTensorChanged;

    for (size_t outputIndex = 0; outputIndex < _levelZeroOutputTensors.size(); ++outputIndex) {
        auto& levelZeroTensor = _levelZeroOutputTensors.at(outputIndex);
        OPENVINO_ASSERT(levelZeroTensor, "Output zero tensor is not allocated.");

        bool graphArgsNeedUpdate = false;

        // Ensure the output buffer is allocated (former base prepare_outputs behavior).
        if (levelZeroTensor->data() == nullptr) {
            levelZeroTensor->allocate_data();
            graphArgsNeedUpdate = true;
        }

        // Resize the output buffer to the predicted shape (former update_tensor behavior). set_shape may
        // reallocate the buffer, so the single graph-argument refresh below must run after it.
        if (reshapeToPredicted) {
            const ov::Shape& predictedShape = _predictedShapes[outputIndex];
            if (levelZeroTensor->get_shape() != predictedShape) {
                _logger.info("prepare_outputs - reshape output tensor %zu from %s to predicted shape %s",
                             outputIndex,
                             levelZeroTensor->get_shape().to_string().c_str(),
                             predictedShape.to_string().c_str());
                levelZeroTensor->set_shape(predictedShape);
                graphArgsNeedUpdate = true;
            }
        }

        if (graphArgsNeedUpdate) {
            _pipeline->update_graph_arguments(_metadata.outputs.at(outputIndex).indexUsedByDriver, levelZeroTensor);
        }
    }

    _isTensorChanged = false;
}
