// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "zero_dynamic_infer_request.hpp"

#include <algorithm>

#include "intel_npu/common/itt.hpp"
#include "intel_npu/prefix.hpp"
#include "intel_npu/utils/utils.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "zero_variable_state.hpp"

using namespace intel_npu;

ZeroDynamicInferRequest::ZeroDynamicInferRequest(const std::shared_ptr<ZeroInitStructsHolder>& initStructs,
                                                 const std::shared_ptr<const ICompiledModel>& compiledModel,
                                                 const Config& config)
    : ZeroInferRequest(initStructs, compiledModel, config) {
    _logger.setName("ZeroDynamicInferRequest");
}

void ZeroDynamicInferRequest::setup_pipeline() {
    _logger.debug("setup_pipeline - started");
    // Checked before allocating any buffer
    for (const IODescriptor& inputDescriptor : _metadata.inputs) {
        OPENVINO_ASSERT(!inputDescriptor.isInitInputWeights,
                        "This path should not be used for running inferences for the \"init\" model");
    }

    std::optional<size_t> batchSize;
    if (_graph->get_kind() != GraphKind::Dynamic) {
        batchSize = _batchSize;
    }

    for (size_t inputIndex = 0; inputIndex < _metadata.inputs.size(); ++inputIndex) {
        if (_metadata.inputs.at(inputIndex).isMainInputWeights) {
            // These values were set while running the "WeightlessGraph::init" method
            continue;
        }

        if (is_batched_input(inputIndex) && batchSize.has_value()) {
            // One command list is created per sample of the batch, so the number of tensors set for this input must
            // match the batch size. Otherwise samples would be silently skipped (or the memory would be exceeded).
            // Only the inputs with a dynamic batch are reconciled with the batch size of the request, the rest keep
            // the batch size reported by the graph.
            if (std::find(_dynamicBatchInputs.begin(), _dynamicBatchInputs.end(), inputIndex) !=
                _dynamicBatchInputs.end()) {
                OPENVINO_ASSERT(get_user_inputs(inputIndex).size() == batchSize.value(),
                                "Input ",
                                _metadata.inputs.at(inputIndex).nodeFriendlyName,
                                " has ",
                                get_user_inputs(inputIndex).size(),
                                " tensors, which does not match the batch size ",
                                batchSize.value());
            }

            if (_initStructs->getMutableCommandListExtVersion() >= ZE_MAKE_VERSION(1, 0)) {
                _logger.debug("setup_pipeline - tensors %s were already allocated",
                              _metadata.inputs.at(inputIndex).nodeFriendlyName.c_str());
            } else {
                if (get_level_zero_input(inputIndex) == nullptr) {
                    get_level_zero_input(inputIndex) =
                        allocate_tensor(inputIndex, INPUT, get_user_inputs(inputIndex).size());
                }
            }
            continue;
        }

        if (get_level_zero_input(inputIndex)) {
            if (_dynamicBatchValueChanged && batchSize.has_value() &&
                get_level_zero_input(inputIndex)->get_shape()[utils::BATCH_AXIS] != batchSize.value()) {
                OPENVINO_THROW("Input tensor ",
                               _metadata.inputs.at(inputIndex).nodeFriendlyName.c_str(),
                               " has different batch size than other tensors.");
            }

            _logger.debug("setup_pipeline - tensor %s was already allocated and has size: %zu",
                          _metadata.inputs.at(inputIndex).nodeFriendlyName.c_str(),
                          get_level_zero_input(inputIndex)->get_byte_size());

            continue;
        }

        get_level_zero_input(inputIndex) = allocate_tensor(inputIndex, INPUT, batchSize);
        _logger.debug("setup_pipeline - new input tensor %s allocated, size: %zu",
                      _metadata.inputs.at(inputIndex).nodeFriendlyName.c_str(),
                      get_level_zero_input(inputIndex)->get_byte_size());
    }

    // Unlike ZeroInferRequest::setup_pipeline(), the output tensors are intentionally left unallocated here: the
    // real output shape is only known after the first VM-runtime prediction, which itself requires the pipeline to
    // exist. create_pipeline_impl() predicts the shapes right after constructing the pipeline and allocates each
    // output at its predicted shape before returning.
    _logger.debug("setup_pipeline - initialization completed");

    // Set new tensors and reset variable state flag if memory updated before creating the pipeline
    _logger.debug("setup_pipeline - set new tensors and reset variable state flag if memory updated "
                  "before creating the pipeline");
    for (const auto& variableState : _variableStates) {
        auto zeroState = std::dynamic_pointer_cast<ZeroVariableState>(variableState._ptr);
        OPENVINO_ASSERT(zeroState != nullptr, "State is not compatible with NPU plugin");

        if (zeroState->state_update_pending()) {
            _logger.debug("setup_pipeline - user state tensor should be updated");

            get_user_input(zeroState->get_tensor_index()) = zeroState->get_user_state();
            _userOutputTensors.at(zeroState->get_related_tensor_index()) = zeroState->get_user_state();
            zeroState->clear_state_update_pending();

            if (zeroState->zero_state_update_pending()) {
                _logger.debug("setup_pipeline - level zero state tensor should be updated");

                get_level_zero_input(zeroState->get_tensor_index()) = zeroState->get_zero_state();
                _levelZeroOutputTensors.at(zeroState->get_related_tensor_index()) = zeroState->get_zero_state();
                zeroState->clear_zero_state_update_pending();
            }
        }
    }

    create_pipeline_impl();
}

void ZeroDynamicInferRequest::create_pipeline_impl() {
    _logger.debug("create_pipeline_impl - constructing pipeline");
    // Construct pipeline. The pipeline owns the VM execution context shared by shape prediction and execution.
    // Outputs are still unallocated at this point (see setup_pipeline()); the pipeline tolerates null output
    // tensors, keeping placeholder arguments (metadata max shape, null pointer) for them until they are allocated
    // and wired in below.
    _pipeline = std::make_unique<DynamicPipeline>(_initStructs,
                                                  _graph,
                                                  _config,
                                                  _levelZeroInputTensors,
                                                  _levelZeroOutputTensors);

    // Predict the real output shapes before allocating any output tensor, so the very first allocation is sized
    // according to the current inputs instead of the compiler's absolute max shape, which can exhaust host memory
    // (ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY). This only needs the pipeline's VM execution context and graph handle,
    // not the (still unallocated) output tensors themselves.
    predict_output_shapes(_predictedShapes);

    for (size_t outputIndex = 0; outputIndex < _levelZeroOutputTensors.size(); ++outputIndex) {
        auto& levelZeroTensor = _levelZeroOutputTensors.at(outputIndex);
        if (levelZeroTensor != nullptr) {
            continue;
        }

        // allocate_tensor() picks up the predicted shape from _predictedShapes filled above (or falls back to the
        // compiler's max shape if prediction did not run, e.g. no input was set yet).
        levelZeroTensor = allocate_tensor(outputIndex, OUTPUT, std::nullopt);
        OPENVINO_ASSERT(levelZeroTensor->data(), "Empty buffer");
        _pipeline->update_graph_arguments(_metadata.outputs.at(outputIndex).indexUsedByDriver, levelZeroTensor);
    }

    _logger.debug("create_pipeline_impl - completed");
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
        _logger.debug("allocate_tensor - update input descriptor with shape from user input: %s instead of %s",
                      get_user_input(index)->get_shape().to_string().c_str(),
                      descriptor.shapeFromCompiler.to_string().c_str());
        descriptor.shapeFromCompiler = get_user_input(index)->get_shape();
    } else if (!isInput && _userOutputTensors.at(index) != nullptr) {
        _logger.debug("allocate_tensor - update output descriptor with shape from user output: %s instead of %s",
                      _userOutputTensors.at(index)->get_shape().to_string().c_str(),
                      descriptor.shapeFromCompiler.to_string().c_str());
        descriptor.shapeFromCompiler = _userOutputTensors.at(index)->get_shape();
    } else if (!isInput && index < _predictedShapes.size()) {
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
    // Create (or reuse) the dynamic pipeline first. Shape prediction now runs through the pipeline instance and
    // shares the pipeline-owned VM execution context with execution.
    prepare_inputs();

    const bool requiresOutputShapePrediction =
        std::any_of(_metadata.outputs.begin(), _metadata.outputs.end(), [](const IODescriptor& output) {
            // Compiler metadata may contain static allocation maxima for dynamic IR outputs.
            return !output.shapeFromIRModel.has_value() || output.shapeFromIRModel->is_dynamic();
        });
    // Only outputs known to be static in IR metadata can skip the optional VM output_shape entrypoint.
    if (requiresOutputShapePrediction) {
        // Predict dynamic output shapes and validate user output tensors; prepare_outputs() then resizes the Level
        // Zero output buffers to the predicted shapes.
        predict_output_shapes(_predictedShapes);
        check_tensor_and_predicted_shapes(_predictedShapes);
    }
    prepare_outputs();

    OV_ITT_TASK_NEXT(ZERO_INFER, "push");
    _pipeline->push();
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

        OPENVINO_ASSERT(_pipeline != nullptr, "Dynamic pipeline must be created before predicting output shapes");
        // ZeroDynamicInferRequest always constructs a DynamicPipeline in create_pipeline_impl,
        // so this downcast is safe.
        predictedShapes =
            static_cast<DynamicPipeline*>(_pipeline.get())->predict_output_shapes(inputTensors, outputTensors);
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
