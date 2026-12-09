// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "zero_dynamic_infer_request.hpp"

#include "intel_npu/common/itt.hpp"
#include "intel_npu/prefix.hpp"
#include "intel_npu/utils/utils.hpp"
#include "openvino/runtime/make_tensor.hpp"

using namespace intel_npu;

ZeroDynamicInferRequest::ZeroDynamicInferRequest(const std::shared_ptr<ZeroInitStructsHolder>& initStructs,
                                                 const std::shared_ptr<const ICompiledModel>& compiledModel,
                                                 const Config& config)
    : ZeroInferRequest(initStructs, compiledModel, config) {
    _logger.setName("ZeroDynamicInferRequest");
}

void ZeroDynamicInferRequest::create_pipeline_impl() {
    _logger.debug("create_pipeline_impl - constructing pipeline");
    // Construct pipeline. The pipeline owns the VM execution context shared by shape prediction and execution.
    _pipeline = std::make_unique<DynamicPipeline>(_initStructs,
                                                  _graph,
                                                  _config,
                                                  _levelZeroInputTensors,
                                                  _levelZeroOutputTensors);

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

        const auto& descriptor =
            foundPort.is_input() ? _metadata.inputs.at(foundPort.idx) : _metadata.outputs.at(foundPort.idx);
        const bool keepMaxShape = descriptor.relatedDescriptorIndex.has_value();

        if (keepMaxShape) {
            if (levelZeroTensor == nullptr || !levelZeroTensor->can_be_reused()) {
                levelZeroTensor = allocate_tensor(foundPort.idx, foundPort.is_input());
            }
        } else {
            try {
                _logger.debug("sync_zero_tensor_with_graph - create zero tensor");
                OV_ITT_TASK_NEXT(ZERO_SET_TENSOR, "create zero tensor");
                levelZeroTensor = std::make_shared<ZeroTensor>(_initStructs, tensor);
            } catch (const ZeroMemException& exception) {
                _logger.debug(
                    "sync_zero_tensor_with_graph - exception caught while trying to create a Level Zero tensor "
                    "from the user tensor: %s",
                    exception.what());

                if (levelZeroTensor == nullptr || !levelZeroTensor->can_be_reused() ||
                    levelZeroTensor->get_byte_size() < tensor->get_byte_size()) {
                    _logger.debug("sync_zero_tensor_with_graph - allocate locally L0 tensor");
                    OV_ITT_TASK_NEXT(ZERO_SET_TENSOR, "allocate tensor");
                    levelZeroTensor = allocate_tensor(foundPort.idx, foundPort.is_input());
                } else {
                    _logger.debug(
                        "sync_zero_tensor_with_graph - reusing the level zero tensor since it is not shared with "
                        "the user, and old L0 tensor is large enough");
                    levelZeroTensor->set_shape(tensor->get_shape());
                }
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
    } else if (!_metadata.inputs.at(foundPort.idx).relatedDescriptorIndex.has_value()) {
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

namespace {

ov::Shape getInitialDynamicTensorShape(const intel_npu::IODescriptor& descriptor,
                                       const ov::SoPtr<ov::ITensor>& userTensor) {
    if (descriptor.relatedDescriptorIndex.has_value()) {
        return descriptor.shapeFromCompiler.get_max_shape();
    }

    if (userTensor != nullptr) {
        return userTensor->get_shape();
    }

    if (descriptor.shapeFromIRModel.has_value() && descriptor.shapeFromIRModel->is_static()) {
        return descriptor.shapeFromIRModel->get_shape();
    }

    // No user tensor was provided for a dynamic, non-related output: allocate a small placeholder shape instead of
    // the compiler-reported maximum. This avoids an eager host allocation sized at the maximum. It is safe only
    // because predict_output_shapes() passes a null tensor for this exact case (no user tensor, no related
    // descriptor): the VM runtime then predicts shapes against the compiler max bound taken directly from graph
    // metadata, never against this placeholder tensor's declared shape. prepare_outputs() grows the tensor (via
    // set_shape()) to the real predicted shape before every inference, so the placeholder shape is never used for
    // execution either.
    auto clamp_min_shape = [](const ov::PartialShape& shape) {
        const auto minShape = shape.get_min_shape();
        ov::Shape result;
        result.reserve(minShape.size());
        for (const auto& dim : minShape) {
            result.push_back(dim == 0 ? 1 : dim);
        }
        return result;
    };

    if (descriptor.shapeFromIRModel.has_value() && descriptor.shapeFromIRModel->is_dynamic()) {
        return clamp_min_shape(*descriptor.shapeFromIRModel);
    }

    if (descriptor.shapeFromCompiler.rank().is_static()) {
        return clamp_min_shape(descriptor.shapeFromCompiler);
    }

    return descriptor.shapeFromCompiler.get_shape();
}

}  // namespace

std::shared_ptr<ZeroTensor> ZeroDynamicInferRequest::allocate_tensor(const size_t index,
                                                                     const bool isInput,
                                                                     const std::optional<std::size_t>&) const {
    IODescriptor descriptor = isInput ? _metadata.inputs.at(index) : _metadata.outputs.at(index);
    const auto userTensor = isInput ? get_user_input(index) : _userOutputTensors.at(index);

    check_network_precision(descriptor.precision);

    ov::Shape allocatedTensorShape = getInitialDynamicTensorShape(descriptor, userTensor);

    if (isInput && is_batched_input(index) && !descriptor.relatedDescriptorIndex.has_value()) {
        const auto& batchedInputs = get_user_inputs(index);
        if (!batchedInputs.empty()) {
            allocatedTensorShape[utils::BATCH_AXIS] = batchedInputs.size();
        }
    }

    auto tensor = std::make_shared<ZeroTensor>(_initStructs, descriptor.precision, allocatedTensorShape, isInput);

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
    if (requiresOutputShapePrediction && (_predictedShapes.empty() || _isTensorChanged)) {
        // Predict dynamic output shapes and validate user output tensors; prepare_outputs() then resizes the Level
        // Zero output buffers to the predicted shapes. _predictedShapes is empty before the first inference, even
        // when no set_tensor() call marked the request as changed.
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

    if (_graph->get_handle() != nullptr) {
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
                // If userTensor is not set, use levelZeroTensor. getInitialDynamicTensorShape() already allocates
                // this tensor at the compiler max shape for dynamic descriptors, so it is a safe, consistent size
                // to both predict against and later execute the real inference with.
                inputTensors[i] = get_level_zero_input(i);
            }
        }
        // Update output Info
        for (size_t i = 0; i < outputTensors.size(); ++i) {
            const auto& userTensor = _userOutputTensors.at(i);
            if (userTensor != nullptr) {
                // If userTensor is set, use userTensor to update memref handle in prediction
                outputTensors[i] = userTensor._ptr;
            } else if (_metadata.outputs.at(i).relatedDescriptorIndex.has_value()) {
                // Plugin-owned, related-descriptor outputs (e.g. state tensors) are always allocated at the
                // compiler max shape and may carry real data the VM needs for prediction, so use the tensor itself.
                outputTensors[i] = _levelZeroOutputTensors.at(i);
            } else {
                // Plugin-owned output with no related descriptor: the Level Zero tensor may be allocated below the
                // compiler max shape (see getInitialDynamicTensorShape). A null entry lets the pipeline fall back to
                // the graph metadata max shape for prediction, decoupling the declared prediction bound from this
                // tensor's actual (possibly smaller) backing buffer.
                outputTensors[i] = nullptr;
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
    const bool reshapeToPredicted = !_predictedShapes.empty();

    for (size_t outputIndex = 0; outputIndex < _levelZeroOutputTensors.size(); ++outputIndex) {
        auto& levelZeroTensor = _levelZeroOutputTensors.at(outputIndex);
        OPENVINO_ASSERT(levelZeroTensor, "Output zero tensor is not allocated.");

        bool graphArgsNeedUpdate = false;

        // Resize before allocating so plugin-owned outputs are allocated directly at the predicted runtime shape.
        if (reshapeToPredicted && !_metadata.outputs.at(outputIndex).relatedDescriptorIndex.has_value()) {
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

        // Ensure the output buffer is allocated after the final runtime shape is known.
        if (levelZeroTensor->data() == nullptr) {
            levelZeroTensor->allocate_data();
            graphArgsNeedUpdate = true;
        }

        if (graphArgsNeedUpdate) {
            _pipeline->update_graph_arguments(_metadata.outputs.at(outputIndex).indexUsedByDriver, levelZeroTensor);
        }
    }

    _isTensorChanged = false;
}
