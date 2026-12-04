// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/ze_graph_metadata.hpp"

#include "intel_npu/prefix.hpp"
#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/partial_shape.hpp"

namespace intel_npu {

IODescriptor createIODescriptorFromLevelZero(const uint32_t indexUsedByDriver,
                                             const ze_graph_argument_properties_3_t& arg,
                                             const std::optional<ze_graph_argument_metadata_t>& metadata) {
    auto logger = Logger::global().clone("createIODescriptorFromLevelZero");
    ov::element::Type_t precision = zeroUtils::toOVElementType(arg.devicePrecision);
    ov::Shape shapeFromCompiler;
    ov::PartialShape shapeFromIRModel;
    std::unordered_set<std::string> outputTensorNames;

    if (arg.associated_tensor_names_count > ZE_MAX_GRAPH_TENSOR_NAMES_SIZE) {
        OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                       indexUsedByDriver,
                       ": associated_tensor_names_count ",
                       arg.associated_tensor_names_count,
                       " exceeds ABI limit ",
                       ZE_MAX_GRAPH_TENSOR_NAMES_SIZE);
    }
    for (uint32_t id = 0; id < arg.associated_tensor_names_count; id++) {
        outputTensorNames.insert(safeStringFromFixedBuffer(arg.associated_tensor_names[id],
                                                           ZE_MAX_GRAPH_ARGUMENT_NAME,
                                                           "associated_tensor_names",
                                                           indexUsedByDriver));
    }
    if (arg.dims_count > ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE) {
        OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                       indexUsedByDriver,
                       ": dims_count ",
                       arg.dims_count,
                       " exceeds ABI limit ",
                       ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE);
    }
    for (uint32_t id = 0; id < arg.dims_count; id++) {
        shapeFromCompiler.push_back(arg.dims[id]);
    }
    if (metadata.has_value()) {
        if (metadata->shape_size > ZE_MAX_GRAPH_TENSOR_REF_DIMS) {
            OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                           indexUsedByDriver,
                           ": metadata shape_size ",
                           metadata->shape_size,
                           " exceeds ABI limit ",
                           ZE_MAX_GRAPH_TENSOR_REF_DIMS);
        }
        if (metadata->shape_size != arg.dims_count) {
            OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                           indexUsedByDriver,
                           ": metadata shape_size ",
                           metadata->shape_size,
                           " does not match dims_count ",
                           arg.dims_count);
        }
        const auto dynamicDim = std::numeric_limits<uint64_t>::max();
        shapeFromIRModel.reserve(metadata->shape_size);
        for (uint32_t id = 0; id < metadata->shape_size; id++) {
            if (metadata->shape[id] != dynamicDim) {
                // static metadata dimension must match the driver's true argument span; otherwise the
                // tensor could be undersized relative to what Level Zero actually reads/writes
                const bool isPluginBatchingDimension =
                    id == utils::BATCH_AXIS && shapeFromCompiler[id] == utils::DEFAULT_BATCH_SIZE;
                if ((metadata->shape[id] != shapeFromCompiler[id] && !isPluginBatchingDimension) ||
                    (isPluginBatchingDimension && metadata->shape[id] < shapeFromCompiler[id])) {
                    OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                                   indexUsedByDriver,
                                   ": static metadata dimension ",
                                   id,
                                   " value ",
                                   metadata->shape[id],
                                   " does not match driver argument dimension ",
                                   shapeFromCompiler[id]);
                }
                shapeFromIRModel.push_back(metadata->shape[id]);
            } else {
                // lower bound is ignored, so we set it to 1 just to satisfy the Dimension constructor,
                // upper bound is set to the value from shapeFromCompiler as it is filled with upper bounds
                // in case of dynamic dimensions
                if (id == utils::BATCH_AXIS && shapeFromCompiler[id] == utils::DEFAULT_BATCH_SIZE) {
                    logger.info("Ignore dynamic batch size upper limit, but keep the dimension dynamic as a metadata "
                                "from compiler has been lost.");
                    // We need to keep batch dimension dynamic
                    shapeFromIRModel.push_back(ov::Dimension(1, dynamicDim));
                } else if (shapeFromCompiler[id] == 0) {
                    // A dynamic dimension without an upper bound is reported with 0 in "dims".
                    // ov::Dimension(1, 0) would be the empty interval, which no tensor shape is compatible with.
                    shapeFromIRModel.push_back(ov::Dimension::dynamic());
                } else {
                    shapeFromIRModel.push_back(ov::Dimension(1, shapeFromCompiler[id]));
                }
            }
        }
    }

    // Flags will be used instead of indices for informing the type of the current entry
    std::string nameFromCompiler =
        safeStringFromFixedBuffer(arg.name, ZE_MAX_GRAPH_ARGUMENT_NAME, "name", indexUsedByDriver);
    const bool isInput = (arg.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT);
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

    bool supportsStridedLayout = false;
    if (arg.pNext != nullptr) {
        if (*reinterpret_cast<const ze_structure_type_graph_ext_t*>(arg.pNext) ==
            ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES) {
            auto& supports_strides = *reinterpret_cast<const ze_graph_argument_property_strides_t*>(arg.pNext);
            supportsStridedLayout = supports_strides.supportsDynamicStrides;
        }
    }

    std::string debugFriendlyName = safeStringFromFixedBuffer(arg.debug_friendly_name,
                                                              ZE_MAX_GRAPH_ARGUMENT_NAME,
                                                              "debug_friendly_name",
                                                              indexUsedByDriver);

    return {std::move(nameFromCompiler),
            precision,
            shapeFromCompiler,
            isStateInput,
            isStateOutput,
            isShapeTensor,
            isInitInputWeights,
            isInitOutputWeights,
            isMainInputWeights,
            std::nullopt,
            std::move(debugFriendlyName),
            std::move(outputTensorNames),
            metadata.has_value() ? std::optional(shapeFromIRModel) : std::nullopt,
            indexUsedByDriver,
            supportsStridedLayout};
}

NetworkMetadata getNetworkMeta(const ZeGraphExtWrappers& zeGraphExt, const GraphDescriptor& graphDescriptor) {
    NetworkMetadata meta;
    zeGraphExt.forEachGraphArgument(graphDescriptor,
                                    [&](uint32_t indexUsedByDriver,
                                        const ze_graph_argument_properties_3_t& arg,
                                        const std::optional<ze_graph_argument_metadata_t>& metadata) {
                                        switch (arg.type) {
                                        case ZE_GRAPH_ARGUMENT_TYPE_INPUT:
                                            meta.inputs.push_back(
                                                createIODescriptorFromLevelZero(indexUsedByDriver, arg, metadata));
                                            break;
                                        case ZE_GRAPH_ARGUMENT_TYPE_OUTPUT:
                                            meta.outputs.push_back(
                                                createIODescriptorFromLevelZero(indexUsedByDriver, arg, metadata));
                                            break;
                                        default:
                                            OPENVINO_THROW("Invalid ze_graph_argument_type_t found in "
                                                           "ze_graph_argument_properties_3_t object: ",
                                                           arg.type);
                                        }
                                    });
    // TODO: support this information in CiD [track: E#33479]
    meta.numStreams = 1;
    meta.bindRelatedDescriptors();
    return meta;
}

}  // namespace intel_npu
