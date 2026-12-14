// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ze_graph_ext_wrappers.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <string_view>

#include "intel_npu/prefix.hpp"
#include "intel_npu/utils/utils.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_cmd_queue_pool.hpp"
#include "intel_npu/utils/zero/zero_result.hpp"
#include "intel_npu/utils/zero/zero_utils.hpp"
#include "intel_npu/utils/zero/zero_wrappers.hpp"
#include "openvino/core/dimension.hpp"
#include "openvino/core/partial_shape.hpp"

namespace {
// Level Zero fixed-width name buffers are not guaranteed to be NUL-terminated by a malicious/compromised
// driver or compiler; scanning them as C strings (e.g. via std::string's implicit constructor) can read
// past the end of the buffer. Require an in-array terminator before building the string.
std::string safeStringFromFixedBuffer(const char* buffer,
                                      size_t bufferSize,
                                      const char* fieldName,
                                      uint32_t indexUsedByDriver) {
    if (std::memchr(buffer, '\0', bufferSize) == nullptr) {
        OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                       indexUsedByDriver,
                       ": ",
                       fieldName,
                       " is not NUL-terminated within its ",
                       bufferSize,
                       "-byte buffer");
    }
    return std::string(buffer);
}
}  // namespace

namespace intel_npu {

namespace {

// Description of a graph argument which does not depend on the version of the properties structure it came from
struct ArgumentDescription {
    std::string name;
    std::string debugFriendlyName;
    std::unordered_set<std::string> associatedTensorNames;
    ov::element::Type_t precision;
    ov::Shape shapeFromCompiler;
    bool isInput;
    bool supportsDynamicStrides;
};

struct IrShapeView {
    const uint64_t* dimensions;
    uint32_t size;
};

// The driver fills the strides structure only when it is the structure given to it in "pNext"
bool readSupportsDynamicStrides(const void* pNext) {
    if (pNext == nullptr || *static_cast<const ze_structure_type_graph_ext_t*>(pNext) !=
                                ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES) {
        return false;
    }

    return static_cast<const ze_graph_argument_property_strides_t*>(pNext)->supportsDynamicStrides;
}

// The unused dimensions are zeros in the header and so is an unbounded dynamic dimension.
size_t rankFromDims(const uint32_t* dims, size_t count) {
    while (count > 0 && dims[count - 1] == 0) {
        --count;
    }

    return count;
}

void addDescriptor(const ze_graph_argument_type_t type,
                   IODescriptor&& descriptor,
                   std::vector<IODescriptor>& inputs,
                   std::vector<IODescriptor>& outputs) {
    switch (type) {
    case ZE_GRAPH_ARGUMENT_TYPE_INPUT: {
        inputs.push_back(std::move(descriptor));
    } break;
    case ZE_GRAPH_ARGUMENT_TYPE_OUTPUT: {
        outputs.push_back(std::move(descriptor));
    } break;
    default: {
        OPENVINO_THROW("Invalid ze_graph_argument_type_t found in the properties of a graph argument: ", type);
    }
    }
}

IODescriptor createIODescriptor(const uint32_t indexUsedByDriver,
                                ArgumentDescription&& arg,
                                const std::optional<IrShapeView>& irShape) {
    auto logger = Logger::global().clone("createIODescriptorFromLevelZero");
    const auto& shapeFromCompiler = arg.shapeFromCompiler;
    ov::PartialShape shapeFromIRModel;

    if (irShape.has_value()) {
        if (irShape->size > ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8) {
            OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                           indexUsedByDriver,
                           ": metadata shape_size ",
                           irShape->size,
                           " exceeds ABI limit ",
                           ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE_8);
        }
        if (irShape->size != shapeFromCompiler.size()) {
            OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                           indexUsedByDriver,
                           ": metadata shape_size ",
                           irShape->size,
                           " does not match the rank ",
                           shapeFromCompiler.size());
        }
        const auto dynamicDim = std::numeric_limits<uint64_t>::max();
        shapeFromIRModel.reserve(irShape->size);
        for (uint32_t id = 0; id < irShape->size; id++) {
            if (irShape->dimensions[id] != dynamicDim) {
                // static metadata dimension must match the driver's true argument span; otherwise the
                // tensor could be undersized relative to what Level Zero actually reads/writes
                const bool isPluginBatchingDimension =
                    id == utils::BATCH_AXIS && shapeFromCompiler[id] == utils::DEFAULT_BATCH_SIZE;
                if ((irShape->dimensions[id] != shapeFromCompiler[id] && !isPluginBatchingDimension) ||
                    (isPluginBatchingDimension && irShape->dimensions[id] < shapeFromCompiler[id])) {
                    OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                                   indexUsedByDriver,
                                   ": static metadata dimension ",
                                   id,
                                   " value ",
                                   irShape->dimensions[id],
                                   " does not match driver argument dimension ",
                                   shapeFromCompiler[id]);
                }
                shapeFromIRModel.push_back(irShape->dimensions[id]);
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
    std::string nameFromCompiler = std::move(arg.name);
    const bool isInput = arg.isInput;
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

    // "userStrides" has room for ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE entries only
    const bool supportsStridedLayout =
        arg.supportsDynamicStrides && shapeFromCompiler.size() <= ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE;

    return {std::move(nameFromCompiler),
            arg.precision,
            arg.shapeFromCompiler,
            isStateInput,
            isStateOutput,
            isShapeTensor,
            isInitInputWeights,
            isInitOutputWeights,
            isMainInputWeights,
            std::nullopt,
            std::move(arg.debugFriendlyName),
            std::move(arg.associatedTensorNames),
            irShape.has_value() ? std::optional(shapeFromIRModel) : std::nullopt,
            indexUsedByDriver,
            supportsStridedLayout};
}

std::optional<IrShapeView> getIrShapeView(const std::optional<ze_graph_argument_metadata_t>& metadata) {
    if (!metadata.has_value()) {
        return std::nullopt;
    }

    return IrShapeView{metadata->shape, metadata->shape_size};
}

ArgumentDescription describeProperties3(const uint32_t indexUsedByDriver, const ze_graph_argument_properties_3_t& arg) {
    if (arg.associated_tensor_names_count > ZE_MAX_GRAPH_TENSOR_NAMES_SIZE) {
        OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                       indexUsedByDriver,
                       ": associated_tensor_names_count ",
                       arg.associated_tensor_names_count,
                       " exceeds ABI limit ",
                       ZE_MAX_GRAPH_TENSOR_NAMES_SIZE);
    }
    std::unordered_set<std::string> associatedTensorNames;
    for (uint32_t id = 0; id < arg.associated_tensor_names_count; id++) {
        associatedTensorNames.insert(safeStringFromFixedBuffer(arg.associated_tensor_names[id],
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

    return {.name = safeStringFromFixedBuffer(arg.name, ZE_MAX_GRAPH_ARGUMENT_NAME, "name", indexUsedByDriver),
            .debugFriendlyName = safeStringFromFixedBuffer(arg.debug_friendly_name,
                                                           ZE_MAX_GRAPH_ARGUMENT_NAME,
                                                           "debug_friendly_name",
                                                           indexUsedByDriver),
            .associatedTensorNames = std::move(associatedTensorNames),
            .precision = zeroUtils::toOVElementType(arg.devicePrecision),
            .shapeFromCompiler = ov::Shape(arg.dims, arg.dims + arg.dims_count),
            .isInput = arg.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT,
            .supportsDynamicStrides = readSupportsDynamicStrides(arg.pNext)};
}

}  // namespace

IODescriptor createIODescriptorFromLevelZero(const uint32_t indexUsedByDriver,
                                             const ze_graph_argument_properties_3_t& arg,
                                             const std::optional<ze_graph_argument_metadata_t>& metadata) {
    return createIODescriptor(indexUsedByDriver, describeProperties3(indexUsedByDriver, arg), getIrShapeView(metadata));
}

IODescriptor createIODescriptorFromLevelZero(const uint32_t indexUsedByDriver,
                                             const ze_graph_argument_properties_4_t& arg,
                                             std::string name,
                                             std::string debugFriendlyName,
                                             std::unordered_set<std::string> associatedTensorNames,
                                             const std::optional<ze_graph_argument_metadata_t>& metadata) {
    size_t rank = rankFromDims(arg.dims, std::size(arg.dims));
    if (metadata.has_value()) {
        if (metadata->shape_size < rank) {
            OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                           indexUsedByDriver,
                           ": metadata shape_size ",
                           metadata->shape_size,
                           " is below the rank ",
                           rank,
                           " implied by the dimensions");
        }
        // A larger shape_size is rejected as exceeding the ABI limit
        rank = std::min<size_t>(metadata->shape_size, std::size(arg.dims));
    }

    return createIODescriptor(indexUsedByDriver,
                              {.name = std::move(name),
                               .debugFriendlyName = std::move(debugFriendlyName),
                               .associatedTensorNames = std::move(associatedTensorNames),
                               .precision = zeroUtils::toOVElementType(arg.precision),
                               .shapeFromCompiler = ov::Shape(std::begin(arg.dims), std::begin(arg.dims) + rank),
                               .isInput = arg.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT,
                               .supportsDynamicStrides = readSupportsDynamicStrides(arg.pNext)},
                              getIrShapeView(metadata));
}

IODescriptor createIODescriptorFromLevelZero(const uint32_t indexUsedByDriver,
                                             const ze_graph_argument_properties_4_t& arg,
                                             const ze_graph_argument_shape_t& graphShape,
                                             std::string name,
                                             std::string debugFriendlyName,
                                             std::unordered_set<std::string> associatedTensorNames) {
    if (graphShape.dims_count > std::size(arg.dims)) {
        OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                       indexUsedByDriver,
                       ": dims_count ",
                       graphShape.dims_count,
                       " exceeds ABI limit ",
                       std::size(arg.dims));
    }
    std::optional<IrShapeView> irShape;
    if ((graphShape.flags & ZE_GRAPH_ARGUMENT_SHAPE_FLAG_IR_SHAPE) != 0) {
        irShape = IrShapeView{graphShape.shape, graphShape.shape_size};
    }

    return createIODescriptor(
        indexUsedByDriver,
        {.name = std::move(name),
         .debugFriendlyName = std::move(debugFriendlyName),
         .associatedTensorNames = std::move(associatedTensorNames),
         .precision = zeroUtils::toOVElementType(arg.precision),
         .shapeFromCompiler = ov::Shape(std::begin(arg.dims), std::begin(arg.dims) + graphShape.dims_count),
         .isInput = arg.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT,
         .supportsDynamicStrides = readSupportsDynamicStrides(graphShape.pNext)},
        irShape);
}

std::unordered_set<std::string> parseTensorNames(std::string_view names) {
    // The list ends with one NUL, which is not part of the last name
    if (!names.empty() && names.back() == '\0') {
        names.remove_suffix(1);
    }

    std::unordered_set<std::string> result;
    size_t start = 0;
    while (start < names.size()) {
        const size_t end = std::min(names.find(',', start), names.size());
        if (end > start) {
            result.emplace(names.substr(start, end - start));
        }
        start = end + 1;
    }
    return result;
}

std::vector<char> queryArgumentNames(ze_graph_dditable_ext_curr_t& graphDdiTable,
                                     ze_graph_handle_t graphHandle,
                                     uint32_t indexUsedByDriver,
                                     ze_graph_argument_name_type_t nameType) {
    size_t size = 0;
    auto result = graphDdiTable.pfnGetArgumentNames(graphHandle, indexUsedByDriver, nameType, &size, nullptr);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetArgumentNames get size", result, graphDdiTable);

    std::vector<char> buffer(size);
    result = graphDdiTable.pfnGetArgumentNames(graphHandle, indexUsedByDriver, nameType, &size, buffer.data());
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetArgumentNames get data", result, graphDdiTable);
    if (size > buffer.size()) {
        OPENVINO_THROW("Invalid Level Zero graph argument metadata for argument index ",
                       indexUsedByDriver,
                       ": pfnGetArgumentNames size ",
                       size,
                       " exceeds the queried size ",
                       buffer.size());
    }
    buffer.resize(size);

    return buffer;
}

std::string getArgumentName(ze_graph_dditable_ext_curr_t& graphDdiTable,
                            ze_graph_handle_t graphHandle,
                            uint32_t indexUsedByDriver,
                            ze_graph_argument_name_type_t nameType,
                            const char* fieldName) {
    const auto buffer = queryArgumentNames(graphDdiTable, graphHandle, indexUsedByDriver, nameType);
    if (buffer.empty()) {
        return {};
    }

    return safeStringFromFixedBuffer(buffer.data(), buffer.size(), fieldName, indexUsedByDriver);
}

GraphDescriptor::GraphDescriptor(ze_graph_handle_t handle, bool memoryPersistent)
    : _handle(handle),
      _memoryPersistent(memoryPersistent) {}

ZeGraphExtWrappers::ZeGraphExtWrappers(const std::shared_ptr<ZeroInitStructsHolder>& zeroInitStruct)
    : _zeroInitStruct(zeroInitStruct),
      _graphExtVersion(zeroInitStruct->getGraphDdiTable().version()),
      _logger("ZeGraphExtWrappers", Logger::global().level()) {
    _logger.info("Graph ext version used by zero wrapper: %d.%d",
                 ZE_MAJOR_VERSION(_graphExtVersion),
                 ZE_MINOR_VERSION(_graphExtVersion));

    _isCompilerOptionQuerySupported = (_graphExtVersion >= ZE_MAKE_VERSION(1, 11));
#ifdef _WIN32
    if (_isCompilerOptionQuerySupported) {
        // Windows driver shall return NO_THROW_ON_UNSUPPORTED_FEATURE as supported to go further here
        _isCompilerOptionQuerySupported =
            _zeroInitStruct->getGraphDdiTable().pfnCompilerIsOptionSupported(_zeroInitStruct->getDevice(),
                                                                             ZE_NPU_DRIVER_OPTIONS,
                                                                             "NO_THROW_ON_UNSUPPORTED_FEATURE",
                                                                             nullptr) == ZE_RESULT_SUCCESS;
    }
#endif
}

ZeGraphExtWrappers::~ZeGraphExtWrappers() {
    _logger.debug("Obj destroyed");
}

void ZeGraphExtWrappers::destroyGraph(GraphDescriptor& graphDescriptor) {
    if (_zeroInitStruct == nullptr || _zeroInitStruct->getContext() == nullptr || graphDescriptor._handle == nullptr) {
        _logger.warning("Context or graph is null while trying to destroy graph. Graph might be already destroyed.");
        graphDescriptor._handle = nullptr;
        return;
    }

    _logger.debug("destroyGraph - perform pfnDestroy");
    auto result = _zeroInitStruct->getGraphDdiTable().pfnDestroy(graphDescriptor._handle);
    if (ZE_RESULT_SUCCESS == result) {
        graphDescriptor._handle = nullptr;
    } else {
        _logger.error("failed to destroy graph handle. L0 pfnDestroy result: %s, code %#X",
                      ze_result_to_string(result).c_str(),
                      uint64_t(result));
    }
}

void ZeGraphExtWrappers::getGraphBinary(const GraphDescriptor& graphDescriptor,
                                        std::vector<uint8_t>& blob,
                                        const uint8_t*& blobPtr,
                                        size_t& blobSize) const {
    if (graphDescriptor._handle == nullptr) {
        OPENVINO_THROW("Graph handle is null");
    }

    _logger.debug("getGraphBinary - get blob from graphHandle");

    if (_graphExtVersion < ZE_MAKE_VERSION(1, 7)) {
        // Get blob size first
        _logger.debug("getGraphBinary - perform pfnGetNativeBinary to get size");
        auto result =
            _zeroInitStruct->getGraphDdiTable().pfnGetNativeBinary(graphDescriptor._handle, &blobSize, nullptr);
        blob.resize(blobSize);
        THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetNativeBinary get blob size, Failed to compile network.",
                                        result,
                                        _zeroInitStruct->getGraphDdiTable());

        // Get blob data
        _logger.debug("getGraphBinary - perform pfnGetNativeBinary to get data");
        result =
            _zeroInitStruct->getGraphDdiTable().pfnGetNativeBinary(graphDescriptor._handle, &blobSize, blob.data());
        THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetNativeBinary get blob data, Failed to compile network.",
                                        result,
                                        _zeroInitStruct->getGraphDdiTable());

        blobPtr = blob.data();
    } else {
        // Get blob ptr and size
        _logger.debug("getGraphBinary - perform pfnGetNativeBinary2 to get size and data");
        auto result =
            _zeroInitStruct->getGraphDdiTable().pfnGetNativeBinary2(graphDescriptor._handle, &blobSize, &blobPtr);
        THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetNativeBinary get blob size, Failed to compile network.",
                                        result,
                                        _zeroInitStruct->getGraphDdiTable());
    }
}

void ZeGraphExtWrappers::setGraphArgumentValue(const GraphDescriptor& graphDescriptor,
                                               uint32_t id,
                                               const void* data) const {
    _logger.debug("setGraphArgumentValue - perform pfnSetArgumentValue");
    auto result = _zeroInitStruct->getGraphDdiTable().pfnSetArgumentValue(graphDescriptor._handle, id, data);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnSetArgumentValue", result, _zeroInitStruct->getGraphDdiTable());
}

void ZeGraphExtWrappers::setGraphArgumentValueWithStrides(const GraphDescriptor& graphDescriptor,
                                                          uint32_t id,
                                                          const void* data,
                                                          const std::vector<size_t>& strides) const {
    OPENVINO_ASSERT(_graphExtVersion >= ZE_MAKE_VERSION(1, 15),
                    "Strides are not supported by the current driver version.");
    ze_graph_argument_value_tensor_t tensorValue = {};
    ze_graph_argument_value_strides_t stridesValue = {};
    tensorValue.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_TENSOR;
    tensorValue.pTensor = data;

    if (!strides.empty()) {
        if (strides.size() > ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE) {
            OPENVINO_THROW("The driver does not support strides with more than ",
                           ZE_MAX_GRAPH_ARGUMENT_DIMENSIONS_SIZE,
                           " dimensions.");
        }

        stridesValue.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_STRIDES;
        for (size_t i = 0; i < strides.size(); ++i) {
            if (strides[i] > std::numeric_limits<uint32_t>::max()) {
                OPENVINO_THROW("Stride value exceeds uint32_t range supported by the driver");
            }
            stridesValue.userStrides[i] = static_cast<uint32_t>(strides[i]);
        }

        _logger.debug("setGraphArgumentValue - set strides");
        tensorValue.pNext = &stridesValue;
    }

    _logger.debug("setGraphArgumentValue - perform pfnSetArgumentValue2 for data");
    auto result = _zeroInitStruct->getGraphDdiTable().pfnSetArgumentValue2(graphDescriptor._handle,
                                                                           id,
                                                                           static_cast<const void*>(&tensorValue));
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnSetArgumentValue2 for data", result, _zeroInitStruct->getGraphDdiTable());
}

void ZeGraphExtWrappers::initializeGraph(const GraphDescriptor& graphDescriptor) const {
    if (_graphExtVersion < ZE_MAKE_VERSION(1, 8)) {
        _logger.debug("Use initializeGraphThroughCommandList for ext version smaller than 1.8");
        initializeGraphThroughCommandList(graphDescriptor._handle);
    } else {
        _logger.debug("Initialize graph based on graph properties for ext version larger than 1.8");
        ze_graph_properties_2_t properties = {};
        properties.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2;
        _logger.debug("initializeGraph - perform pfnGetProperties2");
        _zeroInitStruct->getGraphDdiTable().pfnGetProperties2(graphDescriptor._handle, &properties);

        if (properties.initStageRequired & ZE_GRAPH_STAGE_INITIALIZE) {
            _logger.debug("initializeGraph - perform pfnGraphInitialize");
            _zeroInitStruct->getGraphDdiTable().pfnGraphInitialize(graphDescriptor._handle);
        }

        if (properties.initStageRequired & ZE_GRAPH_STAGE_COMMAND_LIST_INITIALIZE) {
            initializeGraphThroughCommandList(graphDescriptor._handle);
        }
    }
}

void ZeGraphExtWrappers::initializeGraphThroughCommandList(ze_graph_handle_t graphHandle) const {
    _logger.debug("initializeGraphThroughCommandList init start - create graphCommandList");
    CommandList graphCommandList(_zeroInitStruct);
    _logger.debug("initializeGraphThroughCommandList - get commandQueue");
    const auto graphCommandQueue = ZeroCmdQueuePool::getInstance().getCommandQueue(_zeroInitStruct, CommandQueueDesc{});

    _logger.debug("initializeGraphThroughCommandList - create fence");
    Fence fence(graphCommandQueue);

    _logger.debug("initializeGraphThroughCommandList - performing appendGraphInitialize");
    graphCommandList.appendGraphInitialize(graphHandle);
    _logger.debug("initializeGraphThroughCommandList - closing graph command list");
    graphCommandList.close();

    _logger.debug("initializeGraphThroughCommandList - performing executeCommandList");
    graphCommandQueue->executeCommandList(graphCommandList, fence);
    _logger.debug("initializeGraphThroughCommandList - performing hostSynchronize");
    fence.hostSynchronize();
    _logger.debug("initializeGraphThroughCommandList - hostSynchronize completed");
}

// Parse the result string of query from format <name_0><name_1><name_2> to unordered_set of string
std::unordered_set<std::string> parseQueryResult(std::vector<char>& data) {
    std::string dataString(data.begin(), data.end());
    std::unordered_set<std::string> result;
    size_t i = 0, start = 0;
    while (i < dataString.length()) {
        if (dataString[i] == '<') {
            start = ++i;
        } else if (dataString[i] == '>') {
            std::string temp(dataString.begin() + start, dataString.begin() + i);
            result.insert(std::move(temp));
            i++;
        } else {
            i++;
        }
    }
    return result;
}

std::unordered_set<std::string> ZeGraphExtWrappers::queryGraph(SerializedIR serializedIR,
                                                               const std::string& buildFlags) const {
    ze_graph_query_network_handle_t hGraphQueryNetwork = nullptr;
    ze_graph_desc_2_t desc = {
        _graphExtVersion < ZE_MAKE_VERSION(1, 16) ? ZE_STRUCTURE_TYPE_GRAPH_DESC : ZE_STRUCTURE_TYPE_GRAPH_DESC_2,
        nullptr,
        ZE_GRAPH_FORMAT_NGRAPH_LITE,
        serializedIR.size,
        serializedIR.buffer.get(),
        buildFlags.c_str(),
        ZE_GRAPH_FLAG_NONE};

    _logger.debug("queryGraph - perform pfnQueryNetworkCreate2");
    auto result = _zeroInitStruct->getGraphDdiTable().pfnQueryNetworkCreate2(_zeroInitStruct->getContext(),
                                                                             _zeroInitStruct->getDevice(),
                                                                             &desc,
                                                                             &hGraphQueryNetwork);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnQueryNetworkCreate2", result, _zeroInitStruct->getGraphDdiTable());

    // Get the size of query result
    _logger.debug("queryGraph - perform pfnQueryNetworkGetSupportedLayers to get size");
    size_t size = 0;
    result = _zeroInitStruct->getGraphDdiTable().pfnQueryNetworkGetSupportedLayers(hGraphQueryNetwork, &size, nullptr);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnQueryNetworkGetSupportedLayers get size of query result",
                                    result,
                                    _zeroInitStruct->getGraphDdiTable());

    // Get the result data of query
    _logger.debug("queryGraph - perform pfnQueryNetworkGetSupportedLayers to get data");
    std::vector<char> supportedLayers(size);
    result = _zeroInitStruct->getGraphDdiTable().pfnQueryNetworkGetSupportedLayers(hGraphQueryNetwork,
                                                                                   &size,
                                                                                   supportedLayers.data());
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnQueryNetworkGetSupportedLayers get result data of query",
                                    result,
                                    _zeroInitStruct->getGraphDdiTable());

    _logger.debug("queryGraph - perform pfnQueryNetworkDestroy");
    result = _zeroInitStruct->getGraphDdiTable().pfnQueryNetworkDestroy(hGraphQueryNetwork);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnQueryNetworkDestroy", result, _zeroInitStruct->getGraphDdiTable());

    return parseQueryResult(supportedLayers);
}

bool ZeGraphExtWrappers::canCpuVaBeImported(const void* data, size_t size) const {
    if (_graphExtVersion < ZE_MAKE_VERSION(1, 13) ||
        !utils::memory_and_size_aligned_to_standard_page_size(data, size)) {
        return false;
    }

    if (_graphExtVersion == ZE_MAKE_VERSION(1, 13)) {
        // special case for ext version 1.13
        ze_device_external_memory_properties_t externalMemorydDesc = {};
        externalMemorydDesc.stype = ZE_STRUCTURE_TYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES;

        auto res = zeDeviceGetExternalMemoryProperties(_zeroInitStruct->getDevice(), &externalMemorydDesc);
        if ((res != ZE_RESULT_SUCCESS) || ((externalMemorydDesc.memoryAllocationImportTypes &
                                            ZE_EXTERNAL_MEMORY_TYPE_FLAG_STANDARD_ALLOCATION) == 0)) {
            return false;
        }
    }

    return true;
}

GraphDescriptor ZeGraphExtWrappers::getGraphDescriptor(SerializedIR serializedIR,
                                                       const std::string& buildFlags,
                                                       const bool bypassUmdCache,
                                                       const bool secureCompile) const {
    ze_graph_handle_t graphHandle = nullptr;
    void* pNext = nullptr;
    ze_graph_input_hash_t modelHash;
    if (serializedIR.hash.has_value()) {
        modelHash = {ZE_STRUCTURE_TYPE_GRAPH_INPUT_HASH, nullptr, serializedIR.hash.value()};
        pNext = &modelHash;
    }

    uint32_t flags = ZE_GRAPH_FLAG_NONE;
    if (bypassUmdCache) {
        _logger.debug("getGraphDescriptor - set ZE_GRAPH_FLAG_DISABLE_CACHING");
        flags |= ZE_GRAPH_FLAG_DISABLE_CACHING;
    }
    if (secureCompile) {
        if (_graphExtVersion < ZE_MAKE_VERSION(1, 17)) {
            OPENVINO_THROW("Secure compilation was requested, but the current driver version does not support it.");
        } else {
            _logger.debug("getGraphDescriptor - set ZE_GRAPH_FLAG_SECURE_COMPILE");
            flags |= ZE_GRAPH_FLAG_SECURE_COMPILE;
        }
    }

    ze_graph_desc_2_t desc = {ZE_STRUCTURE_TYPE_GRAPH_DESC_2,
                              pNext,
                              ZE_GRAPH_FORMAT_NGRAPH_LITE,
                              serializedIR.size,
                              serializedIR.buffer.get(),
                              buildFlags.c_str(),
                              flags};

    _logger.debug("getGraphDescriptor - perform pfnCreate2");
    auto result = _zeroInitStruct->getGraphDdiTable().pfnCreate2(_zeroInitStruct->getContext(),
                                                                 _zeroInitStruct->getDevice(),
                                                                 &desc,
                                                                 &graphHandle);
    if (result != ZE_RESULT_SUCCESS) {
        OPENVINO_THROW("Compilation failed. Level0 pfnCreate2 result: ",
                       ze_result_to_string(result),
                       ", code 0x",
                       std::hex,
                       uint64_t(result),
                       " - ",
                       ze_result_to_description(result),
                       " . ",
                       intel_npu::zeroUtils::getLatestBuildError(_zeroInitStruct->getGraphDdiTable()));
    }

    return GraphDescriptor{graphHandle};
}

GraphDescriptor ZeGraphExtWrappers::getGraphDescriptor(const void* blobData, size_t blobSize) const {
    ze_graph_handle_t graphHandle = nullptr;

    if (blobSize == 0) {
        OPENVINO_THROW("Empty blob");
    }

    uint32_t flags = ZE_GRAPH_FLAG_NONE;
    bool setPersistentFlag = canCpuVaBeImported(blobData, blobSize);
    if (setPersistentFlag) {
        _logger.debug("getGraphDescriptor - set ZE_GRAPH_FLAG_INPUT_GRAPH_PERSISTENT");
        flags |= ZE_GRAPH_FLAG_INPUT_GRAPH_PERSISTENT;
    }

    ze_graph_desc_2_t desc = {ZE_STRUCTURE_TYPE_GRAPH_DESC_2,
                              nullptr,
                              ZE_GRAPH_FORMAT_NATIVE,
                              blobSize,
                              reinterpret_cast<const uint8_t*>(blobData),
                              nullptr,
                              flags};

    _logger.debug("getGraphDescriptor - perform pfnCreate2");
    auto result = _zeroInitStruct->getGraphDdiTable().pfnCreate2(_zeroInitStruct->getContext(),
                                                                 _zeroInitStruct->getDevice(),
                                                                 &desc,
                                                                 &graphHandle);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnCreate2", result, _zeroInitStruct->getGraphDdiTable());

    return GraphDescriptor{graphHandle, setPersistentFlag};
}

bool ZeGraphExtWrappers::isBlobDataImported(const GraphDescriptor& graphDescriptor) const {
    if (_graphExtVersion < ZE_MAKE_VERSION(1, 14)) {
        return graphDescriptor._memoryPersistent;
    }

    if (graphDescriptor._memoryPersistent) {
        ze_graph_properties_3_t graphProperties = {};
        graphProperties.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_3;
        auto result = _zeroInitStruct->getGraphDdiTable().pfnGetProperties3(graphDescriptor._handle, &graphProperties);
        THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetProperties3", result, _zeroInitStruct->getGraphDdiTable());

        if (graphProperties.flags & ZE_GRAPH_PROPERTIES_FLAG_NO_STANDARD_ALLOCATION) {
            return false;
        }
    }

    return graphDescriptor._memoryPersistent;
}

bool ZeGraphExtWrappers::isInitStageRequired(const GraphDescriptor& graphDescriptor) const {
    // Every path below reports false for the same reason: the requirement is something only the
    // driver can establish, and a requirement that was never established is not asserted.

    // ze_graph_properties_2_t, and with it initStageRequired, exists only from 1.8 on. An older
    // driver has no way to express the requirement, so it cannot have stated one.
    if (_graphExtVersion < ZE_MAKE_VERSION(1, 8)) {
        return false;
    }

    // There is no graph to state anything about.
    if (graphDescriptor._handle == nullptr) {
        return false;
    }

    ze_graph_properties_2_t properties = {};
    properties.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_2;
    const ze_result_t result =
        _zeroInitStruct->getGraphDdiTable().pfnGetProperties2(graphDescriptor._handle, &properties);
    if (result != ZE_RESULT_SUCCESS) {
        // Degrade rather than throw: the query is an optimisation hint, not a correctness
        // requirement, and a driver that failed to answer has stated nothing either.
        _logger.warning("pfnGetProperties2 returned error: 0x%x", static_cast<uint32_t>(result));
        return false;
    }

    return (properties.initStageRequired & ZE_GRAPH_STAGE_INITIALIZE) != 0;
}

std::optional<bool> ZeGraphExtWrappers::isProfilingEnabled(const GraphDescriptor& graphDescriptor) const {
    if (_graphExtVersion < ZE_MAKE_VERSION(1, 16)) {
        _logger.debug("Reporting whether a graph was compiled for profiling is not supported by the current driver "
                      "version.");
        return std::nullopt;
    }

    ze_graph_properties_3_t graphProperties = {};
    graphProperties.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES_3;

    auto result = _zeroInitStruct->getGraphDdiTable().pfnGetProperties3(graphDescriptor._handle, &graphProperties);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetProperties3", result, _zeroInitStruct->getGraphDdiTable());

    return (graphProperties.flags & ZE_GRAPH_PROPERTIES_FLAG_PROFILING_ENABLED) != 0;
}

void ZeGraphExtWrappers::getMetadata(ze_graph_handle_t graphHandle,
                                     uint32_t indexUsedByDriver,
                                     std::vector<IODescriptor>& inputs,
                                     std::vector<IODescriptor>& outputs) const {
    if (_graphExtVersion < ZE_MAKE_VERSION(1, 20)) {
        getMetadataFromProperties3(graphHandle, indexUsedByDriver, inputs, outputs);
    } else if (_graphExtVersion < ZE_MAKE_VERSION(1, 22)) {
        getMetadataFromProperties4(graphHandle, indexUsedByDriver, inputs, outputs);
    } else {
        getMetadataFromProperties4AndShape(graphHandle, indexUsedByDriver, inputs, outputs);
    }
}

void ZeGraphExtWrappers::getMetadataFromProperties4(ze_graph_handle_t graphHandle,
                                                    uint32_t indexUsedByDriver,
                                                    std::vector<IODescriptor>& inputs,
                                                    std::vector<IODescriptor>& outputs) const {
    auto& graphDdiTable = _zeroInitStruct->getGraphDdiTable();
    std::string name = getArgumentName(graphDdiTable, graphHandle, indexUsedByDriver, ZE_GRAPH_ARGUMENT_NAME, "name");
    const auto metadata = getArgumentMetadata(graphHandle, indexUsedByDriver, name);

    ze_graph_argument_property_strides_t supportsStrides = {};
    supportsStrides.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES;
    ze_graph_argument_properties_4_t arg = {};
    arg.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_4;
    // The header documents only ze_graph_argument_shape_t for this pNext; the strides structure is chained as in 1.19
    arg.pNext = &supportsStrides;

    _logger.debug("getMetadataFromProperties4 - perform pfnGetArgumentProperties4");
    auto result = graphDdiTable.pfnGetArgumentProperties4(graphHandle, indexUsedByDriver, &arg);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetArgumentProperties4", result, graphDdiTable);

    std::string debugFriendlyName = getArgumentName(graphDdiTable,
                                                    graphHandle,
                                                    indexUsedByDriver,
                                                    ZE_GRAPH_ARGUMENT_DEBUG_FRIENDLY_NAME,
                                                    "debug_friendly_name");
    // The tensor names of the arguments added by the compiler are not used
    std::unordered_set<std::string> associatedTensorNames;
    if (metadata.has_value()) {
        const auto names = queryArgumentNames(graphDdiTable,
                                              graphHandle,
                                              indexUsedByDriver,
                                              ZE_GRAPH_ARGUMENT_ASSOCIATED_TENSOR_NAMES);
        associatedTensorNames = parseTensorNames({names.data(), names.size()});
    }

    addDescriptor(arg.type,
                  createIODescriptorFromLevelZero(indexUsedByDriver,
                                                  arg,
                                                  std::move(name),
                                                  std::move(debugFriendlyName),
                                                  std::move(associatedTensorNames),
                                                  metadata),
                  inputs,
                  outputs);
}

void ZeGraphExtWrappers::getMetadataFromProperties4AndShape(ze_graph_handle_t graphHandle,
                                                            uint32_t indexUsedByDriver,
                                                            std::vector<IODescriptor>& inputs,
                                                            std::vector<IODescriptor>& outputs) const {
    auto& graphDdiTable = _zeroInitStruct->getGraphDdiTable();
    std::string name = getArgumentName(graphDdiTable, graphHandle, indexUsedByDriver, ZE_GRAPH_ARGUMENT_NAME, "name");

    ze_graph_argument_property_strides_t supportsStrides = {};
    supportsStrides.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES;
    ze_graph_argument_shape_t graphShape = {};
    graphShape.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_SHAPE;
    graphShape.pNext = &supportsStrides;
    ze_graph_argument_properties_4_t arg = {};
    arg.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_4;
    arg.pNext = &graphShape;

    _logger.debug("getMetadataFromProperties4AndShape - perform pfnGetArgumentProperties4");
    auto result = graphDdiTable.pfnGetArgumentProperties4(graphHandle, indexUsedByDriver, &arg);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetArgumentProperties4", result, graphDdiTable);

    std::string debugFriendlyName = getArgumentName(graphDdiTable,
                                                    graphHandle,
                                                    indexUsedByDriver,
                                                    ZE_GRAPH_ARGUMENT_DEBUG_FRIENDLY_NAME,
                                                    "debug_friendly_name");
    // The tensor names of the arguments added by the compiler are not used
    std::unordered_set<std::string> associatedTensorNames;
    if ((graphShape.flags & ZE_GRAPH_ARGUMENT_SHAPE_FLAG_IR_SHAPE) != 0) {
        const auto names = queryArgumentNames(graphDdiTable,
                                              graphHandle,
                                              indexUsedByDriver,
                                              ZE_GRAPH_ARGUMENT_ASSOCIATED_TENSOR_NAMES);
        associatedTensorNames = parseTensorNames({names.data(), names.size()});
    }

    addDescriptor(arg.type,
                  createIODescriptorFromLevelZero(indexUsedByDriver,
                                                  arg,
                                                  graphShape,
                                                  std::move(name),
                                                  std::move(debugFriendlyName),
                                                  std::move(associatedTensorNames)),
                  inputs,
                  outputs);
}

void ZeGraphExtWrappers::getMetadataFromProperties3(ze_graph_handle_t graphHandle,
                                                    uint32_t indexUsedByDriver,
                                                    std::vector<IODescriptor>& inputs,
                                                    std::vector<IODescriptor>& outputs) const {
    // A bug inside the driver makes the "pfnGraphGetArgumentMetadata" call not safe for use prior to
    // "ze_graph_dditable_ext_1_6_t".
    // See: E#117498
    if (_graphExtVersion < ZE_MAKE_VERSION(1, 6)) {
        ze_graph_argument_properties_3_t arg = {};
        arg.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3;
        _logger.debug("getMetadataFromProperties3 - perform pfnGetArgumentProperties3");
        auto result =
            _zeroInitStruct->getGraphDdiTable().pfnGetArgumentProperties3(graphHandle, indexUsedByDriver, &arg);
        THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetArgumentProperties3", result, _zeroInitStruct->getGraphDdiTable());

        addDescriptor(arg.type, createIODescriptorFromLevelZero(indexUsedByDriver, arg, std::nullopt), inputs, outputs);
    } else {
        ze_graph_argument_properties_3_t arg = {};
        arg.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES_3;
        ze_graph_argument_property_strides_t supports_strides = {};
        if (_graphExtVersion >= ZE_MAKE_VERSION(1, 15)) {
            supports_strides.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTY_STRIDES;
            arg.pNext = &supports_strides;
        }

        _logger.debug("getMetadataFromProperties3 - perform pfnGetArgumentProperties3");
        auto result =
            _zeroInitStruct->getGraphDdiTable().pfnGetArgumentProperties3(graphHandle, indexUsedByDriver, &arg);
        THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetArgumentProperties3", result, _zeroInitStruct->getGraphDdiTable());

        // getArgumentMetadata scans arg.name as a string_view, ahead of the NUL-termination check of the descriptor
        safeStringFromFixedBuffer(arg.name, ZE_MAX_GRAPH_ARGUMENT_NAME, "name", indexUsedByDriver);

        const auto optionalMetadata = getArgumentMetadata(graphHandle, indexUsedByDriver, arg.name);

        addDescriptor(arg.type,
                      createIODescriptorFromLevelZero(indexUsedByDriver, arg, optionalMetadata),
                      inputs,
                      outputs);
    }
}

std::optional<ze_graph_argument_metadata_t> ZeGraphExtWrappers::getArgumentMetadata(ze_graph_handle_t graphHandle,
                                                                                    uint32_t indexUsedByDriver,
                                                                                    std::string_view name) const {
    if (isStateInputName(name) || isStateOutputName(name) || isShapeTensorName(name) || isInitInputWeightsName(name) ||
        isInitOutputWeightsName(name) || isMainInputWeightsName(name)) {
        return std::nullopt;
    }

    _logger.debug("getArgumentMetadata - perform pfnGraphGetArgumentMetadata");
    ze_graph_argument_metadata_t metadata = {};
    metadata.stype = ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_METADATA;
    const auto result =
        _zeroInitStruct->getGraphDdiTable().pfnGraphGetArgumentMetadata(graphHandle, indexUsedByDriver, &metadata);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGraphGetArgumentMetadata", result, _zeroInitStruct->getGraphDdiTable());

    return metadata;
}

std::optional<std::string> ZeGraphExtWrappers::getCompatibilityDescriptor(ze_graph_handle_t graphHandle) const {
    if (_zeroInitStruct->getZeDrvApiVersion() < ZE_MAKE_VERSION(1, 16)) {
        return std::nullopt;
    }

    ze_runtime_requirements_graph_desc_t requirementsDesc = {};
    requirementsDesc.stype = ZE_STRUCTURE_TYPE_RUNTIME_REQUIREMENTS_GRAPH_DESC;
    requirementsDesc.pNext = nullptr;
    requirementsDesc.requirementsSrc = graphHandle;

    size_t size = 0;
    ze_result_t result =
        zeDeviceGetRuntimeRequirements(_zeroInitStruct->getDevice(), &requirementsDesc, &size, nullptr);
    if (result != ZE_RESULT_SUCCESS) {
        _logger.warning("zeDeviceGetRuntimeRequirements (size query) returned error: 0x%x",
                        static_cast<uint32_t>(result));
        return std::nullopt;
    }
    if (size == 0) {
        return std::nullopt;
    }

    // The driver writes a null-terminated string; size includes the terminator
    std::string descriptor(size, '\0');
    result = zeDeviceGetRuntimeRequirements(_zeroInitStruct->getDevice(), &requirementsDesc, &size, descriptor.data());
    if (result != ZE_RESULT_SUCCESS) {
        _logger.warning("zeDeviceGetRuntimeRequirements (data query) returned error: 0x%x",
                        static_cast<uint32_t>(result));
        return std::nullopt;
    }

    if (size > descriptor.size()) {
        _logger.warning("zeDeviceGetRuntimeRequirements returned inconsistent size: %zu > %zu",
                        size,
                        descriptor.size());
        return std::nullopt;
    }

    size_t outSize = size;
    if (outSize > 0 && descriptor[outSize - 1] == '\0') {
        --outSize;
    }
    descriptor.resize(outSize);

    _logger.debug("Fetched runtime requirements from driver: %s", descriptor.c_str());

    return descriptor;
}

NetworkMetadata ZeGraphExtWrappers::getNetworkMeta(GraphDescriptor& graphDescriptor) const {
    ze_graph_properties_t graphProperties = {};
    graphProperties.stype = ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES;

    _logger.debug("getNetworkMeta - perform pfnGetProperties");
    auto result = _zeroInitStruct->getGraphDdiTable().pfnGetProperties(graphDescriptor._handle, &graphProperties);
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnGetProperties", result, _zeroInitStruct->getGraphDdiTable());
    NetworkMetadata meta;
    for (uint32_t indexUsedByDriver = 0; indexUsedByDriver < graphProperties.numGraphArgs; ++indexUsedByDriver) {
        getMetadata(graphDescriptor._handle, indexUsedByDriver, meta.inputs, meta.outputs);
    }
    // TODO: support this information in CiD [track: E#33479]
    meta.numStreams = 1;
    meta.bindRelatedDescriptors();
    return meta;
}

std::optional<std::string> ZeGraphExtWrappers::getCompilerSupportedOptions() const {
    // Early exit if api is not supported
    if (!_isCompilerOptionQuerySupported) {
        _logger.debug("Compiler options query is not supported by the driver - skipping!");
        return std::nullopt;
    }

    // 1. ask driver for size of compiler supported options list
    _logger.debug("pfnCompilerGetSupportedOptions - obtain string size");
    size_t str_size = 0;
    auto result = _zeroInitStruct->getGraphDdiTable().pfnCompilerGetSupportedOptions(_zeroInitStruct->getDevice(),
                                                                                     ZE_NPU_COMPILER_OPTIONS,
                                                                                     &str_size,
                                                                                     nullptr);
    if (result == ZE_RESULT_SUCCESS) {
        if (str_size > 0) {
            _logger.debug("pfnCompilerGetSupportedOptions - obtain list");
            // 2. allocate buffer for it
            std::vector<char> sup_options_chr(str_size);
            // 3. ask driver to populate char list
            auto result =
                _zeroInitStruct->getGraphDdiTable().pfnCompilerGetSupportedOptions(_zeroInitStruct->getDevice(),
                                                                                   ZE_NPU_COMPILER_OPTIONS,
                                                                                   &str_size,
                                                                                   sup_options_chr.data());
            if (result == ZE_RESULT_SUCCESS) {
                // convert received buff to string
                std::string supported_options_list_str(sup_options_chr.data());
                return supported_options_list_str;
            } else if (result == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE) {
                return std::nullopt;
            } else {
                THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnCompilerGetSupportedOptions",
                                                result,
                                                _zeroInitStruct->getGraphDdiTable())
            }
        }
    } else if ((result == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE) || (result == ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE)) {
        return std::nullopt;
    } else {
        THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnCompilerGetSupportedOptions", result, _zeroInitStruct->getGraphDdiTable())
    }

    _logger.debug("pfnCompilerGetSupportedOptions - list size 0!");
    return "";
}

std::optional<bool> ZeGraphExtWrappers::isOptionSupported(const std::string& optName,
                                                          const std::optional<std::string>& optValue) const {
    // Early exit if api is not supported
    if (!_isCompilerOptionQuerySupported) {
        _logger.debug("Compiler option query is not supported by the driver - skipping!");
        return std::nullopt;
    }

    const char* optname_ch = optName.c_str();
    const char* optvalue_ch = optValue.has_value() ? optValue.value().c_str() : nullptr;
    auto result = _zeroInitStruct->getGraphDdiTable().pfnCompilerIsOptionSupported(_zeroInitStruct->getDevice(),
                                                                                   ZE_NPU_COMPILER_OPTIONS,
                                                                                   optname_ch,
                                                                                   optvalue_ch);
    if (result == ZE_RESULT_SUCCESS) {
        return true;
    } else if ((result == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE) || (result == ZE_RESULT_ERROR_DEPENDENCY_UNAVAILABLE) ||
               (result == ZE_RESULT_ERROR_UNKNOWN)) {
        return false;
    } else {
        THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnCompilerIsOptionSupported", result, _zeroInitStruct->getGraphDdiTable());
    }
    return false;
}

bool ZeGraphExtWrappers::isPluginModelHashSupported() const {
    return _graphExtVersion > ZE_MAKE_VERSION(1, 13);
}

void ZeGraphExtWrappers::evict_memory(const GraphDescriptor& graphDescriptor) const {
    if (_graphExtVersion < ZE_MAKE_VERSION(1, 16)) {
        _logger.info("Memory eviction is not supported by the current driver version.");
        return;
    }
    if (graphDescriptor._handle == nullptr) {
        _logger.info("Graph handle is null, nothing to release memory.");
        return;
    }
    THROW_ON_FAIL_FOR_LEVELZERO_EXT("pfnEvict",
                                    _zeroInitStruct->getGraphDdiTable().pfnEvict(graphDescriptor._handle),
                                    _zeroInitStruct->getGraphDdiTable());
}

}  // namespace intel_npu
