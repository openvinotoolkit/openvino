// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <level_zero/ze_api.h>
#include <limits.h>
#include <ze_graph_ext.h>

#include <algorithm>
#include <cstring>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_result.hpp"
#include "openvino/core/memory_util.hpp"
#include "zero_types.hpp"

namespace intel_npu {

namespace zeroUtils {

#define THROW_ON_FAIL_FOR_LEVELZERO_EXT(step, result, graph_ddi_table_ext)                  \
    {                                                                                       \
        ze_result_t ret = (result);                                                         \
        if (ZE_RESULT_SUCCESS != ret) {                                                     \
            OPENVINO_THROW("L0 ",                                                           \
                           step,                                                            \
                           " result: ",                                                     \
                           intel_npu::ze_result_to_string(ret),                             \
                           ", code 0x",                                                     \
                           std::hex,                                                        \
                           uint64_t(ret),                                                   \
                           " - ",                                                           \
                           intel_npu::ze_result_to_description(ret),                        \
                           " . ",                                                           \
                           intel_npu::zeroUtils::getLatestBuildError(graph_ddi_table_ext)); \
        }                                                                                   \
    }

#define THROW_ON_FAIL_FOR_LEVELZERO(step, result)                     \
    {                                                                 \
        ze_result_t ret = (result);                                   \
        if (ZE_RESULT_SUCCESS != ret) {                               \
            OPENVINO_THROW("L0 ",                                     \
                           step,                                      \
                           " result: ",                               \
                           intel_npu::ze_result_to_string(ret),       \
                           ", code 0x",                               \
                           std::hex,                                  \
                           uint64_t(ret),                             \
                           " - ",                                     \
                           intel_npu::ze_result_to_description(ret)); \
        }                                                             \
    }

static inline ze_command_queue_priority_t toZeQueuePriority(const ov::hint::Priority& val) {
    switch (val) {
    case ov::hint::Priority::LOW:
        return ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_LOW;
    case ov::hint::Priority::MEDIUM:
        return ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
    case ov::hint::Priority::HIGH:
        return ZE_COMMAND_QUEUE_PRIORITY_PRIORITY_HIGH;
    default:
        OPENVINO_THROW("Incorrect queue priority.");
    }
}

static inline std::optional<ze_command_queue_workload_type_t> toZeQueueWorkloadType(const ov::WorkloadType val) {
    switch (val) {
    case ov::WorkloadType::DEFAULT:
        return std::optional<ze_command_queue_workload_type_t>{ZE_WORKLOAD_TYPE_DEFAULT};
    case ov::WorkloadType::EFFICIENT:
        return std::optional<ze_command_queue_workload_type_t>{ZE_WORKLOAD_TYPE_BACKGROUND};
    default:
        OPENVINO_THROW("Incorrect workload type.");
    }
}

static inline ze_command_queue_qos_ext_t toZeQueueQos(const ov::QoS val) {
    switch (val) {
    case ov::QoS::DEFAULT:
        return ZE_COMMAND_QUEUE_QOS_EXT_DEFAULT;
    case ov::QoS::HIGH:
        return ZE_COMMAND_QUEUE_QOS_EXT_HIGH;
    case ov::QoS::MEDIUM:
        return ZE_COMMAND_QUEUE_QOS_EXT_MEDIUM;
    case ov::QoS::LOW:
        return ZE_COMMAND_QUEUE_QOS_EXT_LOW;
    case ov::QoS::UTILITY:
        return ZE_COMMAND_QUEUE_QOS_EXT_UTILITY;
    case ov::QoS::ECO:
        return ZE_COMMAND_QUEUE_QOS_EXT_ECO;
    default:
        OPENVINO_THROW("Incorrect QoS level.");
    }
}

static inline ov::QoS toOVQos(const ze_command_queue_qos_ext_t val) {
    switch (val) {
    case ZE_COMMAND_QUEUE_QOS_EXT_DEFAULT:
        return ov::QoS::DEFAULT;
    case ZE_COMMAND_QUEUE_QOS_EXT_HIGH:
        return ov::QoS::HIGH;
    case ZE_COMMAND_QUEUE_QOS_EXT_MEDIUM:
        return ov::QoS::MEDIUM;
    case ZE_COMMAND_QUEUE_QOS_EXT_LOW:
        return ov::QoS::LOW;
    case ZE_COMMAND_QUEUE_QOS_EXT_UTILITY:
        return ov::QoS::UTILITY;
    case ZE_COMMAND_QUEUE_QOS_EXT_ECO:
        return ov::QoS::ECO;
    default:
        OPENVINO_THROW("Incorrect QoS level.");
    }
}

static inline ov::element::Type_t toOVElementType(const ze_graph_argument_precision_t zeElementType) {
    switch (zeElementType) {
    case ZE_GRAPH_ARGUMENT_PRECISION_UNKNOWN:
        return ov::element::Type_t::dynamic;
    case ZE_GRAPH_ARGUMENT_PRECISION_DYNAMIC:
        return ov::element::Type_t::dynamic;
    case ZE_GRAPH_ARGUMENT_PRECISION_BOOLEAN:
        return ov::element::Type_t::boolean;
    case ZE_GRAPH_ARGUMENT_PRECISION_NF4:
        return ov::element::Type_t::nf4;
    case ZE_GRAPH_ARGUMENT_PRECISION_FP4_E2M1:
        return ov::element::Type_t::f4e2m1;
    case ZE_GRAPH_ARGUMENT_PRECISION_FP8_E4M3:
        return ov::element::Type_t::f8e4m3;
    case ZE_GRAPH_ARGUMENT_PRECISION_FP8_E5M2:
        return ov::element::Type_t::f8e5m2;
    case ZE_GRAPH_ARGUMENT_PRECISION_FP8_E8M0:
        return ov::element::Type_t::f8e8m0;
    case ZE_GRAPH_ARGUMENT_PRECISION_BF16:
        return ov::element::Type_t::bf16;
    case ZE_GRAPH_ARGUMENT_PRECISION_FP16:
        return ov::element::Type_t::f16;
    case ZE_GRAPH_ARGUMENT_PRECISION_FP32:
        return ov::element::Type_t::f32;
    case ZE_GRAPH_ARGUMENT_PRECISION_FP64:
        return ov::element::Type_t::f64;
    case ZE_GRAPH_ARGUMENT_PRECISION_INT4:
        return ov::element::Type_t::i4;
    case ZE_GRAPH_ARGUMENT_PRECISION_INT8:
        return ov::element::Type_t::i8;
    case ZE_GRAPH_ARGUMENT_PRECISION_INT16:
        return ov::element::Type_t::i16;
    case ZE_GRAPH_ARGUMENT_PRECISION_INT32:
        return ov::element::Type_t::i32;
    case ZE_GRAPH_ARGUMENT_PRECISION_INT64:
        return ov::element::Type_t::i64;
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT2:
        return ov::element::Type_t::u2;
    case ZE_GRAPH_ARGUMENT_PRECISION_BIN:
        return ov::element::Type_t::u1;
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT4:
        return ov::element::Type_t::u4;
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT8:
        return ov::element::Type_t::u8;
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT16:
        return ov::element::Type_t::u16;
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT32:
        return ov::element::Type_t::u32;
    case ZE_GRAPH_ARGUMENT_PRECISION_UINT64:
        return ov::element::Type_t::u64;
    default:
        return ov::element::Type_t::dynamic;
    }
}

static inline ov::element::Type_t toStorageType(const ov::element::Type_t type) {
    switch (type) {
    // The NPU driver stores boolean tensors as u8
    case ov::element::Type_t::boolean:
        return ov::element::Type_t::u8;
    default:
        return type;
    }
}

// True when two element types share driver storage. Equal types always share storage.
static inline bool sameStorage(const ov::element::Type& first, const ov::element::Type& second) {
    return toStorageType(static_cast<ov::element::Type_t>(first)) ==
           toStorageType(static_cast<ov::element::Type_t>(second));
}

static inline std::string getLatestBuildError(ze_graph_dditable_ext_curr_t& _graph_ddi_table_ext) {
    Logger _logger("LevelZeroUtils", Logger::global().level());
    _logger.debug("getLatestBuildError start");

    uint32_t graphDdiExtVersion = _graph_ddi_table_ext.version();
    if (graphDdiExtVersion >= ZE_GRAPH_EXT_VERSION_1_4) {
        // Get log size
        uint32_t size = 0;
        // Null graph handle to get error log
        auto result = _graph_ddi_table_ext.pfnBuildLogGetString(nullptr, &size, nullptr);
        if (ZE_RESULT_SUCCESS != result) {
            // The failure will not break normal execution, only warning here
            _logger.warning("getLatestBuildError Failed to get size of latest error log!");
            return "";
        }

        if (size <= 0) {
            // The failure will not break normal execution, only warning here
            _logger.warning("getLatestBuildError No error log stored in driver when error "
                            "detected, may not be compiler issue!");
            return "";
        }

        // Get log content
        std::string logContent{};
        logContent.resize(size);
        result = _graph_ddi_table_ext.pfnBuildLogGetString(nullptr, &size, const_cast<char*>(logContent.data()));
        if (ZE_RESULT_SUCCESS != result) {
            // The failure will not break normal execution, only warning here
            _logger.warning("getLatestBuildError size of latest error log > 0, failed to get "
                            "content of latest error log!");
            return "";
        }
        _logger.debug("getLatestBuildError end");
        return logContent;
    } else {
        return "";
    }
}

static inline uint64_t get_l0_context_memory_allocation_id(ze_context_handle_t handle, const void* ptr) {
    ze_memory_allocation_properties_t desc = {};
    desc.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    auto res = intel_npu::zeMemGetAllocProperties(handle, ptr, &desc, nullptr);
    if (res == ZE_RESULT_SUCCESS && desc.id > 0 &&
        ((desc.type == ZE_MEMORY_TYPE_HOST) || (desc.type == ZE_MEMORY_TYPE_DEVICE) ||
         (desc.type == ZE_MEMORY_TYPE_SHARED) || (desc.type == ZE_MEMORY_TYPE_HOST_IMPORTED))) {
        return desc.id;
    }

    return 0;
}

template <typename Type>
std::optional<Type> extract_object(const ov::AnyMap& params, const ov::Property<Type>& p) {
    auto itrHandle = params.find(p.name());
    if (itrHandle == params.end()) {
        return std::nullopt;
    }

    return ov::Any(itrHandle->second).as<Type>();
}

static inline size_t get_capacity_size(const ov::element::Type& type,
                                       const ov::Shape& shape,
                                       const ov::Strides& strides) {
    const auto byte_shape = ov::util::get_byte_memory_shape(type, shape);
    size_t capacity = 0;
    const size_t rank = shape.size();
    for (size_t i = 0; i < rank; ++i) {
        if (i == rank - 1) {
            // Last dimension: use shape[i] * stride[i]
            capacity += byte_shape[i] * strides[i];
        } else {
            // Other dimensions: use (shape[i] - 1) * stride[i]
            capacity += (shape[i] - 1) * strides[i];
        }
    }

    return capacity;
}

// Converts byte strides to element strides, accounting for sub-byte element types whose
// innermost dimension byte stride is a non-addressable placeholder (element stride is always 1).
static inline ov::Strides byte_strides_to_element_strides(const ov::Strides& byte_strides,
                                                          const ov::element::Type& type) {
    const auto bitwidth = type.bitwidth();
    OPENVINO_ASSERT(bitwidth != 0, "Element bitwidth must be greater than 0");

    ov::Strides element_strides(byte_strides.size());
    std::transform(byte_strides.begin(), byte_strides.end(), element_strides.begin(), [bitwidth](size_t byte_stride) {
        OPENVINO_ASSERT((byte_stride * CHAR_BIT) % bitwidth == 0,
                        "Stride ",
                        byte_stride,
                        " bytes is not aligned to element bitwidth ",
                        bitwidth,
                        ". Strides must be whole-byte multiples of the element size.");
        return byte_stride * CHAR_BIT / bitwidth;
    });

    if (!element_strides.empty() && bitwidth < CHAR_BIT) {
        element_strides.back() = 1;
    }

    return element_strides;
}

static inline uint32_t findCommandQueueGroupOrdinal(
    ze_device_handle_t device_handle,
    const ze_command_queue_group_property_flags_t command_queue_group_property) {
    std::vector<ze_command_queue_group_properties_t> command_group_properties;
    uint32_t command_queue_group_count = 0;

    // Discover all command queue groups
    THROW_ON_FAIL_FOR_LEVELZERO(
        "zeDeviceGetCommandQueueGroupProperties",
        intel_npu::zeDeviceGetCommandQueueGroupProperties(device_handle, &command_queue_group_count, nullptr));

    command_group_properties.resize(command_queue_group_count);

    for (auto& prop : command_group_properties) {
        prop.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        prop.pNext = nullptr;
    }

    THROW_ON_FAIL_FOR_LEVELZERO("zeDeviceGetCommandQueueGroupProperties",
                                intel_npu::zeDeviceGetCommandQueueGroupProperties(device_handle,
                                                                                  &command_queue_group_count,
                                                                                  command_group_properties.data()));

    for (uint32_t index = 0; index < command_group_properties.size(); ++index) {
        const auto& flags = command_group_properties[index].flags;
        if (flags == command_queue_group_property) {
            return index;
        }
    }

    // if we don't find a group where only the proper flag is enabled then search for a group where that flag is
    // enabled
    for (uint32_t index = 0; index < command_group_properties.size(); ++index) {
        const auto& flags = command_group_properties[index].flags;
        if (flags & command_queue_group_property) {
            return index;
        }
    }

    // if still don't find compute flag, return 0
    return 0;
}

static inline bool isExtensionNameMatching(const char* propertyName, const char* extName) {
    if (strcmp(propertyName, extName) == 0) {
        return true;
    }

    // Older drivers use specific names for different graph ext versions, e.g.: ZE_extension_graph_1_1
    if (strcmp(extName, ZE_GRAPH_EXT_NAME) != 0) {
        return false;
    }

    const size_t extNameLen = strlen(extName);
    return strncmp(propertyName, extName, extNameLen) == 0 && propertyName[extNameLen] == '_' &&
           propertyName[extNameLen + 1] >= '0' && propertyName[extNameLen + 1] <= '9';
}

static inline std::tuple<uint32_t, std::string> queryDriverExtensionVersion(
    const char* extName,
    uint32_t extCurrentVersion,
    const std::vector<ze_driver_extension_properties_t>& extProps,
    uint32_t count) {
    const char* functionExtName = nullptr;
    uint32_t targetVersion = 0;

    for (uint32_t i = 0; i < count; ++i) {
        const auto& property = extProps[i];

        if (!isExtensionNameMatching(property.name, extName)) {
            continue;
        }

        if (property.version >= extCurrentVersion) {
            functionExtName = property.name;
            targetVersion = extCurrentVersion;
            break;
        }

        // Use the latest version supported by the driver - We need to go through all the properties for older drivers
        // that use specific names for different graph ext versions, e.g.: ZE_extension_graph_1_1,
        // ZE_extension_graph_1_2
        if (property.version > targetVersion) {
            functionExtName = property.name;
            targetVersion = property.version;
        }
    }

    return std::make_tuple(targetVersion, functionExtName ? functionExtName : "");
}

}  // namespace zeroUtils
}  // namespace intel_npu
