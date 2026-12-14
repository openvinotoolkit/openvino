// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_init.hpp"

#include <ze_graph_ext.h>

#include "intel_npu/utils/zero/zero_utils.hpp"

namespace intel_npu {

ZeroInitStructsHolder::ZeroInitStructsHolder(const ZeroTargetVersions& targets)
    : _driver(std::make_shared<ZeroDriver>(targets)) {
    uint32_t device_count = 1;
    // Get npu target device
    THROW_ON_FAIL_FOR_LEVELZERO("zeDeviceGet", zeDeviceGet(_driver->getDriver(), &device_count, &_device_handle));

    // Create context - share between the compiler and the backend
    _context = std::make_shared<ZeroContext>(_driver);

    // Discover if standard allocation is supported
    ze_device_external_memory_properties_t external_memory_properties_desc = {};
    external_memory_properties_desc.stype = ZE_STRUCTURE_TYPE_DEVICE_EXTERNAL_MEMORY_PROPERTIES;
    auto res = zeDeviceGetExternalMemoryProperties(_device_handle, &external_memory_properties_desc);
    if (res == ZE_RESULT_SUCCESS) {
#ifdef _WIN32
        if (external_memory_properties_desc.memoryAllocationImportTypes & ZE_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32) {
            _external_memory_fd_win32_supported = true;
        }
#else
        if (external_memory_properties_desc.memoryAllocationImportTypes & ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF) {
            _external_memory_fd_win32_supported = true;
        }
#endif

        if (external_memory_properties_desc.memoryAllocationImportTypes &
            ZE_EXTERNAL_MEMORY_TYPE_FLAG_STANDARD_ALLOCATION) {
            _external_memory_standard_allocation_supported = true;
        }
    }

    if (_driver->isExternalMemoryMappingSupported()) {
        _external_memory_standard_allocation_supported = true;
    }

    _command_queue_group_ordinal =
        zeroUtils::findCommandQueueGroupOrdinal(_device_handle, ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE);
}

const std::shared_ptr<ZeroInitStructsHolder> ZeroInitStructsHolder::getInstance() {
    static std::mutex mutex;
    static std::weak_ptr<ZeroInitStructsHolder> weak_instance;

    std::lock_guard<std::mutex> lock(mutex);
    auto instance = weak_instance.lock();

    if (instance) {
        // Check if device is still valid
        auto res = zeDeviceGetStatus(instance->getDevice());
        if (res == ZE_RESULT_ERROR_DEVICE_LOST) {
            destroyContextForInstance(instance);
            weak_instance.reset();
            instance.reset();
        }
    }

    if (!instance) {
        instance = std::make_shared<ZeroInitStructsHolder>();
        weak_instance = instance;
    }

    return instance;
}

void ZeroInitStructsHolder::destroyContextForInstance(std::shared_ptr<ZeroInitStructsHolder>& instance) {
    if (!instance) {
        return;
    }

    instance->_context->destroy();
}

ze_device_graph_properties_t ZeroInitStructsHolder::getCompilerProperties() {
    std::lock_guard<std::mutex> lock(_mutex);
    initCompilerPropertiesLocked();
    return _compiler_properties.value();
}

void ZeroInitStructsHolder::initCompilerPropertiesLocked() {
    if (_compiler_properties.has_value()) {
        return;
    }

    // Keep optional disengaged unless driver query succeeds.
    ze_device_graph_properties_t compiler_properties = {};
    compiler_properties.stype = ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES;
    THROW_ON_FAIL_FOR_LEVELZERO(
        "pfnDeviceGetGraphProperties",
        _driver->getGraphDdiTable().pfnDeviceGetGraphProperties(_device_handle, &compiler_properties));

    _compiler_properties = compiler_properties;
}

uint32_t ZeroInitStructsHolder::getCompilerVersion() {
    std::lock_guard<std::mutex> lock(_mutex);
    initCompilerPropertiesLocked();
    return ZE_MAKE_VERSION(_compiler_properties->compilerVersion.major, _compiler_properties->compilerVersion.minor);
}

}  // namespace intel_npu
