// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_context.hpp"

#include <ze_context_npu_ext.h>
#include <ze_graph_ext.h>

#include "intel_npu/utils/zero/zero_utils.hpp"

namespace intel_npu {

ZeroContext::ZeroContext(const ZeroTargetVersions& targets) : ZeroContext(std::make_shared<ZeroDriver>(targets)) {}

ZeroContext::ZeroContext(std::shared_ptr<ZeroDriver> driver)
    : _log("NPUZeroContext", Logger::global().level()),
      _driver(std::move(driver)) {
    OPENVINO_ASSERT(_driver != nullptr, "The driver of the level zero context is null");

    uint32_t device_count = 1;
    // Get npu target device
    THROW_ON_FAIL_FOR_LEVELZERO("zeDeviceGet", zeDeviceGet(_driver->getDriver(), &device_count, &_device_handle));

    // Create context - share between the compiler and the backend
    ze_context_desc_t context_desc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC, 0, 0};
    ze_context_handle_t ctx = nullptr;
    THROW_ON_FAIL_FOR_LEVELZERO("zeContextCreate", zeContextCreate(_driver->getDriver(), &context_desc, &ctx));
    _context.store(ctx);
    _log.debug("ZeroContext initialize complete");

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

const std::shared_ptr<ZeroContext> ZeroContext::getInstance() {
    static std::mutex mutex;
    static std::weak_ptr<ZeroContext> weak_instance;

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
        instance = std::make_shared<ZeroContext>();
        weak_instance = instance;
    }

    return instance;
}

void ZeroContext::destroyContextForInstance(std::shared_ptr<ZeroContext>& instance) {
    if (!instance) {
        return;
    }

    std::lock_guard<std::mutex> lock(instance->_mutex);
    instance->destroyContextLocked();
}

ze_device_graph_properties_t ZeroContext::getCompilerProperties() {
    std::lock_guard<std::mutex> lock(_mutex);
    initCompilerPropertiesLocked();
    return _compiler_properties.value();
}

void ZeroContext::initCompilerPropertiesLocked() {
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

uint32_t ZeroContext::getCompilerVersion() {
    std::lock_guard<std::mutex> lock(_mutex);
    initCompilerPropertiesLocked();
    return ZE_MAKE_VERSION(_compiler_properties->compilerVersion.major, _compiler_properties->compilerVersion.minor);
}

void ZeroContext::setContextProperties() {
    ze_context_properties_npu_ext_t context_properties_npu_ext = {ZE_STRUCTURE_TYPE_CONTEXT_PROPERTIES_NPU_EXT,
                                                                  nullptr,
                                                                  _context_options};
    THROW_ON_FAIL_FOR_LEVELZERO(
        "pfnSetProperties",
        _driver->getContextDdiTable().pfnSetProperties(_context.load(), &context_properties_npu_ext));
}

void ZeroContext::clearContextOptions(const uint32_t options) {
    std::lock_guard<std::mutex> lock(_mutex);
    _context_options &= ~options;
    setContextProperties();
}

void ZeroContext::setContextOptions(const uint32_t options) {
    std::lock_guard<std::mutex> lock(_mutex);
    _context_options |= options;
    setContextProperties();
}

void ZeroContext::destroyContextLocked() {
    _zero_mem_pool.clear();

    if (!_context.load()) {
        return;
    }

    _log.debug("ZeroContext - performing zeContextDestroy");
    auto result = zeContextDestroy(_context.load());
    if (result == ZE_RESULT_SUCCESS) {
        _context.store(nullptr);
        _log.debug("ZeroContext - zeContextDestroy succeeded");
    } else if (result == ZE_RESULT_ERROR_UNINITIALIZED) {
        _context.store(nullptr);
        _log.warning("zeContextDestroy failed to destroy the context; Level zero context was already destroyed");
    } else {
        _log.error("zeContextDestroy failed %#X", uint64_t(result));
    }
}

ZeroContext::~ZeroContext() {
    std::lock_guard<std::mutex> lock(_mutex);
    try {
        destroyContextLocked();
    } catch (const std::exception& e) {
        _log.error("ZeroContext::~ZeroContext - exception during context destruction: %s", e.what());
    } catch (...) {
        _log.error("ZeroContext::~ZeroContext - unknown exception during context destruction");
    }
}

}  // namespace intel_npu
