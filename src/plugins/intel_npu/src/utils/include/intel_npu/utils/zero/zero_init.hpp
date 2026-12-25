// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "intel_npu/utils/zero/zero_context.hpp"
#include "intel_npu/utils/zero/zero_device.hpp"
#include "intel_npu/utils/zero/zero_driver.hpp"
#include "intel_npu/utils/zero/zero_mem_pool.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"

namespace intel_npu {

/**
 * Holder for the level zero structures which must be initialized via call to the driver once zero backend is loaded,
 * and de-initialized after their last use is over.
 * @details It puts together the driver (ZeroDriver), the context (ZeroContext) and the device facts, and gives the
 * users one place to ask them from. The device facts are in ZeroDevice.
 */
class ZeroInitStructsHolder final {
public:
    explicit ZeroInitStructsHolder(const ZeroTargetVersions& targets = {});

    ZeroInitStructsHolder(const ZeroInitStructsHolder&) = delete;
    ZeroInitStructsHolder& operator=(const ZeroInitStructsHolder&) = delete;

    ~ZeroInitStructsHolder() = default;

    inline std::shared_ptr<IDriver> getZeroDriver() const {
        return _driver;
    }
    inline std::shared_ptr<IDevice> getZeroDevice() const {
        return _device;
    }
    inline std::shared_ptr<IContext> getZeroContext() const {
        return _context;
    }

    inline ze_driver_handle_t getDriver() const {
        return static_cast<ze_driver_handle_t>(_driver->getHandle());
    }
    inline ze_device_handle_t getDevice() const {
        return static_cast<ze_device_handle_t>(_device->getHandle());
    }
    inline ze_context_handle_t getContext() const {
        return static_cast<ze_context_handle_t>(_context->getHandle());
    }
    inline std::shared_ptr<IExtTables> getExtTables() const {
        return _driver->getExtTables();
    }
    inline ze_graph_dditable_ext_curr_t& getGraphDdiTable() const {
        return *_driver->getExtTables()->getGraphExt();
    }
    inline ze_command_queue_npu_dditable_ext_curr_t& getCommandQueueDdiTable() const {
        return *_driver->getExtTables()->getCommandQueueExt();
    }
    inline ze_graph_profiling_dditable_ext_curr_t& getProfilingDdiTable() const {
        return *_driver->getExtTables()->getProfilingExt();
    }
    inline uint32_t getDriverVersion() const {
        return _driver->getDriverVersion();
    }
    inline uint32_t getMutableCommandListExtVersion() const {
        return _driver->getMutableCommandListExtVersion();
    }
    inline ze_api_version_t getZeDrvApiVersion() const {
        return static_cast<ze_api_version_t>(_driver->getApiVersion());
    }
    inline bool isCommandQueueExtSupported() const {
        return _driver->isCommandQueueExtSupported();
    }
    inline bool isLUIDExtSupported() const {
        return _driver->isLUIDExtSupported();
    }
    inline bool isContextExtSupported() const {
        return _driver->isContextExtSupported();
    }
    inline bool isExternalMemoryStandardAllocationSupported() const {
        return _device->isExternalMemoryStandardAllocationSupported();
    }
    inline bool isExternalMemoryFdWin32Supported() const {
        return _device->isExternalMemoryFdWin32Supported();
    }
    inline bool isCommandQueueSetPrioritySupported() const {
        return _driver->isCommandQueueSetPrioritySupported();
    }
    inline bool isCommandQueueQosSupported() const {
        return _driver->isCommandQueueQosSupported();
    }
    inline bool isCommandQueueDeviceSyncSupported() const {
        return _driver->isCommandQueueDeviceSyncSupported();
    }
    inline uint32_t getCommandQueueGroupOrdinal() const {
        return _device->getCommandQueueGroupOrdinal();
    }

    inline void setContextOptions(const uint32_t options) {
        _context->setOptions(options);
    }
    inline void clearContextOptions(const uint32_t options) {
        _context->clearOptions(options);
    }

    static const std::shared_ptr<ZeroInitStructsHolder> getInstance();

    /**
     * @brief Destroys the level zero context held by the instance, and clears the memory pool.
     */
    static void destroyContextForInstance(std::shared_ptr<ZeroInitStructsHolder>& instance);

    /**
     * @brief The registry of the memory allocated on the context. The allocations are made and tracked through the
     * zero_mem helpers, this is exposed so that the tests can check what is registered.
     */
    inline ZeroMemPool& getZeroMemPool() {
        return _context->getZeroMemPool();
    }

    inline IDevice::CompilerProperties getCompilerProperties() {
        return _device->getCompilerProperties();
    }

    inline uint64_t getAllocMemSize() const {
        return _context->getAllocMemSize();
    }

    inline uint64_t getTotalMemSize() const {
        return _context->getTotalMemSize();
    }

    inline bool isTotalMemSizeAggregateBudget() const {
        return _context->isTotalMemSizeAggregateBudget();
    }

    /**
     * @brief The driver-reported maximum size, in bytes, of a single memory allocation.
     */
    inline uint64_t getMaxMemAllocSize() const {
        return _device->getMaxMemAllocSize();
    }

private:
    // the driver must outlive the device and the context
    std::shared_ptr<ZeroDriver> _driver;
    std::shared_ptr<ZeroDevice> _device;
    std::shared_ptr<ZeroContext> _context;
};

}  // namespace intel_npu
