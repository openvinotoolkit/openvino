// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include "intel_npu/utils/zero/zero_context.hpp"
#include "intel_npu/utils/zero/zero_driver.hpp"
#include "intel_npu/utils/zero/zero_mem_pool.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"

namespace intel_npu {

/**
 * Holder for the level zero structures which must be initialized via call to the driver once zero backend is loaded,
 * and de-initialized after their last use is over.
 * @details It puts together the driver (ZeroDriver), the context (ZeroContext) and the device facts, and gives the
 * users one place to ask them from. The device facts move to their own class in a later step.
 */
class ZeroInitStructsHolder final {
public:
    explicit ZeroInitStructsHolder(const ZeroTargetVersions& targets = {});

    ZeroInitStructsHolder(const ZeroInitStructsHolder&) = delete;
    ZeroInitStructsHolder& operator=(const ZeroInitStructsHolder&) = delete;

    ~ZeroInitStructsHolder() = default;

    inline const std::shared_ptr<ZeroDriver>& getZeroDriver() const {
        return _driver;
    }
    inline const std::shared_ptr<ZeroContext>& getZeroContext() const {
        return _context;
    }

    inline ze_driver_handle_t getDriver() const {
        return _driver->getDriver();
    }
    inline ze_device_handle_t getDevice() const {
        return _device_handle;
    }
    inline ze_context_handle_t getContext() const {
        return _context->getHandle();
    }
    inline ze_graph_dditable_ext_curr_t& getGraphDdiTable() const {
        return _driver->getGraphDdiTable();
    }
    inline ze_command_queue_npu_dditable_ext_curr_t& getCommandQueueDdiTable() const {
        return _driver->getCommandQueueDdiTable();
    }
    inline ze_graph_profiling_dditable_ext_curr_t& getProfilingDdiTable() const {
        return _driver->getProfilingDdiTable();
    }
    inline uint32_t getDriverVersion() const {
        return _driver->getDriverVersion();
    }
    inline uint32_t getGraphExtVersion() const {
        return _driver->getGraphExtVersion();
    }
    inline uint32_t getMutableCommandListExtVersion() const {
        return _driver->getMutableCommandListExtVersion();
    }
    inline ze_api_version_t getZeDrvApiVersion() const {
        return _driver->getZeDrvApiVersion();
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
        return _external_memory_standard_allocation_supported;
    }
    inline bool isExternalMemoryFdWin32Supported() const {
        return _external_memory_fd_win32_supported;
    }
    inline bool isCommandQueueSetPrioritySupported() const {
        return _driver->isCommandQueueSetPrioritySupported();
    }
    inline bool isCommandQueueQosSupported() const {
        return _driver->isCommandQueueQosSupported();
    }
    inline uint32_t getCommandQueueGroupOrdinal() const {
        return _command_queue_group_ordinal;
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

    ze_device_graph_properties_t getCompilerProperties();

    uint32_t getCompilerVersion();

private:
    void initCompilerPropertiesLocked();

    // the driver must outlive the context
    std::shared_ptr<ZeroDriver> _driver;
    std::shared_ptr<ZeroContext> _context;

    ze_device_handle_t _device_handle = nullptr;

    std::optional<ze_device_graph_properties_t> _compiler_properties = std::nullopt;

    bool _external_memory_standard_allocation_supported = false;
    bool _external_memory_fd_win32_supported = false;

    uint32_t _command_queue_group_ordinal = 0;

    std::mutex _mutex;
};

}  // namespace intel_npu
