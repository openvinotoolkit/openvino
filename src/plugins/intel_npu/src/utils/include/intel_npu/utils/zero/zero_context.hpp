// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_driver.hpp"
#include "intel_npu/utils/zero/zero_mem_pool.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"

namespace intel_npu {

namespace zero_mem {
class ZeroMemPoolManager;
}  // namespace zero_mem

/**
 * @brief The level zero context created on the NPU driver, together with the device it works with, the registry of the
 * memory allocated on it and the context options.
 * @details It must be initialized via a call to the driver once the zero backend is loaded, and de-initialized after
 * its last use is over. For now it also forwards the getters of the driver, so that the users do not need to know
 * about ZeroDriver.
 */
class ZeroContext final {
public:
    explicit ZeroContext(const ZeroTargetVersions& targets = {});
    explicit ZeroContext(std::shared_ptr<ZeroDriver> driver);

    ZeroContext(const ZeroContext&) = delete;
    ZeroContext& operator=(const ZeroContext&) = delete;

    ~ZeroContext();

    inline const std::shared_ptr<ZeroDriver>& getZeroDriver() const {
        return _driver;
    }

    inline ze_driver_handle_t getDriver() const {
        return _driver->getDriver();
    }
    inline ze_device_handle_t getDevice() const {
        return _device_handle;
    }
    inline ze_context_handle_t getContext() const {
        return _context.load();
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

    void setContextOptions(const uint32_t options);
    void clearContextOptions(const uint32_t options);

    static const std::shared_ptr<ZeroContext> getInstance();

    /**
     * @brief Destroys the level zero context held by the instance, and clears the memory pool.
     */
    static void destroyContextForInstance(std::shared_ptr<ZeroContext>& instance);

    /**
     * @brief The registry of the memory allocated on the context. The allocations are made and tracked through the
     * zero_mem helpers, this is exposed so that the tests can check what is registered.
     */
    inline ZeroMemPool& getZeroMemPool() {
        return _zero_mem_pool;
    }

    ze_device_graph_properties_t getCompilerProperties();

    uint32_t getCompilerVersion();

private:
    friend class zero_mem::ZeroMemPoolManager;

    void initCompilerPropertiesLocked();
    void setContextProperties();
    void destroyContextLocked();

    Logger _log;

    // the driver must outlive the context
    std::shared_ptr<ZeroDriver> _driver;

    std::atomic<ze_context_handle_t> _context{nullptr};
    ze_device_handle_t _device_handle = nullptr;

    std::optional<ze_device_graph_properties_t> _compiler_properties = std::nullopt;

    bool _external_memory_standard_allocation_supported = false;
    bool _external_memory_fd_win32_supported = false;

    uint32_t _context_options = 0;
    uint32_t _command_queue_group_ordinal = 0;

    // Per-context global registry for ZeroMem tracking.
    // The pool object lives in the context, while all create/import/look-up operations
    // are performed through zero_mem helper APIs (and their manager), which also synchronize
    // updates and cleanup.
    ZeroMemPool _zero_mem_pool;

    std::mutex _mutex;
};

}  // namespace intel_npu
