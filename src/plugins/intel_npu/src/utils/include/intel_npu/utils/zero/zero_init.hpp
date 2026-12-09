// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <ze_intel_npu_uuid.h>

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_mem_pool.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"

namespace intel_npu {

namespace zero_mem {
class ZeroMemPoolManager;
}  // namespace zero_mem

/**
 * @brief The versions the plugin asks the driver for: the level zero API and each extension.
 * @details The defaults are what the plugin uses in production. The driver reports what it supports, the holder
 * negotiates down to it. Tests can lower individual versions to exercise the negotiation with older drivers.
 * The versions the driver actually gives are not here: they are returned by the getters of the holder.
 */
struct ZeroTargetVersions {
    ze_api_version_t zeApiVersion = ZE_API_VERSION_1_18;
    uint32_t driverNpuExtVersion = ZE_DRIVER_NPU_EXT_VERSION_1_0;
    uint32_t graphNpuExtVersion = ZE_GRAPH_EXT_VERSION_1_19;
    uint32_t commandQueueNpuExtVersion = ZE_COMMAND_QUEUE_NPU_EXT_VERSION_1_1;
    uint32_t profilingNpuExtVersion = ZE_PROFILING_DATA_EXT_VERSION_1_0;
    uint32_t contextNpuExtVersion = ZE_CONTEXT_NPU_EXT_VERSION_1_0;
    uint32_t mutableCommandListExtVersion = ZE_MUTABLE_COMMAND_LIST_EXP_VERSION_1_1;
    uint32_t externalMemMapSysMemExtVersion = ZE_EXTERNAL_MEMMAP_SYSMEM_EXT_VERSION_1_0;
    uint32_t commandQueueSetPriorityExtVersion = ZE_COMMAND_QUEUE_SET_PRIORITY_EXT_VERSION_1_0;
    uint32_t deviceLuidExtVersion = ZE_DEVICE_LUID_EXT_VERSION_1_0;
    uint32_t commandQueueQosExtVersion = ZE_COMMAND_QUEUE_QOS_EXT_VERSION_1_0;
};

/**
 * Holder for the level zero structures which must be initialized via call to the driver once zero backend is loaded,
 * and de-initialized after their last use is over.
 */
class ZeroInitStructsHolder final {
public:
    explicit ZeroInitStructsHolder(const ZeroTargetVersions& targets = {});

    ZeroInitStructsHolder(const ZeroInitStructsHolder&) = delete;
    ZeroInitStructsHolder& operator=(const ZeroInitStructsHolder&) = delete;

    ~ZeroInitStructsHolder();

    inline ze_driver_handle_t getDriver() const {
        return _driver_handle;
    }
    inline ze_device_handle_t getDevice() const {
        return _device_handle;
    }
    inline ze_context_handle_t getContext() const {
        return _context.load();
    }
    inline ze_graph_dditable_ext_curr_t& getGraphDdiTable() const {
        return *_graph_dditable_ext_decorator;
    }
    inline ze_command_queue_npu_dditable_ext_curr_t& getCommandQueueDdiTable() const {
        return *_command_queue_npu_dditable_ext_decorator;
    }
    inline ze_graph_profiling_dditable_ext_curr_t& getProfilingDdiTable() const {
        return *_graph_profiling_npu_dditable_ext_decorator;
    }
    inline uint32_t getDriverVersion() const {
        return _driver_properties.driverVersion;
    }
    inline uint32_t getGraphExtVersion() const {
        return _graph_dditable_ext_decorator->version();
    }
    inline uint32_t getMutableCommandListExtVersion() const {
        return getExtensionVersion(ZE_MUTABLE_COMMAND_LIST_EXP_NAME);
    }
    inline ze_api_version_t getZeDrvApiVersion() const {
        return _ze_drv_api_version;
    }
    inline bool isCommandQueueExtSupported() const {
        return isExtensionSupported(ZE_COMMAND_QUEUE_NPU_EXT_NAME);
    }
    inline bool isLUIDExtSupported() const {
        return isExtensionSupported(ZE_DEVICE_LUID_EXT_NAME);
    }
    inline bool isContextExtSupported() const {
        return isExtensionSupported(ZE_CONTEXT_NPU_EXT_NAME);
    }
    inline bool isExternalMemoryStandardAllocationSupported() const {
        return _external_memory_standard_allocation_supported;
    }
    inline bool isExternalMemoryFdWin32Supported() const {
        return _external_memory_fd_win32_supported;
    }
    inline bool isCommandQueueSetPrioritySupported() const {
        return isExtensionSupported(ZE_COMMAND_QUEUE_SET_PRIORITY_EXT_NAME);
    }
    inline bool isCommandQueueQosSupported() const {
        return isExtensionSupported(ZE_COMMAND_QUEUE_QOS_EXT_NAME);
    }
    inline uint32_t getCommandQueueGroupOrdinal() const {
        return _command_queue_group_ordinal;
    }

    void setContextOptions(const uint32_t options);
    void clearContextOptions(const uint32_t options);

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
        return _zero_mem_pool;
    }

    ze_device_graph_properties_t getCompilerProperties();

    uint32_t getCompilerVersion();

private:
    friend class zero_mem::ZeroMemPoolManager;

    void initNpuDriver(const ze_api_version_t zeApiVersion);
    void initCompilerPropertiesLocked();
    void getExtensionFunctionAddress(const std::string& name, const uint32_t version, void** function_address);
    void setContextProperties();
    void destroyContextLocked();

    // Returns the version negotiated between plugin and driver for <ext_name>, or 0 if the extension is not supported
    inline uint32_t getExtensionVersion(std::string_view ext_name) const {
        auto iter = _supported_extensions.find(ext_name);
        return iter == _supported_extensions.end() ? 0 : iter->second;
    }
    inline bool isExtensionSupported(std::string_view ext_name) const {
        return getExtensionVersion(ext_name) != 0;
    }

    // keep zero_api alive until context is destroyed
    std::shared_ptr<ZeroApi> _zero_api;

    Logger _log;

    std::atomic<ze_context_handle_t> _context{nullptr};
    ze_driver_handle_t _driver_handle = nullptr;
    ze_device_handle_t _device_handle = nullptr;

    // Extensions supported by both plugin and driver, keyed by the canonical extension name (without version suffix).
    // The value is the negotiated version: the plugin target version, or an older version if the driver doesn't
    // support the target one. Extensions with a major version different from the plugin target are not stored.
    std::map<std::string, uint32_t, std::less<>> _supported_extensions;
    std::unique_ptr<ze_graph_dditable_ext_decorator> _graph_dditable_ext_decorator;
    std::unique_ptr<ze_command_queue_npu_dditable_ext_decorator> _command_queue_npu_dditable_ext_decorator;
    std::unique_ptr<ze_graph_profiling_dditable_ext_decorator> _graph_profiling_npu_dditable_ext_decorator;
    std::unique_ptr<ze_driver_npu_dditable_ext_decorator> _driver_npu_dditable_ext_decorator;
    std::unique_ptr<ze_context_npu_dditable_ext_decorator> _context_npu_dditable_ext_decorator;

    ze_api_version_t _ze_drv_api_version = {};
    ze_driver_properties_t _driver_properties = {};
    std::optional<ze_device_graph_properties_t> _compiler_properties = std::nullopt;

    bool _external_memory_standard_allocation_supported = false;
    bool _external_memory_fd_win32_supported = false;

    uint32_t _context_options = 0;
    uint32_t _command_queue_group_ordinal = 0;

    // Per-context global registry for ZeroMem tracking.
    // The pool object lives in the context holder, while all create/import/look-up operations
    // are performed through zero_mem helper APIs (and their manager), which also synchronize
    // updates and cleanup.
    ZeroMemPool _zero_mem_pool;

    std::mutex _mutex;
};

}  // namespace intel_npu
