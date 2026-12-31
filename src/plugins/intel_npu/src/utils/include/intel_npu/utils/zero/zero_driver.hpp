// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <ze_intel_npu_uuid.h>

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_ext_tables.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"

namespace intel_npu {

/**
 * @brief The versions the plugin asks the driver for: the level zero API and each extension.
 * @details The defaults are what the plugin uses in production. The driver reports what it supports, the driver
 * negotiates down to it. Tests can lower individual versions to exercise the negotiation with older drivers.
 * The versions the driver actually gives are not here: they are returned by the getters of ZeroDriver.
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
 * @brief The NPU level zero driver: finds it, negotiates the API and the extension versions with the plugin and holds
 * the extension tables.
 * @details It does not create any device or context, see ZeroContext for those.
 */
class ZeroDriver final : public IDriver {
public:
    explicit ZeroDriver(const ZeroTargetVersions& targets = {});

    ZeroDriver(const ZeroDriver&) = delete;
    ZeroDriver& operator=(const ZeroDriver&) = delete;

    ~ZeroDriver() = default;

    /**
     * @brief The handles of all the NPU devices of the driver.
     * @details The list is empty if the driver reports no device.
     */
    std::vector<ze_device_handle_t> getDeviceHandles() const;

    void* getHandle() const override {
        return _driver_handle;
    }
    uint32_t getApiVersion() const override {
        return static_cast<uint32_t>(_ze_drv_api_version);
    }
    /**
     * @brief The extension tables, shared with the components that call the extension functions.
     */
    std::shared_ptr<IExtTables> getExtTables() const override {
        return _ext_tables;
    }
    /**
     * @brief The context extension table. Only the context uses it, so it is not part of IExtTables, the creator of
     * the context takes it from here and gives it to the context.
     */
    std::shared_ptr<ze_context_npu_dditable_ext_curr_t> getContextExt() const {
        OPENVINO_ASSERT(_ext_tables->context != nullptr, "The context extension table is not available");
        return _ext_tables->context;
    }
    inline uint32_t getDriverVersion() const override {
        return _driver_properties.driverVersion;
    }
    inline uint32_t getMutableCommandListExtVersion() const override {
        return getExtensionVersion(ZE_MUTABLE_COMMAND_LIST_EXP_NAME);
    }
    inline bool isCommandQueueExtSupported() const override {
        return isExtensionSupported(ZE_COMMAND_QUEUE_NPU_EXT_NAME);
    }
    inline bool isLUIDExtSupported() const override {
        return isExtensionSupported(ZE_DEVICE_LUID_EXT_NAME);
    }
    inline bool isContextExtSupported() const override {
        return isExtensionSupported(ZE_CONTEXT_NPU_EXT_NAME);
    }
    inline bool isCommandQueueSetPrioritySupported() const override {
        return isExtensionSupported(ZE_COMMAND_QUEUE_SET_PRIORITY_EXT_NAME);
    }
    inline bool isCommandQueueQosSupported() const override {
#ifdef _WIN32
        // The UD44 driver implements the extension, but it does not report correctly whether the OS supports it.
        constexpr uint32_t UD44_DRIVER_VERSION = 1005600;
        if (getDriverVersion() == UD44_DRIVER_VERSION) {
            return false;
        }
#endif
        return isExtensionSupported(ZE_COMMAND_QUEUE_QOS_EXT_NAME);
    }
    inline bool isCommandQueueDeviceSyncSupported() const override {
        // The extension is registered only when its major version matches the target one
        return isExtensionSupported(ZE_COMMAND_QUEUE_NPU_EXT_NAME) &&
               getExtensionVersion(ZE_COMMAND_QUEUE_NPU_EXT_NAME) >= ZE_MAKE_VERSION(1, 1);
    }
    inline bool isExternalMemoryMappingSupported() const override {
        return isExtensionSupported(ZE_EXTERNAL_MEMORY_MAPPING_EXT_NAME);
    }

    // Returns the version negotiated between plugin and driver for <ext_name>, or 0 if the extension is not supported
    inline uint32_t getExtensionVersion(std::string_view ext_name) const {
        auto iter = _supported_extensions.find(ext_name);
        return iter == _supported_extensions.end() ? 0 : iter->second;
    }
    inline bool isExtensionSupported(std::string_view ext_name) const {
        return getExtensionVersion(ext_name) != 0;
    }

private:
    void initNpuDriver(const ze_api_version_t zeApiVersion);
    void getExtensionFunctionAddress(const std::string& name, const uint32_t version, void** function_address);

    // keep zero_api alive until the driver is not used anymore
    std::shared_ptr<ZeroApi> _zero_api;

    ze_driver_handle_t _driver_handle = nullptr;

    // Extensions supported by both plugin and driver, keyed by the canonical extension name (without version suffix).
    // The value is the negotiated version: the plugin target version, or an older version if the driver doesn't
    // support the target one. Extensions with a major version different from the plugin target are not stored.
    std::map<std::string, uint32_t, std::less<>> _supported_extensions;
    std::shared_ptr<ZeroExtTables> _ext_tables;

    ze_api_version_t _ze_drv_api_version = {};
    ze_driver_properties_t _driver_properties = {};

    Logger _log;
};

}  // namespace intel_npu
