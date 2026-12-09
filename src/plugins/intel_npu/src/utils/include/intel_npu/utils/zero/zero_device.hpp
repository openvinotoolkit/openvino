// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "intel_npu/utils/logger/logger.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/properties.hpp"

namespace intel_npu {

class ZeroDriver;

/**
 * @brief An NPU device found on the level zero driver.
 * @details It is created from a handle reported by ZeroDriver, and it keeps the driver alive for as long as it exists.
 * It holds the device handle and what is known about the device: the properties, the queue group and the external
 * memory support.
 */
class ZeroDevice final {
public:
    struct Properties {
        uint32_t deviceId;
        uint32_t subdeviceId;
        uint32_t numSlices;
    };

    ZeroDevice(const std::shared_ptr<ZeroDriver>& driver, ze_device_handle_t deviceHandle);

    ZeroDevice(const ZeroDevice&) = delete;
    ZeroDevice& operator=(const ZeroDevice&) = delete;

    ~ZeroDevice() = default;

    inline ze_device_handle_t getHandle() const {
        return _device_handle;
    }
    inline uint32_t getCommandQueueGroupOrdinal() const {
        return _command_queue_group_ordinal;
    }
    inline bool isExternalMemoryStandardAllocationSupported() const {
        return _external_memory_standard_allocation_supported;
    }
    inline bool isExternalMemoryFdWin32Supported() const {
        return _external_memory_fd_win32_supported;
    }

    std::string getName() const;
    std::string getFullDeviceName() const;
    ov::device::UUID getUuid() const;
    ov::device::LUID getLUID() const;
    uint32_t getSubDevId() const;
    uint32_t getMaxNumSlices() const;
    ov::device::PCIInfo getPciInfo() const;
    std::map<ov::element::Type, float> getGops() const;
    ov::device::Type getDeviceType() const;
    Properties getProperties() const;

    bool validateCompatibilityDescriptor(const std::string& compatibilityDescriptor) const;

    /**
     * @brief Tells if the driver reports the device as lost.
     */
    bool isLost() const;

    ze_device_graph_properties_t getCompilerProperties();
    uint32_t getCompilerVersion();

    void updateInfo(const ov::AnyMap& properties);

private:
    void initCompilerPropertiesLocked();

    std::shared_ptr<ZeroDriver> _driver;
    ze_device_handle_t _device_handle = nullptr;

    ze_device_properties_t _device_properties = {};
    ze_pci_ext_properties_t _pci_properties = {};
    ze_device_luid_ext_properties_t _device_luid = {};
    std::map<ov::element::Type, float> _device_gops = {{ov::element::f32, 0.f},
                                                       {ov::element::f16, 0.f},
                                                       {ov::element::bf16, 0.f},
                                                       {ov::element::u8, 0.f},
                                                       {ov::element::i8, 0.f}};

    bool _external_memory_standard_allocation_supported = false;
    bool _external_memory_fd_win32_supported = false;
    uint32_t _command_queue_group_ordinal = 0;

    std::optional<ze_device_graph_properties_t> _compiler_properties = std::nullopt;
    std::mutex _mutex;

    Logger _log;
};

}  // namespace intel_npu
