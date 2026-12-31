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
#include "intel_npu/utils/zero/iext_tables.hpp"
#include "intel_npu/utils/zero/idevice.hpp"
#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/zero_types.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/properties.hpp"

namespace intel_npu {

/**
 * @brief An NPU device found on the level zero driver.
 * @details It is created from a handle reported by ZeroDriver, and it keeps the driver alive for as long as it exists.
 * It holds the device handle and what is known about the device: the properties, the queue group and the external
 * memory support.
 */
class ZeroDevice final : public IDevice {
public:
    ZeroDevice(const std::shared_ptr<IDriver>& driver, ze_device_handle_t deviceHandle);

    ZeroDevice(const ZeroDevice&) = delete;
    ZeroDevice& operator=(const ZeroDevice&) = delete;

    ~ZeroDevice() = default;

    void* getHandle() const override {
        return _device_handle;
    }
    std::shared_ptr<IDriver> getDriver() const override;
    inline uint32_t getCommandQueueGroupOrdinal() const override {
        return _command_queue_group_ordinal;
    }
    inline bool isExternalMemoryStandardAllocationSupported() const override {
        return _external_memory_standard_allocation_supported;
    }
    inline bool isExternalMemoryFdWin32Supported() const override {
        return _external_memory_fd_win32_supported;
    }

    std::string getName() const override;
    std::string getFullDeviceName() const override;
    ov::device::UUID getUuid() const override;
    ov::device::LUID getLUID() const override;
    uint32_t getSubDevId() const override;
    uint32_t getMaxNumSlices() const override;
    ov::device::PCIInfo getPciInfo() const override;
    std::map<ov::element::Type, float> getGops() const override;
    ov::device::Type getDeviceType() const override;
    DeviceProperties getDeviceProperties() const override;
    /**
     * @brief The driver-reported maximum size, in bytes, of a single memory allocation.
     */
    uint64_t getMaxMemAllocSize() const;
    bool validateCompatibilityDescriptor(const std::string& compatibilityDescriptor) const override;

    bool isLost() const override;

    CompilerProperties getCompilerProperties() const override;

private:
    std::shared_ptr<IDriver> _driver;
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

    mutable std::optional<CompilerProperties> _compiler_properties = std::nullopt;
    mutable std::mutex _mutex;

    Logger _log;
};

}  // namespace intel_npu
