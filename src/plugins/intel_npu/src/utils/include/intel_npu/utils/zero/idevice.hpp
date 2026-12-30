// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>

#include "intel_npu/utils/zero/idriver.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/properties.hpp"

namespace intel_npu {

/**
 * @brief An NPU device, described without any level zero type.
 * @details The handle is the native level zero handle behind a plain pointer.
 */
class IDevice : public std::enable_shared_from_this<IDevice> {
public:
    using Uuid = ov::device::UUID;
    struct DeviceProperties {
        uint32_t deviceId;
        uint32_t subdeviceId;
        uint32_t numSlices;
    };
    struct CompilerProperties {
        uint32_t versionMajor;
        uint32_t versionMinor;
        uint32_t maxOpsetVersionSupported;
    };

    virtual void* getHandle() const = 0;

    /**
     * @brief The driver this device belongs to, it stays alive as long as the device is used.
     */
    virtual std::shared_ptr<IDriver> getDriver() const = 0;

    virtual std::string getName() const = 0;
    virtual std::string getFullDeviceName() const = 0;
    virtual DeviceProperties getDeviceProperties() const = 0;
    virtual bool validateCompatibilityDescriptor(const std::string& compatibilityDescriptor) const = 0;

    virtual Uuid getUuid() const = 0;
    virtual ov::device::LUID getLUID() const = 0;
    virtual uint32_t getSubDevId() const = 0;
    virtual uint32_t getMaxNumSlices() const = 0;
    virtual ov::device::PCIInfo getPciInfo() const = 0;
    virtual ov::device::Type getDeviceType() const = 0;
    virtual std::map<ov::element::Type, float> getGops() const = 0;

    /**
     * @brief What the compiler of the driver reports for this device.
     */
    virtual CompilerProperties getCompilerProperties() const = 0;

    virtual uint32_t getCommandQueueGroupOrdinal() const = 0;
    virtual bool isExternalMemoryStandardAllocationSupported() const = 0;
    virtual bool isExternalMemoryFdWin32Supported() const = 0;

    /**
     * @brief Tells if the driver reports the device as lost.
     */
    virtual bool isLost() const = 0;

protected:
    virtual ~IDevice() = default;
};

}  // namespace intel_npu
