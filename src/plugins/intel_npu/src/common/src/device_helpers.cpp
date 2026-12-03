// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/common/device_helpers.hpp"

#include <charconv>
#include <iterator>
#include <system_error>

#include "openvino/core/except.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

// The keys use the plugin's own terms: "tiles" is the maximum number of tiles of the device (NPU_MAX_TILES, the
// number of slices in Level Zero), not NPU_TILES, and "stepping" is its revision (NPU_STEPPING, the sub-device ID)
constexpr std::string_view DEVICE_ID_KEY = "device=0x";
constexpr std::string_view TILES_KEY = ",tiles=";
constexpr std::string_view STEPPING_KEY = ",stepping=";

// std::to_chars and std::from_chars do not depend on the locale, unlike streams
void appendNumber(std::string& text, const uint32_t value, const int base) {
    char digits[16];
    const auto result = std::to_chars(std::begin(digits), std::end(digits), value, base);
    text.append(digits, result.ptr);
}

bool consumePrefix(std::string_view& text, const std::string_view prefix) {
    if (text.substr(0, prefix.size()) != prefix) {
        return false;
    }
    text.remove_prefix(prefix.size());
    return true;
}

bool consumeNumber(std::string_view& text, const int base, uint32_t& value) {
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (result.ec != std::errc()) {
        return false;
    }
    text.remove_prefix(static_cast<size_t>(result.ptr - text.data()));
    return true;
}

// What a device reports: a PCI device ID, which takes 16 bits and is not 0, and at least one tile. A descriptor is
// accepted back only with such values, so a device is described only with them as well.
bool isDescribableDevice(const intel_npu::IDevice::DeviceProperties& deviceProperties) {
    return deviceProperties.deviceId != 0 && deviceProperties.deviceId <= 0xFFFF && deviceProperties.numSlices != 0;
}

}  // namespace

namespace intel_npu {

bool utils::isNPUDevice(const uint32_t deviceId) {
    // bits 26-24 define interface type
    // 000 - IPC
    // 001 - PCIe
    // 010 - USB
    // 011 - ethernet
    constexpr uint32_t INTERFACE_TYPE_SELECTOR = 0x7000000;
    uint32_t interfaceType = (deviceId & INTERFACE_TYPE_SELECTOR);
    return (interfaceType == 0);
}

uint32_t utils::getSliceIdBySwDeviceId(const uint32_t swDevId) {
    // bits 3-1 define slice ID
    // right shift to omit bit 0, thus slice id is stored in bits 2-0
    // apply b111 mask to discard anything but slice ID
    uint32_t sliceId = (swDevId >> 1) & 0x7;
    return sliceId;
}

std::string utils::getPlatformByDeviceName(const std::string_view deviceName) {
    const auto platformPos = deviceName.rfind('.');
    const std::string_view platformName =
        (platformPos == std::string::npos) ? deviceName : deviceName.substr(0, platformPos);

    return std::string(platformName);
}

std::optional<IDevice::DeviceProperties> utils::getOnlineDeviceProperties(const std::shared_ptr<IEngineDevice>& device,
                                                                          const std::string_view platform) {
    if (device == nullptr) {
        return std::nullopt;
    }

    // A platform other than the one of the device means offline compilation for that platform
    if (platform != ov::intel_npu::Platform::AUTO_DETECT &&
        device->getName() != ov::intel_npu::Platform::standardize(platform)) {
        return std::nullopt;
    }

    return device->getDeviceProperties();
}

std::string utils::getOfflinePlatform(const std::string_view platform, const std::string_view deviceId) {
    // Platform parameter has a higher priority than deviceID
    if (platform != ov::intel_npu::Platform::AUTO_DETECT) {
        return ov::intel_npu::Platform::standardize(platform);
    }

    // Get compilation platform from deviceID
    if (!deviceId.empty()) {
        return ov::intel_npu::Platform::standardize(utils::getPlatformByDeviceName(deviceId));
    }

    return std::string();
}

std::string utils::serializeDeviceDescriptor(const IDevice::DeviceProperties& deviceProperties) {
    std::string descriptor(DEVICE_ID_KEY);
    appendNumber(descriptor, deviceProperties.deviceId, 16);
    descriptor.append(TILES_KEY);
    appendNumber(descriptor, deviceProperties.numSlices, 10);
    descriptor.append(STEPPING_KEY);
    appendNumber(descriptor, deviceProperties.subdeviceId, 10);
    return descriptor;
}

IDevice::DeviceProperties utils::parseDeviceDescriptor(const std::string_view descriptor) {
    IDevice::DeviceProperties deviceProperties{};
    std::string_view text = descriptor;
    const bool parsed = consumePrefix(text, DEVICE_ID_KEY) && consumeNumber(text, 16, deviceProperties.deviceId) &&
                        consumePrefix(text, TILES_KEY) && consumeNumber(text, 10, deviceProperties.numSlices) &&
                        consumePrefix(text, STEPPING_KEY) && consumeNumber(text, 10, deviceProperties.subdeviceId) &&
                        text.empty();

    // Only the exact text the plugin writes is accepted: this also rejects upper-case hex digits and leading zeros
    if (!parsed || serializeDeviceDescriptor(deviceProperties) != descriptor) {
        OPENVINO_THROW("Unrecognized device descriptor '",
                       descriptor,
                       "' in ",
                       ov::compilation_device_descriptor.name(),
                       ". Pass the value read from ",
                       ov::current_device_descriptor.name(),
                       " unchanged.");
    }
    if (!isDescribableDevice(deviceProperties)) {
        OPENVINO_THROW("The device descriptor '",
                       descriptor,
                       "' does not name a device: it needs a 16-bit device ID other than 0, and at least one tile.");
    }
    return deviceProperties;
}

std::shared_ptr<IEngineDevice> utils::getDeviceById(const ov::SoPtr<IEngineBackend>& engineBackend,
                                                    const std::string& deviceId) {
    if (engineBackend == nullptr) {
        return nullptr;
    }

    try {
        return engineBackend->getDevice(deviceId);
    } catch (...) {
        Logger("getDeviceById", Logger::global().level())
            .warning("The specified device (\"%s\") was not found.", deviceId.c_str());
    }
    return nullptr;
}

std::string utils::getFullDeviceName(const ov::SoPtr<IEngineBackend>& engineBackend,
                                     const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device) {
        return device->getFullDeviceName();
    }

    OPENVINO_THROW("No device with name '", specifiedDeviceName, "' is available");
}

std::string utils::getDeviceArchitecture(const ov::SoPtr<IEngineBackend>& engineBackend,
                                         const std::string& specifiedDeviceName) {
    // Empty name falls back to the first available device inside the backend
    auto device = getDeviceById(engineBackend, specifiedDeviceName);
    if (device) {
        return device->getName();
    }

    return std::string();
}

IDevice::Uuid utils::getDeviceUuid(const ov::SoPtr<IEngineBackend>& engineBackend,
                                   const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    const auto& deviceToUse = getDeviceById(engineBackend, devName);
    if (deviceToUse) {
        return deviceToUse->getUuid();
    }

    return IDevice::Uuid{};
}

ov::device::LUID utils::getDeviceLUID(const ov::SoPtr<IEngineBackend>& engineBackend,
                                      const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device) {
        return device->getLUID();
    }

    return ov::device::LUID{{
        0,
    }};
}

uint32_t utils::getSteppingNumber(const ov::SoPtr<IEngineBackend>& engineBackend,
                                  const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device) {
        return device->getSubDevId();
    }

    OPENVINO_THROW("No device with name '", specifiedDeviceName, "' is available");
}

uint32_t utils::getMaxTiles(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device) {
        return device->getMaxNumSlices();
    }

    OPENVINO_THROW("No device with name '", specifiedDeviceName, "' is available");
}

std::string utils::getDeviceDescriptor(const ov::SoPtr<IEngineBackend>& engineBackend,
                                       const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device) {
        const auto deviceProperties = device->getDeviceProperties();
        // A descriptor that parseDeviceDescriptor() would reject could not be passed back
        if (!isDescribableDevice(deviceProperties)) {
            OPENVINO_THROW("The device '",
                           devName,
                           "' reports properties a device descriptor cannot hold: device ID 0x",
                           std::hex,
                           deviceProperties.deviceId,
                           std::dec,
                           ", ",
                           deviceProperties.numSlices,
                           " tiles.");
        }
        return serializeDeviceDescriptor(deviceProperties);
    }

    OPENVINO_THROW("No device with name '", specifiedDeviceName, "' is available");
}

uint64_t utils::getDeviceAllocMemSize(const ov::SoPtr<IEngineBackend>& engineBackend,
                                      const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device) {
        return device->getAllocMemSize();
    }

    OPENVINO_THROW("No device with name '", specifiedDeviceName, "' is available");
}

uint64_t utils::getDeviceTotalMemSize(const ov::SoPtr<IEngineBackend>& engineBackend,
                                      const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device) {
        return device->getTotalMemSize();
    }

    OPENVINO_THROW("No device with name '", specifiedDeviceName, "' is available");
}

std::string utils::getDeviceName(const ov::SoPtr<IEngineBackend>& engineBackend,
                                 const std::string& specifiedDeviceName) {
    // In case of single device and empty input from user we should use the first element from the device list
    if (specifiedDeviceName.empty()) {
        std::vector<std::string> devNames;
        if (engineBackend == nullptr || (devNames = engineBackend->getDeviceNames()).empty()) {
            OPENVINO_THROW("No available devices");
        }
        if (devNames.size() >= 1) {
            return devNames[0];
        } else {
            OPENVINO_THROW("The device name was not specified. Please specify device name by providing DEVICE_ID");
        }
    }

    return specifiedDeviceName;
}

ov::device::PCIInfo utils::getPciInfo(const ov::SoPtr<IEngineBackend>& engineBackend,
                                      const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device != nullptr) {
        return device->getPciInfo();
    }

    OPENVINO_THROW("No device with name '", specifiedDeviceName, "' is available");
}

std::map<ov::element::Type, float> utils::getGops(const ov::SoPtr<IEngineBackend>& engineBackend,
                                                  const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device != nullptr) {
        return device->getGops();
    }

    OPENVINO_THROW("No device with name '", specifiedDeviceName, "' is available");
}

ov::device::Type utils::getDeviceType(const ov::SoPtr<IEngineBackend>& engineBackend,
                                      const std::string& specifiedDeviceName) {
    const auto devName = getDeviceName(engineBackend, specifiedDeviceName);
    auto device = getDeviceById(engineBackend, devName);
    if (device != nullptr) {
        return device->getDeviceType();
    }

    OPENVINO_THROW("No device with name '", specifiedDeviceName, "' is available");
}

uint32_t utils::getOptimalNumberOfInferRequestsInParallel(std::string_view platform,
                                                          const ov::hint::PerformanceMode performanceMode) {
    if (performanceMode != ov::hint::PerformanceMode::THROUGHPUT) {
        return 1;
    }

    return (platform == ov::intel_npu::Platform::NPU3720) ? 4 : 8;
}

}  // namespace intel_npu
