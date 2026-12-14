// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <map>

#include "intel_npu/common/npu.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"

namespace intel_npu {

namespace utils {
bool isNPUDevice(const uint32_t deviceId);
uint32_t getSliceIdBySwDeviceId(const uint32_t swDevId);
std::string getPlatformByDeviceName(const std::string_view deviceName);

/**
 * @brief Gets the platform of an NPU from its PCI device ID, without the device being present.
 * @return The platform name, or ov::intel_npu::Platform::AUTO_DETECT for a device ID the plugin does not know.
 * @throws ov::Exception for the device ID of a legacy NPU, which is not supported.
 */
std::string getPlatformByDeviceId(const uint32_t deviceId);

std::string getCompilationPlatform(const ov::SoPtr<IEngineBackend>& engineBackend,
                                   const std::string_view platform,
                                   const std::string_view deviceId);

/**
 * @brief Gets the compilation platform for a device given by its properties, e.g. parsed from a device descriptor.
 * @return The platform an online compilation on that device would use: AUTO_DETECT for a device ID the plugin does
 * not know.
 * @throws ov::Exception for the device ID of a legacy NPU, which is not supported.
 */
std::string getCompilationPlatform(const IDevice::DeviceProperties& deviceProperties);

/**
 * @brief Writes the device descriptor of a device: the text form of its properties, as exposed by
 * ov::current_device_descriptor.
 * @details The form is "npu.v1:deviceId=0x<hex>,subdeviceId=<decimal>,numSlices=<decimal>", with lower-case hex
 * digits and no leading zeros. It does not depend on the locale.
 */
std::string serializeDeviceDescriptor(const IDevice::DeviceProperties& deviceProperties);

/**
 * @brief Reads a device descriptor written by serializeDeviceDescriptor().
 * @throws ov::Exception if the text is not exactly in the form serializeDeviceDescriptor() writes, or if it has a
 * device ID of 0, which does not name a device.
 */
IDevice::DeviceProperties parseDeviceDescriptor(const std::string_view descriptor);

/**
 * @brief Gets the device by its ID.
 */
std::shared_ptr<IDevice> getDeviceById(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& deviceId);
std::string getFullDeviceName(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
std::string getDeviceArchitecture(const ov::SoPtr<IEngineBackend>& engineBackend,
                                  const std::string& specifiedDeviceName);
IDevice::Uuid getDeviceUuid(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
ov::device::LUID getDeviceLUID(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
uint32_t getSteppingNumber(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
uint32_t getMaxTiles(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);

/**
 * @brief Gets the device descriptor of the specified device, see serializeDeviceDescriptor().
 * @throws ov::Exception if no device with the given name is available.
 */
std::string getDeviceDescriptor(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
uint64_t getDeviceAllocMemSize(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
uint64_t getDeviceTotalMemSize(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
std::string getDeviceName(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
ov::device::PCIInfo getPciInfo(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
std::map<ov::element::Type, float> getGops(const ov::SoPtr<IEngineBackend>& engineBackend,
                                           const std::string& specifiedDeviceName);
ov::device::Type getDeviceType(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);

/**
 * @brief Gets the optimal number of infer requests in parallel for the given platform and performance mode.
 * @param platform The platform for which to get the optimal number of infer requests.
 * @param performanceMode The performance mode for which to get the optimal number of infer requests.
 * @return The optimal number of infer requests in parallel.
 * @note This is the value provided by the plugin, application should query and consider it, but may supply its own
 * preference for number of parallel requests via dedicated configuration
 */
uint32_t getOptimalNumberOfInferRequestsInParallel(std::string_view platform,
                                                   const ov::hint::PerformanceMode performanceMode);

}  // namespace utils

}  // namespace intel_npu
