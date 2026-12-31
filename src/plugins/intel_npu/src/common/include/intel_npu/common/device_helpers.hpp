// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <map>
#include <optional>

#include "intel_npu/common/npu.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"

namespace intel_npu {

namespace utils {
bool isNPUDevice(const uint32_t deviceId);
uint32_t getSliceIdBySwDeviceId(const uint32_t swDevId);
std::string getPlatformByDeviceName(const std::string_view deviceName);

/**
 * @brief Returns the properties of the device to compile for, or nullopt for offline compilation.
 *
 * The compilation is online when a device is present and NPU_PLATFORM is either AUTO_DETECT or the platform of that
 * device. Any other NPU_PLATFORM means offline compilation for that platform.
 *
 * @param device The device selected by the DEVICE_ID. Null if none is available.
 * @param platform The NPU_PLATFORM value.
 */
std::optional<IDevice::DeviceProperties> getOnlineDeviceProperties(const std::shared_ptr<IEngineDevice>& device,
                                                                   const std::string_view platform);

/**
 * @brief Returns the standardized platform to compile for offline, or an empty string if none is known.
 *
 * NPU_PLATFORM has priority. When it is AUTO_DETECT, the platform is taken from the DEVICE_ID, which can name a
 * platform when no device is present.
 *
 * @param platform The NPU_PLATFORM value.
 * @param deviceId The DEVICE_ID value.
 */
std::string getOfflinePlatform(const std::string_view platform, const std::string_view deviceId);

/**
 * @brief Writes the device descriptor of a device: the text form of its properties, as exposed by
 * ov::current_device_descriptor.
 * @details The form is "device=0x<hex>,tiles=<decimal>,stepping=<decimal>": the PCI device ID, the maximum number of
 * tiles (the number of slices) and the stepping (the sub-device ID). Hex digits are lower-case, and no number has
 * leading zeros. It does not depend on the locale. A descriptor is valid only for the plugin build that wrote it, so
 * the form can change between builds.
 */
std::string serializeDeviceDescriptor(const IDevice::DeviceProperties& deviceProperties);

/**
 * @brief Reads a device descriptor written by serializeDeviceDescriptor().
 * @throws ov::Exception if the text is not exactly in the form serializeDeviceDescriptor() writes, or if it has
 * values no device reports: a device ID of 0 or wider than 16 bits, or no tiles.
 */
IDevice::DeviceProperties parseDeviceDescriptor(const std::string_view descriptor);

/**
 * @brief Gets the device by its ID.
 */
std::shared_ptr<IEngineDevice> getDeviceById(const ov::SoPtr<IEngineBackend>& engineBackend,
                                             const std::string& deviceId);
std::string getFullDeviceName(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
std::string getDeviceArchitecture(const ov::SoPtr<IEngineBackend>& engineBackend,
                                  const std::string& specifiedDeviceName);
IDevice::Uuid getDeviceUuid(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
ov::device::LUID getDeviceLUID(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
uint32_t getSteppingNumber(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);
uint32_t getMaxTiles(const ov::SoPtr<IEngineBackend>& engineBackend, const std::string& specifiedDeviceName);

/**
 * @brief Gets the device descriptor of the specified device, see serializeDeviceDescriptor().
 * @throws ov::Exception if no device with the given name is available, or if the device reports values that
 * parseDeviceDescriptor() rejects, as the descriptor could not be passed back.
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
