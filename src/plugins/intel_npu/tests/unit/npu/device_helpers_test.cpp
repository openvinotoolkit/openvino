// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/common/device_helpers.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "intel_npu/npu_private_properties.hpp"
#include "npu/utils/fake_backend_utils.hpp"

namespace {

using ov::test::npu::FakeEngineBackend;

ov::SoPtr<::intel_npu::IEngineBackend> makeBackend(std::vector<std::string> deviceNames) {
    return ov::SoPtr<::intel_npu::IEngineBackend>(std::make_shared<FakeEngineBackend>(std::move(deviceNames)));
}

const std::string NPU4000{ov::intel_npu::Platform::NPU4000};
const std::string NPU5010{ov::intel_npu::Platform::NPU5010};

using ::intel_npu::utils::getDeviceArchitecture;

TEST(DeviceHelpersGetDeviceArchitectureTests, ReturnsEmptyWithoutBackend) {
    EXPECT_EQ(getDeviceArchitecture({nullptr}, ""), "");
    EXPECT_EQ(getDeviceArchitecture({nullptr}, NPU4000), "");
}

TEST(DeviceHelpersGetDeviceArchitectureTests, ReturnsEmptyWhenBackendHasNoDevices) {
    const auto backend = makeBackend({});

    EXPECT_NO_THROW(EXPECT_EQ(getDeviceArchitecture(backend, ""), ""));
    EXPECT_NO_THROW(EXPECT_EQ(getDeviceArchitecture(backend, NPU4000), ""));
}

TEST(DeviceHelpersGetDeviceArchitectureTests, EmptyDeviceIdUsesFirstDevice) {
    const auto backend = makeBackend({NPU4000, NPU5010});

    EXPECT_EQ(getDeviceArchitecture(backend, ""), NPU4000);
}

TEST(DeviceHelpersGetDeviceArchitectureTests, DeviceIdAsNameReturnsMatchingDevice) {
    const auto backend = makeBackend({NPU4000, NPU5010});

    EXPECT_EQ(getDeviceArchitecture(backend, NPU5010), NPU5010);
}

TEST(DeviceHelpersGetDeviceArchitectureTests, DeviceIdAsIndexReturnsDeviceNameNotIndex) {
    const auto backend = makeBackend({NPU4000, NPU5010});

    EXPECT_EQ(getDeviceArchitecture(backend, "0"), NPU4000);
    EXPECT_EQ(getDeviceArchitecture(backend, "1"), NPU5010);
}

TEST(DeviceHelpersGetDeviceArchitectureTests, ReturnsEmptyForUnknownDevice) {
    const auto backend = makeBackend({NPU4000});

    EXPECT_NO_THROW(EXPECT_EQ(getDeviceArchitecture(backend, "UNKNOWN"), ""));
    EXPECT_NO_THROW(EXPECT_EQ(getDeviceArchitecture(backend, "7"), ""));
}

using ::intel_npu::utils::getOfflinePlatform;
using ::intel_npu::utils::getOnlineDeviceProperties;
using ov::test::npu::FakeDevice;

constexpr uint32_t kNpu4000DeviceId = 0x643E;
const std::string AUTO_DETECT{ov::intel_npu::Platform::AUTO_DETECT};

std::shared_ptr<FakeDevice> makeDevice(const std::string& name) {
    return std::make_shared<FakeDevice>(name, true, kNpu4000DeviceId);
}

TEST(DeviceHelpersGetOnlineDevicePropertiesTests, AutoDetectWithDeviceIsOnline) {
    const auto deviceProperties = getOnlineDeviceProperties(makeDevice(NPU4000), AUTO_DETECT);

    ASSERT_TRUE(deviceProperties.has_value());
    EXPECT_EQ(deviceProperties->deviceId, kNpu4000DeviceId);
}

TEST(DeviceHelpersGetOnlineDevicePropertiesTests, PlatformOfTheDeviceIsOnline) {
    for (const auto& platform : {NPU4000, "NPU" + NPU4000}) {
        const auto deviceProperties = getOnlineDeviceProperties(makeDevice(NPU4000), platform);

        ASSERT_TRUE(deviceProperties.has_value()) << platform;
        EXPECT_EQ(deviceProperties->deviceId, kNpu4000DeviceId);
    }
}

TEST(DeviceHelpersGetOnlineDevicePropertiesTests, PlatformOtherThanTheDeviceIsOffline) {
    EXPECT_FALSE(getOnlineDeviceProperties(makeDevice(NPU4000), NPU5010).has_value());
}

// Devices with unpublished names are named AUTO_DETECT; they still compile online, for the driver compiler.
TEST(DeviceHelpersGetOnlineDevicePropertiesTests, AutoDetectWithUnknownDeviceIsOnline) {
    const auto deviceProperties = getOnlineDeviceProperties(makeDevice(AUTO_DETECT), AUTO_DETECT);

    ASSERT_TRUE(deviceProperties.has_value());
    EXPECT_EQ(deviceProperties->deviceId, kNpu4000DeviceId);
}

TEST(DeviceHelpersGetOnlineDevicePropertiesTests, PlatformWithUnknownDeviceIsOffline) {
    EXPECT_FALSE(getOnlineDeviceProperties(makeDevice(AUTO_DETECT), NPU4000).has_value());
}

TEST(DeviceHelpersGetOnlineDevicePropertiesTests, NoDeviceIsOffline) {
    EXPECT_FALSE(getOnlineDeviceProperties(nullptr, AUTO_DETECT).has_value());
    EXPECT_FALSE(getOnlineDeviceProperties(nullptr, NPU4000).has_value());
}

TEST(DeviceHelpersGetOfflinePlatformTests, PlatformIsStandardized) {
    EXPECT_EQ(getOfflinePlatform("NPU" + NPU5010, ""), NPU5010);
    EXPECT_EQ(getOfflinePlatform(NPU5010, ""), NPU5010);
}

TEST(DeviceHelpersGetOfflinePlatformTests, PlatformHasPriorityOverDeviceId) {
    EXPECT_EQ(getOfflinePlatform(NPU5010, NPU4000 + ".0"), NPU5010);
}

TEST(DeviceHelpersGetOfflinePlatformTests, AutoDetectTakesThePlatformFromTheDeviceId) {
    EXPECT_EQ(getOfflinePlatform(AUTO_DETECT, NPU5010 + ".0"), NPU5010);
    EXPECT_EQ(getOfflinePlatform(AUTO_DETECT, "NPU" + NPU5010), NPU5010);
}

TEST(DeviceHelpersGetOfflinePlatformTests, AutoDetectWithoutDeviceIdIsEmpty) {
    EXPECT_EQ(getOfflinePlatform(AUTO_DETECT, ""), "");
}

}  // namespace
