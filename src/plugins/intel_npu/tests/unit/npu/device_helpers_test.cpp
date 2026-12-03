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

#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "npu/utils/fake_backend_utils.hpp"
#include "openvino/core/except.hpp"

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

// Devices with unpublished names are named AUTO_DETECT; they still compile online.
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

using ::intel_npu::IDevice;
using ::intel_npu::utils::getDeviceDescriptor;
using ::intel_npu::utils::parseDeviceDescriptor;
using ::intel_npu::utils::serializeDeviceDescriptor;

bool sameDeviceProperties(const IDevice::DeviceProperties& lhs, const IDevice::DeviceProperties& rhs) {
    return lhs.deviceId == rhs.deviceId && lhs.subdeviceId == rhs.subdeviceId && lhs.numSlices == rhs.numSlices;
}

TEST(DeviceHelpersDeviceDescriptorTests, SerializeWritesCanonicalText) {
    EXPECT_EQ(serializeDeviceDescriptor({0x643E, 4, 6}), "npu.v1:deviceId=0x643e,subdeviceId=4,numSlices=6");
    EXPECT_EQ(serializeDeviceDescriptor({0x1, 0, 1}), "npu.v1:deviceId=0x1,subdeviceId=0,numSlices=1");
}

TEST(DeviceHelpersDeviceDescriptorTests, ParseRoundTrips) {
    const std::vector<IDevice::DeviceProperties> values = {
        {0x643E, 4, 6},
        {0xB03E, 0, 3},
        {0x1, 0, 1},
        {0xFFFF, 0xFFFFFFFF, 0xFFFFFFFF},
    };
    for (const auto& value : values) {
        const auto descriptor = serializeDeviceDescriptor(value);
        SCOPED_TRACE(descriptor);
        IDevice::DeviceProperties parsed{};
        OV_ASSERT_NO_THROW(parsed = parseDeviceDescriptor(descriptor));
        EXPECT_TRUE(sameDeviceProperties(parsed, value));
    }
}

TEST(DeviceHelpersDeviceDescriptorTests, ParseRejectsAnyOtherText) {
    const std::vector<std::string> malformed = {
        "",
        "npu.v1:",
        "npu.v2:deviceId=0x643e,subdeviceId=4,numSlices=6",
        "NPU.v1:deviceId=0x643e,subdeviceId=4,numSlices=6",
        "deviceId=0x643e,subdeviceId=4,numSlices=6",
        "npu.v1:deviceId=0x643E,subdeviceId=4,numSlices=6",
        "npu.v1:deviceId=0x0643e,subdeviceId=4,numSlices=6",
        "npu.v1:deviceId=643e,subdeviceId=4,numSlices=6",
        "npu.v1:deviceId=0x,subdeviceId=4,numSlices=6",
        "npu.v1:deviceId=0x643e,subdeviceId=04,numSlices=6",
        "npu.v1:deviceId=0x643e,subdeviceId=+4,numSlices=6",
        "npu.v1:deviceId=0x643e,subdeviceId=-4,numSlices=6",
        "npu.v1:deviceId=0x643e,subdeviceId=,numSlices=6",
        "npu.v1:deviceId=0x643e,subdeviceId=4",
        "npu.v1:deviceId=0x643e,numSlices=6,subdeviceId=4",
        "npu.v1:deviceId=0x643e,subdeviceId=4,numSlices=6,",
        "npu.v1:deviceId=0x643e,subdeviceId=4,numSlices=6,numSlices=6",
        "npu.v1:deviceId=0x643e,subdeviceId=4,numSlices=4294967296",
        "npu.v1:deviceId=0x1643e0000,subdeviceId=4,numSlices=6",
        " npu.v1:deviceId=0x643e,subdeviceId=4,numSlices=6",
        "npu.v1:deviceId=0x643e,subdeviceId=4,numSlices=6 ",
        "npu.v1:deviceId=0x643e, subdeviceId=4,numSlices=6",
    };
    for (const auto& descriptor : malformed) {
        SCOPED_TRACE(descriptor);
        OV_EXPECT_THROW_HAS_SUBSTRING(parseDeviceDescriptor(descriptor),
                                      ov::Exception,
                                      "Unrecognized device descriptor");
    }
}

TEST(DeviceHelpersDeviceDescriptorTests, ParseRejectsEmbeddedNul) {
    const std::string canonical = "npu.v1:deviceId=0x643e,subdeviceId=4,numSlices=6";
    OV_EXPECT_THROW_HAS_SUBSTRING(parseDeviceDescriptor(canonical + std::string(1, '\0')),
                                  ov::Exception,
                                  "Unrecognized device descriptor");
    std::string withInnerNul = canonical;
    withInnerNul[canonical.find(',')] = '\0';
    OV_EXPECT_THROW_HAS_SUBSTRING(parseDeviceDescriptor(withInnerNul), ov::Exception, "Unrecognized device descriptor");
}

TEST(DeviceHelpersDeviceDescriptorTests, ParseRejectsValuesNoDeviceReports) {
    const std::vector<std::string> noDevice = {
        "npu.v1:deviceId=0x0,subdeviceId=4,numSlices=6",
        "npu.v1:deviceId=0x10000,subdeviceId=4,numSlices=6",
        "npu.v1:deviceId=0x643e,subdeviceId=4,numSlices=0",
    };
    for (const auto& descriptor : noDevice) {
        SCOPED_TRACE(descriptor);
        OV_EXPECT_THROW_HAS_SUBSTRING(parseDeviceDescriptor(descriptor), ov::Exception, "does not name a device");
    }
}

TEST(DeviceHelpersDeviceDescriptorTests, GetDeviceDescriptorDescribesTheSelectedDevice) {
    constexpr uint32_t kNpu5010DeviceId = 0xB03E;
    const ov::SoPtr<::intel_npu::IEngineBackend> backend(std::make_shared<FakeEngineBackend>(
        std::vector<std::shared_ptr<FakeDevice>>{std::make_shared<FakeDevice>(NPU4000, true, kNpu4000DeviceId),
                                                 std::make_shared<FakeDevice>(NPU5010, true, kNpu5010DeviceId)}));
    const auto descriptorOf = [](uint32_t deviceId) {
        return serializeDeviceDescriptor({deviceId, FakeDevice::kSubDevId, FakeDevice::kMaxNumSlices});
    };

    // Without a device ID, the first device is described
    EXPECT_EQ(getDeviceDescriptor(backend, ""), descriptorOf(kNpu4000DeviceId));
    EXPECT_EQ(getDeviceDescriptor(backend, "1"), descriptorOf(kNpu5010DeviceId));
    EXPECT_EQ(getDeviceDescriptor(backend, NPU5010), descriptorOf(kNpu5010DeviceId));
}

TEST(DeviceHelpersDeviceDescriptorTests, GetDeviceDescriptorWithoutDeviceThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(getDeviceDescriptor({nullptr}, ""), ov::Exception, "No available devices");
    OV_EXPECT_THROW_HAS_SUBSTRING(getDeviceDescriptor(makeBackend({}), ""), ov::Exception, "No available devices");
    OV_EXPECT_THROW_HAS_SUBSTRING(getDeviceDescriptor(makeBackend({NPU4000}), "7"), ov::Exception, "is available");
}

TEST(DeviceHelpersDeviceDescriptorTests, GetDeviceDescriptorOfADeviceWithValuesParsingRejectsThrows) {
    // A descriptor with these device IDs could not be passed back, so none is written
    for (const uint32_t deviceId : {0x0u, 0x10000u}) {
        SCOPED_TRACE(deviceId);
        const ov::SoPtr<::intel_npu::IEngineBackend> backend(std::make_shared<FakeEngineBackend>(
            std::vector<std::shared_ptr<FakeDevice>>{std::make_shared<FakeDevice>(NPU4000, true, deviceId)}));
        OV_EXPECT_THROW_HAS_SUBSTRING(getDeviceDescriptor(backend, ""),
                                      ov::Exception,
                                      "reports properties a device descriptor cannot hold");
    }
}

}  // namespace
