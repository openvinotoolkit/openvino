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
#include "npu/fake_backend_utils.hpp"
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

using ::intel_npu::utils::getPlatformByDeviceId;

TEST(DeviceHelpersGetPlatformByDeviceIdTests, MapsKnownDeviceIds) {
    EXPECT_EQ(getPlatformByDeviceId(0x7D1D), ov::intel_npu::Platform::NPU3720);
    EXPECT_EQ(getPlatformByDeviceId(0xAD1D), ov::intel_npu::Platform::NPU3720);
    EXPECT_EQ(getPlatformByDeviceId(0x643E), ov::intel_npu::Platform::NPU4000);
    EXPECT_EQ(getPlatformByDeviceId(0xB03E), ov::intel_npu::Platform::NPU5010);
    EXPECT_EQ(getPlatformByDeviceId(0xFD3E), ov::intel_npu::Platform::NPU5020);
    EXPECT_EQ(getPlatformByDeviceId(0xD71D), ov::intel_npu::Platform::NPU6010);
}

TEST(DeviceHelpersGetPlatformByDeviceIdTests, UnknownDeviceIdIsAutoDetect) {
    EXPECT_EQ(getPlatformByDeviceId(0), ov::intel_npu::Platform::AUTO_DETECT);
    EXPECT_EQ(getPlatformByDeviceId(0x1234), ov::intel_npu::Platform::AUTO_DETECT);
}

TEST(DeviceHelpersGetPlatformByDeviceIdTests, LegacyDeviceIdThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(getPlatformByDeviceId(0x6240), ov::Exception, "is not supported");
}

using ::intel_npu::IDevice;
using ::intel_npu::utils::getCompilationPlatform;
using ::intel_npu::utils::getDeviceDescriptor;
using ::intel_npu::utils::parseDeviceDescriptor;
using ::intel_npu::utils::serializeDeviceDescriptor;

bool sameDeviceProperties(const IDevice::DeviceProperties& lhs, const IDevice::DeviceProperties& rhs) {
    return lhs.deviceId == rhs.deviceId && lhs.subdeviceId == rhs.subdeviceId && lhs.numSlices == rhs.numSlices;
}

TEST(DeviceHelpersDeviceDescriptorTests, SerializeWritesCanonicalText) {
    EXPECT_EQ(serializeDeviceDescriptor({0x643E, 4, 6}), "npu.v1:deviceId=0x643e,subdeviceId=4,numSlices=6");
    EXPECT_EQ(serializeDeviceDescriptor({0x1, 0, 0}), "npu.v1:deviceId=0x1,subdeviceId=0,numSlices=0");
}

TEST(DeviceHelpersDeviceDescriptorTests, ParseRoundTrips) {
    const std::vector<IDevice::DeviceProperties> values = {
        {0x643E, 4, 6},
        {0xB03E, 0, 3},
        {0x1, 0, 0},
        {0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF},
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

TEST(DeviceHelpersDeviceDescriptorTests, ParseRejectsZeroDeviceId) {
    OV_EXPECT_THROW_HAS_SUBSTRING(parseDeviceDescriptor("npu.v1:deviceId=0x0,subdeviceId=4,numSlices=6"),
                                  ov::Exception,
                                  "does not name a device");
}

TEST(DeviceHelpersDeviceDescriptorTests, GetDeviceDescriptorDescribesTheSelectedDevice) {
    using ov::test::npu::FakeDevice;
    const auto backend = makeBackend({NPU4000, NPU5010});
    const auto expected =
        serializeDeviceDescriptor({FakeDevice::kDeviceId, FakeDevice::kSubDevId, FakeDevice::kMaxNumSlices});

    EXPECT_EQ(getDeviceDescriptor(backend, ""), expected);
    EXPECT_EQ(getDeviceDescriptor(backend, "1"), expected);
    EXPECT_EQ(getDeviceDescriptor(backend, NPU5010), expected);
}

TEST(DeviceHelpersDeviceDescriptorTests, GetDeviceDescriptorWithoutDeviceThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(getDeviceDescriptor({nullptr}, ""), ov::Exception, "No available devices");
    OV_EXPECT_THROW_HAS_SUBSTRING(getDeviceDescriptor(makeBackend({}), ""), ov::Exception, "No available devices");
    OV_EXPECT_THROW_HAS_SUBSTRING(getDeviceDescriptor(makeBackend({NPU4000}), "7"), ov::Exception, "is available");
}

TEST(DeviceHelpersDeviceDescriptorTests, CompilationPlatformMatchesTheOnlinePlatformOfTheDevice) {
    for (const uint32_t deviceId : {0x7D1Du, 0xAD1Du, 0x643Eu, 0xB03Eu, 0xFD3Eu, 0xD71Du, 0x1234u}) {
        SCOPED_TRACE(deviceId);
        // Online compilation gets the platform from the device name, which is getPlatformByDeviceId() of its ID
        const auto onlinePlatform =
            getCompilationPlatform({nullptr}, ov::intel_npu::Platform::AUTO_DETECT, getPlatformByDeviceId(deviceId));
        EXPECT_EQ(getCompilationPlatform(IDevice::DeviceProperties{deviceId, 4, 6}), onlinePlatform);
    }
    EXPECT_EQ(getCompilationPlatform(IDevice::DeviceProperties{0x643E, 4, 6}), NPU4000);
    EXPECT_EQ(getCompilationPlatform(IDevice::DeviceProperties{0x1234, 4, 6}), ov::intel_npu::Platform::AUTO_DETECT);
}

TEST(DeviceHelpersDeviceDescriptorTests, CompilationPlatformOfLegacyDeviceThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(getCompilationPlatform(IDevice::DeviceProperties{0x6240, 4, 6}),
                                  ov::Exception,
                                  "is not supported");
}

}  // namespace
