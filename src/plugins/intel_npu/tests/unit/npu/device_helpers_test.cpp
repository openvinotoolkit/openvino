// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/common/device_helpers.hpp"

#include <gtest/gtest.h>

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

}  // namespace
