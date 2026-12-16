// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>

#include "common/npu_test_env_cfg.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "functional_test_utils/skip_tests_config.hpp"
#include "intel_npu/utils/zero/icontext.hpp"
#include "intel_npu/utils/zero/iddi_tables.hpp"
#include "intel_npu/utils/zero/idevice.hpp"
#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/zero_init.hpp"
#include "zero_engine_device.hpp"

namespace ov::test::behavior {

using namespace ::intel_npu;

using ZeroDeviceTestParams = std::tuple<std::string, ov::AnyMap>;

class ZeroDeviceTest : public ::testing::TestWithParam<ZeroDeviceTestParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ZeroDeviceTestParams>& obj) {
        std::string targetDevice;
        ov::AnyMap configuration;
        std::tie(targetDevice, configuration) = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '_');

        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice);
        if (!configuration.empty()) {
            for (auto& configItem : configuration) {
                result << "_configItem=" << configItem.first << "_";
                configItem.second.print(result);
            }
        }
        return result.str();
    }

protected:
    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();

        std::tie(targetDevice, configuration) = this->GetParam();

        zeroInitStruct = ZeroInitStructsHolder::getInstance();
        ASSERT_NE(zeroInitStruct, nullptr);
        ASSERT_NE(zeroInitStruct->getDevice(), nullptr);

        device = std::make_unique<ZeroEngineDevice>(zeroInitStruct);
    }

    std::string targetDevice;
    ov::AnyMap configuration;
    std::shared_ptr<ZeroInitStructsHolder> zeroInitStruct;
    std::unique_ptr<ZeroEngineDevice> device;
};

// E2E tests fail earlier (at metadata parse), so this narrow unit test provides
// the only coverage for the L0 driver validation branch with invalid descriptors.
TEST_P(ZeroDeviceTest, ValidateRejectsInvalidString) {
    if (zeroInitStruct->getZeDrvApiVersion() < ZE_MAKE_VERSION(1, 16)) {
        ASSERT_ANY_THROW(device->validateCompatibilityDescriptor("not_a_valid_compat_string"));
    } else {
        bool isCompatible = true;
        OV_ASSERT_NO_THROW(isCompatible = device->validateCompatibilityDescriptor("not_a_valid_compat_string"));
        EXPECT_FALSE(isCompatible);
    }
}

TEST_P(ZeroDeviceTest, CompilerPropertiesAreCachedAndStable) {
    IDevice::CompilerProperties first{};
    IDevice::CompilerProperties second{};
    OV_ASSERT_NO_THROW(first = device->getCompilerProperties());
    OV_ASSERT_NO_THROW(second = device->getCompilerProperties());

    EXPECT_EQ(first.versionMajor, second.versionMajor);
    EXPECT_EQ(first.versionMinor, second.versionMinor);
    EXPECT_EQ(first.maxOpsetVersionSupported, second.maxOpsetVersionSupported);
    EXPECT_GT(first.versionMajor, 0u);
}

TEST_P(ZeroDeviceTest, InterfaceHandlesMatchTheNativeHandles) {
    EXPECT_EQ(zeroInitStruct->getZeroDriver()->getHandle(), static_cast<void*>(zeroInitStruct->getDriver()));
    EXPECT_EQ(zeroInitStruct->getZeroDevice()->getHandle(), static_cast<void*>(zeroInitStruct->getDevice()));
    EXPECT_EQ(zeroInitStruct->getZeroContext()->getHandle(), static_cast<void*>(zeroInitStruct->getContext()));
    EXPECT_EQ(device->getHandle(), zeroInitStruct->getZeroDevice()->getHandle());
}

TEST_P(ZeroDeviceTest, DriverApiVersionIsTheSameThroughBothAccessors) {
    EXPECT_EQ(static_cast<uint32_t>(zeroInitStruct->getZeDrvApiVersion()),
              zeroInitStruct->getZeroDriver()->getApiVersion());
}

TEST_P(ZeroDeviceTest, DeviceAndContextReportTheDriverTheyBelongTo) {
    const auto driverHandle = zeroInitStruct->getZeroDriver()->getHandle();

    ASSERT_NE(zeroInitStruct->getZeroDevice()->getDriver(), nullptr);
    ASSERT_NE(zeroInitStruct->getZeroContext()->getDriver(), nullptr);
    EXPECT_EQ(zeroInitStruct->getZeroDevice()->getDriver()->getHandle(), driverHandle);
    EXPECT_EQ(zeroInitStruct->getZeroContext()->getDriver()->getHandle(), driverHandle);
    EXPECT_EQ(device->getDriver()->getHandle(), driverHandle);
}

TEST_P(ZeroDeviceTest, DeviceAndContextUseTheTablesOfTheDriver) {
    const auto tables = zeroInitStruct->getDdiTables();
    ASSERT_NE(tables, nullptr);

    // one set of tables per driver, every component reaches it through the driver it belongs to
    EXPECT_EQ(zeroInitStruct->getZeroDriver()->getDdiTables().get(), tables.get());
    EXPECT_EQ(zeroInitStruct->getZeroDevice()->getDriver()->getDdiTables().get(), tables.get());
    EXPECT_EQ(zeroInitStruct->getZeroContext()->getDriver()->getDdiTables().get(), tables.get());
    EXPECT_EQ(device->getDriver()->getDdiTables().get(), tables.get());

    // the tables agree with what the driver reports as negotiated
    const auto driver = zeroInitStruct->getZeroDriver();
    EXPECT_NE(tables->getGraph()->version(), 0u);
    EXPECT_EQ(tables->getCommandQueue()->version() != 0, driver->isCommandQueueExtSupported());
    EXPECT_EQ(tables->getContext()->version() != 0, driver->isContextExtSupported());
}

}  // namespace ov::test::behavior

namespace {
using namespace ov::test::behavior;

const std::vector<ov::AnyMap> emptyConfigs = {{}};

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         ZeroDeviceTest,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(emptyConfigs)),
                         ZeroDeviceTest::getTestCaseName);
}  // namespace
