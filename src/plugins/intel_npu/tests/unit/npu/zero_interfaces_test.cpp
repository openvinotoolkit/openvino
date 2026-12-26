// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <string>
#include <type_traits>

#include "intel_npu/common/npu.hpp"
#include "intel_npu/utils/zero/icontext.hpp"
#include "intel_npu/utils/zero/idevice.hpp"
#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/zero_context.hpp"
#include "intel_npu/utils/zero/zero_device.hpp"
#include "intel_npu/utils/zero/zero_driver.hpp"
#include "npu/utils/fake_backend_utils.hpp"
#include "openvino/core/except.hpp"

namespace {

using ::intel_npu::IContext;
using ::intel_npu::IDevice;
using ::intel_npu::IDriver;
using ::intel_npu::IEngineDevice;

class StubDriver final : public IDriver {
public:
    void* getHandle() const override {
        return &_handle;
    }
    uint32_t getApiVersion() const override {
        return 1;
    }
    uint32_t getDriverVersion() const override {
        return 2;
    }
    uint32_t getMutableCommandListExtVersion() const override {
        return 0;
    }
    bool isCommandQueueExtSupported() const override {
        return false;
    }
    bool isLUIDExtSupported() const override {
        return false;
    }
    bool isContextExtSupported() const override {
        return false;
    }
    bool isCommandQueueSetPrioritySupported() const override {
        return false;
    }
    bool isCommandQueueQosSupported() const override {
        return false;
    }
    bool isCommandQueueDeviceSyncSupported() const override {
        return false;
    }
    bool isExternalMemoryMappingSupported() const override {
        return false;
    }
    std::shared_ptr<::intel_npu::IExtTables> getExtTables() const override {
        return nullptr;
    }

private:
    mutable int _handle = 0;
};

// Answers what the device interface asks and leaves the engine device defaults (memory sizes) untouched.
class StubEngineDevice final : public IEngineDevice {
public:
    void* getHandle() const override {
        return &_handle;
    }
    std::shared_ptr<IDriver> getDriver() const override {
        return _driver;
    }
    std::string getName() const override {
        return "3720";
    }
    std::string getFullDeviceName() const override {
        return "Stub NPU";
    }
    DeviceProperties getDeviceProperties() const override {
        return {0x7D1Du, 2u, 4u};
    }
    bool validateCompatibilityDescriptor(const std::string& descriptor) const override {
        return descriptor == "compatible";
    }
    Uuid getUuid() const override {
        return {};
    }
    ov::device::LUID getLUID() const override {
        return {};
    }
    uint32_t getSubDevId() const override {
        return 2u;
    }
    uint32_t getMaxNumSlices() const override {
        return 4u;
    }
    ov::device::PCIInfo getPciInfo() const override {
        return {};
    }
    ov::device::Type getDeviceType() const override {
        return ov::device::Type::INTEGRATED;
    }
    std::map<ov::element::Type, float> getGops() const override {
        return {};
    }
    uint32_t getCommandQueueGroupOrdinal() const override {
        return 1u;
    }
    bool isExternalMemoryStandardAllocationSupported() const override {
        return true;
    }
    bool isExternalMemoryFdWin32Supported() const override {
        return false;
    }
    bool isLost() const override {
        return true;
    }
    CompilerProperties getCompilerProperties() const override {
        return {7u, 3u, 14u};
    }
    std::shared_ptr<::intel_npu::InferRequest> createInferRequest(
        const std::shared_ptr<const ::intel_npu::ICompiledModel>&,
        const ::intel_npu::Config&) override {
        return nullptr;
    }
    void updateInfo(const ov::AnyMap&) override {}

    const void* handle() const {
        return &_handle;
    }

private:
    mutable int _handle = 0;
    std::shared_ptr<IDriver> _driver = std::make_shared<StubDriver>();
};

}  // namespace

TEST(ZeroInterfacesTests, ZeroClassesImplementTheInterfaces) {
    EXPECT_TRUE((std::is_base_of_v<IDriver, ::intel_npu::ZeroDriver>));
    EXPECT_TRUE((std::is_base_of_v<IDevice, ::intel_npu::ZeroDevice>));
    EXPECT_TRUE((std::is_base_of_v<IContext, ::intel_npu::ZeroContext>));
}

TEST(ZeroInterfacesTests, DeviceFactsAreAnsweredThroughTheInterface) {
    const std::shared_ptr<IDevice> device = std::make_shared<StubEngineDevice>();

    EXPECT_EQ(device->getName(), "3720");
    EXPECT_EQ(device->getFullDeviceName(), "Stub NPU");
    const auto properties = device->getDeviceProperties();
    EXPECT_EQ(properties.deviceId, 0x7D1Du);
    EXPECT_EQ(properties.subdeviceId, 2u);
    EXPECT_EQ(properties.numSlices, 4u);
    EXPECT_TRUE(device->validateCompatibilityDescriptor("compatible"));
    EXPECT_FALSE(device->validateCompatibilityDescriptor("other"));
    EXPECT_EQ(device->getCommandQueueGroupOrdinal(), 1u);
    EXPECT_TRUE(device->isExternalMemoryStandardAllocationSupported());
    EXPECT_FALSE(device->isExternalMemoryFdWin32Supported());
    EXPECT_TRUE(device->isLost());
    const auto compilerProperties = device->getCompilerProperties();
    EXPECT_EQ(compilerProperties.versionMajor, 7u);
    EXPECT_EQ(compilerProperties.versionMinor, 3u);
    EXPECT_EQ(compilerProperties.maxOpsetVersionSupported, 14u);
}

TEST(ZeroInterfacesTests, DeviceHandleIsReturnedThroughTheInterface) {
    const auto device = std::make_shared<StubEngineDevice>();
    const std::shared_ptr<IDevice> asInterface = device;

    EXPECT_EQ(asInterface->getHandle(), device->handle());
}

TEST(ZeroInterfacesTests, DeviceDriverIsReturnedThroughTheInterface) {
    const auto device = std::make_shared<StubEngineDevice>();
    const std::shared_ptr<IDevice> asInterface = device;

    ASSERT_NE(asInterface->getDriver(), nullptr);
    EXPECT_EQ(asInterface->getDriver()->getDriverVersion(), 2u);
    EXPECT_EQ(asInterface->getDriver(), asInterface->getDriver());
}

TEST(ZeroInterfacesTests, EngineDeviceMemorySizesFailByDefault) {
    const StubEngineDevice device;

    EXPECT_THROW(device.getAllocMemSize(), ov::Exception);
    EXPECT_THROW(device.getTotalMemSize(), ov::Exception);
}

TEST(ZeroInterfacesTests, EngineDeviceCanBeUsedWhereTheDeviceInterfaceIsExpected) {
    const ov::test::npu::FakeEngineBackend backend({"3720"});

    const std::shared_ptr<IDevice> device = backend.getDevice();

    ASSERT_NE(device, nullptr);
    EXPECT_EQ(device->getName(), "3720");
    EXPECT_EQ(device->getSubDevId(), ov::test::npu::FakeDevice::kSubDevId);
}
