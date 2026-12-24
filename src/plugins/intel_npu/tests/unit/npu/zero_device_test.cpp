// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/zero/zero_device.hpp"

#include <gtest/gtest.h>

#include <cstring>
#include <memory>

#include "intel_npu/utils/zero/idriver.hpp"
#include "intel_npu/utils/zero/zero_api.hpp"
#include "intel_npu/utils/zero/zero_ext_tables.hpp"

// ZeroDevice asks the driver through the IDriver interface and the extension tables it is given, and it calls the level
// zero functions through the ZeroApi instance. The tests put their own functions in the instance (and put the original
// ones back), so no driver is needed. When the loader is not on the machine the tests skip.

namespace {

using ::intel_npu::ZeroExtTables;
using ::intel_npu::ZeroDevice;

constexpr uint32_t kDeviceId3720 = 0x7D1D;
const auto kDeviceHandle = reinterpret_cast<ze_device_handle_t>(0xD0);

struct ApiState {
    ze_result_t graphProperties = ZE_RESULT_SUCCESS;
    int graphPropertiesCalls = 0;
    int validateCalls = 0;
};

ApiState g;

ze_result_t ZE_APICALL stub_zeDeviceGetProperties(ze_device_handle_t, ze_device_properties_t* properties) {
    properties->deviceId = kDeviceId3720;
    properties->subdeviceId = 2;
    properties->numSlices = 4;
    std::strncpy(properties->name, "Stub NPU", sizeof(properties->name) - 1);
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stub_zeDevicePciGetPropertiesExt(ze_device_handle_t, ze_pci_ext_properties_t* properties) {
    properties->address = {0, 0, 1, 0};
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stub_zeDeviceGetExternalMemoryProperties(ze_device_handle_t,
                                                                ze_device_external_memory_properties_t*) {
    return ZE_RESULT_ERROR_UNSUPPORTED_FEATURE;
}
ze_result_t ZE_APICALL stub_zeDeviceGetCommandQueueGroupProperties(ze_device_handle_t,
                                                                   uint32_t* count,
                                                                   ze_command_queue_group_properties_t* properties) {
    *count = 1;
    if (properties != nullptr) {
        properties[0].flags = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
    }
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL stub_zeDeviceValidateRuntimeRequirements(ze_device_handle_t,
                                                                const char*,
                                                                ze_validate_runtime_requirements_output_t*) {
    ++g.validateCalls;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL stubGetGraphProperties(ze_device_handle_t, ze_device_graph_properties_t* properties) {
    ++g.graphPropertiesCalls;
    if (g.graphProperties == ZE_RESULT_SUCCESS) {
        properties->compilerVersion.major = 7;
        properties->compilerVersion.minor = 3;
        properties->maxOVOpsetVersionSupported = 14;
    }
    return g.graphProperties;
}

#define STUBBED_SYMBOLS(X)                    \
    X(zeDeviceGetProperties)                  \
    X(zeDevicePciGetPropertiesExt)            \
    X(zeDeviceGetExternalMemoryProperties)    \
    X(zeDeviceGetCommandQueueGroupProperties) \
    X(zeDeviceValidateRuntimeRequirements)

struct SavedApi {
#define X(symbol) decltype(&::symbol) symbol{};
    STUBBED_SYMBOLS(X)
#undef X
};

class FakeDriver final : public intel_npu::IDriver {
public:
    void* getHandle() const override {
        return nullptr;
    }
    uint32_t getApiVersion() const override {
        return apiVersion;
    }
    uint32_t getDriverVersion() const override {
        return 1;
    }
    uint32_t getMutableCommandListExtVersion() const override {
        return 0;
    }
    bool isCommandQueueExtSupported() const override {
        return true;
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

    std::shared_ptr<intel_npu::IExtTables> getExtTables() const override {
        return tables;
    }

    uint32_t apiVersion = ZE_MAKE_VERSION(1, 11);
    std::shared_ptr<intel_npu::IExtTables> tables;
};

class ZeroDeviceStubbedTest : public ::testing::Test {
protected:
    void SetUp() override {
        try {
            _api = intel_npu::ZeroApi::get_instance();
        } catch (...) {
            _api = nullptr;
        }
        if (_api == nullptr) {
            GTEST_SKIP() << "The level zero loader is not available";
        }

#define X(symbol) _saved.symbol = _api->symbol;
        STUBBED_SYMBOLS(X)
#undef X
#define X(symbol) _api->symbol = &stub_##symbol;
        STUBBED_SYMBOLS(X)
#undef X
        g = ApiState{};

        _driver = std::make_shared<FakeDriver>();
        _graphImpl = {};
        _graphImpl.pfnDeviceGetGraphProperties = stubGetGraphProperties;
        _tables = std::make_shared<ZeroExtTables>(_api);
        _tables->graph = std::make_shared<ze_graph_dditable_ext_decorator>(&_graphImpl, ZE_MAKE_VERSION(1, 11));
        _driver->tables = _tables;
    }

    void TearDown() override {
        if (_api == nullptr) {
            return;
        }
#define X(symbol) _api->symbol = _saved.symbol;
        STUBBED_SYMBOLS(X)
#undef X
    }

    std::shared_ptr<ZeroDevice> makeDevice() {
        return std::make_shared<ZeroDevice>(_driver, kDeviceHandle);
    }

    std::shared_ptr<intel_npu::ZeroApi> _api;
    SavedApi _saved;

    std::shared_ptr<FakeDriver> _driver;
    ze_graph_dditable_ext_t _graphImpl = {};
    std::shared_ptr<ZeroExtTables> _tables;
};

}  // namespace

TEST_F(ZeroDeviceStubbedTest, DeviceFactsComeFromTheLevelZeroProperties) {
    const auto device = makeDevice();

    EXPECT_EQ(device->getHandle(), static_cast<void*>(kDeviceHandle));
    EXPECT_EQ(device->getName(), "3720");
    EXPECT_EQ(device->getFullDeviceName(), "Stub NPU");
    EXPECT_EQ(device->getSubDevId(), 2u);
    EXPECT_EQ(device->getMaxNumSlices(), 4u);
    EXPECT_EQ(device->getCommandQueueGroupOrdinal(), 0u);
    EXPECT_FALSE(device->isExternalMemoryStandardAllocationSupported());
}

TEST_F(ZeroDeviceStubbedTest, DeviceReturnsTheDriverItWasCreatedFrom) {
    const auto device = makeDevice();

    EXPECT_EQ(device->getDriver(), _driver);
}

TEST_F(ZeroDeviceStubbedTest, CompilerPropertiesAreReadFromTheGraphTableOnce) {
    const auto device = makeDevice();

    const auto first = device->getCompilerProperties();
    const auto second = device->getCompilerProperties();

    EXPECT_EQ(first.versionMajor, 7u);
    EXPECT_EQ(first.versionMinor, 3u);
    EXPECT_EQ(first.maxOpsetVersionSupported, 14u);
    EXPECT_EQ(second.versionMajor, first.versionMajor);
    EXPECT_EQ(g.graphPropertiesCalls, 1);
}

TEST_F(ZeroDeviceStubbedTest, FailedCompilerPropertiesQueryIsNotCached) {
    const auto device = makeDevice();

    g.graphProperties = ZE_RESULT_ERROR_DEVICE_LOST;
    EXPECT_ANY_THROW(device->getCompilerProperties());

    g.graphProperties = ZE_RESULT_SUCCESS;
    EXPECT_EQ(device->getCompilerProperties().versionMajor, 7u);
    EXPECT_EQ(g.graphPropertiesCalls, 2);
}

TEST_F(ZeroDeviceStubbedTest, CompatibilityDescriptorNeedsTheApiVersionThatHasIt) {
    const auto device = makeDevice();

    _driver->apiVersion = ZE_MAKE_VERSION(1, 15);
    EXPECT_ANY_THROW(device->validateCompatibilityDescriptor("descriptor"));
    EXPECT_EQ(g.validateCalls, 0);
}

TEST_F(ZeroDeviceStubbedTest, DeviceNeedsTheDriverAndTheHandle) {
    EXPECT_ANY_THROW(ZeroDevice(nullptr, kDeviceHandle));
    EXPECT_ANY_THROW(ZeroDevice(_driver, nullptr));
}
