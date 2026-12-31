// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/common/compiler_adapter_factory.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "npu/compiler_adapter/fake_vcl.hpp"
#include "npu/utils/fake_backend_utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "vcl_provider_utils.hpp"

// The tests named *ForPlatform model offline compilation: the compiler-in-plugin is then the only one that can serve
// the request. The tests named *WithoutDeviceProperties call getCompiler() without device data. The other ones compile
// for a device, described by its properties.
namespace {

using namespace ::intel_npu;
using CompilerType = ov::intel_npu::CompilerType;
using ov::test::npu::FakeDevice;
using ov::test::npu::FakeEngineBackend;
namespace vcl_provider = ov::test::npu::vcl_provider;

// kPluginDevice and kOtherPluginDevice are served by the compiler-in-plugin. kDriverOnlyDevice and kUnknownDevice are
// served only by the driver compiler.
constexpr IDevice::DeviceProperties kPluginDevice{0x643E, 0, 4};       // NPU4000
constexpr IDevice::DeviceProperties kOtherPluginDevice{0xB03E, 0, 3};  // NPU5010
constexpr IDevice::DeviceProperties kDriverOnlyDevice{0x7D1D, 0, 2};   // NPU3720
constexpr IDevice::DeviceProperties kUnknownDevice{0xFFFF, 0, 1};

constexpr std::string_view kPlatform = ov::intel_npu::Platform::NPU4000;

ov::SoPtr<IEngineBackend> backendWith(const IDevice::DeviceProperties& deviceProperties) {
    return ov::SoPtr<IEngineBackend>(std::make_shared<FakeEngineBackend>(std::vector<std::shared_ptr<FakeDevice>>{
        std::make_shared<FakeDevice>("FAKE", true, deviceProperties.deviceId)}));
}

CompilerType decide(const CompilerAdapterFactory& factory, const IDevice::DeviceProperties& deviceProperties) {
    auto type = CompilerType::PREFER_PLUGIN;
    factory.decideCompilerType(type, deviceProperties);
    return type;
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeLoadsFunctionsWithoutCreatingCompiler) {
    fake_vcl::FakeVcl fake;
    std::size_t calls = 0;
    const CompilerAdapterFactory factory({}, vcl_provider::counted(calls, fake.provider()));
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(decide(factory, kPluginDevice), CompilerType::PLUGIN);
    }
    EXPECT_EQ(calls, 3u);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 0u);
}

TEST(CompilerAdapterFactoryTests, GetCompilerWithoutDevicePropertiesPreferPluginThrowsWhenProviderFails) {
    const CompilerAdapterFactory factory({}, vcl_provider::unavailable());
    auto type = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, std::nullopt),
                                  ov::Exception,
                                  "Failed to load VCL function table");
    type = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, std::nullopt),
                                  ov::Exception,
                                  "Injected unavailable provider");
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeExplicitCompilerTypeDoesNotInvokeProvider) {
    const CompilerAdapterFactory factory(
        {},
        vcl_provider::forbidden("An explicit compiler type must not be resolved through the provider"));
    for (const auto explicitType : {CompilerType::DRIVER, CompilerType::PLUGIN}) {
        auto type = explicitType;
        factory.decideCompilerType(type, kPluginDevice);
        EXPECT_EQ(type, explicitType);
    }
}

TEST(CompilerAdapterFactoryTests, GetCompilerWithoutDevicePropertiesProviderFailuresAreRethrown) {
    std::size_t calls = 0;
    const CompilerAdapterFactory factory({}, vcl_provider::counted(calls, vcl_provider::unavailable()));
    for (int i = 0; i < 2; i++) {
        auto type = CompilerType::PREFER_PLUGIN;
        OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, std::nullopt),
                                      ov::Exception,
                                      "Failed to load VCL function table");
    }
    EXPECT_EQ(calls, 2u);
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeSeparateFactoriesLoadProviderIndependently) {
    fake_vcl::FakeVcl fake;
    std::size_t calls = 0;
    const auto countedProvider = vcl_provider::counted(calls, fake.provider());
    const CompilerAdapterFactory first({}, countedProvider);
    const CompilerAdapterFactory second({}, countedProvider);
    EXPECT_EQ(decide(first, kPluginDevice), CompilerType::PLUGIN);
    EXPECT_EQ(decide(second, kPluginDevice), CompilerType::PLUGIN);
    EXPECT_EQ(calls, 2u);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 0u);
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypePluginDeviceResolvesToPlugin) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());

    EXPECT_EQ(decide(factory, kPluginDevice), CompilerType::PLUGIN);
    EXPECT_EQ(decide(factory, kOtherPluginDevice), CompilerType::PLUGIN);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 0u);
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeDriverOnlyDeviceDoesNotInvokeProvider) {
    const CompilerAdapterFactory factory(
        {},
        vcl_provider::forbidden("A device served only by the driver compiler must not load the function table"));

    EXPECT_EQ(decide(factory, kDriverOnlyDevice), CompilerType::DRIVER);
    EXPECT_EQ(decide(factory, kUnknownDevice), CompilerType::DRIVER);
}

struct PciDeviceIdCase {
    const char* name;
    uint32_t deviceId;
    CompilerType expected;
};

class CompilerAdapterFactoryPciDeviceIdTests : public ::testing::TestWithParam<PciDeviceIdCase> {};

// PREFER_PLUGIN is resolved by the PCI device ID; the function table is loaded only for compiler-in-plugin devices.
TEST_P(CompilerAdapterFactoryPciDeviceIdTests, DecideCompilerTypeResolvesPreferPluginByDeviceId) {
    const auto& param = GetParam();
    fake_vcl::FakeVcl fake;
    std::size_t providerCalls = 0;
    const CompilerAdapterFactory factory({}, vcl_provider::counted(providerCalls, fake.provider()));

    EXPECT_EQ(decide(factory, {param.deviceId, 0, 1}), param.expected);
    EXPECT_EQ(providerCalls, param.expected == CompilerType::PLUGIN ? 1u : 0u);
}

INSTANTIATE_TEST_SUITE_P(CompilerAdapterFactoryTests,
                         CompilerAdapterFactoryPciDeviceIdTests,
                         ::testing::Values(PciDeviceIdCase{"NPU4000", 0x643E, CompilerType::PLUGIN},
                                           PciDeviceIdCase{"NPU5010", 0xB03E, CompilerType::PLUGIN},
                                           PciDeviceIdCase{"NPU5020", 0xFD3E, CompilerType::PLUGIN},
                                           PciDeviceIdCase{"NPU6010", 0xD71D, CompilerType::PLUGIN},
                                           PciDeviceIdCase{"NPU3720_P", 0x7D1D, CompilerType::DRIVER},
                                           PciDeviceIdCase{"NPU3720_S", 0xAD1D, CompilerType::DRIVER},
                                           PciDeviceIdCase{"Unknown", 0xFFFF, CompilerType::DRIVER}),
                         [](const ::testing::TestParamInfo<PciDeviceIdCase>& info) {
                             return std::string(info.param.name);
                         });

TEST(CompilerAdapterFactoryTests, DecideCompilerTypePluginDeviceFallsBackWhenProviderIsUnavailable) {
    const CompilerAdapterFactory factory({}, vcl_provider::unavailable());

    EXPECT_EQ(decide(factory, kPluginDevice), CompilerType::DRIVER);
}

TEST(CompilerAdapterFactoryTests, GetCompilerForPlatformLoadsFunctionsOnceAndCreatesCompiler) {
    fake_vcl::FakeVcl fake;
    std::size_t providerCalls = 0;
    const CompilerAdapterFactory factory({}, vcl_provider::counted(providerCalls, fake.provider()));

    auto type = CompilerType::PLUGIN;
    EXPECT_NE(factory.getCompilerForPlatform(type, kPlatform), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
    EXPECT_EQ(providerCalls, 1u);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 1u);
}

TEST(CompilerAdapterFactoryTests, GetCompilerForPlatformWhenProviderFailsThrows) {
    const CompilerAdapterFactory factory({}, vcl_provider::unavailable());

    auto type = CompilerType::PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompilerForPlatform(type, kPlatform),
                                  ov::Exception,
                                  "VCL compiler loading failed");
}

TEST(CompilerAdapterFactoryTests, GetCompilerForPlatformDoesNotPassDeviceDescriptor) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory(backendWith(kPluginDevice), fake.provider());

    auto type = CompilerType::PLUGIN;
    EXPECT_NE(factory.getCompilerForPlatform(type, kPlatform), nullptr);
    EXPECT_TRUE(fake.deviceDescs.empty());
}

TEST(CompilerAdapterFactoryTests, GetCompilerForPlatformPreferPluginResolvesToPlugin) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());

    auto type = CompilerType::PREFER_PLUGIN;
    EXPECT_NE(factory.getCompilerForPlatform(type, kPlatform), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
}

TEST(CompilerAdapterFactoryTests, GetCompilerForPlatformPreferPluginThrowsWhenProviderFails) {
    const CompilerAdapterFactory factory({}, vcl_provider::unavailable());

    auto type = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompilerForPlatform(type, kPlatform),
                                  ov::Exception,
                                  "Failed to load VCL function table");
}

TEST(CompilerAdapterFactoryTests, GetCompilerForPlatformRejectsDriverWithoutInvokingProvider) {
    const CompilerAdapterFactory factory(
        backendWith(kPluginDevice),
        vcl_provider::forbidden("Offline driver compilation must not request VCL entry points"));

    auto type = CompilerType::DRIVER;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompilerForPlatform(type, kPlatform),
                                  ov::Exception,
                                  "The driver compiler can only compile for the NPU device present in the system");
}

TEST(CompilerAdapterFactoryTests, GetCompilerPassesDeviceDescriptor) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());

    auto type = CompilerType::PREFER_PLUGIN;
    EXPECT_NE(factory.getCompiler(type, kOtherPluginDevice), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
    ASSERT_EQ(fake.deviceDescs.size(), 1u);
    EXPECT_EQ(fake.deviceDescs[0].deviceID, kOtherPluginDevice.deviceId);
    EXPECT_EQ(fake.deviceDescs[0].tileCount, kOtherPluginDevice.numSlices);
}

TEST(CompilerAdapterFactoryTests, GetCompilerWithoutDevicePropertiesDoesNotPassDeviceDescriptor) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory(backendWith(kPluginDevice), fake.provider());

    auto type = CompilerType::PLUGIN;
    EXPECT_NE(factory.getCompiler(type, std::nullopt), nullptr);
    EXPECT_TRUE(fake.deviceDescs.empty());
}

TEST(CompilerAdapterFactoryTests, GetCompilerWithoutDevicePropertiesPreferPluginResolvesToPlugin) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());

    auto type = CompilerType::PREFER_PLUGIN;
    EXPECT_NE(factory.getCompiler(type, std::nullopt), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
}

TEST(CompilerAdapterFactoryTests, GetCompilerExplicitPluginServesDriverOnlyDevice) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());

    auto type = CompilerType::PLUGIN;
    EXPECT_NE(factory.getCompiler(type, kDriverOnlyDevice), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
    ASSERT_EQ(fake.deviceDescs.size(), 1u);
    EXPECT_EQ(fake.deviceDescs[0].deviceID, kDriverOnlyDevice.deviceId);
}

TEST(CompilerAdapterFactoryTests, GetCompilerPreferPluginThrowsWhenCompilerCreationFails) {
    fake_vcl::FakeVcl fake;
    fake.failWith(fake_vcl::kCompilerCreate, VCL_RESULT_ERROR_UNKNOWN);
    const CompilerAdapterFactory factory({}, fake.provider());

    // Only a function table load failure falls back to the driver compiler
    auto type = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginDevice),
                                  ov::Exception,
                                  "VCL compiler loading failed");
    EXPECT_EQ(type, CompilerType::PLUGIN);
}

TEST(CompilerAdapterFactoryTests, GetCompilerForPlatformFailuresDoNotPreventLaterResolution) {
    fake_vcl::FakeVcl fake;
    fake.failWith(fake_vcl::kCompilerCreate, VCL_RESULT_ERROR_UNKNOWN);
    const CompilerAdapterFactory factory({}, fake.provider());
    for (int i = 0; i < 2; i++) {
        auto type = CompilerType::PLUGIN;
        OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompilerForPlatform(type, kPlatform),
                                      ov::Exception,
                                      "VCL compiler loading failed");
    }
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 2u);

    // Compiler creation failures do not affect later PREFER_PLUGIN resolution, which only loads functions.
    fake.succeed(fake_vcl::kCompilerCreate);
    EXPECT_EQ(decide(factory, kPluginDevice), CompilerType::PLUGIN);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 2u);
}

TEST(CompilerAdapterFactoryTests, GetCompilerDriverTypeWithoutBackendThrowsWithoutInvokingProvider) {
    const CompilerAdapterFactory factory(
        {},
        vcl_provider::forbidden("Driver compilation must not request VCL entry points"));
    auto type = CompilerType::DRIVER;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginDevice),
                                  ov::Exception,
                                  "Could not find an NPU device");
}

TEST(CompilerAdapterFactoryTests, GetCompilerDriverTypeWithoutDevicePropertiesStillRequiresBackendDevice) {
    const CompilerAdapterFactory factory(
        ov::SoPtr<IEngineBackend>(std::make_shared<FakeEngineBackend>(std::vector<std::string>{})),
        vcl_provider::forbidden("Driver compilation must not request VCL entry points"));
    auto type = CompilerType::DRIVER;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, std::nullopt),
                                  ov::Exception,
                                  "Could not find an NPU device");
}

TEST(CompilerAdapterFactoryTests, GetCompilerDriverTypeForAnotherDeviceThanTheBackendThrowsWithoutInvokingProvider) {
    const CompilerAdapterFactory factory(
        backendWith(kDriverOnlyDevice),
        vcl_provider::forbidden("Driver compilation must not request VCL entry points"));
    auto type = CompilerType::DRIVER;

    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginDevice),
                                  ov::Exception,
                                  "Could not find a valid NPU device");
}

// The driver compiler cannot be created without a backend, so the "no device" error shows that the request reached it.
TEST(CompilerAdapterFactoryTests, GetCompilerPreferPluginSelectsDriverForDriverOnlyDevice) {
    const CompilerAdapterFactory factory(
        {},
        vcl_provider::forbidden("A device served only by the driver compiler must not request VCL entry points"));
    for (const auto& deviceProperties : {kDriverOnlyDevice, kUnknownDevice}) {
        auto type = CompilerType::PREFER_PLUGIN;
        OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, deviceProperties),
                                      ov::Exception,
                                      "Could not find an NPU device");
        EXPECT_EQ(type, CompilerType::DRIVER);
    }
}

TEST(CompilerAdapterFactoryTests, GetCompilerPreferPluginFallsBackToDriverWhenProviderIsUnavailable) {
    const CompilerAdapterFactory factory({}, vcl_provider::unavailable());

    auto type = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginDevice),
                                  ov::Exception,
                                  "Could not find an NPU device");
    EXPECT_EQ(type, CompilerType::DRIVER);
}

TEST(CompilerAdapterFactoryTests, GetCompilerInvalidCompilerTypeThrowsWithoutInvokingProvider) {
    const CompilerAdapterFactory factory(
        ov::SoPtr<IEngineBackend>{nullptr},
        vcl_provider::forbidden("An invalid compiler type must not request VCL entry points"));
    auto type = static_cast<CompilerType>(999);

    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginDevice), ov::Exception, "Invalid NPU_COMPILER_TYPE");
}

// The tests named *ForDescribedDevice compile for a device given by ov::compilation_device_descriptor, which only the
// compiler-in-plugin can serve.
TEST(CompilerAdapterFactoryTests, GetCompilerForDescribedDevicePreferPluginPassesTheDescribedDevice) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());

    auto type = CompilerType::PREFER_PLUGIN;
    EXPECT_NE(factory.getCompilerForDescribedDevice(type, kPluginDevice), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
    ASSERT_EQ(fake.deviceDescs.size(), 1u);
    EXPECT_EQ(fake.deviceDescs[0].deviceID, kPluginDevice.deviceId);
    EXPECT_EQ(fake.deviceDescs[0].tileCount, kPluginDevice.numSlices);
}

TEST(CompilerAdapterFactoryTests, GetCompilerForDescribedDevicePrefersTheDescribedDeviceToTheBackendDevice) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory(backendWith(kOtherPluginDevice), fake.provider());

    auto type = CompilerType::PLUGIN;
    EXPECT_NE(factory.getCompilerForDescribedDevice(type, kPluginDevice), nullptr);
    ASSERT_EQ(fake.deviceDescs.size(), 1u);
    EXPECT_EQ(fake.deviceDescs[0].deviceID, kPluginDevice.deviceId);
}

TEST(CompilerAdapterFactoryTests, GetCompilerForDescribedDevicePreferPluginIgnoresADriverOnlyBackendDevice) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory(backendWith(kDriverOnlyDevice), fake.provider());

    auto type = CompilerType::PREFER_PLUGIN;
    EXPECT_NE(factory.getCompilerForDescribedDevice(type, kPluginDevice), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
    ASSERT_EQ(fake.deviceDescs.size(), 1u);
    EXPECT_EQ(fake.deviceDescs[0].deviceID, kPluginDevice.deviceId);
}

TEST(CompilerAdapterFactoryTests, GetCompilerForDescribedDeviceRejectsDriverWithoutInvokingProvider) {
    const CompilerAdapterFactory factory(
        backendWith(kPluginDevice),
        vcl_provider::forbidden("A described device with the driver compiler must not request VCL entry points"));

    auto decided = CompilerType::DRIVER;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.decideCompilerTypeForDescribedDevice(decided, kPluginDevice),
                                  ov::Exception,
                                  "The driver compiler can only compile for the NPU device present in the system");

    // Even for the device present in the system, as the driver compiler would compile for that very device
    auto type = CompilerType::DRIVER;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompilerForDescribedDevice(type, kPluginDevice),
                                  ov::Exception,
                                  "The driver compiler can only compile for the NPU device present in the system");
}

TEST(CompilerAdapterFactoryTests, GetCompilerForDescribedDevicePreferPluginRejectsDriverOnlyDevices) {
    const CompilerAdapterFactory factory(
        {},
        vcl_provider::forbidden("A rejected PREFER_PLUGIN must not request VCL entry points"));
    for (const auto& deviceProperties : {kDriverOnlyDevice, kUnknownDevice}) {
        auto decided = CompilerType::PREFER_PLUGIN;
        OV_EXPECT_THROW_HAS_SUBSTRING(factory.decideCompilerTypeForDescribedDevice(decided, deviceProperties),
                                      ov::Exception,
                                      "uses the driver compiler");

        auto type = CompilerType::PREFER_PLUGIN;
        OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompilerForDescribedDevice(type, deviceProperties),
                                      ov::Exception,
                                      "uses the driver compiler");
    }
}

TEST(CompilerAdapterFactoryTests, GetCompilerForDescribedDeviceExplicitPluginServesDriverOnlyDevices) {
    for (const auto& deviceProperties : {kDriverOnlyDevice, kUnknownDevice}) {
        fake_vcl::FakeVcl fake;
        const CompilerAdapterFactory factory({}, fake.provider());

        auto type = CompilerType::PLUGIN;
        EXPECT_NE(factory.getCompilerForDescribedDevice(type, deviceProperties), nullptr);
        ASSERT_EQ(fake.deviceDescs.size(), 1u);
        EXPECT_EQ(fake.deviceDescs[0].deviceID, deviceProperties.deviceId);
    }
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeForDescribedDeviceDoesNotInvokeProvider) {
    const CompilerAdapterFactory factory(
        backendWith(kPluginDevice),
        vcl_provider::forbidden(
            "Resolving the compiler type for a described device must not request VCL entry points"));

    auto type = CompilerType::PREFER_PLUGIN;
    factory.decideCompilerTypeForDescribedDevice(type, kPluginDevice);
    EXPECT_EQ(type, CompilerType::PLUGIN);

    type = CompilerType::PLUGIN;
    factory.decideCompilerTypeForDescribedDevice(type, kDriverOnlyDevice);
    EXPECT_EQ(type, CompilerType::PLUGIN);
}

// Online, an unavailable provider falls back to the driver compiler of the backend device
TEST(CompilerAdapterFactoryTests, GetCompilerForDescribedDevicePreferPluginDoesNotFallBackToDriver) {
    const CompilerAdapterFactory factory(backendWith(kPluginDevice), vcl_provider::unavailable());

    auto type = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompilerForDescribedDevice(type, kPluginDevice),
                                  ov::Exception,
                                  "VCL compiler loading failed");
    EXPECT_EQ(type, CompilerType::PLUGIN);
}

TEST(CompilerAdapterFactoryTests, GetCompilerForDescribedDeviceCreationFailureDoesNotPreventALaterDevice) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());

    // The fake does not look at the descriptor: the failure is scripted and stands for any compiler creation failure.
    // It is not tied to the device: the real compiler is created for any device ID, and reports an unsupported one
    // when compiling, which the functional tests cover.
    fake.failWith(fake_vcl::kCompilerCreate, VCL_RESULT_ERROR_INVALID_ARGUMENT);
    auto type = CompilerType::PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompilerForDescribedDevice(type, kOtherPluginDevice),
                                  ov::Exception,
                                  "VCL compiler loading failed");

    // The same factory, so the same provider, then creates a compiler for another described device
    fake.succeed(fake_vcl::kCompilerCreate);
    type = CompilerType::PLUGIN;
    EXPECT_NE(factory.getCompilerForDescribedDevice(type, kPluginDevice), nullptr);

    ASSERT_EQ(fake.deviceDescs.size(), 2u);
    EXPECT_EQ(fake.deviceDescs.front().deviceID, kOtherPluginDevice.deviceId);
    EXPECT_EQ(fake.deviceDescs.back().deviceID, kPluginDevice.deviceId);
}

TEST(CompilerAdapterFactoryTests, GetCompilerForDescribedDeviceInvalidCompilerTypeThrowsWithoutInvokingProvider) {
    const CompilerAdapterFactory factory(
        {},
        vcl_provider::forbidden("An invalid compiler type must not request VCL entry points"));
    auto type = static_cast<CompilerType>(999);

    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompilerForDescribedDevice(type, kPluginDevice),
                                  ov::Exception,
                                  "Invalid NPU_COMPILER_TYPE");
}

}  // namespace
