// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/common/compiler_adapter_factory.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "npu/compiler_adapter/fake_vcl.hpp"
#include "npu/fake_backend_utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "vcl_provider_utils.hpp"

// A test without a device models offline compilation: the compiler-in-plugin is then the only one that can serve the
// request, and the target is given by the platform. The tests named Online* get a device.
namespace {

using namespace ::intel_npu;
using CompilerType = ov::intel_npu::CompilerType;
using ov::test::npu::FakeDevice;
using ov::test::npu::FakeEngineBackend;
namespace vcl_provider = ov::test::npu::vcl_provider;

// kPluginPlatform and kOtherPluginPlatform are served by the compiler-in-plugin. kDriverOnlyPlatform is served only by
// the driver compiler, when the compilation is online.
constexpr std::string_view kPluginPlatform = ov::intel_npu::Platform::NPU4000;
constexpr std::string_view kDriverOnlyPlatform = ov::intel_npu::Platform::NPU3720;
constexpr std::string_view kOtherPluginPlatform = ov::intel_npu::Platform::NPU5010;

CompilerType decide(const CompilerAdapterFactory& factory, std::string_view platform = kPluginPlatform) {
    auto type = CompilerType::PREFER_PLUGIN;
    factory.decideCompilerType(type, nullptr, platform);
    return type;
}

std::shared_ptr<FakeDevice> deviceOf(std::string_view platform) {
    return std::make_shared<FakeDevice>(std::string(platform));
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeLoadsFunctionsWithoutCreatingCompiler) {
    fake_vcl::FakeVcl fake;
    std::size_t calls = 0;
    const CompilerAdapterFactory factory({}, vcl_provider::counted(calls, fake.provider()));
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(decide(factory), CompilerType::PLUGIN);
    }
    EXPECT_EQ(calls, 3u);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 0u);
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeWhenProviderFailsThrowsOffline) {
    const CompilerAdapterFactory factory({}, vcl_provider::unavailable());
    OV_EXPECT_THROW_HAS_SUBSTRING(decide(factory), ov::Exception, "Failed to load VCL function table");
    OV_EXPECT_THROW_HAS_SUBSTRING(decide(factory), ov::Exception, "Injected unavailable provider");
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeExplicitCompilerTypeDoesNotInvokeProvider) {
    const CompilerAdapterFactory factory(
        {},
        vcl_provider::forbidden("An explicit compiler type must not be resolved through the provider"));
    for (const auto explicitType : {CompilerType::DRIVER, CompilerType::PLUGIN}) {
        auto type = explicitType;
        factory.decideCompilerType(type, nullptr, kPluginPlatform);
        EXPECT_EQ(type, explicitType);
    }
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeProviderFailuresAreRethrown) {
    std::size_t calls = 0;
    const CompilerAdapterFactory factory({}, vcl_provider::counted(calls, vcl_provider::unavailable()));
    for (int i = 0; i < 2; i++) {
        OV_EXPECT_THROW_HAS_SUBSTRING(decide(factory), ov::Exception, "Failed to load VCL function table");
    }
    EXPECT_EQ(calls, 2u);
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeSeparateFactoriesLoadProviderIndependently) {
    fake_vcl::FakeVcl fake;
    std::size_t calls = 0;
    const auto countedProvider = vcl_provider::counted(calls, fake.provider());
    const CompilerAdapterFactory first({}, countedProvider);
    const CompilerAdapterFactory second({}, countedProvider);
    EXPECT_EQ(decide(first), CompilerType::PLUGIN);
    EXPECT_EQ(decide(second), CompilerType::PLUGIN);
    EXPECT_EQ(calls, 2u);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 0u);
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeOnlinePluginPlatformResolvesToPlugin) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());
    auto type = CompilerType::PREFER_PLUGIN;

    factory.decideCompilerType(type, deviceOf(kPluginPlatform), kPluginPlatform);

    EXPECT_EQ(type, CompilerType::PLUGIN);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 0u);
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeOnlineDriverOnlyPlatformDoesNotInvokeProvider) {
    const CompilerAdapterFactory factory({}, VCLFunctionTableProvider{});
    auto type = CompilerType::PREFER_PLUGIN;

    factory.decideCompilerType(type, deviceOf(kDriverOnlyPlatform), kDriverOnlyPlatform);

    EXPECT_EQ(type, CompilerType::DRIVER);
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeOnlinePluginPlatformFallsBackWhenProviderIsUnavailable) {
    const CompilerAdapterFactory factory({}, vcl_provider::unavailable());
    auto type = CompilerType::PREFER_PLUGIN;

    factory.decideCompilerType(type, deviceOf(kPluginPlatform), kPluginPlatform);

    EXPECT_EQ(type, CompilerType::DRIVER);
}

TEST(CompilerAdapterFactoryTests, DecideCompilerTypeCrossPlatformWithoutPluginThrows) {
    const CompilerAdapterFactory factory({}, vcl_provider::unavailable());
    auto type = CompilerType::PREFER_PLUGIN;

    OV_EXPECT_THROW_HAS_SUBSTRING(factory.decideCompilerType(type, deviceOf(kPluginPlatform), kOtherPluginPlatform),
                                  ov::Exception,
                                  "Failed to load VCL function table");
}

TEST(CompilerAdapterFactoryTests, GetCompilerPreferPluginLoadsFunctionsThenCreatesCompiler) {
    fake_vcl::FakeVcl fake;
    std::size_t providerCalls = 0;
    const CompilerAdapterFactory factory({}, vcl_provider::counted(providerCalls, fake.provider()));

    auto type = CompilerType::PREFER_PLUGIN;
    EXPECT_NE(factory.getCompiler(type, kPluginPlatform), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
    EXPECT_EQ(providerCalls, 2u);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 1u);
}

TEST(CompilerAdapterFactoryTests, GetCompilerPreferPluginThrowsWhenCompilerCreationFails) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());
    ASSERT_EQ(decide(factory), CompilerType::PLUGIN);

    fake.failWith(fake_vcl::kCompilerCreate, VCL_RESULT_ERROR_UNKNOWN);
    auto type = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginPlatform),
                                  ov::Exception,
                                  "VCL compiler loading failed");
    EXPECT_EQ(type, CompilerType::PLUGIN);
}

TEST(CompilerAdapterFactoryTests, GetCompilerExplicitPluginFailuresDoNotPreventLaterResolution) {
    fake_vcl::FakeVcl fake;
    fake.failWith(fake_vcl::kCompilerCreate, VCL_RESULT_ERROR_UNKNOWN);
    const CompilerAdapterFactory factory({}, fake.provider());
    for (int i = 0; i < 2; i++) {
        auto type = CompilerType::PLUGIN;
        OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginPlatform),
                                      ov::Exception,
                                      "VCL compiler loading failed");
        EXPECT_EQ(type, CompilerType::PLUGIN);
    }
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 2u);

    // Explicit PLUGIN failures do not affect later PREFER_PLUGIN resolution, which only loads functions.
    fake.succeed(fake_vcl::kCompilerCreate);
    EXPECT_EQ(decide(factory), CompilerType::PLUGIN);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 2u);
}

TEST(CompilerAdapterFactoryTests, GetCompilerDriverTypeThrowsWithoutInvokingProvider) {
    const CompilerAdapterFactory factory({}, VCLFunctionTableProvider{});
    auto type = CompilerType::DRIVER;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginPlatform),
                                  ov::Exception,
                                  "Could not find an NPU device");
}

TEST(CompilerAdapterFactoryTests, GetCompilerDriverTypeForAnotherPlatformThanTheDeviceThrowsWithoutInvokingProvider) {
    const auto backend =
        std::make_shared<FakeEngineBackend>(std::vector<std::string>{std::string(kDriverOnlyPlatform)});
    const CompilerAdapterFactory factory(
        ov::SoPtr<IEngineBackend>(backend),
        vcl_provider::forbidden("Driver compilation must not request VCL entry points"));
    auto type = CompilerType::DRIVER;

    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginPlatform),
                                  ov::Exception,
                                  "Could not find a valid NPU device");
}

TEST(CompilerAdapterFactoryTests, GetCompilerInvalidCompilerTypeThrowsWithoutInvokingProvider) {
    const CompilerAdapterFactory factory(
        ov::SoPtr<IEngineBackend>{nullptr},
        vcl_provider::forbidden("An invalid compiler type must not request VCL entry points"));
    auto type = static_cast<CompilerType>(999);

    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginPlatform),
                                  ov::Exception,
                                  "Invalid NPU_COMPILER_TYPE");
}

// Offline compilation can target any platform, including the ones that only the driver compiler serves when the
// compilation is online. Without a device the platform is not looked at, so one platform of each kind is enough.
class CompilerAdapterFactoryPlatformTests : public ::testing::TestWithParam<std::string> {};

TEST_P(CompilerAdapterFactoryPlatformTests, DecideCompilerTypeResolvesToPlugin) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());
    EXPECT_EQ(decide(factory, GetParam()), CompilerType::PLUGIN);
}

TEST_P(CompilerAdapterFactoryPlatformTests, GetCompilerPreferPluginCreatesPluginCompiler) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());
    auto type = CompilerType::PREFER_PLUGIN;
    EXPECT_NE(factory.getCompiler(type, GetParam()), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 1u);
}

INSTANTIATE_TEST_SUITE_P(OfflinePlatforms,
                         CompilerAdapterFactoryPlatformTests,
                         ::testing::Values(std::string(kDriverOnlyPlatform), std::string(kPluginPlatform)),
                         [](const testing::TestParamInfo<std::string>& info) {
                             return "NPU" + info.param;
                         });

// A described device (ov::compilation_device_descriptor) of platform kPluginPlatform. Its device ID differs from the
// one of FakeDevice, so the descriptor the compiler receives tells which of the two it was created for.
const IDevice::DeviceProperties kTargetDevice{0x643E, 4, 6};

std::shared_ptr<FakeEngineBackend> backendWith(std::string_view platform) {
    return std::make_shared<FakeEngineBackend>(std::vector<std::string>{std::string(platform)});
}

void expectCompilerCreatedFor(const fake_vcl::FakeVcl& fake, const IDevice::DeviceProperties& expected) {
    ASSERT_EQ(fake.deviceDescs.size(), 1u);
    EXPECT_EQ(fake.deviceDescs.back().deviceID, expected.deviceId);
    EXPECT_EQ(static_cast<uint32_t>(fake.deviceDescs.back().revision), expected.subdeviceId);
    EXPECT_EQ(fake.deviceDescs.back().tileCount, expected.numSlices);
}

TEST(CompilerAdapterFactoryTargetDeviceTests, GetCompilerPreferPluginCreatesPluginCompilerForTheTargetDevice) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());
    auto type = CompilerType::PREFER_PLUGIN;

    EXPECT_NE(factory.getCompiler(type, kPluginPlatform, kTargetDevice), nullptr);

    EXPECT_EQ(type, CompilerType::PLUGIN);
    expectCompilerCreatedFor(fake, kTargetDevice);
}

TEST(CompilerAdapterFactoryTargetDeviceTests, GetCompilerPrefersTheTargetDeviceToTheBackendDevice) {
    fake_vcl::FakeVcl fake;
    // Without a target device this is an online compilation, which would hand the backend device to the compiler
    const CompilerAdapterFactory factory(ov::SoPtr<IEngineBackend>(backendWith(kPluginPlatform)), fake.provider());
    auto type = CompilerType::PLUGIN;

    EXPECT_NE(factory.getCompiler(type, kPluginPlatform, kTargetDevice), nullptr);

    EXPECT_EQ(type, CompilerType::PLUGIN);
    expectCompilerCreatedFor(fake, kTargetDevice);
}

TEST(CompilerAdapterFactoryTargetDeviceTests, PreferPluginIgnoresABackendDeviceServedByTheDriverCompiler) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory(ov::SoPtr<IEngineBackend>(backendWith(kDriverOnlyPlatform)), fake.provider());

    auto decided = CompilerType::PREFER_PLUGIN;
    factory.decideCompilerType(decided, deviceOf(kDriverOnlyPlatform), kPluginPlatform, kTargetDevice);
    EXPECT_EQ(decided, CompilerType::PLUGIN);
    EXPECT_EQ(fake.callCount(fake_vcl::kCompilerCreate), 0u);

    auto type = CompilerType::PREFER_PLUGIN;
    EXPECT_NE(factory.getCompiler(type, kPluginPlatform, kTargetDevice), nullptr);
    EXPECT_EQ(type, CompilerType::PLUGIN);
    expectCompilerCreatedFor(fake, kTargetDevice);
}

TEST(CompilerAdapterFactoryTargetDeviceTests, DriverIsRejectedWithoutInvokingProvider) {
    const CompilerAdapterFactory factory(
        ov::SoPtr<IEngineBackend>(backendWith(kPluginPlatform)),
        vcl_provider::forbidden("A target device with the driver compiler must not request VCL entry points"));

    auto decided = CompilerType::DRIVER;
    OV_EXPECT_THROW_HAS_SUBSTRING(
        factory.decideCompilerType(decided, deviceOf(kPluginPlatform), kPluginPlatform, kTargetDevice),
        ov::Exception,
        "requires the compiler-in-plugin");

    auto type = CompilerType::DRIVER;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginPlatform, kTargetDevice),
                                  ov::Exception,
                                  "requires the compiler-in-plugin");
}

TEST(CompilerAdapterFactoryTargetDeviceTests, PreferPluginDoesNotFallBackToDriverWhenProviderIsUnavailable) {
    // Online, an unavailable provider falls back to the driver compiler of the backend device
    const CompilerAdapterFactory factory(ov::SoPtr<IEngineBackend>(backendWith(kPluginPlatform)),
                                         vcl_provider::unavailable());

    auto decided = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(
        factory.decideCompilerType(decided, deviceOf(kPluginPlatform), kPluginPlatform, kTargetDevice),
        ov::Exception,
        "Failed to load VCL function table");

    auto type = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginPlatform, kTargetDevice),
                                  ov::Exception,
                                  "Failed to load VCL function table");
}

TEST(CompilerAdapterFactoryTargetDeviceTests, ExplicitPluginFailsWhenProviderIsUnavailable) {
    const CompilerAdapterFactory factory(ov::SoPtr<IEngineBackend>(backendWith(kPluginPlatform)),
                                         vcl_provider::unavailable());
    auto type = CompilerType::PLUGIN;

    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, kPluginPlatform, kTargetDevice),
                                  ov::Exception,
                                  "VCL compiler loading failed");
    EXPECT_EQ(type, CompilerType::PLUGIN);
}

// Platforms an online compilation serves with the driver compiler: those of the driver-only devices, and AUTO_DETECT,
// the platform of a device ID the plugin does not know.
class CompilerAdapterFactoryDriverOnlyTargetDeviceTests : public ::testing::TestWithParam<std::string> {
protected:
    // A device of the platform under test
    IDevice::DeviceProperties targetDevice() const {
        return {GetParam() == kDriverOnlyPlatform ? 0x7D1Du : 0x1234u, 4, 2};
    }
};

TEST_P(CompilerAdapterFactoryDriverOnlyTargetDeviceTests, PreferPluginIsRejectedWithoutInvokingProvider) {
    const CompilerAdapterFactory factory(
        {},
        vcl_provider::forbidden("A rejected PREFER_PLUGIN must not request VCL entry points"));
    const auto targetDevice = this->targetDevice();

    auto decided = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.decideCompilerType(decided, nullptr, GetParam(), targetDevice),
                                  ov::Exception,
                                  "uses the driver compiler");

    auto type = CompilerType::PREFER_PLUGIN;
    OV_EXPECT_THROW_HAS_SUBSTRING(factory.getCompiler(type, GetParam(), targetDevice),
                                  ov::Exception,
                                  "uses the driver compiler");
}

TEST_P(CompilerAdapterFactoryDriverOnlyTargetDeviceTests, ExplicitPluginCreatesPluginCompilerForTheTargetDevice) {
    fake_vcl::FakeVcl fake;
    const CompilerAdapterFactory factory({}, fake.provider());
    const auto targetDevice = this->targetDevice();
    auto type = CompilerType::PLUGIN;

    EXPECT_NE(factory.getCompiler(type, GetParam(), targetDevice), nullptr);

    EXPECT_EQ(type, CompilerType::PLUGIN);
    expectCompilerCreatedFor(fake, targetDevice);
}

INSTANTIATE_TEST_SUITE_P(TargetDevicePlatforms,
                         CompilerAdapterFactoryDriverOnlyTargetDeviceTests,
                         ::testing::Values(std::string(kDriverOnlyPlatform),
                                           std::string(ov::intel_npu::Platform::AUTO_DETECT)),
                         [](const testing::TestParamInfo<std::string>& info) {
                             return info.param == ov::intel_npu::Platform::AUTO_DETECT ? std::string("UnknownDevice")
                                                                                       : "NPU" + info.param;
                         });

}  // namespace
