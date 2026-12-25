// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common_test_utils/subgraph_builders/multi_single_conv.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/test_constants.hpp"
#include "intel_npu/common/device_helpers.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/properties.hpp"

// The plugin rules for ov::current_device_descriptor and ov::compilation_device_descriptor that apply before the
// compiler is loaded, so they hold with or without a device and a compiler library.
namespace {

using ov::test::utils::DEVICE_NPU;
using ::testing::HasSubstr;
using ::testing::Not;

// A descriptor of an NPU4000 device, which an online compilation serves with the compiler-in-plugin
const std::string kDescriptor = ::intel_npu::utils::serializeDeviceDescriptor({0x643E, 4, 6});
// A descriptor of an NPU3720 device, which an online compilation serves with the driver compiler
const std::string kDriverOnlyDescriptor = ::intel_npu::utils::serializeDeviceDescriptor({0x7D1D, 4, 2});

std::optional<ov::PropertyName> findSupportedProperty(ov::Core& core, const std::string& name) {
    const auto supportedProperties = core.get_property(DEVICE_NPU, ov::supported_properties);
    const auto it = std::find(supportedProperties.begin(), supportedProperties.end(), name);
    return it == supportedProperties.end() ? std::nullopt : std::optional<ov::PropertyName>(*it);
}

bool hasDevice(ov::Core& core) {
    return !core.get_property(DEVICE_NPU, ov::available_devices).empty();
}

class CompilationDeviceDescriptorTests : public ::testing::Test {
protected:
    ov::Core core;
    std::shared_ptr<ov::Model> model = ov::test::utils::make_multi_single_conv();
};

TEST_F(CompilationDeviceDescriptorTests, CompilationDeviceDescriptorIsPublicAndMutable) {
    const auto property = findSupportedProperty(core, ov::compilation_device_descriptor.name());
    ASSERT_TRUE(property.has_value());
    EXPECT_TRUE(property->is_mutable());
}

TEST_F(CompilationDeviceDescriptorTests, CurrentDeviceDescriptorIsSupportedOnlyWithADevice) {
    const auto property = findSupportedProperty(core, ov::current_device_descriptor.name());

    if (!hasDevice(core)) {
        EXPECT_FALSE(property.has_value());
        OV_EXPECT_THROW_HAS_SUBSTRING(core.get_property(DEVICE_NPU, ov::current_device_descriptor),
                                      ov::Exception,
                                      "Unsupported configuration key");
        return;
    }

    ASSERT_TRUE(property.has_value());
    EXPECT_FALSE(property->is_mutable());
    std::string descriptor;
    OV_ASSERT_NO_THROW(descriptor = core.get_property(DEVICE_NPU, ov::current_device_descriptor));
    // What the device reports is accepted back unchanged
    OV_ASSERT_NO_THROW(core.set_property(DEVICE_NPU, ov::compilation_device_descriptor(descriptor)));
    EXPECT_EQ(core.get_property(DEVICE_NPU, ov::compilation_device_descriptor), descriptor);
}

TEST_F(CompilationDeviceDescriptorTests, CompilationDeviceDescriptorIsEmptyByDefault) {
    EXPECT_EQ(core.get_property(DEVICE_NPU, ov::compilation_device_descriptor), "");
}

TEST_F(CompilationDeviceDescriptorTests, SetDescriptorReadsBackUnchangedAndEmptyResetsIt) {
    OV_ASSERT_NO_THROW(core.set_property(DEVICE_NPU, ov::compilation_device_descriptor(kDescriptor)));
    EXPECT_EQ(core.get_property(DEVICE_NPU, ov::compilation_device_descriptor), kDescriptor);

    OV_ASSERT_NO_THROW(core.set_property(DEVICE_NPU, ov::compilation_device_descriptor("")));
    EXPECT_EQ(core.get_property(DEVICE_NPU, ov::compilation_device_descriptor), "");
}

TEST_F(CompilationDeviceDescriptorTests, SetUnrecognizedDescriptorThrowsAndKeepsTheValue) {
    // Until the plugin is loaded, ov::Core only stores the properties set for it, without the plugin checking them
    OV_ASSERT_NO_THROW(core.get_property(DEVICE_NPU, ov::supported_properties));
    OV_ASSERT_NO_THROW(core.set_property(DEVICE_NPU, ov::compilation_device_descriptor(kDescriptor)));

    OV_EXPECT_THROW_HAS_SUBSTRING(
        core.set_property(DEVICE_NPU, ov::compilation_device_descriptor("not a device descriptor")),
        ov::Exception,
        "Unrecognized device descriptor");
    EXPECT_EQ(core.get_property(DEVICE_NPU, ov::compilation_device_descriptor), kDescriptor);
}

TEST_F(CompilationDeviceDescriptorTests, CompileWithUnrecognizedDescriptorThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(
        core.compile_model(model, DEVICE_NPU, ov::compilation_device_descriptor(kDescriptor + " ")),
        ov::Exception,
        "Unrecognized device descriptor");
}

TEST_F(CompilationDeviceDescriptorTests, CompileWithDescriptorAndPlatformThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(
        core.compile_model(model,
                           DEVICE_NPU,
                           ov::compilation_device_descriptor(kDescriptor),
                           ov::intel_npu::platform(std::string(ov::intel_npu::Platform::NPU4000))),
        ov::Exception,
        "cannot be combined");
}

TEST_F(CompilationDeviceDescriptorTests, CompileWithDescriptorThrowsWhenPlatformWasSetOnThePlugin) {
    try {
        core.set_property(DEVICE_NPU, ov::intel_npu::platform(std::string(ov::intel_npu::Platform::NPU4000)));
    } catch (const ov::Exception&) {
        // NPU_PLATFORM is a compiler option: it can be set only when a compiler is available
        GTEST_SKIP() << "NPU_PLATFORM cannot be set without a compiler";
    }
    OV_EXPECT_THROW_HAS_SUBSTRING(core.compile_model(model, DEVICE_NPU, ov::compilation_device_descriptor(kDescriptor)),
                                  ov::Exception,
                                  "cannot be combined");

    core.set_property(DEVICE_NPU, ov::compilation_device_descriptor(kDescriptor));
    OV_EXPECT_THROW_HAS_SUBSTRING(core.compile_model(model, DEVICE_NPU), ov::Exception, "cannot be combined");
}

TEST_F(CompilationDeviceDescriptorTests, CompileWithDescriptorAcceptsAutoDetectPlatform) {
    // The compilation may still fail later, e.g. without a compiler library, but not because of the platform
    try {
        core.compile_model(model,
                           DEVICE_NPU,
                           ov::compilation_device_descriptor(kDescriptor),
                           ov::intel_npu::platform(std::string(ov::intel_npu::Platform::AUTO_DETECT)));
    } catch (const ov::Exception& ex) {
        EXPECT_THAT(ex.what(), Not(HasSubstr("cannot be combined")));
    }
}

TEST_F(CompilationDeviceDescriptorTests, CompileWithDescriptorAndDriverCompilerThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(core.compile_model(model,
                                                     DEVICE_NPU,
                                                     ov::compilation_device_descriptor(kDescriptor),
                                                     ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)),
                                  ov::Exception,
                                  "not for a device given by");
}

TEST_F(CompilationDeviceDescriptorTests, CompileForDriverOnlyDeviceWithPreferPluginThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(
        core.compile_model(model,
                           DEVICE_NPU,
                           ov::compilation_device_descriptor(kDriverOnlyDescriptor),
                           ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PREFER_PLUGIN)),
        ov::Exception,
        "uses the driver compiler");
}

TEST_F(CompilationDeviceDescriptorTests, PropertyQueriesWithDescriptorAndDriverCompilerListNoCompilerVersion) {
    // The driver compiler cannot compile for a descriptor, so no compiler version is reported, even when a device
    // with its driver compiler is present
    if (!hasDevice(core)) {
        GTEST_SKIP() << "Without a device, the driver compiler reports no compiler version anyway";
    }
    const auto supportedProperties =
        core.get_property(DEVICE_NPU,
                          ov::supported_properties,
                          {ov::compilation_device_descriptor(kDescriptor),
                           ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)});
    EXPECT_EQ(std::find(supportedProperties.begin(), supportedProperties.end(), ov::intel_npu::compiler_version.name()),
              supportedProperties.end());
}

TEST_F(CompilationDeviceDescriptorTests, QueryWithDescriptorAndPlatformThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(
        core.query_model(model,
                         DEVICE_NPU,
                         {ov::compilation_device_descriptor(kDescriptor),
                          ov::intel_npu::platform(std::string(ov::intel_npu::Platform::NPU4000))}),
        ov::Exception,
        "cannot be combined");
}

}  // namespace
