// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "common_test_utils/subgraph_builders/multi_single_conv.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "common_test_utils/test_constants.hpp"
#include "compiler_impl.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "intel_npu/utils/vcl/vcl_api.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "zero_backend.hpp"

using namespace ov::intel_npu;
using namespace ov::test::utils;

class OfflineCompilationUnitTests : public ::testing::TestWithParam<ov::AnyMap> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<ParamType>& info) {
        std::string result;
        for (const auto& [key, value] : info.param) {
            result += value.as<std::string>();
        }
        return result;
    }

protected:
    void SetUp() override {
        config = GetParam();
        std::vector<std::string> availableDevices = core.get_available_devices();
        auto it = std::find(availableDevices.begin(), availableDevices.end(), DEVICE_NPU);
        ASSERT_TRUE(it == availableDevices.end());
    }

    ov::Core core;
    ov::AnyMap config;
};

TEST_P(OfflineCompilationUnitTests, CompileWithCiPWhenDriverNotInstalledSetProperty) {
    core.set_property(DEVICE_NPU, config);
    std::shared_ptr<ov::Model> model = ov::test::utils::make_multi_single_conv();
    OV_ASSERT_NO_THROW(core.compile_model(model, DEVICE_NPU));
}

TEST_P(OfflineCompilationUnitTests, CompileWithCiPWhenDriverNotInstalled) {
    std::shared_ptr<ov::Model> model = ov::test::utils::make_multi_single_conv();
    OV_ASSERT_NO_THROW(core.compile_model(model, DEVICE_NPU, config));
}

TEST_P(OfflineCompilationUnitTests, ExpectThrowWhenCreateInferRequestWhenDriverNotInstalled) {
    std::shared_ptr<ov::Model> model = ov::test::utils::make_multi_single_conv();
    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, DEVICE_NPU, config));
    OV_EXPECT_THROW_HAS_SUBSTRING(compiledModel.create_infer_request(),
                                  ov::Exception,
                                  "No available devices. Failed to create infer request!");
}

TEST_P(OfflineCompilationUnitTests, ReadMaxTilesAndExpectThrow) {
    core.set_property(DEVICE_NPU, config);
    OV_EXPECT_THROW_HAS_SUBSTRING(core.get_property(DEVICE_NPU, ov::intel_npu::max_tiles),
                                ov::Exception,
                                "Unsupported configuration key");
}

TEST_P(OfflineCompilationUnitTests, ReadSupportedPropertiesMaxTilesNotPresent) {
    core.set_property(DEVICE_NPU, config);
    std::vector<ov::PropertyName> supportedProperties;
    OV_ASSERT_NO_THROW(supportedProperties = core.get_property(DEVICE_NPU, ov::supported_properties));
    ASSERT_TRUE(std::find(supportedProperties.begin(),
                          supportedProperties.end(),
                          ov::intel_npu::max_tiles.name()) == supportedProperties.end());
}

TEST_P(OfflineCompilationUnitTests, ReadSupportedPropertiesRuntimeRequirementsPresent) {
    std::shared_ptr<ov::Model> model = ov::test::utils::make_multi_single_conv();
    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, DEVICE_NPU, config));
    std::vector<ov::PropertyName> supportedProperties;
    OV_ASSERT_NO_THROW(supportedProperties = compiledModel.get_property(ov::supported_properties));
    ASSERT_TRUE(std::find(supportedProperties.begin(),
                          supportedProperties.end(),
                          ov::runtime_requirements.name()) != supportedProperties.end());
}

TEST_P(OfflineCompilationUnitTests, ReadRuntimeRequirementsOffline) {
    std::shared_ptr<ov::Model> model = ov::test::utils::make_multi_single_conv();
    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, DEVICE_NPU, config));
    std::string requirements;
    OV_ASSERT_NO_THROW(requirements = compiledModel.get_property(ov::runtime_requirements));
    ASSERT_FALSE(requirements.empty());
}

TEST_P(OfflineCompilationUnitTests, CompatibilityCheckNotSupportedOffline) {
    core.set_property(DEVICE_NPU, config);
    std::vector<ov::PropertyName> supportedProperties;
    OV_ASSERT_NO_THROW(supportedProperties = core.get_property(DEVICE_NPU, ov::supported_properties));
    ASSERT_TRUE(std::find(supportedProperties.begin(),
                          supportedProperties.end(),
                          ov::compatibility_check.name()) == supportedProperties.end());
}

INSTANTIATE_TEST_SUITE_P(
    OfflineCompilationPlatforms,
    OfflineCompilationUnitTests,
    ::testing::Values(ov::AnyMap{{ov::intel_npu::platform.name(), ov::intel_npu::Platform::NPU5010}},
                      ov::AnyMap{{ov::intel_npu::platform.name(), ov::intel_npu::Platform::NPU5020}}),
    OfflineCompilationUnitTests::getTestCaseName);

// Offline compilation targets (ov::offline_compilation_targets / ov::compilation_target), served by the real
// compiler-in-plugin library. They do not need a device, and a device being present must not change the result.
class CompilationTargetUnitTests : public ::testing::Test {
protected:
    std::vector<std::string> getTargets() {
        return core.get_property(DEVICE_NPU, ov::offline_compilation_targets);
    }

    ov::Core core;
    std::shared_ptr<ov::Model> model = ov::test::utils::make_multi_single_conv();
};

TEST_F(CompilationTargetUnitTests, OfflineCompilationTargetsIsSupportedProperty) {
    std::vector<ov::PropertyName> supportedProperties;
    OV_ASSERT_NO_THROW(supportedProperties = core.get_property(DEVICE_NPU, ov::supported_properties));
    for (const auto& name : {ov::offline_compilation_targets.name(), ov::compilation_target.name()}) {
        ASSERT_TRUE(std::find(supportedProperties.begin(), supportedProperties.end(), name) !=
                    supportedProperties.end())
            << name;
    }
}

// An empty list means the loaded compiler library does not export the vclCompilationTargets* entry points,
// i.e. the CiP is too old (or was not found).
TEST_F(CompilationTargetUnitTests, CiPListsOfflineCompilationTargets) {
    std::vector<std::string> targets;
    OV_ASSERT_NO_THROW(targets = getTargets());
    ASSERT_FALSE(targets.empty());
    for (const auto& target : targets) {
        EXPECT_FALSE(target.empty());
    }
}

TEST_F(CompilationTargetUnitTests, OfflineCompilationTargetsRejectsArguments) {
    ASSERT_ANY_THROW(core.get_property(DEVICE_NPU, ov::offline_compilation_targets.name(), ov::AnyMap{{"FOO", "bar"}}));
}

TEST_F(CompilationTargetUnitTests, CompileAndExportForEveryTarget) {
    const auto targets = getTargets();
    ASSERT_FALSE(targets.empty());
    for (const auto& target : targets) {
        SCOPED_TRACE(target);
        ov::CompiledModel compiledModel;
        OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, DEVICE_NPU, ov::compilation_target(target)));

        std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
        OV_ASSERT_NO_THROW(compiledModel.export_model(blob));
        ASSERT_GT(blob.str().size(), 0u);

        std::string requirements;
        OV_ASSERT_NO_THROW(requirements = compiledModel.get_property(ov::runtime_requirements));
        ASSERT_FALSE(requirements.empty());
    }
}

// Big picture: a target resolves to N config bundles, and one blob is compiled per bundle and exported together in a
// single artifact. The test is deliberately independent of how the artifact stores the blobs (the HSM layout, section
// kinds, ...): N comes straight from the compiler, and the artifact is only observed through its size.
// The section-level checks of the variants belong to hsm_format/schedule_variants.cpp.
TEST_F(CompilationTargetUnitTests, ExportedArtifactHoldsOneBlobPerConfigBundle) {
    const auto targets = getTargets();
    ASSERT_FALSE(targets.empty());

    // The compiler is asked directly, with no device and no plugin in between, which bundles a target needs.
    auto vclLoader = std::make_shared<::intel_npu::VCLLoader>();
    ::intel_npu::VCLCompilerImpl compiler(vclLoader->sharedFunctions(), std::nullopt);

    const auto exportedSize = [](ov::CompiledModel& compiledModel) {
        std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
        compiledModel.export_model(blob);
        return blob.str().size();
    };

    for (const auto& target : targets) {
        SCOPED_TRACE(target);

        auto optionsDesc = std::make_shared<::intel_npu::OptionsDesc>();
        optionsDesc->add<::intel_npu::PLATFORM>();
        ::intel_npu::Config config(optionsDesc);
        config.update(ov::intel_npu::platform.name(), target);

        std::vector<std::string> bundles;
        OV_ASSERT_NO_THROW(bundles = compiler.resolve_compilation_target_bundles(config));
        ASSERT_FALSE(bundles.empty());
        const size_t bundleCount = bundles.size();

        // Reference: the platform alone compiles a single blob, whatever the number of bundles of its target.
        ov::CompiledModel singleBlobModel;
        OV_ASSERT_NO_THROW(singleBlobModel = core.compile_model(model, DEVICE_NPU, ov::intel_npu::platform(target)));
        size_t singleBlobSize = 0;
        OV_ASSERT_NO_THROW(singleBlobSize = exportedSize(singleBlobModel));
        ASSERT_GT(singleBlobSize, 0u);

        ov::CompiledModel targetModel;
        OV_ASSERT_NO_THROW(targetModel = core.compile_model(model, DEVICE_NPU, ov::compilation_target(target)));
        size_t targetSize = 0;
        OV_ASSERT_NO_THROW(targetSize = exportedSize(targetModel));

        std::cout << "[ INFO     ] target " << target << ": " << bundleCount << " bundle(s), artifact " << targetSize
                  << " bytes, single blob " << singleBlobSize << " bytes" << std::endl;

        // Whatever the number of bundles, the artifact holds at least a full blob. The slack covers the differences
        // in the artifact's own bookkeeping.
        EXPECT_GE(targetSize, singleBlobSize - singleBlobSize / 10);
        if (bundleCount > 1) {
            // More bundles than one: the other blobs are in the artifact too, so it is bigger than a single blob.
            EXPECT_GT(targetSize, singleBlobSize) << bundleCount << " bundles, but the artifact holds a single blob";
        }
    }
}

TEST_F(CompilationTargetUnitTests, CompileWithTargetSetOnPlugin) {
    const auto targets = getTargets();
    ASSERT_FALSE(targets.empty());
    OV_ASSERT_NO_THROW(core.set_property(DEVICE_NPU, ov::compilation_target(targets.front())));
    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, DEVICE_NPU));
    std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
    OV_ASSERT_NO_THROW(compiledModel.export_model(blob));
    ASSERT_GT(blob.str().size(), 0u);
}

TEST_F(CompilationTargetUnitTests, CompilationTargetMatchesExplicitPlatform) {
    const auto targets = getTargets();
    ASSERT_FALSE(targets.empty());
    OV_ASSERT_NO_THROW(core.compile_model(model,
                                          DEVICE_NPU,
                                          ov::AnyMap{{ov::compilation_target.name(), targets.front()},
                                                     {ov::intel_npu::platform.name(), targets.front()}}));
}

TEST_F(CompilationTargetUnitTests, EmptyTargetOverridesTargetSetOnPlugin) {
    const auto targets = getTargets();
    ASSERT_FALSE(targets.empty());
    OV_ASSERT_NO_THROW(core.set_property(DEVICE_NPU, ov::compilation_target(targets.front())));
    // "" means no target for this call: the explicit platform alone drives the compilation.
    OV_ASSERT_NO_THROW(core.compile_model(model,
                                          DEVICE_NPU,
                                          ov::AnyMap{{ov::compilation_target.name(), ""},
                                                     {ov::intel_npu::platform.name(), targets.front()}}));
}

TEST_F(CompilationTargetUnitTests, ClearingTargetOnPluginWithEmptyValue) {
    const auto targets = getTargets();
    ASSERT_FALSE(targets.empty());
    OV_ASSERT_NO_THROW(core.set_property(DEVICE_NPU, ov::compilation_target(targets.front())));
    OV_ASSERT_NO_THROW(core.set_property(DEVICE_NPU, ov::compilation_target("")));
    std::string target;
    OV_ASSERT_NO_THROW(target = core.get_property(DEVICE_NPU, ov::compilation_target));
    ASSERT_TRUE(target.empty());
}

TEST_F(CompilationTargetUnitTests, ConflictingExplicitPlatformThrows) {
    const auto targets = getTargets();
    ASSERT_FALSE(targets.empty());
    const std::string other = ov::intel_npu::Platform::standardize(targets.front()) ==
                                      std::string(ov::intel_npu::Platform::NPU5010)
                                  ? std::string(ov::intel_npu::Platform::NPU5020)
                                  : std::string(ov::intel_npu::Platform::NPU5010);
    OV_EXPECT_THROW_HAS_SUBSTRING(core.compile_model(model,
                                                     DEVICE_NPU,
                                                     ov::AnyMap{{ov::compilation_target.name(), targets.front()},
                                                                {ov::intel_npu::platform.name(), other}}),
                                  ov::Exception,
                                  "conflicts with the explicit");
}

TEST_F(CompilationTargetUnitTests, AutoDetectTargetThrows) {
    OV_EXPECT_THROW_HAS_SUBSTRING(
        core.compile_model(model, DEVICE_NPU, ov::compilation_target(std::string(ov::intel_npu::Platform::AUTO_DETECT))),
        ov::Exception,
        "Invalid ov::compilation_target");
}

TEST_F(CompilationTargetUnitTests, UnknownTargetThrows) {
    ASSERT_ANY_THROW(core.compile_model(model, DEVICE_NPU, ov::compilation_target("NPU_does_not_exist")));
}

TEST_F(CompilationTargetUnitTests, DriverCompilerWithTargetThrows) {
    const auto targets = getTargets();
    ASSERT_FALSE(targets.empty());
    OV_EXPECT_THROW_HAS_SUBSTRING(
        core.compile_model(model,
                           DEVICE_NPU,
                           ov::AnyMap{{ov::compilation_target.name(), targets.front()},
                                      {ov::intel_npu::compiler_type.name(), ov::intel_npu::CompilerType::DRIVER}}),
        ov::Exception,
        "requires the plugin compiler");
}

using UnavailableDeviceTests = ::testing::Test;

TEST_F(UnavailableDeviceTests, GetDeviceNotAvailable) {
    ov::Core core;
    OV_ASSERT_NO_THROW(
        core.set_property("NPU", {{ov::intel_npu::compiler_type.name(), ov::intel_npu::CompilerType::DRIVER}}));

    std::shared_ptr<intel_npu::ZeroEngineBackend> backend;
    ASSERT_ANY_THROW(backend = std::make_shared<intel_npu::ZeroEngineBackend>());
}
