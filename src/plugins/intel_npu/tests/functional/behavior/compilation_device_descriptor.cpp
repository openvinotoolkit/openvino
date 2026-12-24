// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "common/functions.hpp"
#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/file_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/runtime/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"

// Compilation for the descriptor of the local device, which the tests compare with an on-device compilation. They
// need a device to read that descriptor from and are skipped otherwise.
namespace {

constexpr std::string_view NO_DEVICE_MESSAGE = "No device to read a descriptor from";

class CompilationDeviceDescriptorNPU : public ov::test::behavior::OVPluginTestBase,
                                       public testing::WithParamInterface<std::tuple<std::string, ov::AnyMap>> {
public:
    void SetUp() override {
        std::tie(target_device, configuration) = GetParam();
        OVPluginTestBase::SetUp();
    }

    static std::string getTestCaseName(const testing::TestParamInfo<std::tuple<std::string, ov::AnyMap>>& obj) {
        std::string targetDevice;
        ov::AnyMap configuration;
        std::tie(targetDevice, configuration) = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '.');
        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        for (auto& configItem : configuration) {
            result << "configItem=" << configItem.first << "_";
            configItem.second.print(result);
        }
        return result.str();
    }

protected:
    // The descriptor of the local device, or std::nullopt when there is no device to read it from
    std::optional<std::string> localDescriptor() const {
        const auto supportedProperties = core->get_property(target_device, ov::supported_properties);
        if (std::find(supportedProperties.begin(), supportedProperties.end(), ov::current_device_descriptor.name()) ==
            supportedProperties.end()) {
            return std::nullopt;
        }
        return core->get_property(target_device, ov::current_device_descriptor);
    }

    // The configuration of the test, compiling for `descriptor`
    ov::AnyMap configFor(const std::string& descriptor) const {
        auto config = configuration;
        config[ov::compilation_device_descriptor.name()] = descriptor;
        return config;
    }

    // Not const: ov::CompiledModel::export_model() is not
    static std::string exportOf(ov::CompiledModel& compiledModel) {
        std::stringstream blobStream;
        compiledModel.export_model(blobStream);
        return blobStream.str();
    }

    ov::AnyMap configuration;
    std::shared_ptr<ov::Core> core = ov::test::utils::PluginCache::get().core();
};

// The promise of ov::compilation_device_descriptor: the blob is the one an on-device compilation with the same other
// properties gives
TEST_P(CompilationDeviceDescriptorNPU, GivesTheSameBlobAsAnOnDeviceCompilation) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED() {
        const auto descriptor = localDescriptor();
        if (!descriptor.has_value()) {
            GTEST_SKIP() << NO_DEVICE_MESSAGE;
        }
        const auto model = buildSingleLayerSoftMaxNetwork();

        ov::CompiledModel onDevice;
        OV_ASSERT_NO_THROW(onDevice = core->compile_model(model, target_device, configuration));
        ov::CompiledModel described;
        OV_ASSERT_NO_THROW(described = core->compile_model(model, target_device, configFor(descriptor.value())));

        std::string onDeviceBlob;
        std::string describedBlob;
        OV_ASSERT_NO_THROW(onDeviceBlob = exportOf(onDevice));
        OV_ASSERT_NO_THROW(describedBlob = exportOf(described));
        ASSERT_GT(onDeviceBlob.size(), 0u);
        EXPECT_EQ(describedBlob.size(), onDeviceBlob.size());
        EXPECT_TRUE(describedBlob == onDeviceBlob) << "The exported blobs differ";
    }
}

// The blob compiled for the descriptor of the local device is imported and runs on that device
TEST_P(CompilationDeviceDescriptorNPU, BlobImportsAndRunsOnTheDescribedDevice) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED() {
        const auto descriptor = localDescriptor();
        if (!descriptor.has_value()) {
            GTEST_SKIP() << NO_DEVICE_MESSAGE;
        }
        const auto model = buildSingleLayerSoftMaxNetwork();

        std::stringstream blobStream;
        {
            ov::CompiledModel described;
            OV_ASSERT_NO_THROW(described = core->compile_model(model, target_device, configFor(descriptor.value())));
            OV_ASSERT_NO_THROW(described.export_model(blobStream));
        }

        ov::CompiledModel imported;
        OV_ASSERT_NO_THROW(imported = core->import_model(blobStream, target_device));
        ov::InferRequest inferRequest;
        OV_ASSERT_NO_THROW(inferRequest = imported.create_infer_request());
        OV_ASSERT_NO_THROW(inferRequest.infer());
    }
}

// A model compiled for a descriptor is not bound to the local device, even when that is the described device. It
// carries ov::runtime_requirements, which the described device accepts before an import.
TEST_P(CompilationDeviceDescriptorNPU, CompiledModelIsMeantForExport) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED() {
        const auto descriptor = localDescriptor();
        if (!descriptor.has_value()) {
            GTEST_SKIP() << NO_DEVICE_MESSAGE;
        }
        const auto model = buildSingleLayerSoftMaxNetwork();

        ov::CompiledModel described;
        OV_ASSERT_NO_THROW(described = core->compile_model(model, target_device, configFor(descriptor.value())));
        OV_EXPECT_THROW_HAS_SUBSTRING(described.create_infer_request(), ov::Exception, "No available devices");

        std::string requirements;
        OV_ASSERT_NO_THROW(requirements = described.get_property(ov::runtime_requirements));
        EXPECT_FALSE(requirements.empty());
        ov::CompatibilityCheck compatibility = ov::CompatibilityCheck::NOT_APPLICABLE;
        OV_ASSERT_NO_THROW(compatibility =
                               core->get_property(target_device,
                                                  ov::compatibility_check,
                                                  ov::AnyMap{{ov::runtime_requirements.name(), requirements}}));
        EXPECT_EQ(compatibility, ov::CompatibilityCheck::SUPPORTED);
    }
}

// ov::compilation_device_descriptor is part of the compiled model cache key: two descriptors give two cache entries
TEST_P(CompilationDeviceDescriptorNPU, DescriptorsGetSeparateCacheEntries) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED() {
        const auto descriptor = localDescriptor();
        if (!descriptor.has_value()) {
            GTEST_SKIP() << NO_DEVICE_MESSAGE;
        }
        const auto model = buildSingleLayerSoftMaxNetwork();

        // A second descriptor: the local device with another number of tiles. Built from the form the plugin writes,
        // "device=0x<hex>,tiles=<dec>,stepping=<dec>".
        constexpr std::string_view TILES_KEY = ",tiles=";
        const auto tilesKeyPos = descriptor->find(TILES_KEY);
        ASSERT_NE(tilesKeyPos, std::string::npos);
        const auto tilesPos = tilesKeyPos + TILES_KEY.size();
        const auto tilesEnd = descriptor->find(',', tilesPos);
        ASSERT_NE(tilesEnd, std::string::npos);
        const auto tiles = std::stoul(descriptor->substr(tilesPos, tilesEnd - tilesPos));
        const auto otherDescriptor = descriptor->substr(0, tilesPos) +
                                     std::to_string(tiles > 1 ? tiles - 1 : tiles + 1) + descriptor->substr(tilesEnd);

        const std::string cacheDir = ov::test::utils::generateTestFilePrefix() + "_device_descriptor_cache";
        struct CacheDirRemover {
            std::string path;
            ~CacheDirRemover() {
                ov::test::utils::removeFilesWithExt<ov::test::opt::FORCE>(path, "blob");
                ov::test::utils::removeDir(path);
            }
        } cacheDirRemover{cacheDir};

        // A separate ov::Core, so that the cache directory does not reach the other tests
        ov::Core cacheCore;
        auto config = configFor(descriptor.value());
        config[ov::cache_dir.name()] = cacheDir;
        OV_ASSERT_NO_THROW(cacheCore.compile_model(model, target_device, config));
        config[ov::compilation_device_descriptor.name()] = otherDescriptor;
        OV_ASSERT_NO_THROW(cacheCore.compile_model(model, target_device, config));

        EXPECT_EQ(ov::test::utils::listFilesWithExt(cacheDir, "blob").size(), 2u);
    }
}

// A failed compilation for a descriptor leaves nothing behind: the same ov::Core then compiles for a valid descriptor.
TEST_P(CompilationDeviceDescriptorNPU, FailureForAnUnsupportedDeviceDoesNotAffectTheNextCompilation) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED() {
        const auto descriptor = localDescriptor();
        if (!descriptor.has_value()) {
            GTEST_SKIP() << NO_DEVICE_MESSAGE;
        }
        const auto model = buildSingleLayerSoftMaxNetwork();

        // The plugin accepts this text, as it has the form the plugin writes, but no NPU has this device ID, so the
        // compiler rejects it
        const std::string unsupportedDescriptor = "device=0xffff,tiles=1,stepping=0";
        EXPECT_ANY_THROW(core->compile_model(model, target_device, configFor(unsupportedDescriptor)));

        ov::CompiledModel compiledModel;
        OV_ASSERT_NO_THROW(compiledModel = core->compile_model(model, target_device, configFor(descriptor.value())));
        std::string blob;
        OV_ASSERT_NO_THROW(blob = exportOf(compiledModel));
        EXPECT_GT(blob.size(), 0u);
    }
}

// PLUGIN, as only the compiler-in-plugin compiles for a descriptor, and PREFER_PLUGIN rejects the descriptors of the
// devices an on-device compilation serves with the driver compiler. The on-device compilations use it as well, so that
// both sides use the same compiler.
const std::vector<ov::AnyMap> configs = {{{ov::intel_npu::compiler_type.name(), "PLUGIN"}}};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         CompilationDeviceDescriptorNPU,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configs)),
                         CompilationDeviceDescriptorNPU::getTestCaseName);

}  // namespace
