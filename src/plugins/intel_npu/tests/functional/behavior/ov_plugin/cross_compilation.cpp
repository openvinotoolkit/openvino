// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <functional>
#include <mutex>
#include <string>
#include <string_view>

#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "common_test_utils/subgraph_builders/multi_single_conv.hpp"
#include "intel_npu/common/npu.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"
#include "zero_backend.hpp"

namespace ov {
namespace test {
namespace behavior {

using CrossCompilationParams = std::tuple<std::string, ov::AnyMap>;

class CrossCompilationNPU : public OVPluginTestBase, public testing::WithParamInterface<CrossCompilationParams> {
public:
    void SetUp() override {
        SKIP_IF_CURRENT_TEST_IS_DISABLED();
        std::tie(target_device, config) = this->GetParam();

        model = ov::test::utils::make_multi_single_conv();

        APIBaseTest::SetUp();
    }

    static std::string getTestCaseName(const testing::TestParamInfo<CrossCompilationParams>& obj) {
        std::string target_device;
        ov::AnyMap config;
        std::tie(target_device, config) = obj.param;
        std::ostringstream result;
        result << "targetDevice=" << target_device << "_";

        if (!config.empty()) {
            for (auto& configItem : config) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
            }
        }
        return result.str();
    }

    void TearDown() override {
        APIBaseTest::TearDown();
    }

protected:
    ov::Core core;
    ov::AnyMap config;
    std::shared_ptr<ov::Model> model;
};

TEST_P(CrossCompilationNPU, CrossCompilationTest) {
    auto backend = std::make_shared<::intel_npu::ZeroEngineBackend>();
    auto device_platform = backend->getDevice()->getName();
    auto target_platform = config[ov::intel_npu::platform.name()].as<std::string>();

    if (device_platform == target_platform) {
        GTEST_SKIP() << "Device platform matches target platform.";
    }

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, config));

    ov::intel_npu::CompilerType compiler_type = ov::intel_npu::CompilerType::PREFER_PLUGIN;
    OV_ASSERT_NO_THROW(
        compiler_type =
            compiledModel.get_property(ov::intel_npu::compiler_type.name()).as<ov::intel_npu::CompilerType>());

    if (target_platform == ov::intel_npu::Platform::AUTO_DETECT &&
        (device_platform == ov::intel_npu::Platform::NPU3720 ||
         device_platform == ov::intel_npu::Platform::AUTO_DETECT)) {
        EXPECT_EQ(compiler_type, ov::intel_npu::CompilerType::DRIVER);
    } else {
        EXPECT_EQ(compiler_type, ov::intel_npu::CompilerType::PLUGIN);
    }
}

TEST_P(CrossCompilationNPU, OnlineCompilationTest) {
    auto backend = std::make_shared<::intel_npu::ZeroEngineBackend>();
    auto device_platform = backend->getDevice()->getName();
    auto target_platform = config[ov::intel_npu::platform.name()].as<std::string>();

    if (device_platform != target_platform && target_platform != ov::intel_npu::Platform::AUTO_DETECT) {
        GTEST_SKIP() << "Device platform does not match target platform.";
    }

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, config));

    ov::intel_npu::CompilerType compiler_type = ov::intel_npu::CompilerType::PREFER_PLUGIN;
    OV_ASSERT_NO_THROW(
        compiler_type =
            compiledModel.get_property(ov::intel_npu::compiler_type.name()).as<ov::intel_npu::CompilerType>());

    if (target_platform == ov::intel_npu::Platform::NPU3720 ||
        (target_platform == ov::intel_npu::Platform::AUTO_DETECT &&
         (device_platform == ov::intel_npu::Platform::NPU3720 ||
          device_platform == ov::intel_npu::Platform::AUTO_DETECT))) {
        EXPECT_EQ(compiler_type, ov::intel_npu::CompilerType::DRIVER);
    } else {
        EXPECT_EQ(compiler_type, ov::intel_npu::CompilerType::PLUGIN);
    }
}

// Offline compilation, for a platform other than the device's, is done only by the compiler-in-plugin
TEST_P(CrossCompilationNPU, OfflineCompilationRejectsDriverCompiler) {
    auto backend = std::make_shared<::intel_npu::ZeroEngineBackend>();
    auto device_platform = backend->getDevice()->getName();
    auto target_platform = config[ov::intel_npu::platform.name()].as<std::string>();

    if (target_platform == ov::intel_npu::Platform::AUTO_DETECT || target_platform == device_platform) {
        GTEST_SKIP() << "Online compilation.";
    }

    config[ov::intel_npu::compiler_type.name()] = ov::intel_npu::CompilerType::DRIVER;
    OV_EXPECT_THROW_HAS_SUBSTRING(core.compile_model(model, target_device, config),
                                  ov::Exception,
                                  "The driver compiler can only compile for the NPU device present in the system");
}

// Online compilation, for the device's platform, is accepted by the driver compiler
TEST_P(CrossCompilationNPU, OnlineCompilationAcceptsDriverCompiler) {
    auto backend = std::make_shared<::intel_npu::ZeroEngineBackend>();
    auto device_platform = backend->getDevice()->getName();
    auto target_platform = config[ov::intel_npu::platform.name()].as<std::string>();

    if (target_platform != ov::intel_npu::Platform::AUTO_DETECT && target_platform != device_platform) {
        GTEST_SKIP() << "Offline compilation for another platform.";
    }

    config[ov::intel_npu::compiler_type.name()] = ov::intel_npu::CompilerType::DRIVER;
    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, target_device, config));
    EXPECT_EQ(compiledModel.get_property(ov::intel_npu::compiler_type), ov::intel_npu::CompilerType::DRIVER);
}

// The compiler-in-plugin gets the device descriptor for online compilation, and is created without device data for
// offline compilation
TEST_P(CrossCompilationNPU, PluginCompilerGetsDeviceDataOnlyOnline) {
    auto backend = std::make_shared<::intel_npu::ZeroEngineBackend>();
    auto device_platform = backend->getDevice()->getName();
    auto target_platform = config[ov::intel_npu::platform.name()].as<std::string>();
    const bool online = target_platform == ov::intel_npu::Platform::AUTO_DETECT || target_platform == device_platform;

    if (online && device_platform == ov::intel_npu::Platform::AUTO_DETECT) {
        GTEST_SKIP() << "The compiler-in-plugin may not support a device with an unpublished name.";
    }

    std::string logs;
    std::mutex logs_mutex;
    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg).push_back('\n');
    };

    config[ov::intel_npu::compiler_type.name()] = ov::intel_npu::CompilerType::PLUGIN;
    // Raise the plugin's own logger through the compile config: in shared builds, a LoggerLevelGuard only reaches
    // the test binary's copy of the logger
    config[ov::log::level.name()] = ov::log::Level::DEBUG;
    // Keep the compiler quiet: it would otherwise inherit the plugin's DEBUG level
    config[ov::intel_npu::compile_log_level.name()] = ov::log::Level::ERR;
    {
        ov::test::utils::LogCallbackGuard log_callback_guard(log_cb);
        OV_ASSERT_NO_THROW(core.compile_model(model, target_device, config));
    }

    EXPECT_EQ(logs.find("Device description is provided") != std::string::npos, online);
    EXPECT_EQ(logs.find("Creating the compiler-in-plugin without device data") != std::string::npos, !online);
}

const std::vector<ov::AnyMap> config = {{ov::intel_npu::platform(ov::intel_npu::Platform::AUTO_DETECT)},
                                        {ov::intel_npu::platform(ov::intel_npu::Platform::NPU3720)},
                                        {ov::intel_npu::platform(ov::intel_npu::Platform::NPU4000)},
                                        {ov::intel_npu::platform(ov::intel_npu::Platform::NPU5010)},
                                        {ov::intel_npu::platform(ov::intel_npu::Platform::NPU5020)},
                                        {ov::intel_npu::platform(ov::intel_npu::Platform::NPU6010)}};

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTests,
                         CrossCompilationNPU,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(config)),
                         ov::test::utils::appendPlatformTypeTestName<CrossCompilationNPU>);

}  // namespace behavior
}  // namespace test
}  // namespace ov
