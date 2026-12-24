// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock-matchers.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <random>
#include <thread>
#include <vector>

#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "compiler_option_support_helper.hpp"
#include "functional_test_utils/ov_plugin_cache.hpp"
#include "intel_npu/common/command_queue_params.hpp"
#include "intel_npu/common/compiler_adapter_factory.hpp"
#include "intel_npu/common/device_helpers.hpp"
#include "intel_npu/common/igraph.hpp"
#include "intel_npu/common/npu.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "intel_npu/npuw_private_properties.hpp"
#include "intel_npu/utils/vcl/vcl_api.hpp"
#include "openvino/core/any.hpp"
#include "openvino/core/log.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "openvino/util/codec_xor.hpp"
#include "plugin_property_manager.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"
#include "zero_backend.hpp"

using ::testing::AllOf;
using ::testing::HasSubstr;

using ConfigParams = std::tuple<std::string,   // Device name
                                std::string>;  // Config name

namespace ov {
namespace test {
namespace behavior {

class PropertiesManagerTests : public ov::test::behavior::OVPluginTestBase,
                               public testing::WithParamInterface<ConfigParams> {
protected:
    std::shared_ptr<::intel_npu::OptionsDesc> options = std::make_shared<::intel_npu::OptionsDesc>();
    ov::SoPtr<::intel_npu::IEngineBackend> backend;
    ::intel_npu::VCLFunctionTableProvider vclFunctionsProvider;
    std::unique_ptr<::intel_npu::PluginPropertyManager> propertiesManager;

    std::string configuration;
    std::string targetDevice;

public:
    static std::string getTestCaseName(const testing::TestParamInfo<ConfigParams>& obj) {
        std::string targetDevice;
        std::string configuration;
        std::tie(targetDevice, configuration) = obj.param;

        std::replace(targetDevice.begin(), targetDevice.end(), ':', '_');

        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        result << "config=" << configuration << "_";

        return result.str();
    }

    void SetUp() override {
        using namespace ::intel_npu;

        std::tie(targetDevice, configuration) = this->GetParam();

        SKIP_IF_CURRENT_TEST_IS_DISABLED()
        OVPluginTestBase::SetUp();

        backend = ov::SoPtr<IEngineBackend>(std::make_shared<ZeroEngineBackend>());
        const auto vclLoader = std::make_shared<VCLLoader>();
        vclFunctionsProvider = [vclLoader] {
            return vclLoader->sharedFunctions();
        };
        options->reset();
#define REGISTER_OPTION(OPT_TYPE) \
    do {                          \
        options->add<OPT_TYPE>(); \
    } while (0)

        REGISTER_OPTION(LOG_LEVEL);
        REGISTER_OPTION(COMPILE_LOG_LEVEL);
        REGISTER_OPTION(CACHE_DIR);
        REGISTER_OPTION(CACHE_MODE);
        REGISTER_OPTION(COMPILED_BLOB);
        REGISTER_OPTION(DEVICE_ID);
        REGISTER_OPTION(NUM_STREAMS);
        REGISTER_OPTION(PERF_COUNT);
        REGISTER_OPTION(LOADED_FROM_CACHE);
        REGISTER_OPTION(COMPILATION_NUM_THREADS);
        REGISTER_OPTION(PERFORMANCE_HINT);
        REGISTER_OPTION(EXECUTION_MODE_HINT);
        REGISTER_OPTION(PERFORMANCE_HINT_NUM_REQUESTS);
        REGISTER_OPTION(INFERENCE_PRECISION_HINT);
        REGISTER_OPTION(COMPILATION_MODE_PARAMS);
        REGISTER_OPTION(DMA_ENGINES);
        REGISTER_OPTION(TILES);
        REGISTER_OPTION(COMPILATION_MODE);
        REGISTER_OPTION(COMPILER_TYPE);
        REGISTER_OPTION(COMPILER_VERSION);
        REGISTER_OPTION(PLATFORM);
        REGISTER_OPTION(CREATE_EXECUTOR);
        REGISTER_OPTION(DYNAMIC_SHAPE_TO_STATIC);
        REGISTER_OPTION(PROFILING_TYPE);
        REGISTER_OPTION(BACKEND_COMPILATION_PARAMS);
        REGISTER_OPTION(BATCH_MODE);
        REGISTER_OPTION(BYPASS_UMD_CACHING);
        REGISTER_OPTION(DEFER_WEIGHTS_LOAD);
        REGISTER_OPTION(WEIGHTS_PATH);
        REGISTER_OPTION(RUN_INFERENCES_SEQUENTIALLY);
        REGISTER_OPTION(COMPILER_DYNAMIC_QUANTIZATION);
        REGISTER_OPTION(QDQ_OPTIMIZATION);
        REGISTER_OPTION(QDQ_OPTIMIZATION_AGGRESSIVE);
        REGISTER_OPTION(STEPPING);
        REGISTER_OPTION(DISABLE_VERSION_CHECK);
        REGISTER_OPTION(EXPORT_RAW_BLOB);
        REGISTER_OPTION(IMPORT_RAW_BLOB);
        REGISTER_OPTION(BATCH_COMPILER_MODE_SETTINGS);
        REGISTER_OPTION(TURBO);
        REGISTER_OPTION(ENABLE_WEIGHTLESS);
        REGISTER_OPTION(SEPARATE_WEIGHTS_VERSION);
        REGISTER_OPTION(WS_COMPILE_CALL_NUMBER);
        REGISTER_OPTION(MODEL_SERIALIZER_VERSION);
        REGISTER_OPTION(ENABLE_STRIDES_FOR);
        REGISTER_OPTION(SHARED_COMMON_QUEUE);
        REGISTER_OPTION(CACHE_ENCRYPTION_CALLBACKS);
        REGISTER_OPTION(MODEL_PTR);
        REGISTER_OPTION(DISABLE_IDLE_MEMORY_PRUNING);

        if (backend) {
            REGISTER_OPTION(MODEL_PRIORITY);

            if (backend->isCommandQueueExtSupported()) {
                REGISTER_OPTION(WORKLOAD_TYPE);
            }

            if (backend->isCommandQueueQosExtSupported()) {
                REGISTER_OPTION(QOS);
            }
        }

        // NPUW properties are requested by OV Core during caching and
        // have no effect on the NPU plugin. But we still need to enable
        // those for OV Core to query. Note: do this last to not filter
        // them out. register npuw caching properties
        for_each_exposed_npuw_option([&](auto tag) {
            using Opt = typename decltype(tag)::type;
            REGISTER_OPTION(Opt);
        });

        const auto optionSupportCache = std::make_shared<::intel_npu::OptionSupportCache>();
        const auto adapterFactory = std::make_shared<const ::intel_npu::CompilerAdapterFactory>(backend,
                                                                                                vclFunctionsProvider,
                                                                                                optionSupportCache);
        propertiesManager = std::make_unique<PluginPropertyManager>(
            options,
            backend,
            std::make_shared<::intel_npu::CompilerOptionSupportHelper>(adapterFactory),
            adapterFactory,
            ::intel_npu::Logger::global());
    }

    void TearDown() override {
        OVPluginTestBase::TearDown();
    }
};

TEST_P(PropertiesManagerTests, ExpectRunTimeSpecialBothPropertyIsSupported) {
    std::string logs;
    std::mutex logs_mutex;
    bool isSupported = false;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        propertiesManager->setProperty({{ov::log::level(ov::log::Level::INFO)}});
        propertiesManager->setProperty({{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)}});
        isSupported = propertiesManager->isPropertySupported(configuration);
    }

    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
    ASSERT_TRUE(isSupported);
}

using CompileLogLevelPropertyTests = PropertiesManagerTests;

TEST_P(CompileLogLevelPropertyTests, InheritsPluginLogLevelWhenUnset) {
    propertiesManager->setProperty({{ov::log::level(ov::log::Level::DEBUG)}});

    ov::Any retrieved;
    OV_ASSERT_NO_THROW(retrieved = propertiesManager->getProperty(ov::intel_npu::compile_log_level.name()));
    ASSERT_EQ(retrieved.as<ov::log::Level>(), ov::log::Level::DEBUG);
}

TEST_P(CompileLogLevelPropertyTests, IsIndependentFromLogLevel) {
    propertiesManager->setProperty(
        {{ov::log::level(ov::log::Level::DEBUG)}, {ov::intel_npu::compile_log_level(ov::log::Level::ERR)}});

    ov::Any compilerLevel;
    OV_ASSERT_NO_THROW(compilerLevel = propertiesManager->getProperty(ov::intel_npu::compile_log_level.name()));
    ASSERT_EQ(compilerLevel.as<ov::log::Level>(), ov::log::Level::ERR);

    ov::Any pluginLevel;
    OV_ASSERT_NO_THROW(pluginLevel = propertiesManager->getProperty(ov::log::level.name()));
    ASSERT_EQ(pluginLevel.as<ov::log::Level>(), ov::log::Level::DEBUG);
}

using ResolveOnlineDevicePropertiesCacheTests = PropertiesManagerTests;

// NPU_COMPILER_TYPE=PREFER_PLUGIN resolution looks up the device to compile for, if any, for the (deviceId, platform)
// argument pair on every compiler-gated property access. PluginPropertyManager caches the last resolved
// (deviceId, platform) -> device properties result in resolveOnlineDeviceProperties() so repeated resolutions for the
// same pair skip the costly device lookup. Observe this through the "device not found" warning logged by
// utils::getDeviceById(), which resolveOnlineDeviceProperties() calls only when its cache misses.
TEST_P(ResolveOnlineDevicePropertiesCacheTests, CachesDeviceLookupForIdenticalArguments) {
    const auto countOccurrences = [](const std::string& haystack, const std::string& needle) {
        size_t count = 0;
        for (size_t pos = haystack.find(needle); pos != std::string::npos;
             pos = haystack.find(needle, pos + needle.size())) {
            ++count;
        }
        return count;
    };
    const auto notFoundMessage = [](const std::string& deviceId) {
        return "The specified device (\"" + deviceId + "\") was not found.";
    };

    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    utils::LogCallbackGuard log_callback_guard(log_cb);
    utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

    const std::string unknownDeviceId = "RESOLVE_COMPILATION_PLATFORM_UNKNOWN_DEVICE";
    const ov::AnyMap arguments = {{ov::device::id(unknownDeviceId)},
                                  {ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PREFER_PLUGIN)}};

    // First resolution for this (deviceId, platform) pair: the device is looked up once.
    propertiesManager->isPropertySupported(ov::cache_mode.name(), arguments);
    ASSERT_EQ(countOccurrences(logs, notFoundMessage(unknownDeviceId)), 1u);

    // Second resolution with the exact same arguments: resolveOnlineDeviceProperties() must reuse the cached result.
    propertiesManager->isPropertySupported(ov::cache_mode.name(), arguments);
    ASSERT_EQ(countOccurrences(logs, notFoundMessage(unknownDeviceId)), 1u);

    // A different device id invalidates the cache: the lookup runs again for the new id.
    const std::string anotherUnknownDeviceId = unknownDeviceId + "_2";
    const ov::AnyMap otherDeviceArguments = {{ov::device::id(anotherUnknownDeviceId)},
                                             {ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PREFER_PLUGIN)}};
    propertiesManager->isPropertySupported(ov::cache_mode.name(), otherDeviceArguments);
    ASSERT_EQ(countOccurrences(logs, notFoundMessage(anotherUnknownDeviceId)), 1u);

    // Going back to the first device id misses the cache again, since the single-entry cache only remembers the
    // most recently resolved (deviceId, platform) pair.
    propertiesManager->isPropertySupported(ov::cache_mode.name(), arguments);
    ASSERT_EQ(countOccurrences(logs, notFoundMessage(unknownDeviceId)), 2u);
}

using ResolveCompilerTypeTests = PropertiesManagerTests;

// Without a device to compile for, only PREFER_PLUGIN resolves to the compiler-in-plugin: an explicit compiler type is
// kept. resolveCompilerType() checks ov::compilation_device_descriptor first, which must leave this rule unchanged. A
// DEVICE_ID no device has makes the compilation offline, even with a device present. An unknown property is checked
// against the resolved compiler, which shows which compiler adapter was created.
TEST_P(ResolveCompilerTypeTests, OfflineExplicitDriverIsKept) {
    std::string logs;
    std::mutex logs_mutex;
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    const ov::AnyMap properties = {{ov::device::id("RESOLVE_COMPILER_TYPE_UNKNOWN_DEVICE")},
                                   {ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)},
                                   {"DUMMY_PROPERTY", "DUMMY_VALUE"}};

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        try {
            propertiesManager->getMergedConfigAndUnknownProperties(properties, ::intel_npu::ConfigMergeMode::Compile);
        } catch (...) {
            // The unknown property may be rejected; only the compiler adapter that checked it matters here
        }
    }

    ASSERT_NE(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

// The driver compiler compiles only for the device present in the system, so with ov::compilation_device_descriptor
// it reports no compiler version. Without a descriptor, the driver compiler of the device does, which shows that the
// descriptor is what removes it.
TEST_P(ResolveCompilerTypeTests, DriverCompilerReportsNoCompilerVersionForADescriptor) {
    const ov::AnyMap driverArguments = {{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)}};
    ASSERT_TRUE(propertiesManager->isPropertySupported(ov::intel_npu::compiler_version.name(), driverArguments));

    auto describedDriverArguments = driverArguments;
    describedDriverArguments[ov::compilation_device_descriptor.name()] =
        ::intel_npu::utils::serializeDeviceDescriptor({0x643E, 4, 6});
    EXPECT_FALSE(
        propertiesManager->isPropertySupported(ov::intel_npu::compiler_version.name(), describedDriverArguments));
}

using CompatibilityCheckTests = PropertiesManagerTests;

TEST_P(CompatibilityCheckTests, ExpectArgumentIsNotSupported) {
    std::string logs;
    std::mutex logs_mutex;
    bool isSupported = true;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    ov::AnyMap arguments = {ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER),
                            {"DUMMY_PROPERTY", "DUMMY_VALUE"}};

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        try {
            propertiesManager->setProperty(arguments);
            isSupported = true;
        } catch (...) {
            isSupported = false;
        }
    }

    ASSERT_FALSE(isSupported);
    ASSERT_NE(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CompatibilityCheckUsesPluginCompilerAdapterOnlyWhenDriverVersionIsInsufficient) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    // Determine at runtime whether the driver version is sufficient to handle the
    // compatibility check without falling back to PluginCompilerAdapter.
    const auto initStructs = backend ? backend->getInitStructs() : nullptr;
    const bool driverHandlesCompatibilityCheck =
        initStructs != nullptr && initStructs->getZeDrvApiVersion() >= ZE_MAKE_VERSION(1, 16);

    bool isSupported = false;
    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        isSupported = propertiesManager->isPropertySupported(ov::compatibility_check.name());
    }

    if (driverHandlesCompatibilityCheck) {
        // Driver version >= 1.16: Property must be reported as supported.
        ASSERT_EQ(logs.find("initialize PluginCompilerAdapter complete"), std::string::npos);
        ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
        ASSERT_TRUE(isSupported);
    } else {
        if (logs.find("initialize PluginCompilerAdapter complete") == std::string::npos) {
            // Driver version < 1.16: Because CiP can not be loaded on this path in CI, the property must be reported as
            // unsupported.
            ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
            ASSERT_FALSE(isSupported);
        } else {
            // Driver version < 1.16: Because CiP can be loaded on this path in CI, the property must be reported as
            // supported.
            ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
            ASSERT_TRUE(isSupported);
        }
    }
}

TEST_P(CompatibilityCheckTests, ExpectTurboPropertyIsSupported) {
    std::string logs;
    std::mutex logs_mutex;
    bool turboSupported = false;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    const bool turboSupportedByDevice = backend && backend->isCommandQueueExtSupported();

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        propertiesManager->setProperty({{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}});
        turboSupported = propertiesManager->isPropertySupported(ov::intel_npu::turbo.name());
    }

    if (turboSupportedByDevice) {
        // Turbo is supported by device, so checking support must not trigger compiler adapters.
        ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
        ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
    } else {
        ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
        ASSERT_NE(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
    }

    ASSERT_TRUE(turboSupported);
}

TEST_P(CompatibilityCheckTests, ExpectCompilerPropertyIsNotSupported) {
    std::string logs;
    std::mutex logs_mutex;
    bool isSupported = true;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        propertiesManager->setProperty({{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)}});
        isSupported = propertiesManager->isPropertySupported("DUMMY_PROPERTY");
    }

    ASSERT_FALSE(isSupported);
    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);

    logs.clear();

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        propertiesManager->setProperty({{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}});
        isSupported = propertiesManager->isPropertySupported("DUMMY_PROPERTY");
    }

    ASSERT_FALSE(isSupported);
    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckTurboWithGetMergedConfigAndUnknownPropertiesOnImport) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    if (backend->isCommandQueueExtSupported()) {
        auto [config, unknownProperties] = [&]() {
            utils::LogCallbackGuard log_callback_guard(log_cb);
            utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
            return propertiesManager->getMergedConfigAndUnknownProperties({{ov::intel_npu::turbo(true)}},
                                                                          ::intel_npu::ConfigMergeMode::Import);
        }();

        ASSERT_TRUE(config.has<::intel_npu::TURBO>());
        ASSERT_TRUE(config.get<::intel_npu::TURBO>());
        ASSERT_TRUE(unknownProperties.empty());
    } else {
        {
            auto [config, unknownProperties] = [&]() {
                utils::LogCallbackGuard log_callback_guard(log_cb);
                utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
                return propertiesManager->getMergedConfigAndUnknownProperties({{ov::intel_npu::turbo(true)}},
                                                                              ::intel_npu::ConfigMergeMode::Import);
            }();

            ASSERT_NE(logs.find("Property 'NPU_TURBO' is recognized as a compiler option, will not be used for current "
                                "configuration."),
                      std::string::npos);
            ASSERT_FALSE(config.has<::intel_npu::TURBO>());
            ASSERT_TRUE(unknownProperties.empty());
        }
    }

    ASSERT_EQ(
        logs.find("Property 'NPU_COMPILER_TYPE' is used to specify the compiler type, will not be used for current "
                  "configuration."),
        std::string::npos);
    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckTurboWithGetMergedConfigAndUnknownPropertiesOnCompile) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    propertiesManager->setProperty({{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}});

    auto [config, unknownProperties] = [&]() {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        return propertiesManager->getMergedConfigAndUnknownProperties({{ov::intel_npu::turbo(true)}},
                                                                      ::intel_npu::ConfigMergeMode::Compile);
    }();

    ASSERT_TRUE(config.has<::intel_npu::TURBO>());
    ASSERT_TRUE(config.get<::intel_npu::TURBO>());
    ASSERT_TRUE(unknownProperties.empty());

    if (backend->isCommandQueueExtSupported()) {
        ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
    } else {
        ASSERT_NE(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
    }

    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(
        logs.find("Property 'NPU_COMPILER_TYPE' is used to specify the compiler type, will not be used for current "
                  "configuration."),
        std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckCompilerPropertyWithGetMergedConfigAndUnknownPropertiesOnCompile) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    auto [config, unknownProperties] = [&]() {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        return propertiesManager->getMergedConfigAndUnknownProperties(
            {{ov::intel_npu::platform("NPU3720"), ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}},
            ::intel_npu::ConfigMergeMode::Compile);
    }();

    ASSERT_EQ(
        logs.find("Property 'NPU_COMPILER_TYPE' is used to specify the compiler type, will not be used for current "
                  "configuration."),
        std::string::npos);
    ASSERT_TRUE(config.has<::intel_npu::PLATFORM>());
    ASSERT_EQ(config.get<::intel_npu::PLATFORM>(), "NPU3720");
    ASSERT_TRUE(unknownProperties.empty());

    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_NE(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckCompilerPropertyWithGetMergedConfigAndUnknownPropertiesOnImport) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    auto [config, unknownProperties] = [&]() {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        return propertiesManager->getMergedConfigAndUnknownProperties(
            {{ov::intel_npu::platform("NPU3720"), ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}},
            ::intel_npu::ConfigMergeMode::Import);
    }();

    ASSERT_FALSE(config.has<::intel_npu::COMPILER_TYPE>());
    ASSERT_FALSE(config.has<::intel_npu::PLATFORM>());
    ASSERT_FALSE(config.has<::intel_npu::COMPILER_TYPE>());
    ASSERT_TRUE(unknownProperties.empty());

    ASSERT_NE(
        logs.find("Property 'NPU_COMPILER_TYPE' is used to specify the compiler type, will not be used for current "
                  "configuration."),
        std::string::npos);
    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
    ASSERT_NE(logs.find("Property 'NPU_PLATFORM' is recognized as a compiler option, will not be used for current "
                        "configuration."),
              std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckLoadedFromCacheWithGetMergedConfigAndUnknownPropertiesOnImport) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    auto [config, unknownProperties] = [&]() {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        return propertiesManager->getMergedConfigAndUnknownProperties(
            {{{ov::loaded_from_cache.name(), ov::Any(true)},
              ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}},
            ::intel_npu::ConfigMergeMode::Import);
    }();

    ASSERT_FALSE(config.has<::intel_npu::COMPILER_TYPE>());
    ASSERT_TRUE(config.has<::intel_npu::LOADED_FROM_CACHE>());
    ASSERT_TRUE(config.get<::intel_npu::LOADED_FROM_CACHE>());
    ASSERT_TRUE(unknownProperties.empty());

    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckDummyPropertyWithGetMergedConfigAndUnknownPropertiesOnCompile) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    auto [config, unknownProperties] = [&]() {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        return propertiesManager->getMergedConfigAndUnknownProperties(
            {{{"Dummy_Property", ov::Any(true)}, ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}},
            ::intel_npu::ConfigMergeMode::Compile);
    }();

    ASSERT_TRUE(config.has<::intel_npu::COMPILER_TYPE>());
    ASSERT_EQ(config.get<::intel_npu::COMPILER_TYPE>(), ov::intel_npu::CompilerType::PLUGIN);
    ASSERT_FALSE(unknownProperties.empty());
    ASSERT_EQ(unknownProperties.size(), 1);
    ASSERT_TRUE(unknownProperties.count("Dummy_Property"));

    ASSERT_EQ(
        logs.find("Property 'NPU_COMPILER_TYPE' is used to specify the compiler type, will not be used for current "
                  "configuration."),
        std::string::npos);
    ASSERT_NE(
        logs.find(
            "Property 'Dummy_Property' is unknown to the plugin property manager, will be sent to the compiled model."),
        std::string::npos);
    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_NE(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckDummyPropertyWithGetMergedConfigAndUnknownPropertiesOnImport) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    auto [config, unknownProperties] = [&]() {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        return propertiesManager->getMergedConfigAndUnknownProperties(
            {{{"Dummy_Property", ov::Any(true)}, ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}},
            ::intel_npu::ConfigMergeMode::Import);
    }();

    ASSERT_FALSE(config.has<::intel_npu::COMPILER_TYPE>());
    ASSERT_FALSE(unknownProperties.empty());
    ASSERT_EQ(unknownProperties.size(), 1);
    ASSERT_TRUE(unknownProperties.count("Dummy_Property"));

    ASSERT_NE(
        logs.find("Property 'NPU_COMPILER_TYPE' is used to specify the compiler type, will not be used for current "
                  "configuration."),
        std::string::npos);
    ASSERT_NE(
        logs.find(
            "Property 'Dummy_Property' is unknown to the plugin property manager, will be sent to the compiled model."),
        std::string::npos);
    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckDummyPropertyWithGetMergedConfigAndUnknownPropertiesOnQuery) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        OV_EXPECT_THROW(propertiesManager->getMergedConfigAndUnknownProperties(
                            {{{"Dummy_Property", ov::Any(true)},
                              ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}},
                            ::intel_npu::ConfigMergeMode::Query),
                        ov::Exception,
                        testing::HasSubstr("Unsupported configuration key: Dummy_Property"));
    }

    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_NE(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckROPropertyWithGetMergedConfigAndUnknownProperties) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        OV_EXPECT_THROW(propertiesManager->getMergedConfigAndUnknownProperties(
                            {{{ov::intel_npu::compiler_version.name(), ov::Any(true)}}},
                            ::intel_npu::ConfigMergeMode::Compile),
                        ov::Exception,
                        testing::HasSubstr("READ-ONLY configuration key: NPU_COMPILER_VERSION"));
    }

    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckUnsupportedConfigWithGetMergedConfigAndUnknownProperties) {
    std::string logs;
    std::mutex logs_mutex;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    std::shared_ptr<::intel_npu::OptionsDesc> localOptions = std::make_shared<::intel_npu::OptionsDesc>();
    localOptions->add<::intel_npu::COMPILER_TYPE>();
    const auto optionSupportCache = std::make_shared<::intel_npu::OptionSupportCache>();
    const auto adapterFactory =
        std::make_shared<const ::intel_npu::CompilerAdapterFactory>(backend, vclFunctionsProvider, optionSupportCache);
    auto localPropertiesManager = std::make_unique<::intel_npu::PluginPropertyManager>(
        localOptions,
        backend,
        std::make_shared<::intel_npu::CompilerOptionSupportHelper>(adapterFactory),
        adapterFactory,
        ::intel_npu::Logger::global());

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);

        OV_EXPECT_THROW(
            localPropertiesManager->getMergedConfigAndUnknownProperties({{ov::device::id("3720")}},
                                                                        ::intel_npu::ConfigMergeMode::Compile),
            ov::Exception,
            testing::HasSubstr("[ NOT_FOUND ] Option 'DEVICE_ID' is not supported for current configuration"));
    }

    ASSERT_EQ(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

TEST_P(CompatibilityCheckTests, CheckModelPtrWithGetMergedConfigAndUnknownProperties) {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1});
    auto result = std::make_shared<ov::op::v0::Result>(param);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param});
    auto constModel = std::const_pointer_cast<const ov::Model>(model);

    std::optional<::intel_npu::Config> config;
    for (const auto& modelProperty : {ov::hint::model(model), ov::hint::model(constModel)}) {
        auto [localConfig, unknownProperties] =
            propertiesManager->getMergedConfigAndUnknownProperties({{modelProperty}},
                                                                   ::intel_npu::ConfigMergeMode::Import);
        config = std::move(localConfig);

        ASSERT_TRUE(config->has<::intel_npu::MODEL_PTR>());
        ASSERT_EQ(config->get<::intel_npu::MODEL_PTR>().lock(), model);
        ASSERT_TRUE(unknownProperties.empty());
    }

    model.reset();
    constModel.reset();
    ASSERT_EQ(config->get<::intel_npu::MODEL_PTR>().lock(), nullptr);
}

TEST_P(CompatibilityCheckTests, CheckCacheEncryptionCallbacksWithGetMergedConfigAndUnknownProperties) {
    auto [config, unknownProperties] = [&]() {
        return propertiesManager->getMergedConfigAndUnknownProperties(
            {{ov::cache_encryption_callbacks(ov::EncryptionCallbacks{ov::util::codec_xor, nullptr})}},
            ::intel_npu::ConfigMergeMode::Import);
    }();

    ASSERT_TRUE(config.has<::intel_npu::CACHE_ENCRYPTION_CALLBACKS>());
    ASSERT_TRUE(unknownProperties.empty());
}

using WSCompileCallNumberPropertyTests = PropertiesManagerTests;

TEST_P(WSCompileCallNumberPropertyTests, IsNotExposedToTheUser) {
    ASSERT_FALSE(propertiesManager->isPropertySupported(ov::intel_npu::ws_compile_call_number.name()));

    std::vector<ov::PropertyName> supportedProperties;
    OV_ASSERT_NO_THROW(
        supportedProperties =
            propertiesManager->getProperty(ov::supported_properties.name()).as<std::vector<ov::PropertyName>>());
    ASSERT_EQ(std::find(supportedProperties.cbegin(),
                        supportedProperties.cend(),
                        ov::intel_npu::ws_compile_call_number.name()),
              supportedProperties.cend());
}

TEST_P(WSCompileCallNumberPropertyTests, CannotBeReadThroughGetProperty) {
    OV_EXPECT_THROW(propertiesManager->getProperty(ov::intel_npu::ws_compile_call_number.name()),
                    ov::Exception,
                    HasSubstr("Property 'WS_COMPILE_CALL_NUMBER' cannot be accessed."));
}

TEST_P(WSCompileCallNumberPropertyTests, CannotBeWrittenThroughSetProperty) {
    OV_EXPECT_THROW(propertiesManager->setProperty({{ov::intel_npu::ws_compile_call_number(5)}}),
                    ov::Exception,
                    HasSubstr("READ-ONLY configuration key: WS_COMPILE_CALL_NUMBER"));

    // The rejected value must not have been stored as an internal compiler option either.
    OV_EXPECT_THROW(propertiesManager->getProperty(ov::intel_npu::ws_compile_call_number.name()),
                    ov::Exception,
                    HasSubstr("Property 'WS_COMPILE_CALL_NUMBER' cannot be accessed."));
}

TEST_P(WSCompileCallNumberPropertyTests, IsRejectedByGetMergedConfigAndUnknownProperties) {
    for (const auto mergeMode : {::intel_npu::ConfigMergeMode::Compile,
                                 ::intel_npu::ConfigMergeMode::Import,
                                 ::intel_npu::ConfigMergeMode::Query}) {
        OV_EXPECT_THROW(propertiesManager->getMergedConfigAndUnknownProperties(
                            {{ov::intel_npu::ws_compile_call_number(1),
                              ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}},
                            mergeMode),
                        ov::Exception,
                        HasSubstr("READ-ONLY configuration key: WS_COMPILE_CALL_NUMBER"));
    }
}

TEST_P(WSCompileCallNumberPropertyTests, RemainsAvailableAsInternalCompilerOption) {
    // The option itself stays registered so that the compiler adapters can still set it internally, it is only the
    // user-facing property which is unusable.
    auto [filteredConfig, unknownProperties] = propertiesManager->getMergedConfigAndUnknownProperties(
        {{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::PLUGIN)}},
        ::intel_npu::ConfigMergeMode::Compile);

    ASSERT_TRUE(filteredConfig.hasOpt(ov::intel_npu::ws_compile_call_number.name()));
    ASSERT_FALSE(filteredConfig.hasInternal(ov::intel_npu::ws_compile_call_number.name()));
    ASSERT_TRUE(unknownProperties.empty());

    OV_ASSERT_NO_THROW(filteredConfig.update(ov::intel_npu::ws_compile_call_number.name(), "3"));
    ASSERT_EQ(filteredConfig.get<::intel_npu::WS_COMPILE_CALL_NUMBER>(), 3);
}

using WriteOnlyPropertyTests = PropertiesManagerTests;

// Write-only properties cannot be handed back to the user (e.g. the Python bindings have no Any -> object conversion
// for ov::EncryptionCallbacks or std::shared_ptr<const ov::Model>), so reading them must succeed and return an empty
// ov::Any.
TEST_P(WriteOnlyPropertyTests, AllSupportedWriteOnlyPropertiesReturnEmptyAny) {
    std::vector<ov::PropertyName> supportedProperties;
    OV_ASSERT_NO_THROW(
        supportedProperties =
            propertiesManager->getProperty(ov::supported_properties.name()).as<std::vector<ov::PropertyName>>());

    size_t writeOnlyCount = 0;
    for (const auto& property : supportedProperties) {
        if (property.get_mutability() != ov::PropertyMutability::WO) {
            continue;
        }
        ++writeOnlyCount;

        ov::Any value;
        OV_ASSERT_NO_THROW(value = propertiesManager->getProperty(property));
        EXPECT_TRUE(value.empty()) << "Write-only property " << property << " must return an empty ov::Any";
    }

    ASSERT_GT(writeOnlyCount, 0u);
}

// Private (non-public) write-only properties are not part of supported_properties, so they are queried by name. The
// property name is the test parameter.
using PrivateWriteOnlyPropertyTests = PropertiesManagerTests;

TEST_P(PrivateWriteOnlyPropertyTests, ReturnsEmptyAny) {
    ov::Any value;
    OV_ASSERT_NO_THROW(value = propertiesManager->getProperty(configuration));
    EXPECT_TRUE(value.empty()) << configuration;
}

using ExpectLoadingCompilerPropertySupported = PropertiesManagerTests;

TEST_P(ExpectLoadingCompilerPropertySupported, ExpectCompilerPropertyIsSupported) {
    std::string logs;
    std::mutex logs_mutex;
    bool isSupported = false;

    // Keep this std::function alive while logging is active.
    std::function<void(std::string_view)> log_cb = [&](std::string_view msg) {
        std::lock_guard<std::mutex> lock(logs_mutex);
        logs.append(msg);
        logs.push_back('\n');
    };

    {
        utils::LogCallbackGuard log_callback_guard(log_cb);
        utils::LoggerLevelGuard logger_level_guard(ov::log::Level::INFO);
        propertiesManager->setProperty({{ov::intel_npu::compiler_type(ov::intel_npu::CompilerType::DRIVER)}});
        isSupported = propertiesManager->isPropertySupported(configuration);
    }

    ASSERT_TRUE(isSupported);
    ASSERT_NE(logs.find("initialize DriverCompilerAdapter start"), std::string::npos);
    ASSERT_EQ(logs.find("initialize PluginCompilerAdapter start"), std::string::npos);
}

using SharedCommonQueueCompatibilityTests = PropertiesManagerTests;

TEST_P(SharedCommonQueueCompatibilityTests, BothDisabledIsAlwaysSupported) {
    OV_ASSERT_NO_THROW(propertiesManager->setProperty(
        {{ov::intel_npu::run_inferences_sequentially(false)}, {ov::intel_npu::shared_common_queue(false)}}));

    ASSERT_FALSE(propertiesManager->getProperty(ov::intel_npu::run_inferences_sequentially.name()).as<bool>());
    ASSERT_FALSE(propertiesManager->getProperty(ov::intel_npu::shared_common_queue.name()).as<bool>());
}

TEST_P(SharedCommonQueueCompatibilityTests, SharedCommonQueueEnabledWithSequentialInferencesDisabledIsSupported) {
    OV_ASSERT_NO_THROW(propertiesManager->setProperty(
        {{ov::intel_npu::run_inferences_sequentially(false)}, {ov::intel_npu::shared_common_queue(true)}}));

    ASSERT_FALSE(propertiesManager->getProperty(ov::intel_npu::run_inferences_sequentially.name()).as<bool>());
    ASSERT_TRUE(propertiesManager->getProperty(ov::intel_npu::shared_common_queue.name()).as<bool>());
}

TEST_P(SharedCommonQueueCompatibilityTests, SequentialInferencesEnabledWithSharedCommonQueueDisabledIsSupported) {
    OV_ASSERT_NO_THROW(propertiesManager->setProperty(
        {{ov::intel_npu::run_inferences_sequentially(true)}, {ov::intel_npu::shared_common_queue(false)}}));

    ASSERT_TRUE(propertiesManager->getProperty(ov::intel_npu::run_inferences_sequentially.name()).as<bool>());
    ASSERT_FALSE(propertiesManager->getProperty(ov::intel_npu::shared_common_queue.name()).as<bool>());
}

TEST_P(SharedCommonQueueCompatibilityTests, BothEnabledDependsOnCommandQueueVersion) {
    const ov::AnyMap bothEnabled = {{ov::intel_npu::run_inferences_sequentially(true)},
                                    {ov::intel_npu::shared_common_queue(true)}};

    // Ask the properties manager instead of re-deriving the driver requirement here: RUN_INFERENCES_SEQUENTIALLY is
    // reported as supported only when the driver provides the required command queue version.
    if (propertiesManager->isPropertySupported(ov::intel_npu::run_inferences_sequentially.name())) {
        OV_ASSERT_NO_THROW(propertiesManager->setProperty(bothEnabled));
        ASSERT_TRUE(propertiesManager->getProperty(ov::intel_npu::run_inferences_sequentially.name()).as<bool>());
        ASSERT_TRUE(propertiesManager->getProperty(ov::intel_npu::shared_common_queue.name()).as<bool>());
    } else {
        OV_EXPECT_THROW(propertiesManager->setProperty(bothEnabled),
                        ov::Exception,
                        HasSubstr("Unsupported configuration key"));
    }
}

// A single-property update must be judged on its own requested value: disabling one of them while the other one is
// already enabled in the config is a no-op with respect to the driver requirement.
TEST_P(SharedCommonQueueCompatibilityTests, DisablingOnePropertyWhileTheOtherIsEnabledIsSupported) {
    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::intel_npu::shared_common_queue(true)}}));
    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::intel_npu::run_inferences_sequentially(false)}}));

    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::intel_npu::shared_common_queue(false)}}));
    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::intel_npu::run_inferences_sequentially(true)}}));
    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::intel_npu::shared_common_queue(false)}}));
}

// NPU_DISABLE_IDLE_MEMORY_PRUNING flips a driver-wide context option, so every test which enables it must disable it
// again before returning. TearDown does that unconditionally to keep the state of the driver context clean for the
// tests running afterwards.
class DisableIdleMemoryPruningPropertyTests : public PropertiesManagerTests {
protected:
    bool isSupportedByDriver() const {
        return backend && backend->isContextExtSupported();
    }

    void TearDown() override {
        if (propertiesManager != nullptr && isSupportedByDriver()) {
            propertiesManager->setProperty({{ov::intel_npu::disable_idle_memory_prunning(false)}});
        }
        PropertiesManagerTests::TearDown();
    }
};

TEST_P(DisableIdleMemoryPruningPropertyTests, SupportMatchesContextExtensionAvailability) {
    ASSERT_EQ(propertiesManager->isPropertySupported(ov::intel_npu::disable_idle_memory_prunning.name()),
              isSupportedByDriver());
}

TEST_P(DisableIdleMemoryPruningPropertyTests, DefaultValueMatchesTheOptionDefault) {
    if (!isSupportedByDriver()) {
        OV_EXPECT_THROW(propertiesManager->getProperty(ov::intel_npu::disable_idle_memory_prunning.name()),
                        ov::Exception,
                        HasSubstr("Unsupported configuration key"));
        return;
    }

    ov::Any value;
    OV_ASSERT_NO_THROW(value = propertiesManager->getProperty(ov::intel_npu::disable_idle_memory_prunning.name()));
    ASSERT_EQ(value.as<bool>(), ::intel_npu::DISABLE_IDLE_MEMORY_PRUNING::defaultValue());
}

TEST_P(DisableIdleMemoryPruningPropertyTests, CanBeEnabledAndDisabledAgain) {
    if (!isSupportedByDriver()) {
        OV_EXPECT_THROW(propertiesManager->setProperty({{ov::intel_npu::disable_idle_memory_prunning(true)}}),
                        ov::Exception,
                        HasSubstr("Unsupported configuration key"));
        return;
    }

    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::intel_npu::disable_idle_memory_prunning(true)}}));
    ASSERT_TRUE(propertiesManager->getProperty(ov::intel_npu::disable_idle_memory_prunning.name()).as<bool>());

    // Turn it back off right away, the driver context must not stay with the idle optimizations disabled.
    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::intel_npu::disable_idle_memory_prunning(false)}}));
    ASSERT_FALSE(propertiesManager->getProperty(ov::intel_npu::disable_idle_memory_prunning.name()).as<bool>());
}

TEST_P(DisableIdleMemoryPruningPropertyTests, AcceptsStringValues) {
    if (!isSupportedByDriver()) {
        GTEST_SKIP() << "The driver does not expose the context extension.";
    }

    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::intel_npu::disable_idle_memory_prunning.name(), "YES"}}));
    ASSERT_TRUE(propertiesManager->getProperty(ov::intel_npu::disable_idle_memory_prunning.name()).as<bool>());

    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::intel_npu::disable_idle_memory_prunning.name(), "NO"}}));
    ASSERT_FALSE(propertiesManager->getProperty(ov::intel_npu::disable_idle_memory_prunning.name()).as<bool>());
}

TEST_P(DisableIdleMemoryPruningPropertyTests, IsARunTimeOption) {
    // An empty property map is enough to get hold of the option descriptors and it keeps the compiler adapters out of
    // this test.
    auto [config, unknownProperties] =
        propertiesManager->getMergedConfigAndUnknownProperties({}, ::intel_npu::ConfigMergeMode::Compile);

    ASSERT_TRUE(config.hasOpt(ov::intel_npu::disable_idle_memory_prunning.name()));
    ASSERT_EQ(config.getOpt(ov::intel_npu::disable_idle_memory_prunning.name()).mode(),
              ::intel_npu::OptionMode::RunTime);
    ASSERT_TRUE(unknownProperties.empty());
}

// The property is a runtime option, so it is kept by the merged configuration on the compile, import and query paths
// alike.
TEST_P(DisableIdleMemoryPruningPropertyTests, IsKeptByTheMergedConfigurationOnEveryPath) {
    for (const auto mergeMode : {::intel_npu::ConfigMergeMode::Compile,
                                 ::intel_npu::ConfigMergeMode::Import,
                                 ::intel_npu::ConfigMergeMode::Query}) {
        if (!isSupportedByDriver()) {
            OV_EXPECT_THROW(propertiesManager->getMergedConfigAndUnknownProperties(
                                {{ov::intel_npu::disable_idle_memory_prunning(true)}},
                                mergeMode),
                            ov::Exception,
                            HasSubstr("is not supported for current configuration"));
            continue;
        }

        for (const bool requestedValue : {true, false}) {
            auto [config, unknownProperties] = propertiesManager->getMergedConfigAndUnknownProperties(
                {{ov::intel_npu::disable_idle_memory_prunning(requestedValue)}},
                mergeMode);

            ASSERT_TRUE(config.has<::intel_npu::DISABLE_IDLE_MEMORY_PRUNING>());
            ASSERT_EQ(config.get<::intel_npu::DISABLE_IDLE_MEMORY_PRUNING>(), requestedValue);
            ASSERT_TRUE(unknownProperties.empty());
        }
    }
}

// Building a local configuration for a compile/import call must not change the value stored in the plugin: only
// set_property (and the global property update performed on those calls) touches the driver context.
TEST_P(DisableIdleMemoryPruningPropertyTests, MergedConfigurationDoesNotChangeThePluginValue) {
    if (!isSupportedByDriver()) {
        GTEST_SKIP() << "The driver does not expose the context extension.";
    }

    auto [config, unknownProperties] =
        propertiesManager->getMergedConfigAndUnknownProperties({{ov::intel_npu::disable_idle_memory_prunning(true)}},
                                                               ::intel_npu::ConfigMergeMode::Compile);

    ASSERT_TRUE(config.get<::intel_npu::DISABLE_IDLE_MEMORY_PRUNING>());
    ASSERT_TRUE(unknownProperties.empty());
    ASSERT_FALSE(propertiesManager->getProperty(ov::intel_npu::disable_idle_memory_prunning.name()).as<bool>());
}

// QOS is registered only when the driver exposes the command queue QoS extension. It is a write-only runtime option.
class QosPropertyTests : public PropertiesManagerTests {
protected:
    bool isSupportedByDriver() const {
        return backend && backend->isCommandQueueQosExtSupported();
    }
};

TEST_P(QosPropertyTests, SupportMatchesQosExtensionAvailability) {
    ASSERT_EQ(propertiesManager->isPropertySupported(ov::qos.name()), isSupportedByDriver());
}

TEST_P(QosPropertyTests, IsWriteOnly) {
    if (!isSupportedByDriver()) {
        OV_EXPECT_THROW(propertiesManager->getProperty(ov::qos.name()),
                        ov::Exception,
                        HasSubstr("Unsupported configuration key"));
        return;
    }

    ov::Any value;
    OV_ASSERT_NO_THROW(value = propertiesManager->getProperty(ov::qos.name()));
    EXPECT_TRUE(value.empty());
}

TEST_P(QosPropertyTests, AcceptsEveryLevel) {
    if (!isSupportedByDriver()) {
        OV_EXPECT_THROW(propertiesManager->setProperty({{ov::qos(ov::QoS::LOW)}}),
                        ov::Exception,
                        HasSubstr("Unsupported configuration key"));
        return;
    }

    for (const auto level :
         {ov::QoS::DEFAULT, ov::QoS::HIGH, ov::QoS::MEDIUM, ov::QoS::LOW, ov::QoS::UTILITY, ov::QoS::ECO}) {
        OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::qos(level)}}));
    }
}

TEST_P(QosPropertyTests, AcceptsStringValuesAndRejectsUnknownOnes) {
    if (!isSupportedByDriver()) {
        GTEST_SKIP() << "The driver does not expose the command queue QoS extension.";
    }

    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::qos.name(), "ECO"}}));
    OV_ASSERT_NO_THROW(propertiesManager->setProperty({{ov::qos.name(), "high"}}));
    OV_EXPECT_THROW(propertiesManager->setProperty({{ov::qos.name(), "NOT_A_QOS_LEVEL"}}), ov::Exception, testing::_);
}

TEST_P(QosPropertyTests, IsARunTimeOption) {
    if (!isSupportedByDriver()) {
        GTEST_SKIP() << "The driver does not expose the command queue QoS extension.";
    }

    auto [config, unknownProperties] =
        propertiesManager->getMergedConfigAndUnknownProperties({}, ::intel_npu::ConfigMergeMode::Compile);

    ASSERT_TRUE(config.hasOpt(ov::qos.name()));
    ASSERT_EQ(config.getOpt(ov::qos.name()).mode(), ::intel_npu::OptionMode::RunTime);
    ASSERT_TRUE(unknownProperties.empty());
}

// The requested level must reach the configuration used to create the command queue on every path.
TEST_P(QosPropertyTests, IsKeptByTheMergedConfigurationOnEveryPath) {
    for (const auto mergeMode : {::intel_npu::ConfigMergeMode::Compile,
                                 ::intel_npu::ConfigMergeMode::Import,
                                 ::intel_npu::ConfigMergeMode::Query}) {
        if (!isSupportedByDriver()) {
            OV_EXPECT_THROW(
                propertiesManager->getMergedConfigAndUnknownProperties({{ov::qos(ov::QoS::LOW)}}, mergeMode),
                ov::Exception,
                HasSubstr("is not supported for current configuration"));
            continue;
        }

        for (const auto level : {ov::QoS::DEFAULT, ov::QoS::HIGH, ov::QoS::ECO}) {
            auto [config, unknownProperties] =
                propertiesManager->getMergedConfigAndUnknownProperties({{ov::qos(level)}}, mergeMode);

            ASSERT_TRUE(config.has<::intel_npu::QOS>());
            ASSERT_EQ(config.get<::intel_npu::QOS>(), level);
            ASSERT_TRUE(unknownProperties.empty());

            const auto commandQueueParams = ::intel_npu::CommandQueueParams::from_config(config);
            ASSERT_TRUE(commandQueueParams.qos.has_value());
            ASSERT_EQ(commandQueueParams.qos.value(), level);
        }
    }
}

// Without an explicit request the command queue must be created without any QoS descriptor.
TEST_P(QosPropertyTests, IsNotForwardedToTheCommandQueueWhenNotRequested) {
    auto [config, unknownProperties] =
        propertiesManager->getMergedConfigAndUnknownProperties({}, ::intel_npu::ConfigMergeMode::Compile);

    ASSERT_FALSE(config.has<::intel_npu::QOS>());
    ASSERT_FALSE(::intel_npu::CommandQueueParams::from_config(config).qos.has_value());
}

// OV Core queries EMIT_HSM_FORMAT with the per-compilation configuration to decide whether to write its own cache
// header. A NPU_EXPORT_RAW_BLOB value passed as argument must take precedence over the plugin configuration.
class EmitHsmFormatPropertyTests : public PropertiesManagerTests {
protected:
    bool emitsHsm(const ov::AnyMap& arguments = {}) const {
        return propertiesManager->getProperty(ov::internal::emit_hsm_format.name(), arguments).as<bool>();
    }
};

TEST_P(EmitHsmFormatPropertyTests, FollowsPluginConfigurationWithoutArguments) {
    ASSERT_TRUE(emitsHsm());

    propertiesManager->setProperty({ov::intel_npu::export_raw_blob(true)});
    ASSERT_FALSE(emitsHsm());

    propertiesManager->setProperty({ov::intel_npu::export_raw_blob(false)});
    ASSERT_TRUE(emitsHsm());
}

TEST_P(EmitHsmFormatPropertyTests, RawBlobRequestOverridesDefaultPluginConfiguration) {
    ASSERT_FALSE(emitsHsm({ov::intel_npu::export_raw_blob(true)}));
    ASSERT_FALSE(emitsHsm({{ov::intel_npu::export_raw_blob.name(), "YES"}}));
    // The plugin configuration must not be altered by the query.
    ASSERT_TRUE(emitsHsm());
}

TEST_P(EmitHsmFormatPropertyTests, HsmRequestOverridesRawBlobPluginConfiguration) {
    propertiesManager->setProperty({ov::intel_npu::export_raw_blob(true)});

    ASSERT_TRUE(emitsHsm({ov::intel_npu::export_raw_blob(false)}));
    ASSERT_TRUE(emitsHsm({{ov::intel_npu::export_raw_blob.name(), "NO"}}));
    // The plugin configuration must not be altered by the query.
    ASSERT_FALSE(emitsHsm());
}

TEST_P(EmitHsmFormatPropertyTests, UnrelatedArgumentsFallBackToPluginConfiguration) {
    const ov::AnyMap unrelatedArguments = {ov::cache_dir("unused")};
    ASSERT_TRUE(emitsHsm(unrelatedArguments));

    propertiesManager->setProperty({ov::intel_npu::export_raw_blob(true)});
    ASSERT_FALSE(emitsHsm(unrelatedArguments));
}

// DEVICE_ARCHITECTURE must always report the name of the resolved device, no matter how DEVICE_ID identifies it.
class DeviceArchitecturePropertyTests : public PropertiesManagerTests {
protected:
    std::string expectedArchitecture;

    void SetUp() override {
        PropertiesManagerTests::SetUp();

        const auto device = backend ? backend->getDevice() : nullptr;
        if (device == nullptr) {
            GTEST_SKIP() << "No NPU device available.";
        }
        expectedArchitecture = device->getName();
    }

    std::string getArchitecture(const ov::AnyMap& arguments = {}) const {
        return propertiesManager->getProperty(ov::device::architecture.name(), arguments).as<std::string>();
    }
};

TEST_P(DeviceArchitecturePropertyTests, IsSupported) {
    ASSERT_TRUE(propertiesManager->isPropertySupported(ov::device::architecture.name()));
}

TEST_P(DeviceArchitecturePropertyTests, DefaultDeviceReturnsDeviceName) {
    std::string architecture;
    OV_ASSERT_NO_THROW(architecture = getArchitecture());
    ASSERT_FALSE(architecture.empty());
    ASSERT_EQ(architecture, expectedArchitecture);
}

TEST_P(DeviceArchitecturePropertyTests, DeviceIdAsIndexArgumentReturnsDeviceName) {
    std::string architecture;
    OV_ASSERT_NO_THROW(architecture = getArchitecture({ov::device::id("0")}));
    ASSERT_NE(architecture, "0");
    ASSERT_EQ(architecture, expectedArchitecture);
}

TEST_P(DeviceArchitecturePropertyTests, DeviceIdAsNameArgumentReturnsDeviceName) {
    std::string architecture;
    OV_ASSERT_NO_THROW(architecture = getArchitecture({ov::device::id(expectedArchitecture)}));
    ASSERT_EQ(architecture, expectedArchitecture);
}

TEST_P(DeviceArchitecturePropertyTests, DeviceIdAsIndexInConfigReturnsDeviceName) {
    OV_ASSERT_NO_THROW(propertiesManager->setProperty({ov::device::id("0")}));

    std::string architecture;
    OV_ASSERT_NO_THROW(architecture = getArchitecture());
    ASSERT_NE(architecture, "0");
    ASSERT_EQ(architecture, expectedArchitecture);
}

TEST_P(DeviceArchitecturePropertyTests, UnknownDeviceIdIsNotSupported) {
    OV_EXPECT_THROW(getArchitecture({ov::device::id("UNKNOWN_DEVICE")}),
                    ov::Exception,
                    HasSubstr("Unsupported configuration key: DEVICE_ARCHITECTURE"));
}

}  // namespace behavior
}  // namespace test
}  // namespace ov

using namespace ov::test::behavior;

const std::vector<std::string> supported_configs = {{ov::hint::performance_mode.name()},
                                                    {ov::cache_dir.name()},
                                                    {ov::intel_npu::driver_version.name()}};
const std::vector<std::string> supported_compiler_configs = {{ov::intel_npu::qdq_optimization.name()}};

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         PropertiesManagerTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(supported_configs)),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         CompatibilityCheckTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         ResolveOnlineDevicePropertiesCacheTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         ResolveCompilerTypeTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         WSCompileCallNumberPropertyTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         WriteOnlyPropertyTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

const std::vector<std::string> private_write_only_properties = {{ov::loaded_from_cache.name()}};

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         PrivateWriteOnlyPropertyTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(private_write_only_properties)),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         ExpectLoadingCompilerPropertySupported,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(supported_compiler_configs)),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         SharedCommonQueueCompatibilityTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         CompileLogLevelPropertyTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         DisableIdleMemoryPruningPropertyTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         QosPropertyTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(compatibility_smoke_BehaviorTest,
                         EmitHsmFormatPropertyTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         DeviceArchitecturePropertyTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::Values(std::string{})),
                         PropertiesManagerTests::getTestCaseName);
