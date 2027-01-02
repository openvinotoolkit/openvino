// Copyright (C) 2018-2027 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock-matchers.h>
#include <gtest/gtest.h>

#include "utils/precision_support.h"
#include "utils/properties_test.hpp"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/subgraph_builders/conv_pool_relu.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/runtime/properties.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/intel_cpu/properties.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "internal_properties.hpp"

#include <algorithm>
#include <filesystem>

namespace {

TEST_F(OVClassConfigTestCPU, smoke_PluginAllSupportedPropertiesAreAvailable) {
    auto RO_property = [](const std::string& propertyName) {
        return ov::PropertyName(propertyName, ov::PropertyMutability::RO);
    };
    auto RW_property = [](const std::string& propertyName) {
        return ov::PropertyName(propertyName, ov::PropertyMutability::RW);
    };
    auto WO_property = [](const std::string& propertyName) {
        return ov::PropertyName(propertyName, ov::PropertyMutability::WO);
    };

    std::vector<ov::PropertyName> expectedSupportedProperties{
        // read only
        RO_property(ov::supported_properties.name()),
        RO_property(ov::available_devices.name()),
        RO_property(ov::range_for_async_infer_requests.name()),
        RO_property(ov::range_for_streams.name()),
        RO_property(ov::execution_devices.name()),
        RO_property(ov::device::full_name.name()),
        RO_property(ov::device::capabilities.name()),
        RO_property(ov::device::type.name()),
        RO_property(ov::device::architecture.name()),
        RO_property(ov::compatibility_check.name()),
        // Write only
        WO_property(ov::weights_path.name()),
        WO_property(ov::trace_model_info.name()),
        // read write
        RW_property(ov::num_streams.name()),
        RW_property(ov::inference_num_threads.name()),
        RW_property(ov::enable_profiling.name()),
        RW_property(ov::hint::inference_precision.name()),
        RW_property(ov::hint::performance_mode.name()),
        RW_property(ov::hint::execution_mode.name()),
        RW_property(ov::hint::num_requests.name()),
        RW_property(ov::hint::enable_cpu_pinning.name()),
        RW_property(ov::hint::enable_cpu_reservation.name()),
        RW_property(ov::hint::scheduling_core_type.name()),
        RW_property(ov::hint::model_distribution_policy.name()),
        RW_property(ov::hint::enable_hyper_threading.name()),
        RW_property(ov::device::id.name()),
        RW_property(ov::intel_cpu::denormals_optimization.name()),
        RW_property(ov::log::level.name()),
        RW_property(ov::intel_cpu::sparse_weights_decompression_rate.name()),
        RW_property(ov::intel_cpu::multi_app_thread_sync_execution.name()),
        RW_property(ov::intel_cpu::enable_tensor_parallel.name()),
        RW_property(ov::intel_cpu::tbb_partitioner.name()),
        RW_property(ov::hint::dynamic_quantization_group_size.name()),
        RW_property(ov::hint::activations_scale_factor.name()),
        RW_property(ov::hint::kv_cache_precision.name()),
        RW_property(ov::key_cache_precision.name()),
        RW_property(ov::value_cache_precision.name()),
        RW_property(ov::key_cache_group_size.name()),
        RW_property(ov::value_cache_group_size.name()),
        RW_property(ov::enable_weightless.name()),
    };

    ov::Core ie;
    std::vector<ov::PropertyName> supportedProperties;
    OV_ASSERT_NO_THROW(supportedProperties = ie.get_property("CPU", ov::supported_properties));
    // the order of supported properties does not matter, sort to simplify the comparison
    std::sort(expectedSupportedProperties.begin(), expectedSupportedProperties.end());
    std::sort(supportedProperties.begin(), supportedProperties.end());

    ASSERT_EQ(supportedProperties, expectedSupportedProperties);
}

TEST_F(OVClassConfigTestCPU, smoke_PluginGetPropertiesDoesNotThrow) {
    ov::Core ie;
    std::vector<ov::PropertyName> properties;

    OV_ASSERT_NO_THROW(properties = ie.get_property("CPU", ov::supported_properties));

    for (const auto& property : properties) {
        OV_ASSERT_NO_THROW((void)ie.get_property("CPU", property));
    }
}

TEST_F(OVClassConfigTestCPU, smoke_PluginSetROPropertiesThrow) {
    ov::Core ie;
    std::vector<ov::PropertyName> properties;

    OV_ASSERT_NO_THROW(properties = ie.get_property("CPU", ov::supported_properties));

    for (const auto& property : properties) {
        if (property.is_mutable())
            continue;

        ASSERT_THROW(ie.set_property("CPU", {{property, "DUMMY VALUE"}}), ov::Exception);
    }
}

TEST_F(OVClassConfigTestCPU, smoke_PluginSetConfigInferenceNumThreads) {
    ov::Core ie;
    int32_t value = 0;
    int32_t num_threads = 1;

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::inference_num_threads(num_threads)));
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::inference_num_threads));
    ASSERT_EQ(num_threads, value);

    num_threads = 4;

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::inference_num_threads(num_threads)));
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::inference_num_threads));
    ASSERT_EQ(num_threads, value);
}

TEST_F(OVClassConfigTestCPU, smoke_PluginSetConfigModelDistributionPolicy) {
    ov::Core ie;
    std::set<ov::hint::ModelDistributionPolicy> value = {};
    std::set<ov::hint::ModelDistributionPolicy> model_policy = {ov::hint::ModelDistributionPolicy::TENSOR_PARALLEL};

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::model_distribution_policy(model_policy)));
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::hint::model_distribution_policy));
    ASSERT_EQ(model_policy, value);

    model_policy = {};

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::model_distribution_policy(model_policy)));
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::hint::model_distribution_policy));
    ASSERT_EQ(model_policy, value);
}

TEST_F(OVClassConfigTestCPU, smoke_PluginSetConfigStreamsNum) {
    ov::Core ie;
    int32_t value = 0;
    int32_t num_streams = 1;

    auto setGetProperty = [&ie](int32_t& getProperty, int32_t setProperty){
        OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::num_streams(setProperty)));
        OV_ASSERT_NO_THROW(getProperty = ie.get_property("CPU", ov::num_streams));
    };

    setGetProperty(value, num_streams);
    ASSERT_EQ(num_streams, value);

    num_streams = ov::streams::NUMA;

    setGetProperty(value, num_streams);
    ASSERT_GT(value, 0); // value has been configured automatically

    num_streams = ov::streams::AUTO;

    setGetProperty(value, num_streams);
    ASSERT_GT(value, 0); // value has been configured automatically
}

#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    const auto expected_precision_for_performance_mode = ov::intel_cpu::hasHardwareSupport(ov::element::f16) ? ov::element::f16 : ov::element::f32;
#else
    const auto expected_precision_for_performance_mode = ov::with_cpu_x86_bfloat16() ? ov::element::bf16 : ov::element::f32;
#endif

TEST_F(OVClassConfigTestCPU, smoke_PluginSetConfigHintInferencePrecision) {
    ov::Core ie;
    auto value = ov::element::f32;

    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::hint::inference_precision));
    ASSERT_EQ(expected_precision_for_performance_mode, value);

    const auto forcedPrecision = ov::element::f32;

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::inference_precision(forcedPrecision)));
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::hint::inference_precision));
    ASSERT_EQ(value, forcedPrecision);

    const auto forced_precision_deprecated = ov::element::f32;
    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::inference_precision(forced_precision_deprecated)));
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::hint::inference_precision));
    ASSERT_EQ(value, forced_precision_deprecated);
}

TEST_F(OVClassConfigTestCPU, smoke_PluginSetConfigEnableProfiling) {
    ov::Core ie;
    auto value = false;
    const bool enableProfilingDefault = false;

    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::enable_profiling));
    ASSERT_EQ(enableProfilingDefault, value);

    const bool enableProfiling = true;

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::enable_profiling(enableProfiling)));
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::enable_profiling));
    ASSERT_EQ(enableProfiling, value);
}

TEST_F(OVClassConfigTestCPU, smoke_PluginSetConfigMultiAppThreadSyncExecution) {
    ov::Core ie;
    auto value = false;

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::intel_cpu::multi_app_thread_sync_execution(true)));
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_TRUE(value);

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::intel_cpu::multi_app_thread_sync_execution(false)));
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_FALSE(value);
}

const auto bf16_if_can_be_emulated = ov::with_cpu_x86_avx512_core() ? ov::element::bf16 : ov::element::f32;
using ExpectedModeAndType = std::pair<ov::hint::ExecutionMode, ov::element::Type>;

const std::map<ov::hint::ExecutionMode, ExpectedModeAndType> expectedTypeByMode{
    {ov::hint::ExecutionMode::PERFORMANCE,
     {ov::hint::ExecutionMode::PERFORMANCE, expected_precision_for_performance_mode}},
    {ov::hint::ExecutionMode::ACCURACY, {ov::hint::ExecutionMode::ACCURACY, ov::element::dynamic}},
};

TEST_F(OVClassConfigTestCPU, smoke_PluginSetConfigExecutionModeExpectCorrespondingInferencePrecision) {
    ov::Core ie;
    const auto inference_precision_default = expected_precision_for_performance_mode;
    const auto execution_mode_default = ov::hint::ExecutionMode::PERFORMANCE;
    auto execution_mode_value = ov::hint::ExecutionMode::PERFORMANCE;
    auto inference_precision_value = ov::element::dynamic;

    // check default values
    OV_ASSERT_NO_THROW(inference_precision_value = ie.get_property("CPU", ov::hint::inference_precision));
    ASSERT_EQ(inference_precision_value, inference_precision_default);
    OV_ASSERT_NO_THROW(execution_mode_value = ie.get_property("CPU", ov::hint::execution_mode));
    ASSERT_EQ(execution_mode_value, execution_mode_default);

    for (const auto& m : expectedTypeByMode) {
        const auto execution_mode = m.first;
        const auto execution_mode_expected = m.second.first;
        const auto inference_precision_expected = m.second.second;

        OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::execution_mode(execution_mode)));
        OV_ASSERT_NO_THROW(execution_mode_value = ie.get_property("CPU", ov::hint::execution_mode));
        ASSERT_EQ(execution_mode_value, execution_mode_expected);

        OV_ASSERT_NO_THROW(inference_precision_value = ie.get_property("CPU", ov::hint::inference_precision));
        ASSERT_EQ(inference_precision_value, inference_precision_expected);
    }
}

TEST_F(OVClassConfigTestCPU, smoke_PluginSetConfigExecutionModeAndInferencePrecision) {
    ov::Core ie;
    const auto inference_precision_default = expected_precision_for_performance_mode;
    const auto execution_mode_default = ov::hint::ExecutionMode::PERFORMANCE;

    auto expect_execution_mode = [&](const ov::hint::ExecutionMode expected_value) {
        auto execution_mode_value = ov::hint::ExecutionMode::ACCURACY;
        OV_ASSERT_NO_THROW(execution_mode_value = ie.get_property("CPU", ov::hint::execution_mode));
        ASSERT_EQ(execution_mode_value, expected_value);
    };

    auto expect_inference_precision = [&](const ov::element::Type expected_value) {
        auto inference_precision_value = ov::element::dynamic;
        OV_ASSERT_NO_THROW(inference_precision_value = ie.get_property("CPU", ov::hint::inference_precision));
        ASSERT_EQ(inference_precision_value, expected_value);
    };

    // check default values
    expect_execution_mode(execution_mode_default);
    expect_inference_precision(inference_precision_default);
    // verify that conflicting property values work as expect
    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::execution_mode(ov::hint::ExecutionMode::PERFORMANCE)));
    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::inference_precision(ov::element::f32)));
    expect_execution_mode(ov::hint::ExecutionMode::PERFORMANCE); // inference_preicision does not affect execution_mode property itself
    expect_inference_precision(ov::element::f32); // inference_preicision has more priority than performance mode

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY)));
    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::inference_precision(bf16_if_can_be_emulated)));
    expect_execution_mode(ov::hint::ExecutionMode::ACCURACY);
    expect_inference_precision(bf16_if_can_be_emulated);
}

TEST_F(OVClassConfigTestCPU, smoke_PluginSetConfigLogLevel) {
    ov::Core ie;
    //check default value
    ov::Any value;
    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::log::level));
    ASSERT_EQ(value.as<ov::log::Level>(), ov::log::Level::NO);

    //check set and get
    const std::vector<ov::log::Level> logLevels = {
        ov::log::Level::ERR,
        ov::log::Level::NO,
        ov::log::Level::WARNING,
        ov::log::Level::INFO,
        ov::log::Level::DEBUG,
        ov::log::Level::TRACE};

    for (unsigned int i = 0; i < logLevels.size(); i++) {
        OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::log::level(logLevels[i])));
        OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::log::level));
        ASSERT_EQ(value.as<ov::log::Level>(), logLevels[i]);
    }

    // check throwing message
    auto property = ov::PropertyName(ov::log::level.name(), ov::PropertyMutability::RW);
    const std::string expect_message = std::string("Wrong value DUMMY VALUE for property key ")  +
        ov::log::level.name() + ". Expected only ov::log::Level::NO/ERR/WARNING/INFO/DEBUG/TRACE.";
    OV_EXPECT_THROW(ie.set_property("CPU", {{property, "DUMMY VALUE"}}),
            ov::Exception,
            testing::HasSubstr(expect_message));
}

TEST_F(OVClassConfigTestCPU, smoke_PluginCheckCPUExecutionDevice) {
    ov::Core ie;
    ov::Any value;

    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::execution_devices));
    ASSERT_EQ(value.as<std::string>(), "CPU");
}

TEST_F(OVClassConfigTestCPU, smoke_PluginCheckCPUDeviceType) {
    ov::Core ie;
    ov::Any value;

    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::device::type));
    ASSERT_EQ(value.as<ov::device::Type>(), ov::device::Type::INTEGRATED);
}

TEST_F(OVClassConfigTestCPU, smoke_PluginCheckCPUDeviceArchitecture) {
    ov::Core ie;
    ov::Any value;

    OV_ASSERT_NO_THROW(value = ie.get_property("CPU", ov::device::architecture));

#if defined(OPENVINO_ARCH_X86_64)
    ASSERT_EQ(value.as<std::string>(), "intel64");
#elif defined(OPENVINO_ARCH_X86)
    ASSERT_EQ(value.as<std::string>(), "ia32");
#elif defined(OPENVINO_ARCH_ARM)
    ASSERT_EQ(value.as<std::string>(), "armhf");
#elif defined(OPENVINO_ARCH_ARM64)
    ASSERT_EQ(value.as<std::string>(), "arm64");
#elif defined(OPENVINO_ARCH_RISCV64)
    ASSERT_EQ(value.as<std::string>(), "riscv");
#endif
}

#ifdef CPU_DEBUG_CAPS
void set_dump_ir_env(const std::string& value) {
#    ifdef _WIN32
    _putenv_s("OV_CPU_DUMP_IR", value.c_str());
#    else
    setenv("OV_CPU_DUMP_IR", value.c_str(), 1);
#    endif
}

class TransformationDumpDirTestCPU : public ::testing::Test {
protected:
    const std::filesystem::path root =
        std::filesystem::absolute(ov::test::utils::generateTestFilePrefix() + "_transformation_dump");
    const std::filesystem::path dump_dir = root / "dump";
    ov::Core core;  // keeps the plugin, and so its dump counters, loaded between compiles

    // An existing dump directory lets a relative name such as '..' resolve through it.
    void SetUp() override {
        std::filesystem::create_directories(dump_dir);
    }

    void TearDown() override {
        set_dump_ir_env("");
        std::filesystem::remove_all(root);
    }

    // Counts the IR files dumped to <dump_dir>/<single directory>/.
    size_t compile_and_count_contained_dumps(const std::string& model_name) {
        set_dump_ir_env("dir=" + dump_dir.string() + " transformations=prelpt");
        core.compile_model(ov::test::utils::make_conv_pool_relu(),
                           "CPU",
                           ov::trace_model_info(std::map<std::string, std::string>{{"model_name", model_name}}));
        return std::count_if(std::filesystem::recursive_directory_iterator(root),
                             std::filesystem::recursive_directory_iterator(),
                             [this](const std::filesystem::directory_entry& entry) {
                                 return entry.is_regular_file() && entry.path().parent_path().parent_path() == dump_dir;
                             });
    }
};

TEST_F(TransformationDumpDirTestCPU, smoke_RelativePathInModelNameStaysInDumpDirectory) {
    EXPECT_EQ(compile_and_count_contained_dumps("../outside"), 2);
}

TEST_F(TransformationDumpDirTestCPU, smoke_ParentDirectoryAsModelNameStaysInDumpDirectory) {
    EXPECT_EQ(compile_and_count_contained_dumps(".."), 2);
}

TEST_F(TransformationDumpDirTestCPU, smoke_AbsolutePathAsModelNameStaysInDumpDirectory) {
    EXPECT_EQ(compile_and_count_contained_dumps((root / "absolute").string()), 2);
}

TEST_F(TransformationDumpDirTestCPU, smoke_ModelNamesSharingDirectoryKeepAllDumps) {
    EXPECT_EQ(compile_and_count_contained_dumps("shared/name"), 2);
    EXPECT_EQ(compile_and_count_contained_dumps("shared_name"), 4);
}
#endif  // CPU_DEBUG_CAPS

TEST_F(OVClassConfigTestCPU, smoke_CpuPluginMultiAppThreadSyncDefaultIsFalse) {
    ov::Core core;
    bool value = true;
    OV_ASSERT_NO_THROW(value = core.get_property(deviceName,
                                                  ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_FALSE(value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuPluginSetMultiAppThreadSyncTrue) {
    ov::Core core;
    OV_ASSERT_NO_THROW(core.set_property(deviceName,
                                         ov::intel_cpu::multi_app_thread_sync_execution(true)));
    bool value = false;
    OV_ASSERT_NO_THROW(value = core.get_property(deviceName,
                                                  ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_TRUE(value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuPluginSetMultiAppThreadSyncFalse) {
    ov::Core core;
    // First set to true, then explicitly set back to false
    core.set_property(deviceName, ov::intel_cpu::multi_app_thread_sync_execution(true));
    OV_ASSERT_NO_THROW(core.set_property(deviceName,
                                         ov::intel_cpu::multi_app_thread_sync_execution(false)));
    bool value = true;
    OV_ASSERT_NO_THROW(value = core.get_property(deviceName,
                                                  ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_FALSE(value);
}
} // namespace
