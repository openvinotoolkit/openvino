// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "behavior/ov_plugin/properties_tests.hpp"

#include <cstdlib>
#include <filesystem>
#include <openvino/runtime/auto/properties.hpp>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#include "common_test_utils/common_utils.hpp"
#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/runtime/intel_gpu/properties.hpp"

#ifdef ENABLE_DEBUG_CAPS
#    include <cmath>

#    include "openvino/opsets/opset13.hpp"
#    include "openvino/runtime/exec_model_info.hpp"
#endif

using namespace ov::test::behavior;

namespace {

class ScopedEnvironmentVariable {
public:
    ScopedEnvironmentVariable(std::string name, const std::string& value) : m_name(std::move(name)) {
        if (const char* previous = std::getenv(m_name.c_str())) {
            m_had_previous = true;
            m_previous = previous;
        }
#ifdef _WIN32
        _putenv_s(m_name.c_str(), value.c_str());
#else
        ::setenv(m_name.c_str(), value.c_str(), 1);
#endif
    }

    ~ScopedEnvironmentVariable() {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), m_had_previous ? m_previous.c_str() : "");
#else
        if (m_had_previous) {
            ::setenv(m_name.c_str(), m_previous.c_str(), 1);
        } else {
            ::unsetenv(m_name.c_str());
        }
#endif
    }

    ScopedEnvironmentVariable(const ScopedEnvironmentVariable&) = delete;
    ScopedEnvironmentVariable& operator=(const ScopedEnvironmentVariable&) = delete;

private:
    std::string m_name;
    std::string m_previous;
    bool m_had_previous = false;
};

const std::vector<ov::AnyMap> gpu_properties = {
    {ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)},
    {ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT)},
};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTests,
                         OVPropertiesTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::ValuesIn(gpu_properties)),
                         OVPropertiesTests::getTestCaseName);

const std::vector<ov::AnyMap> gpu_setcore_properties = {
    {ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT),
     ov::hint::num_requests(2),
     ov::enable_profiling(false)}};
const std::vector<ov::AnyMap> gpu_compileModel_properties = {
    {ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY),
     ov::hint::num_requests(10),
     ov::hint::enable_cpu_pinning(true),
     ov::hint::enable_cpu_reservation(false),
     ov::enable_profiling(true)}};

INSTANTIATE_TEST_SUITE_P(smoke_gpuCompileModelBehaviorTests,
                         OVSetPropComplieModleGetPropTests,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_GPU),
                                            ::testing::ValuesIn(gpu_setcore_properties),
                                            ::testing::ValuesIn(gpu_compileModel_properties)),
                         OVSetPropComplieModleGetPropTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(nightly_OVClassCommon,
                         OVBasicPropertiesTestsP,
                         ::testing::Values(std::make_pair("openvino_intel_gpu_plugin", "GPU")));

// //
// // OV Class GetMetric
// //

INSTANTIATE_TEST_SUITE_P(nightly_gpuOVGetMetricPropsTest, OVGetMetricPropsTest, ::testing::Values("GPU"));

INSTANTIATE_TEST_SUITE_P(nightly_OVGetAvailableDevicesPropsTest,
                         OVGetAvailableDevicesPropsTest,
                         ::testing::Values("GPU"));

INSTANTIATE_TEST_SUITE_P(
    smoke_OVCheckGetSupportedROMetricsPropsTests,
    OVCheckGetSupportedROMetricsPropsTests,
    ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_GPU),
                       ::testing::ValuesIn(OVCheckGetSupportedROMetricsPropsTests::configureProperties(
                        { ov::device::uuid.name(), ov::device::luid.name(), ov::device::gops.name(), ov::device::type.name(), ov::device::full_name.name() }))),
    OVCheckGetSupportedROMetricsPropsTests::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(nightly_gpuOVCheckChangePropComplieModleGetPropTests_DEVICE_ID,
                         OVCheckChangePropComplieModleGetPropTests_DEVICE_ID,
                         ::testing::Combine(::testing::Values("GPU"),
                                            ::testing::Values(ov::AnyMap({}))),
                        OVCheckChangePropComplieModleGetPropTests_DEVICE_ID::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    smoke_OVCheckSetSupportedRWMetricsPropsTests,
    OVCheckSetSupportedRWMetricsPropsTests,
    ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_GPU),
                       ::testing::ValuesIn(OVCheckSetSupportedRWMetricsPropsTests::getRWMandatoryPropertiesValues(
                           {ov::hint::execution_mode.name()}))),
    OVCheckSetSupportedRWMetricsPropsTests::getTestCaseName);

//
// GPU specific metrics
//
using OVGetMetricPropsTest_GPU_DEVICE_TOTAL_MEM_SIZE = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_DEVICE_TOTAL_MEM_SIZE, GetMetricAndPrintNoThrow) {
    ov::Core ie;
    ov::Any p;

    OV_ASSERT_NO_THROW(p = ie.get_property(target_device, ov::intel_gpu::device_total_mem_size.name()));
    auto t = p.as<uint64_t>();

    std::cout << "GPU device total memory size: " << t << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::device_total_mem_size.name());
}

INSTANTIATE_TEST_SUITE_P(nightly_OVGetMetricPropsTest,
                         OVGetMetricPropsTest_GPU_DEVICE_TOTAL_MEM_SIZE,
                         ::testing::Values("GPU"));

using OVGetMetricPropsTest_GPU_UARCH_VERSION = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_UARCH_VERSION, GetMetricAndPrintNoThrow) {
    ov::Core ie;
    ov::Any p;

    OV_ASSERT_NO_THROW(p = ie.get_property(target_device, ov::intel_gpu::uarch_version.name()));
    auto t = p.as<std::string>();

    std::cout << "GPU device uarch: " << t << std::endl;
    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::uarch_version.name());
}

INSTANTIATE_TEST_SUITE_P(nightly_OVGetMetricPropsTest,
                         OVGetMetricPropsTest_GPU_UARCH_VERSION,
                         ::testing::Values("GPU"));

using OVGetMetricPropsTest_GPU_EXECUTION_UNITS_COUNT = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_EXECUTION_UNITS_COUNT, GetMetricAndPrintNoThrow) {
    ov::Core ie;
    ov::Any p;

    OV_ASSERT_NO_THROW(p = ie.get_property(target_device, ov::intel_gpu::execution_units_count.name()));
    auto t = p.as<int>();

    std::cout << "GPU EUs count: " << t << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::execution_units_count.name());
}

INSTANTIATE_TEST_SUITE_P(nightly_OVGetMetricPropsTest,
                         OVGetMetricPropsTest_GPU_EXECUTION_UNITS_COUNT,
                         ::testing::Values("GPU"));

using OVClassGetPropertyTest_GPU = OVClassBaseTestP;
TEST_P(OVClassGetPropertyTest_GPU, GetMetricAvailableDevicesAndPrintNoThrow) {
    ov::Core ie;

    std::vector<std::string> properties;
    OV_ASSERT_NO_THROW(properties = ie.get_property(target_device, ov::available_devices));

    std::cout << "AVAILABLE_DEVICES: ";
    for (const auto& prop : properties) {
        std::cout << prop << " ";
    }
    std::cout << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::available_devices);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricRangeForAsyncInferRequestsAndPrintNoThrow) {
    ov::Core ie;

    std::tuple<unsigned int, unsigned int, unsigned int> property;
    OV_ASSERT_NO_THROW(property = ie.get_property(target_device, ov::range_for_async_infer_requests));

    std::cout << "RANGE_FOR_ASYNC_INFER_REQUESTS: " << std::get<0>(property) << " " << std::get<1>(property) << " "
              << std::get<2>(property) << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::range_for_async_infer_requests);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricRangeForStreamsAndPrintNoThrow) {
    ov::Core ie;

    std::tuple<unsigned int, unsigned int> property;
    OV_ASSERT_NO_THROW(property = ie.get_property(target_device, ov::range_for_streams));

    std::cout << "RANGE_FOR_STREAMS: " << std::get<0>(property) << " " << std::get<1>(property) << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::range_for_streams);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricOptimalBatchSizeAndPrintNoThrow) {
    ov::Core ie;

    unsigned int property = 0;
    OV_ASSERT_NO_THROW(property = ie.get_property(target_device, ov::optimal_batch_size));

    std::cout << "OPTIMAL_BATCH_SIZE: " << property << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::optimal_batch_size);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricFullNameAndPrintNoThrow) {
    ov::Core ie;

    std::string property;
    OV_ASSERT_NO_THROW(property = ie.get_property(target_device, ov::device::full_name));

    std::cout << "FULL_DEVICE_NAME: " << property << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::device::full_name);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricTypeAndPrintNoThrow) {
    ov::Core ie;

    ov::device::Type property = ov::device::Type::INTEGRATED;
    OV_ASSERT_NO_THROW(property = ie.get_property(target_device, ov::device::type));

    std::cout << "DEVICE_TYPE: " << property << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::device::type);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricGopsAndPrintNoThrow) {
    ov::Core ie;

    std::map<ov::element::Type, float> properties;
    OV_ASSERT_NO_THROW(properties = ie.get_property(target_device, ov::device::gops));

    std::cout << "DEVICE_GOPS: " << std::endl;
    for (const auto& prop : properties) {
        std::cout << "- " << prop.first << ": " << prop.second << std::endl;
    }

    OV_ASSERT_PROPERTY_SUPPORTED(ov::device::gops);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricCapabilitiesAndPrintNoThrow) {
    ov::Core ie;

    std::vector<std::string> properties;
    OV_ASSERT_NO_THROW(properties = ie.get_property(target_device, ov::device::capabilities));

    std::cout << "OPTIMIZATION_CAPABILITIES: " << std::endl;
    for (const auto& prop : properties) {
        std::cout << "- " << prop << std::endl;
    }

    OV_ASSERT_PROPERTY_SUPPORTED(ov::device::capabilities);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricDeviceTotalMemSizeAndPrintNoThrow) {
    ov::Core ie;

    uint64_t property = 0;
    OV_ASSERT_NO_THROW(property = ie.get_property(target_device, ov::intel_gpu::device_total_mem_size));

    std::cout << "GPU_DEVICE_TOTAL_MEM_SIZE: " << property << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::device_total_mem_size);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricUarchVersionAndPrintNoThrow) {
    ov::Core ie;

    std::string property;
    OV_ASSERT_NO_THROW(property = ie.get_property(target_device, ov::intel_gpu::uarch_version));

    std::cout << "GPU_UARCH_VERSION: " << property << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::uarch_version);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricExecutionUnitsCountAndPrintNoThrow) {
    ov::Core ie;

    int32_t property = 0;
    OV_ASSERT_NO_THROW(property = ie.get_property(target_device, ov::intel_gpu::execution_units_count));

    std::cout << "GPU_EXECUTION_UNITS_COUNT: " << property << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::execution_units_count);
}

TEST_P(OVClassGetPropertyTest_GPU, GetMetricMemoryStatisticsAndPrintNoThrow) {
    ov::Core ie;

    std::map<std::string, uint64_t> properties;
    OV_ASSERT_NO_THROW(properties = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

    std::cout << "GPU_MEMORY_STATISTICS: " << std::endl;
    for (const auto& prop : properties) {
        std::cout << " " << prop.first << " - " << prop.second << std::endl;
    }

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::memory_statistics);
}

TEST_P(OVClassGetPropertyTest_GPU, GetAndSetPerformanceModeNoThrow) {
    ov::Core ie;

    ov::hint::PerformanceMode defaultMode{};
    OV_ASSERT_NO_THROW(defaultMode = ie.get_property(target_device, ov::hint::performance_mode));

    std::cout << "Default PERFORMANCE_HINT: \"" << defaultMode << "\"" << std::endl;

    ie.set_property(target_device, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
    ASSERT_EQ(ov::hint::PerformanceMode::LATENCY, ie.get_property(target_device, ov::hint::performance_mode));
    ie.set_property(target_device, ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT));
    ASSERT_EQ(ov::hint::PerformanceMode::THROUGHPUT, ie.get_property(target_device, ov::hint::performance_mode));

    OV_ASSERT_PROPERTY_SUPPORTED(ov::hint::performance_mode);
}

TEST_P(OVClassGetPropertyTest_GPU, GetAndSetEnableProfilingNoThrow) {
    ov::Core ie;

    bool defaultValue = false;
    OV_ASSERT_NO_THROW(defaultValue = ie.get_property(target_device, ov::enable_profiling));

    std::cout << "Default PERF_COUNT: " << defaultValue << std::endl;

    ie.set_property(target_device, ov::enable_profiling(true));
    ASSERT_EQ(true, ie.get_property(target_device, ov::enable_profiling));

    OV_ASSERT_PROPERTY_SUPPORTED(ov::enable_profiling);
}

TEST_P(OVClassGetPropertyTest_GPU, GetAndSetInferencePrecisionNoThrow) {
    ov::Core ie;
    auto value = ov::element::dynamic;
    const auto expected_default_precision = ov::element::f16;

    OV_ASSERT_NO_THROW(value = ie.get_property(target_device, ov::hint::inference_precision));
    ASSERT_EQ(expected_default_precision, value);

    const auto forced_precision = ov::element::f32;

    OV_ASSERT_NO_THROW(ie.set_property(target_device, ov::hint::inference_precision(forced_precision)));
    OV_ASSERT_NO_THROW(value = ie.get_property(target_device, ov::hint::inference_precision));
    ASSERT_EQ(value, forced_precision);

    const auto forced_precision_deprecated = ov::element::f16;
    OV_ASSERT_NO_THROW(ie.set_property(target_device, ov::hint::inference_precision(forced_precision_deprecated)));
    OV_ASSERT_NO_THROW(value = ie.get_property(target_device, ov::hint::inference_precision));
    ASSERT_EQ(value, forced_precision_deprecated);
}

TEST_P(OVClassGetPropertyTest_GPU, GetAndSetModelPriorityNoThrow) {
    ov::Core ie;

    ov::hint::Priority defaultValue{};
    OV_ASSERT_NO_THROW(defaultValue = ie.get_property(target_device, ov::hint::model_priority));

    std::cout << "Default model_priority: " << defaultValue << std::endl;

    ie.set_property(target_device, ov::hint::model_priority(ov::hint::Priority::HIGH));
    ASSERT_EQ(ov::hint::Priority::HIGH, ie.get_property(target_device, ov::hint::model_priority));
    ASSERT_EQ(ov::hint::Priority::MEDIUM, ie.get_property(target_device, ov::intel_gpu::hint::queue_priority));
    ie.set_property(target_device, ov::hint::model_priority(ov::hint::Priority::LOW));
    ASSERT_EQ(ov::hint::Priority::LOW, ie.get_property(target_device, ov::hint::model_priority));
    ASSERT_EQ(ov::hint::Priority::MEDIUM, ie.get_property(target_device, ov::intel_gpu::hint::queue_priority));
    ie.set_property(target_device, ov::hint::model_priority(ov::hint::Priority::MEDIUM));
    ASSERT_EQ(ov::hint::Priority::MEDIUM, ie.get_property(target_device, ov::hint::model_priority));
    ASSERT_EQ(ov::hint::Priority::MEDIUM, ie.get_property(target_device, ov::intel_gpu::hint::queue_priority));
    ie.set_property(target_device, ov::intel_gpu::hint::queue_priority(ov::hint::Priority::HIGH));
    ASSERT_EQ(ov::hint::Priority::HIGH, ie.get_property(target_device, ov::intel_gpu::hint::queue_priority));

    OV_ASSERT_PROPERTY_SUPPORTED(ov::hint::model_priority);
}

TEST_P(OVClassGetPropertyTest_GPU, GetAndSetQueuePriorityNoThrow) {
    ov::Core ie;

    ov::hint::Priority defaultValue{};
    OV_ASSERT_NO_THROW(defaultValue = ie.get_property(target_device, ov::intel_gpu::hint::queue_priority));

    std::cout << "Default GPU_QUEUE_PRIORITY: " << defaultValue << std::endl;

    ie.set_property(target_device, ov::intel_gpu::hint::queue_priority(ov::hint::Priority::HIGH));
    ASSERT_EQ(ov::hint::Priority::HIGH, ie.get_property(target_device, ov::intel_gpu::hint::queue_priority));
    ie.set_property(target_device, ov::intel_gpu::hint::queue_priority(ov::hint::Priority::LOW));
    ASSERT_EQ(ov::hint::Priority::LOW, ie.get_property(target_device, ov::intel_gpu::hint::queue_priority));
    ie.set_property(target_device, ov::intel_gpu::hint::queue_priority(ov::hint::Priority::MEDIUM));
    ASSERT_EQ(ov::hint::Priority::MEDIUM, ie.get_property(target_device, ov::intel_gpu::hint::queue_priority));

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::hint::queue_priority);
}

TEST_P(OVClassGetPropertyTest_GPU, GetAndSetThrottleLevelNoThrow) {
    ov::Core ie;

    ov::intel_gpu::hint::ThrottleLevel defaultValue{};
    OV_ASSERT_NO_THROW(defaultValue = ie.get_property(target_device, ov::intel_gpu::hint::queue_throttle));

    std::cout << "Default GPU_QUEUE_THROTTLE: " << defaultValue << std::endl;

    ie.set_property(target_device, ov::intel_gpu::hint::queue_throttle(ov::intel_gpu::hint::ThrottleLevel::HIGH));
    ASSERT_EQ(ov::intel_gpu::hint::ThrottleLevel::HIGH,
              ie.get_property(target_device, ov::intel_gpu::hint::queue_throttle));
    ie.set_property(target_device, ov::intel_gpu::hint::queue_throttle(ov::intel_gpu::hint::ThrottleLevel::LOW));
    ASSERT_EQ(ov::intel_gpu::hint::ThrottleLevel::LOW,
              ie.get_property(target_device, ov::intel_gpu::hint::queue_throttle));
    ie.set_property(target_device, ov::intel_gpu::hint::queue_throttle(ov::intel_gpu::hint::ThrottleLevel::MEDIUM));
    ASSERT_EQ(ov::intel_gpu::hint::ThrottleLevel::MEDIUM,
              ie.get_property(target_device, ov::intel_gpu::hint::queue_throttle));

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::hint::queue_throttle);
}

TEST_P(OVClassGetPropertyTest_GPU, CanSetDefaultValueBackToPluginNewAPI) {
    ov::Core ie;

    std::vector<ov::PropertyName> properties;
    OV_ASSERT_NO_THROW(properties = ie.get_property(target_device, ov::supported_properties));

    std::cout << "SUPPORTED_PROPERTIES:" << std::endl;
    for (const auto& property : properties) {
        ov::Any prop;
        if (property.is_mutable()) {
            std::cout << "RW: " << property << " ";
            OV_ASSERT_NO_THROW(prop = ie.get_property(target_device, property));
            prop.print(std::cout);
            std::cout << std::endl;
            OV_ASSERT_NO_THROW(ie.set_property(target_device, {{property, prop}}));
        } else {
            std::cout << "RO: " << property << " ";
            OV_ASSERT_NO_THROW(prop = ie.get_property(target_device, property));
            prop.print(std::cout);
            std::cout << std::endl;
        }
    }

    OV_ASSERT_PROPERTY_SUPPORTED(ov::supported_properties);
}

INSTANTIATE_TEST_SUITE_P(nightly_OVGetMetricPropsTest, OVClassGetPropertyTest_GPU, ::testing::Values("GPU"));

using OVGetMetricPropsTest_GPU_OPTIMAL_BATCH_SIZE = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_OPTIMAL_BATCH_SIZE, GetMetricAndPrintNoThrow) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    ov::Core ie;
    unsigned int p = 0;

    ov::AnyMap _options = {ov::hint::model(simpleNetwork)};
    OV_ASSERT_NO_THROW(p = ie.get_property(target_device, ov::optimal_batch_size.name(), _options).as<unsigned int>());

    std::cout << "GPU device optimal batch size: " << p << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::optimal_batch_size);
}

INSTANTIATE_TEST_SUITE_P(nightly_OVClassCompiledModelGetPropertyTest,
                         OVGetMetricPropsTest_GPU_OPTIMAL_BATCH_SIZE,
                         ::testing::Values("GPU"));

using OVGetMetricPropsTest_GPU_MAX_BATCH_SIZE_DEFAULT = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_MAX_BATCH_SIZE_DEFAULT, GetMetricAndPrintNoThrow) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    ov::Core ie;
    unsigned int p = 0;

    ov::AnyMap _options = {ov::hint::model(simpleNetwork)};
    OV_ASSERT_NO_THROW(p = ie.get_property(target_device, ov::max_batch_size.name(), _options).as<unsigned int>());

    std::cout << "GPU device max available batch size: " << p << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::max_batch_size);
}

INSTANTIATE_TEST_SUITE_P(nightly_IEClassExecutableNetworkGetMetricTest,
                         OVGetMetricPropsTest_GPU_MAX_BATCH_SIZE_DEFAULT,
                         ::testing::Values("GPU"));

using OVGetMetricPropsTest_GPU_MAX_BATCH_SIZE_STREAM_DEVICE_MEM = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_MAX_BATCH_SIZE_STREAM_DEVICE_MEM, GetMetricAndPrintNoThrow) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    ov::Core ie;
    unsigned int p = 0;
    auto exec_net1 = ie.compile_model(simpleNetwork, target_device);

    uint32_t n_streams = 2;
    int64_t available_device_mem_size = 1073741824;
    ov::AnyMap _options = {ov::hint::model(simpleNetwork),
                           ov::num_streams(n_streams),
                           ov::intel_gpu::hint::available_device_mem(available_device_mem_size)};

    OV_ASSERT_NO_THROW(p = ie.get_property(target_device, ov::max_batch_size.name(), _options).as<unsigned int>());

    std::cout << "GPU device max available batch size: " << p << std::endl;

    OV_ASSERT_PROPERTY_SUPPORTED(ov::max_batch_size);
}

INSTANTIATE_TEST_SUITE_P(nightly_IEClassExecutableNetworkGetMetricTest,
                         OVGetMetricPropsTest_GPU_MAX_BATCH_SIZE_STREAM_DEVICE_MEM,
                         ::testing::Values("GPU"));

using OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_DEFAULT = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_DEFAULT, GetMetricAndPrintNoThrow) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    ov::Core ie;
    std::map<std::string, uint64_t> p;

    auto exec_net = ie.compile_model(simpleNetwork, target_device);

    OV_ASSERT_NO_THROW(p = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

    ASSERT_FALSE(p.empty());
    std::cout << "Memory Statistics: " << std::endl;
    ASSERT_TRUE(std::any_of(p.begin(), p.end(), [](const auto& p){return !p.second;}));

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::memory_statistics);
}

INSTANTIATE_TEST_SUITE_P(nightly_IEClassGetMetricTest,
                         OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_DEFAULT,
                         ::testing::Values("GPU"));

using OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_MULTIPLE_NETWORKS = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_MULTIPLE_NETWORKS, GetMetricAndPrintNoThrow) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    ov::Core ie;
    std::map<std::string, uint64_t> t1;
    std::map<std::string, uint64_t> t2;

    auto exec_net1 = ie.compile_model(simpleNetwork, target_device);

    OV_ASSERT_NO_THROW(t1 = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

    ASSERT_FALSE(t1.empty());
    ASSERT_TRUE(std::any_of(t1.begin(), t1.end(), [](const auto& p){return !p.second;}));

    auto exec_net2 = ie.compile_model(simpleNetwork, target_device);

    OV_ASSERT_NO_THROW(t2 = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

    ASSERT_FALSE(t2.empty());
    for (auto&& kv : t2) {
        auto iter = t1.find(kv.first);
        if (iter != t1.end()) {
            ASSERT_EQ(kv.second, t1[kv.first] * 2);
        }
    }

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::memory_statistics);
}

INSTANTIATE_TEST_SUITE_P(nightly_IEClassGetMetricTest,
                         OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_MULTIPLE_NETWORKS,
                         ::testing::Values("GPU"));

using OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_CHECK_VALUES = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_CHECK_VALUES, GetMetricAndPrintNoThrow) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    ov::Core ie;
    std::map<std::string, uint64_t> t1;

    OV_ASSERT_NO_THROW(t1 = ie.get_property(target_device, ov::intel_gpu::memory_statistics));
    ASSERT_FALSE(t1.empty());
    for (const auto& kv : t1) {
        ASSERT_EQ(kv.second, 0);
    }

    {
        auto exec_net1 = ie.compile_model(simpleNetwork, target_device);

        std::map<std::string, uint64_t> t2;
        OV_ASSERT_NO_THROW(t2 = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

        ASSERT_FALSE(t2.empty());
        ASSERT_TRUE(std::any_of(t2.begin(), t2.end(), [](const auto& p){return !p.second;}));
        {
            auto exec_net2 = ie.compile_model(actualNetwork, target_device);

            std::map<std::string, uint64_t> t3;
            OV_ASSERT_NO_THROW(t3 = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

            ASSERT_FALSE(t3.empty());
            ASSERT_TRUE(std::any_of(t3.begin(), t3.end(), [](const auto& p){return !p.second;}));
        }
        std::map<std::string, uint64_t> t4;
        OV_ASSERT_NO_THROW(t4 = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

        ASSERT_FALSE(t4.empty());
        for (auto&& kv : t4) {
            if (kv.first.find("_cur") != std::string::npos) {
                auto iter = t2.find(kv.first);
                if (iter != t2.end()) {
                    ASSERT_EQ(t2[kv.first], kv.second);
                }
            }
        }
    }
    std::map<std::string, uint64_t> t5;
    OV_ASSERT_NO_THROW(t5 = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

    ASSERT_FALSE(t5.empty());
    for (auto&& kv : t5) {
        ASSERT_EQ(kv.second, 0);
    }

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::memory_statistics);
}

INSTANTIATE_TEST_SUITE_P(nightly_IEClassGetMetricTest,
                         OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_CHECK_VALUES,
                         ::testing::Values("GPU"));

using OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_MULTI_THREADS = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_MULTI_THREADS, GetMetricAndPrintNoThrow) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED()
    ov::Core ie;
    std::map<std::string, uint64_t> t1;
    std::map<std::string, uint64_t> t2;

    std::atomic<uint32_t> counter{0u};
    std::vector<std::thread> threads(2);
    // key: thread id, value: executable network
    std::map<uint32_t, ov::CompiledModel> exec_net_map;
    std::vector<std::shared_ptr<ov::Model>> networks;
    networks.emplace_back(simpleNetwork);
    networks.emplace_back(simpleNetwork);

    auto exec_net1 = ie.compile_model(simpleNetwork, target_device);

    OV_ASSERT_NO_THROW(t1 = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

    ASSERT_FALSE(t1.empty());
    ASSERT_TRUE(std::any_of(t1.begin(), t1.end(), [](const auto& p){return !p.second;}));

    for (auto& thread : threads) {
        thread = std::thread([&]() {
            auto value = counter++;
            exec_net_map[value] = ie.compile_model(networks[value], target_device);
        });
    }

    for (auto& thread : threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }

    OV_ASSERT_NO_THROW(t2 = ie.get_property(target_device, ov::intel_gpu::memory_statistics));

    ASSERT_FALSE(t2.empty());
    for (auto&& kv : t2) {
        auto iter = t1.find(kv.first);
        if (iter != t1.end()) {
            ASSERT_EQ(kv.second, t1[kv.first] * 3);
        }
    }

    OV_ASSERT_PROPERTY_SUPPORTED(ov::intel_gpu::memory_statistics);
}

INSTANTIATE_TEST_SUITE_P(nightly_IEClassGetMetricTest,
                         OVGetMetricPropsTest_GPU_MEMORY_STATISTICS_MULTI_THREADS,
                         ::testing::Values("GPU"));

using OVGetMetricPropsTest_CACHING_PROPERTIES = OVClassBaseTestP;
TEST_P(OVGetMetricPropsTest_CACHING_PROPERTIES, smoke_GetMetricAndPrintNoThrow) {
    ov::Core ie = ov::test::utils::create_core();
    std::vector<ov::PropertyName> caching_properties = {};
    const std::vector<ov::PropertyName> expected_properties = {ov::device::architecture.name(),
                                                               ov::intel_gpu::execution_units_count.name(),
                                                               ov::hint::inference_precision.name(),
                                                               ov::hint::execution_mode.name(),
                                                               ov::hint::performance_mode.name(),
                                                               ov::hint::dynamic_quantization_group_size.name(),
                                                               ov::hint::activations_scale_factor.name(),
                                                               ov::hint::kv_cache_precision.name(),
                                                               ov::intel_gpu::runtime_type.name(),
                                                               ov::intel_gpu::export_hsm_format.name(),
                                                               ov::intel_gpu::enable_experimental_mixed_swiglu.name()};

    OV_ASSERT_NO_THROW(caching_properties = ie.get_property(target_device, ov::internal::caching_properties));

    std::cout << "GPU Caching properties: " << std::endl;
    for (auto& prop : caching_properties) {
        std::cout << prop << std::endl;
    }

    ASSERT_EQ(caching_properties.size(), expected_properties.size());

    for (const auto& property_name : expected_properties) {
        ASSERT_TRUE(std::find(caching_properties.begin(), caching_properties.end(), property_name) !=
                    caching_properties.end());
    }
}

TEST_P(OVGetMetricPropsTest_CACHING_PROPERTIES, smoke_GetCachingPropertiesDoesNotReadSwiGLUEnvironment) {
    ov::Core core = ov::test::utils::create_core();
    for (const char* value : {"false", "true"}) {
        SCOPED_TRACE(value);
        ScopedEnvironmentVariable env("OV_GPU_ENABLE_EXPERIMENTAL_MIXED_SWIGLU", value);
        EXPECT_NO_THROW(core.get_property(target_device, ov::internal::caching_properties));
    }
}

TEST_P(OVGetMetricPropsTest_CACHING_PROPERTIES, smoke_SwiGLUEnvironmentDoesNotInvalidateCache) {
    ov::Core core = ov::test::utils::create_core();
    const auto cache = ov::test::utils::generateTestFilePrefix() + "_swiglu_cache";
    struct CacheCleanup {
        std::string path;
        ~CacheCleanup() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
            EXPECT_FALSE(error) << error.message();
        }
    } cleanup{cache};
    core.set_property(ov::cache_dir(cache));
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{parameter}, ov::ParameterVector{parameter});
    ScopedEnvironmentVariable clear_env("OV_GPU_ENABLE_EXPERIMENTAL_MIXED_SWIGLU", "");
    auto first = core.compile_model(model, target_device);
    EXPECT_FALSE(first.get_property(ov::loaded_from_cache));
    std::stringstream blob(std::ios::in | std::ios::out | std::ios::binary);
    first.export_model(blob);
    {
        ScopedEnvironmentVariable env("OV_GPU_ENABLE_EXPERIMENTAL_MIXED_SWIGLU", "true");
        EXPECT_NO_THROW(core.get_property(target_device, ov::internal::caching_properties));
        EXPECT_NO_THROW(core.query_model(model, target_device));
        EXPECT_NO_THROW(core.get_property(target_device, ov::max_batch_size.name(), ov::AnyMap{ov::hint::model(model)}));
        auto cached = core.compile_model(model, target_device);
        EXPECT_TRUE(cached.get_property(ov::loaded_from_cache));
        EXPECT_FALSE(cached.get_property(ov::intel_gpu::enable_experimental_mixed_swiglu));
        blob.seekg(0);
        EXPECT_FALSE(core.import_model(blob, target_device).get_property(ov::intel_gpu::enable_experimental_mixed_swiglu));
    }
    EXPECT_TRUE(core.compile_model(model, target_device).get_property(ov::loaded_from_cache));
}

TEST_P(OVGetMetricPropsTest_CACHING_PROPERTIES, smoke_SwiGLUGlobalPropertyAndModelOverrideUseSeparateCaches) {
    ov::Core core = ov::test::utils::create_core();
    const auto cache = ov::test::utils::generateTestFilePrefix() + "_swiglu_global_cache";
    struct CacheCleanup {
        std::string path;
        ~CacheCleanup() {
            std::error_code error;
            std::filesystem::remove_all(path, error);
            EXPECT_FALSE(error) << error.message();
        }
    } cleanup{cache};
    core.set_property(ov::cache_dir(cache));
    core.set_property(target_device, ov::intel_gpu::enable_experimental_mixed_swiglu(true));
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{parameter}, ov::ParameterVector{parameter});

    auto global = core.compile_model(model, target_device);
    EXPECT_TRUE(global.get_property(ov::intel_gpu::enable_experimental_mixed_swiglu));
    EXPECT_FALSE(global.get_property(ov::loaded_from_cache));

    auto overridden = core.compile_model(model, target_device, ov::intel_gpu::enable_experimental_mixed_swiglu(false));
    EXPECT_FALSE(overridden.get_property(ov::intel_gpu::enable_experimental_mixed_swiglu));
    EXPECT_FALSE(overridden.get_property(ov::loaded_from_cache));

    auto cached_global = core.compile_model(model, target_device);
    EXPECT_TRUE(cached_global.get_property(ov::intel_gpu::enable_experimental_mixed_swiglu));
    EXPECT_TRUE(cached_global.get_property(ov::loaded_from_cache));

    auto cached_override = core.compile_model(model, target_device, ov::intel_gpu::enable_experimental_mixed_swiglu(false));
    EXPECT_FALSE(cached_override.get_property(ov::intel_gpu::enable_experimental_mixed_swiglu));
    EXPECT_TRUE(cached_override.get_property(ov::loaded_from_cache));
}

#ifdef ENABLE_DEBUG_CAPS
TEST(MixedSwiGLUFullPipeline, smoke_DisabledBackendFusionKeepsHalfWeights) {
    namespace ops = ov::opset13;
    constexpr size_t width = 64;
    constexpr size_t outputs = 7;
    const ov::float16 weight{0.02F};
    auto input = std::make_shared<ops::Parameter>(ov::element::f32, ov::Shape{1, 1, width});
    auto weights = ops::Constant::create(ov::element::f16, ov::Shape{2 * outputs, width}, {weight});
    auto convert = std::make_shared<ops::Convert>(weights, ov::element::f32);
    auto matmul = std::make_shared<ops::MatMul>(input, convert, false, true);
    auto split = std::make_shared<ops::VariadicSplit>(matmul,
                                                      ops::Constant::create(ov::element::i64, ov::Shape{}, {-1}),
                                                      ops::Constant::create(ov::element::i64, ov::Shape{2}, {outputs, outputs}));
    auto product = std::make_shared<ops::Multiply>(std::make_shared<ops::Swish>(split->output(0)), split->output(1));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{input});
    ScopedEnvironmentVariable enable_fusion("OV_GPU_DISABLE_FC_SWIGLU_FUSION", "0");
    ov::Core core;
    const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32),
                            ov::intel_gpu::enable_experimental_mixed_swiglu(true),
                            ov::enable_profiling(true),
                            ov::num_streams(1)};
    auto fused = core.compile_model(model, "GPU", config);
    auto fused_request = fused.create_infer_request();
    std::fill_n(fused_request.get_input_tensor().data<float>(), width, 0.5F);
    fused_request.infer();
    const auto fused_profile = fused_request.get_profiling_info();
    if (std::none_of(fused_profile.begin(), fused_profile.end(), [](const ov::ProfilingInfo& info) {
            return info.status == ov::ProfilingInfo::Status::EXECUTED && info.exec_type.find("fully_connected_gpu_swiglu_mixed") != std::string::npos;
        })) {
        GTEST_SKIP() << "The device does not select the experimental mixed SwiGLU kernel";
    }

    ScopedEnvironmentVariable disable_fusion("OV_GPU_DISABLE_FC_SWIGLU_FUSION", "1");
    auto fallback = core.compile_model(model, "GPU", config);
    auto request = fallback.create_infer_request();
    std::fill_n(request.get_input_tensor().data<float>(), width, 0.5F);
    request.infer();

    bool executed_swiglu = false;
    for (const auto& info : request.get_profiling_info()) {
        if (info.status == ov::ProfilingInfo::Status::EXECUTED) {
            EXPECT_EQ(info.exec_type.find("fully_connected_gpu_swiglu_mixed"), std::string::npos);
            executed_swiglu |= info.exec_type.find("swiglu_gpu") != std::string::npos;
        }
    }
    EXPECT_TRUE(executed_swiglu);
    std::shared_ptr<ov::Node> fc;
    std::shared_ptr<ov::Node> swiglu;
    for (const auto& node : fallback.get_runtime_model()->get_ordered_ops()) {
        const auto& info = node->get_rt_info();
        const auto type = info.find(ov::exec_model_info::LAYER_TYPE);
        if (type != info.end() && type->second.as<std::string>() == "FullyConnected") {
            ASSERT_EQ(fc, nullptr);
            fc = node;
        } else if (type != info.end() && type->second.as<std::string>() == "swiglu") {
            ASSERT_EQ(swiglu, nullptr);
            swiglu = node;
        }
    }
    ASSERT_NE(fc, nullptr);
    ASSERT_NE(swiglu, nullptr);
    ASSERT_NE(fc->get_rt_info().find("weights_precision"), fc->get_rt_info().end());
    EXPECT_EQ(fc->get_rt_info().at("weights_precision").as<std::string>(), "f16");
    ASSERT_EQ(swiglu->get_input_size(), 1);
    EXPECT_EQ(swiglu->get_input_node_shared_ptr(0), fc);
    const float projection = static_cast<float>(weight) * 0.5F * width;
    const float expected = projection / (1.0F + std::exp(-projection)) * projection;
    auto result = request.get_output_tensor();
    ASSERT_EQ(result.get_size(), outputs);
    for (size_t i = 0; i < outputs; ++i) {
        EXPECT_NEAR(result.data<const float>()[i], expected, 2e-6F);
        EXPECT_NEAR(result.data<const float>()[i], fused_request.get_output_tensor().data<const float>()[i], 2e-6F);
    }
}
#endif

INSTANTIATE_TEST_SUITE_P(nightly_OVGetMetricPropsTest,
                         OVGetMetricPropsTest_CACHING_PROPERTIES,
                         ::testing::Values("GPU"));

// GetConfig / SetConfig for specific device

INSTANTIATE_TEST_SUITE_P(nightly_OVClassSpecificDevice0Test, OVSpecificDeviceSetConfigTest, ::testing::Values("GPU.0", "GPU.1"),
    [](const testing::TestParamInfo<OVSpecificDeviceSetConfigTest::ParamType>& info) {return info.param;});

INSTANTIATE_TEST_SUITE_P(nightly_OVClassSpecificDevice0Test, OVSpecificDeviceGetConfigTest, ::testing::Values("GPU.0", "GPU.1"),
    [](const testing::TestParamInfo<OVSpecificDeviceSetConfigTest::ParamType>& info) {return info.param;});

INSTANTIATE_TEST_SUITE_P(nightly_OVClassSpecificDevice0Test, OVSpecificDeviceTestSetConfig, ::testing::Values("GPU.0", "GPU.1"),
    [](const testing::TestParamInfo<OVSpecificDeviceSetConfigTest::ParamType>& info) {return info.param;});

// Set default device ID

INSTANTIATE_TEST_SUITE_P(nightly_OVClassSetDefaultDeviceIDPropTest,
                         OVClassSetDefaultDeviceIDPropTest,
                         ::testing::Values(std::make_pair("GPU", "1")));

//
// OV Class GetConfig
//

INSTANTIATE_TEST_SUITE_P(nightly_OVPropertiesDefaultSupportedTests,
                         OVPropertiesDefaultSupportedTests,
                         ::testing::Values("GPU"));
}  // namespace
