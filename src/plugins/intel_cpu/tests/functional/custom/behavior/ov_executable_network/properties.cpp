// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/properties.hpp"

#include <algorithm>
#include <gtest/gtest.h>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/subgraph_builders/matmul_bias.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "internal_properties.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/intel_cpu/properties.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "utils/properties_test.hpp"

#if defined(_WIN32)
#    include <windows.h>
#endif

namespace {

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkSupportedPropertiesAreAvailable) {
    auto RO_property = [](const std::string& propertyName) {
        return ov::PropertyName(propertyName, ov::PropertyMutability::RO);
    };

    std::vector<ov::PropertyName> expectedSupportedProperties{
        // read only
        RO_property(ov::supported_properties.name()),
        RO_property(ov::model_name.name()),
        RO_property(ov::optimal_number_of_infer_requests.name()),
        RO_property(ov::num_streams.name()),
        RO_property(ov::inference_num_threads.name()),
        RO_property(ov::enable_profiling.name()),
        RO_property(ov::hint::inference_precision.name()),
        RO_property(ov::hint::performance_mode.name()),
        RO_property(ov::hint::execution_mode.name()),
        RO_property(ov::hint::num_requests.name()),
        RO_property(ov::hint::enable_cpu_pinning.name()),
        RO_property(ov::hint::enable_cpu_reservation.name()),
        RO_property(ov::hint::scheduling_core_type.name()),
        RO_property(ov::hint::model_distribution_policy.name()),
        RO_property(ov::hint::enable_hyper_threading.name()),
        RO_property(ov::execution_devices.name()),
        RO_property(ov::intel_cpu::denormals_optimization.name()),
        RO_property(ov::log::level.name()),
        RO_property(ov::intel_cpu::sparse_weights_decompression_rate.name()),
        RO_property(ov::intel_cpu::multi_app_thread_sync_execution.name()),
        RO_property(ov::intel_cpu::enable_tensor_parallel.name()),
        RO_property(ov::intel_cpu::tbb_partitioner.name()),
        RO_property(ov::hint::dynamic_quantization_group_size.name()),
        RO_property(ov::hint::activations_scale_factor.name()),
        RO_property(ov::hint::kv_cache_precision.name()),
        RO_property(ov::key_cache_precision.name()),
        RO_property(ov::value_cache_precision.name()),
        RO_property(ov::key_cache_group_size.name()),
        RO_property(ov::value_cache_group_size.name()),
        RO_property(ov::runtime_requirements.name())
    };

    ov::Core ie;
    std::vector<ov::PropertyName> supportedProperties;
    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName);
    OV_ASSERT_NO_THROW(supportedProperties = compiledModel.get_property(ov::supported_properties));
    // the order of supported properties does not matter, sort to simplify the comparison
    std::sort(expectedSupportedProperties.begin(), expectedSupportedProperties.end());
    std::sort(supportedProperties.begin(), supportedProperties.end());

    ASSERT_EQ(supportedProperties, expectedSupportedProperties);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkGetROPropertiesDoesNotThrow) {
    ov::Core ie;
    std::vector<ov::PropertyName> properties;

    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName);

    OV_ASSERT_NO_THROW(properties = compiledModel.get_property(ov::supported_properties));

    for (const auto& property : properties) {
        OV_ASSERT_NO_THROW((void)compiledModel.get_property(property));
    }
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkSetROPropertiesThrow) {
    ov::Core ie;
    std::vector<ov::PropertyName> properties;

    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName);

    OV_ASSERT_NO_THROW(properties = compiledModel.get_property(ov::supported_properties));

    for (auto it = properties.begin(); it != properties.end(); ++it) {
        ASSERT_TRUE(it != properties.end());
        ASSERT_FALSE(it->is_mutable());
        ASSERT_THROW(compiledModel.set_property({{*it, "DUMMY VALUE"}}), ov::Exception);
    }
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckCoreStreamsHasHigherPriorityThanThroughputHint) {
    ov::Core ie;
    int32_t streams = 1;  // throughput hint should apply higher number of streams
    int32_t value = 0;

    OV_ASSERT_NO_THROW(ie.set_property(deviceName, ov::num_streams(streams)));
    OV_ASSERT_NO_THROW(ie.set_property(deviceName, ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT)));

    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName);
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::num_streams));
    ASSERT_EQ(streams, value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckCoreStreamsHasHigherPriorityThanLatencyHint) {
    ov::Core ie;
    int32_t streams = ov::get_number_of_cpu_cores();  // latency hint should apply lower number of streams
    int32_t value = 0;

    OV_ASSERT_NO_THROW(ie.set_property(deviceName, ov::num_streams(streams)));
    OV_ASSERT_NO_THROW(ie.set_property(deviceName, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)));

    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName);
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::num_streams));
    // A cgroup can provide fewer inference threads than physical cores. Each stream needs at least one.
    const auto threads = compiledModel.get_property(ov::inference_num_threads);
    ASSERT_GT(threads, 0);
    ASSERT_EQ(std::min(streams, threads), value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckModelStreamsHasHigherPriorityThanLatencyHint) {
    ov::Core ie;
    int32_t streams = ov::get_number_of_cpu_cores();  // latency hint should apply lower number of streams
    int32_t value = 0;

    OV_ASSERT_NO_THROW(ie.set_property(deviceName, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)));

    ov::AnyMap config;
    config[ov::num_streams.name()] = streams;
    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName, config);

    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::num_streams));
    const auto threads = compiledModel.get_property(ov::inference_num_threads);
    ASSERT_GT(threads, 0);
    ASSERT_EQ(std::min(streams, threads), value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckModelStreamsHasHigherPriorityThanThroughputHint) {
    ov::Core ie;
    int32_t streams = 1;  // throughput hint should apply higher number of streams
    int32_t value = 0;

    ov::AnyMap config;
    config[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::THROUGHPUT;
    config[ov::num_streams.name()] = streams;

    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName, config);

    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::num_streams));
    ASSERT_EQ(streams, value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckModelZeroStreams) {
    ov::Core ie;
    int32_t streams = 0;
    int32_t value = -1;

    OV_ASSERT_NO_THROW(ie.set_property(deviceName, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)));

    ov::AnyMap config;
    config[ov::num_streams.name()] = streams;
    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName, config);

    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::num_streams));

    ASSERT_EQ(streams, value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckMultiAppThreadSyncExecutionWithZeroStreams) {
    ov::Core ie;
    ov::CompiledModel compiledModel;
    bool value = false;
    ov::AnyMap config = {ov::num_streams(0), ov::intel_cpu::multi_app_thread_sync_execution(true)};

    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::intel_cpu::multi_app_thread_sync_execution));

    ASSERT_TRUE(value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckExclusiveAsyncDisablesMultiAppThreadSyncExecution) {
    ov::Core ie;
    ov::CompiledModel compiledModel;
    bool value = true;
    ov::AnyMap config = {ov::num_streams(4),
                         ov::internal::exclusive_async_requests(true),
                         ov::intel_cpu::multi_app_thread_sync_execution(true)};

    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::intel_cpu::multi_app_thread_sync_execution));

    ASSERT_FALSE(value);
}

// Tensor-parallel sub-streams are not supported in caller-thread mode: compile must succeed and
// fall back to the regular async pipeline, reporting the effective value as false.
TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckTensorParallelDisablesMultiAppThreadSyncExecution) {
    ov::Core ie;
    std::shared_ptr<ov::Model> tensorParallelModel = ov::test::utils::make_matmul_bias();
    std::set<ov::hint::ModelDistributionPolicy> modelDistributionPolicy = {
        ov::hint::ModelDistributionPolicy::TENSOR_PARALLEL};
    ov::AnyMap config = {{ov::hint::model_distribution_policy.name(), modelDistributionPolicy},
                         {ov::intel_cpu::enable_tensor_parallel.name(), true},
                         {ov::num_streams.name(), 1},
                         {ov::inference_num_threads.name(), 1},
                         {ov::hint::enable_cpu_pinning.name(), false},
                         {ov::intel_cpu::multi_app_thread_sync_execution.name(), true}};

    ov::CompiledModel compiledModel;
    bool value = true;
    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(tensorParallelModel, deviceName, config));
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_FALSE(value);

    auto request = compiledModel.create_infer_request();
    OV_ASSERT_NO_THROW(request.infer());
}

// The TENSOR_PARALLEL policy alone (no enable_tensor_parallel, so no sub-streams on one socket) must disable
// caller-thread mode too, instead of being planned as LATENCY and then split into 1-thread caller-thread streams.
TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckTensorParallelPolicyOnlyDisablesMultiAppThreadSyncExecution) {
    ov::Core ie;
    std::set<ov::hint::ModelDistributionPolicy> modelDistributionPolicy = {
        ov::hint::ModelDistributionPolicy::TENSOR_PARALLEL};
    ov::AnyMap config = {{ov::hint::model_distribution_policy.name(), modelDistributionPolicy},
                         {ov::intel_cpu::multi_app_thread_sync_execution.name(), true}};

    ov::CompiledModel compiledModel;
    bool value = true;
    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_FALSE(value);

    auto request = compiledModel.create_infer_request();
    OV_ASSERT_NO_THROW(request.infer());
}

// Explicitly requested CPU pinning + multi_app_thread_sync_execution=true must be rejected: running
// inference on the caller thread while pinned would silently alter that thread's own CPU affinity.
TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckMultiAppThreadSyncExecutionRejectsCpuPinning) {
    ov::Core ie;
    ov::AnyMap config = {{ov::intel_cpu::multi_app_thread_sync_execution.name(), true},
                        {ov::hint::enable_cpu_pinning.name(), true},
                        {ov::num_streams.name(), 4}};

    OV_EXPECT_THROW_HAS_SUBSTRING(ie.compile_model(model, deviceName, config),
                                  ov::Exception,
                                  "multi_app_thread_sync_execution");
}

// Without an explicit enable_cpu_pinning, pinning must resolve to false on every platform so the
// documented usage (multi_app_thread_sync_execution alone) compiles and runs on the caller thread.
TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckMultiAppThreadSyncExecutionDisablesDefaultCpuPinning) {
    ov::Core ie;
    ov::AnyMap config = {{ov::intel_cpu::multi_app_thread_sync_execution.name(), true},
                         {ov::num_streams.name(), 4}};

    ov::CompiledModel compiledModel;
    bool syncValue = false;
    bool pinningValue = true;
    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
    OV_ASSERT_NO_THROW(syncValue = compiledModel.get_property(ov::intel_cpu::multi_app_thread_sync_execution));
    OV_ASSERT_NO_THROW(pinningValue = compiledModel.get_property(ov::hint::enable_cpu_pinning));
    ASSERT_TRUE(syncValue);
    ASSERT_FALSE(pinningValue);

    auto request = compiledModel.create_infer_request();
    OV_ASSERT_NO_THROW(request.infer());
}

// num_streams(0) resolves to a single caller-thread stream; the same pinning contract must still apply.
TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckMultiAppThreadSyncExecutionZeroStreamsRejectsCpuPinning) {
    ov::Core ie;
    ov::AnyMap config = {{ov::intel_cpu::multi_app_thread_sync_execution.name(), true},
                         {ov::hint::enable_cpu_pinning.name(), true},
                         {ov::num_streams.name(), 0}};

    OV_EXPECT_THROW_HAS_SUBSTRING(ie.compile_model(model, deviceName, config),
                                  ov::Exception,
                                  "multi_app_thread_sync_execution");
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckMultiAppThreadSyncExecutionZeroStreamsDisablesDefaultCpuPinning) {
    ov::Core ie;
    ov::AnyMap config = {{ov::intel_cpu::multi_app_thread_sync_execution.name(), true}, {ov::num_streams.name(), 0}};

    ov::CompiledModel compiledModel;
    bool syncValue = false;
    bool pinningValue = true;
    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
    OV_ASSERT_NO_THROW(syncValue = compiledModel.get_property(ov::intel_cpu::multi_app_thread_sync_execution));
    OV_ASSERT_NO_THROW(pinningValue = compiledModel.get_property(ov::hint::enable_cpu_pinning));
    ASSERT_TRUE(syncValue);
    ASSERT_FALSE(pinningValue);

    auto request = compiledModel.create_infer_request();
    OV_ASSERT_NO_THROW(request.infer());
}

// Explicitly disabling CPU pinning alongside multi_app_thread_sync_execution=true must
// continue to compile and infer successfully.
TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckMultiAppThreadSyncExecutionAllowedWithoutCpuPinning) {
    ov::Core ie;
    bool value = false;
    ov::AnyMap config = {{ov::intel_cpu::multi_app_thread_sync_execution.name(), true},
                        {ov::hint::enable_cpu_pinning.name(), false},
                        {ov::num_streams.name(), 4}};

    ov::CompiledModel compiledModel;
    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_TRUE(value);
}

// enable_cpu_reservation(true) must not re-enable the CPU pinning that multi_app_thread_sync_execution defaulted off.
TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckMultiAppThreadSyncExecutionWithCpuReservation) {
    ov::Core ie;
    ov::AnyMap config = {{ov::num_streams.name(), 4},
                         {ov::hint::enable_cpu_reservation.name(), true},
                         {ov::intel_cpu::multi_app_thread_sync_execution.name(), true}};

    ov::CompiledModel compiledModel;
    bool syncValue = false;
    bool pinningValue = true;
    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
    OV_ASSERT_NO_THROW(syncValue = compiledModel.get_property(ov::intel_cpu::multi_app_thread_sync_execution));
    OV_ASSERT_NO_THROW(pinningValue = compiledModel.get_property(ov::hint::enable_cpu_pinning));
    ASSERT_TRUE(syncValue);
    ASSERT_FALSE(pinningValue);

    auto request = compiledModel.create_infer_request();
    OV_ASSERT_NO_THROW(request.infer());
}

// The documented usage sets num_streams to the number of application threads; omitting it falls back to
// the default LATENCY hint, which resolves to a single stream (one graph slot).
TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckMultiAppThreadSyncExecutionDocumentedUsageStreams) {
    ov::Core ie;
    const int32_t num_app_threads = std::min(4, ov::get_number_of_cpu_cores());

    ov::CompiledModel documented;
    OV_ASSERT_NO_THROW(documented = ie.compile_model(model,
                                                     deviceName,
                                                     {{ov::intel_cpu::multi_app_thread_sync_execution.name(), true},
                                                      {ov::num_streams.name(), num_app_threads}}));
    ASSERT_TRUE(documented.get_property(ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_EQ(documented.get_property(ov::num_streams), num_app_threads);

    ov::CompiledModel without_streams;
    OV_ASSERT_NO_THROW(
        without_streams =
            ie.compile_model(model, deviceName, {{ov::intel_cpu::multi_app_thread_sync_execution.name(), true}}));
    ASSERT_TRUE(without_streams.get_property(ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_EQ(without_streams.get_property(ov::num_streams), 1);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckCpuReservation) {
    ov::Core ie;
    int32_t threads = 1;
    int32_t res_threads = -1;
    bool cpu_reservation = true;
    bool res_cpu_reservation = false;
    bool cpu_pinning = false;
    bool res_cpu_pinning = false;

#if defined(__APPLE__)
    cpu_reservation = false;
    cpu_pinning = false;
#elif defined(__linux__)
    cpu_pinning = true;
#elif defined(_WIN32)
    ULONG highestNodeNumber = 0;
    if (!GetNumaHighestNodeNumber(&highestNodeNumber)) {
        return;
    }
    if (highestNodeNumber > 0) {
        cpu_pinning = false;
    } else {
        cpu_pinning = true;
    }
#endif

    OV_ASSERT_NO_THROW(ie.set_property(deviceName, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)));

    ov::AnyMap config = {{ov::inference_num_threads.name(), threads}, {ov::hint::enable_cpu_reservation.name(), true}};
    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName, config);

    OV_ASSERT_NO_THROW(res_threads = compiledModel.get_property(ov::inference_num_threads));
    OV_ASSERT_NO_THROW(res_cpu_reservation = compiledModel.get_property(ov::hint::enable_cpu_reservation));
    OV_ASSERT_NO_THROW(res_cpu_pinning = compiledModel.get_property(ov::hint::enable_cpu_pinning));

    ASSERT_EQ(res_threads, threads);
    ASSERT_EQ(res_cpu_reservation, cpu_reservation);
    ASSERT_EQ(res_cpu_pinning, cpu_pinning);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckSparseWeigthsDecompressionRate) {
    ov::Core core;

    core.set_property(deviceName, ov::intel_cpu::sparse_weights_decompression_rate(0.8));
    OV_ASSERT_NO_THROW(ov::CompiledModel compiledModel = core.compile_model(model, deviceName));
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckDynamicQuantizationGroupSize) {
    ov::Core core;

    core.set_property(deviceName, ov::hint::dynamic_quantization_group_size(64));
    ov::CompiledModel compiledModel = core.compile_model(model, deviceName);

    size_t groupSize = 0;
    OV_ASSERT_NO_THROW(groupSize = compiledModel.get_property(ov::hint::dynamic_quantization_group_size));
    ASSERT_EQ(groupSize, 64);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckActivationsScaleFactor) {
    ov::Core core;
    ov::CompiledModel compiledModel;
    float scaleFactor = 0.0f;

    // disabled by default
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, deviceName));
    OV_ASSERT_NO_THROW(scaleFactor = compiledModel.get_property(ov::hint::activations_scale_factor));
    ASSERT_EQ(scaleFactor, -1.0f);

    core.set_property(deviceName, ov::hint::activations_scale_factor(8.0f));
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, deviceName));
    OV_ASSERT_NO_THROW(scaleFactor = compiledModel.get_property(ov::hint::activations_scale_factor));
    ASSERT_EQ(scaleFactor, 8.0f);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckActivationsScaleFactorRuntimeOptions) {
    ov::Core core;
    ov::CompiledModel compiledModel;
    float scaleFactor = 0.0f;

    model->set_rt_info("8.0", "runtime_options", ov::hint::activations_scale_factor.name());
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, deviceName));
    OV_ASSERT_NO_THROW(scaleFactor = compiledModel.get_property(ov::hint::activations_scale_factor));
    ASSERT_EQ(scaleFactor, 8.0f);

    // property has higher priority than rt_info
    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, deviceName, ov::hint::activations_scale_factor(4.0f)));
    OV_ASSERT_NO_THROW(scaleFactor = compiledModel.get_property(ov::hint::activations_scale_factor));
    ASSERT_EQ(scaleFactor, 4.0f);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckKVCachePrecision) {
    ov::Core core;

    core.set_property(deviceName, ov::hint::kv_cache_precision(ov::element::f32));
    ov::CompiledModel compiledModel = core.compile_model(model, deviceName);

    auto kv_cache_precision_value = ov::element::dynamic;
    OV_ASSERT_NO_THROW(kv_cache_precision_value = compiledModel.get_property(ov::hint::kv_cache_precision));
    ASSERT_EQ(kv_cache_precision_value, ov::element::f32);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkFinetuneKVCachePrecision) {
    ov::Core core;

    core.set_property(deviceName, ov::key_cache_precision(ov::element::f16));
    core.set_property(deviceName, ov::value_cache_precision(ov::element::u4));
    ov::CompiledModel compiledModel = core.compile_model(model, deviceName);

    auto key_cache_precision_value = ov::element::dynamic;
    auto value_cache_precision_value = ov::element::dynamic;
    OV_ASSERT_NO_THROW(key_cache_precision_value = compiledModel.get_property(ov::key_cache_precision));
    OV_ASSERT_NO_THROW(value_cache_precision_value = compiledModel.get_property(ov::value_cache_precision));
    ASSERT_EQ(key_cache_precision_value, ov::element::f16);
    ASSERT_EQ(value_cache_precision_value, ov::element::u4);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkFinetuneKVCacheGroupSize) {
    ov::Core core;

    core.set_property(deviceName, ov::key_cache_group_size(32));
    core.set_property(deviceName, ov::value_cache_group_size(16));
    ov::CompiledModel compiledModel = core.compile_model(model, deviceName);

    auto key_cache_group_size_value = 0;
    auto value_cache_group_size_value = 0;
    OV_ASSERT_NO_THROW(key_cache_group_size_value = compiledModel.get_property(ov::key_cache_group_size));
    OV_ASSERT_NO_THROW(value_cache_group_size_value = compiledModel.get_property(ov::value_cache_group_size));
    ASSERT_EQ(key_cache_group_size_value, 32);
    ASSERT_EQ(value_cache_group_size_value, 16);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckAccuracyModeDynamicQuantizationGroupSize) {
    ov::Core core;

    ASSERT_NO_THROW(core.set_property(deviceName, ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY)));
    ov::CompiledModel compiledModel = core.compile_model(model, deviceName);

    size_t groupSize = 0;
    ASSERT_NO_THROW(groupSize = compiledModel.get_property(ov::hint::dynamic_quantization_group_size));
    ASSERT_EQ(groupSize, 0);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckAccuracyModeKVCachePrecision) {
    ov::Core core;

    ASSERT_NO_THROW(core.set_property(deviceName, ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY)));
    ov::CompiledModel compiledModel = core.compile_model(model, deviceName);

    auto kv_cache_precision_value = ov::element::dynamic;
    ASSERT_NO_THROW(kv_cache_precision_value = compiledModel.get_property(ov::hint::kv_cache_precision));
    ASSERT_EQ(kv_cache_precision_value, ov::element::f32);
}

const auto bf16_if_can_be_emulated = ov::with_cpu_x86_avx512_core() ? ov::element::bf16 : ov::element::f32;

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckExecutionModeIsAvailableInCoreAndModel) {
    ov::Core ie;
    std::vector<ov::PropertyName> ie_properties;

    OV_ASSERT_NO_THROW(ie_properties = ie.get_property(deviceName, ov::supported_properties));
    const auto ie_exec_mode_it = find(ie_properties.begin(), ie_properties.end(), ov::hint::execution_mode);
    ASSERT_NE(ie_exec_mode_it, ie_properties.end());
    ASSERT_TRUE(ie_exec_mode_it->is_mutable());

    ov::AnyMap config;
    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName, config);
    std::vector<ov::PropertyName> model_properties;

    OV_ASSERT_NO_THROW(model_properties = compiledModel.get_property(ov::supported_properties));
    const auto model_exec_mode_it = find(model_properties.begin(), model_properties.end(), ov::hint::execution_mode);
    ASSERT_NE(model_exec_mode_it, model_properties.end());
    ASSERT_FALSE(model_exec_mode_it->is_mutable());
}

TEST_F(OVClassConfigTestCPU,
       smoke_CpuExecNetworkCheckModelInferencePrecisionHasHigherPriorityThanCoreInferencePrecision) {
    ov::Core ie;
    auto inference_precision_value = ov::element::dynamic;

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::inference_precision(ov::element::f32)));

    ov::AnyMap config;
    config[ov::hint::inference_precision.name()] = bf16_if_can_be_emulated;
    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName, config);

    OV_ASSERT_NO_THROW(inference_precision_value = compiledModel.get_property(ov::hint::inference_precision));
    ASSERT_EQ(inference_precision_value, bf16_if_can_be_emulated);
}

TEST_F(OVClassConfigTestCPU,
       smoke_CpuExecNetworkCheckCoreInferencePrecisionHasHigherPriorityThanModelPerformanceExecutionMode) {
    ov::Core ie;
    auto execution_mode_value = ov::hint::ExecutionMode::ACCURACY;
    auto inference_precision_value = ov::element::dynamic;

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::inference_precision(ov::element::f32)));

    ov::AnyMap config;
    config[ov::hint::execution_mode.name()] = ov::hint::ExecutionMode::PERFORMANCE;
    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName, config);

    OV_ASSERT_NO_THROW(execution_mode_value = compiledModel.get_property(ov::hint::execution_mode));
    ASSERT_EQ(execution_mode_value, ov::hint::ExecutionMode::PERFORMANCE);

    OV_ASSERT_NO_THROW(inference_precision_value = compiledModel.get_property(ov::hint::inference_precision));
    ASSERT_EQ(inference_precision_value, ov::element::f32);
}

TEST_F(OVClassConfigTestCPU,
       smoke_CpuExecNetworkCheckModelInferencePrecisionHasHigherPriorityThanCorePerformanceExecutionMode) {
    ov::Core ie;
    auto execution_mode_value = ov::hint::ExecutionMode::PERFORMANCE;
    auto inference_precision_value = ov::element::dynamic;
    const auto inference_precision_expected = bf16_if_can_be_emulated;

    OV_ASSERT_NO_THROW(ie.set_property("CPU", ov::hint::execution_mode(ov::hint::ExecutionMode::ACCURACY)));

    ov::AnyMap config;
    config[ov::hint::inference_precision.name()] = inference_precision_expected;
    ov::CompiledModel compiledModel = ie.compile_model(model, deviceName, config);

    OV_ASSERT_NO_THROW(execution_mode_value = compiledModel.get_property(ov::hint::execution_mode));
    ASSERT_EQ(execution_mode_value, ov::hint::ExecutionMode::ACCURACY);

    OV_ASSERT_NO_THROW(inference_precision_value = compiledModel.get_property(ov::hint::inference_precision));
    ASSERT_EQ(inference_precision_value, inference_precision_expected);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckLogLevel) {
    ov::Core ie;

    // check default value
    {
        ov::AnyMap config;
        ov::Any value;
        ov::CompiledModel compiledModel;
        OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
        OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::log::level));
        ASSERT_EQ(value.as<ov::log::Level>(), ov::log::Level::NO);
    }
    // check set and get
    const std::vector<ov::log::Level> logLevels = {ov::log::Level::ERR,
                                                   ov::log::Level::NO,
                                                   ov::log::Level::WARNING,
                                                   ov::log::Level::INFO,
                                                   ov::log::Level::DEBUG,
                                                   ov::log::Level::TRACE};

    for (unsigned int i = 0; i < logLevels.size(); i++) {
        ov::Any value;
        ov::CompiledModel compiledModel;
        ov::AnyMap config{ov::log::level(logLevels[i])};
        OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
        OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::log::level));
        ASSERT_EQ(value.as<ov::log::Level>(), logLevels[i]);
    }

    for (unsigned int i = 0; i < logLevels.size(); i++) {
        ov::Any value;
        ov::CompiledModel compiledModel;
        OV_ASSERT_NO_THROW(ie.set_property(deviceName, ov::log::level(logLevels[i])));
        OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName));
        OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::log::level));
        ASSERT_EQ(value.as<ov::log::Level>(), logLevels[i]);
    }
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckCPUExecutionDevice) {
    ov::Core ie;
    ov::Any value;
    ov::CompiledModel compiledModel;

    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName));
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(ov::execution_devices));
    ASSERT_EQ(value.as<std::string>(), "CPU");
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckCPURuntimOptions) {
    ov::Core ie;
    ov::Any type;
    ov::Any size;
    ov::Any keySize;
    ov::Any valueSize;
    ov::Any keyCacheType;
    ov::Any valueCacheType;
    ov::CompiledModel compiledModel;
    model->set_rt_info("f16", "runtime_options", ov::hint::kv_cache_precision.name());
    model->set_rt_info("0", "runtime_options", ov::hint::dynamic_quantization_group_size.name());
    model->set_rt_info("32", "runtime_options", ov::key_cache_group_size.name());
    model->set_rt_info("16", "runtime_options", ov::value_cache_group_size.name());
    model->set_rt_info("u8", "runtime_options", ov::key_cache_precision.name());
    model->set_rt_info("u8", "runtime_options", ov::value_cache_precision.name());
    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName));
    OV_ASSERT_NO_THROW(type = compiledModel.get_property(ov::hint::kv_cache_precision));
    OV_ASSERT_NO_THROW(size = compiledModel.get_property(ov::hint::dynamic_quantization_group_size));
    OV_ASSERT_NO_THROW(keySize = compiledModel.get_property(ov::key_cache_group_size));
    OV_ASSERT_NO_THROW(valueSize = compiledModel.get_property(ov::value_cache_group_size));
    OV_ASSERT_NO_THROW(keyCacheType = compiledModel.get_property(ov::key_cache_precision));
    OV_ASSERT_NO_THROW(valueCacheType = compiledModel.get_property(ov::value_cache_precision));
    ASSERT_EQ(type.as<ov::element::Type>(), ov::element::f16);
    ASSERT_EQ(size.as<uint64_t>(), 0);
    ASSERT_EQ(keySize.as<uint64_t>(), 32);
    ASSERT_EQ(valueSize.as<uint64_t>(), 16);
    ASSERT_EQ(keyCacheType.as<ov::element::Type>(), ov::element::u8);
    ASSERT_EQ(valueCacheType.as<ov::element::Type>(), ov::element::u8);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckCPURuntimOptionsWithCompileConfig) {
    ov::Core ie;
    ov::Any type;
    ov::Any size;
    ov::Any keySize;
    ov::Any valueSize;
    ov::Any keyCacheType;
    ov::Any valueCacheType;
    ov::CompiledModel compiledModel;
    model->set_rt_info("f16", "runtime_options", ov::hint::kv_cache_precision.name());
    model->set_rt_info("0", "runtime_options", ov::hint::dynamic_quantization_group_size.name());
    model->set_rt_info("0", "runtime_options", ov::key_cache_group_size.name());
    model->set_rt_info("0", "runtime_options", ov::value_cache_group_size.name());
    model->set_rt_info("f32", "runtime_options", ov::key_cache_precision.name());
    model->set_rt_info("f32", "runtime_options", ov::value_cache_precision.name());
    ov::AnyMap config;
    config[ov::hint::kv_cache_precision.name()] = "u8";
    config[ov::hint::dynamic_quantization_group_size.name()] = "16";
    // propperty has higher priority than rt_info
    config[ov::key_cache_group_size.name()] = "32";
    config[ov::value_cache_group_size.name()] = "16";
    // key/value cache prec has higher priority than kvCachePrec
    config[ov::key_cache_precision.name()] = "f16";
    config[ov::value_cache_precision.name()] = "bf16";
    OV_ASSERT_NO_THROW(compiledModel = ie.compile_model(model, deviceName, config));
    OV_ASSERT_NO_THROW(type = compiledModel.get_property(ov::hint::kv_cache_precision));
    OV_ASSERT_NO_THROW(size = compiledModel.get_property(ov::hint::dynamic_quantization_group_size));
    OV_ASSERT_NO_THROW(keySize = compiledModel.get_property(ov::key_cache_group_size));
    OV_ASSERT_NO_THROW(valueSize = compiledModel.get_property(ov::value_cache_group_size));
    OV_ASSERT_NO_THROW(keyCacheType = compiledModel.get_property(ov::key_cache_precision));
    OV_ASSERT_NO_THROW(valueCacheType = compiledModel.get_property(ov::value_cache_precision));
    ASSERT_EQ(type.as<ov::element::Type>(), ov::element::u8);
    ASSERT_EQ(size.as<uint64_t>(), 16);
    ASSERT_EQ(keySize.as<uint64_t>(), 32);
    ASSERT_EQ(valueSize.as<uint64_t>(), 16);
    ASSERT_EQ(keyCacheType.as<ov::element::Type>(), ov::element::f16);
    ASSERT_EQ(valueCacheType.as<ov::element::Type>(), ov::element::bf16);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkCheckCPURuntimOptionsWithCoreProperties) {
    ov::Core core;
    ov::Any type;
    ov::Any size;
    ov::Any keySize;
    ov::Any valueSize;
    ov::Any keyCacheType;
    ov::Any valueCacheType;
    core.set_property(deviceName, ov::hint::kv_cache_precision(ov::element::f32));
    core.set_property(deviceName, ov::hint::dynamic_quantization_group_size(16));
    core.set_property(deviceName, ov::key_cache_group_size(8));
    core.set_property(deviceName, ov::value_cache_group_size(8));
    core.set_property(deviceName, ov::key_cache_precision(ov::element::f16));
    core.set_property(deviceName, ov::value_cache_precision(ov::element::bf16));

    ov::CompiledModel compiledModel;
    model->set_rt_info("f16", "runtime_options", ov::hint::kv_cache_precision.name());
    model->set_rt_info("0", "runtime_options", ov::hint::dynamic_quantization_group_size.name());
    model->set_rt_info("32", "runtime_options", ov::key_cache_group_size.name());
    model->set_rt_info("16", "runtime_options", ov::value_cache_group_size.name());
    // User's setting has higher priority than rt_info
    model->set_rt_info("f32", "runtime_options", ov::key_cache_precision.name());
    model->set_rt_info("f32", "runtime_options", ov::value_cache_precision.name());

    OV_ASSERT_NO_THROW(compiledModel = core.compile_model(model, deviceName));
    OV_ASSERT_NO_THROW(type = compiledModel.get_property(ov::hint::kv_cache_precision));
    OV_ASSERT_NO_THROW(size = compiledModel.get_property(ov::hint::dynamic_quantization_group_size));
    OV_ASSERT_NO_THROW(keySize = compiledModel.get_property(ov::key_cache_group_size));
    OV_ASSERT_NO_THROW(valueSize = compiledModel.get_property(ov::value_cache_group_size));
    OV_ASSERT_NO_THROW(keyCacheType = compiledModel.get_property(ov::key_cache_precision));
    OV_ASSERT_NO_THROW(valueCacheType = compiledModel.get_property(ov::value_cache_precision));

    ASSERT_EQ(type.as<ov::element::Type>(), ov::element::f32);
    ASSERT_EQ(size.as<uint64_t>(), 16);
    ASSERT_EQ(keySize.as<uint64_t>(), 8);
    ASSERT_EQ(valueSize.as<uint64_t>(), 8);
    ASSERT_EQ(keyCacheType.as<ov::element::Type>(), ov::element::f16);
    ASSERT_EQ(valueCacheType.as<ov::element::Type>(), ov::element::bf16);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuModelDistributionPolicyTensorParallel) {
    ov::Core core;
    std::shared_ptr<ov::Model> model = ov::test::utils::make_matmul_bias();
    std::set<ov::hint::ModelDistributionPolicy> setModels = {ov::hint::ModelDistributionPolicy::TENSOR_PARALLEL};
    ov::AnyMap config = {{ov::hint::model_distribution_policy.name(), setModels},
                         {ov::intel_cpu::enable_tensor_parallel.name(), true},
                         {ov::num_streams.name(), 1},
                         {ov::inference_num_threads.name(), 1}};

    core.set_property(deviceName, config);
    ov::CompiledModel compiledModel = core.compile_model(model, deviceName);

    std::set<ov::hint::ModelDistributionPolicy> model_distribution_policy_value = {};
    bool enable_tensor_parallel = false;
    OV_ASSERT_NO_THROW(model_distribution_policy_value = compiledModel.get_property(ov::hint::model_distribution_policy));
    OV_ASSERT_NO_THROW(enable_tensor_parallel = compiledModel.get_property(ov::intel_cpu::enable_tensor_parallel));
    ASSERT_EQ(model_distribution_policy_value, setModels);
    ASSERT_EQ(enable_tensor_parallel, true);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkMultiAppThreadSyncDefaultIsFalse) {
    ov::Core core;
    ov::CompiledModel compiledModel = core.compile_model(model, deviceName);
    bool value = true;
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(
                           ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_FALSE(value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkMultiAppThreadSyncSetTrue) {
    ov::Core core;
    // Pinning must be disabled here since it's rejected alongside this property (see the
    // rejection test above); this test only targets get_property readback.
    ov::CompiledModel compiledModel = core.compile_model(
        model, deviceName,
        {{ov::intel_cpu::multi_app_thread_sync_execution.name(), true},
         {ov::hint::enable_cpu_pinning.name(), false}});
    bool value = false;
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(
                           ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_TRUE(value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkMultiAppThreadSyncSetFalse) {
    ov::Core core;
    ov::CompiledModel compiledModel = core.compile_model(
        model, deviceName, {{ov::intel_cpu::multi_app_thread_sync_execution.name(), false}});
    bool value = true;
    OV_ASSERT_NO_THROW(value = compiledModel.get_property(
                           ov::intel_cpu::multi_app_thread_sync_execution));
    ASSERT_FALSE(value);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkMultiAppThreadSyncInferNoThrow) {
    ov::Core core;
    ov::CompiledModel compiledModel = core.compile_model(
        model, deviceName,
        {{ov::intel_cpu::multi_app_thread_sync_execution.name(), true},
         {ov::hint::enable_cpu_pinning.name(), false},
         {ov::num_streams.name(), 1}});

    auto inferRequest = compiledModel.create_infer_request();

    // conv_pool_relu default input shape: {1, 1, 32, 32}, f32
    ov::Tensor inputTensor(ov::element::f32, {1, 1, 32, 32});
    std::fill_n(inputTensor.data<float>(), inputTensor.get_size(), 1.0f);
    inferRequest.set_input_tensor(inputTensor);

    OV_ASSERT_NO_THROW(inferRequest.infer());

    auto outputTensor = inferRequest.get_output_tensor(0);
    ASSERT_GT(outputTensor.get_size(), 0u);
}

TEST_F(OVClassConfigTestCPU, smoke_CpuExecNetworkMultiAppThreadSyncResultsMatchDefault) {
    ov::Core core;

    ov::Tensor inputTensor(ov::element::f32, {1, 1, 32, 32});
    std::fill_n(inputTensor.data<float>(), inputTensor.get_size(), 1.0f);

    auto runInfer = [&](bool syncExec) -> ov::Tensor {
        ov::CompiledModel cm = core.compile_model(
            model, deviceName,
            {{ov::intel_cpu::multi_app_thread_sync_execution.name(), syncExec},
             {ov::hint::enable_cpu_pinning.name(), false},
             {ov::num_streams.name(), 1}});
        auto req = cm.create_infer_request();
        req.set_input_tensor(inputTensor);
        req.infer();
        return req.get_output_tensor(0);
    };

    ov::Tensor outDefault = runInfer(false);
    ov::Tensor outSync    = runInfer(true);

    ASSERT_EQ(outDefault.get_shape(), outSync.get_shape());
    ASSERT_EQ(outDefault.get_element_type(), outSync.get_element_type());

    const float* d0 = outDefault.data<float>();
    const float* d1 = outSync.data<float>();
    for (size_t i = 0; i < outDefault.get_size(); ++i) {
        ASSERT_FLOAT_EQ(d0[i], d1[i]) << "Mismatch at element " << i;
    }
}

}  // namespace
