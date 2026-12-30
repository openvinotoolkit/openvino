// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <list>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "compile_service.hpp"
#include "include/auto_unit_test.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/compilation_context.hpp"
#include "openvino/runtime/threading/immediate_executor.hpp"

using namespace ov::mock_auto_plugin;

namespace cache_precompile_test {
class ThrowOnCloneRelu : public ov::op::v0::Relu {
public:
    OPENVINO_OP("ThrowOnCloneRelu", "test", ov::op::v0::Relu);
    ThrowOnCloneRelu() = default;
    explicit ThrowOnCloneRelu(const ov::Output<ov::Node>& arg) : ov::op::v0::Relu(arg) {}
    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector&) const override {
        OPENVINO_THROW("clone is not supported");
    }
};
}  // namespace cache_precompile_test

namespace {
bool wait_until(const std::function<bool()>& condition,
                std::chrono::milliseconds timeout = std::chrono::milliseconds(5000)) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!condition()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return true;
}

enum class CacheKind { NONE, CACHE_DIR, CACHE_PATH_DIR, CACHE_PATH_FILE };

std::string to_string(CacheKind kind) {
    switch (kind) {
    case CacheKind::NONE:
        return "noCache";
    case CacheKind::CACHE_DIR:
        return "cacheDir";
    case CacheKind::CACHE_PATH_DIR:
        return "cachePathDir";
    default:
        return "cachePathFile";
    }
}
}  // namespace

class AutoCachePrecompileTestBase : public tests::AutoTest {
protected:
    AutoCachePrecompileTestBase() {
        ON_CALL(*core, device_supports_model_caching(_)).WillByDefault(Return(true));
    }

    const std::string cpu_device = ov::test::utils::DEVICE_CPU;
    const std::string actual_device = "GPU.1";

    // Like the Core, every device inherits the global setting unless it has its own.
    void set_global_cache(const std::string& cache_dir, const std::filesystem::path& cache_path = {}) {
        ON_CALL(*core, get_property(_, StrEq(ov::cache_dir.name()), _)).WillByDefault(Return(ov::Any(cache_dir)));
        ON_CALL(*core, get_property(_, StrEq(ov::cache_path.name()), _)).WillByDefault(Return(ov::Any(cache_path)));
    }

    void set_device_cache(const std::string& device, const std::string& cache_dir) {
        ON_CALL(*core, get_property(StrEq(device), StrEq(ov::cache_dir.name()), _))
            .WillByDefault(Return(ov::Any(cache_dir)));
        ON_CALL(*core, get_property(StrEq(device), StrEq(ov::cache_path.name()), _))
            .WillByDefault(Return(ov::Any(std::filesystem::path(cache_dir))));
    }

    // The last device is selected as the actual device.
    void set_devices(const std::vector<std::string>& devices) {
        metaDevices.clear();
        std::string priorities;
        for (const auto& device : devices) {
            metaDevices.push_back({device, {}, -1});
            priorities += (priorities.empty() ? "" : ",") + device;
        }
        ON_CALL(*plugin, parse_meta_devices(_, _)).WillByDefault(Return(metaDevices));
        ON_CALL(*plugin, select_device(_, _, _, _, _)).WillByDefault(Return(metaDevices.back()));
        config.insert(ov::device::priorities(priorities));
    }

    void on_compile(const std::string& device, std::function<ov::SoPtr<ov::ICompiledModel>()> action) {
        ON_CALL(*core,
                compile_model(::testing::Matcher<const std::shared_ptr<const ov::Model>&>(_),
                              ::testing::Matcher<const std::string&>(StrEq(device)),
                              _))
            .WillByDefault(InvokeWithoutArgs(std::move(action)));
    }

    std::shared_ptr<NiceMock<ov::MockICompiledModel>> make_compiled_model() {
        auto compiled_model = std::make_shared<NiceMock<ov::MockICompiledModel>>(model, mock_plugin_gpu);
        ON_CALL(*compiled_model, inputs()).WillByDefault(ReturnRefOfCopy(model->inputs()));
        ON_CALL(*compiled_model, outputs()).WillByDefault(ReturnRefOfCopy(model->outputs()));
        return compiled_model;
    }

    // The actual device takes a while to compile.
    void use_default_startup_compilation() {
        on_compile(cpu_device, [this]() -> ov::SoPtr<ov::ICompiledModel> {
            return {mockIExeNet, {}};
        });
        on_compile(actual_device, [this]() -> ov::SoPtr<ov::ICompiledModel> {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return {mockIExeNetActual, {}};
        });
    }
};

using CachePrecompileParams = std::tuple<CacheKind, bool>;

class AutoCacheCompileForAllTest : public AutoCachePrecompileTestBase,
                                   public ::testing::TestWithParam<CachePrecompileParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<CachePrecompileParams>& obj) {
        const auto& [cache_kind, compile_for_all] = obj.param;
        return to_string(cache_kind) + "_" + (compile_for_all ? "compileForAll" : "compileForActual");
    }
};

TEST_P(AutoCacheCompileForAllTest, compileForAllCompilesOtherDevicesWhenEnabled) {
    const auto& [cache_kind, compile_for_all] = this->GetParam();
    switch (cache_kind) {
    case CacheKind::NONE:
        set_global_cache("");
        break;
    case CacheKind::CACHE_DIR:
        set_global_cache("test_cache_dir");
        break;
    case CacheKind::CACHE_PATH_DIR:
        set_global_cache("", "test_cache_dir");
        break;
    case CacheKind::CACHE_PATH_FILE:
        set_global_cache("", "test_cache.bin");
        break;
    }
    set_devices({cpu_device, "GPU.0", actual_device});
    use_default_startup_compilation();
    auto precompile_compiled_model = make_compiled_model();
    std::atomic<int> precompile_count{0};
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(compile_for_all));
    const auto baseline = precompile_compiled_model.use_count();

    if (compile_for_all && cache_kind == CacheKind::NONE) {
        EXPECT_THROW(plugin->compile_model(model, config), ov::Exception);
        return;
    }
    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    if (compile_for_all) {
        EXPECT_TRUE(wait_until([&] {
            return precompile_count.load() == 1 && precompile_compiled_model.use_count() == baseline;
        }));
    } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        EXPECT_EQ(precompile_count.load(), 0);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_Auto_BehaviorTests,
                         AutoCacheCompileForAllTest,
                         ::testing::Combine(::testing::Values(CacheKind::NONE,
                                                              CacheKind::CACHE_DIR,
                                                              CacheKind::CACHE_PATH_DIR,
                                                              CacheKind::CACHE_PATH_FILE),
                                            ::testing::Bool()),
                         AutoCacheCompileForAllTest::getTestCaseName);

class AutoCachePrecompileTest : public AutoCachePrecompileTestBase, public ::testing::Test {};

TEST_F(AutoCachePrecompileTest, ignoredWhenNoOtherCandidateDevice) {
    set_global_cache("test_cache_dir");
    set_devices({actual_device});
    use_default_startup_compilation();
    config.insert(ov::intel_auto::compile_for_all(true));
    OV_ASSERT_NO_THROW(plugin->compile_model(model, config));
}

TEST_F(AutoCachePrecompileTest, precompilesCpuAndOtherCandidates) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", actual_device});
    std::atomic<int> cpu_count{0};
    std::atomic<int> gpu_count{0};
    on_compile(cpu_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        cpu_count++;
        return {mockIExeNet, {}};
    });
    on_compile(actual_device, [this]() -> ov::SoPtr<ov::ICompiledModel> {
        return {mockIExeNetActual, {}};
    });
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        gpu_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return gpu_count.load() == 1 && cpu_count.load() == 1;
    }));
}

// Reproduces the AUTO:-NPU report: with an exclusion-only priorities list AUTO discovers the candidates itself,
// so a device that cannot reload from the cache must be dropped with an INFO instead of aborting compile_model.
TEST_F(AutoCachePrecompileTest, exclusionOnlyPrioritiesDropsNonReloadableInsteadOfThrowing) {
    set_global_cache("test_cache_dir");
    // CPU is the only candidate without cache support, so it is the one the buggy code aborted on
    ON_CALL(*core, device_supports_model_caching(StrEq(cpu_device))).WillByDefault(Return(false));
    // the named tokens are stripped inside get_device_list(), which then falls back to the core discovery
    ON_CALL(*core, get_available_devices())
        .WillByDefault(Return(std::vector<std::string>{cpu_device, "GPU.0", actual_device}));
    set_devices({cpu_device, "GPU.0", actual_device});
    // replace the named priorities written by set_devices() with an exclusion-only list
    config[ov::device::priorities.name()] = std::string("-NPU");
    std::atomic<int> cpu_count{0};
    std::atomic<int> precompile_count{0};
    on_compile(cpu_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        cpu_count++;
        return {mockIExeNet, {}};
    });
    on_compile(actual_device, [this]() -> ov::SoPtr<ov::ICompiledModel> {
        return {mockIExeNetActual, {}};
    });
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    // the reported bug threw "COMPILE_FOR_ALL requires every candidate device to be reloadable
    // from the cache, but CPU is not" for this exact configuration
    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    // GPU.0 survives the reloadable filter and reaches the background pre-compilation lane
    EXPECT_TRUE(wait_until([&] {
        return precompile_count.load() == 1;
    }));
    // CPU is a dropped candidate, so it is never compiled
    EXPECT_FALSE(wait_until(
        [&] {
            return cpu_count.load() > 0;
        },
        std::chrono::milliseconds(200)));
}

TEST_F(AutoCachePrecompileTest, precompileLimitsHostThreadsOfOtherCandidates) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", actual_device});
    // The CPU candidate carries its own property that pre-compilation must pass through unchanged.
    const ov::AnyMap cpu_candidate_config = {{"WARMUP_TEST_SENTINEL", "1"}};
    metaDevices[0].config = cpu_candidate_config;
    ON_CALL(*plugin, parse_meta_devices(_, _)).WillByDefault(Return(metaDevices));
    // Like the CPU plugin, advertise ov::inference_num_threads but not ov::compilation_num_threads.
    const std::vector<ov::PropertyName> cpu_props = {ov::inference_num_threads};
    ON_CALL(*core, get_property(StrEq(cpu_device), StrEq(ov::supported_properties.name()), _))
        .WillByDefault(Return(ov::Any(cpu_props)));
    use_default_startup_compilation();
    std::mutex configs_mutex;
    ov::AnyMap cpu_config;
    ov::AnyMap gpu_config;
    std::atomic<int> compiled{0};
    auto precompile_compiled_model = make_compiled_model();
    const auto capture = [&](ov::AnyMap& target) {
        return [&](const std::shared_ptr<const ov::Model>&, const std::string&, const ov::AnyMap& compile_config) {
            std::lock_guard<std::mutex> lock(configs_mutex);
            target = compile_config;
            compiled++;
            return ov::SoPtr<ov::ICompiledModel>{precompile_compiled_model, {}};
        };
    };
    ON_CALL(*core,
            compile_model(::testing::Matcher<const std::shared_ptr<const ov::Model>&>(_),
                          ::testing::Matcher<const std::string&>(StrEq(cpu_device)),
                          _))
        .WillByDefault(::testing::Invoke(capture(cpu_config)));
    ON_CALL(*core,
            compile_model(::testing::Matcher<const std::shared_ptr<const ov::Model>&>(_),
                          ::testing::Matcher<const std::string&>(StrEq("GPU.0")),
                          _))
        .WillByDefault(::testing::Invoke(capture(gpu_config)));
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    ASSERT_TRUE(wait_until([&] {
        return compiled.load() == 2;
    }));
    // All hardware threads but two (one for inference, one for other work), at least one.
    const int expected = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) - 2);
    std::lock_guard<std::mutex> lock(configs_mutex);
    ASSERT_EQ(gpu_config.count(ov::compilation_num_threads.name()), 1u);
    EXPECT_EQ(gpu_config.at(ov::compilation_num_threads.name()).as<int>(), expected);
    // The CPU advertises ov::inference_num_threads, so this guards against pre-compilation setting it: it
    // may change the exported graph without being part of the cache key.
    EXPECT_EQ(cpu_config.count(ov::inference_num_threads.name()), 0u);
    // The CPU does not advertise ov::compilation_num_threads, so it is not applied.
    EXPECT_EQ(cpu_config.count(ov::compilation_num_threads.name()), 0u);
    // The CPU receives the candidate's own config unchanged.
    ASSERT_EQ(cpu_config.size(), cpu_candidate_config.size());
    EXPECT_EQ(cpu_config.at("WARMUP_TEST_SENTINEL").as<std::string>(), "1");
}

TEST_F(AutoCachePrecompileTest, precompileUsesSmallThreadBudgetWhenCpuInfers) {
    set_global_cache("test_cache_dir");
    // The last device is selected as the actual one, so the CPU runs the inference here.
    set_devices({"GPU.0", cpu_device});
    ON_CALL(*core, get_property(StrEq(cpu_device), StrEq(ov::supported_properties.name()), _))
        .WillByDefault(Return(ov::Any(std::vector<ov::PropertyName>{ov::inference_num_threads})));
    on_compile(cpu_device, [this]() -> ov::SoPtr<ov::ICompiledModel> {
        return {mockIExeNetActual, {}};
    });
    std::mutex configs_mutex;
    ov::AnyMap gpu_config;
    std::atomic<int> compiled{0};
    auto precompile_compiled_model = make_compiled_model();
    ON_CALL(*core,
            compile_model(::testing::Matcher<const std::shared_ptr<const ov::Model>&>(_),
                          ::testing::Matcher<const std::string&>(StrEq("GPU.0")),
                          _))
        .WillByDefault(::testing::Invoke(
            [&](const std::shared_ptr<const ov::Model>&,
                const std::string&,
                const ov::AnyMap& compile_config) {
                {
                    std::lock_guard<std::mutex> lock(configs_mutex);
                    gpu_config = compile_config;
                }
                compiled++;
                return ov::SoPtr<ov::ICompiledModel>{precompile_compiled_model, {}};
            }));
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    ASSERT_TRUE(wait_until([&] {
        return compiled.load() == 1;
    }));
    // The CPU inference keeps the warm-up to a quarter of the hardware threads, at least one.
    const int expected = std::max(1, static_cast<int>(std::thread::hardware_concurrency()) / 4);
    std::lock_guard<std::mutex> lock(configs_mutex);
    ASSERT_EQ(gpu_config.count(ov::compilation_num_threads.name()), 1u);
    EXPECT_EQ(gpu_config.at(ov::compilation_num_threads.name()).as<int>(), expected);
}

TEST_F(AutoCachePrecompileTest, precompilesCpuWhenItIsTheOnlyOtherCandidate) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, actual_device});
    std::atomic<bool> actual_ready{false};
    on_compile(actual_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        actual_ready = true;
        return {mockIExeNetActual, {}};
    });
    std::atomic<int> cpu_count{0};
    on_compile(cpu_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        EXPECT_TRUE(actual_ready.load());
        cpu_count++;
        return {mockIExeNet, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return cpu_count.load() == 1;
    }));
}

TEST_F(AutoCachePrecompileTest, precompilesOtherCpuIdWhenAllCandidatesAreCpu) {
    set_global_cache("test_cache_dir");
    const auto other_cpu = cpu_device + ".0";
    const auto actual_cpu = cpu_device + ".1";
    set_devices({other_cpu, actual_cpu});
    std::atomic<int> actual_count{0};
    std::atomic<int> precompile_count{0};
    on_compile(actual_cpu, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        actual_count++;
        return {mockIExeNetActual, {}};
    });
    auto precompile_compiled_model = make_compiled_model();
    on_compile(other_cpu, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return precompile_count.load() == 1;
    }));
    EXPECT_EQ(actual_count.load(), 1);
}

TEST_F(AutoCachePrecompileTest, disablesStartupAndRuntimeFallback) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", actual_device});
    std::atomic<bool> actual_ready{false};
    std::atomic<int> cpu_count{0};
    std::atomic<int> precompile_count{0};
    on_compile(cpu_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        // A startup CPU helper would compile concurrently with the actual device; pre-compilation only starts after it.
        EXPECT_TRUE(actual_ready.load());
        cpu_count++;
        return {mockIExeNet, {}};
    });
    on_compile(actual_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        actual_ready = true;
        return {mockIExeNetActual, {}};
    });
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_count++;
        return {precompile_compiled_model, {}};
    });
    auto executor = std::make_shared<ov::threading::ImmediateExecutor>();
    ON_CALL(*mockIExeNetActual, create_infer_request())
        .WillByDefault([this, executor]() -> std::shared_ptr<ov::IAsyncInferRequest> {
            auto sync_request = std::make_shared<ov::mock_auto_plugin::MockISyncInferRequest>(mockIExeNetActual);
            return std::make_shared<ov::mock_auto_plugin::MockAsyncInferRequest>(sync_request, executor, nullptr, true);
        });
    config.insert(ov::intel_auto::compile_for_all(true));
    config.insert(ov::intel_auto::enable_startup_fallback(true));
    config.insert(ov::intel_auto::enable_runtime_fallback(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    std::shared_ptr<ov::IAsyncInferRequest> request;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    request = compiled_model->create_infer_request();
    // No runtime fallback: the failure of the actual device reaches the caller.
    EXPECT_THROW(request->infer(), ov::Exception);
    EXPECT_TRUE(wait_until([&] {
        return precompile_count.load() == 1 && cpu_count.load() == 1;
    }));
    // CPU is compiled once, after the actual device is ready: pre-compilation, not a startup fallback helper.
    EXPECT_EQ(cpu_count.load(), 1);
}

TEST_F(AutoCachePrecompileTest, delegatesCachedBlobValidationToCore) {
    const auto cache_dir =
        std::filesystem::temp_directory_path() /
        ("ov_auto_cache_precompile_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    // The mocked core returns an empty compile config, so the blob id only depends on the model.
    std::ofstream(cache_dir / (ov::ModelCache::compute_hash(model, ov::AnyMap{}) + ".blob")) << "blob";
    set_global_cache(cache_dir.string());
    set_devices({cpu_device, "GPU.0", "NPU", actual_device});
    use_default_startup_compilation();
    std::atomic<int> gpu_count{0};
    std::atomic<int> npu_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        gpu_count++;
        return {precompile_compiled_model, {}};
    });
    on_compile("NPU", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        npu_count++;
        return {precompile_compiled_model, {}};
    });
    // Core decides whether the existing GPU.0 blob is usable; NPU has a different cache key and also compiles.
    ON_CALL(*core, create_compile_config(StrEq("NPU"), _)).WillByDefault(Return(ov::AnyMap{{"NPU_KEY", "1"}}));
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return npu_count.load() == 1;
    }));
    EXPECT_EQ(gpu_count.load(), 1);
    compiled_model.reset();
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, excludedDeviceIsNotProbedForCachedBlob) {
    const auto cache_dir =
        std::filesystem::temp_directory_path() /
        ("ov_auto_cache_excluded_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    // The mocked core returns an empty compile config, so the blob id only depends on the model.
    std::ofstream(cache_dir / (ov::ModelCache::compute_hash(model, ov::AnyMap{}) + ".blob")) << "blob";
    ov::AnyMap properties = {ov::device::priorities("CPU,-GPU"), ov::cache_path(cache_dir)};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_EQ(devices, cpu_device);
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, deviceWithCachingDisabledIsNotProbedForCachedBlob) {
    const auto cache_dir = std::filesystem::temp_directory_path() /
                           ("ov_auto_cache_device_disabled_" +
                            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    // The mocked core returns an empty compile config, so the blob id only depends on the model.
    std::ofstream(cache_dir / (ov::ModelCache::compute_hash(model, ov::AnyMap{}) + ".blob")) << "blob";
    // The matching blob sits in the global cache, but caching is disabled for GPU itself.
    ov::AnyMap properties = {
        ov::device::priorities("CPU,GPU"),
        ov::cache_path(cache_dir),
        ov::device::properties(ov::AnyMap{{"GPU", ov::AnyMap{{ov::cache_path.name(), std::string{}}}}})};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_NE(devices.find(cpu_device), std::string::npos);
    EXPECT_EQ(properties.count(ov::intel_auto::enable_startup_fallback.name()), 0u);
    EXPECT_EQ(properties.count(ov::intel_auto::enable_runtime_fallback.name()), 0u);
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, cacheProbeKeepsDeviceId) {
    const auto cache_dir = std::filesystem::temp_directory_path() /
                           ("ov_auto_cache_probe_device_id_" +
                            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    std::string probed_id;
    ON_CALL(*core, create_compile_config(StrEq("GPU"), _))
        .WillByDefault(::testing::Invoke([&probed_id](const std::string&, const ov::AnyMap& config) -> ov::AnyMap {
            if (const auto it = config.find(ov::device::id.name()); it != config.end()) {
                probed_id = it->second.as<std::string>();
            }
            return {};
        }));
    ov::AnyMap properties = {ov::device::priorities("CPU,GPU.1"), ov::cache_path(cache_dir)};
    OV_ASSERT_NO_THROW(plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_EQ(probed_id, "1");
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, failingCacheProbeDoesNotBreakDeviceList) {
    const auto cache_dir =
        std::filesystem::temp_directory_path() /
        ("ov_auto_cache_probe_failure_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    ON_CALL(*core, create_compile_config(_, _))
        .WillByDefault(::testing::Invoke([](const std::string&, const ov::AnyMap&) -> ov::AnyMap {
            OPENVINO_THROW("no plugin");
        }));
    ov::AnyMap properties = {ov::device::priorities("CPU,GPU"), ov::cache_path(cache_dir)};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_NE(devices.find(cpu_device), std::string::npos);
    EXPECT_EQ(properties.count(ov::intel_auto::enable_startup_fallback.name()), 0u);
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, failingConfigLookupDoesNotBreakDeviceList) {
    set_global_cache("");
    // e.g. GPU.1 configured with a conflicting ov::device::id; parse_meta_devices() discards it later.
    ON_CALL(*core, get_supported_property(StrEq("GPU.1"), _, _))
        .WillByDefault(::testing::Invoke([](const std::string&, const ov::AnyMap&, const bool) -> ov::AnyMap {
            OPENVINO_THROW("conflicting device id");
        }));
    ov::AnyMap properties = {ov::device::priorities("GPU.1,CPU")};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_NE(devices.find(cpu_device), std::string::npos);
}

TEST_F(AutoCachePrecompileTest, nonOvExceptionInCacheProbeDoesNotBreakDeviceList) {
    ON_CALL(*core, get_supported_property(StrEq("GPU.1"), _, _))
        .WillByDefault(::testing::Invoke([](const std::string&, const ov::AnyMap&, const bool) -> ov::AnyMap {
            throw std::bad_cast();
        }));
    ov::AnyMap properties = {ov::device::priorities("GPU.1,CPU"), ov::cache_path("test_cache_dir")};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_NE(devices.find(cpu_device), std::string::npos);
}

TEST_F(AutoCachePrecompileTest, customBlobIdDoesNotPruneCpuFallback) {
    const auto cache_dir =
        std::filesystem::temp_directory_path() /
        ("ov_auto_cache_blob_id_prune_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    // A custom ID carries no device information, so this file must not count as a GPU cache hit.
    std::ofstream(cache_dir / "746352.blob") << "blob";
    ov::AnyMap properties = {ov::device::priorities("CPU,GPU"), ov::cache_path(cache_dir), ov::cache_blob_id(746352)};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_NE(devices.find(cpu_device), std::string::npos);
    EXPECT_EQ(properties.count(ov::intel_auto::enable_startup_fallback.name()), 0u);
    EXPECT_EQ(properties.count(ov::intel_auto::enable_runtime_fallback.name()), 0u);
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, compileForAllKeepsCpuRetryCandidateWhenOtherDeviceHasCachedBlob) {
    const auto cache_dir =
        std::filesystem::temp_directory_path() /
        ("ov_auto_cache_keep_cpu_blob_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    std::ofstream(cache_dir / (ov::ModelCache::compute_hash(model, ov::AnyMap{}) + ".blob")) << "blob";
    ov::AnyMap properties = {ov::device::priorities("CPU,GPU"),
                             ov::cache_path(cache_dir),
                             ov::intel_auto::compile_for_all(true)};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_NE(devices.find(cpu_device), std::string::npos);
    EXPECT_NE(devices.find("GPU"), std::string::npos);
    EXPECT_EQ(properties.count(ov::intel_auto::enable_startup_fallback.name()), 0u);
    EXPECT_EQ(properties.count(ov::intel_auto::enable_runtime_fallback.name()), 0u);
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, compileForAllKeepsCpuRetryCandidateWhenBothFallbacksAreDisabled) {
    set_global_cache("test_cache_dir");
    ov::AnyMap properties = {ov::device::priorities("CPU,GPU"),
                             ov::intel_auto::compile_for_all(true),
                             ov::intel_auto::enable_startup_fallback(false),
                             ov::intel_auto::enable_runtime_fallback(false)};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_NE(devices.find(cpu_device), std::string::npos);

    ov::AnyMap legacy_properties = {ov::device::priorities("CPU,GPU"),
                                    ov::intel_auto::enable_startup_fallback(false),
                                    ov::intel_auto::enable_runtime_fallback(false)};
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(legacy_properties, model, {}));
    EXPECT_EQ(devices.find(cpu_device), std::string::npos);
}

TEST_F(AutoCachePrecompileTest, deviceScopedBlobIdKeepsLegacyCpuPruning) {
    ON_CALL(*core, get_supported_property(StrEq("GPU"), _, _))
        .WillByDefault(Return(ov::AnyMap{{ov::cache_blob_id.name(), std::string{"746352"}}}));
    ov::AnyMap properties = {
        ov::device::priorities("CPU,GPU"),
        ov::cache_path("test_cache_dir"),
        ov::intel_auto::compile_for_all(true),
        ov::intel_auto::enable_startup_fallback(false),
        ov::intel_auto::enable_runtime_fallback(false),
        ov::device::properties(ov::AnyMap{{"GPU", ov::AnyMap{{ov::cache_blob_id.name(), std::string{"746352"}}}}})};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    EXPECT_EQ(devices.find(cpu_device), std::string::npos);
    EXPECT_NE(devices.find("GPU"), std::string::npos);
}

class AutoCachePrecompileSharedManagerTest : public AutoCachePrecompileTestBase, public ::testing::Test {
protected:
    std::promise<void> gate;
    std::shared_future<void> gate_future = gate.get_future().share();
    std::once_flag gate_opened;
    std::atomic<int> actual_count{0};
    std::atomic<int> precompile_count{0};
    std::atomic<int> in_flight{0};
    std::atomic<int> max_in_flight{0};
    std::shared_ptr<NiceMock<ov::MockICompiledModel>> precompile_compiled_model;
    // Must be destroyed after the gate is opened, otherwise CachePrecompiler::stop() blocks.
    std::shared_ptr<ov::ICompiledModel> first;
    std::shared_ptr<ov::ICompiledModel> second;

    // The first pre-compilation blocks until the gate is opened.
    void SetUp() override {
        set_global_cache("test_cache_dir");
        set_devices({cpu_device, "GPU.0", actual_device});
        on_compile(cpu_device, [this]() -> ov::SoPtr<ov::ICompiledModel> {
            return {mockIExeNet, {}};
        });
        on_compile(actual_device, [this]() -> ov::SoPtr<ov::ICompiledModel> {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            actual_count++;
            return {mockIExeNetActual, {}};
        });
        precompile_compiled_model = make_compiled_model();
        on_compile("GPU.0", [this]() -> ov::SoPtr<ov::ICompiledModel> {
            const auto current = ++in_flight;
            max_in_flight = std::max(max_in_flight.load(), current);
            if (++precompile_count == 1) {
                gate_future.wait();
            }
            --in_flight;
            return {precompile_compiled_model, {}};
        });
        config.insert(ov::intel_auto::compile_for_all(true));
    }

    void open_gate() {
        std::call_once(gate_opened, [this] {
            gate.set_value();
        });
    }

    void TearDown() override {
        open_gate();
    }
};

TEST_F(AutoCachePrecompileSharedManagerTest, precompilesOfDifferentModelsDoNotOverlap) {
    OV_ASSERT_NO_THROW(first = plugin->compile_model(model, config));
    ASSERT_TRUE(wait_until([&] {
        return precompile_count.load() == 1;
    }));
    OV_ASSERT_NO_THROW(second = plugin->compile_model(model->clone(), config));
    ASSERT_TRUE(wait_until([&] {
        return actual_count.load() == 2;
    }));
    // The second pre-compilation is queued behind the blocked first one.
    EXPECT_FALSE(wait_until(
        [&] {
            return precompile_count.load() > 1;
        },
        std::chrono::milliseconds(500)));
    open_gate();
    EXPECT_TRUE(wait_until([&] {
        return precompile_count.load() == 2;
    }));
    EXPECT_EQ(max_in_flight.load(), 1);
}

TEST_F(AutoCachePrecompileSharedManagerTest, destroyingQueuedModelCancelsItsPrecompile) {
    OV_ASSERT_NO_THROW(first = plugin->compile_model(model, config));
    ASSERT_TRUE(wait_until([&] {
        return precompile_count.load() == 1;
    }));
    OV_ASSERT_NO_THROW(second = plugin->compile_model(model->clone(), config));
    ASSERT_TRUE(wait_until([&] {
        return actual_count.load() == 2;
    }));
    // Give the second pre-compilation time to be queued behind the blocked first one.
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    auto destroyed = std::async(std::launch::async, [this] {
        second.reset();
    });
    EXPECT_EQ(destroyed.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    open_gate();
    first.reset();
    // Neither the cancelled model nor the one just destroyed may compile GPU.0 again.
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    EXPECT_EQ(precompile_count.load(), 1);
    EXPECT_EQ(max_in_flight.load(), 1);
}

TEST_F(AutoCachePrecompileTest, destructionSkipsRemainingDevices) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", "NPU", actual_device});
    use_default_startup_compilation();
    std::promise<void> precompile_started;
    std::atomic<int> npu_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_started.set_value();
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        return {precompile_compiled_model, {}};
    });
    on_compile("NPU", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        npu_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    ASSERT_EQ(precompile_started.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    compiled_model.reset();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(npu_count.load(), 0);
}

TEST_F(AutoCachePrecompileTest, failedActualDeviceIsNotPrecompiled) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", actual_device});
    std::atomic<int> select_count{0};
    ON_CALL(*plugin, select_device(_, _, _, _, _)).WillByDefault(InvokeWithoutArgs([&]() {
        return select_count++ == 0 ? metaDevices[2] : metaDevices[1];
    }));
    on_compile(cpu_device, [this]() -> ov::SoPtr<ov::ICompiledModel> {
        return {mockIExeNet, {}};
    });
    std::atomic<int> actual_count{0};
    on_compile(actual_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        actual_count++;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        OPENVINO_THROW("compile failure on ", actual_device);
    });
    std::atomic<int> retry_count{0};
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        retry_count++;
        return {mockIExeNetActual, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    ASSERT_TRUE(wait_until([&] {
        return retry_count.load() == 1;
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(actual_count.load(), 1);
    EXPECT_EQ(retry_count.load(), 1);
}

TEST_F(AutoCachePrecompileTest, emptyConfigCpuIsRetriedWhenActualDeviceFails) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, actual_device});
    config.insert(ov::intel_auto::enable_startup_fallback(false));
    std::atomic<int> select_count{0};
    ON_CALL(*plugin, select_device(_, _, _, _, _)).WillByDefault(InvokeWithoutArgs([&]() {
        return select_count++ == 0 ? metaDevices[1] : metaDevices[0];
    }));
    std::atomic<int> cpu_count{0};
    on_compile(cpu_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        cpu_count++;
        return {mockIExeNet, {}};
    });
    on_compile(actual_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        OPENVINO_THROW("compile failure on ", actual_device);
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return cpu_count.load() == 1;
    }));
}

TEST_F(AutoCachePrecompileTest, precompilesOtherDeviceWhenActualFailsAndCpuTakesOver) {
    set_global_cache("test_cache_dir");
    set_devices({actual_device, cpu_device, "GPU.0"});
    std::atomic<int> select_count{0};
    ON_CALL(*plugin, select_device(_, _, _, _, _)).WillByDefault(InvokeWithoutArgs([&]() {
        return select_count++ == 0 ? metaDevices[0] : metaDevices[1];
    }));
    std::atomic<int> cpu_count{0};
    on_compile(cpu_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        cpu_count++;
        return {mockIExeNet, {}};
    });
    on_compile(actual_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        OPENVINO_THROW("compile failure on ", actual_device);
    });
    std::atomic<int> precompile_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return precompile_count.load() == 1;
    }));
    EXPECT_EQ(cpu_count.load(), 1);
}

TEST_F(AutoCachePrecompileTest, precompilesOtherDeviceWhenCpuIsActualDevice) {
    set_global_cache("test_cache_dir");
    set_devices({"GPU.0", cpu_device});
    std::atomic<int> cpu_count{0};
    on_compile(cpu_device, [this, &cpu_count]() -> ov::SoPtr<ov::ICompiledModel> {
        cpu_count++;
        return {mockIExeNet, {}};
    });
    std::atomic<int> precompile_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return precompile_count.load() == 1;
    }));
    EXPECT_EQ(cpu_count.load(), 1);
}

TEST_F(AutoCachePrecompileTest, candidatesWithoutCacheThrows) {
    set_global_cache("");
    set_devices({"GPU.0", cpu_device});
    on_compile(cpu_device, [this]() -> ov::SoPtr<ov::ICompiledModel> {
        return {mockIExeNet, {}};
    });
    on_compile("GPU.0", [this]() -> ov::SoPtr<ov::ICompiledModel> {
        return {mockIExeNetActual, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));
    EXPECT_THROW(plugin->compile_model(model, config), ov::Exception);
}

TEST_F(AutoCachePrecompileTest, compileForAllWithoutCacheThrows) {
    set_global_cache("");
    set_devices({actual_device});
    use_default_startup_compilation();
    config.insert(ov::intel_auto::compile_for_all(true));
    EXPECT_THROW(plugin->compile_model(model, config), ov::Exception);
}

TEST_F(AutoCachePrecompileTest, ignoredWhenCacheBlobIdIsSet) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", actual_device});
    use_default_startup_compilation();
    std::atomic<int> precompile_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));
    config.insert(ov::cache_blob_id(746352));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_FALSE(wait_until(
        [&] {
            return precompile_count.load() > 0;
        },
        std::chrono::milliseconds(500)));
}

TEST_F(AutoCachePrecompileTest, ignoredWhenCandidateHasCacheBlobId) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", actual_device});
    metaDevices[1].config = ov::AnyMap{{ov::cache_blob_id.name(), std::string{"746352"}}};
    ON_CALL(*plugin, parse_meta_devices(_, _)).WillByDefault(Return(metaDevices));
    use_default_startup_compilation();
    std::atomic<int> precompile_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_FALSE(wait_until(
        [&] {
            return precompile_count.load() > 0;
        },
        std::chrono::milliseconds(500)));
}

TEST_F(AutoCachePrecompileTest, blobProbeHonorsCacheBlobId) {
    const auto cache_dir =
        std::filesystem::temp_directory_path() /
        ("ov_auto_cache_blob_id_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    std::ofstream(cache_dir / "746352.blob") << "blob";
    const auto is_cached = [&](ov::AnyMap properties) {
        properties.insert(ov::cache_dir(cache_dir.string()));
        return ov::auto_plugin::CacheManager::is_blob_cached(*core, "GPU.0", properties, model, {});
    };
    EXPECT_TRUE(is_cached({ov::cache_blob_id(746352)}));
    EXPECT_FALSE(is_cached({ov::cache_blob_id(1)}));
    // Without a user ID the hash is used, and no blob exists for it.
    EXPECT_FALSE(is_cached({}));
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, blobProbeUsesTheConfigOfTheCompilation) {
    const auto cache_dir =
        std::filesystem::temp_directory_path() /
        ("ov_auto_cache_probe_config_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    // The cache key follows the performance mode, whose default is not LATENCY for this device.
    ON_CALL(*core, create_compile_config(_, _)).WillByDefault([](const std::string&, const ov::AnyMap& config) {
        const auto hint = config.find(ov::hint::performance_mode.name());
        return ov::AnyMap{{ov::hint::performance_mode.name(),
                           hint == config.end() ? std::string{"THROUGHPUT"} : hint->second.as<std::string>()}};
    });
    // AUTO compiles with LATENCY unless the user sets a mode, so that is the blob an earlier run left behind.
    std::ofstream(
        cache_dir /
        (ov::ModelCache::compute_hash(model, ov::AnyMap{{ov::hint::performance_mode.name(), std::string{"LATENCY"}}}) +
         ".blob"))
        << "blob";
    ov::AnyMap properties = {ov::device::priorities("CPU,GPU"), ov::cache_path(cache_dir)};
    std::string devices;
    OV_ASSERT_NO_THROW(devices = plugin->Plugin::get_device_list(properties, model, {}));
    // the blob was found, so the CPU helper is dropped
    EXPECT_EQ(devices.find(cpu_device), std::string::npos);
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, blobProbeIgnoresDeviceWithoutModelCachingSupport) {
    const auto cache_dir = std::filesystem::temp_directory_path() /
                           ("ov_auto_cache_probe_unsupported_" +
                            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(cache_dir);
    std::ofstream(cache_dir / "746352.blob") << "blob";
    ON_CALL(*core, device_supports_model_caching(StrEq("GPU.0"))).WillByDefault(Return(false));
    const ov::AnyMap properties = {ov::cache_dir(cache_dir.string()), ov::cache_blob_id(746352)};
    EXPECT_FALSE(ov::auto_plugin::CacheManager::is_blob_cached(*core, "GPU.0", properties, model, {}));
    EXPECT_TRUE(ov::auto_plugin::CacheManager::is_blob_cached(*core, "GPU.1", properties, model, {}));
    std::filesystem::remove_all(cache_dir);
}

TEST_F(AutoCachePrecompileTest, disableCachingKeepsOnlyAnEmptyCacheDir) {
    ov::AnyMap config = {ov::cache_path(std::filesystem::path("test_cache.bin"))};
    EXPECT_TRUE(ov::auto_plugin::CacheManager::disable_caching(*core, "CPU", config));
    EXPECT_EQ(config.count(ov::cache_path.name()), 0u);
    ASSERT_EQ(config.count(ov::cache_dir.name()), 1u);
    EXPECT_TRUE(config.at(ov::cache_dir.name()).as<std::string>().empty());
    // nothing to disable once the cache is off
    EXPECT_FALSE(ov::auto_plugin::CacheManager::disable_caching(*core, "CPU", config));
}

TEST_F(AutoCachePrecompileTest, skipsDeviceWhoseModelIsAlreadyCompiledByTheOwner) {
    set_global_cache("test_cache_dir");
    std::atomic<int> loaded_count{0};
    std::atomic<int> other_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        loaded_count++;
        return {precompile_compiled_model, {}};
    });
    on_compile("NPU", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        other_count++;
        return {precompile_compiled_model, {}};
    });
    ov::auto_plugin::CacheManager manager;
    auto precompiler =
        std::make_shared<ov::auto_plugin::CachePrecompiler>(manager, core, model, std::filesystem::path{}, "test");
    precompiler->start(actual_device, {{"GPU.0", {}, -1}, {"NPU", {}, -1}}, [](const std::string& device) {
        return device == "GPU.0";
    });
    // the devices are handled in order, so NPU being compiled means GPU.0 was already decided
    EXPECT_TRUE(wait_until([&] {
        return other_count.load() == 1;
    }));
    EXPECT_EQ(loaded_count.load(), 0);
    precompiler->stop();
}

TEST_F(AutoCachePrecompileTest, claimedDeviceIsNotPrecompiled) {
    set_global_cache("test_cache_dir");
    std::atomic<int> claimed_count{0};
    std::atomic<int> other_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        claimed_count++;
        return {precompile_compiled_model, {}};
    });
    on_compile("NPU", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        other_count++;
        return {precompile_compiled_model, {}};
    });
    ov::auto_plugin::CacheManager manager;
    auto precompiler =
        std::make_shared<ov::auto_plugin::CachePrecompiler>(manager, core, model, std::filesystem::path{}, "test");
    precompiler->claim_device("GPU.0");
    precompiler->start(actual_device, {{"GPU.0", {}, -1}, {"NPU", {}, -1}});
    EXPECT_TRUE(wait_until([&] {
        return other_count.load() == 1;
    }));
    EXPECT_EQ(claimed_count.load(), 0);
    precompiler->stop();
}

TEST_F(AutoCachePrecompileTest, claimWaitsForTheInFlightPrecompile) {
    set_global_cache("test_cache_dir");
    std::promise<void> gate;
    auto gate_future = gate.get_future().share();
    std::atomic<bool> compiling{false};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        compiling = true;
        gate_future.wait();
        return {precompile_compiled_model, {}};
    });
    ov::auto_plugin::CacheManager manager;
    auto precompiler =
        std::make_shared<ov::auto_plugin::CachePrecompiler>(manager, core, model, std::filesystem::path{}, "test");
    precompiler->start(actual_device, {{"GPU.0", {}, -1}});
    const bool started = wait_until([&] {
        return compiling.load();
    });
    if (!started) {
        gate.set_value();
        precompiler->stop();
    }
    ASSERT_TRUE(started);
    std::atomic<bool> claimed{false};
    std::thread claimer([&] {
        precompiler->claim_device("GPU.0");
        claimed = true;
    });
    EXPECT_FALSE(wait_until(
        [&] {
            return claimed.load();
        },
        std::chrono::milliseconds(300)));
    gate.set_value();
    claimer.join();
    EXPECT_TRUE(claimed.load());
    precompiler->stop();
}

TEST_F(AutoCachePrecompileTest, compileServiceRecordsTheCostOfEachCompilation) {
    auto compiled_model = make_compiled_model();
    ON_CALL(*compiled_model, get_property(StrEq(ov::loaded_from_cache.name()))).WillByDefault(Return(ov::Any(true)));
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        return {compiled_model, {}};
    });
    ov::auto_plugin::CompileService service(core, {}, "test");
    EXPECT_FALSE(service.stats("GPU.0"));
    EXPECT_TRUE(service.compile(model, "GPU.0", {}));
    EXPECT_TRUE(service.compile(model, "GPU.0", {}));
    const auto stats = service.stats("GPU.0");
    ASSERT_TRUE(stats);
    EXPECT_EQ(stats->last_loaded_from_cache, std::optional<bool>(true));
    EXPECT_GE(stats->last_compile_ms, 0.0);
}

TEST_F(AutoCachePrecompileTest, compileServiceKeepsAnOnDemandDeviceOutOfTheBackgroundLane) {
    set_global_cache("test_cache_dir");
    std::atomic<int> gpu_count{0};
    std::atomic<int> npu_count{0};
    auto compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        gpu_count++;
        return {compiled_model, {}};
    });
    on_compile("NPU", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        npu_count++;
        return {compiled_model, {}};
    });
    ov::auto_plugin::CacheManager manager;
    ov::auto_plugin::CompileService service(core, {}, "test");
    service.enable_precompile(manager, model);
    ASSERT_TRUE(service.has_precompile());
    EXPECT_TRUE(service.compile(model, "GPU.0", {}));
    service.start_precompile(actual_device, {{"GPU.0", {}, -1}, {"NPU", {}, -1}}, {});
    EXPECT_TRUE(wait_until([&] {
        return npu_count.load() == 1;
    }));
    // only the on-demand compilation
    EXPECT_EQ(gpu_count.load(), 1);
    service.stop_precompile();
}

TEST_F(AutoCachePrecompileTest, throwsForExplicitDeviceWithCachingDisabled) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", "NPU", actual_device});
    metaDevices[2].config = ov::AnyMap{{ov::cache_dir.name(), std::string{}}};
    ON_CALL(*plugin, parse_meta_devices(_, _)).WillByDefault(Return(metaDevices));
    use_default_startup_compilation();
    config.insert(ov::intel_auto::compile_for_all(true));

    try {
        plugin->compile_model(model, config);
        FAIL() << "compile_for_all must reject a candidate device without a cache";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("NPU"), std::string::npos) << ex.what();
    }
}

TEST_F(AutoCachePrecompileTest, throwsForAnExplicitDeviceWithoutModelCachingSupport) {
    set_global_cache("test_cache_dir");
    ON_CALL(*core, device_supports_model_caching(StrEq("NPU"))).WillByDefault(Return(false));
    set_devices({cpu_device, "GPU.0", "NPU", actual_device});
    use_default_startup_compilation();
    config.insert(ov::intel_auto::compile_for_all(true));

    try {
        plugin->compile_model(model, config);
        FAIL() << "compile_for_all must reject a candidate device that cannot cache";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("NPU"), std::string::npos) << ex.what();
    }
}

TEST_F(AutoCachePrecompileTest, dropsAnAutoSelectedDeviceWithoutModelCachingSupport) {
    set_global_cache("test_cache_dir");
    ON_CALL(*core, device_supports_model_caching(StrEq("NPU"))).WillByDefault(Return(false));
    set_devices({cpu_device, "GPU.0", "NPU", actual_device});
    // no device list from the user, AUTO picks the candidates itself
    ON_CALL(*core, get_available_devices())
        .WillByDefault(Return(std::vector<std::string>{cpu_device, "GPU.0", "NPU", actual_device}));
    config.erase(ov::device::priorities.name());
    use_default_startup_compilation();
    std::atomic<int> gpu_count{0};
    std::atomic<int> npu_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        gpu_count++;
        return {precompile_compiled_model, {}};
    });
    on_compile("NPU", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        npu_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return gpu_count.load() == 1;
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    // it is not a candidate, so it is neither pre-compiled nor selected
    EXPECT_EQ(npu_count.load(), 0);
}

// A positive token names its devices; a device excluded or only discovered by AUTO is dropped, not rejected.
TEST_F(AutoCachePrecompileTest, namedAndExcludedPrioritiesDropOnlyTheUnnamedNonReloadableDevice) {
    set_global_cache("test_cache_dir");
    ON_CALL(*core, device_supports_model_caching(StrEq("NPU"))).WillByDefault(Return(false));
    ON_CALL(*core, get_available_devices())
        .WillByDefault(Return(std::vector<std::string>{cpu_device, "GPU.0", "NPU", actual_device}));
    set_devices({cpu_device, "GPU.0", "NPU", actual_device});
    config[ov::device::priorities.name()] = std::string("GPU,-NPU");
    use_default_startup_compilation();
    std::atomic<int> gpu_count{0};
    std::atomic<int> npu_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        gpu_count++;
        return {precompile_compiled_model, {}};
    });
    on_compile("NPU", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        npu_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return gpu_count.load() == 1;
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(npu_count.load(), 0);
}

TEST_F(AutoCachePrecompileTest, throwsForANamedDeviceEvenWhenAnotherOneIsExcluded) {
    set_global_cache("test_cache_dir");
    ON_CALL(*core, device_supports_model_caching(StrEq("GPU.0"))).WillByDefault(Return(false));
    set_devices({cpu_device, "GPU.0", "NPU", actual_device});
    config[ov::device::priorities.name()] = std::string("GPU,-NPU");
    use_default_startup_compilation();
    config.insert(ov::intel_auto::compile_for_all(true));

    try {
        plugin->compile_model(model, config);
        FAIL() << "compile_for_all must reject a named device that cannot cache";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("GPU.0"), std::string::npos) << ex.what();
    }
}

// No auto-selected device can cache, so there is nothing to pre-compile: AUTO compiles as usual.
TEST_F(AutoCachePrecompileTest, degradesWhenNoAutoSelectedDeviceSupportsModelCaching) {
    set_global_cache("test_cache_dir");
    ON_CALL(*core, device_supports_model_caching(_)).WillByDefault(Return(false));
    ON_CALL(*core, get_available_devices())
        .WillByDefault(Return(std::vector<std::string>{cpu_device, "GPU.0", actual_device}));
    set_devices({cpu_device, "GPU.0", actual_device});
    config.erase(ov::device::priorities.name());
    use_default_startup_compilation();
    std::atomic<int> gpu_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        gpu_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_EQ(gpu_count.load(), 0);
}

TEST_F(AutoCachePrecompileTest, degradesWhenOneDeviceHasNoCacheLocationAndOthersLackCachingSupport) {
    set_global_cache("test_cache_dir");
    // The device without a cache location must stay: it is what made the old code report a missing cache_dir.
    set_device_cache("GPU.0", "");
    ON_CALL(*core, device_supports_model_caching(_)).WillByDefault(Return(false));
    ON_CALL(*core, get_available_devices())
        .WillByDefault(Return(std::vector<std::string>{cpu_device, "GPU.0", actual_device}));
    set_devices({cpu_device, "GPU.0", actual_device});
    config.erase(ov::device::priorities.name());
    use_default_startup_compilation();
    std::atomic<int> cpu_count{0};
    on_compile(cpu_device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
        cpu_count++;
        return {mockIExeNet, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    // compile_for_all is off, so the startup fallback is not disabled and the CPU helper runs
    EXPECT_TRUE(wait_until([&] {
        return cpu_count.load() == 1;
    }));
}

TEST_F(AutoCachePrecompileTest, throwsForAutoSelectedDevicesWhenNoCacheLocationIsSet) {
    ON_CALL(*core, get_available_devices())
        .WillByDefault(Return(std::vector<std::string>{cpu_device, "GPU.0", actual_device}));
    set_devices({cpu_device, "GPU.0", actual_device});
    config.erase(ov::device::priorities.name());
    use_default_startup_compilation();
    config.insert(ov::intel_auto::compile_for_all(true));

    try {
        plugin->compile_model(model, config);
        FAIL() << "compile_for_all must require a cache location";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("cache"), std::string::npos) << ex.what();
    }
}

TEST_F(AutoCachePrecompileTest, throwsForExplicitDeviceWithCachingDisabledInCore) {
    set_global_cache("test_cache_dir");
    set_device_cache("NPU", "");
    set_devices({cpu_device, "GPU.0", "NPU", actual_device});
    use_default_startup_compilation();
    config.insert(ov::intel_auto::compile_for_all(true));

    try {
        plugin->compile_model(model, config);
        FAIL() << "compile_for_all must reject a candidate device without a cache";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find("NPU"), std::string::npos) << ex.what();
    }
}

TEST_F(AutoCachePrecompileTest, throwsForCpuWithoutCacheEvenWhenOtherDevicesHaveOne) {
    set_global_cache("test_cache_dir");
    set_device_cache(cpu_device, "");
    set_devices({cpu_device, "GPU.0", actual_device});
    use_default_startup_compilation();
    config.insert(ov::intel_auto::compile_for_all(true));

    try {
        plugin->compile_model(model, config);
        FAIL() << "compile_for_all must reject a CPU candidate without a cache";
    } catch (const ov::Exception& ex) {
        EXPECT_NE(std::string(ex.what()).find(cpu_device), std::string::npos) << ex.what();
    }
}

TEST_F(AutoCachePrecompileTest, dropsAnAutoSelectedDeviceWithCachingDisabled) {
    set_global_cache("test_cache_dir");
    set_device_cache("NPU", "");
    set_devices({cpu_device, "GPU.0", "NPU", actual_device});
    // no device list from the user, AUTO picks the candidates itself
    ON_CALL(*core, get_available_devices())
        .WillByDefault(Return(std::vector<std::string>{cpu_device, "GPU.0", "NPU", actual_device}));
    config.erase(ov::device::priorities.name());
    use_default_startup_compilation();
    std::atomic<int> gpu_count{0};
    std::atomic<int> npu_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        gpu_count++;
        return {precompile_compiled_model, {}};
    });
    on_compile("NPU", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        npu_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return gpu_count.load() == 1;
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    // it is not a candidate, so it is neither pre-compiled nor selected
    EXPECT_EQ(npu_count.load(), 0);
}

TEST_F(AutoCachePrecompileTest, usesDeviceScopedCacheSetting) {
    set_global_cache("");
    set_device_cache(cpu_device, "device_cache_dir");
    set_device_cache("GPU.0", "device_cache_dir");
    set_device_cache(actual_device, "device_cache_dir");
    set_devices({cpu_device, "GPU.0", actual_device});
    use_default_startup_compilation();
    std::atomic<int> precompile_count{0};
    auto precompile_compiled_model = make_compiled_model();
    on_compile("GPU.0", [&]() -> ov::SoPtr<ov::ICompiledModel> {
        precompile_count++;
        return {precompile_compiled_model, {}};
    });
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_TRUE(wait_until([&] {
        return precompile_count.load() == 1;
    }));
}

TEST_F(AutoCachePrecompileTest, precompilesPrivateModelSnapshot) {
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", actual_device});
    use_default_startup_compilation();
    std::mutex captured_mutex;
    std::shared_ptr<const ov::Model> captured_model;
    auto precompile_compiled_model = make_compiled_model();
    ON_CALL(*core,
            compile_model(::testing::Matcher<const std::shared_ptr<const ov::Model>&>(_),
                          ::testing::Matcher<const std::string&>(StrEq("GPU.0")),
                          _))
        .WillByDefault(::testing::Invoke(
            [&](const std::shared_ptr<const ov::Model>& compiled, const std::string&, const ov::AnyMap&) {
                std::lock_guard<std::mutex> lock(captured_mutex);
                captured_model = compiled;
                return ov::SoPtr<ov::ICompiledModel>{precompile_compiled_model, {}};
            }));
    config.insert(ov::intel_auto::compile_for_all(true));

    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    ASSERT_TRUE(wait_until([&] {
        std::lock_guard<std::mutex> lock(captured_mutex);
        return captured_model != nullptr;
    }));
    std::lock_guard<std::mutex> lock(captured_mutex);
    EXPECT_NE(captured_model, model);
}

TEST_F(AutoCachePrecompileTest, modelCloneFailureIsReportedToCaller) {
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 3, 2, 2});
    auto relu = std::make_shared<cache_precompile_test::ThrowOnCloneRelu>(parameter);
    auto result = std::make_shared<ov::op::v0::Result>(relu);
    auto uncloneable_model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter});
    set_global_cache("test_cache_dir");
    set_devices({cpu_device, "GPU.0", actual_device});
    std::atomic<int> compile_count{0};
    for (const auto& device : {cpu_device, std::string("GPU.0"), actual_device}) {
        on_compile(device, [&]() -> ov::SoPtr<ov::ICompiledModel> {
            compile_count++;
            return {mockIExeNetActual, {}};
        });
    }
    config.insert(ov::intel_auto::compile_for_all(true));

    // The snapshot is taken before any compilation starts, so the failure reaches the caller.
    EXPECT_THROW(plugin->compile_model(uncloneable_model, config), ov::Exception);
    EXPECT_EQ(compile_count.load(), 0);
}
