// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "utils/device_telemetry.hpp"

#ifdef OV_AUTO_ENABLE_IPF
#    include "ClientApiC.h"
#    include "utils/log_util.hpp"
#endif

using namespace ov::auto_plugin;

// Parameters: OpenVINO device name, expected telemetry metric key.
using DeviceMonitorKeyParams = std::tuple<std::string,  // device name
                                          std::string,  // device type
                                          std::string   // expected metric key
                                          >;

class DeviceMonitorKeyTest : public ::testing::TestWithParam<DeviceMonitorKeyParams> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<DeviceMonitorKeyParams>& obj) {
        const auto& [device_name, device_type, expected_key] = obj.param;
        std::ostringstream result;
        std::string sanitized = device_name.empty() ? "empty" : device_name;
        std::replace(sanitized.begin(), sanitized.end(), '.', '_');
        result << "device_" << sanitized << "_type_" << (device_type.empty() ? "none" : device_type) << "_key_"
               << (expected_key.empty() ? "none" : expected_key);
        return result.str();
    }
};

TEST_P(DeviceMonitorKeyTest, maps_device_name_to_metric_key) {
    const auto& [device_name, device_type, expected_key] = GetParam();
    EXPECT_EQ(device_monitor::device_to_metric_key(device_name, device_type), expected_key);
}

const std::vector<DeviceMonitorKeyParams> deviceMonitorKeyConfigs = {
    DeviceMonitorKeyParams{"CPU", "", "CPUUtilization"},
    DeviceMonitorKeyParams{"GPU", "integrated", "IGPUUtilization"},
    DeviceMonitorKeyParams{"GPU", "discrete", "DGPUUtilization"},
    DeviceMonitorKeyParams{"GPU.0", "integrated", "IGPUUtilization"},
    DeviceMonitorKeyParams{"GPU.1", "discrete", "DGPUUtilization"},
    DeviceMonitorKeyParams{"GPU", "", ""},
    DeviceMonitorKeyParams{"NPU", "", "NPUUtilization"},
    DeviceMonitorKeyParams{"UNKNOWN", "", ""},
    DeviceMonitorKeyParams{"", "", ""}};

INSTANTIATE_TEST_SUITE_P(smoke_Auto_BehaviorTests,
                         DeviceMonitorKeyTest,
                         ::testing::ValuesIn(deviceMonitorKeyConfigs),
                         DeviceMonitorKeyTest::getTestCaseName);

TEST(DeviceMonitorTest, low_power_mode_gear_mapping_matches_expected_policy) {
    // Gears 1-3 request low-latency/performance operation (perf_curve_table); only
    // gears 4-7 request low power operation (low_power_device).
    EXPECT_FALSE(device_monitor::is_low_power_gear(-1));
    EXPECT_FALSE(device_monitor::is_low_power_gear(0));
    EXPECT_FALSE(device_monitor::is_low_power_gear(1));
    EXPECT_FALSE(device_monitor::is_low_power_gear(2));
    EXPECT_FALSE(device_monitor::is_low_power_gear(3));
    EXPECT_TRUE(device_monitor::is_low_power_gear(4));
    EXPECT_TRUE(device_monitor::is_low_power_gear(7));
    // Gears above the EPO-defined range are not low power.
    EXPECT_FALSE(device_monitor::is_low_power_gear(8));
    EXPECT_FALSE(device_monitor::is_low_power_gear(100));
}

TEST(DeviceMonitorTest, valid_gear_range_matches_epo_specification) {
    // EPO defines gears 1-7; anything outside that range is not a valid gear.
    EXPECT_FALSE(device_monitor::is_valid_gear(-1));
    EXPECT_FALSE(device_monitor::is_valid_gear(0));
    EXPECT_TRUE(device_monitor::is_valid_gear(1));
    EXPECT_TRUE(device_monitor::is_valid_gear(7));
    EXPECT_FALSE(device_monitor::is_valid_gear(8));
    EXPECT_FALSE(device_monitor::is_valid_gear(100));
}

TEST(DeviceMonitorTest, telemetry_client_low_power_mode_is_safe) {
    device_monitor::TelemetryClient client;
    std::optional<bool> low_power_mode;
    ASSERT_NO_THROW(low_power_mode = client.is_low_power_mode());
#ifndef OV_AUTO_ENABLE_IPF
    EXPECT_FALSE(low_power_mode.has_value());
#endif
}

// TelemetryClient::utilizations must never throw and must return values within
// [0.0, 100.0] when available. On builds without the telemetry backend it consistently
// returns an empty map.
TEST(DeviceMonitorTest, telemetry_client_utilizations_is_safe) {
    device_monitor::TelemetryClient client;
    std::unordered_map<std::string, float> utilizations;
    ASSERT_NO_THROW(utilizations = client.utilizations({{"CPU", ""}}));
    for (const auto& [device_name, utilization] : utilizations) {
        EXPECT_GE(utilization, 0.0f);
        EXPECT_LE(utilization, 100.0f);
    }
}

TEST(DeviceMonitorTest, telemetry_client_unknown_device_is_excluded) {
    device_monitor::TelemetryClient client;
    std::unordered_map<std::string, float> utilizations;
    ASSERT_NO_THROW(utilizations = client.utilizations({{"UNKNOWN_DEVICE", ""}}));
    EXPECT_EQ(utilizations.count("UNKNOWN_DEVICE"), 0u);
}

#ifdef OV_AUTO_ENABLE_IPF
TEST(DeviceMonitorTest, utilization_values_are_parsed_from_one_snapshot) {
    const std::string snapshot = R"({
        "Performance": {
            "CPUUtilization": 12.5,
            "NPUUtilization": 37.5
        },
        "Status": "Online"
    })";

    const auto utilizations = device_monitor::utilization_from_snapshot(
        snapshot,
        std::vector<std::pair<std::string, std::string>>{{"CPU", ""}, {"NPU", ""}});

    ASSERT_EQ(utilizations.count("CPU"), 1u);
    ASSERT_EQ(utilizations.count("NPU"), 1u);
    EXPECT_FLOAT_EQ(utilizations.at("CPU"), 12.5f);
    EXPECT_FLOAT_EQ(utilizations.at("NPU"), 37.5f);
}
#endif

#ifdef OV_AUTO_ENABLE_IPF
TEST(DeviceMonitorTest, parse_utilization_uses_gpu_fallback_for_igpu) {
    const std::string aiselector_json = R"({
        "Performance": {
            "GPUUtilization": 4.63
        },
        "Status": "Online"
    })";

    const auto utilization = device_monitor::parse_utilization_from_aiselector_json_for_test(aiselector_json,
                                                                                              "GPU",
                                                                                              "integrated");
    ASSERT_TRUE(utilization.has_value());
    EXPECT_FLOAT_EQ(utilization.value(), 4.63f);
}

TEST(DeviceMonitorTest, parse_utilization_returns_nullopt_when_igpu_keys_missing) {
    const std::string aiselector_json = R"({
        "Performance": {
            "CPUUtilization": 20.83
        },
        "Status": "Online"
    })";

    const auto utilization = device_monitor::parse_utilization_from_aiselector_json_for_test(aiselector_json,
                                                                                              "GPU",
                                                                                              "integrated");
    EXPECT_FALSE(utilization.has_value());
}
#endif

#ifdef OV_AUTO_ENABLE_IPF
namespace {

// Scripted stand-in for the IPF C API that records calls.
struct FakeIpf {
    ipf_err_t create_status = IpfError::IPF_ERR_OK;
    std::vector<std::string> create_configs;  // "<isolated>" marks IpfCreate(nullptr)
    std::vector<std::string> node_reads;
    std::map<std::string, int> read_counts;
    ipf_err_t register_status = IpfError::IPF_ERR_OK;
    std::vector<std::string> registered_paths;
    std::vector<std::string> unregistered_paths;
    size_t oversized_len = 0;  // non-zero: report success with this length
    // Produces one read's outcome; *required includes the NUL the wrapper appends.
    std::function<ipf_err_t(const std::string& path, std::string* payload, size_t* required, int attempt)> responder;
};

FakeIpf* g_fake_ipf = nullptr;

constexpr const char k_fake_aiselector_path[] = "Platform.Features.AISelector";

int32_t fake_ipf_create(const char* config, void** handle) {
    auto& fake = *g_fake_ipf;
    fake.create_configs.emplace_back(config != nullptr ? config : "<isolated>");
    *handle = reinterpret_cast<void*>(static_cast<intptr_t>(1));  // opaque token, never dereferenced
    // Scripted failures apply to in-process creation only, so the isolated fallback can succeed.
    return static_cast<int32_t>(config != nullptr ? fake.create_status : IpfError::IPF_ERR_OK);
}

void fake_ipf_destroy(void* /*handle*/) {}

int32_t fake_ipf_query(void* /*handle*/, const char* path, char* buffer, size_t* len) {
    auto& fake = *g_fake_ipf;
    const std::string node_path = path;
    fake.node_reads.push_back(node_path);
    const int attempt = ++fake.read_counts[node_path];
    if (fake.oversized_len != 0) {
        *len = fake.oversized_len;
        return static_cast<int32_t>(IpfError::IPF_ERR_OK);
    }
    if (!fake.responder) {
        return static_cast<int32_t>(IpfError::IPF_ERR_OK);
    }
    std::string payload;
    size_t required = 0;
    const ipf_err_t status = fake.responder(node_path, &payload, &required, attempt);
    if (status != IpfError::IPF_ERR_OK) {
        return static_cast<int32_t>(status);
    }
    if (*len < required) {
        *len = required;
        return static_cast<int32_t>(IpfError::IPF_ERR_BUFFERTOOSMALL);
    }
    std::memcpy(buffer, payload.c_str(), payload.size() + 1);
    *len = payload.size() + 1;
    return static_cast<int32_t>(IpfError::IPF_ERR_OK);
}

int32_t fake_ipf_register_event(void* /*handle*/,
                                const char* path,
                                device_monitor::IpfApiOverrides::EventFn /*cb*/,
                                void* /*context*/) {
    g_fake_ipf->registered_paths.emplace_back(path);
    return static_cast<int32_t>(g_fake_ipf->register_status);
}

int32_t fake_ipf_unregister_event(void* /*handle*/, const char* path, device_monitor::IpfApiOverrides::EventFn /*cb*/) {
    g_fake_ipf->unregistered_paths.emplace_back(path);
    return static_cast<int32_t>(IpfError::IPF_ERR_OK);
}

device_monitor::IpfApiOverrides MakeFakeOverrides(uint64_t sampling_interval_ms = 0, uint64_t quiescence_ms = 0) {
    device_monitor::IpfApiOverrides overrides;
    overrides.create = &fake_ipf_create;
    overrides.destroy = &fake_ipf_destroy;
    overrides.query_node = &fake_ipf_query;
    overrides.query_value = &fake_ipf_query;
    overrides.register_event = &fake_ipf_register_event;
    overrides.unregister_event = &fake_ipf_unregister_event;
    overrides.sampling_interval_ms = sampling_interval_ms;
    overrides.quiescence_ms = quiescence_ms;
    // Generous so that a loaded test machine cannot time out a read that does answer.
    overrides.snapshot_wait_ms = 5000;
    return overrides;
}

std::string MakeSnapshot(float cpu_utilization) {
    return R"({"Performance": {"CPUUtilization": )" + std::to_string(cpu_utilization) + R"(}, "Status": "Online"})";
}

// Sets an env var for the scope, restoring the previous value on destruction.
struct ScopedEnvVar {
    explicit ScopedEnvVar(const char* name, const char* value) : m_name(name) {
        if (const char* old = std::getenv(m_name)) {
            m_old = old;  // copy: _putenv_s may invalidate pointers into the environment block
            m_has_old = true;
        }
        SetValue(m_name, value);
    }
    ~ScopedEnvVar() {
        if (m_has_old) {
            SetValue(m_name, m_old.c_str());
        } else {
            UnsetValue(m_name);
        }
    }

private:
    static void SetValue(const char* name, const char* value) {
#if defined(_WIN32)
        _putenv_s(name, value);
#else
        ::setenv(name, value, 1);
#endif
    }
    static void UnsetValue(const char* name) {
#if defined(_WIN32)
        _putenv_s(name, "");
#else
        ::unsetenv(name);
#endif
    }
    const char* m_name;
    std::string m_old;
    bool m_has_old = false;
};

}  // namespace

class DeviceMonitorOverrideTest : public ::testing::Test {
protected:
    void SetUp() override {
        m_fake = FakeIpf{};
        g_fake_ipf = &m_fake;
    }
    void TearDown() override {
        g_fake_ipf = nullptr;
    }
    FakeIpf m_fake;
};

// query_ipf_string() retries with a larger buffer when the vendor API reports IPF_ERR_BUFFERTOOSMALL.
TEST_F(DeviceMonitorOverrideTest, buffer_too_small_is_retried_until_data_fits) {
    m_fake.responder = [](const std::string& path, std::string* payload, size_t* required, int attempt) {
        EXPECT_EQ(path, k_fake_aiselector_path);
        if (attempt == 1) {
            *required = 5000;  // larger than the initial 4096 B buffer
            return IpfError::IPF_ERR_BUFFERTOOSMALL;
        }
        *payload = MakeSnapshot(25.0f);
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    // 1000 ms interval keeps the background sampler from racing the read-count assertion.
    device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
    const auto utilizations = client.utilizations({{"CPU", ""}});
    ASSERT_EQ(utilizations.count("CPU"), 1u);
    EXPECT_FLOAT_EQ(utilizations.at("CPU"), 25.0f);
    EXPECT_EQ(m_fake.read_counts[k_fake_aiselector_path], 2);
}

TEST_F(DeviceMonitorOverrideTest, success_length_beyond_the_buffer_is_rejected) {
    m_fake.oversized_len = 1 << 16;
    device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
    EXPECT_TRUE(client.utilizations({{"CPU", ""}}).empty());
    EXPECT_EQ(m_fake.read_counts[k_fake_aiselector_path], 1);
}

// An opt-in in-process create whose probe reads fail must retreat to isolated hosting.
TEST_F(DeviceMonitorOverrideTest, in_process_probe_failure_falls_back_to_isolation) {
    ScopedEnvVar env("OV_AUTO_IPF_IN_PROCESS_PROVIDERS", "true");
    // Reads succeed but deliver empty payloads, so the probe fails and hosting retreats.
    m_fake.responder = [](const std::string&, std::string*, size_t* required, int) {
        *required = 1;
        return IpfError::IPF_ERR_OK;
    };
    device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
    ASSERT_EQ(m_fake.create_configs.size(), 2u);
    EXPECT_NE(m_fake.create_configs[0], "<isolated>");
    EXPECT_EQ(m_fake.create_configs[1], "<isolated>");
    EXPECT_TRUE(client.is_available());
}

TEST_F(DeviceMonitorOverrideTest, in_process_aiselector_only_failure_falls_back_to_isolation) {
    ScopedEnvVar env("OV_AUTO_IPF_IN_PROCESS_PROVIDERS", "true");
    m_fake.responder = [](const std::string& path, std::string* payload, size_t* required, int) {
        *payload = path == k_fake_aiselector_path ? "" : "{}";
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
    ASSERT_EQ(m_fake.create_configs.size(), 2u);
    EXPECT_EQ(m_fake.create_configs[1], "<isolated>");
}

TEST_F(DeviceMonitorOverrideTest, in_process_hosting_is_kept_when_both_probe_reads_succeed) {
    ScopedEnvVar env("OV_AUTO_IPF_IN_PROCESS_PROVIDERS", "true");
    m_fake.responder = [](const std::string&, std::string* payload, size_t* required, int) {
        *payload = MakeSnapshot(25.0f);
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
    ASSERT_EQ(m_fake.create_configs.size(), 1u);
    EXPECT_NE(m_fake.create_configs[0], "<isolated>");
    EXPECT_TRUE(client.is_available());
}

TEST_F(DeviceMonitorOverrideTest, in_process_create_failure_falls_back_to_isolation) {
    ScopedEnvVar env("OV_AUTO_IPF_IN_PROCESS_PROVIDERS", "true");
    m_fake.create_status = IpfError::IPF_ERR_BUFFERTOOSMALL;  // any non-OK status
    device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
    ASSERT_EQ(m_fake.create_configs.size(), 2u);
    EXPECT_NE(m_fake.create_configs[0], "<isolated>");
    EXPECT_EQ(m_fake.create_configs[1], "<isolated>");
    EXPECT_TRUE(client.is_available());
}

TEST_F(DeviceMonitorOverrideTest, failed_event_registration_is_not_unregistered) {
    m_fake.register_status = IpfError::IPF_ERR_BUFFERTOOSMALL;  // any non-OK status
    m_fake.responder = [](const std::string&, std::string* payload, size_t* required, int) {
        *payload = R"("Enabled")";
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    {
        device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
        client.is_low_power_mode();
        EXPECT_EQ(m_fake.registered_paths.size(), 1u);
    }
    EXPECT_TRUE(m_fake.unregistered_paths.empty());
}

// Only the documented boolean spellings enable in-process hosting; a garbage value must not.
TEST_F(DeviceMonitorOverrideTest, invalid_env_value_keeps_isolated_hosting) {
    ScopedEnvVar env("OV_AUTO_IPF_IN_PROCESS_PROVIDERS", "maybe");
    m_fake.responder = [](const std::string&, std::string*, size_t* required, int) {
        *required = 1;
        return IpfError::IPF_ERR_OK;
    };
    device_monitor::TelemetryClient client(MakeFakeOverrides());
    ASSERT_EQ(m_fake.create_configs.size(), 1u);
    EXPECT_EQ(m_fake.create_configs[0], "<isolated>");
}

// A cached snapshot must expire when the provider stops answering, and recover afterwards.
TEST_F(DeviceMonitorOverrideTest, stale_snapshot_reports_telemetry_unavailable) {
    std::atomic_bool provider_alive{true};
    m_fake.responder = [&provider_alive](const std::string&, std::string* payload, size_t* required, int) {
        if (!provider_alive.load()) {
            return IpfError::IPF_ERR_GETNODE;
        }
        *payload = MakeSnapshot(50.0f);
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    // The 10 ms sampling interval bounds staleness at 10 x 10 ms.
    device_monitor::TelemetryClient client(MakeFakeOverrides(10));
    ASSERT_FALSE(client.utilizations({{"CPU", ""}}).empty());
    provider_alive = false;
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    EXPECT_TRUE(client.utilizations({{"CPU", ""}}).empty());
    provider_alive = true;
    std::unordered_map<std::string, float> recovered;
    for (int i = 0; i < 100 && recovered.empty(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        recovered = client.utilizations({{"CPU", ""}});
    }
    EXPECT_FALSE(recovered.empty());
}

// The sampler must start on the first utilization fetch, not on client creation.
TEST_F(DeviceMonitorOverrideTest, sampler_starts_with_first_utilization_fetch) {
    m_fake.responder = [](const std::string&, std::string* payload, size_t* required, int) {
        *payload = MakeSnapshot(10.0f);
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
    EXPECT_TRUE(client.is_available());
    EXPECT_TRUE(m_fake.node_reads.empty());
    ASSERT_FALSE(client.utilizations({{"CPU", ""}}).empty());
    EXPECT_FALSE(m_fake.node_reads.empty());
}

// The cached snapshot is parsed on every dispatch; a lasting parse problem must warn only once.
TEST_F(DeviceMonitorOverrideTest, parse_failure_warns_only_on_transition) {
    std::atomic_bool numeric{false};
    m_fake.responder = [&numeric](const std::string&, std::string* payload, size_t* required, int) {
        *payload = numeric ? MakeSnapshot(10.0f) : R"({"Performance": {"CPUUtilization": "N/A"}})";
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    std::atomic_int warnings{0};
    set_log_level("LOG_WARNING");
    ON_CALL(*(HLogger), print(::testing::_)).WillByDefault([&warnings](std::stringstream& stream) {
        if (stream.str().find("CPUUtilization is not a number") != std::string::npos) {
            ++warnings;
        }
    });
    EXPECT_CALL(*(HLogger), print(::testing::_)).Times(::testing::AnyNumber());
    {
        device_monitor::TelemetryClient client(MakeFakeOverrides(10));
        const auto wait_for = [&client](bool available) {
            for (int i = 0; i < 100 && client.utilizations({{"CPU", ""}}).empty() == available; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        };
        for (int i = 0; i < 5; ++i) {
            EXPECT_TRUE(client.utilizations({{"CPU", ""}}).empty());
        }
        EXPECT_EQ(warnings, 1);
        // Recovery re-arms the warning.
        numeric = true;
        wait_for(true);
        numeric = false;
        wait_for(false);
        EXPECT_TRUE(client.utilizations({{"CPU", ""}}).empty());
        EXPECT_EQ(warnings, 2);
    }
    ov::mock_auto_plugin::MockLog::release();
    set_log_level("LOG_NONE");
}

// The first fetch after idle must get a fresh read.
TEST_F(DeviceMonitorOverrideTest, fetch_after_quiescence_waits_for_a_fresh_read) {
    std::atomic<float> load{30.0f};
    m_fake.responder = [&load](const std::string&, std::string* payload, size_t* required, int) {
        *payload = MakeSnapshot(load.load());
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    // The sampler parks after 100 ms; after 500 ms the 20 ms-interval cache is stale.
    device_monitor::TelemetryClient client(MakeFakeOverrides(20, 100));
    ASSERT_FALSE(client.utilizations({{"CPU", ""}}).empty());
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    load = 80.0f;
    const auto utilizations = client.utilizations({{"CPU", ""}});
    ASSERT_EQ(utilizations.count("CPU"), 1u);
    EXPECT_FLOAT_EQ(utilizations.at("CPU"), 80.0f);
}

// Provider reads belong to the sampler thread, also while the provider never answers.
TEST_F(DeviceMonitorOverrideTest, failing_provider_is_never_read_on_the_calling_thread) {
    const auto caller = std::this_thread::get_id();
    std::atomic_int caller_reads{0};
    std::atomic_int reads{0};
    m_fake.responder = [&](const std::string&, std::string*, size_t*, int) {
        ++reads;
        caller_reads += std::this_thread::get_id() == caller ? 1 : 0;
        return IpfError::IPF_ERR_GETNODE;
    };
    // The 1 s sampling interval keeps periodic reads out of the counting window.
    device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
    for (int i = 0; i < 20; ++i) {
        EXPECT_TRUE(client.utilizations({{"CPU", ""}}).empty());
    }
    EXPECT_EQ(reads, 1);
    EXPECT_EQ(caller_reads, 0);
}

// A provider call that does not return must not block device selection.
TEST_F(DeviceMonitorOverrideTest, hung_provider_does_not_block_selection) {
    std::atomic_bool release{false};
    m_fake.responder = [&release](const std::string&, std::string* payload, size_t* required, int) {
        while (!release) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        *payload = MakeSnapshot(10.0f);
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    auto overrides = MakeFakeOverrides(10);
    overrides.snapshot_wait_ms = 50;
    {
        device_monitor::TelemetryClient client(overrides);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) {
            EXPECT_TRUE(client.utilizations({{"CPU", ""}}).empty());
        }
        // 20 full waits would take 1 s; only the first one may wait.
        EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(800));
        release = true;
    }
}

// DTT reads and event (un)registration must not reach the real IPF library.
TEST_F(DeviceMonitorOverrideTest, low_power_mode_stays_inside_the_seam) {
    m_fake.responder = [](const std::string& path, std::string* payload, size_t* required, int) {
        if (path.ends_with("Software.Status")) {
            *payload = R"("Online")";
        } else if (path.ends_with("Software.Version")) {
            *payload = R"("1.7")";
        } else if (path.ends_with("EPO.Status")) {
            *payload = R"("Enabled")";
        } else if (path.ends_with("EPO.CurrentGear")) {
            *payload = R"("5")";
        } else {
            *payload = R"({"Status": "Online"})";
        }
        *required = payload->size() + 1;
        return IpfError::IPF_ERR_OK;
    };
    {
        device_monitor::TelemetryClient client(MakeFakeOverrides(1000));
        ASSERT_EQ(client.is_low_power_mode(), std::optional<bool>(true));  // gear 5
        ASSERT_EQ(m_fake.registered_paths.size(), 1u);
        EXPECT_EQ(m_fake.registered_paths[0], "Platform.Features.DTT.Policy.EPO.OnEpoGearChanged");
    }
    ASSERT_EQ(m_fake.unregistered_paths.size(), 1u);
    EXPECT_EQ(m_fake.unregistered_paths[0], "Platform.Features.DTT.Policy.EPO.OnEpoGearChanged");
}
#endif
