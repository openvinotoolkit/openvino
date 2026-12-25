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

// Scripted stand-in for the vendored IPF C API installed through IpfApiOverrides. Every fake
// records calls so tests can assert hosting mode, read counts and retry behavior.
struct FakeIpf {
    ipf_err_t create_status = IpfError::IPF_ERR_OK;
    std::vector<std::string> create_configs;  // "<isolated>" marks IpfCreate(nullptr)
    std::vector<std::string> node_reads;
    std::map<std::string, int> read_counts;
    // Produces one read's outcome; *required includes the NUL the wrapper appends.
    std::function<ipf_err_t(const std::string& path, std::string* payload, size_t* required, int attempt)> responder;
};

FakeIpf* g_fake_ipf = nullptr;

constexpr const char k_fake_aiselector_path[] = "Platform.Features.AISelector";

int32_t fake_ipf_create(const char* config, void** handle) {
    auto& fake = *g_fake_ipf;
    fake.create_configs.emplace_back(config != nullptr ? config : "<isolated>");
    *handle = reinterpret_cast<void*>(static_cast<intptr_t>(1));  // opaque token, never dereferenced
    return static_cast<int32_t>(fake.create_status);
}

void fake_ipf_destroy(void* /*handle*/) {}

int32_t fake_ipf_query(void* /*handle*/, const char* path, char* buffer, size_t* len) {
    auto& fake = *g_fake_ipf;
    const std::string node_path = path;
    fake.node_reads.push_back(node_path);
    const int attempt = ++fake.read_counts[node_path];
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

device_monitor::IpfApiOverrides MakeFakeOverrides(uint64_t sampling_interval_ms = 0) {
    device_monitor::IpfApiOverrides overrides;
    overrides.create = &fake_ipf_create;
    overrides.destroy = &fake_ipf_destroy;
    overrides.query_node = &fake_ipf_query;
    overrides.query_value = &fake_ipf_query;
    overrides.sampling_interval_ms = sampling_interval_ms;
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

// When the provider stops answering, a cached snapshot must expire into "telemetry unavailable"
// instead of serving frozen values; recovery must be picked up automatically.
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

// The sampler must start with the first utilization fetch, not with client creation: an
// availability-only client must never poll the provider.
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
#endif
