// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/auto_unit_test.hpp"
#include "background_gate.hpp"
#include "openvino/runtime/auto/properties.hpp"
#include "openvino/runtime/compilation_context.hpp"

#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <string>
#include <thread>

using namespace ov::mock_auto_plugin;
using namespace std::chrono_literals;

namespace ov::test {
namespace {

DeviceInformation make_device(const std::string& device_name) {
    DeviceInformation device;
    device.device_name = device_name;
    return device;
}

// Covers the BACKGROUND device selection mode: an inference is deferred until the platform is out of low power
// mode and at least one candidate device is below its utilization threshold, or the wait times out / aborts.
class AutoBackgroundInferenceTest : public tests::AutoTest, public ::testing::Test {
public:
    void SetUp() override {
        plugin->set_device_name("AUTO");
        ON_CALL(*core,
                compile_model(::testing::Matcher<const std::shared_ptr<const ov::Model>&>(_),
                              ::testing::Matcher<const std::string&>(StrEq("GPU.0")),
                              _))
            .WillByDefault(Return(mockExeNetworkActual));
        ON_CALL(*core,
                compile_model(::testing::Matcher<const std::shared_ptr<const ov::Model>&>(_),
                              ::testing::Matcher<const std::string&>(StrEq(ov::test::utils::DEVICE_CPU)),
                              _))
            .WillByDefault(Return(mockExeNetwork));
        config.insert(ov::device::priorities("GPU.0,CPU"));
        config.insert(
            ov::intel_auto::devices_utilization_threshold(std::map<std::string, unsigned>{{"GPU.0", 80}, {"CPU", 80}}));
        config.insert(ov::intel_auto::device_selection_mode(ov::intel_auto::DeviceSelectionMode::BACKGROUND));
    }

    void TearDown() override {
        testing::Mock::VerifyAndClearExpectations(core.get());
        testing::Mock::VerifyAndClearExpectations(plugin.get());
    }

    // every candidate reports a busy platform while busy is true and an idle one afterwards
    void mock_all_devices_busy(const std::shared_ptr<std::atomic<bool>>& busy) {
        ON_CALL(*plugin, get_device_utilizations)
            .WillByDefault([busy](const std::list<DeviceInformation>& devices) {
                std::unordered_map<std::string, float> result;
                const float value = busy->load() ? 95.0f : 10.0f;
                for (const auto& device : devices) {
                    result[device.device_name] = value;
                }
                return result;
            });
    }

    void run_inferences(const std::shared_ptr<ov::ICompiledModel>& compiled_model, size_t count) {
        std::shared_ptr<ov::IAsyncInferRequest> infer_request;
        OV_ASSERT_NO_THROW(infer_request = compiled_model->create_infer_request());
        for (size_t i = 0; i < count; i++) {
            OV_ASSERT_NO_THROW(infer_request->infer());
        }
    }
};

TEST_F(AutoBackgroundInferenceTest, background_mode_requires_utilization_threshold) {
    config.erase(ov::intel_auto::devices_utilization_threshold.name());
    EXPECT_THROW(plugin->compile_model(model, config), ov::Exception);
}

TEST_F(AutoBackgroundInferenceTest, background_mode_rejects_low_power_device) {
    config.insert(ov::intel_auto::low_power_device(ov::test::utils::DEVICE_CPU));
    bool thrown = false;
    try {
        plugin->compile_model(model, config);
    } catch (const ov::Exception& ex) {
        thrown = true;
        EXPECT_THAT(std::string(ex.what()), HasSubstr("low_power_device"));
    }
    EXPECT_TRUE(thrown);
}

// an idle platform runs background inferences right away, the per inference selection stays active
TEST_F(AutoBackgroundInferenceTest, idle_platform_runs_without_waiting) {
    auto busy = std::make_shared<std::atomic<bool>>(false);
    mock_all_devices_busy(busy);
    // one selection while compiling plus one per inference: the background mode runs the dynamic schedule
    EXPECT_CALL(*plugin, select_device).Times(3);
    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    const auto start = std::chrono::steady_clock::now();
    run_inferences(compiled_model, 2);
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - start).count();
    EXPECT_LT(elapsed, 1000);
}

TEST_F(AutoBackgroundInferenceTest, waits_until_an_idle_window_opens) {
    auto busy = std::make_shared<std::atomic<bool>>(true);
    mock_all_devices_busy(busy);
    ON_CALL(*plugin, get_low_power_mode()).WillByDefault(Return(false));
    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));

    std::thread window_opener([busy]() {
        std::this_thread::sleep_for(150ms);
        busy->store(false);
    });
    const auto start = std::chrono::steady_clock::now();
    run_inferences(compiled_model, 1);
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    window_opener.join();
    // the gate polls at 100ms: the inference could not complete before the window opened, and it must not hang
    EXPECT_GE(elapsed, 100);
    EXPECT_LT(elapsed, 5000);
}

TEST_F(AutoBackgroundInferenceTest, times_out_when_no_window_opens) {
    auto busy = std::make_shared<std::atomic<bool>>(true);
    mock_all_devices_busy(busy);
    ON_CALL(*plugin, get_low_power_mode()).WillByDefault(Return(false));
    config.insert(ov::intel_auto::background_inference_timeout(200u));
    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));

    std::shared_ptr<ov::IAsyncInferRequest> infer_request;
    OV_ASSERT_NO_THROW(infer_request = compiled_model->create_infer_request());
    bool timed_out = false;
    try {
        infer_request->infer();
    } catch (const ov::Exception& ex) {
        timed_out = true;
        EXPECT_THAT(std::string(ex.what()), HasSubstr("Background inference timed out"));
        EXPECT_THAT(std::string(ex.what()), HasSubstr("95.0"));
    }
    EXPECT_TRUE(timed_out);
    // the gate only rejected the request, the next inference still works once the window opens
    busy->store(false);
    OV_ASSERT_NO_THROW(infer_request->infer());
}

TEST_F(AutoBackgroundInferenceTest, low_power_mode_blocks_the_idle_window) {
    auto busy = std::make_shared<std::atomic<bool>>(false);  // utilization is idle...
    mock_all_devices_busy(busy);
    auto low_power = std::make_shared<std::atomic<bool>>(true);  // ...but the platform is in low power mode
    ON_CALL(*plugin, get_low_power_mode()).WillByDefault([low_power]() {
        return low_power->load();
    });
    config.insert(ov::intel_auto::background_inference_timeout(200u));
    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));

    std::shared_ptr<ov::IAsyncInferRequest> infer_request;
    OV_ASSERT_NO_THROW(infer_request = compiled_model->create_infer_request());
    bool timed_out = false;
    try {
        infer_request->infer();
    } catch (const ov::Exception& ex) {
        timed_out = true;
        EXPECT_THAT(std::string(ex.what()), HasSubstr("Background inference timed out"));
        EXPECT_THAT(std::string(ex.what()), HasSubstr("low power mode"));
    }
    EXPECT_TRUE(timed_out);

    low_power->store(false);
    OV_ASSERT_NO_THROW(infer_request->infer());
}

// the window closed between the idle telemetry of the gate and the fresh sample of the selection: the request
// must keep waiting for the next window within the timeout instead of running on a device above its threshold
TEST_F(AutoBackgroundInferenceTest, window_closed_before_dispatch_waits_for_the_next_one) {
    auto busy = std::make_shared<std::atomic<bool>>(false);
    mock_all_devices_busy(busy);
    ON_CALL(*plugin, get_low_power_mode()).WillByDefault(Return(false));
    auto select_calls = std::make_shared<std::atomic<size_t>>(0);
    ON_CALL(*plugin, select_device)
        .WillByDefault([this, busy, select_calls](const std::vector<DeviceInformation>& meta_devices,
                                                  const std::string& net_precision,
                                                  unsigned int priority,
                                                  const ov::auto_plugin::DeviceSelectionPolicy& selection_policy,
                                                  const std::optional<DeviceInformation>& low_power_device,
                                                  bool* all_above_threshold) {
            // the first per inference re-selection (call #1) catches the platform busy again, as if the
            // utilization crossed the thresholds right after the gate had reported the idle window
            if (select_calls->fetch_add(1) == 1) {
                busy->store(true);
            }
            return plugin->Plugin::select_device(meta_devices,
                                                 net_precision,
                                                 priority,
                                                 selection_policy,
                                                 low_power_device,
                                                 all_above_threshold);
        });
    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));
    EXPECT_EQ(1u, select_calls->load());  // the initial device of the compile is never gated

    std::thread window_opener([busy]() {
        std::this_thread::sleep_for(300ms);
        busy->store(false);
    });
    const auto start = std::chrono::steady_clock::now();
    run_inferences(compiled_model, 1);
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    window_opener.join();
    // call #1 selected while every device was above its threshold, the retry ran on the window which opened
    EXPECT_EQ(3u, select_calls->load());
    EXPECT_GE(elapsed, 100);
}

// the same race with no further window: the request times out with the standard message, counting the whole
// timeout budget from the arrival of the inference, and is never dispatched on a device over its threshold
TEST_F(AutoBackgroundInferenceTest, window_closed_before_dispatch_times_out) {
    auto busy = std::make_shared<std::atomic<bool>>(false);
    mock_all_devices_busy(busy);
    ON_CALL(*plugin, get_low_power_mode()).WillByDefault(Return(false));
    config.insert(ov::intel_auto::background_inference_timeout(500u));
    auto select_calls = std::make_shared<std::atomic<size_t>>(0);
    ON_CALL(*plugin, select_device)
        .WillByDefault([this, busy, select_calls](const std::vector<DeviceInformation>& meta_devices,
                                                  const std::string& net_precision,
                                                  unsigned int priority,
                                                  const ov::auto_plugin::DeviceSelectionPolicy& selection_policy,
                                                  const std::optional<DeviceInformation>& low_power_device,
                                                  bool* all_above_threshold) {
            if (select_calls->fetch_add(1) == 1) {
                busy->store(true);
            }
            return plugin->Plugin::select_device(meta_devices,
                                                 net_precision,
                                                 priority,
                                                 selection_policy,
                                                 low_power_device,
                                                 all_above_threshold);
        });
    std::shared_ptr<ov::ICompiledModel> compiled_model;
    OV_ASSERT_NO_THROW(compiled_model = plugin->compile_model(model, config));

    std::shared_ptr<ov::IAsyncInferRequest> infer_request;
    OV_ASSERT_NO_THROW(infer_request = compiled_model->create_infer_request());
    bool timed_out = false;
    try {
        infer_request->infer();
    } catch (const ov::Exception& ex) {
        timed_out = true;
        EXPECT_THAT(std::string(ex.what()), HasSubstr("Background inference timed out after 500 ms"));
    }
    EXPECT_TRUE(timed_out);
    // the rejected request never reached a device, the next one runs once the window opens
    EXPECT_EQ(2u, select_calls->load());
    busy->store(false);
    OV_ASSERT_NO_THROW(infer_request->infer());
}

// The gate itself, driven without a schedule: exact timing and wake semantics
class AutoBackgroundGateTest : public ::testing::Test {
public:
    void SetUp() override {
        ON_CALL(*plugin_, get_device_utilizations)
            .WillByDefault([this](const std::list<DeviceInformation>& devices) {
                std::unordered_map<std::string, float> result;
                const float value = busy_->load() ? 95.0f : 10.0f;
                for (const auto& device : devices) {
                    result[device.device_name] = value;
                }
                return result;
            });
    }

    static std::vector<DeviceInformation> candidates() {
        return {make_device("GPU.0"), make_device(ov::test::utils::DEVICE_CPU)};
    }

    std::shared_ptr<NiceMock<MockAutoPlugin>> plugin_ = std::make_shared<NiceMock<MockAutoPlugin>>();
    std::shared_ptr<std::atomic<bool>> busy_ = std::make_shared<std::atomic<bool>>(false);
    BackgroundGate::Config config_;

    void expect_window_opens(BackgroundGate& gate, const std::vector<DeviceInformation>& devices,
                             const DeviceName& pinned, std::chrono::milliseconds max_wait) {
        std::promise<std::exception_ptr> result;
        auto future = result.get_future();
        std::thread waiter([&gate, devices, pinned, &result] {
            try {
                gate.wait_for_idle(devices, pinned);
                result.set_value(nullptr);
            } catch (...) {
                result.set_value(std::current_exception());
            }
        });
        const auto status = future.wait_for(max_wait);
        if (status != std::future_status::ready) {
            gate.abort();
            waiter.join();
            FAIL() << "the gate did not open its window within " << max_wait.count() << " ms";
        }
        const auto ex = future.get();
        waiter.join();
        if (ex) {
            std::rethrow_exception(ex);
        }
    }
};

TEST_F(AutoBackgroundGateTest, runs_immediately_while_idle) {
    config_.timeout_ms = 0;
    config_.poll_interval = 20ms;
    config_.thresholds = {{"GPU.0", 80}, {"CPU", 80}};
    BackgroundGate gate(*plugin_, config_);
    expect_window_opens(gate, candidates(), "", 500ms);
}

TEST_F(AutoBackgroundGateTest, nothing_is_gated_without_thresholds) {
    busy_->store(true);
    config_.timeout_ms = 0;
    config_.poll_interval = 20ms;
    BackgroundGate gate(*plugin_, config_);  // empty thresholds
    expect_window_opens(gate, candidates(), "", 500ms);
}

TEST_F(AutoBackgroundGateTest, waits_for_the_window_and_times_out_with_state) {
    busy_->store(true);
    config_.timeout_ms = 150;
    config_.poll_interval = 20ms;
    config_.thresholds = {{"GPU.0", 80}, {"CPU", 80}};
    BackgroundGate gate(*plugin_, config_);
    bool timed_out = false;
    const auto start = std::chrono::steady_clock::now();
    try {
        gate.wait_for_idle(candidates(), "");
    } catch (const ov::Exception& ex) {
        timed_out = true;
        EXPECT_THAT(std::string(ex.what()), HasSubstr("Background inference timed out"));
        EXPECT_THAT(std::string(ex.what()), HasSubstr("GPU.0<80%"));
        EXPECT_THAT(std::string(ex.what()), HasSubstr("95.0"));
        EXPECT_THAT(std::string(ex.what()), HasSubstr("sampled "));
        EXPECT_THAT(std::string(ex.what()), HasSubstr(" ms ago"));
    }
    EXPECT_TRUE(timed_out);
    EXPECT_GE(std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - start).count(),
              140);
}

// a second wait must observe the current platform and not the sample cached by the previous wait: an idle window
// which closes between two waits (the race the background selection handles by retrying) must not be released by
// the stale idle sample, or the retries would spin and burn CPU until the poller catches up
TEST_F(AutoBackgroundGateTest, each_wait_re_observes_the_platform) {
    config_.timeout_ms = 0;
    config_.poll_interval = 10s;  // keep the background poller out of the way: only the entry sample can matter
    config_.thresholds = {{"GPU.0", 80}, {"CPU", 80}};
    BackgroundGate gate(*plugin_, config_);
    busy_->store(false);
    expect_window_opens(gate, candidates(), "", 200ms);  // the first wait caches an idle sample
    busy_->store(true);  // the platform closes again before the next wait, faster than a poll could notice
    // an already expired deadline: the fresh entry sample sees the platform busy, so the wait fails right away
    // instead of returning from the stale idle sample cached by the first wait
    EXPECT_THROW(gate.wait_for_idle(candidates(), "", std::chrono::steady_clock::now()), ov::Exception);
}

TEST_F(AutoBackgroundGateTest, low_power_mode_blocks_even_an_idle_platform) {
    busy_->store(true);
    config_.timeout_ms = 150;
    config_.poll_interval = 20ms;
    config_.thresholds = {{"GPU.0", 80}, {"CPU", 80}};
    ON_CALL(*plugin_, get_low_power_mode()).WillByDefault(Return(true));
    BackgroundGate gate(*plugin_, config_);
    EXPECT_THROW(gate.wait_for_idle(candidates(), ""), ov::Exception);
    EXPECT_NO_THROW(gate.wait_for_idle({}, ""));  // nothing gated
}

TEST_F(AutoBackgroundGateTest, pinned_device_only_waits_for_its_own_threshold) {
    busy_->store(true);
    config_.timeout_ms = 150;
    config_.poll_interval = 20ms;
    config_.thresholds = {{"GPU.0", 80}};  // CPU carries no threshold
    BackgroundGate gate(*plugin_, config_);
    // pinned to CPU: no threshold gates it, the window is open right away
    expect_window_opens(gate, candidates(), ov::test::utils::DEVICE_CPU, 200ms);
    // pinned to the busy GPU.0: times out
    EXPECT_THROW(gate.wait_for_idle(candidates(), "GPU.0"), ov::Exception);
    busy_->store(false);
    expect_window_opens(gate, candidates(), "GPU.0", 500ms);
}

TEST_F(AutoBackgroundGateTest, event_notification_opens_the_window_before_the_next_poll) {
    busy_->store(true);
    config_.timeout_ms = 0;
    config_.poll_interval = 10s;  // a poll can only arrive far in the future
    config_.thresholds = {{"GPU.0", 80}, {"CPU", 80}};
    BackgroundGate gate(*plugin_, config_);
    // prime the cold sample before flipping the state, so only a notification can wake the waiter fast below
    busy_->store(false);
    // the platform event arrives before the waiter even starts: the fresh wait evaluates the idle latest sample
    gate.notify_platform_changed();
    expect_window_opens(gate, candidates(), "", 200ms);
}

// a notification which arrives while a wait is blocked makes the poller sample at once, instead of at its next tick
TEST_F(AutoBackgroundGateTest, event_notification_during_a_wait_requests_an_immediate_sample) {
    busy_->store(true);
    config_.timeout_ms = 0;
    config_.poll_interval = 10s;  // a poll can only arrive far in the future
    config_.thresholds = {{"GPU.0", 80}, {"CPU", 80}};
    BackgroundGate gate(*plugin_, config_);
    std::promise<std::exception_ptr> result;
    auto future = result.get_future();
    std::thread waiter([&gate, &result] {
        try {
            gate.wait_for_idle(candidates(), "");
            result.set_value(nullptr);
        } catch (...) {
            result.set_value(std::current_exception());
        }
    });
    std::this_thread::sleep_for(100ms);
    ASSERT_EQ(std::future_status::timeout, future.wait_for(0ms));  // blocked on the busy platform
    busy_->store(false);
    gate.notify_platform_changed();
    const auto status = future.wait_for(1s);
    if (status != std::future_status::ready) {
        gate.abort();
    }
    waiter.join();
    ASSERT_EQ(std::future_status::ready, status);
    EXPECT_FALSE(future.get());
}

// the poller only works for a waiter: once the wait is over the telemetry is not queried anymore
TEST_F(AutoBackgroundGateTest, poller_stops_sampling_when_nobody_waits) {
    auto queries = std::make_shared<std::atomic<int>>(0);
    ON_CALL(*plugin_, get_device_utilizations)
        .WillByDefault([queries](const std::list<DeviceInformation>& devices) {
            ++*queries;
            std::unordered_map<std::string, float> result;
            for (const auto& device : devices) {
                result[device.device_name] = 10.0f;
            }
            return result;
        });
    config_.timeout_ms = 0;
    config_.poll_interval = 10ms;
    config_.thresholds = {{"GPU.0", 80}, {"CPU", 80}};
    BackgroundGate gate(*plugin_, config_);
    std::this_thread::sleep_for(100ms);
    EXPECT_EQ(0, queries->load());  // no wait yet
    expect_window_opens(gate, candidates(), "", 500ms);
    std::this_thread::sleep_for(50ms);  // lets the poller settle after the wait
    const int after_wait = queries->load();
    EXPECT_GE(after_wait, 1);
    std::this_thread::sleep_for(200ms);  // twenty poll intervals
    EXPECT_EQ(after_wait, queries->load());
}

TEST_F(AutoBackgroundGateTest, abort_fails_an_inflight_wait) {
    busy_->store(true);
    config_.timeout_ms = 0;  // would wait forever
    config_.poll_interval = 20ms;
    config_.thresholds = {{"GPU.0", 80}, {"CPU", 80}};
    BackgroundGate gate(*plugin_, config_);
    std::promise<std::exception_ptr> result;
    auto future = result.get_future();
    std::thread waiter([&gate, &result] {
        try {
            gate.wait_for_idle(candidates(), "");
            result.set_value(nullptr);
        } catch (...) {
            result.set_value(std::current_exception());
        }
    });
    std::this_thread::sleep_for(100ms);
    ASSERT_EQ(std::future_status::timeout, future.wait_for(0ms));  // still blocked
    gate.abort();
    ASSERT_EQ(std::future_status::ready, future.wait_for(1s));
    const auto ex = future.get();
    waiter.join();
    ASSERT_TRUE(ex != nullptr);
    bool failed_as_cancelled = false;
    try {
        std::rethrow_exception(ex);
    } catch (const ov::Exception& e) {
        failed_as_cancelled = true;
        EXPECT_THAT(std::string(e.what()), HasSubstr("cancelled"));
    }
    EXPECT_TRUE(failed_as_cancelled);
    // every later wait fails the same way, the schedule is on its way out
    EXPECT_THROW(gate.wait_for_idle(candidates(), ""), ov::Exception);
}

}  // namespace
}  // namespace ov::test
