// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include "adaptive/device_estimates.hpp"
#include "adaptive/exploration_policy.hpp"
#include "adaptive/headroom.hpp"
#include "adaptive/instance_stats.hpp"
#include "adaptive/period_estimator.hpp"
#include "adaptive/refresh_policy.hpp"
#include "adaptive/signal_hub.hpp"
#include "adaptive/switch_policy.hpp"

using namespace ov::auto_plugin;
using std::chrono::microseconds;
using std::chrono::milliseconds;
using std::chrono::seconds;

namespace {
// a base far from the epoch, which the policies use as "never"
const Time base = Time{} + std::chrono::hours(1);

Time at(milliseconds offset) {
    return base + std::chrono::duration_cast<Time::duration>(offset);
}

InstanceStatsSnapshot stats_of(const char* device,
                               microseconds baseline,
                               microseconds recent_mean,
                               size_t samples = 64) {
    InstanceStatsSnapshot snapshot;
    InstanceLatency latency;
    latency.baseline = baseline;
    latency.recent = recent_mean;
    latency.recent_mean = recent_mean;
    latency.floor = baseline;
    latency.samples = samples;
    snapshot.instances.emplace(ModelInstanceKey(device), latency);
    snapshot.active = ModelInstanceKey(device);
    return snapshot;
}
}  // namespace

TEST(PeriodEstimatorTest, measuresARegularRefreshWithJitter) {
    PeriodEstimator estimator;
    EXPECT_FALSE(estimator.period().has_value());
    const int jitter[] = {3, -4, 6, -2, 5, -6, 1, 4};
    for (int i = 0; i < 8; i++) {
        estimator.on_change(at(milliseconds(127 * i + jitter[i])), true);
    }
    ASSERT_TRUE(estimator.period().has_value());
    EXPECT_NEAR(static_cast<double>(estimator.period()->count()), 127.0, 6.0);
}

TEST(PeriodEstimatorTest, needsSeveralGapsBeforeItReportsAPeriod) {
    PeriodEstimator estimator;
    for (int i = 0; i < 3; i++) {
        estimator.on_change(at(milliseconds(100 * i)), true);
    }
    EXPECT_FALSE(estimator.period().has_value());
    estimator.on_change(at(milliseconds(300)), true);
    EXPECT_TRUE(estimator.period().has_value());
}

TEST(PeriodEstimatorTest, impreciseDetectionsAreNotUsed) {
    PeriodEstimator estimator;
    for (int i = 0; i < 10; i++) {
        estimator.on_change(at(milliseconds(100 * i)), false);
    }
    EXPECT_FALSE(estimator.period().has_value());
}

TEST(PeriodEstimatorTest, irregularGapsGiveNoPeriod) {
    PeriodEstimator estimator;
    const int gaps[] = {40, 400, 90, 700, 60, 500, 150};
    int t = 0;
    estimator.on_change(at(milliseconds(t)), true);
    for (const int gap : gaps) {
        t += gap;
        estimator.on_change(at(milliseconds(t)), true);
    }
    EXPECT_FALSE(estimator.reliable());
}

TEST(PeriodEstimatorTest, aSkippedRefreshIsDividedDown) {
    PeriodEstimator estimator;
    for (int i = 0; i < 6; i++) {
        estimator.on_change(at(milliseconds(100 * i)), true);
    }
    // three refreshes passed between the last two detections
    estimator.on_change(at(milliseconds(800)), true, 4);
    ASSERT_TRUE(estimator.period().has_value());
    EXPECT_NEAR(static_cast<double>(estimator.period()->count()), 100.0, 3.0);
}

TEST(PeriodEstimatorTest, lostHeartbeatHasNoPeriodUntilItIsSeenAgain) {
    PeriodEstimator estimator;
    for (int i = 0; i < 6; i++) {
        estimator.on_change(at(milliseconds(100 * i)), true);
    }
    estimator.on_lost();
    EXPECT_FALSE(estimator.period().has_value());
    EXPECT_TRUE(estimator.lost());
    estimator.on_change(at(milliseconds(5000)), true);
    EXPECT_FALSE(estimator.lost());
    EXPECT_TRUE(estimator.period().has_value());
}

TEST(PeriodEstimatorTest, aWrongPeriodIsMeasuredAgain) {
    PeriodEstimator estimator;
    for (int i = 0; i < 6; i++) {
        estimator.on_change(at(milliseconds(100 * i)), true);
    }
    // the backend now refreshes every 300 ms
    for (int i = 0; i < 20; i++) {
        estimator.on_change(at(milliseconds(5000 + 300 * i)), true);
    }
    ASSERT_TRUE(estimator.period().has_value());
    EXPECT_NEAR(static_cast<double>(estimator.period()->count()), 300.0, 10.0);
}

TEST(PeriodEstimatorTest, aLongGapIsNotDividedWhenNoRefreshWasSkippedOnPurpose) {
    PeriodEstimator estimator;
    for (int i = 0; i < 6; i++) {
        estimator.on_change(at(milliseconds(100 * i)), true);
    }
    estimator.on_change(at(milliseconds(800)), true, 1);
    EXPECT_NEAR(static_cast<double>(estimator.period()->count()), 100.0, 3.0);
    // the gap was rejected: it is not three refreshes
    EXPECT_FALSE(estimator.lost());
}

TEST(RefreshPolicyTest, aCheapQueryKeepsTheDataFreshEveryPeriod) {
    TelemetryRefreshPolicy policy;
    RefreshState state;
    RefreshInput input;
    input.heartbeat = Heartbeat::Locked;
    input.period = milliseconds(127);
    input.last_change = at(milliseconds(1000));
    input.query_cost = microseconds(1000);
    input.stats = stats_of("NPU", milliseconds(200), milliseconds(200));
    const auto decision = policy.decide(input, state, at(milliseconds(1010)));
    EXPECT_EQ(decision.mode, RefreshDecision::Mode::Fresh);
    EXPECT_EQ(decision.backoff, 1u);
    // one period after the last refresh, a fifth of a period early
    EXPECT_EQ(decision.next_query, at(milliseconds(1000 + 127)) - std::chrono::microseconds(25400));
    EXPECT_EQ(decision.interval, milliseconds(127));
}

TEST(RefreshPolicyTest, aQueryAsDearAsAnInferenceIsBackedOffWhileQuiet) {
    TelemetryRefreshPolicy policy;
    RefreshState state;
    RefreshInput input;
    input.heartbeat = Heartbeat::Locked;
    input.period = milliseconds(100);
    input.last_change = at(milliseconds(1000));
    input.query_cost = microseconds(2600);
    input.stats = stats_of("NPU", microseconds(1450), microseconds(1450));
    std::vector<unsigned> backoffs;
    for (int i = 0; i < 12; i++) {
        backoffs.push_back(policy.decide(input, state, at(milliseconds(1010))).backoff);
    }
    EXPECT_EQ(backoffs.front(), 1u);
    EXPECT_EQ(backoffs.back(), 4u);
    EXPECT_TRUE(std::is_sorted(backoffs.begin(), backoffs.end()));
    const auto last = policy.decide(input, state, at(milliseconds(1010)));
    EXPECT_EQ(last.mode, RefreshDecision::Mode::Economy);
    EXPECT_EQ(last.interval, milliseconds(400));
}

TEST(RefreshPolicyTest, aSlowCurrentDeviceBringsTheQueriesBack) {
    TelemetryRefreshPolicy policy;
    RefreshState state;
    RefreshInput input;
    input.heartbeat = Heartbeat::Locked;
    input.period = milliseconds(100);
    input.last_change = at(milliseconds(1000));
    input.query_cost = microseconds(2600);
    input.stats = stats_of("NPU", microseconds(1450), microseconds(1450));
    for (int i = 0; i < 12; i++) {
        policy.decide(input, state, at(milliseconds(1010)));
    }
    ASSERT_EQ(state.backoff, 4u);
    input.stats = stats_of("NPU", microseconds(1450), microseconds(3000));
    EXPECT_EQ(policy.decide(input, state, at(milliseconds(1010))).backoff, 1u);
}

TEST(RefreshPolicyTest, aSwitchAndAUtilizationNearItsThresholdBringTheQueriesBack) {
    TelemetryRefreshPolicy policy;
    RefreshState state;
    RefreshInput input;
    input.heartbeat = Heartbeat::Locked;
    input.period = milliseconds(100);
    input.last_change = at(milliseconds(1000));
    input.query_cost = microseconds(2600);
    input.stats = stats_of("NPU", microseconds(1450), microseconds(1450));
    for (int i = 0; i < 12; i++) {
        policy.decide(input, state, at(milliseconds(1010)));
    }
    ASSERT_EQ(state.backoff, 4u);
    input.headroom = 5.f;
    EXPECT_EQ(policy.decide(input, state, at(milliseconds(1010))).backoff, 1u);
    input.headroom = 60.f;
    for (int i = 0; i < 12; i++) {
        policy.decide(input, state, at(milliseconds(1010)));
    }
    ASSERT_EQ(state.backoff, 4u);
    input.stats = stats_of("GPU.0", microseconds(1450), microseconds(1450));
    EXPECT_EQ(policy.decide(input, state, at(milliseconds(1010))).backoff, 1u);
}

TEST(RefreshPolicyTest, withoutAHeartbeatTheDefaultPeriodAndASmallerBackoffApply) {
    TelemetryRefreshPolicy policy;
    RefreshState state;
    RefreshInput input;
    input.heartbeat = Heartbeat::Lost;
    input.query_cost = microseconds(2600);
    input.stats = stats_of("NPU", microseconds(1450), microseconds(1450));
    RefreshDecision decision;
    for (int i = 0; i < 12; i++) {
        decision = policy.decide(input, state, at(milliseconds(1000)));
    }
    EXPECT_EQ(decision.backoff, 2u);
    EXPECT_EQ(decision.interval, milliseconds(2000));
    EXPECT_EQ(decision.next_query, at(milliseconds(3000)));
}

TEST(RefreshPolicyTest, whileProbingTheQueriesAreClose) {
    TelemetryRefreshPolicy policy;
    RefreshState state;
    RefreshInput input;
    input.heartbeat = Heartbeat::Probing;
    const auto decision = policy.decide(input, state, at(milliseconds(1000)));
    EXPECT_EQ(decision.next_query, at(milliseconds(1010)));
}

TEST(RefreshPolicyTest, withoutInferenceStatsTheDataIsKeptFresh) {
    TelemetryRefreshPolicy policy;
    RefreshState state;
    RefreshInput input;
    input.heartbeat = Heartbeat::Locked;
    input.period = milliseconds(100);
    input.last_change = at(milliseconds(1000));
    input.query_cost = microseconds(5000);
    EXPECT_EQ(policy.decide(input, state, at(milliseconds(1010))).mode, RefreshDecision::Mode::Fresh);
}

namespace {
SwitchInput switch_input(const char* current, const char* proposed) {
    SwitchInput input;
    input.current = current;
    input.proposed = proposed;
    return input;
}

SwitchCandidate other(const char* name, std::optional<microseconds> estimate = {}, size_t faster_streak = 0) {
    SwitchCandidate candidate;
    candidate.name = name;
    candidate.estimate = estimate;
    candidate.faster_streak = faster_streak;
    return candidate;
}
}  // namespace

TEST(SwitchPolicyTest, staysOnTheSameDevice) {
    SwitchPolicy policy;
    auto input = switch_input("NPU.4000", "NPU.4000");
    input.others = {other("GPU.0")};
    EXPECT_EQ(policy.decide(input).reason, SwitchReason::Unchanged);
}

TEST(SwitchPolicyTest, aProposalAloneDoesNotMoveTheHomeDevice) {
    SwitchPolicy policy;
    auto input = switch_input("NPU.4000", "GPU.0");
    input.others = {other("GPU.0")};
    const auto decision = policy.decide(input);
    EXPECT_TRUE(decision.stay);
    EXPECT_EQ(decision.reason, SwitchReason::NoFasterDevice);
}

TEST(SwitchPolicyTest, aConstraintLeavesAtOnceForTheFastestAllowedDevice) {
    SwitchPolicy policy;
    auto input = switch_input("NPU.4000", "GPU.0");
    input.current_over_threshold = true;
    input.others = {other("GPU.0", microseconds(3000)), other("GPU.1", microseconds(2000)), other("CPU")};
    auto decision = policy.decide(input);
    EXPECT_FALSE(decision.stay);
    EXPECT_TRUE(decision.constrained());
    EXPECT_EQ(decision.target, "GPU.1");
    EXPECT_EQ(decision.reason, SwitchReason::OverThreshold);
    // without estimates the proposal is taken
    input.others = {other("CPU"), other("GPU.0")};
    EXPECT_EQ(policy.decide(input).target, "GPU.0");
    input.current_over_threshold = false;
    input.current_available = false;
    decision = policy.decide(input);
    EXPECT_EQ(decision.target, "GPU.0");
    EXPECT_EQ(decision.reason, SwitchReason::Unavailable);
}

TEST(SwitchPolicyTest, overItsThresholdTheHomeDeviceStaysWhenNoOtherMayBeTried) {
    SwitchPolicy policy;
    auto input = switch_input("NPU.4000", "GPU.0");
    input.current_over_threshold = true;
    // over its threshold too, and nothing is known about it
    input.others = {other("GPU.0")};
    input.others[0].allowed = false;
    auto decision = policy.decide(input);
    EXPECT_TRUE(decision.stay);
    EXPECT_EQ(decision.reason, SwitchReason::NothingElseAllowed);
    // a device that was just left is not tried again
    input.others[0].allowed = true;
    input.others[0].cooling_down = true;
    EXPECT_TRUE(policy.decide(input).stay);
    // but an unavailable home device is left anyway
    input.current_over_threshold = false;
    input.current_available = false;
    EXPECT_EQ(policy.decide(input).target, "GPU.0");
}

TEST(SwitchPolicyTest, overItsThresholdTheHomeDeviceDoesNotGoToADeviceMeasuredSlowerBefore) {
    SwitchPolicy policy;
    auto input = switch_input("GPU.0", "CPU");
    input.current_over_threshold = true;
    input.current_estimate = microseconds(5000);
    // the estimate of the CPU was invalidated after it was measured at 30 ms
    input.others = {other("CPU")};
    input.others[0].stale_estimate = microseconds(30000);
    auto decision = policy.decide(input);
    EXPECT_TRUE(decision.stay);
    EXPECT_EQ(decision.reason, SwitchReason::NothingElseAllowed);
    // a device that was not much slower is still tried
    input.others[0].stale_estimate = microseconds(5500);
    EXPECT_EQ(policy.decide(input).target, "CPU");
    // an unavailable home device is left anyway
    input.others[0].stale_estimate = microseconds(30000);
    input.current_over_threshold = false;
    input.current_available = false;
    EXPECT_EQ(policy.decide(input).target, "CPU");
}

TEST(SwitchPolicyTest, overItsThresholdTheHomeDeviceIsLeftOnlyForADeviceKnownToBeFaster) {
    SwitchPolicy policy;
    auto input = switch_input("GPU.0", "NPU.4000");
    input.current_over_threshold = true;
    input.current_estimate = microseconds(5000);
    input.others = {other("NPU.4000", microseconds(8000))};
    // the idle device is slower: staying is better than following the threshold
    auto decision = policy.decide(input);
    EXPECT_TRUE(decision.stay);
    EXPECT_EQ(decision.reason, SwitchReason::OverThresholdStillFaster);
    // as fast is not faster
    input.others[0].estimate = microseconds(5000);
    EXPECT_TRUE(policy.decide(input).stay);
    input.others[0].estimate = microseconds(4900);
    decision = policy.decide(input);
    EXPECT_FALSE(decision.stay);
    EXPECT_TRUE(decision.constrained());
    EXPECT_EQ(decision.target, "NPU.4000");
    EXPECT_EQ(decision.reason, SwitchReason::OverThreshold);
    // the device left is measured against the others, so it is taken back once it is clearly faster
    auto back = switch_input("NPU.4000", "NPU.4000");
    back.current_estimate = microseconds(8000);
    back.others = {other("GPU.0", microseconds(5000), 2)};
    back.others[0].allowed = false;
    decision = policy.decide(back);
    EXPECT_EQ(decision.target, "GPU.0");
    EXPECT_EQ(decision.reason, SwitchReason::Faster);
    // an unavailable device is never a target, whatever its estimate
    back.others[0].available = false;
    EXPECT_TRUE(policy.decide(back).stay);
}

TEST(SwitchPolicyTest, aDeviceOverItsThresholdIsNotPreferredWithoutBeingFaster) {
    SwitchPolicy policy;
    auto input = switch_input("GPU.0", "GPU.0");
    input.current_estimate = microseconds(1000);
    input.others = {other("NPU.4000", microseconds(1100))};
    input.current_rank = 1;
    input.others[0].allowed = false;
    EXPECT_TRUE(policy.decide(input).stay);
}

TEST(SwitchPolicyTest, aFasterDeviceIsTakenOnlyOnceConfirmed) {
    SwitchPolicy policy;
    auto input = switch_input("GPU.0", "GPU.0");
    input.current_estimate = microseconds(35000);
    input.others = {other("NPU.4000", microseconds(23000), 1)};
    EXPECT_TRUE(policy.decide(input).stay);
    input.others[0].faster_streak = 2;
    auto decision = policy.decide(input);
    EXPECT_FALSE(decision.stay);
    EXPECT_FALSE(decision.constrained());
    EXPECT_EQ(decision.target, "NPU.4000");
    EXPECT_EQ(decision.reason, SwitchReason::Faster);
    // less than the margin faster is not enough
    input.others[0].estimate = microseconds(30000);
    EXPECT_TRUE(policy.decide(input).stay);
    // a cooling down device is not taken
    input.others[0].estimate = microseconds(23000);
    input.others[0].cooling_down = true;
    EXPECT_TRUE(policy.decide(input).stay);
}

TEST(SwitchPolicyTest, aPreferredDeviceAboutAsFastIsTakenBack) {
    SwitchPolicy policy;
    auto input = switch_input("GPU.0", "NPU.4000");
    input.current_estimate = microseconds(1000);
    input.others = {other("NPU.4000", microseconds(1200))};
    input.current_rank = 1;
    auto decision = policy.decide(input);
    EXPECT_EQ(decision.target, "NPU.4000");
    EXPECT_EQ(decision.reason, SwitchReason::PreferredAsFast);
    // clearly slower: the home device keeps serving
    input.others[0].estimate = microseconds(1250);
    EXPECT_TRUE(policy.decide(input).stay);
    // a device after the home device in the priority order is not preferred
    input.others[0].estimate = microseconds(1100);
    input.current_rank = 0;
    EXPECT_TRUE(policy.decide(input).stay);
}

TEST(SwitchPolicyTest, aCurrentEstimateThatIsNotSettledIsNoGroundToCallAListedDeviceAboutAsFast) {
    SwitchPolicy policy;
    auto input = switch_input("GPU.0", "NPU.4000");
    input.current_rank = 1;
    input.current_estimate = microseconds(15000);
    input.others = {other("NPU.4000", microseconds(16000))};
    input.current_settled = false;
    EXPECT_TRUE(policy.decide(input).stay);
    input.current_settled = true;
    EXPECT_EQ(policy.decide(input).reason, SwitchReason::PreferredAsFast);
}

TEST(SwitchPolicyTest, noDeviceIsChosenBeforeTheModelIsReadyOnItUnlessTheHomeDeviceCannotServe) {
    SwitchPolicy policy;
    auto input = switch_input("GPU.0", "NPU.4000");
    input.current_over_threshold = true;
    input.current_estimate = microseconds(5000);
    input.others = {other("NPU.4000", microseconds(2000), 2)};
    input.others[0].ready = false;
    // over its threshold and a faster device is known, but it is still being compiled: no request waits for it
    auto decision = policy.decide(input);
    EXPECT_TRUE(decision.stay);
    EXPECT_EQ(decision.reason, SwitchReason::NothingElseAllowed);
    input.current_over_threshold = false;
    EXPECT_TRUE(policy.decide(input).stay);
    // once it is ready, it is taken
    input.others[0].ready = true;
    EXPECT_EQ(policy.decide(input).target, "NPU.4000");
    // a home device that cannot serve is left for any device, ready or not
    input.others[0].ready = false;
    input.current_available = false;
    EXPECT_EQ(policy.decide(input).target, "NPU.4000");
}

TEST(SwitchPolicyTest, theLowPowerDeviceInLowPowerModeIsFollowed) {
    SwitchPolicy policy;
    auto input = switch_input("GPU.0", "NPU.4000");
    input.proposed_forced = true;
    const auto decision = policy.decide(input);
    EXPECT_EQ(decision.target, "NPU.4000");
    EXPECT_EQ(decision.reason, SwitchReason::LowPower);
}

TEST(SwitchPolicyTest, aFirstSelectionIsNotHeld) {
    SwitchPolicy policy;
    SwitchInput input;
    input.proposed = "NPU.4000";
    const auto decision = policy.decide(input);
    EXPECT_FALSE(decision.stay);
    EXPECT_EQ(decision.target, "NPU.4000");
}

TEST(CandidateConstraintsTest, theOwnReadingOfTheHomeDeviceIsLeftOutUnlessItIsSlow) {
    const std::unordered_map<std::string, unsigned> thresholds{{"GPU", 80}, {"NPU", 80}};
    const Utilizations readings{{"GPU.0", 95.f}, {"NPU.4000", 90.f}};
    auto constraints = evaluate_constraints({"NPU.4000", "GPU.0", "CPU"},
                                            {"NPU.4000", "GPU.0"},
                                            readings,
                                            thresholds,
                                            "NPU.4000",
                                            false);
    EXPECT_TRUE(constraints.find("NPU.4000")->allowed());
    EXPECT_TRUE(constraints.find("NPU.4000")->own_reading_dropped);
    EXPECT_EQ(constraints.readings.count("NPU.4000"), 0u);
    EXPECT_FALSE(constraints.find("GPU.0")->allowed());
    EXPECT_FALSE(constraints.find("CPU")->allowed());
    EXPECT_EQ(constraints.describe(), "NPU.4000 own load/80, GPU.0 95.0/80 over, CPU unavailable");
    constraints =
        evaluate_constraints({"NPU.4000", "GPU.0"}, {"NPU.4000", "GPU.0"}, readings, thresholds, "NPU.4000", true);
    EXPECT_FALSE(constraints.find("NPU.4000")->allowed());
    EXPECT_EQ(constraints.readings.count("NPU.4000"), 1u);
}

TEST(SlowConfirmationTest, aSlowHomeDeviceIsConfirmedOnlyAfterItHeld) {
    SlowConfirmation confirmation(milliseconds(250));
    EXPECT_FALSE(confirmation.update(true, at(milliseconds(0))));
    EXPECT_FALSE(confirmation.update(true, at(milliseconds(200))));
    EXPECT_TRUE(confirmation.update(true, at(milliseconds(260))));
    EXPECT_FALSE(confirmation.update(false, at(milliseconds(300))));
    EXPECT_FALSE(confirmation.update(true, at(milliseconds(400))));
}

TEST(DeviceEstimatesTest, theFirstSampleOfAStayIsColdAndThePreviousStayFillsIn) {
    DeviceEstimates estimates(5, 3);
    const auto validity = milliseconds(5000);
    estimates.record("GPU.0", microseconds(8000), at(milliseconds(0)), std::nullopt);
    for (int i = 1; i <= 3; i++) {
        estimates.record("GPU.0", microseconds(1000 + i), at(milliseconds(i)), std::nullopt);
    }
    auto estimate = estimates.fresh("GPU.0", at(milliseconds(10)), validity);
    ASSERT_TRUE(estimate.has_value());
    EXPECT_EQ(estimate->latency, microseconds(1002));
    EXPECT_EQ(estimates.run_length("GPU.0"), 3u);
    // a probe on another device
    estimates.record("NPU.4000", microseconds(9000), at(milliseconds(20)), 10.f);
    for (int i = 0; i < 3; i++) {
        estimates.record("NPU.4000", microseconds(1500), at(milliseconds(21 + i)), 10.f);
    }
    EXPECT_EQ(estimates.fresh("NPU.4000", at(milliseconds(30)), validity)->latency, microseconds(1500));
    EXPECT_EQ(estimates.latest("NPU.4000")->utilization, 10.f);
    EXPECT_EQ(estimates.run_length("GPU.0"), 0u);
    // back on GPU.0: its first sample is cold, the result of its previous stay is used meanwhile
    estimates.record("GPU.0", microseconds(9000), at(milliseconds(40)), std::nullopt);
    EXPECT_EQ(estimates.fresh("GPU.0", at(milliseconds(40)), validity)->latency, microseconds(1002));
    EXPECT_EQ(estimates.fresh("NPU.4000", at(milliseconds(40)), validity)->latency, microseconds(1500));
    // too old, then invalidated
    EXPECT_FALSE(estimates.fresh("NPU.4000", at(milliseconds(6000)), validity).has_value());
    estimates.invalidate("NPU.4000");
    EXPECT_FALSE(estimates.latest("NPU.4000").has_value());
    EXPECT_EQ(estimates.describe({"NPU.4000", "CPU"}, at(milliseconds(50))), "NPU.4000 invalidated, CPU -");
}

namespace {
void stay(DeviceEstimates& estimates, const char* device, long long latency, size_t count, milliseconds from) {
    estimates.record(device, microseconds(latency * 2), at(from), std::nullopt);
    for (size_t i = 0; i < count; i++) {
        estimates.record(device, microseconds(latency), at(from + milliseconds(i + 1)), std::nullopt);
    }
}
}  // namespace

TEST(DeviceEstimatesTest, staysThatAgreeAreMergedAndAChangeReplacesThem) {
    DeviceEstimates estimates(5, 3);
    stay(estimates, "NPU.4000", 1000, 3, milliseconds(0));
    stay(estimates, "GPU.0", 5000, 3, milliseconds(10));
    stay(estimates, "NPU.4000", 1100, 3, milliseconds(20));
    stay(estimates, "GPU.0", 5000, 3, milliseconds(30));
    // 1000 and 1100 agree: weighted by their samples
    auto estimate = estimates.latest("NPU.4000");
    EXPECT_EQ(estimate->latency, microseconds(1050));
    EXPECT_EQ(estimate->samples, 6u);
    // the load changed, the new stay replaces the estimate
    stay(estimates, "NPU.4000", 3000, 3, milliseconds(40));
    stay(estimates, "GPU.0", 5000, 3, milliseconds(50));
    estimate = estimates.latest("NPU.4000");
    EXPECT_EQ(estimate->latency, microseconds(3000));
    EXPECT_EQ(estimate->samples, 3u);
}

TEST(DeviceEstimatesTest, aDeviceThatStillSpeedsUpHasNotSettled) {
    DeviceEstimates estimates(5, 3);
    estimates.record("NPU.4000", microseconds(9000), at(milliseconds(0)), std::nullopt);
    for (const auto latency : {3000, 2900, 2800}) {
        estimates.record("NPU.4000", microseconds(latency), at(milliseconds(1)), std::nullopt);
    }
    // within 10%, but dropping by more than 5%
    EXPECT_FALSE(estimates.settled("NPU.4000"));
    estimates.record("NPU.4000", microseconds(2850), at(milliseconds(2)), std::nullopt);
    estimates.record("NPU.4000", microseconds(2820), at(milliseconds(3)), std::nullopt);
    EXPECT_TRUE(estimates.settled("NPU.4000"));
    estimates.record("NPU.4000", microseconds(3500), at(milliseconds(4)), std::nullopt);
    EXPECT_FALSE(estimates.settled("NPU.4000"));
    // only the device the requests are on is settling
    estimates.record("GPU.0", microseconds(1000), at(milliseconds(5)), std::nullopt);
    EXPECT_FALSE(estimates.settled("NPU.4000"));
}

namespace {
ExplorationInput exploration_input(milliseconds now, size_t home_run, size_t inferences) {
    ExplorationInput input;
    input.now = at(now);
    input.home_run = home_run;
    input.inferences = inferences;
    return input;
}
}  // namespace

TEST(ExplorationPolicyTest, anUnknownDeviceIsProbedOnceTheHomeDeviceIsStable) {
    ExplorationPolicy policy;
    auto input = exploration_input(milliseconds(0), 15, 20);
    input.candidates = {{"NPU.4000", true, {}}};
    EXPECT_FALSE(policy.next(input).has_value());
    input.home_run = 16;
    const auto choice = policy.next(input);
    ASSERT_TRUE(choice.has_value());
    EXPECT_EQ(choice->device, "NPU.4000");
    EXPECT_STREQ(choice->reason, "no estimate");
}

TEST(ExplorationPolicyTest, probesStayWithinTheirBudgetOfTime) {
    ExplorationPolicy policy;
    auto input = exploration_input(milliseconds(0), 16, 20);
    input.candidates = {{"NPU.4000", true, {}}};
    ASSERT_TRUE(policy.next(input).has_value());
    // a probe of 100 ms needs 5 s
    policy.on_probe_done(false, at(milliseconds(100)), microseconds(100000));
    input.now = at(milliseconds(4999));
    EXPECT_FALSE(policy.next(input).has_value());
    input.now = at(milliseconds(5000));
    EXPECT_TRUE(policy.next(input).has_value());
}

TEST(ExplorationPolicyTest, aRoundProbesEveryDeviceOnceInOrderAndWaitsForTheOnesBeingCompiled) {
    ExplorationPolicy policy;
    auto input = exploration_input(milliseconds(0), 16, 100000);
    input.candidates = {{"CPU", false, at(milliseconds(0))}};
    EXPECT_FALSE(policy.next(input).has_value());
    policy.on_probe_done(false, at(milliseconds(0)), microseconds(1000000));
    // over the budget, but the first round of an evaluation is not held back
    policy.start_round(at(milliseconds(100)), "home device over its threshold", true);
    EXPECT_TRUE(policy.in_round());
    input.now = at(milliseconds(100));
    input.candidates = {{"NPU.4000", true, {}}, {"CPU", true, {}}, {"GPU.2", false, at(milliseconds(0))}};
    input.waiting = 1;
    auto choice = policy.next(input);
    ASSERT_TRUE(choice.has_value());
    EXPECT_EQ(choice->device, "NPU.4000");
    EXPECT_STREQ(choice->reason, "home device over its threshold");
    choice = policy.next(input);
    ASSERT_TRUE(choice.has_value());
    EXPECT_EQ(choice->device, "CPU");
    // a device that has an estimate keeps to the budget, the one being compiled is still to come
    EXPECT_FALSE(policy.next(input).has_value());
    EXPECT_TRUE(policy.in_round());
    input.waiting = 0;
    input.candidates.push_back({"GPU.1", true, {}});
    choice = policy.next(input);
    ASSERT_TRUE(choice.has_value());
    EXPECT_EQ(choice->device, "GPU.1");
    EXPECT_FALSE(policy.next(input).has_value());
    EXPECT_FALSE(policy.in_round());
    // a round that is not the first of the evaluation keeps to the budget
    policy.start_round(at(milliseconds(200)), "home device over its threshold", false);
    input.now = at(milliseconds(200));
    EXPECT_FALSE(policy.next(input).has_value());
}

TEST(ExplorationPolicyTest, theIntervalDoublesWhileNothingChanges) {
    ExplorationPolicy policy;
    auto input = exploration_input(milliseconds(0), 16, 100000);
    input.candidates = {{"NPU.4000", false, at(milliseconds(0))}};
    // the first known estimate is looked at again after one interval
    EXPECT_FALSE(policy.next(input).has_value());
    input.now = at(milliseconds(2000));
    ASSERT_TRUE(policy.next(input).has_value());
    policy.on_probe_done(false, at(milliseconds(2000)));
    EXPECT_EQ(policy.interval(), milliseconds(4000));
    input.now = at(milliseconds(5000));
    EXPECT_FALSE(policy.next(input).has_value());
    input.now = at(milliseconds(6000));
    ASSERT_TRUE(policy.next(input).has_value());
    policy.on_probe_done(true, at(milliseconds(6000)));
    EXPECT_EQ(policy.interval(), milliseconds(2000));
    for (int i = 0; i < 10; i++) {
        policy.on_probe_done(false, at(milliseconds(6000)));
    }
    EXPECT_EQ(policy.interval(), milliseconds(30000));
}

TEST(ExplorationPolicyTest, anEventBringsTheProbeForward) {
    ExplorationPolicy policy;
    auto input = exploration_input(milliseconds(0), 16, 100000);
    input.candidates = {{"GPU.0", false, at(milliseconds(0))}, {"NPU.4000", false, at(milliseconds(-100))}};
    EXPECT_FALSE(policy.next(input).has_value());
    policy.request(at(milliseconds(100)), "home device slower");
    input.now = at(milliseconds(100));
    const auto choice = policy.next(input);
    ASSERT_TRUE(choice.has_value());
    // the oldest estimate first
    EXPECT_EQ(choice->device, "NPU.4000");
    EXPECT_STREQ(choice->reason, "home device slower");
}

TEST(HeadroomTest, usesTheExactNameBeforeTheBaseName) {
    const std::unordered_map<std::string, unsigned> thresholds{{"GPU", 80}, {"GPU.1", 50}, {"NPU", 90}};
    EXPECT_EQ(find_utilization_threshold(thresholds, "GPU.0"), 80u);
    EXPECT_EQ(find_utilization_threshold(thresholds, "GPU.1"), 50u);
    EXPECT_EQ(find_utilization_threshold(thresholds, "NPU.4000"), 90u);
    EXPECT_FALSE(find_utilization_threshold(thresholds, "CPU").has_value());
}

TEST(HeadroomTest, isTheDistanceOfTheClosestUtilization) {
    const std::unordered_map<std::string, unsigned> thresholds{{"GPU", 80}, {"NPU", 90}};
    const Utilizations utilizations{{"GPU.0", 30.f}, {"NPU.4000", 85.f}, {"CPU", 99.f}};
    EXPECT_FLOAT_EQ(*threshold_headroom(utilizations, thresholds), 5.f);
    EXPECT_FLOAT_EQ(*threshold_headroom({{"GPU.0", 95.f}}, thresholds), -15.f);
    EXPECT_FALSE(threshold_headroom({{"CPU", 50.f}}, thresholds).has_value());
    EXPECT_FALSE(threshold_headroom(utilizations, {}).has_value());
}

TEST(InstanceStatsRecentMeanTest, followsTheLastSamples) {
    InstanceStats stats(32);
    for (int i = 0; i < 24; i++) {
        stats.record_inference("NPU", microseconds(1000));
    }
    for (int i = 0; i < 8; i++) {
        stats.record_inference("NPU", microseconds(3000));
    }
    const auto latency = stats.snapshot().instances.at(ModelInstanceKey("NPU"));
    EXPECT_EQ(latency.recent_mean, microseconds(3000));
    EXPECT_EQ(latency.baseline, microseconds(1000));
}

namespace {
// A backend that refreshes every `period` and takes `cost` to answer, on a clock the test drives.
class FakeBackend : public ISignalSource {
public:
    FakeBackend(Time& clock, milliseconds period, microseconds cost, bool constant = false)
        : m_clock(clock),
          m_start(clock),
          m_period(period),
          m_cost(cost),
          m_constant(constant) {}
    Utilizations query(const DeviceQuery&) override {
        calls++;
        m_clock += std::chrono::duration_cast<Time::duration>(m_cost);
        const auto refreshes = m_constant ? 0 : (m_clock - m_start) / m_period;
        return {{"NPU.4000", static_cast<float>(refreshes % 50)}};
    }
    size_t calls = 0;

private:
    Time& m_clock;
    Time m_start;
    milliseconds m_period;
    microseconds m_cost;
    bool m_constant;
};

struct Replay {
    Time clock = base;
    std::shared_ptr<FakeBackend> backend;
    std::shared_ptr<SignalHub> hub;
    std::shared_ptr<SignalHub::Subscription> subscription;
    size_t reads = 0;
    size_t served = 0;

    explicit Replay(milliseconds period, microseconds cost, bool constant = false, bool with_stats = true) {
        backend = std::make_shared<FakeBackend>(clock, period, cost, constant);
        SignalHub::Options options;
        options.start_thread = false;
        options.clock = [this] {
            return clock;
        };
        hub = std::make_shared<SignalHub>(backend, options);
        SignalHub::StatsFn stats;
        if (with_stats) {
            stats = [] {
                return stats_of("NPU.4000", microseconds(1450), microseconds(1450));
            };
        }
        subscription = hub->subscribe({{"NPU.4000", "npu"}}, stats);
    }

    // an inference every `inference` that reads the utilization, the hub stepping whenever it is due
    void run(milliseconds duration, microseconds inference) {
        const auto end = base + duration;
        Time next_inference = clock;
        Time next_step = clock;
        while (clock < end) {
            const auto now = std::min(next_inference, next_step);
            clock = std::max(clock, now);
            if (next_step <= clock) {
                next_step = hub->step(clock);
            }
            if (next_inference <= clock) {
                reads++;
                served += hub->read({"NPU.4000"}) ? 1 : 0;
                next_inference += std::chrono::duration_cast<Time::duration>(inference);
            }
            if (next_step == SignalHub::never()) {
                next_step = next_inference;
            }
        }
    }
};
}  // namespace

TEST(SignalHubReplayTest, measuresThePeriodAndQueriesFarLessThanOncePerInference) {
    Replay replay(milliseconds(127), microseconds(2600));
    replay.run(seconds(10), microseconds(1500));
    const auto observation = replay.hub->read({"NPU.4000"});
    ASSERT_TRUE(observation.has_value());
    ASSERT_TRUE(observation->period.has_value());
    EXPECT_NEAR(static_cast<double>(observation->period->count()), 127.0, 6.0);
    GTEST_LOG_(INFO) << "queries " << replay.backend->calls << " reads " << replay.reads << " served " << replay.served
                     << " period " << observation->period->count() << " ms";
    // an inference every 1.5 ms would be about 6600 queries
    EXPECT_GT(replay.reads, 6000u);
    EXPECT_LT(replay.backend->calls, 700u);
    // all but the first few reads are answered by the hub
    EXPECT_GT(replay.served, replay.reads * 98 / 100);
}

TEST(SignalHubReplayTest, aCheapQueryIsMadeOncePerPeriod) {
    Replay replay(milliseconds(100), microseconds(200));
    // inferences of 200 ms, so a 200 us query is a thousandth of one
    replay.hub.reset();
    replay.subscription.reset();
    SignalHub::Options options;
    options.start_thread = false;
    options.clock = [&replay] {
        return replay.clock;
    };
    replay.hub = std::make_shared<SignalHub>(replay.backend, options);
    replay.subscription = replay.hub->subscribe({{"NPU.4000", "npu"}}, [] {
        return stats_of("NPU.4000", milliseconds(200), milliseconds(200));
    });
    const auto before = replay.backend->calls;
    replay.run(seconds(20), milliseconds(200));
    const auto queries = replay.backend->calls - before;
    GTEST_LOG_(INFO) << "queries " << queries << " reads " << replay.reads << " served " << replay.served;
    // once the period is known, about one query (and a few around the refresh) per 100 ms
    EXPECT_GT(queries, 100u);
    EXPECT_LT(queries, 1500u);
    EXPECT_GT(replay.served, replay.reads * 9 / 10);
}

TEST(SignalHubReplayTest, withoutARegularRefreshItFallsBackToTheDefaultPeriod) {
    Replay replay(milliseconds(127), microseconds(2600), /*constant=*/true);
    replay.run(seconds(12), microseconds(1500));
    const auto observation = replay.hub->read({"NPU.4000"});
    ASSERT_TRUE(observation.has_value());
    EXPECT_FALSE(observation->period.has_value());
    // probing for 3 s at 10 ms, then a query about every 1-2 s
    EXPECT_LT(replay.backend->calls, 450u);
}

TEST(SignalHubReplayTest, aSlowQueryIsStillAnsweredFromTheLastObservation) {
    Replay replay(milliseconds(127), microseconds(2600));
    replay.run(seconds(5), microseconds(1500));
    const auto observation = replay.hub->read({"NPU.4000"});
    ASSERT_TRUE(observation.has_value());
    EXPECT_LE(replay.clock - observation->observed_at, std::chrono::milliseconds(1200));
    EXPECT_GE(observation->version, 10u);
}

TEST(SignalHubReplayTest, summaryCountsTheQueriesAndTheRefreshesSeen) {
    Replay replay(milliseconds(127), microseconds(2600));
    replay.run(seconds(5), microseconds(1500));
    const auto summary = replay.hub->summary();
    EXPECT_EQ(summary.queries, replay.backend->calls);
    EXPECT_GE(summary.refreshes, 10u);
    ASSERT_TRUE(summary.period.has_value());
    EXPECT_NEAR(static_cast<double>(summary.period->count()), 127.0, 8.0);
}

TEST(SignalHubTest, readsWantADeviceTheSubscriptionsCover) {
    Replay replay(milliseconds(127), microseconds(2600));
    replay.run(seconds(2), microseconds(1500));
    EXPECT_TRUE(replay.hub->read({"NPU.4000"}).has_value());
    EXPECT_FALSE(replay.hub->read({"GPU.0"}).has_value());
}

TEST(SignalHubTest, anOldObservationIsNotHandedOut) {
    Replay replay(milliseconds(127), microseconds(2600));
    replay.run(seconds(2), microseconds(1500));
    ASSERT_TRUE(replay.hub->read({"NPU.4000"}).has_value());
    EXPECT_FALSE(replay.hub->read({"NPU.4000"}, replay.clock + std::chrono::seconds(30)).has_value());
}

TEST(SignalHubTest, pausesWithoutReadsAndResumesOnTheNextOne) {
    Replay replay(milliseconds(127), microseconds(2600));
    replay.run(seconds(2), microseconds(1500));
    const auto calls = replay.backend->calls;
    replay.clock += std::chrono::seconds(10);
    EXPECT_EQ(replay.hub->step(replay.clock), SignalHub::never());
    EXPECT_EQ(replay.backend->calls, calls);
    // the first read after the pause is not answered, the caller queries itself, and the hub is due again
    EXPECT_FALSE(replay.hub->read({"NPU.4000"}).has_value());
    EXPECT_NE(replay.hub->step(replay.clock), SignalHub::never());
    EXPECT_GT(replay.backend->calls, calls);
}

TEST(SignalHubTest, withoutSubscriptionsThereIsNothingToQuery) {
    Replay replay(milliseconds(127), microseconds(2600));
    replay.subscription.reset();
    EXPECT_EQ(replay.hub->step(replay.clock), SignalHub::never());
    EXPECT_EQ(replay.backend->calls, 0u);
    EXPECT_FALSE(replay.hub->read({"NPU.4000"}).has_value());
}

TEST(SignalHubTest, endingASubscriptionStopsItsCallbacks) {
    Time clock = base;
    auto backend = std::make_shared<FakeBackend>(clock, milliseconds(127), microseconds(2600));
    SignalHub::Options options;
    options.start_thread = false;
    options.clock = [&clock] {
        return clock;
    };
    auto hub = std::make_shared<SignalHub>(backend, options);
    int stats_calls = 0;
    auto subscription = hub->subscribe({{"NPU.4000", "npu"}}, [&stats_calls] {
        stats_calls++;
        return InstanceStatsSnapshot{};
    });
    hub->step(clock);
    EXPECT_EQ(stats_calls, 1);
    subscription.reset();
    clock += std::chrono::seconds(1);
    hub->step(clock);
    EXPECT_EQ(stats_calls, 1);
}

TEST(SignalHubTest, theThreadQueriesAndStopsWithTheHub) {
    auto backend_clock = std::make_shared<Time>(std::chrono::steady_clock::now());
    class Backend : public ISignalSource {
    public:
        Utilizations query(const DeviceQuery&) override {
            calls++;
            return {{"NPU.4000", static_cast<float>(calls.load())}};
        }
        std::atomic<size_t> calls{0};
    };
    auto backend = std::make_shared<Backend>();
    std::shared_ptr<SignalHub::Subscription> subscription;
    {
        auto hub = std::make_shared<SignalHub>(backend);
        subscription = hub->subscribe({{"NPU.4000", "npu"}}, {});
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (backend->calls < 5 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(milliseconds(5));
        }
        EXPECT_GE(backend->calls.load(), 5u);
        EXPECT_TRUE(hub->read({"NPU.4000"}).has_value());
    }
    // the hub is gone with its thread, and the subscription outlives it without harm
    const auto calls = backend->calls.load();
    std::this_thread::sleep_for(milliseconds(50));
    EXPECT_EQ(backend->calls.load(), calls);
    subscription.reset();
}
