// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "schedule_policies.hpp"

#include <gtest/gtest.h>

using Time = std::chrono::steady_clock::time_point;
using ov::auto_plugin::EvictionDecision;
using ov::auto_plugin::FailurePolicy;
using ov::auto_plugin::InstanceEvictionPolicy;
using ov::auto_plugin::ModelInstanceKey;

static ov::auto_plugin::InstanceUsage usage(const std::string& device, Time last_used) {
    auto result = ov::auto_plugin::InstanceUsage{};
    result.instance = ModelInstanceKey(device);
    result.last_used = last_used;
    return result;
}

TEST(InstanceEvictionPolicyTest, releasesEveryInactiveInstanceByDefault) {
    const auto now = Time{};
    const auto idle = now - std::chrono::seconds{3600};
    const auto policy = InstanceEvictionPolicy{0, std::chrono::seconds{60}};
    const auto decision = policy.decide({usage("CPU", idle), usage("GPU.0", idle)}, now);
    // every model idle past the minimum is released: compile_for_all candidates reload, the two-model bound is hard
    EXPECT_EQ(decision.release.size(), 2u);
}

TEST(InstanceEvictionPolicyTest, keepsTheMostRecentlyUsedInstancesWithinTheLimit) {
    const auto now = Time{};
    const auto recent = now - std::chrono::seconds{10};
    const auto older = now - std::chrono::seconds{3600};
    const auto policy = InstanceEvictionPolicy{1, std::chrono::seconds{60}};
    const auto decision = policy.decide({usage("GPU.0", recent), usage("CPU", older)}, now);
    ASSERT_EQ(decision.release.size(), 1u);
    EXPECT_EQ(decision.release.front(), ModelInstanceKey("CPU"));
}

TEST(InstanceEvictionPolicyTest, keepsAnInstanceUsedWithinTheMinimumIdleTime) {
    const auto now = Time{};
    const auto just_used = now - std::chrono::seconds{10};
    const auto policy = InstanceEvictionPolicy{0, std::chrono::seconds{60}};
    EXPECT_EQ(policy.decide({usage("CPU", just_used)}, now).release.size(), 0u);
}

TEST(FailurePolicyTest, backsOffLongerAfterEachFailure) {
    const auto now = std::chrono::steady_clock::now();
    FailurePolicy policy(std::chrono::milliseconds(100), 3);
    EXPECT_TRUE(policy.is_available("GPU.0", now));
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
    EXPECT_FALSE(policy.is_available("GPU.0", now + std::chrono::milliseconds(99)));
    EXPECT_TRUE(policy.is_available("GPU.0", now + std::chrono::milliseconds(100)));
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
    EXPECT_FALSE(policy.is_available("GPU.0", now + std::chrono::milliseconds(199)));
    EXPECT_TRUE(policy.is_available("GPU.0", now + std::chrono::milliseconds(200)));
    EXPECT_TRUE(policy.is_available("CPU", now));
}

TEST(FailurePolicyTest, givesUpAfterTooManyFailures) {
    const auto now = std::chrono::steady_clock::now();
    FailurePolicy policy(std::chrono::milliseconds(1), 2);
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
    EXPECT_TRUE(policy.record_failure("GPU.0", now));
}

TEST(FailurePolicyTest, successClearsTheFailures) {
    const auto now = std::chrono::steady_clock::now();
    FailurePolicy policy(std::chrono::seconds(10), 2);
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
    policy.record_success("GPU.0");
    EXPECT_TRUE(policy.is_available("GPU.0", now));
    EXPECT_FALSE(policy.record_failure("GPU.0", now));
}
